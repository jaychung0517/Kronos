"""Score already sealed research forecasts using independently verified live actuals."""
import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

KEY = ["market", "origin", "target", "horizon"]
SETTINGS = ["length", "norm", "volume", "method"]
DEADLINE = pd.Timestamp("2026-12-09T00:00:00Z")


def read_sealed(archive_dir, metadata):
    path = archive_dir / f"{int(metadata['artifact'])}.zip"
    if "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest() != metadata["digest"]:
        raise ValueError("forecast ZIP hash mismatch")
    with ZipFile(path) as archive:
        seal = json.loads(archive.read("seal.json"))
        rows = pd.read_csv(io.BytesIO(archive.read("prospective.csv")))
    market, origin, first = seal["market"], seal["origin"], seal["first_target"]
    if not "2026-11-30" <= origin <= "2026-12-08" or first <= origin:
        raise ValueError("invalid holdout date")
    usa = market in ("NASDAQ", "SOX")
    opening = pd.Timestamp(first + (" 09:30" if usa else " 09:00"), tz="America/New_York" if usa else "Asia/Taipei")
    uploaded = pd.Timestamp(metadata["uploaded"])
    if not pd.Timestamp(seal["sealed_at"]) <= uploaded < min(opening, DEADLINE):
        raise ValueError("late seal or artifact upload")
    if set(rows.market) != {market} or set(rows.origin) != {origin} or rows.target.min() != first:
        raise ValueError("forecast manifest/CSV mismatch")
    lengths = range(100, 401, 50)
    windows = {(n,n) for n in lengths} | {(n,200) for n in lengths} | {(200,400)}
    expected = {(n,w,v,m,h) for n,w in windows for v in ([False, True] if market == "TX" else [False])
                for m in ("mean","median") for h in (1,3,5)}
    actual = set(rows[SETTINGS + ["horizon"]].itertuples(index=False, name=None))
    if (actual != expected or len(rows) != 3*len(expected) or seal["rows"] != len(rows)
            or rows.seed.nunique() != 3 or rows.actual.notna().any() or not np.isfinite(rows.pred).all()
            or rows.duplicated(KEY + SETTINGS + ["seed"]).any()
            or not rows.groupby("horizon").target.nunique().eq(1).all()):
        raise ValueError("incomplete or contaminated parameter grid")
    return rows


def score(rows, labels):
    if labels.duplicated(KEY).any():
        raise ValueError("duplicate actual-return key")
    data = rows.drop(columns="actual").merge(labels[KEY + ["actual"]], on=KEY, how="left",
                                             validate="many_to_one", indicator=True)
    if data.duplicated(KEY + SETTINGS + ["seed"]).any() or data._merge.ne("both").any():
        raise ValueError("duplicate origin or missing independently verified target")
    keys = KEY + SETTINGS
    result = data.groupby(keys, as_index=False).agg(pred=("pred", "mean"), actual=("actual", "first"),
        momentum=("momentum", "first"), reversion=("reversion", "first"), valid=("valid", "mean"))
    result["status"] = np.where(result.actual.isna(), "尚未到期", "已到期")
    scored = result.dropna(subset=["actual"]).copy()
    scored["hit"] = np.sign(scored.pred) == np.sign(scored.actual)
    scored["up"] = scored.pred > 0
    scored["always_up"] = scored.actual > 0
    scored["always_down"] = scored.actual < 0
    scored["up_recall"] = scored.hit.where(scored.always_up)
    scored["down_recall"] = scored.hit.where(scored.always_down)
    scored["momentum_hit"] = np.sign(scored.momentum) == np.sign(scored.actual)
    scored["reversion_hit"] = np.sign(scored.reversion) == np.sign(scored.actual)
    scored["bias"] = scored.pred - scored.actual
    scored["mae"] = scored.bias.abs()
    scored["zero_mae"] = scored.actual.abs()
    scored["extreme"] = scored.pred.abs() > 10
    by = ["market","horizon"] + SETTINGS
    measures = ["hit","up","always_up","always_down","up_recall","down_recall","momentum_hit","reversion_hit",
                "bias","mae","zero_mae","extreme","valid"]
    metrics = scored.groupby(by)[measures].mean().reindex(result.groupby(by).size().index)
    metrics["n"] = scored.groupby(by).size().reindex(metrics.index, fill_value=0)
    metrics["pending"] = result.groupby(by).size() - metrics.n
    metrics["balanced_accuracy"] = (metrics.up_recall + metrics.down_recall)/2
    return result, metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sources", type=Path, help="List of artifact, digest and uploaded (UTC)")
    parser.add_argument("archive_dir", type=Path)
    parser.add_argument("actuals", type=Path, help="paired.csv from score_bias_archives")
    args = parser.parse_args()
    metadata = json.loads(args.sources.read_text())
    rows = pd.concat([read_sealed(args.archive_dir, item) for item in metadata], ignore_index=True)
    labels = pd.read_csv(args.actuals).rename(columns={"h":"horizon"})
    paired, metrics = score(rows, labels)
    paired.to_csv(args.sources.parent / "forward_paired.csv", index=False)
    metrics.to_csv(args.sources.parent / "forward_metrics.csv")


if __name__ == "__main__":
    main()
