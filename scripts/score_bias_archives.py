"""Verify original archives and score the locked November cohort without model inference."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

DATA = Path("research/bias_audit")
LIVE = DATA / "live"
CUTOFF = pd.Timestamp("2026-11-27")


def csv_file(archive, name):
    return pd.read_csv(io.BytesIO(archive.read(name)))


def main(archives):
    sources = json.loads((LIVE / "sources.json").read_text())
    prices, records = {}, []
    for source in sources:
        path = archives / f"{source['artifact']}.zip"
        if "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest() != source["digest"]:
            raise ValueError(f"archive mismatch {path}")
        with zipfile.ZipFile(path) as zip_file:
            us = source["name"] == "kronos-us-close-results"
            if us and json.loads(zip_file.read("us_close_status.json")).get("skipped"):
                if source["created_at"][:10] != "2026-11-26":
                    raise ValueError("unexpected missing forecast")
                continue
            summary = csv_file(zip_file, "us_close_summary.csv" if us else "v33_reversal_live.csv")
            paths = csv_file(zip_file, "us_close_seed_paths.csv" if us else "v33_seed_paths.csv")
            if us:
                paths = paths.merge(summary[["market", "origin"]], on="market", validate="many_to_one")
            else:
                paths = paths.rename(columns={"target_date": "target", "pred_return_pct": "return_pct"})
            required = {"NASDAQ", "SOX"} if us else {"TAIEX", "TX"}
            if set(summary.market) != required or not summary.valid_seeds.eq(3).all():
                raise ValueError("unexpected market or invalid seeds")
            for row in summary.itertuples():
                prices[row.market, row.origin] = row.close
            paths["upload"] = source["uploaded"]
            paths["run"] = source["id"]
            records.append(paths[["market", "origin", "target", "horizon", "return_pct", "seed_index",
                                  "ohlc_valid", "upload", "run"]])
    all_paths = pd.concat(records, ignore_index=True)
    keys = ["market", "origin", "horizon", "target", "upload", "run"]
    if all_paths.duplicated(["market", "origin", "horizon", "seed_index"]).any():
        raise ValueError("duplicate forecast")
    grouped = all_paths.groupby(keys)
    if not grouped.seed_index.apply(lambda v: sorted(v) == [0, 1, 2]).all():
        raise ValueError("unmatched seeds")
    table = grouped.agg(pred=("return_pct", "mean"), valid=("ohlc_valid", "mean")).reset_index()
    # Both Taiwan and US dates span only this short evaluation window.
    cal = pd.read_csv("data/trading_calendar.csv", parse_dates=["date"])
    tw = pd.DatetimeIndex(cal.loc[cal.is_open.eq(1), "date"])
    us = pd.bdate_range("2026-11-24", "2026-12-09").difference(pd.to_datetime(["2026-11-26"]))
    tw_closes = pd.read_csv(DATA / "twse_november_actuals.csv").set_index("date").close
    contracts = pd.read_csv(DATA / "tx_contract_bars.csv.gz", dtype={"contract_date": str})
    front = contracts[contracts.contract_date == "202612"].set_index("date").close
    for (market, day), price in list(prices.items()):
        if market in ("TAIEX", "TX"):
            verified = (tw_closes if market == "TAIEX" else front).loc[day]
            if abs(price - verified) > .011:
                raise ValueError("Taiwan settlement or price mismatch")
            prices[market, day] = verified
    data = []
    for row in table.itertuples():
        if row.horizon not in (1, 3, 5):
            continue
        usa = row.market in ("NASDAQ", "SOX")
        sessions = us if usa else tw
        origin = pd.Timestamp(row.origin)
        target = pd.Timestamp(row.target)
        if origin not in sessions or sessions[sessions > origin][row.horizon - 1] != target:
            raise ValueError(f"wrong archived target: {row}")
        posted = pd.Timestamp(row.upload).tz_convert("America/New_York" if usa else "Asia/Taipei")
        if posted.date() != origin.date() or posted.date() >= target.date():
            raise ValueError("forecast not sealed on origin date")
        actual = np.nan
        if target <= CUTOFF:
            actual = (prices[row.market, row.target] / prices[row.market, row.origin] - 1) * 100
        data.append(dict(market=row.market, origin=row.origin, target=row.target, h=row.horizon, run=row.run,
                         published=row.upload, pred=row.pred, actual=actual, valid=row.valid))
    result = pd.DataFrame(data)
    if len(result) != 42:
        raise ValueError("incomplete post-November-23 cohort")
    result.to_csv(LIVE / "paired.csv", index=False)
    scored = result.dropna(subset=["actual"]).copy()
    scored["up"] = scored.pred.gt(0)
    scored["hit"] = np.sign(scored.pred) == np.sign(scored.actual)
    scored["always_up"] = scored.actual.gt(0)
    scored["always_down"] = scored.actual.lt(0)
    scored["mae"] = abs(scored.pred - scored.actual)
    scored["zero_mae"] = abs(scored.actual)
    metrics = scored.groupby(["market", "h"]).agg(n=("hit", "size"), hits=("hit", "sum"),
        predicted_up=("up", "sum"), always_up=("always_up", "sum"), always_down=("always_down", "sum"),
        mae=("mae", "mean"), zero_mae=("zero_mae", "mean"))
    metrics.to_csv(LIVE / "metrics.csv")
    print(metrics.to_string(), f"\nscored={len(scored)}, pending={len(result)-len(scored)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archives", type=Path)
    main(parser.parse_args().archives)
