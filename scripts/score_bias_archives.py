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


def main(archives, ledger, start, cutoff, twse_closes):
    if start > cutoff or cutoff > pd.Timestamp("2026-12-08"):
        raise ValueError("invalid range for the December 9 08:00 Taipei deadline")
    live = ledger.parent
    sources = json.loads(ledger.read_text())
    prices, records = {}, []
    verified_tx = {}
    if len({s["id"] for s in sources}) != len(sources):
        raise ValueError("repeated source run")
    start_iso, cutoff_iso = start.date().isoformat(), cutoff.date().isoformat()
    for source in sources:
        if pd.Timestamp(source["uploaded"]) > pd.Timestamp("2026-12-09 00:00:00Z"):
            raise ValueError("artifact published after the research deadline")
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
            if not us:
                contracts = csv_file(zip_file, "tx_contract_bars.csv")
                origin_date = summary.origin.unique().item()
                same_day = contracts[contracts.date.eq(origin_date)].sort_values("contract_date")
                front = same_day.iloc[0]
                if str(front.contract_date) != "202612" or not front.has_night:
                    raise ValueError("expected December front contract including night session")
                verified_tx[origin_date] = float(front.close)
            for row in summary.itertuples():
                if (row.market, row.origin) in prices:
                    raise ValueError("duplicate market/origin in source runs")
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
    us = pd.bdate_range("2026-11-24", "2026-12-15").difference(pd.to_datetime(["2026-11-26"]))
    tw_closes = pd.read_csv(twse_closes).set_index("date").close
    for (market, day), price in list(prices.items()):
        if market in ("TAIEX", "TX"):
            verified = tw_closes.loc[day] if market == "TAIEX" else verified_tx[day]
            if abs(price - verified) > .011:
                raise ValueError("Taiwan settlement or price mismatch")
            prices[market, day] = verified
    data = []
    for row in table.itertuples():
        if row.horizon not in (1, 3, 5) or not start_iso <= row.origin <= cutoff_iso:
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
        if target <= cutoff:
            actual = (prices[row.market, row.target] / prices[row.market, row.origin] - 1) * 100
        data.append(dict(market=row.market, origin=row.origin, target=row.target, h=row.horizon, run=row.run,
                         published=row.upload, pred=row.pred, actual=actual, valid=row.valid))
    result = pd.DataFrame(data)
    expected = {(market, d.date().isoformat(), h) for market in ("TAIEX", "TX", "NASDAQ", "SOX")
                for d in (us if market in ("NASDAQ", "SOX") else tw)
                if start <= d <= cutoff for h in (1, 3, 5)}
    if set(result[["market", "origin", "h"]].itertuples(index=False, name=None)) != expected:
        raise ValueError("incomplete vintage cohort")
    result.to_csv(live / "paired.csv", index=False)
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
    metrics.to_csv(live / "metrics.csv")
    print(metrics.to_string(), f"\nscored={len(scored)}, pending={len(result)-len(scored)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archives", type=Path)
    parser.add_argument("--ledger", type=Path, default=LIVE / "sources.json")
    parser.add_argument("--start", type=pd.Timestamp, default=pd.Timestamp("2026-11-24"))
    parser.add_argument("--through", type=pd.Timestamp, default=CUTOFF)
    parser.add_argument("--twse-closes", type=Path, default=DATA / "twse_november_actuals.csv")
    args = parser.parse_args()
    main(args.archives, args.ledger, args.start, args.through, args.twse_closes)
