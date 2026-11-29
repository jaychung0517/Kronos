"""Paired four-market extension. Use only branch-local research inputs and outputs."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
import yfinance as yf
from huggingface_hub import snapshot_download

from model import Kronos, KronosPredictor, KronosTokenizer
from model.kronos import calc_time_stamps
from scripts import taiwan_forecast as tw
from scripts.prepare_bias_calendar import DATA, OUTPUT, build

OUT = Path("bias_audit_outputs/panel")
LENGTHS = (100, 150, 200, 250, 300, 350, 400)
# Four fixed common Wednesdays. All labels are retrospective.
ORIGINS = pd.to_datetime(["2026-02-04", "2026-06-03", "2026-09-02", "2026-11-11"])
HORIZONS = (1, 3, 5)
US_HOLIDAYS = pd.to_datetime(["2026-01-01", "2026-01-19", "2026-02-16", "2026-04-03",
                              "2026-05-25", "2026-06-19", "2026-07-03", "2026-09-07",
                              "2026-11-26", "2026-12-25"])
TX_HASH = "48296d6210a28eb5b5531b26c39bbce305b41bc9de45d4306f3a703c1d144e7e"


def exchange_dates():
    if OUTPUT.read_text() != build():
        raise ValueError("Taiwan calendar integrity")
    cal = pd.read_csv(OUTPUT, parse_dates=["date"])
    taiwan = pd.DatetimeIndex(cal.loc[cal.is_open == 1, "date"])
    us = mcal.get_calendar("NASDAQ").valid_days("2024-01-01", "2026-12-15").tz_localize(None)
    expected = pd.bdate_range("2026-01-01", "2026-12-15").difference(US_HOLIDAYS)
    if not us[us.year == 2026].equals(expected):
        raise ValueError("US sessions differ from Nasdaq 2026 published calendar")
    return taiwan, us


def check_dates(frame, sessions, start, end, name):
    expected = sessions[(sessions >= start) & (sessions <= end)]
    if not frame.index.equals(expected):
        raise ValueError(f"{name} session mismatch: missing={list(expected.difference(frame.index))[:5]}, "
                         f"extra={list(frame.index.difference(expected))[:5]}")
    tw.validate_ohlc(frame, name)


def market_inputs(taiwan, us, markets):
    frames = {}
    taiex = pd.read_csv(DATA / "TAIEX_input.csv", index_col="Date", parse_dates=["Date"])
    check_dates(taiex, taiwan, "2024-01-01", "2026-11-23", "TAIEX")
    frames["TAIEX"] = taiex
    tx_path = DATA / "tx_contract_bars.csv.gz"
    if hashlib.sha256(gzip.decompress(tx_path.read_bytes())).hexdigest() != TX_HASH:
        raise ValueError("TX contract snapshot hash mismatch")
    contracts = pd.read_csv(tx_path, dtype={"contract_date": str}, parse_dates=["date"])
    if contracts.duplicated(["date", "contract_date"]).any():
        raise ValueError("duplicate TX contract session")
    selected = tw.select_front_contract(contracts)
    check_dates(selected.set_index("date"), taiwan, "2024-01-12", "2026-11-27", "TX")
    for market, symbol in [("NASDAQ", "^IXIC"), ("SOX", "^SOX")]:
        if market not in markets:
            continue
        frame = yf.download(symbol, start="2024-01-01", end="2026-11-24", auto_adjust=False,
                            progress=False, threads=False, multi_level_index=False)
        frame.columns = frame.columns.str.lower()
        if frame.index.tz is not None:
            frame.index = frame.index.tz_localize(None)
        check_dates(frame, us, "2024-01-01", "2026-11-23", market)
        frame.to_csv(OUT / f"{market}_input.csv")
        frames[market] = frame
    return frames, contracts, selected


def windows():
    return sorted({(n, n) for n in LENGTHS} | {(n, 200) for n in LENGTHS} | {(200, 400)})


def matrix(frame, volume):
    values = frame[tw.OHLC].copy()
    if volume:
        v = frame.volume
        if not np.isfinite(v).all() or not (v > 0).all():
            raise ValueError("invalid contract volume")
        values["volume"] = v
        values["amount"] = 0.0  # Keep the amount channel fixed in the volume intervention.
    else:
        values["volume"] = 0.
        values["amount"] = 0.
    return values.to_numpy(dtype=np.float32)


def paths(predictor, history, length, window, volume, dates):
    frame = history.tail(length)
    x = matrix(frame, volume)
    norm = matrix(history.tail(window), volume)
    mean, scale = norm.mean(axis=0), norm.std(axis=0) + 1.e-5
    x = np.clip((x - mean) / scale, -predictor.clip, predictor.clip)
    def batch(values):
        return np.repeat(values[None], 5, axis=0)
    xt = calc_time_stamps(pd.Series(frame.index)).to_numpy(np.float32)
    yt = calc_time_stamps(pd.Series(dates)).to_numpy(np.float32)
    raw = predictor.generate(batch(x), batch(xt), batch(yt), 5, 1., 0, .9, 1, False)
    if raw.shape != (5, 5, 6):
        raise ValueError("unexpected path dimensions")
    prices = raw * scale + mean
    if not np.isfinite(prices).all() or (prices[:, :, :4] <= 0).any():
        raise ValueError("nonpositive or nonfinite prediction")
    return prices


def load_predictor():
    revisions = {}
    objects = []
    for name, cls in [("Kronos-base", Kronos), ("Kronos-Tokenizer-base", KronosTokenizer)]:
        expected = {"Kronos-base": "2b55474", "Kronos-Tokenizer-base": "0e01173"}[name]
        directory = snapshot_download(f"NeoQuasar/{name}", allow_patterns=["config.json", "model.safetensors"])
        if not Path(directory).name.startswith(expected):
            raise ValueError(f"unreviewed model revision: {name} {directory}")
        revisions[name] = Path(directory).name
        objects.append(cls.from_pretrained(directory).eval())
    (OUT / "model_revisions.json").write_text(json.dumps(revisions, indent=2))
    return KronosPredictor(*objects, device="cpu", max_context=512)


def run_origin(predictor, market, origin, history, dates, actuals, rows):
    if len(history) < 400 or history.index[-1] != origin or len(dates) != 5:
        raise ValueError(f"insufficient history or targets: {market} {origin}")
    ref = history.close.iloc[-1]
    for volume in ([False, True] if market == "TX" else [False]):
        for length, norm in windows():
            for i in range(3):
                seed = tw.experiment_seed(market, origin, i) + 30000
                tw.seed_everything(seed)
                predictions = paths(predictor, history, length, norm, volume, dates)
                if length == norm == 200 and i == 0:
                    tw.seed_everything(seed)
                    cols = tw.OHLC + (["volume"] if volume else [])
                    native_input = history.tail(length)[cols].reset_index(drop=True).copy()
                    if volume:
                        native_input["amount"] = 0.0
                    native = predictor.predict(native_input,
                                               pd.Series(history.tail(length).index), pd.Series(dates),
                                               5, T=1., top_p=.9, sample_count=5, verbose=False)
                    np.testing.assert_allclose(predictions.mean(0)[:, :4], native[tw.OHLC],
                                               rtol=1.e-5, atol=1.e-4)
                for method, aggregate in [("mean", np.mean), ("median", np.median)]:
                    values = aggregate(predictions, axis=0)
                    for step in HORIZONS:
                        op, hi, lo, cl = values[step-1, :4]
                        rows.append(dict(market=market, origin=origin, target=dates[step-1],
                                         horizon=step, length=length, norm=norm, volume=volume,
                                         method=method, seed=seed, pred=(cl / ref - 1) * 100,
                                         valid=hi >= max(op, cl, lo) and lo <= min(op, cl, hi),
                                         actual=actuals[step], momentum=(ref/history.close.iloc[-step-1]-1)*100,
                                         reversion=(history.close.tail(200).mean()/ref-1)*100,
                                         trailing20=(ref/history.close.iloc[-21]-1)*100))


def summarize(result):
    keys = ["market", "origin", "target", "horizon", "length", "norm", "volume", "method"]
    if result.duplicated(keys + ["seed"]).any() or not result.groupby(keys).size().eq(3).all():
        raise ValueError("incomplete paired seeds")
    av = result.groupby(keys, as_index=False).agg(pred=("pred", "mean"), actual=("actual", "first"),
        momentum=("momentum", "first"), reversion=("reversion", "first"), valid=("valid", "mean"),
        trailing20=("trailing20", "first"))
    if not np.isfinite(av[["pred", "actual", "momentum", "reversion"]]).all().all():
        raise ValueError("incomplete retrospective labels")
    av["hit"] = np.sign(av.pred) == np.sign(av.actual)
    av["up"] = av.pred > 0
    av["always_up"] = av.actual > 0
    av["always_down"] = av.actual < 0
    av["up_recall"] = av.hit.where(av.actual > 0)
    av["down_recall"] = av.hit.where(av.actual < 0)
    av["momentum_hit"] = np.sign(av.momentum) == np.sign(av.actual)
    av["reversion_hit"] = np.sign(av.reversion) == np.sign(av.actual)
    av["bias"] = av.pred - av.actual
    av["mae"] = av.bias.abs()
    av["zero_mae"] = av.actual.abs()
    av["extreme"] = av.pred.abs() > 10
    av["regime"] = pd.cut(av.trailing20, [-np.inf, -10., -3., 3., 10., np.inf],
                          labels=["急跌", "下跌", "盤整", "上漲", "急漲"])
    av["mae_minus_zero"] = av.mae - av.zero_mae
    by = ["market", "horizon", "length", "norm", "volume", "method"]
    metrics = av.groupby(by)[["hit", "up", "always_up", "always_down", "up_recall", "down_recall",
                              "momentum_hit", "reversion_hit", "bias", "mae", "zero_mae", "valid", "extreme"]].mean()
    metrics["n"] = av.groupby(by).size()
    metrics["balanced_accuracy"] = (metrics.up_recall + metrics.down_recall) / 2
    # Shared origins, separated by more than five sessions. Remove one complete date at a time.
    grouped = av.groupby(by)["mae_minus_zero"]
    av["leave_one_date_out"] = (grouped.transform("sum") - av.mae_minus_zero) / (grouped.transform("size") - 1)
    sensitivity = av.groupby(by).leave_one_date_out.agg(["min", "max"])
    metrics["mae_delta_leave_one_min"] = sensitivity["min"]
    metrics["mae_delta_leave_one_max"] = sensitivity["max"]
    metrics.to_csv(OUT / "metrics.csv")
    av.to_csv(OUT / "paired_origins.csv", index=False)


def main(markets):
    OUT.mkdir(exist_ok=True, parents=True)
    taiwan, us = exchange_dates()
    frames, contracts, selected = market_inputs(taiwan, us, markets)
    predictor = load_predictor()
    rows = []
    for market in markets:
        sessions = taiwan if market in ("TAIEX", "TX") else us
        for origin in ORIGINS:
            dates = sessions[sessions > origin][:5]
            if market == "TX":
                history, adjusted, _, _ = tw.tx_asof(contracts, selected, origin, 400)
                history["volume"] = adjusted.set_index("date").volume
                actuals = {h: tw.realized_tx_return(origin, dates[h-1], selected, contracts) for h in HORIZONS}
            else:
                full = frames[market]
                history = full.loc[:origin]
                actuals = {h: (full.close.at[dates[h-1]] / history.close.iloc[-1] - 1)*100 for h in HORIZONS}
            run_origin(predictor, market, origin, history, dates, actuals, rows)
            pd.DataFrame(rows).to_csv(OUT / "seed_results.csv", index=False)
            print(market, origin.date(), "complete", flush=True)
    expected = len(ORIGINS) * (len(markets) + int("TX" in markets)) * len(windows()) * 3 * 2 * len(HORIZONS)
    if len(rows) != expected:
        raise ValueError("incomplete market/volume/window panel")
    summarize(pd.DataFrame(rows))
    print(f"通過：{markets}，共 {len(rows)} 列；指數成交量口徑未核實，僅 TX 啟用量對照。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("markets", nargs="+", choices=["TAIEX", "TX", "NASDAQ", "SOX"])
    main(parser.parse_args().markets)
