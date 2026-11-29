"""Seal one market's prospective paths before the first target session opens."""
import argparse
import datetime as dt
import hashlib
import io
import json
import os
import zipfile
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import yfinance as yf

from scripts import kronos_bias_panel as panel
from scripts import taiwan_forecast as tw

DEADLINE = pd.Timestamp("2026-12-09 08:00", tz="Asia/Taipei")


def timing(market, origin, target):
    usa = market in ("NASDAQ", "SOX")
    zone = ZoneInfo("America/New_York" if usa else "Asia/Taipei")
    close = dt.time(16) if usa else dt.time(13, 45)
    opening = dt.time(9, 30) if usa else dt.time(9)
    after = pd.Timestamp(dt.datetime.combine(origin.date(), close), tz=zone)
    before = pd.Timestamp(dt.datetime.combine(target.date(), opening), tz=zone)
    now = pd.Timestamp.now(tz=zone)
    if not after < now < min(before, DEADLINE):
        raise ValueError("outside prospective window or deadline")


def read_tw(request, origin):
    repo = "jaychung0517/Kronos"
    meta = request["taiwan_artifact"]
    url = f"https://api.github.com/repos/{repo}/actions/artifacts/{int(meta['id'])}"
    headers = {"Authorization": "Bearer " + os.environ["GH_TOKEN"], "Accept": "application/vnd.github+json"}
    reply = requests.get(url, headers=headers, timeout=30)
    reply.raise_for_status()
    described = reply.json()
    if described["name"] != "kronos-taiwan-v3-results" or described["digest"] != meta["digest"]:
        raise ValueError("invalid Taiwan artifact identity")
    archive = requests.get(url + "/zip", headers=headers, timeout=60)
    archive.raise_for_status()
    if "sha256:" + hashlib.sha256(archive.content).hexdigest() != meta["digest"]:
        raise ValueError("Taiwan archive hash mismatch")
    with zipfile.ZipFile(io.BytesIO(archive.content)) as z:
        status = json.loads(z.read("status.json"))
        if not status["success"] or pd.Timestamp(status["latest_data_date"]) != origin:
            raise ValueError("wrong Taiwan session in sealed input")
        cash = pd.read_csv(z.open("taiex_history.csv"), index_col="Date", parse_dates=["Date"])
        contracts = pd.read_csv(z.open("tx_contract_bars.csv"), parse_dates=["date"],
                                dtype={"contract_date": str})
    return cash, contracts


def main(market):
    request = json.loads((panel.DATA / "forward_request.json").read_text())
    origin = pd.Timestamp(request["origin"])
    if not pd.Timestamp("2026-11-30") <= origin <= pd.Timestamp("2026-12-08"):
        raise ValueError("origin outside frozen holdout")
    tw_dates, us_dates = panel.exchange_dates()
    usa = market in ("NASDAQ", "SOX")
    sessions = us_dates if usa else tw_dates
    future = sessions[sessions > origin][:5]
    if origin not in sessions or len(future) != 5:
        raise ValueError("calendar lacks eligible origin/targets")
    timing(market, origin, future[0])
    panel.OUT.mkdir(exist_ok=True, parents=True)
    if usa:
        symbol = {"NASDAQ": "^IXIC", "SOX": "^SOX"}[market]
        history = yf.download(symbol, start="2024-01-01", end=(origin + pd.Timedelta(days=1)).date().isoformat(),
                              auto_adjust=False, multi_level_index=False, threads=False, progress=False)
        history.columns = history.columns.str.lower()
        if history.index.tz is not None:
            history.index = history.index.tz_localize(None)
        panel.check_dates(history, sessions, "2024-01-01", origin, market)
    else:
        cash, contracts = read_tw(request, origin)
        history = cash
        if market == "TX":
            if contracts.duplicated(["date", "contract_date"]).any() or contracts.date.max() != origin:
                raise ValueError("invalid contract session data")
            history, adjusted, _, _ = tw.tx_asof(contracts, tw.select_front_contract(contracts), origin, 400)
            history["volume"] = adjusted.set_index("date").volume
        panel.check_dates(history, sessions, history.index[0], origin, market)
    history.to_csv(panel.OUT / f"{market}_input.csv")
    rows = []
    panel.run_origin(panel.load_predictor(), market, origin, history, future,
                     dict.fromkeys(panel.HORIZONS, np.nan), rows)
    timing(market, origin, future[0])
    data = pd.DataFrame(rows)
    expected = len(panel.windows()) * (2 if market == "TX" else 1) * 3 * 2 * len(panel.HORIZONS)
    if len(data) != expected or data.actual.notna().any():
        raise ValueError("incomplete prospective result")
    data.to_csv(panel.OUT / "prospective.csv", index=False)
    stamp = {"market": market, "origin": origin.date().isoformat(), "sealed_at": pd.Timestamp.now(tz="UTC").isoformat(),
             "first_target": future[0].date().isoformat(), "rows": len(data)}
    (panel.OUT / "seal.json").write_text(json.dumps(stamp))
    print(stamp)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("market", choices=["TAIEX", "TX", "NASDAQ", "SOX"])
    main(parser.parse_args().market)
