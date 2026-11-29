"""Rebuild the research calendar from reviewed exchange notices, then reconcile prices."""
import csv
import hashlib
import io
import json
from datetime import date, timedelta
from pathlib import Path

DATA = Path("research/bias_audit")
OUTPUT = Path("data/trading_calendar.csv")
START = date(2024, 1, 1)
END = date(2026, 12, 15)  # Five forecast timestamps for the last eligible origin.
INPUT_END = date(2026, 11, 23)
ACTUAL_END = date(2026, 11, 27)
INPUT_HASH = "ffa719612607e0fe5d31cd566f38aa4b0d659fecd9f9ef0d3e3827bc8bb2f2ba"


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def build():
    sources = json.loads((DATA / "twse_closures.json").read_text())
    closed = set()
    for entry in sources:
        if not entry["source"].startswith("https://") or not entry["closed"]:
            raise ValueError("missing exchange evidence")
        for value in entry["closed"]:
            day = date.fromisoformat(value)
            if day in closed or not START <= day <= END:
                raise ValueError(f"unexpected closure: {day}")
            closed.add(day)
    days = [START + timedelta(days=i) for i in range((END - START).days + 1)]
    sessions = {day for day in days if day.weekday() < 5 and day not in closed}
    prices = DATA / "TAIEX_input.csv"
    if hashlib.sha256(prices.read_bytes()).hexdigest() != INPUT_HASH:
        raise ValueError("round four price snapshot hash mismatch")
    rows = read_rows(prices)
    dates = [date.fromisoformat(row["Date"]) for row in rows]
    if dates != sorted(d for d in sessions if d <= INPUT_END):
        raise ValueError("historical sessions differ from frozen input")
    actual = read_rows(DATA / "twse_november_actuals.csv")
    observed = [date.fromisoformat(row["date"]) for row in actual]
    if observed != sorted(d for d in sessions if date(2026, 11, 1) <= d <= ACTUAL_END):
        raise ValueError("November sessions differ from TWSE actuals")
    closes = {row["Date"]: float(row["close"]) for row in rows}
    for row in actual:
        price = float(row["close"])
        if not 0 < price < float("inf") or abs(closes.get(row["date"], price) - price) > .011:
            raise ValueError(f"November close mismatch: {row}")
    future = sorted(d for d in sessions if d > INPUT_END)
    if len(future) < 5:
        raise ValueError("calendar lacks five future sessions")
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["date", "is_open"])
    writer.writerows((d.isoformat(), int(d in sessions)) for d in days)
    return stream.getvalue()


def main():
    content = build()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_bytes(content.encode())
    print(f"{OUTPUT}: {START}..{END}; historical prices through {ACTUAL_END}")


if __name__ == "__main__":
    main()
