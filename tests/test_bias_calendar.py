import csv
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import prepare_bias_calendar as cal


class ResearchCalendarTest(unittest.TestCase):
    def test_exact_rebuild_and_forecast_horizon(self):
        built = cal.build()
        self.assertEqual(built.encode(), cal.OUTPUT.read_bytes())
        rows = list(csv.DictReader(io.StringIO(built)))
        self.assertEqual(len(rows), (cal.END - cal.START).days + 1)
        flags = {r["date"]: r["is_open"] for r in rows}
        for day in ("2024-02-07", "2024-10-31", "2025-09-29", "2026-07-10", "2026-10-23"):
            self.assertEqual(flags[day], "0")
        self.assertEqual([day for day, flag in flags.items() if flag == "1" and day > "2026-11-23"][:5],
                         ["2026-11-24", "2026-11-25", "2026-11-26", "2026-11-27", "2026-11-30"])

    def test_missing_emergency_closure_fails_even_if_csv_exists(self):
        import json
        import shutil
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "data"
            shutil.copytree(cal.DATA, root)
            path = root / "twse_closures.json"
            sources = [s for s in json.loads(path.read_text()) if "2026-07-10" not in s["closed"]]
            path.write_text(json.dumps(sources))
            with patch.object(cal, "DATA", root), self.assertRaisesRegex(ValueError, "historical sessions"):
                cal.build()
