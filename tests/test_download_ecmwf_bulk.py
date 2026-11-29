import tempfile
import unittest
import json
from datetime import date
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs

from src.preprocess import download_ecmwf_bulk as bulk
from src.preprocess import download_ecmwf_full as base


class ECMWFBulkDownloadTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {"grid_id": f"G{i:04d}", "latitude": "23.0", "longitude": str(113 + i / 100)}
            for i in range(65)
        ]

    def test_missing_groups_reuses_legacy_cache(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            (folder / "batch_000.json.gz").touch()
            planned = bulk.missing_groups(self.rows, folder, 40)
            self.assertEqual([[index for index, _ in group] for group in planned], [[1, 2], [3]])

    def test_post_keeps_the_fixed_run_and_variables(self):
        request = bulk.build_post_request(self.rows, base.run_init_utc(date(2026, 7, 4)))
        self.assertEqual(request.get_method(), "POST")
        self.assertNotIn("?", request.full_url)
        params = parse_qs(request.data.decode("ascii"))
        self.assertEqual(params["run"], ["2026-07-02T18:00"])
        self.assertEqual(params["models"], ["ecmwf_ifs"])
        self.assertEqual(params["forecast_hours"], ["48"])
        self.assertEqual(len(params["latitude"][0].split(",")), 65)

    def test_customer_endpoint_keeps_key_out_of_url(self):
        request = bulk.build_post_request(
            self.rows, base.run_init_utc(date(2026, 7, 4)), "test-key"
        )
        self.assertEqual(request.full_url, "https://customer-single-runs-api.open-meteo.com/v1/forecast")
        self.assertEqual(parse_qs(request.data.decode("ascii"))["apikey"], ["test-key"])

    def test_unavailable_run_records_round_trip(self):
        with tempfile.TemporaryDirectory() as temp:
            with patch.object(bulk, "UNAVAILABLE_PATH", Path(temp) / "unavailable_runs.json"):
                records = {"2025-08-06": {"run_init_utc": "2025-08-04T18:00Z"}}
                bulk.save_unavailable_runs(records)
                self.assertEqual(bulk.load_unavailable_runs(), records)

    def test_target_nulls_only_counts_target_day(self):
        hourly = {name: [1, 1] for name in base.VARIABLES}
        hourly["time"] = ["2025-08-09T23:00", "2025-08-10T00:00"]
        hourly[base.VARIABLES[0]] = [None, None]
        hourly[base.VARIABLES[1]] = [1, None]
        self.assertEqual(
            dict(bulk.target_nulls([{"hourly": hourly}], date(2025, 8, 10))),
            {base.VARIABLES[0]: 1, base.VARIABLES[1]: 1},
        )

    def test_incomplete_record_preserves_existing_cache(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "incomplete_weather_runs.json"
            with patch.object(bulk, "INCOMPLETE_PATH", path):
                records = {}
                bulk.record_incomplete(
                    records, date(2025, 8, 10), base.run_init_utc(date(2025, 8, 10)),
                    {base.VARIABLES[0]: 12},
                )
                saved = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(saved["2025-08-10"]["null_values_by_variable"], {base.VARIABLES[0]: 12})


if __name__ == "__main__":
    unittest.main()
