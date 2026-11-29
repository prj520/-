import unittest
from datetime import date, timedelta
from urllib.parse import parse_qs, urlparse

from src.paths import ECMWF_PROCESSED, ECMWF_RAW
from src.preprocess import download_ecmwf_full as downloader


class ECMWFFullDownloadTests(unittest.TestCase):
    def setUp(self):
        self.day = date(2026, 7, 1)
        self.run = downloader.run_init_utc(self.day)
        self.rows = [{"grid_id": "G001", "latitude": "23.0", "longitude": "113.0"}]
        start = self.run.astimezone(downloader.TIMEZONE).replace(tzinfo=None)
        times = [(start + timedelta(hours=hour)).strftime("%Y-%m-%dT%H:%M") for hour in range(48)]
        self.payload = {
            "latitude": 23.0,
            "longitude": 113.0,
            "timezone": "Asia/Shanghai",
            "hourly": {"time": times, **{name: [1] * 48 for name in downloader.VARIABLES}},
        }

    def test_run_and_target_horizon(self):
        self.assertEqual(self.run.strftime("%Y-%m-%dT%H:%MZ"), "2026-06-29T18:00Z")
        self.assertEqual(len(downloader.validate(self.payload, self.rows, self.day, self.run)), 1)
        self.assertEqual(
            [time for time in self.payload["hourly"]["time"] if time.startswith("2026-07-01")][0],
            "2026-07-01T00:00",
        )

    def test_url_pins_model_and_single_run(self):
        params = parse_qs(urlparse(downloader.build_url(self.rows, self.run)).query)
        self.assertEqual(params["models"], ["ecmwf_ifs"])
        self.assertEqual(params["run"], ["2026-06-29T18:00"])
        self.assertEqual(params["forecast_hours"], ["48"])

    def test_missing_target_hour_rejected(self):
        self.payload["hourly"]["time"][22] = "2026-07-02T22:00"
        with self.assertRaises(ValueError):
            downloader.validate(self.payload, self.rows, self.day, self.run)

    def test_shifted_response_coordinate_rejected(self):
        self.payload["latitude"] = 24.0
        with self.assertRaises(ValueError):
            downloader.validate(self.payload, self.rows, self.day, self.run)

    def test_grid_utf8_bom_is_handled(self):
        rows = downloader.load_grid()
        self.assertEqual(len(rows), 925)
        self.assertEqual(rows[0]["grid_id"], "G0001")

    def test_raw_cache_and_processed_day_are_separate(self):
        raw, forecast, quality = downloader.day_paths(self.day)
        self.assertEqual(raw, ECMWF_RAW / "days" / "2026-07-01")
        self.assertEqual(forecast.parent, ECMWF_PROCESSED / "days" / "2026-07-01")
        self.assertEqual(quality.parent, forecast.parent)

    def test_target_days_follow_the_fixed_model_window(self):
        days = downloader.complete_target_days()
        self.assertEqual(len(days), 443)
        self.assertEqual(min(days), date(2025, 5, 28))
        self.assertEqual(max(days), date(2026, 8, 30))


if __name__ == "__main__":
    unittest.main()
