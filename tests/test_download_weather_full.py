import io
import json
import unittest
import urllib.error
from unittest.mock import patch

from src.paths import ERA5_PROCESSED, ERA5_RAW, POWER_PROCESSED
from src.preprocess import download_weather_full as downloader
from src.preprocess.download_weather_full import RateLimited, RunUnavailable, fetch, retry_after_seconds


def http_429(reason: str, retry_after: str | None = None) -> urllib.error.HTTPError:
    headers = {"Retry-After": retry_after} if retry_after is not None else {}
    return urllib.error.HTTPError(
        "https://archive-api.open-meteo.com/v1/archive",
        429,
        "Too Many Requests",
        headers,
        io.BytesIO(reason.encode("utf-8")),
    )


class RateLimitTests(unittest.TestCase):
    def test_layout_uses_separate_raw_and_processed_directories(self):
        self.assertEqual(downloader.RAW, ERA5_RAW / "raw")
        self.assertEqual(downloader.OUTPUT, ERA5_RAW)
        self.assertNotEqual(POWER_PROCESSED, ERA5_PROCESSED)

    def test_unknown_429_waits_then_retries(self):
        events = []
        response = io.BytesIO(json.dumps({"hourly": {}}).encode("utf-8"))
        with patch("urllib.request.urlopen", side_effect=[http_429("Too many requests"), response]):
            with patch("time.sleep") as sleep:
                result = fetch("https://example.com", 3900, events)
        self.assertEqual(result, {"hourly": {}})
        sleep.assert_called_once_with(60.0)
        self.assertEqual(events[0]["scope"], "unknown")

    def test_retry_after_is_honored(self):
        events = []
        response = io.BytesIO(b"{}")
        with patch("urllib.request.urlopen", side_effect=[http_429("Minute limit", "120"), response]):
            with patch("time.sleep") as sleep:
                fetch("https://example.com", 3900, events)
        sleep.assert_called_once_with(120.0)
        self.assertEqual(events[0]["scope"], "minutely")

    def test_explicit_daily_limit_defers_to_next_run(self):
        events = []
        with patch("urllib.request.urlopen", side_effect=http_429("Daily API request limit exceeded")):
            with patch("time.sleep") as sleep:
                with self.assertRaises(RateLimited) as caught:
                    fetch("https://example.com", 3900, events)
        self.assertEqual(caught.exception.scope, "daily")
        sleep.assert_not_called()

    def test_wait_budget_prevents_unbounded_retry(self):
        events = []
        with patch("urllib.request.urlopen", side_effect=http_429("Too many requests")):
            with patch("time.sleep") as sleep:
                with self.assertRaises(RateLimited) as caught:
                    fetch("https://example.com", 30, events)
        self.assertEqual(caught.exception.scope, "unknown")
        sleep.assert_not_called()

    def test_invalid_retry_after_is_ignored(self):
        self.assertIsNone(retry_after_seconds("not a date"))

    def test_truncated_json_retries_without_caching(self):
        events = []
        with patch("urllib.request.urlopen", side_effect=[io.BytesIO(b'{"hourly":'), io.BytesIO(b'{}')]):
            with patch("time.sleep") as sleep:
                result = fetch("https://example.com", 3900, events)
        self.assertEqual(result, {})
        sleep.assert_called_once_with(2)
        self.assertEqual(events, [])

    def test_repeated_non_json_response_reports_diagnostics(self):
        responses = [io.BytesIO(b"") for _ in range(5)]
        with patch("urllib.request.urlopen", side_effect=responses):
            with patch("time.sleep") as sleep:
                with self.assertRaisesRegex(ValueError, "bytes=0, prefix=b''"):
                    fetch("https://example.com", 3900, [])
        self.assertEqual(sleep.call_count, 4)

    def test_unavailable_run_is_reported_without_retry(self):
        body = b"Unexpected error while streaming data: modelRunUnavailable(model: ecmwf_ifs)"
        with patch("urllib.request.urlopen", return_value=io.BytesIO(body)):
            with patch("time.sleep") as sleep:
                with self.assertRaises(RunUnavailable):
                    fetch("https://example.com", 3900, [])
        sleep.assert_not_called()


if __name__ == "__main__":
    unittest.main()
