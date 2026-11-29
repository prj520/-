from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import http.client
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

import pandas as pd

from src.paths import ERA5_PROCESSED, ERA5_RAW, GRID_ENVELOPE, POWER_PROCESSED, POWER_SOURCE

OUTPUT = ERA5_RAW
RAW = OUTPUT / "raw"
GRID = GRID_ENVELOPE
API = "https://archive-api.open-meteo.com/v1/archive"
VARIABLES = (
    "wind_speed_10m",
    "wind_speed_100m",
    "wind_direction_100m",
    "shortwave_radiation_instant",
    "cloud_cover",
    "temperature_2m",
    "relative_humidity_2m",
    "pressure_msl",
)


class RateLimited(Exception):
    def __init__(self, scope: str, reason: str, waited_seconds: float):
        self.scope = scope
        self.reason = reason
        self.waited_seconds = waited_seconds
        super().__init__(f"{scope} rate limit after {waited_seconds:.0f}s wait: {reason}")


class RunUnavailable(Exception):
    pass


def load_target() -> tuple[pd.DataFrame, Path, str, str]:
    source = POWER_SOURCE
    if not source.exists():
        raise FileNotFoundError(source)
    data = pd.read_csv(
        source, usecols=["running_date", "running_time", "renewable_energy_power"]
    )
    data["valid_time_local"] = pd.to_datetime(
        data["running_date"].astype(str) + " " + data["running_time"].astype(str),
        errors="raise",
    )
    data["target_renewable_power"] = pd.to_numeric(
        data["renewable_energy_power"], errors="raise"
    )
    data = data[["valid_time_local", "target_renewable_power"]]
    if data["valid_time_local"].duplicated().any():
        raise ValueError("Duplicate target timestamps")
    if not data["valid_time_local"].dt.minute.isin([0, 15, 30, 45]).all():
        raise ValueError("Target timestamps are not on 15-minute boundaries")
    start = data["valid_time_local"].min().strftime("%Y-%m-%d")
    end = data["valid_time_local"].max().strftime("%Y-%m-%d")
    return data.sort_values("valid_time_local"), source, start, end


def clean_target(data: pd.DataFrame, source: Path, start: str, end: str) -> dict:
    POWER_PROCESSED.mkdir(parents=True, exist_ok=True)
    full_index = pd.date_range(start, f"{end} 23:45", freq="15min")
    indexed = data.set_index("valid_time_local")
    calendar = indexed.reindex(full_index).rename_axis("valid_time_local").reset_index()
    calendar["row_exists"] = calendar["valid_time_local"].isin(indexed.index)
    calendar["target_status"] = "missing_row"
    calendar.loc[calendar["row_exists"], "target_status"] = "target_null"
    calendar.loc[calendar["target_renewable_power"].notna(), "target_status"] = "observed"
    calendar["weather_hour_local"] = calendar["valid_time_local"].dt.floor("h")
    calendar["quarter_index"] = calendar["valid_time_local"].dt.minute // 15
    calendar.to_csv(
        POWER_PROCESSED / "target_calendar_15min.csv.gz",
        index=False,
        date_format="%Y-%m-%dT%H:%M",
    )
    calendar.loc[calendar["target_status"] == "observed"].to_csv(
        POWER_PROCESSED / "target_observed_15min.csv.gz",
        index=False,
        date_format="%Y-%m-%dT%H:%M",
    )
    calendar["date"] = calendar["valid_time_local"].dt.date
    daily = (
        calendar.groupby("date", sort=True)["target_status"]
        .value_counts()
        .unstack(fill_value=0)
        .reindex(columns=["observed", "target_null", "missing_row"], fill_value=0)
    )
    daily["complete_for_training"] = daily["observed"].eq(96)
    daily.to_csv(POWER_PROCESSED / "daily_target_quality.csv")
    counts = calendar["target_status"].value_counts()
    return {
        "source_csv": str(source),
        "source_rows": len(data),
        "calendar_rows": len(calendar),
        "recorded_days": int((daily["missing_row"] < 96).sum()),
        "absent_days": int((daily["missing_row"] == 96).sum()),
        "complete_training_days": int(daily["complete_for_training"].sum()),
        "observed_labels": int(counts.get("observed", 0)),
        "null_labels": int(counts.get("target_null", 0)),
        "missing_rows": int(counts.get("missing_row", 0)),
        "target_unit": "unverified in source",
    }


def groups(rows: list[dict], size: int):
    for offset in range(0, len(rows), size):
        yield offset // size, rows[offset : offset + size]


def build_url(rows: list[dict], start: str, end: str) -> str:
    params = {
        "latitude": ",".join(str(row["latitude"]) for row in rows),
        "longitude": ",".join(str(row["longitude"]) for row in rows),
        "start_date": start,
        "end_date": end,
        "hourly": ",".join(VARIABLES),
        "models": "era5",
        "timezone": "Asia/Shanghai",
        "wind_speed_unit": "ms",
        "cell_selection": "nearest",
    }
    return API + "?" + urllib.parse.urlencode(params)


def retry_after_seconds(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        try:
            reset_at = parsedate_to_datetime(value)
            return max(0.0, (reset_at - datetime.now(timezone.utc)).total_seconds())
        except (TypeError, ValueError, OverflowError):
            return None


def rate_limit_scope(reason: str) -> str:
    message = reason.lower()
    if re.search(r"\b(daily|per day|day limit|24.?hour)\b", message):
        return "daily"
    if re.search(r"\b(hourly|per hour|hour limit)\b", message):
        return "hourly"
    if re.search(r"\b(minutely|per minute|minute limit)\b", message):
        return "minutely"
    return "unknown"


def fetch(url: str | urllib.request.Request, max_rate_limit_wait_seconds: float, rate_events: list[dict]) -> object:
    transient_attempt = 0
    rate_attempt = 0
    waited = 0.0
    fallback_delays = (60.0, 300.0, 900.0, 1800.0)
    while True:
        try:
            request = (
                url if isinstance(url, urllib.request.Request)
                else urllib.request.Request(url, headers={"User-Agent": "Guangdong-EMS-research/0.2"})
            )
            with urllib.request.urlopen(request, timeout=180) as response:
                body = response.read()
                if b"modelRunUnavailable(" in body:
                    raise RunUnavailable(body.decode("utf-8", errors="replace")[:500])
                try:
                    return json.loads(body)
                except json.JSONDecodeError as error:
                    if transient_attempt == 4:
                        content_type = getattr(response, "headers", {}).get("Content-Type", "unknown")
                        raise ValueError(
                            f"Non-JSON API response after 5 attempts: "
                            f"HTTP {getattr(response, 'status', 'unknown')}, "
                            f"content_type={content_type}, bytes={len(body)}, "
                            f"prefix={body[:160]!r}"
                        ) from error
                    raise
        except urllib.error.HTTPError as error:
            if error.code == 429:
                reason = error.read(4096).decode("utf-8", errors="replace")
                scope = rate_limit_scope(reason)
                suggested = retry_after_seconds(error.headers.get("Retry-After"))
                event = {
                    "scope": scope,
                    "retry_after_seconds": suggested,
                    "reason": reason[:500],
                }
                rate_events.append(event)
                if scope == "daily":
                    raise RateLimited(scope, reason[:500], waited) from error
                if rate_attempt == len(fallback_delays):
                    raise RateLimited(scope, reason[:500], waited) from error
                minimum = 3600.0 if scope == "hourly" else fallback_delays[rate_attempt]
                delay = max(minimum, suggested or 0.0)
                if waited + delay > max_rate_limit_wait_seconds:
                    raise RateLimited(scope, reason[:500], waited) from error
                print(
                    f"HTTP 429 ({scope}); waiting {delay:.0f}s before checking again",
                    flush=True,
                )
                time.sleep(delay)
                waited += delay
                rate_attempt += 1
                continue
            if error.code not in (500, 502, 503, 504) or transient_attempt == 4:
                raise
            delay = retry_after_seconds(error.headers.get("Retry-After")) or 2 ** (transient_attempt + 1)
        except (urllib.error.URLError, TimeoutError, http.client.IncompleteRead, json.JSONDecodeError):
            if transient_attempt == 4:
                raise
            delay = 2 ** (transient_attempt + 1)
        transient_attempt += 1
        time.sleep(min(delay, 60))


def validate(payload: object, rows: list[dict], start: str, end: str) -> list[dict]:
    items = payload if isinstance(payload, list) else [payload]
    if len(items) != len(rows):
        raise ValueError(f"Expected {len(rows)} locations, received {len(items)}")
    expected = len(pd.date_range(start, f"{end} 23:00", freq="h"))
    for row, item in zip(rows, items):
        if "error" in item:
            raise ValueError(item)
        if item.get("timezone") != "Asia/Shanghai":
            raise ValueError("Unexpected timezone")
        hourly = item.get("hourly", {})
        times = hourly.get("time", [])
        if len(times) != expected or times[0] != f"{start}T00:00" or times[-1] != f"{end}T23:00":
            raise ValueError("Incomplete weather timeline")
        if any(len(hourly.get(name, [])) != expected for name in VARIABLES):
            raise ValueError("Missing or short weather variable")
        if abs(item["latitude"] - row["latitude"]) > 0.5 or abs(item["longitude"] - row["longitude"]) > 0.5:
            raise ValueError("Response coordinate too far from requested coordinate")
    return items


def download(
    rows: list[dict], start: str, end: str, batch_size: int,
    max_batches: int | None, max_new_batches: int | None,
    min_interval_seconds: float, max_rate_limit_wait_seconds: float,
) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    total = (len(rows) + batch_size - 1) // batch_size
    downloaded = 0
    last_started = None
    rate_events: list[dict] = []
    stopped_reason = None
    for index, group in groups(rows, batch_size):
        if max_batches is not None and index >= max_batches:
            break
        path = RAW / f"batch_{index:04d}.json.gz"
        if path.exists():
            with gzip.open(path, "rt", encoding="utf-8") as handle:
                validate(json.load(handle), group, start, end)
            print(f"batch {index + 1}/{total}: cached", flush=True)
            continue
        if max_new_batches is not None and downloaded >= max_new_batches:
            break
        if last_started is not None:
            time.sleep(max(0, min_interval_seconds - (time.monotonic() - last_started)))
        began = time.monotonic()
        last_started = began
        try:
            payload = fetch(
                build_url(group, start, end), max_rate_limit_wait_seconds, rate_events
            )
        except RateLimited as error:
            stopped_reason = f"rate_limited_{error.scope}"
            print(f"Paused at batch {index + 1}/{total}: {error}", flush=True)
            break
        validate(payload, group, start, end)
        temporary = path.with_suffix(".tmp")
        with gzip.open(temporary, "wt", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, separators=(",", ":"))
        temporary.replace(path)
        downloaded += 1
        print(f"batch {index + 1}/{total}: downloaded {len(group)} points in {time.monotonic() - began:.1f}s", flush=True)
    cached = len(list(RAW.glob("batch_*.json.gz")))
    (OUTPUT / "download_progress.json").write_text(
        json.dumps({
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "cached_batches": cached,
            "total_batches": total,
            "cached_grid_points": min(cached * batch_size, len(rows)),
            "total_grid_points": len(rows),
            "weather_temporal_resolution": "1 hour",
            "target_temporal_resolution": "15 minutes",
            "new_batches_this_run": downloaded,
            "rate_limit_events_this_run": rate_events,
            "stopped_reason": stopped_reason,
            "complete": cached == total,
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def assemble(rows: list[dict], start: str, end: str, batch_size: int, target_quality: dict) -> None:
    paths = [RAW / f"batch_{index:04d}.json.gz" for index, _ in groups(rows, batch_size)]
    missing = [path.name for path in paths if not path.exists()]
    if missing:
        raise ValueError(f"Missing {len(missing)} weather batches, first: {missing[:5]}")
    null_counts = Counter()
    response_coordinates = set()
    units = None
    count = 0
    ERA5_PROCESSED.mkdir(parents=True, exist_ok=True)
    output_path = ERA5_PROCESSED / "weather_hourly_long.csv.gz"
    with gzip.open(output_path, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "grid_id", "requested_latitude", "requested_longitude",
            "response_latitude", "response_longitude", "valid_time_local", *VARIABLES,
        ])
        for index, group in groups(rows, batch_size):
            with gzip.open(paths[index], "rt", encoding="utf-8") as source:
                items = validate(json.load(source), group, start, end)
            for row, item in zip(group, items):
                if units is None:
                    units = item["hourly_units"]
                elif units != item["hourly_units"]:
                    raise ValueError("Inconsistent weather units")
                response_coordinates.add((item["latitude"], item["longitude"]))
                hourly = item["hourly"]
                for hour, valid_time in enumerate(hourly["time"]):
                    values = [hourly[name][hour] for name in VARIABLES]
                    null_counts.update(name for name, value in zip(VARIABLES, values) if value is None)
                    writer.writerow([
                        row["grid_id"], row["latitude"], row["longitude"],
                        item["latitude"], item["longitude"], valid_time, *values,
                    ])
                    count += 1
            if (index + 1) % 20 == 0:
                print(f"assembled {index + 1}/{len(paths)} batches", flush=True)
    expected = len(rows) * len(pd.date_range(start, f"{end} 23:00", freq="h"))
    if count != expected:
        raise ValueError(f"Weather rows {count}, expected {expected}")
    summary = {
        "weather_source": "Open-Meteo Historical Weather API, models=era5",
        "weather_url": "https://open-meteo.com/en/docs/historical-weather-api",
        "interpretation": "ERA5 reanalysis; not a forecast available at day-ahead decision time",
        "weather_temporal_resolution": "1 hour, native ERA5 archive output",
        "target_temporal_resolution": "15 minutes, 96 targets per complete day",
        "temporal_alignment": "Keep weather hourly; map each target timestamp to its containing weather hour only when building features. No native 15-minute weather is implied.",
        "date_start": start,
        "date_end": end,
        "timezone": "Asia/Shanghai",
        "candidate_grid_points": len(rows),
        "hourly_rows": count,
        "unique_response_coordinates": len(response_coordinates),
        "null_values_by_variable": dict(null_counts),
        "variables": list(VARIABLES),
        "units": units,
        "grid_sha256": hashlib.sha256(GRID.read_bytes()).hexdigest(),
        "target": target_quality,
    }
    (ERA5_PROCESSED / "quality_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--max-batches", type=int)
    parser.add_argument("--max-new-batches", type=int)
    parser.add_argument("--min-interval-seconds", type=float, default=0)
    parser.add_argument("--max-rate-limit-wait-seconds", type=float, default=3900)
    parser.add_argument("--assemble-only", action="store_true")
    args = parser.parse_args()
    if (args.batch_size < 1 or (args.max_new_batches is not None and args.max_new_batches < 0)
        or args.min_interval_seconds < 0 or args.max_rate_limit_wait_seconds < 0):
        raise ValueError("Batch size must be positive; pacing and batch limits nonnegative")
    data, source, start, end = load_target()
    target_quality = clean_target(data, source, start, end)
    (POWER_PROCESSED / "target_quality_summary.json").write_text(
        json.dumps(target_quality, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    grid = pd.read_csv(GRID)
    if len(grid) != 925 or grid.duplicated(["latitude", "longitude"]).any():
        raise ValueError("Candidate grid has changed unexpectedly")
    rows = grid[["grid_id", "latitude", "longitude"]].to_dict(orient="records")
    if not args.assemble_only:
        download(
            rows, start, end, args.batch_size, args.max_batches,
            args.max_new_batches, args.min_interval_seconds,
            args.max_rate_limit_wait_seconds,
        )
    total = (len(rows) + args.batch_size - 1) // args.batch_size
    if args.max_batches is None and len(list(RAW.glob("batch_*.json.gz"))) == total:
        assemble(rows, start, end, args.batch_size, target_quality)


if __name__ == "__main__":
    main()
