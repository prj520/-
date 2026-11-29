from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

import pandas as pd

from src.paths import ERA5_PILOT_RAW, GRID_ENVELOPE, PILOT_PROCESSED, POWER_SOURCE

GRID_FILE = GRID_ENVELOPE
OUTPUT = PILOT_PROCESSED
RAW = ERA5_PILOT_RAW
START_DATE = "2026-07-01"
END_DATE = "2026-07-31"
BATCH_SIZE = 20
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
API_URL = "https://archive-api.open-meteo.com/v1/archive"


def batches(rows: list[dict], size: int):
    for offset in range(0, len(rows), size):
        yield offset // size, rows[offset : offset + size]


def build_url(rows: list[dict]) -> str:
    params = {
        "latitude": ",".join(str(row["latitude"]) for row in rows),
        "longitude": ",".join(str(row["longitude"]) for row in rows),
        "start_date": START_DATE,
        "end_date": END_DATE,
        "hourly": ",".join(VARIABLES),
        "models": "era5",
        "timezone": "Asia/Shanghai",
        "wind_speed_unit": "ms",
        "cell_selection": "nearest",
    }
    return API_URL + "?" + urllib.parse.urlencode(params)


def request_json(url: str) -> object:
    for attempt in range(5):
        try:
            request = urllib.request.Request(
                url, headers={"User-Agent": "Guangdong-EMS-research-pilot/0.1"}
            )
            with urllib.request.urlopen(request, timeout=120) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or attempt == 4:
                raise
            delay = int(error.headers.get("Retry-After", 0)) or 2 ** (attempt + 1)
        except (urllib.error.URLError, TimeoutError):
            if attempt == 4:
                raise
            delay = 2 ** (attempt + 1)
        time.sleep(min(delay, 60))
    raise RuntimeError("Unreachable retry state")


def validate_response(payload: object, rows: list[dict]) -> list[dict]:
    items = payload if isinstance(payload, list) else [payload]
    if len(items) != len(rows):
        raise ValueError(f"Expected {len(rows)} locations, got {len(items)}")
    first = f"{START_DATE}T00:00"
    last = f"{END_DATE}T23:00"
    expected_hours = 31 * 24
    for index, item in enumerate(items):
        if "error" in item:
            raise ValueError(item)
        if item.get("timezone") != "Asia/Shanghai":
            raise ValueError(f"Unexpected timezone at location {index}")
        times = item.get("hourly", {}).get("time", [])
        if len(times) != expected_hours or times[0] != first or times[-1] != last:
            raise ValueError(f"Incomplete hourly timeline at location {index}")
        if len(set(times)) != expected_hours:
            raise ValueError(f"Duplicate hourly timestamps at location {index}")
        for variable in VARIABLES:
            if len(item["hourly"].get(variable, [])) != expected_hours:
                raise ValueError(f"Missing or short {variable} at location {index}")
        if abs(item["latitude"] - rows[index]["latitude"]) > 0.5:
            raise ValueError(f"Unexpected response latitude at location {index}")
        if abs(item["longitude"] - rows[index]["longitude"]) > 0.5:
            raise ValueError(f"Unexpected response longitude at location {index}")
    return items


def load_grid() -> list[dict]:
    frame = pd.read_csv(GRID_FILE)
    if len(frame) != 925 or frame.duplicated(["latitude", "longitude"]).any():
        raise ValueError("Candidate envelope has changed unexpectedly")
    return frame[["grid_id", "latitude", "longitude"]].to_dict(orient="records")


def download(max_batches: int | None) -> None:
    rows = load_grid()
    RAW.mkdir(parents=True, exist_ok=True)
    total = (len(rows) + BATCH_SIZE - 1) // BATCH_SIZE
    for index, group in batches(rows, BATCH_SIZE):
        if max_batches is not None and index >= max_batches:
            break
        path = RAW / f"batch_{index:03d}.json.gz"
        if path.exists():
            with gzip.open(path, "rt", encoding="utf-8") as handle:
                validate_response(json.load(handle), group)
            print(f"batch {index + 1}/{total}: cached", flush=True)
            continue
        payload = request_json(build_url(group))
        validate_response(payload, group)
        temporary = path.with_suffix(".tmp")
        with gzip.open(temporary, "wt", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, separators=(",", ":"))
        temporary.replace(path)
        print(f"batch {index + 1}/{total}: downloaded {len(group)} points", flush=True)
        time.sleep(0.5)


def clean_target() -> dict:
    source = POWER_SOURCE
    if not source.exists():
        raise FileNotFoundError(source)
    data = pd.read_csv(source, usecols=["running_date", "running_time", "renewable_energy_power"])
    data = data.loc[data["running_date"].between(START_DATE, END_DATE)].copy()
    data["valid_time_local"] = pd.to_datetime(
        data["running_date"] + " " + data["running_time"], errors="raise"
    )
    data = data[["valid_time_local", "renewable_energy_power"]].rename(
        columns={"renewable_energy_power": "target_renewable_power"}
    )
    data = data.sort_values("valid_time_local")
    expected = pd.date_range(START_DATE, f"{END_DATE} 23:45", freq="15min")
    if (len(data) != len(expected) or data["valid_time_local"].duplicated().any()
        or not data["valid_time_local"].reset_index(drop=True).eq(pd.Series(expected)).all()
        or data["target_renewable_power"].isna().any()):
        raise ValueError("July target is not a complete observed 15-minute series")
    data["weather_hour_local"] = data["valid_time_local"].dt.floor("h")
    data["quarter_index"] = data["valid_time_local"].dt.minute // 15
    path = OUTPUT / "target_15min_clean.csv"
    data.to_csv(
        path, index=False, encoding="utf-8-sig", date_format="%Y-%m-%dT%H:%M"
    )
    return {
        "source_csv": str(source),
        "rows": len(data),
        "missing_targets": 0,
        "target_min": float(data["target_renewable_power"].min()),
        "target_max": float(data["target_renewable_power"].max()),
        "target_unit": "unverified in source",
    }


def assemble() -> None:
    rows = load_grid()
    expected_files = [RAW / f"batch_{index:03d}.json.gz" for index, _ in batches(rows, BATCH_SIZE)]
    missing_files = [path.name for path in expected_files if not path.exists()]
    if missing_files:
        raise ValueError(f"Missing raw batches: {missing_files}")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    target_quality = clean_target()
    null_counts = Counter()
    response_coordinates = set()
    row_count = 0
    units = None
    output_path = OUTPUT / "weather_hourly_long.csv.gz"
    with gzip.open(output_path, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "grid_id", "requested_latitude", "requested_longitude",
            "response_latitude", "response_longitude", "valid_time_local", *VARIABLES,
        ])
        for index, group in batches(rows, BATCH_SIZE):
            with gzip.open(expected_files[index], "rt", encoding="utf-8") as raw_handle:
                items = validate_response(json.load(raw_handle), group)
            for grid_row, item in zip(group, items):
                if units is None:
                    units = item["hourly_units"]
                elif units != item["hourly_units"]:
                    raise ValueError("Weather units vary by location")
                response_coordinates.add((item["latitude"], item["longitude"]))
                hourly = item["hourly"]
                for hour, valid_time in enumerate(hourly["time"]):
                    values = [hourly[name][hour] for name in VARIABLES]
                    for name, value in zip(VARIABLES, values):
                        if value is None:
                            null_counts[name] += 1
                    writer.writerow([
                        grid_row["grid_id"], grid_row["latitude"],
                        grid_row["longitude"], item["latitude"],
                        item["longitude"], valid_time, *values,
                    ])
                    row_count += 1
    expected_rows = len(rows) * 31 * 24
    if row_count != expected_rows:
        raise ValueError(f"Weather row count {row_count}, expected {expected_rows}")

    summary = {
        "weather_source": "Open-Meteo Historical Weather API, models=era5",
        "weather_url": "https://open-meteo.com/en/docs/historical-weather-api",
        "interpretation": "ERA5 reanalysis, not a forecast available at day-ahead decision time",
        "date_start": START_DATE,
        "date_end": END_DATE,
        "timezone": "Asia/Shanghai",
        "hourly_rows": row_count,
        "candidate_grid_points": len(rows),
        "unique_response_coordinates": len(response_coordinates),
        "null_values_by_variable": dict(null_counts),
        "variables": list(VARIABLES),
        "units": units,
        "target": target_quality,
        "grid_sha256": hashlib.sha256(GRID_FILE.read_bytes()).hexdigest(),
    }
    (OUTPUT / "quality_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--assemble-only", action="store_true")
    arguments = parser.parse_args()
    if not arguments.assemble_only:
        download(arguments.max_batches)
    if arguments.max_batches is None:
        assemble()


if __name__ == "__main__":
    main()
