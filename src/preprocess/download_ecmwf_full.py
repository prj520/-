from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import time
import urllib.parse
from collections import Counter
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from src.paths import ECMWF_PROCESSED, ECMWF_RAW, PILOT_PROCESSED
from src.preprocess.build_power_model_window import MODEL_WINDOW
from src.preprocess.download_weather_full import (
    GRID,
    RateLimited,
    VARIABLES,
    fetch,
    groups,
)


OUTPUT = ECMWF_RAW
PILOT = PILOT_PROCESSED
API = "https://single-runs-api.open-meteo.com/v1/forecast"
BATCH_SIZE = 20
TIMEZONE = timezone(timedelta(hours=8))


def complete_target_days() -> list[date]:
    path = MODEL_WINDOW / "daily_target_quality.csv"
    with path.open(newline="", encoding="utf-8-sig") as handle:
        days = [
            date.fromisoformat(row["date"])
            for row in csv.DictReader(handle)
            if row["complete_for_training"].lower() == "true"
        ]
    if not days:
        raise ValueError("No complete target days in quality calendar")
    return sorted(days, key=lambda day: (day.strftime("%Y-%m") != "2026-07", day))


def load_grid() -> list[dict]:
    with GRID.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or "grid_id" not in rows[0]:
        raise ValueError("Candidate envelope is missing grid_id")
    if len(rows) != 925 or len({(r["latitude"], r["longitude"]) for r in rows}) != 925:
        raise ValueError("925-point candidate envelope has changed")
    return rows


def run_init_utc(target_day: date) -> datetime:
    return datetime.combine(target_day - timedelta(days=2), datetime.min.time(), timezone.utc).replace(hour=18)


def build_url(rows: list[dict], run: datetime) -> str:
    params = {
        "latitude": ",".join(row["latitude"] for row in rows),
        "longitude": ",".join(row["longitude"] for row in rows),
        "run": run.strftime("%Y-%m-%dT%H:%M"),
        "forecast_hours": 48,
        "hourly": ",".join(VARIABLES),
        "models": "ecmwf_ifs",
        "timezone": "Asia/Shanghai",
        "wind_speed_unit": "ms",
        "cell_selection": "nearest",
    }
    return API + "?" + urllib.parse.urlencode(params)


def validate(payload: object, rows: list[dict], target_day: date, run: datetime) -> list[dict]:
    items = payload if isinstance(payload, list) else [payload]
    if len(items) != len(rows):
        raise ValueError(f"Expected {len(rows)} locations, got {len(items)}")
    target = target_day.isoformat()
    expected_target = [f"{target}T{hour:02d}:00" for hour in range(24)]
    for row, item in zip(rows, items):
        if item.get("error") or item.get("timezone") != "Asia/Shanghai":
            raise ValueError(f"Forecast error or timezone mismatch: {item.get('reason')}")
        hourly = item.get("hourly", {})
        times = hourly.get("time", [])
        first = run.astimezone(TIMEZONE).strftime("%Y-%m-%dT%H:00")
        if len(times) != 48 or times[0] != first or len(set(times)) != 48:
            raise ValueError("Incomplete or duplicate forecast timeline")
        if [t for t in times if t.startswith(target)] != expected_target:
            raise ValueError("Forecast does not cover all 24 target hours")
        if any(len(hourly.get(variable, [])) != 48 for variable in VARIABLES):
            raise ValueError("Missing or short weather variable")
        if (abs(item["latitude"] - float(row["latitude"])) > 0.5 or
            abs(item["longitude"] - float(row["longitude"])) > 0.5):
            raise ValueError("Response coordinate too far from requested coordinate")
    return items


def day_paths(target_day: date) -> tuple[Path, Path, Path]:
    folder = OUTPUT / "days" / target_day.isoformat()
    processed = ECMWF_PROCESSED / "days" / target_day.isoformat()
    return folder, processed / "forecast_hourly.csv.gz", processed / "quality_summary.json"


def day_quality_issues(target_day: date) -> list[str]:
    _, result, quality_path = day_paths(target_day)
    if not result.exists() or not quality_path.exists():
        return ["missing_product"]
    quality = json.loads(quality_path.read_text(encoding="utf-8"))
    issues = []
    if quality.get("target_date_local") != target_day.isoformat():
        issues.append("target_date")
    if quality.get("run_init_utc") != run_init_utc(target_day).strftime("%Y-%m-%dT%H:%MZ"):
        issues.append("run_init")
    if quality.get("candidate_grid_points") != 925 or quality.get("hourly_rows") != 925 * 24:
        issues.append("coverage")
    if quality.get("variables") != list(VARIABLES):
        issues.append("variables")
    if quality.get("null_values_by_variable") != {}:
        issues.append("null_weather_values")
    return issues


def day_complete(target_day: date) -> bool:
    return not day_quality_issues(target_day)


def seed_existing_pilot() -> None:
    day = date(2026, 7, 2)
    folder, result, quality_path = day_paths(day)
    if result.exists() and quality_path.exists():
        return
    source = PILOT / "ecmwf_single_run_target_2026-07-02.csv.gz"
    source_quality = PILOT / "ecmwf_quality_summary.json"
    if not source.exists() or not source_quality.exists():
        return
    quality = json.loads(source_quality.read_text(encoding="utf-8"))
    if (quality.get("hourly_rows") != 925 * 24 or
        quality.get("run_init_utc") != "2026-06-30T18:00Z" or
        quality.get("target_date_local") != day.isoformat()):
        raise ValueError("Existing July 2 pilot does not match full-download protocol")
    result.parent.mkdir(parents=True, exist_ok=True)
    temporary = result.with_suffix(".tmp")
    count = 0
    grid_hours = Counter()
    with gzip.open(source, "rt", encoding="utf-8", newline="") as raw, gzip.open(
        temporary, "wt", encoding="utf-8", newline=""
    ) as target:
        reader = csv.DictReader(raw)
        expected_fields = [
            "grid_id", "requested_latitude", "requested_longitude",
            "response_latitude", "response_longitude", "run_init_utc",
            "valid_time_local", "lead_hours", *VARIABLES,
        ]
        if reader.fieldnames != expected_fields:
            raise ValueError("Existing July 2 pilot columns have changed")
        fields = expected_fields[:6] + ["decision_time_local"] + expected_fields[6:]
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        for record in reader:
            if not record["valid_time_local"].startswith(day.isoformat()):
                raise ValueError("Existing July 2 pilot contains another target date")
            record["decision_time_local"] = "2026-07-01T12:00"
            writer.writerow(record)
            grid_hours[record["grid_id"]] += 1
            count += 1
    if count != 925 * 24 or len(grid_hours) != 925 or set(grid_hours.values()) != {24}:
        temporary.unlink(missing_ok=True)
        raise ValueError("Existing July 2 pilot is incomplete")
    temporary.replace(result)
    quality["seeded_from_pilot"] = str(source)
    quality_path.write_text(json.dumps(quality, ensure_ascii=False, indent=2), encoding="utf-8")


def assemble(target_day: date, rows: list[dict], run: datetime) -> None:
    folder, result, quality_path = day_paths(target_day)
    result.parent.mkdir(parents=True, exist_ok=True)
    nulls = Counter()
    coordinates = set()
    units = None
    count = 0
    temporary = result.with_suffix(".tmp")
    with gzip.open(temporary, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "grid_id", "requested_latitude", "requested_longitude",
            "response_latitude", "response_longitude", "run_init_utc",
            "decision_time_local", "valid_time_local", "lead_hours", *VARIABLES,
        ])
        for index, group in groups(rows, BATCH_SIZE):
            path = folder / f"batch_{index:03d}.json.gz"
            with gzip.open(path, "rt", encoding="utf-8") as source:
                items = validate(json.load(source), group, target_day, run)
            for row, item in zip(group, items):
                if units is None:
                    units = item["hourly_units"]
                elif units != item["hourly_units"]:
                    raise ValueError("Forecast units vary between points")
                coordinates.add((item["latitude"], item["longitude"]))
                hourly = item["hourly"]
                for offset, valid_time in enumerate(hourly["time"]):
                    if not valid_time.startswith(target_day.isoformat()):
                        continue
                    valid_utc = datetime.fromisoformat(valid_time).replace(tzinfo=TIMEZONE).astimezone(timezone.utc)
                    lead = (valid_utc - run).total_seconds() / 3600
                    if not (22 <= lead <= 45):
                        raise ValueError(f"Unexpected lead time {lead}")
                    values = [hourly[name][offset] for name in VARIABLES]
                    nulls.update(name for name, value in zip(VARIABLES, values) if value is None)
                    writer.writerow([
                        row["grid_id"], row["latitude"], row["longitude"],
                        item["latitude"], item["longitude"], run.strftime("%Y-%m-%dT%H:%MZ"),
                        (target_day - timedelta(days=1)).isoformat() + "T12:00",
                        valid_time, int(lead), *values,
                    ])
                    count += 1
    if count != len(rows) * 24:
        temporary.unlink(missing_ok=True)
        raise ValueError(f"Assembled {count} rows, expected {len(rows) * 24}")
    temporary.replace(result)
    quality = {
        "source": "Open-Meteo Single Runs API, models=ecmwf_ifs",
        "docs": "https://open-meteo.com/en/docs/single-runs-api",
        "target_date_local": target_day.isoformat(),
        "run_init_utc": run.strftime("%Y-%m-%dT%H:%MZ"),
        "decision_time_local": (target_day - timedelta(days=1)).isoformat() + "T12:00",
        "availability_note": "Run init is 10 hours before decision. Exact historical publication timestamp is not available from the archive; verify before claiming an operational backtest.",
        "candidate_grid_points": len(rows),
        "grid_sha256": hashlib.sha256(GRID.read_bytes()).hexdigest(),
        "hourly_rows": count,
        "forecast_lead_hours": [22, 45],
        "unique_response_coordinates": len(coordinates),
        "null_values_by_variable": dict(nulls),
        "variables": list(VARIABLES),
        "units": units,
    }
    quality_path.write_text(json.dumps(quality, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{target_day}: assembled {count} hourly rows", flush=True)


def write_progress(days: list[date], new_batches: int, rate_events: list[dict], stopped: str | None) -> None:
    invalid = {
        day.isoformat(): issues
        for day in days
        if (issues := day_quality_issues(day)) != ["missing_product"]
        and issues
    }
    complete = sum(day_complete(day) for day in days)
    partial = sum(
        bool(list(day_paths(day)[0].glob("batch_*.json.gz")))
        and day_quality_issues(day) == ["missing_product"]
        for day in days
    )
    progress = {
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": "Open-Meteo ECMWF IFS Single Runs",
        "target_days": len(days),
        "complete_days": complete,
        "partial_days": partial,
        "invalid_days": invalid,
        "candidate_grid_points": 925,
        "hourly_target_hours_per_day": 24,
        "batch_size": BATCH_SIZE,
        "new_batches_this_run": new_batches,
        "rate_limit_events_this_run": rate_events,
        "stopped_reason": stopped,
        "complete": complete == len(days),
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "download_progress.json").write_text(
        json.dumps(progress, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(progress, ensure_ascii=False, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-new-batches", type=int, default=5)
    parser.add_argument("--min-interval-seconds", type=float, default=10)
    parser.add_argument("--max-rate-limit-wait-seconds", type=float, default=3900)
    parser.add_argument("--date", help="Process one target day for testing")
    args = parser.parse_args()
    if args.max_new_batches < 0 or args.min_interval_seconds < 0 or args.max_rate_limit_wait_seconds < 0:
        parser.error("batch limit and wait durations must be nonnegative")
    days = complete_target_days()
    if args.date:
        selected = date.fromisoformat(args.date)
        if selected not in days:
            parser.error(f"{selected} is not a complete target day")
        days = [selected]
    rows = load_grid()
    seed_existing_pilot()
    new_batches = 0
    rate_events: list[dict] = []
    stopped = None
    last_started = None
    try:
        for target_day in days:
            folder, result, quality = day_paths(target_day)
            if result.exists() and quality.exists():
                continue
            folder.mkdir(parents=True, exist_ok=True)
            run = run_init_utc(target_day)
            for index, group in groups(rows, BATCH_SIZE):
                path = folder / f"batch_{index:03d}.json.gz"
                if path.exists():
                    with gzip.open(path, "rt", encoding="utf-8") as handle:
                        validate(json.load(handle), group, target_day, run)
                    continue
                if new_batches >= args.max_new_batches:
                    stopped = "batch_budget"
                    return
                if last_started is not None:
                    time.sleep(max(0, args.min_interval_seconds - (time.monotonic() - last_started)))
                last_started = time.monotonic()
                try:
                    payload = fetch(build_url(group, run), args.max_rate_limit_wait_seconds, rate_events)
                except RateLimited as error:
                    stopped = f"rate_limited_{error.scope}"
                    print(f"Paused at {target_day} batch {index + 1}: {error}", flush=True)
                    return
                validate(payload, group, target_day, run)
                temporary = path.with_suffix(".tmp")
                with gzip.open(temporary, "wt", encoding="utf-8") as handle:
                    json.dump(payload, handle, ensure_ascii=False, separators=(",", ":"))
                temporary.replace(path)
                new_batches += 1
                print(f"{target_day} batch {index + 1}/47: downloaded {len(group)} points", flush=True)
            assemble(target_day, rows, run)
    finally:
        write_progress(complete_target_days(), new_batches, rate_events, stopped)


if __name__ == "__main__":
    main()
