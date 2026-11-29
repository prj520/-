from __future__ import annotations

import csv
import gzip
import json
import time
import urllib.parse
from collections import Counter
from datetime import datetime, timedelta, timezone

from src.paths import ECMWF_PILOT_RAW
from src.preprocess.download_weather_pilot import BATCH_SIZE, OUTPUT, VARIABLES, batches, load_grid, request_json


RAW = ECMWF_PILOT_RAW
RUN_UTC = "2026-06-30T18:00"
TARGET_DATE = "2026-07-02"
DECISION_LOCAL = "2026-07-01T12:00"
API_URL = "https://single-runs-api.open-meteo.com/v1/forecast"


def build_url(rows: list[dict]) -> str:
    params = {
        "latitude": ",".join(str(row["latitude"]) for row in rows),
        "longitude": ",".join(str(row["longitude"]) for row in rows),
        "run": RUN_UTC,
        "forecast_hours": 48,
        "hourly": ",".join(VARIABLES),
        "models": "ecmwf_ifs",
        "timezone": "Asia/Shanghai",
        "wind_speed_unit": "ms",
        "cell_selection": "nearest",
    }
    return API_URL + "?" + urllib.parse.urlencode(params)


def validate(payload: object, rows: list[dict]) -> list[dict]:
    items = payload if isinstance(payload, list) else [payload]
    if len(items) != len(rows):
        raise ValueError(f"Expected {len(rows)} locations, got {len(items)}")
    for index, item in enumerate(items):
        hourly = item.get("hourly", {})
        times = hourly.get("time", [])
        target_times = [value for value in times if value.startswith(TARGET_DATE)]
        if item.get("timezone") != "Asia/Shanghai":
            raise ValueError(f"Unexpected timezone at location {index}")
        if len(times) != 48 or len(target_times) != 24:
            raise ValueError(f"Incomplete forecast horizon at location {index}")
        if target_times[0] != f"{TARGET_DATE}T00:00" or target_times[-1] != f"{TARGET_DATE}T23:00":
            raise ValueError(f"Incomplete target day at location {index}")
        for variable in VARIABLES:
            if len(hourly.get(variable, [])) != 48:
                raise ValueError(f"Missing {variable} at location {index}")
        if abs(item["latitude"] - rows[index]["latitude"]) > 0.5:
            raise ValueError(f"Response latitude mismatch at location {index}")
        if abs(item["longitude"] - rows[index]["longitude"]) > 0.5:
            raise ValueError(f"Response longitude mismatch at location {index}")
    return items


def download() -> None:
    rows = load_grid()
    RAW.mkdir(parents=True, exist_ok=True)
    total = (len(rows) + BATCH_SIZE - 1) // BATCH_SIZE
    for index, group in batches(rows, BATCH_SIZE):
        path = RAW / f"batch_{index:03d}.json.gz"
        if path.exists():
            with gzip.open(path, "rt", encoding="utf-8") as handle:
                validate(json.load(handle), group)
            print(f"EC batch {index + 1}/{total}: cached", flush=True)
            continue
        payload = request_json(build_url(group))
        validate(payload, group)
        temporary = path.with_suffix(".tmp")
        with gzip.open(temporary, "wt", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, separators=(",", ":"))
        temporary.replace(path)
        print(f"EC batch {index + 1}/{total}: downloaded {len(group)} points", flush=True)
        time.sleep(0.5)


def assemble() -> None:
    rows = load_grid()
    null_counts = Counter()
    response_coordinates = set()
    observed_leads = set()
    units = None
    count = 0
    run_init = datetime.fromisoformat(RUN_UTC).replace(tzinfo=timezone.utc)
    output = OUTPUT / "ecmwf_single_run_target_2026-07-02.csv.gz"
    with gzip.open(output, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "grid_id", "requested_latitude", "requested_longitude",
            "response_latitude", "response_longitude", "run_init_utc",
            "valid_time_local", "lead_hours", *VARIABLES,
        ])
        for index, group in batches(rows, BATCH_SIZE):
            path = RAW / f"batch_{index:03d}.json.gz"
            with gzip.open(path, "rt", encoding="utf-8") as raw_handle:
                items = validate(json.load(raw_handle), group)
            for grid_row, item in zip(group, items):
                if units is None:
                    units = item["hourly_units"]
                elif units != item["hourly_units"]:
                    raise ValueError("Forecast units vary across locations")
                response_coordinates.add((item["latitude"], item["longitude"]))
                hourly = item["hourly"]
                for hour, valid_time in enumerate(hourly["time"]):
                    if not valid_time.startswith(TARGET_DATE):
                        continue
                    local = datetime.fromisoformat(valid_time).replace(
                        tzinfo=timezone(timedelta(hours=8))
                    )
                    lead = (local.astimezone(timezone.utc) - run_init).total_seconds() / 3600
                    if not (22 <= lead <= 45):
                        raise ValueError(f"Unexpected forecast lead: {lead}")
                    observed_leads.add(lead)
                    values = [hourly[name][hour] for name in VARIABLES]
                    for name, value in zip(VARIABLES, values):
                        if value is None:
                            null_counts[name] += 1
                    writer.writerow([
                        grid_row["grid_id"], grid_row["latitude"],
                        grid_row["longitude"], item["latitude"],
                        item["longitude"], RUN_UTC + "Z", valid_time,
                        int(lead), *values,
                    ])
                    count += 1
    if count != len(rows) * 24 or len(observed_leads) != 24:
        raise ValueError(f"Incomplete forecast rows: {count}")
    summary = {
        "source": "Open-Meteo Single Runs API, models=ecmwf_ifs",
        "docs": "https://open-meteo.com/en/docs/single-runs-api",
        "run_init_utc": RUN_UTC + "Z",
        "decision_time_local": DECISION_LOCAL,
        "target_date_local": TARGET_DATE,
        "publication_time_note": "Exact archival publication timestamp not supplied by API; run initialization is 10 h before decision time.",
        "candidate_grid_points": len(rows),
        "target_hours_per_point": 24,
        "hourly_rows": count,
        "lead_hours_min": min(observed_leads),
        "lead_hours_max": max(observed_leads),
        "unique_response_coordinates": len(response_coordinates),
        "null_values_by_variable": dict(null_counts),
        "variables": list(VARIABLES),
        "units": units,
    }
    (OUTPUT / "ecmwf_quality_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    download()
    assemble()
