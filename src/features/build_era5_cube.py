from __future__ import annotations

import argparse
import gzip
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.paths import ERA5_FEATURES, ERA5_PROCESSED, GRID_ENVELOPE
from src.preprocess.download_weather_full import VARIABLES


SOURCE = ERA5_PROCESSED / "weather_hourly_long.csv.gz"
CUBE = ERA5_FEATURES / "weather_cube_float32.npy"
METADATA = ERA5_FEATURES / "weather_cube_metadata.json"


def source_header() -> list[str]:
    with gzip.open(SOURCE, "rt", encoding="utf-8-sig", newline="") as handle:
        return handle.readline().strip().split(",")


def build(force: bool = False) -> None:
    if not SOURCE.exists():
        raise FileNotFoundError(SOURCE)
    quality_path = ERA5_PROCESSED / "quality_summary.json"
    quality = json.loads(quality_path.read_text(encoding="utf-8"))
    grid = pd.read_csv(GRID_ENVELOPE)
    start = pd.Timestamp(quality["date_start"])
    end = pd.Timestamp(quality["date_end"]) + pd.Timedelta(hours=23)
    times = pd.date_range(start, end, freq="h")
    n_sites = len(grid)
    shape = (n_sites, len(times), len(VARIABLES))
    expected_columns = {
        "grid_id", "valid_time_local", "requested_latitude", "requested_longitude", *VARIABLES
    }
    if not expected_columns.issubset(source_header()):
        raise ValueError("ERA5 long CSV does not contain the expected columns")
    if quality.get("candidate_grid_points") != n_sites or quality.get("hourly_rows") != n_sites * len(times):
        raise ValueError("ERA5 quality summary does not match the grid and time dimensions")
    if quality.get("null_values_by_variable"):
        raise ValueError("ERA5 quality summary reports missing weather values")
    if CUBE.exists() and METADATA.exists() and not force:
        metadata = json.loads(METADATA.read_text(encoding="utf-8"))
        if tuple(metadata["shape"]) == shape and metadata["variables"] == list(VARIABLES):
            print(f"ERA5 cube already exists: {CUBE}")
            return

    ERA5_FEATURES.mkdir(parents=True, exist_ok=True)
    temporary = CUBE.with_suffix(".tmp.npy")
    cube = np.lib.format.open_memmap(temporary, mode="w+", dtype="float32", shape=shape)
    usecols = ["grid_id", "valid_time_local", *VARIABLES]
    reader = pd.read_csv(SOURCE, usecols=usecols, chunksize=len(times))
    expected_times = times.strftime("%Y-%m-%dT%H:%M").to_numpy()
    seen = []
    for site_index, chunk in enumerate(reader):
        if site_index >= n_sites:
            raise ValueError("ERA5 CSV contains more sites than the candidate grid")
        grid_ids = chunk["grid_id"].unique()
        if len(chunk) != len(times) or len(grid_ids) != 1:
            raise ValueError(f"Grid block {site_index} is incomplete or mixed")
        expected_grid_id = grid.iloc[site_index]["grid_id"]
        if grid_ids[0] != expected_grid_id:
            raise ValueError(f"Grid order mismatch: {grid_ids[0]} != {expected_grid_id}")
        actual_times = chunk["valid_time_local"].astype(str).to_numpy()
        if not np.array_equal(actual_times, expected_times):
            raise ValueError(f"Timeline mismatch for {expected_grid_id}")
        values = chunk[list(VARIABLES)].to_numpy(dtype="float32", copy=False)
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite weather value for {expected_grid_id}")
        cube[site_index] = values
        seen.append(expected_grid_id)
        if (site_index + 1) % 50 == 0 or site_index + 1 == n_sites:
            print(f"cube sites {site_index + 1}/{n_sites}", flush=True)
    if len(seen) != n_sites:
        raise ValueError(f"ERA5 CSV contains {len(seen)} sites, expected {n_sites}")
    cube.flush()
    del cube
    temporary.replace(CUBE)
    METADATA.write_text(
        json.dumps(
            {
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "source": str(SOURCE),
                "shape": list(shape),
                "dtype": "float32",
                "variables": list(VARIABLES),
                "grid_ids": seen,
                "time_start_local": expected_times[0],
                "time_end_local": expected_times[-1],
                "hours_per_site": len(times),
                "interpretation": "ERA5 reanalysis oracle input, not operational day-ahead weather",
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"wrote {CUBE} shape={shape}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    build(force=args.force)


if __name__ == "__main__":
    main()
