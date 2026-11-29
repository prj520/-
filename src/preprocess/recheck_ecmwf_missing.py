from __future__ import annotations

import argparse
import json
import time
from datetime import date

from src.preprocess import download_ecmwf_bulk as bulk
from src.preprocess import download_ecmwf_full as base
from src.preprocess.download_weather_full import fetch


def main() -> None:
    parser = argparse.ArgumentParser(description="Recheck one point without changing ECMWF caches")
    parser.add_argument("dates", nargs="+", type=date.fromisoformat)
    parser.add_argument("--max-rate-limit-wait-seconds", type=float, default=3900)
    args = parser.parse_args()

    row = base.load_grid()[0]
    for index, target_day in enumerate(args.dates):
        if index:
            time.sleep(10)
        run = base.run_init_utc(target_day)
        payload = fetch(
            bulk.build_post_request([row], run),
            args.max_rate_limit_wait_seconds,
            [],
        )
        items = base.validate(payload, [row], target_day, run)
        counts = bulk.target_nulls(items, target_day)
        print(json.dumps({
            "target_day": target_day.isoformat(),
            "run_init_utc": run.strftime("%Y-%m-%dT%H:%MZ"),
            "grid_id": row["grid_id"],
            "target_hours": 24,
            "null_hours_by_variable": {name: counts[name] for name in base.VARIABLES},
        }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
