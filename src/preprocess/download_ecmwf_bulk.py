from __future__ import annotations

import argparse
import gzip
import json
import os
import time
import urllib.parse
import urllib.request
from collections import Counter
from datetime import datetime, timezone

from src.preprocess import download_ecmwf_full as base
from src.preprocess.download_weather_full import RateLimited, RunUnavailable, fetch, groups


UNAVAILABLE_PATH = base.OUTPUT / "unavailable_runs.json"
INCOMPLETE_PATH = base.OUTPUT / "incomplete_weather_runs.json"


def load_unavailable_runs() -> dict[str, dict]:
    if not UNAVAILABLE_PATH.exists():
        return {}
    return json.loads(UNAVAILABLE_PATH.read_text(encoding="utf-8"))


def save_unavailable_runs(records: dict[str, dict]) -> None:
    UNAVAILABLE_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = UNAVAILABLE_PATH.with_suffix(".tmp")
    temporary.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(UNAVAILABLE_PATH)


def target_nulls(items: list[dict], target_day) -> Counter:
    counts = Counter()
    target = target_day.isoformat()
    for item in items:
        hourly = item["hourly"]
        for offset, valid_time in enumerate(hourly["time"]):
            if valid_time.startswith(target):
                counts.update(name for name in base.VARIABLES if hourly[name][offset] is None)
    return counts


def validate_existing_batches(rows: list[dict], folder, target_day, run) -> Counter:
    nulls = Counter()
    for index, batch in groups(rows, base.BATCH_SIZE):
        path = folder / f"batch_{index:03d}.json.gz"
        if path.exists():
            with gzip.open(path, "rt", encoding="utf-8") as handle:
                items = base.validate(json.load(handle), batch, target_day, run)
                nulls.update(target_nulls(items, target_day))
    return nulls


def record_incomplete(records: dict[str, dict], target_day, run, nulls: Counter) -> None:
    records[target_day.isoformat()] = {
        "run_init_utc": run.strftime("%Y-%m-%dT%H:%MZ"),
        "null_values_by_variable": dict(nulls),
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    INCOMPLETE_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = INCOMPLETE_PATH.with_suffix(".tmp")
    temporary.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(INCOMPLETE_PATH)


def missing_groups(rows: list[dict], folder, max_points: int) -> list[list[tuple[int, list[dict]]]]:
    planned = []
    current = []
    size = 0
    previous = None
    for index, batch in groups(rows, base.BATCH_SIZE):
        if (folder / f"batch_{index:03d}.json.gz").exists():
            continue
        if current and (index != previous + 1 or size + len(batch) > max_points):
            planned.append(current)
            current = []
            size = 0
        current.append((index, batch))
        size += len(batch)
        previous = index
    if current:
        planned.append(current)
    return planned


def build_post_request(rows: list[dict], run, api_key: str | None = None) -> urllib.request.Request:
    parts = urllib.parse.urlsplit(base.build_url(rows, run))
    if api_key:
        parts = parts._replace(netloc="customer-single-runs-api.open-meteo.com")
    endpoint = urllib.parse.urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))
    body = parts.query
    if api_key:
        body += "&" + urllib.parse.urlencode({"apikey": api_key})
    return urllib.request.Request(
        endpoint,
        data=body.encode("ascii"),
        headers={
            "Content-Type": "application/x-www-form-urlencoded",
            "User-Agent": "Guangdong-EMS-research/0.3",
        },
        method="POST",
    )


def save_legacy_batches(folder, batch_group: list[tuple[int, list[dict]]], items: list[dict]) -> int:
    cursor = 0
    written = 0
    for index, batch in batch_group:
        path = folder / f"batch_{index:03d}.json.gz"
        chunk = items[cursor : cursor + len(batch)]
        cursor += len(batch)
        if path.exists():
            continue
        temporary = path.with_suffix(".tmp")
        with gzip.open(temporary, "wt", encoding="utf-8") as handle:
            json.dump(chunk, handle, ensure_ascii=False, separators=(",", ":"))
        temporary.replace(path)
        written += 1
    if cursor != len(items):
        raise ValueError("Bulk response split does not match requested coordinates")
    return written


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--points-per-request", type=int, default=200)
    parser.add_argument("--max-new-requests", type=int, default=1)
    parser.add_argument("--min-interval-seconds", type=float, default=10)
    parser.add_argument("--max-rate-limit-wait-seconds", type=float, default=3900)
    parser.add_argument("--use-customer-api", action="store_true")
    parser.add_argument("--date", help="Process one target day for a bounded trial")
    parser.add_argument("--retry-unavailable-days", action="store_true")
    args = parser.parse_args()
    if (not base.BATCH_SIZE <= args.points_per_request <= 925
        or args.max_new_requests < 0
        or args.min_interval_seconds < 0
        or args.max_rate_limit_wait_seconds < 0):
        parser.error("Invalid request size, request budget, or wait duration")
    api_key = os.environ.get("OPEN_METEO_API_KEY") if args.use_customer_api else None
    if args.use_customer_api and not api_key:
        parser.error("OPEN_METEO_API_KEY must be set for the customer API")

    days = base.complete_target_days()
    if args.date:
        selected = base.date.fromisoformat(args.date)
        if selected not in days:
            parser.error(f"{selected} is not a complete target day")
        days = [selected]
    rows = base.load_grid()
    base.seed_existing_pilot()
    unavailable = load_unavailable_runs()
    incomplete = json.loads(INCOMPLETE_PATH.read_text(encoding="utf-8")) if INCOMPLETE_PATH.exists() else {}
    unavailable_this_run = []
    incomplete_this_run = []
    requests = 0
    written_batches = 0
    rate_events = []
    stopped = None
    last_started = None
    started = time.monotonic()
    complete_before = sum(base.day_complete(day) for day in base.complete_target_days())
    try:
        for target_day in days:
            folder, result, quality = base.day_paths(target_day)
            if result.exists() and quality.exists():
                continue
            folder.mkdir(parents=True, exist_ok=True)
            run = base.run_init_utc(target_day)
            run_label = run.strftime("%Y-%m-%dT%H:%MZ")
            day_label = target_day.isoformat()
            if (not args.retry_unavailable_days and
                unavailable.get(day_label, {}).get("run_init_utc") == run_label):
                continue
            cached_nulls = validate_existing_batches(rows, folder, target_day, run)
            if cached_nulls:
                record_incomplete(incomplete, target_day, run, cached_nulls)
                incomplete_this_run.append(day_label)
                print(f"Incomplete weather for {day_label}: {dict(cached_nulls)}; continuing", flush=True)
                continue
            if incomplete.get(day_label, {}).get("run_init_utc") == run_label:
                continue
            for batch_group in missing_groups(rows, folder, args.points_per_request):
                if requests >= args.max_new_requests:
                    stopped = "request_budget"
                    return
                if last_started is not None:
                    time.sleep(max(0, args.min_interval_seconds - (time.monotonic() - last_started)))
                last_started = time.monotonic()
                requested_rows = [row for _, batch in batch_group for row in batch]
                try:
                    payload = fetch(
                        build_post_request(requested_rows, run, api_key),
                        args.max_rate_limit_wait_seconds,
                        rate_events,
                    )
                except RateLimited as error:
                    stopped = f"rate_limited_{error.scope}"
                    print(f"Paused at {target_day}: {error}", flush=True)
                    return
                except RunUnavailable as error:
                    unavailable[day_label] = {
                        "run_init_utc": run_label,
                        "reason": str(error),
                        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
                    }
                    save_unavailable_runs(unavailable)
                    unavailable_this_run.append(day_label)
                    print(f"Unavailable run for {day_label} ({run_label}); continuing", flush=True)
                    break
                items = base.validate(payload, requested_rows, target_day, run)
                written_batches += save_legacy_batches(folder, batch_group, items)
                requests += 1
                print(
                    f"{target_day}: saved {len(requested_rows)} points in request {requests}",
                    flush=True,
                )
                fresh_nulls = target_nulls(items, target_day)
                if fresh_nulls:
                    record_incomplete(incomplete, target_day, run, fresh_nulls)
                    incomplete_this_run.append(day_label)
                    print(f"Incomplete weather for {day_label}: {dict(fresh_nulls)}; continuing", flush=True)
                    break
            else:
                base.assemble(target_day, rows, run)
                if not base.day_complete(target_day):
                    print(f"Quality failed for {day_label}: {base.day_quality_issues(target_day)}", flush=True)
                if day_label in unavailable:
                    del unavailable[day_label]
                    save_unavailable_runs(unavailable)
    except Exception as error:
        stopped = f"error_{type(error).__name__}: {error}"[:500]
        raise
    finally:
        base.write_progress(base.complete_target_days(), written_batches, rate_events, stopped)
        complete_after = sum(base.day_complete(day) for day in base.complete_target_days())
        base.OUTPUT.mkdir(parents=True, exist_ok=True)
        (base.OUTPUT / "bulk_download_progress.json").write_text(
            json.dumps({
                "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                "http_requests_this_run": requests,
                "legacy_batches_written_this_run": written_batches,
                "complete_days_this_run": complete_after - complete_before,
                "elapsed_seconds_this_run": round(time.monotonic() - started, 1),
                "points_per_request_limit": args.points_per_request,
                "unavailable_days_this_run": unavailable_this_run,
                "unavailable_days_total": sorted(unavailable),
                "incomplete_days_this_run": incomplete_this_run,
                "incomplete_days_total": sorted(incomplete),
                "stopped_reason": stopped,
            }, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
