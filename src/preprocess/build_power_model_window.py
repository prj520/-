from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.paths import POWER_PROCESSED, PROJECT_ROOT


CONFIG = PROJECT_ROOT / "configs" / "data_scope_v0.json"
SOURCE_CALENDAR = POWER_PROCESSED / "target_calendar_15min.csv.gz"
MODEL_WINDOW = POWER_PROCESSED / "model_window_v0"


def select_window(
    calendar: pd.DataFrame,
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date) + pd.Timedelta(hours=23, minutes=45)
    selected = calendar.loc[
        calendar["valid_time_local"].between(start, end, inclusive="both")
    ].copy()
    if selected.empty:
        raise ValueError("Configured model window does not overlap the target calendar")
    if selected["valid_time_local"].iloc[0] != start:
        raise ValueError("Model window does not start at 00:00 on the configured date")
    if selected["valid_time_local"].iloc[-1] != end:
        raise ValueError("Model window does not end at 23:45 on the configured date")
    expected = pd.date_range(start, end, freq="15min")
    if not np.array_equal(selected["valid_time_local"].to_numpy(), expected.to_numpy()):
        raise ValueError("Model window is not a continuous 15-minute calendar")
    return selected.reset_index(drop=True)


def daily_quality(calendar: pd.DataFrame) -> pd.DataFrame:
    work = calendar.assign(date=calendar["valid_time_local"].dt.date)
    daily = (
        work.groupby("date", sort=True)["target_status"]
        .value_counts()
        .unstack(fill_value=0)
        .reindex(columns=["observed", "target_null", "missing_row"], fill_value=0)
    )
    daily["complete_for_training"] = daily["observed"].eq(96)
    return daily.reset_index()


def build(config_path: Path = CONFIG) -> dict:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    calendar = pd.read_csv(
        SOURCE_CALENDAR,
        parse_dates=["valid_time_local", "weather_hour_local"],
    ).sort_values("valid_time_local")
    scoped = select_window(
        calendar,
        config["start_date_local"],
        config["end_date_local"],
    )
    daily = daily_quality(scoped)
    complete_days = int(daily["complete_for_training"].sum())
    if complete_days != config["expected_complete_days"]:
        raise ValueError(
            f"Expected {config['expected_complete_days']} complete days, got {complete_days}"
        )

    MODEL_WINDOW.mkdir(parents=True, exist_ok=True)
    scoped.to_csv(
        MODEL_WINDOW / "target_calendar_15min.csv.gz",
        index=False,
        date_format="%Y-%m-%dT%H:%M",
    )
    scoped.loc[scoped["target_status"].eq("observed")].to_csv(
        MODEL_WINDOW / "target_observed_15min.csv.gz",
        index=False,
        date_format="%Y-%m-%dT%H:%M",
    )
    daily.to_csv(
        MODEL_WINDOW / "daily_target_quality.csv",
        index=False,
        encoding="utf-8",
    )

    counts = scoped["target_status"].value_counts()
    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope_id": config["scope_id"],
        "start_date_local": config["start_date_local"],
        "end_date_local": config["end_date_local"],
        "calendar_days": len(daily),
        "calendar_15min_slots": len(scoped),
        "observed_labels": int(counts.get("observed", 0)),
        "target_null_slots": int(counts.get("target_null", 0)),
        "missing_row_slots": int(counts.get("missing_row", 0)),
        "missing_fraction": float((~scoped["target_status"].eq("observed")).mean()),
        "complete_training_days": complete_days,
        "excluded_source_period": {
            "start": calendar["valid_time_local"].min().isoformat(),
            "end": (pd.Timestamp(config["start_date_local"]) - pd.Timedelta(minutes=15)).isoformat(),
            "policy": "preserved in full source files; excluded only from model-window derivatives",
        },
        "imputation_performed": False,
    }
    (MODEL_WINDOW / "scope_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the fixed power-data model window")
    parser.add_argument("--config", type=Path, default=CONFIG)
    args = parser.parse_args()
    print(json.dumps(build(args.config), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
