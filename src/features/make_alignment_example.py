from __future__ import annotations

import pandas as pd

from src.preprocess.download_weather_pilot import OUTPUT


def main() -> None:
    target = pd.read_csv(OUTPUT / "target_15min_clean.csv")
    target["valid_time_local"] = pd.to_datetime(target["valid_time_local"])
    target["weather_hour_local"] = pd.to_datetime(target["weather_hour_local"])
    target = target.loc[target["valid_time_local"].dt.date.eq(pd.Timestamp("2026-07-02").date())]
    forecast = pd.read_csv(OUTPUT / "ecmwf_single_run_target_2026-07-02.csv.gz")
    forecast["valid_time_local"] = pd.to_datetime(forecast["valid_time_local"])
    point = forecast.loc[
        forecast["requested_latitude"].eq(23.0)
        & forecast["requested_longitude"].eq(113.25)
    ]
    if len(point) != 24:
        raise ValueError("Expected 24 forecast hours at review coordinate")
    joined = target.merge(
        point,
        left_on="weather_hour_local",
        right_on="valid_time_local",
        validate="many_to_one",
        suffixes=("_target", "_weather"),
    )
    if len(joined) != 96 or joined["target_renewable_power"].isna().any():
        raise ValueError("The day-ahead example did not align to 96 target quarters")
    columns = [
        "valid_time_local_target", "target_renewable_power",
        "weather_hour_local", "quarter_index", "grid_id",
        "requested_latitude", "requested_longitude", "run_init_utc",
        "lead_hours", "wind_speed_100m", "wind_direction_100m",
        "shortwave_radiation_instant", "cloud_cover", "temperature_2m",
    ]
    output = OUTPUT / "ecmwf_15min_alignment_example.csv"
    joined[columns].to_csv(output, index=False, encoding="utf-8-sig")
    print(f"alignment_rows={len(joined)} grid_id={point['grid_id'].iloc[0]}")
    print(joined[columns].head(5).to_string(index=False))


if __name__ == "__main__":
    main()
