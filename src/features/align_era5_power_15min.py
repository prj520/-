"""按北京时逐点对齐 ERA5 与省级 15 分钟出力，按格点分卷写入同一个 ZIP。"""

from __future__ import annotations

import codecs
import hashlib
import json
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as arrow_csv

from src.paths import ERA5_PROCESSED, GRID_ENVELOPE, PROJECT_ROOT
from src.preprocess.build_power_model_window import MODEL_WINDOW
from src.preprocess.download_weather_full import VARIABLES


TIME, HOUR = "valid_time_local", "weather_hour_local"
POWER, OBSERVED = "target_renewable_power", "target_renewable_power_observed"
TARGET_COLS = [TIME, HOUR, "quarter_index", OBSERVED, POWER, "is_imputed", "target_status", "gap_id"]
SITE_COLS = ["grid_id", "requested_latitude", "requested_longitude"]
WEATHER_COLS = [*SITE_COLS, *VARIABLES]
TARGET_SCHEMA = pa.schema([(column, pa.string()) for column in TARGET_COLS])
WEATHER_SCHEMA = pa.schema([(column, pa.string()) for column in WEATHER_COLS])
OUTPUT = ERA5_PROCESSED / "aligned_15min_v1"
ARCHIVE = "era5_power_15min_by_grid.zip"
PREVIEW = "preview_G0001_2025-05-28.csv"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_target():
    # 保留 CSV 原有数值文本，避免重排时间或改写浮点精度；原观测列与日历逐行核对。
    scope = read_json(MODEL_WINDOW / "scope_summary.json")
    policy = read_json(PROJECT_ROOT / "configs/power_real_imputation_clipped_v2.json")
    source = PROJECT_ROOT / policy["data_directory"] / "target_filled_median_15min.csv"
    options = dict(dtype=str, keep_default_na=False, encoding="utf-8-sig")
    target = pd.read_csv(source, usecols=TARGET_COLS, **options)[TARGET_COLS]
    calendar = pd.read_csv(MODEL_WINDOW / "target_calendar_15min.csv.gz", **options)
    expected = pd.date_range(scope["start_date_local"], scope["end_date_local"] + " 23:45", freq="15min")
    for column, values in [(TIME, expected.strftime("%Y-%m-%dT%H:%M")),
                           (HOUR, expected.floor("h").strftime("%Y-%m-%dT%H:%M")),
                           ("quarter_index", (expected.minute // 15).astype(str)),
                           (OBSERVED, calendar[POWER]), ("target_status", calendar["target_status"])]:
        np.testing.assert_array_equal(target[column], values)
    np.testing.assert_array_equal(target[TIME], calendar[TIME])
    known = target[OBSERVED].ne("")
    np.testing.assert_array_equal(target["is_imputed"], np.where(known, "False", "True"))
    np.testing.assert_array_equal(target.loc[known, POWER], target.loc[known, OBSERVED])
    if known.sum() != scope["observed_labels"] or not np.isfinite(target[POWER].astype(float)).all():
        raise ValueError("Unexpected power observations or missing representative values")
    return target, scope, source


def weather_blocks(quality, grid, hours):
    # 文件按格点、小时排列。检查每个格点的全时间轴，再按有效小时取建模窗口。
    source_times = pd.date_range(quality["date_start"], quality["date_end"] + " 23:00", freq="h")
    labels = source_times.strftime("%Y-%m-%dT%H:%M")
    positions = labels.get_indexer(hours)
    if (positions < 0).any() or len(grid) != quality["candidate_grid_points"] or not grid.grid_id.is_unique:
        raise ValueError("Unmatched weather hour or grid")
    source = ERA5_PROCESSED / "weather_hourly_long.csv.gz"
    with pd.read_csv(source, usecols=[TIME, *WEATHER_COLS], dtype=str, keep_default_na=False,
                     chunksize=len(labels)) as reader:
        for station, block in zip(grid.itertuples(index=False), reader, strict=True):
            np.testing.assert_array_equal(block[TIME], labels)
            if not block.grid_id.eq(station.grid_id).all():
                raise ValueError(f"Mixed or out-of-order grid ID at {station.grid_id}")
            for column, value in zip(SITE_COLS[1:], (station.latitude, station.longitude)):
                if not block[column].astype(float).eq(value).all():
                    raise ValueError(f"Wrong coordinates at {station.grid_id}")
            selected = block.iloc[positions][WEATHER_COLS]
            if not np.isfinite(selected[list(VARIABLES)].to_numpy(dtype=float)).all():
                raise ValueError(f"Weather missing at {station.grid_id}")
            yield station.grid_id, pa.Table.from_pandas(selected, schema=WEATHER_SCHEMA, preserve_index=False)


def encode_csv(table):
    # 时间标签、标记和源数值均按文本无损导出；BOM 方便 Excel 打开。
    sink = pa.BufferOutputStream()
    arrow_csv.write_csv(table, sink, write_options=arrow_csv.WriteOptions(quoting_style="none"))
    return codecs.BOM_UTF8 + sink.getvalue().to_pybytes()


def write_and_check(directory, target, quality, grid):
    # 用时间键匹配小时，不依赖行号推断时间；四个季度点共用该格点同一个小时值。
    base = pa.Table.from_pandas(target, schema=TARGET_SCHEMA, preserve_index=False)
    hours = pd.Index(target[HOUR].drop_duplicates())
    quarter_to_hour = pa.array(hours.get_indexer(target[HOUR]))
    archive = directory / ARCHIVE
    with ZipFile(archive, "x", compression=ZIP_DEFLATED, compresslevel=1) as out:
        for number, (station, hourly) in enumerate(weather_blocks(quality, grid, hours), 1):
            weather = hourly.take(quarter_to_hour)
            aligned = pa.table(dict(zip(base.column_names + weather.column_names, base.columns + weather.columns)))
            out.writestr(f"{station}.csv", encode_csv(aligned))
            if number == 1:
                (directory / PREVIEW).write_bytes(encode_csv(aligned.slice(0, 96)))
            if number % 100 == 0:
                print(f"Exported {number}/{len(grid)} grids", flush=True)

    # 从成品解压读回；逐列对照同一份出力，并对四个分钟位置分别核验原始小时天气。
    options = arrow_csv.ConvertOptions(column_types={c: pa.string() for c in [*TARGET_COLS, *WEATHER_COLS]})
    offsets = [pa.array(np.arange(q, len(target), 4)) for q in range(4)]
    with ZipFile(archive) as saved:
        if saved.namelist() != [f"{station}.csv" for station in grid.grid_id]:
            raise ValueError("Unexpected grid CSV inventory")
        for number, (station, hourly) in enumerate(weather_blocks(quality, grid, hours), 1):
            decoded = arrow_csv.read_csv(pa.BufferReader(saved.read(f"{station}.csv")), convert_options=options)
            if not decoded.select(TARGET_COLS).equals(base):
                raise ValueError(f"Target rows shifted or changed at {station}")
            weather = decoded.select(WEATHER_COLS)
            if any(not weather.take(offset).equals(hourly) for offset in offsets):
                raise ValueError(f"Weather differs from the source hour at {station}")
            if number == 1:
                preview = arrow_csv.read_csv(directory / PREVIEW, convert_options=options)
                if not preview.equals(decoded.slice(0, 96)):
                    raise ValueError("Day preview differs from the exported grid")
            if number % 100 == 0:
                print(f"Verified {number}/{len(grid)} grids", flush=True)


def main():
    # 质检通过后统一发布目录，遇到中断只清理本次临时目录，避免把部分文件当成全量结果。
    if OUTPUT.exists():
        raise FileExistsError(f"Output directory already exists: {OUTPUT}")
    target, scope, power_source = load_target()
    quality = read_json(ERA5_PROCESSED / "quality_summary.json")
    if quality["timezone"] != "Asia/Shanghai" or quality["variables"] != list(VARIABLES):
        raise ValueError("Weather timezone or variables differ from the registered source")
    if hashlib.sha256(GRID_ENVELOPE.read_bytes()).hexdigest() != quality["grid_sha256"]:
        raise ValueError("Candidate grid differs from the downloaded weather grid")
    grid = pd.read_csv(GRID_ENVELOPE)
    with tempfile.TemporaryDirectory(prefix="era5_alignment_", dir=ERA5_PROCESSED) as temporary:
        stage = Path(temporary) / OUTPUT.name
        stage.mkdir()
        write_and_check(stage, target, quality, grid)
        summary = {
            "timezone": quality["timezone"], "target_source": power_source.relative_to(PROJECT_ROOT).as_posix(),
            "weather_source": "data_processed/weather_era5/weather_hourly_long.csv.gz",
            "weather_native_resolution": "1h", "alignment": "Use ERA5 at floor(local target time, 1h) for each grid.",
            "date_start": scope["start_date_local"], "date_end": scope["end_date_local"],
            "days": len(target) // 96, "quarters_per_day": 96, "distinct_power_timestamps": len(target),
            "observed_slots": int(target[OBSERVED].ne("").sum()), "imputed_slots": int(target[OBSERVED].eq("").sum()),
            "grid_count": len(grid), "grid_quarter_rows": len(grid) * len(target), "weather_variables": list(VARIABLES),
            "weather_units": quality["units"], "archive_bytes": (stage / ARCHIVE).stat().st_size,
            "full_csv_readback_matches_source_targets_and_weather": True,
        }
        (stage / "quality_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        stage.rename(OUTPUT)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
