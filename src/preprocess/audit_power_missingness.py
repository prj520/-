from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from src.paths import DOCS, ERA5_PROCESSED, FIGURES, POWER_PROCESSED
from src.preprocess.build_power_model_window import MODEL_WINDOW, build as build_model_window


CALENDAR = MODEL_WINDOW / "target_calendar_15min.csv.gz"
DAILY_OUTPUT = POWER_PROCESSED / "daily_missingness_audit.csv"
GAP_OUTPUT = POWER_PROCESSED / "missing_gap_inventory.csv"
MONTHLY_OUTPUT = POWER_PROCESSED / "monthly_target_completeness.csv"
SUMMARY_OUTPUT = POWER_PROCESSED / "missingness_audit_summary.json"
FIGURE_OUTPUT = FIGURES / "power_missingness_audit.png"
REPORT_OUTPUT = DOCS / "data" / "power_missingness_audit.md"

VALID_STATUSES = {"observed", "target_null", "missing_row"}


def load_calendar(path: Path = CALENDAR) -> pd.DataFrame:
    frame = pd.read_csv(path, parse_dates=["valid_time_local", "weather_hour_local"])
    frame = frame.sort_values("valid_time_local").reset_index(drop=True)
    if frame.empty:
        raise ValueError("Target calendar is empty")
    if frame["valid_time_local"].duplicated().any():
        raise ValueError("Target calendar contains duplicate timestamps")
    expected = pd.date_range(
        frame["valid_time_local"].iloc[0],
        frame["valid_time_local"].iloc[-1],
        freq="15min",
    )
    if not np.array_equal(frame["valid_time_local"].to_numpy(), expected.to_numpy()):
        raise ValueError("Target calendar is not a continuous 15-minute timeline")
    statuses = set(frame["target_status"].dropna().unique())
    if not statuses.issubset(VALID_STATUSES):
        raise ValueError(f"Unexpected target statuses: {sorted(statuses - VALID_STATUSES)}")
    observed = frame["target_status"].eq("observed")
    if frame.loc[observed, "target_renewable_power"].isna().any():
        raise ValueError("Observed target rows contain null values")
    if frame.loc[~observed, "target_renewable_power"].notna().any():
        raise ValueError("Missing target rows unexpectedly contain values")
    return frame


def gap_class(slot_count: int) -> str:
    if slot_count == 1:
        return "single_15min_point"
    if slot_count <= 4:
        return "up_to_1_hour"
    if slot_count <= 48:
        return "up_to_half_day"
    if slot_count <= 96:
        return "up_to_1_day"
    if slot_count <= 384:
        return "2_to_4_days"
    return "longer_than_4_days"


def primary_handling(slot_count: int) -> str:
    if slot_count <= 4:
        return "benchmark_short_gap_methods_before_imputation"
    if slot_count <= 96:
        return "benchmark_model_based_methods_keep_separate_from_observed"
    if slot_count <= 384:
        return "sensitivity_only_keep_separate_from_observed"
    return "leave_missing_exclude_from_supervised_loss"


def build_gap_inventory(calendar: pd.DataFrame) -> pd.DataFrame:
    missing = ~calendar["target_status"].eq("observed")
    group = missing.ne(missing.shift(fill_value=False)).cumsum()
    rows: list[dict] = []
    for _, chunk in calendar.loc[missing].groupby(group.loc[missing], sort=True):
        start = chunk["valid_time_local"].iloc[0]
        end = chunk["valid_time_local"].iloc[-1]
        statuses = chunk["target_status"].value_counts()
        if len(statuses) == 1:
            source_pattern = str(statuses.index[0])
        else:
            source_pattern = "mixed"
        slot_count = len(chunk)
        rows.append(
            {
                "start_time": start,
                "end_time": end,
                "missing_slots_15min": slot_count,
                "duration_hours": slot_count / 4,
                "duration_days": slot_count / 96,
                "missing_row_slots": int(statuses.get("missing_row", 0)),
                "target_null_slots": int(statuses.get("target_null", 0)),
                "source_pattern": source_pattern,
                "gap_class": gap_class(slot_count),
                "previous_observed_time": start - pd.Timedelta(minutes=15)
                if start > calendar["valid_time_local"].iloc[0]
                else pd.NaT,
                "next_observed_time": end + pd.Timedelta(minutes=15)
                if end < calendar["valid_time_local"].iloc[-1]
                else pd.NaT,
                "primary_handling": primary_handling(slot_count),
            }
        )
    result = pd.DataFrame(rows)
    result.insert(0, "gap_id", [f"G{index:03d}" for index in range(1, len(result) + 1)])
    return result


def build_daily_audit(calendar: pd.DataFrame) -> pd.DataFrame:
    work = calendar.assign(date=calendar["valid_time_local"].dt.normalize())
    daily = (
        work.groupby("date", sort=True)["target_status"]
        .value_counts()
        .unstack(fill_value=0)
        .reindex(columns=["observed", "target_null", "missing_row"], fill_value=0)
        .reset_index()
    )
    conditions = [
        daily["observed"].eq(96),
        daily["missing_row"].eq(96),
        daily["target_null"].eq(96),
    ]
    daily["day_status"] = np.select(
        conditions,
        ["complete", "absent_day", "all_target_null_day"],
        default="partial_day",
    )
    daily["observed_fraction"] = daily["observed"] / 96
    return daily


def build_monthly_audit(calendar: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    work = calendar.assign(month=calendar["valid_time_local"].dt.to_period("M").astype(str))
    monthly = (
        work.groupby("month", sort=True)["target_status"]
        .value_counts()
        .unstack(fill_value=0)
        .reindex(columns=["observed", "target_null", "missing_row"], fill_value=0)
        .reset_index()
    )
    monthly["expected_slots"] = monthly[["observed", "target_null", "missing_row"]].sum(axis=1)
    monthly["observed_fraction"] = monthly["observed"] / monthly["expected_slots"]
    daily_work = daily.assign(month=daily["date"].dt.to_period("M").astype(str))
    day_counts = daily_work.groupby("month")["day_status"].value_counts().unstack(fill_value=0)
    monthly = monthly.merge(day_counts, on="month", how="left")
    for column in ("complete", "absent_day", "all_target_null_day", "partial_day"):
        if column not in monthly:
            monthly[column] = 0
    return monthly


def make_figure(daily: pd.DataFrame, monthly: pd.DataFrame, gaps: pd.DataFrame) -> None:
    FIGURE_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    colors = {
        "complete": "#14866D",
        "absent_day": "#D95F59",
        "all_target_null_day": "#E6A23C",
        "partial_day": "#6B7280",
    }
    figure = plt.figure(figsize=(14, 9), constrained_layout=True)
    grid = figure.add_gridspec(3, 1, height_ratios=[1.0, 2.2, 2.7])

    axis_timeline = figure.add_subplot(grid[0])
    for status, subset in daily.groupby("day_status"):
        axis_timeline.scatter(
            subset["date"],
            np.zeros(len(subset)),
            marker="s",
            s=18,
            color=colors[status],
            linewidths=0,
        )
    axis_timeline.set_ylim(-0.4, 0.4)
    axis_timeline.set_yticks([])
    axis_timeline.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    axis_timeline.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    axis_timeline.set_title("Daily target availability (one marker per calendar day)", loc="left")
    axis_timeline.grid(axis="x", alpha=0.2)
    axis_timeline.legend(
        handles=[Patch(color=color, label=status) for status, color in colors.items()],
        frameon=False,
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.30),
    )

    axis_monthly = figure.add_subplot(grid[1])
    x = np.arange(len(monthly))
    axis_monthly.bar(x, monthly["observed_fraction"] * 100, color="#2F6B8A")
    axis_monthly.axhline(100, color="#30343B", linewidth=0.8)
    axis_monthly.set_xticks(x)
    axis_monthly.set_xticklabels(monthly["month"], rotation=45, ha="right")
    axis_monthly.set_ylim(0, 105)
    axis_monthly.set_ylabel("Observed target slots (%)")
    axis_monthly.set_title("Monthly target completeness", loc="left")
    axis_monthly.grid(axis="y", alpha=0.25)

    axis_gaps = figure.add_subplot(grid[2])
    ordered = gaps.sort_values(["duration_days", "gap_id"], ascending=[True, True])
    labels = [
        f"{row.gap_id}  {row.start_time:%Y-%m-%d} to {row.end_time:%Y-%m-%d}"
        for row in ordered.itertuples()
    ]
    bar_colors = [
        "#D95F59" if value > 4 else "#E6A23C"
        for value in ordered["duration_days"]
    ]
    axis_gaps.barh(labels, ordered["duration_days"], color=bar_colors)
    for index, value in enumerate(ordered["duration_days"]):
        axis_gaps.text(value * 1.04, index, f"{value:g} d", va="center", fontsize=9)
    axis_gaps.set_xscale("log")
    axis_gaps.set_xlim(0.93, max(ordered["duration_days"].max() * 1.18, 1.5))
    axis_gaps.set_xlabel("Gap duration in days (log scale)")
    axis_gaps.set_title("Continuous target gaps", loc="left")
    axis_gaps.grid(axis="x", alpha=0.25)

    figure.suptitle(
        "Guangdong renewable-power target missingness audit: model window",
        fontsize=16,
    )
    figure.savefig(FIGURE_OUTPUT, dpi=180, bbox_inches="tight")
    plt.close(figure)


def build_summary(
    calendar: pd.DataFrame,
    daily: pd.DataFrame,
    gaps: pd.DataFrame,
) -> dict:
    counts = calendar["target_status"].value_counts()
    daily_counts = daily["day_status"].value_counts()
    weather_quality_path = ERA5_PROCESSED / "quality_summary.json"
    weather_quality = None
    if weather_quality_path.exists():
        weather = json.loads(weather_quality_path.read_text(encoding="utf-8"))
        weather_quality = {
            "candidate_grid_points": weather.get("candidate_grid_points"),
            "hourly_rows": weather.get("hourly_rows"),
            "variables": weather.get("variables"),
            "null_values_by_variable": weather.get("null_values_by_variable"),
            "interpretation": weather.get("interpretation"),
        }
    missing_slots = int((~calendar["target_status"].eq("observed")).sum())
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "audit_scope": "model_window_v0 diagnosis only; no target values were imputed or overwritten",
        "calendar_start": calendar["valid_time_local"].min().isoformat(),
        "calendar_end": calendar["valid_time_local"].max().isoformat(),
        "expected_15min_slots": len(calendar),
        "observed_15min_slots": int(counts.get("observed", 0)),
        "missing_15min_slots": missing_slots,
        "missing_fraction": missing_slots / len(calendar),
        "target_null_slots": int(counts.get("target_null", 0)),
        "missing_row_slots": int(counts.get("missing_row", 0)),
        "calendar_days": len(daily),
        "complete_days": int(daily_counts.get("complete", 0)),
        "absent_days": int(daily_counts.get("absent_day", 0)),
        "all_target_null_days": int(daily_counts.get("all_target_null_day", 0)),
        "partial_days": int(daily_counts.get("partial_day", 0)),
        "continuous_gap_count": len(gaps),
        "largest_gap_days": float(gaps["duration_days"].max()),
        "isolated_15min_gap_count": int(gaps["missing_slots_15min"].eq(1).sum()),
        "era5_quality_context": weather_quality,
    }


def markdown_gap_table(gaps: pd.DataFrame) -> list[str]:
    lines = [
        "| Gap | Start | End | Days | Pattern | Primary handling |",
        "|---|---|---|---:|---|---|",
    ]
    for row in gaps.itertuples():
        lines.append(
            f"| {row.gap_id} | {row.start_time:%Y-%m-%d %H:%M} | "
            f"{row.end_time:%Y-%m-%d %H:%M} | {row.duration_days:g} | "
            f"{row.source_pattern} | `{row.primary_handling}` |"
        )
    return lines


def write_report(summary: dict, gaps: pd.DataFrame) -> None:
    REPORT_OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    missing_pct = summary["missing_fraction"] * 100
    lines = [
        "# 广东新能源合计出力缺失数据审计（建模时间窗）",
        "",
        "> 建模时间窗从2025-05-28开始。本报告只诊断缺失情况；全量源数据仍保留，没有插补出力，也没有启动模型训练。",
        "",
        "## 结论摘要",
        "",
        f"- 完整时间轴为 `{summary['calendar_start']}` 至 `{summary['calendar_end']}`，共 "
        f"{summary['expected_15min_slots']:,} 个15分钟时刻、{summary['calendar_days']}个自然日。",
        f"- 真实观测为 {summary['observed_15min_slots']:,} 点，缺失为 "
        f"{summary['missing_15min_slots']:,} 点，缺失率 {missing_pct:.2f}%。",
        f"- 完整日 {summary['complete_days']} 天；整日无记录 {summary['absent_days']} 天；"
        f"整日有行但目标全空 {summary['all_target_null_days']} 天。",
        f"- 缺失组成 {summary['continuous_gap_count']} 个连续缺口，最长 "
        f"{summary['largest_gap_days']:g} 天。",
        f"- 单个15分钟孤立缺点共有 {summary['isolated_15min_gap_count']} 个。当前数据没有线性插值最适合的孤立缺点。",
        "",
        "## 连续缺口清单",
        "",
        *markdown_gap_table(gaps),
        "",
        "## 如何理解“不删除”",
        "",
        "- 保留完整15分钟时间轴，否则长缺口两侧会被错误拼接成相邻样本。",
        "- 原始观测列必须保持原样；以后若做插补，应另建插补列和 `is_imputed` 标记。",
        "- 缺失目标可以不进入监督学习损失函数，这不等于删除时间戳。",
        "- 测试指标只能在真实观测标签上计算，不能把插补值当作真实答案。",
        "",
        "## 本批数据的处理边界",
        "",
        "- 1天缺口可以进入后续人工遮挡验证，比较季节中位数、状态空间/Kalman、MICE和天气驱动模型。",
        "- 2至4天缺口只适合敏感性分析；插补结果必须与真实观测分开。",
        "- 原全量数据中的99天缺口已通过时间窗选择排除，而不是通过插补伪造。",
        "- 当前时间窗内最长缺口为4天，只适合在人工遮挡验证后决定是否进入敏感性分析。",
        "- ERA5质量摘要显示925个候选点、8个逐小时变量均无空值；小时到15分钟属于时间尺度对齐，不是缺失值修复。",
        "- 尚未下载的ECMWF日期属于数据获取未完成，不能按气象缺失值直接插补。",
        "",
        "## 下一阶段建议（尚未执行）",
        "",
        "1. 在完整观测日上人工制造15分钟、1小时、半天、1天和3天缺口。",
        "2. 在同一批遮挡样本上比较简单插值、季节基线、Kalman、MICE及天气驱动模型。",
        "3. 按MAE、RMSE、日能量偏差、爬坡误差和边界连续性选择分层规则。",
        "4. 先按日期切分训练、验证和测试，再拟合任何插补器，防止未来信息泄漏。",
        "",
        "## 产物",
        "",
        "- `data_processed/power/model_window_v0/`：从2025-05-28开始的建模数据副本。",
        "- `data_processed/power/daily_missingness_audit.csv`：逐日状态。",
        "- `data_processed/power/missing_gap_inventory.csv`：连续缺口明细。",
        "- `data_processed/power/monthly_target_completeness.csv`：逐月完整率。",
        "- `data_processed/power/missingness_audit_summary.json`：机器可读汇总。",
        "- `outputs/figures/power_missingness_audit.png`：缺失时间轴与缺口图。",
        "",
        "## 方法参考",
        "",
        "- Zhong, Wu and Pei (2024), *Wind power generation prediction during the COVID-19 epidemic based on novel hybrid deep learning techniques*, DOI: https://doi.org/10.1016/j.renene.2023.119863",
        "- Tawn, Browell and Dinwoodie (2020), *Missing data in wind farm time series: properties and effect on forecasts*, DOI: https://doi.org/10.1016/j.epsr.2020.106640",
        "- Mantuano et al. (2025), *Data imputation methods for intermittent renewable energy sources*, DOI: https://doi.org/10.1016/j.enconman.2025.119857",
    ]
    REPORT_OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run() -> dict:
    build_model_window()
    calendar = load_calendar()
    daily = build_daily_audit(calendar)
    gaps = build_gap_inventory(calendar)
    monthly = build_monthly_audit(calendar, daily)
    summary = build_summary(calendar, daily, gaps)

    POWER_PROCESSED.mkdir(parents=True, exist_ok=True)
    daily.to_csv(DAILY_OUTPUT, index=False, date_format="%Y-%m-%d", encoding="utf-8-sig")
    gaps.to_csv(GAP_OUTPUT, index=False, date_format="%Y-%m-%dT%H:%M", encoding="utf-8-sig")
    monthly.to_csv(MONTHLY_OUTPUT, index=False, encoding="utf-8-sig")
    SUMMARY_OUTPUT.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    make_figure(daily, monthly, gaps)
    write_report(summary, gaps)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit target missingness without imputation")
    parser.parse_args()
    print(json.dumps(run(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
