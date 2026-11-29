"""全量观测重新比较七方法：原32个人工缺口不变，包含之前的留出日期。

运行：.venv-imputation/Scripts/python.exe -u -m src.evaluation.run_power_full_imputation_validation --stage compare
阅读顺序：prepare_full（全量输入）-> compare_full（先补后评分）-> audit_full（读回核验）。
"""

from __future__ import annotations

# 一、配置和溯源工具；沿用旧版评分，但不运行旧版选窗或局部插补入口。
import argparse
import json
import platform
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from src.paths import PROJECT_ROOT
from src.evaluation.run_power_imputation_validation import TIME, TARGET, json_hash, save_json, score_imputation, sha256
from src.evaluation.run_power_mice_validation import (
    LABELS, export_result, load_extension_config, tree_hashes, verify_frozen_inputs,
)
from src.preprocess.power_imputation_methods import ImputationResult
from src.preprocess.power_mice_methods import MICE_LABELS
from src.preprocess.power_full_imputation_methods import check_full_case, full_impute_case

# 二、新产物只落到full_v2目录，不改原32个样本或前两轮结果。
DEFAULT_CONFIG = PROJECT_ROOT / "configs/power_imputation_full_v2.json"
SCORES = ["mae", "rmse", "nmae_visible_pct", "abs_integral_bias_pct", "ramp_mae",
          "boundary_mae", "coverage90", "width90", "crps", "sample_negative_fraction"]
CODE_FILES = ["src/preprocess/power_full_imputation_methods.py", "src/preprocess/power_imputation_methods.py",
              "src/preprocess/power_mice_methods.py", "src/evaluation/run_power_full_imputation_validation.py"]


def load_full_config(path):
    # 1. 明确本轮是用户要求的全部日期，不再排除原留出期，也不更改冻结配置。
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if config["base_config"] != "configs/power_imputation_validation_v0.json" or config["mice_config"] != "configs/power_imputation_mice_v1.json":
        raise ValueError("Expected the original frozen protocols")
    base, mice = load_extension_config(PROJECT_ROOT / config["mice_config"])
    expected = {
        "fit_scope": "all_observed_2025-05-28_to_2026-08-30_except_current_artificial_gap",
        "include_previous_holdout": True, "methods": list(LABELS), "reuse_original_method_seeds": True,
        "n_imputations": 100, "features": "v0_calendar_with_original_case_midpoint_and_14_day_numeric_scale",
        "natural_missing_policy": "retain_nan_exclude_from_fitting_and_output",
        "masking_policy": "one_original_case_at_a_time", "weather_allowed": False,
        "real_gap_filling_allowed": False, "point_estimate": "sample_median",
        "interval_probability": 0.9, "ranking_metric": "case_mean_mae",
    }
    for key, value in expected.items():
        if config[key] != value:
            raise ValueError(f"Unexpected full-data protocol setting: {key}")
    # 2. 为防覆盖，样本和输出路径固定为新的独立目录。
    if config["sample_directory"] != "data_processed/power/imputation_validation_full_v2" or config["output_directory"] != "outputs/imputation_validation/full_v2_20261017":
        raise ValueError("Full-data artifacts must use their isolated registered directories")
    return base, mice, config


def scope_snapshot(base, mice):
    # 同时保护原始数据、原32个窗口/答案、v0输出及MICE扩展输出；代码版本另记。
    manifest, calendar, frozen = verify_frozen_inputs(base)
    frozen["mice_output_hashes"] = tree_hashes(PROJECT_ROOT / mice["output_directory"])
    frozen["mice_config_sha256"] = json_hash(mice)
    return manifest, calendar, frozen


def build_full_input(calendar, case):
    # 1. 不读取答案文件：只按原清单的起止时间定位待隐藏区。
    times = pd.DatetimeIndex(calendar[TIME])
    values = calendar[TARGET].to_numpy(dtype=float).copy()
    natural = np.isnan(values)
    artificial = np.asarray((times >= pd.Timestamp(case["start"])) & (times <= pd.Timestamp(case["end"])))
    if int(artificial.sum()) != int(case["gap_days"])*96 or np.any(artificial & natural):
        raise ValueError("Frozen artificial interval is not an observed complete block")
    # 2. 先遮挡再返回给任何模型。其他案例的原已观测值在当前案例仍可见。
    # 这是32次独立留块验证，不是一次把80天全部遮掉的联合缺失任务。
    values[artificial] = np.nan
    check_full_case(times, values, artificial, natural)
    return pd.DataFrame({TIME: times, "input_power": values,
                         "artificial_mask": artificial, "natural_mask": natural})


def prepare_full(base, mice, config):
    # 1. 先验证冻结材料，保留原cases.csv逐字节副本；不调用任何随机选窗逻辑。
    manifest, calendar, frozen = scope_snapshot(base, mice)
    samples = PROJECT_ROOT / config["sample_directory"]
    output = PROJECT_ROOT / config["output_directory"]
    output.mkdir(parents=True, exist_ok=True)
    samples.mkdir(parents=True, exist_ok=True)
    (samples / "inputs").mkdir(exist_ok=True)
    snapshot_path = output / "config_snapshot.json"
    if snapshot_path.exists() and json.loads(snapshot_path.read_text(encoding="utf-8")) != config:
        raise ValueError("Existing full-data output belongs to a different configuration")
    save_json(snapshot_path, config)
    metadata_path = samples / "sample_metadata.json"
    if metadata_path.exists():
        # 1.1 已有输入只核对，不重新压缩生成不同字节；适合中断后续跑。
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata["config_sha256"] != json_hash(config) or metadata["frozen_artifacts"] != frozen:
            raise ValueError("Full-data input registration or protected artifacts changed")
        for name, digest in metadata["input_hashes"].items():
            if sha256(samples / name) != digest:
                raise ValueError(f"A full-data input changed: {name}")
        return manifest, calendar, metadata
    # 2. 逐例生成44,160行全量遮挡输入；真实NaN始终保留，答案仍只在原目录。
    original_cases = PROJECT_ROOT / base["sample_directory"] / "cases.csv"
    (samples / "cases.csv").write_bytes(original_cases.read_bytes())
    scope_rows = []
    for case in manifest.to_dict("records"):
        frame = build_full_input(calendar, case)
        frame.to_csv(samples / "inputs" / f"{case['case_id']}.csv.gz", index=False, date_format="%Y-%m-%dT%H:%M")
        scope_rows.append({"case_id": case["case_id"], "fit_start": str(frame[TIME].iloc[0]),
            "fit_end": str(frame[TIME].iloc[-1]), "calendar_slots": len(frame),
            "natural_missing_slots": int(frame.natural_mask.sum()),
            "artificial_missing_slots": int(frame.artificial_mask.sum()),
            "visible_observations": int(frame.input_power.notna().sum()),
            "original_holdout_dates_included": True})
    # 3. 登记所有输入指纹及来源；旧数据和旧结果只读保护，新结果可复现续跑。
    pd.DataFrame(scope_rows).to_csv(samples / "case_scope.csv", index=False, encoding="utf-8-sig")
    hashes = {str(p.relative_to(samples)): sha256(p) for p in sorted(samples.rglob("*")) if p.is_file()}
    metadata = {"run_id": config["run_id"], "config_sha256": json_hash(config),
                "frozen_artifacts": frozen, "input_hashes": hashes,
                "calendar_slots": len(calendar), "source_observed_slots": int(calendar[TARGET].notna().sum()),
                "real_missing_slots": int(calendar[TARGET].isna().sum()), "cases": len(manifest),
                "include_previous_holdout": True, "independent_forecast_holdout_preserved_for_this_run": False,
                "real_gaps_filled": False}
    save_json(metadata_path, metadata)
    save_json(output / "frozen_artifacts.json", frozen)
    return manifest, calendar, metadata


def method_seed(index, method, base, mice):
    # 使用与原局部实验逐案例逐方法相同的种子，不因七方法重排而改变随机序列。
    return (base["seed"] + index*100 + base["methods"].index(method) if method in base["methods"]
            else mice["seed"] + index*10 + mice["methods"].index(method))


def write_execution(output, completed, status):
    # 执行表描述正式224次比较；明确全日期已纳入，不把原留出期继续叫未使用。
    rows = [["1", "固定原32个缺口与答案", "不重新抽样，7,680个遮挡点", "完成"],
            ["2", "建立全时段输入", "2025-05-28至2026-08-30；44,160行", "完成"],
            ["3", "全量重跑七方法", "每案例独立拟合，四概率方法各100份", f"{completed}/32案例；{status}"],
            ["4", "评分与局部结果对照", "224组评估；MAE、区间、CRPS、爬坡", status],
            ["5", "读回审计", "输入/答案/指标/供体/旧文件指纹", status],
            ["6", "真实缺口填补", "1,632个自然NaN保留；不输出其补全值", "不执行"]]
    pd.DataFrame(rows, columns=["步骤", "执行内容", "验收标准", "状态"]).to_csv(output / "execution_table.csv", index=False, encoding="utf-8-sig")
    text = "# 全量重比较执行表\n\n全量包含原留出期日期，本轮不是独立日前预测测试。\n\n"
    text += "| 步骤 | 执行内容 | 验收标准 | 状态 |\n|---|---|---|---|\n"
    text += "\n".join("| " + " | ".join(row) + " |" for row in rows) + "\n"
    (output / "执行表.md").write_text(text, encoding="utf-8")


def evaluate_result(truth, result, inputs):
    # 所有全量方法使用同一全量可见均值作归一化分母；旧局部nMAE不能直接比较。
    mask = inputs.artificial_mask.to_numpy(dtype=bool)
    missing = np.flatnonzero(mask)
    score = score_imputation(truth, result, float(inputs.input_power.dropna().abs().mean()),
                             inputs.input_power.iloc[missing[0]-1], inputs.input_power.iloc[missing[-1]+1])
    score["nmae_visible_pct"] = score.pop("nmae_context_pct")
    return score


def run_or_resume_method(output, input_path, case, index, method, inputs, base, mice, config):
    # 1. 缓存绑定输入、配置和当前代码内容；不接受改过代码后偷偷沿用旧抽样。
    fingerprint = json_hash({"input_sha256": sha256(input_path), "config": config,
        "base": base, "mice": mice, "code": {p: sha256(PROJECT_ROOT / p) for p in CODE_FILES}})
    checkpoint = output / "checkpoints" / f"{case['case_id']}_{method}.npz"
    diagnostic = output / "diagnostics" / f"{case['case_id']}_{method}.json"
    if checkpoint.exists():
        with np.load(checkpoint, allow_pickle=False) as cached:
            if str(cached["fingerprint"]) != fingerprint:
                raise ValueError("Checkpoint does not match the registered input/config/code")
            samples = cached["samples"].copy()
            result = ImputationResult(cached["point"].copy(), samples if samples.size else None,
                                       json.loads(diagnostic.read_text(encoding="utf-8")))
            return result, float(cached["elapsed_seconds"]), True
    # 2. 每个方法只得到全量遮挡输入。这里还没有读本案例的答案文件。
    started = time.perf_counter()
    result = full_impute_case(method, pd.DatetimeIndex(inputs[TIME]), inputs.input_power.to_numpy(),
        inputs.artificial_mask.to_numpy(dtype=bool), inputs.natural_mask.to_numpy(dtype=bool),
        base, mice, method_seed(index, method, base, mice))
    duration = time.perf_counter()-started
    result.diagnostics = {**(result.diagnostics or {}), "fingerprint": fingerprint,
                          "seed": method_seed(index, method, base, mice), "fit_scope": config["fit_scope"]}
    # 3. 所有缓存只含人工缺口估计；没有为真实缺失提供完整数据集输出。
    save_json(diagnostic, result.diagnostics)
    np.savez_compressed(checkpoint, fingerprint=fingerprint, point=result.point,
        samples=result.samples if result.samples is not None else np.empty((0, 0)), elapsed_seconds=duration)
    if result.samples is not None:
        export_result(output, case["case_id"], method, inputs.loc[inputs.artificial_mask, TIME], result)
    return result, duration, False


def audit_full(base, mice, config):
    # 1. 从磁盘重新读全量输入与输出，逐组重算；不只相信训练时的内存结果。
    manifest, calendar, metadata = prepare_full(base, mice, config)
    output, samples = PROJECT_ROOT / config["output_directory"], PROJECT_ROOT / config["sample_directory"]
    old_samples = PROJECT_ROOT / base["sample_directory"]
    predictions = pd.read_csv(output / "predictions.csv", parse_dates=[TIME], float_precision="round_trip")
    metrics = pd.read_csv(output / "case_metrics.csv")
    expected = {(case, method) for case in manifest.case_id for method in config["methods"]}
    if len(metrics) != 224 or set(zip(metrics.case_id, metrics.method)) != expected:
        raise ValueError("Incomplete or duplicate metrics")
    if len(predictions) != 53760 or predictions.duplicated(["case_id", "method", TIME]).any() or set(zip(predictions.case_id, predictions.method)) != expected:
        raise ValueError("Incomplete or duplicate predictions")
    seen, probability_files = set(), 0
    for case in manifest.to_dict("records"):
        # 2. 全量输入必须等于按原清单重新遮挡的源表；这会同时检查自然NaN及已知值。
        inputs = pd.read_csv(samples / "inputs" / f"{case['case_id']}.csv.gz", parse_dates=[TIME], float_precision="round_trip")
        rebuilt = build_full_input(calendar, case)
        if list(inputs) != list(rebuilt):
            raise ValueError("Unexpected full-input column")
        np.testing.assert_array_equal(inputs[TIME], rebuilt[TIME])
        np.testing.assert_array_equal(inputs.artificial_mask, rebuilt.artificial_mask)
        np.testing.assert_array_equal(inputs.natural_mask, rebuilt.natural_mask)
        np.testing.assert_allclose(inputs.input_power, rebuilt.input_power, rtol=0, atol=1e-8, equal_nan=True)
        # 2.1 核对与原32案例的遮挡时间完全相同，不根据新误差重挑缺口。
        original = pd.read_csv(old_samples / "inputs" / f"{case['case_id']}.csv.gz", parse_dates=[TIME])
        np.testing.assert_array_equal(inputs.loc[inputs.artificial_mask, TIME], original.loc[original.artificial_mask, TIME])
        answers = pd.read_csv(old_samples / "answers" / f"{case['case_id']}.csv.gz", parse_dates=[TIME], float_precision="round_trip")
        np.testing.assert_array_equal(inputs.loc[inputs.artificial_mask, TIME], answers[TIME])
        np.testing.assert_allclose(answers.answer_power, calendar.set_index(TIME).loc[answers[TIME], TARGET], atol=1e-8)
        if seen.intersection(answers[TIME]):
            raise ValueError("Artificial blocks overlap")
        seen.update(answers[TIME])
        # 3. 七方法时刻和答案一致，读回100份补全并复算概率区间和全部指标。
        for method in config["methods"]:
            part = predictions.loc[predictions.case_id.eq(case["case_id"]) & predictions.method.eq(method)]
            np.testing.assert_array_equal(part[TIME], answers[TIME])
            np.testing.assert_allclose(part.answer_power, answers.answer_power, atol=1e-8)
            result = ImputationResult(part.prediction.to_numpy())
            if method.endswith("_mi"):
                draws = pd.read_csv(output / "imputations" / f"{case['case_id']}_{method}.csv.gz", parse_dates=[TIME], float_precision="round_trip")
                np.testing.assert_array_equal(draws[TIME], answers[TIME])
                result.samples = draws.drop(columns=TIME).to_numpy().T
                if result.samples.shape != (100, len(answers)) or not np.isfinite(result.samples).all():
                    raise ValueError("Missing or non-finite probability samples")
                np.testing.assert_allclose(np.median(result.samples, axis=0), result.point, atol=1e-8)
                np.testing.assert_allclose(np.quantile(result.samples, 0.05, axis=0), part.lower90, atol=1e-8)
                np.testing.assert_allclose(np.quantile(result.samples, 0.95, axis=0), part.upper90, atol=1e-8)
                probability_files += 1
            # 3.1 MICE供体必须来自当前全量可见观测，人工答案不能成为自己的供体。
            if method in MICE_LABELS:
                donors = np.sort(inputs.input_power.dropna().to_numpy())
                p = np.searchsorted(donors, result.samples).clip(0, len(donors)-1)
                distance = np.minimum(abs(donors[p]-result.samples), abs(donors[np.maximum(p-1, 0)]-result.samples))
                if distance.max() > 1e-8 or len(np.unique(result.samples, axis=0)) < 2:
                    raise ValueError("Invalid PMM donor or identical repeated draws")
            for key, value in evaluate_result(answers.answer_power.to_numpy(), result, inputs).items():
                stored = metrics.loc[metrics.case_id.eq(case["case_id"]) & metrics.method.eq(method), key].iloc[0]
                np.testing.assert_allclose(value, stored, atol=1e-8, equal_nan=True)
    # 4. 新输入必须真的纳入原留出期日期；原数据和前两轮结果指纹仍然不变。
    if int(calendar[TARGET].isna().sum()) != 1632 or len(seen) != 7680:
        raise ValueError("Real missing counts or artificial masks changed")
    _, _, after = scope_snapshot(base, mice)
    if after != metadata["frozen_artifacts"]:
        raise ValueError("An original input, answer or old output changed")
    return {"passed": True, "checked_cases": 32, "checked_method_case_pairs": 224,
        "checked_probability_files": probability_files, "artificial_slots": 7680,
        "calendar_slots_per_case": 44160, "real_missing_slots_still_nan": 1632,
        "original_masks_and_answers_unchanged": True, "all_known_values_preserved": True,
        "include_previous_holdout": True, "old_outputs_and_source_hashes_unchanged": True,
        "exported_metrics_samples_and_pmm_donors_recomputed": True}


def write_report(base, mice, config, manifest, metrics, predictions):
    # 1. 主排序仍为32案例MAE等权均值；分长度和季节全部输出，不只展示赢家。
    output = PROJECT_ROOT / config["output_directory"]
    means = metrics.groupby("method")[SCORES].mean().sort_values("mae")
    means.insert(0, "method_name", [LABELS[m] for m in means.index])
    means.to_csv(output / "method_summary.csv", encoding="utf-8-sig")
    for group, filename in [("gap_days", "by_gap_length.csv"), ("season", "by_season.csv")]:
        metrics.groupby([group, "method"])[SCORES].mean().to_csv(output / filename, encoding="utf-8-sig")
    # 2. 与原局部七方法逐案例配对，只对同量纲MAE等比较，不直接比两个nMAE分母。
    old = pd.read_csv(PROJECT_ROOT / mice["output_directory"] / "case_metrics.csv")
    paired = old[["case_id", "method", "mae"]].rename(columns={"mae": "local_mae"}).merge(
        metrics[["case_id", "method", "mae"]].rename(columns={"mae": "full_mae"}),
        on=["case_id", "method"], validate="one_to_one")
    paired["full_minus_local_mae"] = paired.full_mae-paired.local_mae
    paired.to_csv(output / "paired_scope_mae.csv", index=False, encoding="utf-8-sig")
    comparison = paired.groupby("method")[["local_mae", "full_mae", "full_minus_local_mae"]].mean()
    comparison["mae_change_pct"] = comparison.full_minus_local_mae/comparison.local_mae*100
    comparison.insert(0, "method_name", [LABELS[m] for m in comparison.index])
    comparison.to_csv(output / "scope_comparison.csv", encoding="utf-8-sig")
    # 3. 图表基于已完成结果，不再据图或答案调参；局部与全量都展示。
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"], "axes.unicode_minus": False})
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), constrained_layout=True)
    comparison = comparison.loc[means.index]
    positions = np.arange(len(comparison))
    axes[0].barh(positions-0.18, comparison.local_mae, height=0.34, label="原前后各14天", color="#999999")
    axes[0].barh(positions+0.18, comparison.full_mae, height=0.34, label="本轮全时段", color="#267e9b")
    axes[0].set(yticks=positions, yticklabels=comparison.method_name, xlabel="逐案例平均MAE（源单位，待核实）", title="同32个缺口：局部与全量")
    axes[0].invert_yaxis()
    axes[0].legend()
    probability = means.dropna(subset=["coverage90"])
    axes[1].barh(probability.method_name, probability.coverage90*100, color="#4e806b")
    axes[1].axvline(90, color="#777777", linestyle="--", label="名义90%")
    axes[1].set(xlim=(0, 103), xlabel="90%逐点区间实际覆盖率（%）", title="全量拟合的不确定性检查")
    axes[1].legend()
    fig.savefig(figures / "full_vs_local.png", dpi=170)
    plt.close(fig)
    # 3.1 每种长度固定用原最早案例，展示原AR与全量AR/RF曲线，不按效果选案例。
    local_predictions = pd.read_csv(PROJECT_ROOT / mice["output_directory"] / "predictions.csv", parse_dates=[TIME])
    fig, axes = plt.subplots(4, 1, figsize=(13, 13), constrained_layout=True)
    for length, ax in zip([1, 2, 3, 4], axes):
        case = manifest.loc[manifest.gap_days.eq(length)].iloc[0]
        original = local_predictions.loc[local_predictions.case_id.eq(case.case_id) & local_predictions.method.eq("calendar_ar1_mi")]
        ax.plot(original[TIME], original.answer_power, color="#111111", lw=1.7, label="遮挡原值")
        ax.plot(original[TIME], original.prediction, color="#999999", lw=1, label="原局部AR(1)")
        for method, color in [("calendar_ar1_mi", "#267e9b"), ("mice_rf_pmm_mi", "#b14d4d")]:
            part = predictions.loc[predictions.case_id.eq(case.case_id) & predictions.method.eq(method)]
            ax.plot(part[TIME], part.prediction, color=color, lw=1, label="全量"+LABELS[method])
        ax.set(title=f"{case.case_id} | 连续缺{length}天 | {case.start}", ylabel="源出力单位")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d\n%H:%M"))
        ax.grid(alpha=0.2)
    axes[0].legend(ncol=2, fontsize=9)
    fig.savefig(figures / "full_example_gaps.png", dpi=170)
    plt.close(fig)
    # 4. 正文明确纳入旧留出期、自然NaN处理及当前探索结论的边界。
    rows = ["| 方法 | 全量MAE | 原局部MAE | MAE变化 | 全量RMSE | nMAE（%） |", "|---|---:|---:|---:|---:|---:|"]
    for method, row in means.iterrows():
        other = comparison.loc[method]
        rows.append(f"| {row.method_name} | {row.mae:.2f} | {other.local_mae:.2f} | {other.mae_change_pct:+.1f}% | {row.rmse:.2f} | {row.nmae_visible_pct:.2f} |")
    probability_rows = ["| 概率方法 | 90%覆盖率 | 区间宽度 | CRPS | 负样本率 |", "|---|---:|---:|---:|---:|"]
    for row in probability.itertuples():
        probability_rows.append(f"| {row.method_name} | {row.coverage90:.1%} | {row.width90:.2f} | {row.crps:.2f} | {row.sample_negative_fraction:.2%} |")
    text = f"""# 全量观测插补比较报告

## 用户确认的全量口径

全部日期为2025-05-28至2026-08-30，共44,160个15分钟位置；42,528个源已观测值、1,632个真实NaN。
每个案例只隐藏原定的96/192/288/384个值，再用其余全部已观测值独立拟合：每例可见42,144至42,432个值。
原32个案例、7,680个遮挡点及答案未改变；不是同时隐藏所有32个块。真实NaN保留，不生成或导出其填补值。

之前为后续预测预留的2026-06-01至2026-08-30已按用户要求纳入拟合。因此本轮不再保留那段日期的独立性，属于离线重建方法比较，不是独立日前预测测试。后续预测评估需要在各自数据分区内重建预处理，不能把本轮使用了全时段信息的结果当作严格独立留出验证。

## 控制了哪些设置

- 七方法全部重跑，共224次评估；不是只扩大AR(1)或只重跑MICE。
- 不使用天气、不加出力滞后、不加年周期或季节交互、不调整负值、树参数或抽样份数。
- 时间特征仍是趋势、3阶日周期、1阶周周期。趋势参考点保留原案例中点，14天仅为原有数值缩放，不再限制输入范围。
- 回归标准化由本例全量可见值计算，人工答案不参与；AR后验保留跨真实缺口的实际时间间隔，并对缺失残差积分。
- MICE在原日历上先构造特征，再将自然缺失行排除于模型表；它们没有被当作已知值，也没有被补出。模型不使用行间邻接作为特征。
- 每个概率方法100份，使用与原局部实验相同的案例/方法种子；逐点中位数评分，5%-95%为逐点区间。
- 线性和PCHIP虽接收全量可见位置，但具有局部性质，远处数据不一定改变结果；不人为改写算法强迫其使用全局模型。

## 点误差及范围对照

MAE仍为32案例等权均值，负变化表示全量较低。源字段单位未核实，不称MW。
本轮nMAE以全量可见出力的平均绝对值为分母，不能直接和旧局部nMAE比较；范围对照使用相同原值尺度的MAE。

{chr(10).join(rows)}

## 概率质量

{chr(10).join(probability_rows)}

全量样本增加不自动保证覆盖率达到90%、负样本消失或长缺口可恢复。当前模型的固定周期形状与高斯残差假设仍未改变。

## 图表

![相同缺口的全量与局部误差](figures/full_vs_local.png)

![四种长度的固定案例](figures/full_example_gaps.png)

## 结论边界

本轮全量开发性比较的最低平均MAE为 **{means.iloc[0].method_name}**。不能将其称为所有插补方法的最终优胜者；案例共享大量拟合数据，未作独立案例显著性声明，也未在未知真实缺口上检验真值。
本次没有同时修复非负性、区间校准或真实边缘缺口。这里只回答改变数据范围后，各登记方法表现如何，不自动授权实际填补或后续预测实验。

## 结果和代码

- `执行表.md`、`execution_table.csv`：正式流程状态。
- `case_metrics.csv`、`method_summary.csv`、`by_gap_length.csv`、`by_season.csv`：全量七方法指标。
- `scope_comparison.csv`、`paired_scope_mae.csv`：逐方法和逐案例的全量/局部对照。
- `predictions.csv`及gzip版：53,760行，仅原32个人工缺口的答案、估计和区间。
- `imputations/`：128个概率抽样文件；每文件100份，仅人工缺口。
- `example_C002_100_*.csv`：C002的四概率方法各100份，便于直接看数值。
- `config_snapshot.json`、`frozen_artifacts.json`、`integrity_checks.json`、`validation_summary.json`：配置、旧材料指纹、读回审计及版本。
- 输入在`data_processed/power/imputation_validation_full_v2/inputs/`，每案例44,160行，人工缺失与自然缺失分列。
- 正式入口：`src/evaluation/run_power_full_imputation_validation.py`；方法：`src/preprocess/power_full_imputation_methods.py`，逐段中文注释。
"""
    (output / "全量对比报告.md").write_text(text, encoding="utf-8")


def compare_full(base, mice, config):
    # 1. 复用冻结全量输入；支持逐方法断点缓存，不重选案例，也不碰原始数据。
    manifest, calendar, metadata = prepare_full(base, mice, config)
    output, samples = PROJECT_ROOT / config["output_directory"], PROJECT_ROOT / config["sample_directory"]
    for folder in ["checkpoints", "imputations", "diagnostics"]:
        (output / folder).mkdir(exist_ok=True)
    write_execution(output, 0, "运行中")
    rows, frames = [], []
    started = time.perf_counter()
    for index, case in enumerate(manifest.to_dict("records")):
        inputs_path = samples / "inputs" / f"{case['case_id']}.csv.gz"
        inputs = pd.read_csv(inputs_path, parse_dates=[TIME], float_precision="round_trip")
        results = {}
        # 2. 每个方法都先运行并保存，完成七方法后才读该案例答案评分。
        for method in config["methods"]:
            print(f"START {case['case_id']} {method} visible={inputs.input_power.notna().sum()}", flush=True)
            result, duration, cached = run_or_resume_method(output, inputs_path, case, index, method, inputs, base, mice, config)
            results[method] = result, duration
            save_json(output / "run_status.json", {"stage": "running", "completed_cases": index,
                "current_case": case["case_id"], "last_completed_method": method,
                "elapsed_seconds": time.perf_counter()-started})
            print(f"METHOD {case['case_id']} {method} {duration:.1f}s {'cached' if cached else 'new'}", flush=True)
        answers = pd.read_csv(PROJECT_ROOT / base["sample_directory"] / "answers" / f"{case['case_id']}.csv.gz", parse_dates=[TIME], float_precision="round_trip")
        np.testing.assert_array_equal(answers[TIME], inputs.loc[inputs.artificial_mask, TIME])
        for method, (result, duration) in results.items():
            score = evaluate_result(answers.answer_power.to_numpy(), result, inputs)
            rows.append({"case_id": case["case_id"], "method": method, "season": case["season"],
                         "gap_days": case["gap_days"], "points": len(answers),
                         "visible_observations": int(inputs.input_power.notna().sum()), "elapsed_seconds": duration, **score})
            part = answers.copy()
            part.insert(0, "method", method)
            part.insert(0, "case_id", case["case_id"])
            part["prediction"] = result.point
            if result.samples is not None:
                part["lower90"], part["upper90"] = np.quantile(result.samples, [0.05, 0.95], axis=0)
            frames.append(part)
        # 3. 逐案例保存指标与状态；未通过最终审计前不报告全量完成。
        pd.DataFrame(rows).to_csv(output / "case_metrics.csv", index=False, encoding="utf-8-sig")
        write_execution(output, index+1, "运行中")
        print(f"FULL {index+1}/32 {case['case_id']} {time.perf_counter()-started:.1f}s", flush=True)
    metrics, predictions = pd.DataFrame(rows), pd.concat(frames, ignore_index=True)
    for filename in ["predictions.csv", "predictions.csv.gz"]:
        predictions.to_csv(output / filename, index=False, encoding="utf-8-sig", date_format="%Y-%m-%dT%H:%M")
    # 4. 固定展示C002的四种100份补全，文件只含96个有答案的人工缺失时刻。
    for method in [m for m in config["methods"] if m.endswith("_mi")]:
        pd.read_csv(output / "imputations" / f"C002_{method}.csv.gz").to_csv(
            output / f"example_C002_100_{method}.csv", index=False, encoding="utf-8-sig")
    audit = audit_full(base, mice, config)
    save_json(output / "integrity_checks.json", audit)
    write_report(base, mice, config, manifest, metrics, predictions)
    # 5. 所有核验通过才保存完成摘要；明确本次已使用原留出期，不作未来预测声明。
    summary = {"run_id": config["run_id"], "stage": "comparison_complete",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(), "cases": 32, "evaluations": 224,
        "methods": config["methods"], "calendar_slots_per_case": 44160, "source_observed_slots": 42528,
        "artificial_slots": 7680, "real_missing_slots_still_nan": 1632, "n_imputations": 100,
        "include_previous_holdout": True, "independent_forecast_holdout_preserved_for_this_run": False,
        "weather_used": False, "real_gaps_filled": False, "output_audit": audit,
        "elapsed_seconds": time.perf_counter()-started,
        "software": {"python": platform.python_version(), **{name: version(name) for name in [
            "numpy", "pandas", "scipy", "matplotlib", "statsmodels", "miceforest", "lightgbm"]}},
        "code_sha256": {p: sha256(PROJECT_ROOT / p) for p in CODE_FILES},
        "input_metadata_sha256": sha256(samples / "sample_metadata.json")}
    save_json(output / "validation_summary.json", summary)
    save_json(output / "run_status.json", {"stage": "complete", "completed_cases": 32, "audit_passed": True})
    write_execution(output, 32, "完成")
    print("DONE: full-period 224 evaluations; original masks unchanged; real NaNs retained", flush=True)
    return summary


def main():
    # 只有准备、比较与只读审计入口；不存在真实缺失填补或天气预测的命令。
    parser = argparse.ArgumentParser(description="Compare seven methods using all observed dates and frozen artificial gaps")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--stage", choices=["prepare", "compare", "audit"], required=True)
    args = parser.parse_args()
    base, mice, config = load_full_config(args.config)
    if args.stage == "prepare":
        manifest, calendar, metadata = prepare_full(base, mice, config)
        print(json.dumps({k: v for k, v in metadata.items() if k not in {"input_hashes", "frozen_artifacts"}}, ensure_ascii=False, indent=2))
        return
    if args.stage == "audit":
        print(json.dumps(audit_full(base, mice, config), ensure_ascii=False, indent=2))
        return
    try:
        compare_full(base, mice, config)
    except Exception as error:
        output = PROJECT_ROOT / config["output_directory"]
        if output.exists():
            save_json(output / "run_status.json", {"stage": "failed", "error": str(error)})
        raise


# 导入代码不会自动执行实验；命令行直接运行本模块才进入main。
if __name__ == "__main__":
    main()
