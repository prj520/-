"""在原32个冻结案例上新增MICE比较；不重新选窗、不填补真实缺口。

正式入口：.venv-imputation/Scripts/python.exe -m src.evaluation.run_power_mice_validation
先读verify_frozen_inputs，再看run_comparison；具体MICE在power_mice_methods.py。
"""

from __future__ import annotations

# 一、基础工具记录配置、版本、耗时和文件指纹，避免新结果覆盖旧实验。
import argparse
import json
import platform
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

# 二、复用旧版的评分公式、时间列名和数据核验；不调用旧版prepare/compare。
# 旧版配置及输出原样保留，新实验只读取它们并在新目录中汇总。
import numpy as np
import pandas as pd
from src.evaluation.run_power_imputation_validation import (
    TIME, TARGET, json_hash, load_calendar, load_config, protected_hashes,
    save_json, score_imputation, sha256,
)
from src.paths import PROJECT_ROOT
from src.preprocess.power_imputation_methods import ImputationResult, METHOD_LABELS, check_case
from src.preprocess.power_mice_methods import MICE_LABELS, mice_impute_case

# 三、旧方法名称不作全局修改；扩展只在本模块建立七方法名称表。
DEFAULT_CONFIG = PROJECT_ROOT / "configs/power_imputation_mice_v1.json"
LABELS = {**METHOD_LABELS, **MICE_LABELS}
SCORES = ["mae", "rmse", "nmae_context_pct", "abs_integral_bias_pct", "ramp_mae",
          "boundary_mae", "point_negative_fraction", "coverage90", "width90",
          "crps", "sample_negative_fraction", "elapsed_seconds"]


def load_extension_config(path):
    # 1. 扩展只继承登记过的v0配置，不允许从本入口换时间窗、样本或源出力。
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if config["base_config"] != "configs/power_imputation_validation_v0.json":
        raise ValueError("This extension must use the frozen v0 protocol")
    base = load_config(PROJECT_ROOT / config["base_config"])
    # 2. 固定两种方法及100份；禁止天气、出力滞后、实际填补和改变评分规则。
    if config["methods"] != list(MICE_LABELS):
        raise ValueError("Unexpected MICE methods or order")
    if any(config[key] for key in ["weather_allowed", "lagged_power_allowed", "real_gap_filling_allowed"]):
        raise ValueError("Weather, power lags and real-gap filling are forbidden")
    if config["n_imputations"] != base["n_imputations"] or config["n_imputations"] != 100:
        raise ValueError("All probability methods must retain 100 imputations")
    if config["independent_datasets"] != 100 or config["iterations_per_dataset"] != 1:
        raise ValueError("Single incomplete target: 100 datasets, one update each")
    if config["mean_match_candidates"] < 2 or config["statsmodels_perturbation"] != "gaussian":
        raise ValueError("Expected stochastic PMM and Gaussian parameter draws")
    # RF名称对应固定树模型口径；不允许配置悄悄换成普通梯度提升或过量线程。
    if config["lightgbm"]["boosting"] != "random_forest" or config["lightgbm"]["num_threads"] != 1:
        raise ValueError("The RF comparison requires random_forest and one thread")
    for key, expected in [("features", "same_calendar_design_as_v0_without_constant"),
                          ("point_estimate", "sample_median"),
                          ("interval_probability", 0.9), ("ranking_metric", "case_mean_mae")]:
        if config[key] != expected:
            raise ValueError(f"Unregistered setting: {key}")
    # 3. 新目录必须在独立验证输出内，且不能包含旧输出或位于旧输出内部。
    output = (PROJECT_ROOT / config["output_directory"]).resolve()
    root = (PROJECT_ROOT / "outputs/imputation_validation").resolve()
    old = (PROJECT_ROOT / base["output_directory"]).resolve()
    if not output.is_relative_to(root) or output == root or output.is_relative_to(old) or old.is_relative_to(output):
        raise ValueError("New results must not overwrite or contain the v0 results")
    return base, config


def tree_hashes(folder):
    # 对旧结果的所有文件做指纹快照，包括图、指标和抽样，确保扩展只读旧实验。
    return {str(path.relative_to(folder)): sha256(path) for path in sorted(folder.rglob("*")) if path.is_file()}


def verify_frozen_inputs(base):
    # 1. 验证原配置指纹与受保护数据，绝不调用重新选窗的函数。
    sample_dir = PROJECT_ROOT / base["sample_directory"]
    metadata = json.loads((sample_dir / "sample_metadata.json").read_text(encoding="utf-8"))
    if metadata["config_sha256"] != json_hash(base) or protected_hashes(base) != metadata["protected_hashes"]:
        raise ValueError("The registered source or v0 configuration changed")
    for name, digest in metadata["sample_hashes"].items():
        if sha256(sample_dir / name) != digest:
            raise ValueError(f"A frozen case changed: {name}")
    # 2. 核对完整时间轴及真实NaN；再检查32个样本清单数量与旧结果完成标记。
    calendar = load_calendar(base)
    manifest = pd.read_csv(sample_dir / "cases.csv")
    old_dir = PROJECT_ROOT / base["output_directory"]
    summary = json.loads((old_dir / "validation_summary.json").read_text(encoding="utf-8"))
    if len(manifest) != 32 or summary["stage"] != "comparison_complete" or not summary["output_audit"]["passed"]:
        raise ValueError("The full 32-case base comparison is required")
    # 3. 返回只读材料及其快照；结束时再核对，不能只相信开始时的一次检查。
    frozen = {"source_hashes": metadata["protected_hashes"], "sample_hashes": metadata["sample_hashes"],
              "sample_metadata_sha256": sha256(sample_dir / "sample_metadata.json"),
              "base_config_sha256": json_hash(base), "base_output_hashes": tree_hashes(old_dir)}
    return manifest, calendar, frozen


def execution_table(output, status, completed=0):
    # 执行表描述正式验证，不把单元测试当实验结果；真实填补始终列为未执行。
    rows = [
        ["1", "核对旧样本与源数据指纹", "32案例/7,680遮挡点，原样复用", "完成"],
        ["2", "登记MICE参数", "2种方法，各100份；同一时间特征，无天气", "完成"],
        ["3", "运行新方法", "32案例×2方法=64次新增评估", f"{completed}/32案例；{status}"],
        ["4", "合并旧5方法只读结果", "32案例×7方法=224次同窗评估", "完成" if status == "完成" else "待核验"],
        ["5", "评分、画图、读回审计", "误差/覆盖率/爬坡/供体/原文件指纹", status],
        ["6", "实际填补真实缺口", "1,632个真实NaN仍保留", "不执行"],
    ]
    frame = pd.DataFrame(rows, columns=["步骤", "执行内容", "验收标准", "状态"])
    frame.to_csv(output / "execution_table.csv", index=False, encoding="utf-8-sig")
    # 用Markdown同时提供无需Excel的可读版本，入口链接写清楚。
    text = "# MICE扩展执行表\n\n正式入口：`src/evaluation/run_power_mice_validation.py`。\n\n"
    text += "| 步骤 | 执行内容 | 验收标准 | 状态 |\n|---|---|---|---|\n"
    text += "\n".join("| " + " | ".join(row) + " |" for row in rows) + "\n"
    (output / "执行表.md").write_text(text, encoding="utf-8")


def export_result(output, case, method, times, result):
    # 1. 仅导出人工遮挡位置的100份补全；已知背景仍从冻结输入文件共享读取。
    draws = pd.DataFrame(result.samples.T, columns=[f"imputation_{i+1:03d}" for i in range(len(result.samples))])
    draws.insert(0, TIME, np.asarray(times))
    draws.to_csv(output / "imputations" / f"{case}_{method}.csv.gz", index=False, date_format="%Y-%m-%dT%H:%M")
    # 2. 保存供体检查、份间变化与每份轨迹诊断，不输出任何真实缺口补全表。
    save_json(output / "diagnostics" / f"{case}_{method}.json", result.diagnostics)


def audit_comparison(base, config, manifest, calendar, frozen):
    # 1. 独立读回合并表；每个案例和方法必须恰好有一次指标与完整时序。
    output = PROJECT_ROOT / config["output_directory"]
    samples = PROJECT_ROOT / base["sample_directory"]
    old = PROJECT_ROOT / base["output_directory"]
    metrics = pd.read_csv(output / "case_metrics.csv")
    predictions = pd.read_csv(output / "predictions.csv", parse_dates=[TIME], float_precision="round_trip")
    methods = base["methods"] + config["methods"]
    expected_pairs = {(case, method) for case in manifest.case_id for method in methods}
    if len(metrics) != 224 or set(zip(metrics.case_id, metrics.method)) != expected_pairs:
        raise ValueError("Missing or duplicated method/case metric")
    if predictions.duplicated(["case_id", "method", TIME]).any() or len(predictions) != 7680 * 7:
        raise ValueError("Missing or duplicated prediction row")
    if set(zip(predictions.case_id, predictions.method)) != expected_pairs:
        raise ValueError("Unexpected prediction case or method")
    # 2. 所有答案只在审计和评分阶段读入；核对隐藏位置及原值一一对应。
    seen, checked_draws = set(), 0
    source = calendar.set_index(TIME)[TARGET]
    for case in manifest.to_dict("records"):
        inputs = pd.read_csv(samples / "inputs" / f"{case['case_id']}.csv.gz", parse_dates=[TIME], float_precision="round_trip")
        answers = pd.read_csv(samples / "answers" / f"{case['case_id']}.csv.gz", parse_dates=[TIME], float_precision="round_trip")
        if set(inputs) != {TIME, "input_power", "artificial_mask"}:
            raise ValueError("Unexpected model input column")
        mask = inputs.artificial_mask.to_numpy(dtype=bool)
        missing = check_case(inputs.input_power.to_numpy(), mask)
        if len(missing) != case["gap_days"] * 96 or inputs[TIME].max() >= pd.Timestamp(base["holdout_start"]):
            raise ValueError("Mask size changed or holdout entered the context")
        if seen.intersection(answers[TIME]):
            raise ValueError("Artificial blocks overlap")
        seen.update(answers[TIME])
        np.testing.assert_array_equal(inputs.loc[mask, TIME], answers[TIME])
        np.testing.assert_allclose(answers.answer_power, source.loc[answers[TIME]], atol=1e-8)
        np.testing.assert_allclose(inputs.loc[~mask, "input_power"], source.loc[inputs.loc[~mask, TIME]], atol=1e-8)
        # 3. 对七种方法重算全部指标；概率样本从各自来源目录读，不改旧版文件。
        for method in methods:
            part = predictions.loc[predictions.case_id.eq(case["case_id"]) & predictions.method.eq(method)]
            np.testing.assert_array_equal(part[TIME], answers[TIME])
            np.testing.assert_allclose(part.answer_power, answers.answer_power, atol=1e-8)
            result = ImputationResult(part.prediction.to_numpy())
            if method.endswith("_mi"):
                origin = output if method in MICE_LABELS else old
                draws = pd.read_csv(origin / "imputations" / f"{case['case_id']}_{method}.csv.gz", parse_dates=[TIME], float_precision="round_trip")
                np.testing.assert_array_equal(draws[TIME], answers[TIME])
                result.samples = draws.drop(columns=TIME).to_numpy().T
                if result.samples.shape != (100, len(answers)) or not np.isfinite(result.samples).all():
                    raise ValueError("Incomplete probability draws")
                np.testing.assert_allclose(np.median(result.samples, axis=0), result.point, atol=1e-8)
                np.testing.assert_allclose(np.quantile(result.samples, 0.05, axis=0), part.lower90, atol=1e-8)
                np.testing.assert_allclose(np.quantile(result.samples, 0.95, axis=0), part.upper90, atol=1e-8)
                checked_draws += 1
            # 3.1 PMM供体必须来自该案例可见出力；CSV浮点往返允许微小舍入。
            if method in MICE_LABELS:
                donors = np.sort(inputs.loc[~mask, "input_power"].to_numpy())
                positions = np.searchsorted(donors, result.samples).clip(0, len(donors)-1)
                distance = np.minimum(np.abs(donors[positions] - result.samples),
                                      np.abs(donors[np.maximum(positions-1, 0)] - result.samples))
                if np.max(distance) > 1e-8 or len(np.unique(result.samples, axis=0)) < 2:
                    raise ValueError("Invalid PMM donor or repeated identical imputations")
            # 3.2 复用原公式，从导出样本重算而非只比较内存中的指标。
            calculated = score_imputation(answers.answer_power.to_numpy(), result,
                float(inputs.loc[~mask, "input_power"].abs().mean()),
                inputs.input_power.iloc[missing[0]-1], inputs.input_power.iloc[missing[-1]+1])
            stored = metrics.loc[metrics.case_id.eq(case["case_id"]) & metrics.method.eq(method)].iloc[0]
            for key, value in calculated.items():
                np.testing.assert_allclose(value, stored[key], atol=1e-8, equal_nan=True)
    # 4. 再次验证所有冻结材料与旧结果没有变化，且真实缺失从未进入导出预测。
    _, after_calendar, after = verify_frozen_inputs(base)
    if after != frozen or len(seen) != 7680 or int(after_calendar[TARGET].isna().sum()) != 1632:
        raise ValueError("Protected inputs or old results changed during the extension")
    if not source.loc[predictions[TIME]].notna().all():
        raise ValueError("A real missing target entered this comparison")
    return {"passed": True, "checked_cases": 32, "checked_method_case_pairs": 224,
            "checked_probability_files": checked_draws, "artificial_slots": len(seen),
            "real_missing_slots_still_nan": 1632, "frozen_inputs_and_v0_outputs_unchanged": True,
            "same_masks_and_answers_for_all_methods": True, "all_metrics_recomputed": True,
            "pmm_donors_observed_and_multiple_draws_verified": True}


def make_report(output, sample_dir, manifest, metrics, predictions):
    # 1. 全部方法按同一逐案例MAE等权平均排序；同时输出分长度和季节指标。
    means = metrics.groupby("method")[SCORES].mean().sort_values("mae")
    means.insert(0, "method_name", [LABELS[x] for x in means.index])
    means.to_csv(output / "method_summary.csv", encoding="utf-8-sig")
    for column, filename in [("gap_days", "by_gap_length.csv"), ("season", "by_season.csv")]:
        metrics.groupby([column, "method"])[SCORES].mean().to_csv(output / filename, encoding="utf-8-sig")
    # 2. 同案例比较新方法相对原AR(1)的MAE差，不作独立样本显著性检验。
    paired = metrics.pivot(index="case_id", columns="method", values="mae")
    for method in MICE_LABELS:
        paired[f"{method}_minus_ar1"] = paired[method] - paired.calendar_ar1_mi
    paired.to_csv(output / "paired_case_mae.csv", encoding="utf-8-sig")
    # 3. 作图只使用已生成结果；新模型没有因看到图或答案再重新调参。
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
                         "axes.unicode_minus": False, "font.size": 10})
    colors = dict(zip(LABELS, ["#777777", "#a37826", "#52846b", "#966ca1", "#287e9c", "#bd4c4c", "#202d35"]))
    figures = output / "figures"
    figures.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), constrained_layout=True)
    # 3.1 左图列出七方法MAE，右图单独列出四概率方法覆盖率，避免二者混淆。
    axes[0].barh(means.method_name, means.mae, color=[colors[x] for x in means.index])
    axes[0].invert_yaxis()
    axes[0].set(xlabel="逐案例平均MAE（源单位，待核实）", title="同32个遮挡窗口，七方法比较")
    probabilistic = means.dropna(subset=["coverage90"])
    axes[1].barh(probabilistic.method_name, probabilistic.coverage90 * 100,
                 color=[colors[x] for x in probabilistic.index])
    axes[1].axvline(90, color="#555555", linestyle="--", label="名义90%")
    axes[1].set(xlim=(0, 103), xlabel="90%逐点区间实际覆盖率（%）", title="生成100份不代表区间一定可靠")
    axes[1].legend()
    fig.savefig(figures / "mice_comparison.png", dpi=170)
    plt.close(fig)
    # 3.2 每种长度仍取最早案例；同时展示原AR(1)及两个MICE，不按效果挑图。
    fig, axes = plt.subplots(4, 1, figsize=(13, 13), constrained_layout=True)
    shown = ["calendar_ar1_mi", *MICE_LABELS]
    for length, ax in zip([1, 2, 3, 4], axes):
        case = manifest.loc[manifest.gap_days.eq(length)].iloc[0]
        inputs = pd.read_csv(sample_dir / "inputs" / f"{case.case_id}.csv.gz", parse_dates=[TIME])
        local = inputs.loc[inputs[TIME].between(pd.Timestamp(case.start)-pd.Timedelta(days=1), pd.Timestamp(case.end)+pd.Timedelta(days=1))]
        ax.plot(local[TIME], local.input_power, color="#aaaaaa", label="可见出力", linewidth=1)
        for method in shown:
            part = predictions.loc[predictions.case_id.eq(case.case_id) & predictions.method.eq(method)]
            ax.plot(part[TIME], part.prediction, color=colors[method], label=LABELS[method], linewidth=1)
        ax.plot(part[TIME], part.answer_power, color="#111111", label="遮挡原值", linewidth=1.7)
        ax.set(title=f"{case.case_id} | 连续缺{length}天 | {case.start}", ylabel="源出力单位")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d\n%H:%M"))
        ax.grid(alpha=0.2)
    axes[0].legend(ncol=3, fontsize=9)
    fig.savefig(figures / "mice_example_gaps.png", dpi=170)
    plt.close(fig)
    # 4. 报告明确当前只是完整时间特征条件下的MICE基线，不冒称通用时序MICE。
    rows = ["| 方法 | MAE | RMSE | nMAE（%） | 爬坡MAE |", "|---|---:|---:|---:|---:|"]
    for row in means.itertuples():
        rows.append(f"| {row.method_name} | {row.mae:.2f} | {row.rmse:.2f} | {row.nmae_context_pct:.2f} | {row.ramp_mae:.2f} |")
    probability_rows = ["| 方法 | 90%区间覆盖率 | 宽度 | CRPS | 负样本率 |", "|---|---:|---:|---:|---:|"]
    for row in probabilistic.itertuples():
        probability_rows.append(f"| {row.method_name} | {row.coverage90:.1%} | {row.width90:.2f} | {row.crps:.2f} | {row.sample_negative_fraction:.2%} |")
    # 4.1 给出配对胜出案例数，只是描述性统计，不当成显著性或泛化保证。
    wins = "\n".join(f"- {LABELS[m]}：相对原AR(1)，在32个案例中MAE更低的有{int((paired[m] < paired.calendar_ar1_mi).sum())}个。" for m in MICE_LABELS)
    text = f"""# MICE扩展比较报告

## 本轮做了什么

新增MICE-线性PMM和MICE-随机森林PMM，各32案例、100份补全。与原5方法合并只读结果，共224次评估。
没有重新选遮挡窗口，没有填补真实缺口；1,632个真实NaN保留，旧实验与原数据文件指纹不变。
建模窗口2025-05-28至2026-08-30；所有人工缺口及其背景早于2026-06-01留出期。

## 两个新增方法

1. **MICE-线性PMM**：调用statsmodels.MICEData，OLS条件模型、Gaussian系数扰动、k=5预测均值匹配；更新100次，每次保留一份。
2. **MICE-随机森林PMM**：调用miceforest.ImputationKernel及LightGBM random_forest模式，100个数据集，每份更新1轮，k=5供体匹配。不是R的mice-CART或mice-rf复现。

两个方法只允许power缺失，预测列都是完整时间特征。因此不存在多列缺失相互反馈，每次拟合仍仅使用可见出力；一轮即可生成一份条件抽样，100轮不是收敛证明。
共同特征为原版局部趋势、3阶日周期和1阶周周期（除截距外9列）。不使用天气、原始完整列滞后、其他案例的隐藏答案。
PMM取的是预测值相近的已观测供体原值，不是把预测均值直接填入。两种方法均未显式建模整段残差联合时间相关，份间不同也不自动保证统计推断有效。

## 相同条件

- 32个冻结案例，四季×1/2/3/4天×2次；共7,680个遮挡点，缺口前后各14个完整日。
- 七种方法使用相同遮挡和答案；旧5方法的数值未重跑、未挑选或修改。
- 属于离线内部缺口重建，可用缺口后已知背景；不是当时可执行的日前预测。
- 所有概率方法保存100份，点估计为逐点中位数，区间为逐点5%-95%分位数；没有用Rubin合并把缺失值变成唯一真值。
- 参数在本轮评分前固定，不因排名再调参。此次是在已查看v0后追加的开发期探索，不是预先盲测的最终结论。

## 点误差

主排序为各案例MAE等权平均，不按缺口长度加权；源字段单位未核实，不称MW。nMAE分母为可见背景平均绝对出力，不是装机容量。

{chr(10).join(rows)}

{wins}

## 概率质量

{chr(10).join(probability_rows)}

覆盖率目标90%；明显不足说明区间偏窄或条件分布失配，不能只凭MAE选真实填补方案。PMM保留供体范围，但长缺口中逐点随机供体可能破坏轨迹平滑性，应同时看爬坡误差与样本曲线。

## 图表

![七方法误差与概率覆盖率](figures/mice_comparison.png)

![固定案例的三方法曲线](figures/mice_example_gaps.png)

## 结论边界与下一步

本轮开发期主指标最低为 **{means.iloc[0].method_name}**。这不能证明该方法在所有缺失机制或边缘缺口上最好，也不能证明MICE本身无效或普遍优于其他MI。
案例背景可能重叠，未作独立重复显著性声明。仅测试“完整时间特征+一列缺失”的MICE基线，未测试滞后联立插补、整日宽表、时序状态空间或天气辅助的MICE。
仍停在比较验证，真实缺口须由用户另行决定；没有真实填补命令。

## 文件与代码

- `执行表.md`：本轮流程与完成状态，不是单元测试结果。
- `case_metrics.csv`、`method_summary.csv`、`by_gap_length.csv`、`by_season.csv`：七方法指标。
- `paired_case_mae.csv`：同一个案例中逐方法MAE及相对AR(1)差值。
- `predictions.csv`：53,760行七方法对照，含原值、估计及概率区间；另有gzip版。
- `example_100_mice_pmm.csv`、`example_100_mice_rf_pmm.csv`：C002一日缺口各100份，可直接用Excel查看。
- `imputations/`、`diagnostics/`：新增64个抽样文件、64个诊断；旧概率文件仍在v0目录，不复制覆盖。
- `config_snapshot.json`、`frozen_artifacts.json`、`integrity_checks.json`、`validation_summary.json`：配置、旧材料指纹、读回审计、版本。
- 正式实验：`src/evaluation/run_power_mice_validation.py`；方法：`src/preprocess/power_mice_methods.py`，均逐段中文注释。

## 方法来源

- [statsmodels MICEData](https://www.statsmodels.org/stable/generated/statsmodels.imputation.mice.MICEData.html)：官方线性MICE/PMM实现。
- [miceforest ImputationKernel](https://miceforest.readthedocs.io/en/latest/ImputationKernel.html)：多数据集、条件模型和随机供体匹配。
- [miceforest源码与默认参数](https://github.com/AnotherSamWilson/miceforest)：本轮RF模式来自其官方实现，参数见配置快照。
- [MICE原始方法说明](https://www.jstatsoft.org/article/view/v045i03)：链式方程框架，不意味着自动解决时间依赖。
"""
    (output / "MICE对比报告.md").write_text(text, encoding="utf-8")


def run_comparison(base, config):
    # 1. 先核验冻结数据和旧结果；新目录若已有不同配置的运行，拒绝覆盖。
    manifest, calendar, frozen = verify_frozen_inputs(base)
    output = PROJECT_ROOT / config["output_directory"]
    sample_dir = PROJECT_ROOT / base["sample_directory"]
    old = PROJECT_ROOT / base["output_directory"]
    snapshot = output / "config_snapshot.json"
    if snapshot.exists() and json.loads(snapshot.read_text(encoding="utf-8")) != config:
        raise ValueError("Output directory already belongs to a different configuration")
    output.mkdir(parents=True, exist_ok=True)
    for folder in ["imputations", "diagnostics"]:
        (output / folder).mkdir(exist_ok=True)
    save_json(snapshot, config)
    save_json(output / "frozen_artifacts.json", frozen)
    execution_table(output, "运行中")
    # 2. 先取旧方法的只读结果；所有新方法拟合结束后才读本案例答案用于评分。
    base_metrics = pd.read_csv(old / "case_metrics.csv")
    base_predictions = pd.read_csv(old / "predictions.csv", parse_dates=[TIME], float_precision="round_trip")
    metric_rows, frames = [], []
    started = time.perf_counter()
    for index, case in enumerate(manifest.to_dict("records")):
        inputs = pd.read_csv(sample_dir / "inputs" / f"{case['case_id']}.csv.gz", parse_dates=[TIME], float_precision="round_trip")
        times = pd.DatetimeIndex(inputs[TIME])
        mask = inputs.artificial_mask.to_numpy(dtype=bool)
        values = inputs.input_power.to_numpy(dtype=float)
        missing = check_case(values, mask)
        results = {}
        # 2.1 每个新增方法只得到已遮挡输入；固定种子不改变人工缺口的位置。
        for method_index, method in enumerate(config["methods"]):
            method_start = time.perf_counter()
            seed = config["seed"] + index * 10 + method_index
            result = mice_impute_case(method, times, values, mask, base, config, seed)
            result.diagnostics["seed"] = seed
            results[method] = (result, time.perf_counter() - method_start)
            export_result(output, case["case_id"], method, times[mask], result)
        # 2.2 预测均已保存，才揭开本案例答案；评分不会反向更新MICE模型。
        answers = pd.read_csv(sample_dir / "answers" / f"{case['case_id']}.csv.gz", parse_dates=[TIME], float_precision="round_trip")
        np.testing.assert_array_equal(answers[TIME], inputs.loc[mask, TIME])
        for method, (result, duration) in results.items():
            score = score_imputation(answers.answer_power.to_numpy(), result, float(np.mean(np.abs(values[~mask]))),
                                     values[missing[0]-1], values[missing[-1]+1])
            metric_rows.append({"case_id": case["case_id"], "season": case["season"], "gap_days": case["gap_days"],
                                "method": method, "points": len(answers), "elapsed_seconds": duration, **score})
            part = answers.copy()
            part.insert(0, "method", method)
            part.insert(0, "case_id", case["case_id"])
            part["prediction"] = result.point
            part["lower90"], part["upper90"] = np.quantile(result.samples, [0.05, 0.95], axis=0)
            frames.append(part)
        # 3. 每完成一例写进度及新增指标；部分运行不能被标记为完整实验。
        pd.DataFrame(metric_rows).to_csv(output / "new_case_metrics.csv", index=False, encoding="utf-8-sig")
        execution_table(output, "运行中", index + 1)
        save_json(output / "run_status.json", {"stage": "running", "completed_cases": index + 1,
                  "total_cases": 32, "elapsed_seconds": time.perf_counter() - started})
        print(f"MICE {index+1}/32 {case['case_id']} {case['gap_days']}d | {time.perf_counter()-started:.1f}s", flush=True)
    # 4. 合并旧5方法和新2方法；53,760行低于Excel上限，提供未压缩可读CSV。
    metrics = pd.concat([base_metrics, pd.DataFrame(metric_rows)], ignore_index=True)
    predictions = pd.concat([base_predictions, *frames], ignore_index=True)
    metrics.to_csv(output / "case_metrics.csv", index=False, encoding="utf-8-sig")
    for filename, encoding in [("predictions.csv", "utf-8-sig"), ("predictions.csv.gz", "utf-8")]:
        predictions.to_csv(output / filename, index=False, encoding=encoding, date_format="%Y-%m-%dT%H:%M")
    # 5. 固定仍展示C002的100份，不根据补全效果临时挑一个好看的案例。
    example = manifest.loc[manifest.gap_days.eq(1)].iloc[0].case_id
    for method, filename in [("mice_pmm_mi", "example_100_mice_pmm.csv"), ("mice_rf_pmm_mi", "example_100_mice_rf_pmm.csv")]:
        pd.read_csv(output / "imputations" / f"{example}_{method}.csv.gz").to_csv(output / filename, index=False, encoding="utf-8-sig")
    # 6. 从导出文件重算全部224组指标；通过后才生成报告及完成标记。
    audit = audit_comparison(base, config, manifest, calendar, frozen)
    save_json(output / "integrity_checks.json", audit)
    make_report(output, sample_dir, manifest, metrics, predictions)
    summary = {"run_id": config["run_id"], "stage": "comparison_complete",
               "completed_at_utc": datetime.now(timezone.utc).isoformat(), "cases": 32,
               "new_evaluations": 64, "combined_evaluations": 224, "prediction_rows": len(predictions),
               "n_imputations": 100, "methods": base["methods"] + config["methods"],
               "elapsed_seconds": time.perf_counter()-started, "weather_used": False,
               "real_gaps_filled": False, "real_missing_slots_still_nan": 1632,
               "output_audit": audit, "software": {"python": platform.python_version(), **{
                   name: version(name) for name in ["numpy", "pandas", "scipy", "matplotlib", "statsmodels", "miceforest", "lightgbm"]}},
               "code_sha256": {name: sha256(PROJECT_ROOT / name) for name in [
                   "src/preprocess/power_mice_methods.py", "src/evaluation/run_power_mice_validation.py",
                   "tests/test_power_mice_validation.py"]}}
    save_json(output / "validation_summary.json", summary)
    save_json(output / "run_status.json", {"stage": "complete", "completed_cases": 32, "audit_passed": True})
    execution_table(output, "完成", 32)
    print("DONE: 64 new / 224 combined evaluations; real gaps untouched", flush=True)
    return summary


def main():
    # 入口只有比较功能，没有实际填补选项；异常会显式记录并继续向终端抛出。
    parser = argparse.ArgumentParser(description="Add two official-library MICE baselines on frozen v0 masks")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    base, config = load_extension_config(args.config)
    try:
        summary = run_comparison(base, config)
    except Exception as error:
        output = PROJECT_ROOT / config["output_directory"]
        if output.exists():
            save_json(output / "run_status.json", {"stage": "failed", "error": str(error)})
        raise
    print(json.dumps(summary, ensure_ascii=False, indent=2))


# 被单元测试导入时只定义函数，只有直接运行模块才执行正式对比。
if __name__ == "__main__":
    main()
