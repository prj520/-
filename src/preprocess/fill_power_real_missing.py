"""真实出力缺口填补入口：新目录输出，旧源表、人工实验与原观测均不改。"""

from __future__ import annotations

# 一、文件与统计工具；不导入任何下载器或预测训练入口。
import argparse
import gzip
import hashlib
import json
import platform
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

from src.paths import PROJECT_ROOT
from src.preprocess.power_real_imputation_methods import missing_blocks, sample_real_gaps


# 二、独立配置明确授权真实缺口；历史实验的禁止开关原样保留。
DEFAULT_CONFIG = PROJECT_ROOT / "configs/power_real_imputation_v1.json"
TIME, TARGET = "valid_time_local", "target_renewable_power"
MODEL_KEYS = ["daily_harmonics", "weekly_harmonics", "context_days_each_side",
              "coefficient_prior_variance", "variance_prior_shape", "variance_prior_scale", "rho_grid"]
DRAW_COLUMNS = [f"imputation_{i:03d}" for i in range(1, 101)]


def digest(path):
    # 按块计算指纹，避免保护全量源数据时读入过多内存。
    result = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024*1024), b""):
            result.update(block)
    return result.hexdigest()


def save_json(path, value):
    # JSON不允许NaN，文件只由新运行目录拥有，不回写源目录。
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def read_csv(path):
    # 用可往返精度读浮点，保证CSV导出读回后原42,528个数逐值相同。
    return pd.read_csv(path, float_precision="round_trip")


def load_protocol(path=DEFAULT_CONFIG):
    # 1. 真实填补、天气与预测实验分别授权，不能沿用旧验证器绕过其保护。
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if not config["real_gap_filling_allowed"] or config["weather_allowed"] or config["forecast_experiments_allowed"]:
        raise ValueError("Expected real-gap-only authorization without weather or forecasting")
    fixed = {"method": "calendar_ar1_mi", "n_imputations": 100, "point_estimate": "sample_median",
        "interval_probability": 0.9, "negative_policy": "retain_and_flag_no_clipping",
        "fit_scope": "all_original_observed_in_model_window", "trend_reference": "full_period_midpoint",
        "joint_parameters_across_gaps": True, "start_date": "2025-05-28", "end_date": "2026-08-30",
        "expected_slots": 44160, "expected_observed": 42528, "expected_missing": 1632, "expected_gaps": 8}
    if any(config.get(key) != value for key, value in fixed.items()):
        raise ValueError("Real-fill protocol differs from the authorized method or scope")
    # 2. 产物只写入专用新目录，任何绝对路径或越出项目的路径均拒绝。
    for key in ["source", "gap_inventory", "base_config", "validation_directory", "data_directory", "report_directory"]:
        if not (PROJECT_ROOT/config[key]).resolve().is_relative_to(PROJECT_ROOT.resolve()):
            raise ValueError("All configured paths must stay inside the project")
    if not config["data_directory"].startswith("data_processed/power/real_imputation_") or not config["report_directory"].startswith("outputs/power_imputation/"):
        raise ValueError("Outputs must use isolated real-imputation directories")
    # 3. 数值参数逐项继承已经比较过的配置，而不是重新选择模型或调参。
    base = json.loads((PROJECT_ROOT/config["base_config"]).read_text(encoding="utf-8"))
    if config["n_imputations"] != base["n_imputations"]:
        raise ValueError("Draw count differs from the compared protocol")
    return config, {key: base[key] for key in MODEL_KEYS} | {"n_imputations": config["n_imputations"]}


def load_inputs(config):
    # 1. 只读原六列日历，核对连续15分钟位置、源状态、零值及缺失数量。
    frame = read_csv(PROJECT_ROOT/config["source"])
    times = pd.DatetimeIndex(frame[TIME])
    expected = pd.date_range(config["start_date"], pd.Timestamp(config["end_date"])+pd.Timedelta(hours=23, minutes=45), freq="15min")
    if not times.equals(expected) or len(frame) != config["expected_slots"]:
        raise ValueError("Power time axis differs from the registered full model window")
    missing = frame[TARGET].isna().to_numpy()
    if int(missing.sum()) != config["expected_missing"] or int((~missing).sum()) != config["expected_observed"]:
        raise ValueError("Source missing/observed counts changed")
    if not np.array_equal(frame.target_status.eq("observed"), ~missing) or not np.isfinite(frame.loc[~missing, TARGET]).all():
        raise ValueError("Original target status conflicts with power values")
    if not set(frame.target_status).issubset({"observed", "target_null", "missing_row"}):
        raise ValueError("Unexpected original target status")
    if not np.array_equal(frame.row_exists, ~frame.target_status.eq("missing_row")):
        raise ValueError("Original row-existence provenance conflicts with source status")
    # 2. 再从NaN推导缺口，逐段核对旧清单；旧建议字段不是当前填补命令。
    blocks = missing_blocks(frame[TARGET].to_numpy())
    inventory = read_csv(PROJECT_ROOT/config["gap_inventory"])
    if len(blocks) != config["expected_gaps"] or len(inventory) != len(blocks):
        raise ValueError("Real gap inventory changed")
    for block, gap in zip(blocks, inventory.itertuples()):
        if times[block[0]] != pd.Timestamp(gap.start_time) or times[block[-1]] != pd.Timestamp(gap.end_time) or len(block) != gap.missing_slots_15min:
            raise ValueError("Gap positions differ from the original inventory")
    return frame, inventory


def protection_snapshot(config):
    # 1. 与全量比较时冻结的原文件核对，发现数据换版则停止，而不是悄悄复用结论。
    directory = PROJECT_ROOT/config["validation_directory"]
    checks = json.loads((directory/"integrity_checks.json").read_text(encoding="utf-8"))
    if not checks["passed"] or checks["checked_cases"] != 32:
        raise ValueError("Compared method has no passing frozen validation audit")
    frozen = json.loads((directory/"frozen_artifacts.json").read_text(encoding="utf-8"))
    for relative, expected in frozen["source_hashes"].items():
        if digest(PROJECT_ROOT/relative) != expected:
            raise ValueError(f"Frozen original changed: {relative}")
    # 2. 保护源表、人工案例及三轮结果，不保护本轮新增目录，避免无意改写旧产物。
    paths = [PROJECT_ROOT/relative for relative in frozen["source_hashes"]]
    for root in [PROJECT_ROOT/"data_processed/power/imputation_validation_v0",
                 PROJECT_ROOT/"data_processed/power/imputation_validation_full_v2",
                 PROJECT_ROOT/"outputs/imputation_validation"]:
        paths.extend(path for path in root.rglob("*") if path.is_file())
    return {str(path.relative_to(PROJECT_ROOT)): digest(path) for path in sorted(set(paths))}


def check_protected(snapshot):
    # 只读验证原文件，任何新增流程导致的源文件变化都必须报错。
    if any(not (PROJECT_ROOT/path).is_file() or digest(PROJECT_ROOT/path) != value for path, value in snapshot.items()):
        raise ValueError("A protected source, mask, answer or old result was modified")


def build_export_frames(frame, inventory, result):
    # 1. 原六列保留一份，填补版另外保留原目标列及逐点插补标记。
    missing = frame[TARGET].isna().to_numpy()
    gaps = np.full(len(frame), "", dtype=object)
    for block, gap_id in zip(missing_blocks(frame[TARGET].to_numpy()), inventory.gap_id):
        gaps[block] = gap_id
    filled = frame.copy(deep=True)
    filled["target_renewable_power_observed"] = frame[TARGET]
    filled.loc[missing, TARGET] = result.point
    filled["is_imputed"], filled["gap_id"] = missing, gaps
    filled["value_origin"] = np.where(missing, "imputed", "observed")
    # 2. 区间只对原缺失点定义，观测点留空，不把已知值伪装成零宽概率区间。
    low, high = np.quantile(result.samples, [0.05, 0.95], axis=0)
    for name, values in {"imputation_lower90": low, "imputation_upper90": high,
            "imputation_sample_sd": result.samples.std(axis=0, ddof=1),
            "imputation_negative_probability": (result.samples < 0).mean(axis=0)}.items():
        filled[name] = np.nan
        filled.loc[missing, name] = values
    filled["imputed_point_negative"] = missing & filled[TARGET].lt(0).to_numpy()
    # 3. 100列对应100份完整数据，原观测在每一份中逐值保持不变。
    draws = np.broadcast_to(frame[TARGET].to_numpy()[:, None], (len(frame), result.samples.shape[0])).copy()
    draws[missing] = result.samples.T
    multiple = pd.DataFrame(draws, columns=[f"imputation_{i+1:03d}" for i in range(draws.shape[1])])
    for name, values in reversed([(TIME, frame[TIME]), ("is_imputed", missing), ("gap_id", gaps)]):
        multiple.insert(0, name, values)
    return filled, multiple


def gap_summary(frame, filled, inventory):
    # 按真实缺口汇总生成值及风险，不计算没有真实答案的MAE或覆盖率。
    rows = []
    for gap in inventory.itertuples():
        part = filled.loc[filled.gap_id.eq(gap.gap_id)]
        before = int((pd.to_datetime(frame[TIME]) < pd.Timestamp(gap.start_time)).sum())
        flags = []
        if len(part) > 96:
            flags.append("long_gap")
        if before <= 96:
            flags.append("only_one_day_of_left_history_in_window")
        if part.imputation_negative_probability.gt(0).any():
            flags.append("negative_gaussian_samples_retained")
        rows.append({"gap_id": gap.gap_id, "start_time": gap.start_time, "end_time": gap.end_time,
            "missing_slots_15min": len(part), "duration_days": len(part)/96, "source_pattern": gap.source_pattern,
            "point_min": float(part[TARGET].min()), "point_max": float(part[TARGET].max()),
            "mean_interval_width90": float((part.imputation_upper90-part.imputation_lower90).mean()),
            "negative_sample_fraction": float(part.imputation_negative_probability.mean()),
            "negative_point_count": int(part.imputed_point_negative.sum()), "review_flags": ";".join(flags)})
    return pd.DataFrame(rows)


def audit_frames(source, filled, multiple, result):
    # 1. 文件读回后独立重算所有列，尤其检查原观测、原缺失和100份数据是否错位。
    missing = source[TARGET].isna().to_numpy()
    if len(filled) != len(source) or len(multiple) != len(source):
        raise AssertionError("Export length changed")
    for column in source.columns:
        if column != TARGET:
            pd.testing.assert_series_equal(filled[column], source[column])
    np.testing.assert_array_equal(filled.loc[~missing, TARGET], source.loc[~missing, TARGET])
    np.testing.assert_array_equal(filled.target_renewable_power_observed, source[TARGET])
    np.testing.assert_array_equal(filled.is_imputed, missing)
    np.testing.assert_array_equal(multiple.is_imputed, missing)
    np.testing.assert_array_equal(multiple[TIME], source[TIME])
    np.testing.assert_array_equal(filled.loc[missing, TARGET], np.median(result.samples, axis=0))
    np.testing.assert_array_equal(filled.value_origin, np.where(missing, "imputed", "observed"))
    expected_gaps = np.full(len(source), "", dtype=object)
    for number, block in enumerate(missing_blocks(source[TARGET].to_numpy()), 1):
        expected_gaps[block] = f"G{number:03d}"
    np.testing.assert_array_equal(filled.gap_id.fillna(""), expected_gaps)
    np.testing.assert_array_equal(multiple.gap_id.fillna(""), expected_gaps)
    # 2. 100份的观测段必须等于原值，缺失段必须等于保存的原始未截断样本。
    columns = [f"imputation_{i+1:03d}" for i in range(result.samples.shape[0])]
    expected_observed = np.broadcast_to(source.loc[~missing, TARGET].to_numpy()[:, None], (int((~missing).sum()), len(columns)))
    np.testing.assert_array_equal(multiple.loc[~missing, columns], expected_observed)
    np.testing.assert_array_equal(multiple.loc[missing, columns], result.samples.T)
    if not np.isfinite(filled[TARGET]).all() or not np.isfinite(multiple[columns].to_numpy()).all():
        raise AssertionError("Filled power still contains NaN or infinity")
    # 3. 区间、负样本概率及负点标记必须能由100份原样重算，观测段区间应空白。
    for column, values in {"imputation_lower90": np.quantile(result.samples, 0.05, axis=0),
            "imputation_upper90": np.quantile(result.samples, 0.95, axis=0),
            "imputation_sample_sd": result.samples.std(axis=0, ddof=1),
            "imputation_negative_probability": (result.samples < 0).mean(axis=0)}.items():
        np.testing.assert_array_equal(filled.loc[missing, column], values)
        if filled.loc[~missing, column].notna().any():
            raise AssertionError("Known observations have fabricated probability intervals")
    np.testing.assert_array_equal(filled.imputed_point_negative, missing & filled[TARGET].lt(0).to_numpy())
    if not filled.gap_id.fillna("").equals(multiple.gap_id.fillna("")):
        raise AssertionError("Gap labels differ between filled versions")


def audit_run(config, base):
    # 1. 新进程读回源、参数快照、100份CSV和中位数CSV，重新生成样本验证可复现性。
    data, output = PROJECT_ROOT/config["data_directory"], PROJECT_ROOT/config["report_directory"]
    manifest = json.loads((output/"run_manifest.json").read_text(encoding="utf-8"))
    if manifest["config"] != config or manifest["model_parameters"] != base:
        raise ValueError("Saved run uses a different configuration")
    for relative, expected in manifest["code_hashes"].items():
        if digest(PROJECT_ROOT/relative) != expected:
            raise ValueError("Code changed since the saved run")
    check_protected(manifest["protected_hashes"])
    source, inventory = load_inputs(config)
    result = sample_real_gaps(pd.DatetimeIndex(source[TIME]), source[TARGET].to_numpy(), base, config["seed"])
    # 2. 原缺失版应与源表一致，中位数版和100份全时段数据共同校验。
    original = read_csv(data/"target_original_missing_15min.csv")
    pd.testing.assert_frame_equal(original, source)
    filled = read_csv(data/"target_filled_median_15min.csv")
    multiple = read_csv(data/"target_multiple_imputations_15min.csv")
    audit_frames(source, filled, multiple, result)
    expected_filled, _ = build_export_frames(source, inventory, result)
    expected_gaps = gap_summary(source, expected_filled, inventory)
    saved_gaps = read_csv(output/"gap_summary.csv")
    saved_gaps["review_flags"] = saved_gaps.review_flags.fillna("")
    pd.testing.assert_frame_equal(saved_gaps, expected_gaps)
    # 3. 生成文件自身也有指纹，不能把被修改的生成值误认为模型原输出。
    for relative, expected in manifest["output_hashes"].items():
        if digest(PROJECT_ROOT/relative) != expected:
            raise ValueError(f"Generated artifact changed: {relative}")
    checks = {"passed": True, "calendar_slots": len(source), "observations_unchanged": int(source[TARGET].notna().sum()),
        "real_missing_filled": int(source[TARGET].isna().sum()), "gap_count": len(inventory),
        "complete_imputations": len(DRAW_COLUMNS), "original_missing_copy_preserved": True,
        "all_33_original_zeros_preserved": int(source[TARGET].eq(0).sum()) == 33,
        "known_values_unchanged_in_all_100_versions": True, "joint_draws_reproduced_from_seed": True,
        "negative_samples_not_clipped": True, "protected_files_unchanged": True,
        "real_gap_mae_computable": False, "weather_used": False, "forecast_experiments_started": False}
    save_json(output/"integrity_checks.json", checks)
    return checks


def make_figure(frame, filled, inventory, output):
    # 科学图按各真实缺口展示已知端点、填补中位数及逐点区间，未知原值不能画成真值。
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False})
    times = pd.DatetimeIndex(frame[TIME])
    figure, axes = plt.subplots(4, 2, figsize=(17, 14), constrained_layout=True)
    for axis, gap in zip(axes.flat, inventory.itertuples()):
        region = (times >= pd.Timestamp(gap.start_time)-pd.Timedelta(days=1)) & (times <= pd.Timestamp(gap.end_time)+pd.Timedelta(days=1))
        marked = region & filled.is_imputed.to_numpy()
        axis.plot(times[region], frame.loc[region, TARGET], color="#333333", lw=1.1, label="原已知值")
        axis.plot(times[marked], filled.loc[marked, TARGET], color="#167D9A", lw=1.3, label="插补中位数")
        axis.fill_between(times[marked], filled.loc[marked, "imputation_lower90"], filled.loc[marked, "imputation_upper90"],
                          color="#DEAE52", alpha=0.3, label="未校准90%逐点区间")
        axis.axhline(0, color="#AAAAAA", lw=0.6)
        axis.set_title(f"{gap.gap_id}  {gap.start_time[:10]}起  连续缺{gap.duration_days:g}天", fontsize=11)
        axis.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3, maxticks=5))
        axis.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d\n%H:%M"))
        axis.set_ylabel("源字段数值", fontsize=9)
        axis.tick_params(labelsize=8)
        axis.grid(alpha=0.15)
    axes.flat[0].legend(fontsize=8, loc="upper left")
    figure.savefig(output/"real_gaps_overview.png", dpi=160)
    plt.close(figure)


def write_report(config, summary, gaps, output):
    # 结果报告明确只完成历史重建，未对未知真值伪造精度或覆盖率。
    rows = [f"| {g.gap_id} | {g.start_time[:10]} | {g.duration_days:g} | {g.missing_slots_15min} | {g.point_min:.2f} | {g.point_max:.2f} | {g.negative_sample_fraction:.2%} |" for g in gaps.itertuples()]
    text = f"""# 真实出力缺口填补结果

采用日周期回归+AR(1) MI；2025-05-28至2026-08-30，44,160个连续15分钟位置。
42,528个已知值全部参与拟合且保持原值；8段真实缺口、1,632点已填入新版本，源文件未覆盖。
每份共享同一组模型参数，再对8段残差桥抽样，得到100份完整数据。没有使用天气或启动出力预测实验。

## 查看文件

数据在 `{config['data_directory']}/`：
- `target_original_missing_15min.csv`：保留真实NaN的原六列版本。
- `target_filled_median_15min.csv`：`target_renewable_power`为补后完整值，`target_renewable_power_observed`保留源值及NaN。
- `target_multiple_imputations_15min.csv`：100列代表100份完整数据。每列均保留全部已知值，不是只导出缺口。

`is_imputed=True`表示模型生成，不能称作实测值。`target_status`和`row_exists`仍描述原源文件状态，不因补全而改成observed。
区间、样本标准差和负概率仅在原缺失位置定义，已知位置留空。原33个零值均保留。

## 缺口汇总

| 缺口 | 开始日期 | 天数 | 点数 | 中位数最小 | 中位数最大 | 负样本率 |
|---|---|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

生成抽样值共{summary['generated_values']:,}个，负值{summary['negative_sample_count']:,}个（{summary['negative_sample_fraction']:.2%}）。
中位数版本的新增负值为{summary['negative_point_count']}个。所有负样本原样保留，不裁零、不选择性重抽。
真实缺口没有原值，不能计算这8段的MAE或实际覆盖率。人工验证中AR(1) MI覆盖不足及非负性问题没有被本次填补自动解决。

## 与人工比较的关系

模型沿用三阶日周期、一阶周周期、趋势、相同先验和rho网格，没有加入季节项、气象或新模型。
人工比较按每个案例缺口中点设趋势零点；本次对全部真实缺口联合建模，统一以完整时间窗中点为零点。
14天仅为趋势数值单位，不限制拟合范围。该参考点和随机种子记录在配置及参数文件中，不把真实填补称为旧案例逐值复现。
G001左侧在本时间窗内仅有1天观测，且多段缺口长达2至4天，需要保留单独查看和不确定性标记。

## 使用边界

源字段单位和实际/预测口径仍待确认，图表只使用源字段数值。仅填新能源合计列，不构造独立风电或光伏出力。
全时段观测用于离线重建，包括原来预留的日期。后续独立预测评估需要按当次数据分区重新处理，不能直接宣称无测试信息。
中位数版只是一条便于查看的代表序列，不等于保留100份插补不确定性，更不等于新增真实标签。

## 复现

配置：`configs/power_real_imputation_v1.json`。
正式入口：`src/preprocess/fill_power_real_missing.py`；数学过程：`src/preprocess/power_real_imputation_methods.py`，各逻辑块附中文注释。
使用项目`.venv-imputation`运行 `python -m src.preprocess.fill_power_real_missing --stage audit`，重新生成样本并读回核验，不重做旧实验。
质量检查、参数抽样、源文件与产物指纹均保存在本结果目录。
"""
    (output/"填补说明.md").write_text(text, encoding="utf-8")


def fill(config, base):
    # 1. 防止覆盖已有运行。已完成时只审计，不清空目录或重写随机结果。
    data, output = PROJECT_ROOT/config["data_directory"], PROJECT_ROOT/config["report_directory"]
    if data.exists() or output.exists():
        if (output/"run_manifest.json").is_file():
            return audit_run(config, base)
        raise FileExistsError("Partial real-imputation output exists; review before rerunning")
    source, inventory = load_inputs(config)
    protected = protection_snapshot(config)
    data.mkdir(parents=True)
    output.mkdir(parents=True)
    save_json(output/"run_status.json", {"stage": "sampling", "run_id": config["run_id"]})
    # 2. 所有真实缺失同时保留NaN后一次拟合，不读取人工答案、不调用旧验证入口。
    result = sample_real_gaps(pd.DatetimeIndex(source[TIME]), source[TARGET].to_numpy(), base, config["seed"],
                              progress=lambda message: print(message, flush=True))
    filled, multiple = build_export_frames(source, inventory, result)
    audit_frames(source, filled, multiple, result)
    # 3. 输出两份用户主数据及100份完整MI，UTF-8 BOM方便Excel读取，精度不人为截断。
    print("正在保存原缺失版、中位数版和100份完整MI列", flush=True)
    source.to_csv(data/"target_original_missing_15min.csv", index=False, encoding="utf-8-sig")
    filled.to_csv(data/"target_filled_median_15min.csv", index=False, encoding="utf-8-sig")
    multiple.to_csv(data/"target_multiple_imputations_15min.csv", index=False, encoding="utf-8-sig", chunksize=5000)
    # 4. gzip仅为可选体积压缩，内容与普通CSV一致，普通CSV仍留在本地。
    for name in ["target_filled_median_15min.csv", "target_multiple_imputations_15min.csv"]:
        with (data/name).open("rb") as src, gzip.open(data/(name+".gz"), "wb", compresslevel=6) as dst:
            shutil.copyfileobj(src, dst)
    # 5. 保存全部参数后验和每份抽样参数，未来可以核对“已有数据如何影响生成”。
    save_json(output/"posterior_diagnostics.json", result.diagnostics)
    parameter_rows = []
    for draw in result.diagnostics["parameter_draws"]:
        parameter_rows.append({key: value for key, value in draw.items() if key != "beta_standardized"} |
            {f"beta_{i:02d}_standardized": value for i, value in enumerate(draw["beta_standardized"])})
    pd.DataFrame(parameter_rows).to_csv(output/"parameter_draws.csv", index=False, encoding="utf-8-sig")
    gaps = gap_summary(source, filled, inventory)
    gaps.to_csv(output/"gap_summary.csv", index=False, encoding="utf-8-sig")
    make_figure(source, filled, inventory, output)
    # 6. 源文件保护与产物元数据属于本轮记录，不修改model_window_v0的旧scope摘要。
    summary = {"run_id": config["run_id"], "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "calendar_slots": len(source), "observed_preserved": int(source[TARGET].notna().sum()),
        "filled_slots": int(source[TARGET].isna().sum()), "gap_count": len(inventory), "n_imputations": 100,
        "generated_values": int(result.samples.size), "negative_sample_count": int((result.samples < 0).sum()),
        "negative_sample_fraction": float((result.samples < 0).mean()),
        "negative_point_count": int(filled.imputed_point_negative.sum()), "weather_used": False,
        "real_gap_truth_available": False, "forecast_experiments_started": False,
        "original_zero_count": int(source[TARGET].eq(0).sum()),
        "software": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__}}
    save_json(output/"quality_summary.json", summary)
    write_report(config, summary, gaps, output)
    check_protected(protected)
    code_paths = ["src/preprocess/power_real_imputation_methods.py", "src/preprocess/fill_power_real_missing.py",
                  "src/preprocess/power_imputation_methods.py"]
    generated = [path for directory in [data, output] for path in directory.rglob("*") if path.is_file() and path.name != "run_status.json"]
    manifest = {"config": config, "model_parameters": base, "protected_hashes": protected,
        "code_hashes": {name: digest(PROJECT_ROOT/name) for name in code_paths},
        "output_hashes": {str(path.relative_to(PROJECT_ROOT)): digest(path) for path in generated}}
    save_json(output/"run_manifest.json", manifest)
    # 7. 读取真正落盘文件并由种子重算，不以内存结果代替交付检查。
    checks = audit_run(config, base)
    save_json(output/"run_status.json", {"stage": "complete", "run_id": config["run_id"], "audit_passed": True})
    return summary | {"audit": checks}


def main():
    # 只有明确执行此入口才会填真实缺口；导入模块、运行旧实验都不会启动本任务。
    parser = argparse.ArgumentParser(description="Fill authorized real power gaps with full-period Bayesian AR(1) MI")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--stage", choices=["fill", "audit"], default="audit")
    args = parser.parse_args()
    config, base = load_protocol(args.config)
    result = fill(config, base) if args.stage == "fill" else audit_run(config, base)
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
