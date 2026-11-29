"""出力插补的人工遮挡验证入口；没有真实缺口填补命令。

运行顺序:
  python -m src.evaluation.run_power_imputation_validation --stage prepare
  python -m src.evaluation.run_power_imputation_validation --stage compare

prepare 将遮挡输入和答案分开保存；compare 先预测，再读取答案评分。
所有模型只读取出力和时间，既不读取925点天气，也不训练出力预测器。
"""

# 阅读入口：先看末尾 main，再看 prepare（准备样本）和 compare（方法比较）。
# select_cases解释32个案例怎么来；具体五种方法位于power_imputation_methods.py。
from __future__ import annotations

# 一、基础工具：解析命令、读取配置、计算文件指纹、计时与记录日期。
import argparse
import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

# 二、数值与绘图工具。Agg模式只保存图片，不弹出图形窗口或启动服务。
import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy

# 三、只引入出力路径和插补函数；这里没有天气文件或新能源预测模型入口。
from src.paths import PROJECT_ROOT, POWER_SOURCE
from src.preprocess.power_imputation_methods import METHOD_LABELS, impute_case


# 四、集中定义配置路径、季节和字段名，避免同一列在不同步骤中叫不同名字。
# 季节按月份划分：春3-5、夏6-8、秋9-11、冬12-2。
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "power_imputation_validation_v0.json"
SEASONS = {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring",
           5: "spring", 6: "summer", 7: "summer", 8: "summer", 9: "autumn",
           10: "autumn", 11: "autumn"}
SEASON_LABELS = {"spring": "春", "summer": "夏", "autumn": "秋", "winter": "冬"}
TARGET = "target_renewable_power"
TIME = "valid_time_local"


# 工具1：给文件算内容指纹。后面用它证明源出力、遮挡窗口和答案未被改写。
def sha256(path: Path) -> str:
    # 分块读取，避免为了核验一个大文件把它整体装入内存。
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


# 工具2：对配置按键名排序后算指纹；只有参数相同才允许复用已有案例。
def json_hash(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


# 工具3：保存元数据。保留中文；禁止把NaN写成不符合标准的JSON数值。
def save_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


# 步骤一：读取并检查实验规则。这里的检查是范围限制，不参与插补数值计算。
def load_config(path: Path) -> dict:
    # 1. 读取JSON，首先禁止天气输入与真实缺口填补。
    config = json.loads(path.read_text(encoding="utf-8"))
    if config["weather_allowed"] or config["real_gap_filling_allowed"]:
        raise ValueError("This runner forbids weather and real-gap filling")
    # 2. 遮挡长度必须是本轮约定的1-4天，概率方法要保留多份样本。
    if config["gap_days"] != [1, 2, 3, 4] or config["n_imputations"] < 20:
        raise ValueError("Expected 1-4 day gaps and at least 20 probability draws")
    # 3. 检查AR候选系数不重复且小于1，以保证平稳方差公式有意义。
    if len(config["rho_grid"]) != len(set(config["rho_grid"])) or any(
        not 0 <= rho < 1 for rho in config["rho_grid"]
    ):
        raise ValueError("The discrete AR prior grid must be unique and stationary")
    # 4. 方法、点估计和区间口径提前固定，避免看结果后改成有利指标。
    if not all(method in METHOD_LABELS for method in config["methods"]):
        raise ValueError("Unknown method")
    if config["point_estimate"] != "sample_median" or config["interval_probability"] != 0.9:
        raise ValueError("This protocol fixes the point median and 90% interval")
    # 固定输入、固定开发/留出边界；不能用一次运行悄悄扩大实验范围。
    if config["start_date"] != "2025-05-28" or config["end_date"] != "2026-08-30":
        raise ValueError("Unexpected source window")
    if not config["start_date"] < config["holdout_start"] <= config["end_date"]:
        raise ValueError("Invalid chronological holdout")
    # 5. 所有路径必须在项目内部，且样本、结果不能写进原始出力目录。
    for key in ("source", "sample_directory", "output_directory"):
        resolved = (PROJECT_ROOT / config[key]).resolve()
        if not resolved.is_relative_to(PROJECT_ROOT.resolve()):
            raise ValueError("All paths must stay inside this project")
    if not config["source"].startswith("data_processed/power/"):
        raise ValueError("Only the power input is allowed")
    if not config["sample_directory"].startswith("data_processed/power/imputation_validation"):
        raise ValueError("Sample output must not overwrite source power data")
    if not config["output_directory"].startswith("outputs/imputation_validation/"):
        raise ValueError("Validation output must be isolated")
    return config


# 步骤二：核对完整时间轴。真实缺口保留NaN，不能先删行再把两侧拼起来。
def load_calendar(config: dict) -> pd.DataFrame:
    # 1. 读出力副本并把时间列转为日期类型，不改写文件。
    frame = pd.read_csv(PROJECT_ROOT / config["source"], parse_dates=[TIME])
    # 不把 weather_hour_local 等其他字段交给方法，避免误用气象信息。
    frame = frame[[TIME, TARGET, "target_status"]].copy()
    # 2. 与完整15分钟日历逐项对照，发现乱序、缺行或重复时间就停止。
    expected = pd.date_range(config["start_date"], pd.Timestamp(config["end_date"]) + pd.Timedelta(hours=23, minutes=45), freq="15min")
    if not np.array_equal(frame[TIME].to_numpy(), expected.to_numpy()):
        raise ValueError("Source must be an ordered, continuous 15-minute calendar")
    # 3. 源状态与是否有数值必须一致，非空值不能含无穷大。
    if not frame["target_status"].eq("observed").equals(frame[TARGET].notna()):
        raise ValueError("Source status disagrees with its numeric target")
    if not np.isfinite(frame.loc[frame[TARGET].notna(), TARGET]).all():
        raise ValueError("Non-finite source values")
    # 4. 核对固定数据版本的总点数及真实缺失数，防止换数据却沿用旧方案。
    if len(frame) != config["expected_source_slots"] or int(frame[TARGET].isna().sum()) != config["expected_real_missing_slots"]:
        raise ValueError("Source counts changed; review the registered protocol first")
    return frame


def select_cases(calendar: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, dict]:
    """按季节和长度平衡抽样。遮挡块彼此不重叠，周围允许共享已知背景。

    每个案例的前后14天必须原本完整。这保证比较方法而不是混入其他
    真实缺口；同时意味着这只是内部缺口验证，不能外推到序列边缘。
    """
    # 1. 排除最终留出期；把每96点看成一天，只有96点全非空才算完整日。
    dev = calendar.loc[calendar[TIME] < pd.Timestamp(config["holdout_start"])]
    complete = dev[TARGET].notna().to_numpy().reshape(-1, 96).all(axis=1)
    days = pd.DatetimeIndex(dev[TIME].iloc[::96])
    margin = config["context_days_each_side"]
    # 2. 枚举候选遮挡起点。缺口属于同一季节，并且缺口及前后14天原本全有值。
    # 这样得到“有标准答案”的验证任务，不会混入真实缺失。
    candidates = {}
    for season in SEASON_LABELS:
        for length in config["gap_days"]:
            eligible = []
            # 从留有完整前文的位置开始，到仍留有完整后文的位置结束。
            for start in range(margin, len(days) - margin - length + 1):
                if all(SEASONS[days[i].month] == season for i in range(start, start + length)) and complete[start-margin:start+length+margin].all():
                    eligible.append(start)
            candidates[(season, length)] = eligible
    # 3. 固定随机种子，让第一次选择出的32个窗口能被另一台机器重复生成。
    chosen = []
    rng = np.random.default_rng(config["seed"])
    for season in SEASON_LABELS:
        # 先放长缺口；如果贪心布置堵住短缺口，固定随机种子下重新布置。
        for attempt in range(1000):
            # 每次尝试重新安排本季节，occupied记录已经被其他案例遮挡的日期。
            occupied: set[int] = set()
            local = []
            for length in sorted(config["gap_days"], reverse=True):
                for repeat in range(config["cases_per_season_per_length"]):
                    # 只保留不与已选遮挡块重叠的起点；背景窗口允许重叠。
                    options = [s for s in candidates[(season, length)] if not occupied.intersection(range(s, s + length))]
                    if not options:
                        break
                    # 从合格起点中随机选一个，同时记录缺口与背景的起止日期。
                    start = int(rng.choice(options))
                    occupied.update(range(start, start + length))
                    local.append({"season": season, "gap_days": length, "repeat": repeat + 1,
                                  "start": days[start], "end": days[start + length - 1] + pd.Timedelta(hours=23, minutes=45),
                                  "context_start": days[start-margin],
                                  "context_end": days[start+length+margin-1] + pd.Timedelta(hours=23, minutes=45)})
            # 四种长度各选两次：一个季节8案例。凑齐才接受，否则重新尝试。
            if len(local) == len(config["gap_days"]) * config["cases_per_season_per_length"]:
                chosen.extend(local)
                break
        # 1000次仍凑不齐就明确报错，不静默降低案例数。
        else:
            raise ValueError(f"Cannot place the planned non-overlapping masks for {season}")
    # 4. 按日期统一编号C001至C032，清单是所有方法共同使用的唯一窗口定义。
    manifest = pd.DataFrame(chosen).sort_values(["start", "gap_days"]).reset_index(drop=True)
    manifest.insert(0, "case_id", [f"C{i+1:03d}" for i in range(len(manifest))])
    candidate_counts = {f"{season}_{length}d": len(values) for (season, length), values in candidates.items()}
    return manifest, candidate_counts


# 工具4：列出不能变的出力、原始CSV、数据口径及真实缺口清单，逐一算指纹。
def protected_hashes(config: dict) -> dict:
    paths = [PROJECT_ROOT / config["source"], POWER_SOURCE,
             PROJECT_ROOT / "data_processed/power/model_window_v0/scope_summary.json",
             PROJECT_ROOT / "data_processed/power/missing_gap_inventory.csv"]
    return {str(path.relative_to(PROJECT_ROOT)): sha256(path) for path in paths if path.exists()}


# 工具5：输出用户可查看的执行表，最后一项“真实填补”始终是“不执行”。
def execution_table(output: Path, phase: str) -> None:
    # 按准备、比较中、比较完成三个状态更新前四项任务。
    status = {"prepared": ["完成", "完成", "待执行", "待执行"],
              "comparing": ["完成", "完成", "执行中", "待执行"],
              "compared": ["完成", "完成", "完成", "完成"]}[phase]
    # 每行写明工作、产物和状态，Markdown与CSV使用同一份rows，防止内容不一致。
    rows = [
        ("1", "核对出力与时间边界", "连续15分钟时间轴、真实缺口、留出期", status[0]),
        ("2", "固定人工缺口", "32案例；遮挡输入与答案分开；固定随机种子", status[1]),
        ("3", "同条件比较5种方法", "逐案例误差、概率样本、运行时间与诊断", status[2]),
        ("4", "汇总验证结果", "分缺口长度及季节统计、对照图、初步候选", status[3]),
        ("5", "实际填补真实缺口", "本轮没有实现此入口，真实缺口保持为空", "不执行"),
    ]
    # 将执行表保存为可阅读文档，并额外导出可在Excel查看的CSV。
    text = "# 出力插补验证执行表\n\n| 步骤 | 工作 | 交付与检查 | 状态 |\n|---|---|---|---|\n"
    text += "\n".join("| " + " | ".join(row) + " |" for row in rows)
    text += "\n\n禁止输入天气，禁止改写原始出力，禁止启动新能源预测/选点实验。\n"
    (output / "执行表.md").write_text(text, encoding="utf-8")
    pd.DataFrame(rows, columns=["step", "work", "deliverable_and_check", "status"]).to_csv(output / "execution_table.csv", index=False, encoding="utf-8-sig")


# 步骤三：准备验证样本。这一步只遮挡数据和保存答案，不拟合任何插补模型。
def prepare(config: dict) -> dict:
    # 1. 分开定义样本目录、结果目录、样本版本信息的位置。
    sample_dir = PROJECT_ROOT / config["sample_directory"]
    output = PROJECT_ROOT / config["output_directory"]
    metadata_path = sample_dir / "sample_metadata.json"
    # 2. 已有样本时核对配置、源数据和每个文件指纹，全部一致才复用。
    # 因此每种方法、每次重跑都不会重新随机挑一批有利的窗口。
    if metadata_path.exists():
        old = json.loads(metadata_path.read_text(encoding="utf-8"))
        if old["config_sha256"] != json_hash(config) or old["protected_hashes"] != protected_hashes(config):
            raise ValueError("Existing samples belong to a different configuration/source")
        # 输入和答案都核对，避免窗口相同但答案或背景数值已被改动。
        for name, digest in old["sample_hashes"].items():
            if sha256(sample_dir / name) != digest:
                raise ValueError(f"Existing validation sample changed: {name}")
        return old
    # 3. 首次运行才核对源日历、挑选窗口，再创建独立样本与答案子目录。
    calendar = load_calendar(config)
    manifest, counts = select_cases(calendar, config)
    sample_dir.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    (sample_dir / "inputs").mkdir(exist_ok=True)
    (sample_dir / "answers").mkdir(exist_ok=True)
    # 4. 先保存固定案例清单，然后逐案例提取“前14天+缺口+后14天”。
    manifest.to_csv(sample_dir / "cases.csv", index=False, date_format="%Y-%m-%dT%H:%M", encoding="utf-8-sig")
    for case in manifest.to_dict("records"):
        context = calendar.loc[calendar[TIME].between(case["context_start"], case["context_end"])].copy()
        # 4.1 mask为True的正是人工遮挡窗口，所有方法以后共用这个mask。
        mask = context[TIME].between(case["start"], case["end"])
        inputs = context[[TIME]].copy()
        inputs["input_power"] = context[TARGET].mask(mask)
        inputs["artificial_mask"] = mask
        # 4.2 模型输入把答案改为NaN；原值单独保存到answers，而非放在输入旁边。
        answers = context.loc[mask, [TIME, TARGET]].rename(columns={TARGET: "answer_power"})
        inputs.to_csv(sample_dir / "inputs" / f"{case['case_id']}.csv.gz", index=False, date_format="%Y-%m-%dT%H:%M")
        answers.to_csv(sample_dir / "answers" / f"{case['case_id']}.csv.gz", index=False, date_format="%Y-%m-%dT%H:%M")
    # 5. 对清单、输入、答案生成指纹，记录案例数、遮挡数、原始真实缺失数。
    hashes = {str(path.relative_to(sample_dir)): sha256(path) for path in sorted(sample_dir.rglob("*.csv*"))}
    metadata = {
        "run_id": config["run_id"], "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "config_sha256": json_hash(config), "protected_hashes": protected_hashes(config),
        "sample_hashes": hashes, "cases": len(manifest), "candidate_counts": counts,
        "artificial_missing_slots": int(manifest["gap_days"].sum() * 96),
        "source_slots": len(calendar), "real_missing_slots": int(calendar[TARGET].isna().sum()),
        "holdout_start": config["holdout_start"], "holdout_used_for_comparison": False,
        "weather_used": False, "real_gaps_filled": False,
        "task": "offline internal-gap reconstruction; not operational forecasting",
    }
    # 6. 保存不可混淆的版本说明和执行表，终端只汇报准备完成，不填真实缺口。
    save_json(metadata_path, metadata)
    save_json(output / "config_snapshot.json", config)
    execution_table(output, "prepared")
    print(f"PREPARED {len(manifest)} cases; {metadata['artificial_missing_slots']} hidden points; real gaps untouched", flush=True)
    return metadata


# 步骤四：评分函数。只有插补已结束后才把答案传到这里，答案不回流给模型。
def score_imputation(truth: np.ndarray, result, normalizer: float, left: float, right: float) -> dict:
    # 1. 检查输出长度及有限性，再计算逐点误差；误差为“估计值减原值”。
    prediction = result.point
    if prediction.shape != truth.shape or not np.isfinite(prediction).all():
        raise ValueError("Invalid model prediction")
    difference = prediction - truth
    denominator = float(np.abs(truth).sum())
    # 2. MAE/RMSE衡量数值误差；积分偏差衡量缺口总量偏差；爬坡比较相邻变化。
    # normalizer来自可见背景，不是装机容量；乘0.25只是15分钟换算成小时。
    score = {
        "mae": float(np.abs(difference).mean()), "rmse": float(np.sqrt(np.mean(difference**2))),
        "nmae_context_pct": float(np.abs(difference).mean() / normalizer * 100),
        "integral_bias_source_unit_hour": float(difference.sum() * 0.25),
        "abs_integral_bias_pct": float(abs(difference.sum()) / denominator * 100) if denominator else np.nan,
        "ramp_mae": float(np.mean(np.abs(np.diff(np.r_[left, prediction, right]) - np.diff(np.r_[left, truth, right])))),
        "boundary_mae": float(np.mean(np.abs(difference[[0, -1]]))),
        "point_negative_fraction": float(np.mean(prediction < 0)),
    }
    # 3. 只有概率方法才有区间和CRPS，不给确定性插值捏造不确定性区间。
    if result.samples is not None:
        samples = result.samples
        low, high = np.quantile(samples, [0.05, 0.95], axis=0)
        # CRPS 的经验分布公式，排序避免构造100x100x缺口长度的大矩阵。
        ordered = np.sort(samples, axis=0)
        count = len(samples)
        coefficients = (2 * np.arange(1, count + 1) - count - 1)[:, None]
        crps = np.mean(np.abs(samples - truth), axis=0) - np.sum(coefficients * ordered, axis=0) / count**2
        # 统计有多少原值落在名义90%逐点区间内，并报告区间宽度和负样本率。
        score.update({"coverage90": float(np.mean((truth >= low) & (truth <= high))),
                      "width90": float(np.mean(high - low)), "crps": float(np.mean(crps)),
                      "sample_negative_fraction": float(np.mean(samples < 0))})
    return score


# 步骤五：画已经完成的比较结果；这里读答案是为画对照线，不参与拟合。
def make_figures(output: Path, samples: Path, manifest: pd.DataFrame, metrics: pd.DataFrame, predictions: pd.DataFrame) -> None:
    # 1. 设置中文字体、固定各方法颜色和输出目录，保证不同图里的颜色一致。
    plt.rcParams.update({"font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"], "axes.unicode_minus": False, "font.size": 10})
    colors = dict(zip(METHOD_LABELS, ["#737373", "#b27325", "#467c64", "#8b62a1", "#257d9d"]))
    figure_dir = output / "figures"
    figure_dir.mkdir(exist_ok=True)
    # 2. 左图：每种长度8个案例的平均MAE；右图：概率方法的区间覆盖率。
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), constrained_layout=True)
    for method in METHOD_LABELS:
        grouped = metrics.loc[metrics.method.eq(method)].groupby("gap_days").mae.mean()
        axes[0].plot(grouped.index, grouped.values, marker="o", label=METHOD_LABELS[method], color=colors[method])
    # 明确标注源单位待核实，不能把这条出力的数值未经核实当成MW。
    axes[0].set(xlabel="连续缺失天数", ylabel="MAE（源出力单位，待核实）", title="相同人工缺口上的恢复误差", xticks=[1, 2, 3, 4])
    axes[0].legend(fontsize=8)
    # 仅比较两个有概率样本的方法；横虚线表示目标覆盖率，不是实际覆盖率。
    for method in ["calendar_mi", "calendar_ar1_mi"]:
        grouped = metrics.loc[metrics.method.eq(method)].groupby("gap_days").coverage90.mean()
        axes[1].plot(grouped.index, grouped.values * 100, marker="o", label=METHOD_LABELS[method], color=colors[method])
    axes[1].axhline(90, color="#555555", linestyle="--", label="名义90%")
    axes[1].set(xlabel="连续缺失天数", ylabel="实际覆盖率（%）", title="90%逐时刻插补区间覆盖率", xticks=[1, 2, 3, 4], ylim=(0, 103))
    axes[1].legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.2)
    # 保存误差与覆盖率总览，然后关闭画布释放内存。
    fig.savefig(figure_dir / "comparison.png", dpi=170)
    plt.close(fig)

    # 3. 另画四种长度的具体曲线，展示相同缺口里五种估计和原值的区别。
    fig, axes = plt.subplots(4, 1, figsize=(12, 12), constrained_layout=True)
    # 每种长度固定取按时间排序的第一个案例；不按误差挑好看的案例。
    for length, ax in zip([1, 2, 3, 4], axes):
        # 3.1 取预定案例，读取遮挡输入与答案，只展示缺口前后各一天的局部。
        case = manifest.loc[manifest.gap_days.eq(length)].iloc[0]
        inputs = pd.read_csv(samples / "inputs" / f"{case.case_id}.csv.gz", parse_dates=[TIME])
        answers = pd.read_csv(samples / "answers" / f"{case.case_id}.csv.gz", parse_dates=[TIME])
        start, end = pd.Timestamp(case.start), pd.Timestamp(case.end)
        context = inputs.loc[inputs[TIME].between(start - pd.Timedelta(days=1), end + pd.Timedelta(days=1))]
        # 3.2 灰线是模型可见背景，黑线是评分时才揭开的原值。
        ax.plot(context[TIME], context.input_power, color="#666666", lw=1, label="可见出力")
        ax.plot(answers[TIME], answers.answer_power, color="#171717", lw=1.8, label="遮挡前原值")
        # 3.3 每个方法只取同一case_id的输出；AR(1)阴影是90%逐时刻区间。
        for method in METHOD_LABELS:
            part = predictions.loc[predictions.case_id.eq(case.case_id) & predictions.method.eq(method)]
            ax.plot(part[TIME], part.prediction, color=colors[method], lw=1, label=METHOD_LABELS[method])
            if method == "calendar_ar1_mi":
                ax.fill_between(part[TIME], part.lower90, part.upper90, color=colors[method], alpha=0.12, label="AR(1) 90%逐点区间")
        # 3.4 背景浅色标明人工缺失范围，横轴保留实际日期和时刻。
        ax.axvspan(start, end, color="#d6b355", alpha=0.09)
        ax.set(title=f"{case.case_id} | 连续缺{length}天 | {start:%Y-%m-%d}", ylabel="源出力单位")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d\n%H:%M"))
        ax.grid(alpha=0.2)
    # 4. 全图共用一份图例，保存示例图；不按结果好坏挑选展示案例。
    axes[0].legend(ncol=4, fontsize=8, loc="upper left")
    fig.savefig(figure_dir / "example_gaps.png", dpi=170)
    plt.close(fig)


# 步骤六：把结果写成中文报告，区分点误差、概率质量和结论适用边界。
def write_report(output: Path, manifest: pd.DataFrame, metrics: pd.DataFrame, summary: dict) -> None:
    # 1. 每个案例等权平均，按提前约定的MAE排序，不根据结果换排序指标。
    means = metrics.groupby("method").agg(cases=("case_id", "size"), mae=("mae", "mean"), rmse=("rmse", "mean"),
                                           nmae_context_pct=("nmae_context_pct", "mean"), abs_integral_bias_pct=("abs_integral_bias_pct", "mean"), ramp_mae=("ramp_mae", "mean"))
    means = means.sort_values("mae")
    means.to_csv(output / "method_summary.csv", encoding="utf-8-sig")
    # 2. 分长度、分季节另存明细，避免总体平均掩盖某个季节或长缺口的失败。
    by_length = metrics.groupby(["gap_days", "method"]).mean(numeric_only=True)
    by_length.to_csv(output / "by_gap_length.csv", encoding="utf-8-sig")
    metrics.groupby(["season", "method"]).mean(numeric_only=True).to_csv(output / "by_season.csv", encoding="utf-8-sig")
    # 3. 将数值汇总转为Markdown表格文本，下面的大字符串是报告正文模板。
    rows = ["| 方法 | 案例数 | 平均MAE | 平均RMSE | 归一化MAE% | 积分偏差绝对值% | 爬坡MAE |", "|---|---:|---:|---:|---:|---:|---:|"]
    for method, row in means.iterrows():
        rows.append(f"| {METHOD_LABELS[method]} | {int(row.cases)} | {row.mae:.2f} | {row.rmse:.2f} | {row.nmae_context_pct:.2f} | {row.abs_integral_bias_pct:.2f} | {row.ramp_mae:.2f} |")
    # 4. 概率方法单独汇总覆盖率、宽度、CRPS与负样本率，不只看一条平均曲线。
    probability = []
    for method in ["calendar_mi", "calendar_ar1_mi"]:
        part = metrics.loc[metrics.method.eq(method)]
        probability.append(f"| {METHOD_LABELS[method]} | {part.coverage90.mean()*100:.1f}% | {part.width90.mean():.2f} | {part.crps.mean():.2f} | {part.sample_negative_fraction.mean()*100:.2f}% |")
    # 5. 对每种缺口长度列出本轮最低MAE候选，但不据此自动填补真实缺口。
    length_rows = []
    for length in [1, 2, 3, 4]:
        part = by_length.loc[length].sort_values("mae")
        length_rows.append(f"| {length}天 | {METHOD_LABELS[part.index[0]]} | {part.iloc[0].mae:.2f} |")
    # 6. 以下整块是中文报告模板，不是新一轮拟合；插入上面算好的表格与图路径。
    text = f"""# 出力缺失人工遮挡验证报告

本轮仅比较验证；真实缺失的 {summary['real_missing_slots']} 个点没有填补，原始文件哈希校验通过。未读取天气、未进行气象选点或新能源预测实验。

## 验证口径

- 数据窗口：2025-05-28至2026-08-30，15分钟；目标为源文件的新能源合计字段，单位及实际/预测口径仍待确认。
- 开发区间：2025-05-28至2026-05-31；2026-06-01起的最终留出期没有参与抽样、拟合、排名。
- {len(manifest)}个案例：四季各覆盖1、2、3、4天缺口，每个季节与长度组合2个案例。目标遮挡块互不重叠，但背景窗口可重叠，不能视为完全独立试验。
- 各方法均只使用同一案例中缺口前后各14天的可见出力和时间。上下文原本完整，模拟缺口原值已隔离保存。
- 这是离线内部缺口重建，允许利用缺口后已知背景；不是当时可执行的日前预测。真实序列边缘、周边也缺失或异常停机造成的缺失，尚未验证。
- 概率方法每案例100份后验补全，以逐点中位数评分；区间为5%-95%逐点分位数，不是整条轨迹的同时置信带。
- 日内3阶傅里叶、周内1阶傅里叶与局部线性趋势。高斯创新模型未强制非负，负样本率作为模型缺陷报告，没有静默裁剪。
- AR(1)系数采用配置所列离散均匀先验网格，网格内积分参数不确定性；不是连续rho后验，也不是通用状态空间算法或MICE。

## 方法比较

主排序预先固定为各案例MAE的等权均值；每个长度和季节权重相同，不代表真实缺口长度频率。
归一化MAE以该案例可见上下文的平均绝对出力为分母，不是装机容量归一化。
积分为出力乘0.25小时的和，单位未确认前不称MWh。爬坡误差包含缺口两端连接。

{chr(10).join(rows)}

## 分缺口长度的最低MAE候选

| 缺口长度 | 本轮最低MAE方法 | MAE |
|---|---|---:|
{chr(10).join(length_rows)}

## 不确定性检查

| 概率方法 | 名义90%区间的实际覆盖率 | 平均区间宽度 | CRPS | 负值样本率 |
|---|---:|---:|---:|---:|
{chr(10).join(probability)}

覆盖率偏离90%说明区间未校准，不能因生成了多份数据就认定不确定性可靠。点估计最优和概率分布最优可能不是同一方法。

## 图表

![分长度误差及覆盖率](figures/comparison.png)

![每种长度固定展示最早案例，不按误差挑选](figures/example_gaps.png)

## 结论边界

本轮按预设主指标的开发期候选为 **{METHOD_LABELS[means.index[0]]}**。这不是最终测试结论，也不自动授权填补真实缺口。多个案例共享背景，未据此作显著性声明。没有证据保证1至4天的真实缺口与人工遮挡具有相同缺失机制。

下一步由用户查看逐案例结果后决定是否扩大验证、调整预先登记配置，或者批准实际填补。本次程序到比较验证为止，没有实际填补入口。

## 可复现产物

- `执行表.md`：步骤与完成状态。
- `config_snapshot.json`、`validation_summary.json`：配置、随机种子、软件版本、哈希及检查。
- `case_metrics.csv`、`method_summary.csv`、`by_gap_length.csv`、`by_season.csv`：逐案例与分组指标。
- `predictions.csv.gz`：人工缺口的点估计与区间。
- `predictions.csv`：同一对照表的未压缩CSV，38,400行，可直接用Excel查看。
- `example_100_imputations.csv`：1天案例C002的100份AR(1)补全样本，保留具体数值。
- `imputations/`：两种概率方法每案例100份缺口数值，已知上下文在独立输入文件中共享保存。
- `diagnostics/`：AR系数后验权重、方差抽样与负值检查。
- `integrity_checks.json`：重新从导出文件核对遮挡、答案、MAE、样本中位数和原始缺失的结果。

## 方法来源与实现性质

- PCHIP使用SciPy标准实现：https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.PchipInterpolator.html
- 高斯共轭分布背景：Kevin Murphy, Conjugate Bayesian analysis of the Gaussian distribution, https://www.cs.ubc.ca/~murphyk/Papers/bayesGauss.pdf
- AR模型背景：Stan User's Guide, Time-Series Models, https://mc-stan.org/docs/stan-users-guide/time-series.html
- 带状矩阵求解使用SciPy：https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.cholesky_banded.html
- 本轮贝叶斯回归与AR桥为本项目透明实现，并非复现师兄截图文章。后验计算、缺口积分和条件抽样由单元测试对照稠密高斯计算。
"""
    # 7. 正文使用UTF-8保存；它只汇总当前验证结果，不触碰源出力。
    (output / "验证报告.md").write_text(text, encoding="utf-8")


def audit_outputs(config: dict) -> dict:
    """独立读回输出核验：不是只相信刚刚运行时的内存对象。"""
    # 1. 重新读取源数据、案例清单和已导出的CSV，从文件层面核对本轮结果。
    samples = PROJECT_ROOT / config["sample_directory"]
    output = PROJECT_ROOT / config["output_directory"]
    metadata = json.loads((samples / "sample_metadata.json").read_text(encoding="utf-8"))
    manifest = pd.read_csv(samples / "cases.csv")
    source = load_calendar(config).set_index(TIME)[TARGET]
    predictions = pd.read_csv(output / "predictions.csv", parse_dates=[TIME])
    metrics = pd.read_csv(output / "case_metrics.csv")
    # seen检查不同案例的目标块不重叠；计数器检查概率样本文件是否全部导出。
    seen: set[pd.Timestamp] = set()
    checked_draw_files = 0
    for case in manifest.to_dict("records"):
        # 2. 逐案例核对输入与答案隔离，隐藏位置必须为NaN，背景不能越过留出期。
        inputs = pd.read_csv(samples / "inputs" / f"{case['case_id']}.csv.gz", parse_dates=[TIME])
        answers = pd.read_csv(samples / "answers" / f"{case['case_id']}.csv.gz", parse_dates=[TIME])
        if set(inputs) != {TIME, "input_power", "artificial_mask"}:
            raise ValueError("Answers or extra predictors found in a model input")
        mask = inputs.artificial_mask.to_numpy(dtype=bool)
        if int(mask.sum()) != case["gap_days"] * 96 or not inputs.loc[mask, "input_power"].isna().all():
            raise ValueError("Incorrect artificial masking")
        if inputs[TIME].max() >= pd.Timestamp(config["holdout_start"]):
            raise ValueError("Final holdout entered a validation context")
        # 3. 检查各案例遮挡块不重叠，已知背景与单独答案均与原始记录相符。
        hidden_times = set(answers[TIME])
        if seen.intersection(hidden_times):
            raise ValueError("Artificial target blocks overlap")
        seen.update(hidden_times)
        np.testing.assert_allclose(inputs.loc[~mask, "input_power"], source.loc[inputs.loc[~mask, TIME]], atol=1e-8)
        np.testing.assert_allclose(answers.answer_power, source.loc[answers[TIME]], atol=1e-8)
        if not np.array_equal(answers[TIME].to_numpy(), inputs.loc[mask, TIME].to_numpy()):
            raise ValueError("Answer times do not match the hidden region")
        # 4. 同一case内，五种方法必须具有完全相同的输出时间和检验答案。
        for method in config["methods"]:
            part = predictions.loc[predictions.case_id.eq(case["case_id"]) & predictions.method.eq(method)]
            if len(part) != len(answers) or not np.array_equal(part[TIME].to_numpy(), answers[TIME].to_numpy()):
                raise ValueError("Prediction output is incomplete or misaligned")
            np.testing.assert_allclose(part.answer_power, answers.answer_power, atol=1e-8)
            # 4.1 从CSV重新算MAE，对照已保存指标，防止表格与曲线使用了不同数据。
            mae = float(np.mean(np.abs(part.prediction.to_numpy() - answers.answer_power.to_numpy())))
            stored_mae = metrics.loc[metrics.case_id.eq(case["case_id"]) & metrics.method.eq(method), "mae"].iloc[0]
            np.testing.assert_allclose(mae, stored_mae, atol=1e-8)
            # 4.2 概率方法必须导出100列样本；中位数和5%/95%分位数应与对照表一致。
            if method.endswith("_mi"):
                draws = pd.read_csv(output / "imputations" / f"{case['case_id']}_{method}.csv.gz")
                values = draws.drop(columns=TIME).to_numpy()
                if values.shape != (len(answers), config["n_imputations"]):
                    raise ValueError("Probability samples are incomplete")
                np.testing.assert_allclose(np.median(values, axis=1), part.prediction, atol=1e-8)
                np.testing.assert_allclose(np.quantile(values, 0.05, axis=1), part.lower90, atol=1e-8)
                np.testing.assert_allclose(np.quantile(values, 0.95, axis=1), part.upper90, atol=1e-8)
                checked_draw_files += 1
    # 5. 最后再次检查文件指纹，并确认输出只落在原本有值的位置，未补真实缺口。
    for name, digest in metadata["sample_hashes"].items():
        if sha256(samples / name) != digest:
            raise ValueError(f"Input/answer file was modified: {name}")
    if protected_hashes(config) != metadata["protected_hashes"]:
        raise ValueError("A protected source file changed")
    if not source.loc[predictions[TIME]].notna().all():
        raise ValueError("A real missing target was mistakenly filled")
    # 6. 只有前面全部通过，才生成passed记录；同时记录当时的代码版本指纹。
    result = {"passed": True, "checked_cases": len(manifest), "checked_method_case_pairs": len(metrics),
              "checked_probability_files": checked_draw_files, "artificial_slots": len(seen),
              "real_missing_slots_still_nan": int(source.isna().sum()),
              "source_hashes_unchanged": True, "answers_isolated_from_model_inputs": True,
              "final_holdout_absent_from_all_contexts": True, "exported_metrics_and_samples_recomputed": True,
              "code_sha256": {name: sha256(PROJECT_ROOT / name) for name in [
                  "src/preprocess/power_imputation_methods.py", "src/evaluation/run_power_imputation_validation.py",
                  "tests/test_power_imputation_validation.py"]}}
    # 核验记录与原始数据分开保存，不将核验结果反过来作为模型输入。
    save_json(output / "integrity_checks.json", result)
    return result


# 步骤七：完整比较流程。最关键的是“每案例先运行所有方法，再揭开同一份答案”。
def compare(config: dict) -> dict:
    # 1. 复用prepare保存的固定样本，建立结果子目录，并把执行表设为比较中。
    metadata = prepare(config)
    sample_dir = PROJECT_ROOT / config["sample_directory"]
    output = PROJECT_ROOT / config["output_directory"]
    manifest = pd.read_csv(sample_dir / "cases.csv")
    for folder in ["imputations", "diagnostics"]:
        (output / folder).mkdir(exist_ok=True)
    execution_table(output, "comparing")
    # 2. 指标按案例逐步累计；完整输出稍后合并，计时仅用于记录运行成本。
    metrics_rows, prediction_frames = [], []
    started = time.perf_counter()
    for index, case in enumerate(manifest.to_dict("records")):
        # 3. 每个案例只读取一次遮挡输入，随后五种方法共用时间戳、数值和mask。
        # 这里尚未读取answers，方法不可能通过函数参数拿到隐藏原值。
        inputs = pd.read_csv(sample_dir / "inputs" / f"{case['case_id']}.csv.gz", parse_dates=[TIME])
        mask = inputs.artificial_mask.to_numpy(dtype=bool)
        values = inputs.input_power.to_numpy(dtype=float)
        times = pd.DatetimeIndex(inputs[TIME])
        predicted = {}
        # 3.1 对每种方法使用固定种子；只让抽样数值变化，不重新挑遮挡窗口。
        for method_index, method in enumerate(config["methods"]):
            method_start = time.perf_counter()
            result = impute_case(method, times, values, mask, config, config["seed"] + index * 100 + method_index)
            predicted[method] = (result, time.perf_counter() - method_start)
        # 方法全部完成后才读取答案。预测接口没有答案文件或原始完整列。
        answers = pd.read_csv(sample_dir / "answers" / f"{case['case_id']}.csv.gz", parse_dates=[TIME])
        if not np.array_equal(answers[TIME].to_numpy(), inputs.loc[mask, TIME].to_numpy()):
            raise ValueError("Answer timestamps do not exactly match the artificial mask")
        # 4. 取出检验答案；归一化分母仍只由可见背景计算，而非隐藏答案。
        truth = answers.answer_power.to_numpy()
        missing = np.flatnonzero(mask)
        normalizer = float(np.mean(np.abs(values[~mask])))
        if normalizer <= 0:
            raise ValueError("Cannot normalize a zero context")
        # 5. 每个方法对照同一truth评分，保存方法名、案例、长度、季节和误差。
        for method, (result, duration) in predicted.items():
            score = score_imputation(truth, result, normalizer, values[missing[0]-1], values[missing[-1]+1])
            metrics_rows.append({"case_id": case["case_id"], "season": case["season"], "gap_days": case["gap_days"],
                                 "method": method, "points": len(truth), "elapsed_seconds": duration, **score})
            # 5.1 把原值和估计值放在结果表中便于查看；这张表不再交给插补模型。
            part = answers.copy()
            part.insert(0, "method", method)
            part.insert(0, "case_id", case["case_id"])
            part["prediction"] = result.point
            # 5.2 概率方法额外输出逐点区间、100份缺口数值及参数诊断。
            # 一列是一份补全样本，一行是同一缺口中的一个15分钟时刻。
            if result.samples is not None:
                part["lower90"], part["upper90"] = np.quantile(result.samples, [0.05, 0.95], axis=0)
                draws = pd.DataFrame(result.samples.T, columns=[f"imputation_{i+1:03d}" for i in range(len(result.samples))])
                draws.insert(0, TIME, answers[TIME].to_numpy())
                draws.to_csv(output / "imputations" / f"{case['case_id']}_{method}.csv.gz", index=False, date_format="%Y-%m-%dT%H:%M")
                save_json(output / "diagnostics" / f"{case['case_id']}_{method}.json", result.diagnostics)
            # 5.3 收集当前方法的对照表，稍后合为所有32案例的结果。
            prediction_frames.append(part)
        # 6. 每完成一个案例就写一次指标并汇报进度，避免只有结束时才看到结果。
        pd.DataFrame(metrics_rows).to_csv(output / "case_metrics.csv", index=False, encoding="utf-8-sig")
        print(f"COMPARE {index+1}/{len(manifest)} {case['case_id']} {case['season']} {case['gap_days']}d | {time.perf_counter()-started:.1f}s", flush=True)
    # 7. 合并全部结果，保存压缩版和可直接用Excel打开的普通CSV。
    # 这里的“prediction”是人工缺口估计，不是后续新能源预测实验的预测结果。
    metrics = pd.DataFrame(metrics_rows)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    predictions.to_csv(output / "predictions.csv.gz", index=False, date_format="%Y-%m-%dT%H:%M")
    predictions.to_csv(output / "predictions.csv", index=False, date_format="%Y-%m-%dT%H:%M", encoding="utf-8-sig")
    # 8. 固定导出第一个1天案例的100份AR样本，方便直接查看多重插补具体数值。
    example = manifest.loc[manifest.gap_days.eq(1)].iloc[0].case_id
    pd.read_csv(output / "imputations" / f"{example}_calendar_ar1_mi.csv.gz").to_csv(output / "example_100_imputations.csv", index=False, encoding="utf-8-sig")
    # 9. 检查源文件未变，且32案例乘5方法的160次评估全部完成，不漏报失败案例。
    if protected_hashes(config) != metadata["protected_hashes"]:
        raise ValueError("Protected source files changed during validation")
    if len(metrics) != len(manifest) * len(config["methods"]):
        raise ValueError("Some planned method/case evaluations are missing")
    # 10. 汇总版本、时间、软件和运行边界，明确本轮没有使用天气或填真实缺口。
    summary = {
        **{k: v for k, v in metadata.items() if k != "sample_hashes"},
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "stage": "comparison_complete", "evaluations": len(metrics),
        "methods": config["methods"], "elapsed_seconds": time.perf_counter() - started,
        "source_hashes_unchanged": True, "real_gaps_filled": False,
        "comparison_only": True,
        "software": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__, "matplotlib": matplotlib.__version__},
    }
    # 11. 画图和写报告后独立读回核验，全部成功才把执行表设为完成。
    make_figures(output, sample_dir, manifest, metrics, predictions)
    write_report(output, manifest, metrics, summary)
    summary["output_audit"] = audit_outputs(config)
    summary["elapsed_seconds"] = time.perf_counter() - started
    save_json(output / "validation_summary.json", summary)
    execution_table(output, "compared")
    print(f"DONE comparison only; {len(metrics)} evaluations; no real missing value filled", flush=True)
    return summary


# 程序入口：只允许prepare和compare两个阶段，故不存在实际填补的命令选项。
def main() -> None:
    # 1. 从命令行读取配置路径及阶段；不传阶段时提示用法，不擅自运行比较。
    parser = argparse.ArgumentParser(description="Compare power imputation methods on artificial gaps only")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--stage", choices=["prepare", "compare"], required=True)
    args = parser.parse_args()
    # 2. 先校验规则，再执行选定阶段。prepare准备样本；compare运行同条件比较。
    config = load_config(args.config)
    summary = prepare(config) if args.stage == "prepare" else compare(config)
    # 3. 终端显示简洁摘要；较长的文件指纹保存在JSON中，不在屏幕刷大量文本。
    print(json.dumps({key: value for key, value in summary.items() if key not in {"sample_hashes", "protected_hashes"}}, ensure_ascii=False, indent=2))


# 只有直接运行本模块才进入main；被测试文件导入时不会自动执行实验。
if __name__ == "__main__":
    main()
