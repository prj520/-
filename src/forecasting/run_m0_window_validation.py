"""M0：前一日 11:30 直接预测次日 96 点，滚动验证历史窗口。"""

import hashlib
import json
import platform
import subprocess
import tempfile
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import lightgbm as lgb
import matplotlib
import numpy as np
import optuna
import pandas as pd

from src.paths import FIGURES, METRICS, MODELS, PROJECT_ROOT

matplotlib.use("Agg")
from matplotlib import pyplot as plt

CONFIG = PROJECT_ROOT / "configs/m0_lgbm_window_v1.json"
DAY = pd.Timedelta(days=1)
POWER = "target_renewable_power"


def read_development(config):
    """只解析开发期的原始观测。测试期不用来选日期、调参或评分。"""
    scope = json.loads((PROJECT_ROOT / config["scope"]).read_text(encoding="utf-8"))
    start = pd.Timestamp(scope["start_date_local"])
    test_start = pd.Timestamp(config["test_dates_reserved"][0])
    stop = test_start - DAY  # 测试发布日是隔离日，最后可用完整日为 test_start - 2 天。
    step = pd.Timedelta(minutes=config["interval_minutes"])
    index = pd.date_range(start, stop, freq=step, inclusive="left")
    source = pd.read_csv(PROJECT_ROOT / config["source"], nrows=len(index),
                         usecols=["valid_time_local", POWER, "target_status"])
    times = pd.DatetimeIndex(pd.to_datetime(source["valid_time_local"]))
    if not times.equals(index):
        raise ValueError("开发期日历与 15 分钟时间轴不一致")
    values = source[POWER].to_numpy(dtype=float)
    if not np.array_equal(np.isfinite(values), source["target_status"].eq("observed")):
        raise ValueError("出力数值与原始观测标记不一致")
    return pd.Series(values, index=index), step


def shared_days(power, config, step):
    """逐日检查 96 点标签和最长历史窗，使三组都仅使用相同真实观测日。"""
    n = int(DAY / step)
    longest = max(config["window_days"]) * n
    offset = pd.Timedelta(config["issue_time_previous_day"] + ":00")
    masks, histories, targets = [], [], []
    for day in power.index[::n]:
        issue = day - DAY + offset
        history_times = pd.date_range(end=issue-step, periods=longest, freq=step)
        history = power.reindex(history_times).to_numpy()
        target = power.loc[day:day+DAY-step].to_numpy()
        history_ok = np.isfinite(history).all()
        target_ok = len(target) == n and np.isfinite(target).all()
        masks.append((day, issue, history_times[0], history_times[-1],
                      history_ok, target_ok, history_ok and target_ok))
        if history_ok and target_ok:
            histories.append(history)
            targets.append(target)
    audit = pd.DataFrame(masks, columns=["date", "issue", "history_start_3d", "history_end",
                                         "complete_history_3d", "complete_target", "eligible"])
    days = pd.DatetimeIndex(audit.loc[audit.eligible, "date"])
    return audit, days, np.array(histories), np.array(targets)


def make_features(width, days, histories, targets, step):
    """同一天的 96 行共享发布时的历史。目标时刻和年内日期用周期变量表示。"""
    n = targets.shape[1]
    quarter = np.tile(np.arange(n), len(days))
    dates = days.repeat(n)
    valid_times = dates + quarter * step
    clock_angle = 2 * np.pi * quarter / n
    year_angle = 2 * np.pi * (dates.dayofyear - 1) / np.where(dates.is_leap_year, 366, 365)
    calendar = np.column_stack([np.sin(clock_angle), np.cos(clock_angle),
                                np.sin(year_angle), np.cos(year_angle)])

    # lag_001 表示发布前 15 分钟；窗口越宽，只向过去追加观测列。
    history = histories[:, -width*n:][:, ::-1]
    names = ["time_sin", "time_cos", "year_sin", "year_cos"]
    names += [f"lag_{k:03d}" for k in range(1, width*n + 1)]
    matrix = np.column_stack([calendar, np.repeat(history, n, axis=0)]).astype("float32")
    return pd.DataFrame(matrix, columns=names), dates, valid_times


def scores(frame):
    """按每个 15 分钟点计分；额外给出均值归一化结果，区别于容量归一化。"""
    error = (frame["predicted"] - frame["observed"]).to_numpy()
    mae = float(np.abs(error).mean())
    return {"days": int(frame.date.nunique()), "points": len(error), "MAE": mae,
            "RMSE": float(np.sqrt(np.mean(error**2))),
            "nMAE_mean_pct": 100 * mae / float(frame.observed.mean())}


def main():
    # 所有正式产物使用同一实验标识；先在临时目录完成产出和核验，再发布。
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    run = config["run_id"]
    dest = {"metrics": METRICS / run, "model": MODELS / run, "figure": FIGURES / run}
    if any(p.exists() for p in dest.values()):
        raise FileExistsError("该运行 ID 已存在。复现实验请在独立的项目副本运行。")
    started = datetime.now(timezone.utc)
    power, step = read_development(config)
    audit, days, histories, targets = shared_days(power, config, step)
    labels = targets.ravel()
    results, blocks = {}, []

    def objective(trial):
        # Optuna 顺序穷举三个离散窗口；每一折重新拟合，树参数完全相同。
        width = trial.suggest_categorical("window_days", config["window_days"])
        x, dates, valid_times = make_features(width, days, histories, targets, step)
        pieces = []
        for fold, (first, last) in enumerate(config["validation_folds"], start=1):
            start, end = pd.Timestamp(first), pd.Timestamp(last)
            train = dates < start - DAY
            val = (dates >= start) & (dates <= end)
            if not train.any() or not val.any() or valid_times[train].max() >= start-DAY:
                raise ValueError(f"第 {fold} 折时间边界或样本数量错误")
            model = lgb.LGBMRegressor(**config["lightgbm"])
            model.fit(x.loc[train], labels[train])

            # 验证期内模型固定；逐日使用当日发布时已知的历史，所有预测都保留。
            pred = pd.DataFrame({"window_days": width, "fold": fold, "date": dates[val],
                                 "target_time": valid_times[val], "observed": labels[val],
                                 "predicted": model.predict(x.loc[val])})
            pieces.append(pred)
            blocks.append({"window_days": width, "fold": fold,
                           "train_first": dates[train].min().date().isoformat(),
                           "train_last": dates[train].max().date().isoformat(),
                           "train_days": int(train.sum() // 96), "validation_start": first,
                           "validation_end": last, **scores(pred)})
            print(f"window={width} fold={fold} days={int(val.sum() // 96)}", flush=True)
        results[width] = pd.concat(pieces, ignore_index=True)
        return scores(results[width])["MAE"]

    # 滚动折的逐点误差合并后选窗，避免样本较少的一折被过度加权。
    grid = optuna.samplers.GridSampler({"window_days": config["window_days"]},
                                      seed=config["lightgbm"]["random_state"])
    study = optuna.create_study(direction="minimize", sampler=grid)
    study.optimize(objective, n_trials=len(config["window_days"]), n_jobs=1)
    windows = sorted(results)
    if windows != sorted(config["window_days"]):
        raise RuntimeError("Optuna 未覆盖全部候选")
    ref = results[windows[0]][["target_time", "observed"]]
    for frame in results.values():
        if (not frame[ref.columns].equals(ref) or not frame.target_time.is_unique
                or not frame.groupby("date").size().eq(96).all()
                or not np.isfinite(frame.predicted).all()):
            raise ValueError("候选窗口评分点、标签或预测未通过检查")
    summary = pd.DataFrame([{"window_days": w, **scores(results[w])} for w in windows])
    winner = int(summary.sort_values(["MAE", "window_days"]).iloc[0]["window_days"])
    folds = pd.DataFrame(blocks).sort_values(["fold", "window_days"])
    predictions = pd.concat(results.values(), ignore_index=True).sort_values(["window_days", "target_time"])

    # 冻结窗口，在最终测试首次发布前的完整开发样本上重拟合可复用模型。
    features, dates, _ = make_features(winner, days, histories, targets, step)
    final_model = lgb.LGBMRegressor(**config["lightgbm"])
    final_model.fit(features, labels)
    with tempfile.TemporaryDirectory(dir=METRICS) as temporary:
        stage = {key: Path(temporary) / key for key in dest}
        for directory in stage.values():
            directory.mkdir()
        out = stage["metrics"]
        (stage["model"] / "lightgbm.txt").write_text(final_model.booster_.model_to_string(), encoding="utf-8")
        summary.to_csv(out / "window_comparison.csv", index=False, encoding="utf-8-sig")
        folds.to_csv(out / "rolling_folds.csv", index=False, encoding="utf-8-sig")
        predictions.to_csv(out / "validation_predictions.csv", index=False, encoding="utf-8-sig")
        audit.to_csv(out / "development_days.csv", index=False, encoding="utf-8-sig")
        study.trials_dataframe().to_csv(out / "optuna_trials.csv", index=False)

        # 同一折的三根柱子使用完全相同的目标时刻，便于查看各段排名变化。
        chart = folds.pivot(index="fold", columns="window_days", values="MAE")
        ax = chart.plot.bar(figsize=(8, 4.5), rot=0, color=["#246581", "#d18439", "#699477"])
        ax.set(xlabel="Validation block", ylabel="MAE (source units)", title="M0 | History window comparison")
        ax.legend(title="History (days)")
        ax.figure.tight_layout()
        ax.figure.savefig(stage["figure"] / "validation_mae.png", dpi=160)
        plt.close(ax.figure)

        # 保存开发期分月指标及可重现信息；数据摘要仅取任务实际使用的开发期。
        monthly = []
        for (width, month), group in predictions.groupby(["window_days", predictions.date.dt.strftime("%Y-%m")]):
            monthly.append({"window_days": width, "month": month, **scores(group)})
        pd.DataFrame(monthly).to_csv(out / "monthly_metrics.csv", index=False, encoding="utf-8-sig")
        git = subprocess.run(["git", "rev-parse", "--verify", "HEAD"], cwd=PROJECT_ROOT,
                             capture_output=True, text=True)
        manifest = {"config": config, "started_utc": started.isoformat(),
                    "finished_utc": datetime.now(timezone.utc).isoformat(),
                    "git_commit": git.stdout.strip() or None, "python": platform.python_version(),
                    "versions": {name: version(name) for name in ["lightgbm", "optuna", "pandas", "numpy"]},
                    "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    "development_series_sha256": hashlib.sha256(power.to_csv().encode()).hexdigest(),
                    "selected_window_days": winner, "feature_order": features.columns.tolist(),
                    "test_scored": False, "capacity_nMAE": None, "final_fit_days": len(days),
                    "final_fit_last_target": dates[-1].date().isoformat(),
                    "reporting_latency": "unverified; assume issue minus 15 minutes available"}
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

        # 全部候选通过相同时间戳检查后，将模型、图和指标移动至方案指定目录。
        for key in ["model", "figure", "metrics"]:
            stage[key].rename(dest[key])
    print(summary.to_string(index=False), flush=True)
    print(f"Selected {winner} days; refit {len(days)} days.", flush=True)


if __name__ == "__main__":
    main()
