"""全量数据的人工缺口比较；自然缺失不填补，不读完整答案或天气。

先读check_full_case（两种缺失分开），再读full_impute_case（七方法入口）。
AR参数由全部可见位置估计，缺口抽样仍利用左右已知残差。
"""

from __future__ import annotations

# 一、复用已经验证的后验和AR桥，不重新手写一套概率计算。
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.linalg import solve_triangular
from scipy.special import logsumexp

from src.preprocess.power_imputation_methods import (
    ImputationResult, ar1_bridge, calendar_design, regression_posterior,
)
from src.preprocess.power_mice_methods import MICE_LABELS, mice_impute_table


def check_full_case(times, values, mask, natural_mask):
    # 1. 保留完整15分钟时间轴；自然NaN与本案例人工NaN用不同标记表示。
    times = pd.DatetimeIndex(times)
    values = np.asarray(values, dtype=float)
    mask, natural_mask = np.asarray(mask, dtype=bool), np.asarray(natural_mask, dtype=bool)
    if values.ndim != 1 or mask.shape != values.shape or natural_mask.shape != values.shape or len(times) != len(values):
        raise ValueError("Full inputs, times and both masks must align")
    if not np.all(np.diff(times.to_numpy(dtype="datetime64[ns]")) == np.timedelta64(15, "m")):
        raise ValueError("The full calendar must remain continuous at 15 minutes")
    # 2. 人工区必须是一段连续的原已观测片段，不能与真实缺失相交。
    missing = np.flatnonzero(mask)
    if not len(missing) or not np.all(np.diff(missing) == 1) or np.any(mask & natural_mask):
        raise ValueError("Expected one artificial block disjoint from natural missingness")
    if not np.array_equal(np.isnan(values), mask | natural_mask):
        raise ValueError("Artificial answers must be hidden and natural NaNs retained")
    observed = np.flatnonzero(~(mask | natural_mask))
    if not np.isfinite(values[observed]).all() or len(observed) < 2:
        raise ValueError("Invalid observed context")
    # 3. 原32个案例均有相邻已知端点；不悄悄把边缘外推混入这一轮比较。
    if missing[0] == 0 or missing[-1] == len(values)-1 or not np.isfinite(values[[missing[0]-1, missing[-1]+1]]).all():
        raise ValueError("Frozen artificial gaps require observed adjacent endpoints")
    return missing, observed


def full_calendar_design(times, mask, base):
    # 1. 保留原日内和周内傅里叶特征，不趁扩大数据范围增加年周期或新模型。
    times = pd.DatetimeIndex(times)
    design = calendar_design(times, base)
    missing = np.flatnonzero(mask)
    # 2. 趋势仍以该人工缺口的中点为零、14天为数值单位，与原局部设计一致。
    # 此处14只控制系数尺度，不限制拟合数据；否则改窗口还会偷偷改变先验含义。
    midpoint = times[missing[0]] + (times[missing[-1]] - times[missing[0]]) / 2
    design[:, 1] = np.asarray((times-midpoint) / pd.Timedelta(days=base["context_days_each_side"]), dtype=float)
    return design


def full_probability_imputation(design, values, missing, observed, base, seed, use_ar1):
    # 1. 标准化仅由全部可见观测计算；自然缺失和人工答案都不参与。
    center, scale = float(values[observed].mean()), float(values[observed].std())
    if scale <= 0:
        raise ValueError("Constant full context")
    standardized = (values-center) / scale
    rhos = base["rho_grid"] if use_ar1 else [0.0]
    # 2. 后验使用完整时间索引：跨过任何真实缺口都保留其实际间隔，不压缩时间。
    # regression_posterior会把未观测残差积分掉，而不是先补它们再拟合。
    posteriors = [regression_posterior(design, standardized, observed, rho, base) for rho in rhos]
    log_weights = np.array([p["log_evidence"] for p in posteriors])
    weights = np.exp(log_weights-logsumexp(log_weights))
    rng = np.random.default_rng(seed)
    samples = np.empty((base["n_imputations"], len(missing)))
    parameters = []
    # 3. 每份抽参数及目标缺口整段轨迹；不为自然缺失生成或保存数值。
    for draw in range(len(samples)):
        posterior = posteriors[int(rng.choice(len(posteriors), p=weights))]
        variance = 1 / rng.gamma(posterior["shape"], 1/posterior["scale"])
        beta = posterior["mean"] + np.sqrt(variance)*solve_triangular(
            posterior["cholesky"].T, rng.standard_normal(design.shape[1]), lower=False)
        # 3.1 一阶Markov结构下，给定参数和已知端点即可生成该内部缺口。
        # 其他远处观测通过参数后验影响补全；并非只使用这两个端点拟合。
        left, right = missing[0]-1, missing[-1]+1
        expected = design[missing] @ beta
        residual = ar1_bridge(posterior["rho"], len(missing),
            standardized[left]-design[left]@beta, standardized[right]-design[right]@beta,
            variance, rng)
        samples[draw] = center + scale*(expected+residual)
        parameters.append({"draw_id": draw+1, "rho": posterior["rho"],
                           "innovation_sd_source_unit": scale*np.sqrt(variance)})
    # 4. 本轮只改数据范围，仍保留高斯负值问题，不静默加截断或非负约束。
    return ImputationResult(np.median(samples, axis=0), samples, {
        "seed": seed, "visible_observations": len(observed),
        "standardization_mean": center, "standardization_sd": scale,
        "rho_values": list(rhos), "rho_posterior_weights": weights.tolist(),
        "negative_sample_fraction": float(np.mean(samples < 0)),
        "parameter_draws": parameters, "natural_missing_values_generated": 0,
    })


def full_mice_imputation(method, design, values, mask, natural_mask, mice_config, seed):
    # 1. 特征必须先在原完整日历上建立；自然缺失行不进拟合表，也不要求MICE补它。
    # 这里只筛模型的样本行，原时间轴不删除、不拼接；树/线性PMM不使用行邻接。
    keep = ~natural_mask
    features = [f"calendar_{i:02d}" for i in range(design.shape[1]-1)]
    table = pd.DataFrame(design[keep, 1:], columns=features)
    table.insert(0, "power", values[keep].copy())
    # 2. 官方库接收全部可见供体与当前人工缺口；100份、树参数、PMM设置均不变。
    result = mice_impute_table(method, table, features, mask[keep], mice_config, seed)
    result.diagnostics.update({"seed": seed, "visible_observations": int(np.isfinite(values).sum()),
                               "natural_rows_excluded_from_fit_table": int(natural_mask.sum()),
                               "natural_missing_values_generated": 0,
                               "time_features_built_before_row_selection": True})
    return result


def full_impute_case(method, times, values, mask, natural_mask, base, mice_config, seed):
    """七方法共用全量遮挡输入；函数接口没有答案或完整源列。"""
    # 1. 所有方法先核验同一全量输入，区分需要评分的人工缺口和真实NaN。
    times = pd.DatetimeIndex(times)
    values = np.asarray(values, dtype=float)
    mask, natural_mask = np.asarray(mask, dtype=bool), np.asarray(natural_mask, dtype=bool)
    missing, observed = check_full_case(times, values, mask, natural_mask)
    # 2. 插值方法使用全量已知位置，但线性与PCHIP有局部性质，远处数据未必改变结果。
    # 使用原日历索引作为横坐标，不能用删除NaN后的行号代替时间距离。
    if method == "linear":
        return ImputationResult(np.interp(missing, observed, values[observed]))
    if method == "pchip":
        return ImputationResult(PchipInterpolator(observed, values[observed], extrapolate=False)(missing))
    # 3. 时刻中位数改为全时段全部可见日的同一15分钟时刻，不再限于28日。
    if method == "seasonal_median":
        quarter = times.hour.to_numpy()*4 + times.minute.to_numpy()//15
        medians = pd.Series(values[observed]).groupby(quarter[observed]).median()
        return ImputationResult(medians.loc[quarter[missing]].to_numpy())
    # 4. 概率方法共用同一时间特征；不新增气象、出力滞后或季节交互项。
    design = full_calendar_design(times, mask, base)
    if method in {"calendar_mi", "calendar_ar1_mi"}:
        return full_probability_imputation(design, values, missing, observed, base, seed,
                                           use_ar1=method == "calendar_ar1_mi")
    if method in MICE_LABELS:
        return full_mice_imputation(method, design, values, mask, natural_mask, mice_config, seed)
    raise ValueError(f"Unknown full-data method: {method}")
