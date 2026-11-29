"""已授权的真实缺口MI：复用已验证的贝叶斯后验与AR桥数学函数。"""

from __future__ import annotations

# 一、仅接收时间和出力，不导入天气、人工答案或预测模型。
import numpy as np
import pandas as pd
from scipy.linalg import solve_triangular
from scipy.special import logsumexp

from src.preprocess.power_imputation_methods import (
    ImputationResult, ar1_bridge, calendar_design, regression_posterior,
)


def missing_blocks(values):
    # 1. 按原时间轴划分连续NaN，绝不把零值当作缺失。
    positions = np.flatnonzero(np.isnan(values))
    return [] if not len(positions) else np.split(positions, np.flatnonzero(np.diff(positions) > 1) + 1)


def check_real_series(times, values):
    # 1. 原始时间轴必须完整、有序、唯一；当地时间按北京时间解释。
    times, values = pd.DatetimeIndex(times), np.asarray(values, dtype=float)
    if values.ndim != 1 or len(times) != len(values) or len(times) < 3 or times.hasnans:
        raise ValueError("Expected one aligned, nonempty power series")
    if times.tz is not None or not np.all(np.diff(times.to_numpy()) == np.timedelta64(15, "m")):
        raise ValueError("Expected continuous naive local timestamps at 15-minute spacing")
    # 2. 不处理无穷大，也不把填补结果逐轮回灌成新的观测值。
    observed = np.flatnonzero(np.isfinite(values))
    blocks = missing_blocks(values)
    if np.isinf(values).any() or not blocks or len(observed) < 2:
        raise ValueError("Expected finite observations and at least one NaN gap")
    if values[observed].std() <= 0:
        raise ValueError("Constant observed power is not supported by this protocol")
    # 3. 当前真实8段均为内部缺口；未来如有边缘缺口，必须另行审查，不能悄悄外推。
    if any(block[0] == 0 or block[-1] == len(values) - 1 for block in blocks):
        raise ValueError("Real-gap protocol requires observed endpoints on both sides")
    return blocks, observed


def sample_real_gaps(times, values, base, seed, progress=None):
    """一次全量拟合；每份共享参数，对各段条件残差抽样，返回100份缺失值。"""
    # 1. 单独复制数组，保证传入的源表及其真实NaN完全不变。
    times, values = pd.DatetimeIndex(times), np.array(values, dtype=float, copy=True)
    blocks, observed = check_real_series(times, values)
    missing = np.concatenate(blocks)
    count = int(base["n_imputations"])
    rhos = np.asarray(base["rho_grid"], dtype=float)
    if count < 2 or not len(rhos) or len(np.unique(rhos)) != len(rhos) or np.any((rhos < 0) | (rhos >= 1)):
        raise ValueError("Invalid draw count or stationary AR prior grid")
    # 2. 沿用3阶日周期、1阶周周期及趋势。多段共用完整窗中点，14天仅为数值缩放。
    design = calendar_design(times, base)
    center, scale = float(values[observed].mean()), float(values[observed].std())
    standardized = (values-center) / scale
    # 3. 所有NaN都从观测似然中积分掉；真实时间间隔保留，不先猜值或逐段重新训练。
    posteriors = []
    for rho in rhos:
        posteriors.append(regression_posterior(design, standardized, observed, float(rho), base))
        if progress:
            progress(f"已计算AR系数 {rho:g} 的参数后验")
    log_weights = np.array([posterior["log_evidence"] for posterior in posteriors])
    weights = np.exp(log_weights-logsumexp(log_weights))
    # 4. 每次先抽同一组rho、噪声方差和beta，随后生成所有缺口，构成一份联合完整数据。
    rng = np.random.default_rng(seed)
    samples = np.empty((count, len(missing)))
    parameters = []
    for draw in range(count):
        posterior = posteriors[int(rng.choice(len(posteriors), p=weights))]
        variance = 1 / rng.gamma(posterior["shape"], 1/posterior["scale"])
        beta = posterior["mean"] + np.sqrt(variance)*solve_triangular(
            posterior["cholesky"].T, rng.standard_normal(design.shape[1]), lower=False)
        # 4.1 给定参数与已知端点，不同缺口的AR桥条件独立；共用参数保留跨缺口不确定性。
        offset = 0
        for block in blocks:
            left, right = block[0]-1, block[-1]+1
            residual = ar1_bridge(posterior["rho"], len(block),
                standardized[left]-design[left]@beta, standardized[right]-design[right]@beta,
                variance, rng)
            samples[draw, offset:offset+len(block)] = center + scale*(design[block]@beta + residual)
            offset += len(block)
        # 4.2 保存抽到的参数供追溯，不把高斯负值裁成零，也不套用未知装机上限。
        parameters.append({"draw_id": draw+1, "rho": posterior["rho"],
            "innovation_sd_source_unit": float(scale*np.sqrt(variance)),
            "variance_standardized": float(variance), "beta_standardized": beta.tolist()})
        if progress and ((draw+1) % 20 == 0 or draw+1 == count):
            progress(f"已生成 {draw+1}/{count} 份，包含全部 {len(blocks)} 段缺口")
    # 5. 中位数只是便于查看的一条代表曲线，完整100份样本仍须保留。
    diagnostics = {"seed": int(seed), "visible_observations": len(observed),
        "missing_positions": missing.tolist(), "gap_lengths": [len(block) for block in blocks],
        "trend_reference_time_local": (times[0]+(times[-1]-times[0])/2).isoformat(),
        "trend_numeric_scale_days": base["context_days_each_side"],
        "standardization_mean": center, "standardization_sd": scale,
        "rho_values": rhos.tolist(), "rho_posterior_weights": weights.tolist(),
        "negative_sample_fraction": float(np.mean(samples < 0)), "parameter_draws": parameters,
        "joint_parameters_across_gaps": True,
        "posteriors": [{"rho": p["rho"], "mean_beta_standardized": p["mean"].tolist(),
            "precision_cholesky": p["cholesky"].tolist(), "variance_shape": p["shape"],
            "variance_scale": p["scale"], "log_evidence": p["log_evidence"]} for p in posteriors]}
    return ImputationResult(np.median(samples, axis=0), samples, diagnostics)
