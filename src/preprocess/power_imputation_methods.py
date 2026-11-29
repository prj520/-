"""仅供人工缺口验证的出力插补方法；本模块不读取天气或答案文件。

概率模型: y[t] = X[t] beta + e[t], e[t] = rho e[t-1] + innovation[t].
rho=0 是独立残差回归；rho>0 保留残差的时间关联。这里不是 MICE。
给定离散 rho 先验，回归系数和创新方差使用 Normal-Inverse-Gamma
共轭后验。缺口不是逐点独立加噪声，而是从 AR(1) 条件联合分布抽样。
"""

# 阅读顺序：先看文件末尾 impute_case（五种方法入口），再看时间特征、
# 贝叶斯后验、AR(1)整段抽样。这里的“补全”只针对人工遮挡的验证案例。
from __future__ import annotations

# 一、导入工具：dataclass统一返回格式；NumPy/pandas处理数值和时间；
# SciPy提供标准保形插值、矩阵分解及稳定的对数概率计算。
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from scipy.linalg import (
    cho_factor, cho_solve, cholesky_banded, solve_banded, solveh_banded,
    solve_triangular,
)
from scipy.special import gammaln, logsumexp


# 二、方法名称表：英文ID写入CSV，中文名称用于图表和报告。
# 改显示名称不会改变方法；实际计算由末尾的 impute_case 分派。
METHOD_LABELS = {
    "linear": "线性插值",
    "pchip": "PCHIP保形插值",
    "seasonal_median": "同一时刻中位数",
    "calendar_mi": "日周期贝叶斯回归MI",
    "calendar_ar1_mi": "日周期回归+AR(1) MI",
}


@dataclass
class ImputationResult:
    # 三、统一返回格式：point是一条用于评分的曲线；samples是多份抽样；
    # diagnostics记录抽样参数和异常比例，确定性方法没有后两项。
    # samples 的形状为 (补全份数, 人工遮挡点数)，不含真实缺口。
    point: np.ndarray
    samples: np.ndarray | None = None
    diagnostics: dict | None = None


def check_case(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    # 1. 统一数据类型。mask=True表示本轮人为隐藏，不代表原始真实缺失。
    # values和mask必须一一对应，否则时间位置会错位。
    values = np.asarray(values, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    if values.ndim != 1 or mask.shape != values.shape:
        raise ValueError("Expected one series and an equally sized mask")
    # 2. 取出遮挡位置，并要求它们构成一个连续片段，模拟整天连续缺失。
    missing = np.flatnonzero(mask)
    if not len(missing) or not np.all(np.diff(missing) == 1):
        raise ValueError("Each validation case must contain one contiguous gap")
    # 3. 本轮只验证内部缺口：左右两侧都要有已知点，不做边缘外推。
    if missing[0] == 0 or missing[-1] == len(values) - 1:
        raise ValueError("A validation gap requires observed context on both sides")
    # 4. 被遮挡答案必须已换成NaN；背景中也不能混入另一个真实缺口。
    # 此检查防止把完整原值误传给插补方法。
    if not np.isnan(values[mask]).all() or not np.isfinite(values[~mask]).all():
        raise ValueError("Hidden answers must be NaN; all context must be observed")
    # 返回的是位置编号，之后所有方法都只输出这些位置的估计值。
    return missing


def calendar_design(times: pd.DatetimeIndex, config: dict) -> np.ndarray:
    """特征只依赖时间戳，绝不从被遮挡答案生成滞后特征。"""
    # 1. 一天有96个15分钟点。quarter把00:00至23:45编码为0至95。
    times = pd.DatetimeIndex(times)
    quarter = times.hour.to_numpy() * 4 + times.minute.to_numpy() / 15
    # 2. 截距表示平均水平；居中时间趋势描述这一个局部窗口内的升降。
    # 除以背景天数是数值缩放，不是拿缺口答案做标准化。
    elapsed_days = np.arange(len(times), dtype=float) / 96
    trend = (elapsed_days - elapsed_days.mean()) / config["context_days_each_side"]
    columns = [np.ones(len(times)), trend]
    # 3. 正弦/余弦成对描述日周期。三阶谐波允许日内形状不只是一个正弦。
    # 这里仅提供“可拟合的周期形状”，并未预先知道实际出力曲线。
    for k in range(1, config["daily_harmonics"] + 1):
        angle = 2 * np.pi * k * quarter / 96
        columns.extend([np.sin(angle), np.cos(angle)])
    # 4. 加入周周期，允许一周中不同时刻的平均规律有所变化。
    week_position = times.dayofweek.to_numpy() + quarter / 96
    for k in range(1, config["weekly_harmonics"] + 1):
        angle = 2 * np.pi * k * week_position / 7
        columns.extend([np.sin(angle), np.cos(angle)])
    # 5. 将各特征拼为X矩阵：一行对应一个15分钟时刻，一列对应一个特征。
    return np.column_stack(columns)


def regression_posterior(
    design: np.ndarray, values: np.ndarray, observed_indices: np.ndarray,
    rho: float, config: dict,
) -> dict:
    """把缺口积分掉后拟合后验，而不是先猜缺口、再把猜测当观测拟合。

    已知点间相隔 delta 个时刻时，AR(1) 转移系数为 rho**delta，
    创新方差倍数为 (1-rho**(2*delta))/(1-rho**2)。因此跳过缺口
    后的似然仍保留了正确的时间距离。
    """
    # 1. |rho|<1保证AR(1)残差平稳；只索引可见观测，NaN不进入拟合。
    if not -1 < rho < 1:
        raise ValueError("AR coefficient must be stationary")
    indices = np.asarray(observed_indices)
    x = design[indices]
    y = values[indices]
    # 2. 跨缺口的相邻“可见点”并不相邻：用实际间隔delta计算多步转移。
    # 这相当于对缺失残差积分，而不是先造答案再训练。
    delta = np.diff(indices)
    transition = np.power(rho, delta)
    variance_multiplier = (1 - transition**2) / (1 - rho**2)
    # 3. 用AR转移关系对白噪声化后的X、y做回归；首个点使用平稳初始方差。
    # 除以标准差后，误差协方差成为 sigma^2 I，便于使用共轭后验。
    x_white = np.empty_like(x)
    y_white = np.empty_like(y)
    x_white[0] = x[0] * np.sqrt(1 - rho**2)
    y_white[0] = y[0] * np.sqrt(1 - rho**2)
    x_white[1:] = (x[1:] - transition[:, None] * x[:-1]) / np.sqrt(variance_multiplier[:, None])
    y_white[1:] = (y[1:] - transition * y[:-1]) / np.sqrt(variance_multiplier)
    # 4. 后验精度=先验精度+数据贡献；Cholesky求解避免直接求逆。
    # mean是系数的后验均值，尚不是最终填补曲线。
    prior_precision = np.eye(x.shape[1]) / config["coefficient_prior_variance"]
    precision = prior_precision + x_white.T @ x_white
    factor = cho_factor(precision, lower=True)
    mean = cho_solve(factor, x_white.T @ y_white)
    # 5. 更新创新方差的逆Gamma后验，保留噪声强度的不确定性。
    shape = config["variance_prior_shape"] + len(y) / 2
    scale = config["variance_prior_scale"] + 0.5 * (
        y_white @ y_white - mean @ precision @ mean
    )
    # 方差尺度必须为正且有限，否则说明输入或数值计算不合法，直接报错。
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid posterior variance scale")
    # 6. 计算当前rho下的对数边际似然，用于比较不同rho的后验权重。
    # 行列式项不能省略，否则不同相关强度之间的概率比较不正确。
    logdet_r = -np.log1p(-rho**2) + np.log(variance_multiplier).sum()
    logdet_precision = 2 * np.log(np.diag(factor[0])).sum()
    logdet_prior = -x.shape[1] * np.log(config["coefficient_prior_variance"])
    a0, b0 = config["variance_prior_shape"], config["variance_prior_scale"]
    # 将高斯似然和共轭先验积分后的各项合在一起，全程用对数防止下溢。
    log_evidence = (
        -len(y) / 2 * np.log(2 * np.pi) - logdet_r / 2
        + (logdet_prior - logdet_precision) / 2
        + a0 * np.log(b0) - shape * np.log(scale)
        + gammaln(shape) - gammaln(a0)
    )
    # 7. 返回后验参数，而不是一个固定答案；后续还会抽系数、方差和轨迹。
    return {"mean": mean, "cholesky": np.tril(factor[0]), "shape": shape,
            "scale": scale, "log_evidence": float(log_evidence), "rho": rho}


def ar1_bridge(
    rho: float, length: int, left: float, right: float,
    variance: float, rng: np.random.Generator,
) -> np.ndarray:
    """从有左右端点约束的整段 AR(1) 残差分布抽样。

    条件精度矩阵的主对角线为 1+rho**2，副对角线为 -rho。
    采用 SciPy 带状 Cholesky 求解，避免把连续缺口当成独立点处理。
    """
    # 1. 检查长度和方差；单点缺口有解析公式，单独处理矩阵库的边界情形。
    if length < 1 or variance <= 0:
        raise ValueError("A bridge needs positive length and variance")
    if length == 1:
        precision = 1 + rho**2
        return np.array([rho * (left + right) / precision + np.sqrt(variance / precision) * rng.standard_normal()])
    # 2. 构造整段残差的三对角精度矩阵。副对角项把相邻缺失点联系起来。
    # 带状存储只保留两条对角线，避免构造大型稠密矩阵。
    bands = np.zeros((2, length))
    bands[0] = 1 + rho**2
    bands[1, :-1] = -rho
    # 3. 左右已知残差通过首尾方程约束缺口，实现“桥接”而非只向前预测。
    rhs = np.zeros(length)
    rhs[0] += rho * left
    rhs[-1] += rho * right
    # 4. 先解条件均值，再分解精度矩阵，准备生成具有正确相关结构的随机量。
    mean = solveh_banded(bands, rhs, lower=True)
    lower = cholesky_banded(bands, lower=True)
    upper = np.zeros_like(lower)
    upper[1] = lower[0]
    upper[0, 1:] = lower[1, :-1]
    # 解 L.T z = epsilon，而非 L z = epsilon，才能得到 Q^{-1} 协方差。
    noise = solve_banded((0, 1), upper, rng.standard_normal(length))
    # 5. 均值加相关随机波动，得到一整条缺口残差曲线，而非重复均值。
    return mean + np.sqrt(variance) * noise


def probabilistic_imputation(
    times: pd.DatetimeIndex, values: np.ndarray, mask: np.ndarray,
    config: dict, rng: np.random.Generator, use_ar1: bool,
) -> ImputationResult:
    # 1. 确认人工缺口合法，并区分“可见点”和“需要生成的点”。
    missing = check_case(values, mask)
    observed = np.flatnonzero(~mask)
    # 标准化参数只从可见出力估计，被遮挡原值不参与任何计算。
    center = float(np.mean(values[observed]))
    scale = float(np.std(values[observed]))
    if scale <= 0:
        raise ValueError("Constant context is not suitable for this benchmark")
    # 2. 构造只由时间生成的特征。无AR方法固定rho=0，带AR方法比较预设网格。
    # 两个方法的时间特征与可见背景相同，区别仅在残差模型。
    standardized = (values - center) / scale
    design = calendar_design(times, config)
    rhos = config["rho_grid"] if use_ar1 else [0.0]
    posteriors = [regression_posterior(design, standardized, observed, r, config) for r in rhos]
    # 3. 把每个rho的边际似然转为和为1的后验概率，避免只挑一个最优rho。
    log_weights = np.array([p["log_evidence"] for p in posteriors])
    # 先验为配置中列出的 rho 网格上的离散均匀分布，不冒称连续均匀先验。
    weights = np.exp(log_weights - logsumexp(log_weights))
    # 4. 预分配“100份曲线 x 缺口长度”的数组；每份都有自己的参数抽样。
    samples = np.empty((config["n_imputations"], len(missing)))
    parameter_rows = []
    for draw in range(len(samples)):
        # 4.1 先抽rho，再抽创新方差；不是把同一组参数固定运行100次。
        posterior = posteriors[int(rng.choice(len(posteriors), p=weights))]
        variance = 1 / rng.gamma(posterior["shape"], 1 / posterior["scale"])
        # 4.2 整组回归系数联合抽样；同一份曲线共享这组系数，传播参数不确定性。
        beta = posterior["mean"] + np.sqrt(variance) * solve_triangular(
            posterior["cholesky"].T, rng.standard_normal(design.shape[1]), lower=False,
        )
        # 4.3 计算本份样本的周期/趋势均值，并用左右已知残差约束整段抽样。
        expected = design @ beta
        left, right = missing[0] - 1, missing[-1] + 1
        residual = ar1_bridge(
            posterior["rho"], len(missing), standardized[left] - expected[left],
            standardized[right] - expected[right], variance, rng,
        )
        # 4.4 恢复到源出力数值尺度，保存本份缺口曲线及噪声参数。
        samples[draw] = center + scale * (expected[missing] + residual)
        parameter_rows.append({"draw_id": draw + 1, "rho": posterior["rho"],
                               "innovation_sd_source_unit": scale * np.sqrt(variance)})
    # 不截成非负或套用未知装机上限，避免隐瞒高斯模型的边界缺陷。
    # 5. 逐时刻中位数只用于点误差比较；100份样本另存，不能丢掉不确定性。
    return ImputationResult(
        point=np.median(samples, axis=0), samples=samples,
        diagnostics={"rho_values": list(rhos), "rho_posterior_weights": weights.tolist(),
                     "negative_sample_fraction": float(np.mean(samples < 0)),
                     "parameter_draws": parameter_rows},
    )


def impute_case(
    method: str, times: pd.DatetimeIndex, values: np.ndarray,
    mask: np.ndarray, config: dict, seed: int,
) -> ImputationResult:
    """所有方法只能接收遮挡后的 values；接口中没有答案参数。"""
    # 1. 所有方法先走相同输入检查。每个案例共用values、mask和时间戳。
    missing = check_case(values, mask)
    observed = np.flatnonzero(~mask)
    # 2. 线性基线：在相邻已知点之间连直线，不主动恢复日内周期。
    if method == "linear":
        return ImputationResult(np.interp(missing, observed, values[observed]))
    # 3. PCHIP基线：使用SciPy保形分段三次插值，禁止越过已知范围外推。
    if method == "pchip":
        interpolator = PchipInterpolator(observed, values[observed], extrapolate=False)
        return ImputationResult(interpolator(missing))
    # 4. 时刻中位数基线：例如缺失12:00，就取可见背景各天12:00的中位数。
    # 统计中不含被遮挡答案，也不读取其他案例或天气。
    if method == "seasonal_median":
        times = pd.DatetimeIndex(times)
        quarter = times.hour.to_numpy() * 4 + times.minute.to_numpy() // 15
        medians = pd.Series(values[observed]).groupby(quarter[observed]).median()
        return ImputationResult(medians.loc[quarter[missing]].to_numpy())
    # 5. 两个概率方法共用实现；随机种子由主流程固定，确保可重复运行。
    if method in {"calendar_mi", "calendar_ar1_mi"}:
        return probabilistic_imputation(
            times, values, mask, config, np.random.default_rng(seed),
            use_ar1=method == "calendar_ar1_mi",
        )
    # 配置中的拼写错误必须显式报错，不悄悄换成另一种方法。
    raise ValueError(f"Unknown imputation method: {method}")
