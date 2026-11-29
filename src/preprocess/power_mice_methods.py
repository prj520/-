"""MICE扩展方法：调用成熟库，不读取答案、天气或原始完整出力。

阅读顺序：build_mice_table -> mice_impute_case -> finish_result。
只有出力一列不完整；时间特征完整，所以没有多列之间反复反馈的必要。
这里不是R的mice-CART，也没有把随机森林单次均值预测冒充多重插补。
"""

from __future__ import annotations

# 一、只导入数据工具和上一轮的统一返回类型、输入检查及时间特征函数。
# 两个MICE库在实际调用时导入，旧版实验无需安装新依赖也能运行。
import numpy as np
import pandas as pd

from src.preprocess.power_imputation_methods import (
    ImputationResult, calendar_design, check_case,
)

# 二、明确实现名称。RF指LightGBM的random_forest模式，不是R mice的rf后端。
MICE_LABELS = {
    "mice_pmm_mi": "MICE-线性PMM",
    "mice_rf_pmm_mi": "MICE-随机森林PMM",
}


def build_mice_table(times, values, mask, base_config):
    # 1. 沿用旧版规则：只能有一段人工NaN，其余上下文必须完整。
    # 此函数没有答案参数，也不去完整源表构造可能泄露的出力滞后列。
    check_case(values, mask)
    times = pd.DatetimeIndex(times)
    if len(times) != len(values) or not np.all(np.diff(times.to_numpy(dtype="datetime64[ns]")) == np.timedelta64(15, "m")):
        raise ValueError("MICE requires the unchanged continuous 15-minute index")
    # 2. 时间特征与旧版完全相同：趋势、日内3阶及周内1阶傅里叶。
    # 去掉常数列：线性MICE由公式加截距，树模型不需要常数特征。
    design = calendar_design(times, base_config)[:, 1:]
    features = [f"calendar_{i:02d}" for i in range(design.shape[1])]
    table = pd.DataFrame(design, columns=features)
    table.insert(0, "power", np.asarray(values, dtype=float).copy())
    # 3. 只有power允许缺失；不人为造第二个缺失变量来凑“链式”形式。
    if table[features].isna().any().any():
        raise ValueError("Calendar predictors must be complete")
    return table, features


def finish_result(samples, values, mask, features, engine, details):
    # 1. 检查抽样完整、有限且与遮挡位置一一对应，再检查PMM供体来源。
    # PMM必须抽取已观测出力值；不能把模型预测均值直接当成PMM抽样。
    if samples.ndim != 2 or samples.shape[1] != int(mask.sum()) or not np.isfinite(samples).all():
        raise ValueError("Invalid MICE sample shape or non-finite draw")
    donors = np.asarray(values)[~mask]
    if not np.isin(samples, donors).all():
        raise ValueError("A PMM sample is not an observed donor value")
    # 2. 记录每份曲线的均值、标准差与一阶相关，便于检查份间变化与平滑性。
    # 这些是诊断，不是MCMC收敛证明；仅一列缺失时各次没有链式反馈。
    rows = []
    for draw, curve in enumerate(samples):
        correlation = float(np.corrcoef(curve[:-1], curve[1:])[0, 1]) if np.std(curve) > 0 else None
        rows.append({"draw_id": draw + 1, "gap_mean": float(curve.mean()),
                     "gap_sd": float(curve.std()), "lag1_correlation": correlation})
    # 3. 统一使用100份样本的逐点中位数评分；保留所有样本，不合成唯一“真值”。
    # PMM没有显式联合时序残差模型，不宣称能保证整段轨迹连续性或区间校准。
    return ImputationResult(np.median(samples, axis=0), samples, {
        "engine": engine, "features": features, "incomplete_columns": ["power"],
        "weather_used": False, "hidden_power_lags_used": False,
        "donor_check_passed": True, "observed_context_unchanged": True,
        "unique_complete_draws": int(len(np.unique(samples, axis=0))),
        "negative_sample_fraction": float(np.mean(samples < 0)),
        "joint_temporal_residual_model": False, "draw_summaries": rows, **details,
    })


def mice_impute_case(method, times, values, mask, base_config, config, seed):
    """输入只含被遮挡的出力；输出100份缺口曲线，不写任何原始数据。"""
    # 1. 复制数据以保护调用者；两种方法共用同一个可见背景和时间特征。
    values = np.asarray(values, dtype=float)
    mask = np.asarray(mask, dtype=bool)
    table, features = build_mice_table(times, values, mask, base_config)
    # 1.1 共享的是官方库调用部分；旧版仍走原输入检查及相同特征，数值口径不变。
    # 全量实验可显式传入自己的完整特征表，不必伪造连续时间或复制MICE实现。
    return mice_impute_table(method, table, features, mask, config, seed)


def mice_impute_table(method, table, features, mask, config, seed):
    """在已构造的时间特征表上调用MICE；表外自然缺失不参与拟合或导出。"""
    # 1. 表中只允许power存在指定缺失，预测列必须完整，已有值不能含无穷大。
    # 本接口不解释行间时间距离；调用方必须在筛选行之前构造真实时间特征。
    table = table.copy()
    mask = np.asarray(mask, dtype=bool)
    values = table["power"].to_numpy(dtype=float)
    if mask.shape != values.shape or not np.array_equal(np.isnan(values), mask):
        raise ValueError("MICE table must contain exactly the requested missing power rows")
    if not np.isfinite(values[~mask]).all() or not np.isfinite(table[features].to_numpy()).all():
        raise ValueError("MICE predictors and observed donors must be finite")
    observed = table.loc[~mask, "power"].to_numpy().copy()
    count = config["n_imputations"]
    # 2. 线性PMM：官方MICEData先抽回归系数，再随机抽邻近预测均值的供体。
    # rng是局部生成器，不设置全局np.random.seed，不影响其他方法的随机状态。
    if method == "mice_pmm_mi":
        from statsmodels.imputation.mice import MICEData
        chain = MICEData(table, perturbation_method=config["statsmodels_perturbation"],
                         k_pmm=config["mean_match_candidates"], rng=np.random.default_rng(seed))
        chain.set_imputer("power", formula=" + ".join(features),
                          k_pmm=config["mean_match_candidates"])
        samples = np.empty((count, int(mask.sum())))
        # 2.1 仅power缺失、所有预测列完整，因此每次更新都只拟合原本可见出力。
        # 上一次补出的power不作为下一次的自变量，无需人为设置长burn-in。
        for draw in range(count):
            chain.update_all(1)
            samples[draw] = chain.data.loc[mask, "power"].to_numpy().copy()
            np.testing.assert_array_equal(chain.data.loc[~mask, "power"], observed)
        # 2.2 只保存诊断所需的设置，不将官方库对象或内部补全表带入评分答案。
        return finish_result(samples, values, mask, features, "statsmodels.MICEData", {
            "coefficient_perturbation": config["statsmodels_perturbation"],
            "k_pmm": config["mean_match_candidates"], "updates_saved": count,
            "single_incomplete_column_no_feedback": True,
        })
    # 3. 随机森林PMM：由官方miceforest建立100个数据集，每份有自己的随机模型。
    # 明确指定random_forest模式，不把普通单次随机森林回归改名成MICE。
    if method == "mice_rf_pmm_mi":
        import miceforest as mf
        kernel = mf.ImputationKernel(
            table, num_datasets=config["independent_datasets"],
            variable_schema={"power": features},
            mean_match_candidates=config["mean_match_candidates"],
            mean_match_strategy="normal", save_all_iterations_data=False,
            copy_data=True, random_state=seed,
        )
        # 3.1 只有一个待补列，其他列不会随插补变化；一次更新即完成条件供体抽样。
        # 100份是num_datasets=100，不是把同一条点预测复制100次。
        kernel.mice(config["iterations_per_dataset"], verbose=False, **config["lightgbm"])
        samples = np.empty((count, int(mask.sum())))
        for draw in range(count):
            completed = kernel.complete_data(dataset=draw, inplace=False)
            samples[draw] = completed.loc[mask, "power"].to_numpy().copy()
            np.testing.assert_array_equal(completed.loc[~mask, "power"], observed)
            np.testing.assert_array_equal(completed[features], table[features])
        # 3.2 供体匹配保留已观测范围，但不保证极端值、整段相关或统计推断有效。
        return finish_result(samples, values, mask, features, "miceforest.ImputationKernel", {
            "datasets": config["independent_datasets"],
            "iterations_per_dataset": config["iterations_per_dataset"],
            "mean_match_candidates": config["mean_match_candidates"],
            "lightgbm": config["lightgbm"],
            "single_incomplete_column_no_feedback": True,
        })
    # 4. 对未知方法明确报错，不静默换成自写近似实现。
    raise ValueError(f"Unknown MICE method: {method}")
