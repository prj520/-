"""验证人工遮挡、后验计算与答案隔离；不使用天气或真实缺口填补。"""

# 一、测试工具：复制配置、创建临时文件、使用Python自带unittest执行断言。
import copy
import json
import tempfile
import unittest
from pathlib import Path

# 二、数值工具只用于构造已知答案的小数据，不读取天气或运行真实填补。
import numpy as np
import pandas as pd
from scipy.special import gammaln

# 三、导入待检验函数。导入模块不会执行main，也不会自动重跑32个案例。
from src.evaluation.run_power_imputation_validation import (
    DEFAULT_CONFIG, TIME, TARGET, load_config, score_imputation, select_cases,
)
from src.preprocess.power_imputation_methods import (
    ImputationResult, ar1_bridge, check_case, impute_case, regression_posterior,
)


class PowerImputationValidationTests(unittest.TestCase):
    # 每个测试开始前都读取同一份规则，防止测试和正式验证使用不同参数含义。
    def setUp(self):
        self.config = load_config(DEFAULT_CONFIG)

   # 通用小样本：6天“日周期+随机波动”，只隐藏第3天，方便检查方法行为。
    def synthetic_case(self):
        # 先造有答案的完整序列，再把遮挡处设为NaN，模拟真实传入模型的数据。
        times = pd.date_range("2025-08-01", periods=6 * 96, freq="15min")
        rng = np.random.default_rng(123)
        values = 100 + 25 * np.sin(2 * np.pi * np.arange(len(times)) / 96) + rng.normal(0, 2, len(times))
        mask = np.zeros(len(times), dtype=bool)
        mask[2*96:3*96] = True
        values[mask] = np.nan
        return times, values, mask

    # 测试1：模型收到的必须已经是缺失输入；答案仍可见或背景另有缺口都应报错。
    def test_mask_requires_hidden_values_and_no_other_missingness(self):
        # 正常案例的遮挡位置数应为96，即1个完整日。
        _, values, mask = self.synthetic_case()
        self.assertEqual(len(check_case(values, mask)), 96)
        # 故意把遮挡位置填成数值，确认程序不会接受“答案未真正隐藏”的输入。
        leaked = values.copy()
        leaked[mask] = 1
        with self.assertRaises(ValueError):
            check_case(leaked, mask)
        # 再故意让已知背景缺值，确认程序不把它悄悄当成同一个人工缺口处理。
        values[0] = np.nan
        with self.assertRaises(ValueError):
            check_case(values, mask)

    # 测试2：固定种子应产生同样32个窗口，季节/长度平衡，且不进入最终留出期。
    def test_selection_is_reproducible_balanced_and_outside_holdout(self):
        # 用全有值的模拟日历测试选窗规则，与实际出力大小无关。
        times = pd.date_range("2025-05-28", "2026-08-30 23:45", freq="15min")
        frame = pd.DataFrame({TIME: times, TARGET: np.ones(len(times))})
        # 同样输入调用两次，清单应逐项相等，而不仅是数量相等。
        first, _ = select_cases(frame, self.config)
        second, _ = select_cases(frame, self.config)
        pd.testing.assert_frame_equal(first, second)
        self.assertEqual(len(first), 32)
        self.assertTrue(first.groupby(["season", "gap_days"]).size().eq(2).all())
        self.assertTrue((first.context_end < pd.Timestamp(self.config["holdout_start"])).all())
        # 按时间比较相邻遮挡块，要求后一块起点晚于前一块终点。
        intervals = first.sort_values("start")
        self.assertTrue((intervals.start.iloc[1:].to_numpy() > intervals.end.iloc[:-1].to_numpy()).all())
        # 源表中人为安排一个真实缺口，之后任何案例的背景都不能覆盖它。
        frame.loc[frame[TIME].between("2025-08-10", "2025-08-10 23:45"), TARGET] = np.nan
        changed, _ = select_cases(frame, self.config)
        for row in changed.itertuples():
            self.assertFalse(row.context_start <= pd.Timestamp("2025-08-10") <= row.context_end)

    def test_bayesian_posterior_matches_dense_gaussian_calculation(self):
        # 独立构造稠密 AR(1) 协方差，检查跨过缺口的稀疏时间似然。
        rng = np.random.default_rng(8)
        design = np.column_stack([np.ones(14), np.linspace(-1, 1, 14)])
        values = rng.normal(size=14)
        indices = np.array([0, 1, 2, 8, 9, 10, 13])
        rho = 0.72
        # 先调用正式的多步转移算法，再独立用完整协方差矩阵计算参考答案。
        result = regression_posterior(design, values, indices, rho, self.config)
        covariance = rho ** np.abs(indices[:, None] - indices[None, :]) / (1 - rho**2)
        x, y = design[indices], values[indices]
        inverse = np.linalg.inv(covariance)
        # 参考计算显式求逆，仅适用于这个小测试，不用于正式长序列计算。
        prior = np.eye(2) / self.config["coefficient_prior_variance"]
        precision = prior + x.T @ inverse @ x
        expected_mean = np.linalg.solve(precision, x.T @ inverse @ y)
        expected_scale = self.config["variance_prior_scale"] + 0.5 * (y @ inverse @ y - expected_mean @ precision @ expected_mean)
        a0, b0 = self.config["variance_prior_shape"], self.config["variance_prior_scale"]
        shape = a0 + len(y) / 2
        # 同时核对边际似然，因为rho后验权重依赖它，不能只检查系数均值。
        evidence = (-len(y) / 2 * np.log(2*np.pi) - np.linalg.slogdet(covariance)[1] / 2
                    + (np.linalg.slogdet(prior)[1] - np.linalg.slogdet(precision)[1]) / 2
                    + a0*np.log(b0) - shape*np.log(expected_scale) + gammaln(shape) - gammaln(a0))
        # 两套独立实现的后验均值、方差尺度和对数似然应在数值精度内一致。
        np.testing.assert_allclose(result["mean"], expected_mean, rtol=1e-10)
        self.assertAlmostEqual(result["scale"], expected_scale, places=10)
        self.assertAlmostEqual(result["log_evidence"], evidence, places=10)

    # 测试4：抽很多条短残差曲线，检查实际均值和协方差是否符合理论条件分布。
    def test_ar_bridge_empirical_mean_and_covariance(self):
        # 先用稠密精度矩阵算理论结果，左右端点和方差都固定。
        rho, length, left, right, variance = 0.7, 4, 2.0, -1.0, 0.4
        precision = np.diag(np.full(length, 1 + rho**2)) + np.diag(np.full(length-1, -rho), 1) + np.diag(np.full(length-1, -rho), -1)
        rhs = np.array([rho*left, 0, 0, rho*right])
        expected_mean = np.linalg.solve(precision, rhs)
        expected_covariance = variance * np.linalg.inv(precision)
        # 固定种子抽12000条，允许有限抽样误差；不是只看单条曲线是否“好看”。
        rng = np.random.default_rng(17)
        draws = np.array([ar1_bridge(rho, length, left, right, variance, rng) for _ in range(12000)])
        np.testing.assert_allclose(draws.mean(axis=0), expected_mean, atol=0.025)
        np.testing.assert_allclose(np.cov(draws.T), expected_covariance, atol=0.025)

    # 测试5：单个缺失点也必须同时受左右端点影响，不能漏加其中一侧。
    def test_single_missing_point_uses_both_endpoints(self):
        # 使用极小方差，让抽样几乎等于可手算的条件均值，检查边界公式。
        rng = np.random.default_rng(2)
        draws = [ar1_bridge(0.5, 1, 2, 4, 1e-15, rng)[0] for _ in range(3)]
        np.testing.assert_allclose(draws, 0.5*(2+4)/(1+0.5**2), atol=1e-6)

    # 测试6：概率方法既要产生不同补全样本，也要在相同种子下可重复。
    def test_probability_draws_are_reproducible_and_do_not_modify_inputs(self):
        # 保留调用前的输入副本；本测试用30份减少测试时间，不改正式100份配置。
        times, values, mask = self.synthetic_case()
        before = values.copy()
        config = {**self.config, "n_imputations": 30}
        # 两种概率方法分别重复调用，检查样本一致、输入不变、后验权重和为1。
        for method in ["calendar_mi", "calendar_ar1_mi"]:
            first = impute_case(method, times, values, mask, config, 123)
            second = impute_case(method, times, values, mask, config, 123)
            np.testing.assert_array_equal(first.samples, second.samples)
            np.testing.assert_array_equal(values, before)
            self.assertEqual(first.samples.shape, (30, 96))
            self.assertGreater(np.std(first.samples[:, 30]), 0)
            self.assertAlmostEqual(sum(first.diagnostics["rho_posterior_weights"]), 1.0)

    # 测试7：三种确定性方法只返回指定缺口，不修改原数组、不假造概率样本。
    def test_deterministic_methods_preserve_input_and_fill_only_requested_gap(self):
        # 每个方法都接收同一个values/mask；调用后仍与原输入逐项比较。
        times, values, mask = self.synthetic_case()
        before = values.copy()
        for method in ["linear", "pchip", "seasonal_median"]:
            result = impute_case(method, times, values, mask, self.config, 1)
            self.assertEqual(result.point.shape, (96,))
            self.assertTrue(np.isfinite(result.point).all())
            self.assertIsNone(result.samples)
            np.testing.assert_array_equal(values, before)

    # 测试8：评分公式用可手算的小数组核验，特别检查高效CRPS公式。
    def test_metric_crps_matches_pairwise_definition(self):
        # 令点估计恰好等于原值，则MAE与爬坡误差都应为0。
        truth = np.array([2.0, 3.0, 4.0])
        samples = np.array([[1, 2, 3], [2, 3, 4], [3, 4, 5]], dtype=float)
        result = ImputationResult(truth.copy(), samples)
        score = score_imputation(truth, result, 3, 1, 5)
        # 这里直接枚举样本两两距离，作为正式“排序版CRPS”的独立参考。
        expected = np.mean(np.abs(samples-truth)) - 0.5*np.mean(np.abs(samples[:, None, :] - samples[None, :, :]))
        self.assertAlmostEqual(score["crps"], expected)
        self.assertEqual(score["mae"], 0)
        self.assertEqual(score["ramp_mae"], 0)

    # 测试9：即使有人在配置里打开天气或真实填补，当前程序也必须拒绝执行。
    def test_configuration_cannot_enable_weather_or_real_filling(self):
        # 临时配置只存在测试目录中，不修改项目的正式JSON文件。
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "config.json"
            for field in ["weather_allowed", "real_gap_filling_allowed"]:
                config = copy.deepcopy(self.config)
                config[field] = True
                path.write_text(json.dumps(config), encoding="utf-8")
                # 预期报错本身就是测试成功，不是程序崩溃被忽略。
                with self.assertRaises(ValueError):
                    load_config(path)


# 直接执行本测试文件时运行测试；导入时只定义测试类，不启动任何实验。
if __name__ == "__main__":
    unittest.main()
