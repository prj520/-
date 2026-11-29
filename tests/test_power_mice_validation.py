"""MICE扩展的程序自检，不是32案例正式实验；不改写冻结案例。"""

# 一、测试只生成小规模模拟数据；运行这些测试不等于已完成正式比较。
import copy
import json
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

# 二、正式方法与配置校验函数是被检验对象，不能在测试里另造一套插补算法。
from src.evaluation.run_power_mice_validation import DEFAULT_CONFIG, load_extension_config
from src.preprocess.power_imputation_methods import calendar_design
from src.preprocess.power_mice_methods import build_mice_table, mice_impute_case


class PowerMiceValidationTests(unittest.TestCase):
    # 每次测试复制正式配置；仅减少样本份数和树数以加快小数据自检。
    def setUp(self):
        self.base, original = load_extension_config(DEFAULT_CONFIG)
        self.config = copy.deepcopy(original)
        self.config.update(n_imputations=5, independent_datasets=5)
        self.config["lightgbm"]["num_iterations"] = 12
        self.times = pd.date_range("2025-08-01", periods=8*96, freq="15min")
        rng = np.random.default_rng(14)
        self.values = 100 + 25*np.sin(np.arange(len(self.times))*2*np.pi/96) + rng.normal(0, 4, len(self.times))
        self.mask = np.zeros(len(self.times), dtype=bool)
        self.mask[3*96:4*96] = True
        self.values[self.mask] = np.nan

    def test_features_match_v0_and_do_not_include_hidden_power(self):
        # 特征应逐项等于旧版时间设计矩阵（去掉截距），没有天气或完整出力滞后。
        table, features = build_mice_table(self.times, self.values, self.mask, self.base)
        np.testing.assert_array_equal(table[features], calendar_design(self.times, self.base)[:, 1:])
        self.assertEqual(len(features), 9)
        self.assertEqual(list(table.columns), ["power", *features])
        self.assertTrue(table.power.isna().to_numpy().tolist() == self.mask.tolist())
        # 如果遮挡位置仍有原值，方法必须拒绝，不能把原值当作模型输入。
        leaked = self.values.copy()
        leaked[self.mask] = 123
        with self.assertRaises(ValueError):
            build_mice_table(self.times, leaked, self.mask, self.base)

    def test_time_axis_must_stay_quarter_hourly(self):
        # pandas可能用微秒或纳秒存时间，正常15分钟轴都应接受，缺一行必须报错。
        build_mice_table(self.times.as_unit("us"), self.values, self.mask, self.base)
        keep = np.arange(len(self.times)) != 100
        with self.assertRaises(ValueError):
            build_mice_table(self.times[keep], self.values[keep], self.mask[keep], self.base)

    def test_both_mice_methods_generate_reproducible_observed_donors(self):
        # 两方法均重复两次：必须同种子同结果，输入不变，份间又确实存在差别。
        before = self.values.copy()
        for method in ["mice_pmm_mi", "mice_rf_pmm_mi"]:
            first = mice_impute_case(method, self.times, self.values, self.mask, self.base, self.config, 123)
            second = mice_impute_case(method, self.times, self.values, self.mask, self.base, self.config, 123)
            np.testing.assert_array_equal(first.samples, second.samples)
            np.testing.assert_array_equal(self.values, before)
            np.testing.assert_allclose(first.point, np.median(first.samples, axis=0))
            self.assertEqual(first.samples.shape, (5, 96))
            self.assertGreater(len(np.unique(first.samples, axis=0)), 1)
            self.assertTrue(np.isin(first.samples, self.values[~self.mask]).all())
            self.assertFalse(first.diagnostics["weather_used"])
            self.assertTrue(first.diagnostics["observed_context_unchanged"])

    def test_different_seeds_change_draws_not_masks(self):
        # 随机性只能改变生成的数值，不能重选缺口；两次输出位置数始终为96。
        for method in ["mice_pmm_mi", "mice_rf_pmm_mi"]:
            first = mice_impute_case(method, self.times, self.values, self.mask, self.base, self.config, 7)
            second = mice_impute_case(method, self.times, self.values, self.mask, self.base, self.config, 8)
            self.assertFalse(np.array_equal(first.samples, second.samples))
            self.assertEqual(first.samples.shape, second.samples.shape)

    def test_invalid_scope_is_rejected_without_reading_or_writing_data(self):
        # 用mock只替换JSON读入，不修改磁盘配置；危险参数必须在创建输出前报错。
        original = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
        for field, value in [("weather_allowed", True), ("real_gap_filling_allowed", True),
                             ("lagged_power_allowed", True), ("n_imputations", 1),
                             ("output_directory", "outputs/imputation_validation/v0_20261017/child")]:
            modified = {**original, field: value}
            # 只拦截扩展配置文件，保留原v0配置的正常读取和验证逻辑。
            original_read = type(DEFAULT_CONFIG).read_text
            def read_text(path, *args, **kwargs):
                return json.dumps(modified) if path == DEFAULT_CONFIG else original_read(path, *args, **kwargs)
            with patch.object(type(DEFAULT_CONFIG), "read_text", read_text):
                with self.assertRaises(ValueError):
                    load_extension_config(DEFAULT_CONFIG)


# 直接运行测试模块才进入unittest，不自动启动32案例实验。
if __name__ == "__main__":
    unittest.main()
