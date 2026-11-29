"""全量比较的程序自检；正式224次比较由evaluation入口运行。"""

# 一、仅创建内存模拟数据，不改源表、冻结窗口或前两轮结果。
import copy
import json
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

# 二、复用正式代码检查全量口径、时间特征及多段真实缺失处理。
from src.paths import PROJECT_ROOT
from src.evaluation.run_power_imputation_validation import TIME, TARGET, load_calendar
from src.evaluation.run_power_full_imputation_validation import (
    DEFAULT_CONFIG, build_full_input, load_full_config, method_seed,
)
from src.preprocess.power_imputation_methods import calendar_design, impute_case
from src.preprocess.power_mice_methods import mice_impute_case
from src.preprocess.power_full_imputation_methods import (
    check_full_case, full_calendar_design, full_impute_case,
)


class PowerFullImputationTests(unittest.TestCase):
    # 保留正式参数的独立副本；模拟自检时才减少抽样份数与树数。
    def setUp(self):
        self.base, self.mice, self.config = load_full_config(DEFAULT_CONFIG)

    def synthetic_case(self, natural_missing=True):
        # 造13日数据：正中一天为人工缺口，左右另有自然缺失但紧邻端点完整。
        times = pd.date_range("2025-07-01", periods=13*96, freq="15min")
        rng = np.random.default_rng(15)
        values = 100 + 20*np.sin(np.arange(len(times))*2*np.pi/96) + rng.normal(0, 3, len(times))
        mask = np.zeros(len(times), dtype=bool)
        mask[6*96:7*96] = True
        natural = np.zeros(len(times), dtype=bool)
        if natural_missing:
            natural[1*96:3*96] = True
            natural[10*96:11*96] = True
        values[mask | natural] = np.nan
        return times, values, mask, natural

    def test_full_input_includes_previously_reserved_dates_and_same_gap(self):
        # 对真实C002构建全量输入，检查44,160行、1,632个自然NaN及原96点遮挡。
        calendar = load_calendar(self.base)
        manifest = pd.read_csv(PROJECT_ROOT / self.base["sample_directory"] / "cases.csv")
        case = manifest.loc[manifest.case_id.eq("C002")].iloc[0].to_dict()
        frame = build_full_input(calendar, case)
        self.assertEqual(len(frame), 44160)
        self.assertEqual(int(frame.natural_mask.sum()), 1632)
        self.assertEqual(int(frame.artificial_mask.sum()), 96)
        self.assertEqual(int(frame.input_power.notna().sum()), 42528-96)
        self.assertEqual(frame[TIME].iloc[-1], pd.Timestamp("2026-08-30 23:45"))
        self.assertTrue(frame.loc[frame[TIME].ge("2026-06-01"), "input_power"].notna().all())
        # 未遮挡观测与源表一致，原源表仍有42,528个值；不能在原数组上就地改写。
        visible = ~(frame.artificial_mask | frame.natural_mask)
        np.testing.assert_array_equal(frame.loc[visible, "input_power"], calendar.loc[visible, TARGET])
        self.assertEqual(int(calendar[TARGET].notna().sum()), 42528)

    def test_original_local_design_is_preserved_inside_frozen_window(self):
        # 全量时间特征在原C001局部窗口内应与旧特征一致，防止无意改变趋势先验。
        calendar = load_calendar(self.base)
        case = pd.read_csv(PROJECT_ROOT / self.base["sample_directory"] / "cases.csv").iloc[0].to_dict()
        frame = build_full_input(calendar, case)
        full = full_calendar_design(pd.DatetimeIndex(frame[TIME]), frame.artificial_mask.to_numpy(), self.base)
        local = pd.read_csv(PROJECT_ROOT / self.base["sample_directory"] / "inputs/C001.csv.gz", parse_dates=[TIME])
        positions = pd.Index(frame[TIME]).get_indexer(local[TIME])
        np.testing.assert_allclose(full[positions], calendar_design(pd.DatetimeIndex(local[TIME]), self.base), rtol=0, atol=1e-13)

    def test_all_methods_handle_other_natural_gaps_without_touching_them(self):
        # 七方法都应只返回人工缺口；模型输入中的其他真实NaN始终不变。
        times, values, mask, natural = self.synthetic_case()
        before = values.copy()
        base, mice = copy.deepcopy(self.base), copy.deepcopy(self.mice)
        base["n_imputations"] = 5
        mice.update(n_imputations=5, independent_datasets=5)
        mice["lightgbm"]["num_iterations"] = 8
        for method in self.config["methods"]:
            result = full_impute_case(method, times, values, mask, natural, base, mice, 12)
            self.assertEqual(result.point.shape, (96,))
            self.assertTrue(np.isfinite(result.point).all())
            np.testing.assert_array_equal(values, before)
            if method.endswith("_mi"):
                self.assertEqual(result.samples.shape, (5, 96))
                self.assertEqual(result.diagnostics["natural_missing_values_generated"], 0)
            if method.startswith("mice_"):
                self.assertTrue(np.isin(result.samples, values[np.isfinite(values)]).all())

    def test_full_and_old_methods_agree_on_identical_complete_context(self):
        # 不改变上下文时，三确定性及两贝叶斯方法应重现旧算法，而不是偷偷换模型。
        times, values, mask, natural = self.synthetic_case(natural_missing=False)
        base = {**self.base, "n_imputations": 8}
        for method in self.base["methods"]:
            old = impute_case(method, times, values, mask, base, 13)
            full = full_impute_case(method, times, values, mask, natural, base, self.mice, 13)
            np.testing.assert_allclose(full.point, old.point, rtol=0, atol=1e-8)
            if old.samples is not None:
                np.testing.assert_allclose(full.samples, old.samples, rtol=0, atol=1e-8)

    def test_shared_mice_refactor_reproduces_saved_local_c002_samples(self):
        # 重构只共享官方库调用；用原C002和原种子重现已保存100份，不覆盖旧文件。
        path = PROJECT_ROOT / self.base["sample_directory"] / "inputs/C002.csv.gz"
        inputs = pd.read_csv(path, parse_dates=[TIME], float_precision="round_trip")
        for method in self.mice["methods"]:
            seed = method_seed(1, method, self.base, self.mice)
            result = mice_impute_case(method, pd.DatetimeIndex(inputs[TIME]), inputs.input_power.to_numpy(),
                inputs.artificial_mask.to_numpy(dtype=bool), self.base, self.mice, seed)
            old = pd.read_csv(PROJECT_ROOT / self.mice["output_directory"] / "imputations" / f"C002_{method}.csv.gz", float_precision="round_trip")
            np.testing.assert_array_equal(result.samples, old.drop(columns=TIME).to_numpy().T)

    def test_masks_cannot_overlap_leak_or_compress_time(self):
        # 故意构造错误输入，确保真实NaN与人工NaN不能混淆、答案不能仍然可见。
        times, values, mask, natural = self.synthetic_case()
        overlap = natural.copy()
        overlap[mask] = True
        with self.assertRaises(ValueError):
            check_full_case(times, values, mask, overlap)
        leaked = values.copy()
        leaked[mask] = 100
        with self.assertRaises(ValueError):
            check_full_case(times, leaked, mask, natural)
        keep = np.arange(len(times)) != 50
        with self.assertRaises(ValueError):
            check_full_case(times[keep], values[keep], mask[keep], natural[keep])

    def test_configuration_cannot_silently_restore_holdout_or_fill_real_gaps(self):
        # 用mock修改内存配置，不改磁盘；当前用户确认的全量必须包含原留出期。
        original = json.loads(DEFAULT_CONFIG.read_text(encoding="utf-8"))
        original_read = type(DEFAULT_CONFIG).read_text
        for key, value in [("include_previous_holdout", False), ("real_gap_filling_allowed", True), ("weather_allowed", True)]:
            modified = {**original, key: value}
            def read_text(path, *args, **kwargs):
                return json.dumps(modified) if path == DEFAULT_CONFIG else original_read(path, *args, **kwargs)
            with patch.object(type(DEFAULT_CONFIG), "read_text", read_text):
                with self.assertRaises(ValueError):
                    load_full_config(DEFAULT_CONFIG)


# 本文件直接运行时才执行程序自检，导入不会启动正式224次比较。
if __name__ == "__main__":
    unittest.main()
