"""截0只改变真实缺口负样本的测试；不拟合模型，不写正式数据。"""

# 一、测试使用固定小数组，不导入非负探索模型或人工实验答案。
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.preprocess.clip_power_real_imputations import clip_frames, load_protocol
from src.preprocess.fill_power_real_missing import DRAW_COLUMNS, TARGET, TIME, build_export_frames
from src.preprocess.power_imputation_methods import ImputationResult


class RealImputationClippingTests(unittest.TestCase):
    def example(self):
        # 已知值故意包含负值和零，证明规则只作用于生成值，而不是全表裁剪。
        times = pd.date_range("2025-07-01", periods=6, freq="15min")
        values = np.array([-2.0, 0.0, np.nan, np.nan, 5.0, 7.0])
        missing = np.isnan(values)
        source = pd.DataFrame({TIME: times.strftime("%Y-%m-%dT%H:%M"), TARGET: values,
            "target_status": np.where(missing, "missing_row", "observed"), "row_exists": ~missing,
            "weather_hour_local": times.floor("h").strftime("%Y-%m-%dT%H:%M"),
            "quarter_index": np.asarray(times.minute//15, dtype=np.int64)})
        inventory = pd.DataFrame({"gap_id": ["G001"]})
        samples = np.column_stack([np.arange(-75, 25, dtype=float), np.arange(100, dtype=float)])
        filled, multiple = build_export_frames(source, inventory, ImputationResult(np.median(samples, axis=0), samples))
        return source, inventory, filled, multiple, samples

    def test_only_generated_negative_cells_change_without_refitting(self):
        # 封住原拟合入口；确认无重拟合、正抽样不变、已知负数和零也完全不变。
        source, inventory, filled, multiple, samples = self.example()
        snapshots = [frame.copy(deep=True) for frame in [source, filled, multiple]]
        with patch("src.preprocess.fill_power_real_missing.sample_real_gaps", side_effect=AssertionError("No refit")):
            new_filled, new_multiple, changes, summary = clip_frames(source, inventory, filled, multiple)
        missing = source[TARGET].isna()
        np.testing.assert_array_equal(new_multiple.loc[missing, DRAW_COLUMNS].to_numpy().T, np.maximum(samples, 0))
        pd.testing.assert_frame_equal(new_multiple.loc[~missing], multiple.loc[~missing])
        self.assertEqual(new_filled.loc[0, TARGET], -2)
        self.assertEqual(new_filled.loc[1, TARGET], 0)
        self.assertEqual(summary["negative_samples_before"], 75)
        self.assertEqual(summary["negative_samples_after"], 0)
        self.assertEqual(len(changes), 75)
        self.assertTrue(changes.before.lt(0).all())
        self.assertTrue(changes.after.eq(0).all())
        for before, after in zip(snapshots, [source, filled, multiple]):
            pd.testing.assert_frame_equal(before, after)

    def test_uncertainty_and_median_are_recomputed_from_clipped_draws(self):
        # 旧中位数为负的合成案例应变0；区间和标准差必须与实际导出的100列一致。
        source, inventory, filled, multiple, samples = self.example()
        new, _, _, summary = clip_frames(source, inventory, filled, multiple)
        missing = source[TARGET].isna()
        clipped = np.maximum(samples, 0)
        np.testing.assert_array_equal(new.loc[missing, TARGET], np.median(clipped, axis=0))
        np.testing.assert_array_equal(new.loc[missing, "imputation_lower90"], np.quantile(clipped, .05, axis=0))
        np.testing.assert_array_equal(new.loc[missing, "imputation_upper90"], np.quantile(clipped, .95, axis=0))
        np.testing.assert_array_equal(new.loc[missing, "imputation_sample_sd"], clipped.std(axis=0, ddof=1))
        self.assertTrue(new.loc[missing, "imputation_negative_probability"].eq(0).all())
        self.assertTrue(new.loc[~missing, "imputation_lower90"].isna().all())
        np.testing.assert_array_equal(new.target_renewable_power_observed, source[TARGET])
        self.assertEqual(summary["median_values_changed"], 1)

    def test_zero_negative_samples_is_a_no_op(self):
        # 已无负值时重复后处理不应改变任何数值或凭空产生更改记录。
        source, inventory, filled, multiple, _ = self.example()
        first, draws, _, _ = clip_frames(source, inventory, filled, multiple)
        second, again, changes, summary = clip_frames(source, inventory, first, draws)
        pd.testing.assert_frame_equal(first, second)
        pd.testing.assert_frame_equal(draws, again)
        self.assertTrue(changes.empty)
        self.assertEqual(summary["negative_samples_before"], 0)

    def test_changed_known_values_masks_or_missing_columns_fail(self):
        # 原观测改值、时序错位、缺失标记错位或少一份样本都必须在导出前报错。
        source, inventory, filled, multiple, _ = self.example()
        for column, index, value in [("imputation_001", 1, 10), ("is_imputed", 2, False), (TIME, 2, "wrong")]:
            corrupted = multiple.copy(deep=True)
            corrupted.loc[index, column] = value
            with self.assertRaises(AssertionError):
                clip_frames(source, inventory, filled, corrupted)
        with self.assertRaises(ValueError):
            clip_frames(source, inventory, filled, multiple.drop(columns="imputation_100"))

    def test_protocol_keeps_the_established_parent_and_disables_new_models(self):
        # 正式截0配置只能引用既定v1，不排除原零值，也不允许天气输入或预测实验。
        config = load_protocol()
        self.assertEqual(config["parent_config"], "configs/power_real_imputation_v1.json")
        self.assertEqual(config["method"], "calendar_ar1_mi")
        for flag in ["refit", "resample", "modify_observations", "weather_allowed", "forecast_experiments_allowed"]:
            self.assertFalse(config[flag])


# 二、执行该文件仅运行隔离测试，不会处理正式缺口。
if __name__ == "__main__":
    unittest.main()
