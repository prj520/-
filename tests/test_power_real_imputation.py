"""真实填补入口的自检；模拟数据不写入正式产物目录。"""

# 一、测试只在内存及临时目录中运行，旧32案例及真实源文件均只读。
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.preprocess.fill_power_real_missing import (
    TIME, TARGET, audit_frames, build_export_frames, gap_summary, load_inputs, load_protocol, read_csv,
)
from src.preprocess.power_full_imputation_methods import full_probability_imputation
from src.preprocess.power_imputation_methods import calendar_design
from src.preprocess.power_real_imputation_methods import check_real_series, missing_blocks, sample_real_gaps


class RealPowerImputationTests(unittest.TestCase):
    def setUp(self):
        # 保留正式参数副本，小型自检只减少份数，正式入口仍固定100份。
        self.config, self.base = load_protocol()
        self.small_base = self.base | {"n_imputations": 8}

    def example(self):
        # 在8天模拟出力中挖两个内部缺口，额外保留一个真实零值作防误填检查。
        times = pd.date_range("2025-07-01", periods=8*96, freq="15min")
        rng = np.random.default_rng(9)
        values = 100+20*np.sin(np.arange(len(times))*2*np.pi/96)+rng.normal(0, 2, len(times))
        values[20] = 0
        values[2*96:3*96] = np.nan
        values[5*96:5*96+4] = np.nan
        missing = np.isnan(values)
        source = pd.DataFrame({TIME: times.strftime("%Y-%m-%dT%H:%M"), TARGET: values,
            "row_exists": ~missing, "target_status": np.where(missing, "missing_row", "observed"),
            "weather_hour_local": times.floor("h").strftime("%Y-%m-%dT%H:%M"),
            "quarter_index": np.asarray(times.minute//15, dtype=np.int64)})
        inventory = pd.DataFrame([{"gap_id": f"G{i:03d}", "start_time": times[b[0]].isoformat(timespec="minutes"),
            "end_time": times[b[-1]].isoformat(timespec="minutes"), "missing_slots_15min": len(b),
            "duration_days": len(b)/96, "source_pattern": "missing_row"}
            for i, b in enumerate(missing_blocks(values), 1)])
        return source, inventory

    def test_registered_source_has_eight_internal_gaps_and_33_zeros(self):
        # 真实文件只读；第一次真实缺口仅有左侧一天历史，但仍有两个已知端点。
        source, inventory = load_inputs(self.config)
        blocks, observed = check_real_series(pd.DatetimeIndex(source[TIME]), source[TARGET].to_numpy())
        self.assertEqual([len(b) for b in blocks], [384, 384, 96, 96, 96, 288, 192, 96])
        self.assertEqual(len(observed), 42528)
        self.assertEqual(int(source[TARGET].eq(0).sum()), 33)
        self.assertEqual(len(inventory), 8)

    def test_same_inputs_one_gap_match_compared_mathematics(self):
        # 一段缺口、相同设计和种子时，真实入口应复现已比较版本的全部抽样。
        source, _ = self.example()
        values = source[TARGET].to_numpy().copy()
        values[5*96:5*96+4] = 100
        times = pd.DatetimeIndex(source[TIME])
        observed = np.flatnonzero(np.isfinite(values))
        missing = np.flatnonzero(np.isnan(values))
        expected = full_probability_imputation(calendar_design(times, self.small_base), values,
            missing, observed, self.small_base, 70, use_ar1=True)
        actual = sample_real_gaps(times, values, self.small_base, 70)
        np.testing.assert_array_equal(actual.samples, expected.samples)

    def test_multiple_gaps_fit_once_without_mutating_source(self):
        # 各rho只拟合一次，不能把前一缺口的估计值作为后一缺口的已知值。
        from src.preprocess.power_imputation_methods import regression_posterior
        source, _ = self.example()
        before = source.copy(deep=True)
        with patch("src.preprocess.power_real_imputation_methods.regression_posterior", wraps=regression_posterior) as method:
            result = sample_real_gaps(pd.DatetimeIndex(source[TIME]), source[TARGET].to_numpy(), self.small_base, 18)
        self.assertEqual(method.call_count, len(self.base["rho_grid"]))
        for call in method.call_args_list:
            np.testing.assert_array_equal(call.args[2], np.flatnonzero(source[TARGET].notna()))
        self.assertEqual(result.samples.shape, (8, 100))
        self.assertTrue(np.isfinite(result.samples).all())
        self.assertTrue(np.any(np.ptp(result.samples, axis=0) > 0))
        pd.testing.assert_frame_equal(source, before)

    def test_one_draw_shares_parameters_across_all_gaps(self):
        # 用零残差桥记录参数，保证同一份完整数据中的每段使用相同rho、方差和beta。
        source, _ = self.example()
        with patch("src.preprocess.power_real_imputation_methods.ar1_bridge", side_effect=lambda r, n, l, h, v, g: np.zeros(n)) as bridge:
            result = sample_real_gaps(pd.DatetimeIndex(source[TIME]), source[TARGET].to_numpy(), self.small_base, 12)
        self.assertEqual(bridge.call_count, 16)
        design = calendar_design(pd.DatetimeIndex(source[TIME]), self.small_base)[source[TARGET].isna()]
        for i, draw in enumerate(result.diagnostics["parameter_draws"]):
            first, second = bridge.call_args_list[2*i:2*i+2]
            self.assertEqual(first.args[0], second.args[0])
            self.assertEqual(first.args[4], second.args[4])
            expected = result.diagnostics["standardization_mean"] + result.diagnostics["standardization_sd"]*(design@draw["beta_standardized"])
            np.testing.assert_allclose(result.samples[i], expected, atol=1e-12)

    def test_export_round_trip_preserves_observations_zeros_and_missing_copy(self):
        # 读回普通CSV后逐值核对；100列每列都是完整数据，原始NaN仍在单独副本。
        source, inventory = self.example()
        result = sample_real_gaps(pd.DatetimeIndex(source[TIME]), source[TARGET].to_numpy(), self.small_base, 21)
        filled, multiple = build_export_frames(source, inventory, result)
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            for name, frame in [("source", source), ("filled", filled), ("multiple", multiple)]:
                frame.to_csv(directory/f"{name}.csv", index=False, encoding="utf-8-sig")
            pd.testing.assert_frame_equal(read_csv(directory/"source.csv"), source)
            audit_frames(source, read_csv(directory/"filled.csv"), read_csv(directory/"multiple.csv"), result)
        self.assertEqual(filled.loc[20, TARGET], 0)
        self.assertFalse(filled.loc[20, "is_imputed"])
        self.assertEqual(int(filled.target_renewable_power_observed.isna().sum()), 100)

    def test_negative_draws_and_negative_medians_are_retained(self):
        # 故意注入负样本，确认导出不会偷偷归零，也不会删除或重新抽取不利结果。
        source, inventory = self.example()
        result = sample_real_gaps(pd.DatetimeIndex(source[TIME]), source[TARGET].to_numpy(), self.small_base, 21)
        result.samples[:, 0] = -np.arange(1, 9)
        result.point = np.median(result.samples, axis=0)
        filled, multiple = build_export_frames(source, inventory, result)
        audit_frames(source, filled, multiple, result)
        self.assertEqual(filled.loc[2*96, TARGET], -4.5)
        self.assertEqual(filled.loc[2*96, "imputation_negative_probability"], 1)
        self.assertTrue(filled.loc[2*96, "imputed_point_negative"])
        self.assertGreater(gap_summary(source, filled, inventory).negative_point_count.sum(), 0)

    def test_corrupt_observations_masks_gaps_or_draws_fail_audit(self):
        # 分别破坏观测值、缺失标记、缺口标签、抽样值，审计必须逐项发现。
        source, inventory = self.example()
        result = sample_real_gaps(pd.DatetimeIndex(source[TIME]), source[TARGET].to_numpy(), self.small_base, 21)
        filled, multiple = build_export_frames(source, inventory, result)
        for column, index, value in [(TARGET, 20, 4), ("is_imputed", 2*96, False), ("gap_id", 2*96, "G999")]:
            corrupted = filled.copy(deep=True)
            corrupted.loc[index, column] = value
            with self.assertRaises(AssertionError):
                audit_frames(source, corrupted, multiple, result)
        corrupted = multiple.copy(deep=True)
        corrupted.loc[20, "imputation_001"] = 5
        with self.assertRaises(AssertionError):
            audit_frames(source, filled, corrupted, result)

    def test_reject_edges_nonfinite_and_discontinuous_time(self):
        # 尚未验证的边缘外推、无穷大和删行拼接一律拒绝，不能静默换用其他算法。
        source, _ = self.example()
        times, values = pd.DatetimeIndex(source[TIME]), source[TARGET].to_numpy()
        for index, value in [(0, np.nan), (-1, np.nan), (10, np.inf)]:
            changed = values.copy()
            changed[index] = value
            with self.assertRaises(ValueError):
                check_real_series(times, changed)
        keep = np.arange(len(times)) != 40
        with self.assertRaises(ValueError):
            check_real_series(times[keep], values[keep])

    def test_real_protocol_keeps_old_validation_authorization_unchanged(self):
        # 新协议明确授权真实填补，旧验证协议依然禁止，避免更改历史实验规则。
        import json
        from src.paths import PROJECT_ROOT
        old = json.loads((PROJECT_ROOT/self.config["base_config"]).read_text(encoding="utf-8"))
        self.assertFalse(old["real_gap_filling_allowed"])
        self.assertTrue(self.config["real_gap_filling_allowed"])
        self.assertFalse(self.config["weather_allowed"])
        self.assertFalse(self.config["forecast_experiments_allowed"])


# 直接执行此文件只运行程序自检，不会触发正式真实缺口填补。
if __name__ == "__main__":
    unittest.main()
