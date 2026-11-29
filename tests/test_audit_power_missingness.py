import unittest

import pandas as pd

from src.preprocess.audit_power_missingness import (
    build_daily_audit,
    build_gap_inventory,
    gap_class,
)


class MissingnessAuditTests(unittest.TestCase):
    def frame(self, statuses: list[str]) -> pd.DataFrame:
        target = [1.0 if status == "observed" else float("nan") for status in statuses]
        return pd.DataFrame(
            {
                "valid_time_local": pd.date_range("2026-01-01", periods=len(statuses), freq="15min"),
                "target_status": statuses,
                "target_renewable_power": target,
            }
        )

    def test_contiguous_missing_statuses_form_one_mixed_gap(self):
        calendar = self.frame(
            ["observed", "missing_row", "target_null", "observed", "target_null"]
        )
        gaps = build_gap_inventory(calendar)
        self.assertEqual(gaps["missing_slots_15min"].tolist(), [2, 1])
        self.assertEqual(gaps["source_pattern"].tolist(), ["mixed", "target_null"])
        self.assertEqual(gaps["gap_id"].tolist(), ["G001", "G002"])

    def test_gap_classes_preserve_long_gap_boundary(self):
        self.assertEqual(gap_class(1), "single_15min_point")
        self.assertEqual(gap_class(96), "up_to_1_day")
        self.assertEqual(gap_class(384), "2_to_4_days")
        self.assertEqual(gap_class(385), "longer_than_4_days")

    def test_complete_day_is_classified(self):
        daily = build_daily_audit(self.frame(["observed"] * 96))
        self.assertEqual(daily.loc[0, "day_status"], "complete")
        self.assertEqual(daily.loc[0, "observed_fraction"], 1.0)


if __name__ == "__main__":
    unittest.main()
