import unittest

import pandas as pd

from src.preprocess.build_power_model_window import daily_quality, select_window


class PowerModelWindowTests(unittest.TestCase):
    def setUp(self):
        times = pd.date_range("2025-05-27", "2025-05-29 23:45", freq="15min")
        self.calendar = pd.DataFrame(
            {
                "valid_time_local": times,
                "target_status": "observed",
                "target_renewable_power": 1.0,
            }
        )

    def test_window_is_inclusive_and_keeps_full_days(self):
        selected = select_window(self.calendar, "2025-05-28", "2025-05-29")
        self.assertEqual(len(selected), 192)
        self.assertEqual(selected["valid_time_local"].iloc[0], pd.Timestamp("2025-05-28"))
        self.assertEqual(
            selected["valid_time_local"].iloc[-1], pd.Timestamp("2025-05-29 23:45")
        )

    def test_daily_quality_marks_complete_day(self):
        selected = select_window(self.calendar, "2025-05-28", "2025-05-29")
        daily = daily_quality(selected)
        self.assertEqual(daily["complete_for_training"].tolist(), [True, True])


if __name__ == "__main__":
    unittest.main()
