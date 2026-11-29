import unittest

import numpy as np

from src.site_selection.baselines import random_sites, top_k, uniform_farthest_order


class SiteSelectionBaselineTests(unittest.TestCase):
    def test_uniform_order_contains_every_site_once(self):
        latitude = np.array([0.0, 0.0, 1.0, 1.0])
        longitude = np.array([0.0, 1.0, 0.0, 1.0])
        order = uniform_farthest_order(latitude, longitude)
        self.assertEqual(sorted(order.tolist()), [0, 1, 2, 3])
        self.assertEqual(order[0], 0)

    def test_random_sites_are_reproducible_and_unique(self):
        first = random_sites(20, 5, 7)
        second = random_sites(20, 5, 7)
        np.testing.assert_array_equal(first, second)
        self.assertEqual(len(np.unique(first)), 5)

    def test_top_k_orders_largest_scores_first(self):
        selected = top_k(np.array([0.1, 0.8, 0.3, 0.7]), 2)
        np.testing.assert_array_equal(selected, np.array([1, 3]))


if __name__ == "__main__":
    unittest.main()
