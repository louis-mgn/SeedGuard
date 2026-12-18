import unittest

from src.stats.stability import summarize


class StabilityTests(unittest.TestCase):
    def test_identical_values_have_no_variation(self):
        # Same score every run: std and spread are 0, so it must be stable
        summary = summarize([0.5, 0.5, 0.5])
        self.assertEqual(summary["mean"], 0.5)
        self.assertEqual(summary["spread"], 0.0)
        self.assertEqual(summary["std"], 0.0)
        self.assertTrue(summary["stable"])

    def test_known_values(self):
        # [0.1, 0.2, 0.3] worked out by hand: mean 0.2, std 0.1, spread 0.2, relative std 50% -> not stable
        summary = summarize([0.1, 0.2, 0.3])
        self.assertAlmostEqual(summary["mean"], 0.2)
        self.assertAlmostEqual(summary["std"], 0.1)
        self.assertAlmostEqual(summary["spread"], 0.2)
        self.assertAlmostEqual(summary["relative_std"], 0.5)
        self.assertFalse(summary["stable"])

    def test_custom_threshold(self):
        # Relative std 0.5 with threshold 0.5 is exactly on the limit, so it counts as stable
        self.assertTrue(summarize([0.1, 0.2, 0.3], threshold=0.5)["stable"])

    def test_none_values_are_skipped(self):
        # None means "not measured" and must not change the result
        self.assertEqual(summarize([0.1, None, 0.2, 0.3]), summarize([0.1, 0.2, 0.3]))

    def test_needs_at_least_two_values(self):
        # Fewer than 2 real values (after removing None) cannot show variation, so it must raise an error
        with self.assertRaises(ValueError):
            _ = summarize([0.5])
        with self.assertRaises(ValueError):
            _ = summarize([0.5, None])

    def test_all_zero_scores_are_stable(self):
        # Every seed scores 0 (e.g. recall 0): no variation, so it should be stable
        self.assertTrue(summarize([0, 0, 0])["stable"])


class MarginOfErrorTests(unittest.TestCase):
    def test_margin_of_error_uses_the_t_distribution(self):
        from src.stats.stability import margin_of_error

        # n=3, std=0.1: t(2)=4.303 -> 4.303 * 0.1 / sqrt(3)
        self.assertAlmostEqual(margin_of_error([0.1, 0.2, 0.3]), 4.303 * 0.1 / 3**0.5)

    def test_margin_of_error_needs_two_values(self):
        from src.stats.stability import margin_of_error

        self.assertIsNone(margin_of_error([0.5]))
        self.assertIsNone(margin_of_error([0.5, None]))

    def test_margin_of_error_past_30_degrees_of_freedom_keeps_a_t_like_multiplier(self):
        from statistics import stdev

        from src.stats.stability import margin_of_error

        def multiplier(n):
            values = [i / n for i in range(n)]
            return margin_of_error(values) * n**0.5 / stdev(values)

        self.assertAlmostEqual(multiplier(31), 2.042)  # last tabulated value
        self.assertAlmostEqual(multiplier(32), 2.0)  # no jump down to 1.96
        self.assertAlmostEqual(multiplier(62), 1.96)


if __name__ == "__main__":
    _ = unittest.main()
