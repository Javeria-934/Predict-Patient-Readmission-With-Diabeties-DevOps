"""Run: python -m unittest discover tests"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parent.parent))
from src.conformal import conformal_quantile, fit_cutoffs, fit_group_cutoffs, keep_answers, triage


class ConformalTest(unittest.TestCase):
    def test_quantile_rank(self):
        # n = 9, alpha = 0.1 -> rank ceil(10 * 0.9) = 9, the largest score
        self.assertEqual(conformal_quantile(range(1, 10), 0.1), 9)
        # n = 19 -> rank 18
        self.assertEqual(conformal_quantile(range(1, 20), 0.1), 18)

    def test_too_few_scores_rules_nothing_out(self):
        self.assertEqual(conformal_quantile([0.2, 0.4], 0.1), np.inf)
        lower, upper = fit_cutoffs(np.array([0.2, 0.4]), np.array([1, 0]), 0.1)
        self.assertEqual(triage(np.array([0.0, 1.0]), lower, upper).tolist(), ["uncertain"] * 2)

    def test_triage_groups(self):
        p = np.array([0.05, 0.06, 0.10, 0.18, 0.19])
        self.assertEqual(triage(p, 0.06, 0.18).tolist(), ["low", "uncertain", "uncertain", "uncertain", "high"])
        # crossed cutoffs: neither answer fits, so a clinician decides
        self.assertEqual(triage(np.array([0.15]), 0.2, 0.1).tolist(), ["uncertain"])

    def test_coverage_on_new_data(self):
        rng = np.random.default_rng(0)
        by_class, marginal = [], []
        for _ in range(200):
            y = rng.random(4000) < 0.11
            p = np.clip(rng.normal(0.10 + 0.04 * y, 0.05), 0, 1)
            for cc, out in ((True, by_class), (False, marginal)):
                yes, no = keep_answers(p[2000:], *fit_cutoffs(p[:2000], y[:2000], 0.1, cc))
                t = y[2000:]
                out.append((yes[t].mean(), no[~t].mean(), np.where(t, yes, no).mean()))
        by_class, marginal = np.mean(by_class, 0), np.mean(marginal, 0)
        self.assertAlmostEqual(by_class[0], 0.90, delta=0.01)
        self.assertAlmostEqual(by_class[1], 0.90, delta=0.01)
        self.assertAlmostEqual(marginal[2], 0.90, delta=0.01)
        self.assertLess(marginal[0], 0.5)

    def test_group_cutoffs_fix_group_differences(self):
        rng = np.random.default_rng(1)
        n = 40000
        g = np.where(rng.random(n) < 0.5, "a", "b")
        y = rng.random(n) < 0.2
        p = np.clip(rng.normal(0.10 + 0.05 * y + 0.05 * (g == "b"), 0.05), 0, 1)
        half = n // 2
        shared = fit_cutoffs(p[:half], y[:half], 0.1)
        own = fit_group_cutoffs(p[:half], y[:half], g[:half], 0.1)
        for name in "ab":
            m = (g[half:] == name) & y[half:]
            self.assertAlmostEqual(keep_answers(p[half:][m], *own[name])[0].mean(), 0.9, delta=0.02)
            self.assertGreater(abs(keep_answers(p[half:][m], *shared)[0].mean() - 0.9), 0.03)


if __name__ == "__main__":
    unittest.main()
