"""Tests for sensitivity metrics and uncertainty calculations."""

import math
import unittest

from analysis.studies.sensitivity_study import _aggregate_results, _snr_from_two_lists


class TestSensitivityMetrics(unittest.TestCase):
    def test_snr_from_two_lists_distinct(self) -> None:
        stats = _snr_from_two_lists([1.0, 2.0, 3.0], [0.0, 0.0, 0.0])
        self.assertTrue(math.isfinite(stats["snr_db"]))
        self.assertTrue(math.isfinite(stats["dprime"]))

    def test_snr_from_two_lists_identical(self) -> None:
        stats = _snr_from_two_lists([1.0, 1.0, 1.0], [1.0, 1.0, 1.0])
        self.assertTrue(math.isfinite(stats["snr_db"]))
        self.assertTrue(math.isfinite(stats["dprime"]))
        self.assertLessEqual(stats["snr_lin"], 1e-12)

    def test_aggregate_results_mosk_snr(self) -> None:
        cfg = {"pipeline": {"sequence_length": 5}, "detection": {"decision_window_s": 1.0}}
        results = [
            {
                "sequence_length": 5,
                "errors": 0,
                "stats_da": [1.0, 2.0, 3.0],
                "stats_sero": [0.0, 0.0, 0.0],
                "noise_sigma_I_diff": 1.0,
                "decision_window_s": 1.0,
            },
            {
                "sequence_length": 5,
                "errors": 1,
                "stats_da": [2.0, 2.0],
                "stats_sero": [1.0, 1.0],
                "noise_sigma_I_diff": 1.0,
                "decision_window_s": 1.0,
            },
        ]
        metrics = _aggregate_results(cfg, results)
        self.assertTrue(math.isfinite(metrics["snr_mosk_db_actual"]))
        self.assertAlmostEqual(metrics["snr_db"], metrics["snr_mosk_db_actual"], places=9)


if __name__ == "__main__":
    unittest.main()

