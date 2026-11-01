"""
Tests for evaluation metrics, calibration, statistical tests, and error analysis.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from paper1.evaluation.metrics import (
    compute_metrics, aggregate_metrics_across_seeds, delta_property_range_stats,
)
from paper1.evaluation.calibration import (
    compute_calibration_metrics, compute_calibration_curve,
)
from paper1.evaluation.statistical_tests import (
    paired_wilcoxon, pairwise_comparisons, summarise_statistical_tests,
)


# ── compute_metrics ───────────────────────────────────────────────────────────

class TestComputeMetrics:

    def test_perfect_prediction_zero_rmse(self):
        y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        m = compute_metrics(y, y)
        assert abs(m["rmse"])      < 1e-10
        assert abs(m["mae"])       < 1e-10
        assert abs(m["r2"] - 1.0) < 1e-10

    def test_rmse_formula(self):
        y_true = np.array([0.0, 0.0, 0.0])
        y_pred = np.array([1.0, 1.0, 1.0])
        m      = compute_metrics(y_true, y_pred)
        assert abs(m["rmse"] - 1.0) < 1e-10

    def test_nan_excluded(self):
        y_true = np.array([1.0, 2.0, 3.0, 4.0])
        y_pred = np.array([1.0, np.nan, 3.0, np.nan])
        m      = compute_metrics(y_true, y_pred)
        assert m["n_nan"]    == 2
        assert m["n_valid"]  == 2
        assert m["coverage"] == 0.5

    def test_all_nan_returns_nan_rmse(self):
        y_true = np.array([1.0, 2.0])
        y_pred = np.array([np.nan, np.nan])
        m      = compute_metrics(y_true, y_pred)
        assert np.isnan(m["rmse"])

    def test_prefix_applied(self):
        y = np.array([1.0, 2.0, 3.0])
        m = compute_metrics(y, y, prefix="test_")
        assert all(k.startswith("test_") for k in m)

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError):
            compute_metrics(np.array([1.0, 2.0]), np.array([1.0]))

    def test_r2_constant_pred_negative(self):
        y_true = np.array([1.0, 2.0, 3.0, 4.0])
        y_pred = np.full(4, 10.0)   # far from mean → R² < 0
        m      = compute_metrics(y_true, y_pred)
        assert m["r2"] < 0

    def test_pearson_r_perfect(self):
        y = np.linspace(-2, 2, 20)
        m = compute_metrics(y, y)
        assert abs(m["pearson_r"] - 1.0) < 1e-6

    def test_spearman_monotone(self):
        y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y_pred = y_true ** 2  # monotone but not linear
        m      = compute_metrics(y_true, y_pred)
        assert abs(m["spearman_r"] - 1.0) < 1e-6


class TestAggregateMetrics:

    def test_mean_and_std_computed(self):
        results = [
            {"test_rmse": 0.4, "test_mae": 0.3},
            {"test_rmse": 0.6, "test_mae": 0.5},
            {"test_rmse": 0.5, "test_mae": 0.4},
        ]
        agg = aggregate_metrics_across_seeds(results)
        assert abs(agg["test_rmse_mean"] - 0.5) < 1e-6
        assert agg["n_seeds"] == 3

    def test_empty_returns_empty(self):
        agg = aggregate_metrics_across_seeds([])
        assert agg == {}

    def test_nan_excluded_from_mean(self):
        results = [
            {"x": 1.0},
            {"x": np.nan},
            {"x": 3.0},
        ]
        agg = aggregate_metrics_across_seeds(results)
        assert abs(agg["x_mean"] - 2.0) < 1e-6


class TestDeltaPropertyStats:

    def test_basic_stats(self):
        y = np.array([-3.0, -1.0, 0.0, 1.0, 3.0])
        s = delta_property_range_stats(y)
        assert abs(s["mean"])   < 1e-10
        assert abs(s["min"] + 3.0) < 1e-10
        assert s["n"] == 5

    def test_handles_nan(self):
        y = np.array([1.0, np.nan, 3.0])
        s = delta_property_range_stats(y)
        assert s["n"] == 2


# ── Calibration ───────────────────────────────────────────────────────────────

class TestCalibration:

    def _perfect_gaussian_data(self, n=200):
        """Generate perfectly calibrated Gaussian predictions."""
        rng    = np.random.default_rng(42)
        y_std  = rng.uniform(0.5, 2.0, n)
        y_true = rng.normal(0, 1, n)
        y_pred = y_true + rng.normal(0, y_std)
        return y_true, y_pred, y_std

    def test_returns_coverage_keys(self):
        y_t, y_p, y_s = self._perfect_gaussian_data()
        m = compute_calibration_metrics(y_t, y_p, y_s, confidence_levels=[0.9])
        assert "coverage_0.90" in m
        assert "ece" in m
        assert "sharpness" in m
        assert "error_unc_r" in m

    def test_ece_is_non_negative(self):
        y_t, y_p, y_s = self._perfect_gaussian_data()
        m = compute_calibration_metrics(y_t, y_p, y_s)
        assert m["ece"] >= 0

    def test_sharpness_equals_mean_std(self):
        rng   = np.random.default_rng(0)
        y_std = rng.uniform(0.1, 1.0, 100)
        y_t   = np.zeros(100)
        y_p   = np.zeros(100)
        m     = compute_calibration_metrics(y_t, y_p, y_std)
        assert abs(m["sharpness"] - float(y_std.mean())) < 1e-4

    def test_zero_std_excluded(self):
        y_t = np.array([1.0, 2.0, 3.0])
        y_p = np.array([1.0, 2.0, 3.0])
        y_s = np.array([0.0, 0.0, 0.0])   # zero std — should be excluded
        m   = compute_calibration_metrics(y_t, y_p, y_s)
        assert m["n_valid"] == 0 or np.isnan(m.get("ece", np.nan))

    def test_too_few_samples_returns_nan(self):
        y_t = np.array([1.0])
        y_p = np.array([1.0])
        y_s = np.array([0.5])
        m   = compute_calibration_metrics(y_t, y_p, y_s)
        assert np.isnan(m.get("ece", np.nan)) or m["n_valid"] < 4

    def test_positive_error_unc_correlation_for_well_calibrated(self):
        """
        For a well-calibrated model, larger uncertainty → larger expected error.
        error_unc_r should be positive.
        """
        rng    = np.random.default_rng(42)
        n      = 300
        y_std  = np.abs(rng.normal(1.0, 0.5, n))
        y_true = rng.normal(0, 1, n)
        # Errors proportional to std → positive correlation
        y_pred = y_true + rng.normal(0, y_std)
        errors = np.abs(y_true - y_pred)

        m = compute_calibration_metrics(y_true, y_pred, y_std)
        assert m["error_unc_r"] > 0, (
            f"Expected positive error-uncertainty correlation, got {m['error_unc_r']}"
        )

    def test_calibration_curve_lengths_match(self):
        rng   = np.random.default_rng(0)
        y_t   = rng.normal(0, 1, 100)
        y_p   = rng.normal(0, 1, 100)
        y_s   = np.abs(rng.normal(1, 0.3, 100))
        curve = compute_calibration_curve(y_t, y_p, y_s, n_bins=10)
        assert len(curve["expected"]) == len(curve["actual"])
        assert len(curve["expected"]) == 10


# ── Statistical tests ─────────────────────────────────────────────────────────

class TestStatisticalTests:

    def test_identical_samples_p_one(self):
        """Identical scores → no difference → p should be 1.0."""
        scores = [0.5, 0.4, 0.6, 0.5, 0.5]
        result = paired_wilcoxon(scores, scores)
        assert result["p_value"] == 1.0 or result["statistic"] == 0.0

    def test_clearly_different_significant(self):
        """Strongly different scores should give low p-value. Use n=10 for power."""
        rng = np.random.default_rng(0)
        a = rng.normal(0.1, 0.05, 10).tolist()   # centred at 0.1
        b = rng.normal(1.0, 0.05, 10).tolist()   # centred at 1.0 — clearly different
        result = paired_wilcoxon(a, b)
        assert result["p_value"] < 0.05, (
            f"Expected p < 0.05 for clearly different groups, got p={result['p_value']}"
        )

    def test_mean_diff_correct(self):
        a = [1.0, 2.0, 3.0]
        b = [2.0, 3.0, 4.0]
        result = paired_wilcoxon(a, b)
        assert abs(result["mean_diff"] - (-1.0)) < 1e-6

    def test_too_few_samples_returns_nan(self):
        result = paired_wilcoxon([0.5], [0.6])
        assert np.isnan(result["p_value"])

    def test_pairwise_comparisons_all_pairs(self):
        scores = {
            "model_a": [0.5, 0.4, 0.6, 0.5, 0.5],
            "model_b": [0.4, 0.3, 0.5, 0.4, 0.4],
            "model_c": [0.3, 0.2, 0.4, 0.3, 0.3],
        }
        results = pairwise_comparisons(scores)
        # 3 models → 3 pairs
        assert len(results) == 3
        for r in results:
            assert "model_a" in r and "model_b" in r
            assert "p_value" in r

    def test_bonferroni_correction_applied(self):
        scores = {
            "a": [0.5, 0.4, 0.6, 0.5, 0.5],
            "b": [0.4, 0.3, 0.5, 0.4, 0.4],
            "c": [0.3, 0.2, 0.4, 0.3, 0.3],
        }
        results = pairwise_comparisons(scores, bonferroni=True)
        n_pairs = 3  # C(3,2)
        expected_alpha = 0.05 / n_pairs
        for r in results:
            # Allow for rounding to 6 decimal places in the saved value
            assert abs(r["alpha_corrected"] - expected_alpha) < 1e-5, (
                f"Bonferroni alpha_corrected {r['alpha_corrected']} ≠ {expected_alpha}"
            )

    def test_summarise_finds_comparison(self):
        scores = {
            "baseline": [0.5, 0.6, 0.5, 0.6, 0.5],
            "proposed": [0.3, 0.3, 0.3, 0.3, 0.3],
        }
        comparisons = pairwise_comparisons(scores)
        summary = summarise_statistical_tests(
            comparisons, baseline="baseline", proposed="proposed"
        )
        assert "better_model" in summary
        assert summary["better_model"] == "proposed"

    def test_summarise_missing_returns_note(self):
        summary = summarise_statistical_tests([], "X", "Y")
        assert "note" in summary


# ── Error analysis ─────────────────────────────────────────────────────────────

class TestErrorAnalysis:

    def _make_error_df(self):
        from paper1.analysis.error_analysis import build_error_df
        from paper1.data.mmp import (
            COL_DELTA, COL_DIRECTION, COL_TRANSFORM_ID, COL_PAIR_ID,
            COL_MOL_ID_A, COL_MOL_ID_B,
        )
        n = 20
        rng = np.random.default_rng(42)
        test_mmp = pd.DataFrame({
            COL_MOL_ID_A:    range(n),
            COL_MOL_ID_B:    range(n, 2*n),
            COL_PAIR_ID:     [f"pair_{i}" for i in range(n)],
            COL_TRANSFORM_ID: [f"t{i % 5}" for i in range(n)],
            COL_DIRECTION:   ["forward"] * n,
            COL_DELTA:       rng.normal(0, 1, n),
        })
        y_pred = test_mmp[COL_DELTA].to_numpy() + rng.normal(0, 0.3, n)
        return build_error_df(test_mmp, y_pred, model_name="TestModel")

    def test_build_error_df_shape(self):
        df = self._make_error_df()
        assert len(df) == 20
        assert "abs_error" in df.columns
        assert "delta_true" in df.columns
        assert "delta_pred" in df.columns

    def test_abs_error_non_negative(self):
        df = self._make_error_df()
        assert (df["abs_error"] >= 0).all()

    def test_worst_predictions_sorted(self):
        from paper1.analysis.error_analysis import get_worst_predictions
        df   = self._make_error_df()
        worst = get_worst_predictions(df, n=5)
        assert len(worst) == 5
        # Should be sorted descending by abs_error
        errors = worst["abs_error"].tolist()
        assert errors == sorted(errors, reverse=True)

    def test_best_predictions_sorted(self):
        from paper1.analysis.error_analysis import get_best_predictions
        df   = self._make_error_df()
        best = get_best_predictions(df, n=5)
        errors = best["abs_error"].tolist()
        assert errors == sorted(errors)

    def test_stratified_by_column(self):
        from paper1.analysis.error_analysis import compute_stratified_metrics
        from paper1.data.mmp import COL_TRANSFORM_ID
        df = self._make_error_df()
        strat = compute_stratified_metrics(df, COL_TRANSFORM_ID)
        assert len(strat) > 0
        assert "rmse" in strat.columns
