"""
Uncertainty calibration evaluation.

Calibration asks: when the model says it is 90% confident,
is it correct 90% of the time?

For regression with Gaussian uncertainty:
    - Prediction interval coverage: what fraction of true values
      fall within the [μ ± z*σ] interval?
    - Expected Calibration Error (ECE): mean deviation between
      expected and actual coverage across confidence levels.
    - Sharpness: mean uncertainty magnitude (lower = more decisive).
    - Error-uncertainty correlation: Spearman r between |error| and σ.
      Positive correlation = model knows when it is uncertain.

Reference:
    Scalia et al. (2020) Evaluating Scalable Uncertainty Estimation Methods
    for Deep Learning-Based Molecular Property Prediction.
    J. Chem. Inf. Model. 60(6):2697–2717.
"""

from __future__ import annotations

import logging
from typing import Dict, List

import numpy as np
from scipy import stats

logger = logging.getLogger(__name__)

# Standard normal z-scores for confidence levels
_Z_SCORES = {
    0.50: 0.6745,
    0.68: 1.0000,
    0.80: 1.2816,
    0.90: 1.6449,
    0.95: 1.9600,
    0.99: 2.5758,
}


def compute_calibration_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_std:  np.ndarray,
    confidence_levels: List[float] = None,
) -> Dict[str, float]:
    """
    Compute uncertainty calibration metrics.

    Parameters
    ----------
    y_true:
        Ground-truth values, shape (n,).
    y_pred:
        Predicted mean values, shape (n,).
    y_std:
        Predicted standard deviations (uncertainty), shape (n,).
    confidence_levels:
        List of confidence levels to evaluate coverage at.
        Default: [0.50, 0.80, 0.90, 0.95].

    Returns
    -------
    Dict with keys:
        coverage_{cl}:  actual coverage at confidence level cl
        ece:            expected calibration error (mean |coverage - cl|)
        sharpness:      mean std (lower = sharper/more decisive)
        error_unc_r:    Spearman r between |error| and std
        error_unc_p:    p-value of the Spearman correlation
        n_valid:        number of valid (non-NaN) samples
    """
    if confidence_levels is None:
        confidence_levels = [0.50, 0.80, 0.90, 0.95]

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    y_std  = np.asarray(y_std,  dtype=float)

    # Remove NaN entries
    valid = ~(np.isnan(y_true) | np.isnan(y_pred) | np.isnan(y_std) | (y_std <= 0))
    n_valid = int(valid.sum())

    if n_valid < 4:
        logger.warning(f"Too few valid samples ({n_valid}) for calibration metrics")
        return {"n_valid": n_valid, "ece": np.nan}

    yt = y_true[valid]
    yp = y_pred[valid]
    ys = y_std[valid]

    errors = np.abs(yt - yp)
    result = {"n_valid": n_valid}

    # ── Coverage at each confidence level ────────────────────────────────────
    coverages = []
    for cl in confidence_levels:
        z = _Z_SCORES.get(cl)
        if z is None:
            # Interpolate from normal distribution
            from scipy.stats import norm
            z = norm.ppf((1 + cl) / 2)

        in_interval = (yt >= yp - z * ys) & (yt <= yp + z * ys)
        actual_coverage = float(in_interval.mean())
        result[f"coverage_{cl:.2f}"] = round(actual_coverage, 4)
        coverages.append(abs(actual_coverage - cl))

    # ── Expected Calibration Error (ECE) ─────────────────────────────────────
    result["ece"] = round(float(np.mean(coverages)), 4)

    # ── Sharpness: mean std ───────────────────────────────────────────────────
    result["sharpness"] = round(float(np.mean(ys)), 4)

    # ── Error-uncertainty correlation ─────────────────────────────────────────
    if len(errors) >= 4:
        spearman_r, spearman_p = stats.spearmanr(errors, ys)
        result["error_unc_r"] = round(float(spearman_r), 4)
        result["error_unc_p"] = round(float(spearman_p), 4)
    else:
        result["error_unc_r"] = np.nan
        result["error_unc_p"] = np.nan

    # ── Mean Absolute Calibration Error (MACE) ────────────────────────────────
    # Fraction of samples whose normalized error < expected quantile
    norm_errors = errors / ys
    mace_components = []
    for cl in confidence_levels:
        z = _Z_SCORES.get(cl, stats.norm.ppf((1 + cl) / 2))
        expected_frac = cl
        actual_frac   = float((norm_errors <= z).mean())
        mace_components.append(abs(actual_frac - expected_frac))
    result["mace"] = round(float(np.mean(mace_components)), 4)

    return result


def compute_calibration_curve(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_std:  np.ndarray,
    n_bins: int = 20,
) -> Dict[str, List[float]]:
    """
    Compute data for a calibration reliability diagram.

    Returns:
        expected:  list of expected coverage values (x-axis)
        actual:    list of actual coverage values   (y-axis)
    """
    confidence_levels = np.linspace(0.05, 0.95, n_bins).tolist()
    expected, actual = [], []

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    y_std  = np.asarray(y_std,  dtype=float)
    valid  = ~(np.isnan(y_true) | np.isnan(y_pred) | np.isnan(y_std) | (y_std <= 0))

    if valid.sum() < 4:
        return {"expected": [], "actual": []}

    yt, yp, ys = y_true[valid], y_pred[valid], y_std[valid]

    for cl in confidence_levels:
        z = stats.norm.ppf((1 + cl) / 2)
        in_interval = (yt >= yp - z * ys) & (yt <= yp + z * ys)
        expected.append(round(cl, 4))
        actual.append(round(float(in_interval.mean()), 4))

    return {"expected": expected, "actual": actual}
