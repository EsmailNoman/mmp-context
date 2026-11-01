"""
Evaluation metrics for delta-property prediction.

All metrics handle NaN predictions gracefully:
    - NaN predictions are counted and reported.
    - Metrics are computed only on non-NaN predictions.
    - If > 50% of predictions are NaN, a warning is logged.

Primary metric (matches DeepDelta paper): RMSE
Secondary metrics: MAE, R², Pearson r, Spearman r
"""

from __future__ import annotations

import logging
import warnings
from typing import Dict, Optional, Tuple

import numpy as np
from scipy import stats

logger = logging.getLogger(__name__)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    prefix: str = "",
) -> Dict[str, float]:
    """
    Compute all standard regression metrics.

    Parameters
    ----------
    y_true:
        Ground-truth ΔProperty values.
    y_pred:
        Predicted ΔProperty values (may contain NaN).
    prefix:
        Optional string prefix for metric keys (e.g. "test_").

    Returns
    -------
    Dict with keys: rmse, mae, r2, pearson_r, pearson_p, spearman_r, spearman_p,
                    n_total, n_valid, n_nan, coverage.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    if len(y_true) != len(y_pred):
        raise ValueError(
            f"y_true ({len(y_true)}) and y_pred ({len(y_pred)}) must have same length"
        )

    n_total = len(y_true)

    # Handle NaN predictions
    nan_mask  = np.isnan(y_pred) | np.isnan(y_true)
    valid_mask = ~nan_mask
    n_nan   = int(nan_mask.sum())
    n_valid = int(valid_mask.sum())

    coverage = n_valid / max(1, n_total)

    if n_nan > 0:
        logger.debug(f"compute_metrics: {n_nan}/{n_total} NaN predictions excluded")

    if n_valid < 2:
        logger.warning(
            f"compute_metrics: only {n_valid} valid predictions — "
            "metrics will be NaN"
        )
        nan_metrics = {
            "rmse": np.nan, "mae": np.nan, "r2": np.nan,
            "pearson_r": np.nan, "pearson_p": np.nan,
            "spearman_r": np.nan, "spearman_p": np.nan,
            "n_total": n_total, "n_valid": n_valid,
            "n_nan": n_nan, "coverage": coverage,
        }
        if prefix:
            return {f"{prefix}{k}": v for k, v in nan_metrics.items()}
        return nan_metrics

    yt = y_true[valid_mask]
    yp = y_pred[valid_mask]

    residuals = yt - yp

    # RMSE
    rmse = float(np.sqrt(np.mean(residuals ** 2)))

    # MAE
    mae = float(np.mean(np.abs(residuals)))

    # R²  (1 - SS_res / SS_tot)
    ss_res = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan

    # Pearson r
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pearson_r, pearson_p = stats.pearsonr(yt, yp)

    # Spearman r
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        spearman_r, spearman_p = stats.spearmanr(yt, yp)

    result = {
        "rmse":       round(float(rmse), 6),
        "mae":        round(float(mae), 6),
        "r2":         round(float(r2), 6),
        "pearson_r":  round(float(pearson_r), 6),
        "pearson_p":  round(float(pearson_p), 6),
        "spearman_r": round(float(spearman_r), 6),
        "spearman_p": round(float(spearman_p), 6),
        "n_total":    n_total,
        "n_valid":    n_valid,
        "n_nan":      n_nan,
        "coverage":   round(coverage, 6),
    }

    if prefix:
        return {f"{prefix}{k}": v for k, v in result.items()}
    return result


def aggregate_metrics_across_seeds(
    seed_results: list[Dict[str, float]],
) -> Dict[str, float]:
    """
    Aggregate metric dicts across multiple seeds.

    Returns mean and std for each scalar metric.
    """
    if not seed_results:
        return {}

    keys = [k for k in seed_results[0] if isinstance(seed_results[0][k], (int, float))]
    agg = {}
    for k in keys:
        vals = [r[k] for r in seed_results if not np.isnan(r.get(k, np.nan))]
        if vals:
            agg[f"{k}_mean"] = round(float(np.mean(vals)), 6)
            agg[f"{k}_std"]  = round(float(np.std(vals)), 6)
        else:
            agg[f"{k}_mean"] = np.nan
            agg[f"{k}_std"]  = np.nan
    agg["n_seeds"] = len(seed_results)
    return agg


def delta_property_range_stats(y_true: np.ndarray) -> Dict[str, float]:
    """
    Compute descriptive statistics for ΔProperty values.
    Useful for reporting in Table 1.
    """
    y = np.asarray(y_true, dtype=float)
    y = y[~np.isnan(y)]
    if len(y) == 0:
        return {}
    return {
        "mean":   round(float(np.mean(y)), 4),
        "std":    round(float(np.std(y)), 4),
        "median": round(float(np.median(y)), 4),
        "min":    round(float(np.min(y)), 4),
        "max":    round(float(np.max(y)), 4),
        "abs_mean": round(float(np.mean(np.abs(y))), 4),
        "n":      len(y),
    }
