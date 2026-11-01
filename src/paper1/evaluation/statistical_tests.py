"""
Statistical tests for model comparison.

Uses paired Wilcoxon signed-rank test because:
    - Non-parametric (no normality assumption)
    - Paired: same 5 seeds used for all models
    - Standard in ML benchmarking (Demšar 2006, J. Mach. Learn. Res.)

Multiple comparison correction: Bonferroni (conservative but simple).

Reference:
    Demšar, J. (2006). Statistical Comparisons of Classifiers over
    Multiple Data Sets. Journal of Machine Learning Research, 7, 1-30.
"""

from __future__ import annotations

import logging
from itertools import combinations
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import stats

logger = logging.getLogger(__name__)


def paired_wilcoxon(
    scores_a: List[float],
    scores_b: List[float],
    alternative: str = "two-sided",
) -> Dict[str, float]:
    """
    Paired Wilcoxon signed-rank test between two sets of scores.

    Parameters
    ----------
    scores_a, scores_b:
        Per-seed metric values (e.g. RMSE from 5 seeds).
        Must have the same length.
    alternative:
        "two-sided", "less" (a < b), or "greater" (a > b).

    Returns
    -------
    Dict with: statistic, p_value, n_pairs, mean_diff, std_diff,
               cohen_d, significant_005, significant_001.
    """
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)

    valid = ~(np.isnan(a) | np.isnan(b))
    a, b  = a[valid], b[valid]
    n     = len(a)

    if n < 2:
        return {
            "statistic": np.nan, "p_value": np.nan,
            "n_pairs": n, "mean_diff": np.nan, "cohen_d": np.nan,
            "significant_005": False, "significant_001": False,
        }

    diff = a - b

    try:
        stat, p = stats.wilcoxon(a, b, alternative=alternative)
    except ValueError:
        # All differences are zero
        stat, p = 0.0, 1.0

    mean_diff = float(np.mean(diff))
    std_diff  = float(np.std(diff, ddof=1)) if n > 1 else 0.0
    cohen_d   = mean_diff / std_diff if std_diff > 0 else 0.0

    return {
        "statistic":       round(float(stat), 4),
        "p_value":         round(float(p), 6),
        "n_pairs":         n,
        "mean_diff":       round(mean_diff, 6),
        "std_diff":        round(std_diff, 6),
        "cohen_d":         round(cohen_d, 4),
        "significant_005": bool(p < 0.05),
        "significant_001": bool(p < 0.01),
    }


def pairwise_comparisons(
    model_scores: Dict[str, List[float]],
    metric_name: str = "rmse",
    alpha: float = 0.05,
    bonferroni: bool = True,
) -> List[Dict]:
    """
    All pairwise Wilcoxon tests between models.

    Parameters
    ----------
    model_scores:
        Dict mapping model_name → list of per-seed metric values.
    metric_name:
        Name of the metric being compared (for reporting).
    alpha:
        Significance threshold.
    bonferroni:
        If True, apply Bonferroni correction for multiple comparisons.

    Returns
    -------
    List of comparison dicts, one per model pair.
    """
    results = []
    model_names = list(model_scores.keys())
    n_comparisons = len(list(combinations(model_names, 2)))

    alpha_corrected = alpha / n_comparisons if bonferroni else alpha

    for model_a, model_b in combinations(model_names, 2):
        test = paired_wilcoxon(
            model_scores[model_a],
            model_scores[model_b],
        )
        test.update({
            "model_a":         model_a,
            "model_b":         model_b,
            "metric":          metric_name,
            "alpha":           alpha,
            "alpha_corrected": round(alpha_corrected, 6),
            "n_comparisons":   n_comparisons,
            "bonferroni":      bonferroni,
            "significant_corrected": bool(test["p_value"] < alpha_corrected),
            "mean_a": round(float(np.nanmean(model_scores[model_a])), 4),
            "mean_b": round(float(np.nanmean(model_scores[model_b])), 4),
        })
        results.append(test)

    return results


def summarise_statistical_tests(
    comparisons: List[Dict],
    baseline: str,
    proposed: str,
) -> Dict:
    """
    Extract the key comparison between baseline and proposed model.

    Returns a summary dict suitable for the paper's statistical table.
    """
    for cmp in comparisons:
        if (cmp["model_a"] == baseline and cmp["model_b"] == proposed) or \
           (cmp["model_a"] == proposed  and cmp["model_b"] == baseline):

            direction = "lower" if cmp["mean_a"] < cmp["mean_b"] else "higher"
            better_model = cmp["model_a"] if direction == "lower" else cmp["model_b"]
            delta = abs(cmp["mean_a"] - cmp["mean_b"])

            return {
                "baseline":           baseline,
                "proposed":           proposed,
                "better_model":       better_model,
                "delta":              round(delta, 4),
                "p_value":            cmp["p_value"],
                "cohen_d":            cmp["cohen_d"],
                "significant_005":    cmp["significant_005"],
                "significant_corrected": cmp.get("significant_corrected", False),
            }

    return {"baseline": baseline, "proposed": proposed, "note": "comparison not found"}
