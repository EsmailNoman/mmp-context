#!/usr/bin/env python3
"""
Script 12: Standalone statistical analysis.

Reads per-seed metric results and performs:
    - Paired Wilcoxon signed-rank tests (CDTEP vs every baseline)
    - Effect sizes (Cohen's d)
    - Bonferroni multiple-comparison correction
    - Summary of significant improvements by split type

This script is idempotent: can be re-run any time after scripts 05 and 07.

Usage:
    python scripts/12_statistical_analysis.py
    python scripts/12_statistical_analysis.py --metric test_rmse
    python scripts/12_statistical_analysis.py --alpha 0.01

Output:
    outputs/tables/statistical_results.csv
    outputs/tables/statistical_summary.csv
    outputs/reports/statistical_analysis.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from paper1.utils import TABLES_DIR, REPORTS_DIR, ensure_dirs, get_logger
from paper1.evaluation.statistical_tests import (
    paired_wilcoxon, pairwise_comparisons, summarise_statistical_tests,
)

logger = get_logger(__name__)

PROPOSED_MODEL = "CDTEP_FP"
BASELINE_MODELS = [
    "MMPLookup", "IndependentMPP_RF", "RF_mol_pair_diff",
    "DeltaLGBM", "RF_transform_only", "RF_context_only",
]
SPLIT_TYPES = ["random", "scaffold", "transformation"]


def load_all_results() -> pd.DataFrame:
    """Load and merge raw results from baselines and proposed model."""
    frames = []
    for fname in ["baselines_raw.csv", "proposed_raw.csv", "ddl_raw.csv"]:
        p = TABLES_DIR / fname
        if p.exists():
            df = pd.read_csv(p)
            if len(df) > 0:
                frames.append(df)

    if not frames:
        raise FileNotFoundError(
            "No results found. Run scripts 05 and 07 first."
        )
    return pd.concat(frames, ignore_index=True)


def run_comparisons(
    df: pd.DataFrame,
    metric: str = "test_rmse",
    alpha: float = 0.05,
) -> pd.DataFrame:
    """
    Run CDTEP vs all baselines for every dataset × split combination.

    Returns a flat DataFrame of comparison results.
    """
    ok = df[df["status"] == "OK"].copy()

    if metric not in ok.columns:
        raise ValueError(
            f"Metric '{metric}' not found in results. "
            f"Available: {[c for c in ok.columns if c.startswith('test_')]}"
        )

    rows = []

    for dataset in sorted(ok["dataset"].unique()):
        for split_type in SPLIT_TYPES:
            sub = ok[
                (ok["dataset"]    == dataset) &
                (ok["split_type"] == split_type)
            ]
            if len(sub) == 0:
                continue

            # Gather per-seed scores per model
            model_scores: dict = {}
            for model, grp in sub.groupby("model"):
                vals = grp[metric].dropna().tolist()
                if len(vals) >= 2:
                    model_scores[model] = vals

            if PROPOSED_MODEL not in model_scores:
                logger.debug(
                    f"  Skipping {dataset}/{split_type}: "
                    f"{PROPOSED_MODEL} not in results"
                )
                continue

            proposed_scores = model_scores[PROPOSED_MODEL]

            for baseline in BASELINE_MODELS:
                if baseline not in model_scores:
                    continue

                baseline_scores = model_scores[baseline]

                # Align seeds if different lengths
                n = min(len(baseline_scores), len(proposed_scores))
                if n < 2:
                    continue

                test = paired_wilcoxon(
                    baseline_scores[:n],
                    proposed_scores[:n],
                )

                rows.append({
                    "dataset":          dataset,
                    "split_type":       split_type,
                    "baseline":         baseline,
                    "proposed":         PROPOSED_MODEL,
                    "metric":           metric,
                    "n_seeds":          n,
                    "baseline_mean":    round(float(np.mean(baseline_scores[:n])), 4),
                    "baseline_std":     round(float(np.std(baseline_scores[:n])), 4),
                    "proposed_mean":    round(float(np.mean(proposed_scores[:n])), 4),
                    "proposed_std":     round(float(np.std(proposed_scores[:n])), 4),
                    "delta":            round(
                        float(np.mean(baseline_scores[:n])) -
                        float(np.mean(proposed_scores[:n])), 4
                    ),
                    "wilcoxon_stat":    test["statistic"],
                    "p_value":          test["p_value"],
                    "cohen_d":          test["cohen_d"],
                    "significant_005":  test["significant_005"],
                    "significant_001":  test["significant_001"],
                })

    if not rows:
        logger.warning("No comparisons could be computed.")
        return pd.DataFrame()

    result_df = pd.DataFrame(rows)

    # Apply Bonferroni correction per dataset × split
    n_baselines = len(BASELINE_MODELS)
    result_df["alpha_bonferroni"] = round(alpha / n_baselines, 8)
    result_df["significant_bonferroni"] = (
        result_df["p_value"] < result_df["alpha_bonferroni"]
    )

    # Proposed is "better" when metric is lower (RMSE/MAE) or higher (R²/r)
    lower_is_better = metric in ("test_rmse", "test_mae")
    if lower_is_better:
        result_df["proposed_better"] = result_df["proposed_mean"] < result_df["baseline_mean"]
    else:
        result_df["proposed_better"] = result_df["proposed_mean"] > result_df["baseline_mean"]

    return result_df


def build_summary(result_df: pd.DataFrame) -> pd.DataFrame:
    """
    Summarise results: for each baseline, how often does CDTEP win significantly?
    """
    if len(result_df) == 0:
        return pd.DataFrame()

    rows = []
    for baseline in result_df["baseline"].unique():
        for split_type in SPLIT_TYPES:
            sub = result_df[
                (result_df["baseline"]    == baseline) &
                (result_df["split_type"]  == split_type)
            ]
            if len(sub) == 0:
                continue

            n_total       = len(sub)
            n_better      = int(sub["proposed_better"].sum())
            n_sig         = int(sub["significant_005"].sum())
            n_sig_bonf    = int(sub["significant_bonferroni"].sum())
            mean_delta    = round(float(sub["delta"].mean()), 4)

            rows.append({
                "baseline":          baseline,
                "split_type":        split_type,
                "n_datasets":        n_total,
                "n_proposed_better": n_better,
                "frac_better":       round(n_better / n_total, 3),
                "n_significant_005": n_sig,
                "n_sig_bonferroni":  n_sig_bonf,
                "mean_delta_rmse":   mean_delta,
            })

    return pd.DataFrame(rows)


def print_summary(result_df: pd.DataFrame, summary_df: pd.DataFrame) -> None:
    """Print a human-readable summary to the console."""
    if len(result_df) == 0:
        logger.info("No comparisons to display.")
        return

    logger.info(f"\n{'='*70}")
    logger.info(f"  Statistical Analysis: {PROPOSED_MODEL} vs baselines")
    logger.info(f"  Metric: {result_df['metric'].iloc[0]}")
    logger.info(f"{'='*70}")

    for split_type in SPLIT_TYPES:
        sub = summary_df[summary_df["split_type"] == split_type]
        if len(sub) == 0:
            continue

        logger.info(f"\n  [{split_type.upper()} SPLIT]")
        logger.info(
            f"  {'Baseline':25s}  {'Better':>7}  {'p<0.05':>7}  "
            f"{'p<Bonf':>7}  {'ΔMean':>8}"
        )
        logger.info(f"  {'-'*55}")

        for _, row in sub.iterrows():
            logger.info(
                f"  {row['baseline'][:24]:25s}  "
                f"{row['n_proposed_better']:2d}/{row['n_datasets']:2d}   "
                f"{row['n_significant_005']:2d}/{row['n_datasets']:2d}   "
                f"{row['n_sig_bonferroni']:2d}/{row['n_datasets']:2d}   "
                f"{row['mean_delta_rmse']:+.4f}"
            )

    logger.info(
        "\n  Positive Δ = CDTEP has lower RMSE (better). "
        "Negative Δ = baseline is better."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Statistical analysis")
    parser.add_argument(
        "--metric", default="test_rmse",
        help="Metric to compare (default: test_rmse)"
    )
    parser.add_argument(
        "--alpha", type=float, default=0.05,
        help="Significance threshold before Bonferroni (default: 0.05)"
    )
    args = parser.parse_args()

    ensure_dirs()

    # Load results
    try:
        df = load_all_results()
    except FileNotFoundError as e:
        logger.error(str(e))
        sys.exit(1)

    logger.info(
        f"Loaded {len(df)} result rows, {df['model'].nunique()} models, "
        f"{df['dataset'].nunique()} datasets"
    )

    # Run comparisons
    result_df = run_comparisons(df, metric=args.metric, alpha=args.alpha)

    if len(result_df) == 0:
        logger.warning("No comparisons computed. Check that both B* and CDTEP_FP results exist.")
        sys.exit(0)

    # Summary
    summary_df = build_summary(result_df)

    # Print
    print_summary(result_df, summary_df)

    # Save
    stat_path = TABLES_DIR / "statistical_results.csv"
    result_df.to_csv(stat_path, index=False)
    logger.info(f"\nDetailed results → {stat_path}")

    summ_path = TABLES_DIR / "statistical_summary.csv"
    summary_df.to_csv(summ_path, index=False)
    logger.info(f"Summary → {summ_path}")

    report = {
        "metric":             args.metric,
        "alpha":              args.alpha,
        "proposed_model":     PROPOSED_MODEL,
        "baselines_tested":   BASELINE_MODELS,
        "n_comparisons":      len(result_df),
        "n_significant_005":  int(result_df["significant_005"].sum()),
        "n_significant_bonf": int(result_df["significant_bonferroni"].sum()),
        "n_proposed_better":  int(result_df["proposed_better"].sum()),
    }
    with open(REPORTS_DIR / "statistical_analysis.json", "w") as f:
        json.dump(report, f, indent=2, default=str)

    logger.info("Statistical analysis complete.")


if __name__ == "__main__":
    main()
