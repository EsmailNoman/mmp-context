#!/usr/bin/env python3
"""
Script 09: Unified evaluation — aggregates results and runs statistical tests.

Reads prediction CSVs saved by scripts 05 and 07.
Computes:
    - Aggregated metrics per model/dataset/split
    - Pairwise Wilcoxon tests (proposed vs each baseline)
    - Rare vs common transformation breakdown
    - Calibration metrics (for ensemble predictions)

Output:
    outputs/tables/main_results.csv         — Table 2 in paper
    outputs/tables/ood_results.csv          — Tables 3 & 4
    outputs/tables/statistical_results.csv  — Table 9
    outputs/reports/evaluation_summary.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from paper1.utils import (
    TABLES_DIR, REPORTS_DIR, PREDICTIONS_DIR,
    ensure_dirs, get_logger,
)
from paper1.evaluation import (
    compute_metrics, aggregate_metrics_across_seeds,
    pairwise_comparisons,
)

logger = get_logger(__name__)

MODEL_ORDER = [
    "MMPLookup", "IndependentMPP_RF", "RF_mol_pair_diff",
    "DeltaLGBM", "RF_transform_only", "RF_context_only", "CDTEP_FP",
]
SPLIT_ORDER = ["random", "scaffold", "transformation"]
METRIC_COLS = ["test_rmse", "test_mae", "test_r2", "test_pearson_r"]


def load_raw_results() -> pd.DataFrame:
    """Load all raw result CSVs produced by scripts 05 and 07."""
    frames = []
    for fname in ["baselines_raw.csv", "proposed_raw.csv"]:
        p = TABLES_DIR / fname
        if p.exists():
            frames.append(pd.read_csv(p))
        else:
            logger.warning(f"Not found: {p} — run scripts 05 and 07 first")
    if not frames:
        raise FileNotFoundError(
            "No result files found. Run scripts 05 and 07 first."
        )
    return pd.concat(frames, ignore_index=True)


def build_main_table(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build Table 2: mean ± std RMSE for each model × dataset × split.
    """
    ok = df[df["status"] == "OK"].copy()
    rows = []
    for (model, dataset, split_type), grp in ok.groupby(["model", "dataset", "split_type"]):
        rmse_vals   = grp["test_rmse"].dropna()
        mae_vals    = grp["test_mae"].dropna()
        r2_vals     = grp["test_r2"].dropna()
        pearson_vals = grp["test_pearson_r"].dropna() if "test_pearson_r" in grp else pd.Series()
        rows.append({
            "model":       model,
            "dataset":     dataset,
            "split_type":  split_type,
            "n_seeds":     len(grp),
            "rmse_mean":   round(float(rmse_vals.mean()), 4) if len(rmse_vals) else np.nan,
            "rmse_std":    round(float(rmse_vals.std()),  4) if len(rmse_vals) > 1 else 0.0,
            "mae_mean":    round(float(mae_vals.mean()),  4) if len(mae_vals)  else np.nan,
            "r2_mean":     round(float(r2_vals.mean()),   4) if len(r2_vals)   else np.nan,
            "pearson_r_mean": round(float(pearson_vals.mean()), 4) if len(pearson_vals) else np.nan,
        })
    return pd.DataFrame(rows)


def build_ood_table(df: pd.DataFrame, split_type: str) -> pd.DataFrame:
    """Build OOD comparison table for scaffold or transformation split."""
    return build_main_table(df[df["split_type"] == split_type])


def build_statistical_table(df: pd.DataFrame) -> pd.DataFrame:
    """Run pairwise Wilcoxon tests between CDTEP_FP and all baselines."""
    ok = df[df["status"] == "OK"]
    rows = []

    for dataset in ok["dataset"].unique():
        for split_type in SPLIT_ORDER:
            sub = ok[(ok["dataset"] == dataset) & (ok["split_type"] == split_type)]
            if len(sub) == 0:
                continue

            # Gather per-seed RMSE per model
            model_scores: dict = {}
            for model, grp in sub.groupby("model"):
                vals = grp["test_rmse"].dropna().tolist()
                if len(vals) > 0:
                    model_scores[model] = vals

            if "CDTEP_FP" not in model_scores or len(model_scores) < 2:
                continue

            baselines = [m for m in model_scores if m != "CDTEP_FP"]
            comparisons = pairwise_comparisons(
                {b: model_scores[b] for b in [*baselines, "CDTEP_FP"]
                 if b in model_scores},
                metric_name="rmse",
            )

            for cmp in comparisons:
                if "CDTEP_FP" not in (cmp["model_a"], cmp["model_b"]):
                    continue
                baseline = cmp["model_a"] if cmp["model_b"] == "CDTEP_FP" else cmp["model_b"]
                rows.append({
                    "dataset":     dataset,
                    "split_type":  split_type,
                    "baseline":    baseline,
                    "proposed":    "CDTEP_FP",
                    "rmse_baseline": cmp["mean_a"] if cmp["model_a"] == baseline else cmp["mean_b"],
                    "rmse_proposed": cmp["mean_b"] if cmp["model_a"] == baseline else cmp["mean_a"],
                    "mean_diff":   cmp["mean_diff"],
                    "p_value":     cmp["p_value"],
                    "cohen_d":     cmp["cohen_d"],
                    "sig_005":     cmp["significant_005"],
                    "n_pairs":     cmp["n_pairs"],
                })

    return pd.DataFrame(rows)


def print_summary_table(main_df: pd.DataFrame, split_type: str = "random") -> None:
    """Print a readable summary to the console."""
    sub = main_df[main_df["split_type"] == split_type]
    if len(sub) == 0:
        logger.info(f"No results for split_type={split_type}")
        return

    logger.info(f"\n{'='*65}")
    logger.info(f"Main Results ({split_type} split) — RMSE mean ± std")
    logger.info(f"{'='*65}")

    datasets = sorted(sub["dataset"].unique())
    models   = [m for m in MODEL_ORDER if m in sub["model"].unique()]
    models  += [m for m in sub["model"].unique() if m not in MODEL_ORDER]

    # Header
    hdr = f"{'Model':25s}" + "".join(f"{d[:8]:>12s}" for d in datasets)
    logger.info(hdr)
    logger.info("-" * len(hdr))

    for model in models:
        row_str = f"{model[:24]:25s}"
        for dataset in datasets:
            cell = sub[(sub["model"] == model) & (sub["dataset"] == dataset)]
            if len(cell) == 0:
                row_str += f"{'—':>12s}"
            else:
                mu  = cell["rmse_mean"].iloc[0]
                std = cell["rmse_std"].iloc[0]
                row_str += f"{mu:.3f}±{std:.3f}".rjust(12)
        logger.info(row_str)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate all models")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    ensure_dirs()

    try:
        df = load_raw_results()
    except FileNotFoundError as e:
        logger.error(str(e))
        sys.exit(1)

    logger.info(f"Loaded {len(df)} result rows from {df['model'].nunique()} models")

    # ── Main table ────────────────────────────────────────────────────────────
    main_df = build_main_table(df)
    main_df.to_csv(TABLES_DIR / "main_results.csv", index=False)
    logger.info(f"Main results → {TABLES_DIR / 'main_results.csv'}")

    # ── OOD tables ─────────────────────────────────────────────────────────────
    for split_type in ["scaffold", "transformation"]:
        ood_df = build_ood_table(df, split_type)
        out_path = TABLES_DIR / f"ood_{split_type}_results.csv"
        if len(ood_df) > 0:
            ood_df.to_csv(out_path, index=False)
            logger.info(f"OOD {split_type} → {out_path}")
        else:
            logger.warning(
                f"No {split_type} split results yet — "
                f"run scripts 04+05 with --splits {split_type}"
            )
            # Write empty file with correct headers so later scripts don't crash
            pd.DataFrame(columns=[
                "model", "dataset", "split_type", "n_seeds",
                "rmse_mean", "rmse_std", "mae_mean", "r2_mean", "pearson_r_mean"
            ]).to_csv(out_path, index=False)

    # ── Statistical tests ──────────────────────────────────────────────────────
    stat_df = build_statistical_table(df)
    if len(stat_df) > 0:
        stat_df.to_csv(TABLES_DIR / "statistical_results.csv", index=False)
        logger.info(f"Statistical tests → {TABLES_DIR / 'statistical_results.csv'}")
    else:
        logger.warning("No statistical comparisons computed (need CDTEP_FP results)")

    # ── Console summary ───────────────────────────────────────────────────────
    print_summary_table(main_df, split_type="random")

    # ── Save full report ───────────────────────────────────────────────────────
    report = {
        "n_results": len(df),
        "models":    sorted(df["model"].unique().tolist()),
        "datasets":  sorted(df["dataset"].unique().tolist()),
        "splits":    sorted(df["split_type"].unique().tolist()),
        "n_statistical_comparisons": len(stat_df),
    }
    with open(REPORTS_DIR / "evaluation_summary.json", "w") as f:
        json.dump(report, f, indent=2, default=str)

    logger.info("\nEvaluation complete.")
    logger.info("Next: python scripts/13_generate_tables.py")
    logger.info("      python scripts/14_generate_figures.py")


if __name__ == "__main__":
    main()
