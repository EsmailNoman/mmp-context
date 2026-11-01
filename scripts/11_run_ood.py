#!/usr/bin/env python3
"""
Script 11: Run OOD evaluation on saved model predictions.

Loads prediction CSVs from scripts 05/07 and computes metrics
specifically for:
    - Scaffold-OOD test sets
    - Transformation-OOD test sets
    - Rare transformation subsets
    - Low-data learning curves

Unlike script 09 which aggregates at the split level, this script
provides fine-grained analysis within each OOD partition.

Usage:
    python scripts/11_run_ood.py
    python scripts/11_run_ood.py --datasets FreeSolv Sol
    python scripts/11_run_ood.py --smoke-test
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
    TABLES_DIR, REPORTS_DIR, INTERIM_DIR, SPLITS_DIR, PREDICTIONS_DIR,
    ensure_dirs, get_logger,
)
from paper1.data.mmp import COL_DIRECTION, COL_DELTA, COL_TRANSFORM_ID
from paper1.splits import SplitResult, derive_pairs_for_partition, TRAIN, TEST
from paper1.splits.rare_split import split_rare_transformations
from paper1.evaluation import compute_metrics

logger = get_logger(__name__)

ALL_DATASETS = [
    "FUBrain", "RenClear", "FreeSolv", "MicroClear",
    "HemoTox", "HepClear", "Caco2", "Sol", "VDss", "HalfLife",
]
ALL_MODELS = [
    "MMPLookup", "IndependentMPP_RF", "RF_mol_pair_diff",
    "DeltaLGBM", "RF_transform_only", "RF_context_only", "CDTEP_FP",
]
SEEDS = [42, 43, 44, 45, 46]


def load_pred_csv(model: str, dataset: str, split_type: str, seed: int) -> pd.DataFrame:
    """Load a predictions CSV. Returns empty DataFrame if not found."""
    p = PREDICTIONS_DIR / model / dataset / split_type / f"seed_{seed}.csv"
    if not p.exists():
        return pd.DataFrame()
    return pd.read_csv(p)


def compute_ood_metrics_from_preds(
    pred_df: pd.DataFrame,
    rare_transform_ids: set,
) -> dict:
    """
    Given a prediction CSV (delta_true, delta_pred columns),
    compute metrics split by rare vs common transformations.
    """
    if len(pred_df) == 0:
        return {}

    # Rename columns if needed
    if "delta" in pred_df.columns and "delta_true" not in pred_df.columns:
        pred_df = pred_df.rename(columns={"delta": "delta_true"})

    if "delta_true" not in pred_df.columns or "delta_pred" not in pred_df.columns:
        return {}

    y_true = pred_df["delta_true"].to_numpy()
    y_pred = pred_df["delta_pred"].to_numpy()

    all_metrics = compute_metrics(y_true, y_pred, prefix="all_")

    # Split by rarity
    if "transform_id" in pred_df.columns:
        rare_mask   = pred_df["transform_id"].isin(rare_transform_ids)
        common_mask = ~rare_mask

        if rare_mask.sum() >= 2:
            rare_m = compute_metrics(y_true[rare_mask], y_pred[rare_mask], prefix="rare_")
            all_metrics.update(rare_m)

        if common_mask.sum() >= 2:
            common_m = compute_metrics(y_true[common_mask], y_pred[common_mask], prefix="common_")
            all_metrics.update(common_m)

    return all_metrics


def get_rare_transform_ids(
    mmp_df: pd.DataFrame,
    train_mol_ids: list,
    threshold: int = 5,
) -> set:
    """Identify transformation IDs with ≤ threshold training appearances."""
    train_mmp = derive_pairs_for_partition(mmp_df, train_mol_ids)
    train_fwd = train_mmp[train_mmp[COL_DIRECTION] == "forward"]
    freq = train_fwd[COL_TRANSFORM_ID].value_counts()
    return set(freq[freq <= threshold].index.tolist())


def run_ood_for_dataset(
    dataset: str,
    models: list,
    seeds: list,
    split_types: list,
) -> list:
    """Run OOD analysis for all models on one dataset."""
    mmp_path = INTERIM_DIR / f"{dataset}_mmps.csv"
    if not mmp_path.exists():
        logger.warning(f"  MMP file not found: {mmp_path}")
        return []

    mmp_df = pd.read_csv(mmp_path)
    rows = []

    for split_type in split_types:
        for seed in seeds:
            split_path = SPLITS_DIR / split_type / dataset / f"seed_{seed}.json"
            if not split_path.exists():
                continue

            split = SplitResult.load(split_path)
            rare_tids = get_rare_transform_ids(mmp_df, split.train_ids())

            for model in models:
                pred_df = load_pred_csv(model, dataset, split_type, seed)
                if len(pred_df) == 0:
                    continue

                metrics = compute_ood_metrics_from_preds(pred_df, rare_tids)
                if not metrics:
                    continue

                row = {
                    "model":      model,
                    "dataset":    dataset,
                    "split_type": split_type,
                    "seed":       seed,
                    "n_rare_transforms": len(rare_tids),
                    **metrics,
                }
                rows.append(row)

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run OOD evaluation")
    parser.add_argument("--datasets",   nargs="+", default=None)
    parser.add_argument("--models",     nargs="+", default=None)
    parser.add_argument("--splits",     nargs="+", default=None,
                        choices=["random", "scaffold", "transformation"])
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    ensure_dirs()

    if args.smoke_test:
        datasets    = ["FreeSolv"]
        models      = ["MMPLookup", "CDTEP_FP"]
        split_types = ["random"]
        seeds       = [42]
    else:
        datasets    = args.datasets   or ALL_DATASETS
        models      = args.models     or ALL_MODELS
        split_types = args.splits     or ["random", "scaffold", "transformation"]
        seeds       = SEEDS

    all_rows = []
    for dataset in datasets:
        logger.info(f"  OOD analysis: {dataset}")
        rows = run_ood_for_dataset(dataset, models, seeds, split_types)
        all_rows.extend(rows)
        logger.info(f"    → {len(rows)} records")

    if not all_rows:
        logger.warning(
            "No OOD results computed.\n"
            "Make sure predictions exist in outputs/predictions/\n"
            "Run scripts 05 and 07 first."
        )
        sys.exit(0)

    # Save detailed results
    ood_df = pd.DataFrame(all_rows)
    ood_path = TABLES_DIR / "ood_detailed.csv"
    ood_df.to_csv(ood_path, index=False)
    logger.info(f"\nDetailed OOD results → {ood_path}")

    # Aggregate: mean across seeds
    group_cols = ["model", "dataset", "split_type"]
    metric_cols = [c for c in ood_df.columns
                   if c.startswith(("all_", "rare_", "common_"))
                   and ood_df[c].dtype in [float, "float64"]]

    agg_rows = []
    for key, grp in ood_df.groupby(group_cols):
        row = dict(zip(group_cols, key))
        row["n_seeds"] = len(grp)
        for col in metric_cols:
            vals = grp[col].dropna()
            if len(vals) > 0:
                row[f"{col}_mean"] = round(float(vals.mean()), 4)
                row[f"{col}_std"]  = round(float(vals.std()), 4)
        agg_rows.append(row)

    agg_df = pd.DataFrame(agg_rows)
    agg_path = TABLES_DIR / "ood_aggregated.csv"
    agg_df.to_csv(agg_path, index=False)
    logger.info(f"Aggregated OOD results → {agg_path}")

    # Print rare vs common summary
    if "rare_rmse_mean" in agg_df.columns or "all_rare_rmse_mean" in agg_df.columns:
        logger.info("\n  Rare vs Common transformation performance (random split):")
        sub = agg_df[agg_df["split_type"] == "random"]
        for _, row in sub.iterrows():
            rare_rmse   = row.get("rare_rmse_mean", np.nan)
            common_rmse = row.get("common_rmse_mean", np.nan)
            all_rmse    = row.get("all_rmse_mean", np.nan)
            if not np.isnan(rare_rmse) and not np.isnan(common_rmse):
                logger.info(
                    f"  {row['model']:22s} | {row['dataset']:10s} | "
                    f"all={all_rmse:.3f}  "
                    f"rare={rare_rmse:.3f}  common={common_rmse:.3f}"
                )

    logger.info("\nOOD evaluation complete.")
    logger.info("Next: python scripts/12_statistical_analysis.py")


if __name__ == "__main__":
    main()
