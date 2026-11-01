#!/usr/bin/env python3
"""
Script 05: Train and evaluate all baseline models.

Runs every baseline model across all datasets, split types, and seeds.
Saves predictions, per-seed metrics, and aggregated results.

Models trained:
    B1  MMPLookup           — historical transformation-effect lookup
    B2  IndependentMPP_RF   — single-molecule RF, predictions subtracted
    B3  RF_mol_pair_diff    — RF on [FP(A)||FP(B)||diff]
    B4  DeltaLGBM           — DDL fingerprint baseline
    B5  RF_transform_only   — ablation: transformation features only
    B6  RF_context_only     — ablation: context/scaffold features only

Usage:
    python scripts/05_train_baselines.py
    python scripts/05_train_baselines.py --datasets FreeSolv --splits random
    python scripts/05_train_baselines.py --smoke-test
    python scripts/05_train_baselines.py --models b1 b3   # run specific models

Output:
    outputs/predictions/{model}/{dataset}/{split}/seed_{s}.csv
    outputs/tables/baselines_raw.csv
    outputs/tables/baselines_aggregated.csv
    outputs/reports/baseline_results.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from paper1.utils import (
    PROCESSED_DIR, INTERIM_DIR, SPLITS_DIR,
    PREDICTIONS_DIR, TABLES_DIR, REPORTS_DIR,
    ensure_dirs, get_logger, set_seed,
)
from paper1.data import load_processed_dataset
from paper1.data.mmp import COL_DIRECTION, COL_DELTA
from paper1.splits import (
    SplitResult, TRAIN, VAL, TEST,
    derive_pairs_for_partition,
)
from paper1.splits.rare_split import split_rare_transformations
from paper1.models import (
    MMPLookup, IndependentMPP,
    make_rf_pair, make_transform_only, make_context_only,
    DeltaLGBM,
)
from paper1.evaluation import compute_metrics, aggregate_metrics_across_seeds

logger = get_logger(__name__)

ALL_DATASETS = [
    "FUBrain", "RenClear", "FreeSolv", "MicroClear",
    "HemoTox", "HepClear", "Caco2", "Sol", "VDss", "HalfLife",
]
ALL_SPLIT_TYPES = ["random", "scaffold", "transformation"]
SEEDS = [42, 43, 44, 45, 46]

# ── Model registry ──────────────────────────────────────────────────────────
def get_model_factories(random_state: int = 42) -> dict:
    """Return {model_id: factory_fn} for all baselines."""
    return {
        "b1": lambda: MMPLookup(fallback="global_mean"),
        "b2": lambda: IndependentMPP(random_state=random_state),
        "b3": lambda: make_rf_pair(random_state=random_state),
        "b4": lambda: DeltaLGBM(random_state=random_state),
        "b5": lambda: make_transform_only(random_state=random_state),
        "b6": lambda: make_context_only(random_state=random_state),
    }


def load_mmp_df(dataset: str) -> pd.DataFrame:
    path = INTERIM_DIR / f"{dataset}_mmps.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"MMP file not found: {path}\n"
            "Run: python scripts/03_extract_mmps.py"
        )
    return pd.read_csv(path)


def get_split_path(dataset: str, split_type: str, seed: int) -> Path:
    return SPLITS_DIR / split_type / dataset / f"seed_{seed}.json"


def run_one_seed(
    model_id: str,
    model_factory,
    mmp_df: pd.DataFrame,
    dataset: str,
    split_type: str,
    seed: int,
    rare_threshold: int = 5,
    save_preds: bool = True,
) -> dict:
    """Run a single model/dataset/split/seed combination."""
    set_seed(seed)
    split_path = get_split_path(dataset, split_type, seed)

    if not split_path.exists():
        return {
            "status": "SKIP",
            "reason": f"Split file not found: {split_path}",
            "model": model_id, "dataset": dataset,
            "split_type": split_type, "seed": seed,
        }

    try:
        split = SplitResult.load(split_path)
    except (KeyError, Exception) as e:
        return {
        "status": "SKIP",
        "reason": f"Incompatible split format: {split_path}",
        "model": model_id, "dataset": dataset,
        "split_type": split_type, "seed": seed,
    }
    train_mmp = derive_pairs_for_partition(mmp_df, split.train_ids())
    val_mmp   = derive_pairs_for_partition(mmp_df, split.val_ids())
    test_mmp  = derive_pairs_for_partition(mmp_df, split.test_ids())

    if len(train_mmp) == 0 or len(test_mmp) == 0:
        return {
            "status": "SKIP", "reason": "Empty train or test partition",
            "model": model_id, "dataset": dataset,
            "split_type": split_type, "seed": seed,
        }

    # Fit
    model = model_factory()
    t0 = time.time()
    try:
        model.fit(train_mmp)
    except Exception as e:
        logger.error(f"    {model.name} fit FAILED: {e}")
        return {
            "status": "ERROR", "error": str(e),
            "model": model_id, "dataset": dataset,
            "split_type": split_type, "seed": seed,
        }
    fit_time = time.time() - t0

    # Predict on test (forward only)
    test_fwd = test_mmp[test_mmp[COL_DIRECTION] == "forward"].reset_index(drop=True)
    y_true   = test_fwd[COL_DELTA].to_numpy()
    t1 = time.time()
    y_pred   = model.predict(test_fwd)
    pred_time = time.time() - t1

    metrics = compute_metrics(y_true, y_pred, prefix="test_")

    # Save predictions
    if save_preds:
        pred_dir = PREDICTIONS_DIR / model.name / dataset / split_type
        pred_dir.mkdir(parents=True, exist_ok=True)
        pred_df = test_fwd[[c for c in [
            "mol_id_a", "mol_id_b", "pair_id", "transform_id", "direction", "delta"
        ] if c in test_fwd.columns]].copy()
        pred_df["delta_pred"] = y_pred
        pred_df["abs_error"]  = np.abs(y_true - y_pred)
        pred_df.to_csv(pred_dir / f"seed_{seed}.csv", index=False)

    # Rare-transformation sub-evaluation
    rare_metrics   = {}
    common_metrics = {}
    rare_mmp, common_mmp, rare_meta = split_rare_transformations(
        train_mmp, test_mmp, rare_threshold=rare_threshold
    )
    if len(rare_mmp) > 0:
        r_fwd = rare_mmp[rare_mmp[COL_DIRECTION]=="forward"].reset_index(drop=True)
        if len(r_fwd) > 0:
            rare_metrics = compute_metrics(
                r_fwd[COL_DELTA].to_numpy(),
                model.predict(r_fwd),
                prefix="rare_",
            )
    if len(common_mmp) > 0:
        c_fwd = common_mmp[common_mmp[COL_DIRECTION]=="forward"].reset_index(drop=True)
        if len(c_fwd) > 0:
            common_metrics = compute_metrics(
                c_fwd[COL_DELTA].to_numpy(),
                model.predict(c_fwd),
                prefix="common_",
            )

    return {
        "status":      "OK",
        "model":       model.name,
        "model_id":    model_id,
        "dataset":     dataset,
        "split_type":  split_type,
        "seed":        seed,
        "fit_time_s":  round(fit_time, 2),
        "pred_time_s": round(pred_time, 3),
        "n_train_fwd": int((train_mmp[COL_DIRECTION]=="forward").sum()),
        "n_test_fwd":  int(len(test_fwd)),
        **metrics,
        **rare_metrics,
        **common_metrics,
        "rare_n":    rare_meta.get("n_rare_test", 0),
        "common_n":  rare_meta.get("n_common_test", 0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate baseline models")
    parser.add_argument("--datasets",   nargs="+", default=None)
    parser.add_argument("--splits",     nargs="+", default=None,
                        choices=["random", "scaffold", "transformation"])
    parser.add_argument("--models",     nargs="+", default=None,
                        choices=["b1","b2","b3","b4","b5","b6"])
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--no-save-preds", action="store_true",
                        help="Skip saving individual prediction CSVs (faster)")
    args = parser.parse_args()

    ensure_dirs()

    if args.smoke_test:
        datasets    = ["FreeSolv"]
        split_types = ["random"]
        seeds       = [42]
        model_ids   = ["b1", "b3"]
        logger.info("Smoke test: FreeSolv, random, seed=42, models b1+b3")
    else:
        datasets    = args.datasets   or ALL_DATASETS
        split_types = args.splits     or ALL_SPLIT_TYPES
        seeds       = SEEDS
        model_ids   = args.models     or ["b1","b2","b3","b4","b5","b6"]

    all_results = []
    total_runs  = len(datasets) * len(split_types) * len(seeds) * len(model_ids)
    run_count   = 0

    for dataset in datasets:
        logger.info(f"\n{'='*60}")
        logger.info(f"Dataset: {dataset}")

        try:
            mmp_df = load_mmp_df(dataset)
        except FileNotFoundError as e:
            logger.error(f"  {e}")
            continue

        factories = get_model_factories(random_state=42)

        for split_type in split_types:
            logger.info(f"\n  Split: {split_type}")

            for model_id in model_ids:
                if model_id not in factories:
                    logger.warning(f"  Unknown model_id: {model_id}")
                    continue

                logger.info(f"  Model: {model_id}")
                seed_results = []

                for seed in seeds:
                    run_count += 1
                    logger.info(
                        f"    [{run_count}/{total_runs}] "
                        f"{model_id} | {dataset} | {split_type} | seed={seed}"
                    )

                    result = run_one_seed(
                        model_id       = model_id,
                        model_factory  = factories[model_id],
                        mmp_df         = mmp_df,
                        dataset        = dataset,
                        split_type     = split_type,
                        seed           = seed,
                        save_preds     = not args.no_save_preds,
                    )
                    all_results.append(result)

                    if result["status"] == "OK":
                        seed_results.append(result)
                        logger.info(
                            f"      RMSE={result.get('test_rmse','N/A'):.4f}  "
                            f"R²={result.get('test_r2','N/A'):.4f}  "
                            f"MAE={result.get('test_mae','N/A'):.4f}"
                        )

                # Aggregate across seeds
                if seed_results:
                    agg = aggregate_metrics_across_seeds(seed_results)
                    logger.info(
                        f"  AGGREGATE {model_id} | {dataset} | {split_type}: "
                        f"RMSE={agg.get('test_rmse_mean','N/A'):.4f}±"
                        f"{agg.get('test_rmse_std','N/A'):.4f}"
                    )

    # ── Save results ──────────────────────────────────────────────────────────
    if not all_results:
        logger.error("No results to save.")
        sys.exit(1)

    # Raw results CSV
    raw_df = pd.DataFrame(all_results)
    raw_path = TABLES_DIR / "baselines_raw.csv"
    raw_df.to_csv(raw_path, index=False)
    logger.info(f"\nRaw results saved to: {raw_path}")

    # Aggregated results
    ok_df = raw_df[raw_df["status"] == "OK"].copy()
    if len(ok_df) > 0:
        agg_rows = []
        group_cols = ["model", "dataset", "split_type"]
        metric_cols = [c for c in ok_df.columns
                       if c.startswith(("test_", "rare_", "common_"))
                       and ok_df[c].dtype in [float, "float64"]]

        for (model, dataset, split_type), grp in ok_df.groupby(group_cols):
            row = {"model": model, "dataset": dataset, "split_type": split_type,
                   "n_seeds": len(grp)}
            for col in metric_cols:
                vals = grp[col].dropna()
                if len(vals) > 0:
                    row[f"{col}_mean"] = round(float(vals.mean()), 4)
                    row[f"{col}_std"]  = round(float(vals.std()), 4)
            agg_rows.append(row)

        agg_df = pd.DataFrame(agg_rows)
        agg_path = TABLES_DIR / "baselines_aggregated.csv"
        agg_df.to_csv(agg_path, index=False)
        logger.info(f"Aggregated results saved to: {agg_path}")

    # JSON report
    report_path = REPORTS_DIR / "baseline_results.json"
    with open(report_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    logger.info(f"Full report saved to: {report_path}")

    # Summary
    n_ok   = sum(1 for r in all_results if r.get("status") == "OK")
    n_skip = sum(1 for r in all_results if r.get("status") == "SKIP")
    n_err  = sum(1 for r in all_results if r.get("status") == "ERROR")
    logger.info(f"\nDone: {n_ok} OK, {n_skip} skipped, {n_err} errors")
    logger.info("Next step: python scripts/06_train_ddl.py")

    if n_err > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
