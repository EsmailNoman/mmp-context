#!/usr/bin/env python3
"""
Script 06: Train DDL (DeepDelta Chemprop) baseline.

Attempts to train the full two-molecule Chemprop D-MPNN DDL model.
If chemprop==1.5.2 is not installed, logs a clear message and exits
with code 0 (non-fatal) so run_all.py can continue.

The Delta-LGBM variant (trained in script 05) is always available as
a proxy for the DDL fingerprint baseline.

To use the full DDL Chemprop:
    conda create -n ddl_env python=3.9
    conda activate ddl_env
    pip install chemprop==1.5.2 torch==1.13.1
    python scripts/06_train_ddl.py

Usage:
    python scripts/06_train_ddl.py
    python scripts/06_train_ddl.py --datasets FreeSolv
    python scripts/06_train_ddl.py --smoke-test

Output:
    outputs/predictions/DDL_Chemprop_ep50/{dataset}/{split}/seed_{s}.csv
    outputs/tables/ddl_raw.csv
    outputs/reports/ddl_results.json
    outputs/reports/ddl_reproduction.json   (documents differences from original)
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
    INTERIM_DIR, SPLITS_DIR, PREDICTIONS_DIR,
    TABLES_DIR, REPORTS_DIR,
    ensure_dirs, get_logger, set_seed,
)
from paper1.data.mmp import COL_DIRECTION, COL_DELTA
from paper1.splits import SplitResult, derive_pairs_for_partition
from paper1.evaluation import compute_metrics, aggregate_metrics_across_seeds

logger = get_logger(__name__)

ALL_DATASETS  = [
    "FUBrain", "RenClear", "FreeSolv", "MicroClear",
    "HemoTox", "HepClear", "Caco2", "Sol", "VDss", "HalfLife",
]
ALL_SPLITS    = ["random", "scaffold", "transformation"]
SEEDS         = [42, 43, 44, 45, 46]

# ── Document reproduction differences ────────────────────────────────────────
DDL_REPRODUCTION_NOTES = {
    "original_paper": "Fralish et al. (2023) J. Cheminform. 15(1):101",
    "original_repo":  "https://github.com/RekerLab/DeepDelta",
    "original_chemprop_version": "1.5.2",
    "differences_from_original": [
        "Trained on MMP pairs only (not full cross-merge of all molecules). "
        "This isolates the effect of the representation from the data selection strategy.",
        "Split is molecule-level (matches our proposed model splits for fair comparison).",
        "5 random seeds used (original paper uses 5x10-fold CV).",
    ],
    "what_is_identical": [
        "Two-molecule Chemprop D-MPNN architecture.",
        "50 training epochs.",
        "R2 as training metric.",
        "Sum aggregation.",
        "Directly predicts ΔProperty (delta-learning).",
    ],
    "claims_about_reproduction": (
        "This is NOT an exact reproduction of the original DDL evaluation. "
        "The training data selection (MMP pairs vs. cross-merge) differs. "
        "For the original DDL results, refer to Fralish et al. (2023)."
    ),
}


def check_chemprop_available() -> bool:
    try:
        import chemprop
        logger.info(f"chemprop found: {chemprop.__version__}")
        return True
    except ImportError:
        return False


def load_mmp_df(dataset: str) -> pd.DataFrame:
    path = INTERIM_DIR / f"{dataset}_mmps.csv"
    if not path.exists():
        raise FileNotFoundError(f"MMP file not found: {path}")
    return pd.read_csv(path)


def run_ddl_one_seed(
    mmp_df: pd.DataFrame,
    dataset: str,
    split_type: str,
    seed: int,
    epochs: int = 50,
    save_preds: bool = True,
) -> dict:
    """Train DDL for one seed. Returns result dict."""
    from paper1.models.ddl import DDLChemprop

    split_path = SPLITS_DIR / split_type / dataset / f"seed_{seed}.json"
    if not split_path.exists():
        return {
            "status": "SKIP", "reason": f"Split not found: {split_path}",
            "model": "DDL_Chemprop", "dataset": dataset,
            "split_type": split_type, "seed": seed,
        }

    set_seed(seed)
    split     = SplitResult.load(split_path)
    train_mmp = derive_pairs_for_partition(mmp_df, split.train_ids())
    test_mmp  = derive_pairs_for_partition(mmp_df, split.test_ids())

    if len(train_mmp) == 0 or len(test_mmp) == 0:
        return {
            "status": "SKIP", "reason": "Empty partition",
            "model": "DDL_Chemprop", "dataset": dataset,
            "split_type": split_type, "seed": seed,
        }

    model = DDLChemprop(epochs=epochs)
    t0 = time.time()
    try:
        model.fit(train_mmp)
    except Exception as e:
        logger.error(f"  DDL fit FAILED (seed={seed}): {e}")
        return {
            "status": "ERROR", "error": str(e),
            "model": "DDL_Chemprop", "dataset": dataset,
            "split_type": split_type, "seed": seed,
        }
    fit_time = time.time() - t0

    test_fwd = test_mmp[test_mmp[COL_DIRECTION] == "forward"].reset_index(drop=True)
    y_true   = test_fwd[COL_DELTA].to_numpy()
    y_pred   = model.predict(test_fwd)
    metrics  = compute_metrics(y_true, y_pred, prefix="test_")

    if save_preds:
        pred_dir = PREDICTIONS_DIR / model.name / dataset / split_type
        pred_dir.mkdir(parents=True, exist_ok=True)
        pred_df = test_fwd.copy()
        pred_df["delta_pred"] = y_pred
        pred_df["abs_error"]  = np.abs(y_true - y_pred)
        pred_df.to_csv(pred_dir / f"seed_{seed}.csv", index=False)

    result = {
        "status":      "OK",
        "model":       model.name,
        "dataset":     dataset,
        "split_type":  split_type,
        "seed":        seed,
        "fit_time_s":  round(fit_time, 1),
        "n_train_fwd": int((train_mmp[COL_DIRECTION] == "forward").sum()),
        "n_test_fwd":  int(len(test_fwd)),
        **metrics,
    }

    logger.info(
        f"  DDL seed={seed} | "
        f"RMSE={result.get('test_rmse','?'):.4f}  "
        f"R²={result.get('test_r2','?'):.4f}  "
        f"fit={fit_time:.0f}s"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Train DDL Chemprop baseline")
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--splits",   nargs="+", default=None,
                        choices=["random", "scaffold", "transformation"])
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--no-save-preds", action="store_true")
    args = parser.parse_args()

    ensure_dirs()

    # ── Check chemprop availability ────────────────────────────────────────────
    if not check_chemprop_available():
        logger.warning(
            "\n" + "="*65 + "\n"
            "  chemprop is not installed — DDL Chemprop cannot run.\n\n"
            "  The Delta-LGBM baseline (script 05, model B4) is the\n"
            "  fingerprint variant of DDL and is already trained.\n\n"
            "  To run full DDL Chemprop:\n"
            "    conda create -n ddl_env python=3.9\n"
            "    conda activate ddl_env\n"
            "    pip install chemprop==1.5.2 torch==1.13.1\n"
            "    python scripts/06_train_ddl.py\n"
            + "="*65
        )

        # Save reproduction notes so they appear in reports
        notes = {**DDL_REPRODUCTION_NOTES, "status": "NOT_RUN_CHEMPROP_UNAVAILABLE"}
        with open(REPORTS_DIR / "ddl_reproduction.json", "w") as f:
            json.dump(notes, f, indent=2)

        # Exit 0 — non-fatal; run_all.py has allow_failure=True for this step
        sys.exit(0)

    # ── Run DDL ───────────────────────────────────────────────────────────────
    if args.smoke_test:
        datasets    = ["FreeSolv"]
        split_types = ["random"]
        seeds       = [42]
        epochs      = 3
    else:
        datasets    = args.datasets   or ALL_DATASETS
        split_types = args.splits     or ALL_SPLITS
        seeds       = SEEDS
        epochs      = args.epochs

    # Save reproduction notes
    with open(REPORTS_DIR / "ddl_reproduction.json", "w") as f:
        json.dump(DDL_REPRODUCTION_NOTES, f, indent=2)

    all_results = []

    for dataset in datasets:
        logger.info(f"\n{'='*55}")
        logger.info(f"DDL: {dataset}")

        try:
            mmp_df = load_mmp_df(dataset)
        except FileNotFoundError as e:
            logger.error(f"  {e}"); continue

        for split_type in split_types:
            logger.info(f"\n  Split: {split_type}")
            seed_results = []

            for seed in seeds:
                r = run_ddl_one_seed(
                    mmp_df=mmp_df, dataset=dataset,
                    split_type=split_type, seed=seed,
                    epochs=epochs, save_preds=not args.no_save_preds,
                )
                all_results.append(r)
                if r.get("status") == "OK":
                    seed_results.append(r)

            if seed_results:
                agg = aggregate_metrics_across_seeds(seed_results)
                logger.info(
                    f"  AGGREGATE DDL | {dataset} | {split_type}: "
                    f"RMSE={agg.get('test_rmse_mean','?'):.4f}±"
                    f"{agg.get('test_rmse_std','?'):.4f}"
                )

    # Save
    raw_df = pd.DataFrame(all_results)
    raw_df.to_csv(TABLES_DIR / "ddl_raw.csv", index=False)
    with open(REPORTS_DIR / "ddl_results.json", "w") as f:
        json.dump(all_results, f, indent=2, default=str)

    n_ok  = sum(1 for r in all_results if r.get("status") == "OK")
    n_err = len(all_results) - n_ok
    logger.info(f"\nDDL complete: {n_ok} OK, {n_err} failed/skipped")
    logger.info("Next: python scripts/07_train_proposed.py")


if __name__ == "__main__":
    main()
