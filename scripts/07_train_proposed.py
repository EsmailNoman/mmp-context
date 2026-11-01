#!/usr/bin/env python3
"""
Script 07: Train and evaluate the CDTEP proposed model.

CDTEP variants trained:
    cdtep_fp        — fingerprint representation (all components)
    cdtep_ensemble  — deep ensemble for uncertainty (n_members=5)

Ablations also run here (controlled by --ablations flag):
    A: transformation only
    B: context only
    C: molecule only
    D: molecule + transformation
    E: molecule + context
    F: transformation + context
    G: all (= cdtep_fp above)

Usage:
    python scripts/07_train_proposed.py
    python scripts/07_train_proposed.py --datasets FreeSolv --splits random
    python scripts/07_train_proposed.py --smoke-test
    python scripts/07_train_proposed.py --ablations --datasets FreeSolv
    python scripts/07_train_proposed.py --resume  # skip completed runs

Output:
    outputs/checkpoints/CDTEP_FP/{dataset}/{split}/seed_{s}_best.pt
    outputs/predictions/CDTEP_FP/{dataset}/{split}/seed_{s}.csv
    outputs/tables/proposed_raw.csv
    outputs/tables/proposed_aggregated.csv
    outputs/reports/proposed_results.json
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
    CHECKPOINTS_DIR, TABLES_DIR, REPORTS_DIR,
    ensure_dirs, get_logger, set_seed,
)
from paper1.data.mmp import COL_DIRECTION, COL_DELTA
from paper1.splits import SplitResult, derive_pairs_for_partition
from paper1.splits.rare_split import split_rare_transformations
from paper1.models import (
    make_cdtep_fp, make_cdtep_ablation, make_cdtep_ensemble,
)
from paper1.training import save_checkpoint, record_run_metadata
from paper1.evaluation import compute_metrics, aggregate_metrics_across_seeds

logger = get_logger(__name__)

ALL_DATASETS  = [
    "FUBrain", "RenClear", "FreeSolv", "MicroClear",
    "HemoTox", "HepClear", "Caco2", "Sol", "VDss", "HalfLife",
]
ALL_SPLITS    = ["random", "scaffold", "transformation"]
SEEDS         = [42, 43, 44, 45, 46]

ABLATION_SPECS = {
    "A_transform":       ["transformation"],
    "B_context":         ["context"],
    "C_molecule":        ["molecule"],
    "D_mol_transform":   ["molecule", "transformation"],
    "E_mol_context":     ["molecule", "context"],
    "F_transform_context": ["transformation", "context"],
    "G_full":            ["molecule", "transformation", "context"],
}


def load_mmp_df(dataset: str) -> pd.DataFrame:
    path = INTERIM_DIR / f"{dataset}_mmps.csv"
    if not path.exists():
        raise FileNotFoundError(f"MMP file not found: {path}")
    return pd.read_csv(path)


def get_split_path(dataset: str, split_type: str, seed: int) -> Path:
    return SPLITS_DIR / split_type / dataset / f"seed_{seed}.json"


def checkpoint_exists(model_name: str, dataset: str, split_type: str, seed: int) -> bool:
    path = CHECKPOINTS_DIR / model_name / dataset / split_type / f"seed_{seed}_best.pt"
    return path.exists()


def run_one_seed(
    model_name: str,
    model_factory,
    mmp_df: pd.DataFrame,
    dataset: str,
    split_type: str,
    seed: int,
    save_preds: bool = True,
    resume: bool = False,
) -> dict:
    """Train CDTEP model for one seed. Returns result dict."""
    # Resume check
    if resume and checkpoint_exists(model_name, dataset, split_type, seed):
        logger.info(f"    SKIP (checkpoint exists): {model_name}/{dataset}/{split_type}/seed={seed}")
        return {
            "status": "SKIP_RESUMED",
            "model": model_name, "dataset": dataset,
            "split_type": split_type, "seed": seed,
        }

    split_path = get_split_path(dataset, split_type, seed)
    if not split_path.exists():
        return {
            "status": "SKIP",
            "reason": f"Split file not found: {split_path}",
            "model": model_name, "dataset": dataset,
            "split_type": split_type, "seed": seed,
        }

    set_seed(seed)
    split     = SplitResult.load(split_path)
    train_mmp = derive_pairs_for_partition(mmp_df, split.train_ids())
    val_mmp   = derive_pairs_for_partition(mmp_df, split.val_ids())
    test_mmp  = derive_pairs_for_partition(mmp_df, split.test_ids())

    if len(train_mmp) == 0 or len(test_mmp) == 0:
        return {
            "status": "SKIP", "reason": "Empty train or test",
            "model": model_name, "dataset": dataset,
            "split_type": split_type, "seed": seed,
        }

    # Fit
    model = model_factory(seed)
    t0 = time.time()
    try:
        model.fit(train_mmp)
    except Exception as e:
        logger.error(f"    {model_name} fit FAILED: {e}", exc_info=True)
        return {
            "status": "ERROR", "error": str(e),
            "model": model_name, "dataset": dataset,
            "split_type": split_type, "seed": seed,
        }
    fit_time = time.time() - t0

    # Save checkpoint
    ckpt_path = CHECKPOINTS_DIR / model_name / dataset / split_type / f"seed_{seed}_best.pt"
    save_checkpoint(model, ckpt_path, metadata={
        "dataset": dataset, "split_type": split_type, "seed": seed,
    })

    # Predict on test (forward only)
    test_fwd  = test_mmp[test_mmp[COL_DIRECTION] == "forward"].reset_index(drop=True)
    y_true    = test_fwd[COL_DELTA].to_numpy()
    t1        = time.time()
    y_pred    = model.predict(test_fwd)
    pred_time = time.time() - t1

    test_metrics = compute_metrics(y_true, y_pred, prefix="test_")

    # Save predictions
    if save_preds:
        pred_dir = PREDICTIONS_DIR / model_name / dataset / split_type
        pred_dir.mkdir(parents=True, exist_ok=True)
        pred_df = test_fwd[[c for c in [
            "mol_id_a", "mol_id_b", "pair_id", "transform_id", "direction", "delta"
        ] if c in test_fwd.columns]].copy()
        pred_df["delta_pred"] = y_pred
        pred_df["abs_error"]  = np.abs(y_true - y_pred)
        pred_df.to_csv(pred_dir / f"seed_{seed}.csv", index=False)

    # Rare-transformation sub-evaluation
    rare_metrics = {}
    common_metrics = {}
    rare_mmp, common_mmp, rare_meta = split_rare_transformations(
        train_mmp, test_mmp, rare_threshold=5
    )
    if len(rare_mmp) > 0:
        r_fwd = rare_mmp[rare_mmp[COL_DIRECTION] == "forward"].reset_index(drop=True)
        if len(r_fwd) > 0:
            rare_metrics = compute_metrics(
                r_fwd[COL_DELTA].to_numpy(), model.predict(r_fwd), prefix="rare_"
            )
    if len(common_mmp) > 0:
        c_fwd = common_mmp[common_mmp[COL_DIRECTION] == "forward"].reset_index(drop=True)
        if len(c_fwd) > 0:
            common_metrics = compute_metrics(
                c_fwd[COL_DELTA].to_numpy(), model.predict(c_fwd), prefix="common_"
            )

    result = {
        "status":      "OK",
        "model":       model_name,
        "dataset":     dataset,
        "split_type":  split_type,
        "seed":        seed,
        "fit_time_s":  round(fit_time, 1),
        "pred_time_s": round(pred_time, 3),
        "n_train_fwd": int((train_mmp[COL_DIRECTION] == "forward").sum()),
        "n_test_fwd":  int(len(test_fwd)),
        **test_metrics,
        **rare_metrics,
        **common_metrics,
        "rare_n":   rare_meta.get("n_rare_test", 0),
        "common_n": rare_meta.get("n_common_test", 0),
    }

    logger.info(
        f"    {model_name} seed={seed} | "
        f"RMSE={result.get('test_rmse','?'):.4f}  "
        f"R²={result.get('test_r2','?'):.4f}  "
        f"fit={fit_time:.0f}s"
    )

    # Record run metadata
    record_run_metadata(
        experiment_name=model_name,
        model_config=model.get_config(),
        dataset=dataset, split_type=split_type, seed=seed,
        metrics=test_metrics,
        output_dir=REPORTS_DIR / "run_records",
    )

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CDTEP proposed model")
    parser.add_argument("--datasets",   nargs="+", default=None)
    parser.add_argument("--splits",     nargs="+", default=None,
                        choices=["random", "scaffold", "transformation"])
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--ablations",  action="store_true",
                        help="Run full ablation study")
    parser.add_argument("--ensemble",   action="store_true",
                        help="Train deep ensemble for uncertainty")
    parser.add_argument("--resume",     action="store_true",
                        help="Skip runs where checkpoint already exists")
    parser.add_argument("--no-save-preds", action="store_true")
    args = parser.parse_args()

    ensure_dirs()

    if args.smoke_test:
        datasets    = ["FreeSolv"]
        split_types = ["random"]
        seeds       = [42]
        logger.info("Smoke test: FreeSolv, random, seed=42")
    else:
        datasets    = args.datasets   or ALL_DATASETS
        split_types = args.splits     or ALL_SPLITS
        seeds       = SEEDS

    all_results = []

    # ── Main CDTEP-FP model ────────────────────────────────────────────────
    logger.info("\n" + "="*60)
    logger.info("Training CDTEP_FP (fingerprint, all components)")
    logger.info("="*60)

    for dataset in datasets:
        try:
            mmp_df = load_mmp_df(dataset)
        except FileNotFoundError as e:
            logger.error(str(e)); continue

        for split_type in split_types:
            logger.info(f"\n  {dataset} | {split_type}")
            seed_results = []
            for seed in seeds:
                r = run_one_seed(
                    model_name    = "CDTEP_FP",
                    model_factory = lambda s=seed: make_cdtep_fp(
                    seed=s,
                    max_epochs=200,
                    patience=50,
                    batch_size=64,
                    hidden_dims=[256, 128, 64],
                ),
                    mmp_df=mmp_df, dataset=dataset,
                    split_type=split_type, seed=seed,
                    save_preds=not args.no_save_preds,
                    resume=args.resume,
                )
                all_results.append(r)
                if r.get("status") == "OK":
                    seed_results.append(r)

            if seed_results:
                agg = aggregate_metrics_across_seeds(seed_results)
                logger.info(
                    f"  AGGREGATE CDTEP_FP | {dataset} | {split_type}: "
                    f"RMSE={agg.get('test_rmse_mean','?'):.4f}±"
                    f"{agg.get('test_rmse_std','?'):.4f}"
                )

    # ── Ablation study ─────────────────────────────────────────────────────
    if args.ablations:
        logger.info("\n" + "="*60)
        logger.info("Running ablation study")
        logger.info("="*60)
        # Use dev datasets (FreeSolv + Sol) for ablations to save compute
        abl_datasets = [d for d in datasets if d in ["FreeSolv", "Sol"]] or datasets[:2]

        for abl_name, components in ABLATION_SPECS.items():
            logger.info(f"\n  Ablation: {abl_name} (components={components})")
            for dataset in abl_datasets:
                try:
                    mmp_df = load_mmp_df(dataset)
                except FileNotFoundError:
                    continue
                for seed in seeds[:2]:   # 2 seeds for ablations
                    r = run_one_seed(
                        model_name    = f"CDTEP_ABL_{abl_name}",
                        model_factory = lambda s=None, c=components: make_cdtep_ablation(
                            components=c, seed=s or 42,
                            max_epochs=5 if args.smoke_test else 100,
                            patience=3 if args.smoke_test else 15,
                        ),
                        mmp_df=mmp_df, dataset=dataset,
                        split_type="random", seed=seed,
                        save_preds=False, resume=args.resume,
                    )
                    all_results.append(r)

    # ── Deep Ensemble for uncertainty ──────────────────────────────────────
    if args.ensemble:
        logger.info("\n" + "="*60)
        logger.info("Training CDTEP deep ensemble (uncertainty)")
        logger.info("="*60)
        for dataset in datasets:
            try:
                mmp_df = load_mmp_df(dataset)
            except FileNotFoundError:
                continue
            for split_type in split_types:
                logger.info(f"\n  Ensemble: {dataset} | {split_type}")
                r = run_one_seed(
                    model_name    = "CDTEP_Ensemble",
                    model_factory = lambda s=None: make_cdtep_ensemble(
                        n_members=3 if args.smoke_test else 5,
                        base_seed=s or 42,
                        max_epochs=200,
                        patience=50,
                        batch_size=64,
                        hidden_dims=[256, 128, 64],
                    ),
                    mmp_df=mmp_df, dataset=dataset,
                    split_type=split_type, seed=42,
                    save_preds=not args.no_save_preds,
                    resume=args.resume,
                )
                all_results.append(r)

    # ── Save results ───────────────────────────────────────────────────────
    raw_df   = pd.DataFrame(all_results)
    raw_path = TABLES_DIR / "proposed_raw.csv"
    raw_df.to_csv(raw_path, index=False)
    logger.info(f"\nRaw results: {raw_path}")

    report_path = REPORTS_DIR / "proposed_results.json"
    with open(report_path, "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    logger.info(f"Report: {report_path}")

    # Summary
    n_ok   = sum(1 for r in all_results if r.get("status") == "OK")
    n_skip = sum(1 for r in all_results if "SKIP" in r.get("status",""))
    n_err  = sum(1 for r in all_results if r.get("status") == "ERROR")
    logger.info(f"\nDone: {n_ok} OK, {n_skip} skipped, {n_err} errors")
    logger.info("Next step: python scripts/09_evaluate.py")

    if n_err > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
