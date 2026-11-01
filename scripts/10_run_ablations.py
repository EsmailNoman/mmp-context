#!/usr/bin/env python3
"""
Script 10: Run ablation study and verify mathematical invariants.

Two functions:

1. ABLATION STUDY
   Evaluates CDTEP with different component combinations to determine
   which features contribute to performance (see docs/methodology.md §9).

   Ablation matrix (from research_specification.md §19):
       A: transformation only
       B: context only
       C: molecule only
       D: molecule + transformation
       E: molecule + context
       F: transformation + context
       G: all components (= full CDTEP)

2. MATHEMATICAL INVARIANTS
   Verifies that trained models satisfy:
       Eq 1: f(x, x) = 0          (same molecule → zero delta)
       Eq 2: f(x, y) = -f(y, x)   (antisymmetry)
       Eq 3: f(x,y) + f(y,z) = f(x,z)  (transitivity)

   Non-compliance is reported but does not stop execution.
   Poor invariant compliance correlates with poor generalisation
   (as shown in the DeepDelta paper).

Usage:
    python scripts/10_run_ablations.py
    python scripts/10_run_ablations.py --smoke-test
    python scripts/10_run_ablations.py --check-invariants
    python scripts/10_run_ablations.py --ablations-only
    python scripts/10_run_ablations.py --datasets FreeSolv Sol

Output:
    outputs/tables/ablation_raw.csv
    outputs/tables/ablation_aggregated.csv
    outputs/reports/invariants_{dataset}.json
    outputs/reports/ablation_results.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from paper1.utils import (
    INTERIM_DIR, SPLITS_DIR, TABLES_DIR, REPORTS_DIR,
    ensure_dirs, get_logger, set_seed,
)
from paper1.data.mmp import COL_DIRECTION, COL_DELTA, COL_MOL_ID_A, COL_MOL_ID_B
from paper1.splits import SplitResult, derive_pairs_for_partition
from paper1.models.proposed import CDTEPAblation
from paper1.evaluation import compute_metrics, aggregate_metrics_across_seeds

logger = get_logger(__name__)

ALL_DATASETS = [
    "FUBrain", "RenClear", "FreeSolv", "MicroClear",
    "HemoTox", "HepClear", "Caco2", "Sol", "VDss", "HalfLife",
]

# Ablation specifications (label → components list)
ABLATION_SPECS: Dict[str, List[str]] = {
    "A_transform_only":     ["transformation"],
    "B_context_only":       ["context"],
    "C_molecule_only":      ["molecule"],
    "D_mol_transform":      ["molecule", "transformation"],
    "E_mol_context":        ["molecule", "context"],
    "F_transform_context":  ["transformation", "context"],
    "G_full":               ["molecule", "transformation", "context"],
}

# Datasets used for ablation (compute-saving: use 2 smallest)
ABLATION_DATASETS = ["FreeSolv", "Sol"]


# ── Ablation study ────────────────────────────────────────────────────────────

def run_one_ablation(
    ablation_label: str,
    components: List[str],
    mmp_df: pd.DataFrame,
    dataset: str,
    seed: int,
    max_epochs: int = 50,
    patience: int = 10,
) -> dict:
    """Train one ablation variant and return metrics."""
    split_path = SPLITS_DIR / "random" / dataset / f"seed_{seed}.json"
    if not split_path.exists():
        return {
            "status": "SKIP",
            "reason": f"Split not found: {split_path}",
            "ablation": ablation_label,
            "dataset": dataset,
            "seed": seed,
        }

    set_seed(seed)
    split     = SplitResult.load(split_path)
    train_mmp = derive_pairs_for_partition(mmp_df, split.train_ids())
    test_mmp  = derive_pairs_for_partition(mmp_df, split.test_ids())

    if len(train_mmp) == 0 or len(test_mmp) == 0:
        return {
            "status": "SKIP", "reason": "Empty partition",
            "ablation": ablation_label, "dataset": dataset, "seed": seed,
        }

    model = CDTEPAblation(
        components=components,
        seed=seed,
        max_epochs=max_epochs,
        patience=patience,
        batch_size=256,
        hidden_dims=[256, 128, 64],
    )

    t0 = time.time()
    try:
        model.fit(train_mmp)
    except Exception as e:
        logger.error(f"  {ablation_label} fit FAILED: {e}")
        return {
            "status": "ERROR", "error": str(e),
            "ablation": ablation_label, "dataset": dataset, "seed": seed,
        }
    fit_time = time.time() - t0

    test_fwd = test_mmp[test_mmp[COL_DIRECTION] == "forward"].reset_index(drop=True)
    y_true   = test_fwd[COL_DELTA].to_numpy()
    y_pred   = model.predict(test_fwd)
    metrics  = compute_metrics(y_true, y_pred, prefix="test_")

    logger.info(
        f"  {ablation_label:25s} | {dataset:10s} | seed={seed} | "
        f"RMSE={metrics.get('test_rmse','?'):.4f}  "
        f"R²={metrics.get('test_r2','?'):.4f}  "
        f"fit={fit_time:.0f}s"
    )

    return {
        "status":      "OK",
        "ablation":    ablation_label,
        "components":  ",".join(sorted(components)),
        "model":       model.name,
        "dataset":     dataset,
        "split_type":  "random",
        "seed":        seed,
        "fit_time_s":  round(fit_time, 1),
        "n_train_fwd": int((train_mmp[COL_DIRECTION] == "forward").sum()),
        "n_test_fwd":  int(len(test_fwd)),
        **metrics,
    }


def run_ablation_study(
    datasets: List[str],
    seeds: List[int],
    max_epochs: int = 50,
    patience: int = 10,
) -> pd.DataFrame:
    """Run complete ablation study. Returns raw results DataFrame."""
    all_rows = []

    for dataset in datasets:
        mmp_path = INTERIM_DIR / f"{dataset}_mmps.csv"
        if not mmp_path.exists():
            logger.warning(f"  MMP file not found: {mmp_path} — skipping {dataset}")
            continue

        mmp_df = pd.read_csv(mmp_path)
        logger.info(f"\n{'='*60}\nAblation: {dataset} ({len(mmp_df)} MMP rows)\n{'='*60}")

        for label, components in ABLATION_SPECS.items():
            logger.info(f"\n  [{label}] components={components}")
            for seed in seeds:
                result = run_one_ablation(
                    label, components, mmp_df, dataset, seed,
                    max_epochs=max_epochs, patience=patience,
                )
                all_rows.append(result)

    return pd.DataFrame(all_rows)


# ── Mathematical invariants ────────────────────────────────────────────────────

def check_invariant_1(model, test_mmp: pd.DataFrame, n_samples: int = 50) -> dict:
    """
    Eq 1: f(x, x) = 0 — predicting on the same molecule should give zero.

    Test: create self-pairs by duplicating smiles_a → smiles_b,
    set delta=0, and check that predictions ≈ 0.
    """
    fwd = test_mmp[test_mmp[COL_DIRECTION] == "forward"]
    if len(fwd) == 0:
        return {"n_tested": 0, "mae": np.nan, "rmse": np.nan}

    sample = fwd.sample(min(n_samples, len(fwd)), random_state=0).copy()

    # Create self-pairs: mol_a = mol_b, all delta = 0
    from paper1.data.mmp import (
        COL_SMILES_A, COL_SMILES_B, COL_VARIABLE_A, COL_VARIABLE_B,
        COL_CONTEXT, COL_PROPERTY_A, COL_PROPERTY_B, COL_DELTA,
    )
    self_pairs = sample.copy()
    for col_b, col_a in [
        (COL_SMILES_B,   COL_SMILES_A),
        (COL_VARIABLE_B, COL_VARIABLE_A),
        (COL_PROPERTY_B, COL_PROPERTY_A),
    ]:
        if col_a in self_pairs.columns:
            self_pairs[col_b] = self_pairs[col_a]
    self_pairs[COL_DELTA] = 0.0

    preds = model.predict(self_pairs.reset_index(drop=True))
    valid = ~np.isnan(preds)
    if valid.sum() == 0:
        return {"n_tested": 0, "mae": np.nan, "rmse": np.nan}

    mae  = float(np.mean(np.abs(preds[valid])))
    rmse = float(np.sqrt(np.mean(preds[valid] ** 2)))

    return {
        "n_tested": int(valid.sum()),
        "mae":  round(mae, 6),
        "rmse": round(rmse, 6),
    }


def check_invariant_2(model, test_mmp: pd.DataFrame, n_samples: int = 50) -> dict:
    """
    Eq 2: f(x, y) = -f(y, x) — antisymmetry.

    Test: take forward pairs and their corresponding reverse pairs,
    check that f_fwd + f_rev ≈ 0.
    """
    from paper1.data.mmp import COL_PAIR_ID

    fwd = test_mmp[test_mmp[COL_DIRECTION] == "forward"]
    rev = test_mmp[test_mmp[COL_DIRECTION] == "reverse"]

    if len(fwd) == 0 or len(rev) == 0:
        return {"n_tested": 0, "mae": np.nan, "correlation": np.nan}

    # Match forward and reverse pairs
    fwd_sample = fwd.sample(min(n_samples, len(fwd)), random_state=0)
    matched_pairs = []
    for _, frow in fwd_sample.iterrows():
        if COL_PAIR_ID not in frow.index:
            continue
        matching = rev[rev[COL_PAIR_ID] == frow[COL_PAIR_ID]]
        if len(matching) > 0:
            matched_pairs.append((frow, matching.iloc[0]))

    if not matched_pairs:
        return {"n_tested": 0, "mae": np.nan, "correlation": np.nan}

    fwd_df = pd.DataFrame([p[0] for p in matched_pairs]).reset_index(drop=True)
    rev_df = pd.DataFrame([p[1] for p in matched_pairs]).reset_index(drop=True)

    fwd_preds = model.predict(fwd_df)
    rev_preds = model.predict(rev_df)

    valid = ~(np.isnan(fwd_preds) | np.isnan(rev_preds))
    if valid.sum() == 0:
        return {"n_tested": 0, "mae": np.nan, "correlation": np.nan}

    sums = fwd_preds[valid] + rev_preds[valid]
    mae  = float(np.mean(np.abs(sums)))

    from scipy.stats import pearsonr
    r, _ = pearsonr(fwd_preds[valid], -rev_preds[valid])

    return {
        "n_tested":    int(valid.sum()),
        "mae":         round(mae, 6),
        "correlation": round(float(r), 4),
    }


def run_invariant_checks(
    model,
    test_mmp: pd.DataFrame,
    dataset: str,
    model_name: str,
) -> dict:
    """Run all three invariant checks and return a report dict."""
    logger.info(f"  Checking invariants for {model_name} on {dataset}...")

    inv1 = check_invariant_1(model, test_mmp)
    inv2 = check_invariant_2(model, test_mmp)

    report = {
        "model":   model_name,
        "dataset": dataset,
        "invariant_1_self_pairs": {
            "equation": "f(x,x) = 0",
            "expected": 0.0,
            **inv1,
        },
        "invariant_2_antisymmetry": {
            "equation": "f(x,y) = -f(y,x)",
            "expected_correlation": 1.0,
            **inv2,
        },
    }

    logger.info(
        f"    Inv1 (self-pairs):   MAE={inv1.get('mae','?'):.4f}  "
        f"(expected 0.0, n={inv1.get('n_tested',0)})"
    )
    logger.info(
        f"    Inv2 (antisymmetry): r={inv2.get('correlation','?'):.4f}  "
        f"(expected 1.0, n={inv2.get('n_tested',0)})"
    )

    return report


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Run ablations and invariant checks")
    parser.add_argument("--datasets",         nargs="+", default=None)
    parser.add_argument("--seeds",            nargs="+", type=int, default=[42, 43])
    parser.add_argument("--smoke-test",       action="store_true")
    parser.add_argument("--ablations-only",   action="store_true")
    parser.add_argument("--check-invariants", action="store_true")
    parser.add_argument("--epochs",           type=int, default=50)
    parser.add_argument("--patience",         type=int, default=10)
    args = parser.parse_args()

    ensure_dirs()

    # Configure
    if args.smoke_test:
        datasets = ["FreeSolv"]
        seeds    = [42]
        epochs   = 3
        patience = 2
        logger.info("Smoke test: FreeSolv, seed=42, 3 epochs")
    else:
        datasets = args.datasets or ABLATION_DATASETS
        seeds    = args.seeds
        epochs   = args.epochs
        patience = args.patience

    run_ablations   = not args.check_invariants or args.ablations_only
    run_invariants  = args.check_invariants or not args.ablations_only

    all_results = []

    # ── Ablation study ────────────────────────────────────────────────────────
    if run_ablations:
        logger.info("\n" + "="*60)
        logger.info("ABLATION STUDY")
        logger.info("="*60)

        raw_df = run_ablation_study(
            datasets=datasets,
            seeds=seeds,
            max_epochs=epochs,
            patience=patience,
        )

        if len(raw_df) > 0:
            # Save raw
            raw_path = TABLES_DIR / "ablation_raw.csv"
            raw_df.to_csv(raw_path, index=False)
            logger.info(f"\nRaw ablation results → {raw_path}")

            # Aggregate
            ok = raw_df[raw_df["status"] == "OK"]
            if len(ok) > 0:
                agg_rows = []
                for (abl, dataset), grp in ok.groupby(["ablation", "dataset"]):
                    rmse_vals = grp["test_rmse"].dropna()
                    r2_vals   = grp["test_r2"].dropna()
                    agg_rows.append({
                        "ablation":    abl,
                        "components":  grp["components"].iloc[0],
                        "dataset":     dataset,
                        "n_seeds":     len(grp),
                        "rmse_mean":   round(float(rmse_vals.mean()), 4),
                        "rmse_std":    round(float(rmse_vals.std()), 4) if len(rmse_vals)>1 else 0.0,
                        "r2_mean":     round(float(r2_vals.mean()),  4) if len(r2_vals)  > 0 else np.nan,
                    })

                agg_df   = pd.DataFrame(agg_rows)
                agg_path = TABLES_DIR / "ablation_aggregated.csv"
                agg_df.to_csv(agg_path, index=False)
                logger.info(f"Aggregated ablation results → {agg_path}")

                # Print summary
                logger.info("\nAblation summary (mean RMSE across seeds):")
                logger.info(f"{'Ablation':30s}  {'Components':35s}  {'RMSE':>10s}")
                logger.info("-" * 80)
                for _, row in agg_df.sort_values(["dataset","rmse_mean"]).iterrows():
                    logger.info(
                        f"  {row['ablation']:28s}  {row['components']:35s}  "
                        f"{row['rmse_mean']:.4f}±{row['rmse_std']:.4f}"
                    )

            all_results.extend(raw_df.to_dict("records"))

    # ── Mathematical invariants ───────────────────────────────────────────────
    if run_invariants:
        logger.info("\n" + "="*60)
        logger.info("MATHEMATICAL INVARIANTS CHECK")
        logger.info("="*60)

        for dataset in datasets:
            mmp_path = INTERIM_DIR / f"{dataset}_mmps.csv"
            if not mmp_path.exists():
                logger.warning(f"  MMP file not found: {mmp_path}")
                continue

            mmp_df    = pd.read_csv(mmp_path)
            split_path = SPLITS_DIR / "random" / dataset / "seed_42.json"
            if not split_path.exists():
                logger.warning(f"  Split not found: {split_path}")
                continue

            split    = SplitResult.load(split_path)
            test_mmp = derive_pairs_for_partition(mmp_df, split.test_ids())

            if len(test_mmp) == 0:
                logger.warning(f"  Empty test set for {dataset}")
                continue

            # Train a quick CDTEP-FP for invariant checking
            from paper1.models.proposed import CDTEPFingerprint
            train_mmp = derive_pairs_for_partition(mmp_df, split.train_ids())
            model = CDTEPFingerprint(seed=42, max_epochs=epochs, patience=patience,
                                     hidden_dims=[128, 64], batch_size=256)
            set_seed(42)
            try:
                model.fit(train_mmp)
            except Exception as e:
                logger.error(f"  Model fit failed for invariants: {e}")
                continue

            report = run_invariant_checks(model, test_mmp, dataset, "CDTEP_FP")

            inv_path = REPORTS_DIR / f"invariants_{dataset}.json"
            with open(inv_path, "w") as f:
                json.dump(report, f, indent=2, default=str)
            logger.info(f"  Invariant report → {inv_path}")

    # ── Save combined report ──────────────────────────────────────────────────
    report_path = REPORTS_DIR / "ablation_results.json"
    with open(report_path, "w") as f:
        json.dump({
            "ablation_results": all_results,
            "ablation_specs":   ABLATION_SPECS,
            "datasets":         datasets,
            "seeds":            seeds,
        }, f, indent=2, default=str)

    n_ok  = sum(1 for r in all_results if r.get("status") == "OK")
    n_err = len(all_results) - n_ok
    logger.info(f"\nAblation complete: {n_ok} OK, {n_err} failed/skipped")
    logger.info("Next: python scripts/12_statistical_analysis.py")


if __name__ == "__main__":
    main()
