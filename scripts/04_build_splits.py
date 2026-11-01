#!/usr/bin/env python3
"""
Script 04: Build and validate all data splits.

For each dataset and each split type, this script:
    1. Loads the processed molecule DataFrame.
    2. Loads the MMP DataFrame.
    3. Generates the requested split(s).
    4. Runs the full leakage audit.
    5. Saves split files to data/splits/.
    6. Saves the leakage audit report to outputs/reports/.

Usage:
    python scripts/04_build_splits.py
    python scripts/04_build_splits.py --datasets FreeSolv --splits random scaffold
    python scripts/04_build_splits.py --smoke-test

Output:
    data/splits/random/{dataset}/seed_{seed}.json
    data/splits/scaffold/{dataset}/seed_{seed}.json
    data/splits/transformation/{dataset}/seed_{seed}.json
    data/splits/low_data/{dataset}/seed_{seed}_frac_{frac}.json
    outputs/reports/leakage_audit_{dataset}_{split_type}_seed{seed}.json
    outputs/reports/split_summary.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from paper1.utils import (
    PROCESSED_DIR, INTERIM_DIR, SPLITS_DIR, REPORTS_DIR,
    ensure_dirs, get_logger, load_yaml, CONFIGS_DIR,
)
from paper1.data import load_processed_dataset
from paper1.data.mmp import COL_DIRECTION
from paper1.splits import (
    random_split, scaffold_split, transformation_split,
    split_rare_transformations, build_all_low_data_splits,
    run_full_leakage_audit, verify_scaffold_separation,
    verify_transformation_separation, get_transformation_ood_partitions,
    DEFAULT_FRACTIONS, TRAIN, VAL, TEST,
)

logger = get_logger(__name__)

ALL_DATASETS = [
    "FUBrain", "RenClear", "FreeSolv", "MicroClear",
    "HemoTox", "HepClear", "Caco2", "Sol", "VDss", "HalfLife",
]
ALL_SPLIT_TYPES = ["random", "scaffold", "transformation", "low_data"]
SEEDS = [42, 43, 44, 45, 46]


def load_mmp_df(dataset: str):
    """Load the MMP DataFrame for a dataset."""
    import pandas as pd
    path = INTERIM_DIR / f"{dataset}_mmps.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"MMP file not found: {path}\n"
            "Run: python scripts/03_extract_mmps.py"
        )
    return pd.read_csv(path)


def build_random_splits(
    dataset: str,
    mol_df,
    mmp_df,
    seeds: list,
    cfg: dict,
) -> list:
    """Build random splits for all seeds."""
    reports = []
    split_dir = SPLITS_DIR / "random" / dataset
    split_dir.mkdir(parents=True, exist_ok=True)

    train_frac = cfg.get("train_frac", 0.8)
    val_frac   = cfg.get("val_frac", 0.1)
    test_frac  = cfg.get("test_frac", 0.1)

    for seed in seeds:
        logger.info(f"  Random split seed={seed}...")
        split = random_split(
            mol_df,
            train_frac=train_frac,
            val_frac=val_frac,
            test_frac=test_frac,
            seed=seed,
        )

        # Leakage audit
        audit = run_full_leakage_audit(
            mol_df=mol_df, mmp_df=mmp_df,
            split=split, split_name=f"random_{dataset}_seed{seed}",
        )

        # Save split
        split_path = split_dir / f"seed_{seed}.json"
        split.save(split_path)

        # Save audit
        audit_path = REPORTS_DIR / f"leakage_random_{dataset}_seed{seed}.json"
        with open(audit_path, "w") as f:
            json.dump(audit, f, indent=2, default=str)

        reports.append({
            "dataset": dataset, "split_type": "random", "seed": seed,
            "status": "OK", "sizes": split.summary(), "audit_passed": audit["all_passed"],
        })

    return reports


def build_scaffold_splits(
    dataset: str,
    mol_df,
    mmp_df,
    seeds: list,
    cfg: dict,
) -> list:
    """Build scaffold-OOD splits for all seeds."""
    reports = []
    split_dir = SPLITS_DIR / "scaffold" / dataset
    split_dir.mkdir(parents=True, exist_ok=True)

    for seed in seeds:
        logger.info(f"  Scaffold split seed={seed}...")
        split = scaffold_split(
            mol_df,
            train_frac=cfg.get("train_frac", 0.8),
            val_frac=cfg.get("val_frac", 0.1),
            test_frac=cfg.get("test_frac", 0.1),
            seed=seed,
        )

        # Verify scaffold separation
        sep = verify_scaffold_separation(mol_df, split)
        if not sep["ok"]:
            logger.error(
                f"  Scaffold separation FAILED: "
                f"{sep['n_overlapping_scaffolds']} overlapping scaffolds"
            )

        # Leakage audit
        audit = run_full_leakage_audit(
            mol_df=mol_df, mmp_df=mmp_df,
            split=split, split_name=f"scaffold_{dataset}_seed{seed}",
        )
        audit["scaffold_separation"] = sep

        # Save
        split.save(split_dir / f"seed_{seed}.json")
        audit_path = REPORTS_DIR / f"leakage_scaffold_{dataset}_seed{seed}.json"
        with open(audit_path, "w") as f:
            json.dump(audit, f, indent=2, default=str)

        reports.append({
            "dataset": dataset, "split_type": "scaffold", "seed": seed,
            "status": "OK", "sizes": split.summary(),
            "scaffold_separation_ok": sep["ok"],
            "n_test_scaffolds": sep["n_test_scaffolds"],
        })

    return reports


def build_transformation_splits(
    dataset: str,
    mol_df,
    mmp_df,
    seeds: list,
    cfg: dict,
) -> list:
    """Build transformation-OOD splits for all seeds."""
    reports = []
    split_dir = SPLITS_DIR / "transformation" / dataset
    split_dir.mkdir(parents=True, exist_ok=True)

    # Base molecule split (random) for molecule-level containment
    base_mol_split = random_split(mol_df, seed=seeds[0])
    fwd_mmp = mmp_df[mmp_df[COL_DIRECTION] == "forward"]

    for seed in seeds:
        logger.info(f"  Transformation split seed={seed}...")
        transform_partition, t_meta = transformation_split(
            fwd_mmp,
            test_frac=cfg.get("test_frac", 0.2),
            val_frac=cfg.get("val_frac", 0.1),
            seed=seed,
            min_train_examples=cfg.get("min_train_examples", 5),
        )

        # Get filtered MMPs per partition
        partition_mmps = get_transformation_ood_partitions(
            mmp_df, base_mol_split, transform_partition
        )

        # Verify separation
        sep = verify_transformation_separation(
            partition_mmps[TRAIN], partition_mmps[TEST]
        )
        if not sep["ok"]:
            logger.error("  Transformation separation FAILED!")

        # Save transform partition as JSON (not a SplitResult — different structure)
        out = {
            "split_type": "transformation",
            "seed": seed,
            "metadata": t_meta,
            "transform_ids": {
                k: sorted(list(v)) for k, v in transform_partition.items()
            },
            "base_mol_split_seed": seeds[0],
            "separation_check": sep,
        }
        with open(split_dir / f"seed_{seed}.json", "w") as f:
            json.dump(out, f, indent=2)

        reports.append({
            "dataset": dataset, "split_type": "transformation", "seed": seed,
            "status": "OK",
            "n_transforms": t_meta["n_transforms_total"],
            "n_test_transforms": t_meta["n_transforms_test"],
            "separation_ok": sep["ok"],
            "n_pairs_per_partition": {
                k: len(v) for k, v in partition_mmps.items()
            },
        })

    return reports


def build_low_data_splits(
    dataset: str,
    mol_df,
    mmp_df,
    seeds: list,
    cfg: dict,
) -> list:
    """Build low-data splits for all seeds and fractions."""
    reports = []
    split_dir = SPLITS_DIR / "low_data" / dataset
    split_dir.mkdir(parents=True, exist_ok=True)

    fractions = cfg.get("fractions", DEFAULT_FRACTIONS)

    for seed in seeds:
        base = random_split(mol_df, seed=seed)
        low_splits = build_all_low_data_splits(base, fractions=fractions, seed=seed)

        for frac, split in low_splits.items():
            frac_str = f"{frac:.2f}".replace(".", "p")
            split_path = split_dir / f"seed_{seed}_frac_{frac_str}.json"
            split.save(split_path)

        reports.append({
            "dataset": dataset, "split_type": "low_data", "seed": seed,
            "status": "OK", "fractions": fractions,
            "n_train_per_frac": {
                frac: len(s.train_ids()) for frac, s in low_splits.items()
            },
        })

    return reports


def main() -> None:
    parser = argparse.ArgumentParser(description="Build data splits")
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument(
        "--splits", nargs="+", default=None,
        choices=["random", "scaffold", "transformation", "low_data"],
    )
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    ensure_dirs()

    datasets    = ["FreeSolv"] if args.smoke_test else (args.datasets or ALL_DATASETS)
    split_types = args.splits or ALL_SPLIT_TYPES
    seeds       = SEEDS[:1] if args.smoke_test else SEEDS

    # Load configs
    split_cfg = load_yaml(CONFIGS_DIR / "splits.yaml")
    all_reports = []

    for dataset in datasets:
        logger.info(f"\n{'='*55}")
        logger.info(f"Building splits for: {dataset}")
        logger.info(f"{'='*55}")

        try:
            mol_df = load_processed_dataset(PROCESSED_DIR / f"{dataset}.csv")
            mmp_df = load_mmp_df(dataset)
        except FileNotFoundError as e:
            logger.error(f"{dataset}: {e}")
            continue

        logger.info(f"  Molecules: {len(mol_df)}, MMPs: {len(mmp_df)}")

        for split_type in split_types:
            logger.info(f"\n  [{split_type.upper()}]")
            cfg = split_cfg.get(split_type, {})
            try:
                if split_type == "random":
                    reports = build_random_splits(dataset, mol_df, mmp_df, seeds, cfg)
                elif split_type == "scaffold":
                    reports = build_scaffold_splits(dataset, mol_df, mmp_df, seeds, cfg)
                elif split_type == "transformation":
                    reports = build_transformation_splits(dataset, mol_df, mmp_df, seeds, cfg)
                elif split_type == "low_data":
                    reports = build_low_data_splits(dataset, mol_df, mmp_df, seeds, cfg)
                else:
                    logger.warning(f"Unknown split type: {split_type}")
                    reports = []
                all_reports.extend(reports)
            except Exception as e:
                logger.error(f"  {split_type} FAILED: {e}", exc_info=True)
                all_reports.append({
                    "dataset": dataset, "split_type": split_type,
                    "status": "ERROR", "error": str(e),
                })

    # Save summary
    summary_path = REPORTS_DIR / "split_summary.json"
    with open(summary_path, "w") as f:
        json.dump(all_reports, f, indent=2, default=str)
    logger.info(f"\nSummary saved to: {summary_path}")

    n_ok  = sum(1 for r in all_reports if r.get("status") == "OK")
    n_err = len(all_reports) - n_ok
    logger.info(f"\nTotal: {n_ok} OK, {n_err} errors")
    logger.info("Next step: python scripts/05_train_baselines.py")

    if n_err > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
