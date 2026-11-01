#!/usr/bin/env python3
"""
Script 03: Extract Matched Molecular Pairs (MMPs) from processed datasets.

Reads standardized/deduplicated datasets from data/processed/,
extracts all valid MMPs using RDKit rdMMPA, adds transformation
frequencies, and saves results to data/interim/.

Also saves a summary report to outputs/reports/mmp_report.json.

Usage:
    python scripts/03_extract_mmps.py
    python scripts/03_extract_mmps.py --datasets FreeSolv Sol
    python scripts/03_extract_mmps.py --smoke-test

Output:
    data/interim/{DatasetName}_mmps.csv    (MMP table per dataset)
    outputs/reports/mmp_report.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from paper1.utils import (
    PROCESSED_DIR, INTERIM_DIR, REPORTS_DIR,
    ensure_dirs, get_logger, load_yaml, CONFIGS_DIR,
)
from paper1.data import (
    load_processed_dataset,
    extract_mmps_from_dataset, add_transformation_frequency,
    get_mmp_statistics, MMPConfig,
    save_processed_dataset,
)

logger = get_logger(__name__)

ALL_DATASETS = [
    "FUBrain", "RenClear", "FreeSolv", "MicroClear",
    "HemoTox", "HepClear", "Caco2", "Sol", "VDss", "HalfLife",
]


def extract_one_dataset(name: str, cfg: MMPConfig) -> dict:
    """Run MMP extraction for one dataset. Returns a summary dict."""
    logger.info(f"\n{'='*50}")
    logger.info(f"Extracting MMPs: {name}")
    logger.info(f"{'='*50}")

    # ── Load processed dataset ────────────────────────────────────────────────
    proc_path = PROCESSED_DIR / f"{name}.csv"
    df = load_processed_dataset(proc_path)
    logger.info(f"  Loaded: {len(df)} molecules")

    # ── Extract MMPs ──────────────────────────────────────────────────────────
    t0 = time.time()
    mmp_df = extract_mmps_from_dataset(df, cfg=cfg)
    elapsed = time.time() - t0

    if len(mmp_df) == 0:
        logger.warning(f"  No MMPs found for {name}!")
        return {
            "dataset": name,
            "status": "NO_MMPS",
            "n_molecules": len(df),
            "n_mmps": 0,
            "elapsed_seconds": round(elapsed, 1),
        }

    # ── Add transformation frequencies ────────────────────────────────────────
    mmp_df = add_transformation_frequency(mmp_df)

    # ── Save ──────────────────────────────────────────────────────────────────
    out_path = INTERIM_DIR / f"{name}_mmps.csv"
    save_processed_dataset(mmp_df, out_path)
    logger.info(f"  Saved {len(mmp_df)} MMP records to {out_path}")

    # ── Statistics ────────────────────────────────────────────────────────────
    stats = get_mmp_statistics(mmp_df, dataset_name=name)
    stats["elapsed_seconds"] = round(elapsed, 1)
    stats["status"] = "OK"
    stats["n_molecules"] = len(df)

    n_fwd = stats["n_forward"]
    n_transforms = stats["n_unique_transforms"]
    logger.info(
        f"  Done: {n_fwd} forward MMPs, "
        f"{n_transforms} unique transformations "
        f"({elapsed:.1f}s)"
    )

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract MMPs from processed datasets")
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--smoke-test", action="store_true",
                        help="Run only on FreeSolv (fastest dataset)")
    args = parser.parse_args()

    ensure_dirs()

    datasets = ["FreeSolv"] if args.smoke_test else (args.datasets or ALL_DATASETS)
    if args.smoke_test:
        logger.info("Smoke test mode: FreeSolv only")

    # Load MMP config from data.yaml
    data_cfg = load_yaml(CONFIGS_DIR / "data.yaml")
    mmp_cfg_dict = data_cfg.get("mmp", {})
    cfg = MMPConfig(
        max_heavy_atom_ratio=mmp_cfg_dict.get("max_heavy_atom_ratio", 0.33),
        max_variable_atoms=mmp_cfg_dict.get("max_variable_atoms", 13),
        min_context_atoms=mmp_cfg_dict.get("min_context_atoms", 5),
        include_both_directions=True,
    )
    logger.info(
        f"MMP config: max_ratio={cfg.max_heavy_atom_ratio}, "
        f"max_var={cfg.max_variable_atoms}, "
        f"min_ctx={cfg.min_context_atoms}"
    )

    reports = []
    all_ok = True

    for name in datasets:
        try:
            report = extract_one_dataset(name, cfg)
        except FileNotFoundError as e:
            logger.error(f"{name}: {e}")
            report = {"dataset": name, "status": "FILE_NOT_FOUND", "error": str(e)}
        except Exception as e:
            logger.error(f"{name}: Unexpected error — {e}", exc_info=True)
            report = {"dataset": name, "status": "ERROR", "error": str(e)}

        reports.append(report)
        if report.get("status") not in ("OK",):
            all_ok = False

    # ── Save report ────────────────────────────────────────────────────────────
    report_path = REPORTS_DIR / "mmp_report.json"
    with open(report_path, "w") as f:
        json.dump(reports, f, indent=2, default=str)
    logger.info(f"\nReport saved to: {report_path}")

    # ── Summary table ─────────────────────────────────────────────────────────
    logger.info(f"\n{'Dataset':12s}  {'Status':12s}  {'Mols':>6}  {'Fwd MMPs':>9}  {'Transforms':>11}  {'Time(s)':>8}")
    logger.info("-" * 70)
    for r in reports:
        logger.info(
            f"{r['dataset']:12s}  {r.get('status','?'):12s}  "
            f"{r.get('n_molecules','?'):>6}  "
            f"{r.get('n_forward','?'):>9}  "
            f"{r.get('n_unique_transforms','?'):>11}  "
            f"{r.get('elapsed_seconds','?'):>8}"
        )

    if not all_ok:
        logger.error("\nSome datasets failed MMP extraction.")
        sys.exit(1)
    else:
        logger.info("\nMMP extraction complete.")
        logger.info("Next step: python scripts/04_build_splits.py")


if __name__ == "__main__":
    main()
