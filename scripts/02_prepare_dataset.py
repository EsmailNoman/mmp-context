#!/usr/bin/env python3
"""
Script 02: Prepare datasets (standardize + deduplicate + validate).

Reads raw CSVs from data/raw/, applies the standardization pipeline,
removes duplicates, validates the result, and writes processed CSVs
to data/processed/.

Also writes a JSON report to outputs/reports/preparation_report.json.

Usage:
    python scripts/02_prepare_dataset.py
    python scripts/02_prepare_dataset.py --datasets FreeSolv Sol
    python scripts/02_prepare_dataset.py --smoke-test

Output:
    data/processed/{DatasetName}.csv   (one per dataset)
    outputs/reports/preparation_report.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from paper1.utils import (
    RAW_DIR, PROCESSED_DIR, REPORTS_DIR,
    ensure_dirs, get_logger, load_yaml, CONFIGS_DIR,
)
from paper1.data import (
    load_raw_dataset, save_processed_dataset,
    standardize_dataset, log_standardization_summary,
    StandardizationConfig,
    deduplicate_dataset,
    validate_processed_dataset,
)

logger = get_logger(__name__)

ALL_DATASETS = [
    "FUBrain", "RenClear", "FreeSolv", "MicroClear",
    "HemoTox", "HepClear", "Caco2", "Sol", "VDss", "HalfLife",
]


def prepare_one_dataset(name: str, std_cfg: StandardizationConfig) -> dict:
    """Run the full preparation pipeline for one dataset. Returns a report dict."""
    logger.info(f"\n{'='*50}")
    logger.info(f"Processing: {name}")
    logger.info(f"{'='*50}")

    # ── Load ──────────────────────────────────────────────────────────────────
    raw_path = RAW_DIR / f"{name}.csv"
    df_raw = load_raw_dataset(raw_path, dataset_name=name)
    logger.info(f"  Loaded: {len(df_raw)} rows")

    # ── Standardize ───────────────────────────────────────────────────────────
    df_kept, df_removed = standardize_dataset(df_raw, cfg=std_cfg)
    std_summary = log_standardization_summary(df_kept, df_removed, name)
    logger.info(f"  After standardization: {len(df_kept)} kept, {len(df_removed)} removed")

    # ── Deduplicate ────────────────────────────────────────────────────────────
    df_deduped, df_dups = deduplicate_dataset(df_kept, conflict_strategy="median")
    logger.info(f"  After deduplication:   {len(df_deduped)} unique molecules")

    # ── Validate ──────────────────────────────────────────────────────────────
    val_result = validate_processed_dataset(df_deduped, name)
    if not val_result["passed"]:
        logger.error(f"  VALIDATION FAILED for {name}!")
        for err in val_result["errors"]:
            logger.error(f"    {err}")
        # Do NOT save a failed dataset
        return {
            "dataset": name,
            "status": "FAILED",
            "standardization": std_summary,
            "n_duplicates_removed": len(df_dups),
            "validation": val_result,
        }

    # ── Save ──────────────────────────────────────────────────────────────────
    out_path = PROCESSED_DIR / f"{name}.csv"
    save_processed_dataset(df_deduped, out_path)
    logger.info(f"  Saved to: {out_path}")

    return {
        "dataset": name,
        "status": "OK",
        "n_input": len(df_raw),
        "n_after_standardization": len(df_kept),
        "n_removed_by_standardization": len(df_removed),
        "n_duplicates_removed": len(df_dups),
        "n_final": len(df_deduped),
        "standardization": std_summary,
        "validation": val_result,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare datasets")
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    ensure_dirs()

    datasets = ["FreeSolv"] if args.smoke_test else (args.datasets or ALL_DATASETS)
    if args.smoke_test:
        logger.info("Smoke test mode: processing FreeSolv only")

    # Load standardization config
    data_cfg = load_yaml(CONFIGS_DIR / "data.yaml")
    std_cfg_dict = data_cfg.get("standardization", {})
    std_cfg = StandardizationConfig(
        canonicalize=std_cfg_dict.get("canonicalize", True),
        remove_salts=std_cfg_dict.get("remove_salts", True),
        min_heavy_atoms=std_cfg_dict.get("min_heavy_atoms", 3),
        max_heavy_atoms=std_cfg_dict.get("max_heavy_atoms", 100),
        allowed_elements=set(std_cfg_dict.get("allowed_elements", [])) or None,
    )

    reports = []
    all_ok = True

    for name in datasets:
        try:
            report = prepare_one_dataset(name, std_cfg)
        except FileNotFoundError as e:
            logger.error(f"{name}: {e}")
            report = {"dataset": name, "status": "FILE_NOT_FOUND", "error": str(e)}
        except Exception as e:
            logger.error(f"{name}: Unexpected error — {e}", exc_info=True)
            report = {"dataset": name, "status": "ERROR", "error": str(e)}

        reports.append(report)
        if report.get("status") != "OK":
            all_ok = False

    # ── Save report ────────────────────────────────────────────────────────────
    report_path = REPORTS_DIR / "preparation_report.json"
    with open(report_path, "w") as f:
        json.dump(reports, f, indent=2, default=str)
    logger.info(f"\nReport saved to: {report_path}")

    # ── Summary ───────────────────────────────────────────────────────────────
    n_ok   = sum(1 for r in reports if r.get("status") == "OK")
    n_fail = len(reports) - n_ok
    logger.info(f"\nSummary: {n_ok} OK, {n_fail} FAILED")

    for r in reports:
        status = r.get("status", "?")
        n_final = r.get("n_final", "?")
        logger.info(f"  {r['dataset']:12s}: {status:15s}  ({n_final} molecules)")

    if not all_ok:
        logger.error("\nSome datasets failed. Check the report and fix errors.")
        sys.exit(1)
    else:
        logger.info("\nAll datasets prepared successfully.")
        logger.info("Next step: python scripts/03_extract_mmps.py")


if __name__ == "__main__":
    main()
