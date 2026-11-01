#!/usr/bin/env python3
"""
Script 01: Validate raw data files.

Checks that all expected dataset files exist, have the correct columns,
contain valid SMILES, and have no unexpected missing values.

Usage:
    python scripts/01_validate_data.py
    python scripts/01_validate_data.py --datasets FreeSolv Sol
    python scripts/01_validate_data.py --smoke-test

Output:
    outputs/reports/data_validation.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional

# ── Make src importable ───────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from paper1.utils import (
    RAW_DIR, REPORTS_DIR, CONFIGS_DIR, ensure_dirs,
    get_logger, load_yaml,
)

logger = get_logger(__name__)

EXPECTED_COLUMNS = {"SMILES", "Y"}

EXPECTED_DATASETS = [
    "FUBrain", "RenClear", "FreeSolv", "MicroClear",
    "HemoTox", "HepClear", "Caco2", "Sol", "VDss", "HalfLife",
]

# Approximate molecule counts from the DeepDelta paper (±5 tolerance)
EXPECTED_COUNTS = {
    "FUBrain": 253, "RenClear": 636, "FreeSolv": 642,
    "MicroClear": 731, "HemoTox": 828, "HepClear": 881,
    "Caco2": 910, "Sol": 1128, "VDss": 1130, "HalfLife": 1321,
}
COUNT_TOLERANCE = 10  # allow ±10 from expected count


def validate_dataset(name: str, path: Path) -> Dict:
    """
    Validate a single dataset CSV file.

    Returns a dict with:
        ok: bool
        errors: list of error messages
        warnings: list of warning messages
        stats: dict of statistics
    """
    errors: List[str] = []
    warnings: List[str] = []
    stats: Dict = {}

    # ── File existence ────────────────────────────────────────────────────────
    if not path.exists():
        return {
            "ok": False,
            "errors": [f"File not found: {path}"],
            "warnings": [],
            "stats": {},
        }

    # ── Import pandas here (not at module level) so script fails clearly ──────
    try:
        import pandas as pd
    except ImportError:
        return {
            "ok": False,
            "errors": ["pandas not installed. Run: pip install pandas"],
            "warnings": [],
            "stats": {},
        }

    # ── Load CSV ──────────────────────────────────────────────────────────────
    try:
        df = pd.read_csv(path)
    except Exception as e:
        return {
            "ok": False,
            "errors": [f"Cannot read CSV: {e}"],
            "warnings": [],
            "stats": {},
        }

    stats["n_rows"] = len(df)
    stats["columns"] = list(df.columns)

    # ── Column check ──────────────────────────────────────────────────────────
    missing_cols = EXPECTED_COLUMNS - set(df.columns)
    if missing_cols:
        errors.append(f"Missing columns: {missing_cols}")
        return {"ok": False, "errors": errors, "warnings": warnings, "stats": stats}

    # ── Missing value check ───────────────────────────────────────────────────
    n_missing_smiles = df["SMILES"].isna().sum()
    n_missing_y = df["Y"].isna().sum()
    if n_missing_smiles > 0:
        errors.append(f"{n_missing_smiles} rows with missing SMILES")
    if n_missing_y > 0:
        warnings.append(f"{n_missing_y} rows with missing Y values (will be filtered)")

    stats["n_missing_smiles"] = int(n_missing_smiles)
    stats["n_missing_y"] = int(n_missing_y)

    # ── SMILES validity check (sample up to 50 for speed) ────────────────────
    try:
        from rdkit import Chem
        from rdkit import RDLogger
        RDLogger.DisableLog("rdApp.*")

        sample = df["SMILES"].dropna().sample(
            min(50, len(df)), random_state=42
        )
        n_invalid = sum(
            1 for smi in sample if Chem.MolFromSmiles(str(smi)) is None
        )
        if n_invalid > 0:
            warnings.append(
                f"{n_invalid}/{len(sample)} sampled SMILES are invalid "
                "(will be filtered during preprocessing)"
            )
        stats["n_invalid_smiles_in_sample"] = int(n_invalid)
    except ImportError:
        warnings.append("RDKit not installed — cannot validate SMILES")

    # ── Row count check ───────────────────────────────────────────────────────
    if name in EXPECTED_COUNTS:
        expected = EXPECTED_COUNTS[name]
        actual = len(df)
        if abs(actual - expected) > COUNT_TOLERANCE:
            warnings.append(
                f"Unexpected row count: got {actual}, expected ~{expected} "
                f"(tolerance ±{COUNT_TOLERANCE})"
            )
        stats["expected_n_rows"] = expected

    # ── Property statistics ───────────────────────────────────────────────────
    y_clean = df["Y"].dropna()
    stats["y_min"] = float(y_clean.min())
    stats["y_max"] = float(y_clean.max())
    stats["y_mean"] = float(y_clean.mean())
    stats["y_std"] = float(y_clean.std())

    # ── Duplicate SMILES ──────────────────────────────────────────────────────
    n_dup = df["SMILES"].duplicated().sum()
    if n_dup > 0:
        warnings.append(f"{n_dup} duplicate SMILES detected (will be deduplicated)")
    stats["n_duplicate_smiles"] = int(n_dup)

    ok = len(errors) == 0
    return {"ok": ok, "errors": errors, "warnings": warnings, "stats": stats}


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate raw data files")
    parser.add_argument(
        "--datasets", nargs="+", default=None,
        help="Datasets to validate (default: all)"
    )
    parser.add_argument(
        "--smoke-test", action="store_true",
        help="Only validate FreeSolv (fast check)"
    )
    args = parser.parse_args()

    ensure_dirs()

    if args.smoke_test:
        datasets = ["FreeSolv"]
        logger.info("Smoke test mode: validating FreeSolv only")
    elif args.datasets:
        datasets = args.datasets
    else:
        datasets = EXPECTED_DATASETS

    results: Dict = {}
    all_ok = True

    logger.info(f"Validating {len(datasets)} dataset(s)...")

    for name in datasets:
        path = RAW_DIR / f"{name}.csv"
        logger.info(f"  Checking {name} ({path})...")
        result = validate_dataset(name, path)
        results[name] = result

        status = "OK" if result["ok"] else "FAIL"
        logger.info(f"    [{status}] {name}")

        for err in result["errors"]:
            logger.error(f"      ERROR: {err}")
        for warn in result["warnings"]:
            logger.warning(f"      WARN:  {warn}")
        if result["stats"]:
            logger.info(f"      Rows: {result['stats'].get('n_rows', '?')}")

        if not result["ok"]:
            all_ok = False

    # ── Save report ───────────────────────────────────────────────────────────
    report_path = REPORTS_DIR / "data_validation.json"
    with open(report_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"\nReport saved to: {report_path}")

    # ── Summary ───────────────────────────────────────────────────────────────
    n_ok = sum(1 for r in results.values() if r["ok"])
    n_fail = len(results) - n_ok
    logger.info(f"\nSummary: {n_ok} OK, {n_fail} FAILED")

    if not all_ok:
        logger.error(
            "\nSome datasets failed validation.\n"
            "Download missing files using instructions in data/README.md\n"
            "Then re-run: python scripts/01_validate_data.py"
        )
        sys.exit(1)
    else:
        logger.info("\nAll datasets validated successfully.")
        logger.info("Next step: python scripts/02_prepare_dataset.py")


if __name__ == "__main__":
    main()
