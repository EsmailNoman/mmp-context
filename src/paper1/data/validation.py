"""
Validation checks run after standardization and deduplication.

These checks catch any pipeline errors before MMP extraction.
Every check either passes silently or raises ValueError / logs a warning.
"""

from __future__ import annotations

import logging
from typing import Dict, List

import numpy as np
import pandas as pd

from .io import COL_MOL_ID, COL_SMILES, COL_PROPERTY, COL_DATASET
from .standardization import COL_CANON_SMILES

logger = logging.getLogger(__name__)


def validate_processed_dataset(df: pd.DataFrame, dataset_name: str) -> Dict:
    """
    Run all validation checks on a processed (standardized, deduplicated) DataFrame.

    Returns a dict with:
        passed: bool
        checks: list of check results
        warnings: list of warning messages
        errors: list of error messages

    Does NOT raise — the caller decides whether to abort.
    """
    checks: List[Dict] = []
    warnings: List[str] = []
    errors: List[str] = []

    def record(name: str, ok: bool, msg: str = "") -> None:
        checks.append({"name": name, "ok": ok, "message": msg})
        if not ok:
            errors.append(f"{name}: {msg}")

    # ── 1. Required columns ───────────────────────────────────────────────────
    required = {COL_MOL_ID, COL_SMILES, COL_PROPERTY, COL_DATASET, COL_CANON_SMILES}
    missing_cols = required - set(df.columns)
    record(
        "required_columns",
        len(missing_cols) == 0,
        f"Missing: {missing_cols}" if missing_cols else "OK",
    )
    if missing_cols:
        return {"passed": False, "checks": checks, "warnings": warnings, "errors": errors}

    # ── 2. No missing canonical SMILES ────────────────────────────────────────
    n_missing = df[COL_CANON_SMILES].isna().sum()
    record(
        "no_missing_canon_smiles",
        n_missing == 0,
        f"{n_missing} rows have missing canon_smiles" if n_missing else "OK",
    )

    # ── 3. No missing property values ─────────────────────────────────────────
    n_missing_prop = df[COL_PROPERTY].isna().sum()
    record(
        "no_missing_property",
        n_missing_prop == 0,
        f"{n_missing_prop} rows have missing property" if n_missing_prop else "OK",
    )

    # ── 4. Unique canonical SMILES ────────────────────────────────────────────
    n_dup = df[COL_CANON_SMILES].duplicated().sum()
    record(
        "unique_canon_smiles",
        n_dup == 0,
        f"{n_dup} duplicate canonical SMILES remain" if n_dup else "OK",
    )

    # ── 5. Unique mol_ids ─────────────────────────────────────────────────────
    n_dup_ids = df[COL_MOL_ID].duplicated().sum()
    record(
        "unique_mol_ids",
        n_dup_ids == 0,
        f"{n_dup_ids} duplicate mol_ids" if n_dup_ids else "OK",
    )

    # ── 6. mol_id is sequential 0-based ──────────────────────────────────────
    expected_ids = list(range(len(df)))
    actual_ids   = sorted(df[COL_MOL_ID].tolist())
    record(
        "sequential_mol_ids",
        actual_ids == expected_ids,
        "mol_ids are not sequential 0-based" if actual_ids != expected_ids else "OK",
    )

    # ── 7. Minimum dataset size ───────────────────────────────────────────────
    min_size = 50
    record(
        "minimum_size",
        len(df) >= min_size,
        f"Only {len(df)} molecules (minimum {min_size})" if len(df) < min_size else "OK",
    )

    # ── 8. Property is finite ─────────────────────────────────────────────────
    n_inf = np.isinf(df[COL_PROPERTY].dropna()).sum()
    record(
        "no_infinite_property",
        n_inf == 0,
        f"{n_inf} infinite property values" if n_inf else "OK",
    )

    # ── 9. All canon SMILES parse correctly with RDKit ────────────────────────
    try:
        from rdkit import Chem
        from rdkit import RDLogger
        RDLogger.DisableLog("rdApp.*")
        n_invalid = sum(
            1 for smi in df[COL_CANON_SMILES].dropna()
            if Chem.MolFromSmiles(str(smi)) is None
        )
        record(
            "canon_smiles_parseable",
            n_invalid == 0,
            f"{n_invalid} canonical SMILES cannot be parsed" if n_invalid else "OK",
        )
    except ImportError:
        warnings.append("RDKit not available — skipping SMILES re-validation")

    # ── 10. Dataset label consistency ─────────────────────────────────────────
    unique_datasets = df[COL_DATASET].unique()
    record(
        "single_dataset_label",
        len(unique_datasets) == 1,
        f"Multiple dataset labels: {unique_datasets}" if len(unique_datasets) != 1 else "OK",
    )

    passed = all(c["ok"] for c in checks)

    if passed:
        logger.info(f"{dataset_name}: all validation checks passed ({len(df)} molecules)")
    else:
        logger.error(f"{dataset_name}: {len(errors)} validation check(s) FAILED")
        for e in errors:
            logger.error(f"  {e}")

    return {
        "passed": passed,
        "n_molecules": len(df),
        "checks": checks,
        "warnings": warnings,
        "errors": errors,
    }
