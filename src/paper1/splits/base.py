"""
Base utilities for all split strategies.

Key design principle (docs/decision_log.md D007):
    ALL splits are performed at the MOLECULE level.
    MMP pairs are derived WITHIN each partition AFTER splitting.
    This prevents any molecule from appearing in both train and test pairs.

Leakage checks are mandatory before any model training.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

from paper1.data.io import COL_MOL_ID, COL_SMILES, COL_PROPERTY, COL_DATASET
from paper1.data.standardization import COL_CANON_SMILES
from paper1.data.mmp import (
    COL_MOL_ID_A, COL_MOL_ID_B, COL_PAIR_ID, COL_DIRECTION,
    COL_DELTA, COL_TRANSFORM_ID,
)

logger = logging.getLogger(__name__)

# ── Split partition labels ────────────────────────────────────────────────────
TRAIN = "train"
VAL   = "val"
TEST  = "test"
PARTITIONS = [TRAIN, VAL, TEST]


@dataclass
class SplitResult:
    """
    Result of a molecule-level split.

    Contains:
        mol_ids:  dict mapping partition name → list of mol_ids
        metadata: dict of split statistics and configuration
    """
    mol_ids:  Dict[str, List[int]]
    metadata: Dict = field(default_factory=dict)

    def train_ids(self) -> List[int]:
        return self.mol_ids[TRAIN]

    def val_ids(self) -> List[int]:
        return self.mol_ids[VAL]

    def test_ids(self) -> List[int]:
        return self.mol_ids[TEST]

    def all_ids(self) -> Set[int]:
        return set(
            self.mol_ids[TRAIN]
            + self.mol_ids[VAL]
            + self.mol_ids[TEST]
        )

    def to_dict(self) -> dict:
        return {
            "mol_ids": {k: sorted(v) for k, v in self.mol_ids.items()},
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "SplitResult":
        return cls(
            mol_ids={k: list(v) for k, v in d["mol_ids"].items()},
            metadata=d.get("metadata", {}),
        )

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: Path) -> "SplitResult":
        with open(path) as f:
            return cls.from_dict(json.load(f))

    def summary(self) -> dict:
        return {
            p: len(ids) for p, ids in self.mol_ids.items()
        }


def derive_pairs_for_partition(
    mmp_df: pd.DataFrame,
    mol_ids: List[int],
) -> pd.DataFrame:
    """
    Return only the MMP pairs where BOTH molecules are in mol_ids.

    This is the core anti-leakage operation: pairs that span partition
    boundaries are excluded entirely.

    Parameters
    ----------
    mmp_df:
        Full MMP DataFrame (all pairs from the dataset).
    mol_ids:
        Molecule IDs belonging to this partition.

    Returns
    -------
    Subset of mmp_df where both mol_id_a and mol_id_b are in mol_ids.
    """
    id_set = set(mol_ids)
    mask = (
        mmp_df[COL_MOL_ID_A].isin(id_set)
        & mmp_df[COL_MOL_ID_B].isin(id_set)
    )
    return mmp_df[mask].reset_index(drop=True)


def get_partition_mmp_dfs(
    mmp_df: pd.DataFrame,
    split: SplitResult,
) -> Dict[str, pd.DataFrame]:
    """
    Return {partition → mmp_df} for all three partitions.

    Enforces molecule-level containment: no pair crosses partition boundaries.
    """
    return {
        p: derive_pairs_for_partition(mmp_df, split.mol_ids[p])
        for p in PARTITIONS
    }


# ── Leakage audit ─────────────────────────────────────────────────────────────

@dataclass
class LeakageAuditResult:
    """Result of a leakage check."""
    passed: bool
    checks: List[dict] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)


def audit_molecule_leakage(split: SplitResult) -> LeakageAuditResult:
    """
    Check 1: No molecule appears in more than one partition.
    """
    errors = []
    warnings = []
    checks = []

    train_set = set(split.train_ids())
    val_set   = set(split.val_ids())
    test_set  = set(split.test_ids())

    train_val_overlap = train_set & val_set
    train_test_overlap = train_set & test_set
    val_test_overlap   = val_set & test_set

    for name, overlap in [
        ("train∩val",  train_val_overlap),
        ("train∩test", train_test_overlap),
        ("val∩test",   val_test_overlap),
    ]:
        ok = len(overlap) == 0
        msg = f"{len(overlap)} molecules overlap" if not ok else "OK"
        checks.append({"name": f"molecule_overlap_{name}", "ok": ok, "message": msg})
        if not ok:
            errors.append(f"Molecule leakage ({name}): {len(overlap)} overlapping mol_ids")

    passed = len(errors) == 0
    return LeakageAuditResult(passed=passed, checks=checks, errors=errors, warnings=warnings)


def audit_pair_leakage(
    train_mmp: pd.DataFrame,
    test_mmp: pd.DataFrame,
) -> LeakageAuditResult:
    """
    Check 2: No identical MMP pair in both train and test.
    Check 3: No reverse-direction pair in train when forward is in test.

    These checks confirm that derive_pairs_for_partition worked correctly.
    """
    errors = []
    warnings = []
    checks = []

    if len(train_mmp) == 0 or len(test_mmp) == 0:
        checks.append({
            "name": "pair_leakage",
            "ok": True,
            "message": "One partition is empty — no pairs to check"
        })
        return LeakageAuditResult(passed=True, checks=checks, errors=errors, warnings=warnings)

    # Check 2: exact pair overlap (same mol_id_a, mol_id_b, direction)
    train_pairs = set(
        zip(train_mmp[COL_MOL_ID_A], train_mmp[COL_MOL_ID_B], train_mmp[COL_DIRECTION])
    )
    test_pairs = set(
        zip(test_mmp[COL_MOL_ID_A], test_mmp[COL_MOL_ID_B], test_mmp[COL_DIRECTION])
    )
    exact_overlap = train_pairs & test_pairs
    ok2 = len(exact_overlap) == 0
    checks.append({
        "name": "exact_pair_overlap",
        "ok": ok2,
        "message": f"{len(exact_overlap)} identical pairs in train and test" if not ok2 else "OK",
    })
    if not ok2:
        errors.append(f"Pair leakage: {len(exact_overlap)} identical pairs in train and test")

    # Check 3: reverse-pair leakage
    # train has (A→B) and test has (B→A)
    train_fwd = {
        (r[COL_MOL_ID_A], r[COL_MOL_ID_B])
        for _, r in train_mmp[train_mmp[COL_DIRECTION] == "forward"].iterrows()
    }
    test_fwd = {
        (r[COL_MOL_ID_A], r[COL_MOL_ID_B])
        for _, r in test_mmp[test_mmp[COL_DIRECTION] == "forward"].iterrows()
    }
    # Reverse of a forward pair (a,b) is (b,a)
    reverse_overlap = {(a, b) for (a, b) in train_fwd if (b, a) in test_fwd}
    ok3 = len(reverse_overlap) == 0
    checks.append({
        "name": "reverse_pair_overlap",
        "ok": ok3,
        "message": f"{len(reverse_overlap)} reverse pairs span train/test" if not ok3 else "OK",
    })
    if not ok3:
        errors.append(
            f"Reverse-pair leakage: {len(reverse_overlap)} pairs appear as A→B in train "
            f"and B→A in test"
        )

    passed = len(errors) == 0
    return LeakageAuditResult(passed=passed, checks=checks, errors=errors, warnings=warnings)


def audit_molecule_identity(
    mol_df: pd.DataFrame,
    split: SplitResult,
) -> LeakageAuditResult:
    """
    Check 4: All mol_ids in the split exist in the molecule DataFrame.
    Check 5: All molecules in the DataFrame appear in exactly one partition.
    """
    errors = []
    warnings = []
    checks = []

    all_mol_ids  = set(mol_df[COL_MOL_ID].tolist())
    split_all    = split.all_ids()

    # Check 4: split references valid mol_ids
    invalid_in_split = split_all - all_mol_ids
    ok4 = len(invalid_in_split) == 0
    checks.append({
        "name": "split_references_valid_mol_ids",
        "ok": ok4,
        "message": f"{len(invalid_in_split)} unknown mol_ids in split" if not ok4 else "OK",
    })
    if not ok4:
        errors.append(f"Split references {len(invalid_in_split)} mol_ids not in dataset")

    # Check 5: all dataset molecules appear in split
    missing_from_split = all_mol_ids - split_all
    ok5 = len(missing_from_split) == 0
    if not ok5:
        warnings.append(
            f"{len(missing_from_split)} molecules in dataset are not in any split partition"
        )
    checks.append({
        "name": "all_molecules_in_split",
        "ok": ok5,
        "message": f"{len(missing_from_split)} molecules missing from split" if not ok5 else "OK",
    })

    passed = len(errors) == 0
    return LeakageAuditResult(passed=passed, checks=checks, errors=errors, warnings=warnings)


def run_full_leakage_audit(
    mol_df: pd.DataFrame,
    mmp_df: pd.DataFrame,
    split: SplitResult,
    split_name: str = "unknown",
) -> dict:
    """
    Run all leakage checks for a split.

    Returns a dict suitable for writing to outputs/reports/leakage_audit.json.
    Raises RuntimeError if any check FAILS (not just warns).
    """
    partition_mmps = get_partition_mmp_dfs(mmp_df, split)

    results = {}

    # Molecule-level leakage
    r1 = audit_molecule_leakage(split)
    results["molecule_leakage"] = {
        "passed": r1.passed, "errors": r1.errors,
        "warnings": r1.warnings, "checks": r1.checks,
    }

    # Pair leakage: train vs test
    r2 = audit_pair_leakage(partition_mmps[TRAIN], partition_mmps[TEST])
    results["pair_leakage_train_test"] = {
        "passed": r2.passed, "errors": r2.errors,
        "warnings": r2.warnings, "checks": r2.checks,
    }

    # Pair leakage: train vs val
    r3 = audit_pair_leakage(partition_mmps[TRAIN], partition_mmps[VAL])
    results["pair_leakage_train_val"] = {
        "passed": r3.passed, "errors": r3.errors,
        "warnings": r3.warnings, "checks": r3.checks,
    }

    # Molecule identity
    r4 = audit_molecule_identity(mol_df, split)
    results["molecule_identity"] = {
        "passed": r4.passed, "errors": r4.errors,
        "warnings": r4.warnings, "checks": r4.checks,
    }

    # Partition sizes
    sizes = split.summary()
    total = sum(sizes.values())
    results["partition_sizes"] = {
        p: {"n": n, "frac": round(n / total, 3)} for p, n in sizes.items()
    }
    results["partition_sizes"]["total"] = total

    # MMP counts per partition
    results["mmp_counts"] = {
        p: len(df) for p, df in partition_mmps.items()
    }

    all_passed = all(
        results[k]["passed"]
        for k in ["molecule_leakage", "pair_leakage_train_test",
                  "pair_leakage_train_val", "molecule_identity"]
    )
    results["all_passed"] = all_passed
    results["split_name"] = split_name

    if not all_passed:
        all_errors = []
        for k in results:
            if isinstance(results[k], dict) and "errors" in results[k]:
                all_errors.extend(results[k]["errors"])
        raise RuntimeError(
            f"Leakage audit FAILED for split '{split_name}':\n"
            + "\n".join(f"  - {e}" for e in all_errors)
        )

    logger.info(f"Leakage audit PASSED for split '{split_name}'")
    return results
