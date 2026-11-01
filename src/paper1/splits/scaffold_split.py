"""
Scaffold-OOD split using Bemis-Murcko scaffolds.

Entire scaffolds are assigned to one partition only.
Molecules sharing a scaffold always go to the same partition.
The test set contains scaffolds NOT seen during training.

This evaluates: can the model predict transformation effects on
structurally novel molecular scaffolds?

Algorithm:
    1. Compute Bemis-Murcko scaffold for every molecule.
    2. Group molecules by scaffold.
    3. Sort scaffold groups (largest → smallest; break ties by scaffold SMILES).
    4. Assign groups to test until test_frac is reached, then val, then train.
       (Least-frequent scaffolds go to test, matching standard practice.)
    5. Molecules with empty scaffolds (single-atom or fully-saturated) are
       assigned to train to maximise training diversity.
"""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import pandas as pd

from paper1.data.io import COL_MOL_ID
from paper1.data.standardization import COL_CANON_SMILES
from .base import SplitResult, TRAIN, VAL, TEST

logger = logging.getLogger(__name__)


def compute_murcko_scaffold(smiles: str, generic: bool = False) -> str:
    """
    Compute the Bemis-Murcko scaffold of a molecule.

    Parameters
    ----------
    smiles:
        Canonical SMILES string.
    generic:
        If True, return the generic scaffold (all atoms → C, all bonds → single).
        Default False (Murcko scaffold with atom types preserved).

    Returns
    -------
    Scaffold SMILES string. Empty string if molecule has no scaffold.
    """
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    try:
        if generic:
            scaffold_mol = MurckoScaffold.MakeScaffoldGeneric(
                MurckoScaffold.GetScaffoldForMol(mol)
            )
        else:
            scaffold_mol = MurckoScaffold.GetScaffoldForMol(mol)
        return Chem.MolToSmiles(scaffold_mol, canonical=True)
    except Exception:
        return ""


def scaffold_split(
    mol_df: pd.DataFrame,
    train_frac: float = 0.8,
    val_frac: float = 0.1,
    test_frac: float = 0.1,
    seed: int = 42,
    generic_scaffold: bool = False,
) -> SplitResult:
    """
    Scaffold-based OOD split.

    Ensures molecules sharing a Bemis-Murcko scaffold are in the same partition.
    The test set contains only scaffolds not seen during training.

    Parameters
    ----------
    mol_df:
        Processed molecule DataFrame with columns [mol_id, canon_smiles].
    train_frac, val_frac, test_frac:
        Target partition fractions. Actual fracs may differ slightly because
        scaffolds are indivisible units.
    seed:
        Used for tie-breaking when scaffold groups have equal size.
    generic_scaffold:
        If True, use generic scaffold (atom/bond types stripped).

    Returns
    -------
    SplitResult with mol_ids for each partition.
    """
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")

    import numpy as np

    n = len(mol_df)

    # ── Step 1: Compute scaffolds ─────────────────────────────────────────────
    scaffolds: Dict[str, List[int]] = defaultdict(list)
    for _, row in mol_df.iterrows():
        smi = str(row[COL_CANON_SMILES])
        scaffold = compute_murcko_scaffold(smi, generic=generic_scaffold)
        scaffolds[scaffold].append(int(row[COL_MOL_ID]))

    n_scaffolds = len(scaffolds)
    logger.info(f"Found {n_scaffolds} unique scaffolds for {n} molecules")

    # ── Step 2: Sort scaffold groups ──────────────────────────────────────────
    # Primary: smallest groups first (rare scaffolds → test)
    # Secondary: scaffold SMILES for determinism (no dependency on seed here)
    rng = np.random.default_rng(seed)
    scaffold_items = sorted(
        scaffolds.items(),
        key=lambda x: (len(x[1]), x[0]),
    )

    # ── Step 3: Assign groups to partitions ───────────────────────────────────
    n_test_target  = round(n * test_frac)
    n_val_target   = round(n * val_frac)

    train_ids: List[int] = []
    val_ids:   List[int] = []
    test_ids:  List[int] = []

    n_in_test = 0
    n_in_val  = 0

    # Empty scaffold → always train
    empty_scaffold_ids = scaffolds.get("", [])

    for scaffold, mol_ids in scaffold_items:
        if scaffold == "":
            # Handled separately below
            continue

        if n_in_test < n_test_target:
            test_ids.extend(mol_ids)
            n_in_test += len(mol_ids)
        elif n_in_val < n_val_target:
            val_ids.extend(mol_ids)
            n_in_val += len(mol_ids)
        else:
            train_ids.extend(mol_ids)

    # Add empty-scaffold molecules to train
    train_ids.extend(empty_scaffold_ids)

    # ── Fallback: if train is empty, move val/test molecules there ────────────
    if len(train_ids) == 0:
        logger.warning("Train set is empty after scaffold assignment — moving val to train")
        train_ids = val_ids
        val_ids = []

    actual_fracs = {
        TRAIN: round(len(train_ids) / n, 4),
        VAL:   round(len(val_ids) / n, 4),
        TEST:  round(len(test_ids) / n, 4),
    }

    n_train_scaffolds = len({
        compute_murcko_scaffold(
            mol_df.loc[mol_df[COL_MOL_ID] == mid, COL_CANON_SMILES].iloc[0],
            generic=generic_scaffold
        )
        for mid in train_ids
    })
    n_test_scaffolds = len({
        compute_murcko_scaffold(
            mol_df.loc[mol_df[COL_MOL_ID] == mid, COL_CANON_SMILES].iloc[0],
            generic=generic_scaffold
        )
        for mid in test_ids
    })

    logger.info(
        f"Scaffold split (seed={seed}): "
        f"train={len(train_ids)} ({n_train_scaffolds} scaffolds), "
        f"val={len(val_ids)}, "
        f"test={len(test_ids)} ({n_test_scaffolds} scaffolds)"
    )
    logger.info(f"Actual fractions: {actual_fracs}")

    split = SplitResult(
        mol_ids={TRAIN: train_ids, VAL: val_ids, TEST: test_ids},
        metadata={
            "split_type": "scaffold",
            "seed": seed,
            "generic_scaffold": generic_scaffold,
            "n_total": n,
            "n_scaffolds_total": n_scaffolds,
            "n_scaffolds_train": n_train_scaffolds,
            "n_scaffolds_test": n_test_scaffolds,
            "requested_fracs": {
                TRAIN: train_frac, VAL: val_frac, TEST: test_frac
            },
            "actual_fracs": actual_fracs,
        },
    )
    return split


def verify_scaffold_separation(
    mol_df: pd.DataFrame,
    split: SplitResult,
    generic_scaffold: bool = False,
) -> dict:
    """
    Verify that no scaffold appears in both train and test.

    Returns a dict with:
        ok: bool
        n_overlapping_scaffolds: int
        overlapping_scaffolds: list (first 10)
    """
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")

    def get_scaffolds(mol_ids):
        scafs = set()
        for mid in mol_ids:
            rows = mol_df[mol_df[COL_MOL_ID] == mid]
            if len(rows) == 0:
                continue
            smi = str(rows[COL_CANON_SMILES].iloc[0])
            s = compute_murcko_scaffold(smi, generic=generic_scaffold)
            if s:
                scafs.add(s)
        return scafs

    train_scaffolds = get_scaffolds(split.train_ids())
    test_scaffolds  = get_scaffolds(split.test_ids())
    overlap = train_scaffolds & test_scaffolds

    return {
        "ok": len(overlap) == 0,
        "n_train_scaffolds": len(train_scaffolds),
        "n_test_scaffolds":  len(test_scaffolds),
        "n_overlapping_scaffolds": len(overlap),
        "overlapping_scaffolds": sorted(list(overlap))[:10],
    }
