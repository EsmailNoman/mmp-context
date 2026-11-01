"""
Molecule standardization pipeline.

Every transformation is documented and logged.
No test-set information is used during standardization.

Pipeline (in order):
    1. Parse SMILES with RDKit
    2. Remove invalid molecules (cannot be parsed)
    3. Strip salts / largest fragment
    4. Canonicalize SMILES
    5. Filter by heavy atom count
    6. Filter by allowed elements
    7. Flag/remove duplicates (handled separately in deduplication.py)

Scientific note:
    - Charge neutralization is NOT performed: changing charge may alter
      the measured ADMET property.
    - Isotope information is retained: isotopes may affect properties.
    - Stereochemistry is retained: stereocentres affect properties.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional, Set, Tuple

import pandas as pd

from .io import COL_MOL_ID, COL_SMILES, COL_PROPERTY, COL_DATASET

logger = logging.getLogger(__name__)

# New column added after standardization
COL_CANON_SMILES = "canon_smiles"   # canonical SMILES after standardization
COL_STD_FLAG     = "std_flag"       # reason for removal (None = kept)


@dataclass
class StandardizationConfig:
    """Configuration for the standardization pipeline."""
    canonicalize: bool = True
    remove_salts: bool = True
    min_heavy_atoms: int = 3
    max_heavy_atoms: int = 100
    allowed_elements: Optional[Set[str]] = field(
        default_factory=lambda: {
            "C", "H", "N", "O", "S", "F", "Cl", "Br", "I", "P"
        }
    )
    # These are intentionally NOT performed:
    neutralize_charges: bool = False   # would change measured property
    remove_isotopes: bool = False      # isotopes may affect property
    remove_stereo: bool = False        # stereocentres affect property


@dataclass
class StandardizationResult:
    """Result of standardizing a single SMILES string."""
    original_smiles: str
    canon_smiles: Optional[str]   # None if rejected
    flag: Optional[str]           # reason for rejection, or None if kept


def standardize_smiles(
    smiles: str,
    cfg: StandardizationConfig,
) -> StandardizationResult:
    """
    Standardize a single SMILES string.

    Returns a StandardizationResult with:
        - canon_smiles: the standardized SMILES, or None if rejected
        - flag: the rejection reason, or None if accepted
    """
    from rdkit import Chem
    from rdkit.Chem import Descriptors
    from rdkit.Chem.SaltRemover import SaltRemover

    # ── Step 1: Parse ─────────────────────────────────────────────────────────
    mol = Chem.MolFromSmiles(str(smiles).strip())
    if mol is None:
        return StandardizationResult(
            original_smiles=smiles,
            canon_smiles=None,
            flag="invalid_smiles",
        )

    # ── Step 2: Strip salts (keep largest fragment) ───────────────────────────
    if cfg.remove_salts:
        remover = SaltRemover()
        mol = remover.StripMol(mol, dontRemoveEverything=True)
        if mol is None or mol.GetNumAtoms() == 0:
            return StandardizationResult(
                original_smiles=smiles,
                canon_smiles=None,
                flag="salt_removal_failed",
            )

    # ── Step 3: Heavy atom count filter ──────────────────────────────────────
    n_heavy = mol.GetNumHeavyAtoms()
    if n_heavy < cfg.min_heavy_atoms:
        return StandardizationResult(
            original_smiles=smiles,
            canon_smiles=None,
            flag=f"too_small_{n_heavy}_heavy_atoms",
        )
    if n_heavy > cfg.max_heavy_atoms:
        return StandardizationResult(
            original_smiles=smiles,
            canon_smiles=None,
            flag=f"too_large_{n_heavy}_heavy_atoms",
        )

    # ── Step 4: Allowed elements filter ──────────────────────────────────────
    if cfg.allowed_elements is not None:
        atoms_in_mol = {atom.GetSymbol() for atom in mol.GetAtoms()}
        disallowed = atoms_in_mol - cfg.allowed_elements
        if disallowed:
            return StandardizationResult(
                original_smiles=smiles,
                canon_smiles=None,
                flag=f"disallowed_elements_{sorted(disallowed)}",
            )

    # ── Step 5: Canonicalize ──────────────────────────────────────────────────
    try:
        canon = Chem.MolToSmiles(mol, canonical=True)
    except Exception as e:
        return StandardizationResult(
            original_smiles=smiles,
            canon_smiles=None,
            flag=f"canonicalization_failed_{e}",
        )

    if not canon:
        return StandardizationResult(
            original_smiles=smiles,
            canon_smiles=None,
            flag="empty_canonical_smiles",
        )

    return StandardizationResult(
        original_smiles=smiles,
        canon_smiles=canon,
        flag=None,
    )


def standardize_dataset(
    df: pd.DataFrame,
    cfg: Optional[StandardizationConfig] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Standardize all molecules in a dataset DataFrame.

    Parameters
    ----------
    df:
        DataFrame with at least columns [mol_id, smiles, property, dataset].
    cfg:
        Standardization configuration. If None, uses defaults.

    Returns
    -------
    (kept_df, removed_df)
        kept_df:    rows that passed standardization, with added col `canon_smiles`
        removed_df: rows that were rejected, with added cols `canon_smiles`, `std_flag`
    """
    if cfg is None:
        cfg = StandardizationConfig()

    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")   # suppress RDKit warnings during batch processing

    results = []
    for _, row in df.iterrows():
        res = standardize_smiles(row[COL_SMILES], cfg)
        results.append({
            COL_MOL_ID:      row[COL_MOL_ID],
            COL_SMILES:      row[COL_SMILES],
            COL_PROPERTY:    row[COL_PROPERTY],
            COL_DATASET:     row[COL_DATASET],
            COL_CANON_SMILES: res.canon_smiles,
            COL_STD_FLAG:    res.flag,
        })

    result_df = pd.DataFrame(results)

    # Also drop rows where property is NaN
    result_df.loc[result_df[COL_PROPERTY].isna(), COL_STD_FLAG] = "missing_property"
    result_df.loc[
        result_df[COL_PROPERTY].isna() & result_df[COL_CANON_SMILES].notna(),
        COL_CANON_SMILES
    ] = None

    kept    = result_df[result_df[COL_STD_FLAG].isna()].copy()
    removed = result_df[result_df[COL_STD_FLAG].notna()].copy()

    n_total   = len(df)
    n_kept    = len(kept)
    n_removed = len(removed)

    dataset_name = df[COL_DATASET].iloc[0] if len(df) > 0 else "unknown"
    logger.info(
        f"{dataset_name}: {n_total} → {n_kept} kept, {n_removed} removed"
    )

    if n_removed > 0:
        flag_counts = removed[COL_STD_FLAG].value_counts().to_dict()
        logger.info(f"  Removal reasons: {flag_counts}")

    return kept.reset_index(drop=True), removed.reset_index(drop=True)


def log_standardization_summary(
    kept_df: pd.DataFrame,
    removed_df: pd.DataFrame,
    dataset_name: str,
) -> dict:
    """
    Build a summary dict for the standardization report.
    """
    flag_counts = (
        removed_df[COL_STD_FLAG].value_counts().to_dict()
        if len(removed_df) > 0 else {}
    )
    return {
        "dataset": dataset_name,
        "n_input": len(kept_df) + len(removed_df),
        "n_kept": len(kept_df),
        "n_removed": len(removed_df),
        "removal_reasons": flag_counts,
        "property_min": float(kept_df[COL_PROPERTY].min()) if len(kept_df) > 0 else None,
        "property_max": float(kept_df[COL_PROPERTY].max()) if len(kept_df) > 0 else None,
        "property_mean": float(kept_df[COL_PROPERTY].mean()) if len(kept_df) > 0 else None,
        "property_std": float(kept_df[COL_PROPERTY].std()) if len(kept_df) > 0 else None,
    }
