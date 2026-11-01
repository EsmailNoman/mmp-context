"""
Transformation feature extraction for MMP pairs.

Extracts machine-learning-ready features from:
    1. The variable region (what changed)
    2. The molecular context (what stayed the same)
    3. The full molecules A and B

These features are inputs to all models (baselines and proposed).

All feature extraction is deterministic and uses only training-set molecules
for normalization (no test-set leakage).
"""

from __future__ import annotations

import logging
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from .mmp import (
    COL_SMILES_A, COL_SMILES_B, COL_VARIABLE_A, COL_VARIABLE_B,
    COL_CONTEXT, COL_DELTA, COL_TRANSFORM_ID,
)

logger = logging.getLogger(__name__)

# ── Attachment point token used by rdMMPA ────────────────────────────────────
# rdMMPA uses [*:1] as the attachment point label in fragment SMILES.
# We clean this before computing fingerprints.
_ATTACHMENT_POINT = "[*:1]"
_ATTACHMENT_REPLACEMENT = "[H]"   # replace with hydrogen for FP computation


def _clean_fragment_smiles(smiles: str) -> str:
    """
    Replace rdMMPA attachment points with hydrogen for fingerprint computation.
    [*:1] → [H]
    """
    return smiles.replace(_ATTACHMENT_POINT, _ATTACHMENT_REPLACEMENT)


def smiles_to_morgan_fp(
    smiles: str,
    radius: int = 2,
    n_bits: int = 2048,
    as_array: bool = True,
) -> Optional[np.ndarray]:
    """
    Compute Morgan (ECFP) fingerprint for a SMILES string.

    Parameters
    ----------
    smiles:
        SMILES string (may contain rdMMPA attachment points).
    radius:
        Morgan radius (2 = ECFP4, 3 = ECFP6).
    n_bits:
        Number of fingerprint bits.
    as_array:
        If True, return numpy array. If False, return RDKit BitVect.

    Returns
    -------
    numpy array of shape (n_bits,) or None if SMILES is invalid.
    """
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors

    cleaned = _clean_fragment_smiles(smiles)
    mol = Chem.MolFromSmiles(cleaned)
    if mol is None:
        return None

    fp = rdMolDescriptors.GetMorganFingerprintAsBitVect(
        mol, radius=radius, nBits=n_bits
    )
    if as_array:
        return np.array(fp)
    return fp


def extract_pair_features(
    row: pd.Series,
    mol_fp_radius: int = 2,
    mol_fp_bits: int = 2048,
    transform_fp_radius: int = 2,
    transform_fp_bits: int = 1024,
    context_fp_radius: int = 2,
    context_fp_bits: int = 1024,
) -> Optional[dict]:
    """
    Extract all fingerprint features for a single MMP row.

    Returns a dict with keys:
        fp_mol_a:        Morgan FP of molecule A        [mol_fp_bits]
        fp_mol_b:        Morgan FP of molecule B        [mol_fp_bits]
        fp_variable_a:   Morgan FP of variable region A [transform_fp_bits]
        fp_variable_b:   Morgan FP of variable region B [transform_fp_bits]
        fp_context:      Morgan FP of context scaffold  [context_fp_bits]
        fp_pair_concat:  [FP(A) || FP(B)]               [2 * mol_fp_bits]
        fp_pair_diff:    |FP(A) - FP(B)|                [mol_fp_bits]
        delta:           ΔProperty (target)

    Returns None if any fingerprint cannot be computed.
    """
    # Molecule fingerprints
    fp_a = smiles_to_morgan_fp(row[COL_SMILES_A], mol_fp_radius, mol_fp_bits)
    fp_b = smiles_to_morgan_fp(row[COL_SMILES_B], mol_fp_radius, mol_fp_bits)
    if fp_a is None or fp_b is None:
        return None

    # Variable region fingerprints
    fp_var_a = smiles_to_morgan_fp(row[COL_VARIABLE_A], transform_fp_radius, transform_fp_bits)
    fp_var_b = smiles_to_morgan_fp(row[COL_VARIABLE_B], transform_fp_radius, transform_fp_bits)
    if fp_var_a is None or fp_var_b is None:
        return None

    # Context fingerprint
    fp_ctx = smiles_to_morgan_fp(row[COL_CONTEXT], context_fp_radius, context_fp_bits)
    if fp_ctx is None:
        return None

    return {
        "fp_mol_a":       fp_a,
        "fp_mol_b":       fp_b,
        "fp_variable_a":  fp_var_a,
        "fp_variable_b":  fp_var_b,
        "fp_context":     fp_ctx,
        "fp_pair_concat": np.concatenate([fp_a, fp_b]),
        "fp_pair_diff":   np.abs(fp_a - fp_b),
        "delta":          float(row[COL_DELTA]),
    }


def build_feature_matrix(
    mmp_df: pd.DataFrame,
    feature_set: str = "all",
    mol_fp_bits: int = 2048,
    transform_fp_bits: int = 1024,
    context_fp_bits: int = 1024,
) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    """
    Build a feature matrix X and target vector y from an MMP DataFrame.

    Parameters
    ----------
    mmp_df:
        MMP DataFrame (from extract_mmps_from_dataset).
    feature_set:
        Which features to include as X:
        "all":              [FP(A) || FP(B) || FP(var_A) || FP(var_B) || FP(ctx)]
        "mol_pair":         [FP(A) || FP(B)]
        "mol_pair_diff":    [FP(A) || FP(B) || |FP(A)-FP(B)|]
        "transform_only":   [FP(var_A) || FP(var_B)]
        "context_only":     [FP(ctx)]
        "mol_transform":    [FP(A) || FP(B) || FP(var_A) || FP(var_B)]
        "mol_context":      [FP(A) || FP(B) || FP(ctx)]
        "transform_context":[FP(var_A) || FP(var_B) || FP(ctx)]

    Returns
    -------
    X:             np.ndarray of shape (n_valid, n_features)
    y:             np.ndarray of shape (n_valid,)
    valid_indices: list of original DataFrame row indices that succeeded
    """
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")

    X_rows = []
    y_vals = []
    valid_indices = []

    for idx, row in mmp_df.iterrows():
        feats = extract_pair_features(
            row,
            mol_fp_bits=mol_fp_bits,
            transform_fp_bits=transform_fp_bits,
            context_fp_bits=context_fp_bits,
        )
        if feats is None:
            continue

        # Assemble feature vector based on requested set
        if feature_set == "all":
            x = np.concatenate([
                feats["fp_mol_a"], feats["fp_mol_b"],
                feats["fp_variable_a"], feats["fp_variable_b"],
                feats["fp_context"],
            ])
        elif feature_set == "mol_pair":
            x = feats["fp_pair_concat"]
        elif feature_set == "mol_pair_diff":
            x = np.concatenate([
                feats["fp_pair_concat"],
                feats["fp_pair_diff"],
            ])
        elif feature_set == "transform_only":
            x = np.concatenate([feats["fp_variable_a"], feats["fp_variable_b"]])
        elif feature_set == "context_only":
            x = feats["fp_context"]
        elif feature_set == "mol_transform":
            x = np.concatenate([
                feats["fp_mol_a"], feats["fp_mol_b"],
                feats["fp_variable_a"], feats["fp_variable_b"],
            ])
        elif feature_set == "mol_context":
            x = np.concatenate([
                feats["fp_mol_a"], feats["fp_mol_b"],
                feats["fp_context"],
            ])
        elif feature_set == "transform_context":
            x = np.concatenate([
                feats["fp_variable_a"], feats["fp_variable_b"],
                feats["fp_context"],
            ])
        else:
            raise ValueError(f"Unknown feature_set: {feature_set!r}")

        X_rows.append(x)
        y_vals.append(feats["delta"])
        valid_indices.append(idx)

    if not X_rows:
        return np.empty((0, 0)), np.empty(0), []

    return np.vstack(X_rows), np.array(y_vals), valid_indices
