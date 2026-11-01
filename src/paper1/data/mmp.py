"""
Matched Molecular Pair (MMP) extraction.

Algorithm: RDKit rdMMPA (Hussain & Rea, 2010; J. Chem. Inf. Model. 50(3):339-348)

A Matched Molecular Pair is defined as two molecules that differ in exactly
one structural region (the "variable" region), sharing a common scaffold
(the "context" region).

For a pair (A, B):
    - context:     the common scaffold (largest common fragment)
    - variable_A:  the fragment present in A but not B
    - variable_B:  the fragment present in B but not A
    - transformation: variable_A >> variable_B  (SMARTS representation)
    - ΔProperty:   Y(B) - Y(A)

Direction matters:
    - (A→B) gives transformation [variable_A >> variable_B], delta = Y(B) - Y(A)
    - (B→A) gives transformation [variable_B >> variable_A], delta = Y(A) - Y(B)
    Both directions are generated during training (doubles training data).
    For evaluation, only one canonical direction is used per unique pair.

Key design decisions (see docs/decision_log.md D002, D003):
    - max_heavy_atom_ratio = 0.33  (variable region ≤ 33% of total heavy atoms)
    - max_variable_atoms   = 13
    - min_context_atoms    = 5
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from typing import Iterator, List, Optional, Tuple

import pandas as pd

from .io import COL_MOL_ID, COL_SMILES, COL_PROPERTY, COL_DATASET
from .standardization import COL_CANON_SMILES

logger = logging.getLogger(__name__)

# ── Column names for MMP DataFrames ──────────────────────────────────────────
COL_MOL_ID_A       = "mol_id_a"
COL_MOL_ID_B       = "mol_id_b"
COL_SMILES_A       = "smiles_a"
COL_SMILES_B       = "smiles_b"
COL_PROPERTY_A     = "property_a"
COL_PROPERTY_B     = "property_b"
COL_DELTA          = "delta"            # Y(B) - Y(A)
COL_VARIABLE_A     = "variable_a"      # SMILES of variable fragment in A
COL_VARIABLE_B     = "variable_b"      # SMILES of variable fragment in B
COL_CONTEXT        = "context"         # SMILES of the common scaffold
COL_TRANSFORMATION = "transformation"  # SMARTS: variable_a >> variable_b
COL_TRANSFORM_ID   = "transform_id"    # canonical hash of the transformation
COL_PAIR_ID        = "pair_id"         # canonical hash of the unordered pair {A,B}
COL_DIRECTION      = "direction"       # "forward" (A→B) or "reverse" (B→A)
COL_N_VARIABLE_A   = "n_variable_a"    # heavy atoms in variable_a
COL_N_VARIABLE_B   = "n_variable_b"    # heavy atoms in variable_b
COL_N_CONTEXT      = "n_context"       # heavy atoms in context


@dataclass
class MMPConfig:
    """Configuration for MMP extraction (see docs/decision_log.md D003)."""
    max_heavy_atom_ratio: float = 0.33   # variable / total ≤ this
    max_variable_atoms: int = 13          # absolute cap on variable region size
    min_context_atoms: int = 5            # context must have at least this many heavy atoms
    include_both_directions: bool = True  # generate (A→B) and (B→A)
    canonicalize_transformation: bool = True  # sort variable fragments for canonical SMARTS


def _count_heavy_atoms(smiles: str) -> int:
    """Return the number of heavy atoms in a SMILES fragment, or 0 on failure."""
    from rdkit import Chem
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        # rdMMPA fragments may use attachment points like [*:1]
        # Try stripping attachment labels
        cleaned = smiles.replace("[*:1]", "C").replace("[*:2]", "C")
        mol = Chem.MolFromSmiles(cleaned)
    return mol.GetNumHeavyAtoms() if mol is not None else 0


def _make_transformation_smarts(variable_a: str, variable_b: str) -> str:
    """
    Build the transformation SMARTS string: variable_a >> variable_b

    The attachment point label [*:1] is preserved from rdMMPA output.
    """
    return f"{variable_a}>>{variable_b}"


def _make_transform_id(variable_a: str, variable_b: str) -> str:
    """
    Create a canonical hash ID for a transformation.

    The ID is the same regardless of which molecule is A or B
    only when the transformation is symmetric; otherwise direction-specific.
    Use pair_id for the unordered pair.
    """
    key = f"{variable_a}>>{variable_b}"
    return hashlib.md5(key.encode()).hexdigest()[:12]


def _make_pair_id(mol_id_a: int, mol_id_b: int) -> str:
    """
    Create a canonical (unordered) pair ID.
    pair_id is the same for (A,B) and (B,A).
    """
    ordered = tuple(sorted([mol_id_a, mol_id_b]))
    return hashlib.md5(str(ordered).encode()).hexdigest()[:12]


def _parse_rdmmpa_fragments(frags) -> dict:
    """
    Parse rdMMPA.FragmentMol output into a {context → [variable, ...]} map.

    rdMMPA output format for maxCuts=1:
        Each entry is (core, chains) where:
        - core  = "" (empty) for single-cut fragmentation
        - chains = "variable.[*:1].context"  as dot-separated SMILES

    The two parts split by '.' are the variable fragment and the context
    fragment, each carrying the attachment point label [*:1].

    We use the context as the key (larger fragment = scaffold) and
    the variable as the value (smaller fragment = what changed).
    """
    ctx_map: dict = {}
    for core, chains in frags:
        if not chains:
            continue
        parts = chains.split(".")
        if len(parts) != 2:
            continue
        frag1, frag2 = parts[0], parts[1]
        # Convention: context is the larger fragment by heavy atom count
        n1 = _count_heavy_atoms(frag1)
        n2 = _count_heavy_atoms(frag2)
        if n1 >= n2:
            context, variable = frag1, frag2
        else:
            context, variable = frag2, frag1
        ctx_map.setdefault(context, []).append(variable)
    return ctx_map


def extract_mmps_from_molecule_pair(
    smiles_a: str,
    smiles_b: str,
    mol_id_a: int,
    mol_id_b: int,
    property_a: float,
    property_b: float,
    cfg: MMPConfig,
) -> List[dict]:
    """
    Extract MMP records for a single molecule pair (A, B).

    Uses RDKit rdMMPA with maxCuts=1 (single bond cut = one transformation site).
    Returns a list of dicts (one per valid fragmentation found).
    Each dict contains all MMP columns defined above.

    rdMMPA format (maxCuts=1):
        (core="", chains="var_frag.ctx_frag")
        Both fragments carry the attachment point label [*:1].
        The context is the larger fragment; the variable is the smaller one.

    Reference: Hussain & Rea (2010) J. Chem. Inf. Model. 50(3):339-348
    """
    from rdkit import Chem
    from rdkit.Chem import rdMMPA

    mol_a = Chem.MolFromSmiles(smiles_a)
    mol_b = Chem.MolFromSmiles(smiles_b)

    if mol_a is None or mol_b is None:
        return []

    n_heavy_a = mol_a.GetNumHeavyAtoms()
    n_heavy_b = mol_b.GetNumHeavyAtoms()

    records = []
    delta = property_b - property_a
    pair_id = _make_pair_id(mol_id_a, mol_id_b)

    try:
        frags_a = rdMMPA.FragmentMol(mol_a, maxCuts=1, resultsAsMols=False)
        frags_b = rdMMPA.FragmentMol(mol_b, maxCuts=1, resultsAsMols=False)
    except Exception as e:
        logger.debug(f"rdMMPA fragmentation failed for pair ({mol_id_a},{mol_id_b}): {e}")
        return []

    # Build {context → [variable, ...]} maps for each molecule
    ctx_map_a = _parse_rdmmpa_fragments(frags_a)
    ctx_map_b = _parse_rdmmpa_fragments(frags_b)

    # Find common contexts (shared scaffold)
    common_contexts = set(ctx_map_a.keys()) & set(ctx_map_b.keys())

    for context in common_contexts:
        n_context = _count_heavy_atoms(context)
        if n_context < cfg.min_context_atoms:
            continue

        for var_a in ctx_map_a[context]:
            n_var_a = _count_heavy_atoms(var_a)
            if n_var_a > cfg.max_variable_atoms:
                continue
            if n_heavy_a > 0 and n_var_a / n_heavy_a > cfg.max_heavy_atom_ratio:
                continue

            for var_b in ctx_map_b[context]:
                n_var_b = _count_heavy_atoms(var_b)
                if n_var_b > cfg.max_variable_atoms:
                    continue
                if n_heavy_b > 0 and n_var_b / n_heavy_b > cfg.max_heavy_atom_ratio:
                    continue

                # Skip trivial: same variable fragment = no transformation
                if var_a == var_b:
                    continue

                transformation = _make_transformation_smarts(var_a, var_b)
                transform_id   = _make_transform_id(var_a, var_b)

                record = {
                    COL_MOL_ID_A:       mol_id_a,
                    COL_MOL_ID_B:       mol_id_b,
                    COL_SMILES_A:       smiles_a,
                    COL_SMILES_B:       smiles_b,
                    COL_PROPERTY_A:     property_a,
                    COL_PROPERTY_B:     property_b,
                    COL_DELTA:          round(delta, 6),
                    COL_VARIABLE_A:     var_a,
                    COL_VARIABLE_B:     var_b,
                    COL_CONTEXT:        context,
                    COL_TRANSFORMATION: transformation,
                    COL_TRANSFORM_ID:   transform_id,
                    COL_PAIR_ID:        pair_id,
                    COL_DIRECTION:      "forward",
                    COL_N_VARIABLE_A:   n_var_a,
                    COL_N_VARIABLE_B:   n_var_b,
                    COL_N_CONTEXT:      n_context,
                }
                records.append(record)

                if cfg.include_both_directions:
                    rev_record = {
                        COL_MOL_ID_A:       mol_id_b,
                        COL_MOL_ID_B:       mol_id_a,
                        COL_SMILES_A:       smiles_b,
                        COL_SMILES_B:       smiles_a,
                        COL_PROPERTY_A:     property_b,
                        COL_PROPERTY_B:     property_a,
                        COL_DELTA:          round(-delta, 6),
                        COL_VARIABLE_A:     var_b,
                        COL_VARIABLE_B:     var_a,
                        COL_CONTEXT:        context,
                        COL_TRANSFORMATION: _make_transformation_smarts(var_b, var_a),
                        COL_TRANSFORM_ID:   _make_transform_id(var_b, var_a),
                        COL_PAIR_ID:        pair_id,
                        COL_DIRECTION:      "reverse",
                        COL_N_VARIABLE_A:   n_var_b,
                        COL_N_VARIABLE_B:   n_var_a,
                        COL_N_CONTEXT:      n_context,
                    }
                    records.append(rev_record)

    return records


def extract_mmps_from_dataset(
    df: pd.DataFrame,
    cfg: Optional[MMPConfig] = None,
    log_every: int = 500,
) -> pd.DataFrame:
    """
    Extract all MMPs from a standardized dataset.

    Compares every pair of molecules in the dataset.
    Complexity: O(N²) molecule pairs evaluated, but rdMMPA is fast per pair.

    Parameters
    ----------
    df:
        Standardized DataFrame with columns [mol_id, canon_smiles, property, dataset].
    cfg:
        MMP extraction configuration.
    log_every:
        Log progress every N molecules.

    Returns
    -------
    DataFrame with all MMP records. May be empty if no MMPs found.
    """
    if cfg is None:
        cfg = MMPConfig()

    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")

    smiles_col = COL_CANON_SMILES
    if smiles_col not in df.columns:
        raise ValueError(
            f"Column '{smiles_col}' not found. "
            "Run standardization before MMP extraction."
        )

    n = len(df)
    dataset_name = df[COL_DATASET].iloc[0] if len(df) > 0 else "unknown"
    logger.info(
        f"{dataset_name}: extracting MMPs from {n} molecules "
        f"({n*(n-1)//2} candidate pairs)..."
    )

    records = []
    n_pairs_checked = 0

    rows = df.reset_index(drop=True)
    for i in range(n):
        row_a = rows.iloc[i]
        for j in range(i + 1, n):
            row_b = rows.iloc[j]
            n_pairs_checked += 1

            pair_records = extract_mmps_from_molecule_pair(
                smiles_a    = str(row_a[smiles_col]),
                smiles_b    = str(row_b[smiles_col]),
                mol_id_a    = int(row_a[COL_MOL_ID]),
                mol_id_b    = int(row_b[COL_MOL_ID]),
                property_a  = float(row_a[COL_PROPERTY]),
                property_b  = float(row_b[COL_PROPERTY]),
                cfg         = cfg,
            )
            records.extend(pair_records)

        if (i + 1) % log_every == 0:
            n_fwd = sum(1 for r in records if r[COL_DIRECTION] == "forward")
            logger.info(
                f"  {i+1}/{n} molecules processed, "
                f"{n_fwd} forward MMPs found so far"
            )

    mmp_df = pd.DataFrame(records) if records else _empty_mmp_df()

    n_fwd = (mmp_df[COL_DIRECTION] == "forward").sum() if len(mmp_df) > 0 else 0
    n_uniq_transforms = mmp_df[COL_TRANSFORM_ID].nunique() if len(mmp_df) > 0 else 0
    n_uniq_pairs = mmp_df[COL_PAIR_ID].nunique() if len(mmp_df) > 0 else 0

    logger.info(
        f"{dataset_name}: {n_pairs_checked} pairs checked → "
        f"{n_fwd} unique forward MMPs, "
        f"{n_uniq_transforms} unique transformations, "
        f"{n_uniq_pairs} unique pairs"
    )

    return mmp_df


def _empty_mmp_df() -> pd.DataFrame:
    """Return an empty DataFrame with the correct MMP columns."""
    return pd.DataFrame(columns=[
        COL_MOL_ID_A, COL_MOL_ID_B,
        COL_SMILES_A, COL_SMILES_B,
        COL_PROPERTY_A, COL_PROPERTY_B, COL_DELTA,
        COL_VARIABLE_A, COL_VARIABLE_B, COL_CONTEXT,
        COL_TRANSFORMATION, COL_TRANSFORM_ID, COL_PAIR_ID, COL_DIRECTION,
        COL_N_VARIABLE_A, COL_N_VARIABLE_B, COL_N_CONTEXT,
    ])


def add_transformation_frequency(mmp_df: pd.DataFrame) -> pd.DataFrame:
    """
    Add a column 'transform_freq' = number of forward MMPs per transformation.

    Used for rare-transformation analysis and evaluation splits.
    Frequency is computed on forward direction only (to avoid double-counting).
    """
    if len(mmp_df) == 0:
        mmp_df["transform_freq"] = []
        return mmp_df

    fwd = mmp_df[mmp_df[COL_DIRECTION] == "forward"]
    freq_map = fwd.groupby(COL_TRANSFORM_ID).size().to_dict()

    mmp_df = mmp_df.copy()
    mmp_df["transform_freq"] = mmp_df[COL_TRANSFORM_ID].map(freq_map).fillna(0).astype(int)
    return mmp_df


def get_mmp_statistics(mmp_df: pd.DataFrame, dataset_name: str = "") -> dict:
    """
    Compute summary statistics for an MMP DataFrame.
    Used for the data report and paper Table 1.
    """
    if len(mmp_df) == 0:
        return {"dataset": dataset_name, "n_mmps": 0, "n_forward": 0}

    fwd = mmp_df[mmp_df[COL_DIRECTION] == "forward"]

    stats = {
        "dataset":              dataset_name,
        "n_mmps_total":         len(mmp_df),
        "n_forward":            len(fwd),
        "n_unique_pairs":       mmp_df[COL_PAIR_ID].nunique(),
        "n_unique_transforms":  mmp_df[COL_TRANSFORM_ID].nunique(),
        "delta_min":            float(fwd[COL_DELTA].min()) if len(fwd) > 0 else None,
        "delta_max":            float(fwd[COL_DELTA].max()) if len(fwd) > 0 else None,
        "delta_mean":           float(fwd[COL_DELTA].mean()) if len(fwd) > 0 else None,
        "delta_std":            float(fwd[COL_DELTA].std()) if len(fwd) > 0 else None,
        "delta_abs_mean":       float(fwd[COL_DELTA].abs().mean()) if len(fwd) > 0 else None,
        "n_variable_a_mean":    float(fwd[COL_N_VARIABLE_A].mean()) if len(fwd) > 0 else None,
        "n_context_mean":       float(fwd[COL_N_CONTEXT].mean()) if len(fwd) > 0 else None,
    }

    # Transformation frequency distribution
    if "transform_freq" in mmp_df.columns:
        freq = fwd["transform_freq"]
        stats["transform_freq_mean"]   = float(freq.mean())
        stats["transform_freq_median"] = float(freq.median())
        stats["n_rare_transforms"]     = int((freq <= 5).sum())
        stats["n_common_transforms"]   = int((freq > 5).sum())

    return stats
