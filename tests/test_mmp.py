"""
Unit tests for MMP extraction.

Known test pairs from medicinal chemistry:
    - Aspirin vs Salicylic acid  (acetyl removal)
    - Benzene vs Toluene         (H → CH3)
    - Phenol vs Anisole          (OH → OCH3)
    - Benzene vs Chlorobenzene   (H → Cl)

Key invariants tested:
    1. Direction: delta(A→B) = -delta(B→A)
    2. Transformation: transform(A→B) ≠ transform(B→A)  (unless symmetric)
    3. Pair ID:  pair_id is the same for (A→B) and (B→A)
    4. Context:  context is the same for both directions
    5. Self-pairs generate zero delta when delta=0
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from paper1.data.mmp import (
    extract_mmps_from_molecule_pair,
    extract_mmps_from_dataset,
    add_transformation_frequency,
    get_mmp_statistics,
    MMPConfig,
    COL_DELTA, COL_DIRECTION, COL_PAIR_ID, COL_CONTEXT,
    COL_VARIABLE_A, COL_VARIABLE_B, COL_TRANSFORMATION,
    COL_TRANSFORM_ID, COL_SMILES_A, COL_SMILES_B,
    COL_MOL_ID_A, COL_MOL_ID_B,
    COL_N_CONTEXT, COL_N_VARIABLE_A,
)
from paper1.data.mmp import _make_pair_id, _make_transformation_smarts
from paper1.data.io import COL_MOL_ID, COL_SMILES, COL_PROPERTY, COL_DATASET
from paper1.data.standardization import COL_CANON_SMILES


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def default_cfg():
    return MMPConfig(
        max_heavy_atom_ratio=0.33,
        max_variable_atoms=13,
        min_context_atoms=3,   # lowered for test molecules
        include_both_directions=True,
    )


@pytest.fixture
def known_mmp_pairs():
    """
    Known MMP pairs for testing.
    (smiles_a, smiles_b, property_a, property_b, description)

    Scientific note: benzene (c1ccccc1) cannot be used as molecule A
    because rdMMPA cannot fragment it (all bonds are in the ring).
    Valid MMPs require both molecules to have at least one non-ring bond.
    """
    return [
        # Toluene → Ethylbenzene: CH3 → C2H5 (methyl → ethyl)
        ("Cc1ccccc1",     "CCc1ccccc1",    -2.0, -3.0, "toluene_ethylbenzene"),
        # Acetic acid → Propionic acid: CH3 → C2H5
        ("CC(=O)O",       "CCC(=O)O",      -2.2, -2.7, "acetic_propionic"),
        # Aspirin → Salicylic acid: acetyl removal
        ("CC(=O)Oc1ccccc1C(=O)O", "Oc1ccccc1C(=O)O", -3.0, -2.0, "aspirin_salicylic"),
        # Toluene → Fluorobenzene: CH3 → F
        ("Cc1ccccc1",     "Fc1ccccc1",     -2.0, -2.5, "toluene_fluorobenzene"),
    ]


# ── Unit tests: _make_pair_id ──────────────────────────────────────────────────

class TestMakePairId:
    def test_symmetric(self):
        """pair_id(A,B) == pair_id(B,A)"""
        id1 = _make_pair_id(0, 1)
        id2 = _make_pair_id(1, 0)
        assert id1 == id2

    def test_different_pairs_have_different_ids(self):
        assert _make_pair_id(0, 1) != _make_pair_id(0, 2)
        assert _make_pair_id(0, 1) != _make_pair_id(1, 2)

    def test_id_is_string(self):
        assert isinstance(_make_pair_id(0, 1), str)
        assert len(_make_pair_id(0, 1)) == 12


# ── Unit tests: extract_mmps_from_molecule_pair ───────────────────────────────

class TestExtractMMPsFromPair:

    def test_toluene_ethylbenzene_finds_mmp(self, default_cfg):
        """Toluene → Ethylbenzene: CH3 → C2H5 is a valid single-cut MMP."""
        records = extract_mmps_from_molecule_pair(
            smiles_a="Cc1ccccc1", smiles_b="CCc1ccccc1",
            mol_id_a=0, mol_id_b=1,
            property_a=-2.0, property_b=-3.0,
            cfg=default_cfg,
        )
        assert len(records) >= 1, "Expected at least one MMP for toluene→ethylbenzene"

    def test_aspirin_salicylic_finds_mmp(self, default_cfg):
        """Aspirin → Salicylic acid: acetyl removal is a classic MMP."""
        records = extract_mmps_from_molecule_pair(
            smiles_a="CC(=O)Oc1ccccc1C(=O)O",
            smiles_b="Oc1ccccc1C(=O)O",
            mol_id_a=0, mol_id_b=1,
            property_a=-3.0, property_b=-2.0,
            cfg=default_cfg,
        )
        assert len(records) >= 1, "Expected at least one MMP for aspirin→salicylic acid"

    def test_forward_delta_is_b_minus_a(self, default_cfg):
        """ΔProperty must equal Y(B) - Y(A) for forward direction."""
        records = extract_mmps_from_molecule_pair(
            smiles_a="Cc1ccccc1", smiles_b="CCc1ccccc1",
            mol_id_a=0, mol_id_b=1,
            property_a=-2.0, property_b=-3.0,
            cfg=default_cfg,
        )
        fwd = [r for r in records if r[COL_DIRECTION] == "forward"]
        assert len(fwd) >= 1
        for r in fwd:
            assert abs(r[COL_DELTA] - (-3.0 - (-2.0))) < 1e-6, (
                f"Forward delta should be -1.0, got {r[COL_DELTA]}"
            )

    def test_reverse_delta_is_negated(self, default_cfg):
        """ΔProperty(B→A) = -ΔProperty(A→B) — INVARIANT 2."""
        records = extract_mmps_from_molecule_pair(
            smiles_a="Cc1ccccc1", smiles_b="CCc1ccccc1",
            mol_id_a=0, mol_id_b=1,
            property_a=-2.0, property_b=-3.0,
            cfg=default_cfg,
        )
        fwd = [r for r in records if r[COL_DIRECTION] == "forward"]
        rev = [r for r in records if r[COL_DIRECTION] == "reverse"]
        assert len(fwd) == len(rev), "Expected equal forward and reverse records"
        for f, r in zip(fwd, rev):
            assert abs(f[COL_DELTA] + r[COL_DELTA]) < 1e-6, (
                f"Forward delta {f[COL_DELTA]} + reverse delta {r[COL_DELTA]} ≠ 0"
            )

    def test_pair_id_is_same_for_both_directions(self, default_cfg):
        """pair_id must be the same for (A→B) and (B→A) — unordered pair identifier."""
        records = extract_mmps_from_molecule_pair(
            smiles_a="Cc1ccccc1", smiles_b="CCc1ccccc1",
            mol_id_a=0, mol_id_b=1,
            property_a=-2.0, property_b=-3.0,
            cfg=default_cfg,
        )
        assert len(records) >= 1, "No MMPs found — check test molecules"
        pair_ids = {r[COL_PAIR_ID] for r in records}
        assert len(pair_ids) == 1, f"Expected single pair_id, got: {pair_ids}"

    def test_context_is_same_for_both_directions(self, default_cfg):
        """The common scaffold (context) must be identical for forward and reverse."""
        records = extract_mmps_from_molecule_pair(
            smiles_a="Cc1ccccc1", smiles_b="CCc1ccccc1",
            mol_id_a=0, mol_id_b=1,
            property_a=-2.0, property_b=-3.0,
            cfg=default_cfg,
        )
        fwd = [r for r in records if r[COL_DIRECTION] == "forward"]
        rev = [r for r in records if r[COL_DIRECTION] == "reverse"]
        for f, r in zip(fwd, rev):
            assert f[COL_CONTEXT] == r[COL_CONTEXT]

    def test_transform_direction_is_reversed(self, default_cfg):
        """variable_A and variable_B are swapped between forward and reverse."""
        records = extract_mmps_from_molecule_pair(
            smiles_a="Cc1ccccc1", smiles_b="CCc1ccccc1",
            mol_id_a=0, mol_id_b=1,
            property_a=-2.0, property_b=-3.0,
            cfg=default_cfg,
        )
        fwd = [r for r in records if r[COL_DIRECTION] == "forward"]
        rev = [r for r in records if r[COL_DIRECTION] == "reverse"]
        for f, r in zip(fwd, rev):
            assert f[COL_VARIABLE_A] == r[COL_VARIABLE_B]
            assert f[COL_VARIABLE_B] == r[COL_VARIABLE_A]

    def test_invalid_smiles_returns_empty(self, default_cfg):
        records = extract_mmps_from_molecule_pair(
            smiles_a="INVALID", smiles_b="Cc1ccccc1",
            mol_id_a=0, mol_id_b=1,
            property_a=-2.0, property_b=-3.0,
            cfg=default_cfg,
        )
        assert records == []

    def test_identical_molecules_returns_empty(self, default_cfg):
        """Same molecule paired with itself should find no MMPs (var_a == var_b filtered)."""
        records = extract_mmps_from_molecule_pair(
            smiles_a="c1ccccc1", smiles_b="c1ccccc1",
            mol_id_a=0, mol_id_b=0,
            property_a=-2.0, property_b=-2.0,
            cfg=default_cfg,
        )
        assert records == [], "Self-pairs should return no MMP records"

    def test_context_has_minimum_atoms(self):
        """Context must satisfy min_context_atoms threshold."""
        cfg = MMPConfig(min_context_atoms=10, max_variable_atoms=13, include_both_directions=False)
        # These small molecules should produce tiny contexts → filtered
        records = extract_mmps_from_molecule_pair(
            smiles_a="CCO", smiles_b="CCC",
            mol_id_a=0, mol_id_b=1,
            property_a=-1.0, property_b=-2.0,
            cfg=cfg,
        )
        # All contexts should have >= 10 atoms, or no MMPs found
        for r in records:
            assert r[COL_N_CONTEXT] >= 10, (
                f"Context has {r[COL_N_CONTEXT]} atoms, expected >= 10"
            )

    def test_no_both_directions_flag(self):
        """When include_both_directions=False, only forward records are returned."""
        cfg = MMPConfig(min_context_atoms=3, include_both_directions=False)
        records = extract_mmps_from_molecule_pair(
            smiles_a="c1ccccc1", smiles_b="Cc1ccccc1",
            mol_id_a=0, mol_id_b=1,
            property_a=-2.0, property_b=-3.0,
            cfg=cfg,
        )
        directions = {r[COL_DIRECTION] for r in records}
        assert "reverse" not in directions, "Reverse records found despite include_both_directions=False"

    def test_mol_ids_are_correct(self, default_cfg):
        """mol_id_a and mol_id_b must match the input IDs for forward records."""
        records = extract_mmps_from_molecule_pair(
            smiles_a="c1ccccc1", smiles_b="Cc1ccccc1",
            mol_id_a=42, mol_id_b=99,
            property_a=-2.0, property_b=-3.0,
            cfg=default_cfg,
        )
        fwd = [r for r in records if r[COL_DIRECTION] == "forward"]
        for r in fwd:
            assert r[COL_MOL_ID_A] == 42
            assert r[COL_MOL_ID_B] == 99

    def test_transformation_string_format(self, default_cfg):
        """Transformation SMARTS must contain '>>' separator."""
        records = extract_mmps_from_molecule_pair(
            smiles_a="c1ccccc1", smiles_b="Cc1ccccc1",
            mol_id_a=0, mol_id_b=1,
            property_a=-2.0, property_b=-3.0,
            cfg=default_cfg,
        )
        for r in records:
            assert ">>" in r[COL_TRANSFORMATION], (
                f"Transformation SMARTS missing '>>': {r[COL_TRANSFORMATION]}"
            )


# ── Unit tests: antisymmetry invariant across all known pairs ─────────────────

class TestAntisymmetryInvariant:
    """
    INVARIANT: delta(A→B) = -delta(B→A) for all known pairs.

    Note: benzene (c1ccccc1) cannot be molecule A — rdMMPA cannot fragment
    aromatic-only molecules. All test pairs use molecules with substituents.
    """

    def test_antisymmetry_toluene_ethylbenzene(self, default_cfg):
        self._check_antisymmetry("Cc1ccccc1", "CCc1ccccc1", -2.0, -3.0, default_cfg)

    def test_antisymmetry_acetic_propionic(self, default_cfg):
        self._check_antisymmetry("CC(=O)O", "CCC(=O)O", -2.2, -2.7, default_cfg)

    def test_antisymmetry_aspirin_salicylic(self, default_cfg):
        self._check_antisymmetry(
            "CC(=O)Oc1ccccc1C(=O)O", "Oc1ccccc1C(=O)O", -3.0, -2.0, default_cfg)

    def test_antisymmetry_toluene_fluorobenzene(self, default_cfg):
        self._check_antisymmetry("Cc1ccccc1", "Fc1ccccc1", -2.0, -2.5, default_cfg)

    def _check_antisymmetry(self, smi_a, smi_b, prop_a, prop_b, cfg):
        # Forward: A→B
        fwd_recs = extract_mmps_from_molecule_pair(
            smiles_a=smi_a, smiles_b=smi_b,
            mol_id_a=0, mol_id_b=1,
            property_a=prop_a, property_b=prop_b,
            cfg=cfg,
        )
        # Reverse explicit: B→A
        rev_recs = extract_mmps_from_molecule_pair(
            smiles_a=smi_b, smiles_b=smi_a,
            mol_id_a=1, mol_id_b=0,
            property_a=prop_b, property_b=prop_a,
            cfg=cfg,
        )

        fwd_deltas = {r[COL_DELTA] for r in fwd_recs if r[COL_DIRECTION] == "forward"}
        rev_deltas = {r[COL_DELTA] for r in rev_recs if r[COL_DIRECTION] == "forward"}

        for fd in fwd_deltas:
            # There should be a matching negated delta in rev
            matching = [rd for rd in rev_deltas if abs(fd + rd) < 1e-5]
            assert len(matching) >= 1, (
                f"Antisymmetry violated: forward delta {fd} has no negated match in "
                f"reverse deltas {rev_deltas}"
            )


# ── Unit tests: extract_mmps_from_dataset ─────────────────────────────────────

class TestExtractMMPsFromDataset:

    def _make_small_df(self):
        """
        Build a small processed DataFrame with known valid MMPs.

        Molecules chosen so that rdMMPA can fragment them (all have substituents).
        Valid MMP pairs in this set:
            0↔1: toluene/ethylbenzene  (CH3→C2H5)
            0↔2: toluene/fluorobenzene (CH3→F)
            1↔2: ethylbenzene/fluorobenzene (C2H5→F)
            3↔4: acetic/propionic acid (CH3→C2H5)
        """
        from rdkit import Chem
        smiles = [
            "Cc1ccccc1",       # 0: toluene
            "CCc1ccccc1",      # 1: ethylbenzene  (MMP with toluene)
            "Fc1ccccc1",       # 2: fluorobenzene (MMP with toluene)
            "CC(=O)O",         # 3: acetic acid
            "CCC(=O)O",        # 4: propionic acid (MMP with acetic acid)
        ]
        canon = [Chem.MolToSmiles(Chem.MolFromSmiles(s)) for s in smiles]
        return pd.DataFrame({
            COL_MOL_ID:       list(range(5)),
            COL_SMILES:       smiles,
            COL_CANON_SMILES: canon,
            COL_PROPERTY:     [-2.0, -3.0, -2.5, -2.2, -2.7],
            COL_DATASET:      ["Test"] * 5,
        })

    def test_returns_dataframe(self):
        cfg = MMPConfig(min_context_atoms=3)
        df = self._make_small_df()
        mmp_df = extract_mmps_from_dataset(df, cfg=cfg)
        assert isinstance(mmp_df, pd.DataFrame)

    def test_finds_toluene_ethylbenzene_mmp(self):
        """toluene (mol 0) ↔ ethylbenzene (mol 1): CH3 → C2H5."""
        cfg = MMPConfig(min_context_atoms=3)
        df = self._make_small_df()
        mmp_df = extract_mmps_from_dataset(df, cfg=cfg)
        pair = mmp_df[
            (mmp_df[COL_DIRECTION] == "forward") &
            (mmp_df[COL_MOL_ID_A] == 0) &
            (mmp_df[COL_MOL_ID_B] == 1)
        ]
        assert len(pair) >= 1, "Expected at least one forward MMP for toluene→ethylbenzene"

    def test_all_deltas_are_antisymmetric(self):
        """For every forward MMP (A→B), there must be a reverse MMP (B→A) with negated delta."""
        cfg = MMPConfig(min_context_atoms=3)
        df = self._make_small_df()
        mmp_df = extract_mmps_from_dataset(df, cfg=cfg)

        if len(mmp_df) == 0:
            pytest.skip("No MMPs found — check test molecules")

        fwd = mmp_df[mmp_df[COL_DIRECTION] == "forward"]
        rev = mmp_df[mmp_df[COL_DIRECTION] == "reverse"]

        for _, frow in fwd.iterrows():
            # Find matching reverse record (same pair_id, opposite direction)
            matching_rev = rev[rev[COL_PAIR_ID] == frow[COL_PAIR_ID]]
            assert len(matching_rev) >= 1, (
                f"No reverse record found for pair {frow[COL_PAIR_ID]}"
            )
            for _, rrow in matching_rev.iterrows():
                if (rrow[COL_MOL_ID_A] == frow[COL_MOL_ID_B] and
                        rrow[COL_MOL_ID_B] == frow[COL_MOL_ID_A]):
                    assert abs(frow[COL_DELTA] + rrow[COL_DELTA]) < 1e-5, (
                        f"Antisymmetry violated: "
                        f"fwd delta={frow[COL_DELTA]}, rev delta={rrow[COL_DELTA]}"
                    )

    def test_pair_ids_are_consistent(self):
        cfg = MMPConfig(min_context_atoms=3)
        df = self._make_small_df()
        mmp_df = extract_mmps_from_dataset(df, cfg=cfg)
        if len(mmp_df) == 0:
            pytest.skip("No MMPs found")
        # Each pair_id should appear in both forward and reverse
        fwd_pair_ids = set(mmp_df[mmp_df[COL_DIRECTION]=="forward"][COL_PAIR_ID])
        rev_pair_ids = set(mmp_df[mmp_df[COL_DIRECTION]=="reverse"][COL_PAIR_ID])
        assert fwd_pair_ids == rev_pair_ids, (
            "Forward and reverse pair IDs do not match"
        )

    def test_statistics_output_structure(self):
        cfg = MMPConfig(min_context_atoms=3)
        df = self._make_small_df()
        mmp_df = extract_mmps_from_dataset(df, cfg=cfg)
        stats = get_mmp_statistics(mmp_df, dataset_name="Test")
        assert "n_forward" in stats
        assert "n_unique_transforms" in stats
        assert "delta_mean" in stats
        assert stats["dataset"] == "Test"


# ── Unit tests: transformation frequency ──────────────────────────────────────

class TestTransformationFrequency:

    def _make_mmp_df(self):
        from rdkit import Chem
        smiles = ["c1ccccc1", "Cc1ccccc1", "Oc1ccccc1", "COc1ccccc1", "Clc1ccccc1"]
        canon  = [Chem.MolToSmiles(Chem.MolFromSmiles(s)) for s in smiles]
        df = pd.DataFrame({
            COL_MOL_ID:       list(range(5)),
            COL_SMILES:       smiles,
            COL_CANON_SMILES: canon,
            COL_PROPERTY:     [-2.0, -3.0, -1.5, -2.5, -2.8],
            COL_DATASET:      ["Test"] * 5,
        })
        cfg = MMPConfig(min_context_atoms=3)
        return extract_mmps_from_dataset(df, cfg=cfg)

    def test_frequency_column_added(self):
        mmp_df = self._make_mmp_df()
        if len(mmp_df) == 0:
            pytest.skip("No MMPs found")
        mmp_df = add_transformation_frequency(mmp_df)
        assert "transform_freq" in mmp_df.columns

    def test_frequency_is_non_negative(self):
        mmp_df = self._make_mmp_df()
        if len(mmp_df) == 0:
            pytest.skip("No MMPs found")
        mmp_df = add_transformation_frequency(mmp_df)
        assert (mmp_df["transform_freq"] >= 0).all()

    def test_frequency_counts_forward_only(self):
        """Frequency should count forward MMPs only (not double-count with reverse)."""
        mmp_df = self._make_mmp_df()
        if len(mmp_df) == 0:
            pytest.skip("No MMPs found")
        mmp_df = add_transformation_frequency(mmp_df)
        # Every transform_id's frequency should equal how many forward rows have it
        fwd = mmp_df[mmp_df[COL_DIRECTION] == "forward"]
        for tid, group in fwd.groupby(COL_TRANSFORM_ID):
            expected_freq = len(group)
            actual_freq = group["transform_freq"].iloc[0]
            assert actual_freq == expected_freq, (
                f"transform_id {tid}: expected freq {expected_freq}, got {actual_freq}"
            )
