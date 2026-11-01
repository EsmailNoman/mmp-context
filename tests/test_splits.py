"""
Tests for all split strategies and leakage checks.

Every split type is tested for:
    1. Correct partition sizes
    2. No molecule overlap between partitions
    3. No pair leakage (exact pairs and reverse pairs)
    4. Split-specific OOD guarantee (scaffold/transformation separation)
    5. Reproducibility (same seed → same result)
    6. Low-data subsampling correctness
"""

from __future__ import annotations

import pandas as pd
import pytest
import numpy as np
from rdkit import Chem

from paper1.data.io import COL_MOL_ID, COL_SMILES, COL_PROPERTY, COL_DATASET
from paper1.data.standardization import COL_CANON_SMILES
from paper1.data.mmp import (
    extract_mmps_from_dataset, add_transformation_frequency, MMPConfig,
    COL_MOL_ID_A, COL_MOL_ID_B, COL_DIRECTION, COL_TRANSFORM_ID, COL_PAIR_ID,
)
from paper1.splits import (
    random_split, scaffold_split, transformation_split,
    split_rare_transformations, low_data_split, build_all_low_data_splits,
    SplitResult, TRAIN, VAL, TEST,
    audit_molecule_leakage, audit_pair_leakage, audit_molecule_identity,
    run_full_leakage_audit, get_partition_mmp_dfs,
    verify_scaffold_separation, verify_transformation_separation,
    get_transformation_ood_partitions, DEFAULT_FRACTIONS,
)


# ── Shared fixtures ────────────────────────────────────────────────────────────

def make_mol_df(n: int = 50, seed: int = 0) -> pd.DataFrame:
    """Generate a molecule DataFrame with n diverse substituted benzenes."""
    rng = np.random.default_rng(seed)
    substituents = ["C", "CC", "CCC", "F", "Cl", "Br", "O", "N", "OC", "NC"]
    smiles, canon = [], []
    for i in range(n):
        sub = substituents[i % len(substituents)]
        smi = f"{sub}c1ccccc1"
        mol = Chem.MolFromSmiles(smi)
        can = Chem.MolToSmiles(mol, canonical=True) if mol else smi
        smiles.append(smi)
        canon.append(can)

    return pd.DataFrame({
        COL_MOL_ID:       list(range(n)),
        COL_SMILES:       smiles,
        COL_CANON_SMILES: canon,
        COL_PROPERTY:     rng.normal(-2.0, 0.5, n).tolist(),
        COL_DATASET:      ["Test"] * n,
    })


def make_mmp_df(mol_df: pd.DataFrame) -> pd.DataFrame:
    """Extract real MMPs from a molecule DataFrame."""
    cfg = MMPConfig(min_context_atoms=3, include_both_directions=True)
    return extract_mmps_from_dataset(mol_df, cfg=cfg)


@pytest.fixture(scope="module")
def mol_df_50():
    return make_mol_df(50)


@pytest.fixture(scope="module")
def mmp_df_50(mol_df_50):
    mmp = make_mmp_df(mol_df_50)
    if len(mmp) == 0:
        pytest.skip("No MMPs found in test molecule set")
    return mmp


# ── Random split tests ─────────────────────────────────────────────────────────

class TestRandomSplit:

    def test_returns_split_result(self, mol_df_50):
        split = random_split(mol_df_50, seed=42)
        assert isinstance(split, SplitResult)

    def test_partitions_cover_all_molecules(self, mol_df_50):
        split = random_split(mol_df_50, seed=42)
        all_ids = set(mol_df_50[COL_MOL_ID].tolist())
        split_ids = set(split.train_ids() + split.val_ids() + split.test_ids())
        assert split_ids == all_ids

    def test_no_molecule_overlap(self, mol_df_50):
        split = random_split(mol_df_50, seed=42)
        result = audit_molecule_leakage(split)
        assert result.passed, f"Molecule overlap detected: {result.errors}"

    def test_approximate_fractions(self, mol_df_50):
        n = len(mol_df_50)
        split = random_split(mol_df_50, train_frac=0.8, val_frac=0.1, test_frac=0.1, seed=42)
        # Allow ±5 molecules tolerance
        assert abs(len(split.train_ids()) - round(n * 0.8)) <= 5
        assert abs(len(split.test_ids())  - round(n * 0.1)) <= 5

    def test_reproducible_with_same_seed(self, mol_df_50):
        s1 = random_split(mol_df_50, seed=42)
        s2 = random_split(mol_df_50, seed=42)
        assert s1.train_ids() == s2.train_ids()
        assert s1.test_ids()  == s2.test_ids()

    def test_different_seeds_give_different_splits(self, mol_df_50):
        s1 = random_split(mol_df_50, seed=42)
        s2 = random_split(mol_df_50, seed=99)
        assert s1.train_ids() != s2.train_ids()

    def test_fracs_must_sum_to_one(self, mol_df_50):
        with pytest.raises(ValueError, match="must equal 1.0"):
            random_split(mol_df_50, train_frac=0.7, val_frac=0.1, test_frac=0.1)

    def test_save_and_load(self, mol_df_50, tmp_path):
        split = random_split(mol_df_50, seed=42)
        p = tmp_path / "split.json"
        split.save(p)
        loaded = SplitResult.load(p)
        assert sorted(loaded.train_ids()) == sorted(split.train_ids())
        assert loaded.metadata["seed"] == 42


# ── Leakage audit tests ────────────────────────────────────────────────────────

class TestLeakageAudit:

    def test_no_leakage_in_clean_split(self, mol_df_50, mmp_df_50):
        split = random_split(mol_df_50, seed=42)
        # Should not raise
        audit = run_full_leakage_audit(mol_df_50, mmp_df_50, split, "test")
        assert audit["all_passed"]

    def test_molecule_leakage_detected(self, mol_df_50):
        """Artificially introduce molecule overlap."""
        split = random_split(mol_df_50, seed=42)
        # Inject a test molecule into train
        bad_mol_ids = {
            TRAIN: split.train_ids() + [split.test_ids()[0]],  # overlap!
            VAL:   split.val_ids(),
            TEST:  split.test_ids(),
        }
        bad_split = SplitResult(mol_ids=bad_mol_ids)
        result = audit_molecule_leakage(bad_split)
        assert not result.passed
        assert len(result.errors) > 0

    def test_pair_leakage_detected(self, mmp_df_50):
        """Artificially place a pair in both train and test MMP DataFrames."""
        if len(mmp_df_50) < 2:
            pytest.skip("Not enough MMPs")
        train_mmp = mmp_df_50.head(10).copy()
        test_mmp  = mmp_df_50.head(5).copy()  # first 5 rows overlap with train
        result = audit_pair_leakage(train_mmp, test_mmp)
        assert not result.passed
        assert any("leakage" in e.lower() or "overlap" in e.lower()
                   for e in result.errors)

    def test_reverse_pair_leakage_detected(self, mmp_df_50):
        """
        Detect when (A→B) is in train and (B→A) is in test.
        Construct explicit leakage: take a forward pair and put its
        reverse in the test set alongside the forward in train.
        """
        fwd = mmp_df_50[mmp_df_50[COL_DIRECTION] == "forward"].head(5).copy()
        if len(fwd) == 0:
            pytest.skip("Not enough MMPs")

        # Build a reverse copy by swapping mol_id_a ↔ mol_id_b
        rev = fwd.copy()
        rev[COL_MOL_ID_A] = fwd[COL_MOL_ID_B].values
        rev[COL_MOL_ID_B] = fwd[COL_MOL_ID_A].values
        rev[COL_DIRECTION] = "forward"   # label as forward to trigger check

        # train has original forward, test has swapped (= reverse) pairs
        result = audit_pair_leakage(fwd, rev)
        assert not result.passed, (
            "Reverse-pair leakage should have been detected"
        )
        assert any("reverse" in e.lower() for e in result.errors)

    def test_pair_leakage_after_correct_split(self, mol_df_50, mmp_df_50):
        """After correct molecule-level split, no pair should leak."""
        split = random_split(mol_df_50, seed=42)
        partitions = get_partition_mmp_dfs(mmp_df_50, split)
        result = audit_pair_leakage(partitions[TRAIN], partitions[TEST])
        assert result.passed, f"Pair leakage in clean split: {result.errors}"


# ── Scaffold split tests ───────────────────────────────────────────────────────

class TestScaffoldSplit:

    def test_returns_split_result(self, mol_df_50):
        split = scaffold_split(mol_df_50, seed=42)
        assert isinstance(split, SplitResult)

    def test_no_molecule_overlap(self, mol_df_50):
        split = scaffold_split(mol_df_50, seed=42)
        result = audit_molecule_leakage(split)
        assert result.passed

    def test_scaffold_separation(self, mol_df_50):
        """No scaffold should appear in both train and test."""
        split = scaffold_split(mol_df_50, seed=42)
        sep = verify_scaffold_separation(mol_df_50, split)
        assert sep["ok"], (
            f"Scaffold overlap: {sep['n_overlapping_scaffolds']} scaffolds "
            f"in both train and test"
        )

    def test_covers_all_molecules(self, mol_df_50):
        split = scaffold_split(mol_df_50, seed=42)
        all_ids = set(mol_df_50[COL_MOL_ID].tolist())
        split_ids = set(split.train_ids() + split.val_ids() + split.test_ids())
        assert split_ids == all_ids

    def test_metadata_contains_scaffold_counts(self, mol_df_50):
        split = scaffold_split(mol_df_50, seed=42)
        assert "n_scaffolds_total" in split.metadata
        assert "n_scaffolds_train" in split.metadata
        assert split.metadata["n_scaffolds_test"] > 0

    def test_reproducible(self, mol_df_50):
        s1 = scaffold_split(mol_df_50, seed=42)
        s2 = scaffold_split(mol_df_50, seed=42)
        assert sorted(s1.train_ids()) == sorted(s2.train_ids())


# ── Transformation split tests ─────────────────────────────────────────────────

class TestTransformationSplit:

    def test_returns_transform_partition(self, mmp_df_50, mol_df_50):
        from paper1.data.mmp import COL_DIRECTION
        fwd = mmp_df_50[mmp_df_50[COL_DIRECTION] == "forward"]
        tp, meta = transformation_split(fwd, test_frac=0.2, val_frac=0.1, seed=42)
        assert TRAIN in tp
        assert VAL in tp
        assert TEST in tp

    def test_no_transformation_overlap(self, mmp_df_50, mol_df_50):
        """No transform_id should appear in both train and test."""
        fwd = mmp_df_50[mmp_df_50[COL_DIRECTION] == "forward"]
        tp, _ = transformation_split(fwd, seed=42)
        overlap = tp[TRAIN] & tp[TEST]
        assert len(overlap) == 0, f"Transform IDs in both train and test: {len(overlap)}"

    def test_all_transforms_assigned(self, mmp_df_50):
        """All transformation IDs must be in exactly one partition."""
        fwd = mmp_df_50[mmp_df_50[COL_DIRECTION] == "forward"]
        all_tids = set(fwd[COL_TRANSFORM_ID].unique())
        tp, _ = transformation_split(fwd, seed=42)
        assigned = tp[TRAIN] | tp[VAL] | tp[TEST]
        assert all_tids == assigned, (
            f"Missing transforms: {all_tids - assigned}, "
            f"Extra: {assigned - all_tids}"
        )

    def test_separation_in_filtered_mmps(self, mmp_df_50, mol_df_50):
        """After filtering MMPs by transform partition, no overlap should exist."""
        fwd = mmp_df_50[mmp_df_50[COL_DIRECTION] == "forward"]
        tp, _ = transformation_split(fwd, seed=42)
        mol_split = random_split(mol_df_50, seed=42)
        partitions = get_transformation_ood_partitions(mmp_df_50, mol_split, tp)
        sep = verify_transformation_separation(partitions[TRAIN], partitions[TEST])
        assert sep["ok"]

    def test_reproducible(self, mmp_df_50):
        fwd = mmp_df_50[mmp_df_50[COL_DIRECTION] == "forward"]
        tp1, _ = transformation_split(fwd, seed=42)
        tp2, _ = transformation_split(fwd, seed=42)
        assert tp1[TEST] == tp2[TEST]


# ── Rare-transformation split tests ───────────────────────────────────────────

class TestRareSplit:

    def test_partitions_are_disjoint(self, mmp_df_50, mol_df_50):
        mol_split = random_split(mol_df_50, seed=42)
        from paper1.splits.base import derive_pairs_for_partition
        train_mmp = derive_pairs_for_partition(mmp_df_50, mol_split.train_ids())
        test_mmp  = derive_pairs_for_partition(mmp_df_50, mol_split.test_ids())

        if len(test_mmp) == 0:
            pytest.skip("Empty test partition")

        rare, common, meta = split_rare_transformations(
            train_mmp, test_mmp, rare_threshold=5
        )
        # rare + common should equal total test
        assert len(rare) + len(common) == len(test_mmp)

    def test_rare_threshold_respected(self, mmp_df_50, mol_df_50):
        from paper1.splits.base import derive_pairs_for_partition
        mol_split = random_split(mol_df_50, seed=42)
        train_mmp = derive_pairs_for_partition(mmp_df_50, mol_split.train_ids())
        test_mmp  = derive_pairs_for_partition(mmp_df_50, mol_split.test_ids())

        if len(test_mmp) == 0 or len(train_mmp) == 0:
            pytest.skip("Empty partition")

        threshold = 3
        rare, common, meta = split_rare_transformations(
            train_mmp, test_mmp, rare_threshold=threshold
        )
        # Every pair in `rare` should have a transformation with freq ≤ threshold
        from paper1.data.mmp import COL_DIRECTION
        train_fwd = train_mmp[train_mmp[COL_DIRECTION] == "forward"]
        freq = train_fwd[COL_TRANSFORM_ID].value_counts().to_dict()
        for _, row in rare.iterrows():
            f = freq.get(row[COL_TRANSFORM_ID], 0)
            assert f <= threshold, (
                f"Pair in rare split has training freq {f} > threshold {threshold}"
            )

    def test_metadata_keys_present(self, mmp_df_50, mol_df_50):
        from paper1.splits.base import derive_pairs_for_partition
        mol_split = random_split(mol_df_50, seed=42)
        train_mmp = derive_pairs_for_partition(mmp_df_50, mol_split.train_ids())
        test_mmp  = derive_pairs_for_partition(mmp_df_50, mol_split.test_ids())
        if len(test_mmp) == 0:
            pytest.skip("Empty test partition")
        _, _, meta = split_rare_transformations(train_mmp, test_mmp)
        for key in ["rare_threshold", "n_rare_test", "n_common_test", "frac_rare"]:
            assert key in meta


# ── Low-data split tests ───────────────────────────────────────────────────────

class TestLowDataSplit:

    def test_val_test_unchanged(self, mol_df_50):
        base = random_split(mol_df_50, seed=42)
        ld   = low_data_split(base, fraction=0.5, seed=42)
        assert sorted(ld.val_ids())  == sorted(base.val_ids())
        assert sorted(ld.test_ids()) == sorted(base.test_ids())

    def test_train_is_subset_of_base_train(self, mol_df_50):
        base = random_split(mol_df_50, seed=42)
        ld   = low_data_split(base, fraction=0.5, seed=42)
        assert set(ld.train_ids()).issubset(set(base.train_ids()))

    def test_correct_fraction(self, mol_df_50):
        base = random_split(mol_df_50, seed=42)
        n_base_train = len(base.train_ids())
        for frac in [0.1, 0.25, 0.5, 1.0]:
            ld = low_data_split(base, fraction=frac, seed=42)
            expected = round(n_base_train * frac)
            actual   = len(ld.train_ids())
            assert abs(actual - expected) <= 1, (
                f"fraction={frac}: expected ~{expected}, got {actual}"
            )

    def test_fraction_one_equals_base_train(self, mol_df_50):
        base = random_split(mol_df_50, seed=42)
        ld   = low_data_split(base, fraction=1.0, seed=42)
        assert sorted(ld.train_ids()) == sorted(base.train_ids())

    def test_invalid_fraction_raises(self, mol_df_50):
        base = random_split(mol_df_50, seed=42)
        with pytest.raises(ValueError):
            low_data_split(base, fraction=0.0)
        with pytest.raises(ValueError):
            low_data_split(base, fraction=1.5)

    def test_reproducible(self, mol_df_50):
        base = random_split(mol_df_50, seed=42)
        ld1  = low_data_split(base, fraction=0.25, seed=42)
        ld2  = low_data_split(base, fraction=0.25, seed=42)
        assert sorted(ld1.train_ids()) == sorted(ld2.train_ids())

    def test_build_all_fractions(self, mol_df_50):
        base = random_split(mol_df_50, seed=42)
        splits = build_all_low_data_splits(base, fractions=[0.1, 0.5, 1.0], seed=42)
        assert set(splits.keys()) == {0.1, 0.5, 1.0}
        # Monotonically increasing train sizes
        sizes = [len(splits[f].train_ids()) for f in [0.1, 0.5, 1.0]]
        assert sizes[0] <= sizes[1] <= sizes[2]

    def test_no_leakage_after_subsampling(self, mol_df_50, mmp_df_50):
        base = random_split(mol_df_50, seed=42)
        ld   = low_data_split(base, fraction=0.25, seed=42)
        # Leakage audit: subsampled train should not overlap with test
        result = audit_molecule_leakage(ld)
        assert result.passed
