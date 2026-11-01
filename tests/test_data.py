"""Unit tests for the data pipeline (io, standardization, deduplication, validation)."""

from __future__ import annotations

import pandas as pd
import pytest

from paper1.data.io import (
    COL_MOL_ID, COL_SMILES, COL_PROPERTY, COL_DATASET,
    load_raw_dataset,
)
from paper1.data.standardization import (
    standardize_smiles, standardize_dataset,
    StandardizationConfig, COL_CANON_SMILES, COL_STD_FLAG,
)
from paper1.data.deduplication import deduplicate_dataset
from paper1.data.validation import validate_processed_dataset


# ─────────────────────────────────────────────────────────────────────────────
# io.py tests
# ─────────────────────────────────────────────────────────────────────────────

class TestLoadRawDataset:
    def test_file_not_found_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_raw_dataset(tmp_path / "nonexistent.csv", "Test")

    def test_missing_columns_raises(self, tmp_path):
        p = tmp_path / "bad.csv"
        pd.DataFrame({"SMILES": ["CCO"]}).to_csv(p, index=False)
        with pytest.raises(ValueError, match="Missing columns"):
            load_raw_dataset(p, "Test")

    def test_valid_file_loads_correctly(self, tmp_path):
        p = tmp_path / "good.csv"
        pd.DataFrame({"SMILES": ["CCO", "c1ccccc1"], "Y": [1.0, 2.0]}).to_csv(p, index=False)
        df = load_raw_dataset(p, "Test")
        assert len(df) == 2
        assert set(df.columns) >= {COL_MOL_ID, COL_SMILES, COL_PROPERTY, COL_DATASET}
        assert df[COL_DATASET].iloc[0] == "Test"

    def test_mol_ids_are_sequential(self, tmp_path):
        p = tmp_path / "data.csv"
        pd.DataFrame({"SMILES": ["CCO", "CCC", "CCCC"], "Y": [1.0, 2.0, 3.0]}).to_csv(p, index=False)
        df = load_raw_dataset(p, "Test")
        assert list(df[COL_MOL_ID]) == [0, 1, 2]

    def test_empty_file_raises(self, tmp_path):
        p = tmp_path / "empty.csv"
        pd.DataFrame({"SMILES": [], "Y": []}).to_csv(p, index=False)
        with pytest.raises(ValueError, match="empty"):
            load_raw_dataset(p, "Test")


# ─────────────────────────────────────────────────────────────────────────────
# standardization.py tests
# ─────────────────────────────────────────────────────────────────────────────

class TestStandardizeSmiles:
    def setup_method(self):
        self.cfg = StandardizationConfig(allowed_elements=None)

    def test_valid_smiles_returns_canon(self):
        result = standardize_smiles("CCO", self.cfg)
        assert result.flag is None
        assert result.canon_smiles is not None
        assert len(result.canon_smiles) > 0

    def test_invalid_smiles_flagged(self):
        result = standardize_smiles("INVALID_XXX", self.cfg)
        assert result.flag == "invalid_smiles"
        assert result.canon_smiles is None

    def test_canonical_form_is_deterministic(self):
        # Different representations of the same molecule → same canonical SMILES
        result1 = standardize_smiles("OCC", self.cfg)
        result2 = standardize_smiles("CCO", self.cfg)
        assert result1.canon_smiles == result2.canon_smiles

    def test_salt_removal(self):
        cfg = StandardizationConfig(remove_salts=True, allowed_elements=None)
        # Sodium acetate — should strip Na and keep acetate
        result = standardize_smiles("CC(=O)[O-].[Na+]", cfg)
        assert result.flag is None
        # Canonical SMILES should not contain Na
        if result.canon_smiles:
            assert "Na" not in result.canon_smiles

    def test_too_small_filtered(self):
        cfg = StandardizationConfig(min_heavy_atoms=5, allowed_elements=None)
        result = standardize_smiles("CC", cfg)  # ethane, 2 heavy atoms
        assert result.flag is not None
        assert "too_small" in result.flag

    def test_too_large_filtered(self):
        cfg = StandardizationConfig(max_heavy_atoms=5, allowed_elements=None)
        result = standardize_smiles("c1ccccc1CCO", cfg)  # 9 heavy atoms
        assert result.flag is not None
        assert "too_large" in result.flag

    def test_disallowed_element_filtered(self):
        cfg = StandardizationConfig(
            allowed_elements={"C", "H", "N", "O"},
            min_heavy_atoms=1,
        )
        # Fluorobenzene contains F
        result = standardize_smiles("c1ccc(F)cc1", cfg)
        assert result.flag is not None
        assert "disallowed" in result.flag


class TestStandardizeDataset:
    def test_returns_two_dataframes(self, tiny_raw_df):
        cfg = StandardizationConfig(allowed_elements=None)
        kept, removed = standardize_dataset(tiny_raw_df, cfg)
        assert isinstance(kept, pd.DataFrame)
        assert isinstance(removed, pd.DataFrame)
        assert len(kept) + len(removed) == len(tiny_raw_df)

    def test_kept_has_canon_smiles(self, tiny_raw_df):
        cfg = StandardizationConfig(allowed_elements=None)
        kept, _ = standardize_dataset(tiny_raw_df, cfg)
        assert COL_CANON_SMILES in kept.columns
        assert kept[COL_CANON_SMILES].notna().all()

    def test_removed_has_flag(self, tiny_raw_df):
        # Inject one invalid SMILES
        bad = tiny_raw_df.copy()
        bad.loc[0, COL_SMILES] = "INVALID"
        cfg = StandardizationConfig(allowed_elements=None)
        kept, removed = standardize_dataset(bad, cfg)
        assert len(removed) >= 1
        assert COL_STD_FLAG in removed.columns
        assert removed[COL_STD_FLAG].notna().all()

    def test_missing_property_removed(self, tiny_raw_df):
        bad = tiny_raw_df.copy()
        bad.loc[0, COL_PROPERTY] = float("nan")
        cfg = StandardizationConfig(allowed_elements=None)
        kept, removed = standardize_dataset(bad, cfg)
        assert len(removed) >= 1
        assert any("missing_property" in str(f) for f in removed[COL_STD_FLAG])


# ─────────────────────────────────────────────────────────────────────────────
# deduplication.py tests
# ─────────────────────────────────────────────────────────────────────────────

class TestDeduplication:
    def _make_canon_df(self, smiles_list, properties):
        from paper1.data.standardization import COL_CANON_SMILES
        from rdkit import Chem
        return pd.DataFrame({
            COL_MOL_ID:       list(range(len(smiles_list))),
            COL_SMILES:       smiles_list,
            COL_CANON_SMILES: [Chem.MolToSmiles(Chem.MolFromSmiles(s)) for s in smiles_list],
            COL_PROPERTY:     properties,
            COL_DATASET:      ["Test"] * len(smiles_list),
        })

    def test_no_duplicates_unchanged(self):
        df = self._make_canon_df(["CCO", "CCC", "CCCC"], [1.0, 2.0, 3.0])
        deduped, dups = deduplicate_dataset(df)
        assert len(deduped) == 3
        assert len(dups) == 0

    def test_exact_duplicates_removed(self):
        # Same SMILES, same property
        df = self._make_canon_df(
            ["CCO", "CCO", "CCC"],
            [1.0, 1.0, 2.0]
        )
        deduped, dups = deduplicate_dataset(df)
        assert len(deduped) == 2
        assert len(dups) == 1

    def test_duplicate_different_smiles_same_canonical(self):
        # OCC and CCO are the same molecule
        df = self._make_canon_df(
            ["OCC", "CCO", "CCC"],
            [1.0, 1.2, 2.0]
        )
        deduped, dups = deduplicate_dataset(df, conflict_strategy="median")
        assert len(deduped) == 2

    def test_mol_ids_reassigned_sequentially(self):
        df = self._make_canon_df(
            ["CCO", "CCO", "CCC", "CCCC"],
            [1.0, 1.0, 2.0, 3.0]
        )
        deduped, _ = deduplicate_dataset(df)
        assert list(deduped[COL_MOL_ID]) == list(range(len(deduped)))


# ─────────────────────────────────────────────────────────────────────────────
# validation.py tests
# ─────────────────────────────────────────────────────────────────────────────

class TestValidation:
    def _big_enough_df(self, tiny_canon_df):
        """Return a DataFrame replicated to pass the minimum size check."""
        import numpy as np
        from paper1.data.standardization import COL_CANON_SMILES
        from rdkit import Chem
        # Generate 60 unique molecules: alkanes C3 to C62
        smiles = [f"{'C'*(i+3)}" for i in range(60)]
        mols   = [Chem.MolFromSmiles(s) for s in smiles]
        canon  = [Chem.MolToSmiles(m) for m in mols if m is not None]
        return pd.DataFrame({
            COL_MOL_ID:       list(range(len(canon))),
            COL_SMILES:       canon,
            COL_CANON_SMILES: canon,
            COL_PROPERTY:     np.random.default_rng(0).normal(size=len(canon)).tolist(),
            COL_DATASET:      ["Test"] * len(canon),
        })

    def test_valid_df_passes(self, tiny_canon_df):
        big = self._big_enough_df(tiny_canon_df)
        result = validate_processed_dataset(big, "Test")
        assert result["passed"], f"Validation failed: {result['errors']}"

    def test_missing_canon_smiles_fails(self, tiny_canon_df):
        bad = tiny_canon_df.copy()
        bad.loc[0, COL_CANON_SMILES] = None
        result = validate_processed_dataset(bad, "Test")
        assert not result["passed"]

    def test_duplicate_smiles_fails(self, tiny_canon_df):
        # Force a duplicate by copying a row
        bad = pd.concat([tiny_canon_df, tiny_canon_df.iloc[[0]]], ignore_index=True)
        result = validate_processed_dataset(bad, "Test")
        assert not result["passed"]

    def test_missing_property_fails(self, tiny_canon_df):
        import numpy as np
        bad = tiny_canon_df.copy()
        bad.loc[0, COL_PROPERTY] = np.nan
        result = validate_processed_dataset(bad, "Test")
        assert not result["passed"]
