"""Shared pytest fixtures for paper1 tests."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

# Make src importable in tests
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from paper1.data.io import COL_MOL_ID, COL_SMILES, COL_PROPERTY, COL_DATASET


def pytest_configure(config):
    """Register custom marks."""
    config.addinivalue_line(
        "markers",
        "slow: marks tests that take > 5 seconds (deselect with -m 'not slow')"
    )


@pytest.fixture
def tiny_raw_df() -> pd.DataFrame:
    """A minimal raw dataset DataFrame (5 molecules, valid)."""
    return pd.DataFrame({
        COL_MOL_ID:   [0, 1, 2, 3, 4],
        COL_SMILES:   [
            "CCO",                    # ethanol
            "c1ccccc1",               # benzene
            "CC(=O)O",                # acetic acid
            "CC(C)Cc1ccc(cc1)C(C)C(=O)O",  # ibuprofen
            "c1ccc(cc1)Cl",           # chlorobenzene
        ],
        COL_PROPERTY: [-3.18, -2.01, -2.54, -3.89, -3.22],
        COL_DATASET:  ["TestSet"] * 5,
    })


@pytest.fixture
def tiny_canon_df(tiny_raw_df) -> pd.DataFrame:
    """A standardized DataFrame with canon_smiles column."""
    from paper1.data.standardization import standardize_dataset, StandardizationConfig
    cfg = StandardizationConfig(allowed_elements=None)  # allow all elements
    kept, _ = standardize_dataset(tiny_raw_df, cfg=cfg)
    return kept


@pytest.fixture
def mmp_smiles_pair():
    """A known MMP pair: aspirin and its des-methyl analogue."""
    return {
        "mol_a": "CC(=O)Oc1ccccc1C(=O)O",    # aspirin
        "mol_b": "Oc1ccccc1C(=O)O",           # salicylic acid
        # transformation: CH3CO → H  (N-acetylation removal)
        "delta_property": 0.5,                  # hypothetical
    }
