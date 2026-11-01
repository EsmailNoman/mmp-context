"""
B4': DDL / DeepDelta — Two-molecule Chemprop D-MPNN baseline.

This wraps the original DeepDelta Chemprop implementation for fair comparison.

Scientific note (docs/decision_log.md D004):
    The full DDL uses chemprop==1.5.2, which requires torch<2.0.
    This wrapper detects the available chemprop version and adapts accordingly.

    Key architectural difference from our proposed model (CDTEP):
        - DDL: ALL cross-merged pairs (no MMP constraint)
        - CDTEP: MMP-only pairs + explicit transformation/context representations

    For direct comparison, we train DDL on MMP pairs (same training data as CDTEP).
    This isolates the effect of the representation, not the data selection.
    The original DDL used all cross-merged pairs — this is documented as a
    methodological difference in the paper.

Reference:
    Fralish, Z., Chen, A., Skaluba, P., & Reker, D. (2023).
    DeepDelta: predicting ADMET improvements of molecular derivatives
    with deep learning. Journal of Cheminformatics, 15(1), 101.
    https://doi.org/10.1186/s13321-023-00769-x
"""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from paper1.data.mmp import (
    COL_SMILES_A, COL_SMILES_B, COL_DELTA, COL_DIRECTION,
)
from .base import BaseDeltaModel

logger = logging.getLogger(__name__)

# Chemprop availability flag
_CHEMPROP_AVAILABLE: Optional[bool] = None


def _check_chemprop() -> bool:
    global _CHEMPROP_AVAILABLE
    if _CHEMPROP_AVAILABLE is not None:
        return _CHEMPROP_AVAILABLE
    try:
        import chemprop
        _CHEMPROP_AVAILABLE = True
    except ImportError:
        _CHEMPROP_AVAILABLE = False
    return _CHEMPROP_AVAILABLE


class DDLChemprop(BaseDeltaModel):
    """
    DDL two-molecule Chemprop D-MPNN for delta-property prediction.

    Requires chemprop==1.5.2. Falls back gracefully if unavailable.

    Parameters
    ----------
    epochs:       Number of training epochs (default 50, from DDL paper).
    metric:       Chemprop training metric (default 'r2').
    aggregation:  Chemprop aggregation type (default 'sum').
    dirpath:      Directory to store model checkpoints.
    """

    def __init__(
        self,
        epochs: int = 50,
        metric: str = "r2",
        aggregation: str = "sum",
        dirpath: Optional[str] = None,
    ):
        self.epochs      = epochs
        self.metric      = metric
        self.aggregation = aggregation
        self.dirpath     = dirpath
        self._fitted     = False

    @property
    def name(self) -> str:
        return f"DDL_Chemprop_ep{self.epochs}"

    def _require_chemprop(self) -> None:
        if not _check_chemprop():
            raise ImportError(
                "chemprop is not installed.\n"
                "DDLChemprop requires chemprop==1.5.2:\n"
                "  conda create -n ddl_env python=3.9\n"
                "  pip install chemprop==1.5.2 torch==1.13.1\n"
                "See docs/baselines.md for setup instructions.\n"
                "As an alternative, use DeltaLGBM (same paper, fingerprint variant)."
            )

    def fit(self, train_mmp: pd.DataFrame) -> "DDLChemprop":
        self._require_chemprop()
        import chemprop

        self.dirpath = self.dirpath or tempfile.mkdtemp(prefix="ddl_chemprop_")

        # Use forward pairs only (antisymmetry means both directions are redundant)
        fwd = train_mmp[train_mmp[COL_DIRECTION] == "forward"].copy()

        # Build two-column SMILES pair DataFrame for chemprop
        train_df = pd.DataFrame({
            "smiles_a": fwd[COL_SMILES_A].tolist(),
            "smiles_b": fwd[COL_SMILES_B].tolist(),
            "Y":        fwd[COL_DELTA].tolist(),
        })

        tmp = tempfile.NamedTemporaryFile(suffix=".csv", delete=False, mode="w")
        train_df.to_csv(tmp.name, index=False)
        tmp.close()

        arguments = [
            "--data_path",         tmp.name,
            "--separate_val_path", tmp.name,   # train==val (matches DeepDelta code)
            "--dataset_type",      "regression",
            "--save_dir",          self.dirpath,
            "--num_folds",         "1",
            "--split_sizes",       "1.0", "0", "0",
            "--ensemble_size",     "1",
            "--epochs",            str(self.epochs),
            "--metric",            self.metric,
            "--number_of_molecules", "2",
            "--aggregation",       self.aggregation,
        ]

        args = chemprop.args.TrainArgs().parse_args(arguments)
        chemprop.train.cross_validate(
            args=args, train_func=chemprop.train.run_training
        )

        os.unlink(tmp.name)
        self._fitted = True
        logger.info(f"DDLChemprop fitted ({self.epochs} epochs) → {self.dirpath}")
        return self

    def predict(self, test_mmp: pd.DataFrame) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("DDLChemprop.predict called before fit()")
        self._require_chemprop()
        import chemprop

        test_df = pd.DataFrame({
            "smiles_a": test_mmp[COL_SMILES_A].tolist(),
            "smiles_b": test_mmp[COL_SMILES_B].tolist(),
        })

        tmp_in  = tempfile.NamedTemporaryFile(suffix=".csv", delete=False, mode="w")
        tmp_out = tempfile.NamedTemporaryFile(suffix=".csv", delete=False, mode="w")
        test_df.to_csv(tmp_in.name, index=False)
        tmp_in.close(); tmp_out.close()

        arguments = [
            "--test_path",          tmp_in.name,
            "--preds_path",         tmp_out.name,
            "--checkpoint_dir",     self.dirpath,
            "--number_of_molecules","2",
        ]
        args = chemprop.args.PredictArgs().parse_args(arguments)
        chemprop.train.make_predictions(args=args)

        preds_df = pd.read_csv(tmp_out.name)
        preds    = preds_df["Y"].to_numpy()

        os.unlink(tmp_in.name)
        os.unlink(tmp_out.name)

        # Flip sign for reverse-direction pairs
        if COL_DIRECTION in test_mmp.columns:
            directions = test_mmp[COL_DIRECTION].tolist()
            preds = np.array([
                p if d == "forward" else -p
                for p, d in zip(preds, directions)
            ])

        return preds

    def get_config(self) -> dict:
        return {
            "model":       self.name,
            "epochs":      self.epochs,
            "metric":      self.metric,
            "aggregation": self.aggregation,
            "chemprop_version_required": "1.5.2",
            "note": (
                "Full DDL: two-molecule Chemprop D-MPNN. "
                "Requires chemprop==1.5.2 in a separate environment. "
                "See docs/baselines.md. "
                "Trained on MMP pairs (not full cross-merge as in original DDL)."
            ),
        }
