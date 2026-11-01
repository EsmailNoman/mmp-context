"""
Fingerprint-pair Random Forest models.

This module covers several related baselines and ablation variants
that differ only in which input features are used:

    B3  — RF Pair (full pair fingerprint):  [FP(A) ‖ FP(B) ‖ |FP(A)−FP(B)|]
    B5  — Transformation-only:              [FP(var_A) ‖ FP(var_B)]
    B6  — Context-only:                     [FP(context)]
    Abl — Mol+Transform:                    [FP(A) ‖ FP(B) ‖ FP(var_A) ‖ FP(var_B)]
    Abl — Mol+Context:                      [FP(A) ‖ FP(B) ‖ FP(context)]
    Abl — Transform+Context:                [FP(var_A) ‖ FP(var_B) ‖ FP(context)]
    Full— All components:                   [FP(A) ‖ FP(B) ‖ FP(var_A) ‖ FP(var_B) ‖ FP(context)]

All are trained to directly predict ΔProperty from paired fingerprints.

The feature_set parameter controls which components are included,
matching the ablation matrix in docs/research_specification.md §19.
"""

from __future__ import annotations

import logging
from typing import Literal, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from paper1.data.mmp import COL_DELTA, COL_DIRECTION
from paper1.data.transformations import build_feature_matrix
from .base import BaseDeltaModel

logger = logging.getLogger(__name__)

FeatureSet = Literal[
    "mol_pair_diff",      # B3: [FP(A) ‖ FP(B) ‖ |FP(A)−FP(B)|]
    "mol_pair",           # [FP(A) ‖ FP(B)]
    "transform_only",     # B5: [FP(var_A) ‖ FP(var_B)]
    "context_only",       # B6: [FP(context)]
    "mol_transform",      # ablation: mol + transform, no context
    "mol_context",        # ablation: mol + context, no transform
    "transform_context",  # ablation: transform + context, no mol
    "all",                # full: all components
]


class RFPairModel(BaseDeltaModel):
    """
    Random Forest trained directly on ΔProperty from paired fingerprints.

    Parameters
    ----------
    feature_set:
        Which fingerprint components to include (see module docstring).
    mol_fp_bits:
        Bits for molecule A/B fingerprints.
    transform_fp_bits:
        Bits for variable-region fingerprints.
    context_fp_bits:
        Bits for context/scaffold fingerprint.
    n_estimators:
        RF ensemble size.
    random_state:
        RF random seed.
    """

    def __init__(
        self,
        feature_set: FeatureSet = "mol_pair_diff",
        mol_fp_bits: int = 2048,
        transform_fp_bits: int = 1024,
        context_fp_bits: int = 1024,
        n_estimators: int = 500,
        random_state: int = 42,
    ):
        self.feature_set       = feature_set
        self.mol_fp_bits       = mol_fp_bits
        self.transform_fp_bits = transform_fp_bits
        self.context_fp_bits   = context_fp_bits
        self.n_estimators      = n_estimators
        self.random_state      = random_state
        self._model = RandomForestRegressor(
            n_estimators=n_estimators,
            n_jobs=-1,
            random_state=random_state,
        )
        self._fitted = False

    @property
    def name(self) -> str:
        return f"RF_{self.feature_set}"

    def _build_X(self, mmp_df: pd.DataFrame) -> tuple[np.ndarray, list]:
        """Build feature matrix and return (X, valid_indices)."""
        X, y, valid_idx = build_feature_matrix(
            mmp_df,
            feature_set=self.feature_set,
            mol_fp_bits=self.mol_fp_bits,
            transform_fp_bits=self.transform_fp_bits,
            context_fp_bits=self.context_fp_bits,
        )
        return X, valid_idx

    def fit(self, train_mmp: pd.DataFrame) -> "RFPairModel":
        # Train on forward pairs only (reverse are redundant due to antisymmetry)
        fwd = train_mmp[train_mmp[COL_DIRECTION] == "forward"].reset_index(drop=True)

        if len(fwd) == 0:
            raise ValueError("No forward training pairs — cannot fit RF model")

        X, valid_idx = self._build_X(fwd)
        y = fwd.iloc[valid_idx][COL_DELTA].to_numpy()

        n_skip = len(fwd) - len(valid_idx)
        if n_skip > 0:
            logger.warning(f"{self.name}: skipped {n_skip} rows with invalid fingerprints")

        logger.info(f"{self.name}: fitting on {len(valid_idx)} pairs, X.shape={X.shape}")
        self._model.fit(X, y)
        self._fitted = True
        logger.info(f"{self.name}: fitted.")
        return self

    def predict(self, test_mmp: pd.DataFrame) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError(f"{self.name}.predict called before fit()")

        test_reset = test_mmp.reset_index(drop=True)
        X, valid_idx = self._build_X(test_reset)

        preds = np.full(len(test_mmp), np.nan)
        if len(valid_idx) == 0:
            logger.warning(f"{self.name}: all test rows had invalid fingerprints")
            return preds

        raw_preds = self._model.predict(X)

        # For reverse-direction pairs, flip the sign of the prediction
        # (model was trained on forward; reverse should be negated)
        if COL_DIRECTION in test_reset.columns:
            for local_i, orig_i in enumerate(valid_idx):
                direction = test_reset.iloc[orig_i].get(COL_DIRECTION, "forward")
                pred = raw_preds[local_i]
                preds[orig_i] = pred if direction == "forward" else -pred
        else:
            for local_i, orig_i in enumerate(valid_idx):
                preds[orig_i] = raw_preds[local_i]

        return preds

    def get_config(self) -> dict:
        return {
            "model":            self.name,
            "feature_set":      self.feature_set,
            "mol_fp_bits":      self.mol_fp_bits,
            "transform_fp_bits": self.transform_fp_bits,
            "context_fp_bits":  self.context_fp_bits,
            "n_estimators":     self.n_estimators,
            "random_state":     self.random_state,
        }


# ── Named constructors for each baseline ─────────────────────────────────────

def make_rf_pair(random_state: int = 42, **kwargs) -> RFPairModel:
    """B3: RF trained on [FP(A) ‖ FP(B) ‖ |FP(A)−FP(B)|]."""
    return RFPairModel(feature_set="mol_pair_diff", random_state=random_state, **kwargs)


def make_transform_only(random_state: int = 42, **kwargs) -> RFPairModel:
    """B5: RF trained on transformation fingerprints only (no context)."""
    return RFPairModel(feature_set="transform_only", random_state=random_state, **kwargs)


def make_context_only(random_state: int = 42, **kwargs) -> RFPairModel:
    """B6: RF trained on context/scaffold fingerprint only."""
    return RFPairModel(feature_set="context_only", random_state=random_state, **kwargs)


def make_full_fp(random_state: int = 42, **kwargs) -> RFPairModel:
    """Full proposed fingerprint model: all components."""
    return RFPairModel(feature_set="all", random_state=random_state, **kwargs)
