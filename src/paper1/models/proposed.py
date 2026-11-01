"""
Proposed Model: CDTEP — Context-Dependent Transformation-Effect Predictor.

Architecture:
    Input components (all encoded separately):
        mol_A_repr    = encode(Molecule A)           ∈ ℝ^d_mol
        mol_B_repr    = encode(Molecule B)           ∈ ℝ^d_mol
        transform_repr = encode(Transformation)      ∈ ℝ^d_t
        context_repr  = encode(Context/scaffold)     ∈ ℝ^d_c

    Concatenation:
        x = [mol_A_repr ‖ mol_B_repr ‖ transform_repr ‖ context_repr]

    MLP head:
        h1 = ReLU(LayerNorm(Linear(x, hidden_dim)))
        h2 = ReLU(Dropout(Linear(h1, hidden_dim)))
        μ  = Linear(h2, 1)    (predicted delta)

    Representation variants (controlled by `representation` parameter):
        "fp":   Morgan fingerprints (ECFP4) — fast, no GPU required
        "gnn":  Message-passing neural network — requires PyTorch
        "llm":  Frozen chemical LLM embeddings — requires transformers

Scientific contribution vs DDL:
    1. MMP-constrained pairs (not all cross-merged pairs)
    2. Explicit transformation representation (variable region fingerprint/embedding)
    3. Explicit context representation (scaffold fingerprint/embedding)
    4. The model can learn how transformation effects depend on context
    5. Uncertainty via deep ensemble (n_members=5)

See docs/research_specification.md for the full specification.
"""

from __future__ import annotations

import logging
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from paper1.data.mmp import (
    COL_SMILES_A, COL_SMILES_B, COL_DELTA, COL_DIRECTION,
    COL_VARIABLE_A, COL_VARIABLE_B, COL_CONTEXT,
)
from paper1.data.transformations import (
    smiles_to_morgan_fp, build_feature_matrix,
)
from .base import BaseDeltaModel

logger = logging.getLogger(__name__)


# ── PyTorch MLP (shared by fp and gnn variants) ───────────────────────────────

def _build_mlp(input_dim: int, hidden_dims: List[int], dropout: float):
    """Build a PyTorch MLP prediction head."""
    import torch.nn as nn
    layers = []
    prev = input_dim
    for i, h in enumerate(hidden_dims):
        layers.append(nn.Linear(prev, h))
        layers.append(nn.LayerNorm(h) if i == 0 else nn.Identity())
        layers.append(nn.ReLU())
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        prev = h
    layers.append(nn.Linear(prev, 1))
    return nn.Sequential(*layers)


class CDTEPFingerprint(BaseDeltaModel):
    """
    CDTEP with Morgan fingerprint representations.

    This is the primary implementation: no GPU required, fast to train,
    directly comparable to RF baselines.

    Differences from RFPairModel (B3):
        1. MLP head instead of Random Forest (learns non-linear interactions)
        2. LayerNorm + Dropout for regularisation
        3. Trained via gradient descent with early stopping
        4. Supports uncertainty via ensemble wrapper
    """

    def __init__(
        self,
        mol_fp_bits: int = 2048,
        transform_fp_bits: int = 1024,
        context_fp_bits: int = 1024,
        hidden_dims: List[int] = None,
        dropout: float = 0.1,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-5,
        batch_size: int = 256,
        max_epochs: int = 200,
        patience: int = 20,
        seed: int = 42,
    ):
        self.mol_fp_bits       = mol_fp_bits
        self.transform_fp_bits = transform_fp_bits
        self.context_fp_bits   = context_fp_bits
        self.hidden_dims       = hidden_dims or [512, 256, 128]
        self.dropout           = dropout
        self.learning_rate     = learning_rate
        self.weight_decay      = weight_decay
        self.batch_size        = batch_size
        self.max_epochs        = max_epochs
        self.patience          = patience
        self.seed              = seed
        self._model            = None
        self._fitted           = False
        self._best_val_loss    = float("inf")
        self._train_history: List[Dict] = []

    @property
    def name(self) -> str:
        return "CDTEP_FP"

    def _input_dim(self) -> int:
        return (
            self.mol_fp_bits * 2          # mol_A + mol_B
            + self.transform_fp_bits * 2  # variable_A + variable_B
            + self.context_fp_bits        # context
        )

    def _build_X(self, mmp_df: pd.DataFrame) -> Tuple[np.ndarray, List[int]]:
        """Build feature matrix using 'all' feature set."""
        X, y, valid_idx = build_feature_matrix(
            mmp_df,
            feature_set="all",
            mol_fp_bits=self.mol_fp_bits,
            transform_fp_bits=self.transform_fp_bits,
            context_fp_bits=self.context_fp_bits,
        )
        return X, valid_idx

    def fit(self, train_mmp: pd.DataFrame) -> "CDTEPFingerprint":
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset

        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        # Use forward pairs only for training
        fwd = train_mmp[train_mmp[COL_DIRECTION] == "forward"].reset_index(drop=True)

        if len(fwd) == 0:
            raise ValueError("No forward training pairs for CDTEP")

        X, valid_idx = self._build_X(fwd)
        y = fwd.iloc[valid_idx][COL_DELTA].to_numpy().astype(np.float32)
        X = X.astype(np.float32)

        # Simple 90/10 internal validation split
        n = len(X)
        n_val = max(1, int(n * 0.1))
        rng   = np.random.default_rng(self.seed)
        idx   = rng.permutation(n)
        val_idx   = idx[:n_val]
        trn_idx   = idx[n_val:]

        X_trn, y_trn = X[trn_idx], y[trn_idx]
        X_val, y_val = X[val_idx], y[val_idx]

        device = torch.device("cpu")  # CPU-first; move to CUDA if available
        if torch.cuda.is_available():
            device = torch.device("cuda")

        self._model = _build_mlp(
            self._input_dim(), self.hidden_dims, self.dropout
        ).to(device)

        optimizer = torch.optim.Adam(
            self._model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, patience=10, factor=0.5, min_lr=1e-6
        )
        criterion = nn.MSELoss()

        X_trn_t = torch.tensor(X_trn, device=device)
        y_trn_t = torch.tensor(y_trn, device=device).unsqueeze(1)
        X_val_t = torch.tensor(X_val, device=device)
        y_val_t = torch.tensor(y_val, device=device).unsqueeze(1)

        loader = DataLoader(
            TensorDataset(X_trn_t, y_trn_t),
            batch_size=self.batch_size, shuffle=True,
        )

        best_state  = None
        no_improve  = 0
        t0          = time.time()

        for epoch in range(1, self.max_epochs + 1):
            # Training step
            self._model.train()
            trn_loss = 0.0
            for Xb, yb in loader:
                optimizer.zero_grad()
                loss = criterion(self._model(Xb), yb)
                loss.backward()
                optimizer.step()
                trn_loss += loss.item() * len(Xb)
            trn_loss /= len(X_trn)

            # Validation step
            self._model.eval()
            with torch.no_grad():
                val_loss = criterion(self._model(X_val_t), y_val_t).item()

            scheduler.step(val_loss)
            self._train_history.append({
                "epoch": epoch, "train_loss": trn_loss, "val_loss": val_loss
            })

            if val_loss < self._best_val_loss:
                self._best_val_loss = val_loss
                best_state = {k: v.cpu().clone() for k, v in self._model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1

            if epoch % 20 == 0:
                logger.info(
                    f"  CDTEP_FP epoch={epoch:3d} "
                    f"train_loss={trn_loss:.4f} val_loss={val_loss:.4f} "
                    f"({time.time()-t0:.0f}s)"
                )

            if no_improve >= self.patience:
                logger.info(f"  Early stopping at epoch {epoch}")
                break

        # Restore best model
        if best_state is not None:
            self._model.load_state_dict(best_state)
        self._model.to(device)
        self._fitted = True

        logger.info(
            f"CDTEP_FP fitted: {len(X_trn)} train pairs, "
            f"best_val_loss={self._best_val_loss:.4f}"
        )
        return self

    def predict(self, test_mmp: pd.DataFrame) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("CDTEP_FP.predict called before fit()")

        import torch

        test_reset = test_mmp.reset_index(drop=True)
        X, valid_idx = self._build_X(test_reset)

        preds = np.full(len(test_mmp), np.nan)
        if len(valid_idx) == 0:
            return preds

        device = next(self._model.parameters()).device
        X_t = torch.tensor(X.astype(np.float32), device=device)

        self._model.eval()
        with torch.no_grad():
            raw_preds = self._model(X_t).squeeze(1).cpu().numpy()

        # Direction handling
        directions = (
            test_reset[COL_DIRECTION].tolist()
            if COL_DIRECTION in test_reset.columns
            else ["forward"] * len(test_reset)
        )
        for local_i, orig_i in enumerate(valid_idx):
            pred = raw_preds[local_i]
            preds[orig_i] = pred if directions[orig_i] == "forward" else -pred

        return preds

    def get_config(self) -> dict:
        return {
            "model":            self.name,
            "representation":   "fingerprint",
            "mol_fp_bits":      self.mol_fp_bits,
            "transform_fp_bits": self.transform_fp_bits,
            "context_fp_bits":  self.context_fp_bits,
            "hidden_dims":      self.hidden_dims,
            "dropout":          self.dropout,
            "learning_rate":    self.learning_rate,
            "weight_decay":     self.weight_decay,
            "batch_size":       self.batch_size,
            "max_epochs":       self.max_epochs,
            "patience":         self.patience,
            "seed":             self.seed,
            "input_dim":        self._input_dim(),
        }

    def get_training_history(self) -> List[Dict]:
        return self._train_history


# ── Ablation variant: configurable component inclusion ────────────────────────

class CDTEPAblation(CDTEPFingerprint):
    """
    CDTEP with configurable component inclusion for ablation study.

    Parameters
    ----------
    components:
        List of components to include. Any subset of:
        ["molecule", "transformation", "context"]
    """

    def __init__(self, components: List[str] = None, **kwargs):
        # Store components exactly as given — do NOT default empty to full
        if components is None:
            components = ["molecule", "transformation", "context"]
        self.components = set(components)
        super().__init__(**kwargs)

    @property
    def name(self) -> str:
        parts = sorted(self.components)
        return f"CDTEP_ABL_{'_'.join(p[:3] for p in parts)}"

    def _feature_set(self) -> str:
        has_mol  = "molecule"       in self.components
        has_trn  = "transformation" in self.components
        has_ctx  = "context"        in self.components
        if not (has_mol or has_trn or has_ctx):
            raise ValueError(
                "CDTEPAblation requires at least one component. "
                "Got empty components set."
            )
        if has_mol and has_trn and has_ctx:
            return "all"
        elif has_mol and has_trn:
            return "mol_transform"
        elif has_mol and has_ctx:
            return "mol_context"
        elif has_trn and has_ctx:
            return "transform_context"
        elif has_mol:
            return "mol_pair"
        elif has_trn:
            return "transform_only"
        elif has_ctx:
            return "context_only"
        else:
            raise ValueError("At least one component must be included")

    def _build_X(self, mmp_df: pd.DataFrame) -> Tuple[np.ndarray, List[int]]:
        X, y, valid_idx = build_feature_matrix(
            mmp_df,
            feature_set=self._feature_set(),
            mol_fp_bits=self.mol_fp_bits,
            transform_fp_bits=self.transform_fp_bits,
            context_fp_bits=self.context_fp_bits,
        )
        return X, valid_idx

    def _input_dim(self) -> int:
        has_mol = "molecule"       in self.components
        has_trn = "transformation" in self.components
        has_ctx = "context"        in self.components
        dim = 0
        if has_mol:
            dim += self.mol_fp_bits * 2
        if has_trn:
            dim += self.transform_fp_bits * 2
        if has_ctx:
            dim += self.context_fp_bits
        return dim

    def get_config(self) -> dict:
        cfg = super().get_config()
        cfg["model"]      = self.name
        cfg["components"] = sorted(self.components)
        cfg["feature_set"] = self._feature_set()
        return cfg


# ── Deep Ensemble wrapper for uncertainty estimation ──────────────────────────

class CDTEPEnsemble(BaseDeltaModel):
    """
    Deep Ensemble of CDTEP models for uncertainty estimation.

    Trains K independent CDTEP models with different seeds.
    Prediction:  μ = mean of member predictions
    Uncertainty: σ = std  of member predictions

    Reference: Lakshminarayanan et al. (2017) NeurIPS.
    """

    def __init__(
        self,
        n_members: int = 5,
        base_seed: int = 42,
        **cdtep_kwargs,
    ):
        self.n_members    = n_members
        self.base_seed    = base_seed
        self.cdtep_kwargs = cdtep_kwargs
        self._members: List[CDTEPFingerprint] = []
        self._fitted = False

    @property
    def name(self) -> str:
        return f"CDTEP_Ensemble_{self.n_members}"

    def fit(self, train_mmp: pd.DataFrame) -> "CDTEPEnsemble":
        self._members = []
        for i in range(self.n_members):
            seed = self.base_seed + i
            logger.info(f"  Training ensemble member {i+1}/{self.n_members} (seed={seed})")
            member = CDTEPFingerprint(seed=seed, **self.cdtep_kwargs)
            member.fit(train_mmp)
            self._members.append(member)
        self._fitted = True
        return self

    def predict(self, test_mmp: pd.DataFrame) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("CDTEPEnsemble.predict called before fit()")
        all_preds = np.stack([m.predict(test_mmp) for m in self._members], axis=0)
        return np.nanmean(all_preds, axis=0)

    def predict_with_uncertainty(
        self, test_mmp: pd.DataFrame
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Return (mean_predictions, std_predictions).

        std is the epistemic uncertainty estimate.
        """
        if not self._fitted:
            raise RuntimeError("CDTEPEnsemble.predict called before fit()")
        all_preds = np.stack([m.predict(test_mmp) for m in self._members], axis=0)
        mu  = np.nanmean(all_preds, axis=0)
        sig = np.nanstd(all_preds, axis=0)
        return mu, sig

    def get_config(self) -> dict:
        return {
            "model":       self.name,
            "n_members":   self.n_members,
            "base_seed":   self.base_seed,
            "member_config": self._members[0].get_config() if self._members else {},
        }


# ── Named constructors ────────────────────────────────────────────────────────

def make_cdtep_fp(seed: int = 42, **kwargs) -> CDTEPFingerprint:
    """Full CDTEP with fingerprint representation (all components)."""
    return CDTEPFingerprint(seed=seed, **kwargs)


def make_cdtep_ablation(components: List[str], seed: int = 42, **kwargs) -> CDTEPAblation:
    """CDTEP ablation with specific component set."""
    return CDTEPAblation(components=components, seed=seed, **kwargs)


def make_cdtep_ensemble(n_members: int = 5, base_seed: int = 42, **kwargs) -> CDTEPEnsemble:
    """CDTEP deep ensemble for uncertainty estimation."""
    return CDTEPEnsemble(n_members=n_members, base_seed=base_seed, **kwargs)





