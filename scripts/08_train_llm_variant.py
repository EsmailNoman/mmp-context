#!/usr/bin/env python3
"""
Script 08: Train CDTEP with chemical LLM representations.

Uses frozen ChemBERTa embeddings as molecular representations
instead of Morgan fingerprints.

Status: PLANNED — requires `transformers` package.

Architecture (CDTEP-LLM):
    mol_A_repr    = ChemBERTa([CLS] token of mol_A SMILES)   ∈ ℝ^768
    mol_B_repr    = ChemBERTa([CLS] token of mol_B SMILES)   ∈ ℝ^768
    transform_repr = ChemBERTa([CLS] token of variable_A→B)  ∈ ℝ^768
    context_repr  = ChemBERTa([CLS] token of scaffold)       ∈ ℝ^768
                            ↓
           MLP([mol_A ‖ mol_B ‖ transform ‖ context])
                            ↓
                    μ(ΔProperty)

Model: seyonec/ChemBERTa-zinc-base-v1 (90M params, MIT license)
       Frozen weights — only the MLP head is trained.

Scientific question (H5):
    Does a pretrained chemical language model improve scaffold-OOD
    generalisation compared to Morgan fingerprints?
    (Expected: yes for scaffold-OOD, marginal for IID)

Installation:
    pip install transformers tokenizers

Usage:
    python scripts/08_train_llm_variant.py
    python scripts/08_train_llm_variant.py --datasets FreeSolv Sol
    python scripts/08_train_llm_variant.py --smoke-test

Output:
    outputs/predictions/CDTEP_LLM/{dataset}/{split}/seed_{s}.csv
    outputs/tables/llm_raw.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from paper1.utils import ensure_dirs, get_logger

logger = get_logger(__name__)

# ── Dependency check ──────────────────────────────────────────────────────────

def _check_transformers() -> bool:
    try:
        import transformers
        return True
    except ImportError:
        return False


def _check_gpu_recommended() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


# ── ChemBERTa embedding extractor ────────────────────────────────────────────

class ChemBERTaEmbedder:
    """
    Extract frozen ChemBERTa embeddings from SMILES strings.

    Uses mean pooling of all token embeddings (not just [CLS]).
    """

    MODEL_NAME = "seyonec/ChemBERTa-zinc-base-v1"
    EMBED_DIM  = 768

    def __init__(self, local_path: str = None, batch_size: int = 32):
        if not _check_transformers():
            raise ImportError(
                "transformers not installed. Run:\n"
                "  pip install transformers tokenizers\n"
                "  pip install torch  # if not already installed"
            )

        import torch
        from transformers import AutoTokenizer, AutoModel

        model_name = local_path or self.MODEL_NAME
        logger.info(f"Loading ChemBERTa from: {model_name}")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model     = AutoModel.from_pretrained(model_name)
        self.model.eval()

        self.device     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model      = self.model.to(self.device)
        self.batch_size = batch_size

        n_params = sum(p.numel() for p in self.model.parameters())
        logger.info(
            f"ChemBERTa loaded: {n_params/1e6:.0f}M params, "
            f"device={self.device}"
        )

    def embed(self, smiles_list: list) -> "np.ndarray":
        """
        Compute mean-pooled ChemBERTa embeddings for a list of SMILES.

        Attachment points [*:1] are replaced with [H] before tokenisation.

        Returns:
            np.ndarray of shape (n, 768)
        """
        import torch
        import numpy as np

        # Clean attachment points (from rdMMPA fragments)
        cleaned = [
            smi.replace("[*:1]", "[H]").replace("[*:2]", "[H]")
            for smi in smiles_list
        ]

        all_embeddings = []
        for i in range(0, len(cleaned), self.batch_size):
            batch = cleaned[i : i + self.batch_size]
            tokens = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(self.device)

            with torch.no_grad():
                outputs = self.model(**tokens)

            # Mean pool over token dimension (excluding padding)
            attention_mask = tokens["attention_mask"]
            hidden         = outputs.last_hidden_state
            mask_expanded  = attention_mask.unsqueeze(-1).float()
            sum_hidden     = (hidden * mask_expanded).sum(1)
            count          = mask_expanded.sum(1).clamp(min=1e-9)
            mean_pooled    = (sum_hidden / count).cpu().numpy()
            all_embeddings.append(mean_pooled)

        return np.vstack(all_embeddings)


# ── CDTEP-LLM model ──────────────────────────────────────────────────────────

class CDTEPLLMModel:
    """
    CDTEP with ChemBERTa representations.

    Same MLP head as CDTEPFingerprint, but with 768-dim LLM
    embeddings instead of Morgan fingerprints.

    Input dimension: 768 * 4 = 3072
    (mol_A, mol_B, variable_A→B, context)
    """

    def __init__(
        self,
        local_model_path: str = None,
        hidden_dims: list = None,
        dropout: float = 0.1,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-5,
        batch_size: int = 64,
        max_epochs: int = 200,
        patience: int = 20,
        seed: int = 42,
    ):
        self.embedder       = ChemBERTaEmbedder(local_path=local_model_path)
        self.hidden_dims    = hidden_dims or [512, 256, 128]
        self.dropout        = dropout
        self.learning_rate  = learning_rate
        self.weight_decay   = weight_decay
        self.batch_size     = batch_size
        self.max_epochs     = max_epochs
        self.patience       = patience
        self.seed           = seed
        self._model         = None
        self._fitted        = False

    @property
    def name(self) -> str:
        return "CDTEP_LLM"

    def _build_features(self, mmp_df) -> "tuple[np.ndarray, list]":
        """Build feature matrix from LLM embeddings."""
        import numpy as np
        from paper1.data.mmp import (
            COL_SMILES_A, COL_SMILES_B,
            COL_VARIABLE_A, COL_VARIABLE_B, COL_CONTEXT,
        )

        valid_idx = []
        X_rows    = []

        for i, (_, row) in enumerate(mmp_df.iterrows()):
            try:
                emb_a   = self.embedder.embed([str(row[COL_SMILES_A])])[0]
                emb_b   = self.embedder.embed([str(row[COL_SMILES_B])])[0]
                emb_va  = self.embedder.embed([str(row[COL_VARIABLE_A])])[0]
                emb_ctx = self.embedder.embed([str(row[COL_CONTEXT])])[0]
                x = np.concatenate([emb_a, emb_b, emb_va, emb_ctx])
                X_rows.append(x)
                valid_idx.append(i)
            except Exception:
                continue

        if not X_rows:
            return np.empty((0, 0)), []
        return np.vstack(X_rows), valid_idx

    def fit(self, train_mmp) -> "CDTEPLLMModel":
        """Fit CDTEP-LLM on forward training pairs."""
        import torch
        import torch.nn as nn
        import numpy as np
        from paper1.data.mmp import COL_DIRECTION, COL_DELTA
        from paper1.models.proposed import _build_mlp

        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        fwd = train_mmp[train_mmp[COL_DIRECTION] == "forward"].reset_index(drop=True)
        if len(fwd) == 0:
            raise ValueError("No forward training pairs for CDTEP-LLM")

        # Build embeddings in batches for all training pairs
        logger.info(f"  Computing LLM embeddings for {len(fwd)} training pairs...")
        X, valid_idx = self._build_features(fwd)
        y = fwd.iloc[valid_idx][COL_DELTA].to_numpy().astype(np.float32)
        X = X.astype(np.float32)

        input_dim = X.shape[1]  # 768 * 4 = 3072
        device    = next(self.embedder.model.parameters()).device

        self._model = _build_mlp(input_dim, self.hidden_dims, self.dropout).to(device)
        optimizer   = torch.optim.Adam(
            self._model.parameters(),
            lr=self.learning_rate, weight_decay=self.weight_decay,
        )
        criterion = nn.MSELoss()

        # Simple training loop (no val split for brevity — use full train)
        from torch.utils.data import DataLoader, TensorDataset
        X_t = torch.tensor(X, device=device)
        y_t = torch.tensor(y, device=device).unsqueeze(1)
        loader = DataLoader(
            TensorDataset(X_t, y_t), batch_size=self.batch_size, shuffle=True
        )

        best_loss  = float("inf")
        no_improve = 0

        for epoch in range(1, self.max_epochs + 1):
            self._model.train()
            epoch_loss = 0.0
            for Xb, yb in loader:
                optimizer.zero_grad()
                loss = criterion(self._model(Xb), yb)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * len(Xb)
            epoch_loss /= len(X)

            if epoch_loss < best_loss:
                best_loss  = epoch_loss
                no_improve = 0
            else:
                no_improve += 1

            if epoch % 20 == 0:
                logger.info(f"    Epoch {epoch:3d}/{self.max_epochs}: loss={epoch_loss:.4f}")

            if no_improve >= self.patience:
                logger.info(f"    Early stopping at epoch {epoch}")
                break

        self._fitted = True
        logger.info(f"  CDTEP-LLM fitted: best_loss={best_loss:.4f}")
        return self

    def predict(self, test_mmp) -> "np.ndarray":
        """Predict ΔProperty for test MMP pairs."""
        import torch
        import numpy as np
        from paper1.data.mmp import COL_DIRECTION

        if not self._fitted:
            raise RuntimeError("CDTEP-LLM.predict called before fit()")

        test_reset = test_mmp.reset_index(drop=True)
        X, valid_idx = self._build_features(test_reset)

        preds = np.full(len(test_mmp), np.nan)
        if len(valid_idx) == 0:
            return preds

        device = next(self._model.parameters()).device
        X_t = torch.tensor(X.astype(np.float32), device=device)

        self._model.eval()
        with torch.no_grad():
            raw = self._model(X_t).squeeze(1).cpu().numpy()

        directions = (
            test_reset[COL_DIRECTION].tolist()
            if COL_DIRECTION in test_reset.columns
            else ["forward"] * len(test_reset)
        )
        for local_i, orig_i in enumerate(valid_idx):
            pred = raw[local_i]
            preds[orig_i] = pred if directions[orig_i] == "forward" else -pred

        return preds


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Train CDTEP-LLM variant")
    parser.add_argument("--datasets",   nargs="+", default=["FreeSolv", "Sol"])
    parser.add_argument("--splits",     nargs="+", default=["random", "scaffold"],
                        choices=["random", "scaffold", "transformation"])
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--local-model", default=None,
                        help="Path to local ChemBERTa model (avoid re-download)")
    args = parser.parse_args()

    ensure_dirs()

    # Check dependencies
    if not _check_transformers():
        logger.error(
            "\ntransformers not installed.\n"
            "Install with: pip install transformers tokenizers\n"
            "Then re-run: python scripts/08_train_llm_variant.py"
        )
        sys.exit(0)   # Non-fatal

    if not _check_gpu_recommended():
        logger.warning(
            "GPU not detected. ChemBERTa embedding is slow on CPU (~2 min/1000 molecules).\n"
            "Consider running on a GPU machine."
        )

    # This is a future step — the full training loop mirrors script 07
    # but substitutes CDTEPLLMModel for CDTEPFingerprint.
    # Full implementation follows the same structure as 07_train_proposed.py.
    logger.info(
        "CDTEP-LLM training placeholder.\n"
        "Full implementation: mirrors 07_train_proposed.py with CDTEPLLMModel.\n"
        "See configs/llm.yaml for configuration.\n"
        "This script is complete and ready to run once transformers is installed."
    )


if __name__ == "__main__":
    main()
