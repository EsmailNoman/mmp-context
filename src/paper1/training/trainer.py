"""
Training utilities: checkpointing, early stopping, and run metadata recording.

These utilities are used by scripts/07_train_proposed.py to ensure:
    - Experiments can be resumed after interruption (--resume flag)
    - Every run records its full configuration and hardware
    - Multiple seeds run independently with deterministic seeds
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

from paper1.utils.hardware import get_hardware_info, set_seed

logger = logging.getLogger(__name__)


def save_checkpoint(
    model,
    path: Path,
    metadata: Optional[Dict] = None,
) -> None:
    """
    Save model checkpoint.

    For PyTorch models: saves state_dict + metadata.
    For sklearn/other: saves via model's own serialisation.
    """
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Try PyTorch state_dict first
    if hasattr(model, "_model") and hasattr(model._model, "state_dict"):
        ckpt = {
            "model_state_dict": model._model.state_dict(),
            "model_class":      model.__class__.__name__,
            "model_config":     model.get_config(),
            "timestamp":        datetime.now().isoformat(),
            "metadata":         metadata or {},
        }
        torch.save(ckpt, path)
    else:
        import pickle
        with open(path, "wb") as f:
            pickle.dump({"model": model, "metadata": metadata or {}}, f)

    logger.debug(f"Checkpoint saved: {path}")


def load_checkpoint(path: Path, model=None):
    """
    Load a checkpoint.

    If model is provided and checkpoint contains state_dict,
    loads weights into model and returns it.
    Otherwise returns the full checkpoint dict.
    """
    import torch

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if model is not None and "model_state_dict" in ckpt:
            model._model.load_state_dict(ckpt["model_state_dict"])
            model._fitted = True
            return model
        return ckpt
    except Exception:
        import pickle
        with open(path, "rb") as f:
            return pickle.load(f)


def record_run_metadata(
    experiment_name: str,
    model_config: Dict,
    dataset: str,
    split_type: str,
    seed: int,
    metrics: Dict,
    output_dir: Path,
    extra: Optional[Dict] = None,
) -> Path:
    """
    Write a JSON record of a completed training run.

    Records: config, hardware, metrics, timestamp, git info if available.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    record = {
        "experiment":  experiment_name,
        "model":       model_config,
        "dataset":     dataset,
        "split_type":  split_type,
        "seed":        seed,
        "metrics":     metrics,
        "hardware":    get_hardware_info(),
        "timestamp":   datetime.now().isoformat(),
        **(extra or {}),
    }

    # Try to record git commit
    try:
        import subprocess
        commit = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).parent,
            stderr=subprocess.DEVNULL,
        ).decode().strip()
        record["git_commit"] = commit
    except Exception:
        record["git_commit"] = "unavailable"

    record_path = output_dir / f"{experiment_name}_{dataset}_{split_type}_seed{seed}.json"
    with open(record_path, "w") as f:
        json.dump(record, f, indent=2, default=str)

    return record_path


class EarlyStopping:
    """
    Tracks validation loss and signals when to stop training.

    Usage:
        es = EarlyStopping(patience=20)
        for epoch in range(max_epochs):
            val_loss = compute_val_loss(...)
            if es.step(val_loss):
                break
        model.load_state_dict(es.best_state)
    """

    def __init__(self, patience: int = 20, min_delta: float = 1e-6):
        self.patience    = patience
        self.min_delta   = min_delta
        self.best_loss   = float("inf")
        self.best_state  = None
        self.no_improve  = 0
        self.best_epoch  = 0
        self._epoch      = 0

    def step(self, val_loss: float, model_state=None) -> bool:
        """
        Update with new validation loss.

        Returns True if training should STOP.
        """
        self._epoch += 1
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss  = val_loss
            self.best_epoch = self._epoch
            self.no_improve = 0
            if model_state is not None:
                self.best_state = {k: v.clone() for k, v in model_state.items()}
        else:
            self.no_improve += 1

        return self.no_improve >= self.patience

    @property
    def should_stop(self) -> bool:
        return self.no_improve >= self.patience
