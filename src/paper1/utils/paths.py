"""Centralized path management for the paper1 project."""

from __future__ import annotations

import os
from pathlib import Path


def get_repo_root() -> Path:
    """Return the repository root directory (parent of src/)."""
    # Walk up from this file until we find pyproject.toml
    current = Path(__file__).resolve()
    for parent in current.parents:
        if (parent / "pyproject.toml").exists():
            return parent
    raise RuntimeError(
        "Cannot locate repository root. "
        "Ensure pyproject.toml exists in the root."
    )


REPO_ROOT = get_repo_root()

# ── Primary directories ───────────────────────────────────────────────────────
DATA_DIR        = REPO_ROOT / "data"
RAW_DIR         = DATA_DIR / "raw"
INTERIM_DIR     = DATA_DIR / "interim"
PROCESSED_DIR   = DATA_DIR / "processed"
SPLITS_DIR      = DATA_DIR / "splits"
METADATA_DIR    = DATA_DIR / "metadata"

CONFIGS_DIR     = REPO_ROOT / "configs"
DOCS_DIR        = REPO_ROOT / "docs"

OUTPUTS_DIR         = REPO_ROOT / "outputs"
CHECKPOINTS_DIR     = OUTPUTS_DIR / "checkpoints"
LOGS_DIR            = OUTPUTS_DIR / "logs"
PREDICTIONS_DIR     = OUTPUTS_DIR / "predictions"
TABLES_DIR          = OUTPUTS_DIR / "tables"
FIGURES_DIR         = OUTPUTS_DIR / "figures"
REPORTS_DIR         = OUTPUTS_DIR / "reports"


def ensure_dirs() -> None:
    """Create all output directories if they do not exist."""
    for d in [
        DATA_DIR, RAW_DIR, INTERIM_DIR, PROCESSED_DIR, SPLITS_DIR, METADATA_DIR,
        OUTPUTS_DIR, CHECKPOINTS_DIR, LOGS_DIR, PREDICTIONS_DIR,
        TABLES_DIR, FIGURES_DIR, REPORTS_DIR,
    ]:
        d.mkdir(parents=True, exist_ok=True)


def processed_path(dataset: str) -> Path:
    """Return path to the processed CSV for a given dataset."""
    return PROCESSED_DIR / f"{dataset}.csv"


def split_path(dataset: str, split_type: str, seed: int) -> Path:
    """Return path to a split JSON file."""
    split_dir = SPLITS_DIR / split_type / dataset
    split_dir.mkdir(parents=True, exist_ok=True)
    return split_dir / f"seed_{seed}.json"


def checkpoint_path(experiment: str, seed: int, epoch: int | None = None) -> Path:
    """Return path to a model checkpoint."""
    ckpt_dir = CHECKPOINTS_DIR / experiment
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    if epoch is None:
        return ckpt_dir / f"seed_{seed}_best.pt"
    return ckpt_dir / f"seed_{seed}_epoch_{epoch:04d}.pt"


def predictions_path(experiment: str, dataset: str, split_type: str, seed: int) -> Path:
    """Return path to a predictions CSV."""
    pred_dir = PREDICTIONS_DIR / experiment / dataset / split_type
    pred_dir.mkdir(parents=True, exist_ok=True)
    return pred_dir / f"seed_{seed}.csv"
