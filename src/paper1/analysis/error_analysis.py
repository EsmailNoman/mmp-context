"""
Error analysis utilities.

Generates per-prediction error records and stratified error analysis by:
    - transformation frequency (rare vs common)
    - scaffold similarity
    - property magnitude
    - uncertainty magnitude (for ensemble models)

Produces CSV files for supplementary tables and error case studies.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from paper1.data.mmp import (
    COL_DELTA, COL_DIRECTION, COL_TRANSFORM_ID, COL_PAIR_ID,
    COL_SMILES_A, COL_SMILES_B, COL_MOL_ID_A, COL_MOL_ID_B,
    COL_N_CONTEXT, COL_N_VARIABLE_A,
)

logger = logging.getLogger(__name__)


def build_error_df(
    test_mmp: pd.DataFrame,
    y_pred: np.ndarray,
    model_name: str,
    y_std: Optional[np.ndarray] = None,
    train_transform_freq: Optional[Dict[str, int]] = None,
) -> pd.DataFrame:
    """
    Build a per-prediction error DataFrame.

    Parameters
    ----------
    test_mmp:
        Test MMP DataFrame (forward pairs only recommended).
    y_pred:
        Predicted delta values, shape (n,).
    model_name:
        Name of the model.
    y_std:
        Optional uncertainty estimates, shape (n,).
    train_transform_freq:
        Optional dict mapping transform_id → training frequency.

    Returns
    -------
    DataFrame with columns:
        mol_id_a, mol_id_b, pair_id, transform_id, direction,
        delta_true, delta_pred, error, abs_error, model,
        uncertainty (if y_std provided),
        transform_freq (if train_transform_freq provided),
        n_context, n_variable_a (if available in test_mmp)
    """
    n = len(test_mmp)
    assert len(y_pred) == n, f"y_pred length {len(y_pred)} ≠ test_mmp length {n}"

    out = test_mmp[[
        c for c in [
            COL_MOL_ID_A, COL_MOL_ID_B, COL_PAIR_ID, COL_TRANSFORM_ID,
            COL_DIRECTION, COL_DELTA, COL_SMILES_A, COL_SMILES_B,
            COL_N_CONTEXT, COL_N_VARIABLE_A,
        ] if c in test_mmp.columns
    ]].copy().reset_index(drop=True)

    out["delta_true"] = test_mmp[COL_DELTA].values
    out["delta_pred"] = y_pred
    out["error"]      = y_pred - test_mmp[COL_DELTA].values
    out["abs_error"]  = np.abs(out["error"])
    out["model"]      = model_name

    if y_std is not None:
        out["uncertainty"] = y_std

    if train_transform_freq is not None and COL_TRANSFORM_ID in out.columns:
        out["transform_freq"] = out[COL_TRANSFORM_ID].map(
            train_transform_freq
        ).fillna(0).astype(int)
        out["is_rare"] = out["transform_freq"] <= 5

    return out


def get_worst_predictions(
    error_df: pd.DataFrame,
    n: int = 20,
    by: str = "abs_error",
) -> pd.DataFrame:
    """Return the n rows with highest absolute error."""
    return error_df.nlargest(n, by).reset_index(drop=True)


def get_best_predictions(
    error_df: pd.DataFrame,
    n: int = 20,
) -> pd.DataFrame:
    """Return the n rows with lowest absolute error."""
    return error_df.nsmallest(n, "abs_error").reset_index(drop=True)


def stratify_by_transform_freq(
    error_df: pd.DataFrame,
    freq_col: str = "transform_freq",
    thresholds: List[int] = None,
) -> Dict[str, pd.DataFrame]:
    """
    Stratify error_df by transformation frequency bucket.

    Returns dict: bucket_label → subset DataFrame.
    """
    if freq_col not in error_df.columns:
        logger.warning(f"Column '{freq_col}' not in error_df — cannot stratify")
        return {"all": error_df}

    thresholds = thresholds or [1, 5, 10, 25, 50]
    buckets = {}

    prev = 0
    for t in thresholds:
        label = f"freq_{prev+1}_{t}"
        mask  = (error_df[freq_col] > prev) & (error_df[freq_col] <= t)
        if mask.sum() > 0:
            buckets[label] = error_df[mask]
        prev = t

    # Remaining
    label = f"freq_{prev+1}+"
    mask  = error_df[freq_col] > prev
    if mask.sum() > 0:
        buckets[label] = error_df[mask]

    # Unseen (freq == 0)
    if (error_df[freq_col] == 0).sum() > 0:
        buckets["freq_0_unseen"] = error_df[error_df[freq_col] == 0]

    return buckets


def compute_stratified_metrics(
    error_df: pd.DataFrame,
    stratify_by: str,
) -> pd.DataFrame:
    """
    Compute RMSE/MAE for groups defined by a column in error_df.

    Returns a summary DataFrame.
    """
    from paper1.evaluation.metrics import compute_metrics

    if stratify_by not in error_df.columns:
        logger.warning(f"Column '{stratify_by}' not in error_df")
        return pd.DataFrame()

    rows = []
    for group_val, group in error_df.groupby(stratify_by):
        if len(group) < 2:
            continue
        m = compute_metrics(
            group["delta_true"].to_numpy(),
            group["delta_pred"].to_numpy(),
        )
        m[stratify_by] = group_val
        m["n"] = len(group)
        rows.append(m)

    return pd.DataFrame(rows).sort_values(stratify_by)


def save_error_analysis(
    error_df: pd.DataFrame,
    output_dir: Path,
    model_name: str,
    dataset: str,
    split_type: str,
) -> None:
    """Save error analysis files to output_dir."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    prefix = f"{model_name}_{dataset}_{split_type}"

    # Full error table
    error_df.to_csv(output_dir / f"{prefix}_errors.csv", index=False)

    # Worst 20
    get_worst_predictions(error_df, n=20).to_csv(
        output_dir / f"{prefix}_worst20.csv", index=False
    )

    # Best 20
    get_best_predictions(error_df, n=20).to_csv(
        output_dir / f"{prefix}_best20.csv", index=False
    )

    # Stratified by frequency (if available)
    if "transform_freq" in error_df.columns:
        strat = compute_stratified_metrics(error_df, "is_rare")
        if len(strat) > 0:
            strat.to_csv(output_dir / f"{prefix}_by_rarity.csv", index=False)

    logger.info(f"Error analysis saved to {output_dir}/{prefix}_*.csv")
