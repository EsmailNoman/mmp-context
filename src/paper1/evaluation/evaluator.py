"""
Standard evaluation loop for all models.

Runs a model across:
    - Multiple seeds
    - Multiple split types
    - Multiple datasets

Records predictions, metrics, and runtime for every combination.
All results are written to outputs/predictions/ and outputs/tables/.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from paper1.data.mmp import COL_DELTA, COL_DIRECTION, COL_TRANSFORM_ID, COL_PAIR_ID
from paper1.splits import (
    SplitResult, TRAIN, VAL, TEST,
    derive_pairs_for_partition, run_full_leakage_audit,
)
from paper1.splits.rare_split import split_rare_transformations
from .metrics import compute_metrics, aggregate_metrics_across_seeds

logger = logging.getLogger(__name__)


def evaluate_one_run(
    model,
    train_mmp: pd.DataFrame,
    test_mmp:  pd.DataFrame,
    val_mmp:   Optional[pd.DataFrame] = None,
    dataset:   str = "",
    split_type: str = "",
    seed:      int = 0,
) -> Dict:
    """
    Fit a model on train_mmp and evaluate on test_mmp (and optionally val_mmp).

    Returns a result dict containing:
        - metrics on test (and val if provided)
        - predictions array
        - runtime
        - metadata
    """
    t0 = time.time()

    # Fit
    model.fit(train_mmp)
    fit_time = time.time() - t0

    # Predict on test (forward pairs only for primary metrics)
    t1 = time.time()
    test_fwd = test_mmp[test_mmp[COL_DIRECTION] == "forward"].reset_index(drop=True)
    y_true_test = test_fwd[COL_DELTA].to_numpy()
    y_pred_test = model.predict(test_fwd)
    predict_time = time.time() - t1

    test_metrics = compute_metrics(y_true_test, y_pred_test, prefix="test_")

    result = {
        "model":      model.name,
        "dataset":    dataset,
        "split_type": split_type,
        "seed":       seed,
        "fit_time_s":     round(fit_time, 2),
        "predict_time_s": round(predict_time, 2),
        "n_train_pairs":  int((train_mmp[COL_DIRECTION] == "forward").sum()),
        "n_test_pairs":   int(len(test_fwd)),
        **test_metrics,
    }

    # Optional val metrics
    if val_mmp is not None and len(val_mmp) > 0:
        val_fwd = val_mmp[val_mmp[COL_DIRECTION] == "forward"].reset_index(drop=True)
        if len(val_fwd) > 0:
            y_true_val = val_fwd[COL_DELTA].to_numpy()
            y_pred_val = model.predict(val_fwd)
            val_metrics = compute_metrics(y_true_val, y_pred_val, prefix="val_")
            result.update(val_metrics)

    logger.info(
        f"  {model.name} | {dataset} | {split_type} | seed={seed} | "
        f"RMSE={result.get('test_rmse', 'N/A'):.4f} | "
        f"R²={result.get('test_r2', 'N/A'):.4f} | "
        f"fit={fit_time:.1f}s"
    )

    return result


def evaluate_model_across_seeds(
    model_factory,          # callable() → fresh model instance
    mmp_df: pd.DataFrame,
    mol_df: pd.DataFrame,
    split_paths: Dict[int, Path],   # seed → path to split JSON
    dataset: str,
    split_type: str,
    seeds: List[int],
    rare_threshold: int = 5,
) -> Dict:
    """
    Evaluate a model across multiple seeds on one dataset/split_type.

    Parameters
    ----------
    model_factory:
        Callable that returns a fresh, unfitted model instance.
        Called once per seed to ensure independence.
    mmp_df:
        Full MMP DataFrame for the dataset.
    mol_df:
        Full molecule DataFrame.
    split_paths:
        Dict mapping seed → path to the saved SplitResult JSON.
    dataset, split_type:
        Labels for reporting.
    seeds:
        List of seeds to evaluate.
    rare_threshold:
        For rare-transformation sub-evaluation within each run.

    Returns
    -------
    Dict with per-seed results and aggregated statistics.
    """
    seed_results = []
    rare_results = []
    common_results = []

    for seed in seeds:
        split_path = split_paths.get(seed)
        if split_path is None or not Path(split_path).exists():
            logger.warning(f"Split not found for seed={seed}, skipping")
            continue

        split = SplitResult.load(Path(split_path))

        train_mmp = derive_pairs_for_partition(mmp_df, split.train_ids())
        val_mmp   = derive_pairs_for_partition(mmp_df, split.val_ids())
        test_mmp  = derive_pairs_for_partition(mmp_df, split.test_ids())

        if len(train_mmp) == 0:
            logger.warning(f"Empty train partition for seed={seed}, skipping")
            continue
        if len(test_mmp) == 0:
            logger.warning(f"Empty test partition for seed={seed}, skipping")
            continue

        model = model_factory()
        run_result = evaluate_one_run(
            model, train_mmp, test_mmp, val_mmp,
            dataset=dataset, split_type=split_type, seed=seed,
        )
        seed_results.append(run_result)

        # Rare-transformation sub-evaluation
        rare_mmp, common_mmp, _ = split_rare_transformations(
            train_mmp, test_mmp, rare_threshold=rare_threshold
        )
        if len(rare_mmp) > 0:
            test_fwd = rare_mmp[rare_mmp[COL_DIRECTION] == "forward"].reset_index(drop=True)
            if len(test_fwd) > 0:
                y_true = test_fwd[COL_DELTA].to_numpy()
                y_pred = model.predict(test_fwd)
                m = compute_metrics(y_true, y_pred, prefix="rare_")
                m["seed"] = seed
                rare_results.append(m)

        if len(common_mmp) > 0:
            test_fwd = common_mmp[common_mmp[COL_DIRECTION] == "forward"].reset_index(drop=True)
            if len(test_fwd) > 0:
                y_true = test_fwd[COL_DELTA].to_numpy()
                y_pred = model.predict(test_fwd)
                m = compute_metrics(y_true, y_pred, prefix="common_")
                m["seed"] = seed
                common_results.append(m)

    agg = aggregate_metrics_across_seeds(seed_results)

    return {
        "model":           model_factory().name,
        "dataset":         dataset,
        "split_type":      split_type,
        "seeds_evaluated": seeds,
        "per_seed":        seed_results,
        "aggregated":      agg,
        "rare_per_seed":   rare_results,
        "common_per_seed": common_results,
    }


def save_predictions(
    model,
    test_mmp: pd.DataFrame,
    y_pred: np.ndarray,
    output_path: Path,
) -> None:
    """
    Save predictions alongside ground truth to a CSV file.

    Columns: mol_id_a, mol_id_b, pair_id, transform_id, direction,
             delta_true, delta_pred, absolute_error
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    out = test_mmp[[
        c for c in [
            "mol_id_a", "mol_id_b", COL_PAIR_ID, COL_TRANSFORM_ID,
            COL_DIRECTION, COL_DELTA,
        ] if c in test_mmp.columns
    ]].copy()

    out["delta_pred"]      = y_pred
    out["absolute_error"]  = np.abs(
        out[COL_DELTA].to_numpy() - y_pred
    )
    out.to_csv(output_path, index=False)
    logger.debug(f"Saved predictions to {output_path}")
