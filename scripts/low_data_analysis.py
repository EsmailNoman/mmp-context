#!/usr/bin/env python3
"""
Low-data regime analysis: RMSE vs training set size.

Trains every model at 6 subsampled training fractions:
    1%, 5%, 10%, 25%, 50%, 100%

Produces the data for Figure 10 (RMSE vs training size) which shows
whether CDTEP is more data-efficient than DDL/Delta-LGBM.

Hypothesis H1 prediction: MMP-constrained training (CDTEP) should be
more data-efficient than unconstrained cross-merge (DDL), because
MMP pairs have higher structural coherence and the model gets more
useful signal per training example.

Usage:
    python scripts/low_data_analysis.py
    python scripts/low_data_analysis.py --datasets FreeSolv Sol
    python scripts/low_data_analysis.py --smoke-test

Output:
    outputs/tables/low_data_raw.csv
    outputs/tables/low_data_aggregated.csv
    outputs/figures/fig10_low_data.pdf
    outputs/figures/fig10_low_data.png
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from paper1.utils import (
    INTERIM_DIR, SPLITS_DIR, TABLES_DIR, FIGURES_DIR,
    ensure_dirs, get_logger, set_seed,
)
from paper1.data.mmp import COL_DIRECTION, COL_DELTA
from paper1.splits import (
    SplitResult, derive_pairs_for_partition,
    low_data_split, DEFAULT_FRACTIONS,
)
from paper1.models import make_rf_pair, DeltaLGBM, MMPLookup
from paper1.models.proposed import CDTEPFingerprint
from paper1.evaluation import compute_metrics

logger = get_logger(__name__)

ALL_DATASETS = ["FreeSolv", "Sol", "Caco2", "HalfLife"]
SEEDS        = [42, 43, 44, 45, 46]


def get_model_factories(seed: int) -> dict:
    return {
        "B1_MMPLookup":   lambda: MMPLookup(fallback="global_mean"),
        "B3_RF_Pair":     lambda: make_rf_pair(n_estimators=200, random_state=seed),
        "B4_DeltaLGBM":   lambda: DeltaLGBM(n_estimators=200, random_state=seed),
        "CDTEP_FP":       lambda: CDTEPFingerprint(
            seed=seed, max_epochs=100, patience=15,
            hidden_dims=[256, 128, 64], batch_size=256,
        ),
    }


def run_one_fraction(
    model_factory,
    model_name: str,
    mmp_df: pd.DataFrame,
    base_split: SplitResult,
    fraction: float,
    dataset: str,
    seed: int,
) -> dict:
    """Train a model on a fraction of training data and evaluate on full test."""
    ld_split  = low_data_split(base_split, fraction=fraction, seed=seed)
    train_mmp = derive_pairs_for_partition(mmp_df, ld_split.train_ids())
    test_mmp  = derive_pairs_for_partition(mmp_df, base_split.test_ids())

    if len(train_mmp) == 0:
        return {
            "status": "SKIP", "reason": "Empty train partition",
            "model": model_name, "dataset": dataset, "fraction": fraction, "seed": seed,
        }

    set_seed(seed)
    model = model_factory()
    t0    = time.time()
    try:
        model.fit(train_mmp)
    except Exception as e:
        return {
            "status": "ERROR", "error": str(e),
            "model": model_name, "dataset": dataset, "fraction": fraction, "seed": seed,
        }
    fit_time = time.time() - t0

    test_fwd = test_mmp[test_mmp[COL_DIRECTION] == "forward"].reset_index(drop=True)
    if len(test_fwd) == 0:
        return {
            "status": "SKIP", "reason": "Empty test set",
            "model": model_name, "dataset": dataset, "fraction": fraction, "seed": seed,
        }

    y_true  = test_fwd[COL_DELTA].to_numpy()
    y_pred  = model.predict(test_fwd)
    metrics = compute_metrics(y_true, y_pred, prefix="test_")

    return {
        "status":      "OK",
        "model":       model_name,
        "dataset":     dataset,
        "fraction":    fraction,
        "seed":        seed,
        "n_train_fwd": int((train_mmp[COL_DIRECTION] == "forward").sum()),
        "n_test_fwd":  int(len(test_fwd)),
        "fit_time_s":  round(fit_time, 1),
        **metrics,
    }


def plot_learning_curves(agg_df: pd.DataFrame) -> None:
    """Plot RMSE vs training fraction for all models."""
    datasets = sorted(agg_df["dataset"].unique())
    models   = sorted(agg_df["model"].unique())

    # Color map
    colors = {
        "B1_MMPLookup": "#000000",
        "B3_RF_Pair":   "#56B4E9",
        "B4_DeltaLGBM": "#009E73",
        "CDTEP_FP":     "#D55E00",
    }
    markers = {
        "B1_MMPLookup": "s",
        "B3_RF_Pair":   "^",
        "B4_DeltaLGBM": "D",
        "CDTEP_FP":     "o",
    }

    n_datasets = len(datasets)
    if n_datasets == 0:
        return

    fig, axes = plt.subplots(
        1, n_datasets, figsize=(5 * n_datasets, 4), sharey=False
    )
    if n_datasets == 1:
        axes = [axes]

    for ax, dataset in zip(axes, datasets):
        sub = agg_df[agg_df["dataset"] == dataset]
        for model in models:
            m_sub = sub[sub["model"] == model].sort_values("fraction")
            if len(m_sub) == 0:
                continue
            fracs = m_sub["fraction"].tolist()
            means = m_sub["test_rmse_mean"].tolist()
            stds  = m_sub["test_rmse_std"].tolist()

            x = [f * 100 for f in fracs]   # convert to percentage
            ax.plot(x, means,
                    marker=markers.get(model, "o"),
                    color=colors.get(model, "#888888"),
                    label=model, linewidth=1.5, markersize=5)
            ax.fill_between(
                x,
                [m - s for m, s in zip(means, stds)],
                [m + s for m, s in zip(means, stds)],
                alpha=0.15,
                color=colors.get(model, "#888888"),
            )

        ax.set_xlabel("Training data fraction (%)")
        ax.set_ylabel("RMSE")
        ax.set_title(dataset)
        ax.set_xscale("log")
        ax.set_xticks([1, 5, 10, 25, 50, 100])
        ax.get_xaxis().set_major_formatter(
            matplotlib.ticker.ScalarFormatter()
        )
        ax.set_ylim(bottom=0)

    axes[-1].legend(loc="upper right", fontsize=8, ncol=1)
    plt.suptitle(
        "Learning curves: RMSE vs Training Size", fontsize=12, fontweight="bold"
    )
    plt.tight_layout()

    for ext in ["pdf", "png"]:
        path = FIGURES_DIR / f"fig10_low_data.{ext}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        logger.info(f"  Saved: {path}")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Low-data regime analysis")
    parser.add_argument("--datasets",   nargs="+", default=None)
    parser.add_argument("--fractions",  nargs="+", type=float, default=None)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    ensure_dirs()

    if args.smoke_test:
        datasets  = ["FreeSolv"]
        fractions = [0.1, 1.0]
        seeds     = [42]
        logger.info("Smoke test: FreeSolv, fractions=[0.1, 1.0], seed=42")
    else:
        datasets  = args.datasets  or ALL_DATASETS
        fractions = args.fractions or DEFAULT_FRACTIONS
        seeds     = SEEDS

    all_rows = []

    for dataset in datasets:
        mmp_path = INTERIM_DIR / f"{dataset}_mmps.csv"
        if not mmp_path.exists():
            logger.warning(f"  MMP file not found: {mmp_path}")
            continue

        mmp_df = pd.read_csv(mmp_path)
        logger.info(f"\nDataset: {dataset} ({len(mmp_df)} MMP rows)")

        for seed in seeds:
            split_path = SPLITS_DIR / "random" / dataset / f"seed_{seed}.json"
            if not split_path.exists():
                logger.warning(f"  Split not found: {split_path}")
                continue

            base_split   = SplitResult.load(split_path)
            factories    = get_model_factories(seed)

            for model_name, factory in factories.items():
                for fraction in fractions:
                    logger.info(
                        f"  {model_name:18s} | {dataset:10s} | "
                        f"frac={fraction:.2f} | seed={seed}"
                    )
                    row = run_one_fraction(
                        factory, model_name, mmp_df, base_split,
                        fraction, dataset, seed,
                    )
                    all_rows.append(row)

                    if row.get("status") == "OK":
                        logger.info(
                            f"    → RMSE={row.get('test_rmse','?'):.4f}  "
                            f"n_train={row.get('n_train_fwd','?')}"
                        )

    if not all_rows:
        logger.warning("No results generated.")
        sys.exit(0)

    # Save raw
    raw_df   = pd.DataFrame(all_rows)
    raw_path = TABLES_DIR / "low_data_raw.csv"
    raw_df.to_csv(raw_path, index=False)
    logger.info(f"\nRaw results → {raw_path}")

    # Aggregate across seeds
    ok = raw_df[raw_df["status"] == "OK"]
    if len(ok) > 0:
        agg_rows = []
        for (model, dataset, frac), grp in ok.groupby(["model","dataset","fraction"]):
            vals = grp["test_rmse"].dropna()
            agg_rows.append({
                "model":          model,
                "dataset":        dataset,
                "fraction":       frac,
                "n_seeds":        len(grp),
                "n_train_fwd_mean": round(float(grp["n_train_fwd"].mean()), 0),
                "test_rmse_mean": round(float(vals.mean()), 4),
                "test_rmse_std":  round(float(vals.std()), 4) if len(vals)>1 else 0.0,
            })
        agg_df   = pd.DataFrame(agg_rows)
        agg_path = TABLES_DIR / "low_data_aggregated.csv"
        agg_df.to_csv(agg_path, index=False)
        logger.info(f"Aggregated results → {agg_path}")

        # Plot
        try:
            plot_learning_curves(agg_df)
        except Exception as e:
            logger.error(f"  Plot failed: {e}")
    else:
        agg_df = pd.DataFrame()

    n_ok  = sum(1 for r in all_rows if r.get("status") == "OK")
    n_err = len(all_rows) - n_ok
    logger.info(f"\nDone: {n_ok} OK, {n_err} failed/skipped")
    logger.info("Next: python scripts/12_statistical_analysis.py")


if __name__ == "__main__":
    main()
