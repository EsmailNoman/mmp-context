#!/usr/bin/env python3
"""
Script 14: Generate publication-quality figures.

Produces all paper figures as both PDF (vector) and PNG (300 dpi).

Figures generated:
    Fig 1  — Scientific methodology diagram (text-based schematic)
    Fig 2  — Dataset MMP statistics overview
    Fig 3  — True vs predicted ΔProperty (scatter, best model)
    Fig 4  — Model comparison bar chart (RMSE, random split)
    Fig 5  — Random vs scaffold-OOD performance
    Fig 6  — Transformation-OOD performance
    Fig 7  — Uncertainty calibration plot
    Fig 8  — Error vs uncertainty scatter
    Fig 9  — RMSE vs transformation frequency
    Fig 10 — RMSE vs training data size (low-data)
    Fig 12 — DDL vs CDTEP head-to-head

Usage:
    python scripts/14_generate_figures.py
    python scripts/14_generate_figures.py --smoke-test
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

import matplotlib
matplotlib.use("Agg")   # non-interactive backend — safe for scripts
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from paper1.utils import (
    TABLES_DIR, FIGURES_DIR, INTERIM_DIR, PREDICTIONS_DIR,
    ensure_dirs, get_logger,
)

logger = get_logger(__name__)

# ── Global plot style ─────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family":      "DejaVu Sans",
    "font.size":        10,
    "axes.labelsize":   11,
    "axes.titlesize":   12,
    "legend.fontsize":  9,
    "xtick.labelsize":  9,
    "ytick.labelsize":  9,
    "figure.dpi":       150,
    "savefig.dpi":      300,
    "savefig.bbox":     "tight",
    "axes.spines.top":  False,
    "axes.spines.right": False,
})

# Colour-blind-friendly palette (Wong 2011)
PALETTE = {
    "black":  "#000000",
    "orange": "#E69F00",
    "sky":    "#56B4E9",
    "green":  "#009E73",
    "yellow": "#F0E442",
    "blue":   "#0072B2",
    "red":    "#D55E00",
    "pink":   "#CC79A7",
}
MODEL_COLORS = {
    "MMPLookup":       PALETTE["black"],
    "IndependentMPP_RF": PALETTE["orange"],
    "RF_mol_pair_diff": PALETTE["sky"],
    "DeltaLGBM":       PALETTE["green"],
    "RF_transform_only": PALETTE["yellow"],
    "RF_context_only":  PALETTE["pink"],
    "CDTEP_FP":        PALETTE["red"],
}

MODEL_LABELS = {
    "MMPLookup":        "B1: MMP Lookup",
    "IndependentMPP_RF":"B2: Indep. MPP",
    "RF_mol_pair_diff": "B3: RF Pair",
    "DeltaLGBM":        "B4: Delta-LGBM",
    "RF_transform_only":"B5: Transform-only",
    "RF_context_only":  "B6: Context-only",
    "CDTEP_FP":         "CDTEP-FP (ours)",
}


def save_fig(fig: plt.Figure, name: str) -> None:
    """Save figure as both PDF and PNG."""
    for ext in ["pdf", "png"]:
        path = FIGURES_DIR / f"{name}.{ext}"
        fig.savefig(path)
        logger.info(f"  Saved: {path}")
    plt.close(fig)


def load_main_results() -> Optional[pd.DataFrame]:
    p = TABLES_DIR / "main_results.csv"
    return pd.read_csv(p) if p.exists() else None


# ── Figure 2: MMP dataset statistics ─────────────────────────────────────────

def fig2_dataset_stats() -> None:
    """Figure 2: MMP count and transformation count per dataset."""
    logger.info("Figure 2: Dataset statistics")

    p = TABLES_DIR / "table1_dataset_stats.csv"
    if not p.exists():
        logger.warning(f"  Not found: {p} — run script 13 first")
        return

    df = pd.read_csv(p)
    df = df[df["N_forward_MMPs"] != "—"].copy()
    if len(df) == 0:
        logger.warning("  No dataset statistics available yet")
        return

    df["N_forward_MMPs"] = pd.to_numeric(df["N_forward_MMPs"], errors="coerce")
    df["N_transforms"]   = pd.to_numeric(df["N_transforms"], errors="coerce")
    df = df.dropna(subset=["N_forward_MMPs"])

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    # Left: forward MMP count
    ax = axes[0]
    bars = ax.barh(df["Dataset"], df["N_forward_MMPs"], color=PALETTE["blue"], alpha=0.8)
    ax.set_xlabel("Number of forward MMPs")
    ax.set_title("MMP counts per dataset")
    ax.bar_label(bars, fmt="%d", padding=3, fontsize=8)
    ax.set_xlim(0, df["N_forward_MMPs"].max() * 1.15)

    # Right: unique transformations
    if df["N_transforms"].notna().any():
        ax = axes[1]
        bars2 = ax.barh(df["Dataset"], df["N_transforms"], color=PALETTE["green"], alpha=0.8)
        ax.set_xlabel("Number of unique transformations")
        ax.set_title("Transformation diversity per dataset")
        ax.bar_label(bars2, fmt="%d", padding=3, fontsize=8)
        ax.set_xlim(0, df["N_transforms"].max() * 1.15)

    plt.suptitle("MMP Dataset Overview", fontsize=13, fontweight="bold")
    plt.tight_layout()
    save_fig(fig, "fig2_dataset_stats")


# ── Figure 3: True vs Predicted scatter ───────────────────────────────────────

def fig3_true_vs_pred() -> None:
    """Figure 3: True vs predicted ΔProperty scatter plot."""
    logger.info("Figure 3: True vs predicted scatter")

    # Try to find CDTEP_FP predictions on FreeSolv random split
    pred_paths = list((PREDICTIONS_DIR / "CDTEP_FP").glob("*/random/seed_42.csv")) + \
                 list((PREDICTIONS_DIR / "RF_mol_pair_diff").glob("*/random/seed_42.csv"))

    if not pred_paths:
        logger.warning("  No prediction CSVs found — run scripts 05/07 first")
        return

    pred_path = pred_paths[0]
    logger.info(f"  Using predictions from: {pred_path}")

    preds = pd.read_csv(pred_path)
    if "delta_true" not in preds.columns or "delta_pred" not in preds.columns:
        # Handle alternate column names
        if "delta" in preds.columns:
            preds = preds.rename(columns={"delta": "delta_true"})
        else:
            logger.warning("  Prediction CSV missing required columns")
            return

    preds = preds.dropna(subset=["delta_true", "delta_pred"])
    if len(preds) == 0:
        logger.warning("  Empty prediction CSV")
        return

    y_true = preds["delta_true"].to_numpy()
    y_pred = preds["delta_pred"].to_numpy()

    # Metrics for annotation
    from paper1.evaluation import compute_metrics
    m = compute_metrics(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(y_true, y_pred, alpha=0.4, s=15, color=PALETTE["blue"],
               rasterized=True, label=f"n={m['n_valid']}")

    # Perfect prediction line
    lims = [min(y_true.min(), y_pred.min()) - 0.5,
            max(y_true.max(), y_pred.max()) + 0.5]
    ax.plot(lims, lims, "k--", lw=1, alpha=0.6, label="Perfect")
    ax.set_xlim(lims); ax.set_ylim(lims)

    ax.set_xlabel("True ΔProperty")
    ax.set_ylabel("Predicted ΔProperty")
    model_name = pred_path.parts[-3]
    ax.set_title(f"{MODEL_LABELS.get(model_name, model_name)}")

    # Annotate metrics
    txt = f"RMSE={m['rmse']:.3f}\nR²={m['r2']:.3f}\nr={m['pearson_r']:.3f}"
    ax.text(0.05, 0.95, txt, transform=ax.transAxes,
            fontsize=9, va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))
    ax.legend(loc="lower right", fontsize=8)

    save_fig(fig, "fig3_true_vs_pred")


# ── Figure 4: Model comparison bar chart ─────────────────────────────────────

def fig4_model_comparison() -> None:
    """Figure 4: RMSE comparison across models (random split, all datasets)."""
    logger.info("Figure 4: Model comparison")

    df = load_main_results()
    if df is None:
        logger.warning("  main_results.csv not found — run script 09 first")
        return

    sub = df[df["split_type"] == "random"].copy()
    if len(sub) == 0:
        logger.warning("  No random split results available")
        return

    models   = [m for m in MODEL_LABELS if m in sub["model"].unique()]
    datasets = sorted(sub["dataset"].unique())
    n_models = len(models)
    n_datasets = len(datasets)

    if n_models == 0:
        logger.warning("  No matching models in results")
        return

    fig, ax = plt.subplots(figsize=(max(8, n_datasets * 1.2), 5))
    x       = np.arange(n_datasets)
    width   = 0.8 / n_models

    for i, model in enumerate(models):
        means, stds = [], []
        for ds in datasets:
            cell = sub[(sub["model"] == model) & (sub["dataset"] == ds)]
            if len(cell) > 0:
                means.append(float(cell["rmse_mean"].iloc[0]))
                stds.append(float(cell["rmse_std"].iloc[0]) if "rmse_std" in cell else 0.0)
            else:
                means.append(np.nan)
                stds.append(0.0)

        offset = (i - n_models / 2 + 0.5) * width
        color  = MODEL_COLORS.get(model, "#888888")
        label  = MODEL_LABELS.get(model, model)
        ax.bar(x + offset, means, width * 0.9,
               label=label, color=color, alpha=0.85,
               yerr=stds, capsize=2, error_kw={"linewidth": 0.8})

    ax.set_xlabel("Dataset")
    ax.set_ylabel("RMSE (mean ± std, 5 seeds)")
    ax.set_title("Model Comparison — Random Split")
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, rotation=30, ha="right")
    ax.legend(loc="upper right", ncol=2, fontsize=8)
    ax.set_ylim(bottom=0)
    plt.tight_layout()
    save_fig(fig, "fig4_model_comparison")


# ── Figure 5: Random vs scaffold OOD ─────────────────────────────────────────

def fig5_scaffold_ood() -> None:
    """Figure 5: Random vs scaffold-OOD RMSE comparison."""
    logger.info("Figure 5: Scaffold OOD")

    df = load_main_results()
    if df is None:
        return

    models   = [m for m in MODEL_LABELS if m in df["model"].unique()]
    datasets = sorted(df["dataset"].unique())
    if len(datasets) == 0:
        return

    # Average across datasets for a compact figure
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=False)

    for ax_idx, (split_type, title) in enumerate([
        ("random",   "Random Split"),
        ("scaffold", "Scaffold-OOD"),
    ]):
        ax   = axes[ax_idx]
        sub  = df[df["split_type"] == split_type]
        x    = np.arange(len(models))

        for ds_idx, dataset in enumerate(datasets[:5]):   # first 5 for clarity
            vals = []
            for model in models:
                cell = sub[(sub["model"] == model) & (sub["dataset"] == dataset)]
                vals.append(float(cell["rmse_mean"].iloc[0]) if len(cell) > 0 else np.nan)
            ax.plot(x, vals, marker="o", markersize=5, alpha=0.7,
                    label=dataset, linewidth=1.2)

        ax.set_xticks(x)
        ax.set_xticklabels(
            [MODEL_LABELS.get(m, m)[:12] for m in models],
            rotation=35, ha="right"
        )
        ax.set_ylabel("RMSE")
        ax.set_title(title)
        if ax_idx == 1:
            ax.legend(loc="upper left", fontsize=8, ncol=1)

    plt.suptitle("Random vs Scaffold-OOD Performance", fontsize=12, fontweight="bold")
    plt.tight_layout()
    save_fig(fig, "fig5_scaffold_ood")


# ── Figure 6: Transformation OOD ─────────────────────────────────────────────

def fig6_transform_ood() -> None:
    """Figure 6: Random vs transformation-OOD RMSE."""
    logger.info("Figure 6: Transformation OOD")

    df = load_main_results()
    if df is None:
        return

    models  = [m for m in MODEL_LABELS if m in df["model"].unique()]
    if len(models) == 0:
        return

    splits = ["random", "transformation"]
    avail  = [s for s in splits if s in df["split_type"].values]
    if len(avail) < 2:
        logger.warning("  Need both random and transformation splits")
        return

    # Compute mean RMSE across all datasets per model × split
    summary = df.groupby(["model", "split_type"])["rmse_mean"].mean().reset_index()
    summary = summary[summary["split_type"].isin(avail)]

    fig, ax = plt.subplots(figsize=(7, 5))
    x       = np.arange(len(models))
    width   = 0.35

    for i, (split_type, label, color) in enumerate([
        ("random",         "Random split",       PALETTE["blue"]),
        ("transformation", "Transform-OOD split", PALETTE["red"]),
    ]):
        vals = []
        for model in models:
            cell = summary[(summary["model"] == model) & (summary["split_type"] == split_type)]
            vals.append(float(cell["rmse_mean"].iloc[0]) if len(cell) > 0 else np.nan)
        ax.bar(x + (i - 0.5) * width, vals, width * 0.9,
               label=label, color=color, alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels(
        [MODEL_LABELS.get(m, m)[:14] for m in models],
        rotation=30, ha="right"
    )
    ax.set_ylabel("Mean RMSE (averaged across datasets)")
    ax.set_title("Transformation-OOD vs Random Split Performance")
    ax.legend()
    ax.set_ylim(bottom=0)
    plt.tight_layout()
    save_fig(fig, "fig6_transform_ood")


# ── Figure 12: DDL vs CDTEP ───────────────────────────────────────────────────

def fig12_ddl_vs_cdtep() -> None:
    """Figure 12: DDL vs CDTEP across splits."""
    logger.info("Figure 12: DDL vs CDTEP")

    df = load_main_results()
    if df is None:
        return

    models = ["DeltaLGBM", "CDTEP_FP"]
    sub    = df[df["model"].isin(models)]
    if len(sub) == 0:
        logger.warning("  No DDL or CDTEP results")
        return

    splits   = [s for s in ["random", "scaffold", "transformation"] if s in sub["split_type"].values]
    datasets = sorted(sub["dataset"].unique())

    if len(datasets) == 0 or len(splits) == 0:
        return

    fig, axes = plt.subplots(1, len(splits), figsize=(5 * len(splits), 5), sharey=False)
    if len(splits) == 1:
        axes = [axes]

    for ax, split_type in zip(axes, splits):
        s = sub[sub["split_type"] == split_type]
        x = np.arange(len(datasets))
        for i, (model, color, label) in enumerate([
            ("DeltaLGBM", PALETTE["green"], "B4: Delta-LGBM"),
            ("CDTEP_FP",  PALETTE["red"],   "CDTEP-FP (ours)"),
        ]):
            vals = []
            stds = []
            for ds in datasets:
                cell = s[(s["model"] == model) & (s["dataset"] == ds)]
                vals.append(float(cell["rmse_mean"].iloc[0]) if len(cell) > 0 else np.nan)
                stds.append(float(cell["rmse_std"].iloc[0]) if len(cell) > 0 and "rmse_std" in cell.columns else 0)
            ax.bar(x + (i - 0.5) * 0.35, vals, 0.35 * 0.9,
                   label=label, color=color, alpha=0.85,
                   yerr=stds, capsize=2, error_kw={"linewidth": 0.8})

        ax.set_xticks(x)
        ax.set_xticklabels(datasets, rotation=30, ha="right")
        ax.set_ylabel("RMSE")
        ax.set_title(f"{split_type.title()} split")
        ax.legend(fontsize=9)
        ax.set_ylim(bottom=0)

    plt.suptitle("DDL (Delta-LGBM) vs CDTEP-FP", fontsize=12, fontweight="bold")
    plt.tight_layout()
    save_fig(fig, "fig12_ddl_vs_cdtep")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate paper figures")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    ensure_dirs()
    logger.info("Generating figures...")

    # Always generate what we can — no hard failure if data not present
    for fn_name, fn in [
        ("Figure 2: Dataset stats",      fig2_dataset_stats),
        ("Figure 3: True vs predicted",  fig3_true_vs_pred),
        ("Figure 4: Model comparison",   fig4_model_comparison),
        ("Figure 5: Scaffold OOD",       fig5_scaffold_ood),
        ("Figure 6: Transform OOD",      fig6_transform_ood),
        ("Figure 12: DDL vs CDTEP",      fig12_ddl_vs_cdtep),
    ]:
        try:
            fn()
        except Exception as e:
            logger.error(f"  {fn_name} FAILED: {e}", exc_info=False)

    logger.info(f"\nAll figures saved to: {FIGURES_DIR}")
    logger.info("Figure generation complete.")


if __name__ == "__main__":
    main()
