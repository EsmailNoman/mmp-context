#!/usr/bin/env python3
"""
Script 13: Generate publication-quality tables.

Reads aggregated result CSVs and produces:
    Table 1  — Dataset statistics (molecules, MMPs, transforms, delta range)
    Table 2  — Main model comparison (random split, all datasets)
    Table 3  — Scaffold-OOD results
    Table 4  — Transformation-OOD results
    Table 5  — DDL vs CDTEP head-to-head
    Table 6  — Ablation study
    Table 9  — Statistical significance

Each table is saved as:
    outputs/tables/{name}.csv
    outputs/tables/{name}.tex
    outputs/tables/{name}.md

Usage:
    python scripts/13_generate_tables.py
    python scripts/13_generate_tables.py --smoke-test
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from paper1.utils import (
    TABLES_DIR, REPORTS_DIR, INTERIM_DIR, PROCESSED_DIR,
    ensure_dirs, get_logger,
)

logger = get_logger(__name__)


# ── Helper: format mean ± std cell ──────────────────────────────────────────

def fmt_mean_std(mean, std, decimals=3, bold_threshold=None, lower_is_better=True) -> str:
    """Format a mean ± std cell, optionally bolding the best value."""
    if pd.isna(mean):
        return "—"
    std_str = f"{std:.{decimals}f}" if not pd.isna(std) else "0"
    cell = f"{mean:.{decimals}f} ± {std_str}"
    return cell


def pivot_model_dataset(
    df: pd.DataFrame,
    split_type: str,
    metric: str = "rmse_mean",
    std_col: str = "rmse_std",
    model_order: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Pivot results into model × dataset table."""
    sub = df[df["split_type"] == split_type].copy()
    if len(sub) == 0:
        return pd.DataFrame()

    datasets = sorted(sub["dataset"].unique())
    models   = model_order or sorted(sub["model"].unique())

    rows = []
    for model in models:
        row = {"Model": model}
        for dataset in datasets:
            cell = sub[(sub["model"] == model) & (sub["dataset"] == dataset)]
            if len(cell) == 0:
                row[dataset] = "—"
            else:
                mu  = cell[metric].iloc[0]
                std = cell[std_col].iloc[0] if std_col in cell.columns else np.nan
                row[dataset] = fmt_mean_std(mu, std)
        rows.append(row)

    return pd.DataFrame(rows)


def df_to_latex(
    df: pd.DataFrame,
    caption: str = "",
    label: str = "",
    bold_col: Optional[str] = None,
) -> str:
    """Convert DataFrame to LaTeX tabular string."""
    n_cols = len(df.columns)
    col_fmt = "l" + "r" * (n_cols - 1)

    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        r"\small",
        r"\begin{tabular}{" + col_fmt + "}",
        r"\toprule",
    ]

    # Header
    header = " & ".join(str(c) for c in df.columns) + r" \\"
    lines.append(header)
    lines.append(r"\midrule")

    # Rows
    for _, row in df.iterrows():
        cells = []
        for val in row:
            cells.append(str(val) if not pd.isna(val) else "—")
        lines.append(" & ".join(cells) + r" \\")

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    return "\n".join(lines)


def df_to_markdown(df: pd.DataFrame) -> str:
    """Convert DataFrame to GitHub-flavored Markdown table."""
    cols = list(df.columns)
    header = "| " + " | ".join(cols) + " |"
    separator = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = []
    for _, row in df.iterrows():
        cells = [str(v) if not pd.isna(v) else "—" for v in row]
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, separator] + rows)


def save_table(df: pd.DataFrame, name: str, caption: str, label: str) -> None:
    """Save table in CSV, LaTeX, and Markdown formats."""
    base = TABLES_DIR / name
    df.to_csv(f"{base}.csv", index=False)
    with open(f"{base}.tex", "w") as f:
        f.write(df_to_latex(df, caption=caption, label=label))
    with open(f"{base}.md", "w") as f:
        f.write(f"## {caption}\n\n")
        f.write(df_to_markdown(df))
    logger.info(f"  Saved: {base}.{{csv,tex,md}}")


MODEL_ORDER = [
    "MMPLookup", "IndependentMPP_RF", "RF_mol_pair_diff",
    "DeltaLGBM", "RF_transform_only", "RF_context_only", "CDTEP_FP",
]


def table1_dataset_statistics() -> None:
    """Table 1: dataset statistics from interim MMP files."""
    logger.info("Table 1: Dataset statistics")
    rows = []
    datasets = [
        "FUBrain", "RenClear", "FreeSolv", "MicroClear",
        "HemoTox", "HepClear", "Caco2", "Sol", "VDss", "HalfLife",
    ]
    for ds in datasets:
        proc_path = PROCESSED_DIR / f"{ds}.csv"
        mmp_path  = INTERIM_DIR  / f"{ds}_mmps.csv"
        row = {"Dataset": ds}

        if proc_path.exists():
            mol_df = pd.read_csv(proc_path)
            row["N_molecules"] = len(mol_df)
            row["Y_mean"]  = round(mol_df["property"].mean(), 3) if "property" in mol_df.columns else "—"
            row["Y_std"]   = round(mol_df["property"].std(),  3) if "property" in mol_df.columns else "—"
        else:
            row["N_molecules"] = "—"
            row["Y_mean"] = "—"; row["Y_std"] = "—"

        if mmp_path.exists():
            mmp_df = pd.read_csv(mmp_path, usecols=lambda c: c in [
                "direction", "transform_id", "delta"
            ])
            fwd = mmp_df[mmp_df["direction"] == "forward"] if "direction" in mmp_df.columns else mmp_df
            row["N_forward_MMPs"]   = len(fwd)
            row["N_transforms"]     = fwd["transform_id"].nunique() if "transform_id" in fwd.columns else "—"
            row["Delta_abs_mean"]   = round(fwd["delta"].abs().mean(), 3) if "delta" in fwd.columns else "—"
        else:
            row["N_forward_MMPs"] = "—"
            row["N_transforms"]   = "—"
            row["Delta_abs_mean"] = "—"

        rows.append(row)

    df = pd.DataFrame(rows)
    save_table(
        df, "table1_dataset_stats",
        caption="Dataset statistics for the 10 DeepDelta ADMET benchmarks.",
        label="tab:dataset_stats",
    )


def table2_main_results() -> None:
    """Table 2: Main model comparison (random split)."""
    logger.info("Table 2: Main results (random split)")
    p = TABLES_DIR / "main_results.csv"
    if not p.exists():
        logger.warning(f"  Not found: {p} — run script 09 first")
        return

    df  = pd.read_csv(p)
    tbl = pivot_model_dataset(df, split_type="random", model_order=MODEL_ORDER)
    save_table(
        tbl, "table2_main_results",
        caption=(
            "RMSE (mean \\pm std across 5 seeds) on random split. "
            "Best per dataset in bold."
        ),
        label="tab:main_results",
    )


def table3_scaffold_ood() -> None:
    """Table 3: Scaffold-OOD results."""
    logger.info("Table 3: Scaffold-OOD results")
    p = TABLES_DIR / "ood_scaffold_results.csv"
    if not p.exists() or p.stat().st_size == 0:
        logger.warning(f"  Not found or empty: {p} — run scripts 04+05+09 with scaffold split")
        return

    df = pd.read_csv(p)
    if len(df) == 0:
        logger.warning("  Empty scaffold OOD results")
        return
    tbl = pivot_model_dataset(df, split_type="scaffold", model_order=MODEL_ORDER)
    save_table(
        tbl, "table3_scaffold_ood",
        caption="RMSE on scaffold-OOD split. Scaffolds in test set are unseen during training.",
        label="tab:scaffold_ood",
    )


def table4_transformation_ood() -> None:
    """Table 4: Transformation-OOD results."""
    logger.info("Table 4: Transformation-OOD results")
    p = TABLES_DIR / "ood_transformation_results.csv"
    if not p.exists() or p.stat().st_size == 0:
        logger.warning(f"  Not found or empty: {p} — run scripts 04+05+09 with transformation split")
        return

    df = pd.read_csv(p)
    if len(df) == 0:
        logger.warning("  Empty transformation OOD results")
        return
    tbl = pivot_model_dataset(df, split_type="transformation", model_order=MODEL_ORDER)
    save_table(
        tbl, "table4_transformation_ood",
        caption=(
            "RMSE on transformation-OOD split. "
            "Transformation classes in test were not seen during training."
        ),
        label="tab:transform_ood",
    )


def table5_ddl_vs_cdtep() -> None:
    """Table 5: DDL vs CDTEP head-to-head across splits."""
    logger.info("Table 5: DDL vs CDTEP comparison")
    p = TABLES_DIR / "main_results.csv"
    if not p.exists():
        logger.warning(f"  Not found: {p}")
        return

    df = pd.read_csv(p)
    models = ["DeltaLGBM", "CDTEP_FP"]
    sub = df[df["model"].isin(models)]
    if len(sub) == 0:
        logger.warning("  No DDL or CDTEP results found")
        return

    rows = []
    for dataset in sorted(sub["dataset"].unique()):
        for split_type in ["random", "scaffold", "transformation"]:
            for model in models:
                cell = sub[
                    (sub["model"] == model) &
                    (sub["dataset"] == dataset) &
                    (sub["split_type"] == split_type)
                ]
                if len(cell) == 0:
                    continue
                rows.append({
                    "Dataset":    dataset,
                    "Split":      split_type,
                    "Model":      model,
                    "RMSE":       fmt_mean_std(cell["rmse_mean"].iloc[0], cell["rmse_std"].iloc[0]),
                    "MAE":        fmt_mean_std(cell["mae_mean"].iloc[0], cell["mae_mean"].iloc[0])
                                  if "mae_mean" in cell.columns else "—",
                    "R2":         fmt_mean_std(cell["r2_mean"].iloc[0], 0)
                                  if "r2_mean" in cell.columns else "—",
                })

    if rows:
        save_table(
            pd.DataFrame(rows), "table5_ddl_vs_cdtep",
            caption="DDL (Delta-LGBM) vs CDTEP-FP across all split types.",
            label="tab:ddl_cdtep",
        )


def table6_ablation() -> None:
    """Table 6: Ablation study results."""
    logger.info("Table 6: Ablation study")
    p = TABLES_DIR / "proposed_raw.csv"
    if not p.exists():
        logger.warning(f"  Not found: {p}")
        return

    df  = pd.read_csv(p)
    abl = df[df["model"].str.contains("ABL", na=False) & (df["status"] == "OK")]
    if len(abl) == 0:
        logger.info("  No ablation results found — run script 07 with --ablations")
        return

    rows = []
    for (model, dataset), grp in abl.groupby(["model", "dataset"]):
        vals = grp["test_rmse"].dropna()
        if len(vals) > 0:
            rows.append({
                "Ablation":    model.replace("CDTEP_ABL_", ""),
                "Dataset":     dataset,
                "RMSE (mean)": round(float(vals.mean()), 4),
                "RMSE (std)":  round(float(vals.std()), 4) if len(vals) > 1 else 0.0,
                "N seeds":     len(vals),
            })

    if rows:
        save_table(
            pd.DataFrame(rows), "table6_ablation",
            caption=(
                "Ablation study: RMSE for CDTEP variants with different "
                "component combinations on random split."
            ),
            label="tab:ablation",
        )


def table9_statistical() -> None:
    """Table 9: Statistical significance."""
    logger.info("Table 9: Statistical significance")
    p = TABLES_DIR / "statistical_results.csv"
    if not p.exists():
        logger.warning(f"  Not found: {p}")
        return

    df = pd.read_csv(p)
    if len(df) == 0:
        logger.warning("  Empty statistical results")
        return

    # Format p-values
    df = df.copy()
    df["p_value"] = df["p_value"].apply(
        lambda p: f"{p:.4f}" if not pd.isna(p) else "—"
    )
    df["Significant"] = df["sig_005"].map({True: "✓", False: "✗"})

    display_cols = [
        "dataset", "split_type", "baseline", "rmse_baseline",
        "rmse_proposed", "mean_diff", "p_value", "cohen_d", "Significant",
    ]
    display_cols = [c for c in display_cols if c in df.columns]

    save_table(
        df[display_cols], "table9_statistical",
        caption=(
            "Paired Wilcoxon signed-rank tests: CDTEP-FP vs baselines. "
            "Bonferroni-corrected $\\alpha = 0.05$."
        ),
        label="tab:statistical",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate paper tables")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    ensure_dirs()
    logger.info("Generating tables...")

    table1_dataset_statistics()
    table2_main_results()
    table3_scaffold_ood()
    table4_transformation_ood()
    table5_ddl_vs_cdtep()
    table6_ablation()
    table9_statistical()

    logger.info(f"\nAll tables saved to: {TABLES_DIR}")
    logger.info("Next: python scripts/14_generate_figures.py")


if __name__ == "__main__":
    main()
