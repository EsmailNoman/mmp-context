#!/usr/bin/env python3
"""
Script 16: Measure label noise, duplicate records and property conflicts.

QUESTION
--------
P0.1 showed that within-transformation variance in dY is 0.949 kcal/mol on FreeSolv,
0.673 log units on Sol and 0.361 on HemoTox. That residual is context-dependence
PLUS measurement noise. This script asks whether the measurement-noise part can be
estimated at all from the data actually in the repository.

HOW A NOISE ESTIMATE WOULD BE POSSIBLE
--------------------------------------
Only through repeated records of the same molecule. Two raw rows that reduce to the
same standardized molecule but carry different Y values are the only evidence of
measurement spread available here. But a repeated row is not automatically a
repeated experiment, so this script classifies every collapse by WHY it happened:

  exact_duplicate_row          identical raw SMILES string, twice
  notation_only                different SMILES spelling, same molecule, nothing stripped
  salt_or_mixture_collapse     a '.' component was removed by SaltRemover
  other_standardization_collapse  the structure changed some other way

Only the first two are treated as the same chemical entity. A salt and its free base
are different records with legitimately different measured values -- pooling them
would manufacture "noise" out of real chemistry. They are reported and excluded.

THE TWO FAILURE MODES, BOTH REPORTED
------------------------------------
  Over-estimate: two records that are chemically different but collapse anyway.
                 Handled by the classification above.
  Under-estimate: ONE measurement entered twice under two spellings gives a
                 difference of exactly zero and drags sigma down. Groups with zero
                 spread are counted separately, and sigma is reported both with and
                 without them. The truth is bracketed, not pinned.

If there is not enough evidence, the script says the noise floor is NOT IDENTIFIABLE
and reports the critical sigma instead -- the measurement standard deviation that
would be needed to explain away the whole P0.1 residual, so it can be compared
against published assay reproducibility by hand.

IT MODIFIES NOTHING. It reads data/raw, data/processed, data/interim, data/splits
and outputs/reports, and writes only under outputs_v2/. It imports the repository's
own standardization code read-only, so the grouping matches what script 02 did.

USAGE
-----
    python scripts/16_measure_label_noise.py
    python scripts/16_measure_label_noise.py --datasets Sol FreeSolv HemoTox
    python scripts/16_measure_label_noise.py --skip-splits      # faster

OUTPUT
------
    outputs_v2/tables/label_noise_summary.csv       one row per endpoint
    outputs_v2/tables/label_noise_groups_{DS}.csv   every repeated-record group
    outputs_v2/tables/p01_reassessment.csv          P0.1 residual vs noise
    outputs_v2/tables/split_pair_counts.csv         rows vs unique pairs per partition
    outputs_v2/reports/label_noise.json             full machine-readable record
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

RAW_DIR = REPO_ROOT / "data" / "raw"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
INTERIM_DIR = REPO_ROOT / "data" / "interim"
SPLITS_DIR = REPO_ROOT / "data" / "splits"
CONFIGS_DIR = REPO_ROOT / "configs"
OLD_REPORTS = REPO_ROOT / "outputs" / "reports"
OUT_ROOT = REPO_ROOT / "outputs_v2"
OUT_TABLES = OUT_ROOT / "tables"
OUT_REPORTS = OUT_ROOT / "reports"

# Columns that would carry provenance if the source files had any.
PROVENANCE_HINTS = [
    "source", "reference", "doi", "pubmed", "pmid", "citation", "assay",
    "assay_id", "experiment", "lab", "year", "method", "protocol",
    "chembl_id", "cid", "std_dev", "sd", "error", "n_replicates", "units",
]

# The two classes treated as the same chemical entity.
SAME_ENTITY = {"exact_duplicate_row", "notation_only"}

# A noise estimate is only declared identifiable above these thresholds.
MIN_GROUPS_FOR_ESTIMATE = 20
MIN_NONZERO_GROUPS_FOR_ESTIMATE = 5


# ------------------------------------------------------------------- utilities

def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def decimal_places(value) -> int:
    s = str(value)
    if "." not in s or "e" in s.lower():
        return 0
    return len(s.split(".")[-1].rstrip())


def load_std_config():
    """Rebuild the exact StandardizationConfig that scripts/02 used."""
    from paper1.data.standardization import StandardizationConfig
    from paper1.utils.config import load_yaml

    data_cfg = load_yaml(CONFIGS_DIR / "data.yaml")
    d = data_cfg.get("standardization", {})
    return StandardizationConfig(
        canonicalize=d.get("canonicalize", True),
        remove_salts=d.get("remove_salts", True),
        min_heavy_atoms=d.get("min_heavy_atoms", 3),
        max_heavy_atoms=d.get("max_heavy_atoms", 100),
        allowed_elements=set(d.get("allowed_elements", [])) or None,
    ), d


def naive_canonical(smiles: str):
    """Canonical SMILES with NO standardization: tells us if only the spelling differed."""
    from rdkit import Chem
    mol = Chem.MolFromSmiles(str(smiles).strip())
    if mol is None:
        return None
    try:
        return Chem.MolToSmiles(mol, canonical=True)
    except Exception:
        return None


def classify_group(raw_strings: list[str], naive_canons: list) -> str:
    if len(set(raw_strings)) == 1:
        return "exact_duplicate_row"
    valid = [c for c in naive_canons if c is not None]
    if len(valid) == len(naive_canons) and len(set(valid)) == 1:
        return "notation_only"
    if any("." in s for s in raw_strings):
        return "salt_or_mixture_collapse"
    return "other_standardization_collapse"


def sigma_estimates(groups: list[np.ndarray]) -> dict:
    """
    Pooled within-group SD of Y, plus a robust estimate from two-record groups.

    sigma here is the standard deviation of a single measurement of Y.
    The noise floor on dY = Y(B) - Y(A) is sqrt(2) * sigma.
    """
    usable = [g for g in groups if len(g) > 1]
    if not usable:
        return {}

    df_total = sum(len(g) - 1 for g in usable)
    ss = sum(float(((g - g.mean()) ** 2).sum()) for g in usable)
    sigma_pooled = math.sqrt(ss / df_total) if df_total > 0 else float("nan")

    pairs = [g for g in usable if len(g) == 2]
    diffs = np.array([abs(float(g[0] - g[1])) for g in pairs]) if pairs else np.array([])

    out = {
        "n_groups_used": len(usable),
        "n_records_used": int(sum(len(g) for g in usable)),
        "degrees_of_freedom": int(df_total),
        "sigma_pooled": sigma_pooled,
        "delta_noise_floor_sqrt2_sigma": sigma_pooled * math.sqrt(2),
    }
    if len(diffs):
        out.update({
            "n_two_record_groups": int(len(diffs)),
            "abs_diff_median": float(np.median(diffs)),
            "abs_diff_sd": float(diffs.std(ddof=1)) if len(diffs) > 1 else float("nan"),
            "abs_diff_q25": float(np.percentile(diffs, 25)),
            "abs_diff_q75": float(np.percentile(diffs, 75)),
            "abs_diff_q90": float(np.percentile(diffs, 90)),
            "abs_diff_q95": float(np.percentile(diffs, 95)),
            "abs_diff_max": float(diffs.max()),
            # MAD-style: |d| has median 0.6745*sqrt(2)*sigma under normality
            "sigma_robust_from_median_abs_diff":
                float(np.median(diffs) / (0.6745 * math.sqrt(2))),
        })
    return out


# ---------------------------------------------------------------- per endpoint

def analyse_endpoint(dataset: str, std_cfg, verbose: bool = True) -> dict:
    from paper1.data.standardization import standardize_smiles

    raw_path = RAW_DIR / f"{dataset}.csv"
    if not raw_path.exists():
        return {"dataset": dataset, "status": "SKIP",
                "reason": f"raw file not found: {raw_path}"}

    raw = pd.read_csv(raw_path)
    rec: dict = {
        "dataset": dataset,
        "status": "OK",
        "provenance": {
            "raw_file": str(raw_path),
            "raw_sha256": sha256_of(raw_path),
            "n_raw_rows": int(len(raw)),
            "raw_columns": list(raw.columns),
        },
    }

    # ---- A. is there ANY provenance to link repeats to experiments? ----------
    extra = [c for c in raw.columns if c.upper() not in ("SMILES", "Y")]
    hits = [c for c in raw.columns if c.lower() in PROVENANCE_HINTS]
    rec["provenance_available"] = {
        "non_smiles_non_y_columns": extra,
        "recognised_provenance_columns": hits,
        "can_link_repeats_to_experiments": bool(hits),
        "note": (
            "No column identifies a publication, assay, protocol or replicate "
            "count, so repeated records cannot be attributed to independent "
            "experiments. Every repeat below is of UNKNOWN provenance."
            if not hits else
            "Candidate provenance columns found; inspect them before assuming "
            "repeats are independent experiments."
        ),
    }

    if "SMILES" not in raw.columns or "Y" not in raw.columns:
        rec["status"] = "ERROR"
        rec["reason"] = f"expected SMILES and Y columns, found {list(raw.columns)}"
        return rec

    y = pd.to_numeric(raw["Y"], errors="coerce")
    dps = [decimal_places(v) for v in raw["Y"]]
    modal_dp = int(pd.Series(dps).mode().iloc[0]) if len(dps) else 0
    rec["value_precision"] = {
        "decimal_places_min": int(min(dps)) if dps else 0,
        "decimal_places_modal": modal_dp,
        "decimal_places_max": int(max(dps)) if dps else 0,
        "rounding_step": 10.0 ** (-modal_dp),
        "rounding_sd_contribution": (10.0 ** (-modal_dp)) / math.sqrt(12),
        "n_y_non_numeric": int(y.isna().sum()),
    }

    # ---- B. standardize every raw row, exactly as scripts/02 did -------------
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")

    rows = []
    for i, r in raw.iterrows():
        res = standardize_smiles(r["SMILES"], std_cfg)
        rows.append({
            "raw_index": int(i),
            "raw_smiles": str(r["SMILES"]).strip(),
            "y": float(y.iloc[i]) if pd.notna(y.iloc[i]) else np.nan,
            "std_canon": res.canon_smiles,
            "std_flag": res.flag,
            "naive_canon": naive_canonical(r["SMILES"]),
        })
    std = pd.DataFrame(rows)

    kept = std[std["std_flag"].isna() & std["y"].notna()].copy()
    removed = std[std["std_flag"].notna()]
    rec["standardization"] = {
        "n_kept": int(len(kept)),
        "n_removed": int(len(removed)),
        "removal_reasons": removed["std_flag"].value_counts().to_dict(),
        "n_unique_raw_smiles_strings": int(std["raw_smiles"].nunique()),
        "n_unique_standardized_molecules": int(kept["std_canon"].nunique()),
        "note": "Removals here are curation decisions, not duplicates. "
                "min_heavy_atoms strips the smallest molecules from the endpoint.",
    }

    # ---- C. group repeated records, classify why they collapsed -------------
    group_rows = []
    counts_by_class: dict[str, int] = {}
    for canon, g in kept.groupby("std_canon"):
        if len(g) < 2:
            continue
        vals = g["y"].to_numpy(dtype=float)
        cls = classify_group(g["raw_smiles"].tolist(), g["naive_canon"].tolist())
        counts_by_class[cls] = counts_by_class.get(cls, 0) + 1
        group_rows.append({
            "dataset": dataset,
            "std_canon": canon,
            "classification": cls,
            "same_chemical_entity": cls in SAME_ENTITY,
            "n_records": int(len(g)),
            "raw_smiles_distinct": int(g["raw_smiles"].nunique()),
            "y_values": ";".join(f"{v:g}" for v in vals),
            "y_min": float(vals.min()),
            "y_max": float(vals.max()),
            "y_range": float(vals.max() - vals.min()),
            "y_mean": float(vals.mean()),
            "y_sd": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
            "conflicting": bool((vals.max() - vals.min()) > 0),
            "exceeds_pipeline_threshold_0p5": bool((vals.max() - vals.min()) > 0.5),
            "raw_smiles_examples": " | ".join(g["raw_smiles"].unique()[:3]),
        })

    groups_df = pd.DataFrame(group_rows)
    n_dup_records = int(len(kept) - kept["std_canon"].nunique())

    rec["repeats"] = {
        "n_molecules_unique": int(kept["std_canon"].nunique()),
        "n_repeated_record_groups": int(len(groups_df)),
        "n_surplus_records_removed_by_dedup": n_dup_records,
        "groups_by_classification": counts_by_class,
    }

    if len(groups_df) == 0:
        rec["noise_estimate"] = {
            "identifiable": False,
            "reason": "no molecule appears more than once after standardization",
        }
        rec["_groups_df"] = groups_df
        return rec

    same = groups_df[groups_df["same_chemical_entity"]]
    other = groups_df[~groups_df["same_chemical_entity"]]
    n_conflict_same = int((same["y_range"] > 0).sum())

    rec["repeats"].update({
        "n_groups_same_entity": int(len(same)),
        "n_groups_excluded_not_same_entity": int(len(other)),
        "n_groups_same_entity_with_conflict": n_conflict_same,
        "n_groups_same_entity_identical_values": int((same["y_range"] == 0).sum()),
        "n_groups_exceeding_pipeline_threshold":
            int(groups_df["exceeds_pipeline_threshold_0p5"].sum()),
    })

    # ---- D/E. the estimate, or an honest refusal ----------------------------
    same_groups_all = [
        np.array([float(x) for x in r.split(";")])
        for r in same["y_values"]
    ]
    same_groups_nonzero = [
        np.array([float(x) for x in r.split(";")])
        for r in same[same["y_range"] > 0]["y_values"]
    ]

    identifiable = (
        len(same) >= MIN_GROUPS_FOR_ESTIMATE
        and n_conflict_same >= MIN_NONZERO_GROUPS_FOR_ESTIMATE
    )

    est = {
        "identifiable": bool(identifiable),
        "criteria": {
            "min_same_entity_groups": MIN_GROUPS_FOR_ESTIMATE,
            "observed_same_entity_groups": int(len(same)),
            "min_groups_with_differing_values": MIN_NONZERO_GROUPS_FOR_ESTIMATE,
            "observed_groups_with_differing_values": n_conflict_same,
        },
    }
    if not identifiable:
        est["reason"] = (
            f"only {len(same)} same-entity repeat groups, {n_conflict_same} of them "
            "with differing values. Too few to estimate a measurement standard "
            "deviation. The noise floor is NOT identifiable from this file."
        )
    else:
        lower = sigma_estimates(same_groups_all)
        upper = sigma_estimates(same_groups_nonzero)
        est["sigma_lower_bound_all_same_entity_groups"] = lower
        est["sigma_upper_bound_conflicting_groups_only"] = upper
        est["interpretation"] = (
            "The lower bound includes groups whose values are identical, which may "
            "be one measurement recorded twice; including them pulls sigma down. "
            "The upper bound uses only groups that actually disagree, which excludes "
            "genuine zero-error replicates and pulls sigma up. The true measurement "
            "sigma lies between them, assuming these repeats are independent "
            "experiments -- which the source file gives no way to confirm."
        )

    rec["noise_estimate"] = est
    rec["_groups_df"] = groups_df
    return rec


# -------------------------------------------------- cross-check and reassessment

def crosscheck_preparation_report(results: list[dict]) -> dict:
    path = OLD_REPORTS / "preparation_report.json"
    if not path.exists():
        return {"available": False, "path": str(path)}
    try:
        prep = json.load(open(path))
    except Exception as exc:
        return {"available": False, "error": str(exc)}
    by_ds = {r.get("dataset"): r for r in prep if isinstance(r, dict)}
    rows = []
    for res in results:
        if res.get("status") != "OK":
            continue
        ds = res["dataset"]
        p = by_ds.get(ds, {})
        rows.append({
            "dataset": ds,
            "recomputed_n_kept_standardization": res["standardization"]["n_kept"],
            "report_n_after_standardization": p.get("n_after_standardization"),
            "recomputed_n_surplus_records": res["repeats"]["n_surplus_records_removed_by_dedup"],
            "report_n_duplicates_removed": p.get("n_duplicates_removed"),
            "report_n_final": p.get("n_final"),
        })
    return {"available": True, "path": str(path), "comparison": rows}


def reassess_p01(results: list[dict]) -> pd.DataFrame:
    """Put the P0.1 residual next to whatever noise estimate exists."""
    p01_path = OUT_TABLES / "context_dependence_summary.csv"
    if not p01_path.exists():
        return pd.DataFrame()
    try:
        p01 = pd.read_csv(p01_path)
    except Exception:
        return pd.DataFrame()
    p01 = p01[(p01.get("policy") == "one_frag") & (p01.get("status") == "OK")]
    if len(p01) == 0:
        return pd.DataFrame()

    by_ds = {r["dataset"]: r for r in results if r.get("status") == "OK"}
    rows = []
    for _, r in p01.iterrows():
        ds = r["dataset"]
        sd_within = float(r["sd_within_pooled"])
        sigma_critical = sd_within / math.sqrt(2)
        res = by_ds.get(ds, {})
        est = res.get("noise_estimate", {})
        row = {
            "dataset": ds,
            "sd_within_transformation": round(sd_within, 4),
            "sd_overall": round(float(r["sd_overall"]), 4),
            "icc1": round(float(r["icc1"]), 4),
            "sigma_critical_would_explain_all_residual": round(sigma_critical, 4),
            "noise_identifiable": est.get("identifiable", False),
        }
        if est.get("identifiable"):
            lo = est["sigma_lower_bound_all_same_entity_groups"]["sigma_pooled"]
            hi = est["sigma_upper_bound_conflicting_groups_only"]["sigma_pooled"]
            row["sigma_lower"] = round(lo, 4)
            row["sigma_upper"] = round(hi, 4)
            for name, s in (("lower", lo), ("upper", hi)):
                floor = math.sqrt(2) * s
                frac = min(1.0, (floor ** 2) / (sd_within ** 2)) if sd_within > 0 else np.nan
                resid = math.sqrt(max(0.0, sd_within ** 2 - floor ** 2))
                row[f"delta_noise_floor_{name}"] = round(floor, 4)
                row[f"noise_share_of_within_variance_{name}"] = round(frac, 4)
                row[f"context_sd_after_noise_{name}"] = round(resid, 4)
        rows.append(row)
    return pd.DataFrame(rows)


def split_pair_counts(datasets: list[str]) -> pd.DataFrame:
    """
    Requirement 7: do duplicate fragmentations change the evaluation splits?

    The split FILES are molecule-level and are not affected. What changes is the
    number of PAIRS each partition yields, because the pipeline counts rows and
    a pair can contribute several rows. Read-only: nothing is rewritten.
    """
    rows = []
    for ds in datasets:
        mmp_path = INTERIM_DIR / f"{ds}_mmps.csv"
        if not mmp_path.exists():
            continue
        mmp = pd.read_csv(mmp_path)
        fwd = mmp[mmp["direction"] == "forward"]
        for split_type in ("random", "scaffold", "transformation"):
            d = SPLITS_DIR / split_type / ds
            if not d.is_dir():
                continue
            for jf in sorted(d.glob("seed_*.json")):
                try:
                    blob = json.load(open(jf))
                except Exception as exc:
                    rows.append({"dataset": ds, "split_type": split_type,
                                 "seed_file": jf.name, "status": f"UNREADABLE: {exc}"})
                    continue
                if "mol_ids" not in blob:
                    rows.append({
                        "dataset": ds, "split_type": split_type, "seed_file": jf.name,
                        "status": "INCOMPATIBLE: no mol_ids key "
                                  f"(has {sorted(blob.keys())})",
                    })
                    continue
                for part, ids in blob["mol_ids"].items():
                    s = set(ids)
                    sel = fwd[fwd["mol_id_a"].isin(s) & fwd["mol_id_b"].isin(s)]
                    n_rows, n_pairs = len(sel), sel["pair_id"].nunique()
                    rows.append({
                        "dataset": ds,
                        "split_type": split_type,
                        "seed_file": jf.name,
                        "partition": part,
                        "status": "OK",
                        "n_molecules": len(ids),
                        "n_forward_rows": int(n_rows),
                        "n_unique_pairs": int(n_pairs),
                        "inflation_rows_over_pairs": (
                            round(n_rows / n_pairs, 3) if n_pairs else np.nan
                        ),
                    })
    return pd.DataFrame(rows)


# -------------------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser(description="Measure label noise and duplicate records")
    ap.add_argument("--datasets", nargs="+", default=None)
    ap.add_argument("--skip-splits", action="store_true",
                    help="skip the split pair-count audit")
    args = ap.parse_args()

    try:
        std_cfg, std_cfg_dict = load_std_config()
    except Exception as exc:
        print(f"FATAL: cannot load the repository standardization config: {exc}",
              file=sys.stderr)
        print("Run this from the repository root with the mmp_context env active.",
              file=sys.stderr)
        return 2

    if args.datasets:
        datasets = args.datasets
    else:
        datasets = sorted(p.stem for p in RAW_DIR.glob("*.csv"))
    if not datasets:
        print(f"FATAL: no raw CSVs in {RAW_DIR}", file=sys.stderr)
        return 2

    OUT_TABLES.mkdir(parents=True, exist_ok=True)
    OUT_REPORTS.mkdir(parents=True, exist_ok=True)

    print(f"Reading from : {RAW_DIR}")
    print(f"Writing to   : {OUT_ROOT}  (nothing under outputs/ is touched)")
    print(f"Datasets     : {', '.join(datasets)}")
    print(f"Std config   : {std_cfg_dict}")
    print()

    results, summary_rows = [], []

    for ds in datasets:
        print(f"[{ds}]")
        try:
            res = analyse_endpoint(ds, std_cfg)
        except Exception as exc:
            print(f"   ERROR: {exc}")
            results.append({"dataset": ds, "status": "ERROR", "reason": str(exc)})
            continue

        if res.get("status") != "OK":
            print(f"   {res['status']}: {res.get('reason')}")
            results.append(res)
            continue

        gdf = res.pop("_groups_df")
        if len(gdf):
            gdf.sort_values("y_range", ascending=False).to_csv(
                OUT_TABLES / f"label_noise_groups_{ds}.csv", index=False)

        s, rep, est = res["standardization"], res["repeats"], res["noise_estimate"]
        prov = res["provenance_available"]

        print(f"   raw rows {res['provenance']['n_raw_rows']:>5}  "
              f"kept {s['n_kept']:>5}  removed {s['n_removed']:>4}  "
              f"unique molecules {s['n_unique_standardized_molecules']:>5}")
        print(f"   repeated-record groups {rep['n_repeated_record_groups']:>4}  "
              f"(same entity {rep.get('n_groups_same_entity', 0)}, "
              f"conflicting {rep.get('n_groups_same_entity_with_conflict', 0)}, "
              f"excluded {rep.get('n_groups_excluded_not_same_entity', 0)})")
        print(f"   classes: {rep['groups_by_classification']}")
        print(f"   provenance columns: "
              f"{prov['recognised_provenance_columns'] or 'NONE -- repeats cannot be linked to experiments'}")

        row = {
            "dataset": ds,
            "n_raw_rows": res["provenance"]["n_raw_rows"],
            "n_kept_after_standardization": s["n_kept"],
            "n_removed_by_standardization": s["n_removed"],
            "n_unique_molecules": s["n_unique_standardized_molecules"],
            "n_surplus_duplicate_records": rep["n_surplus_records_removed_by_dedup"],
            "n_repeat_groups_total": rep["n_repeated_record_groups"],
            "n_repeat_groups_same_entity": rep.get("n_groups_same_entity", 0),
            "n_repeat_groups_conflicting": rep.get("n_groups_same_entity_with_conflict", 0),
            "n_repeat_groups_excluded": rep.get("n_groups_excluded_not_same_entity", 0),
            "n_groups_over_pipeline_threshold_0p5":
                rep.get("n_groups_exceeding_pipeline_threshold", 0),
            "provenance_columns": ";".join(prov["recognised_provenance_columns"]) or "none",
            "can_link_to_experiments": prov["can_link_repeats_to_experiments"],
            "modal_decimal_places": res["value_precision"]["decimal_places_modal"],
            "rounding_sd_contribution":
                round(res["value_precision"]["rounding_sd_contribution"], 6),
            "noise_identifiable": est.get("identifiable", False),
            "raw_sha256": res["provenance"]["raw_sha256"][:16],
        }

        if est.get("identifiable"):
            lo = est["sigma_lower_bound_all_same_entity_groups"]
            hi = est["sigma_upper_bound_conflicting_groups_only"]
            row.update({
                "sigma_lower": round(lo["sigma_pooled"], 4),
                "sigma_upper": round(hi["sigma_pooled"], 4),
                "delta_noise_floor_lower": round(lo["delta_noise_floor_sqrt2_sigma"], 4),
                "delta_noise_floor_upper": round(hi["delta_noise_floor_sqrt2_sigma"], 4),
                "abs_diff_median": round(hi.get("abs_diff_median", float("nan")), 4),
                "abs_diff_sd": round(hi.get("abs_diff_sd", float("nan")), 4),
                "abs_diff_q75": round(hi.get("abs_diff_q75", float("nan")), 4),
                "abs_diff_q95": round(hi.get("abs_diff_q95", float("nan")), 4),
                "abs_diff_max": round(hi.get("abs_diff_max", float("nan")), 4),
            })
            print(f"   sigma_Y in [{lo['sigma_pooled']:.4f}, {hi['sigma_pooled']:.4f}]  "
                  f"-> dY noise floor in "
                  f"[{lo['delta_noise_floor_sqrt2_sigma']:.4f}, "
                  f"{hi['delta_noise_floor_sqrt2_sigma']:.4f}]")
        else:
            row["noise_not_identifiable_reason"] = est.get("reason", "")
            print(f"   NOISE FLOOR NOT IDENTIFIABLE -- {est.get('reason', '')}")

        summary_rows.append(row)
        results.append(res)
        print()

    summary_columns = [
        "dataset", "n_raw_rows", "n_kept_after_standardization",
        "n_removed_by_standardization", "n_unique_molecules",
        "n_surplus_duplicate_records", "n_repeat_groups_total",
        "n_repeat_groups_same_entity", "n_repeat_groups_conflicting",
        "n_repeat_groups_excluded", "n_groups_over_pipeline_threshold_0p5",
        "provenance_columns", "can_link_to_experiments", "modal_decimal_places",
        "rounding_sd_contribution", "noise_identifiable",
        "sigma_lower", "sigma_upper", "delta_noise_floor_lower",
        "delta_noise_floor_upper", "abs_diff_median", "abs_diff_sd",
        "abs_diff_q75", "abs_diff_q95", "abs_diff_max",
        "noise_not_identifiable_reason", "raw_sha256",
    ]
    summary = pd.DataFrame(summary_rows, columns=summary_columns)
    summary.to_csv(OUT_TABLES / "label_noise_summary.csv", index=False)

    reassess = reassess_p01(results)
    if len(reassess):
        reassess.to_csv(OUT_TABLES / "p01_reassessment.csv", index=False)
        print("P0.1 REASSESSMENT")
        print(reassess.to_string(index=False))
        print()

    splits = pd.DataFrame()
    if not args.skip_splits:
        print("Auditing split pair counts (read-only)...")
        ok = [r["dataset"] for r in results if r.get("status") == "OK"]
        splits = split_pair_counts(ok)
        if len(splits):
            splits.to_csv(OUT_TABLES / "split_pair_counts.csv", index=False)
            good = splits[splits["status"] == "OK"]
            if len(good):
                infl = good["inflation_rows_over_pairs"].dropna()
                print(f"   {len(good)} partitions audited; "
                      f"rows/pairs inflation median {infl.median():.3f}, "
                      f"max {infl.max():.3f}")
            bad = splits[splits["status"] != "OK"]
            if len(bad):
                print(f"   {len(bad)} split files unreadable or incompatible "
                      "(see split_pair_counts.csv)")
        print()

    report = {
        "script": "16_measure_label_noise.py",
        "standardization_config": std_cfg_dict,
        "deduplication": {
            "key": "canonical SMILES after standardization",
            "conflict_strategy_used_by_script_02": "median",
            "pipeline_warning_threshold": 0.5,
            "note": "scripts/02 keeps the record closest to the median and discards "
                    "the rest. The discarded values are not written anywhere, so the "
                    "spread they represent is invisible downstream.",
        },
        "classification_rules": {
            "exact_duplicate_row": "identical raw SMILES string; same entity",
            "notation_only": "different spelling, identical molecule before any "
                             "standardization; same entity",
            "salt_or_mixture_collapse": "a '.' component removed by SaltRemover; "
                                        "NOT the same entity, excluded",
            "other_standardization_collapse": "structure changed some other way; "
                                              "NOT the same entity, excluded",
        },
        "identifiability_thresholds": {
            "min_same_entity_groups": MIN_GROUPS_FOR_ESTIMATE,
            "min_groups_with_differing_values": MIN_NONZERO_GROUPS_FOR_ESTIMATE,
        },
        "limitations": [
            "OBSERVATION: the source files carry only SMILES and Y. No publication, "
            "assay, protocol or replicate-count column exists.",
            "CONSEQUENCE: no repeat can be shown to be an independent experiment. "
            "Every sigma below rests on the ASSUMPTION that same-entity repeats are "
            "independent measurements, which cannot be checked from these files.",
            "A single measurement entered twice under two spellings contributes a "
            "difference of zero and biases sigma downward.",
            "Two genuinely different substances that collapse to one canonical "
            "SMILES bias sigma upward; the classification excludes the detectable "
            "cases, not the undetectable ones.",
            "A sigma estimated from the molecules that happen to be duplicated need "
            "not apply to the rest of the endpoint.",
            "sqrt(2)*sigma is the floor for dY only if the two measurements are "
            "independent and equally precise.",
        ],
        "crosscheck_preparation_report": crosscheck_preparation_report(results),
        "results": results,
    }
    with open(OUT_REPORTS / "label_noise.json", "w") as fh:
        json.dump(report, fh, indent=2, default=str)

    print("=" * 72)
    print(f"Summary      : {OUT_TABLES / 'label_noise_summary.csv'}")
    print(f"Groups       : {OUT_TABLES}/label_noise_groups_*.csv")
    if len(reassess):
        print(f"Reassessment : {OUT_TABLES / 'p01_reassessment.csv'}")
    if len(splits):
        print(f"Split audit  : {OUT_TABLES / 'split_pair_counts.csv'}")
    print(f"Report       : {OUT_REPORTS / 'label_noise.json'}")
    print()
    print("HOW TO READ THIS")
    print("  OBSERVED : record counts, classifications, value spreads.")
    print("  ASSUMED  : that same-entity repeats are independent experiments.")
    print("             The source files contain nothing that can confirm it.")
    print("  INFERRED : sigma_Y and the dY noise floor, valid only under that")
    print("             assumption. Where it says NOT IDENTIFIABLE, no estimate")
    print("             exists and sigma_critical is the number to compare against")
    print("             published assay reproducibility by hand.")

    n_err = sum(1 for r in results if r.get("status") == "ERROR")
    return 1 if n_err else 0


if __name__ == "__main__":
    sys.exit(main())
