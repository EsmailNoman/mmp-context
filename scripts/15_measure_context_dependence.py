#!/usr/bin/env python3
"""
Script 15: Measure context-dependence of matched-molecular-pair transformation effects.

QUESTION
--------
For a fixed chemical transformation T (e.g. CC[*:1] >> C[*:1]), how much does the
observed property change dY vary when T is applied in different molecular contexts?

If that variation is small, the effect of a transformation is essentially a constant
and a lookup table is sufficient -- there is no context-dependence to model.
If it is large, a context-aware model has something to learn. This script measures
which of those is true, on real data, with no model and no GPU.

WHAT IT DOES NOT DO
-------------------
It does NOT separate context-dependence from experimental noise. Within-transformation
variance is an UPPER BOUND on context-dependence:

    Var_within(dY | T)  =  Var_context(dY | T)  +  Var_noise(dY)

and because dY = Y(B) - Y(A) is a difference of two measurements,
Var_noise(dY) >= 2 * sigma_Y^2 even if the transformation effect is perfectly constant.
Quantifying sigma_Y requires the duplicate-measurement analysis (P0.2). Until that
exists, this script reports a bound, not a decomposition. It says so in its output.

IT MODIFIES NOTHING. It reads data/interim/*_mmps.csv and writes only under
outputs_v2/. It imports nothing from the paper1 package, so it cannot affect
scripts 01-14 or anything in outputs/.

USAGE
-----
    python scripts/15_measure_context_dependence.py
    python scripts/15_measure_context_dependence.py --datasets Sol MicroClear
    python scripts/15_measure_context_dependence.py --min-group 10 --n-permutations 500

OUTPUT
------
    outputs_v2/tables/context_dependence_summary.csv     one row per dataset x policy
    outputs_v2/tables/context_dependence_classes_{DS}.csv  per-transformation detail
    outputs_v2/reports/context_dependence.json           full record incl. provenance
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------- configuration

REPO_ROOT = Path(__file__).resolve().parents[1]
INTERIM_DIR = REPO_ROOT / "data" / "interim"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
OUT_ROOT = REPO_ROOT / "outputs_v2"
OUT_TABLES = OUT_ROOT / "tables"
OUT_REPORTS = OUT_ROOT / "reports"

REQUIRED_COLUMNS = [
    "mol_id_a", "mol_id_b", "delta", "context",
    "transformation", "transform_id", "pair_id", "direction", "n_context",
]

# A pair whose two molecules differ can be fragmented several ways. Each way is a
# separate row with its own (context, variable_a, variable_b) and transform_id.
# "all_frag"  keeps every fragmentation (status quo of scripts 05/07)
# "one_frag"  keeps one row per unordered pair: the fragmentation with the largest
#             context, ties broken on transform_id so the choice is deterministic
POLICIES = ["one_frag", "all_frag"]


# ---------------------------------------------------------------------- helpers

def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def provenance(dataset: str, mmp_path: Path) -> dict:
    """Record enough to prove later which file produced which number."""
    rec = {
        "dataset": dataset,
        "mmp_file": str(mmp_path),
        "mmp_sha256": sha256_of(mmp_path),
        "mmp_bytes": mmp_path.stat().st_size,
    }
    proc_path = PROCESSED_DIR / f"{dataset}.csv"
    if proc_path.exists():
        proc = pd.read_csv(proc_path)
        prop = pd.to_numeric(proc.get("property"), errors="coerce").dropna()
        rec.update({
            "processed_file": str(proc_path),
            "processed_sha256": sha256_of(proc_path),
            "n_molecules": int(len(proc)),
            "property_min": float(prop.min()) if len(prop) else None,
            "property_max": float(prop.max()) if len(prop) else None,
            "property_mean": float(prop.mean()) if len(prop) else None,
            "property_std": float(prop.std()) if len(prop) else None,
        })
    else:
        rec["processed_file"] = None
        rec["warning"] = f"{proc_path} not found; molecule-level provenance unavailable"
    return rec


def apply_policy(fwd: pd.DataFrame, policy: str) -> pd.DataFrame:
    """Reduce duplicate fragmentations according to the chosen policy."""
    if policy == "all_frag":
        return fwd.reset_index(drop=True)
    if policy == "one_frag":
        ordered = fwd.sort_values(
            ["pair_id", "n_context", "transform_id"],
            ascending=[True, False, True],
            kind="mergesort",
        )
        return ordered.drop_duplicates("pair_id", keep="first").reset_index(drop=True)
    raise ValueError(f"unknown policy: {policy!r}")


def variance_decomposition(groups: list[np.ndarray]) -> dict:
    """
    One-way ANOVA of delta with transformation identity as the grouping factor.

    eta2  = SS_between / SS_total
            the share of dY variance explained by WHICH transformation it is.
            Biased upward when there are many small groups -- compare to the
            permutation null before interpreting it.

    icc1  = (MS_b - MS_w) / (MS_b + (n0 - 1) * MS_w)
            one-way random-effects intraclass correlation, bias-corrected for
            unequal group sizes. This is the headline estimate.

    1 - icc1 is the share attributable to CONTEXT PLUS NOISE, not context alone.
    """
    sizes = np.array([len(g) for g in groups], dtype=float)
    k = len(groups)
    n_total = float(sizes.sum())
    if k < 2 or n_total <= k:
        return {}

    all_vals = np.concatenate(groups)
    grand = all_vals.mean()
    means = np.array([g.mean() for g in groups])

    ss_between = float(np.sum(sizes * (means - grand) ** 2))
    ss_within = float(sum(((g - g.mean()) ** 2).sum() for g in groups))
    ss_total = ss_between + ss_within

    df_b, df_w = k - 1, n_total - k
    ms_b, ms_w = ss_between / df_b, ss_within / df_w

    # n0: the "effective" group size for unbalanced designs
    n0 = (n_total - (sizes ** 2).sum() / n_total) / (k - 1)
    denom = ms_b + (n0 - 1.0) * ms_w
    icc1 = (ms_b - ms_w) / denom if denom > 0 else np.nan

    return {
        "k_transformations": int(k),
        "n_pairs_used": int(n_total),
        "sd_overall": float(all_vals.std(ddof=1)),
        "sd_within_pooled": float(np.sqrt(ms_w)),
        "sd_between_means": float(means.std(ddof=1)),
        "ms_between": ms_b,
        "ms_within": ms_w,
        "eta2": ss_between / ss_total if ss_total > 0 else np.nan,
        "icc1": float(icc1),
        "n0_effective_group_size": float(n0),
        "variance_ratio_within_over_overall": (
            float(np.sqrt(ms_w) / all_vals.std(ddof=1))
            if all_vals.std(ddof=1) > 0 else np.nan
        ),
    }


def permutation_null(groups: list[np.ndarray], n_perm: int, seed: int) -> dict:
    """
    With many small groups, eta2 is large even when transformation identity carries
    no information. Shuffling delta across all retained pairs, keeping group sizes
    fixed, gives the eta2 you would see by chance. Anything at or below this null
    is not evidence of anything.
    """
    sizes = [len(g) for g in groups]
    pooled = np.concatenate(groups)
    observed = variance_decomposition(groups)
    if not observed:
        return {}

    rng = np.random.default_rng(seed)
    null_eta2 = np.empty(n_perm)
    null_icc1 = np.empty(n_perm)
    for i in range(n_perm):
        shuffled = rng.permutation(pooled)
        cuts = np.cumsum(sizes)[:-1]
        perm_groups = np.split(shuffled, cuts)
        stats = variance_decomposition(perm_groups)
        null_eta2[i] = stats.get("eta2", np.nan)
        null_icc1[i] = stats.get("icc1", np.nan)

    obs_eta2 = observed["eta2"]
    # one-sided p with the +1 correction, so p is never exactly zero
    p_value = float((np.sum(null_eta2 >= obs_eta2) + 1) / (n_perm + 1))

    return {
        "n_permutations": int(n_perm),
        "null_eta2_mean": float(np.nanmean(null_eta2)),
        "null_eta2_p95": float(np.nanpercentile(null_eta2, 95)),
        "null_icc1_mean": float(np.nanmean(null_icc1)),
        "eta2_excess_over_null": float(obs_eta2 - np.nanmean(null_eta2)),
        "p_value_permutation": p_value,
    }


def class_table(df: pd.DataFrame, min_group: int) -> pd.DataFrame:
    """Per-transformation detail, for inspecting the extremes by hand."""
    rows = []
    for tid, sub in df.groupby("transform_id"):
        if len(sub) < min_group:
            continue
        d = sub["delta"].to_numpy(dtype=float)
        q1, q3 = np.percentile(d, [25, 75])
        rows.append({
            "transform_id": tid,
            "transformation": sub["transformation"].iloc[0],
            "n_pairs": int(len(sub)),
            "n_distinct_contexts": int(sub["context"].nunique()),
            "delta_mean": float(d.mean()),
            "delta_sd": float(d.std(ddof=1)),
            "delta_min": float(d.min()),
            "delta_max": float(d.max()),
            "delta_iqr": float(q3 - q1),
            "delta_range": float(d.max() - d.min()),
        })
    out = pd.DataFrame(rows)
    if len(out):
        out = out.sort_values("delta_sd", ascending=False).reset_index(drop=True)
    return out


# ------------------------------------------------------------------- per dataset

def analyse_dataset(
    dataset: str,
    mmp_path: Path,
    min_group: int,
    sensitivity_groups: list[int],
    n_perm: int,
    seed: int,
) -> dict:
    df = pd.read_csv(mmp_path)

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        return {
            "dataset": dataset,
            "status": "ERROR",
            "reason": f"missing required columns: {missing}",
        }

    fwd = df[df["direction"] == "forward"].copy()
    fwd["delta"] = pd.to_numeric(fwd["delta"], errors="coerce")
    n_delta_nan = int(fwd["delta"].isna().sum())
    fwd = fwd.dropna(subset=["delta"])

    if len(fwd) == 0:
        return {"dataset": dataset, "status": "SKIP", "reason": "no forward pairs"}

    molecules = pd.unique(
        np.concatenate([fwd["mol_id_a"].to_numpy(), fwd["mol_id_b"].to_numpy()])
    )

    result = {
        "dataset": dataset,
        "status": "OK",
        "provenance": provenance(dataset, mmp_path),
        "counts_raw": {
            "rows_all_directions": int(len(df)),
            "rows_forward": int(len(fwd)),
            "delta_non_numeric_dropped": n_delta_nan,
            "unique_pairs": int(fwd["pair_id"].nunique()),
            "unique_transformations": int(fwd["transform_id"].nunique()),
            "unique_contexts": int(fwd["context"].nunique()),
            "unique_molecules_in_pairs": int(len(molecules)),
            "rows_per_pair_mean": float(len(fwd) / fwd["pair_id"].nunique()),
            "rows_per_pair_max": int(fwd["pair_id"].value_counts().max()),
            "pairs_with_multiple_fragmentations": int(
                (fwd["pair_id"].value_counts() > 1).sum()
            ),
        },
        "policies": {},
    }

    for policy in POLICIES:
        sub = apply_policy(fwd, policy)
        counts = sub["transform_id"].value_counts()

        policy_rec = {
            "n_rows": int(len(sub)),
            "n_unique_pairs": int(sub["pair_id"].nunique()),
            "n_transformations": int(sub["transform_id"].nunique()),
            "n_distinct_contexts": int(sub["context"].nunique()),
            "transformations_with_1_pair": int((counts == 1).sum()),
            "sd_all_pairs": float(sub["delta"].std(ddof=1)),
            "min_group_results": {},
        }

        for mg in sorted(set(sensitivity_groups + [min_group])):
            keep_ids = counts[counts >= mg].index
            kept = sub[sub["transform_id"].isin(keep_ids)]
            if kept["transform_id"].nunique() < 2:
                policy_rec["min_group_results"][str(mg)] = {
                    "status": "SKIP",
                    "reason": f"fewer than 2 transformation classes with >= {mg} pairs",
                    "n_transformations_retained": int(kept["transform_id"].nunique()),
                    "n_pairs_retained": int(len(kept)),
                }
                continue

            groups = [
                g["delta"].to_numpy(dtype=float)
                for _, g in kept.groupby("transform_id")
            ]
            stats = variance_decomposition(groups)
            stats["n_transformations_retained"] = int(kept["transform_id"].nunique())
            stats["n_pairs_retained"] = int(len(kept))
            stats["pct_pairs_retained"] = float(100.0 * len(kept) / len(sub))
            stats["n_distinct_contexts_retained"] = int(kept["context"].nunique())
            stats["mean_contexts_per_transformation"] = float(
                kept.groupby("transform_id")["context"].nunique().mean()
            )
            # only permute at the primary threshold -- it is the expensive step
            if mg == min_group:
                stats.update(permutation_null(groups, n_perm, seed))
            stats["status"] = "OK"
            policy_rec["min_group_results"][str(mg)] = stats

        result["policies"][policy] = policy_rec

    # per-class detail written for the primary policy at the primary threshold
    result["_class_table"] = class_table(apply_policy(fwd, "one_frag"), min_group)
    return result


# -------------------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser(
        description="Measure context-dependence of MMP transformation effects"
    )
    ap.add_argument("--datasets", nargs="+", default=None,
                    help="dataset names; default = every *_mmps.csv found")
    ap.add_argument("--min-group", type=int, default=5,
                    help="minimum pairs per transformation class (default 5)")
    ap.add_argument("--sensitivity-groups", nargs="+", type=int, default=[3, 5, 10],
                    help="additional thresholds to report (default 3 5 10)")
    ap.add_argument("--n-permutations", type=int, default=200,
                    help="permutation-null replicates (default 200)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--interim-dir", default=None,
                    help="override data/interim location")
    args = ap.parse_args()

    interim = Path(args.interim_dir) if args.interim_dir else INTERIM_DIR
    if not interim.is_dir():
        print(f"FATAL: interim directory not found: {interim}", file=sys.stderr)
        return 2

    if args.datasets:
        paths = [(d, interim / f"{d}_mmps.csv") for d in args.datasets]
        absent = [str(p) for _, p in paths if not p.exists()]
        if absent:
            print("FATAL: requested MMP files not found:", file=sys.stderr)
            for a in absent:
                print(f"  {a}", file=sys.stderr)
            return 2
    else:
        found = sorted(interim.glob("*_mmps.csv"))
        if not found:
            print(f"FATAL: no *_mmps.csv in {interim}. Run scripts/03 first.",
                  file=sys.stderr)
            return 2
        paths = [(p.name[:-len("_mmps.csv")], p) for p in found]

    OUT_TABLES.mkdir(parents=True, exist_ok=True)
    OUT_REPORTS.mkdir(parents=True, exist_ok=True)

    print(f"Reading from : {interim}")
    print(f"Writing to   : {OUT_ROOT}  (nothing under outputs/ is touched)")
    print(f"Datasets     : {', '.join(d for d, _ in paths)}")
    print(f"min_group={args.min_group}  permutations={args.n_permutations}  seed={args.seed}")
    print()

    results, summary_rows = [], []

    for dataset, path in paths:
        print(f"[{dataset}] {path.name}")
        try:
            res = analyse_dataset(
                dataset, path, args.min_group,
                list(args.sensitivity_groups), args.n_permutations, args.seed,
            )
        except Exception as exc:  # keep going; report the failure honestly
            print(f"   ERROR: {exc}")
            results.append({"dataset": dataset, "status": "ERROR", "reason": str(exc)})
            continue

        if res.get("status") != "OK":
            print(f"   {res['status']}: {res.get('reason')}")
            results.append(res)
            continue

        ctab = res.pop("_class_table")
        if len(ctab):
            ctab.insert(0, "dataset", dataset)
            ctab.to_csv(
                OUT_TABLES / f"context_dependence_classes_{dataset}.csv", index=False
            )

        c = res["counts_raw"]
        print(f"   forward rows {c['rows_forward']:>6}  "
              f"unique pairs {c['unique_pairs']:>6}  "
              f"transformations {c['unique_transformations']:>5}  "
              f"contexts {c['unique_contexts']:>6}")
        print(f"   pairs with >1 fragmentation: "
              f"{c['pairs_with_multiple_fragmentations']} "
              f"(max {c['rows_per_pair_max']} per pair)")

        for policy, prec in res["policies"].items():
            key = str(args.min_group)
            st = prec["min_group_results"].get(key, {})
            if st.get("status") != "OK":
                print(f"   {policy:9s} min_group={args.min_group}: "
                      f"{st.get('status','?')} - {st.get('reason','')}")
                summary_rows.append({
                    "dataset": dataset, "policy": policy,
                    "min_group": args.min_group,
                    "status": st.get("status", "SKIP"),
                    "reason": st.get("reason", ""),
                })
                continue

            print(f"   {policy:9s} classes {st['n_transformations_retained']:>4}  "
                  f"pairs {st['n_pairs_retained']:>5} "
                  f"({st['pct_pairs_retained']:.0f}%)  "
                  f"sd_within {st['sd_within_pooled']:.3f} / "
                  f"sd_overall {st['sd_overall']:.3f}  "
                  f"ICC {st['icc1']:.3f}  "
                  f"eta2 {st['eta2']:.3f} (null {st.get('null_eta2_mean', float('nan')):.3f}, "
                  f"p={st.get('p_value_permutation', float('nan')):.4f})")

            summary_rows.append({
                "dataset": dataset,
                "policy": policy,
                "min_group": args.min_group,
                "status": "OK",
                "n_unique_pairs_total": prec["n_unique_pairs"],
                "n_transformations_total": prec["n_transformations"],
                "n_distinct_contexts_total": prec["n_distinct_contexts"],
                "n_transformations_retained": st["n_transformations_retained"],
                "n_pairs_retained": st["n_pairs_retained"],
                "pct_pairs_retained": round(st["pct_pairs_retained"], 1),
                "mean_contexts_per_transformation": round(
                    st["mean_contexts_per_transformation"], 2),
                "sd_overall": round(st["sd_overall"], 4),
                "sd_within_pooled": round(st["sd_within_pooled"], 4),
                "sd_between_means": round(st["sd_between_means"], 4),
                "sd_within_over_sd_overall": round(
                    st["variance_ratio_within_over_overall"], 4),
                "eta2": round(st["eta2"], 4),
                "icc1": round(st["icc1"], 4),
                "null_eta2_mean": round(st.get("null_eta2_mean", float("nan")), 4),
                "null_eta2_p95": round(st.get("null_eta2_p95", float("nan")), 4),
                "eta2_excess_over_null": round(
                    st.get("eta2_excess_over_null", float("nan")), 4),
                "p_value_permutation": st.get("p_value_permutation", float("nan")),
                "mmp_sha256": res["provenance"]["mmp_sha256"][:16],
            })

        results.append(res)
        print()

    # always write a CSV with a header, even with no rows, so downstream readers
    # never hit pandas EmptyDataError on a zero-byte file
    summary_columns = [
        "dataset", "policy", "min_group", "status", "reason",
        "n_unique_pairs_total", "n_transformations_total", "n_distinct_contexts_total",
        "n_transformations_retained", "n_pairs_retained", "pct_pairs_retained",
        "mean_contexts_per_transformation", "sd_overall", "sd_within_pooled",
        "sd_between_means", "sd_within_over_sd_overall", "eta2", "icc1",
        "null_eta2_mean", "null_eta2_p95", "eta2_excess_over_null",
        "p_value_permutation", "mmp_sha256",
    ]
    summary = pd.DataFrame(summary_rows, columns=summary_columns)
    summary_path = OUT_TABLES / "context_dependence_summary.csv"
    summary.to_csv(summary_path, index=False)

    report = {
        "script": "15_measure_context_dependence.py",
        "parameters": {
            "min_group": args.min_group,
            "sensitivity_groups": sorted(set(list(args.sensitivity_groups) + [args.min_group])),
            "n_permutations": args.n_permutations,
            "seed": args.seed,
            "interim_dir": str(interim),
            "duplicate_fragmentation_policies": {
                "one_frag": "one row per unordered pair; largest context wins, "
                            "ties broken on transform_id (PRIMARY)",
                "all_frag": "every fragmentation kept, as scripts 05 and 07 do",
            },
        },
        "interpretation": {
            "icc1": "share of dY variance explained by transformation identity",
            "one_minus_icc1": "share attributable to CONTEXT PLUS MEASUREMENT NOISE",
            "caveat": "This is an upper bound on context-dependence. dY is a "
                      "difference of two measurements, so its noise variance is at "
                      "least 2*sigma_Y^2 even for a perfectly constant transformation "
                      "effect. Run the duplicate-measurement analysis (P0.2) to "
                      "estimate sigma_Y before converting this bound into a claim.",
            "replication": "Each (transformation, context) cell holds at most one "
                           "pair, so context effect and noise cannot be separated "
                           "within this dataset by any amount of reanalysis.",
            "null": "eta2 is inflated when groups are small. Compare it to "
                    "null_eta2_mean; only the excess is evidence.",
        },
        "results": results,
    }
    report_path = OUT_REPORTS / "context_dependence.json"
    with open(report_path, "w") as fh:
        json.dump(report, fh, indent=2, default=str)

    print("=" * 72)
    print(f"Summary : {summary_path}")
    print(f"Report  : {report_path}")
    print(f"Classes : {OUT_TABLES}/context_dependence_classes_*.csv")
    print()
    print("READ THIS BEFORE INTERPRETING THE NUMBERS")
    print("  1 - ICC is context-dependence PLUS measurement noise, not context alone.")
    print("  dY = Y(B) - Y(A), so its noise variance is at least 2*sigma_Y^2 even when")
    print("  the transformation effect is perfectly constant. Estimate sigma_Y (P0.2)")
    print("  before treating any of this as support for the hypothesis.")

    n_err = sum(1 for r in results if r.get("status") == "ERROR")
    return 1 if n_err else 0


if __name__ == "__main__":
    sys.exit(main())
