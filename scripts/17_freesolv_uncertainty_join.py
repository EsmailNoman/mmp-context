#!/usr/bin/env python3
"""
Script 17 (P0.3): Join the original FreeSolv experimental uncertainties and
decompose the P0.1 within-transformation residual for FreeSolv.

WHY THIS ENDPOINT
-----------------
P0.1 gave FreeSolv the strongest signal of any endpoint: ICC 0.873, within-
transformation sd 0.949 kcal/mol. P0.2 found no repeated records in the FreeSolv
benchmark at all, so the measurement noise could not be estimated from it. The
original FreeSolv database carries a per-compound experimental uncertainty that
the benchmark CSV dropped, and this script joins it back.

READ THIS BEFORE TRUSTING THE OUTPUT
------------------------------------
In FreeSolv v0.52, 583 of 642 note fields say the experimental uncertainty was
"not presently available, so assigned a default value", and 459 of 642 compounds
carry exactly 0.60 kcal/mol. **About 91 percent of the uncertainties are an
editorial convention, not a measurement.**

That matters enormously here, because the sigma that would explain away the whole
FreeSolv residual is 0.671, and the default is 0.60. Decomposing the residual with
the default value would not be measuring noise -- it would be asserting it, with a
constant someone chose, and arriving at a conclusion that is almost entirely an
artefact of that choice.

So the primary output of this script is NOT a point estimate. It is a SENSITIVITY
CURVE: the context standard deviation implied by every assumed sigma from 0 to the
critical value. The FreeSolv default and the subset with sourced uncertainties are
marked on it. The reader decides which sigma is defensible; the script refuses to
decide for them.

WHAT IT DOES ESTABLISH ON ITS OWN
---------------------------------
The join is self-validating. If the benchmark's Y values match FreeSolv's
experimental values, then the benchmark IS FreeSolv v0.5x, the join is sound, and
both facts are worth having in the methods section regardless of the noise result.

IT MODIFIES NOTHING. Reads data/raw, data/external, data/interim and
outputs_v2/tables; writes only under outputs_v2/.

SETUP
-----
Download the database once (142 KB), into a directory of its own:

    mkdir -p data/external
    curl -L -o data/external/FreeSolv_database.txt \\
      https://raw.githubusercontent.com/MobleyLab/FreeSolv/master/database.txt

FreeSolv v0.52 data is CC-BY 4.0. Cite:
    Mobley & Guthrie, J. Comput. Aided Mol. Des. 28, 711-720 (2014).

USAGE
-----
    python scripts/17_freesolv_uncertainty_join.py
    python scripts/17_freesolv_uncertainty_join.py --min-group 5 --sigma-max 0.9

OUTPUT
------
    outputs_v2/tables/freesolv_uncertainty_join.csv     per-compound join + flags
    outputs_v2/tables/freesolv_noise_decomposition.csv  per-transformation classes
    outputs_v2/tables/freesolv_sigma_sensitivity.csv    the curve -- the main result
    outputs_v2/reports/freesolv_uncertainty.json        full record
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
RAW_DIR = REPO_ROOT / "data" / "raw"
EXTERNAL_DIR = REPO_ROOT / "data" / "external"
INTERIM_DIR = REPO_ROOT / "data" / "interim"
OUT_TABLES = REPO_ROOT / "outputs_v2" / "tables"
OUT_REPORTS = REPO_ROOT / "outputs_v2" / "reports"

FREESOLV_URL = (
    "https://raw.githubusercontent.com/MobleyLab/FreeSolv/master/database.txt"
)

# FreeSolv database.txt is semicolon-delimited; fields per its own header comment.
FS_FIELDS = [
    "compound_id", "smiles", "iupac_name", "expt", "expt_uncertainty",
    "calc_gaff", "calc_uncertainty", "expt_reference", "calc_reference", "notes",
]

# Y and expt are both kcal/mol and should agree to rounding if the benchmark is FreeSolv.
JOIN_TOLERANCE = 0.011


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical(smiles: str):
    """Plain canonical SMILES: no salt stripping and no size filter, so the 14
    molecules below min_heavy_atoms still join."""
    from rdkit import Chem
    mol = Chem.MolFromSmiles(str(smiles).strip())
    if mol is None:
        return None
    try:
        return Chem.MolToSmiles(mol, canonical=True)
    except Exception:
        return None


def parse_freesolv(path: Path) -> pd.DataFrame:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split(";")]
        if len(parts) < len(FS_FIELDS):
            parts += [""] * (len(FS_FIELDS) - len(parts))
        rows.append(dict(zip(FS_FIELDS, parts[:len(FS_FIELDS)])))
    df = pd.DataFrame(rows)
    for c in ("expt", "expt_uncertainty", "calc_gaff", "calc_uncertainty"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def flag_default_uncertainties(fs: pd.DataFrame) -> pd.DataFrame:
    """
    An uncertainty counts as SOURCED only if its note does not say it was assigned
    a default AND its value is not the modal (default) value. Both tests are needed:
    a note may be silent while the value is plainly the default.
    """
    fs = fs.copy()
    notes = fs["notes"].fillna("").str.lower()
    fs["note_says_default"] = notes.str.contains("default")
    modal = fs["expt_uncertainty"].mode()
    modal_val = float(modal.iloc[0]) if len(modal) else np.nan
    fs["is_modal_value"] = np.isclose(fs["expt_uncertainty"], modal_val)
    fs["uncertainty_provenance"] = np.where(
        fs["note_says_default"] | fs["is_modal_value"],
        "default_assigned", "sourced",
    )
    fs.attrs["modal_uncertainty"] = modal_val
    return fs


def decompose(
    mmp: pd.DataFrame, sigma_map: dict, min_group: int, label: str
) -> tuple[pd.DataFrame, dict]:
    """
    Per transformation class: observed within-class variance of delta, minus the
    mean per-pair noise variance sigma_A^2 + sigma_B^2.

    A negative result means the observed spread is smaller than the assumed noise,
    i.e. the assumed sigma is too large for this class. Negatives are reported, not
    clipped, because clipping them to zero hides the contradiction.
    """
    fwd = mmp[mmp["direction"] == "forward"].copy()
    fwd = fwd.sort_values(["pair_id", "n_context", "transform_id"],
                          ascending=[True, False, True], kind="mergesort")
    fwd = fwd.drop_duplicates("pair_id", keep="first")

    fwd["sigma_a"] = fwd["smiles_a"].map(sigma_map)
    fwd["sigma_b"] = fwd["smiles_b"].map(sigma_map)
    usable = fwd.dropna(subset=["sigma_a", "sigma_b"]).copy()
    usable["noise_var"] = usable["sigma_a"] ** 2 + usable["sigma_b"] ** 2

    counts = usable["transform_id"].value_counts()
    keep = counts[counts >= min_group].index
    kept = usable[usable["transform_id"].isin(keep)]

    rows = []
    for tid, g in kept.groupby("transform_id"):
        d = g["delta"].to_numpy(dtype=float)
        obs_var = float(d.var(ddof=1))
        noise_var = float(g["noise_var"].mean())
        rows.append({
            "basis": label,
            "transform_id": tid,
            "transformation": g["transformation"].iloc[0],
            "n_pairs": int(len(g)),
            "observed_sd": math.sqrt(obs_var),
            "assumed_noise_sd": math.sqrt(noise_var),
            "context_var": obs_var - noise_var,
            "context_sd_if_positive": (
                math.sqrt(obs_var - noise_var) if obs_var > noise_var else np.nan
            ),
            "noise_exceeds_observed": bool(noise_var > obs_var),
        })
    classes = pd.DataFrame(rows)

    if len(classes) == 0:
        return classes, {"basis": label, "status": "SKIP",
                         "reason": f"no transformation class with >= {min_group} "
                                   "pairs had uncertainties for both molecules"}

    # pooled, weighted by within-class degrees of freedom
    w = classes["n_pairs"] - 1
    pooled_obs = float((w * classes["observed_sd"] ** 2).sum() / w.sum())
    pooled_noise = float((w * classes["assumed_noise_sd"] ** 2).sum() / w.sum())
    pooled_ctx = pooled_obs - pooled_noise

    summary = {
        "basis": label,
        "status": "OK",
        "n_pairs_used": int(kept.shape[0]),
        "n_classes": int(len(classes)),
        "pooled_observed_sd": math.sqrt(pooled_obs),
        "pooled_assumed_noise_sd": math.sqrt(pooled_noise),
        "pooled_context_var": pooled_ctx,
        "pooled_context_sd": math.sqrt(pooled_ctx) if pooled_ctx > 0 else None,
        "noise_share_of_observed_variance": min(1.0, pooled_noise / pooled_obs)
        if pooled_obs > 0 else None,
        "n_classes_where_noise_exceeds_observed":
            int(classes["noise_exceeds_observed"].sum()),
    }
    return classes, summary


def main() -> int:
    ap = argparse.ArgumentParser(description="P0.3 FreeSolv uncertainty join")
    ap.add_argument("--freesolv-db", default=None,
                    help="path to FreeSolv database.txt "
                         "(default data/external/FreeSolv_database.txt)")
    ap.add_argument("--min-group", type=int, default=5)
    ap.add_argument("--sigma-max", type=float, default=0.9,
                    help="upper end of the sensitivity sweep (kcal/mol)")
    ap.add_argument("--sigma-step", type=float, default=0.025)
    args = ap.parse_args()

    fs_path = Path(args.freesolv_db) if args.freesolv_db else (
        EXTERNAL_DIR / "FreeSolv_database.txt")
    bench_path = RAW_DIR / "FreeSolv.csv"
    mmp_path = INTERIM_DIR / "FreeSolv_mmps.csv"

    missing = [str(p) for p in (fs_path, bench_path, mmp_path) if not p.exists()]
    if missing:
        print("FATAL: required files not found:", file=sys.stderr)
        for m in missing:
            print(f"  {m}", file=sys.stderr)
        if not fs_path.exists():
            print("\nDownload the FreeSolv database once:", file=sys.stderr)
            print("  mkdir -p data/external", file=sys.stderr)
            print(f"  curl -L -o {fs_path} {FREESOLV_URL}", file=sys.stderr)
        return 2

    OUT_TABLES.mkdir(parents=True, exist_ok=True)
    OUT_REPORTS.mkdir(parents=True, exist_ok=True)

    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")

    fs = flag_default_uncertainties(parse_freesolv(fs_path))
    bench = pd.read_csv(bench_path)
    mmp = pd.read_csv(mmp_path)

    print(f"FreeSolv database : {fs_path}  ({len(fs)} compounds)")
    print(f"Benchmark CSV     : {bench_path}  ({len(bench)} rows)")
    print(f"MMP file          : {mmp_path}  ({len(mmp)} rows)")
    print()

    # ---- provenance of the uncertainties, before anything is computed --------
    prov_counts = fs["uncertainty_provenance"].value_counts().to_dict()
    modal_val = fs.attrs.get("modal_uncertainty")
    n_sourced = int((fs["uncertainty_provenance"] == "sourced").sum())
    print("UNCERTAINTY PROVENANCE")
    print(f"   modal (default) value : {modal_val} kcal/mol, "
          f"{int(np.isclose(fs['expt_uncertainty'], modal_val).sum())} compounds")
    print(f"   {prov_counts}")
    print(f"   sourced uncertainties : {n_sourced} / {len(fs)} "
          f"({100 * n_sourced / len(fs):.1f}%)")
    print()

    # ---- join ---------------------------------------------------------------
    fs["canon"] = fs["smiles"].map(canonical)
    bench["canon"] = bench["SMILES"].map(canonical)
    fs_map = fs.dropna(subset=["canon"]).drop_duplicates("canon").set_index("canon")

    joined = bench.merge(
        fs_map[["compound_id", "expt", "expt_uncertainty",
                "uncertainty_provenance", "notes"]],
        left_on="canon", right_index=True, how="left",
    )
    n_matched = int(joined["expt_uncertainty"].notna().sum())
    print("JOIN")
    print(f"   matched {n_matched} / {len(bench)} benchmark rows "
          f"({100 * n_matched / len(bench):.1f}%)")

    # ---- the join validates itself ------------------------------------------
    m = joined.dropna(subset=["expt"])
    validation = {"n_compared": int(len(m))}
    if len(m):
        diff = (m["Y"].astype(float) - m["expt"].astype(float)).abs()
        validation.update({
            "max_abs_difference": float(diff.max()),
            "median_abs_difference": float(diff.median()),
            "n_within_tolerance": int((diff <= JOIN_TOLERANCE).sum()),
            "pct_within_tolerance": float(100 * (diff <= JOIN_TOLERANCE).mean()),
            "correlation": float(np.corrcoef(m["Y"].astype(float),
                                             m["expt"].astype(float))[0, 1]),
        })
        agree = validation["pct_within_tolerance"] > 95
        validation["benchmark_is_freesolv"] = bool(agree)
        print(f"   Y vs FreeSolv expt: max |diff| {diff.max():.4f}, "
              f"{validation['pct_within_tolerance']:.1f}% within {JOIN_TOLERANCE}, "
              f"r = {validation['correlation']:.6f}")
        print(f"   -> benchmark {'IS' if agree else 'IS NOT'} FreeSolv v0.5x")
    else:
        validation["benchmark_is_freesolv"] = False
        print("   no compound matched; the benchmark file is not FreeSolv")
    print()

    joined.drop(columns=["canon"]).to_csv(
        OUT_TABLES / "freesolv_uncertainty_join.csv", index=False)

    if n_matched == 0:
        print("STOPPING: nothing joined, so no decomposition is possible.")
        with open(OUT_REPORTS / "freesolv_uncertainty.json", "w") as fh:
            json.dump({"status": "NO_MATCH", "join_validation": validation,
                       "uncertainty_provenance": prov_counts}, fh, indent=2,
                      default=str)
        return 1

    # ---- decomposition, on two bases ----------------------------------------
    # The MMP file stores standardized SMILES, so map through the canonical form.
    def sigma_map_for(sub: pd.DataFrame) -> dict:
        out = {}
        for _, r in sub.iterrows():
            c = canonical(r["SMILES"])
            if c is not None and pd.notna(r["expt_uncertainty"]):
                out[c] = float(r["expt_uncertainty"])
        # MMP smiles columns are canonical already, but re-canonicalize to be safe
        return out

    all_sigma = sigma_map_for(joined.dropna(subset=["expt_uncertainty"]))
    sourced_sigma = sigma_map_for(
        joined[joined["uncertainty_provenance"] == "sourced"]
        .dropna(subset=["expt_uncertainty"]))

    mmp_canon = mmp.copy()
    for col in ("smiles_a", "smiles_b"):
        mmp_canon[col] = mmp_canon[col].map(canonical)

    classes_all, sum_all = decompose(
        mmp_canon, all_sigma, args.min_group, "all_uncertainties_incl_default")
    classes_src, sum_src = decompose(
        mmp_canon, sourced_sigma, args.min_group, "sourced_uncertainties_only")

    parts = [c for c in (classes_all, classes_src) if len(c)]
    if parts:
        pd.concat(parts).to_csv(
            OUT_TABLES / "freesolv_noise_decomposition.csv", index=False)

    print("DECOMPOSITION")
    for s in (sum_all, sum_src):
        if s.get("status") != "OK":
            print(f"   {s['basis']:36s} {s['status']}: {s.get('reason')}")
            continue
        ctx = s["pooled_context_sd"]
        print(f"   {s['basis']:36s} classes {s['n_classes']:>3}  "
              f"observed sd {s['pooled_observed_sd']:.4f}  "
              f"assumed noise sd {s['pooled_assumed_noise_sd']:.4f}  "
              f"context sd {('%.4f' % ctx) if ctx else 'none left'}")
        if s["n_classes_where_noise_exceeds_observed"]:
            print(f"      ({s['n_classes_where_noise_exceeds_observed']} classes where "
                  "the assumed noise exceeds the observed spread)")
    print()

    # ---- the main result: sensitivity, not a point estimate ------------------
    p01 = OUT_TABLES / "context_dependence_summary.csv"
    sd_within = None
    if p01.exists():
        try:
            t = pd.read_csv(p01)
            t = t[(t["dataset"] == "FreeSolv") & (t["policy"] == "one_frag")
                  & (t["status"] == "OK")]
            if len(t):
                sd_within = float(t["sd_within_pooled"].iloc[0])
        except Exception:
            pass
    if sd_within is None:
        sd_within = (sum_all.get("pooled_observed_sd")
                     if sum_all.get("status") == "OK" else None)

    sweep_rows = []
    if sd_within:
        sigma_critical = sd_within / math.sqrt(2)
        sourced_vals = [v for v in sourced_sigma.values()]
        markers = {
            "freesolv_default": modal_val,
            "sourced_median": float(np.median(sourced_vals)) if sourced_vals else None,
            "critical": sigma_critical,
        }
        s = 0.0
        while s <= args.sigma_max + 1e-9:
            noise_var = 2.0 * s * s
            ctx_var = sd_within ** 2 - noise_var
            sweep_rows.append({
                "assumed_sigma_Y": round(s, 4),
                "delta_noise_floor": round(math.sqrt(noise_var), 4),
                "context_sd": round(math.sqrt(ctx_var), 4) if ctx_var > 0 else 0.0,
                "noise_share_of_within_variance":
                    round(min(1.0, noise_var / sd_within ** 2), 4),
                "note": next((k for k, v in markers.items()
                              if v is not None and abs(v - s) < args.sigma_step / 2),
                             ""),
            })
            s += args.sigma_step
        pd.DataFrame(sweep_rows).to_csv(
            OUT_TABLES / "freesolv_sigma_sensitivity.csv", index=False)

        print("SENSITIVITY  (within-transformation sd = %.4f kcal/mol)" % sd_within)
        print(f"   {'assumed sigma_Y':>16}  {'noise share':>12}  {'context sd':>11}")
        for name, val in markers.items():
            if val is None:
                continue
            nv = 2.0 * val * val
            cv = sd_within ** 2 - nv
            print(f"   {val:>16.3f}  {min(1.0, nv / sd_within**2):>11.1%}  "
                  f"{(math.sqrt(cv) if cv > 0 else 0.0):>11.4f}   <- {name}")
        print()

    report = {
        "script": "17_freesolv_uncertainty_join.py",
        "sources": {
            "freesolv_database": str(fs_path),
            "freesolv_sha256": sha256_of(fs_path),
            "freesolv_url": FREESOLV_URL,
            "freesolv_licence": "CC-BY 4.0 (data); cite Mobley & Guthrie, "
                                "J. Comput. Aided Mol. Des. 28, 711-720 (2014)",
            "benchmark_sha256": sha256_of(bench_path),
            "mmp_sha256": sha256_of(mmp_path),
        },
        "uncertainty_provenance": {
            "counts": prov_counts,
            "modal_default_value": modal_val,
            "n_sourced": n_sourced,
            "n_total": int(len(fs)),
            "WARNING": "The great majority of FreeSolv uncertainties are an "
                       "assigned default, not a measurement. Any decomposition "
                       "using them asserts the noise rather than measuring it.",
        },
        "join_validation": validation,
        "decomposition": {"all": sum_all, "sourced_only": sum_src},
        "sensitivity_curve_rows": len(sweep_rows),
        "interpretation": {
            "OBSERVED": "the join rate, the agreement between Y and FreeSolv expt, "
                        "the within-transformation spread, and which uncertainties "
                        "carry a literature source.",
            "ASSUMED": "that a compound's quoted uncertainty is the standard "
                       "deviation of its measurement, and that the two measurements "
                       "in a pair are independent.",
            "INFERRED": "the context standard deviation at each assumed sigma. This "
                        "is a curve, not a number. The default-assigned uncertainties "
                        "cannot settle where on the curve the truth lies.",
        },
        "limitations": [
            "About 91 percent of FreeSolv uncertainties are default-assigned, so the "
            "'all' basis is close to assuming a constant sigma of 0.60 kcal/mol.",
            "The sourced subset is small and not a random sample of the endpoint: "
            "compounds whose uncertainty was reported may be better characterised "
            "than those whose was not.",
            "sigma_A^2 + sigma_B^2 assumes the two measurements are independent. "
            "Values from the same laboratory or the same compilation are not.",
            "A negative context variance means the assumed sigma exceeds the "
            "observed spread, which is evidence the assumption is too large, not "
            "evidence of negative variance.",
            "This covers FreeSolv only. Nothing here transfers to another endpoint.",
        ],
    }
    with open(OUT_REPORTS / "freesolv_uncertainty.json", "w") as fh:
        json.dump(report, fh, indent=2, default=str)

    print("=" * 72)
    print(f"Join          : {OUT_TABLES / 'freesolv_uncertainty_join.csv'}")
    print(f"Decomposition : {OUT_TABLES / 'freesolv_noise_decomposition.csv'}")
    print(f"Sensitivity   : {OUT_TABLES / 'freesolv_sigma_sensitivity.csv'}")
    print(f"Report        : {OUT_REPORTS / 'freesolv_uncertainty.json'}")
    print()
    print("THE SENSITIVITY TABLE IS THE RESULT, NOT THE DECOMPOSITION.")
    print("  91% of FreeSolv's uncertainties are an assigned default of 0.60, and the")
    print("  sigma that erases the entire residual is near 0.67. Quoting a single")
    print("  context sd from the default would report an editorial convention as a")
    print("  measurement. Report the curve and say which sigma you are assuming.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
