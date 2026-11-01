#!/usr/bin/env python3
"""
run_all.py — Master pipeline for the paper1 MMP context experiment.

Runs the complete pipeline end-to-end:
    1.  Validate data
    2.  Prepare datasets
    3.  Extract MMPs
    4.  Build splits (with leakage audit)
    5.  Train baseline models
    6.  Train proposed CDTEP model
    7.  Evaluate all models
    8.  Generate tables
    9.  Generate figures
   10.  Generate final report

Usage:
    python run_all.py                   # full pipeline
    python run_all.py --smoke-test      # tiny subset, ~5 minutes on CPU
    python run_all.py --quick           # single dataset, 1 seed
    python run_all.py --resume          # skip completed steps/checkpoints
    python run_all.py --from-step 5     # start from a specific step
    python run_all.py --datasets FreeSolv Sol --splits random

Requirements before running:
    1. Download DeepDelta datasets to data/raw/
       (see data/README.md for instructions)
    2. Install dependencies: pip install -r requirements.txt

Expected runtimes (all datasets, GPU):
    Smoke test:     ~5  minutes (CPU)
    Quick run:      ~1  hour    (GPU)
    Full pipeline:  ~12 hours   (GPU)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import List, Optional

# ── Make src importable ───────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from paper1.utils import (
    ensure_dirs, get_logger, get_hardware_info,
    REPORTS_DIR, TABLES_DIR, FIGURES_DIR,
)

logger = get_logger(__name__, log_file=None)

SCRIPTS_DIR = Path(__file__).resolve().parent / "scripts"


# ── Step definitions ──────────────────────────────────────────────────────────

def make_steps(args) -> List[dict]:
    """Build the ordered list of pipeline steps based on CLI flags."""

    base_flags  = []
    if args.smoke_test:
        base_flags += ["--smoke-test"]
    if getattr(args, "datasets", None):
        base_flags += ["--datasets"] + args.datasets
    if getattr(args, "splits", None):
        base_flags += ["--splits"] + args.splits

    # Extra flags for specific scripts
    no_preds = ["--no-save-preds"] if args.smoke_test else []

    return [
        {
            "step": 1,
            "name": "Validate data",
            "script": "01_validate_data.py",
            "args": base_flags,
            "required": True,
        },
        {
            "step": 2,
            "name": "Prepare datasets",
            "script": "02_prepare_dataset.py",
            "args": base_flags,
            "required": True,
        },
        {
            "step": 3,
            "name": "Extract MMPs",
            "script": "03_extract_mmps.py",
            "args": base_flags,
            "required": True,
        },
        {
            "step": 4,
            "name": "Build splits",
            "script": "04_build_splits.py",
            "args": base_flags,
            "required": True,
        },
        {
            "step": 5,
            "name": "Train baselines",
            "script": "05_train_baselines.py",
            "args": base_flags + no_preds,
            "required": True,
        },
        {
            "step": 6,
            "name": "Train DDL",
            "script": "06_train_ddl.py",
            "args": base_flags + no_preds,
            "required": False,   # DDL needs chemprop==1.5.2 — optional
            "allow_failure": True,
        },
        {
            "step": 7,
            "name": "Train proposed CDTEP",
            "script": "07_train_proposed.py",
            "args": base_flags + no_preds + (["--resume"] if args.resume else []),
            "required": True,
        },
        {
            "step": 9,
            "name": "Evaluate all models",
            "script": "09_evaluate.py",
            "args": base_flags,
            "required": True,
        },
        {
            "step": 10,
            "name": "Run ablations + invariants",
            "script": "10_run_ablations.py",
            "args": base_flags + (["--epochs", "5", "--patience", "2"] if args.smoke_test else []),
            "required": False,
            "allow_failure": True,
        },
        {
            "step": 11,
            "name": "OOD evaluation",
            "script": "11_run_ood.py",
            "args": base_flags,
            "required": False,
            "allow_failure": True,
        },
        {
            "step": 12,
            "name": "Statistical analysis",
            "script": "12_statistical_analysis.py",
            "args": base_flags,
            "required": False,
            "allow_failure": True,
        },
        {
            "step": 13,
            "name": "Generate tables",
            "script": "13_generate_tables.py",
            "args": base_flags,
            "required": True,
        },
        {
            "step": 14,
            "name": "Generate figures",
            "script": "14_generate_figures.py",
            "args": base_flags,
            "required": True,
        },
        {
            "step": 15,
            "name": "Generate final report",
            "script": "generate_final_report.py",
            "args": [],
            "required": False,
            "allow_failure": True,
        },
    ]


# ── Runner ────────────────────────────────────────────────────────────────────

def run_step(step: dict, dry_run: bool = False) -> dict:
    """Execute a single pipeline step. Returns result dict."""
    script = SCRIPTS_DIR / step["script"]
    cmd    = [sys.executable, str(script)] + step["args"]

    logger.info(f"\n{'='*65}")
    logger.info(f"  Step {step['step']:2d}: {step['name']}")
    logger.info(f"  Command: {' '.join(cmd)}")
    logger.info(f"{'='*65}")

    if dry_run:
        return {"step": step["step"], "status": "DRY_RUN"}

    if not script.exists():
        msg = f"Script not found: {script}"
        if step.get("allow_failure"):
            logger.warning(f"  SKIP (script not found): {msg}")
            return {"step": step["step"], "status": "SKIP", "reason": msg}
        logger.error(f"  FAIL: {msg}")
        return {"step": step["step"], "status": "FAIL", "error": msg}

    t0 = time.time()
    try:
        result = subprocess.run(
            cmd, check=False,
            capture_output=False,   # let stdout/stderr pass through
        )
        elapsed = time.time() - t0
        if result.returncode == 0:
            logger.info(f"\n  ✓ Step {step['step']} completed in {elapsed:.0f}s")
            return {
                "step": step["step"], "name": step["name"],
                "status": "OK", "elapsed_s": round(elapsed, 1),
            }
        else:
            msg = f"Exit code {result.returncode}"
            if step.get("allow_failure"):
                logger.warning(f"  WARN: Step {step['step']} failed (allowed): {msg}")
                return {
                    "step": step["step"], "name": step["name"],
                    "status": "WARN", "error": msg, "elapsed_s": round(elapsed, 1),
                }
            logger.error(f"\n  ✗ Step {step['step']} FAILED: {msg}")
            return {
                "step": step["step"], "name": step["name"],
                "status": "FAIL", "error": msg, "elapsed_s": round(elapsed, 1),
            }
    except KeyboardInterrupt:
        logger.warning(f"\n  Step {step['step']} interrupted by user")
        return {"step": step["step"], "status": "INTERRUPTED"}
    except Exception as e:
        logger.error(f"\n  Step {step['step']} exception: {e}")
        return {"step": step["step"], "status": "FAIL", "error": str(e)}


def write_final_report(results: List[dict], start_time: float) -> None:
    """Write a final pipeline report."""
    total_time = time.time() - start_time
    n_ok   = sum(1 for r in results if r["status"] == "OK")
    n_fail = sum(1 for r in results if r["status"] == "FAIL")
    n_warn = sum(1 for r in results if r["status"] in ("WARN", "SKIP"))

    report = {
        "timestamp":     datetime.now().isoformat(),
        "total_time_s":  round(total_time, 1),
        "n_steps_ok":    n_ok,
        "n_steps_fail":  n_fail,
        "n_steps_warn":  n_warn,
        "hardware":      get_hardware_info(),
        "step_results":  results,
    }

    report_path = REPORTS_DIR / "pipeline_run.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, default=str)

    logger.info(f"\n{'='*65}")
    logger.info(f"  Pipeline complete in {total_time/60:.1f} minutes")
    logger.info(f"  {n_ok} OK  |  {n_warn} warnings  |  {n_fail} failed")
    logger.info(f"  Report: {report_path}")
    logger.info(f"{'='*65}")

    if n_fail > 0:
        logger.error("\nSome steps FAILED. Check logs above.")
        logger.info("To resume from a failed step: python run_all.py --from-step N")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the complete paper1 MMP context pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--smoke-test", action="store_true",
        help="Run tiny subset (~5 min on CPU)",
    )
    parser.add_argument(
        "--quick", action="store_true",
        help="Single dataset (FreeSolv), 1 seed — ~1 hour on GPU",
    )
    parser.add_argument(
        "--datasets", nargs="+", default=None,
        help="Datasets to process (default: all 10)",
    )
    parser.add_argument(
        "--splits", nargs="+", default=None,
        choices=["random", "scaffold", "transformation"],
    )
    parser.add_argument(
        "--from-step", type=int, default=1, metavar="N",
        help="Start from step N (skip earlier steps)",
    )
    parser.add_argument(
        "--only-step", type=int, default=None, metavar="N",
        help="Run only step N",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Skip completed model checkpoints (step 7 only)",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print commands without executing",
    )
    args = parser.parse_args()

    # Apply --quick shorthand
    if args.quick and not args.smoke_test:
        if not args.datasets:
            args.datasets = ["FreeSolv"]

    ensure_dirs()
    start_time = time.time()

    logger.info("=" * 65)
    logger.info("  paper1 — MMP Context Pipeline")
    logger.info(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("=" * 65)

    # Hardware info
    hw = get_hardware_info()
    logger.info(f"  Python:  {hw['python_version'].split()[0]}")
    logger.info(f"  Device:  {hw.get('gpu_name', 'CPU only')}")

    steps = make_steps(args)

    # Filter by --from-step or --only-step
    if args.only_step is not None:
        steps = [s for s in steps if s["step"] == args.only_step]
    else:
        steps = [s for s in steps if s["step"] >= args.from_step]

    if not steps:
        logger.error("No steps to run — check --from-step / --only-step")
        sys.exit(1)

    logger.info(f"\n  Steps to run: {[s['step'] for s in steps]}")

    results = []
    for step in steps:
        result = run_step(step, dry_run=args.dry_run)
        results.append(result)

        if result["status"] == "FAIL" and step.get("required", True):
            logger.error(
                f"\nRequired step {step['step']} failed — aborting pipeline.\n"
                f"Fix the error above and resume with:\n"
                f"  python run_all.py --from-step {step['step']}"
            )
            write_final_report(results, start_time)
            sys.exit(1)

        if result["status"] == "INTERRUPTED":
            logger.warning("\nPipeline interrupted by user.")
            write_final_report(results, start_time)
            sys.exit(130)

    write_final_report(results, start_time)

    n_fail = sum(1 for r in results if r["status"] == "FAIL")
    sys.exit(1 if n_fail > 0 else 0)


if __name__ == "__main__":
    main()
