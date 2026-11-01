#!/usr/bin/env python3
"""
Smoke test: verifies that the repository infrastructure is correctly installed
and importable. Does NOT run full experiments.

Runtime target: < 60 seconds on CPU.

Usage:
    python run_smoke_test.py

Exit code 0 = all checks passed.
Exit code 1 = one or more checks failed.
"""

from __future__ import annotations

import sys
import time
import traceback
from pathlib import Path
from typing import Callable, List, Tuple

# ── Make src importable ───────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))


# ── Test registry ─────────────────────────────────────────────────────────────
TESTS: List[Tuple[str, Callable]] = []


def test(name: str):
    """Decorator to register a smoke test."""
    def decorator(fn: Callable):
        TESTS.append((name, fn))
        return fn
    return decorator


# ─────────────────────────────────────────────────────────────────────────────
# Individual smoke tests
# ─────────────────────────────────────────────────────────────────────────────

@test("Python version >= 3.9")
def check_python_version():
    assert sys.version_info >= (3, 9), f"Python {sys.version_info} < 3.9"


@test("NumPy import")
def check_numpy():
    import numpy as np
    assert np.__version__


@test("Pandas import")
def check_pandas():
    import pandas as pd
    assert pd.__version__


@test("SciPy import")
def check_scipy():
    import scipy
    assert scipy.__version__


@test("Scikit-learn import")
def check_sklearn():
    import sklearn
    assert sklearn.__version__


@test("Matplotlib import")
def check_matplotlib():
    import matplotlib
    matplotlib.use("Agg")  # non-interactive backend
    assert matplotlib.__version__


@test("RDKit import")
def check_rdkit():
    from rdkit import Chem
    mol = Chem.MolFromSmiles("CCO")
    assert mol is not None, "RDKit cannot parse ethanol SMILES"


@test("RDKit fingerprints")
def check_rdkit_fp():
    from rdkit import Chem
    from rdkit.Chem import AllChem
    mol = Chem.MolFromSmiles("CCO")
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)
    assert fp.GetNumBits() == 2048


@test("RDKit MMP fragmentation available")
def check_rdkit_mmp():
    # Check that the MMPA module is accessible
    from rdkit.Chem import rdMMPA
    assert hasattr(rdMMPA, "FragmentMol"), "rdMMPA.FragmentMol not found"


@test("RDKit scaffold")
def check_rdkit_scaffold():
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold
    mol = Chem.MolFromSmiles("c1ccc(CC2CCCCC2)cc1")
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    assert scaffold is not None


@test("paper1 package imports")
def check_paper1_import():
    import paper1
    assert paper1.__version__ == "0.1.0"


@test("paper1.evaluation.calibration")
def check_calibration():
    from paper1.evaluation.calibration import compute_calibration_metrics
    import numpy as np
    rng   = np.random.default_rng(0)
    y_t   = rng.normal(0, 1, 50)
    y_p   = y_t + rng.normal(0, 0.3, 50)
    y_s   = np.abs(rng.normal(0.5, 0.1, 50))
    m     = compute_calibration_metrics(y_t, y_p, y_s)
    assert "ece" in m
    assert m["n_valid"] == 50


@test("paper1.evaluation.statistical_tests")
def check_statistical_tests():
    from paper1.evaluation.statistical_tests import paired_wilcoxon
    import numpy as np
    rng = np.random.default_rng(0)
    a = rng.normal(0.5, 0.1, 5).tolist()
    b = rng.normal(0.5, 0.1, 5).tolist()
    r = paired_wilcoxon(a, b)
    assert "p_value" in r


@test("paper1.analysis.error_analysis")
def check_error_analysis():
    from paper1.analysis.error_analysis import build_error_df
    import numpy as np, pandas as pd
    from paper1.data.mmp import COL_DELTA, COL_DIRECTION, COL_TRANSFORM_ID, COL_PAIR_ID, COL_MOL_ID_A, COL_MOL_ID_B
    df = pd.DataFrame({
        COL_MOL_ID_A: [0,1], COL_MOL_ID_B: [1,2],
        COL_PAIR_ID: ["p0","p1"], COL_TRANSFORM_ID: ["t0","t1"],
        COL_DIRECTION: ["forward","forward"], COL_DELTA: [0.5, -0.3],
    })
    err = build_error_df(df, np.array([0.4, -0.2]), "Test")
    assert "abs_error" in err.columns


@test("paper1.utils.paths")
def check_utils_paths():
    from paper1.utils.paths import REPO_ROOT, DATA_DIR, ensure_dirs
    assert REPO_ROOT.exists(), f"REPO_ROOT does not exist: {REPO_ROOT}"
    ensure_dirs()
    assert DATA_DIR.exists()


@test("paper1.utils.config")
def check_utils_config():
    from paper1.utils.config import load_yaml
    from paper1.utils.paths import CONFIGS_DIR
    cfg = load_yaml(CONFIGS_DIR / "base.yaml")
    assert "experiment" in cfg
    assert cfg["experiment"]["seed"] == 42


@test("paper1.utils.hardware")
def check_utils_hardware():
    from paper1.utils.hardware import get_device, set_seed, get_hardware_info
    device = get_device("cpu")
    assert device == "cpu"
    set_seed(42)
    info = get_hardware_info()
    assert "python_version" in info


@test("YAML configs are loadable")
def check_configs():
    from paper1.utils.config import load_yaml
    from paper1.utils.paths import CONFIGS_DIR
    for cfg_file in ["base.yaml", "data.yaml", "splits.yaml",
                     "baseline.yaml", "ddl.yaml", "proposed.yaml"]:
        cfg = load_yaml(CONFIGS_DIR / cfg_file)
        assert cfg is not None, f"Empty config: {cfg_file}"


@test("Output directories exist after ensure_dirs()")
def check_output_dirs():
    from paper1.utils.paths import (
        ensure_dirs, OUTPUTS_DIR, CHECKPOINTS_DIR,
        TABLES_DIR, FIGURES_DIR, REPORTS_DIR,
    )
    ensure_dirs()
    for d in [OUTPUTS_DIR, CHECKPOINTS_DIR, TABLES_DIR, FIGURES_DIR, REPORTS_DIR]:
        assert d.exists(), f"Directory not created: {d}"


@test("LightGBM import")
def check_lgbm():
    import lightgbm
    assert lightgbm.__version__


# ── Optional tests (warn but don't fail) ──────────────────────────────────────
OPTIONAL_TESTS: List[Tuple[str, Callable]] = []


def optional_test(name: str):
    def decorator(fn: Callable):
        OPTIONAL_TESTS.append((name, fn))
        return fn
    return decorator


@optional_test("PyTorch import")
def check_torch():
    import torch
    assert torch.__version__


@optional_test("Transformers (HuggingFace) import")
def check_transformers():
    import transformers
    assert transformers.__version__


# ─────────────────────────────────────────────────────────────────────────────
# Runner
# ─────────────────────────────────────────────────────────────────────────────

def run_tests(
    tests: List[Tuple[str, Callable]],
    required: bool = True,
) -> Tuple[int, int]:
    """Run a list of tests. Returns (n_passed, n_failed)."""
    n_passed = n_failed = 0
    label = "REQUIRED" if required else "OPTIONAL"

    for name, fn in tests:
        try:
            fn()
            print(f"  [PASS] {name}")
            n_passed += 1
        except Exception as e:
            if required:
                print(f"  [FAIL] {name}")
                print(f"         {e}")
            else:
                print(f"  [WARN] {name} — {e}")
            n_failed += 1

    return n_passed, n_failed


def main() -> None:
    print("=" * 60)
    print("paper1 — Smoke Test")
    print("=" * 60)
    t0 = time.time()

    print("\nRequired checks:")
    n_pass, n_fail = run_tests(TESTS, required=True)

    print("\nOptional checks (failures are warnings only):")
    n_opt_pass, n_opt_fail = run_tests(OPTIONAL_TESTS, required=False)

    elapsed = time.time() - t0
    print(f"\n{'=' * 60}")
    print(f"Required:  {n_pass} passed, {n_fail} failed")
    print(f"Optional:  {n_opt_pass} passed, {n_opt_fail} failed (warnings)")
    print(f"Elapsed:   {elapsed:.1f}s")
    print("=" * 60)

    if n_fail > 0:
        print(
            "\nSome required checks FAILED.\n"
            "Fix the errors above, then re-run: python run_smoke_test.py\n"
        )
        sys.exit(1)
    else:
        print("\nAll required checks PASSED.")
        print("Next step: download data (see data/README.md) then run:")
        print("  python scripts/01_validate_data.py")
        sys.exit(0)


if __name__ == "__main__":
    main()
