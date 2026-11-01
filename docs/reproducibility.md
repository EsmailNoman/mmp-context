# Reproducibility Guide

This document describes everything needed to exactly reproduce the paper results.

---

## Environment

### Software versions (used in this project)

| Package | Version |
|---------|---------|
| Python | 3.10.x |
| PyTorch | 2.x (CPU or CUDA) |
| RDKit | ≥ 2023.9.1 |
| NumPy | ≥ 1.24 |
| pandas | ≥ 2.0 |
| scikit-learn | ≥ 1.3 |
| SciPy | ≥ 1.11 |
| LightGBM | ≥ 4.0 |
| matplotlib | ≥ 3.8 |

For DDL Chemprop only (separate environment):
| Package | Version |
|---------|---------|
| Python | 3.9.x |
| PyTorch | 1.13.1 |
| chemprop | 1.5.2 |

### Installation

```bash
# Recommended: conda
conda env create -f environment.yml
conda activate paper1-mmp

# Alternative: pip
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
```

---

## Random seeds

All experiments use the same 5 seeds: **42, 43, 44, 45, 46**.

Seeds are applied to:
- Dataset shuffling in splits
- Model weight initialisation (PyTorch: `torch.manual_seed`)
- NumPy random state (`np.random.default_rng`)
- Python random module
- Scikit-learn models (`random_state` parameter)

The function `paper1.utils.hardware.set_seed(seed)` applies all of the above.

---

## Split reproducibility

Splits are saved as JSON files in `data/splits/`.
Every model uses the same split files — no model generates its own split.

```bash
# Re-generate splits (deterministic given same data)
python scripts/04_build_splits.py

# Verify splits are unchanged
python -c "
import json
from pathlib import Path
s = json.loads((Path('data/splits/random/FreeSolv/seed_42.json')).read_text())
print('n_train:', len(s['mol_ids']['train']))
print('n_test:', len(s['mol_ids']['test']))
"
```

---

## Leakage audit

Before any model training, run:
```bash
python scripts/04_build_splits.py
```

This runs the leakage audit automatically and saves results to:
```
outputs/reports/leakage_random_FreeSolv_seed42.json
```

The audit checks:
1. No molecule appears in both train and test
2. No identical MMP pair in both train and test
3. No reverse-direction pair leaks (A→B in train, B→A in test)
4. For scaffold-OOD: no scaffold appears in both train and test
5. For transformation-OOD: no transformation class appears in both

The pipeline aborts if any audit fails.

---

## Preprocessing reproducibility

Standardisation is deterministic given the same input:
- RDKit canonicalisation is deterministic
- Salt stripping uses the same SaltRemover
- Deduplication uses the first occurrence (lowest mol_id)

To verify preprocessing is unchanged:
```bash
python scripts/02_prepare_dataset.py
md5sum data/processed/FreeSolv.csv   # should match a reference value
```

---

## MMP extraction reproducibility

rdMMPA fragmentation is deterministic given the same molecule and cutoffs.
MMP cutoffs are stored in `configs/data.yaml`:
- `max_heavy_atom_ratio: 0.33`
- `max_variable_atoms: 13`
- `min_context_atoms: 5`

---

## Model checkpoint reproducibility

Every model checkpoint is saved with its full configuration:
```
outputs/checkpoints/CDTEP_FP/FreeSolv/random/seed_42_best.pt
```

The checkpoint contains:
- `model_state_dict`: PyTorch weights
- `model_config`: full hyperparameter dict
- `timestamp`: when the model was trained

To load and reproduce predictions:
```python
import torch
from paper1.models.proposed import CDTEPFingerprint

model = CDTEPFingerprint(**config)
ckpt  = torch.load("outputs/checkpoints/CDTEP_FP/FreeSolv/random/seed_42_best.pt")
model._model.load_state_dict(ckpt["model_state_dict"])
model._fitted = True
preds = model.predict(test_mmp)
```

---

## Run metadata

Every training run saves a JSON record:
```
outputs/reports/run_records/CDTEP_FP_FreeSolv_random_seed42.json
```

Containing:
- Full model configuration
- Hardware (Python version, PyTorch version, GPU name)
- Timestamp
- Git commit hash (if available)
- Test metrics

---

## Reproducibility checklist

Before claiming results are reproducible, verify:

```
[ ] All datasets downloaded and validated (script 01)
[ ] Preprocessing identical (script 02, check md5sum)
[ ] MMP extraction identical (script 03, check n_mmps)
[ ] Splits identical (script 04, check split JSON md5sum)
[ ] All leakage audits passed (check outputs/reports/leakage_*.json)
[ ] All model checkpoints saved (check outputs/checkpoints/)
[ ] All prediction CSVs saved (check outputs/predictions/)
[ ] Multiple seeds run for all models (5 seeds)
[ ] Statistical tests run (script 12)
[ ] Final report generated (generate_final_report.py)
[ ] No results hard-coded anywhere in the codebase
[ ] Hardware documented (in run records)
[ ] Software versions documented (in run records)
```

---

## Known non-determinism sources

1. **PyTorch on GPU**: floating-point operations on GPU are not exactly
   reproducible across different hardware even with the same seed.
   The `torch.use_deterministic_algorithms(True)` flag is set but
   may not cover all operations.

2. **LightGBM parallel training**: LightGBM uses OpenMP for parallelism.
   Results may vary slightly across different numbers of CPU cores.
   Set `n_jobs=1` for exact reproducibility (at the cost of speed).

3. **rdMMPA fragmentation order**: the order of fragments returned by
   rdMMPA may vary across RDKit versions. Pin rdkit≥2023.9.1.

These sources affect the last decimal place only and do not affect the
scientific conclusions.
