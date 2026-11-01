# paper1: Context-Dependent Molecular Transformation-Effect Prediction

[![Tests](https://img.shields.io/badge/tests-196%20passed-green)]()
[![Python](https://img.shields.io/badge/python-3.9%2B-blue)]()
[![License](https://img.shields.io/badge/license-MIT-blue)]()

A reproducible research repository for the paper:

> **Context-Dependent Molecular Transformation-Effect Prediction Using Matched
> Molecular Pairs with Uncertainty Estimation**

---

## What is this project?

This repository implements and evaluates the **CDTEP** model
(Context-Dependent Transformation-Effect Predictor) for predicting how
a chemical transformation changes a molecular property (ΔProperty).

Given two molecules related by a defined chemical modification:
```
Molecule A  +  Transformation T  +  Molecular Context C
                        ↓
              Predict ΔProperty = Property(B) − Property(A)
```

The core scientific question is:

> Does explicitly modelling (a) the transformation identity and (b) the
> molecular context (scaffold) improve prediction of ΔProperty under
> both in-distribution and out-of-distribution conditions, compared to
> DeepDelta (DDL)?

---

## What is an MMP?

A **Matched Molecular Pair (MMP)** is two molecules that differ in exactly
one structural region (the *variable* region), sharing a common scaffold
(the *context* region).

```
Molecule A:  [Context]–[Variable_A]
Molecule B:  [Context]–[Variable_B]
```

Example: aspirin → salicylic acid (acetyl group removed).
The context (salicylate scaffold) stays the same; the variable region changes.

MMPs are extracted using the RDKit rdMMPA algorithm
(Hussain & Rea 2010, J. Chem. Inf. Model.).

---

## What is DeepDelta (DDL)?

DeepDelta (Fralish et al. 2023, J. Cheminform.) is a pairwise deep learning
model that trains on property *differences* between molecule pairs. It uses
a two-molecule Chemprop D-MPNN and cross-merges all molecules into pairs.

**Key differences from CDTEP:**

| Property | DDL | CDTEP |
|---|---|---|
| Pair strategy | All cross-merged pairs | MMP-only pairs |
| Transformation | Implicit (via molecule repr) | Explicit fingerprint |
| Context | Implicit | Explicit fingerprint |
| Uncertainty | None | Deep ensemble |
| OOD evaluation | Not reported | Scaffold + Transform OOD |

---

## What is the proposed CDTEP method?

CDTEP represents each MMP pair with four separate components:

```
x = [ FP(Mol_A) ‖ FP(Mol_B) ‖ FP(variable_A→B) ‖ FP(context) ]
         ↓
   MLP prediction head
         ↓
   μ(ΔProperty)   [+ σ(ΔProperty) for ensemble variant]
```

The hypothesis is that explicit context and transformation representations
improve generalisation to unseen scaffolds and unseen transformation types.

---

## Why uncertainty?

Uncertainty matters for:
1. **Drug discovery decisions** — high-uncertainty predictions should trigger
   experimental validation rather than downstream optimisation.
2. **Rare transformations** — the model should report higher uncertainty
   for uncommon chemical modifications.
3. **OOD detection** — predictions on unseen scaffolds should carry
   higher uncertainty than in-distribution predictions.

---

## Why scaffold-OOD and transformation-OOD?

Standard random splits overestimate real-world performance because:
- **Scaffold-OOD**: real drug projects encounter novel scaffolds not seen
  in training data.
- **Transformation-OOD**: medicinal chemists apply novel transformation
  strategies not represented in historical data.

These splits are NOT reported in the original DDL paper — providing them
is a scientific contribution of this work.

---

## Installation

### Option 1: pip (recommended for development)

```bash
# 1. Clone or extract the repository
cd paper1_mmp_context

# 2. Create a virtual environment
python -m venv .venv
source .venv/bin/activate          # Linux/Mac
# .venv\Scripts\activate           # Windows

# 3. Install
pip install -r requirements.txt
pip install -e .

# 4. Verify
python run_smoke_test.py
```

### Option 2: conda

```bash
conda env create -f environment.yml
conda activate paper1-mmp
pip install -e .
python run_smoke_test.py
```

### GPU acceleration (optional but recommended for full experiments)

PyTorch is installed with CPU support by default.
For CUDA:
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

---

## Dataset

This project uses the **DeepDelta ADMET benchmark** (10 datasets).

### Download

```bash
# Method 1: Clone DeepDelta and copy CSVs
git clone https://github.com/RekerLab/DeepDelta /tmp/DeepDelta
cp /tmp/DeepDelta/Datasets/Benchmarks/*.csv data/raw/

# Method 2: Download individual files from GitHub
# https://github.com/RekerLab/DeepDelta/tree/main/Datasets/Benchmarks
```

Required files in `data/raw/`:
```
FUBrain.csv     RenClear.csv    FreeSolv.csv    MicroClear.csv
HemoTox.csv     HepClear.csv    Caco2.csv       Sol.csv
VDss.csv        HalfLife.csv
```

Each file has two columns: `SMILES` and `Y` (log-transformed property).

See `data/README.md` for full details.

### Validate the download

```bash
python scripts/01_validate_data.py
```

---

## Preprocessing

```bash
# Standardise molecules (canonicalise, strip salts, filter)
python scripts/02_prepare_dataset.py

# Extract MMP pairs using RDKit rdMMPA
python scripts/03_extract_mmps.py

# Build all splits with leakage audit
python scripts/04_build_splits.py
```

---

## Training

### Baselines (B1–B6)

```bash
python scripts/05_train_baselines.py
```

Trains: MMP Lookup, Independent MPP (RF), RF Fingerprint Pair,
Delta-LGBM (DDL fingerprint), Transformation-only, Context-only.

### DDL Chemprop (optional — requires separate environment)

```bash
# Requires chemprop==1.5.2 in a separate conda environment
conda create -n ddl_env python=3.9
conda activate ddl_env
pip install chemprop==1.5.2 torch==1.13.1
python scripts/06_train_ddl.py
```

If chemprop is not installed, script 06 exits gracefully (non-fatal).
Delta-LGBM (script 05) is the fingerprint DDL baseline.

### Proposed CDTEP model

```bash
# Fingerprint variant (all components)
python scripts/07_train_proposed.py

# With ablation study
python scripts/07_train_proposed.py --ablations

# With deep ensemble (uncertainty)
python scripts/07_train_proposed.py --ensemble

# Resume after interruption
python scripts/07_train_proposed.py --resume
```

---

## Evaluation

```bash
# Aggregate all results and run statistical tests
python scripts/09_evaluate.py

# Generate LaTeX + CSV + Markdown tables
python scripts/13_generate_tables.py

# Generate PDF + PNG figures
python scripts/14_generate_figures.py
```

---

## Reproducing each table

| Table | Command | Output |
|-------|---------|--------|
| Table 1: Dataset statistics | `python scripts/13_generate_tables.py` | `outputs/tables/table1_dataset_stats.*` |
| Table 2: Main results | scripts 05+07+09+13 | `outputs/tables/table2_main_results.*` |
| Table 3: Scaffold-OOD | as above | `outputs/tables/table3_scaffold_ood.*` |
| Table 4: Transform-OOD | as above | `outputs/tables/table4_transformation_ood.*` |
| Table 5: DDL vs CDTEP | scripts 06+07+09+13 | `outputs/tables/table5_ddl_vs_cdtep.*` |
| Table 6: Ablation | script 07 --ablations + 09+13 | `outputs/tables/table6_ablation.*` |
| Table 9: Statistical tests | scripts 05+07+09+13 | `outputs/tables/table9_statistical.*` |

---

## Reproducing each figure

| Figure | Command | Output |
|--------|---------|--------|
| Fig 2: Dataset stats | `python scripts/14_generate_figures.py` | `outputs/figures/fig2_dataset_stats.*` |
| Fig 3: True vs Pred | as above | `outputs/figures/fig3_true_vs_pred.*` |
| Fig 4: Model comparison | as above | `outputs/figures/fig4_model_comparison.*` |
| Fig 5: Scaffold OOD | as above | `outputs/figures/fig5_scaffold_ood.*` |
| Fig 6: Transform OOD | as above | `outputs/figures/fig6_transform_ood.*` |
| Fig 12: DDL vs CDTEP | as above | `outputs/figures/fig12_ddl_vs_cdtep.*` |

---

## Full pipeline (one command)

```bash
# Full pipeline (all 10 datasets, 5 seeds, all splits) — ~12h on GPU
python run_all.py

# Quick test (FreeSolv only) — ~1h on GPU
python run_all.py --quick

# Smoke test (FreeSolv, 1 seed, 3 epochs) — ~5min on CPU
python run_all.py --smoke-test

# Resume after interruption
python run_all.py --resume --from-step 5
```

---

## Hardware

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| CPU | 4 cores | 8+ cores |
| RAM | 16 GB | 32 GB |
| GPU | None (CPU-only for FP models) | NVIDIA RTX 3090 (24 GB VRAM) |
| Disk | 5 GB | 20 GB |

---

## Runtime estimates

| Configuration | Time |
|---------------|------|
| Smoke test (CPU) | ~5 minutes |
| Single dataset, 1 seed (CPU) | ~30 minutes |
| Full pipeline (CPU) | ~48 hours |
| Full pipeline (GPU) | ~12 hours |

MMP extraction is the bottleneck for large datasets (O(N²) molecule pairs).

---

## Troubleshooting

**`FileNotFoundError: data/raw/FreeSolv.csv`**
→ Download the DeepDelta datasets (see Dataset section above).

**`chemprop not found` in script 06**
→ Expected. Script 06 exits gracefully. Delta-LGBM is the available DDL baseline.
   For full DDL, create a separate conda environment (see Training section).

**`No MMPs found` for a dataset**
→ Check that the dataset has been standardised (`scripts/02_prepare_dataset.py`).
   Some very small molecules may not produce MMPs under the default cutoffs.

**`torch not installed`**
→ Run: `pip install torch --break-system-packages`
   The CDTEP model requires PyTorch.

**OOD splits not in results**
→ Run `python scripts/04_build_splits.py` with `--splits scaffold transformation`
   before training.

---

## Reproducibility

Every experiment records:
- Dataset version and processing parameters
- Split IDs (saved as JSON)
- Random seeds
- Model configuration
- Software versions (Python, PyTorch, RDKit)
- Hardware
- Timestamp

Leakage audit runs automatically before any model training.
See `outputs/reports/leakage_audit_*.json` for audit results.

---

## Citation

If you use this code, please cite:

```bibtex
@article{author2024cdtep,
  title={Context-Dependent Molecular Transformation-Effect Prediction
         Using Matched Molecular Pairs with Uncertainty Estimation},
  author={Author},
  journal={Journal of Cheminformatics},
  year={2024}
}
```

Also cite DeepDelta (baseline):

```bibtex
@article{fralish2023deepdelta,
  title={DeepDelta: predicting ADMET improvements of molecular
         derivatives with deep learning},
  author={Fralish, Z. and Chen, A. and Skaluba, P. and Reker, D.},
  journal={Journal of Cheminformatics},
  volume={15},
  number={1},
  pages={101},
  year={2023}
}
```

And the MMP algorithm:

```bibtex
@article{hussain2010matched,
  title={Matched molecular pairs as a guide in the optimization of
         pharmaceutical properties: a study of aqueous solubility,
         plasma protein binding and oral bioavailability},
  author={Hussain, J. and Rea, C.},
  journal={Journal of Chemical Information and Modeling},
  volume={50},
  number={3},
  pages={339--348},
  year={2010}
}
```

---

## Repository structure

```
paper1_mmp_context/
│
├── README.md                        ← this file
├── run_all.py                       ← master pipeline
├── run_smoke_test.py                ← infrastructure check
├── requirements.txt
├── environment.yml
├── pyproject.toml
│
├── configs/                         ← YAML configuration files
│   ├── base.yaml
│   ├── data.yaml
│   ├── splits.yaml
│   ├── baseline.yaml
│   ├── ddl.yaml
│   ├── proposed.yaml
│   ├── llm.yaml
│   ├── uncertainty.yaml
│   └── experiments.yaml
│
├── docs/
│   ├── research_specification.md    ← frozen scientific contract
│   ├── decision_log.md              ← all scientific decisions
│   ├── experiment_matrix.md
│   └── baselines.md
│
├── data/
│   ├── raw/                         ← original CSVs (download separately)
│   ├── interim/                     ← MMP tables
│   ├── processed/                   ← standardised molecules
│   ├── splits/                      ← train/val/test split JSON files
│   └── README.md                    ← download instructions
│
├── src/paper1/
│   ├── data/                        ← io, standardization, MMP extraction
│   ├── splits/                      ← all split strategies + leakage audit
│   ├── models/                      ← B1–B6 baselines, DDL, CDTEP
│   ├── training/                    ← checkpointing, early stopping
│   ├── evaluation/                  ← metrics, calibration, statistical tests
│   ├── analysis/                    ← error analysis
│   └── utils/                       ← paths, logging, config, hardware
│
├── scripts/
│   ├── 01_validate_data.py
│   ├── 02_prepare_dataset.py
│   ├── 03_extract_mmps.py
│   ├── 04_build_splits.py
│   ├── 05_train_baselines.py
│   ├── 06_train_ddl.py              ← requires chemprop==1.5.2
│   ├── 07_train_proposed.py
│   ├── 09_evaluate.py
│   ├── 13_generate_tables.py
│   └── 14_generate_figures.py
│
├── tests/                           ← 196 unit tests
│   ├── test_data.py
│   ├── test_mmp.py
│   ├── test_splits.py
│   ├── test_models.py
│   ├── test_proposed.py
│   └── test_metrics.py
│
└── outputs/
    ├── checkpoints/                 ← model checkpoints (.pt files)
    ├── predictions/                 ← per-seed prediction CSVs
    ├── tables/                      ← CSV, LaTeX, Markdown tables
    ├── figures/                     ← PDF and PNG figures
    └── reports/                     ← leakage audits, run records
```

---

## License

MIT License. See LICENSE file.
