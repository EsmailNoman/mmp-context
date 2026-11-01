# Experiment Matrix

Every row in this table corresponds to a runnable experiment.
All experiments use the same datasets, splits, preprocessing, and metrics.

---

## Main experiment grid

```
                        Random  Scaffold  Transform  Rare  Low-data
                        split   OOD       OOD        eval  (6 fracs)
─────────────────────────────────────────────────────────────────────
B1: MMP Lookup            ✓       ✓         ✓         ✓       ✓
B2: Indep MPP (RF)        ✓       ✓         ✓         ✓       ✓
B3: RF Pair               ✓       ✓         ✓         ✓       ✓
B4: Delta-LGBM (DDL FP)   ✓       ✓         ✓         ✓       ✓
B4': DDL Chemprop*        ✓       ✓         ✓         ✓       —
B5: Transform-only        ✓       ✓         ✓         —       —
B6: Context-only          ✓       ✓         —         —       —
CDTEP-FP                  ✓       ✓         ✓         ✓       ✓
CDTEP-Ensemble**          ✓       ✓         ✓         ✓       —

* Requires chemprop==1.5.2 separate environment
** 5-member ensemble for uncertainty evaluation
```

All experiments: 5 random seeds × 10 datasets.

---

## Ablation study (CDTEP-FP components)

Run on 2 datasets (FreeSolv + Sol), random split, 2 seeds.

```
Ablation label     Molecule  Transform  Context   Script flag
───────────────────────────────────────────────────────────
A: transform       ✗         ✓          ✗         --ablations
B: context         ✗         ✗          ✓         --ablations
C: molecule        ✓         ✗          ✗         --ablations
D: mol+transform   ✓         ✓          ✗         --ablations
E: mol+context     ✓         ✗          ✓         --ablations
F: transform+ctx   ✗         ✓          ✓         --ablations
G: full (= CDTEP)  ✓         ✓          ✓         (main model)
```

---

## Uncertainty evaluation (CDTEP-Ensemble)

```
Metric                  Split type
────────────────────────────────────────────────────────────
Coverage @ 50%          Random
Coverage @ 90%          Random, Scaffold-OOD, Transform-OOD
ECE                     Random, Scaffold-OOD, Transform-OOD
Sharpness               Random
Error-uncertainty r     Random, Scaffold-OOD
Rare vs common          Random
```

---

## Commands to run each row

```bash
# All baselines (B1–B6), all datasets, all splits, 5 seeds
python scripts/05_train_baselines.py

# DDL Chemprop (requires separate env — see docs/baselines.md)
python scripts/06_train_ddl.py

# CDTEP-FP (main proposed model)
python scripts/07_train_proposed.py

# CDTEP + ablations
python scripts/07_train_proposed.py --ablations

# CDTEP + ensemble (uncertainty)
python scripts/07_train_proposed.py --ensemble

# Evaluate all
python scripts/09_evaluate.py

# Generate tables
python scripts/13_generate_tables.py

# Generate figures
python scripts/14_generate_figures.py
```

---

## Per-dataset script examples

```bash
# Run only on FreeSolv and Sol
python scripts/05_train_baselines.py --datasets FreeSolv Sol

# Run only random split
python scripts/05_train_baselines.py --splits random

# Run only specific models
python scripts/05_train_baselines.py --models b1 b3 b4

# Smoke test (FreeSolv, seed=42 only)
python scripts/05_train_baselines.py --smoke-test
```

---

## Statistical comparison commands

All pairwise comparisons are computed automatically in `scripts/09_evaluate.py`.
Results are saved to `outputs/tables/statistical_results.csv`.

Key comparison: CDTEP-FP vs Delta-LGBM (DDL fingerprint baseline)
for all datasets and splits. Paired Wilcoxon, Bonferroni-corrected α=0.05.

---

## Expected outputs after full pipeline

```
outputs/
├── tables/
│   ├── table1_dataset_stats.{csv,tex,md}
│   ├── table2_main_results.{csv,tex,md}
│   ├── table3_scaffold_ood.{csv,tex,md}
│   ├── table4_transformation_ood.{csv,tex,md}
│   ├── table5_ddl_vs_cdtep.{csv,tex,md}
│   ├── table6_ablation.{csv,tex,md}
│   ├── table9_statistical.{csv,tex,md}
│   ├── baselines_raw.csv
│   ├── baselines_aggregated.csv
│   ├── proposed_raw.csv
│   └── main_results.csv
│
├── figures/
│   ├── fig2_dataset_stats.{pdf,png}
│   ├── fig3_true_vs_pred.{pdf,png}
│   ├── fig4_model_comparison.{pdf,png}
│   ├── fig5_scaffold_ood.{pdf,png}
│   ├── fig6_transform_ood.{pdf,png}
│   └── fig12_ddl_vs_cdtep.{pdf,png}
│
├── checkpoints/
│   ├── CDTEP_FP/{dataset}/{split}/seed_{s}_best.pt
│   └── CDTEP_Ensemble/{dataset}/{split}/seed_{s}_best.pt
│
├── predictions/
│   ├── MMPLookup/{dataset}/{split}/seed_{s}.csv
│   ├── RF_mol_pair_diff/{dataset}/{split}/seed_{s}.csv
│   ├── DeltaLGBM/{dataset}/{split}/seed_{s}.csv
│   └── CDTEP_FP/{dataset}/{split}/seed_{s}.csv
│
└── reports/
    ├── data_validation.json
    ├── preparation_report.json
    ├── mmp_report.json
    ├── split_summary.json
    ├── leakage_*.json
    ├── baseline_results.json
    ├── proposed_results.json
    ├── ddl_reproduction.json
    ├── evaluation_summary.json
    └── pipeline_run.json
```
