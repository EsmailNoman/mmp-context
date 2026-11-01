# Baseline Models

Documentation for every baseline model used in the paper.

---

## B1: MMP Lookup

**Class:** `paper1.models.mmp_lookup.MMPLookup`

**What it does:**
Looks up the mean training ΔProperty for the same transformation class.
No machine learning — purely a retrieval baseline.

**Input:** transformation_id (from rdMMPA fragmentation)

**Prediction:** mean(ΔProperty) over all training pairs with the same transformation

**Fallback when unseen:** global mean of all training deltas

**Scientific purpose:**
Establishes the performance ceiling achievable by memorising historical
transformation effects. If CDTEP does not clearly outperform MMP Lookup,
the dataset lacks sufficient diversity for learning.

**Run:**
```bash
python scripts/05_train_baselines.py --models b1
```

---

## B2: Independent MPP (RF)

**Class:** `paper1.models.independent_mpp.IndependentMPP`

**What it does:**
Trains a Random Forest on absolute property values Y(molecule).
At prediction time: ΔŷAB = ŷ(B) − ŷ(A).

**Input:** Morgan fingerprint (ECFP4, 2048 bits) of each molecule separately

**Prediction:** ŷ(B) − ŷ(A)

**Scientific purpose:**
This is the classical QSAR approach — the standard against which delta-learning
is compared. Errors in ŷ(A) and ŷ(B) are independent, so errors accumulate.

**Run:**
```bash
python scripts/05_train_baselines.py --models b2
```

---

## B3: RF Fingerprint Pair

**Class:** `paper1.models.rf_pair.RFPairModel` with `feature_set="mol_pair_diff"`

**What it does:**
Trains a Random Forest directly on ΔProperty using concatenated fingerprints.

**Input:** [FP(A) ‖ FP(B) ‖ |FP(A)−FP(B)|]  (2048+2048+2048 = 6144 bits)

**Prediction:** direct ΔProperty regression

**Scientific purpose:**
Tests whether pairwise fingerprint representations alone capture
transformation effects, without explicit transformation/context structure.

**Run:**
```bash
python scripts/05_train_baselines.py --models b3
```

---

## B4: Delta-LGBM (DDL fingerprint variant)

**Class:** `paper1.models.delta_lgbm.DeltaLGBM`

**What it does:**
Reproduces the `Delta_LGBM` class from DeepDelta (Fralish et al. 2023).
Uses LightGBM trained on [FP(A) ‖ FP(B)] to directly predict ΔY.

**Input:** [FP(A) ‖ FP(B)]  (2048+2048 = 4096 bits concatenated)

**Prediction:** direct ΔProperty regression

**Difference from original DDL:**
| Property | Original DDL-LGBM | This reproduction |
|---|---|---|
| Training data | Full cross-merge of all molecules | MMP pairs only |
| Split strategy | 5×10-fold CV | 5 random seeds |
| Pair direction | Both (A→B) and (B→A) | Forward pairs only |

The training data difference is intentional: we use MMP pairs to enable a
fair comparison with CDTEP. The original DDL numbers were obtained with the
full cross-merge — see `outputs/reports/ddl_reproduction.json`.

**Reference:**
Fralish, Z., Chen, A., Skaluba, P., & Reker, D. (2023).
DeepDelta: predicting ADMET improvements of molecular derivatives with
deep learning. Journal of Cheminformatics, 15(1), 101.

**Run:**
```bash
python scripts/05_train_baselines.py --models b4
```

---

## B4': DDL Chemprop (full DDL)

**Class:** `paper1.models.ddl.DDLChemprop`

**What it does:**
Two-molecule Chemprop D-MPNN trained directly on ΔProperty.
This is the primary DeepDelta model from the original paper.

**Requires:** chemprop==1.5.2 (conflicts with torch≥2.0)

### Installation (separate conda environment)

```bash
# Create isolated environment for DDL
conda create -n ddl_env python=3.9 -y
conda activate ddl_env

# Install specific versions required by chemprop 1.5.2
pip install torch==1.13.1+cpu -f https://download.pytorch.org/whl/cpu
pip install chemprop==1.5.2

# Run DDL training
python scripts/06_train_ddl.py
```

If chemprop is not available, script 06 exits with code 0 (non-fatal).
The `run_all.py` pipeline marks step 6 as `allow_failure=True`.

**Architectural differences from our CDTEP:**
| Property | DDL Chemprop | CDTEP-FP |
|---|---|---|
| Backbone | Two-molecule Chemprop D-MPNN | MLP on fingerprints |
| Training pairs | All cross-merged molecules* | MMP pairs only |
| Transformation repr | Implicit | Explicit (variable region FP) |
| Context repr | Implicit | Explicit (scaffold FP) |
| Uncertainty | None | Deep ensemble |
| GPU required | Recommended | Optional |

*In our reproduction: MMP pairs for fair comparison. See decision_log.md D004.

---

## B5: Transformation-only (ablation)

**Class:** `paper1.models.rf_pair.RFPairModel` with `feature_set="transform_only"`

**What it does:**
RF trained on [FP(variable_A) ‖ FP(variable_B)] — only the changed region,
no molecular context information.

**Scientific purpose:**
Tests whether transformation identity alone (without scaffold context)
can predict ΔProperty. If this matches CDTEP, context is not needed.

**Run:**
```bash
python scripts/05_train_baselines.py --models b5
```

---

## B6: Context-only (ablation)

**Class:** `paper1.models.rf_pair.RFPairModel` with `feature_set="context_only"`

**What it does:**
RF trained on FP(context) — only the common scaffold, no transformation info.

**Scientific purpose:**
Tests whether scaffold information alone predicts ΔProperty. Useful for
understanding how much the scaffold determines transformation effects.

**Run:**
```bash
python scripts/05_train_baselines.py --models b6
```

---

## Baseline fairness

All baselines use:
- Same 10 datasets
- Same preprocessing (standardization, deduplication)
- Same MMP extraction (rdMMPA, same cutoffs)
- Same molecule-level splits (same seed JSON files)
- Same evaluation metrics (RMSE, MAE, R², Pearson r)
- Same 5 seeds

Hyperparameters are fixed (not tuned on test set):
- RF: n_estimators=500, max_features="sqrt"
- LightGBM: subsample=0.1, subsample_freq=1
- CDTEP-FP: hidden=[512,256,128], dropout=0.1, lr=1e-3, patience=20

See `configs/baseline.yaml` for all hyperparameter values.
