# Methodology

Detailed description of the scientific methodology used in this project.

---

## 1. Problem Formulation

### Prediction target

Given two molecules A and B related by a chemical transformation T:

```
ΔY(A→B) = Y(B) − Y(A)
```

where Y is a log-transformed ADMET property value.

**Direction convention:**
- Forward: (A→B), delta = Y(B) − Y(A)
- Reverse: (B→A), delta = Y(A) − Y(B) = −delta(A→B)

Both directions are generated during training (doubles training data).
Only forward pairs are used for evaluation metrics to avoid double-counting.

### Mathematical invariants (from DeepDelta)

A well-trained delta model should satisfy:

1. `f(x, x) = 0` — same molecule predicts zero change
2. `f(x, y) = −f(y, x)` — antisymmetry
3. `f(x, y) + f(y, z) = f(x, z)` — transitivity

These are verified automatically in the leakage audit and can be checked
with `scripts/10_run_ablations.py --check-invariants`.

---

## 2. MMP Extraction

### Algorithm

We use the RDKit rdMMPA algorithm (Hussain & Rea 2010):
- `maxCuts=1`: single bond cut (one transformation site per pair)
- Context = larger fragment (scaffold, ≥ `min_context_atoms` heavy atoms)
- Variable = smaller fragment (what changed)

### Cutoffs (from configs/data.yaml)

| Parameter | Value | Justification |
|-----------|-------|---------------|
| `max_heavy_atom_ratio` | 0.33 | Standard MMP convention (Leach et al. 2006) |
| `max_variable_atoms` | 13 | Ensures pairs are genuinely "matched" |
| `min_context_atoms` | 5 | Context must be meaningful |

### Fragment format

rdMMPA returns fragments with attachment point `[*:1]`.
We replace `[*:1]` with `[H]` before computing fingerprints.

### Transformation representation

```
transformation = f"{variable_A}>>{variable_B}"
transform_id   = md5(transformation)[:12]
pair_id        = md5(sorted((mol_id_a, mol_id_b)))[:12]
```

The pair_id is the same for (A→B) and (B→A) — it identifies the
unordered molecule pair.

---

## 3. Feature Representation

### Molecule fingerprints

Morgan fingerprints (ECFP4):
- Radius: 2
- Bits: 2048
- Computed on canonical SMILES after standardisation

### Transformation fingerprints

Morgan fingerprints on the variable region:
- Radius: 2
- Bits: 1024
- `[*:1]` replaced with `[H]` before computation

### Context fingerprints

Morgan fingerprints on the common scaffold:
- Radius: 2
- Bits: 1024
- `[*:1]` replaced with `[H]` before computation

### CDTEP input vector

```
x = [FP(A) ‖ FP(B) ‖ FP(var_A) ‖ FP(var_B) ‖ FP(context)]
  = [2048  + 2048  + 1024       + 1024       + 1024      ]
  = 7168 dimensions
```

---

## 4. Data Splits

All splits are performed at the **molecule level**.
MMP pairs are derived **within** each partition after splitting.
This prevents leakage: no molecule can appear in both train and test pairs.

### Random split (IID baseline)

```
80% train / 10% val / 10% test
Random shuffle, 5 seeds
```

### Scaffold-OOD split

```
Bemis-Murcko scaffold computed for every molecule.
Rare scaffolds (fewest molecules) → test.
Common scaffolds → train.
~80/10/10 by molecule count (scaffold groups are indivisible).
```

No scaffold appears in both train and test.

### Transformation-OOD split

```
Transformation classes sorted by frequency (rarest first).
Bottom 20% of transformation classes → test.
Next 10% → val.
Remaining 70% → train.
Rare transformations (< 5 training examples) always → train.
```

Molecule can appear in both train and test (in different pairs),
but the transformation applied to them is different.

### Rare-transformation evaluation

```
Not a training split — a test subset.
Train on all training data.
Evaluate separately on:
    - rare_test:   transformation seen ≤ 5 times in training
    - common_test: transformation seen > 5 times in training
```

### Low-data regime

```
Base split: random (fixed val/test).
Subsampled training fractions: 1%, 5%, 10%, 25%, 50%, 100%.
5 seeds per fraction.
```

---

## 5. Leakage Prevention

### Checks performed automatically

1. **Molecule overlap**: no mol_id in both train and test
2. **Exact pair leakage**: no identical (mol_id_a, mol_id_b, direction) tuple
3. **Reverse-pair leakage**: if (A→B) in train, (B→A) not in test
4. **Scaffold separation** (scaffold split only): no shared scaffold SMARTS
5. **Transformation separation** (transformation split only): no shared transform_id
6. **Molecule identity**: all dataset molecules in exactly one partition

The pipeline **raises RuntimeError and aborts** if any check fails.

### Preprocessing leakage

- Normalization/scaling uses training statistics only (future extension)
- Currently no normalization is applied to ΔProperty
- Fingerprints are computed without any dataset-level statistics

---

## 6. Training

### CDTEP-FP architecture

```
Input:  x ∈ ℝ^7168
        ↓ Linear(7168 → 512) + LayerNorm + ReLU
        ↓ Dropout(0.1)
        ↓ Linear(512 → 256) + ReLU
        ↓ Dropout(0.1)
        ↓ Linear(256 → 128) + ReLU
        ↓ Dropout(0.1)
        ↓ Linear(128 → 1)
Output: μ(ΔProperty)
```

### Training procedure

```
Loss:        MSE(predicted, true_delta)
Optimizer:   Adam (lr=1e-3, weight_decay=1e-5)
Scheduler:   ReduceLROnPlateau (patience=10, factor=0.5, min_lr=1e-6)
Batch size:  256
Max epochs:  200
Early stop:  patience=20 on internal val loss (90/10 split of train)
```

### Internal validation

The CDTEP model uses a 90/10 internal split of the training set
for early stopping. This is separate from the external val set
(used for hyperparameter tuning — not used in this implementation
as hyperparameters are fixed a priori).

### Seed handling

Each of the 5 seeds controls:
- PyTorch `manual_seed`
- NumPy `default_rng`
- The 90/10 internal training/val split
- RF/LightGBM `random_state`

---

## 7. Uncertainty Estimation

### Deep ensemble

```
K = 5 independent CDTEP-FP models, seeds: 42, 43, 44, 45, 46

μ̂(x) = (1/K) Σ_k f_k(x)        (mean prediction)
σ̂(x) = std{f_k(x)}              (epistemic uncertainty)
```

### Calibration evaluation

For a well-calibrated model with Gaussian uncertainty:

```
P(|Y − μ̂| ≤ z_α · σ̂) = α
```

where z_α is the standard normal quantile for confidence level α.

We evaluate coverage at α ∈ {0.50, 0.80, 0.90, 0.95}.

**Expected Calibration Error (ECE):**
```
ECE = mean|actual_coverage(α) − α|  over α ∈ {0.50, 0.80, 0.90, 0.95}
```

**Error-uncertainty correlation:**
Spearman rank correlation between |error| and σ̂.
Positive correlation = model knows when it is uncertain.

---

## 8. Statistical Testing

### Paired Wilcoxon signed-rank test

Used because:
- Non-parametric (no normality assumption)
- Paired: same 5 seeds used for all models
- Appropriate for small sample sizes (n=5)

### Multiple comparison correction

Bonferroni correction applied when comparing CDTEP against
all baselines simultaneously:

```
α_corrected = α / n_baselines = 0.05 / 6 ≈ 0.0083
```

### Effect size

Cohen's d for the difference in per-seed metrics:
```
d = mean(baseline − proposed) / std(baseline − proposed)
```

|d| interpretation: 0.2 = small, 0.5 = medium, 0.8 = large.

---

## 9. Evaluation Metrics

### Primary metric

**RMSE**: root mean squared error of ΔProperty predictions
```
RMSE = √(mean((ΔY_true − ΔY_pred)²))
```

Chosen to match the DeepDelta paper for direct comparability.

### Secondary metrics

```
MAE  = mean(|ΔY_true − ΔY_pred|)
R²   = 1 − SS_res / SS_tot
r    = Pearson correlation(ΔY_true, ΔY_pred)
ρ    = Spearman correlation(ΔY_true, ΔY_pred)
```

### NaN handling

Predictions that cannot be computed (e.g. invalid SMILES) return `np.nan`.
NaN values are excluded from metric computation and counted separately.
If > 50% of predictions are NaN, a warning is logged.

---

## 10. Reporting Conventions

### Multi-seed reporting

```
RMSE = X.XXX ± Y.YYY
```

where X.XXX = mean and Y.YYY = std across 5 seeds.

### Significance notation

- `*`  p < 0.05 (uncorrected)
- `**` p < 0.05 (Bonferroni corrected)
- `†`  p < 0.01 (uncorrected)

### "Better" definition

For RMSE and MAE: lower is better.
For R² and Pearson r: higher is better.
