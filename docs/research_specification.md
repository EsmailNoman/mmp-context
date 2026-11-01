# Research Specification (FROZEN)
**Version:** 1.0  
**Date:** 2024  
**Status:** FROZEN — do not modify without creating a new version and documenting the change in decision_log.md

---

## 1. Research Question

Does explicitly modeling (a) the transformation identity and (b) the molecular context (scaffold) in matched molecular pairs improve prediction of ΔProperty under both in-distribution and out-of-distribution conditions, compared to DeepDelta (DDL)?

Specifically:
- Does MMP-constrained pair learning outperform DDL's unconstrained cross-merge strategy?
- Does explicit transformation representation improve transformation-OOD generalization?
- Does explicit context representation improve scaffold-OOD generalization?
- Does a chemical language model representation improve these further?
- Does uncertainty estimation provide scientifically useful confidence signals?

---

## 2. Hypotheses

**H1 (MMP vs. all-pairs):** MMP-constrained training outperforms DDL on IID evaluation because MMP pairs have higher structural coherence.

**H2 (Transformation OOD):** Explicit transformation representation improves generalization to unseen transformation classes.

**H3 (Scaffold OOD):** Explicit context representation improves generalization to unseen scaffolds.

**H4 (Calibration):** Context-dependent transformation-effect models are better calibrated than implicit delta models, particularly for rare transformations.

**H5 (LLM):** Chemical LLM representations improve scaffold-OOD generalization but may not improve IID performance over graph-based representations.

**H6 (null):** DDL achieves competitive IID performance — if true, our contribution is primarily OOD generalization and uncertainty.

---

## 3. Scientific Contribution

1. **MMP-constrained delta learning:** Restriction to chemically meaningful pairs, as opposed to DDL's all-pairs cross-merge.
2. **Explicit transformation + context disentanglement:** Separate representations for what changed vs. what stayed the same.
3. **Calibrated uncertainty:** Deep ensemble uncertainty on transformation-effect predictions.
4. **Rigorous OOD evaluation:** Scaffold-OOD and Transformation-OOD splits not reported in the original DDL paper.
5. **Direct DDL comparison:** Head-to-head evaluation using identical datasets, splits, and metrics.

---

## 4. Dataset

**Primary:** DeepDelta ADMET benchmarks (10 datasets)  
**Source:** https://github.com/RekerLab/DeepDelta  
**License:** GPLv2  
**Format:** Single-molecule CSV (SMILES, Y)  
**MMP pairs:** Derived computationally (not pre-specified)

---

## 5. Molecular Property

ΔProperty = Y(B) - Y(A), where Y is the log-transformed ADMET property value.  
Units vary by dataset (see data/README.md).  
No additional transformation is applied to ΔProperty.

---

## 6. MMP Definition

A Matched Molecular Pair (MMP) is defined as:
- Two molecules (A, B) that differ in exactly one structural region
- The variable (changed) region contains at most 13 heavy atoms
- The variable region contains at most 33% of the total heavy atoms of the larger molecule
- The constant (context) region contains at least 5 heavy atoms
- Algorithm: RDKit MMP fragmentation (Hussain & Rea, 2010; J. Chem. Inf. Model.)
- Both directions (A→B) and (B→A) are generated; labels are antisymmetric by construction

---

## 7. Transformation Definition

A transformation is defined by the SMARTS pattern of the variable region change:
```
[variable_A >> variable_B]
```

The transformation SMARTS is canonicalized.  
Direction is preserved: transformation (A→B) ≠ transformation (B→A) unless symmetric.  
Transformations are grouped into classes for transformation-OOD splits.

---

## 8. Molecular Context Definition

The molecular context is the common scaffold (MCS / MMP constant region):
- Extracted as the largest common fragment from the MMP
- Represented independently of the variable region
- Used to condition the transformation-effect prediction

---

## 9. Prediction Target

μ(ΔProperty | molecule_A, molecule_B, transformation, context)  
Optionally also: σ(ΔProperty) for uncertainty-enabled models.

---

## 10. Proposed Architecture (CDTEP)

Context-Dependent Transformation-Effect Predictor:

```
Input:
  mol_A_repr    = encode(Molecule A)         ∈ ℝ^d_mol
  mol_B_repr    = encode(Molecule B)         ∈ ℝ^d_mol
  transform_repr = encode(Transformation)    ∈ ℝ^d_t
  context_repr  = encode(Context/scaffold)   ∈ ℝ^d_c

Concatenation:
  x = [mol_A_repr | mol_B_repr | transform_repr | context_repr]

Prediction head:
  MLP(x) → μ(ΔProperty)

Uncertainty (ensemble):
  Train K=5 models with different seeds
  μ = mean across members
  σ = std across members
```

Representation variants (ablated separately):
- FP: Morgan fingerprints (ECFP4, 2048 bits)
- GNN: Message-passing neural network (MPNN)
- LLM: ChemBERTa frozen embeddings

---

## 11. Uncertainty Formulation

Primary: Deep Ensemble (K=5)  
- μ̂ = (1/K) Σ_k f_k(x)  
- σ̂² = (1/K) Σ_k (f_k(x) - μ̂)²  

Secondary: MC Dropout (ablation only)

Calibration target: 90% prediction interval should cover 90% of true values.

---

## 12. Baselines

| ID  | Name                    | Key property                    |
|-----|-------------------------|---------------------------------|
| B1  | MMP Lookup              | No learning; purely historical  |
| B2  | Independent MPP (RF)    | Absolute property prediction    |
| B3  | RF Fingerprint Pair     | Conventional pair model         |
| B4  | DDL (Delta-LGBM)        | DDL without Chemprop backbone   |
| B4' | DDL (Chemprop)          | Full DDL — primary comparison   |
| B5  | Transformation-Only     | Ablation: no context            |
| B6  | Context-Only            | Ablation: no transformation     |

---

## 13. Random Split

- 80% train / 10% val / 10% test
- 5 random seeds
- Split at molecule level
- MMP pairs derived within each partition

---

## 14. Scaffold-OOD Split

- Bemis-Murcko scaffold holdout
- All molecules with the same scaffold go to the same partition
- Scaffold sorted by frequency; least frequent scaffolds → test
- Approximately 80/10/10 by molecule count
- 5 seeds (different scaffold orderings when ties)

---

## 15. Transformation-OOD Split

- Transformation classes (defined by SMARTS) held out from test
- ~20% of transformation classes in test, ~10% in val, ~70% in train
- Molecules can appear in both train and test (in different pairs)
- The unseen transformation is the challenge, not the unseen molecule

---

## 16. Rare-Transformation Evaluation

- Training: all available data
- Test: only pairs where the transformation appeared ≤5 times in full dataset
- Measures ability to generalize to uncommon chemical modifications

---

## 17. Low-Data Evaluation

- Base split: random
- Training fractions: 1%, 5%, 10%, 25%, 50%, 100%
- Same val/test as full random split
- 5 seeds per fraction
- Measures data efficiency

---

## 18. Statistical Methodology

- Primary metric: RMSE (matches DDL paper)
- Secondary metrics: MAE, R², Pearson r
- Multi-seed comparison: paired Wilcoxon signed-rank test
- Multiple comparison correction: Bonferroni (when comparing >2 models simultaneously)
- Effect size: Cohen's d
- Report: mean ± std across seeds (95% CI where sample size permits)

---

## 19. Ablations

| Ablation | Transformation | Context | Molecule |
|----------|---------------|---------|----------|
| A        | ✓             | ✗       | ✗        |
| B        | ✗             | ✓       | ✗        |
| C        | ✗             | ✗       | ✓        |
| D        | ✓             | ✗       | ✓        |
| E        | ✗             | ✓       | ✓        |
| F        | ✓             | ✓       | ✗        |
| G (full) | ✓             | ✓       | ✓        |

Also ablated:
- Uncertainty on/off
- LLM vs. GNN vs. FP representation

---

## 20. Computational Budget

| Component          | Estimated time  | Hardware     |
|--------------------|-----------------|--------------|
| MMP extraction     | ~2h             | CPU          |
| Baselines (all)    | ~4h             | CPU          |
| DDL-LGBM (all)     | ~2h             | CPU/GPU      |
| DDL-Chemprop (all) | ~20h            | GPU          |
| CDTEP-FP (all)     | ~8h             | GPU          |
| CDTEP-GNN (all)    | ~16h            | GPU          |
| CDTEP-LLM (dev)    | ~8h             | GPU          |
| Ablations          | ~8h             | GPU          |
| Total              | ~3-5 days       | GPU required |
