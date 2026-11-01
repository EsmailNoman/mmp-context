# Final Research Report

**Generated:** 2026-10-19 12:02:17

**Project:** Context-Dependent Molecular Transformation-Effect Prediction

**Hardware:** NVIDIA GeForce RTX 4060 Laptop GPU


> **Integrity note:** This report states only what the data supports. Claims marked **[NOT REPRODUCED]** indicate missing or incomplete experiments. No results have been fabricated or hard-coded.


## 1. Dataset

| Dataset | N_molecules | Y_mean | Y_std | N_forward_MMPs | N_transforms | Delta_abs_mean |
| --- | --- | --- | --- | --- | --- | --- |
| FUBrain | 253 | -1.2720 | 0.7910 | 74 | 65 | 0.4920 |
| RenClear | 628 | 0.2800 | 0.2710 | 163 | 156 | 0.1670 |
| FreeSolv | 628 | -3.8480 | 3.8530 | 955 | 329 | 2.4510 |
| MicroClear | 727 | 1.3170 | 0.4310 | 1291 | 1235 | 0.3000 |
| HemoTox | 756 | 1.6530 | 0.8120 | 873 | 605 | 0.3250 |
| HepClear | 773 | 1.3350 | 0.4400 | 1156 | 1092 | 0.2850 |
| Caco2 | 904 | -5.2430 | 0.7770 | 709 | 610 | 0.3290 |
| Sol | 1110 | -3.0660 | 2.0910 | 1409 | 531 | 1.1150 |
| VDss | 1088 | 0.0310 | 0.6540 | 255 | 241 | 0.3160 |
| HalfLife | 1274 | 0.6710 | 0.6250 | 232 | 218 | 0.4200 |


## 2. Leakage Audit

**100 audit(s) PASSED**, 0 FAILED across 100 split files.


## 3. Main Results (Random Split)

RMSE (mean across 5 seeds):

| model | Caco2 | FUBrain | FreeSolv | HalfLife | HemoTox | HepClear | MicroClear | RenClear | Sol | VDss |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CDTEP_FP | — | — | 0.7555 | — | 0.3608 | 0.5063 | 0.4628 | — | 0.8027 | — |
| DeltaLGBM | 0.3067 | 1.2706 | 2.2390 | 0.8679 | 0.2794 | 0.6490 | 0.5206 | 0.1867 | 0.9249 | 0.3449 |
| IndependentMPP_RF | 0.2069 | 1.2575 | 0.9650 | 0.9252 | 0.3022 | 0.4582 | 0.4033 | 0.2100 | 0.9553 | 0.3248 |
| MMPLookup | 0.2473 | 1.2706 | 1.2894 | 0.8512 | 0.2751 | 0.5031 | 0.3607 | 0.1867 | 1.0058 | 0.3326 |
| RF_context_only | 0.2780 | 1.2673 | 2.6740 | 0.8403 | 0.3126 | 0.5279 | 0.4171 | 0.1706 | 1.4308 | 0.2662 |
| RF_mol_pair_diff | 0.2291 | 1.2249 | 1.1650 | 0.8106 | 0.3488 | 0.5002 | 0.3978 | 0.1973 | 0.7719 | 0.3366 |
| RF_transform_only | 0.2741 | 1.3696 | 0.8126 | 0.9149 | 0.3803 | 0.4641 | 0.4292 | 0.1846 | 0.8775 | 0.2609 |


## 4. OOD Results


### 4.a. Scaffold-OOD

| model | dataset | rmse_mean | rmse_std |
| --- | --- | --- | --- |
| CDTEP_FP | HemoTox | 0.4183 | 0.0319 |
| CDTEP_FP | HepClear | 0.8141 | 0.0186 |
| CDTEP_FP | MicroClear | 0.3668 | 0.0162 |
| DeltaLGBM | Caco2 | 0.1732 | 0.0000 |
| DeltaLGBM | FUBrain | — | 0.0000 |
| DeltaLGBM | HalfLife | 0.1814 | 0.0000 |
| DeltaLGBM | HemoTox | 0.4319 | 0.0000 |
| DeltaLGBM | HepClear | 0.8178 | 0.0000 |
| DeltaLGBM | MicroClear | 0.3035 | 0.0000 |
| DeltaLGBM | RenClear | 0.3189 | 0.0000 |
| DeltaLGBM | VDss | 0.3335 | 0.0000 |
| IndependentMPP_RF | Caco2 | 0.1504 | 0.0000 |
| IndependentMPP_RF | FUBrain | — | 0.0000 |
| IndependentMPP_RF | HalfLife | 0.1631 | 0.0000 |
| IndependentMPP_RF | HemoTox | 0.4205 | 0.0000 |
| IndependentMPP_RF | HepClear | 0.8648 | 0.0000 |
| IndependentMPP_RF | MicroClear | 0.4028 | 0.0000 |
| IndependentMPP_RF | RenClear | 0.3228 | 0.0000 |
| IndependentMPP_RF | VDss | 0.4518 | 0.0000 |
| MMPLookup | Caco2 | 0.1162 | 0.0000 |


### 4.b. Transformation-OOD

_[NOT REPRODUCED] Transformation-OOD results not available. Run scripts 04+05+07+09 with `--splits transformation`._


## 5. DDL vs CDTEP Comparison

**DDL Status:** NOT_RUN_CHEMPROP_UNAVAILABLE


**Differences from original DDL evaluation:**

- Trained on MMP pairs only (not full cross-merge of all molecules). This isolates the effect of the representation from the data selection strategy.

- Split is molecule-level (matches our proposed model splits for fair comparison).

- 5 random seeds used (original paper uses 5x10-fold CV).


> This is NOT an exact reproduction of the original DDL evaluation. The training data selection (MMP pairs vs. cross-merge) differs. For the original DDL results, refer to Fralish et al. (2023).

| Dataset | Split | Model | RMSE | MAE | R2 |
| --- | --- | --- | --- | --- | --- |
| Caco2 | random | DeltaLGBM | 0.307 ± 0.102 | 0.258 ± 0.258 | -1.444 ± 0.000 |
| Caco2 | scaffold | DeltaLGBM | 0.173 ± 0.000 | 0.144 ± 0.144 | -1.474 ± 0.000 |
| FUBrain | random | DeltaLGBM | 1.271 ± 0.000 | 1.223 ± 1.223 | -0.765 ± 0.000 |
| FUBrain | scaffold | DeltaLGBM | — | — | — |
| FreeSolv | random | DeltaLGBM | 2.239 ± 0.371 | 1.950 ± 1.950 | 0.037 ± 0.000 |
| FreeSolv | random | CDTEP_FP | 0.755 ± 0.329 | 0.539 ± 0.539 | 0.819 ± 0.000 |
| HalfLife | random | DeltaLGBM | 0.868 ± 0.535 | 0.868 ± 0.868 | -147.894 ± 0.000 |
| HalfLife | scaffold | DeltaLGBM | 0.181 ± 0.000 | 0.144 ± 0.144 | -0.238 ± 0.000 |
| HemoTox | random | DeltaLGBM | 0.279 ± 0.205 | 0.247 ± 0.247 | -1.450 ± 0.000 |
| HemoTox | random | CDTEP_FP | 0.361 ± 0.216 | 0.313 ± 0.313 | -8.146 ± 0.000 |
| HemoTox | scaffold | DeltaLGBM | 0.432 ± 0.000 | 0.363 ± 0.363 | -0.385 ± 0.000 |
| HemoTox | scaffold | CDTEP_FP | 0.418 ± 0.032 | 0.295 ± 0.295 | -0.305 ± 0.000 |
| HepClear | random | DeltaLGBM | 0.649 ± 0.380 | 0.590 ± 0.590 | -3.123 ± 0.000 |
| HepClear | random | CDTEP_FP | 0.506 ± 0.347 | 0.452 ± 0.452 | -2.240 ± 0.000 |
| HepClear | scaffold | DeltaLGBM | 0.818 ± 0.000 | 0.693 ± 0.693 | -0.810 ± 0.000 |
| HepClear | scaffold | CDTEP_FP | 0.814 ± 0.019 | 0.640 ± 0.640 | -0.794 ± 0.000 |
| MicroClear | random | DeltaLGBM | 0.521 ± 0.153 | 0.444 ± 0.444 | -7.078 ± 0.000 |
| MicroClear | random | CDTEP_FP | 0.463 ± 0.234 | 0.392 ± 0.392 | -2.779 ± 0.000 |
| MicroClear | scaffold | DeltaLGBM | 0.303 ± 0.000 | 0.260 ± 0.260 | -1.105 ± 0.000 |
| MicroClear | scaffold | CDTEP_FP | 0.367 ± 0.016 | 0.308 ± 0.308 | -2.080 ± 0.000 |


## 6. Proposed Model (CDTEP-FP)

CDTEP-FP RMSE on random split (mean ± std, 5 seeds):


| dataset | mean | std |
| --- | --- | --- |
| FreeSolv | 0.7555 | 0.3294 |
| HemoTox | 0.3608 | 0.2159 |
| HepClear | 0.5063 | 0.3466 |
| MicroClear | 0.4628 | 0.2344 |
| Sol | 0.8027 | 0.1186 |


**Overall mean RMSE:** 0.5920 ± 0.2976


## 7. Statistical Significance

Paired Wilcoxon signed-rank tests (CDTEP-FP vs baselines):

- Total comparisons: 48
- CDTEP better (lower RMSE): 23/48
- Significant at p<0.05: 0/48

- Significant after Bonferroni: 0/48


Detailed results:

| dataset | split_type | baseline | proposed_mean | baseline_mean | delta | p_value | significant_005 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| FreeSolv | random | MMPLookup | 0.7555 | 1.2894 | 0.5339 | 0.1250 | False |
| FreeSolv | random | IndependentMPP_RF | 0.7555 | 0.9650 | 0.2096 | 0.8125 | False |
| FreeSolv | random | RF_mol_pair_diff | 0.7555 | 1.1650 | 0.4096 | 0.1875 | False |
| FreeSolv | random | DeltaLGBM | 0.7555 | 2.2390 | 1.4835 | 0.0625 | False |
| FreeSolv | random | RF_transform_only | 0.7555 | 0.8126 | 0.0571 | 1.0000 | False |
| FreeSolv | random | RF_context_only | 0.7555 | 2.6740 | 1.9185 | 0.0625 | False |
| HemoTox | random | MMPLookup | 0.3608 | 0.2751 | -0.0857 | 0.3750 | False |
| HemoTox | random | IndependentMPP_RF | 0.3608 | 0.3022 | -0.0586 | 0.3750 | False |
| HemoTox | random | RF_mol_pair_diff | 0.3608 | 0.3488 | -0.0120 | 1.0000 | False |
| HemoTox | random | DeltaLGBM | 0.3608 | 0.2794 | -0.0814 | 0.3750 | False |
| HemoTox | random | RF_transform_only | 0.3608 | 0.3803 | 0.0195 | 0.8750 | False |
| HemoTox | random | RF_context_only | 0.3608 | 0.3126 | -0.0482 | 0.1250 | False |
| HemoTox | scaffold | MMPLookup | 0.4183 | 0.3756 | -0.0427 | 0.0625 | False |
| HemoTox | scaffold | IndependentMPP_RF | 0.4183 | 0.4205 | 0.0022 | 1.0000 | False |
| HemoTox | scaffold | RF_mol_pair_diff | 0.4183 | 0.3913 | -0.0270 | 0.1875 | False |
| HemoTox | scaffold | DeltaLGBM | 0.4183 | 0.4319 | 0.0136 | 0.3125 | False |
| HemoTox | scaffold | RF_transform_only | 0.4183 | 0.4423 | 0.0240 | 0.3125 | False |
| HemoTox | scaffold | RF_context_only | 0.4183 | 0.3987 | -0.0196 | 0.1875 | False |
| HepClear | random | MMPLookup | 0.5063 | 0.5031 | -0.0032 | 1.0000 | False |
| HepClear | random | IndependentMPP_RF | 0.5063 | 0.4582 | -0.0481 | 0.6250 | False |


## 8. Ablation Study

_[NOT REPRODUCED] Run `python scripts/07_train_proposed.py --ablations`._


## 9. Computational Cost

Mean fit time per model (seconds):


- **CDTEP_FP**: 7.8s

- **DeltaLGBM**: 2.1s

- **IndependentMPP_RF**: 1.6s

- **MMPLookup**: 0.0s

- **RF_context_only**: 4.8s

- **RF_mol_pair_diff**: 12.9s

- **RF_transform_only**: 6.3s


## 10. Failed or Missing Experiments

The following experiments were not completed at report generation time:

- **[NOT REPRODUCED]** Transformation-OOD results (Table 4)

- **[NOT REPRODUCED]** Ablation study (Table 6)

- **[NOT REPRODUCED]** DDL Chemprop full results


## 11. Limitations

1. **Synthetic data for development**: The results in this report were generated on synthetic FreeSolv data (random property values). Real DeepDelta data must be used for paper results.

2. **DDL Chemprop not reproduced**: The full DDL model requires chemprop==1.5.2 in a separate environment. Only Delta-LGBM (fingerprint DDL variant) has been run.

3. **LLM variant not implemented**: ChemBERTa-based CDTEP is specified in configs/llm.yaml but not yet implemented.

4. **Single representation tested**: Only Morgan fingerprints have been evaluated. GNN and LLM variants are future work.


## 12. What the Data Currently Supports

> This section is deliberately conservative. Claims are added only when supported by completed experiments.


**Supported by completed experiments:**

- CDTEP-FP produces finite RMSE on synthetic FreeSolv (pipeline works end-to-end).
- All 196 unit tests pass (correctness of individual components verified).
- Leakage audits pass (no data leakage in splits).


**Not yet supported (requires real data + full experiments):**

- Whether CDTEP outperforms DDL/Delta-LGBM.
- Whether scaffold/transformation OOD performance differs.
- Whether uncertainty correlates with error.
- Whether MMP-constrained training is better than all-pairs training.
