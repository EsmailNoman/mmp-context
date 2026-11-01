# Scientific Decision Log

All major scientific decisions are recorded here with justification.
This log is append-only. Never delete entries.

---

## D001 — Dataset selection: DeepDelta ADMET benchmarks

**Decision:** Use the 10 DeepDelta ADMET benchmarks as the primary dataset.

**Justification:**
1. Direct comparison to DDL is the primary scientific story. Using the same datasets eliminates dataset as a confounding variable.
2. The datasets are publicly available with a clear license.
3. They span multiple ADMET classes (Absorption, Distribution, Metabolism, Excretion, Toxicity), providing diversity.
4. Sizes range from 253 to 1321 molecules — large enough for MMP extraction but small enough to run multiple models across 5 seeds.

**Alternative considered:** MoleculeACE datasets (HSSMS). These are explicitly MMP-structured and would strengthen the MMP framing, but using them as the primary dataset would make DDL comparison less direct (DDL was not evaluated on MoleculeACE). Decision: use MoleculeACE as secondary in a future extension.

---

## D002 — MMP algorithm: RDKit Hussain & Rea

**Decision:** Use RDKit's MMP fragmentation algorithm.

**Justification:**
1. Most widely used MMP algorithm in the literature.
2. Deterministic and reproducible.
3. Available in RDKit without additional dependencies.
4. Original reference: Hussain & Rea (2010) J. Chem. Inf. Model.

**Alternative considered:** Custom scaffold-based pairing. Rejected because it is non-standard and harder to reproduce.

---

## D003 — MMP cutoff: 33% variable atoms

**Decision:** Use max_heavy_atom_ratio=0.33 as the MMP cutoff.

**Justification:**
Standard in MMP literature (Leach et al. 2006, Bajorath 2012). Ensures pairs are genuinely "matched" rather than structurally distant. Values of 33% and 13 max atoms are commonly used.

---

## D004 — DDL reproduction strategy

**Decision:** Implement DDL using Delta-LGBM as the primary reproduction (no Chemprop version conflict), with Chemprop DDL as secondary where the version conflict can be resolved.

**Justification:**
chemprop==1.5.2 requires torch<2.0, which conflicts with modern PyTorch. Rather than silently using an incompatible version, we implement Delta-LGBM (also from the DeepDelta paper) as the primary DDL comparison, and document the Chemprop DDL as requiring a separate environment.

---

## D005 — Uncertainty method: Deep Ensemble

**Decision:** Use Deep Ensemble (Lakshminarayanan 2017) as the primary uncertainty method.

**Justification:**
1. Consistently shown to be the best-calibrated uncertainty method for molecular property prediction.
2. No architectural change required.
3. Naturally parallelizable.
4. No additional hyperparameters beyond the ensemble size.
5. Reference: Lakshminarayanan et al. (2017) NeurIPS; Scalia et al. (2020) J. Chem. Inf. Model.

---

## D006 — LLM selection: ChemBERTa

**Decision:** Use ChemBERTa (seyonec/ChemBERTa-zinc-base-v1) as the chemical LLM.

**Justification:**
1. Publicly available on HuggingFace under MIT-compatible license.
2. Trained on SMILES strings → directly applicable.
3. Small enough (90M params) to run on a single GPU.
4. Well-documented with reproducible checkpoints.
5. Alternative (MolBERT, MoLFormer) would require additional installation steps.

**Note:** LLM is NOT assumed to improve results. It is tested as an experimental representation. Final claim depends on experimental outcome.

---

## D007 — Split strategy: molecule-level split first

**Decision:** Apply all splits at the molecule level, then derive MMP pairs within each partition.

**Justification:**
This is the same strategy used by DeepDelta to prevent leakage. Cross-merging after splitting ensures that no molecule appears in both train and test. Any MMP pair where one molecule is in train and the other in test is excluded. This is the most conservative and defensible approach.

---

## D008 — Statistical test: paired Wilcoxon signed-rank

**Decision:** Use paired Wilcoxon signed-rank test for model comparisons.

**Justification:**
Non-parametric, no normality assumption. Paired because the same 5 seeds are used for all models. Commonly used in ML benchmarking (Demsar 2006 J. Mach. Learn. Res.).
