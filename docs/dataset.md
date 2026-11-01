# Dataset Documentation

---

## Source

**DeepDelta ADMET Benchmarks**

> Fralish, Z., Chen, A., Skaluba, P., & Reker, D. (2023).
> DeepDelta: predicting ADMET improvements of molecular derivatives
> with deep learning.
> *Journal of Cheminformatics*, 15(1), 101.
> https://doi.org/10.1186/s13321-023-00769-x

Repository: https://github.com/RekerLab/DeepDelta
License: GPLv2 (non-commercial academic use)

---

## Download

```bash
git clone https://github.com/RekerLab/DeepDelta /tmp/DeepDelta
cp /tmp/DeepDelta/Datasets/Benchmarks/*.csv data/raw/
python scripts/01_validate_data.py      # verify download
```

---

## File format

Each CSV contains exactly two columns:

| Column | Type   | Description                           |
|--------|--------|---------------------------------------|
| SMILES | string | SMILES of the molecule                |
| Y      | float  | Log-transformed ADMET property value  |

Example (FreeSolv.csv):
```
SMILES,Y
CC(C)Cc1ccc(cc1)C(C)C(=O)O,-3.18
CCO,-1.01
...
```

---

## Properties

| Dataset   | Property                         | Units           | ADMET class  | N molecules |
|-----------|----------------------------------|-----------------|--------------|-------------|
| FUBrain   | Fraction Unbound, Brain          | Log(fu,brain)   | Distribution | 253         |
| RenClear  | Renal Clearance                  | Log(CLr)        | Excretion    | 636         |
| FreeSolv  | Free Solvation Energy            | kcal/mol        | Absorption   | 642         |
| MicroClear| Microsomal Clearance             | Log(mL/min/kg)  | Metabolism   | 731         |
| HemoTox   | Hemolytic Toxicity               | Log(HD50)       | Toxicity     | 828         |
| HepClear  | Hepatic Clearance                | Log(mL/min/kg)  | Metabolism   | 881         |
| Caco2     | Caco2 Permeability               | Log(Papp)       | Absorption   | 910         |
| Sol       | Aqueous Solubility               | LogS            | Absorption   | 1128        |
| VDss      | Volume of Distribution           | Log(L/kg)       | Distribution | 1130        |
| HalfLife  | Half-Life                        | Log(hours)      | Metabolism   | 1321        |

All properties are already log-transformed in the source files.
No additional transformation is applied.

---

## Preprocessing pipeline

### Step 1: SMILES standardisation

Applied via `src/paper1/data/standardization.py`:

1. Parse SMILES with RDKit (`Chem.MolFromSmiles`)
2. Strip salts — keep largest fragment (`SaltRemover`)
3. Canonicalise (`Chem.MolToSmiles(canonical=True)`)
4. Filter: 3 ≤ heavy atoms ≤ 100
5. Filter: only allowed elements {C, H, N, O, S, F, Cl, Br, I, P}
6. Remove rows with missing Y

**Not performed** (would change the measured property):
- Charge neutralisation
- Isotope removal
- Stereo removal

### Step 2: Deduplication

Applied via `src/paper1/data/deduplication.py`:
- Identify duplicates by canonical SMILES
- When duplicates have conflicting Y values (differ by > 0.5 log units):
  log a warning and keep the row closest to the median
- Re-assign sequential mol_ids after deduplication

### Step 3: Validation

Applied via `src/paper1/data/validation.py`:
10 checks including: no missing canon_smiles, no missing property,
unique canon_smiles, unique mol_ids, sequential 0-based mol_ids,
minimum dataset size (≥ 50), no infinite property values.

---

## MMP extraction

Applied via `src/paper1/data/mmp.py`:

- Algorithm: RDKit rdMMPA (`FragmentMol`, maxCuts=1)
- Context = larger fragment (common scaffold)
- Variable = smaller fragment (what changed)
- Cutoffs: max_heavy_atom_ratio=0.33, max_variable_atoms=13, min_context_atoms=5
- Both directions generated: (A→B) and (B→A)

Expected MMP counts per dataset (approximate, real data):

| Dataset   | N molecules | N forward MMPs | N unique transforms |
|-----------|-------------|----------------|---------------------|
| FUBrain   | ~250        | ~2,000         | ~400                |
| FreeSolv  | ~640        | ~10,000        | ~600                |
| Sol       | ~1,100      | ~30,000        | ~1,200              |
| HalfLife  | ~1,300      | ~50,000        | ~1,800              |

(Numbers on synthetic data will differ — see smoke test output.)

---

## Splits

Splits are applied at the molecule level.
MMP pairs are derived within each partition after splitting.

See `docs/methodology.md §4` for full split descriptions.

Split files are saved in:
```
data/splits/
├── random/         {dataset}/seed_{42..46}.json
├── scaffold/       {dataset}/seed_{42..46}.json
├── transformation/ {dataset}/seed_{42..46}.json
└── low_data/       {dataset}/seed_{42..46}_frac_{0.01..1.00}.json
```

Each JSON contains:
```json
{
  "mol_ids": {
    "train": [0, 3, 7, ...],
    "val":   [1, 5, ...],
    "test":  [2, 4, ...]
  },
  "metadata": {
    "split_type": "random",
    "seed": 42,
    "actual_fracs": {"train": 0.8, "val": 0.1, "test": 0.1}
  }
}
```

---

## Data leakage prevention

All leakage checks are run automatically by `scripts/04_build_splits.py`.
Reports are saved to `outputs/reports/leakage_*.json`.

The pipeline **aborts** if any leakage check fails.

See `docs/methodology.md §5` for complete leakage prevention details.

---

## Column names (internal)

After processing, the project uses these standardised column names:

| Name           | Source  | Description                        |
|----------------|---------|------------------------------------|
| `mol_id`       | added   | Sequential integer (0-based)       |
| `smiles`       | raw     | Original SMILES string             |
| `canon_smiles` | derived | Canonical SMILES after processing  |
| `property`     | raw Y   | Log-transformed property value     |
| `dataset`      | added   | Dataset name string                |

MMP pair columns (`src/paper1/data/mmp.py`):

| Name             | Description                                    |
|------------------|------------------------------------------------|
| `mol_id_a/b`     | Molecule IDs in the pair                       |
| `smiles_a/b`     | SMILES of molecules A and B                    |
| `property_a/b`   | Property values of A and B                     |
| `delta`          | Y(B) − Y(A)                                   |
| `variable_a/b`   | Variable region SMILES (rdMMPA fragment)       |
| `context`        | Common scaffold SMILES (rdMMPA fragment)       |
| `transformation` | SMARTS: variable_a >> variable_b               |
| `transform_id`   | MD5 hash of transformation (first 12 chars)    |
| `pair_id`        | MD5 hash of sorted (mol_id_a, mol_id_b)        |
| `direction`      | "forward" or "reverse"                         |
| `n_variable_a/b` | Heavy atom count of variable regions           |
| `n_context`      | Heavy atom count of context scaffold           |
| `transform_freq` | How often this transform appears (training)    |
