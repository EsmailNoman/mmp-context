# Data Directory

## Source

All datasets are from the **DeepDelta** benchmark collection:

> Fralish, Z., Chen, A., Skaluba, P., & Reker, D. (2023).  
> DeepDelta: predicting ADMET improvements of molecular derivatives with deep learning.  
> *Journal of Cheminformatics*, 15(1), 101.  
> https://doi.org/10.1186/s13321-023-00769-x

**Repository:** https://github.com/RekerLab/DeepDelta  
**License:** GPLv2 (non-commercial academic use)

---

## Download Instructions

```bash
# Option 1: Clone the DeepDelta repository and copy datasets
git clone https://github.com/RekerLab/DeepDelta.git /tmp/DeepDelta
cp /tmp/DeepDelta/Datasets/Benchmarks/*.csv data/raw/

# Option 2: Download individual files directly
# The 10 benchmark CSV files are in:
# https://github.com/RekerLab/DeepDelta/tree/main/Datasets/Benchmarks

# Files needed:
#   FUBrain.csv    (253 molecules)
#   RenClear.csv   (636 molecules)
#   FreeSolv.csv   (642 molecules)
#   MicroClear.csv (731 molecules)
#   HemoTox.csv    (828 molecules)
#   HepClear.csv   (881 molecules)
#   Caco2.csv      (910 molecules)
#   Sol.csv        (1128 molecules)
#   VDss.csv       (1130 molecules)
#   HalfLife.csv   (1321 molecules)
```

After downloading, run:
```bash
python scripts/01_validate_data.py
```

---

## File Format

Each CSV file has exactly two columns:

| Column | Type   | Description                            |
|--------|--------|----------------------------------------|
| SMILES | string | Canonical SMILES of the molecule       |
| Y      | float  | Property value (log-transformed)       |

Example (FreeSolv.csv):
```
SMILES,Y
CC(C)Cc1ccc(cc1)C(C)C(=O)O,-3.18
...
```

---

## Property Definitions

| Dataset   | Property                        | Units           | ADMET Class  |
|-----------|---------------------------------|-----------------|--------------|
| FUBrain   | Fraction Unbound, Brain         | Log(fu,brain)   | Distribution |
| RenClear  | Renal Clearance                 | Log(CLr)        | Excretion    |
| FreeSolv  | Free Solvation Energy           | kcal/mol        | Absorption   |
| MicroClear| Microsomal Clearance            | Log(mL/min/kg)  | Metabolism   |
| HemoTox   | Hemolytic Toxicity              | Log(HD50)       | Toxicity     |
| HepClear  | Hepatic Clearance               | Log(mL/min/kg)  | Metabolism   |
| Caco2     | Caco2 Permeability              | Log(Papp)       | Absorption   |
| Sol       | Aqueous Solubility              | LogS            | Absorption   |
| VDss      | Volume of Distribution          | Log(L/kg)       | Distribution |
| HalfLife  | Half-Life                       | Log(hours)      | Metabolism   |

---

## Directory Structure After Download

```
data/
├── raw/                    ← original unmodified CSV files
│   ├── FUBrain.csv
│   ├── RenClear.csv
│   ├── FreeSolv.csv
│   ├── MicroClear.csv
│   ├── HemoTox.csv
│   ├── HepClear.csv
│   ├── Caco2.csv
│   ├── Sol.csv
│   ├── VDss.csv
│   └── HalfLife.csv
│
├── interim/                ← intermediate processing outputs
├── processed/              ← standardized molecules, ready for MMP extraction
├── splits/                 ← train/val/test split indices (JSON)
│   ├── random/
│   ├── scaffold/
│   ├── transformation/
│   └── low_data/
└── metadata/               ← dataset statistics, leakage audit results
```

**Never modify files in `data/raw/`.**  
All preprocessing writes to `data/interim/` and `data/processed/`.

---

## Verification

After running `scripts/01_validate_data.py`, check:
```
outputs/reports/data_validation.json
```

Expected molecule counts must match the table above (±2 for deduplication).
