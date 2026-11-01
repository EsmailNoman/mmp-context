## DDL (Delta-LGBM) vs CDTEP-FP across all split types.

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
| RenClear | random | DeltaLGBM | 0.187 ± 0.131 | 0.175 ± 0.175 | -333.340 ± 0.000 |
| RenClear | scaffold | DeltaLGBM | 0.319 ± 0.000 | 0.271 ± 0.271 | -0.977 ± 0.000 |
| Sol | random | DeltaLGBM | 0.925 ± 0.134 | 0.765 ± 0.765 | 0.427 ± 0.000 |
| Sol | random | CDTEP_FP | 0.803 ± 0.119 | 0.587 ± 0.587 | 0.579 ± 0.000 |
| VDss | random | DeltaLGBM | 0.345 ± 0.071 | 0.316 ± 0.316 | -0.867 ± 0.000 |
| VDss | scaffold | DeltaLGBM | 0.334 ± 0.000 | 0.255 ± 0.255 | -0.629 ± 0.000 |