# S01: Pathogen Classification vs. PLACL Forecasting

## 1. Pathogen classification

The ETH dataset contains 1,029 leaf sequences and 11,768 image records. The inspected metadata and RDS files do not provide verified pathogen labels for individual leaves or sequences. The 2023 and 2024 trials used a mixture of 10 strains, and treatments were assigned to whole plots. A plot’s treatment does not establish which pathogens were present on a particular leaf.

| Symptom markers | Sequences |
|---|---:|
| Both pycnidia and rust | 1,021 |
| Pycnidia only | 1 |
| Rust only | 1 |
| Neither marker | 6 |
| **Total** | **1,029** |

These are marker counts, not disease labels. The six sequences with neither marker are not confirmed negatives. The draft protocol records each pathogen as present, absent, or unknown for each `leaf_UID`, using independent evidence such as author annotations, expert assessment, or diagnostic results. No sequences have been assigned verified pathogen labels under this protocol, so K2’s requirement of at least 100 verified sequences per pathogen remains open.

## 2. PLACL forecasting

The published `data_leaf.rds` contains frame-level PLACL values derived from segmentation masks. PLACL measures the fraction of leaf area covered by necrotic lesions and pycnidia after excluding insect-damaged area from the denominator. Rust pustules are not counted in the numerator, so PLACL does not measure overall disease severity. The available field assessments do not establish Grade 1–4 thresholds for frame-level PLACL.

Of the 1,029 sequences, 1,025 have more than one observation time and four have only one. I matched each source frame to a later observation of the same leaf within the same season and within ±6 hours of the target horizon ([18, 30], [42, 54], and [66, 78] hours, inclusive, using exact timestamps without rounding). When multiple frames were available, I selected the closest one, choosing the earlier frame in case of a tie, requiring finite PLACL in [0, 1] at both endpoints.

| Forecast horizon | 2023 pairs | 2024 pairs | Total pairs | Distinct leaves |
|---|---:|---:|---:|---:|
| 24 h | 3,576 | 4,607 | 8,183 | 1,003 |
| 48 h | 3,283 | 3,996 | 7,279 | 1,002 |
| 72 h | 3,046 | 3,722 | 6,768 | 996 |

These counts describe timestamp-matched pairs with available PLACL values across 5,312 frames in 2023 and 6,456 frames in 2024. The final training sample size will depend on the input history, image quality checks, and data split. Counts were generated from a single copy of `datasets/eth/processed/res/dataset_2023/data_leaf.rds` using `data/placl_pair_counts.py` (commit `bfbe7f44c2b51160a646a8896058ef395579efcb`) with `--horizons 24 48 72 --tolerance-hours 6`:

```powershell
python -B -m data.placl_pair_counts --rds datasets/eth/processed/res/dataset_2023/data_leaf.rds --horizons 24 48 72 --tolerance-hours 6
```

The RDS also records `n_rust`, the number of detected rust pustules per frame after spatial filtering. It was positive in 9,996 of 11,768 frames (1,022 distinct leaves). Since PLACL excludes rust pustules from its numerator, I would examine `n_rust` separately as a symptom indicator. A positive count alone cannot confirm pathogen presence, and a zero count does not confirm absence.

## 3. Recommendation

The first forecasting experiment will use continuous PLACL, with the latest observed value as the baseline. The decision will be recorded at Gate M1. I propose deferring Grade 1–4 until suitable thresholds are validated. For each horizon from one to three days, I would test whether adding earlier leaf images, temperature, and relative humidity improves on that persistence baseline across growing seasons. I propose keeping pathogen classification open until verified positive and negative labels and enough sequences per class are available.
