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

Of the 1,029 sequences, 1,025 have more than one observation time. The other four have only one. The number of usable sequences at each forecast horizon still needs to be checked against the actual gaps between observations.

## 3. Recommendation

I propose using continuous PLACL for the first forecasting experiment. For each horizon from one to three days, use the most recent observed PLACL as the baseline forecast. Then test whether adding earlier leaf images, temperature, and relative humidity improves on that baseline across growing seasons. Keep pathogen classification open until there are verified positive and negative labels and enough sequences to evaluate each class.
