# PLACL Cross-Season Split Plan and Manifests

## 1. Split Protocol

The split partitions the 2023 growing season by `plot_UID` into `train` and `val`, and holds out the entire 2024 growing season as `test`. All leaves from a given plot are assigned to that plot's split before forecast pair matching.

- **Grouping:** `plot_UID` (zero `plot_UID` overlap and zero `leaf_UID` overlap across splits).
- **Stratification (2023 only):** `trt` from `datasets/eth/meta/experimental_design.csv`.
- **Seed:** `42`.
- **Selection rule within each 2023 `trt` stratum:** Sort plot IDs ascending by `SHA256("42:" + plot_UID)` (tie-break by `plot_UID`), assign the first `round(n_plots / 5)` plots to `val`, and assign the remaining plots to `train`.
- **Test set:** All 58 plots (644 leaves) from 2024.

### 2023 Stratification Summary

| `trt` | Total plots | Train plots | Val plots | Train leaves | Val leaves | Validation `plot_UID`s |
|---|---:|---:|---:|---:|---:|---|
| `0F0I` | 4 | 3 | 1 | 28 | 10 | `ESWW0070138` |
| `0FI1` | 20 | 16 | 4 | 158 | 59 | `ESWW0070054`, `ESWW0070114`, `ESWW0070145`, `ESWW0070228` |
| `F0I` | 3 | 2 | 1 | 20 | 10 | `ESWW0070063` |
| `FI2` | 10 | 8 | 2 | 80 | 20 | `ESWW0070040`, `ESWW0070229` |
| **Total** | **37** | **29** | **8** | **286** | **99** | 8 plots |

## 2. Forecast Pair Matching

Forecast pair counts reuse `data.placl_pair_counts.match_forecast_pairs()` on a single copy of `data_leaf.rds` (`datasets/eth/processed/res/dataset_2023/data_leaf.rds`, SHA-256 `2769ebd43104d142490adfacccdc272982810ec4617fc51541329f8a443ab294`, identical to the 2024 copy; never concatenated).

- **Horizons:** `+24h`, `+48h`, `+72h`.
- **Tolerance:** `±6h` inclusive windows (`[18, 30]`, `[42, 54]`, `[66, 78]` hours) using exact timestamps without rounding.
- **Matching rule:** Same `leaf_UID` and same year; closest future frame within the window, breaking ties by earlier timestamp then `file_id`. Both endpoints require finite `placl` in `[0, 1]`.

## 3. Split and Pair Counts

All `1,029` leaves are retained in the manifests, including `25` leaves that yield zero valid pairs across `+24h`, `+48h`, and `+72h` (`0` in `train`, `1` in `val`, `24` in `test`). Each horizon cell reports `leaves_with_pairs / valid_pairs`.

| Split | Season | Plots | Assigned leaves | Frames | Zero-pair leaves | +24h | +48h | +72h | Total pairs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `train` | 2023 | 29 | 286 | 3,868 | 0 | 286 / 2,568 | 285 / 2,399 | 285 / 2,217 | 7,184 |
| `val` | 2023 | 8 | 99 | 1,444 | 1 | 98 / 1,008 | 98 / 884 | 98 / 829 | 2,721 |
| `test` | 2024 | 58 | 644 | 6,456 | 24 | 619 / 4,607 | 619 / 3,996 | 613 / 3,722 | 12,325 |
| **Total** | **2023–2024** | **95** | **1,029** | **11,768** | **25** | **1,003 / 8,183** | **1,002 / 7,279** | **996 / 6,768** | **22,230** |

`experimental_design.csv` SHA-256: `b0ed2c7582ea296138b62aa383eefedd7a5d9ad613a78ffb7f4adc628c513f1c`.

## 4. Leakage and Test-Lock Rules

- No `leaf_UID` and no `plot_UID` appears in more than one split.
- Every leaf keeps the same split assignment across `+24h`, `+48h`, and `+72h`.
- `train` and `val` contain 2023 records only; `test` contains 2024 records only.
- `test` (2024) is excluded from normalization fitting, feature selection, threshold/hyperparameter tuning, and early stopping.

## 5. Limitations

- Plots within 2023 share the same growing season and can share weather conditions and genotypes. The 2023 validation split measures within-season cross-plot generalization; the 2024 test split measures cross-season generalization.
- Because `round(n_plots / 5)` operates on plot counts and plot sizes vary within 2023, the resulting leaf ratio is 286 / 99 (74.3% / 25.7%).
- Pair counts reflect RDS timestamps and finite PLACL availability only; input history length, local image availability, and weather-window filtering are not yet applied.

## 6. Generated Files and Reproduction

- Code: `data/splits.py`
- Manifests: `splits/manifest.json`, `splits/train.json`, `splits/val.json`, `splits/test.json`
- Tests: `tests/test_splits.py`

Run from the repository root:

```powershell
# Generate manifests
python -B -m data.splits --data-root datasets/eth --out-dir splits --seed 42

# Run split tests (live-RDS check skips if local metadata is absent)
python -B -m pytest -q -p no:cacheprovider tests/test_splits.py
```
