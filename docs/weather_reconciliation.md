# Hourly Station Exports to Published Weather Reconciliation (S01)

## 1. Sources and Checksums

| Item | Value |
|---|---|
| Hourly station export archive (external) | `covar_data_position_id_.zip` |
| Station export archive SHA-256 | `00c3ba374c020ac3bcc9fa61cf8efe98287a0c7df6d5b50cf2c3d219d55b93b8` |
| Selected station files (positions 72-76) | `covar_data_position_id_72_year_range_2022-2024.csv`, `covar_data_position_id_73_year_range_2022-2024.csv`, `covar_data_position_id_74_year_range_2022-2024.csv`, `covar_data_position_id_75_year_range_2022-2024.csv`, `covar_data_position_id_76_year_range_2022-2024.csv` |
| Excluded station files | `covar_data_position_id_1_year_range_2022-2024.csv` |
| Published weather CSV | `weather_covariates.csv` |
| Published CSV SHA-256 | `7a1df6dfa0423856894069d3a037bd008bbf11051723ea5a075309009aa5221f` |
| Comparison tolerance | `1e-09` absolute (no relative tolerance) |

## 2. Reconciliation Summary

| Metric | Value |
|---|---:|
| Reconciliation status | **PASS** |
| UTC time span | `2022-11-08 15:00:00+00:00` to `2024-07-19 14:00:00+00:00` |
| Position-averaged hourly UTC records (positions 72-76) | 12,073 |
| Published CSV records (total) | 12,073 |
| Published explicit-time records (`YYYY-MM-DD HH:MM:SS`) | 11,570 |
| Published date-only records (`YYYY-MM-DD` -> `00:00:00 UTC`) | 503 |
| Joint timestamp / `T` / `RH` matches (all rows) | 12,073 / 12,073 |
| Joint timestamp / `T` / `RH` matches (explicit-time rows) | 11,570 / 11,570 |
| Joint timestamp / `T` / `RH` matches (date-only midnight UTC rows) | 503 / 503 |
| Unexpected station export hours (missing in published CSV) | 0 |
| Unmatched published hours (missing in station exports) | 0 |
| Value mismatches exceeding tolerance (`T` / `RH` / joint) | 0 / 0 / 0 |
| Maximum absolute difference (`mean_tmp`) | `3.91e-14` |
| Maximum absolute difference (`mean_rh`) | `4.26e-14` |
| Station hours forward-filled for both `TmpAir` and `RhAir` | 86 (including 3 at `00:00:00 UTC`) |
| Station hours remaining `NA` after forward-fill | 0 |

## 3. Reproduce the check

```powershell
python -B -m data.weather_reconciliation --zip "$env:USERPROFILE/Downloads/covar_data_position_id_.zip" --include-local-sizes
```

The external ZIP archive contains hourly station exports (already aggregated from minute-level logger observations before export); `prep_meteodat.R` averages positions 72-76 at each exact hourly timestamp and forward-fills independently, not minute-to-hour aggregation. The archive and `prep_meteodat.R` remain outside the repository, and no source rows are committed. This match supports reading the published hourly CSV on the UTC working basis and the 503 date-only rows as `00:00:00 UTC`. Per author confirmation (2026-12-03), each hourly timestamp labels the beginning of its averaging interval [t, t+1h). Physical station clock provenance and K2 remain open.

## 4. Local Sample Input Byte Inventory (`ESWW0070020_1`)

Two distinct local subsets are tracked separately; neither is a raw-data download or full pipeline run.

### November proposed aligned input package

| Component | Files | Bytes |
|---|---:|---:|
| `datasets/eth/processed/reg/ESWW0070020_1/result/piecewise/*.JPG` | 14 | 17,839,977 |
| `datasets/eth/processed/reg/ESWW0070020_1/mask_aligned/piecewise/*.png` | 14 | 176,592 |
| `datasets/eth/meta/{experimental_design,heading_date,weather_covariates}.csv` | 3 | 644,505 |
| `datasets/eth/processed/res/dataset_2023/data_leaf.rds` | 1 | 1,186,340 |
| **Total (November proposed aligned package)** | **32** | **19,847,414** |

### Actual October 18 `LeafDataset` smoke run

| Component | Files | Bytes |
|---|---:|---:|
| `datasets/eth/processed/reg/ESWW0070020_1/crop/*.JPG` | 14 | 70,097,517 |
| `datasets/eth/processed/reg/ESWW0070020_1/mask_aligned/piecewise/*.png` | 14 | 176,592 |
| **Total (October 18 `LeafDataset` smoke run)** | **28** | **70,274,109** |

Reproduce byte totals independently from the repository root:

```powershell
python -B -c "from data.weather_reconciliation import measure_local_input_packages; import json; print(json.dumps(measure_local_input_packages(), indent=2))"
```
