# ETH Dataset Audit — S01

**Project:** Context-Aware Edge AIoT Plant Pathology: Fusing Morphological Vision with Microclimatic Environmental Dynamics
**Audit date:** 2026-10-18
**Last updated:** 2026-12-10
**Status:** S01 conditionally closed per supervisor with limited local metadata and one aligned sample; separately, one 2023 raw sequence (`ESWW0070020_1`) completed through tracking on Google Colab (Option A) across two checkpointed runs (no department server is currently available; the 50-sequence pilot is planned on self-sourced computing resources, while full-dataset processing remains open); weather timestamps handled on the UTC working basis with start-labelled hours (`data/weather.py` verified at 12,073 UTC rows; physical station clock provenance still unconfirmed); K2 pathogen-count condition unresolved; K3 remains not met on the current local machine.

**Author correspondence updates (2026-12-01 and 2026-12-03).** These updates use two replies from Jonas Anderegg under the subject `"AW: Question About Timezone in ETH Wheat Leaf Dataset Weather Metadata"`: (1) received 2026-12-01 at 03:01:44 Vietnam time (2026-11-30 at 20:01:44 UTC), confirming fixed `UTC+02:00` image timestamps, alignment-failure exclusions, plot-level treatments, and single-maintainer status; and (2) received 2026-12-03 at 14:14:44 Vietnam time (2026-12-03 at 07:14:44 UTC), confirming weather is logged each minute and hourly aggregates are labelled at the beginning of the averaging interval, not the end. Original emails remain in the research correspondence. See the [2 December decision log entry](decision_log.md#2026-12-02-author-reply-on-missing-series-and-timestamps) and the [3 December decision log entry](decision_log.md#2026-12-03-start-labelled-weather-hours-and-pre-pr-documentation-updates).

## 1. Scope and download decision

The full ETH dataset was **not** downloaded locally. The local `datasets/eth/` directory contains 39 files totalling approximately **0.187 GB** at the time of measurement. On 2026-12-03, `shutil.disk_usage` measured **26,269,990,912 bytes (~26.27 GB)** free on the `C:` drive (a fluctuating local snapshot; the earlier ~2.23 GB figure is historical). Online inventory previously observed in the ETH repository showed approximately 223.9 GB under `raw/`, 88.4 GB under `processed/reg/`, and 63.3 GB under `processed/ts/` (remote folder-size listings, not local usage).

**Current local working scope:** retain metadata CSVs and RDS tables plus one selectively available aligned image/mask sample (`ESWW0070020_1`) for smoke testing. Separately, a single-sequence raw pipeline test (`ESWW0070020_1`) was completed on Google Colab under Option A (see Section 4 and [k3_execution_report.md](k3_execution_report.md)). Because no department server is currently available, the planned 50-sequence pilot will rely on self-sourced computing resources (see [k3_run_plan.md](k3_run_plan.md) for the earlier local preflight notes). Full raw-data downloads and full-dataset processing remain open.

In his 1 December reply, Jonas identified himself as the dataset's only maintainer and stated that the deposited version had received no updates since publication.

## 2. Locally inspected data

### Metadata CSVs

- `meta/experimental_design.csv`: 544 rows × 16 columns; includes `plot_UID`, `treatment`, `genotype_name`, `harvest_year`, `fungicide_treatment`, and `inoculation_treatment`. It has treatment/genotype/year metadata but no direct pathogen-label column.
- `meta/heading_date.csv`: 336 rows × 2 columns; 336 unique `plot_UID`; 19 missing heading-date values in the earlier inspection.
- `meta/weather_covariates.csv`: 12,073 rows × 3 columns (`timestamp`, `mean_tmp`, `mean_rh`) spanning 2022-11-08 15:00 to 2024-07-19 14:00 (11,570 explicit-time rows plus 503 date-only midnight rows). The earlier legacy loader read only the 11,570 explicit-time rows; `data/weather.py` now returns all 12,073 UTC start-labelled hourly records (`(12073, 3)`, missing T/RH: `0 / 0`, rejecting malformed, off-hour, or duplicate UTC timestamps) while leaving the original CSV unchanged. Section 7 documents the UTC working basis, start-of-interval labelling, reconciliation scope, and recorded source discrepancies.

### RDS tables

- `data_leaf.rds`: 11,768 rows × 25 variables; 1,029 unique `leaf_UID`; 11,768 unique `file_id` values. The index uses `leaf_UID` as `sequence_id`.
- `data_lesions.rds`: 209,892 rows × 39 variables; 1,024 unique `leaf_UID`, 60,207 unique `lesion_UID`, and 9,741 unique `file_id` values. Many lesion morphology/density fields are missing for some rows. No direct categorical pathogen/disease-label column was found in the inspected schema.
- The 2023 and 2024 copies of the leaf and lesion RDS files were previously compared in R and `identical(...)` returned `TRUE`; this establishes that the loaded R objects match, but should not be described as a byte-level comparison unless file hashes were compared. Do not concatenate these copies without evidence that they are distinct data partitions.

## 3. Index and local image/mask verification

Latest module checks (verified 2026-12-04 on the working tree):

```powershell
python -B -m data.eth_index
python -B -m data.weather
```

Observed results:

- Index shape (`data.eth_index`): **11,768 rows × 28 columns**. The two added columns, `date_time_raw` and `date_time_utc`, preserve the original RDS timestamp and store the image time converted to UTC.
- Unique sequences: **1,029**.
- Unique indexed image paths / `file_id` rows: **11,768**. These are index references, **not** evidence that 11,768 image files are physically present locally.
- Local aligned JPGs found by index: **14 / 11,768**.
- Local piecewise masks found by index: **14 / 11,768** (`severity` and `pathogens` remain missing intentionally).
- Weather loader (`data.weather`): **(12,073, 3)** with UTC-aware start-labelled hourly timestamps; missing `T` / `RH`: **0 / 0**.

For sample `ESWW0070020_1`, 14 crop JPGs and 14 PNG masks were present; all 14 basenames matched, with no unmatched files on either side in this sample. First inspected image size: 8192 × 2048; first inspected mask size: 4999 × 791.

Current verified test runs (2026-12-04 working tree):

```powershell
python -B -m pytest -q -p no:cacheprovider
```

- Local system environment (Windows PowerShell, Python 3.14.6, local ETH metadata present): **30 passed in 6.50s**.
- Fresh isolated `.venv` (`Python 3.14.6`; `pip install -r requirements.txt` succeeded; `pip check`: `No broken requirements found`): **30 passed in 4.23s** with local ETH metadata present.
- Fresh isolated `.venv` on a source-only snapshot (`data/` and `tests/` copied unchanged without `datasets/`; not a fresh Git clone): **26 passed, 4 skipped in 2.24s** (3 index tests require local RDS/design; 1 loader test requires local weather CSV; 0 failed, 0 deselected).
- Earlier dated run (2026-12-03, prior to the weather-loader and test updates): **20 passed in 3.75s**.

## 4. Author toolkit smoke test and full pipeline feasibility

Author repository: <https://github.com/and-jonas/sympathique-wheat>

The SYMPATHIQUE `LeafDataset` loader (`DatasetTools/LeafImageSeries.py`) was tested on `ESWW0070020_1`.

- Images loaded: 14.
- Masks loaded: 14/14.
- Result: `TOOLKIT_SMOKE=PASS`, exit code 0.

This verifies that the toolkit loader can read the sample images and masks. It does **not** verify the entire alignment, detection, segmentation, or lesion-tracking pipeline.

A recursive search under the cloned repository found no `.ipynb` notebook. The repository README lists the code workflow in `01_detect.py` through `06_track.py`; its model download link is marked TODO.

The end-to-end pipeline was **not run** because required inputs are missing in the cloned toolkit folder and local machine:

- `01_detect.py` expects `raw/2023`, `raw/2024`, and `models/best.pt`; the raw folders and model file were not present. The test environment also lacks `ultralytics`.
- `02_crop.py` and `03_align_img.py` depend on raw images and generated labels/outputs.
- `04_predict.py` imports the `leaf` package (`leaf-toolkit`), which is not installed in the smoke-test environment; the required `processed/` input tree was not present in the toolkit clone.
- `05_align_msk.py` requires segmentation/detection predictions and registration outputs.
- `06_track.py` expects aligned masks, registered result images, and keypoints under an `Output/` structure that was not present in the toolkit clone.

On the current local machine, full environment installation and full-dataset execution remain deferred until storage, model weights, and raw inputs are available; locally, the smoke test is the completed toolkit check and the full pipeline remains **blocked**, not passed. See [k3_run_plan.md](k3_run_plan.md) for the historical 2026-12-04 preflight plan and local path/dependency blockers.

**Colab single-sequence raw pipeline test (2026-12-09).** On Google Colab (`Tesla T4`, `15,360 MiB` VRAM), 14 raw images of `ESWW0070020_1` were processed through the five applicable 2023 stages (`02_crop` is skipped for 2023) via an external runner with runtime compatibility adapters and crop/distance fixes (original author files untouched). Stages `01_detect`, `03_align_img`, `04_predict`, and `05_align_msk` finished in `20261209T153150502617Z_cropfix` (`1,552.78 s`); `06_track` finished in `20261209T164557842324Z_retry06_distance` (`210.31 s`) using verified outputs from the source run. The run generated 14 leaf-data files and 10 lesion-data files (10 frames with `>=1` detected lesion), passed final validation, and verified checksums across 256 files. Full telemetry, corrections, and archive checksums are in [k3_execution_report.md](k3_execution_report.md).

## 5. Sequence-count discrepancy

The paper reports **1,032 image sequences and 12,520 RGB images**. Current local derived counts are **1,029 unique `leaf_UID` sequences** and 11,768 rows/unique `file_id` values in the leaf RDS index. Remote directory inventories previously observed 1,029 folders under `processed/ts/` and 1,031 under `processed/reg/`. Separately, the lesion-growth study (A2, Anderegg et al., <https://doi.org/10.1094/PHYTO-05-25-0187-R>) analyzed a selected subset of **392 STB leaves**; no manifest establishes the exact subset mapping across the 392 A2 leaves, the 1,032 imaged sequences, the 1,031 registered folders, and the 1,029 local RDS `leaf_UID` sequences.

Jonas explained that failed image alignment leaves no output in `processed/ts`, no tracked lesions and no entries in `data_leaf.rds` for the affected series. The reply gives no missing-series IDs or manifest, so the counts of 1,032, 1,031 and 1,029 still need reconciliation by identifier. The difference between 12,520 published RGB images and 11,768 RDS image records also remains unreconciled.

Jonas suggested interpreting the missing series as missing at random. This is his interpretation of the alignment failures. The project has not tested the missingness mechanism.

The four singleton groups listed in Section 7 are present in `data_leaf.rds`. Each has one timestamp and is excluded from interval coverage for that reason. The email does not identify them as the missing series.

## 6. Symptom markers, treatments, and pathogen-label limitation

The index currently leaves `severity` and `pathogens` missing intentionally because an authoritative sequence-level label mapping has not been verified.

At the observation level (11,768 leaf rows), `n_pycn` and `n_rust` had no missing values; positive observations were 8,988 and 9,996 respectively. Aggregated to 1,029 sequences using the maximum marker value per sequence:

- `n_pycn > 0`: 1,022 sequences.
- `n_rust > 0`: 1,022 sequences.
- Both markers positive: 1,021 sequences.
- Neither marker positive: 6 sequences (derived from these counts).

These are **symptom-marker indicators**, not validated pathogen labels. The lesion RDS schema contains features such as `n_pycn`, `pycn_density_lesion`, and `rust_density_lesion`, but no direct categorical pathogen field.

After joining one row per sequence to `experimental_design.csv`, treatment groups were:

| Local `inoculation_treatment` value | Sequences | Pycn marker positive | Rust marker positive |
|---|---:|---:|---:|
| `Inoculation` | 258 | 257 | 257 |
| `Inoculation1` | 584 | 578 | 578 |
| `No_Inoculation` | 187 | 187 | 187 |
| **Total** | **1,029** | **1,022** | **1,022** |

The local CSV treatment labels are not themselves pathogen diagnoses. The paper describes the experimental design in terms of combinations of inoculation and fungicide treatment and also reports natural infection and mixed infections. Therefore, the K2 requirement of at least 100 sequences **per pathogen** cannot yet be certified from these treatment and marker counts.

Jonas confirmed that treatments were applied to whole experimental plots, covering all leaves and images from each plot, with plot identifiers of the form `ESWW00XXXXX`. He referred to the [treatment and isolate paper](https://doi.org/10.34133/plantphenomics.0053) for the fungicide and inoculation-time combinations. Note the experimental difference between those two sources: `plantphenomics.0053` describes field trials in **2021–2022** inoculated with a **6-strain** mixture in the first inoculation and a **9-strain** mixture in the second inoculation, whereas the **ETH 2023–2024** dataset paper (A1) and lesion-growth study (A2) report a **10-strain** mixture. The reply did not include a file with verified pathogen labels for individual leaves or sequences. Per-leaf or per-sequence pathogen ground truth cannot be inferred from plot treatment assignments or automated symptom markers; see the proposed annotation protocol in [label_definition.md](label_definition.md).

The Methods section of the [ETH dataset paper](https://doi.org/10.1038/s41597-026-06567-y) defines the four plot treatments for the 2023 and 2024 harvests. The table matches those definitions to the `trt` and `inoculation_treatment` fields in `experimental_design.csv`. Counts are distinct `leaf_UID` values from `data_leaf.rds`, grouped by harvest year and treatment after joining on `plot_UID`.

| `trt` | `inoculation_treatment` | Plot treatment | 2023 sequences | 2024 sequences | Total |
|---|---|---|---:|---:|---:|
| `FI2` | `Inoculation` | Fungicide, then late inoculation | 100 | 158 | 258 |
| `0FI1` | `Inoculation1` | Early inoculation without fungicide | 217 | 367 | 584 |
| `F0I` | `No_Inoculation` | Fungicide without artificial inoculation | 30 | 89 | 119 |
| `0F0I` | `No_Inoculation` | Untreated control | 38 | 30 | 68 |
| **Total** | | | **385** | **644** | **1,029** |

All 11,768 image records matched exactly one design plot. The separate `treatment` field uses different codes. All 108 plots with `treatment = 0F0I` had `trt = 0FI1`. In 2024, the 104 plots with `treatment = 0` comprised 22 with `trt = 0FI1` and 82 with `trt = 0F0I`. The meaning of `treatment` in these cases still needs clarification.

A grouped summary by overall / season / genotype was exported locally to `docs/sequence_counts_by_group.csv`. Its disease columns are marker counts, not pathogen-class counts. Sequence totals by season are 385 (2023) and 644 (2024), summing to 1,029. The marker columns are not authoritative disease classes.

## 7. Weather coverage from the published hourly covariates

**Coverage method (2026-11-23, clarified 2026-12-03).** The leaf table, `datasets/eth/processed/res/dataset_2023/data_leaf.rds`, contains 11,768 image records and 1,029 distinct `leaf_UID` values across 2023 and 2024. The weather series comes from `datasets/eth/meta/weather_covariates.csv` (columns `timestamp`, `mean_tmp` and `mean_rh`). Group camera times by `leaf_UID`. For leaves with at least two distinct times, the original metric counts whole UTC hour labels from `ceil(first)` through `floor(last)`, inclusive (`337,822` sequence-hour slots across 1,025 eligible sequences). Coverage is the fraction of these sequence-hour labels with both temperature and relative humidity; a shared station hour counts once for each eligible leaf. Because hourly aggregates are start-labelled (see below), the final represented interval `[floor(last), floor(last) + 1h)` may extend after the last image timestamp. As a separate check, **image-hour availability** across all individual image timestamps is **11,768 / 11,768**. No new K2 denominator has been approved, and the four singleton exclusions below remain unchanged.

To reproduce the sequence-interval weather coverage results, run `python -B -m data.weather_coverage` from the repository root with the local ETH metadata in place.

**Image time.** In the reply received on 2026-12-01 at 03:01:44 Vietnam time, the dataset author confirmed that all image timestamps use fixed `UTC+02:00`. The earlier UTC label on the image times was incorrect. The first 15 characters of each `file_id` give the camera time. In `build_index()`, `date_time` stores that time at `UTC+02:00`, `date_time_utc` stores its UTC equivalent, and `date_time_raw` preserves the original RDS value. All 11,768 filename times match the displayed RDS times. They fall in May and June, so the earlier `Europe/Zurich` rule gives the same UTC times for these observations.

**Weather time and start-of-interval labelling.** The author confirmed that date-only entries represent midnight. In his follow-up reply received on **2026-12-03 at 14:14:44 Vietnam time** (07:14:44 UTC), Jonas confirmed that weather is logged each minute and that hourly aggregates are labelled at the **beginning** of each averaging interval (`[t, t + 1h)`), not the end. His earlier 1 December reply noted no winter-to-summer clock jump in the station timestamps and suggested `UTC+00:00`, supporting the UTC working basis used here. The physical station-clock setting is still inferred as UTC rather than explicitly confirmed at hardware level, and operational release latency for real-time forecasting remains unknown. `data/weather.py` loads all 12,073 UTC start-labelled hourly records (`missing T/RH: 0/0`) while preserving `meta/weather_covariates.csv` unchanged, and `select_completed_hours()` applies the necessary completed-interval cutoff (`timestamp + 1h <= prediction_time`) without claiming operational release availability.

**Reconciliation scope.** The external archive supplied by the author (`covar_data_position_id_.zip`) contains **already-hourly** station exports for positions 72–76 with `+0000` timestamps, not 1-minute raw logs. The accompanying script `prep_meteodat.R` averages available position values at the same hourly timestamp with `NA` propagation and then forward-fills (`ffill`). Reproducing those steps matched all **12,073** published timestamp/temperature/humidity rows within `1e-9` (max absolute difference `3.91e-14` for `mean_tmp` and `4.26e-14` for `mean_rh`), including all **503** midnight rows, with **86** station hours forward-filled for both variables. This check verifies hourly export-to-published CSV aggregation; it is **not** a verification of minute-to-hour aggregation. The published CSV and leaf table are sufficient to repeat coverage calculations; repeating the export comparison also requires the external ZIP outside Git.

From the repository root, run `python -B -m data.weather_reconciliation --zip "$env:USERPROFILE/Downloads/covar_data_position_id_.zip"` (append `--include-local-sizes` only when all `ESWW0070020_1` sample files, all three metadata CSVs, and `data_leaf.rds` are present locally). See [weather_reconciliation.md](weather_reconciliation.md) for checksums, matched row counts, and sample sizes in bytes.

**Recorded source discrepancies (not an error verdict; no new email sent).** Two discrepancies across sources are recorded for traceability:
- **Logging frequency:** A2 (`10.1094/PHYTO-05-25-0187-R`) reports 10-minute weather logging, whereas Jonas's 2026-12-03 email reports 1-minute logging.
- **Sensor count vs. position IDs:** A2 reports 3 sensors in 2024, whereas the May–June 2024 exported `TmpAir`/`RhAir` files contain all four positions `73, 74, 75, 76` (2023 uses position `72`). Position IDs are not proven equivalent to distinct physical sensors.

| Calculation | Weather records used | Sequences evaluated | Covered / expected sequence-hours | Overall coverage | Sequences at or above 90% |
|---|---:|---:|---:|---:|---:|
| Earlier audit, weather times interpreted as UTC | 11,570 | 1,025 | 323,582 / 337,822 | 95.78% | 1,025 / 1,025 |
| Earlier audit, weather times interpreted as Europe/Zurich | 11,568 | 1,025 | 323,582 / 337,822 | 95.78% | 1,025 / 1,025 |
| Image and weather timestamps on the common UTC basis (hour-label availability, `ceil(first)..floor(last)`) | 12,073 | 1,025 | 337,822 / 337,822 | **100%** | 1,025 / 1,025 |

The earlier audit used the clock labels from the index and omitted the 503 date-only rows. The Europe/Zurich weather scenario also omitted two records at daylight-saving transitions. In the normalized check, including the 00:00 UTC rows accounts for the 14,240 additional covered sequence-hour slots. A station hour can contribute to multiple sequences. Separate image-hour availability is **11,768 / 11,768**.

### Four sequences outside the eligible intervals

| leaf_UID | Image records | Camera time (UTC+02:00) | Converted UTC | Reason for exclusion |
|---|---:|---|---|---|
| `ESWW0090053_1` | 1 | 2024-06-15 16:32:30 | 2024-06-15 14:32:30 | One image timestamp, so first and last coincide. |
| `ESWW0090057_4` | 1 | 2024-06-10 13:58:01 | 2024-06-10 11:58:01 | One image timestamp, so first and last coincide. |
| `ESWW0090066_3` | 1 | 2024-06-13 09:55:38 | 2024-06-13 07:55:38 | One image timestamp, so first and last coincide. |
| `ESWW0090129_8` | 1 | 2024-05-28 13:06:53 | 2024-05-28 11:06:53 | One image timestamp, so first and last coincide. |

Each of these four leaf UIDs contributes to the index total of 1,029. Each has one timestamp and therefore supplies no first-to-last interval for this coverage calculation; these four exclusions remain unchanged.

**Interpretation.** The 100% figure (`337,822 / 337,822`) describes hour-label availability of temperature and humidity in the published hourly covariates over `ceil(first)..floor(last)` (with start-labelled intervals whose final interval may extend past the last image timestamp), while image-hour availability is `11,768 / 11,768`. The published series has 86 station hours forward-filled for both variables from preceding valid values, corresponding to 687 sequence-hour slots in this check. Start-of-interval labelling is now clarified by author correspondence; physical station-clock setting (still inferred UTC), release latency, and a supported sequence-level pathogen mapping remain open for K2.

## 8. Hardware and storage feasibility (K3)

Windows-reported graphics adapters recorded during the S01 hardware check:

- AMD Radeon R5 M420: 2 GB reported memory.
- Intel HD Graphics 620: 1 GB reported memory.

Neither adapter meets the roadmap's ≥8 GB VRAM requirement. On 2026-12-03, `shutil.disk_usage` measured **26,269,990,912 bytes (~26.27 GB)** free on `C:` (a fluctuating snapshot; the earlier ~2.23 GB check is historical). Even with ~26.27 GB free, K3 is **not met on the current machine** for full-dataset processing. Small CPU-based metadata/index tasks and the one-sequence loader smoke test have succeeded. Separately, the Colab Free Option A run (`ESWW0070020_1`, 2026-12-09) received a `Tesla T4` (`15,360 MiB` VRAM; highest recorded GPU memory usage at stage boundaries: `5,767 MiB`); recorded filesystem usage at stage boundaries ranged from approximately `1.09` to `1.52 GB` (of `120.94 GB` total), and the result archive was `183,687,985 bytes`. The department currently has no server available for this project. I plan to run the 50-sequence pilot using my own computing resources. Because Colab Free does not guarantee GPU allocation across sessions and the full dataset requires ~378 GB, the feasibility of processing the full dataset remains open (see [k3_run_plan.md](k3_run_plan.md) and [k3_execution_report.md](k3_execution_report.md)).

## 9. S01 gate status

| Gate / requirement | Status | Evidence / open issue |
|---|---|---|
| `build_index()` and `count_sequences()` | Partial / sample-level verified | Index runs with 11,768 rows and 1,029 sequences; only 14 local JPGs/masks exist. |
| `load_station()` | Verified on local metadata (2026-12-04) | Loads all 12,073 UTC start-labelled hourly rows (`(12073, 3)`, missing T/RH: `0 / 0`, including 503 midnight rows) while rejecting malformed, off-hour, or duplicate UTC timestamps and preserving the original CSV. `select_completed_hours()` enforces the necessary completed-interval cutoff only. |
| Author toolkit reader on one sample | Pass | 14 images and 14 masks loaded; `TOOLKIT_SMOKE=PASS`. |
| Author's full processing pipeline | Blocked locally; single-sequence Option A completed on Colab; full dataset unrun | Locally blocked (no `raw/`, weights, or DL dependencies). On Colab Option A (`ESWW0070020_1`), `01`/`03`/`04`/`05` finished in `20261209T153150502617Z_cropfix` and `06_track` finished in `20261209T164557842324Z_retry06_distance` via an external runner with runtime adapters and crop/distance fixes (14 leaf-data files, 10 lesion-data files for lesion-bearing frames, validation passed, 256 verified files). Full dataset unrun; see [k3_execution_report.md](k3_execution_report.md). |
| K1 — ETH data + reader usable | Partial (S01 conditionally closed per supervisor) | Metadata/RDS and one-sample loader work; separately, one 2023 raw sequence (`ESWW0070020_1`) completed through tracking on Colab across two checkpointed runs. Full dataset not downloaded and full-dataset processing remains pending. |
| K2 — weather coverage ≥90% in both seasons | Met on UTC basis (station clock unconfirmed) | Original hour-label availability over `ceil(first)..floor(last)` is 100% (`337,822 / 337,822`: 139,809/139,809 across 385 sequences in 2023; 198,013/198,013 across 640 sequences in 2024; 4 singletons excluded unchanged; last start-labelled interval may extend past last image). Separate image-hour availability is `11,768 / 11,768`; no new denominator approved. Start-labelled hourly convention clarified (2026-12-03); physical station clock still inferred UTC, release latency unknown, and logging/position source discrepancies recorded. Of the 337,822 eligible sequence-hour slots, 687 (0.20%) used forward-filled canopy temperature and relative humidity. These slots corresponded to 86 distinct station hours. |
| K2 — ≥100 sequences per pathogen | Unverified / blocked | No authoritative sequence-level pathogen mapping exists in inspected metadata/RDS. Treatment groups and symptom markers cannot generate pathogen labels. A multi-label design and K2 counting rule are documented in [label_definition.md](label_definition.md); no sequence-level labels have been assigned yet. |
| K3 — ≥8 GB GPU VRAM and sufficient storage | Not met locally; single-sequence Option A executed on Colab; 50-sequence pilot planned on self-sourced compute; full-dataset feasibility open | Local Windows check: 1–2 GB VRAM (`AMD Radeon R5 M420` 2 GB; `Intel HD Graphics 620` 1 GB) and ~26.27 GB free on `C:` (2026-12-03). Colab Option A (`Tesla T4`, `15,360 MiB` VRAM, highest recorded GPU memory usage at stage boundaries `5,767 MiB`; sum of successful-stage runtimes `1,763.10 s`; recorded filesystem usage at stage boundaries `~1.09–1.52 GB`; result archive `183,687,985` B). No department server is currently available; the 50-sequence pilot is planned on self-sourced resources, and full-dataset processing feasibility remains open. |
| Literature Matrix ≥15 entries | Count check passed | 15 studies retained (`A1–A7, N1, N2, N4–N9`; `A4` replaced `N3`), with core papers (`A1–A7`) and A2 notes documented in `literature_matrix.xlsx`. Per-paper reading status (including excerpt, preprint-version, and abstract-only notes for `N1`, `N2`, and `N6`) is recorded in Row 17. |
| Published-vs-local sequence/image counts | Author explanation received; identifier reconciliation pending | Jonas attributed missing series to alignment failures without supplying excluded IDs, so the difference between published counts (1,032 sequences; 12,520 RGB images) and `data_leaf.rds` (1,029 sequences; 11,768 rows), as well as the 392-leaf A2 subset, cannot yet be mapped by ID. |

## References

- Dataset paper: Anderegg & McDonald (2026), *High-Resolution Leaf Image Sequences with Geometric Alignment for Dynamic Phenotyping of Foliar Diseases*, Scientific Data 13, 247. https://doi.org/10.1038/s41597-026-06567-y
- Author toolkit repository: https://github.com/and-jonas/sympathique-wheat
- Lesion-growth study (A2): Anderegg et al., *Phytopathology*, https://doi.org/10.1094/PHYTO-05-25-0187-R
- Isolate and field-treatment paper (2021–2022 trials): https://doi.org/10.34133/plantphenomics.0053

> **Historical record pointer:** The section below preserves the original 2026-10-18 post-commit validation snapshot verbatim for provenance. It records earlier outputs (26-column index, 11,570-row legacy weather loader, 4-test suite, and earlier pending items); see Sections 1–9 above for current status as of 2026-12-10.

## Reproducibility Record — Post-Commit Validation

**Validation snapshot:** 2026-10-18
**Validation commit:** `88f8e05cda205a0bf987cc7537614bbcccee8466`
**Environment:** Windows PowerShell
**Python version:** 3.14.6
**Dataset root:** `datasets/eth/`
**Random seed:** N/A — no randomized data split, model training, or stochastic experiment was performed.

### 1. Test Results

| Item | Recorded value |
|---|---|
| Command | `python -m pytest -q` |
| Result | 4 passed |
| Execution time | 12.90 seconds |
| Code commit | `88f8e05cda205a0bf987cc7537614bbcccee8466` |

### 2. ETH Index Results

| Item | Recorded value |
|---|---:|
| Command | `python -m data.eth_index` |
| Index shape | 11,768 rows × 26 columns |
| Unique sequences | 1,029 |
| Indexed image paths / file IDs | 11,768 |
| Locally resolved JPG images | 14 / 11,768 |
| Locally resolved PNG masks | 14 / 11,768 |
| Severity labels | Unverified; left missing |
| Pathogen labels | Unverified; left missing |

The indexed image-path count does not represent the number of image files physically available locally. Only 14 JPG images and 14 matching PNG masks were resolved in the current local sample.

### 3. Weather Loader Results

| Item | Recorded value |
|---|---|
| Command | `python -m data.weather` |
| Output shape | 11,570 rows × 3 columns |
| Output columns | `timestamp`, `T`, `RH` |
| First timestamp | 2022-11-08 15:00:00 |
| Last timestamp | 2024-07-19 14:00:00 |
| Missing temperature values | 0 |
| Missing relative humidity values | 0 |
| Daily summary rows | Excluded from the hourly dataset |
| Weather timezone | Not authoritatively verified |

### 4. Reproducibility Configuration

- Dataset root: `datasets/eth/`.
- Index command: `python -m data.eth_index`.
- Weather command: `python -m data.weather`.
- Test command: `python -m pytest -q`.
- Random seed: N/A for the recorded operations because no randomized split or model training was performed.
- Validation commit: `88f8e05cda205a0bf987cc7537614bbcccee8466`.

### Python Environment and Dependencies

| Component | Version |
|---|---|
| Operating environment | Windows PowerShell |
| Python | 3.14.6 |
| pandas | 3.0.6 |
| pyreadr | 0.5.7 |
| pytest | 9.1.1 |

**Environment note:** These are the versions observed in the local environment
during the S01 validation. They record the runtime configuration and do not
imply that all dependencies are pinned in a lockfile.

### 5. Remaining Limitations

- The local index contains 1,029 sequences and 11,768 file IDs, compared with 1,032 sequences and 12,520 RGB images reported in the publication. The discrepancy remains unresolved.
- Only a small local image/mask sample is available.
- Authoritative pathogen and severity labels remain unverified.
- Weather timezone interpretation and sequence-hour coverage require further verification.
- K3 remains unmet under the previously recorded local hardware constraints.

These validation results do not establish that all S01 Definition of Done requirements or feasibility gates have passed.
