# Decision Log & Experiment Tracking

## [2026-10-05] Project Initialization and Sprint 1 Environment
- **Hypothesis:** The repository structure and documentation need to be standardized to support S01 implementation.
- **Experiment:** Initialize and inspect the `data/`, `docs/`, and `tests/` directories, along with project management files.
- **Result:** The repository has a structure that supports code development, testing, and documentation.
- **Action:** Use this layout for the S01 implementation.

## [2026-10-06] Reading and Extraction of Group 1 (A1, A2)
- **Hypothesis:** A1 and A2 provide foundational information about the ETH dataset and the relationship between weather and lesion development.
- **Experiment:** Read and extract information from the two papers into `docs/literature_matrix.xlsx`.
- **Result:** The literature matrix contains the initial entries for A1 and A2.
- **Action:** Retain A1 as the ETH data reference and A2 for the lesion-growth analysis.

## [2026-10-07] Inspection of ETH Metadata Structure
- **Hypothesis:** The metadata can be read and used to build an index before processing the entire image dataset.
- **Experiment:** Inspect the RDS files and the structure of the leaf/lesion metadata using R.
- **Result:** Recorded 11,768 rows of leaf metadata, 1,029 sequences, and 209,892 rows of lesion metadata.
- **Action:** Continue using the actual metadata; do not generate synthetic data.

## [2026-10-08] Metadata Consistency Check
- **Hypothesis:** The metadata copies need to be compared to avoid duplicate counting or incorrect data joins.
- **Experiment:** Compare leaf IDs, lesion IDs, and the 2023/2024 copies of `data_leaf.rds`.
- **Result:** There were 1,024 leaf IDs in the lesion metadata; 5 leaf IDs had no corresponding lesion records. The two `data_leaf.rds` copies were recorded as identical.
- **Action:** Do not concatenate the two RDS copies; retain the discrepancy for further verification.

## [2026-10-09] ETH Index Construction Using Python
- **Hypothesis:** An index can be created from the actual metadata to support subsequent processing steps.
- **Experiment:** Develop `data/eth_index.py` to read the metadata and build a DataFrame.
- **Result:** The index contained 11,768 rows, 26 columns and 1,029 sequences.
- **Action:** Retain the index. Image and mask availability and the pathogen labels still need checking.

## [2026-10-10] Weather Data Inspection
- **Hypothesis:** Weather data can provide time-dependent environmental variables for each sequence.
- **Experiment:** Inspect `meta/weather_covariates.csv` and the timestamp data.
- **Result:** The CSV contained 12,073 rows from 2022-11-08 to 2024-07-19. Of these, 11,570 displayed a time and 503 displayed only a date.
- **Action:** Keep the data; verify the time zone and how rows containing only dates are handled.

## [2026-10-11] Preliminary Weather Coverage Assessment
- **Hypothesis:** Weather data may achieve the 90% coverage threshold specified in the roadmap.
- **Experiment:** Assess coverage across eligible sequences based on the recorded analysis.
- **Result:** Preliminary coverage was 95.78% for 1,025 sequences. Four sequences were excluded.
- **Action:** Do not conclude that K2 has passed yet; continue checking the denominator, timestamps, and label conditions.

## [2026-10-12] Scientific Database Review
- **Hypothesis:** The scope of research related to leaf diseases, multimodal fusion, and microclimate needs to be assessed preliminarily.
- **Query:** `("plant disease" OR "foliar pathology") AND ("multimodal" OR "microclimate" OR "sensor fusion") AND ("deep learning" OR "time series")`
- **Experiment:** Run the query on IEEE Xplore, Google Scholar, and Semantic Scholar.
- **Result:**
  - IEEE Xplore: 107 results.
  - Google Scholar: approximately 10,700 results.
  - Semantic Scholar: 72 results.
- **Action:** Keep the search strategy; continue screening for relevant papers.

## [2026-10-13] Data Pipeline Development and Testing
- **Hypothesis:** The pipeline must be able to generate an index from the actual metadata without using synthetic fallback data.
- **Experiment:** Complete and inspect the indexing module and related data-reading components.
- **Result:** The repository contains `data/eth_index.py` and `data/weather.py`; previous test results were recorded as 4 tests passed.
- **Action:** Keep the existing code; rerun the tests before finalizing the repository.

## [2026-10-14] Inventory and Resource Constraint Assessment
- **Hypothesis:** Storage capacity and GPU resources may limit the ability to process the entire ETH dataset.
- **Experiment:** Compare the dataset inventory information and machine specifications recorded in the audit.
- **Result:** The audit recorded approximately 0.187 GB of local ETH data, approximately 2.23 GB of free space on the C: drive at the time of inspection, and GPUs that did not meet the 8 GB VRAM threshold.
- **Action:** Keep the metadata-based and small-sample processing approach; do not download the entire dataset onto a drive with insufficient space.

## [2026-10-15] Literature Matrix Review
- **Hypothesis:** The Literature Matrix needs to meet the minimum scope for S01 and clearly distinguish verified information from information that remains incomplete.
- **Experiment:** Review the workbook and the information fields of the collected research papers.
- **Result:** The S01 matrix contains 15 papers. Full-text checks remain incomplete for some entries.
- **Action:** Keep the 15-paper scope; do not treat information from abstracts as findings verified against the full text.

## [2026-10-16] Review of S01 Deliverables
- **Hypothesis:** The audit documents, sequence statistics, and decision log need to be consistent with the code results.
- **Experiment:** Inspect `docs/dataset_audit.md`, `docs/sequence_counts_by_group.csv`, and `docs/decision_log.md`.
- **Result:** All three files were present. The sequence counts in the CSV still needed comparison with a fresh index run.
- **Action:** Keep the deliverables; verify consistency before committing.

## [2026-10-17] Feasibility Gate Assessment
- **Hypothesis:** S01 can only be confirmed as complete when sufficient evidence is available for each gate.
- **Experiment:** Compare the metadata, weather coverage, disease labels, and hardware results against the K1–K3 criteria.
- **Result:** K1 was not fully confirmed due to insufficient evidence covering all images/masks; K2 could not yet be concluded to have passed; K3 had not been met on the recorded machine configuration.
- **Action:** Keep the blockers documented in the audit; do not mark all of K1-K3 as PASS.

## [2026-10-18] SYMPATHIQUE Smoke Test
- **Hypothesis:** A small sample of images and masks can be used to test the toolkit's data-loading capability.
- **Experiment:** Test the SYMPATHIQUE `LeafDataset` loader with the 14 image–mask pairs from `ESWW0070020_1`.
- **Result:** The loader read all 14 pairs. The full processing pipeline remained untested. See [dataset audit, section 4](dataset_audit.md#4-author-toolkit-smoke-test-and-full-pipeline-feasibility).
- **Action:** Keep the smoke-test result; document the limitations and missing dependencies.

## [2026-10-18] S01 Final Review and Closeout Decision

- **Hypothesis:** S01 can be closed only when its deliverables have been reviewed and the feasibility gates have sufficient supporting evidence or an explicitly accepted fallback plan.
- **Experiment:** Review the ETH metadata and index, weather analysis, Literature Matrix, SYMPATHIQUE smoke test, test results, dataset audit, sequence statistics, repository status, and Definition of Done checklist.
- **Result:** The core implementation and preliminary validation activities were completed, but S01 did not meet all closeout requirements. K1 remained partially verified because the local dataset counts differed from the published counts and only a small subset of image/mask paths was locally resolved. K2 remained unverified because authoritative weather-timezone information and disease labels were unresolved. K3 was not achieved on the previously recorded hardware configuration, and the fallback plan required explicit confirmation. The SYMPATHIQUE test verified sample loading only, not the full end-to-end pipeline.
- **Action:** Record S01 as `PARTIALLY COMPLETE / BLOCKED`. Preserve the verified results, document the unresolved items, and complete the required validation and repository checks before declaring S01 fully closed. Do not mark K1–K3 as PASS without sufficient evidence or an explicitly accepted alternative where permitted by the roadmap.

## [2026-10-18] Post-Commit Validation and Experiment Provenance

- **Hypothesis:** The S01 implementation and data-checking results must be traceable to a specific code revision and execution configuration.
- **Experiment:** After committing the S01 deliverables, run `python -m pytest -q`, `python -m data.eth_index`, and `python -m data.weather` in the project environment.
- **Configuration:** Windows PowerShell; Python 3.14.6; pandas 3.0.6; pyreadr 0.5.7; pytest 9.1.1; dataset root `datasets/eth/`; default command parameters.
- **Result:**
  - Tests: 4 passed in 12.90 seconds.
  - ETH index: 11,768 rows × 26 columns; 1,029 unique sequences; 11,768 indexed image paths/file IDs.
  - Local image/mask availability: 14 JPG images and 14 PNG masks resolved.
  - Weather loader: 11,570 hourly rows × 3 columns (`timestamp`, `T`, `RH`); no missing T or RH values in the returned data.
- **Random Seed:** N/A. No randomized data split, model training, or stochastic experiment was performed in these recorded runs.
- **Validation Commit:** `88f8e05cda205a0bf987cc7537614bbcccee8466`.
- **Decision:** Accept these outputs as recorded evidence that the current index, weather loader, and four-test suite executed successfully. Do not interpret these results as proof that all S01 feasibility gates passed.
- **Remaining Issues:** The published-versus-local dataset count discrepancy remains unresolved; authoritative pathogen/severity labels and weather timezone remain unverified; K3 remains unmet under the previously recorded hardware constraints.
- **Action:** Keep the validation record. Continue resolving the outstanding evidence requirements before declaring S01 fully closed.

## [2026-11-25] S01 Follow-up on Weather Coverage

The inputs for weather coverage were the camera times in `file_id` and the sequence IDs in `datasets/eth/processed/res/dataset_2023/data_leaf.rds`, together with the hourly temperatures and relative humidities in `datasets/eth/meta/weather_covariates.csv`. The RDS contains both seasons. [Dataset audit, section 7](dataset_audit.md#7-weather-coverage-from-the-published-hourly-covariates) gives the time conversion and counting rule.

The earlier 95.78% result covered 323,582 of 337,822 sequence-hours. On the common UTC basis, the published CSV covers all 337,822 eligible sequence-hours across 1,025 sequences. Coverage is 139,809 / 139,809 across 385 sequences in 2023 and 198,013 / 198,013 across 640 sequences in 2024.

This entry updates the interpretations recorded on 2026-10-10 and 2026-10-11. The 503 date-only rows represent 00:00 UTC in the coverage check. Each of `ESWW0090053_1`, `ESWW0090057_4`, `ESWW0090066_3`, and `ESWW0090129_8` has one image with a valid timestamp. These four 2024 sequences count toward the index total of 1,029 and have no first-to-last interval for the coverage calculation.

The weather record coverage threshold is met on the stated UTC basis. Confirmation of the station clock and interval labels remains pending. K2 still requires an authoritative mapping and counts by pathogen.

## [2026-11-26] How I selected the 15 studies in the S01 literature matrix

**October search.** The 12 October query returned 107 results in IEEE Xplore, about 10,700 in Google Scholar and 72 in Semantic Scholar. These counts can overlap across services.

**Selection.** Beyond the roadmap, I looked for papers mainly on Google Scholar, IEEE Xplore and ScienceDirect. I used AI to help screen them for relevance and prepare the source notes. The October log does not give the discovery platform for each paper or the number excluded at each step.

**Scope.** The matrix has 15 papers: A1–A7 from the roadmap and eight additional studies (N1, N2, and N4–N9). At first it had six core papers (the five listed for S01 plus A3 for SYMPATHIQUE) and nine additional studies, then A4 replaced N3 after review. A2’s preprint and journal article count once. The table below lists why each paper is kept.

**Inclusion.** I retained studies and reviews with a verifiable source and a clear role in S01. The retained papers explain the ETH dataset or leaf-symptom measurement, examine image–environment fusion, provide a method for comparison, or inform sensing, system design, or deployment. Studies on other crops qualified when they offered a relevant comparison. For papers using environmental context, I recorded how that context was obtained and linked to the images, including measurements at the photographed plant, shared canopy or site measurements, separate weather records, and descriptors assigned by disease class.

**Exclusion.** Records were excluded from the matrix if their publication details could not be verified, if they duplicated an already included study, or if their relevance to crop disease assessment and S01 could not be established.

| Matrix ID | Why this study belongs in my S01 review |
|---|---|
| A1 | ETH data descriptor. Defines the image sequence, associated metadata and alignment checks. |
| A2 | Field analysis of lesion growth. Relates lesion measurements and environmental features to quantitative resistance. |
| A3 | SYMPATHIQUE method. Validates spatial alignment and follows visible symptoms on individual wheat leaves. |
| A5 | Tomato decision-level fusion comparator. Separates the image classification task from the weather-based severity task. |
| A6 | Feature-level fusion comparator. Tests image, symptom text and class-associated environmental context. |
| A7 | Systematic review. Organizes fusion and forecasting methods and documents limitations of cross-study comparisons. |
| N1 | Mango image classifier intended for mobile devices. Provides a reference for deployment constraints. |
| N2 | Tomato field-image object detection. Provides a comparator for locating disease symptoms under field conditions. |
| A4 | Zenkl et al. quantify visible symptoms on field-grown wheat leaves from RGB images. This provides an image-only comparator for symptom segmentation and severity estimation. A4 replaced N3 after review. |
| N4 | Mungbean field-image classifier. Provides a single-modality disease classification baseline. |
| N5 | Review of IoT and UAV systems in wheat. Provides a sensing and system-design comparison. |
| N6 | Spatial-temporal disease prediction using ConvLSTM and graph modelling. The recorded abstract supports the method comparison. |
| N7 | Environmental time series for disease/pest risk. Provides a weather-only comparator and an external-facility test. |
| N8 | Wheat severity estimated from weather. Provides a weather-only severity comparator with weekly field observations. |
| N9 | Wheat severity estimated from UAV multispectral images. Provides a plot-level imaging comparator. |

**Reading status.** Rows 16–17 of the [literature matrix](literature_matrix.xlsx) list the source links and sections for A1–A7 and the limitations of N7–N9. I reread the six initial core papers (A1, A2, A3, A5, A6, and A7), added A4 with its cited sections in row 17, and updated the matrix. I used AI to help cross-check the sections, tables, and figures against the original papers.

**Implications for my project.** The Methods section of A5 describes six weather attributes reshaped into six input steps. The Results text accompanying Table 8 describes seven-day meteorological sequences. In ETH, the steps represent measurement times. A2 uses weather measured during the lesion-growth interval. A forecast issued at the start of the interval can use only observations or forecasts available by that time.

## [2026-11-30] Weather station comparison and sample sizes

- **Hypothesis:** The five station exports reproduce the published hourly temperature and humidity values.
- **Experiment:** Applied the steps in `prep_meteodat.R` to positions 72–76 and compared the results with `weather_covariates.csv` by UTC timestamp. The [comparison table](weather_reconciliation.md) includes the command, source checksums and byte counts.
- **Result:** All 12,073 timestamp, temperature and humidity records matched within `1e-9`, including 503 date-only entries at midnight UTC. Both weather values were carried forward for 86 hours, including three midnights. The proposed November package totals 19,847,414 bytes. The October loader used 70,274,109 bytes of images and masks.
- **Action:** Use UTC to align the two files. Keep the station clock setting and the start or end of the averaging interval open pending confirmation from the station maintainer.

## [2026-12-02] Author reply on missing series and timestamps

**Source.** Jonas Anderegg's email, "AW: Question About Timezone in ETH Wheat Leaf Dataset Weather Metadata", received on 2026-12-01 at 03:01:44 Vietnam time. The original is retained in the research correspondence.

- **Hypothesis:** The author's reply can clarify the missing-series counts and the time conventions used to align images with weather.
- **Experiment:** Compared the reply with the recorded counts, the time conversion in `data/eth_index.py` and `data/weather_coverage.py`, and the open issues in the dataset audit.
- **Result:**
  - Jonas attributed missing series to failed image alignment, leaving no `processed/ts` output, tracked lesions or `data_leaf.rds` entries for those series. He supplied no missing IDs. His suggested missing-at-random interpretation has not been tested in this project. The four singleton groups in the coverage audit are present in the RDS and remain a separate issue.
  - He confirmed that all image timestamps use UTC+02:00. The shared parser now uses that fixed offset. All 11,768 observed image times fall in May and June, so their UTC values match the earlier `Europe/Zurich` conversion.
  - He reported no seasonal clock switch in the station timestamps and said they suggest UTC+00:00. The physical station-clock setting remains unconfirmed. He had no answer about hourly integration, so interval start/end is unresolved. The earlier evidence for the 503 date-only entries at midnight UTC remains documented in audit Section 7.
  - He confirmed plot-level treatments using `ESWW00XXXXX` identifiers and referred to the [treatment and isolate paper](https://doi.org/10.34133/plantphenomics.0053). The reply supplies no mapping of the CSV treatment codes or verified pathogen labels for individual leaves or sequences.
  - He identified himself as the only dataset maintainer and reported no updates since publication. He also recommended the [lesion-growth study](https://doi.org/10.1094/PHYTO-05-25-0187-R).
- **Action:** Record these clarifications in the dataset audit. Reconcile missing sequence and image IDs when a manifest is available, check the treatment-code mapping against the cited source, and retain the open station-clock and hourly-interval questions. Authoritative pathogen labels and severity Grade 1–4 remain unresolved, and K2 is not closed by this reply.

## [2026-12-02] Plot treatment codes in the ETH leaf index

Compared the four treatment definitions in the dataset paper with the local design CSV. Joining the leaf records to the design by `plot_UID` matched all 11,768 records once. The [treatment table in Section 6](dataset_audit.md#6-symptom-markers-treatments-and-pathogen-label-limitation) gives the counts for 385 sequences in 2023 and 644 in 2024.

The `trt` field is used to describe the treatment assigned to each plot. K2 still requires evidence of pathogen identity at the sequence level.

## [2026-12-03] Start-labelled weather hours and pre-PR documentation updates

**Source.** Follow-up email from Jonas Anderegg, "AW: Question About Timezone in ETH Wheat Leaf Dataset Weather Metadata", received on 2026-12-03 at 14:14:44 Vietnam time (2026-12-03 at 07:14:44 UTC), together with local repository checks and literature/protocol review.

- **Hypothesis:** Author clarification on hourly weather aggregation and pre-PR documentation updates can resolve the hourly interval-labelling ambiguity, record source discrepancies cleanly, and align documentation ahead of code/test verification without overstating K1–K3 readiness.
- **Experiment:**
  - Reviewed the 2026-12-03 reply alongside the 2026-12-01 reply (`UTC+02:00` image timestamps), the published `weather_covariates.csv`, the external hourly station exports (`covar_data_position_id_.zip`) and `prep_meteodat.R`, and A2 (`10.1094/PHYTO-05-25-0187-R`).
  - Measured free space on `C:` on 2026-12-03 with `shutil.disk_usage`; reviewed toolkit scripts (`01_detect.py`–`06_track.py` at commit `d580937d47a0083e177c0f9aa3effe22638ee139`) and dependency requirements for an unexecuted K3 preflight plan.
  - Drafted updates to `docs/dataset_audit.md` (preserving the 2026-10-18 Post-Commit Validation record verbatim), `docs/label_definition.md`, `README.md`, `requirements.txt`, and `docs/k3_run_plan.md`.
- **Result:**
  - **Weather timestamp convention:** Jonas confirmed weather is logged each minute and hourly aggregates are labelled at the **beginning** of the averaging interval (`[t, t + 1h)`), not the end. Physical station-clock setting remains inferred as UTC, and operational release latency remains unknown.
  - **Loader and coverage metrics:** The current code phase updates `data/weather.py` to load all 12,073 UTC start-labelled hourly records while preserving `meta/weather_covariates.csv` (final test verification pending). Original coverage `337,822 / 337,822` (100% across 1,025 sequences) represents hour-label availability over `ceil(first)..floor(last)` inclusive; with start-labelled hours, the last represented interval may extend after the last image timestamp. Separate image-hour availability is `11,768 / 11,768`. No new K2 denominator is approved, and the 4 singleton exclusions remain unchanged.
  - **Reconciliation scope:** The external ZIP holds already-hourly station exports; `prep_meteodat.R` averages position values at the same timestamp with `NA` propagation and forward-fills (`ffill`). All 12,073 joint matches (including 503 midnight rows) hold within `1e-9`, with 86 hours forward-filled for both variables. This verifies hourly export-to-CSV aggregation, not minute-to-hour aggregation. Script/report updates in `docs/weather_reconciliation.md` are tracked separately.
  - **Source discrepancies (no error verdict; no new email sent):** A2 reports 10-minute logging and 3 sensors in 2024, whereas the 2026-12-03 email reports 1-minute logging and May–June 2024 exported `TmpAir`/`RhAir` files include positions `73, 74, 75, 76` (2023 uses position `72`). Position IDs are not proven equivalent to distinct physical sensors.
  - **Dataset and label clarifications:** Recorded the distinction between A2's 392 selected STB leaves, 1,032 published imaged sequences, and 1,029 local RDS sequences (no subset manifest), and between `plantphenomics.0053` 2021–2022 trials (6-strain first / 9-strain second inoculation) and ETH 2023–2024 / A2 (10-strain mixture). Added the A2 2022–2023 reference assessment (Materials & Methods pp. 92–93, separate from Anderegg et al., 2019) and a **proposed** per-`leaf_UID` multi-label pathogen annotation protocol and K2 counting rule to `docs/label_definition.md` for supervisor review. No pathogen labels were created; primary severity metric and Grade 1–4 thresholds remain `PENDING`.
  - **Hardware, storage, and K3 preflight:** `C:` free space measured `26,269,990,912` bytes (~26.27 GB, fluctuating snapshot; earlier ~2.23 GB is historical); local GPUs remain as recorded in the S01 hardware check (AMD Radeon R5 M420, 2 GB; Intel HD Graphics 620, 1 GB; below the 8 GB VRAM threshold). Local scope remains limited metadata/sample work with full runs pending. Documented an unexecuted preflight plan in `docs/k3_run_plan.md` covering missing weights (`models/best.pt` and `leaf-toolkit` `symptoms_seg`/`symptoms_det` `tracking_latest`), script path/year mismatches (`01_detect.py`–`06_track.py`), Python 3.10.13 vs. `>=3.12` compatibility, and unapproved school-machine Option B.
  - **Literature scope:** Matrix remains 15 entries (`A1–A7, N1, N2, N4–N9`), with A2 caveats already in the Excel workbook (untouched); `N1` has limited full-text review, `N2` has an unreconciled version difference, and `N6` is abstract-only.
- **Action:** Keep K1 partial, K2 partially verified, and K3 not met. Wait for final code/test verification of the weather loader and reconciliation report updates, seek supervisor approval on the proposed multi-label pathogen protocol and K2 `>= 100` rule, and do not download raw datasets or run full-pipeline experiments until K3 preflight blockers and compute approval are resolved.

## [2026-12-04] Pre-PR Working-Tree Verification and Documentation Finalization

**Scope note:** Working-tree validation prior to PR commit (no commit hash recorded yet).

- **Hypothesis:** The updated weather loader, completed-hour filter, coverage and reconciliation scripts, and test suite install cleanly in a fresh Python 3.14.6 virtual environment, reproduce all recorded S01 metrics, and skip real-metadata tests only when local CSV/RDS inputs are absent.
- **Experiment:** Ran independent verification checks on the working tree under Windows PowerShell (`Python 3.14.6`):
  - Created a fresh isolated `.venv`, ran `python -m pip install -r requirements.txt` (direct pins: `numpy==2.5.4`, `pandas==3.0.6`, `pyreadr==0.5.7`, `pytest==9.1.1`; not a full transitive lockfile) and `python -m pip check`.
  - Ran `python -B -m pytest -q -p no:cacheprovider` in three contexts: (1) current local system environment with local ETH metadata, (2) fresh isolated `.venv` with local ETH metadata, and (3) fresh isolated `.venv` on a source-only snapshot (`data/` and `tests/` copied unchanged without `datasets/`; not a fresh Git clone).
  - Ran module checks: `python -B -m data.weather`, `python -B -m data.eth_index`, `python -B -m data.weather_coverage`, and `python -B -m data.weather_reconciliation --zip C:/Users/Admin/Downloads/covar_data_position_id_.zip --include-local-sizes`.
  - Verified `docs/literature_matrix.xlsx` (SHA-256 `9f9bb070e1b6af0a723cd3a645f38e36b35ca1da0c6c3a4c48998c8cd44c15fa`), confirming all 15 entries (`A1–A7, N1, N2, N4–N9`), updated core-paper notes, and reading-status records in Row 17.
- **Result:**
  - Clean install: `pip install -r requirements.txt` succeeded; `pip check` reported `No broken requirements found`.
  - Test suite: **30 passed in 6.50s** (local system env, with metadata); **30 passed in 4.23s** (fresh `.venv`, with metadata); **26 passed, 4 skipped in 2.24s** (fresh `.venv` on source-only snapshot: 3 index tests skipped without local RDS/design and 1 loader test skipped without local weather CSV; 0 failed, 0 deselected).
  - `data.weather`: `(12073, 3)` with UTC-aware start-labelled timestamps, missing `T`/`RH` `0 / 0`, rejecting malformed, off-hour, and duplicate normalized UTC timestamps.
  - `data.eth_index`: `11,768 × 28`, `1,029` unique sequences, `14` local JPGs and `14` local PNG masks resolved; `severity` and `pathogens` remain missing intentionally.
  - `data.weather_coverage`: `337,822 / 337,822` sequence-hour labels (`139,809` in 2023; `198,013` in 2024; `1,025` eligible sequences, `4` singletons excluded); separate image-observation-hour coverage `11,768 / 11,768`.
  - `data.weather_reconciliation`: **PASS**, `12,073 / 12,073` joint matches (including `503` midnight rows), `86` hours forward-filled for both variables, max absolute differences `3.91e-14` (`mean_tmp`) and `4.26e-14` (`mean_rh`); source checksums and sample byte inventories unchanged.
  - Literature matrix check: the updated 15-paper workbook records the reread core papers (`A1–A7`), revised limitations for `N7–N9`, and A2 caveats (`C6/C7/C11/C12/C15`: 392 selected leaves, shared weather, outlier-conditional result, and retrospective weather limits). Clarification for the [2026-11-26] entry: the November selection criteria describe the retained 15-paper set, while the October search lacks a paper-by-paper exclusion log.
  - Gate status: S01 is conditionally closed per supervisor; raw end-to-end pipeline reproduction remains unrun, K2 (physical station clock provenance and per-pathogen sequence labels/counts) remains open, and K3 remains open/not met locally.
- **Action:** Finalize `README.md`, `requirements.txt`, `docs/dataset_audit.md` (Sections 1–10, keeping the 2026-10-18 validation snapshot verbatim), `docs/weather_reconciliation.md`, `docs/label_definition.md`, `docs/k3_run_plan.md`, and `docs/literature_matrix.xlsx` for supervisor PR review. Keep K2 pathogen verification and K3 preflight blockers open.

## [2026-12-06 to 2026-12-08] Colab K3 Pilot Runs, Runtime Compatibility, and Crop-Coordinate Diagnosis

- **Hypothesis:** Running one raw ETH leaf sequence (`ESWW0070020_1`, 14 raw images) on Google Colab can identify runtime compatibility constraints and verify the author's SYMPATHIQUE workflow before scaling up.
- **Experiment:** Ran single-sequence pilot trials on Colab via a checkpointed wrapper script without modifying the author's repository files. To unblock execution under newer Colab dependencies, added scoped NumPy 2 adapters (`np.NAN`, `np.in1d`, `select_roi` `int16`/255) and inspected failing Stage 06 outputs with read-only mask and ROI diagnostics.
- **Result:** Earlier runs reached Stage 06 after resolving NumPy 2 issues, then failed with `ZeroDivisionError` (`la_tot == 0`) in `20261207T141341Z_retry06`. Diagnostics (`roi_20261207T172005893256Z`) traced the failure to an upstream crop-coordinate mismatch in the author's crop placement: frame 8 (`20230601_155601_ESWW0070020_1`) had `0.21%` ROI overlap and an all-zero aligned mask (frame 7 had `5.63%` overlap). A corrected-crop trial on 2026-12-08 (`20261207T174954925494Z_cropfix`) also surfaced OpenCV 5's removal of `cv2.xfeatures2d.SIFT_create`.
- **Action:** Added inverse-projected original-image crop placement (`original_roi_v1`) with matching Stage 05 mask embedding and a scoped `cv2.SIFT_create` adapter, then prepared a fresh corrected-crop run; the full trial table is recorded in [k3_execution_report.md](k3_execution_report.md).

## [2026-12-09] Colab Single-Sequence Raw Pipeline Completion (K3 Option A)

- **Hypothesis:** With the runtime adapters and corrected crop coordinates in place, Google Colab (`Tesla T4`) can process 14 raw images of `ESWW0070020_1` through to leaf and lesion tracking.
- **Experiment:** In `20261209T153150502617Z_cropfix`, the author's source files were kept unchanged while the runner applied the runtime adapters and crop correction (`original_roi_v1`). Detection (`01_detect`), image alignment (`03_align_img`), prediction (`04_predict`), and mask alignment (`05_align_msk`) finished with 14/14 non-empty aligned masks, then Stage 06 failed because distance sample `451` overflowed `uint8`. Retained floating 2-D distance profiles in `float64` (`float64_v1`) and reran Stage 06 in `20261209T164557842324Z_retry06_distance` using 127 SHA-256-verified prerequisite files from the source run.
- **Result:** Stage 06 finished in `210.31 s`; sum of successful-stage runtimes: `1,763.10 s` across two runs (combined `run_report` wall time including the failed Stage 06 attempt: `1,969.91 s`). Highest recorded GPU memory usage at stage boundaries was `5,767 MiB` on a `Tesla T4` (`15,360 MiB` VRAM), and recorded filesystem usage at stage boundaries ranged from approximately `1.09` to `1.52 GB` (of `120.94 GB` total). Outputs comprised 14 leaf-data files and 10 lesion-data files (the 10 frames with `>=1` lesion), while all 14 raw images stayed unchanged. Final validation passed all five stage checks and checksum verification covered 256 files (`183,687,985`-byte result archive).
- **Action:** Saved the executed notebook outputs, execution reports, and result archive on Google Drive, and recorded the execution details and limitations in [k3_execution_report.md](k3_execution_report.md).

## [2026-12-10] K3 Result ZIP Verification and Output Inspection

- **Hypothesis:** Inspecting the persisted K3 result archive locally can verify archive integrity, tabular consistency, and qualitative mask/overlay alignment before PR submission.
- **Experiment:** Verified the downloaded Drive archive (`183,687,985` bytes) against its expected SHA-256 and ran a CRC check across all `251` entries, audited all `14` `leaf_data` and `10` `lesion_data` files against the author's code branches, visually inspected the aligned RGB images and masks for all `14` frames together with tracking overlays where available, and compared `instance_mask` outputs for `F06` vs. `F05` and `F12` vs. `F11`.
- **Result:** SHA-256 and CRC checks passed with zero errors. All `14` `leaf_data` tables and `167` `lesion_data` records across `10` frames (`38` unique tracked lesion IDs) had zero negative, `Inf`, or `la_tot <= 0` values, with `n_lesion` matching `lesion_data` counts in all `14` frames and missing values matching the code guards (`12` cells in `F01`–`F04` shortest-distance columns; `17` records with `n_pycn = 0` across `16` pycnidia-derived columns). All `14` aligned masks were non-empty. Within visible leaf tissue in the aligned RGB images, lesion regions and tracking overlays showed qualitative positional correspondence with visible necrotic areas. Two limitations were observed: `F06` and `F12` (`la_tot = 2,653,624`, ~`22.34%` below the `F11`/`F13` mean) showed right-side black regions containing temporally retained objects (`F06` ID `1` and `F12` IDs `1, 7, 12, 13, 14, 15` matched the previous frame with `xor_diff = 0`; `F12` ID `3` differed by `603` pixels), limiting direct cross-frame comparison; and `F01`–`F04` retained finite `mean_dist`, `std_dist`, and `cv_dist` values despite `n_lesion = 0`.
- **Action:** Recorded the full 14-frame inspection summary, `instance_mask` comparison table, and scope limitations in [k3_execution_report.md](k3_execution_report.md).
