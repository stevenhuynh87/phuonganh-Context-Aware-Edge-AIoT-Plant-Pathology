# K3 Single-Sequence Execution Report (Colab Option A)

**Target sequence:** `ESWW0070020_1` (2023 season, 14 raw JPG frames)  
**Scope:** Single-sequence Option A pilot execution on Google Colab (`2026-12-06` to `2026-12-09`)  
**Status:** Completed via checkpointed four-stage source run (`20261209T153150502617Z_cropfix`) and Stage 06 retry (`20261209T164557842324Z_retry06_distance`). Full-dataset school-machine Option B has not been downloaded or executed.

---

## 1. Inputs, Code Pins, and Model Provenance

- **Raw input manifest (`ESWW0070020_1`, 2023):** 14 raw JPG frames (`8192 x 5464` px each, `262,591,943` bytes total), SHA-256 verified before and after execution (`raw_inputs_preserved.passed = true`, `14 / 14`).
- **Author toolkit (`and-jonas/sympathique-wheat`):** pinned commit `d580937d47a0083e177c0f9aa3effe22638ee139`.
- **Segmentation/detection library (`RadekZenkl/leaf-toolkit`):** version `1.0.0`, pinned commit `175cffff03c7c6838f2011ba807b372d7e0b5aee`.

| Role | Filename / Asset | Bytes | SHA-256 |
|---|---|---:|---|
| Leaf detector (`01_detect`) | `best.pt` | `23,391,255` | `c6728cb76552d3a0a0552f034065d0b2bead158254453b48f86baa6cd0635259` |
| Symptom segmentation (`04_predict`) | `seg_fpn_mitb2_0.001_1024_seg_tracking_v1.torchscript` (`symptoms_seg`) | `105,347,205` | `7326ccc9911c8e3d5236b3b25704411d7523406d2e08a22b17123d097d011459` |
| Symptom pose/keypoint (`04_predict`) | `yolo11m-pose-key_tracking_v2.pt` (`symptoms_det`) | `42,326,483` | `c3e6ccfe0315a1d9994d69a3ae32193c1ee4179afe52f573c02d4ce0463231e0` |

---

## 2. Chronological Trial History (2026-12-06 to 2026-12-09)

Trial and diagnostic runs recorded between 2026-12-06 and 2026-12-09 (paths under `MyDrive/Plant_Pathology/K3_S01/ESWW0070020_1/`):

| Date | Run / Diagnostic ID | Scope / Type | Outcome & Key Finding | Evidence Source |
|---|---|---|---|---|
| 2026-12-06 | `20261206T165338Z` | Early Colab full-run trial | Failed at `03_align_img` (`utils/base.py:553`, NumPy 2 removal of `np.NAN`). | Recovered notebook (`S01_K3_one_sequence_recovered_20261207.ipynb`) |
| 2026-12-06 | `20261206T170243Z` | Early Colab trial with `np.NAN` adapter | Interrupted before Drive checkpoint / final output verification. | Recovered notebook (`S01_K3_one_sequence_recovered_20261207.ipynb`) |
| 2026-12-07 | `20261207T112325Z` | Full supervised Colab run | `01_detect`, `03_align_img`, `04_predict`, `05_align_msk` passed (14 frames); `06_track` failed (`utils/base.py:877`, missing `np.in1d` in NumPy 2). | `Drive: runs/20261207T112325Z/telemetry/run_report.json` |
| 2026-12-07 | `20261207T131525Z_retry06` | Stage 06 retry from `20261207T112325Z` | Cleared `np.in1d`; failed in `06_track` (`utils/lesion.py:56`, `select_roi()` `OverflowError: Python integer 255 out of bounds for int8` under NumPy 2 NEP 50). | `Drive: runs/20261207T131525Z_retry06/telemetry/run_report.json` |
| 2026-12-07 | `20261207T141341Z_retry06` | Stage 06 retry from `20261207T112325Z` | Cleared `select_roi()`; failed after `33.23 s` at `SymptomTracker.py:288` (`ZeroDivisionError: la_tot == 0`). | `Drive: runs/20261207T141341Z_retry06/telemetry/run_report.json` |
| 2026-12-07 to 2026-12-08 | `roi_20261207T172005893256Z` | Read-only mask & ROI visual diagnostics | Identified all-zero aligned mask on frame 8 (`20230601_155601_ESWW0070020_1`, `0.21%` inverse-ROI overlap; frame 7 `5.63%` overlap), motivating `original_roi_v1`. | `Drive: diagnostics/roi_20261207T172005893256Z/roi_visual_report.json` |
| 2026-12-08 | `20261207T174954925494Z_cropfix` | Corrected-crop full run | `01_detect` passed (14 frames); `03_align_img` failed after `4.76 s` (`utils/Stitcher.py:54`, `cv2.xfeatures2d.SIFT_create` absent in OpenCV `5.1.0`). | `Drive: runs/20261207T174954925494Z_cropfix/telemetry/run_report.json` |
| 2026-12-09 | `20261209T144758469829Z_cropfix` | Corrected-crop preflight | Stopped before `01_detect` because SIFT probe created `utils/__pycache__/`, failing strict clean-checkout check (fixed via `sys.dont_write_bytecode = True`). | `Drive: runs/20261209T144758469829Z_cropfix/telemetry/preflight_report.json` |
| 2026-12-09 | `20261209T153150502617Z_cropfix` | Corrected-crop full source run (`original_roi_v1`) | `01_detect`, `03_align_img`, `04_predict`, `05_align_msk` passed (`1,552.78 s`, 14/14 non-empty aligned masks); `06_track` failed (`utils/lesion.py:249`, `OverflowError: Python integer 451 out of bounds for uint8`). | `Drive: runs/20261209T153150502617Z_cropfix/telemetry/run_report.json` |
| 2026-12-09 | `20261209T164557842324Z_retry06_distance` | Stage 06 retry (`float64_v1`) from `20261209T153150502617Z_cropfix` | Reused 127 SHA-256-verified prerequisite files (`88,151,482` bytes); `06_track` passed (`210.31 s`), final validation passed, 256 files checksum-verified (`COMPLETE`, `exit_code=0`). | `Drive: runs/20261209T164557842324Z_retry06_distance/` & executed notebook (`S01_K3_RetryDistance_20261209.ipynb`) |

---

## 3. Final Two-Run Execution Telemetry (2026-12-09)

### Stage-by-Stage Execution (`20261209T153150502617Z_cropfix` + `20261209T164557842324Z_retry06_distance`)

| Stage | Execution Role | Status | Wall Time (s) |
|---|---|---|---:|
| `01_detect` | Executed in source run (`cropfix`) | `PASS` | `18.0531` |
| `02_crop` | Intentionally skipped for 2023 per author `02_crop.py` | `SKIPPED_2023` | `—` |
| `03_align_img` | Executed in source run (`cropfix`, `original_roi_v1`) | `PASS` | `1,298.2447` |
| `04_predict` | Executed in source run (`cropfix`) | `PASS` | `86.2462` |
| `05_align_msk` | Executed in source run (`cropfix`, `original_roi_v1`) | `PASS` | `150.2377` |
| `06_track` (source attempt) | Executed in source run (`cropfix`) | `FAIL` (`OverflowError` `451` in `uint8`) | `205.0209` |
| `06_track` (retry) | Executed in retry run (`retry06_distance`, `float64_v1`) | `PASS` | `210.3143` |

- **Sum of successful-stage runtimes:** `1,763.10 s` across two runs (`1,552.78 s` across the four passing stages of `20261209T153150502617Z_cropfix` + `210.31 s` in `20261209T164557842324Z_retry06_distance`).
- **Combined `run_report` wall time:** `1,969.91 s` (`1,758.82 s` in source run including the failed `06_track` attempt + `211.09 s` in retry run), excluding Colab setup, dependency installation, and earlier trials.
- **GPU hardware & boundary memory:** Google Colab `Tesla T4` (`15,360 MiB` total VRAM, driver `580.82.07`). Highest recorded GPU memory usage at stage boundaries: `5,767 MiB`.
- **Host RAM & filesystem boundary telemetry:** `13.61 GB` host RAM (`13,605,818,368` bytes total on retry container). Recorded filesystem usage at stage boundaries on `/content` ranged from approximately `1.09` to `1.52 GB` (`1,094,492,160` to `1,515,646,976` bytes used of `120,942,624,768` bytes / `120.94 GB` total; includes non-output workspace/system contents on that filesystem).

### Colab Runtime Versions (2026-12-09 Runs)

- Python `3.13.16` (Linux `6.6.159+`, `x86_64`)
- `torch==2.14.1+cu130`, `torchvision==0.29.1+cu130`, `ultralytics==8.4.231`
- `opencv-python==5.1.0.95` (`cv2 5.1.0`), `opencv-contrib-python==4.14.0.94`
- `numpy==2.4.6`, `scikit-image==0.25.2`, `scipy==1.16.3`, `pandas==2.2.3`, `Pillow==13.0.0`

---

## 4. Runtime Adapters vs. Numerical Corrections

The author's source files were kept unchanged. The runner applied the documented runtime adapters and crop/distance corrections:

### A. Scoped Runtime Compatibility Adapters (No Algorithm or Threshold Changes)

| Component | Target | Reason & Behavior |
|---|---|---|
| `numpy.NAN = numpy.nan` | `03_align_img` (`utils/base.py#L553`) | Restores removed NumPy 1.x alias for NumPy `2.4.6`. |
| `cv2.SIFT_create(contrastThreshold=0.04)` | `03_align_img` (`utils/Stitcher.py#L54`) | Scoped in-memory patch of pinned `Stitcher` method when `cv2.xfeatures2d.SIFT_create` is absent in OpenCV `5.1.0`; restored on exit. |
| `RoiAligner.process_series()` serial invocation | `03_align_img` (`n_cpus=1`) | Avoids deadlock in unmodified `RoiAligner.process_all()` at `d580937d` where `process_series()` never writes `result.put()`. |
| Sorted explicit prediction/mask pairing | `05_align_msk` | Invokes `transform_mask()` by sorted stem rather than unsorted `glob` zip. |
| `numpy.in1d` compat (`ravel` + `isin`) | `06_track` (`utils/base.py#L877`) | Restores 1-D boolean array behavior of removed `np.in1d` under NumPy `2.4.6`. |
| `select_roi()` `int16` fill `255` | `06_track` (`utils/lesion.py#L56`) | Scoped in-memory replacement of `np.ones(img.shape).astype('int8') * 255` (`OverflowError` in NumPy 2 NEP 50) with NumPy 1.x equivalent `np.full(img.shape, 255, dtype=np.int16)`; restored in `finally:`. |

### B. Explicit Geometric and Numerical Corrections (May Alter Numerical Outputs)

| Correction ID | Stage(s) | Description & Impact |
|---|---|---|
| `original_roi_v1` | `03_align_img`, `05_align_msk` | Replaces inference crop placement using inverse-projected original-image ROI coordinates (height `2048`, clamped inside raw bounds, full ROI coverage required) and embeds Stage 05 aligned masks at the recorded crop origin via a source-guarded in-memory adapter. Author thresholds, classes, and later warps are unchanged. |
| `float64_v1` | `06_track` (`utils/lesion.py#L249`) | Retains floating 2-D distance profiles in `float64` inside `extract_normals_pixel_values()` (instead of storing distance samples like `451` in `uint8`), keeping RGB and mask allocations `uint8` and retaining downstream `int32` filtering and author thresholds. Can alter normal selection compared with legacy `uint8` narrowing/wrap. |

---

## 5. Outputs, Validation, and Persisted Checksums

### Stage Output Inventory (`20261209T164557842324Z_retry06_distance`)

| Output Bucket | Relative Path | File Count | Total Bytes | Notes |
|---|---|---:|---:|---|
| `01_detect_labels` | `detect/predict/labels` | 14 | `20,139` | 14/14 frames usable (`>= 2` marks) |
| `03_align_crop` | `ESWW0070020_1/crop` | 14 | `70,353,705` | `original_roi_v1` crops |
| `03_align_piecewise` | `ESWW0070020_1/result/piecewise` | 14 | `16,753,213` | Aligned leaf RGB crops |
| `03_align_roi` | `ESWW0070020_1/roi` | 14 | `5,827` | ROI geometry JSONs |
| `03_crop_metadata` | `ESWW0070020_1/crop_metadata` | 14 | `22,815` | Per-frame crop origin & SHA-256 sidecars |
| `03_align_keypoints` | `ESWW0070020_1/keypoints` | 13 | `2,188` | 13 consecutive frame-pair registrations for 14 frames |
| `04_predict_seg` | `ESWW0070020_1/predictions/symptoms_seg/pred` | 14 | `432,901` | Semantic segmentation predictions |
| `04_predict_det` | `ESWW0070020_1/predictions/symptoms_det/pred` | 14 | `293,830` | Keypoint detection predictions |
| `05_align_mask` | `ESWW0070020_1/mask_aligned/piecewise` | 14 | `266,864` | 14/14 non-empty aligned PNG masks |
| `06_track_leaf_data` | `ts/ESWW0070020_1/leaf_data` | 14 | `5,930` | All 14 frame stems (`20230525`–`20230608`) |
| `06_track_lesion_data` | `ts/ESWW0070020_1/lesion_data` | 10 | `78,065` | 10 frames with `>= 1` detected lesion (`20230530`–`20230608`) |

### Verification & Archive Records

- **Automated validation (`telemetry/validation_report.json`):** `passed = true`, `exit_code = 0`, all five stage checks (`01_detect`, `03_align_img`, `04_predict`, `05_align_msk`, `06_track`) passed with `0` failed samples, `0` errors, and `0` warnings; `raw_manifest_recheck.passed = true` (`14 / 14` raw images unchanged).
- **Evidence checksum verification (`evidence_checksums.json`):** `passed = true`, `verified_file_count = 256` (`367,754,821` bytes across persisted run files), `errors = []`.
- **Persisted result ZIP on Drive:** `k3_results_ESWW0070020_1_20261209T164557842324Z_retry06_distance.zip`, **`183,687,985` bytes**, SHA-256 `78ea4f46213ec198d8aa0243e1aee2edb721b2d091e3f3d1bc6dc1b4628f8e38`.
- **Executed notebook:** Saved with 7/7 code-cell outputs (`S01_K3_RetryDistance_20261209.ipynb`).

### Local ZIP Output Inspection (2026-12-10)

- **Archive & CRC check:** Downloaded `k3_results_ESWW0070020_1_20261209T164557842324Z_retry06_distance.zip` (`183,687,985` bytes) matched SHA-256 `78ea4f46213ec198d8aa0243e1aee2edb721b2d091e3f3d1bc6dc1b4628f8e38`; all `251` entries were readable with zero CRC errors (`zipfile.ZipFile.testzip() == None`).
- **Tabular consistency (`leaf_data` & `lesion_data`):** All `14` `leaf_data` tables and `10` `lesion_data` files (`167` records across 10 frames; `38` unique tracked lesion IDs repeated over time) contained zero negative values, `Inf`, or `la_tot <= 0`, and `n_lesion` matched `lesion_data` record counts across all `14` frames. The damage ratio `la_damaged_f` increased overall from `F01` (`0.000339`) to `F14` (`0.129036`), with an initial decrease across `F01` → `F02` (`0.000337`) → `F03` (`0.000077`).
- **Missing values vs. author branches:** In `leaf_data`, frames `F01`–`F04` (`n_lesion = 0`) were missing all three shortest-distance columns (`mean_shortest_dist`, `std_shortest_dist`, `cv_shortest_dist`; `4` per column, `12` missing cells total), matching the `n_comps > 2` guard in `SymptomTracker.py:307–318`. In `lesion_data`, `17` records had `NaN` across all `16` pycnidia-derived columns (`272` missing cells) and `n_pycn = 0` (no pycnidia detected), matching the empty-coordinate branch in `utils/base.py:1035–1039`; all `150` records with `n_pycn > 0` had no missing values.
- **Qualitative visual inspection (all 14 frames):** Visually inspected the aligned RGB images and masks for all 14 frames, together with tracking overlays where available (10 frames with `n_lesion >= 1`). `F01`–`F04` showed green leaf separation with `n_lesion = 0`. Aligned masks were non-empty in `F05`–`F14`. Within visible leaf tissue in the aligned RGB images, lesion-mask regions and tracking contours showed qualitative positional correspondence with visible necrotic areas. Both `F06` (`la_tot = 3,123,745`) and `F12` (`la_tot = 2,653,624`, about `22.34%` lower than the mean of `F11` `3,345,536` and `F13` `3,488,469`, comparing non-background mask area rather than physical leaf loss) showed a black region on the right side when rotated horizontally (in `F12`, the `y = 4000..4809` band was nearly all background: `640,573` pixels of label `0`, `136` of `212`, and `1` of `255`) with tracked contours inside that region.
- **Temporal `instance_mask` comparison for objects in black regions (`F06` vs. `F05`, `F12` vs. `F11`):**

  | Frame Comparison | Lesion ID(s) | Pixels in Frame | Pixels at `mask_aligned == 0` | `xor_diff` vs. Previous Frame | Notes |
  |---|---|---:|---:|---:|---|
  | `F06` vs. `F05` | `1` | `1,145` | `1,141` | `0` | Exact pixel match with `F05` |
  | `F12` vs. `F11` | `1, 7, 12, 13, 14, 15` | `1,862`–`12,243` | `1,856`–`12,212` | `0` (all 6) | Exact pixel match and unchanged `lesion_data` `area` vs. `F11` |
  | `F12` vs. `F11` | `3` | `9,876` | `8,917` | `603` | Straddles black-region boundary; not an exact copy of `F11` |

  These matches indicate that objects in the black regions of `F06` and `F12` are retained across frames, consistent with the toolkit's temporal retention logic (`complement_mask()` and the `overlap < 0.1` carry-over loop in `SymptomTracker.py:239, 259–267`); comparing final masks does not isolate the contribution of each branch.

### Published 2023 Leaf-Data Comparison (`ESWW0070020_1`)

- **Frame matching:** All 14/14 Colab `Output/ts/ESWW0070020_1/leaf_data/*.txt` entries were read in memory from `k3_results_ESWW0070020_1_20261209T164557842324Z_retry06_distance.zip` (SHA-256 `78ea4f46213ec198d8aa0243e1aee2edb721b2d091e3f3d1bc6dc1b4628f8e38`) and joined 1-to-1 by `file_id` against the `leaf_UID == "ESWW0070020_1"` rows of the published 2023 `data_leaf.rds` (neither file is copied into the repository). No frames were excluded; the script errors on missing, duplicate, or non-14 frame counts.
- **Calculation:** Differences (`Colab - RDS`), unsigned absolute differences (`|Colab - RDS|`), and signed percentage differences vs. RDS (`(Colab - RDS) / RDS * 100%`, `NA` when `RDS == 0`) were computed on raw unrounded values before display rounding. The table shows `placl_abs_diff` and `la_tot_abs_diff` alongside signed percentage differences vs. RDS; full-precision values are in [k3_esww0070020_1_published_comparison.csv](k3_esww0070020_1_published_comparison.csv), generated by [tools/k3/compare_k3_published.py](../tools/k3/compare_k3_published.py) (commit `b47e4c623e94312ee39b57f5d30de344e80bb327`).

| Frame | `file_id` | Colab `placl` | RDS `placl` | `placl` Absolute difference | `placl` % Diff vs. RDS | Colab `la_tot` | RDS `la_tot` | `la_tot` Absolute difference | `la_tot` % Diff vs. RDS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `F01` | `20230525_172420_ESWW0070020_1.txt` | 0.000071 | 0.000050 | 0.000020 | +40.36% | 3,658,443 | 3,801,413 | 142,970 | -3.76% |
| `F02` | `20230527_102010_ESWW0070020_1.txt` | 0.000046 | 0.000057 | 0.000012 | -20.16% | 3,503,032 | 3,618,082 | 115,050 | -3.18% |
| `F03` | `20230527_164909_ESWW0070020_1.txt` | 0.000033 | 0.000017 | 0.000016 | +96.26% | 3,502,293 | 3,617,642 | 115,349 | -3.19% |
| `F04` | `20230529_122541_ESWW0070020_1.txt` | 0.000544 | 0.000250 | 0.000294 | +117.39% | 3,502,998 | 3,617,799 | 114,801 | -3.17% |
| `F05` | `20230530_122548_ESWW0070020_1.txt` | 0.002050 | 0.001538 | 0.000512 | +33.28% | 3,347,130 | 3,618,079 | 270,949 | -7.49% |
| `F06` | `20230531_094332_ESWW0070020_1.txt` | 0.003243 | 0.003345 | 0.000102 | -3.05% | 3,123,745 | 3,618,027 | 494,282 | -13.66% |
| `F07` | `20230531_164152_ESWW0070020_1.txt` | 0.007577 | 0.006775 | 0.000802 | +11.84% | 3,282,530 | 3,617,985 | 335,455 | -9.27% |
| `F08` | `20230601_155601_ESWW0070020_1.txt` | 0.013084 | 0.012582 | 0.000502 | +3.99% | 3,502,669 | 3,618,059 | 115,390 | -3.19% |
| `F09` | `20230602_104754_ESWW0070020_1.txt` | 0.015753 | 0.014993 | 0.000760 | +5.07% | 3,340,756 | 3,617,918 | 277,162 | -7.66% |
| `F10` | `20230603_105040_ESWW0070020_1.txt` | 0.022316 | 0.021048 | 0.001268 | +6.02% | 3,502,104 | 3,618,015 | 115,911 | -3.20% |
| `F11` | `20230604_132542_ESWW0070020_1.txt` | 0.041088 | 0.038266 | 0.002822 | +7.38% | 3,345,536 | 3,616,898 | 271,362 | -7.50% |
| `F12` | `20230606_084622_ESWW0070020_1.txt` | 0.052458 | 0.060144 | 0.007686 | -12.78% | 2,653,624 | 3,612,090 | 958,466 | -26.53% |
| `F13` | `20230607_162917_ESWW0070020_1.txt` | 0.089024 | 0.085574 | 0.003450 | +4.03% | 3,488,469 | 3,603,989 | 115,520 | -3.21% |
| `F14` | `20230608_162957_ESWW0070020_1.txt` | 0.128611 | 0.125602 | 0.003009 | +2.40% | 3,490,425 | 3,606,506 | 116,081 | -3.22% |

F12 had the largest absolute differences in both metrics: Colab `placl` was lower by `0.007686` (`0.769` percentage points; `-12.78%` vs. RDS), and `la_tot` was lower by `958,466` pixels (`-26.53%`, also the largest percentage difference in `la_tot`). F04 had the largest percentage difference in `placl` (`+117.39%`, `+0.000294`) due to the small published RDS denominator (`0.000250`). F06 had the second-largest `la_tot` difference, lower by `494,282` pixels (`-13.66%`). Both F06 and F12 showed black regions in the aligned images, but the comparison does not show whether those regions caused the differences.

**Rerun command (Windows PowerShell, from repository root):**

```powershell
python -B tools/k3/compare_k3_published.py `
  --zip "<path/to/k3_results_ESWW0070020_1_20261209T164557842324Z_retry06_distance.zip>" `
  --rds "<path/to/dataset_2023/data_leaf.rds>" `
  --output docs/k3_esww0070020_1_published_comparison.csv
```

### Ablation runs (22 December 2026)

With `original_roi_v1` disabled and `float64_v1` retained (run `20261222T102810972604Z_ablation_A_legacy_crop`), the run stopped at Stage 05 because the aligned mask for F08 was empty. With `original_roi_v1` retained and `float64_v1` disabled (run `20261222T111401713919Z_ablation_B_uint8`), Stage 06 failed with an `OverflowError` (451 exceeds the `uint8` range).

Neither run produced a complete PLACL series. The cause of the differences at F06 and F12 remains unresolved and will be recorded as a risk at Gate M1.

---

## 6. Limitations and Verification Scope

The crop-coordinate correction (`original_roi_v1`) and `float64` distance profiles (`float64_v1`) may change results compared with the original code. Automated validation checks file counts, readability, and SHA-256 checksums, and the 2026-12-10 local ZIP check verified CRC integrity, all `14` `leaf_data` and `10` `lesion_data` tables, qualitative visual inspection of all `14` frames, and `instance_mask` comparisons for `F06` and `F12`. Observed non-background area varies across frames—most visibly in `F06` and `F12`, where tracked objects also appear inside black regions—limiting direct cross-frame comparison of damage ratios. In addition, frames `F01`–`F04` retain finite `mean_dist`, `std_dist`, and `cv_dist` values despite `n_lesion = 0` (`SymptomTracker.py:301–306`), so finite values alone do not ensure meaningful lesion-distance features in zero-lesion frames. Quantitative segmentation and tracking accuracy (e.g., IoU/F1 or tracking accuracy against ground truth) remain unmeasured.
