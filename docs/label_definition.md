# Label Definition & Mask Mapping Specification (Sprint 2 — Gate M1)

**Project:** Context-Aware Edge AIoT Plant Pathology: Fusing Morphological Vision with Microclimatic Environmental Dynamics  
**Document status:** Draft v1.1 (Mask mapping verified for observed values; multi-label pathogen protocol drafted; primary severity metric, Grade 1–4 thresholds `θ`, and verified pathogen labels remain `PENDING`)  
**Last updated:** 2026-12-10  

---

## 1. Data Provenance & Verification Scope

This document defines the verified pixel-to-class mapping for aligned symptom masks (`mask_aligned/piecewise/*.png`), traces the author's reference severity metrics, and documents open labeling decisions for the ETH Zurich Wheat Leaf Image Sequences dataset.

### Authoritative Sources Consulted
1. **ETH Zurich Research Collection dataset record:** `https://doi.org/10.3929/ethz-b-000739194` (Handle: `20.500.11850/739194`; `Readme.txt` bitstream `bae52b10-c418-4629-9b68-3035e672d108`, generated `2025-12-08` by Jonas Anderegg).
   - `Readme.txt` does **not** contain a pixel-value lookup table. Under `METHODOLOGICAL INFORMATION`, it directs users to the accompanying publication and to `https://github.com/and-jonas/sympathique-wheat` as `"Instrument- or software-specific information needed to interpret the data"`.
2. **Dataset publication (*Scientific Data*, 2026):** Anderegg & McDonald, *High-Resolution Leaf Image Sequences with Geometric Alignment for Dynamic Phenotyping of Foliar Diseases*, `https://doi.org/10.1038/s41597-026-06567-y`.
   - The article describes the segmented/detected entities (`leaf area`, `damaged leaf area`, `necrotic lesions`, `rust pustules`, `pycnidia`) and points to `https://github.com/and-jonas/sympathique-wheat` under *Code availability*, but does **not** print an explicit numeric pixel-value table.
3. **Author processing repository (`and-jonas/sympathique-wheat`):** Verified at pinned `master` commit `d580937d47a0083e177c0f9aa3effe22638ee139` (`2025-06-02T13:01:04Z`, commit message: `incorporated symptomtrackermod`).

### Commit Provenance Limitation
- Neither `Readme.txt` (`2025-12-08`) nor the *Scientific Data* (2026) article records a Git commit hash or release tag for the code execution that generated the published ETH masks.
- Although commit `d580937d47a0083e177c0f9aa3effe22638ee139` (`2025-06-02`) predates the initial dataset deposit (`2025-06-05`) and its output column list matches all 25 columns in local `data_leaf.rds`, **the exact commit actually used to export the published mask set remains unverified**.

---

## 2. Pixel Value Mapping for `mask_aligned/piecewise/*.png`

In the author's mask-alignment pipeline:
- [05_align_msk.py#L29-L32](https://github.com/and-jonas/sympathique-wheat/blob/d580937d47a0083e177c0f9aa3effe22638ee139/05_align_msk.py#L29-L32) sets `n_classes = 6` and `kpt_cls = (5, 6)`.
- [Processors/MaskAligner.py#L29-L35](https://github.com/and-jonas/sympathique-wheat/blob/d580937d47a0083e177c0f9aa3effe22638ee139/Processors/MaskAligner.py#L29-L35) shifts point detections (`det_mask`: `1` = pycnidia, `2` = rust pustules) by `+4` to integer codes `5` and `6` and overlays them onto `seg_mask`.
- [Processors/MaskAligner.py#L98-L100](https://github.com/and-jonas/sympathique-wheat/blob/d580937d47a0083e177c0f9aa3effe22638ee139/Processors/MaskAligner.py#L98-L100) scales integer codes for PNG storage via `uint8(uint32(k) * 255 / 6)` (i.e., `floor(k * 255 / 6)`).

The table below separates **raw PNG pixel values**, **author integer class codes (`k`)**, and **project internal class codes (`0–5`)**:

| Raw PNG Pixel Value | Author Code `k` (pre-scaling) | Project Internal Code (`0–5`) | Official Class Name (ETH Author Code) | Pinned-Commit Evidence (`d580937d…`) | Verification Status |
|---:|---:|---:|---|---|---|
| `0` | `0` | `0` | Background (non-leaf pixels in ROI) | [SymptomTracker.py#L284-L285](https://github.com/and-jonas/sympathique-wheat/blob/d580937d47a0083e177c0f9aa3effe22638ee139/Processors/SymptomTracker.py#L284-L285) (`# roi area - background pixels`) | Verified in author code; observed in `ESWW0070020_1` |
| `42` | `1` | `1` | Healthy leaf | [SymptomTracker.py#L287](https://github.com/and-jonas/sympathique-wheat/blob/d580937d47a0083e177c0f9aa3effe22638ee139/Processors/SymptomTracker.py#L287) (`la_healthy = len(np.where(frame_ == 42)[0])`) | Verified in author code; observed in `ESWW0070020_1` |
| `85` | `2` | `2` | Lesion / Necrotic lesion | [SymptomTracker.py#L175-L176](https://github.com/and-jonas/sympathique-wheat/blob/d580937d47a0083e177c0f9aa3effe22638ee139/Processors/SymptomTracker.py#L175-L176) (`# get lesion mask`), [L296](https://github.com/and-jonas/sympathique-wheat/blob/d580937d47a0083e177c0f9aa3effe22638ee139/Processors/SymptomTracker.py#L296); [utils/base.py#L989-L990](https://github.com/and-jonas/sympathique-wheat/blob/d580937d47a0083e177c0f9aa3effe22638ee139/utils/base.py#L989-L990) | Verified in author code; observed in `ESWW0070020_1` |
| `127` | `3` | `3` | Insect damage | [SymptomTracker.py#L290](https://github.com/and-jonas/sympathique-wheat/blob/d580937d47a0083e177c0f9aa3effe22638ee139/Processors/SymptomTracker.py#L290) (`la_insect = len(np.where(frame_ == 127)[0])`) | Verified in author code; observed in `ESWW0070020_1` |
| `170` | `4` *(per `floor(4*255/6)`)* | *(Not assigned)* | **Unverified** — meaning unknown; not observed in the 14 masks of sequence `ESWW0070020_1` | Not referenced in `SymptomTracker.py`, `MaskAligner.py`, `utils/base.py`, `Readme.txt`, or *Scientific Data* (2026) | **Unverified / Unassigned** — if `170` appears in any other sequence, report separately and verify before assigning a class |
| `212` | `5` (`det_mask == 1` + 4) | `4` | Pycnidia (point class) | [MaskAligner.py#L29-L31](https://github.com/and-jonas/sympathique-wheat/blob/d580937d47a0083e177c0f9aa3effe22638ee139/Processors/MaskAligner.py#L29-L31); [SymptomTracker.py#L291](https://github.com/and-jonas/sympathique-wheat/blob/d580937d47a0083e177c0f9aa3effe22638ee139/Processors/SymptomTracker.py#L291); [utils/base.py#L960](https://github.com/and-jonas/sympathique-wheat/blob/d580937d47a0083e177c0f9aa3effe22638ee139/utils/base.py#L960) | Verified in author code; observed in `ESWW0070020_1` |
| `255` | `6` (`det_mask == 2` + 4) | `5` | Rust pustules (point class) | [MaskAligner.py#L29-L31](https://github.com/and-jonas/sympathique-wheat/blob/d580937d47a0083e177c0f9aa3effe22638ee139/Processors/MaskAligner.py#L29-L31); [SymptomTracker.py#L292-L294](https://github.com/and-jonas/sympathique-wheat/blob/d580937d47a0083e177c0f9aa3effe22638ee139/Processors/SymptomTracker.py#L292-L294) | Verified in author code; observed in `ESWW0070020_1` |

### Project Convention Rule
- Project internal codes `0–5` are a **project-internal compact convention** for the 6 observed classes (`0, 42, 85, 127, 212, 255`) and must not be confused with the author's non-contiguous pre-scaling codes (`0, 1, 2, 3, 5, 6`).
- Any pipeline ingesting additional ETH sequences must assert that observed pixel values are a subset of `{0, 42, 85, 127, 212, 255}` and halt/report if `170` or any other unexpected value is encountered.

---

## 3. Leaf-Level Reference Metrics in Author Code (`SymptomTracker.py`)

The metrics below are **reference definitions traced directly from the author's code** at [SymptomTracker.py#L283-L298](https://github.com/and-jonas/sympathique-wheat/blob/d580937d47a0083e177c0f9aa3effe22638ee139/Processors/SymptomTracker.py#L283-L298). Recording them here does **not** mean the project has finalized `placl` as its primary severity target.

- `la_tot = (H * W) - count(frame_ == 0)` — total non-background pixels in the ROI.
- `la_healthy = count(frame_ == 42)` — healthy leaf pixels.
- `la_damaged = count((frame_ != 0) & (frame_ != 42))` — all non-background, non-healthy pixels (includes `85`, `127`, `212`, `255`, and any other non-zero/non-42 value).
- `la_insect = count(frame_ == 127)` — insect-damage pixels.
- `n_pycn = count(frame_ == 212)` — raw pixel count of value `212`.
- `n_rust`: coordinates of `frame_ == 255` are greedily deduplicated via `base_utils.filter_points(x, y, min_distance=7)` ([utils/base.py#L271-L291](https://github.com/and-jonas/sympathique-wheat/blob/d580937d47a0083e177c0f9aa3effe22638ee139/utils/base.py#L271-L291)), retaining one point per 7-pixel Euclidean neighborhood, then `n_rust = len(rust_point_list)`.
- **`placl` (reference metric from author code):**
  ```python
  placl = count((frame_ == 85) | (frame_ == 212)) / (la_tot - la_insect)
  ```
  - **Numerator:** includes **only `85` (lesion) and `212` (pycnidia)**.
  - **Denominator:** `la_tot - la_insect` (all ROI pixels except `0` and `127`, i.e., `{42, 85, 212, 255}` among observed values).
  - **Treatment of `255` (rust pustules):** `255` is **included in the denominator (`la_tot - la_insect`)** and in `la_damaged`, but is **excluded from the numerator of `placl`**. Thus, `placl` captures necrotic lesion + pycnidia coverage rather than rust pustule area.
- `pycn_density = n_pycn / (la_tot - la_insect)` and `rust_density = n_rust / (la_tot - la_insect)`.

### Documented Discrepancy in Insect-Damage Exclusion (`153` vs `127`)
- At [SymptomTracker.py#L171-L173](https://github.com/and-jonas/sympathique-wheat/blob/d580937d47a0083e177c0f9aa3effe22638ee139/Processors/SymptomTracker.py#L171-L173), `# get leaf mask (without insect damage!)` filters `(frame_ >= 41) & (frame_ != 153)`. Because published masks encode insect damage at `127` (`floor(3 * 255 / 6)`) rather than `153` (`3 * 255 / 5`), pixel value `127` is **not** excluded from `mask_leaf`.
- **Affected downstream outputs:** `leaf_checker = mask_leaf * leaf_mask` ([L212-L214](https://github.com/and-jonas/sympathique-wheat/blob/d580937d47a0083e177c0f9aa3effe22638ee139/Processors/SymptomTracker.py#L212-L214)) and lesion-level perimeter/expansion features computed via `lesion_utils.spline_contours(..., mask_leaf=leaf_checker, ...)` ([L439-L453](https://github.com/and-jonas/sympathique-wheat/blob/d580937d47a0083e177c0f9aa3effe22638ee139/Processors/SymptomTracker.py#L439-L453)).
- **Unaffected outputs:** leaf-level summary metrics at [L284-L298](https://github.com/and-jonas/sympathique-wheat/blob/d580937d47a0083e177c0f9aa3effe22638ee139/Processors/SymptomTracker.py#L284-L298) (`la_tot`, `la_damaged`, `la_healthy`, `la_insect`, `placl`, `pycn_density`, `rust_density`), which read `frame_` directly and use `frame_ == 127` for `la_insect`.

---

## 4. Distinction Between Frame-Level `placl` and Field Reference Assessments (`meta` `conditional severity`)

Two separate field-assessment protocols must be distinguished from per-frame `placl` in the ETH image sequences:

### A. 2019 Field Protocol (Anderegg et al., 2019)
The *Scientific Data* (2026) *Data Records* section notes that the ETH `meta` directory includes field *incidence* and *conditional severity* reference data referencing the protocol of Anderegg et al. (2019), *Front. Plant Sci.* 10:1355 (`https://doi.org/10.3389/fpls.2019.01355`, *STB Disease Assessment*).

- **Unit & method (Anderegg et al., 2019):** **Plot-level per leaf layer** (`Fl0`, `Fl1`, `Fl2`), measured destructively by sampling **8 symptomatic leaves per plot** (in inoculated plots when visual incidence on 30 tillers ≥ 1/3), flatbed scanning in the lab, and extracting PLACL via HSV color-space thresholding (OpenCV 3.0.0) at `t2` and `t3` only (to avoid later physiological senescence).

### B. 2022–2023 Reference Assessment in A2 (Anderegg et al., *Phytopathology*)
Separately, A2 (Anderegg et al., *Phytopathology*, `https://doi.org/10.1094/PHYTO-05-25-0187-R`, Materials and Methods pp. 92–93) describes the 2022–2023 plot-level reference assessment protocol:

- **Schedule & incidence unit:** **2022–2023** across **five assessment dates**; visual **incidence** scored on **30 leaves per plot per leaf layer**.
- **Conditional severity unit & segmentation:** destructive sampling of **8 infected leaves per sampled leaf layer**, flatbed scanning, and symptom segmentation using **Zenkl et al. (2025)** segmentation (distinct from the 2019 HSV thresholding protocol).
- **Incidence thresholds & missingness:** conditional severity sampling was triggered by visual incidence thresholds of **0.33 in 2022** and **0.20 in 2023**. Because low-incidence plots/layers were not sampled for conditional severity, **low-incidence missingness is likely nonrandom** and must not be treated as missing at random.

### C. Non-Equivalence to ETH Frame-Level Ground Truth
- Neither the 2019 protocol nor the 2022–2023 A2 protocol provides 1-to-1 per-frame ground truth for individual field-imaged leaves (`leaf_UID` / `file_id`): both use destructively sampled leaves, different imaging/segmentation workflows, and plot/layer-level aggregation.
- Neither source supplies ordinal **Grade 1–4 cut-offs**. They may serve only as plot/layer/genotype-level context, not per-frame ground truth.
- *(Local inventory note: `datasets/eth/meta/` locally contains `experimental_design.csv`, `heading_date.csv`, and `weather_covariates.csv`; no incidence/conditional severity CSV is currently present locally.)*

---

## 5. Verification Evidence & Observations on Inspected Samples (`ESWW0070020_1`)

All findings below apply only to the single inspected sequence **`ESWW0070020_1`** (14 frames in `mask_aligned/piecewise/` and `result/piecewise/`), with pixel-level and visual checks on **4 late-stage frames** (`20230604_132542`, `20230606_084622`, `20230607_162917`, `20230608_162957`).

### A. Overlay-vs-Mask Coordinate Consistency (4 Late-Stage Frames)
- Across all 4 inspected late-stage frames (`4999 × 791` = `3,954,209` pixels each), pixel-by-pixel verification between `overlay_piecewise/*_overlay.png` and raw `mask_aligned/piecewise/*.png` recorded **`0` mismatched pixels (`0 / 3,954,209`)**.
- All 6 expected values (`0, 42, 85, 127, 212, 255`) appeared in all 4 frames; `170` and any other unexpected pixel values were absent (`NONE`) across all 14 frames of `ESWW0070020_1`.

### B. Separate Observations Against Aligned Leaf JPGs (`result/piecewise/*.JPG`)
- **Boundary and lesion correspondence:** On the 4 inspected late-stage frames, the `0`/non-`0` boundary follows the aligned leaf edges and the elongated tear near the upper-right margin (`x ≈ 3100..4100, y ≈ 20..50`). Regions with value `85` correspond closely to distinct yellowish-brown necrotic patches (`meanRGB` with `G − R` between `−11.9` and `−22.2`), whereas `42` corresponds to green leaf tissue (`G − R` between `+22.7` and `+31.7`).
- **Point classes (`212` and `255`):**
  - On the 4 inspected late-stage frames, pixels with value `212` had at least one pixel with value `85`, and at least as many `85` pixels as `42` pixels (criterion `n85 >= n42 && n85 > 0`) in their 3×3 neighborhood for `313/322` (`20230604`), `502/506` (`20230606`), `710/720` (`20230607`), and `1,148/1,155` (`20230608`) pixels, with darker mean RGB than surrounding `85` regions.
  - Pixels with value `255` (`22`–`33` px/frame) fell mostly in `42`-majority 3×3 neighborhoods (`21/22` to `30/32`) with strongly orange-brown local RGB (`G − R` between `−47.5` and `−66.3`).
- **Empirical observations requiring caution (causes and appropriate labels left open):**
  1. **White oval mark (`x ≈ 3200, y ≈ 550..680`):** Visible across the 4 late-stage frames; only a tiny patch at its lower edge received value `127` in some frames while most of the mark carried value `42`. The physical/biological cause of this mark and its proper ground-truth label remain **open / unverified**.
  2. **Faint yellowish halos around necrotic patches:** Surrounding chlorotic zones around several `85` regions and faint pale spots on the left half of the leaf were not assigned `85`. Whether these represent early chlorosis, senescence, or non-lesion variation is **unverified**.
  3. **Frame-to-frame area fluctuation of `127`:** Pixel counts of `127` fluctuated across consecutive days (`863` on `06/04` → `1,978` on `06/06` → `380` on `06/07` → `1,990` on `06/08`); the cause of this fluctuation has not been determined.
  4. **Edge stretching near bottom-right margin (`20230608_162957`, `x ≈ 3800..4200, y ≈ 740..790`):** Visible piecewise-warping distortion along the bottom border of `result/piecewise/20230608_162957_ESWW0070020_1.JPG` adjacent to a `85` region.

### C. PLACL Numerical Cross-Check (`ESWW0070020_1` Only)
- **Sources compared:** 14 raw 8-bit grayscale masks in `datasets/eth/processed/reg/ESWW0070020_1/mask_aligned/piecewise/*.png` (`4999 × 791`) vs. 14 rows for `leaf_UID == "ESWW0070020_1"` in `datasets/eth/processed/res/dataset_2023/data_leaf.rds`.
- **Join key & units:** Joined 1-to-1 by file stem (`Path(file_id).stem == mask_path.stem`, where RDS `file_id` carries a `.txt` suffix). Both recalculated `placl = (n85 + n212) / (H × W − n0 − n127)` and RDS `placl` are dimensionless ratios in `[0, 1]`.
- **Result:** **`14 / 14`** paired and matched within tolerance `1e-12`, with maximum absolute difference **`0.000e+00`** in `float64` (`0` missing/duplicate keys, `0` zero denominators, `0` missing RDS values, `0` unexpected pixel values).
- **Scope:** Limited to the 14 frames of `ESWW0070020_1`.

---

## 6. Draft Multi-Label Pathogen Protocol and K2 Counting Rule

> **Status:** Draft only — no pathogen labels have been assigned yet, and the primary severity metric and ordinal Grade 1–4 thresholds (`θ`) remain `PENDING`.

Because ETH field leaves frequently exhibit natural and mixed infections and no authoritative per-sequence pathogen table is present in the inspected metadata or RDS files, Section 6 outlines a multi-label annotation design:

1. **Label schema (per `leaf_UID`, per target pathogen):**
   - Record an explicit three-state label for each target pathogen on each `leaf_UID`: `present`, `absent`, or `unknown`.
   - Record provenance metadata alongside every label: evidence **source** (e.g., author-provided annotation file, domain-expert visual inspection, or diagnostic assay) and **annotation unit and time** (specific `file_id`/timestamp, full sequence window, or external assessment date).
2. **Strict absence rule:**
   - The absence of an observed symptom marker is **not** verified pathogen absence (`no observed marker != verified absence`).
   - Assign `absent` only when explicit domain-expert verification criteria are met; otherwise record `unknown`.
3. **Prohibited proxy label generation:**
   - Automated symptom markers (`n_pycn`, `n_rust`, pixel values `212`/`255`) and plot-level experimental treatments (`trt`, `inoculation_treatment`, `fungicide_treatment`) **must not** be used to generate ground-truth pathogen labels.
4. **Draft K2 counting rule:**
   - Count **distinct verified-positive sequences** (`leaf_UID`) per pathogen.
   - Under a multi-label formulation, a verified **co-infected** sequence may contribute to the verified-positive count of each pathogen for which it has a verified `present` label.
   - Alongside per-pathogen positive counts, always report counts of verified `absent`, `unknown`, mixed/co-infected sequences, and per-season breakdowns (2023 and 2024).
   - **Open decision:** the operational definition of the K2 threshold (`>= 100` sequences per pathogen) remains to be finalized — specifically whether co-infected sequences count toward each pathogen's minimum or whether single-pathogen or per-season minimums are required.

---

## 7. Open Decisions & `PENDING` Items

| Decision Item | Current Status | Notes / Requirements Before Closing |
|---|---|---|
| **Primary severity metric** | **`PENDING`** | `placl` is documented as an author-code reference metric and has completed numerical cross-checking against `data_leaf.rds` on sample sequence `ESWW0070020_1` (`14/14` matched). The choice of the project's primary severity metric (e.g., `placl`, `la_damaged_f`, or a multi-metric formulation accounting for rust `255`) remains **`PENDING`**. |
| **Ordinal severity Grade 1–4 & threshold `θ`** | **`PENDING`** | Neither `Readme.txt`, *Scientific Data* (2026), `sympathique-wheat`, Anderegg et al. (2019), nor A2 (`10.1094/PHYTO-05-25-0187-R`) publishes Grade 1–4 cut-offs for `placl` or `la_damaged_f`. The project's primary severity metric and Grade assignment rules have not yet been finalized; requires evidence-based selection and domain-expert validation. |
| **Per-sequence pathogen ground-truth labels (`pathogens`)** | **`PENDING` / Blocked** | `data_leaf.rds` and `experimental_design.csv` lack authoritative per-sequence pathogen diagnoses; automated symptom markers (`n_pycn`, `n_rust`) and plot treatments cannot generate labels. A draft multi-label protocol and K2 counting rule are documented in Section 6; no labels have been assigned yet. |
| **Senescence vs. disease separation** | **`PENDING`** | Automated masks (`85`) do not guarantee exclusion of physiological senescence; late-season frames require explicit handling/auditing. |
| **Pixel value `170` (`k = 4`)** | **Unverified / Unassigned** | Absent from all 14 masks of `ESWW0070020_1`. Must be flagged and verified if encountered in other sequences. |
| **Exact commit used to generate published ETH masks** | **Unverified** | Only commit `d580937d47a0083e177c0f9aa3effe22638ee139` has been inspected; confirmation from dataset authors would be required for exact build provenance. |
