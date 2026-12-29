# Gate M1 — Data and labels

29 December 2026 · Data and labels only. The decision will be recorded in [Issue #2](https://github.com/stevenhuynh87/phuonganh-Context-Aware-Edge-AIoT-Plant-Pathology/issues/2#issuecomment-8157283236).

## 1. Gate M1 condition checklist

| Condition | Status | Evidence / current scope |
|---|---|---|
| Local ETH metadata and RDS index | **Met** | Metadata CSVs, RDS tables, and one sample sequence (`ESWW0070020_1`: 14 aligned JPGs and 14 masks) are stored locally. `data.eth_index` indexes 11,768 rows across 1,029 `leaf_UID` sequences from the RDS metadata ([dataset_audit.md](dataset_audit.md)). |
| Full ETH dataset and K3 storage | **Not met** | Full published images and masks are not yet local, and K3 storage is not yet in place ([dataset_audit.md](dataset_audit.md)). |
| Published weather coverage | **Met** | 100% hour-label coverage (`337,822 / 337,822` sequence-hours across 1,025 multi-frame sequences, excluding 4 singletons; `11,768 / 11,768` image-hours) on a UTC working basis with start-labelled hourly rows (`12,073` rows, `0` missing T/RH; station clock inferred as UTC, 86 hours forward-filled) ([dataset_audit.md](dataset_audit.md)). |
| Cross-season split manifests and leakage checks | **Met** | Deterministic `plot_UID`-grouped, `trt`-stratified split manifests (seed `42`) pass all verification checks (`8 passed`, zero plot or leaf overlap, strict 2023 vs. 2024 season split; [placl_split_plan.md](placl_split_plan.md), [gate_M1_split_tests.txt](gate_M1_split_tests.txt)). |
| Continuous PLACL target definition (first experiment) | **Met** | Defined from published `data_leaf.rds` as `(necrotic lesions [85] + pycnidia [212]) / (la_tot - la_insect)`, excluding rust pustules (`255`) from the numerator while keeping them in the denominator, with latest-observed PLACL persistence as the baseline ([placl_target_proposal.md](placl_target_proposal.md), [label_definition.md](label_definition.md)). |
| Verified pathogen labels and validated Grades 1–4 | **Not met** *(deferred)* | The inspected metadata and RDS tables contain no per-sequence pathogen diagnoses (symptoms and treatments are not pathogen labels), and Grade 1–4 cut-offs for frame-level PLACL remain unvalidated. Both are deferred until verified labels and thresholds are available ([placl_target_proposal.md](placl_target_proposal.md), [label_definition.md](label_definition.md)). |
| Weather features, window alignment, and tests | **Not met** | Target **4 January 2027**. The causal weather cutoff is tested, while new weather features, window alignment, and their tests remain pending. |
| Literature matrix (≥30 papers) and novelty synthesis | **Not met** | Target **6 January 2027**. Currently 15 entries ([dataset_audit.md](dataset_audit.md)). |
| 50-sequence pilot execution | **Not met** | Target **8 January 2027**. I will run the pilot on Google Colab using published images, masks, and `data_leaf.rds` as input, starting with 3–5 sequences to measure wall time and storage per sequence and saving outputs to Google Drive after each sequence. |

## 2. Cross-season split summary

The split design follows [placl_split_plan.md](placl_split_plan.md) and is implemented in [data/splits.py](../data/splits.py). It generates [splits/manifest.json](../splits/manifest.json), [splits/train.json](../splits/train.json), [splits/val.json](../splits/val.json), and [splits/test.json](../splits/test.json), all verified by [tests/test_splits.py](../tests/test_splits.py).

- **Grouping and held-out test set:** All leaves from a `plot_UID` stay in the same split before pair matching, with zero `plot_UID` or `leaf_UID` overlap. The entire **2023–24 season (2024 harvest)** is held out as `test` and excluded from normalization fitting, feature selection, tuning, and early stopping.
- **2022–23 (`2023` harvest) stratification vs. 15% target:** The 37 plots from 2022–23 are stratified by `trt` from `experimental_design.csv` and ordered deterministically by `SHA256("42:" + plot_UID)` (seed `42`, tie-breaking by `plot_UID`), with the first `round(n / 5)` plots per stratum assigned to `val`:
  - `0F0I`: 1 of 4 plots (10 val / 28 train leaves)
  - `0FI1`: 4 of 20 plots (59 val / 158 train leaves)
  - `F0I`: 1 of 3 plots (10 val / 20 train leaves)
  - `FI2`: 2 of 10 plots (20 val / 80 train leaves)
  - I used `round(n / 5)` per `trt` so that all four treatments appear in `val`, including the small `0F0I` and `F0I` strata. This assigns `1 + 4 + 1 + 2 = 8 / 37 = 21.62%` of 2023 plots (`99 / 385 = 25.71%` of 2023 leaves) to `val`, compared with the roadmap's 15% validation target (`+6.62` percentage points by plots).

Each horizon column reports `distinct leaves with ≥1 pair / valid pairs`.

| Split | Growing season (harvest) | Plots | Assigned leaves | Frames | Any-pair / zero-pair leaves | +24h | +48h | +72h | Total pairs |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `train` | 2022–23 (2023 harvest) | 29 | 286 | 3,868 | 286 / 0 | 286 / 2,568 | 285 / 2,399 | 285 / 2,217 | 7,184 |
| `val` | 2022–23 (2023 harvest) | 8 | 99 | 1,444 | 98 / 1 | 98 / 1,008 | 98 / 884 | 98 / 829 | 2,721 |
| `test` | 2023–24 (2024 harvest) | 58 | 644 | 6,456 | 620 / 24 | 619 / 4,607 | 619 / 3,996 | 613 / 3,722 | 12,325 |
| **Total** | **2022–23 & 2023–24 (2023–2024 harvests)** | **95** | **1,029** | **11,768** | **1,004 / 25** | **1,003 / 8,183** | **1,002 / 7,279** | **996 / 6,768** | **22,230** |

**Leaf and pair-matching notes:**

- All 1,029 assigned leaves remain in the manifests: 1,004 have at least one valid pair across `+24h`, `+48h`, and `+72h`, while 25 have none (4 singletons with one timestamp and 21 multi-frame leaves whose intervals fall outside all three windows).
- Across horizons, 1,003 leaves have pairs at `+24h`, 1,002 at `+48h`, and 996 at `+72h`. Overall, 1,004 leaves have at least one pair (one more than at `+24h`) because `ESWW0090227_1` (in `test`) has valid pairs only at `+48h`.
- Pairs use inclusive `±6h` windows (`[18, 30]`, `[42, 54]`, and `[66, 78]` hours) on exact timestamps, selecting the nearest future frame (breaking ties by earlier timestamp, then `file_id`) with finite `placl` in `[0, 1]` at both endpoints.
- These counts reflect RDS timestamps and finite PLACL values only; they do not yet account for history length, image availability and quality checks, or weather-window alignment.

## 3. Descriptive PLACL distribution by split

The table below summarizes dimensionless PLACL values in `[0, 1]` across **all frames counted once per split** (including frames from zero-pair leaves), with linear quantiles (`interpolation="linear"`) rounded to six decimal places. These statistics are descriptive only and are not used for model selection or test-set decisions.

| Split | Frames | Min | Q1 | Median | Q3 | Max | Mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| `train` | 3,868 | 0.000000 | 0.000604 | 0.005232 | 0.031971 | 0.995339 | 0.048613 |
| `val` | 1,444 | 0.000000 | 0.002603 | 0.012122 | 0.053840 | 0.995322 | 0.070752 |
| `test` | 6,456 | 0.000000 | 0.001296 | 0.009257 | 0.045059 | 0.971976 | 0.054936 |

All records come from `datasets/eth/processed/res/dataset_2023/data_leaf.rds`, which holds both 2023 and 2024 harvest records distinguished by timestamp (not concatenated with the identical 2024 copy). The script below computes this table from the repository root:

```python
import json
from pathlib import Path
import pandas as pd
from data.splits import load_leaf_and_design

# Loads the single dataset_2023/data_leaf.rds covering both harvest years by timestamp.
df, _ = load_leaf_and_design()
df["leaf_UID"] = df["leaf_UID"].astype(str).str.strip()
df["placl"] = pd.to_numeric(df["placl"], errors="raise").astype("float64")

for name in ("train", "val", "test"):
    leaf_uids = set(
        json.loads(Path(f"splits/{name}.json").read_text(encoding="utf-8"))["leaf_UIDs"]
    )
    vals = df.loc[df["leaf_UID"].isin(leaf_uids), "placl"]
    q1, med, q3 = vals.quantile([0.25, 0.50, 0.75], interpolation="linear")
    print(
        f"{name:5s} n={len(vals):4d}  min={vals.min():.6f}  Q1={q1:.6f}  "
        f"median={med:.6f}  Q3={q3:.6f}  max={vals.max():.6f}  mean={vals.mean():.6f}"
    )
```

## 4. Split verification record

Test output is saved in [gate_M1_split_tests.txt](gate_M1_split_tests.txt).

- **Command:** `python -B -m pytest -v -p no:cacheprovider --color=no tests/test_splits.py`
- **Result:** `8 passed` (`4.36s`), covering SHA-256 `plot_UID` stratification and `round(n / 5)`, zero-pair leaf retention, pair-matching tie-breaks, row-order invariance, manifest round-trip, validation guards, leakage and provenance checks, and live-RDS reproduction.
- **Git provenance:** Tested at `HEAD` `c43dbd4`; split code and manifests committed at `4256e5a`.

## 5. Unresolved K3 risk

Running the raw pipeline on one sequence (`ESWW0070020_1`) in Colab produced outputs that still differ from the published 2023 `data_leaf.rds` table ([k3_execution_report.md](k3_execution_report.md), [PR #30](https://github.com/stevenhuynh87/phuonganh-Context-Aware-Edge-AIoT-Plant-Pathology/pull/30#issuecomment-8121902514)):

- **Baseline `la_tot` offset (~3.2%) and 189 px length difference:** Across the seven warped frames without major dark-pixel intrusion, Colab `la_tot` is `114,801`–`116,081` px below published RDS (`-3.17%` to `-3.22%`; `-3.76%` on unwarped `F01`). Colab aligned frames also measure `4,810 × 791` px compared with `4,999 × 791` px in the published masks, a `189` px difference along the leaf's length.
- **Larger drops on `F06` and `F12`:** Extra near-black pixels inside the leaf region coincide with larger `la_tot` drops beyond the ~3.2% baseline on `F06` (`-13.66%` `la_tot`, `-3.05%` `placl`) and `F12` (`-26.53%` `la_tot`, `-12.78%` `placl`), and also appear on `F05`, `F07`, `F09`, and `F11`. Because the ablations stopped before producing a full PLACL series, the cause is not confirmed yet.
- **Planned diagnostic checks:** The 50-sequence pilot will use published images, masks, and `data_leaf.rds` as input. By **6 January 2027**, I will compare the ROI coordinates and dimensions behind the `189` px gap and inspect background (`0`) pixels in the published `F06` and `F12` masks to check whether this discrepancy is limited to raw pipeline reruns.
