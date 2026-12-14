# K3 Single-Sequence Colab Runner Kit (`tools/k3/`)

Packaged scripts, notebooks, and offline tests used for the Google Colab Option A run of sequence `ESWW0070020_1` (see [../../docs/k3_execution_report.md](../../docs/k3_execution_report.md)).

## Contents

- **Runtime companion files (upload together to `/content` on Colab):**
  - `k3_one_sequence.py` — Stage runner (`01_detect`, `03_align_img`, `04_predict`, `05_align_msk`, `06_track`), runtime compatibility adapters (`np.NAN`, `cv2.SIFT_create`, `np.in1d`, `select_roi` `int16`/255), `float64_v1` distance-profile precision fix, and output validators.
  - `k3_supervisor.py` — Supervised execution, Drive mount checks, observed SHA-256 asset verification, periodic Drive sync, ZIP packaging, and `evidence_checksums.json` verification.
  - `k3_crop_coordinates.py` — `original_roi_v1` crop coordinate helper and Stage 05 mask-embedding adapter.
  - `colab_probe.py` — Environment, GPU, disk, RAM, and package probe.
  - `eth_raw_metadata.json` — Remote ETH WebDAV folder inventory for 2023 raw sequences.
- **Notebooks:**
  - `S01_K3_CorrectedCrop_20261208.ipynb` — Clean template notebook for a full 2023 run (`original_roi_v1`).
  - `S01_K3_RetryDistance_20261209.ipynb` — Clean template notebook for a Stage 06 retry from verified four-stage source outputs (`float64_v1`).
  - `executed_notebooks/S01_K3_RetryDistance_20261209.ipynb` — Saved Colab notebook from run `20261209T164557842324Z_retry06_distance` with all 7 cell outputs preserved.
- **Offline tests (`tests/`):** Synthetic behavior, notebook-binding, guard, and compatibility unit tests (`_k3_test_env.py` + `conftest.py` handle portable imports and optional-dependency skips).

## Running on Google Colab

1. Upload the five companion files (`k3_one_sequence.py`, `k3_supervisor.py`, `k3_crop_coordinates.py`, `colab_probe.py`, `eth_raw_metadata.json`) to `/content` in the same directory so sibling imports and `APPROVED_SCRIPT_HASHES` checks match.
2. Open `S01_K3_CorrectedCrop_20261208.ipynb` (for a full run) or `S01_K3_RetryDistance_20261209.ipynb` (for a Stage 06 retry) in Google Colab with a GPU runtime.
3. Run cells sequentially; downloaded assets, `Output/`, and result ZIPs are stored on Google Drive.

## Running Offline K3 Tests Locally

Run from the repository root (without writing bytecode or pytest cache):

```powershell
python -B -m pytest -q -p no:cacheprovider tools/k3/tests
```

- Core synthetic tests run with only the repository's `requirements.txt` (`numpy`, `pandas`, `pyreadr`, `pytest`).
- **Optional `Pillow`:** PNG/JPEG pixel tests are skipped when `Pillow` is not installed.
- **Optional pinned author checkout:** Pinned-source adapter tests (`test_k3_crop_coordinates.py`, `test_k3_distance_precision.py`, `test_k3_sift_compat.py`) look for a sibling `sympathique-wheat` checkout at pinned commit `d580937d47a0083e177c0f9aa3effe22638ee139` (or `SYMPATHIQUE_WHEAT_DIR` if set) and are skipped when not present.
- These offline tests use synthetic and mocked inputs rather than real model inference or Colab.
