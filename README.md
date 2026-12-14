# Context-Aware Edge AIoT Plant Pathology

Repository for Sprint 1/2 metadata auditing, ETH Wheat Leaf index construction, weather timestamp alignment and coverage checks, label-definition documentation, and K3 preflight planning.

## Current Scope and Status

- **Working scope:** On the local machine, S01 uses limited metadata and one aligned image/mask sample (`ESWW0070020_1`). On Google Colab (Tesla T4, Option A), 14 raw images of `ESWW0070020_1` were processed through leaf and lesion tracking across a four-stage source run and a Stage 06 retry using verified outputs from the earlier stages. Full-dataset download and processing (school-machine Option B) have not been performed. Execution details, runtime adapters, and code corrections are recorded in [docs/k3_execution_report.md](docs/k3_execution_report.md).
- **Dataset boundary:** No dataset files are committed to Git (`/datasets/eth/` is gitignored). External station export archives (`covar_data_position_id_.zip`) and the author's R script (`prep_meteodat.R`) remain outside Git.
- **Separate author toolkit:** This repository covers the lightweight Python metadata, weather, and test workflows only. The author's image/mask processing pipeline (`https://github.com/and-jonas/sympathique-wheat`) requires a separate deep-learning environment (`torch`, `ultralytics`, `leaf-toolkit`) and model weights not installed here; see [docs/k3_run_plan.md](docs/k3_run_plan.md).
- **Environment:** Direct dependencies pinned in [requirements.txt](requirements.txt) (`numpy==2.5.4`, `pandas==3.0.6`, `pyreadr==0.5.7`, `pytest==9.1.1`; not a full transitive lockfile). Clean install verified on `2026-12-04` in a fresh Windows PowerShell `.venv` (`Python 3.14.6`; `pip check`: no broken requirements). `Pillow` is excluded because current modules do not use it.
- **Verification status (2026-12-04 working tree):**
  - Local system environment (with local metadata): `30 passed in 6.50s`.
  - Fresh isolated `.venv` (`Python 3.14.6`, with local metadata): `30 passed in 4.23s`.
  - Fresh isolated `.venv` on a source-only snapshot (`data/` and `tests/` copied without `datasets/`; not a fresh Git clone): `26 passed, 4 skipped in 2.24s` (3 index tests require local RDS/design; 1 loader test requires local weather CSV; 0 failed).

## Setup (Windows PowerShell)

Create and activate a local `.venv` (`/.venv/` is gitignored) and install the direct dependency pins (clean install verified on Windows PowerShell with `Python 3.14.6`):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Minimal Local Data Layout

Full-dataset image downloads are **not required** for metadata checks or `pytest`. Place only the needed local metadata files under `datasets/eth/` (gitignored):

```text
datasets/eth/
├── meta/
│   ├── experimental_design.csv        # eth_index, metadata tests
│   ├── heading_date.csv               # optional for eth_index; required for --include-local-sizes
│   └── weather_covariates.csv         # weather, weather_coverage, weather_reconciliation, metadata tests
└── processed/
    ├── res/dataset_2023/data_leaf.rds # eth_index, weather_coverage, metadata tests (or dataset_2024/)
    └── reg/ESWW0070020_1/             # only for weather_reconciliation --include-local-sizes
        ├── crop/*.JPG
        ├── result/piecewise/*.JPG
        └── mask_aligned/piecewise/*.png
```

## Weather Semantics, Metrics, and K2 Status

- **`data.weather.load_station()`:** Loads all **12,073** hourly UTC records from `weather_covariates.csv` (including the 503 confirmed midnight date-only rows as `00:00:00 UTC`), rejects malformed, off-hour, or duplicate normalized UTC timestamps, and normalizes non-finite `T`/`RH` values to `NaN`.
- **`data.weather.select_completed_hours(station, prediction_time)`:** Enforces `timestamp + 1h <= prediction_time` (per author confirmation 2026-12-03 that each hourly timestamp labels interval start `[t, t+1h)`) with finite paired `(T, RH)` and no timestamp shifting. This is a **necessary temporal cutoff only**, not proof of operational release availability (station transmission/publication delay is unknown).
- **Weather metrics:**
  - `data.weather_coverage` reports descriptive sequence-interval **hour-label availability** of finite `(T, RH)` over whole UTC hour-start labels `ceil(first)..floor(last)` (the last represented interval `[floor(last), floor(last)+1h)` can extend after the last image), separately from image-observation-hour coverage (`floor(camera_utc, 1h)`).
  - `data.eth_index.audit_eth_dataset()` retains legacy timestamp-only observation-hour `weather_coverage_pct` for compatibility and always sets `k2_weather_met` and `k2_sequences_met` to `None`.
- **K2 status:** **Unresolved.** Physical station clock provenance and verified per-pathogen sequence counts remain open (total sequences do not equal per-pathogen counts).

## Commands

Run from the repository root:

```powershell
# Build and summarize the ETH leaf sequence index
# Requires: meta/experimental_design.csv, processed/res/dataset_2023|2024/data_leaf.rds
python -B -m data.eth_index

# Load all 12,073 published hourly weather records on the UTC working basis
# Requires: meta/weather_covariates.csv
python -B -m data.weather

# Compute descriptive sequence-interval hour-label availability and observation-hour coverage
# Requires: processed/res/dataset_2023|2024/data_leaf.rds, meta/weather_covariates.csv
python -B -m data.weather_coverage

# Reconcile external hourly station exports against published weather CSV
# Requires: meta/weather_covariates.csv + external ZIP outside Git
python -B -m data.weather_reconciliation --zip "$env:USERPROFILE/Downloads/covar_data_position_id_.zip"

# Optional: include ESWW0070020_1 local byte inventory (requires all ESWW0070020_1 sample files, all three meta CSVs, and data_leaf.rds)
python -B -m data.weather_reconciliation --zip "$env:USERPROFILE/Downloads/covar_data_position_id_.zip" --include-local-sizes

# Run unit and metadata tests without writing bytecode or pytest cache
# Full dataset not required; metadata-backed tests skip only when local CSV/RDS inputs are absent
python -B -m pytest -q -p no:cacheprovider
```

### Test Behavior

- Synthetic and logic tests always run regardless of local dataset presence.
- Real-metadata tests in `tests/test_index.py` skip only when their required local CSV/RDS files are absent; missing dependencies (`pyreadr`) or invalid existing schemas fail.

## Documentation

- [docs/dataset_audit.md](docs/dataset_audit.md) — ETH dataset audit, weather timestamp/coverage analysis, hardware snapshot, S01 gate status, and preserved 2026-10-18 validation record.
- [docs/decision_log.md](docs/decision_log.md) — Chronological decision and experiment log.
- [docs/label_definition.md](docs/label_definition.md) — Aligned mask pixel mapping, `SymptomTracker.py` reference metrics, 2019 vs. A2 (2022–2023) field assessment protocols, and draft multi-label pathogen protocol.
- [docs/weather_reconciliation.md](docs/weather_reconciliation.md) — Hourly station export reconciliation summary and local sample byte inventory.
- [docs/k3_run_plan.md](docs/k3_run_plan.md) — K3 pipeline reproduction plan, dependency/path audit, and logging requirements, linked to the Option A execution report.
- [docs/k3_execution_report.md](docs/k3_execution_report.md) — Technical execution record for the Colab Option A single-sequence run (`ESWW0070020_1`): trial history (2026-12-06 to 2026-12-09), hardware/disk/runtime telemetry, runtime adapters, numerical corrections, checksums, and limitations.
- [tools/k3/README.md](tools/k3/README.md) — K3 Colab runner scripts, template and executed notebooks, and offline tests.
