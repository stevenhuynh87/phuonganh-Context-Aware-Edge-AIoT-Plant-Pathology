"""Standalone S01 reconciliation of hourly station exports to published weather.

Reads the external author-supplied hourly station export ZIP in memory
(positions 72-76, excluding position 1, matching sorted R inputs [2:6]). Per
author correspondence (2026-12-03), the station logs minute-level observations
and these ZIP CSVs are already hourly exports where each timestamp labels the
beginning of its averaging interval [t, t+1h). This script reproduces
prep_meteodat.R by averaging TmpAir and RhAir from covariate.label across
positions at each exact hourly UTC timestamp using NA-propagating means,
performing a full outer join in time order, forward-filling each variable
independently (not minute-to-hour aggregation), and reconciling against the
published hourly CSV within an absolute tolerance of 1e-9 (no relative
tolerance).
"""

from __future__ import annotations

import argparse
import hashlib
import math
import re
import sys
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd

from data import weather

DEFAULT_DATASET_ROOT = weather.DEFAULT_DATA_ROOT
DEFAULT_WEATHER_CSV = DEFAULT_DATASET_ROOT / "meta" / weather.WEATHER_FILENAME
DEFAULT_ATOL = 1e-9

SELECTED_POSITION_IDS = (72, 73, 74, 75, 76)
POSITION_FILE_RE = re.compile(r"^covar_data_position_id_(\d+)_.*\.csv$")
RAW_UTC_RE = r"^\d{8}T\d{6}\+0000$"
REQUIRED_RAW_COLS = ("position.id", "timestamp", "value", "covariate.label")
TARGET_COVARIATES = ("TmpAir", "RhAir")
NA_TOKENS = ("", "NA", "NaN", "nan", "NULL", "null")

SMOKE_LEAF_UID = "ESWW0070020_1"
META_CSV_NAMES = (
    "experimental_design.csv",
    "heading_date.csv",
    "weather_covariates.csv",
)


def compute_sha256(path: Path) -> str:
    """Return lowercase hexadecimal SHA-256 checksum for a local file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def select_position_members(zf: zipfile.ZipFile) -> tuple[list[str], list[str]]:
    """Require exactly one CSV member for each position 72-76 in sorted order."""
    csv_members = sorted(
        name
        for name in zf.namelist()
        if not name.endswith("/")
        and not name.startswith("__MACOSX/")
        and Path(name).suffix.lower() == ".csv"
    )
    by_position: dict[int, list[str]] = {pos: [] for pos in SELECTED_POSITION_IDS}
    excluded: list[str] = []

    for member in csv_members:
        match = POSITION_FILE_RE.match(Path(member).name)
        if match and int(match.group(1)) in by_position:
            by_position[int(match.group(1))].append(member)
        else:
            excluded.append(member)

    duplicates = {pos: files for pos, files in by_position.items() if len(files) > 1}
    if duplicates:
        raise ValueError(
            f"Duplicate station CSV member(s) for position(s): {sorted(duplicates)}"
        )

    missing = [pos for pos, files in by_position.items() if not files]
    if missing:
        raise ValueError(
            f"Missing required station CSV member(s) for position(s): {missing}"
        )

    selected = [by_position[pos][0] for pos in SELECTED_POSITION_IDS]
    return selected, excluded


def _parse_numeric_values(raw_series: pd.Series, source_label: str) -> pd.Series:
    """Parse numeric station values, keeping NA tokens as NaN and rejecting garbage."""
    text = raw_series.astype("string").str.strip()
    is_na_token = text.isna() | text.isin(NA_TOKENS)
    numeric = pd.to_numeric(text.mask(is_na_token), errors="coerce")
    invalid = (~is_na_token) & numeric.isna()
    if invalid.any():
        bad = text.loc[invalid].head(5).tolist()
        raise ValueError(f"Non-numeric station value(s) in {source_label}: {bad}")
    if numeric.isin([float("inf"), float("-inf")]).any():
        raise ValueError(f"Non-finite station value(s) in {source_label}.")
    return numeric.astype("float64")


def load_raw_station_zip(
    zip_path: str | Path,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Read required position 72-76 CSVs from ZIP in memory without extraction."""
    archive_path = Path(zip_path)
    if not archive_path.is_file():
        raise FileNotFoundError(f"Raw station ZIP not found: {archive_path.name}")

    zip_sha256 = compute_sha256(archive_path)
    frames: list[pd.DataFrame] = []
    with zipfile.ZipFile(archive_path, "r") as zf:
        selected, excluded = select_position_members(zf)
        for member in selected:
            basename = Path(member).name
            expected_pos = int(POSITION_FILE_RE.match(basename).group(1))
            with zf.open(member, "r") as fh:
                df = pd.read_csv(
                    fh,
                    dtype={"timestamp": "string", "value": "string"},
                    keep_default_na=False,
                )
            if df.empty:
                raise ValueError(f"Selected station CSV is empty: {basename}")

            missing = set(REQUIRED_RAW_COLS) - set(df.columns)
            if missing:
                raise ValueError(
                    f"Station CSV {basename} missing required columns: {sorted(missing)}"
                )

            pos_vals = pd.to_numeric(df["position.id"], errors="coerce")
            if (
                pos_vals.isna().any()
                or (pos_vals % 1 != 0).any()
                or (pos_vals.astype(int) != expected_pos).any()
            ):
                raise ValueError(
                    f"Station CSV {basename} contains position.id not matching filename position {expected_pos}."
                )

            df["value"] = _parse_numeric_values(df["value"], basename)
            frames.append(df)

    raw_df = pd.concat(frames, ignore_index=True)
    if raw_df.empty:
        raise ValueError("Combined raw station dataset is empty.")

    metadata = {
        "zip_basename": archive_path.name,
        "zip_sha256": zip_sha256,
        "selected_files": [Path(m).name for m in selected],
        "excluded_files": [Path(m).name for m in excluded],
        "selected_file_count": len(selected),
        "excluded_file_count": len(excluded),
        "raw_row_count": int(len(raw_df)),
    }
    return raw_df, metadata


def _mean_na_propagating(df: pd.DataFrame, col_name: str) -> pd.Series:
    """Compute per-timestamp mean matching R mean(value) default (na.rm = FALSE)."""
    grouped = df.groupby("timestamp_utc", sort=True)["value"]
    means = grouped.mean()
    has_na = df["value"].isna().groupby(df["timestamp_utc"], sort=True).any()
    result = means.mask(has_na)
    result.name = col_name
    return result


def aggregate_raw_station(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate TmpAir and RhAir from covariate.label per whole UTC hour and ffill."""
    if raw_df.empty:
        raise ValueError("Raw station DataFrame is empty.")
    raw_df = raw_df.reset_index(drop=True)

    missing = set(REQUIRED_RAW_COLS) - set(raw_df.columns)
    if missing:
        raise ValueError(f"Raw station DataFrame missing columns: {sorted(missing)}")

    cov_labels = raw_df["covariate.label"].astype("string").str.strip()
    filtered = raw_df.loc[cov_labels.isin(TARGET_COVARIATES)].copy()
    if filtered.empty:
        raise ValueError("No TmpAir or RhAir records found in covariate.label.")
    filtered["_covariate"] = cov_labels.loc[filtered.index]

    if not pd.api.types.is_numeric_dtype(filtered["value"]):
        filtered["value"] = _parse_numeric_values(filtered["value"], "raw_df")
    elif filtered["value"].isin([float("inf"), float("-inf")]).any():
        raise ValueError("Non-finite station value(s) in raw_df.")

    ts_raw = filtered["timestamp"].astype("string").str.strip()
    valid_fmt = ts_raw.str.fullmatch(RAW_UTC_RE, na=False)
    if not valid_fmt.all():
        bad = ts_raw.loc[~valid_fmt].head(5).tolist()
        raise ValueError(
            "Raw station timestamps must be explicitly tagged UTC "
            f"(YYYYMMDDTHHMMSS+0000). Examples: {bad}"
        )

    ts_utc = pd.to_datetime(ts_raw, format="%Y%m%dT%H%M%S%z", errors="coerce", utc=True)
    if ts_utc.isna().any():
        bad = ts_raw.loc[ts_utc.isna()].head(5).tolist()
        raise ValueError(f"Invalid calendar timestamp(s) in raw station data: {bad}")

    off_hour = (ts_utc.dt.minute != 0) | (ts_utc.dt.second != 0)
    if off_hour.any():
        bad = ts_raw.loc[off_hour].head(5).tolist()
        raise ValueError(f"Off-hour raw station timestamp(s) rejected: {bad}")

    filtered["timestamp_utc"] = ts_utc.dt.as_unit("ns")

    tmp_rows = filtered.loc[filtered["_covariate"] == "TmpAir"]
    rh_rows = filtered.loc[filtered["_covariate"] == "RhAir"]
    if tmp_rows.empty or rh_rows.empty:
        raise ValueError("Both TmpAir and RhAir records are required in covariate.label.")

    tmp_means = _mean_na_propagating(tmp_rows, "mean_tmp")
    rh_means = _mean_na_propagating(rh_rows, "mean_rh")

    joined = pd.concat([tmp_means, rh_means], axis=1, join="outer").sort_index()
    tmp_na_before = joined["mean_tmp"].isna()
    rh_na_before = joined["mean_rh"].isna()

    joined["mean_tmp"] = joined["mean_tmp"].ffill()
    joined["mean_rh"] = joined["mean_rh"].ffill()

    joined["tmp_ffilled"] = tmp_na_before & joined["mean_tmp"].notna()
    joined["rh_ffilled"] = rh_na_before & joined["mean_rh"].notna()
    joined["both_ffilled"] = joined["tmp_ffilled"] & joined["rh_ffilled"]
    joined["any_unfilled_na"] = joined["mean_tmp"].isna() | joined["mean_rh"].isna()
    return joined


def reconcile_dataframes(
    raw_df: pd.DataFrame,
    published_df: pd.DataFrame,
    atol: float = DEFAULT_ATOL,
) -> dict[str, Any]:
    """Reconcile raw station records against published weather covariates."""
    if not math.isfinite(atol) or atol < 0:
        raise ValueError(f"Absolute tolerance must be finite and non-negative, got {atol}.")
    if published_df.empty:
        raise ValueError("Published weather CSV is empty.")
    published_df = published_df.reset_index(drop=True)

    raw_agg = aggregate_raw_station(raw_df)
    parsed_pub, _ = weather.parse_weather_timestamps_utc(published_df)

    ts_pub = parsed_pub["timestamp_utc"].dt.as_unit("ns")
    dup_mask = ts_pub.duplicated(keep=False)
    if dup_mask.any():
        dup_samples = [str(t) for t in ts_pub.loc[dup_mask].drop_duplicates().head(5)]
        raise ValueError(
            f"Published weather CSV contains {int(ts_pub.duplicated().sum())} duplicate "
            f"UTC timestamp(s). Examples: {dup_samples}"
        )

    is_date_only = (
        published_df["timestamp"]
        .astype("string")
        .str.strip()
        .str.fullmatch(r"\d{4}-\d{2}-\d{2}", na=False)
    )
    pub_work = pd.DataFrame(
        {
            "timestamp_utc": ts_pub,
            "pub_tmp": pd.to_numeric(published_df["mean_tmp"], errors="coerce"),
            "pub_rh": pd.to_numeric(published_df["mean_rh"], errors="coerce"),
            "is_date_only": is_date_only,
        }
    ).set_index("timestamp_utc").sort_index()

    raw_index = raw_agg.index
    pub_index = pub_work.index

    missing_in_published = raw_index.difference(pub_index)
    missing_in_raw = pub_index.difference(raw_index)
    common_index = pub_index.intersection(raw_index)

    raw_common = raw_agg.loc[common_index]
    pub_common = pub_work.loc[common_index]

    tmp_finite = (
        raw_common["mean_tmp"].notna()
        & pub_common["pub_tmp"].notna()
        & ~raw_common["mean_tmp"].isin([float("inf"), float("-inf")])
        & ~pub_common["pub_tmp"].isin([float("inf"), float("-inf")])
    )
    rh_finite = (
        raw_common["mean_rh"].notna()
        & pub_common["pub_rh"].notna()
        & ~raw_common["mean_rh"].isin([float("inf"), float("-inf")])
        & ~pub_common["pub_rh"].isin([float("inf"), float("-inf")])
    )

    abs_err_tmp = (raw_common["mean_tmp"] - pub_common["pub_tmp"]).abs()
    abs_err_rh = (raw_common["mean_rh"] - pub_common["pub_rh"]).abs()

    tmp_match = tmp_finite & (abs_err_tmp <= atol)
    rh_match = rh_finite & (abs_err_rh <= atol)
    joint_match = tmp_match & rh_match

    is_midnight_raw = (
        (raw_agg.index.hour == 0)
        & (raw_agg.index.minute == 0)
        & (raw_agg.index.second == 0)
    )
    unfilled_na_hours = int(raw_agg["any_unfilled_na"].sum())

    total_published = int(len(pub_work))
    explicit_published = int((~pub_work["is_date_only"]).sum())
    date_only_published = int(pub_work["is_date_only"].sum())
    total_raw = int(len(raw_agg))

    total_joint_matched = int(joint_match.sum())
    explicit_joint_matched = int((joint_match & ~pub_common["is_date_only"]).sum())
    date_only_joint_matched = int((joint_match & pub_common["is_date_only"]).sum())

    value_mismatches = int((~joint_match).sum())
    tmp_mismatches = int((~tmp_match).sum())
    rh_mismatches = int((~rh_match).sum())

    max_abs_err_tmp = (
        float(abs_err_tmp.loc[tmp_finite].max()) if tmp_finite.any() else None
    )
    max_abs_err_rh = (
        float(abs_err_rh.loc[rh_finite].max()) if rh_finite.any() else None
    )

    passed = (
        len(missing_in_published) == 0
        and len(missing_in_raw) == 0
        and value_mismatches == 0
        and unfilled_na_hours == 0
        and total_joint_matched == total_published
        and total_published == total_raw
        and total_published > 0
    )

    return {
        "passed": passed,
        "atol": atol,
        "raw_aggregated_hours": total_raw,
        "published_total_rows": total_published,
        "published_explicit_time_rows": explicit_published,
        "published_date_only_rows": date_only_published,
        "common_timestamp_count": int(len(common_index)),
        "total_joint_matched_rows": total_joint_matched,
        "explicit_time_joint_matched_rows": explicit_joint_matched,
        "date_only_midnight_joint_matched_rows": date_only_joint_matched,
        "unexpected_raw_station_hours": int(len(missing_in_published)),
        "missing_in_raw_hours": int(len(missing_in_raw)),
        "value_mismatch_rows": value_mismatches,
        "tmp_mismatch_rows": tmp_mismatches,
        "rh_mismatch_rows": rh_mismatches,
        "max_abs_err_tmp": max_abs_err_tmp,
        "max_abs_err_rh": max_abs_err_rh,
        "raw_ffill_tmp_hours": int(raw_agg["tmp_ffilled"].sum()),
        "raw_ffill_rh_hours": int(raw_agg["rh_ffilled"].sum()),
        "raw_ffill_both_hours": int(raw_agg["both_ffilled"].sum()),
        "raw_ffill_both_midnight_hours": int(
            (raw_agg["both_ffilled"] & is_midnight_raw).sum()
        ),
        "raw_unfilled_na_hours": unfilled_na_hours,
        "first_utc": str(raw_agg.index.min()),
        "last_utc": str(raw_agg.index.max()),
    }


def reconcile_weather_files(
    zip_path: str | Path,
    weather_csv: str | Path = DEFAULT_WEATHER_CSV,
    atol: float = DEFAULT_ATOL,
) -> dict[str, Any]:
    """Run full reconciliation from external ZIP archive and published CSV path."""
    csv_path = Path(weather_csv)
    if not csv_path.is_file():
        raise FileNotFoundError(f"Published weather CSV not found: {csv_path.name}")

    raw_df, zip_meta = load_raw_station_zip(zip_path)
    published_df = pd.read_csv(csv_path, dtype={"timestamp": "string"})
    result = reconcile_dataframes(raw_df, published_df, atol=atol)
    result["sources"] = {
        **zip_meta,
        "published_csv_basename": csv_path.name,
        "published_csv_sha256": compute_sha256(csv_path),
    }
    return result


def _collect_dir_files(directory: Path, suffix_lower: str) -> tuple[list[Path], int]:
    if not directory.is_dir():
        raise FileNotFoundError(f"Expected local directory not found: {directory}")
    files = sorted(
        p
        for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() == suffix_lower
    )
    if not files:
        raise ValueError(f"No {suffix_lower} files found in {directory.name}.")
    return files, sum(p.stat().st_size for p in files)


def measure_local_input_packages(
    dataset_root: str | Path = DEFAULT_DATASET_ROOT,
) -> dict[str, Any]:
    """Compute exact file counts and byte sums for the two local ESWW0070020_1 input sets."""
    root = Path(dataset_root)
    leaf_dir = root / "processed" / "reg" / SMOKE_LEAF_UID

    res_jpgs, res_jpg_bytes = _collect_dir_files(leaf_dir / "result" / "piecewise", ".jpg")
    crop_jpgs, crop_jpg_bytes = _collect_dir_files(leaf_dir / "crop", ".jpg")
    mask_pngs, mask_png_bytes = _collect_dir_files(
        leaf_dir / "mask_aligned" / "piecewise", ".png"
    )

    res_stems = {p.stem for p in res_jpgs}
    crop_stems = {p.stem for p in crop_jpgs}
    mask_stems = {p.stem for p in mask_pngs}
    if res_stems != mask_stems:
        raise ValueError("Unpaired stems between result/piecewise JPGs and mask_aligned/piecewise PNGs.")
    if crop_stems != mask_stems:
        raise ValueError("Unpaired stems between crop JPGs and mask_aligned/piecewise PNGs.")

    meta_files = [root / "meta" / name for name in META_CSV_NAMES]
    for path in meta_files:
        if not path.is_file():
            raise FileNotFoundError(f"Expected metadata CSV not found: {path.name}")
    meta_bytes = sum(p.stat().st_size for p in meta_files)

    leaf_rds = root / "processed" / "res" / "dataset_2023" / "data_leaf.rds"
    if not leaf_rds.is_file():
        raise FileNotFoundError(f"Expected leaf RDS not found: {leaf_rds.name}")
    leaf_rds_bytes = leaf_rds.stat().st_size

    nov_total = res_jpg_bytes + mask_png_bytes + meta_bytes + leaf_rds_bytes
    oct_total = crop_jpg_bytes + mask_png_bytes

    return {
        "nov_aligned_package": {
            "result_piecewise_jpg": {"count": len(res_jpgs), "bytes": res_jpg_bytes},
            "mask_aligned_piecewise_png": {"count": len(mask_pngs), "bytes": mask_png_bytes},
            "meta_csvs": {"count": len(meta_files), "bytes": meta_bytes},
            "leaf_rds_2023": {"count": 1, "bytes": leaf_rds_bytes},
            "total_files": len(res_jpgs) + len(mask_pngs) + len(meta_files) + 1,
            "total_bytes": nov_total,
        },
        "oct18_smoke_run": {
            "crop_jpg": {"count": len(crop_jpgs), "bytes": crop_jpg_bytes},
            "mask_aligned_piecewise_png": {"count": len(mask_pngs), "bytes": mask_png_bytes},
            "total_files": len(crop_jpgs) + len(mask_pngs),
            "total_bytes": oct_total,
        },
    }


def _fmt_err(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.2e}"


def format_markdown_report(
    report: dict[str, Any],
    local_sizes: dict[str, Any] | None = None,
) -> str:
    """Render a compact, deterministic Markdown report for stdout / docs/weather_reconciliation.md."""
    src = report.get("sources", {})
    status = "PASS" if report["passed"] else "FAIL"
    selected_list = ", ".join(f"`{name}`" for name in src.get("selected_files", [])) or "N/A"
    excluded_list = ", ".join(f"`{name}`" for name in src.get("excluded_files", [])) or "None"

    cmd = 'python -B -m data.weather_reconciliation --zip "$env:USERPROFILE/Downloads/covar_data_position_id_.zip"'
    if local_sizes is not None:
        cmd += " --include-local-sizes"

    if report["passed"]:
        note = (
            "The external ZIP archive contains hourly station exports (already aggregated from "
            "minute-level logger observations before export); `prep_meteodat.R` averages positions "
            "72-76 at each exact hourly timestamp and forward-fills independently, not minute-to-hour "
            "aggregation. The archive and `prep_meteodat.R` remain outside the repository, and no "
            "source rows are committed. This match supports reading the published hourly CSV on the "
            f"UTC working basis and the {report['published_date_only_rows']:,} date-only rows as "
            "`00:00:00 UTC`. Per author confirmation (2026-12-03), each hourly timestamp labels the "
            "beginning of its averaging interval [t, t+1h). Physical station clock provenance and K2 "
            "remain open."
        )
    else:
        note = (
            "Reconciliation failed; this run does not support reading the published CSV as UTC or claiming "
            "agreement between hourly station exports and the published CSV. "
            "The station export ZIP and `prep_meteodat.R` remain outside the repository."
        )

    lines = [
        "# Hourly Station Exports to Published Weather Reconciliation (S01)",
        "",
        "## 1. Sources and Checksums",
        "",
        "| Item | Value |",
        "|---|---|",
        f"| Hourly station export archive (external) | `{src.get('zip_basename', 'N/A')}` |",
        f"| Station export archive SHA-256 | `{src.get('zip_sha256', 'N/A')}` |",
        f"| Selected station files (positions 72-76) | {selected_list} |",
        f"| Excluded station files | {excluded_list} |",
        f"| Published weather CSV | `{src.get('published_csv_basename', 'N/A')}` |",
        f"| Published CSV SHA-256 | `{src.get('published_csv_sha256', 'N/A')}` |",
        f"| Comparison tolerance | `{report['atol']:.0e}` absolute (no relative tolerance) |",
        "",
        "## 2. Reconciliation Summary",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Reconciliation status | **{status}** |",
        f"| UTC time span | `{report['first_utc']}` to `{report['last_utc']}` |",
        f"| Position-averaged hourly UTC records (positions 72-76) | {report['raw_aggregated_hours']:,} |",
        f"| Published CSV records (total) | {report['published_total_rows']:,} |",
        f"| Published explicit-time records (`YYYY-MM-DD HH:MM:SS`) | {report['published_explicit_time_rows']:,} |",
        f"| Published date-only records (`YYYY-MM-DD` -> `00:00:00 UTC`) | {report['published_date_only_rows']:,} |",
        f"| Joint timestamp / `T` / `RH` matches (all rows) | {report['total_joint_matched_rows']:,} / {report['published_total_rows']:,} |",
        f"| Joint timestamp / `T` / `RH` matches (explicit-time rows) | {report['explicit_time_joint_matched_rows']:,} / {report['published_explicit_time_rows']:,} |",
        f"| Joint timestamp / `T` / `RH` matches (date-only midnight UTC rows) | {report['date_only_midnight_joint_matched_rows']:,} / {report['published_date_only_rows']:,} |",
        f"| Unexpected station export hours (missing in published CSV) | {report['unexpected_raw_station_hours']:,} |",
        f"| Unmatched published hours (missing in station exports) | {report['missing_in_raw_hours']:,} |",
        f"| Value mismatches exceeding tolerance (`T` / `RH` / joint) | {report['tmp_mismatch_rows']:,} / {report['rh_mismatch_rows']:,} / {report['value_mismatch_rows']:,} |",
        f"| Maximum absolute difference (`mean_tmp`) | `{_fmt_err(report['max_abs_err_tmp'])}` |",
        f"| Maximum absolute difference (`mean_rh`) | `{_fmt_err(report['max_abs_err_rh'])}` |",
        f"| Station hours forward-filled for both `TmpAir` and `RhAir` | {report['raw_ffill_both_hours']:,} (including {report['raw_ffill_both_midnight_hours']:,} at `00:00:00 UTC`) |",
        f"| Station hours remaining `NA` after forward-fill | {report['raw_unfilled_na_hours']:,} |",
        "",
        "## 3. Reproduce the check",
        "",
        "```powershell",
        cmd,
        "```",
        "",
        note,
    ]

    if local_sizes is not None:
        nov = local_sizes["nov_aligned_package"]
        oct18 = local_sizes["oct18_smoke_run"]
        lines.extend([
            "",
            "## 4. Local Sample Input Byte Inventory (`ESWW0070020_1`)",
            "",
            "Two distinct local subsets are tracked separately; neither is a raw-data download or full pipeline run.",
            "",
            "### November proposed aligned input package",
            "",
            "| Component | Files | Bytes |",
            "|---|---:|---:|",
            f"| `datasets/eth/processed/reg/{SMOKE_LEAF_UID}/result/piecewise/*.JPG` | {nov['result_piecewise_jpg']['count']} | {nov['result_piecewise_jpg']['bytes']:,} |",
            f"| `datasets/eth/processed/reg/{SMOKE_LEAF_UID}/mask_aligned/piecewise/*.png` | {nov['mask_aligned_piecewise_png']['count']} | {nov['mask_aligned_piecewise_png']['bytes']:,} |",
            f"| `datasets/eth/meta/{{experimental_design,heading_date,weather_covariates}}.csv` | {nov['meta_csvs']['count']} | {nov['meta_csvs']['bytes']:,} |",
            f"| `datasets/eth/processed/res/dataset_2023/data_leaf.rds` | {nov['leaf_rds_2023']['count']} | {nov['leaf_rds_2023']['bytes']:,} |",
            f"| **Total (November proposed aligned package)** | **{nov['total_files']}** | **{nov['total_bytes']:,}** |",
            "",
            "### Actual October 18 `LeafDataset` smoke run",
            "",
            "| Component | Files | Bytes |",
            "|---|---:|---:|",
            f"| `datasets/eth/processed/reg/{SMOKE_LEAF_UID}/crop/*.JPG` | {oct18['crop_jpg']['count']} | {oct18['crop_jpg']['bytes']:,} |",
            f"| `datasets/eth/processed/reg/{SMOKE_LEAF_UID}/mask_aligned/piecewise/*.png` | {oct18['mask_aligned_piecewise_png']['count']} | {oct18['mask_aligned_piecewise_png']['bytes']:,} |",
            f"| **Total (October 18 `LeafDataset` smoke run)** | **{oct18['total_files']}** | **{oct18['total_bytes']:,}** |",
            "",
            "Reproduce byte totals independently from the repository root:",
            "",
            "```powershell",
            'python -B -c "from data.weather_reconciliation import measure_local_input_packages; import json; print(json.dumps(measure_local_input_packages(), indent=2))"',
            "```",
        ])

    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Reconcile external hourly station export ZIP (positions 72-76) against published weather CSV."
    )
    parser.add_argument(
        "--zip",
        dest="zip_path",
        required=True,
        help="Path to external hourly station export ZIP (read in memory without extraction).",
    )
    parser.add_argument(
        "--weather-csv",
        default=str(DEFAULT_WEATHER_CSV),
        help="Path to published weather_covariates.csv (defaults to local datasets/eth/meta/weather_covariates.csv).",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=DEFAULT_ATOL,
        help="Absolute tolerance for temperature and humidity comparisons (default: 1e-9).",
    )
    parser.add_argument(
        "--include-local-sizes",
        action="store_true",
        help="Append local ESWW0070020_1 input package byte subtotals.",
    )
    parser.add_argument(
        "--dataset-root",
        default=str(DEFAULT_DATASET_ROOT),
        help="Dataset root used when --include-local-sizes is set.",
    )
    args = parser.parse_args(argv)

    try:
        report = reconcile_weather_files(
            args.zip_path,
            weather_csv=args.weather_csv,
            atol=args.tolerance,
        )
        local_sizes = (
            measure_local_input_packages(args.dataset_root)
            if args.include_local_sizes
            else None
        )
    except (FileNotFoundError, ValueError, zipfile.BadZipFile) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(format_markdown_report(report, local_sizes=local_sizes), end="")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
