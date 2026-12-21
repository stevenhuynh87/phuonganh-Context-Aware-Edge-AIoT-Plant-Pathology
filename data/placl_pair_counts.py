"""Count timestamp-matched PLACL forecast pairs from a single data_leaf.rds table."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_RDS_PATH = Path("datasets/eth/processed/res/dataset_2023/data_leaf.rds")
REQUIRED_COLUMNS = ("leaf_UID", "file_id", "timestamp", "placl")
DEFAULT_HORIZONS = (24, 48, 72)
DEFAULT_TOLERANCE_HOURS = 6.0
PAIR_COLUMNS = [
    "year",
    "leaf_UID",
    "horizon_hours",
    "source_file_id",
    "source_timestamp",
    "source_placl",
    "target_file_id",
    "target_timestamp",
    "target_placl",
    "delta_hours",
    "abs_error_hours",
]


def load_leaf_rds(rds_path: str | Path) -> pd.DataFrame:
    """Read one data_leaf.rds table; reject missing files and data_leaf_aug.rds."""
    path = Path(rds_path)
    if path.name.lower() == "data_leaf_aug.rds":
        raise ValueError(
            "data_leaf_aug.rds is not permitted; pass a single data_leaf.rds file."
        )
    if not path.is_file():
        raise FileNotFoundError(f"RDS file not found: {path}")

    try:
        import pyreadr
    except ImportError as exc:
        raise ImportError(
            "Reading RDS files requires pyreadr. "
            "Install it with: python -m pip install pyreadr"
        ) from exc

    result = pyreadr.read_r(str(path))
    if not result:
        raise ValueError(f"No table found in {path}")
    table = next(iter(result.values()))
    if not isinstance(table, pd.DataFrame):
        raise TypeError(f"Expected a data.frame or tibble in {path}")
    return table.copy()


def validate_and_prepare_leaf_table(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate required columns, parse timestamps/PLACL, and derive year from timestamp."""
    missing_cols = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing_cols:
        raise ValueError(
            f"Leaf table is missing required columns: {sorted(missing_cols)}"
        )

    work = df.loc[:, list(REQUIRED_COLUMNS)].copy().reset_index(drop=True)

    leaf_uid = work["leaf_UID"].astype("string")
    if leaf_uid.isna().any() or (leaf_uid.str.strip() == "").any():
        raise ValueError("Missing or blank leaf_UID found in leaf records.")
    leaf_uid = leaf_uid.str.strip()

    file_id = work["file_id"].astype("string")
    if file_id.isna().any() or (file_id.str.strip() == "").any():
        raise ValueError("Missing or blank file_id found in leaf records.")
    file_id = file_id.str.strip()

    timestamps = pd.to_datetime(work["timestamp"], errors="coerce")
    if timestamps.isna().any():
        raise ValueError("Missing or unparseable timestamp found in leaf records.")

    placl_num = pd.to_numeric(work["placl"], errors="coerce").astype("float64")
    placl_array = placl_num.to_numpy(dtype=np.float64, na_value=np.nan)
    placl_valid = (
        np.isfinite(placl_array) & (placl_array >= 0.0) & (placl_array <= 1.0)
    )

    prepared = pd.DataFrame(
        {
            "leaf_UID": leaf_uid,
            "file_id": file_id,
            "timestamp": timestamps,
            "year": timestamps.dt.year.astype(int),
            "placl": placl_num,
            "placl_valid": placl_valid,
        }
    )

    valid_values = prepared.loc[prepared["placl_valid"], "placl"]
    summary: dict[str, Any] = {
        "total_rows": int(len(prepared)),
        "distinct_leaves": int(prepared["leaf_UID"].nunique()),
        "distinct_file_ids": int(prepared["file_id"].nunique()),
        "valid_placl_rows": int(placl_valid.sum()),
        "invalid_placl_rows": int((~placl_valid).sum()),
        "placl_min": float(valid_values.min()) if not valid_values.empty else None,
        "placl_max": float(valid_values.max()) if not valid_values.empty else None,
        "years": sorted(int(y) for y in prepared["year"].unique()),
    }
    return prepared, summary


def _match_prepared_pairs(
    valid_df: pd.DataFrame,
    horizon_hours: float,
    tolerance_hours: float,
) -> pd.DataFrame:
    """Match forecast pairs on an already-validated table containing valid PLACL rows."""
    target_td = pd.Timedelta(hours=horizon_hours)
    lo_td = pd.Timedelta(hours=horizon_hours - tolerance_hours)
    hi_td = pd.Timedelta(hours=horizon_hours + tolerance_hours)
    zero_td = pd.Timedelta(0)

    records: list[dict[str, Any]] = []
    if valid_df.empty:
        return pd.DataFrame(columns=PAIR_COLUMNS)

    for (year, leaf_uid), group in valid_df.groupby(
        ["year", "leaf_UID"], sort=True, observed=True
    ):
        g_sorted = group.sort_values(["timestamp", "file_id"], kind="mergesort")
        timestamps = g_sorted["timestamp"].tolist()
        file_ids = g_sorted["file_id"].tolist()
        placl_vals = g_sorted["placl"].to_numpy(dtype=np.float64)
        n_rows = len(timestamps)

        for i in range(n_rows):
            src_ts = timestamps[i]
            best_key: tuple[pd.Timedelta, pd.Timestamp, str] | None = None
            best_j: int | None = None
            best_dt: pd.Timedelta | None = None

            for j in range(i + 1, n_rows):
                dt = timestamps[j] - src_ts
                if dt <= zero_td:
                    continue
                if dt < lo_td:
                    continue
                if dt > hi_td:
                    break
                err = abs(dt - target_td)
                candidate_key = (err, timestamps[j], file_ids[j])
                if best_key is None or candidate_key < best_key:
                    best_key = candidate_key
                    best_j = j
                    best_dt = dt

            if best_j is not None and best_dt is not None and best_key is not None:
                records.append(
                    {
                        "year": int(year),
                        "leaf_UID": str(leaf_uid),
                        "horizon_hours": float(horizon_hours),
                        "source_file_id": str(file_ids[i]),
                        "source_timestamp": src_ts,
                        "source_placl": float(placl_vals[i]),
                        "target_file_id": str(file_ids[best_j]),
                        "target_timestamp": timestamps[best_j],
                        "target_placl": float(placl_vals[best_j]),
                        "delta_hours": best_dt / pd.Timedelta(hours=1),
                        "abs_error_hours": best_key[0] / pd.Timedelta(hours=1),
                    }
                )

    return pd.DataFrame(records, columns=PAIR_COLUMNS)


def _validate_window(horizon_hours: float, tolerance_hours: float) -> None:
    if not np.isfinite(horizon_hours) or horizon_hours <= 0:
        raise ValueError(f"horizon_hours must be finite and > 0, got {horizon_hours}")
    if not np.isfinite(tolerance_hours) or tolerance_hours < 0:
        raise ValueError(
            f"tolerance_hours must be finite and >= 0, got {tolerance_hours}"
        )


def match_forecast_pairs(
    df: pd.DataFrame,
    horizon_hours: float,
    tolerance_hours: float = DEFAULT_TOLERANCE_HOURS,
) -> pd.DataFrame:
    """Match each source frame to the closest future frame of the same leaf and year."""
    _validate_window(horizon_hours, tolerance_hours)
    prepared, _ = validate_and_prepare_leaf_table(df)
    valid_df = prepared.loc[prepared["placl_valid"]].reset_index(drop=True)
    return _match_prepared_pairs(valid_df, horizon_hours, tolerance_hours)


def count_forecast_pairs(
    df: pd.DataFrame,
    horizons: Sequence[float] = DEFAULT_HORIZONS,
    tolerance_hours: float = DEFAULT_TOLERANCE_HOURS,
) -> dict[str, Any]:
    """Summarize timestamp-matched PLACL forecast pairs by year and horizon."""
    horizon_list = [float(h) for h in horizons]
    if not horizon_list:
        raise ValueError("horizons must not be empty.")
    for h in horizon_list:
        _validate_window(h, tolerance_hours)

    prepared, validation = validate_and_prepare_leaf_table(df)
    valid_df = prepared.loc[prepared["placl_valid"]].reset_index(drop=True)
    years = sorted(int(y) for y in valid_df["year"].unique())

    by_year: list[dict[str, Any]] = []
    totals: list[dict[str, Any]] = []
    pairs_by_horizon = {
        h: _match_prepared_pairs(valid_df, h, tolerance_hours) for h in horizon_list
    }

    for year in years:
        sources = int((valid_df["year"] == year).sum())
        for h in horizon_list:
            hp = pairs_by_horizon[h]
            yp = hp.loc[hp["year"] == year]
            pair_count = int(len(yp))
            by_year.append(
                {
                    "year": year,
                    "horizon_hours": h,
                    "sources": sources,
                    "pairs": pair_count,
                    "leaves": int(yp["leaf_UID"].nunique()),
                    "unmatched": sources - pair_count,
                }
            )

    total_sources = int(len(valid_df))
    for h in horizon_list:
        hp = pairs_by_horizon[h]
        pair_count = int(len(hp))
        totals.append(
            {
                "horizon_hours": h,
                "total_sources": total_sources,
                "total_pairs": pair_count,
                "distinct_leaves": int(hp["leaf_UID"].nunique()),
                "total_unmatched": total_sources - pair_count,
            }
        )

    return {
        "horizons": horizon_list,
        "tolerance_hours": float(tolerance_hours),
        "validation": validation,
        "by_year": by_year,
        "totals": totals,
    }


def _fmt_hours(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else f"{value:g}"


def format_report(report: dict[str, Any], rds_path: str | Path | None = None) -> str:
    """Format pair-count summary for console output only."""
    v = report["validation"]
    tol = report["tolerance_hours"]
    placl_range = (
        "N/A"
        if v["placl_min"] is None or v["placl_max"] is None
        else f"[{v['placl_min']:.6f}, {v['placl_max']:.6f}]"
    )
    lines = ["--- PLACL FORECAST PAIR COUNTS ---"]
    if rds_path is not None:
        lines.append(f"RDS source: {rds_path}")
    lines.extend(
        [
            f"Tolerance: +/-{_fmt_hours(tol)} hours (inclusive window boundaries, exact timestamps)",
            (
                f"Rows: {v['total_rows']} | Distinct leaves: {v['distinct_leaves']} | "
                f"Distinct file_id: {v['distinct_file_ids']}"
            ),
            (
                f"Valid PLACL in [0, 1]: {v['valid_placl_rows']} | "
                f"Invalid/missing PLACL excluded: {v['invalid_placl_rows']} | "
                f"Range: {placl_range}"
            ),
            "",
            "Year | Horizon | Sources | Pairs | Leaves | Unmatched",
            "---- | ------- | ------- | ----- | ------ | ---------",
        ]
    )
    for row in report["by_year"]:
        lines.append(
            f"{row['year']} | {_fmt_hours(row['horizon_hours'])} | {row['sources']} | "
            f"{row['pairs']} | {row['leaves']} | {row['unmatched']}"
        )

    lines.extend(
        [
            "",
            "Combined across seasons:",
            "Horizon | Total Sources | Total Pairs | Distinct Leaves | Total Unmatched",
            "------- | ------------- | ----------- | --------------- | ---------------",
        ]
    )
    for row in report["totals"]:
        lines.append(
            f"{_fmt_hours(row['horizon_hours'])}h | {row['total_sources']} | "
            f"{row['total_pairs']} | {row['distinct_leaves']} | {row['total_unmatched']}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Count timestamp-matched PLACL forecast pairs from data_leaf.rds."
    )
    parser.add_argument(
        "--rds",
        type=Path,
        default=DEFAULT_RDS_PATH,
        help="Path to a single data_leaf.rds file.",
    )
    parser.add_argument(
        "--horizons",
        nargs="+",
        type=float,
        default=list(DEFAULT_HORIZONS),
        help="Target forecast horizons in hours (default: 24 48 72).",
    )
    parser.add_argument(
        "--tolerance-hours",
        type=float,
        default=DEFAULT_TOLERANCE_HOURS,
        help="Half-width of inclusive matching window in hours (default: 6).",
    )
    args = parser.parse_args(argv)

    leaf_df = load_leaf_rds(args.rds)
    report = count_forecast_pairs(
        leaf_df,
        horizons=args.horizons,
        tolerance_hours=args.tolerance_hours,
    )
    print(format_report(report, rds_path=args.rds))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
