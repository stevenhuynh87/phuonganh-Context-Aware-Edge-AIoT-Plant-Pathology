"""Load and filter hourly weather covariates from ETH metadata.

Per author correspondence (2026-12-03), the station logs minute-level observations
and aggregates them to hourly records where each timestamp labels the beginning of
its 1-hour interval [timestamp, timestamp + 1h). Date-only CSV entries represent
midnight (00:00:00 UTC) on the documented UTC working basis.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = PROJECT_ROOT / "datasets" / "eth"
WEATHER_FILENAME = "weather_covariates.csv"
REQUIRED_WEATHER_COLS = ("timestamp", "mean_tmp", "mean_rh")
STATION_REQUIRED_COLS = ("timestamp", "T", "RH")


def _find_weather_csv(root: str | Path | None) -> Path:
    """Resolve the weather CSV from a dataset root, project root, or file path."""
    if root is None:
        candidates = [DEFAULT_DATA_ROOT / "meta" / WEATHER_FILENAME]
    else:
        root_path = Path(root).expanduser()
        if not root_path.is_absolute():
            root_path = (Path.cwd() / root_path).resolve()

        if root_path.is_file():
            candidates = [root_path]
        else:
            candidates = [
                root_path / "meta" / WEATHER_FILENAME,  # datasets/eth
                root_path / "datasets" / "eth" / "meta" / WEATHER_FILENAME,  # project root
                root_path / WEATHER_FILENAME,  # meta directory
            ]

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    checked = "\n".join(f"  - {path}" for path in candidates)
    raise FileNotFoundError(
        f"{WEATHER_FILENAME} not found. Checked paths:\n{checked}"
    )


def parse_weather_timestamps_utc(
    weather_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Parse weather CSV into UTC; parse date-only as midnight UTC and count them.

    Source values in ``weather_df`` are not modified. Malformed or missing
    timestamps raise ``ValueError`` rather than being dropped silently.
    """
    missing = set(REQUIRED_WEATHER_COLS) - set(weather_df.columns)
    if missing:
        raise ValueError(f"Weather table missing required columns: {sorted(missing)}")

    raw_ts = weather_df["timestamp"].astype("string")
    if raw_ts.isna().any():
        raise ValueError(f"{int(raw_ts.isna().sum())} missing timestamp(s) in weather.")

    trimmed = raw_ts.str.strip()
    date_only = trimmed.str.fullmatch(r"\d{4}-\d{2}-\d{2}", na=False)
    full_clock = trimmed.str.fullmatch(r"\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}", na=False)

    if (~(date_only | full_clock)).any():
        bad = raw_ts.loc[~(date_only | full_clock)].head(5).tolist()
        raise ValueError(f"Invalid weather timestamp format. Examples: {bad}")

    ts = pd.Series(pd.NaT, index=weather_df.index, dtype="datetime64[ns, UTC]")
    if full_clock.any():
        norm = trimmed.loc[full_clock].str.replace(r"\s+", " ", regex=True)
        ts.loc[full_clock] = pd.to_datetime(norm, format="%Y-%m-%d %H:%M:%S", utc=True)
    if date_only.any():
        ts.loc[date_only] = pd.to_datetime(trimmed.loc[date_only], format="%Y-%m-%d", utc=True)

    if ts.isna().any():
        raise ValueError("Failed to parse some weather timestamps into UTC.")

    t_num = pd.to_numeric(weather_df["mean_tmp"], errors="coerce")
    rh_num = pd.to_numeric(weather_df["mean_rh"], errors="coerce")
    valid_t_rh = (
        t_num.notna() & ~t_num.isin([float("inf"), float("-inf")]) &
        rh_num.notna() & ~rh_num.isin([float("inf"), float("-inf")])
    )

    parsed = weather_df.copy()
    parsed["timestamp_utc"] = ts
    parsed["has_valid_t_rh"] = valid_t_rh
    parsed["is_whole_hour"] = (ts.dt.minute == 0) & (ts.dt.second == 0)

    valid_hours = set(ts.loc[valid_t_rh & parsed["is_whole_hour"]])
    summary = {
        "total_records": len(parsed),
        "explicit_time_records": int(full_clock.sum()),
        "date_only_midnight_records": int(date_only.sum()),
        "valid_t_rh_records": int(valid_t_rh.sum()),
        "missing_t_records": int((t_num.isna() | t_num.isin([float("inf"), float("-inf")])).sum()),
        "missing_rh_records": int((rh_num.isna() | rh_num.isin([float("inf"), float("-inf")])).sum()),
        "missing_either_t_rh_records": int((~valid_t_rh).sum()),
        "distinct_valid_whole_utc_hours": len(valid_hours),
        "first_utc": str(ts.min()) if len(ts) else None,
        "last_utc": str(ts.max()) if len(ts) else None,
    }
    return parsed, summary


def load_station(root: str | Path | None = None) -> pd.DataFrame:
    """Load hourly weather covariates as UTC-aware timestamp, T, and RH.

    Includes all confirmed midnight date-only rows as 00:00:00 UTC under the
    documented UTC working basis, where each timestamp marks the start of its
    1-hour averaging interval [timestamp, timestamp + 1h). Malformed, off-hour,
    or duplicate normalized UTC timestamps raise ValueError rather than being
    dropped or deduplicated. Non-numeric and +/-inf T/RH values are normalized
    to NaN (unavailable).
    """
    weather_csv = _find_weather_csv(root)
    raw_weather = pd.read_csv(weather_csv, dtype={"timestamp": "string"})

    required = set(REQUIRED_WEATHER_COLS)
    missing = required - set(raw_weather.columns)
    if missing:
        raise ValueError(
            f"{weather_csv} is missing required columns: {sorted(missing)}. "
            f"Available columns: {list(raw_weather.columns)}"
        )

    parsed, _ = parse_weather_timestamps_utc(raw_weather)
    ts = parsed["timestamp_utc"]

    off_hour = (
        (ts.dt.minute != 0)
        | (ts.dt.second != 0)
        | (ts.dt.microsecond != 0)
        | (ts.dt.nanosecond != 0)
    )
    if off_hour.any():
        bad = [str(v) for v in ts.loc[off_hour].head(5)]
        raise ValueError(
            f"Weather timestamps must fall on whole UTC hours. Examples: {bad}"
        )

    dup_mask = ts.duplicated(keep=False)
    if dup_mask.any():
        dups = [str(v) for v in ts.loc[dup_mask].drop_duplicates().head(5)]
        raise ValueError(
            f"Duplicate normalized UTC weather timestamps found. Examples: {dups}"
        )

    t_num = pd.to_numeric(parsed["mean_tmp"], errors="coerce").astype("float64")
    rh_num = pd.to_numeric(parsed["mean_rh"], errors="coerce").astype("float64")
    t_num = t_num.mask(t_num.isin([float("inf"), float("-inf")]))
    rh_num = rh_num.mask(rh_num.isin([float("inf"), float("-inf")]))

    station = pd.DataFrame(
        {
            "timestamp": ts,
            "T": t_num,
            "RH": rh_num,
        }
    )
    station = station.sort_values("timestamp").reset_index(drop=True)
    return station


def select_completed_hours(
    station: pd.DataFrame,
    prediction_time: pd.Timestamp | datetime | str,
) -> pd.DataFrame:
    """Return completed hourly weather records with finite paired T and RH.

    Each hourly station ``timestamp`` labels the beginning of its 1-hour
    interval ``[timestamp, timestamp + 1h)`` (author-confirmed 2026-12-03).
    A record is retained only if ``timestamp + 1h <= prediction_time`` (in UTC)
    and both ``T`` and ``RH`` are finite numbers. Source timestamp labels are
    not shifted and ``station`` is not mutated.

    Note: ``timestamp + 1h <= prediction_time`` is a necessary temporal cutoff
    for completed intervals, not proof of operational release availability;
    station transmission and publication delay are unknown.
    """
    if not isinstance(station, pd.DataFrame):
        raise TypeError("station must be a pandas DataFrame.")

    missing = set(STATION_REQUIRED_COLS) - set(station.columns)
    if missing:
        raise ValueError(f"station is missing required columns: {sorted(missing)}")

    if prediction_time is None or (isinstance(prediction_time, float) and pd.isna(prediction_time)):
        raise ValueError("prediction_time must be a valid timezone-aware timestamp.")
    try:
        pred_ts = pd.Timestamp(prediction_time)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid prediction_time: {prediction_time!r}") from exc
    if pd.isna(pred_ts):
        raise ValueError("prediction_time must not be NaT.")
    if pred_ts.tzinfo is None or pred_ts.utcoffset() is None:
        raise ValueError("prediction_time must be timezone-aware.")
    pred_utc = pred_ts.tz_convert("UTC")

    work = station.reset_index(drop=True)
    ts = work["timestamp"]
    if not isinstance(ts.dtype, pd.DatetimeTZDtype) or str(ts.dt.tz) != "UTC":
        raise ValueError("station['timestamp'] must be timezone-aware UTC.")
    if ts.isna().any():
        raise ValueError("station['timestamp'] must not contain missing (NaT) values.")

    off_hour = (
        (ts.dt.minute != 0)
        | (ts.dt.second != 0)
        | (ts.dt.microsecond != 0)
        | (ts.dt.nanosecond != 0)
    )
    if off_hour.any():
        bad = [str(v) for v in ts.loc[off_hour].head(5)]
        raise ValueError(f"station['timestamp'] values must fall on whole UTC hours. Examples: {bad}")

    dup_mask = ts.duplicated(keep=False)
    if dup_mask.any():
        dups = [str(v) for v in ts.loc[dup_mask].drop_duplicates().head(5)]
        raise ValueError(
            f"station['timestamp'] must not contain duplicate UTC timestamps. Examples: {dups}"
        )

    t_num = pd.to_numeric(work["T"], errors="coerce").astype("float64")
    rh_num = pd.to_numeric(work["RH"], errors="coerce").astype("float64")
    finite_pair = (
        t_num.notna()
        & ~t_num.isin([float("inf"), float("-inf")])
        & rh_num.notna()
        & ~rh_num.isin([float("inf"), float("-inf")])
    )
    completed = (ts + pd.Timedelta(hours=1)) <= pred_utc

    selected = work.loc[completed & finite_pair].copy()
    selected["T"] = t_num.loc[selected.index]
    selected["RH"] = rh_num.loc[selected.index]
    return selected.sort_values("timestamp").reset_index(drop=True)


if __name__ == "__main__":
    df = load_station()
    print("--- ETH WEATHER DATA ---")
    print(f"Path: {DEFAULT_DATA_ROOT / 'meta' / WEATHER_FILENAME}")
    print(f"Shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(f"Timestamp range: {df['timestamp'].min()} -> {df['timestamp'].max()}")
    print(f"Missing T: {int(df['T'].isna().sum())}")
    print(f"Missing RH: {int(df['RH'].isna().sum())}")
    print(
        "Note: timestamps are UTC-aware hour-start labels [t, t+1h) on the working "
        "UTC basis, including confirmed midnight date-only records."
    )
