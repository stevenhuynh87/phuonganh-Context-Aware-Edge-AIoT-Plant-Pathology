"""Synthetic unit tests for data.weather (shared parser, load_station, select_completed_hours)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

from data import weather, weather_coverage
from data.weather import (
    load_station,
    parse_weather_timestamps_utc,
    select_completed_hours,
)


def test_shared_weather_parser_is_reexported_without_circular_import() -> None:
    """weather_coverage re-exports the single shared strict parser from weather."""
    assert weather_coverage.parse_weather_timestamps_utc is weather.parse_weather_timestamps_utc
    assert weather_coverage.REQUIRED_WEATHER_COLS == weather.REQUIRED_WEATHER_COLS


def test_parse_weather_timestamps_utc_midnight_immutability_and_validation() -> None:
    """Date-only entries parse as 00:00 UTC, +/-inf is invalid, and input is not mutated."""
    raw = pd.DataFrame(
        {
            "timestamp": [
                "2024-06-01",
                "2024-06-01 01:00:00",
                "2024-06-01 02:00:00",
                "2024-06-01 03:00:00",
                "2024-06-01 04:00:00",
            ],
            "mean_tmp": [0.0, 15.0, float("inf"), 17.0, "bad"],
            "mean_rh": [0.0, float("-inf"), 60.0, float("nan"), 65.0],
        }
    )
    original = raw.copy(deep=True)

    parsed, summary = parse_weather_timestamps_utc(raw)

    pd.testing.assert_frame_equal(raw, original)
    assert list(parsed["timestamp_utc"]) == [
        pd.Timestamp("2024-06-01 00:00:00", tz="UTC"),
        pd.Timestamp("2024-06-01 01:00:00", tz="UTC"),
        pd.Timestamp("2024-06-01 02:00:00", tz="UTC"),
        pd.Timestamp("2024-06-01 03:00:00", tz="UTC"),
        pd.Timestamp("2024-06-01 04:00:00", tz="UTC"),
    ]
    assert summary["total_records"] == 5
    assert summary["date_only_midnight_records"] == 1
    assert summary["explicit_time_records"] == 4
    assert summary["valid_t_rh_records"] == 1
    assert summary["missing_t_records"] == 2
    assert summary["missing_rh_records"] == 2
    assert summary["missing_either_t_rh_records"] == 4

    with pytest.raises(ValueError, match="missing required columns"):
        parse_weather_timestamps_utc(pd.DataFrame({"timestamp": ["2024-06-01"]}))

    for bad_ts in ["bad-date", "2024-02-30", "2024-06-01T00:00:00Z", None]:
        bad_df = pd.DataFrame(
            {"timestamp": [bad_ts], "mean_tmp": [12.0], "mean_rh": [70.0]}
        )
        with pytest.raises(ValueError):
            parse_weather_timestamps_utc(bad_df)


def test_load_station_utc_midnight_strict_parsing_and_nonfinite_to_nan(tmp_path: Path) -> None:
    """load_station returns UTC-aware timestamps, keeps midnights, raises on bad ts, masks +/-inf."""
    meta_dir = tmp_path / "meta"
    meta_dir.mkdir(parents=True)
    weather_csv = meta_dir / "weather_covariates.csv"

    pd.DataFrame(
        {
            "timestamp": [
                "2024-06-02 01:00:00",
                "2024-06-02",
                "2024-06-02 02:00:00",
                "2024-06-02 03:00:00",
                "2024-06-02 04:00:00",
            ],
            "mean_tmp": ["0.0", "11.5", "inf", "-inf", "not-a-number"],
            "mean_rh": ["0.0", "88.0", "70.0", "inf", "NA"],
        }
    ).to_csv(weather_csv, index=False)

    station = load_station(tmp_path)

    assert list(station.columns) == ["timestamp", "T", "RH"]
    assert str(station["timestamp"].dt.tz) == "UTC"
    assert list(station["timestamp"]) == [
        pd.Timestamp("2024-06-02 00:00:00", tz="UTC"),
        pd.Timestamp("2024-06-02 01:00:00", tz="UTC"),
        pd.Timestamp("2024-06-02 02:00:00", tz="UTC"),
        pd.Timestamp("2024-06-02 03:00:00", tz="UTC"),
        pd.Timestamp("2024-06-02 04:00:00", tz="UTC"),
    ]
    assert station.loc[0, "T"] == 11.5
    assert station.loc[0, "RH"] == 88.0
    assert station.loc[1, "T"] == 0.0
    assert station.loc[1, "RH"] == 0.0
    assert pd.isna(station.loc[2, "T"])
    assert station.loc[2, "RH"] == 70.0
    assert pd.isna(station.loc[3, "T"])
    assert pd.isna(station.loc[3, "RH"])
    assert pd.isna(station.loc[4, "T"])
    assert pd.isna(station.loc[4, "RH"])
    assert not station["T"].isin([float("inf"), float("-inf")]).any()
    assert not station["RH"].isin([float("inf"), float("-inf")]).any()

    # Malformed timestamp must raise ValueError rather than dropping the row.
    bad_ts_csv = tmp_path / "bad_ts.csv"
    pd.DataFrame(
        {
            "timestamp": ["2024-06-02 00:00:00", "2024-06-02T01:00:00Z"],
            "mean_tmp": [10.0, 11.0],
            "mean_rh": [80.0, 81.0],
        }
    ).to_csv(bad_ts_csv, index=False)
    with pytest.raises(ValueError):
        load_station(bad_ts_csv)

    # Missing required columns must raise ValueError.
    missing_col_csv = tmp_path / "missing_col.csv"
    pd.DataFrame({"timestamp": ["2024-06-02 00:00:00"], "mean_tmp": [10.0]}).to_csv(
        missing_col_csv, index=False
    )
    with pytest.raises(ValueError, match="missing required columns"):
        load_station(missing_col_csv)


def test_load_station_rejects_duplicate_utc_and_off_hour_timestamps(tmp_path: Path) -> None:
    """load_station must reject duplicate UTC timestamps (including midnight collision) and off-hour rows."""
    # Exact duplicate UTC timestamp.
    dup_explicit_csv = tmp_path / "dup_explicit.csv"
    pd.DataFrame(
        {
            "timestamp": ["2024-06-02 01:00:00", "2024-06-02 01:00:00"],
            "mean_tmp": [12.0, 12.5],
            "mean_rh": [80.0, 81.0],
        }
    ).to_csv(dup_explicit_csv, index=False)
    with pytest.raises(ValueError, match="Duplicate normalized UTC"):
        load_station(dup_explicit_csv)

    # Date-only and explicit 00:00:00 collide at the same normalized UTC midnight.
    dup_midnight_csv = tmp_path / "dup_midnight.csv"
    pd.DataFrame(
        {
            "timestamp": ["2024-06-02", "2024-06-02 00:00:00"],
            "mean_tmp": [11.0, 11.5],
            "mean_rh": [85.0, 86.0],
        }
    ).to_csv(dup_midnight_csv, index=False)
    with pytest.raises(ValueError, match="Duplicate normalized UTC"):
        load_station(dup_midnight_csv)

    # Off-whole-hour timestamps (minute != 0 or second != 0) must raise.
    for bad_hour in ["2024-06-02 01:30:00", "2024-06-02 01:00:05"]:
        off_hour_csv = tmp_path / f"off_{bad_hour.replace(':', '_').replace(' ', '_')}.csv"
        pd.DataFrame(
            {
                "timestamp": ["2024-06-02 01:00:00", bad_hour],
                "mean_tmp": [12.0, 12.5],
                "mean_rh": [80.0, 79.0],
            }
        ).to_csv(off_hour_csv, index=False)
        with pytest.raises(ValueError, match="whole UTC hours"):
            load_station(off_hour_csv)


def test_select_completed_hours_rejects_duplicate_timestamp_labels() -> None:
    """select_completed_hours must reject duplicate UTC timestamp labels even with unique index."""
    dup_station = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                ["2024-06-15 13:00:00", "2024-06-15 13:00:00"],
                utc=True,
            ),
            "T": [18.0, 18.5],
            "RH": [60.0, 61.0],
        },
        index=[0, 1],
    )
    original = dup_station.copy(deep=True)
    with pytest.raises(ValueError, match="duplicate UTC timestamps"):
        select_completed_hours(dup_station, pd.Timestamp("2024-06-15 15:00:00", tz="UTC"))
    pd.testing.assert_frame_equal(dup_station, original)

    # Duplicate label is rejected even if one colliding row has NaN or lies after prediction_time.
    dup_after_cutoff = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                ["2024-06-15 13:00:00", "2024-06-15 16:00:00", "2024-06-15 16:00:00"],
                utc=True,
            ),
            "T": [18.0, float("nan"), 20.0],
            "RH": [60.0, 55.0, 54.0],
        }
    )
    with pytest.raises(ValueError, match="duplicate UTC timestamps"):
        select_completed_hours(dup_after_cutoff, pd.Timestamp("2024-06-15 15:00:00", tz="UTC"))


def test_select_completed_hours_interval_cutoffs_midnight_and_tz_conversion() -> None:
    """Enforce timestamp + 1h <= prediction_time without shifting source timestamp labels."""
    station = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                [
                    "2024-06-01 23:00:00",
                    "2024-06-02 00:00:00",
                    "2024-06-02 01:00:00",
                    "2024-06-15 13:00:00",
                    "2024-06-15 14:00:00",
                    "2024-06-15 15:00:00",
                ],
                utc=True,
            ),
            "T": [10.0, 9.5, 9.0, 18.0, 19.0, 20.0],
            "RH": [85.0, 87.0, 89.0, 60.0, 58.0, 55.0],
        }
    )
    original = station.copy(deep=True)

    # Mid-hour cutoff: 14:32 UTC -> [13:00, 14:00) completed; [14:00, 15:00) still in progress.
    mid_hour = select_completed_hours(station, pd.Timestamp("2024-06-15 14:32:00", tz="UTC"))
    assert list(mid_hour["timestamp"]) == [
        pd.Timestamp("2024-06-01 23:00:00", tz="UTC"),
        pd.Timestamp("2024-06-02 00:00:00", tz="UTC"),
        pd.Timestamp("2024-06-02 01:00:00", tz="UTC"),
        pd.Timestamp("2024-06-15 13:00:00", tz="UTC"),
    ]
    assert mid_hour.iloc[-1]["T"] == 18.0

    # Exact hour boundary: 15:00 UTC -> [14:00, 15:00) completed; [15:00, 16:00) excluded.
    exact_hour = select_completed_hours(station, pd.Timestamp("2024-06-15 15:00:00", tz="UTC"))
    assert list(exact_hour["timestamp"][-2:]) == [
        pd.Timestamp("2024-06-15 13:00:00", tz="UTC"),
        pd.Timestamp("2024-06-15 14:00:00", tz="UTC"),
    ]
    assert pd.Timestamp("2024-06-15 15:00:00", tz="UTC") not in set(exact_hour["timestamp"])

    # Midnight rollover: at 00:00 UTC and 00:30 UTC only previous day's 23:00 is completed;
    # at 01:00 UTC the 00:00 interval [00:00, 01:00) becomes completed.
    at_midnight = select_completed_hours(station, pd.Timestamp("2024-06-02 00:00:00", tz="UTC"))
    assert list(at_midnight["timestamp"]) == [pd.Timestamp("2024-06-01 23:00:00", tz="UTC")]

    at_0030 = select_completed_hours(station, pd.Timestamp("2024-06-02 00:30:00", tz="UTC"))
    assert list(at_0030["timestamp"]) == [pd.Timestamp("2024-06-01 23:00:00", tz="UTC")]

    at_0100 = select_completed_hours(station, pd.Timestamp("2024-06-02 01:00:00", tz="UTC"))
    assert list(at_0100["timestamp"]) == [
        pd.Timestamp("2024-06-01 23:00:00", tz="UTC"),
        pd.Timestamp("2024-06-02 00:00:00", tz="UTC"),
    ]

    # Equivalent non-UTC aware cutoffs (UTC+02:00):
    # 16:32+02:00 == 14:32 UTC -> excludes 14:00 UTC.
    tz_mid = select_completed_hours(station, pd.Timestamp("2024-06-15 16:32:00", tz="UTC+02:00"))
    pd.testing.assert_frame_equal(tz_mid, mid_hour)

    # 17:00+02:00 == 15:00 UTC -> includes 14:00 UTC, excludes 15:00 UTC.
    for pred_cutoff in [
        pd.Timestamp("2024-06-15 17:00:00", tz="UTC+02:00"),
        datetime(2024, 6, 15, 17, 0, 0, tzinfo=timezone(timedelta(hours=2))),
        "2024-06-15 17:00:00+02:00",
    ]:
        tz_exact = select_completed_hours(station, pred_cutoff)
        pd.testing.assert_frame_equal(tz_exact, exact_hour)

    # Input DataFrame must not be mutated.
    pd.testing.assert_frame_equal(station, original)


def test_select_completed_hours_filters_nonfinite_pairs_and_duplicate_index() -> None:
    """Return only finite paired (T, RH) completed hours, keeping 0.0 and handling duplicate index."""
    station = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                [
                    "2024-06-15 12:00:00",
                    "2024-06-15 10:00:00",
                    "2024-06-15 11:00:00",
                    "2024-06-15 13:00:00",
                    "2024-06-15 14:00:00",
                ],
                utc=True,
            ),
            "T": [float("inf"), 0.0, float("nan"), 18.5, 19.0],
            "RH": [55.0, 0.0, 60.0, float("-inf"), 58.0],
        },
        index=[0, 0, 0, 0, 0],
    )
    original = station.copy(deep=True)

    selected = select_completed_hours(station, pd.Timestamp("2024-06-15 15:00:00", tz="UTC"))

    pd.testing.assert_frame_equal(station, original)
    assert list(selected["timestamp"]) == [
        pd.Timestamp("2024-06-15 10:00:00", tz="UTC"),
        pd.Timestamp("2024-06-15 14:00:00", tz="UTC"),
    ]
    assert list(selected["T"]) == [0.0, 19.0]
    assert list(selected["RH"]) == [0.0, 58.0]


def test_select_completed_hours_rejects_naive_off_hour_and_invalid_inputs() -> None:
    """Reject naive prediction_time, non-UTC/naive/off-hour/NaT station timestamps, and bad schemas."""
    valid_station = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2024-06-15 13:00:00"], utc=True),
            "T": [18.0],
            "RH": [60.0],
        }
    )

    for bad_pred in [
        pd.Timestamp("2024-06-15 15:00:00"),
        datetime(2024, 6, 15, 15, 0, 0),
        "2024-06-15 15:00:00",
        pd.NaT,
        None,
        "not-a-timestamp",
    ]:
        with pytest.raises(ValueError):
            select_completed_hours(valid_station, bad_pred)

    with pytest.raises(TypeError):
        select_completed_hours([], pd.Timestamp("2024-06-15 15:00:00", tz="UTC"))  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="missing required columns"):
        select_completed_hours(
            pd.DataFrame({"timestamp": valid_station["timestamp"], "T": [18.0]}),
            pd.Timestamp("2024-06-15 15:00:00", tz="UTC"),
        )

    naive_station = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2024-06-15 13:00:00"]),
            "T": [18.0],
            "RH": [60.0],
        }
    )
    with pytest.raises(ValueError, match="timezone-aware UTC"):
        select_completed_hours(naive_station, pd.Timestamp("2024-06-15 15:00:00", tz="UTC"))

    non_utc_station = pd.DataFrame(
        {
            "timestamp": pd.Series([pd.Timestamp("2024-06-15 15:00:00", tz="UTC+02:00")]),
            "T": [18.0],
            "RH": [60.0],
        }
    )
    with pytest.raises(ValueError, match="timezone-aware UTC"):
        select_completed_hours(non_utc_station, pd.Timestamp("2024-06-15 15:00:00", tz="UTC"))

    nat_station = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2024-06-15 13:00:00", None], utc=True),
            "T": [18.0, 19.0],
            "RH": [60.0, 58.0],
        }
    )
    with pytest.raises(ValueError, match="NaT"):
        select_completed_hours(nat_station, pd.Timestamp("2024-06-15 15:00:00", tz="UTC"))

    off_hour_station = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2024-06-15 13:30:00"], utc=True),
            "T": [18.0],
            "RH": [60.0],
        }
    )
    with pytest.raises(ValueError, match="whole UTC hours"):
        select_completed_hours(off_hour_station, pd.Timestamp("2024-06-15 15:00:00", tz="UTC"))

    empty_station = pd.DataFrame(
        {
            "timestamp": pd.Series(pd.DatetimeIndex([], tz="UTC")),
            "T": pd.Series([], dtype="float64"),
            "RH": pd.Series([], dtype="float64"),
        }
    )
    empty_selected = select_completed_hours(
        empty_station, pd.Timestamp("2024-06-15 15:00:00", tz="UTC")
    )
    assert empty_selected.empty
    assert list(empty_selected.columns) == ["timestamp", "T", "RH"]
