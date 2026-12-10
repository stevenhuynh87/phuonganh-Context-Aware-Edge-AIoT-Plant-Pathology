"""Focused synthetic unit tests for data.weather_coverage (S01 Section 7)."""

from __future__ import annotations

import pandas as pd
import pytest

from data.weather_coverage import (
    REASON_FEWER_THAN_2_DISTINCT,
    REASON_NO_ELIGIBLE_HOUR,
    compute_weather_coverage,
    format_report,
    parse_camera_timestamps_from_file_id,
    parse_weather_timestamps_utc,
)


def test_fixed_offset_conversion_interval_bounds_and_shared_hour_counting() -> None:
    """Verify fixed UTC+02:00 -> UTC conversion, ceil/floor bounds, and shared hours.

    Also tests regression: duplicate pandas DataFrame index ([0, 0, 0, ...]) must not break grouping.
    """
    # Fixed UTC+02:00 in June:
    # - LEAF_A: 12:00:00 (+02:00) = 10:00:00 UTC .. 14:00:00 (+02:00) = 12:00:00 UTC -> 10, 11, 12 UTC (3h)
    # - LEAF_B: 12:00:01 (+02:00) = 10:00:01 UTC .. 14:59:59 (+02:00) = 12:59:59 UTC -> 11, 12 UTC (2h)
    # Fixed UTC+02:00 in January (no DST shift):
    # - LEAF_W: 10:15:00 (+02:00) = 08:15:00 UTC .. 11:00:00 (+02:00) = 09:00:00 UTC -> 09 UTC (1h)
    # Note duplicate index [0, 0, 0, 0, 0, 0, 0] to guard against loc/idxmin bugs.
    leaf_df = pd.DataFrame(
        {
            "leaf_UID": [
                "LEAF_A",
                "LEAF_A",
                "LEAF_B",
                "LEAF_B",
                "LEAF_B",
                "LEAF_W",
                "LEAF_W",
            ],
            "file_id": [
                "20240615_120000_LEAF_A.JPG",
                "20240615_140000_LEAF_A.JPG",
                "20240615_120001_LEAF_B.JPG",
                "20240615_133000_LEAF_B.JPG",
                "20240615_145959_LEAF_B.JPG",
                "20230115_101500_LEAF_W.JPG",
                "20230115_110000_LEAF_W.JPG",
            ],
        },
        index=[0, 0, 0, 0, 0, 0, 0],
    )
    weather_df = pd.DataFrame(
        {
            "timestamp": [
                "2023-01-15 09:00:00",
                "2024-06-15 10:00:00",
                "2024-06-15 11:00:00",
                "2024-06-15 12:00:00",
            ],
            "mean_tmp": [2.0, 18.0, 19.0, 20.0],
            "mean_rh": [80.0, 60.0, 58.0, 55.0],
        }
    )

    orig_leaf = leaf_df.copy(deep=True)
    orig_weather = weather_df.copy(deep=True)

    report = compute_weather_coverage(leaf_df, weather_df)

    pd.testing.assert_frame_equal(leaf_df, orig_leaf)
    pd.testing.assert_frame_equal(weather_df, orig_weather)

    overall = report["interval_coverage"]["overall"]
    assert overall["eligible_sequences"] == 3
    assert overall["covered_hours"] == 6  # LEAF_A (3) + LEAF_B (2) + LEAF_W (1)
    assert overall["expected_hours"] == 6
    assert overall["coverage_pct"] == 100.0

    by_season = report["interval_coverage"]["by_season"]
    assert by_season["2023"]["covered_hours"] == 1
    assert by_season["2023"]["expected_hours"] == 1
    assert by_season["2023"]["eligible_sequences"] == 1
    assert by_season["2024"]["covered_hours"] == 5
    assert by_season["2024"]["expected_hours"] == 5
    assert by_season["2024"]["eligible_sequences"] == 2

    # Assert regression fix for repeated index [0, 0, ...]: numerator/denominator must not duplicate
    obs_ov = report["image_observation_hour_coverage"]["overall"]
    assert obs_ov["covered_observations"] == 6
    assert obs_ov["total_observations"] == 7
    assert obs_ov["coverage_pct"] == 85.71

    obs_s = report["image_observation_hour_coverage"]["by_season"]
    assert obs_s["2023"]["covered_observations"] == 1
    assert obs_s["2023"]["total_observations"] == 2
    assert obs_s["2024"]["covered_observations"] == 5
    assert obs_s["2024"]["total_observations"] == 5


def test_date_only_midnight_utc_and_strict_parsing_failures() -> None:
    """Date-only entries parse as 00:00 UTC and are counted; bad timestamps raise."""
    leaf_df = pd.DataFrame(
        {
            "leaf_UID": ["LEAF_MID", "LEAF_MID"],
            "file_id": [
                "20240601_011000_LEAF_MID.JPG",
                "20240601_032000_LEAF_MID.JPG",
            ],
        }
    )
    weather_df = pd.DataFrame(
        {
            "timestamp": [
                "2024-06-01",
                "2024-06-01 01:00:00",
            ],
            "mean_tmp": [12.5, 12.1],
            "mean_rh": [90.0, 91.0],
        }
    )

    report = compute_weather_coverage(leaf_df, weather_df)
    assert report["weather"]["total_records"] == 2
    assert report["weather"]["date_only_midnight_records"] == 1
    assert report["weather"]["explicit_time_records"] == 1
    assert report["interval_coverage"]["overall"]["covered_hours"] == 2
    assert report["interval_coverage"]["overall"]["expected_hours"] == 2

    for bad_ts in ["not-a-timestamp", "2024-02-30", "2024-06-01T01:00:00Z", None]:
        bad_weather = pd.DataFrame(
            {"timestamp": [bad_ts], "mean_tmp": [10.0], "mean_rh": [70.0]}
        )
        with pytest.raises(ValueError):
            parse_weather_timestamps_utc(bad_weather)

    with pytest.raises(ValueError):
        parse_camera_timestamps_from_file_id(pd.Series(["bad_file_id.JPG"]))
    with pytest.raises(ValueError):
        parse_camera_timestamps_from_file_id(pd.Series(["20240230_120000_x.JPG"]))


def test_fixed_offset_on_swiss_dst_transition_dates() -> None:
    """Swiss DST change dates at 02:30 stay fixed UTC+02:00 and become 00:30 UTC."""
    parsed_utc = parse_camera_timestamps_from_file_id(
        pd.Series(["20240331_023000_dst_spring.JPG", "20241027_023000_dst_fall.JPG"])
    )
    assert list(parsed_utc) == [
        pd.Timestamp("2024-03-31 00:30:00", tz="UTC"),
        pd.Timestamp("2024-10-27 00:30:00", tz="UTC"),
    ]


def test_missing_t_or_rh_not_covered_while_zero_is_valid() -> None:
    """Both numeric T and RH are required; 0 is valid, missing/non-numeric is not."""
    leaf_df = pd.DataFrame(
        {
            "leaf_UID": ["LEAF_TRH", "LEAF_TRH"],
            "file_id": [
                "20240610_120000_LEAF_TRH.JPG",
                "20240610_150000_LEAF_TRH.JPG",
            ],
        }
    )
    weather_df = pd.DataFrame(
        {
            "timestamp": [
                "2024-06-10 10:00:00",  # 0.0 and 0.0 -> valid
                "2024-06-10 11:00:00",  # missing T -> invalid
                "2024-06-10 12:00:00",  # missing RH -> invalid
                "2024-06-10 13:00:00",  # non-numeric RH -> invalid
            ],
            "mean_tmp": [0.0, None, 15.0, 16.0],
            "mean_rh": [0.0, 80.0, float("nan"), "NA"],
        }
    )

    report = compute_weather_coverage(leaf_df, weather_df)
    assert report["weather"]["valid_t_rh_records"] == 1
    assert report["weather"]["missing_t_records"] == 1
    assert report["weather"]["missing_rh_records"] == 2
    assert report["weather"]["missing_either_t_rh_records"] == 3

    ov = report["interval_coverage"]["overall"]
    assert ov["covered_hours"] == 1
    assert ov["expected_hours"] == 4
    assert ov["coverage_pct"] == 25.0

    obs = report["image_observation_hour_coverage"]["overall"]
    assert obs["covered_observations"] == 1
    assert obs["total_observations"] == 2
    assert obs["coverage_pct"] == 50.0


def test_excluded_singletons_duplicate_times_and_no_eligible_hour_groups() -> None:
    """Singletons, duplicate-timestamp leaves, and sub-hour spans stay out of interval denominator."""
    leaf_df = pd.DataFrame(
        {
            "leaf_UID": [
                "SINGLETON_EXACT_HOUR",
                "DUP_TIME_LEAF",
                "DUP_TIME_LEAF",
                "SUB_HOUR_SPAN",
                "SUB_HOUR_SPAN",
            ],
            "file_id": [
                "20240615_120000_SINGLETON.JPG",
                "20240615_130000_DUP_A.JPG",
                "20240615_130000_DUP_B.JPG",
                "20240615_141000_SUB_A.JPG",
                "20240615_145000_SUB_B.JPG",
            ],
        }
    )
    weather_df = pd.DataFrame(
        {
            "timestamp": [
                "2024-06-15 10:00:00",
                "2024-06-15 11:00:00",
                "2024-06-15 12:00:00",
            ],
            "mean_tmp": [18.0, 19.0, 20.0],
            "mean_rh": [60.0, 58.0, 55.0],
        }
    )

    report = compute_weather_coverage(leaf_df, weather_df)
    ov = report["interval_coverage"]["overall"]
    assert ov["eligible_sequences"] == 0
    assert ov["total_sequences"] == 3
    assert ov["excluded_sequences"] == 3
    assert ov["covered_hours"] == 0
    assert ov["expected_hours"] == 0
    assert ov["coverage_pct"] is None

    reasons = {item["leaf_UID"]: item["reason"] for item in report["excluded_groups"]}
    assert reasons == {
        "SINGLETON_EXACT_HOUR": REASON_FEWER_THAN_2_DISTINCT,
        "DUP_TIME_LEAF": REASON_FEWER_THAN_2_DISTINCT,
        "SUB_HOUR_SPAN": REASON_NO_ELIGIBLE_HOUR,
    }

    # Formatting report when coverage_pct is None (e.g. only singletons/no eligible hours) must print N/A without TypeError
    rendered = format_report(report)
    assert "0 / 0 (N/A)" in rendered

    # Missing or blank leaf_UID must raise ValueError
    for bad_uid in [None, "", "   "]:
        bad_df = pd.DataFrame({"leaf_UID": [bad_uid], "file_id": ["20240615_120000_x.JPG"]})
        with pytest.raises(ValueError):
            compute_weather_coverage(bad_df, weather_df)


def test_interval_vs_image_observation_hour_coverage_difference_and_no_k2_claim() -> None:
    """Demonstrate difference between interval coverage and observation-hour coverage."""
    leaf_df = pd.DataFrame(
        {
            "leaf_UID": ["LEAF_DIFF", "LEAF_DIFF"],
            "file_id": [
                "20240620_121000_LEAF_DIFF.JPG",
                "20240620_152000_LEAF_DIFF.JPG",
            ],
        }
    )
    weather_df = pd.DataFrame(
        {
            "timestamp": [
                "2024-06-20 10:00:00",
                "2024-06-20 11:00:00",
                "2024-06-20 13:00:00",
            ],
            "mean_tmp": [17.0, 18.0, 21.0],
            "mean_rh": [65.0, 62.0, 50.0],
        }
    )

    report = compute_weather_coverage(leaf_df, weather_df)

    ic = report["interval_coverage"]["overall"]
    obs = report["image_observation_hour_coverage"]["overall"]

    assert ic["covered_hours"] == 2
    assert ic["expected_hours"] == 3
    assert ic["coverage_pct"] == 66.67

    assert obs["covered_observations"] == 2
    assert obs["total_observations"] == 2
    assert obs["coverage_pct"] == 100.0
    assert ic["coverage_pct"] != obs["coverage_pct"]

    assert "k2_passed" not in report
    assert "k2_weather_met" not in report
    assert "pathogens" not in report
    assert "severity" not in report

    rendered = format_report(report)
    assert "2 / 3 (66.67%)" in rendered
    assert "2 / 2 (100.00%)" in rendered
    assert "Hour-Label Availability" in rendered
    assert "interval start [t, t+1h)" in rendered
    assert "extend after the last image" in rendered
    assert "UTC working basis" in rendered
    assert "physical station clock provenance" in rendered
    assert "real-time forecast availability" in rendered
    assert "Does not declare K2 passed" in rendered
    assert "interval start/end" not in rendered
