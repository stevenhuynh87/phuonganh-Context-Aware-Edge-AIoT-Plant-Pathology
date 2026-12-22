"""Synthetic unit tests and optional RDS integration check for data.placl_pair_counts."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from data.placl_pair_counts import (
    DEFAULT_RDS_PATH,
    count_forecast_pairs,
    load_leaf_rds,
    match_forecast_pairs,
)


def _make_df(rows: list[tuple[str, str, str, object]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["leaf_UID", "file_id", "timestamp", "placl"])


@pytest.mark.parametrize("horizon", [24, 48, 72])
def test_exact_horizon_match(horizon: int) -> None:
    base = pd.Timestamp("2023-06-01 10:00:00")
    target = base + pd.Timedelta(hours=horizon)
    df = _make_df(
        [
            ("LEAF_1", "f0", base.isoformat(), 0.10),
            ("LEAF_1", "f1", target.isoformat(), 0.25),
        ]
    )

    pairs = match_forecast_pairs(df, horizon_hours=horizon, tolerance_hours=6)

    assert len(pairs) == 1
    row = pairs.iloc[0]
    assert row["source_file_id"] == "f0"
    assert row["target_file_id"] == "f1"
    assert row["delta_hours"] == pytest.approx(float(horizon))
    assert row["abs_error_hours"] == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("horizon", "lo_hours", "hi_hours"),
    [(24, 18, 30), (48, 42, 54), (72, 66, 78)],
)
def test_window_boundaries_inclusive(
    horizon: int, lo_hours: int, hi_hours: int
) -> None:
    base = pd.Timestamp("2023-06-01 00:00:00")
    df_lo = _make_df(
        [
            ("LEAF_1", "src", base.isoformat(), 0.1),
            ("LEAF_1", "lo", (base + pd.Timedelta(hours=lo_hours)).isoformat(), 0.2),
        ]
    )
    df_hi = _make_df(
        [
            ("LEAF_1", "src", base.isoformat(), 0.1),
            ("LEAF_1", "hi", (base + pd.Timedelta(hours=hi_hours)).isoformat(), 0.3),
        ]
    )

    pairs_lo = match_forecast_pairs(df_lo, horizon_hours=horizon, tolerance_hours=6)
    pairs_hi = match_forecast_pairs(df_hi, horizon_hours=horizon, tolerance_hours=6)

    assert len(pairs_lo) == 1
    assert pairs_lo.iloc[0]["target_file_id"] == "lo"
    assert pairs_lo.iloc[0]["delta_hours"] == pytest.approx(float(lo_hours))

    assert len(pairs_hi) == 1
    assert pairs_hi.iloc[0]["target_file_id"] == "hi"
    assert pairs_hi.iloc[0]["delta_hours"] == pytest.approx(float(hi_hours))


def test_outside_window_uses_exact_timestamps_without_rounding() -> None:
    base = pd.Timestamp("2023-06-01 12:00:00")
    df = _make_df(
        [
            ("LEAF_1", "src", base.isoformat(), 0.1),
            (
                "LEAF_1",
                "too_early",
                (base + pd.Timedelta(hours=17, minutes=59, seconds=59)).isoformat(),
                0.2,
            ),
            (
                "LEAF_1",
                "too_late",
                (base + pd.Timedelta(hours=30, minutes=0, seconds=1)).isoformat(),
                0.3,
            ),
        ]
    )

    pairs = match_forecast_pairs(df, horizon_hours=24, tolerance_hours=6)
    assert pairs.empty


def test_selects_closest_candidate() -> None:
    base = pd.Timestamp("2024-06-01 08:00:00")
    df = _make_df(
        [
            ("LEAF_1", "src", base.isoformat(), 0.1),
            ("LEAF_1", "h20", (base + pd.Timedelta(hours=20)).isoformat(), 0.2),
            (
                "LEAF_1",
                "h23_30",
                (base + pd.Timedelta(hours=23, minutes=30)).isoformat(),
                0.3,
            ),
            ("LEAF_1", "h26", (base + pd.Timedelta(hours=26)).isoformat(), 0.4),
        ]
    )

    pairs = match_forecast_pairs(df, horizon_hours=24, tolerance_hours=6)
    src_row = pairs.loc[pairs["source_file_id"] == "src"]
    assert len(src_row) == 1
    assert src_row.iloc[0]["target_file_id"] == "h23_30"
    assert src_row.iloc[0]["abs_error_hours"] == pytest.approx(0.5)


def test_tie_between_22h_and_26h_selects_earlier_22h() -> None:
    base = pd.Timestamp("2024-06-01 08:00:00")
    df = _make_df(
        [
            ("LEAF_1", "src", base.isoformat(), 0.1),
            ("LEAF_1", "h22", (base + pd.Timedelta(hours=22)).isoformat(), 0.2),
            ("LEAF_1", "h26", (base + pd.Timedelta(hours=26)).isoformat(), 0.3),
        ]
    )

    pairs = match_forecast_pairs(df, horizon_hours=24, tolerance_hours=6)
    assert len(pairs) == 1
    assert pairs.iloc[0]["source_file_id"] == "src"
    assert pairs.iloc[0]["target_file_id"] == "h22"
    assert pairs.iloc[0]["delta_hours"] == pytest.approx(22.0)


def test_does_not_match_across_leaves() -> None:
    df = _make_df(
        [
            ("LEAF_A", "a0", "2023-06-01 10:00:00", 0.1),
            ("LEAF_B", "b1", "2023-06-02 10:00:00", 0.2),
        ]
    )

    pairs = match_forecast_pairs(df, horizon_hours=24, tolerance_hours=6)
    assert pairs.empty


def test_does_not_match_across_seasons() -> None:
    df = _make_df(
        [
            ("LEAF_X", "y2023", "2023-12-31 12:00:00", 0.1),
            ("LEAF_X", "y2024", "2024-01-01 12:00:00", 0.2),
        ]
    )

    pairs = match_forecast_pairs(df, horizon_hours=24, tolerance_hours=6)
    assert pairs.empty
    report = count_forecast_pairs(df, horizons=(24,), tolerance_hours=6)
    assert report["totals"][0]["total_pairs"] == 0
    assert report["totals"][0]["total_sources"] == 2
    assert report["totals"][0]["total_unmatched"] == 2


def test_does_not_select_past_or_equal_timestamp() -> None:
    df = _make_df(
        [
            ("LEAF_1", "past", "2023-06-01 10:00:00", 0.1),
            ("LEAF_1", "same_a", "2023-06-01 10:00:00", 0.2),
        ]
    )

    pairs = match_forecast_pairs(df, horizon_hours=24, tolerance_hours=6)
    assert pairs.empty


def test_no_candidate_leaves_all_sources_unmatched() -> None:
    df = _make_df(
        [
            ("LEAF_1", "f0", "2023-06-01 10:00:00", 0.1),
            ("LEAF_1", "f1", "2023-06-01 15:00:00", 0.2),
            ("LEAF_1", "f2", "2023-06-05 10:00:00", 0.3),
        ]
    )

    report = count_forecast_pairs(df, horizons=(24,), tolerance_hours=6)
    row = report["by_year"][0]
    assert row["sources"] == 3
    assert row["pairs"] == 0
    assert row["leaves"] == 0
    assert row["unmatched"] == 3


def test_missing_or_invalid_placl_excluded_from_both_ends() -> None:
    base = pd.Timestamp("2023-06-01 00:00:00")
    df = _make_df(
        [
            ("LEAF_1", "bad_nan", base.isoformat(), float("nan")),
            ("LEAF_1", "bad_none", (base + pd.Timedelta(hours=1)).isoformat(), None),
            ("LEAF_1", "bad_inf", (base + pd.Timedelta(hours=2)).isoformat(), math.inf),
            (
                "LEAF_1",
                "bad_ninf",
                (base + pd.Timedelta(hours=3)).isoformat(),
                -math.inf,
            ),
            ("LEAF_1", "bad_neg", (base + pd.Timedelta(hours=4)).isoformat(), -0.01),
            ("LEAF_1", "bad_hi", (base + pd.Timedelta(hours=5)).isoformat(), 1.01),
            ("LEAF_1", "bad_str", (base + pd.Timedelta(hours=6)).isoformat(), "bad"),
            ("LEAF_1", "good_src", (base + pd.Timedelta(hours=10)).isoformat(), 0.0),
            (
                "LEAF_1",
                "bad_tgt_exact",
                (base + pd.Timedelta(hours=34)).isoformat(),
                1.5,
            ),
            (
                "LEAF_1",
                "good_tgt_valid",
                (base + pd.Timedelta(hours=36)).isoformat(),
                1.0,
            ),
        ]
    )

    report = count_forecast_pairs(df, horizons=(24,), tolerance_hours=6)
    assert report["validation"]["valid_placl_rows"] == 2
    assert report["validation"]["invalid_placl_rows"] == 8

    pairs = match_forecast_pairs(df, horizon_hours=24, tolerance_hours=6)
    assert len(pairs) == 1
    assert pairs.iloc[0]["source_file_id"] == "good_src"
    assert pairs.iloc[0]["target_file_id"] == "good_tgt_valid"


def test_singleton_sequence() -> None:
    df = _make_df([("SINGLETON", "only", "2024-06-15 12:00:00", 0.5)])

    report = count_forecast_pairs(df, horizons=(24, 48, 72), tolerance_hours=6)
    for row in report["by_year"]:
        assert row["sources"] == 1
        assert row["pairs"] == 0
        assert row["leaves"] == 0
        assert row["unmatched"] == 1


def test_invariant_to_reversed_row_order() -> None:
    df = _make_df(
        [
            ("LEAF_A", "a0", "2023-06-01 08:00:00", 0.1),
            ("LEAF_A", "a1", "2023-06-02 06:00:00", 0.2),
            ("LEAF_A", "a2", "2023-06-02 10:00:00", 0.3),
            ("LEAF_B", "b0", "2024-06-10 09:00:00", 0.05),
            ("LEAF_B", "b1", "2024-06-11 10:30:00", 0.15),
            ("LEAF_B", "b2", "2024-06-13 09:00:00", 0.4),
        ]
    )
    reversed_df = df.iloc[::-1].reset_index(drop=True)

    assert count_forecast_pairs(df) == count_forecast_pairs(reversed_df)
    for horizon in (24, 48, 72):
        pd.testing.assert_frame_equal(
            match_forecast_pairs(df, horizon_hours=horizon),
            match_forecast_pairs(reversed_df, horizon_hours=horizon),
        )


def test_multiple_sources_may_share_same_target() -> None:
    base = pd.Timestamp("2023-06-01 00:00:00")
    df = _make_df(
        [
            ("LEAF_1", "s0", base.isoformat(), 0.1),
            ("LEAF_1", "s2", (base + pd.Timedelta(hours=2)).isoformat(), 0.15),
            ("LEAF_1", "tgt", (base + pd.Timedelta(hours=24)).isoformat(), 0.3),
        ]
    )

    pairs = match_forecast_pairs(df, horizon_hours=24, tolerance_hours=6)
    assert len(pairs) == 2
    assert set(pairs["source_file_id"]) == {"s0", "s2"}
    assert set(pairs["target_file_id"]) == {"tgt"}
    assert pairs["leaf_UID"].nunique() == 1


def test_load_leaf_rds_rejects_aug_file() -> None:
    with pytest.raises(ValueError, match="data_leaf_aug.rds"):
        load_leaf_rds("data_leaf_aug.rds")


def test_real_rds_pair_counts_when_present() -> None:
    if not DEFAULT_RDS_PATH.is_file():
        pytest.skip(f"Local ETH RDS file absent: {DEFAULT_RDS_PATH}")

    leaf_df = load_leaf_rds(DEFAULT_RDS_PATH)
    report = count_forecast_pairs(leaf_df, horizons=(24, 48, 72), tolerance_hours=6)

    assert report["validation"]["invalid_placl_rows"] == 0
    for row in report["by_year"]:
        assert row["pairs"] + row["unmatched"] == row["sources"]
    for row in report["totals"]:
        assert row["total_pairs"] + row["total_unmatched"] == row["total_sources"]
