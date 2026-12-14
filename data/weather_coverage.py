"""Standalone S01 Section 7 weather coverage audit for the ETH Wheat Leaf dataset.

Computes descriptive hour-label availability of numeric T/RH in published hourly
weather covariates for whole UTC hour-start labels in ceil(first)..floor(last),
plus a separate image-observation-hour availability metric. Per author
confirmation (2026-12-03), each hourly timestamp labels the beginning of its
interval [t, t+1h), so the last represented interval at floor(last) can extend
after the last image.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from data import eth_index, weather
from data.weather import REQUIRED_WEATHER_COLS, parse_weather_timestamps_utc

CAMERA_TZ = eth_index.CAMERA_TIMEZONE
UTC_TZ = eth_index.UTC_TIMEZONE
REQUIRED_LEAF_COLS = ("leaf_UID", "file_id")

REASON_FEWER_THAN_2_DISTINCT = "fewer_than_2_distinct_timestamps"
REASON_NO_ELIGIBLE_HOUR = "no_eligible_whole_utc_hour"


def parse_camera_timestamps_from_file_id(file_ids: pd.Series) -> pd.Series:
    """Parse UTC+02:00 camera clock from file_id prefix and convert to UTC."""
    return eth_index.parse_camera_local_timestamps_from_file_id(
        file_ids, source_tz=CAMERA_TZ
    ).dt.tz_convert(UTC_TZ)


def compute_weather_coverage(leaf_df: pd.DataFrame, weather_df: pd.DataFrame) -> dict[str, Any]:
    """Compute S01 Section 7 interval and image-observation coverage."""
    missing = set(REQUIRED_LEAF_COLS) - set(leaf_df.columns)
    if missing:
        raise ValueError(f"Leaf table missing required columns: {sorted(missing)}")

    raw_uids = leaf_df["leaf_UID"].astype("string")
    if raw_uids.isna().any() or (raw_uids.str.strip() == "").any():
        raise ValueError("Missing or blank leaf_UID found in leaf records.")

    parsed_weather, weather_summary = parse_weather_timestamps_utc(weather_df)
    valid_hours: set[pd.Timestamp] = set(
        parsed_weather.loc[
            parsed_weather["has_valid_t_rh"] & parsed_weather["is_whole_hour"],
            "timestamp_utc",
        ]
    )

    utc_times = parse_camera_timestamps_from_file_id(leaf_df["file_id"])
    leaf_work = pd.DataFrame({
        "leaf_UID": raw_uids.str.strip(),
        "camera_utc": utc_times,
    }).reset_index(drop=True)

    total_cov_hours, total_exp_hours = 0, 0
    eligible_seqs, total_seqs_ge_90 = 0, 0
    excluded_groups: list[dict[str, Any]] = []
    season_stats: dict[str, dict[str, int]] = {}

    for leaf_uid, group in leaf_work.groupby("leaf_UID", sort=True):
        g_times = group["camera_utc"]
        distinct_times = g_times.nunique()
        min_utc: pd.Timestamp = g_times.min()
        max_utc: pd.Timestamp = g_times.max()
        season = str(min_utc.year)

        s_entry = season_stats.setdefault(
            season,
            {"cov": 0, "exp": 0, "eligible": 0, "total": 0, "excluded": 0, "ge_90": 0},
        )
        s_entry["total"] += 1

        if distinct_times < 2:
            s_entry["excluded"] += 1
            excluded_groups.append({
                "leaf_UID": str(leaf_uid),
                "season": season,
                "image_records": len(group),
                "distinct_timestamps": distinct_times,
                "first_camera_utc": str(min_utc),
                "last_camera_utc": str(max_utc),
                "reason": REASON_FEWER_THAN_2_DISTINCT,
            })
            continue

        start_h = min_utc.ceil("h")
        end_h = max_utc.floor("h")
        if start_h > end_h:
            s_entry["excluded"] += 1
            excluded_groups.append({
                "leaf_UID": str(leaf_uid),
                "season": season,
                "image_records": len(group),
                "distinct_timestamps": distinct_times,
                "first_camera_utc": str(min_utc),
                "last_camera_utc": str(max_utc),
                "reason": REASON_NO_ELIGIBLE_HOUR,
            })
            continue

        hours = pd.date_range(start_h, end_h, freq="h", tz=UTC_TZ)
        exp_h = len(hours)
        cov_h = sum(h in valid_hours for h in hours)
        ge_90 = (cov_h * 10) >= (exp_h * 9)

        total_cov_hours += cov_h
        total_exp_hours += exp_h
        eligible_seqs += 1
        if ge_90:
            total_seqs_ge_90 += 1

        s_entry["cov"] += cov_h
        s_entry["exp"] += exp_h
        s_entry["eligible"] += 1
        if ge_90:
            s_entry["ge_90"] += 1

    by_season: dict[str, dict[str, Any]] = {}
    for s, st in sorted(season_stats.items()):
        by_season[s] = {
            "covered_hours": st["cov"],
            "expected_hours": st["exp"],
            "coverage_pct": round((st["cov"] / st["exp"]) * 100, 2) if st["exp"] else None,
            "eligible_sequences": st["eligible"],
            "total_sequences": st["total"],
            "excluded_sequences": st["excluded"],
            "sequences_ge_90_pct": st["ge_90"],
        }

    # Separate image-observation-hour metric
    obs_floored = leaf_work["camera_utc"].dt.floor("h")
    obs_covered = obs_floored.isin(valid_hours)
    obs_by_season: dict[str, dict[str, Any]] = {}
    for s, g_idx in leaf_work.groupby(leaf_work["camera_utc"].dt.year.astype("string")).groups.items():
        s_cov = int(obs_covered.loc[g_idx].sum())
        s_tot = len(g_idx)
        obs_by_season[str(s)] = {
            "covered_observations": s_cov,
            "total_observations": s_tot,
            "coverage_pct": round((s_cov / s_tot) * 100, 2) if s_tot else None,
        }

    total_seqs = eligible_seqs + len(excluded_groups)
    return {
        "weather": weather_summary,
        "leaf_summary": {
            "total_image_records": len(leaf_work),
            "total_sequences": total_seqs,
            "eligible_sequences": eligible_seqs,
            "excluded_sequences": len(excluded_groups),
            "excluded_fewer_than_2_distinct_timestamps": sum(
                1 for e in excluded_groups if e["reason"] == REASON_FEWER_THAN_2_DISTINCT
            ),
            "excluded_no_eligible_whole_utc_hour": sum(
                1 for e in excluded_groups if e["reason"] == REASON_NO_ELIGIBLE_HOUR
            ),
        },
        "interval_coverage": {
            "overall": {
                "covered_hours": total_cov_hours,
                "expected_hours": total_exp_hours,
                "coverage_pct": round((total_cov_hours / total_exp_hours) * 100, 2) if total_exp_hours else None,
                "eligible_sequences": eligible_seqs,
                "total_sequences": total_seqs,
                "excluded_sequences": len(excluded_groups),
                "sequences_ge_90_pct": total_seqs_ge_90,
            },
            "by_season": by_season,
        },
        "excluded_groups": excluded_groups,
        "image_observation_hour_coverage": {
            "overall": {
                "covered_observations": int(obs_covered.sum()),
                "total_observations": len(leaf_work),
                "coverage_pct": round((obs_covered.mean() * 100), 2) if len(leaf_work) else None,
            },
            "by_season": obs_by_season,
        },
    }


def audit_weather_coverage(root: str | Path | None = None) -> dict[str, Any]:
    """Load leaf RDS and weather CSV and run coverage audit."""
    data_root = weather.DEFAULT_DATA_ROOT if root is None else Path(root)
    if (data_root / "datasets" / "eth").is_dir():
        data_root = data_root / "datasets" / "eth"
    leaf_df = eth_index._read_leaf_table(data_root)
    weather_csv = weather._find_weather_csv(data_root)
    weather_df = pd.read_csv(weather_csv, dtype={"timestamp": "string"})
    report = compute_weather_coverage(leaf_df, weather_df)
    report["sources"] = {"dataset_root": str(data_root), "weather_csv": str(weather_csv)}
    return report


def format_report(report: dict[str, Any]) -> str:
    """Format audit dictionary for CLI output."""
    w = report["weather"]
    ls = report["leaf_summary"]
    ov = report["interval_coverage"]["overall"]
    obs_ov = report["image_observation_hour_coverage"]["overall"]
    ov_pct = "N/A" if ov["coverage_pct"] is None else f"{ov['coverage_pct']:.2f}%"
    obs_ov_pct = "N/A" if obs_ov["coverage_pct"] is None else f"{obs_ov['coverage_pct']:.2f}%"
    lines = [
        "--- ETH S01 SECTION 7 WEATHER COVERAGE AUDIT ---",
        f"Dataset root: {report.get('sources', {}).get('dataset_root')}",
        f"Weather CSV: {report.get('sources', {}).get('weather_csv')}",
        "",
        "[Published Weather Covariates (UTC working basis)]",
        f"Total published records: {w['total_records']:,}",
        f"Explicit clock records (YYYY-MM-DD HH:MM:SS): {w['explicit_time_records']:,}",
        f"Date-only midnight UTC records (YYYY-MM-DD): {w['date_only_midnight_records']:,}",
        f"Records with both numeric T and RH: {w['valid_t_rh_records']:,}",
        f"Records missing numeric T / RH / either: {w['missing_t_records']:,} / {w['missing_rh_records']:,} / {w['missing_either_t_rh_records']:,}",
        f"Distinct valid whole UTC hours: {w['distinct_valid_whole_utc_hours']:,}",
        f"UTC range: {w['first_utc']} -> {w['last_utc']}",
        "",
        "[Section 7 Sequence-Interval Hour-Label Availability (ceil(first) .. floor(last), whole UTC hour-start labels)]",
        f"Leaf records: {ls['total_image_records']:,} | Total leaf_UID sequences: {ls['total_sequences']:,} | "
        f"Eligible: {ls['eligible_sequences']:,} | Excluded: {ls['excluded_sequences']:,} "
        f"(singletons/<2 distinct times: {ls['excluded_fewer_than_2_distinct_timestamps']:,}, "
        f"no eligible whole UTC hour: {ls['excluded_no_eligible_whole_utc_hour']:,})",
        f"Overall eligible sequence-hour labels (both numeric T & RH): {ov['covered_hours']:,} / {ov['expected_hours']:,} "
        f"({ov_pct}) | Sequences >= 90%: {ov['sequences_ge_90_pct']:,} / {ov['eligible_sequences']:,}",
    ]
    for season, s_data in report["interval_coverage"]["by_season"].items():
        s_pct = "N/A" if s_data["coverage_pct"] is None else f"{s_data['coverage_pct']:.2f}%"
        lines.append(
            f"  Season {season}: {s_data['covered_hours']:,} / {s_data['expected_hours']:,} ({s_pct}) | "
            f"Eligible sequences: {s_data['eligible_sequences']:,} / {s_data['total_sequences']:,} | "
            f"Excluded: {s_data['excluded_sequences']:,} | Sequences >= 90%: {s_data['sequences_ge_90_pct']:,} / {s_data['eligible_sequences']:,}"
        )
    lines.extend([
        "",
        f"[Excluded leaf_UID Groups ({len(report['excluded_groups'])})]",
    ])
    for item in report["excluded_groups"]:
        lines.append(
            f"  - {item['leaf_UID']} (season {item['season']}): records={item['image_records']}, "
            f"distinct_times={item['distinct_timestamps']}, utc={item['first_camera_utc']}, reason={item['reason']}"
        )
    lines.extend([
        "",
        "[Separate Image-Observation-Hour Coverage (floor(camera_utc, 1h), both numeric T & RH; "
        "distinct from interval coverage and legacy eth_index.audit_eth_dataset)]",
        f"Overall image observations: {obs_ov['covered_observations']:,} / {obs_ov['total_observations']:,} ({obs_ov_pct})",
    ])
    for season, s_data in report["image_observation_hour_coverage"]["by_season"].items():
        obs_s_pct = "N/A" if s_data["coverage_pct"] is None else f"{s_data['coverage_pct']:.2f}%"
        lines.append(
            f"  Season {season}: {s_data['covered_observations']:,} / {s_data['total_observations']:,} ({obs_s_pct})"
        )
    lines.extend([
        "",
        "Note: Descriptive hour-label availability of both finite numeric T and RH on the UTC working basis "
        "for whole UTC hours in ceil(first)..floor(last). Per author confirmation (2026-12-03), each hourly "
        "timestamp labels the interval start [t, t+1h), so the last represented interval at floor(last) can "
        "extend after the last image. Does not declare K2 passed, create pathogen/severity labels, confirm "
        "physical station clock provenance, or claim real-time forecast availability.",
    ])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ETH S01 Section 7 weather coverage audit.")
    parser.add_argument("root", nargs="?", default=None, help="Optional dataset root.")
    args = parser.parse_args(argv)
    print(format_report(audit_weather_coverage(args.root)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
