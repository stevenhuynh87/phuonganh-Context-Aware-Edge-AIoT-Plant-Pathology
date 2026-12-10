"""Focused synthetic unit tests for data.weather_reconciliation (S01)."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd
import pytest

from data.weather_reconciliation import (
    SELECTED_POSITION_IDS,
    format_markdown_report,
    main,
    measure_local_input_packages,
    reconcile_dataframes,
    reconcile_weather_files,
)

RAW_COLUMNS = [
    "position.id",
    "position_z",
    "timestamp",
    "value",
    "covariate.id",
    "covariate.label",
    "covariate.name",
    "covariate.si_unit",
    "site.label",
    "position.name",
]


def _make_raw_rows(position_id: int, records: list[tuple[str, str, str]]) -> pd.DataFrame:
    """Build a synthetic raw station table matching the verified ETH export schema."""
    rows = []
    for ts, cov_label, val in records:
        rows.append(
            {
                "position.id": position_id,
                "position_z": 2.0,
                "timestamp": ts,
                "value": val,
                "covariate.id": 1 if cov_label == "TmpAir" else 2,
                "covariate.label": cov_label,
                "covariate.name": "Air temperature" if cov_label == "TmpAir" else "Relative humidity",
                "covariate.si_unit": "C" if cov_label == "TmpAir" else "%",
                "site.label": "FIP",
                "position.name": f"pos_{position_id}",
            }
        )
    return pd.DataFrame(rows, columns=RAW_COLUMNS)


def _write_station_zip(zip_path: Path, files: dict[str, pd.DataFrame]) -> None:
    with zipfile.ZipFile(zip_path, "w") as zf:
        for name, df in files.items():
            zf.writestr(name, df.to_csv(index=False))


def _write_five_position_zip(
    zip_path: Path,
    per_position_records: dict[int, list[tuple[str, str, str]]],
    include_pos1: list[tuple[str, str, str]] | None = None,
) -> None:
    """Write a valid 5-position (72-76) station ZIP, optionally with excluded position 1."""
    files: dict[str, pd.DataFrame] = {}
    if include_pos1 is not None:
        files["covar_data_position_id_1_year_range_2022-2024.csv"] = _make_raw_rows(1, include_pos1)
    for pos in SELECTED_POSITION_IDS:
        files[f"covar_data_position_id_{pos}_year_range_2022-2024.csv"] = _make_raw_rows(
            pos, per_position_records[pos]
        )
    _write_station_zip(zip_path, files)


def _uniform_five_positions(
    records: list[tuple[str, str, str]],
) -> dict[int, list[tuple[str, str, str]]]:
    return {pos: list(records) for pos in SELECTED_POSITION_IDS}


def test_zip_reconciliation_five_positions_midnight_and_na_ffill(tmp_path: Path, capsys) -> None:
    """Verify positions 72-76 selection (excluding 1), midnight match, NA-propagating mean, and independent ffill."""
    # Position 1 has extreme sentinel values; if included, reconciliation must fail.
    pos1_records = [
        ("20230501T230000+0000", "TmpAir", "999.0"),
        ("20230501T230000+0000", "RhAir", "999.0"),
    ]
    # Across 5 positions (72..76):
    # - 23:00: TmpAir mean(10,11,12,13,14)=12.0; RhAir mean(80,81,82,83,84)=82.0
    # - 00:00 (date-only "2023-05-02"): TmpAir mean(8,9,10,11,12)=10.0; RhAir mean(84,85,86,87,88)=86.0
    # - 01:00: pos 73 TmpAir is NA -> NA-propagating mean = NA -> ffill TmpAir=10.0; RhAir mean(70..74)=72.0
    # - 02:00: pos 72 TmpAir & RhAir both NA -> both ffill from 01:00 (TmpAir=10.0, RhAir=72.0)
    # - 03:00: only TmpAir present (mean 13..17=15.0); RhAir absent -> outer join NA -> ffill RhAir=72.0
    per_pos: dict[int, list[tuple[str, str, str]]] = {}
    for offset, pos in enumerate(SELECTED_POSITION_IDS):
        per_pos[pos] = [
            ("20230501T230000+0000", "TmpAir", str(10.0 + offset)),
            ("20230501T230000+0000", "RhAir", str(80.0 + offset)),
            ("20230502T000000+0000", "TmpAir", str(8.0 + offset)),
            ("20230502T000000+0000", "RhAir", str(84.0 + offset)),
            ("20230502T010000+0000", "TmpAir", "NA" if pos == 73 else "50.0"),
            ("20230502T010000+0000", "RhAir", str(70.0 + offset)),
            ("20230502T020000+0000", "TmpAir", "NA" if pos == 72 else "20.0"),
            ("20230502T020000+0000", "RhAir", "NA" if pos == 72 else "60.0"),
            ("20230502T030000+0000", "TmpAir", str(13.0 + offset)),
        ]

    zip_path = tmp_path / "covar_data_position_id_.zip"
    _write_five_position_zip(zip_path, per_pos, include_pos1=pos1_records)

    pub_csv = tmp_path / "weather_covariates.csv"
    pd.DataFrame(
        {
            "timestamp": [
                "2023-05-01 23:00:00",
                "2023-05-02",
                "2023-05-02 01:00:00",
                "2023-05-02 02:00:00",
                "2023-05-02 03:00:00",
            ],
            "mean_tmp": [12.0, 10.0, 10.0, 10.0, 15.0],
            "mean_rh": [82.0, 86.0, 72.0, 72.0, 72.0],
        }
    ).to_csv(pub_csv, index=False)

    report = reconcile_weather_files(zip_path, weather_csv=pub_csv)

    assert report["passed"] is True
    assert report["sources"]["zip_basename"] == "covar_data_position_id_.zip"
    assert len(report["sources"]["zip_sha256"]) == 64
    assert report["sources"]["selected_file_count"] == 5
    assert report["sources"]["excluded_file_count"] == 1
    assert report["published_total_rows"] == 5
    assert report["published_explicit_time_rows"] == 4
    assert report["published_date_only_rows"] == 1
    assert report["total_joint_matched_rows"] == 5
    assert report["explicit_time_joint_matched_rows"] == 4
    assert report["date_only_midnight_joint_matched_rows"] == 1
    assert report["raw_ffill_tmp_hours"] == 2
    assert report["raw_ffill_rh_hours"] == 2
    assert report["raw_ffill_both_hours"] == 1
    assert report["raw_unfilled_na_hours"] == 0

    exit_code = main(["--zip", str(zip_path), "--weather-csv", str(pub_csv)])
    assert exit_code == 0
    stdout = capsys.readouterr().out
    assert "# Hourly Station Exports to Published Weather Reconciliation (S01)" in stdout
    assert "**PASS**" in stdout
    assert "## 3. Reproduce the check" in stdout
    assert "--include-local-sizes" not in stdout
    assert report["sources"]["zip_sha256"] in stdout
    assert str(tmp_path) not in stdout
    assert "minute-level logger observations" in stdout
    assert "not minute-to-hour aggregation" in stdout
    assert "beginning of its averaging interval [t, t+1h)" in stdout
    assert "Physical station clock provenance and K2 remain open." in stdout
    assert "marks interval start or end" not in stdout


def test_deliberate_mismatch_strict_atol_and_failure_note(tmp_path: Path, capsys) -> None:
    """Deliberate difference > 1e-9 fails (no rtol) and failure output never claims UTC support."""
    zip_path = tmp_path / "covar_data_position_id_.zip"
    _write_five_position_zip(
        zip_path,
        _uniform_five_positions(
            [
                ("20230501T100000+0000", "TmpAir", "100.0"),
                ("20230501T100000+0000", "RhAir", "50.0"),
            ]
        ),
    )

    # Difference of 5e-10 <= 1e-9 passes.
    pub_ok = tmp_path / "weather_ok.csv"
    pd.DataFrame(
        {"timestamp": ["2023-05-01 10:00:00"], "mean_tmp": [100.0 + 5e-10], "mean_rh": [50.0]}
    ).to_csv(pub_ok, index=False)
    assert reconcile_weather_files(zip_path, weather_csv=pub_ok)["passed"] is True

    # Difference of 2e-9 > 1e-9 (relative error 2e-11) MUST fail (no relative tolerance).
    pub_bad = tmp_path / "weather_bad.csv"
    pd.DataFrame(
        {"timestamp": ["2023-05-01 10:00:00"], "mean_tmp": [100.0 + 2e-9], "mean_rh": [50.0]}
    ).to_csv(pub_bad, index=False)

    bad_report = reconcile_weather_files(zip_path, weather_csv=pub_bad)
    assert bad_report["passed"] is False
    assert bad_report["tmp_mismatch_rows"] == 1
    assert bad_report["rh_mismatch_rows"] == 0
    assert bad_report["value_mismatch_rows"] == 1

    assert main(["--zip", str(zip_path), "--weather-csv", str(pub_bad)]) == 1
    stdout = capsys.readouterr().out
    assert "**FAIL**" in stdout
    assert "does not support reading the published CSV as UTC" in stdout
    assert "This match supports reading" not in stdout


def test_missing_source_and_unexpected_station_hours(tmp_path: Path, capsys) -> None:
    """Missing published hours (unexpected raw hours) and missing source hours both fail."""
    zip_path = tmp_path / "covar_data_position_id_.zip"
    _write_five_position_zip(
        zip_path,
        _uniform_five_positions(
            [
                ("20230501T100000+0000", "TmpAir", "15.0"),
                ("20230501T100000+0000", "RhAir", "60.0"),
                ("20230501T110000+0000", "TmpAir", "16.0"),
                ("20230501T110000+0000", "RhAir", "58.0"),
            ]
        ),
    )

    # Published CSV is missing 11:00 UTC -> unexpected raw station hour.
    pub_missing = tmp_path / "pub_missing.csv"
    pd.DataFrame(
        {"timestamp": ["2023-05-01 10:00:00"], "mean_tmp": [15.0], "mean_rh": [60.0]}
    ).to_csv(pub_missing, index=False)
    rep_unexpected = reconcile_weather_files(zip_path, weather_csv=pub_missing)
    assert rep_unexpected["passed"] is False
    assert rep_unexpected["unexpected_raw_station_hours"] == 1
    assert rep_unexpected["missing_in_raw_hours"] == 0
    assert main(["--zip", str(zip_path), "--weather-csv", str(pub_missing)]) == 1
    assert "This match supports reading" not in capsys.readouterr().out

    # Published CSV has extra 12:00 UTC absent from raw export -> missing in raw.
    pub_extra = tmp_path / "pub_extra.csv"
    pd.DataFrame(
        {
            "timestamp": [
                "2023-05-01 10:00:00",
                "2023-05-01 11:00:00",
                "2023-05-01 12:00:00",
            ],
            "mean_tmp": [15.0, 16.0, 17.0],
            "mean_rh": [60.0, 58.0, 55.0],
        }
    ).to_csv(pub_extra, index=False)
    rep_missing_raw = reconcile_weather_files(zip_path, weather_csv=pub_extra)
    assert rep_missing_raw["passed"] is False
    assert rep_missing_raw["missing_in_raw_hours"] == 1
    assert rep_missing_raw["unexpected_raw_station_hours"] == 0
    assert main(["--zip", str(zip_path), "--weather-csv", str(pub_extra)]) == 1
    assert "This match supports reading" not in capsys.readouterr().out


def test_rejects_missing_duplicate_wrong_position_off_hour_and_missing_label(tmp_path: Path) -> None:
    """Require exact 5 members 72-76, matching position.id, whole UTC hours, and covariate.label."""
    sample_records = [
        ("20230502T000000+0000", "TmpAir", "10.0"),
        ("20230502T000000+0000", "RhAir", "80.0"),
    ]
    pub_csv = tmp_path / "pub.csv"
    pd.DataFrame({"timestamp": ["2023-05-02"], "mean_tmp": [10.0], "mean_rh": [80.0]}).to_csv(pub_csv, index=False)

    # Missing position 76 (only 72..75 present).
    missing_zip = tmp_path / "missing_76.zip"
    _write_station_zip(
        missing_zip,
        {
            f"covar_data_position_id_{pos}_year_range_2022-2024.csv": _make_raw_rows(pos, sample_records)
            for pos in (72, 73, 74, 75)
        },
    )
    with pytest.raises(ValueError, match="Missing required station CSV"):
        reconcile_weather_files(missing_zip, weather_csv=pub_csv)

    # Duplicate member for position 72 (two files matching position 72).
    dup_zip = tmp_path / "dup_72.zip"
    dup_files = {
        f"covar_data_position_id_{pos}_year_range_2022-2024.csv": _make_raw_rows(pos, sample_records)
        for pos in SELECTED_POSITION_IDS
    }
    dup_files["nested/covar_data_position_id_72_year_range_2022-2024.csv"] = _make_raw_rows(72, sample_records)
    _write_station_zip(dup_zip, dup_files)
    with pytest.raises(ValueError, match="Duplicate station CSV"):
        reconcile_weather_files(dup_zip, weather_csv=pub_csv)

    # Filename says position 72, but rows carry position.id = 73.
    wrong_id_zip = tmp_path / "wrong_id.zip"
    wrong_id_files = {
        f"covar_data_position_id_{pos}_year_range_2022-2024.csv": _make_raw_rows(pos, sample_records)
        for pos in SELECTED_POSITION_IDS
    }
    wrong_id_files["covar_data_position_id_72_year_range_2022-2024.csv"] = _make_raw_rows(73, sample_records)
    _write_station_zip(wrong_id_zip, wrong_id_files)
    with pytest.raises(ValueError, match="not matching filename position 72"):
        reconcile_weather_files(wrong_id_zip, weather_csv=pub_csv)

    # Off-hour raw station timestamp (minute=30) is rejected.
    off_hour_raw = _make_raw_rows(
        72,
        [
            ("20230502T003000+0000", "TmpAir", "10.0"),
            ("20230502T003000+0000", "RhAir", "80.0"),
        ],
    )
    with pytest.raises(ValueError, match="Off-hour"):
        reconcile_dataframes(off_hour_raw, pd.DataFrame({"timestamp": ["2023-05-02"], "mean_tmp": [10.0], "mean_rh": [80.0]}))

    # Must use covariate.label (not covariate.name alias).
    no_label_raw = _make_raw_rows(72, sample_records).drop(columns=["covariate.label"])
    no_label_raw["covariate.name"] = ["TmpAir", "RhAir"]
    with pytest.raises(ValueError, match="covariate.label"):
        reconcile_dataframes(no_label_raw, pd.DataFrame({"timestamp": ["2023-05-02"], "mean_tmp": [10.0], "mean_rh": [80.0]}))


def test_rejects_duplicate_published_empty_bad_tz_and_unfilled_na(tmp_path: Path) -> None:
    """Duplicate published timestamps, empty/non-UTC inputs raise; leading unfilled NA fails."""
    raw_ok = _make_raw_rows(
        72,
        [
            ("20230502T000000+0000", "TmpAir", "10.0"),
            ("20230502T000000+0000", "RhAir", "80.0"),
        ],
    )

    dup_pub = pd.DataFrame(
        {
            "timestamp": ["2023-05-02", "2023-05-02 00:00:00"],
            "mean_tmp": [10.0, 10.0],
            "mean_rh": [80.0, 80.0],
        }
    )
    with pytest.raises(ValueError, match="duplicate"):
        reconcile_dataframes(raw_ok, dup_pub)

    with pytest.raises(ValueError, match="empty"):
        reconcile_dataframes(raw_ok, pd.DataFrame(columns=["timestamp", "mean_tmp", "mean_rh"]))

    bad_tz_raw = _make_raw_rows(
        72,
        [
            ("20230502T000000+0200", "TmpAir", "10.0"),
            ("20230502T000000+0200", "RhAir", "80.0"),
        ],
    )
    with pytest.raises(ValueError, match="UTC"):
        reconcile_dataframes(bad_tz_raw, pd.DataFrame({"timestamp": ["2023-05-02"], "mean_tmp": [10.0], "mean_rh": [80.0]}))

    leading_na_raw = _make_raw_rows(
        72,
        [
            ("20230502T000000+0000", "TmpAir", "NA"),
            ("20230502T000000+0000", "RhAir", "80.0"),
        ],
    )
    na_report = reconcile_dataframes(
        leading_na_raw,
        pd.DataFrame({"timestamp": ["2023-05-02"], "mean_tmp": [10.0], "mean_rh": [80.0]}),
    )
    assert na_report["passed"] is False
    assert na_report["raw_unfilled_na_hours"] == 1


def test_measure_local_input_packages_and_validation(tmp_path: Path) -> None:
    """Verify separate byte totals for Nov vs Oct 18, CLI flag command, and empty/unpaired rejections."""
    leaf_root = tmp_path / "processed" / "reg" / "ESWW0070020_1"
    (leaf_root / "result" / "piecewise").mkdir(parents=True)
    (leaf_root / "crop").mkdir(parents=True)
    (leaf_root / "mask_aligned" / "piecewise").mkdir(parents=True)
    (tmp_path / "meta").mkdir(parents=True)
    (tmp_path / "processed" / "res" / "dataset_2023").mkdir(parents=True)

    (tmp_path / "meta" / "experimental_design.csv").write_bytes(b"1" * 10)
    (tmp_path / "meta" / "heading_date.csv").write_bytes(b"2" * 20)
    (tmp_path / "meta" / "weather_covariates.csv").write_bytes(b"3" * 30)
    (tmp_path / "processed" / "res" / "dataset_2023" / "data_leaf.rds").write_bytes(b"r" * 400)

    # Empty image set must raise ValueError.
    with pytest.raises(ValueError, match="No .jpg files"):
        measure_local_input_packages(tmp_path)

    # Populate 2 matched pairs.
    (leaf_root / "result" / "piecewise" / "a.JPG").write_bytes(b"x" * 100)
    (leaf_root / "result" / "piecewise" / "b.JPG").write_bytes(b"x" * 200)
    (leaf_root / "crop" / "a.JPG").write_bytes(b"y" * 500)
    (leaf_root / "crop" / "b.JPG").write_bytes(b"y" * 700)
    (leaf_root / "mask_aligned" / "piecewise" / "a.png").write_bytes(b"m" * 30)
    (leaf_root / "mask_aligned" / "piecewise" / "b.png").write_bytes(b"m" * 40)

    sizes = measure_local_input_packages(tmp_path)
    assert sizes["nov_aligned_package"]["total_bytes"] == 830
    assert sizes["oct18_smoke_run"]["total_bytes"] == 1270

    dummy_raw = _make_raw_rows(
        72,
        [("20230502T000000+0000", "TmpAir", "10.0"), ("20230502T000000+0000", "RhAir", "80.0")],
    )
    rep = reconcile_dataframes(
        dummy_raw,
        pd.DataFrame({"timestamp": ["2023-05-02"], "mean_tmp": [10.0], "mean_rh": [80.0]}),
    )
    rendered = format_markdown_report(rep, local_sizes=sizes)
    assert "## 3. Reproduce the check" in rendered
    assert "--include-local-sizes" in rendered
    assert "830" in rendered
    assert "1,270" in rendered

    # Unpaired stem in result/piecewise vs mask_aligned/piecewise must raise ValueError.
    (leaf_root / "result" / "piecewise" / "unpaired.JPG").write_bytes(b"z" * 10)
    with pytest.raises(ValueError, match="Unpaired stems"):
        measure_local_input_packages(tmp_path)
