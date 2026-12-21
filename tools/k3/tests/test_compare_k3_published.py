"""Offline unit tests for tools/k3/compare_k3_published.py."""

from __future__ import annotations

import csv
import math
import zipfile
from pathlib import Path

import pandas as pd
import pyreadr
import pytest

from compare_k3_published import (
    CSV_COLUMNS,
    DEFAULT_LEAF_UID,
    compare_k3_to_published,
)


def _make_file_id(index: int, leaf_uid: str = DEFAULT_LEAF_UID) -> str:
    return f"202305{index:02d}_120000_{leaf_uid}.txt"


def _write_colab_zip(
    zip_path: Path,
    entries: list[tuple[str, str, float, int]],
    leaf_uid: str = DEFAULT_LEAF_UID,
) -> None:
    """Write synthetic leaf_data txt files to a ZIP archive.

    Each entry is ``(archive_subpath_prefix, file_id, placl, la_tot)``.
    """
    with zipfile.ZipFile(zip_path, "w") as zf:
        for prefix, file_id, placl, la_tot in entries:
            member = f"{prefix}Output/ts/{leaf_uid}/leaf_data/{file_id}"
            payload = f"la_tot,placl\n{la_tot},{repr(placl)}\n"
            zf.writestr(member, payload)


def _make_rds_df(
    rows: list[tuple[str, str, float, int]],
) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"leaf_UID": leaf_uid, "file_id": file_id, "placl": placl, "la_tot": la_tot}
            for leaf_uid, file_id, placl, la_tot in rows
        ]
    )


def test_happy_path_14_frames_exact_unrounded_math(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    zip_path = tmp_path / "colab.zip"
    rds_path = tmp_path / "data_leaf.rds"
    out_csv = tmp_path / "out.csv"
    rds_path.write_bytes(b"placeholder")

    colab_entries: list[tuple[str, str, float, int]] = []
    rds_rows: list[tuple[str, str, float, int]] = []
    for i in range(1, 15):
        fid = _make_file_id(i)
        if i == 1:
            # Mirror F01 rounding sensitivity: unrounded diff is +0.00002028...,
            # whereas rounded(6) diff would be +0.000021.
            p_colab, p_rds = 0.00007054077708048129, 0.00005025726389098878
            l_colab, l_rds = 3658443, 3801413
        elif i == 2:
            # Mirror F02 rounding sensitivity: unrounded diff is -0.00001154...,
            # whereas rounded(6) diff would be -0.000011.
            p_colab, p_rds = 0.000045688047721165846, 0.00005722670744333627
            l_colab, l_rds = 3503032, 3618082
        else:
            p_colab, p_rds = 0.01 * i, 0.009 * i
            l_colab, l_rds = 3_500_000 - i, 3_600_000
        colab_entries.append(("", fid, p_colab, l_colab))
        rds_rows.append((DEFAULT_LEAF_UID, fid, p_rds, l_rds))

    # Add an unrelated leaf row in RDS to verify filtering keeps only target leaf.
    rds_rows.append(("OTHERLEAF_1", _make_file_id(1, "OTHERLEAF_1"), 0.5, 1000))

    _write_colab_zip(zip_path, colab_entries)
    monkeypatch.setattr(pyreadr, "read_r", lambda _: {None: _make_rds_df(rds_rows)})

    rows = compare_k3_to_published(zip_path, rds_path, out_csv)
    assert len(rows) == 14

    with out_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        assert tuple(reader.fieldnames or ()) == CSV_COLUMNS
        csv_rows = list(reader)

    assert len(csv_rows) == 14
    assert [r["frame"] for r in csv_rows] == [f"F{i:02d}" for i in range(1, 15)]

    f01 = csv_rows[0]
    p_diff_f01 = 0.00007054077708048129 - 0.00005025726389098878
    assert math.isclose(float(f01["placl_diff"]), p_diff_f01, rel_tol=0.0, abs_tol=1e-18)
    assert math.isclose(
        float(f01["placl_pct_diff_vs_rds"]),
        (p_diff_f01 / 0.00005025726389098878) * 100.0,
        rel_tol=0.0,
        abs_tol=1e-12,
    )
    assert f01["la_tot_colab"] == "3658443"
    assert f01["la_tot_rds"] == "3801413"
    assert f01["la_tot_diff"] == "-142970"
    assert f01["la_tot_abs_diff"] == "142970"

    f02 = csv_rows[1]
    p_diff_f02 = 0.000045688047721165846 - 0.00005722670744333627
    assert math.isclose(float(f02["placl_diff"]), p_diff_f02, rel_tol=0.0, abs_tol=1e-18)


def test_rds_zero_writes_na_for_percent_columns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    zip_path = tmp_path / "colab.zip"
    rds_path = tmp_path / "data_leaf.rds"
    out_csv = tmp_path / "out.csv"
    rds_path.write_bytes(b"placeholder")

    colab_entries = [("", _make_file_id(i), 0.01 * i, 1000 + i) for i in range(1, 15)]
    rds_rows = [
        (
            DEFAULT_LEAF_UID,
            _make_file_id(i),
            0.0 if i == 3 else 0.005 * i,
            0 if i == 7 else 2000 + i,
        )
        for i in range(1, 15)
    ]

    _write_colab_zip(zip_path, colab_entries)
    monkeypatch.setattr(pyreadr, "read_r", lambda _: {None: _make_rds_df(rds_rows)})

    compare_k3_to_published(zip_path, rds_path, out_csv)

    with out_csv.open("r", encoding="utf-8", newline="") as fh:
        csv_rows = list(csv.DictReader(fh))

    f03 = csv_rows[2]
    assert f03["placl_pct_diff_vs_rds"] == "NA"
    assert math.isclose(float(f03["placl_diff"]), 0.03, rel_tol=0.0, abs_tol=1e-15)
    assert f03["la_tot_pct_diff_vs_rds"] != "NA"

    f07 = csv_rows[6]
    assert f07["la_tot_pct_diff_vs_rds"] == "NA"
    assert f07["la_tot_diff"] == "1007"
    assert f07["placl_pct_diff_vs_rds"] != "NA"


def test_rejects_missing_duplicate_and_wrong_frame_count(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rds_path = tmp_path / "data_leaf.rds"
    out_csv = tmp_path / "out.csv"
    rds_path.write_bytes(b"placeholder")

    # 1. Missing / mismatched file_id (14 vs 14, one differs)
    zip_mismatch = tmp_path / "mismatch.zip"
    _write_colab_zip(
        zip_mismatch,
        [("", _make_file_id(i), 0.01, 1000) for i in range(1, 15)],
    )
    rds_mismatch = [
        (DEFAULT_LEAF_UID, _make_file_id(i if i < 14 else 99), 0.01, 1000)
        for i in range(1, 15)
    ]
    monkeypatch.setattr(pyreadr, "read_r", lambda _: {None: _make_rds_df(rds_mismatch)})
    with pytest.raises(ValueError, match="mismatch"):
        compare_k3_to_published(zip_mismatch, rds_path, out_csv)
    assert not out_csv.exists()

    # 2. Duplicate file_id in RDS (still 14 rows total)
    rds_dup = [
        (DEFAULT_LEAF_UID, _make_file_id(1 if i == 14 else i), 0.01, 1000)
        for i in range(1, 15)
    ]
    monkeypatch.setattr(pyreadr, "read_r", lambda _: {None: _make_rds_df(rds_dup)})
    with pytest.raises(ValueError, match="Duplicate file_id"):
        compare_k3_to_published(zip_mismatch, rds_path, out_csv)

    # 3. Duplicate file_id in ZIP (same filename under two parent prefixes)
    zip_dup = tmp_path / "dup.zip"
    dup_entries = [("", _make_file_id(i), 0.01, 1000) for i in range(1, 14)]
    dup_entries.append(("alt/", _make_file_id(1), 0.02, 1000))
    _write_colab_zip(zip_dup, dup_entries)
    rds_ok = [(DEFAULT_LEAF_UID, _make_file_id(i), 0.01, 1000) for i in range(1, 15)]
    monkeypatch.setattr(pyreadr, "read_r", lambda _: {None: _make_rds_df(rds_ok)})
    with pytest.raises(ValueError, match="Duplicate file_id"):
        compare_k3_to_published(zip_dup, rds_path, out_csv)

    # 4. Wrong frame count: 13 in ZIP
    zip_13 = tmp_path / "zip13.zip"
    _write_colab_zip(zip_13, [("", _make_file_id(i), 0.01, 1000) for i in range(1, 14)])
    with pytest.raises(ValueError, match="Expected 14 Colab leaf_data frames"):
        compare_k3_to_published(zip_13, rds_path, out_csv)

    # 5. Wrong frame count: 15 in ZIP
    zip_15 = tmp_path / "zip15.zip"
    _write_colab_zip(zip_15, [("", _make_file_id(i), 0.01, 1000) for i in range(1, 16)])
    with pytest.raises(ValueError, match="Expected 14 Colab leaf_data frames"):
        compare_k3_to_published(zip_15, rds_path, out_csv)

    # 6. Wrong frame count: 13 in RDS
    rds_13 = [(DEFAULT_LEAF_UID, _make_file_id(i), 0.01, 1000) for i in range(1, 14)]
    monkeypatch.setattr(pyreadr, "read_r", lambda _: {None: _make_rds_df(rds_13)})
    with pytest.raises(ValueError, match="Expected 14 published RDS rows"):
        compare_k3_to_published(zip_mismatch, rds_path, out_csv)

    # 7. Wrong frame count: 15 in RDS
    rds_15 = [(DEFAULT_LEAF_UID, _make_file_id(i), 0.01, 1000) for i in range(1, 16)]
    monkeypatch.setattr(pyreadr, "read_r", lambda _: {None: _make_rds_df(rds_15)})
    with pytest.raises(ValueError, match="Expected 14 published RDS rows"):
        compare_k3_to_published(zip_mismatch, rds_path, out_csv)
