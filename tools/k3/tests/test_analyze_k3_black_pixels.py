"""Offline unit tests for tools/k3/analyze_k3_black_pixels.py."""

from __future__ import annotations

import csv
import io
import math
import zipfile
from pathlib import Path

import numpy as np
import pytest

from _k3_test_env import import_pil_image
from analyze_k3_black_pixels import (
    CSV_COLUMNS,
    DEFAULT_LEAF_UID,
    analyze_black_pixels,
    count_rgb_black_pixels,
)


def _file_id(index: int, leaf_uid: str = DEFAULT_LEAF_UID) -> str:
    return f"202305{index:02d}_120000_{leaf_uid}.txt"


def _write_comp_csv(
    path: Path,
    rows: list[tuple[str, str, str, int, int, float]],
) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(
            [
                "frame",
                "leaf_uid",
                "file_id",
                "la_tot_colab",
                "la_tot_rds",
                "la_tot_pct_diff_vs_rds",
            ]
        )
        writer.writerows(rows)


def _write_synthetic_zip(
    zip_path: Path,
    img_payloads: list[tuple[str, str, bytes]],
    ref_mask_payloads: list[tuple[str, str, bytes]],
    leaf_uid: str = DEFAULT_LEAF_UID,
) -> None:
    with zipfile.ZipFile(zip_path, "w") as zf:
        for prefix, stem, data in img_payloads:
            zf.writestr(f"{prefix}Output/{leaf_uid}/result/piecewise/{stem}.JPG", data)
        for prefix, stem, data in ref_mask_payloads:
            zf.writestr(
                f"{prefix}Output/{leaf_uid}/mask_aligned/piecewise/{stem}.png", data
            )


def _encode_npy(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    np.save(buf, arr, allow_pickle=False)
    return buf.getvalue()


def _decode_npy(raw: bytes) -> np.ndarray:
    return np.load(io.BytesIO(raw), allow_pickle=False)


def test_count_rgb_black_pixels_thresholds_and_mask() -> None:
    # 2 x 4 image: top row inside mask, bottom row outside mask.
    rgb = np.array(
        [
            [[0, 0, 0], [5, 5, 5], [5, 5, 6], [10, 10, 10]],
            [[0, 0, 0], [1, 2, 3], [0, 0, 10], [11, 0, 0]],
        ],
        dtype=np.uint8,
    )
    ref_mask = np.array(
        [
            [True, True, True, True],
            [False, False, False, False],
        ],
        dtype=bool,
    )

    counts = count_rgb_black_pixels(rgb, ref_mask)
    assert counts == {
        "image_pixels": 8,
        "ref_mask_pixels": 4,
        "full_rgb_eq0": 2,
        "full_rgb_le5": 4,
        "full_rgb_le10": 7,
        "ref_rgb_eq0": 1,
        "ref_rgb_le5": 2,
        "ref_rgb_le10": 4,
    }


def test_happy_path_14_frames_decomposition_and_csv(tmp_path: Path) -> None:
    comp_csv = tmp_path / "comp.csv"
    zip_path = tmp_path / "results.zip"
    out_csv = tmp_path / "analysis.csv"

    # Reference mask: 2 x 4 with 6 pixels active.
    mask_arr = np.array([[42, 42, 42, 42], [42, 42, 0, 0]], dtype=np.uint8)
    comp_rows = []
    img_payloads = []
    for i in range(1, 15):
        fid = _file_id(i)
        stem = fid[:-4]
        la_rds = 1000
        if i == 2:
            # Baseline deficit = 100, 0 dark pixels inside ref mask.
            la_colab = 900
            rgb = np.full((2, 4, 3), 80, dtype=np.uint8)
            rgb[1, 2:] = 0  # outside ref mask only
        elif i == 6:
            # Deficit = 104, excess = 4, ref<=5 = 3 (75% of excess), residual = 101.
            la_colab = 896
            rgb = np.full((2, 4, 3), 80, dtype=np.uint8)
            rgb[0, 0] = (0, 0, 0)
            rgb[0, 1] = (4, 5, 3)
            rgb[0, 2] = (5, 0, 0)
            rgb[0, 3] = (8, 8, 8)
        else:
            la_colab = 900
            rgb = np.full((2, 4, 3), 80, dtype=np.uint8)
        pct = ((la_colab - la_rds) / la_rds) * 100.0
        comp_rows.append((f"F{i:02d}", DEFAULT_LEAF_UID, fid, la_colab, la_rds, pct))
        img_payloads.append(("", stem, _encode_npy(rgb)))

    _write_comp_csv(comp_csv, comp_rows)
    _write_synthetic_zip(zip_path, img_payloads, [("", _file_id(2)[:-4], _encode_npy(mask_arr))])

    rows = analyze_black_pixels(
        zip_path=zip_path,
        comparison_csv_path=comp_csv,
        output_path=out_csv,
        decode_rgb=_decode_npy,
        decode_mask=_decode_npy,
    )
    assert len(rows) == 14

    with out_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        assert tuple(reader.fieldnames or ()) == CSV_COLUMNS
        csv_rows = list(reader)
    assert len(csv_rows) == 14

    f02 = csv_rows[1]
    assert f02["baseline_deficit_ref_frame"] == "100"
    assert f02["excess_deficit_vs_ref_frame"] == "0"
    assert f02["ref_rgb_le5"] == "0"
    assert f02["ref_le5_pct_of_excess"] == "NA"
    assert f02["full_rgb_eq0"] == "2"

    f06 = csv_rows[5]
    assert f06["la_tot_deficit"] == "104"
    assert f06["excess_deficit_vs_ref_frame"] == "4"
    assert f06["ref_rgb_eq0"] == "1"
    assert f06["ref_rgb_le5"] == "3"
    assert f06["ref_rgb_le10"] == "4"
    assert f06["residual_after_ref_le5"] == "101"
    assert math.isclose(float(f06["ref_le5_pct_of_excess"]), 75.0, abs_tol=1e-12)
    assert math.isclose(
        float(f06["ref_le5_pct_of_deficit"]), (3 / 104) * 100.0, abs_tol=1e-12
    )


def test_rejects_missing_duplicate_non14_and_shape_mismatch(tmp_path: Path) -> None:
    comp_csv = tmp_path / "comp.csv"
    out_csv = tmp_path / "out.csv"
    mask_bytes = _encode_npy(np.ones((2, 2), dtype=np.uint8) * 42)
    img_bytes = _encode_npy(np.full((2, 2, 3), 50, dtype=np.uint8))

    ok_comp = [
        (f"F{i:02d}", DEFAULT_LEAF_UID, _file_id(i), 900, 1000, -10.0)
        for i in range(1, 15)
    ]
    _write_comp_csv(comp_csv, ok_comp)

    # 1. Mismatched image stem
    zip_mismatch = tmp_path / "mismatch.zip"
    _write_synthetic_zip(
        zip_mismatch,
        [("", _file_id(i if i < 14 else 99)[:-4], img_bytes) for i in range(1, 15)],
        [("", _file_id(2)[:-4], mask_bytes)],
    )
    with pytest.raises(ValueError, match="mismatch"):
        analyze_black_pixels(
            zip_mismatch, comp_csv, out_csv, decode_rgb=_decode_npy, decode_mask=_decode_npy
        )

    # 2. Duplicate image stem under two prefixes
    zip_dup = tmp_path / "dup.zip"
    dup_imgs = [("", _file_id(i)[:-4], img_bytes) for i in range(1, 14)]
    dup_imgs.append(("alt/", _file_id(1)[:-4], img_bytes))
    _write_synthetic_zip(zip_dup, dup_imgs, [("", _file_id(2)[:-4], mask_bytes)])
    with pytest.raises(ValueError, match="Duplicate"):
        analyze_black_pixels(
            zip_dup, comp_csv, out_csv, decode_rgb=_decode_npy, decode_mask=_decode_npy
        )

    # 3. Missing reference mask F02
    zip_no_mask = tmp_path / "no_mask.zip"
    _write_synthetic_zip(
        zip_no_mask,
        [("", _file_id(i)[:-4], img_bytes) for i in range(1, 15)],
        [],
    )
    with pytest.raises(ValueError, match="Expected exactly 1 reference mask"):
        analyze_black_pixels(
            zip_no_mask, comp_csv, out_csv, decode_rgb=_decode_npy, decode_mask=_decode_npy
        )

    # 4. Shape mismatch between RGB image and reference mask
    zip_shape = tmp_path / "shape.zip"
    bad_img = _encode_npy(np.full((3, 2, 3), 50, dtype=np.uint8))
    _write_synthetic_zip(
        zip_shape,
        [("", _file_id(i)[:-4], bad_img if i == 6 else img_bytes) for i in range(1, 15)],
        [("", _file_id(2)[:-4], mask_bytes)],
    )
    with pytest.raises(ValueError, match="does not match image shape"):
        analyze_black_pixels(
            zip_shape, comp_csv, out_csv, decode_rgb=_decode_npy, decode_mask=_decode_npy
        )

    # 5. Non-14 frame count in comparison CSV (13 rows)
    csv_13 = tmp_path / "comp13.csv"
    _write_comp_csv(csv_13, ok_comp[:13])
    zip_ok = tmp_path / "ok.zip"
    _write_synthetic_zip(
        zip_ok,
        [("", _file_id(i)[:-4], img_bytes) for i in range(1, 15)],
        [("", _file_id(2)[:-4], mask_bytes)],
    )
    with pytest.raises(ValueError, match="Expected 14 rows"):
        analyze_black_pixels(
            zip_ok, csv_13, out_csv, decode_rgb=_decode_npy, decode_mask=_decode_npy
        )

    # 6. Duplicate file_id in comparison CSV
    csv_dup = tmp_path / "comp_dup.csv"
    dup_comp = ok_comp[:13] + [
        ("F14", DEFAULT_LEAF_UID, _file_id(1), 900, 1000, -10.0)
    ]
    _write_comp_csv(csv_dup, dup_comp)
    with pytest.raises(ValueError, match="Duplicate file_id"):
        analyze_black_pixels(
            zip_ok, csv_dup, out_csv, decode_rgb=_decode_npy, decode_mask=_decode_npy
        )


def test_default_decoder_with_real_png_and_jpeg_zip(tmp_path: Path) -> None:
    Image = import_pil_image()

    comp_csv = tmp_path / "comp.csv"
    zip_path = tmp_path / "real_media.zip"
    out_csv = tmp_path / "out.csv"

    # High-contrast JPEG blocks avoid subsampling bleed across boundary.
    mask_arr = np.zeros((16, 32), dtype=np.uint8)
    mask_arr[:, :16] = 42
    mask_buf = io.BytesIO()
    Image.fromarray(mask_arr).save(mask_buf, format="PNG")
    mask_bytes = mask_buf.getvalue()

    green_arr = np.full((16, 32, 3), (40, 160, 40), dtype=np.uint8)
    green_buf = io.BytesIO()
    Image.fromarray(green_arr).save(green_buf, format="JPEG", quality=100, subsampling=0)
    green_bytes = green_buf.getvalue()

    split_arr = green_arr.copy()
    split_arr[:, :16] = (0, 0, 0)
    split_buf = io.BytesIO()
    Image.fromarray(split_arr).save(split_buf, format="JPEG", quality=100, subsampling=0)
    split_bytes = split_buf.getvalue()

    comp_rows = [
        (f"F{i:02d}", DEFAULT_LEAF_UID, _file_id(i), 1000, 1100, -9.090909090909092)
        for i in range(1, 15)
    ]
    _write_comp_csv(comp_csv, comp_rows)
    _write_synthetic_zip(
        zip_path,
        [("", _file_id(i)[:-4], split_bytes if i == 6 else green_bytes) for i in range(1, 15)],
        [("", _file_id(2)[:-4], mask_bytes)],
    )

    rows = analyze_black_pixels(zip_path, comp_csv, out_csv)
    assert len(rows) == 14
    assert rows[1]["ref_rgb_le5"] == 0
    assert rows[5]["ref_rgb_eq0"] == 256
    assert rows[5]["ref_rgb_le5"] == 256
