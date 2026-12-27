"""Count exact-black and near-black RGB pixels in aligned K3 Colab images.

Reads the 14 ``result/piecewise`` JPG images and the fixed reference mask
(default: F02 ``mask_aligned/piecewise`` PNG) directly in memory from the
Colab ``retry06_distance`` ZIP without copying or extracting the archive into
the repository. Joins strictly 1-to-1 by ``file_id`` stem against
``docs/k3_esww0070020_1_published_comparison.csv`` and compares dark-pixel
counts against ``RDS la_tot - Colab la_tot``.

JPEG/PNG decoding uses Pillow when installed, falling back to OpenCV.
"""

from __future__ import annotations

import argparse
import csv
import io
import math
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any, Callable

import numpy as np

DEFAULT_LEAF_UID = "ESWW0070020_1"
DEFAULT_REF_FRAME = "F02"
DEFAULT_EXPECTED_FRAMES = 14
DEFAULT_COMPARISON_CSV = Path("docs/k3_esww0070020_1_published_comparison.csv")
DEFAULT_OUTPUT_CSV = Path("docs/k3_esww0070020_1_black_pixel_analysis.csv")

CSV_COLUMNS: tuple[str, ...] = (
    "frame",
    "leaf_uid",
    "file_id",
    "la_tot_colab",
    "la_tot_rds",
    "la_tot_deficit",
    "la_tot_pct_diff_vs_rds",
    "baseline_deficit_ref_frame",
    "excess_deficit_vs_ref_frame",
    "image_pixels",
    "ref_mask_pixels",
    "full_rgb_eq0",
    "full_rgb_le5",
    "full_rgb_le10",
    "ref_rgb_eq0",
    "ref_rgb_le5",
    "ref_rgb_le10",
    "residual_after_ref_le5",
    "ref_le5_pct_of_deficit",
    "ref_le5_pct_of_excess",
)


def decode_rgb_bytes(raw_bytes: bytes) -> np.ndarray:
    """Decode encoded image bytes into an ``(H, W, 3)`` RGB ``uint8`` array."""
    try:
        from PIL import Image
    except ImportError:
        Image = None

    if Image is not None:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            return np.asarray(img.convert("RGB"), dtype=np.uint8)

    try:
        import cv2
    except ImportError as exc:
        raise ImportError(
            "Decoding JPEG/PNG images requires Pillow or opencv-python."
        ) from exc

    bgr = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("OpenCV failed to decode RGB image bytes.")
    return np.ascontiguousarray(bgr[:, :, ::-1])


def decode_mask_bytes(raw_bytes: bytes) -> np.ndarray:
    """Decode encoded grayscale mask bytes into a 2-D array."""
    try:
        from PIL import Image
    except ImportError:
        Image = None

    if Image is not None:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            arr = np.asarray(img)
    else:
        try:
            import cv2
        except ImportError as exc:
            raise ImportError(
                "Decoding JPEG/PNG images requires Pillow or opencv-python."
            ) from exc

        arr = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if arr is None:
            raise ValueError("OpenCV failed to decode mask image bytes.")

    if arr.ndim != 2:
        raise ValueError(f"Expected a 2-D mask array, got shape {arr.shape}.")
    return arr


def count_rgb_black_pixels(rgb: np.ndarray, ref_mask: np.ndarray) -> dict[str, int]:
    """Count pixels with all RGB channels == 0, <= 5, and <= 10 (full and in mask)."""
    rgb_arr = np.asarray(rgb)
    mask_arr = np.asarray(ref_mask, dtype=bool)
    if rgb_arr.ndim != 3 or rgb_arr.shape[2] != 3:
        raise ValueError(f"Expected RGB image shape (H, W, 3), got {rgb_arr.shape}.")
    if mask_arr.ndim != 2 or mask_arr.shape != rgb_arr.shape[:2]:
        raise ValueError(
            f"Reference mask shape {mask_arr.shape} does not match image shape "
            f"{rgb_arr.shape[:2]}."
        )

    max_channel = rgb_arr.max(axis=2)
    eq0 = max_channel == 0
    le5 = max_channel <= 5
    le10 = max_channel <= 10

    return {
        "image_pixels": int(max_channel.size),
        "ref_mask_pixels": int(mask_arr.sum()),
        "full_rgb_eq0": int(eq0.sum()),
        "full_rgb_le5": int(le5.sum()),
        "full_rgb_le10": int(le10.sum()),
        "ref_rgb_eq0": int((eq0 & mask_arr).sum()),
        "ref_rgb_le5": int((le5 & mask_arr).sum()),
        "ref_rgb_le10": int((le10 & mask_arr).sum()),
    }


def _parse_int(value: str, field_name: str, source_label: str) -> int:
    text = value.strip()
    if not text:
        raise ValueError(f"Missing {field_name} in {source_label}")
    try:
        return int(text)
    except ValueError as exc:
        raise ValueError(
            f"Expected integer for {field_name} in {source_label}, got {value!r}"
        ) from exc


def _parse_finite_float(value: str, field_name: str, source_label: str) -> float:
    text = value.strip()
    if not text:
        raise ValueError(f"Missing {field_name} in {source_label}")
    try:
        parsed = float(text)
    except ValueError as exc:
        raise ValueError(
            f"Expected float for {field_name} in {source_label}, got {value!r}"
        ) from exc
    if not math.isfinite(parsed):
        raise ValueError(
            f"Expected finite float for {field_name} in {source_label}, got {value!r}"
        )
    return parsed


def load_comparison_csv(
    csv_path: Path,
    leaf_uid: str = DEFAULT_LEAF_UID,
    expected_frames: int = DEFAULT_EXPECTED_FRAMES,
) -> list[dict[str, Any]]:
    """Load and strictly validate rows from the published comparison CSV."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Comparison CSV not found: {path}")

    required_cols = {
        "frame",
        "leaf_uid",
        "file_id",
        "la_tot_colab",
        "la_tot_rds",
        "la_tot_pct_diff_vs_rds",
    }
    rows: list[dict[str, Any]] = []
    seen_file_ids: set[str] = set()
    seen_frames: set[str] = set()

    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        missing_cols = required_cols - set(reader.fieldnames or ())
        if missing_cols:
            raise ValueError(
                f"Comparison CSV {path} is missing required columns: "
                f"{sorted(missing_cols)}"
            )

        for idx, raw in enumerate(reader, start=2):
            row_leaf = (raw["leaf_uid"] or "").strip()
            if row_leaf != leaf_uid:
                raise ValueError(
                    f"Unexpected leaf_uid {row_leaf!r} in {path}:{idx} "
                    f"(expected {leaf_uid!r})"
                )

            frame = (raw["frame"] or "").strip()
            if not frame:
                raise ValueError(f"Missing frame in {path}:{idx}")
            if frame in seen_frames:
                raise ValueError(f"Duplicate frame {frame!r} in {path}")
            seen_frames.add(frame)

            file_id = (raw["file_id"] or "").strip()
            if not file_id:
                raise ValueError(f"Missing file_id in {path}:{idx}")
            if file_id in seen_file_ids:
                raise ValueError(f"Duplicate file_id {file_id!r} in {path}")
            seen_file_ids.add(file_id)

            source_label = f"{path.name}:{frame}"
            rows.append(
                {
                    "frame": frame,
                    "leaf_uid": row_leaf,
                    "file_id": file_id,
                    "stem": Path(file_id).stem,
                    "la_tot_colab": _parse_int(raw["la_tot_colab"], "la_tot_colab", source_label),
                    "la_tot_rds": _parse_int(raw["la_tot_rds"], "la_tot_rds", source_label),
                    "la_tot_pct_diff_vs_rds": _parse_finite_float(
                        raw["la_tot_pct_diff_vs_rds"],
                        "la_tot_pct_diff_vs_rds",
                        source_label,
                    ),
                }
            )

    if len(rows) != expected_frames:
        raise ValueError(
            f"Expected {expected_frames} rows in comparison CSV {path} for "
            f"{leaf_uid!r}, found {len(rows)}"
        )
    return rows


def _pct_or_na(numerator: int, denominator: int, *, require_positive: bool) -> float | str:
    if require_positive and denominator <= 0:
        return "NA"
    if not require_positive and denominator == 0:
        return "NA"
    return (float(numerator) / float(denominator)) * 100.0


def _format_csv_value(value: int | float | str) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    return repr(float(value))


def write_analysis_csv(rows: list[dict[str, Any]], output_path: Path) -> None:
    """Write black-pixel analysis rows to UTF-8 CSV without rounding."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            formatted = {
                col: (
                    row[col]
                    if col in {"frame", "leaf_uid", "file_id"}
                    else _format_csv_value(row[col])
                )
                for col in CSV_COLUMNS
            }
            writer.writerow(formatted)


def analyze_black_pixels(
    zip_path: Path,
    comparison_csv_path: Path = DEFAULT_COMPARISON_CSV,
    output_path: Path = DEFAULT_OUTPUT_CSV,
    leaf_uid: str = DEFAULT_LEAF_UID,
    ref_frame: str = DEFAULT_REF_FRAME,
    expected_frames: int = DEFAULT_EXPECTED_FRAMES,
    decode_rgb: Callable[[bytes], np.ndarray] = decode_rgb_bytes,
    decode_mask: Callable[[bytes], np.ndarray] = decode_mask_bytes,
) -> list[dict[str, Any]]:
    """Compute black/near-black pixel counts across all frames and write CSV."""
    archive_path = Path(zip_path)
    if not archive_path.is_file():
        raise FileNotFoundError(f"Colab result ZIP not found: {archive_path}")

    comp_rows = load_comparison_csv(
        csv_path=comparison_csv_path,
        leaf_uid=leaf_uid,
        expected_frames=expected_frames,
    )
    ref_matches = [r for r in comp_rows if r["frame"] == ref_frame]
    if len(ref_matches) != 1:
        raise ValueError(
            f"Reference frame {ref_frame!r} not found uniquely in comparison CSV "
            f"(found {len(ref_matches)})."
        )
    ref_row = ref_matches[0]
    ref_stem = ref_row["stem"]
    baseline_deficit = ref_row["la_tot_rds"] - ref_row["la_tot_colab"]

    expected_img_parent_suffix = f"{leaf_uid}/result/piecewise"
    expected_mask_parent_suffix = f"{leaf_uid}/mask_aligned/piecewise"
    img_members_by_stem: dict[str, str] = {}
    ref_mask_members: list[str] = []

    with zipfile.ZipFile(archive_path, "r") as zf:
        for name in sorted(zf.namelist()):
            if name.endswith("/") or name.startswith("__MACOSX/"):
                continue
            p = PurePosixPath(name)
            parent = p.parent.as_posix()
            if parent.endswith(expected_img_parent_suffix) and p.suffix.lower() == ".jpg":
                stem = p.stem
                if stem in img_members_by_stem:
                    raise ValueError(
                        f"Duplicate result/piecewise image stem {stem!r} in ZIP: "
                        f"{img_members_by_stem[stem]!r} and {name!r}"
                    )
                img_members_by_stem[stem] = name
            elif (
                parent.endswith(expected_mask_parent_suffix)
                and p.name == f"{ref_stem}.png"
            ):
                ref_mask_members.append(name)

        csv_stems = {r["stem"] for r in comp_rows}
        img_stems = set(img_members_by_stem)
        if csv_stems != img_stems:
            only_in_csv = sorted(csv_stems - img_stems)
            only_in_zip = sorted(img_stems - csv_stems)
            raise ValueError(
                f"1-to-1 file_id stem mismatch between CSV and result/piecewise JPGs: "
                f"only_in_csv={only_in_csv}, only_in_zip={only_in_zip}"
            )
        if len(img_stems) != expected_frames:
            raise ValueError(
                f"Expected {expected_frames} result/piecewise JPG frames, "
                f"found {len(img_stems)}"
            )

        if len(ref_mask_members) != 1:
            raise ValueError(
                f"Expected exactly 1 reference mask {ref_stem}.png under "
                f"{expected_mask_parent_suffix} for {ref_frame}, "
                f"found {len(ref_mask_members)}: {ref_mask_members}"
            )

        ref_mask_raw = decode_mask(zf.read(ref_mask_members[0]))
        ref_mask = ref_mask_raw > 0
        if int(ref_mask.sum()) == 0:
            raise ValueError(f"Reference mask {ref_mask_members[0]!r} is empty.")

        output_rows: list[dict[str, Any]] = []
        for row in comp_rows:
            rgb = decode_rgb(zf.read(img_members_by_stem[row["stem"]]))
            counts = count_rgb_black_pixels(rgb, ref_mask)

            la_tot_colab = row["la_tot_colab"]
            la_tot_rds = row["la_tot_rds"]
            deficit = la_tot_rds - la_tot_colab
            excess = deficit - baseline_deficit
            residual = deficit - counts["ref_rgb_le5"]

            output_rows.append(
                {
                    "frame": row["frame"],
                    "leaf_uid": row["leaf_uid"],
                    "file_id": row["file_id"],
                    "la_tot_colab": la_tot_colab,
                    "la_tot_rds": la_tot_rds,
                    "la_tot_deficit": deficit,
                    "la_tot_pct_diff_vs_rds": row["la_tot_pct_diff_vs_rds"],
                    "baseline_deficit_ref_frame": baseline_deficit,
                    "excess_deficit_vs_ref_frame": excess,
                    "image_pixels": counts["image_pixels"],
                    "ref_mask_pixels": counts["ref_mask_pixels"],
                    "full_rgb_eq0": counts["full_rgb_eq0"],
                    "full_rgb_le5": counts["full_rgb_le5"],
                    "full_rgb_le10": counts["full_rgb_le10"],
                    "ref_rgb_eq0": counts["ref_rgb_eq0"],
                    "ref_rgb_le5": counts["ref_rgb_le5"],
                    "ref_rgb_le10": counts["ref_rgb_le10"],
                    "residual_after_ref_le5": residual,
                    "ref_le5_pct_of_deficit": _pct_or_na(
                        counts["ref_rgb_le5"], deficit, require_positive=False
                    ),
                    "ref_le5_pct_of_excess": _pct_or_na(
                        counts["ref_rgb_le5"], excess, require_positive=True
                    ),
                }
            )

    write_analysis_csv(output_rows, output_path)
    return output_rows


def _print_summary(
    rows: list[dict[str, Any]], ref_frame: str, output_path: Path
) -> None:
    print(f"Analyzed {len(rows)} frames (ref={ref_frame}) -> {output_path}")
    for frame in ("F02", "F06", "F12"):
        match = next((r for r in rows if r["frame"] == frame), None)
        if match is not None:
            pct_ex = match["ref_le5_pct_of_excess"]
            pct_ex_str = pct_ex if isinstance(pct_ex, str) else f"{pct_ex:.2f}%"
            print(
                f"{frame}: deficit={match['la_tot_deficit']:,} | "
                f"excess={match['excess_deficit_vs_ref_frame']:,} | "
                f"ref<=5={match['ref_rgb_le5']:,} ({pct_ex_str} of excess) | "
                f"residual={match['residual_after_ref_le5']:,}"
            )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Count exact-black and near-black RGB pixels in aligned K3 Colab "
            "result/piecewise JPGs and compare against RDS - Colab la_tot."
        )
    )
    parser.add_argument(
        "--zip",
        type=Path,
        required=True,
        dest="zip_path",
        help="Path to the Colab retry06_distance result ZIP archive (read-only).",
    )
    parser.add_argument(
        "--comparison-csv",
        type=Path,
        default=DEFAULT_COMPARISON_CSV,
        help=(
            "Path to the published comparison CSV "
            f"(default: {DEFAULT_COMPARISON_CSV.as_posix()})."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_CSV,
        help=f"Output CSV path (default: {DEFAULT_OUTPUT_CSV.as_posix()}).",
    )
    parser.add_argument(
        "--leaf-uid",
        default=DEFAULT_LEAF_UID,
        help=f"Target leaf_UID (default: {DEFAULT_LEAF_UID}).",
    )
    parser.add_argument(
        "--ref-frame",
        default=DEFAULT_REF_FRAME,
        help=f"Reference frame for fixed leaf mask and baseline deficit (default: {DEFAULT_REF_FRAME}).",
    )
    parser.add_argument(
        "--expected-frames",
        type=int,
        default=DEFAULT_EXPECTED_FRAMES,
        help=f"Exact required frame count (default: {DEFAULT_EXPECTED_FRAMES}).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    rows = analyze_black_pixels(
        zip_path=args.zip_path,
        comparison_csv_path=args.comparison_csv,
        output_path=args.output,
        leaf_uid=args.leaf_uid,
        ref_frame=args.ref_frame,
        expected_frames=args.expected_frames,
    )
    _print_summary(rows, ref_frame=args.ref_frame, output_path=args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
