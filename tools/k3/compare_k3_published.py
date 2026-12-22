"""Compare K3 Colab leaf_data outputs against published data_leaf.rds.

Reads the Colab retry06_distance result ZIP in memory and the published
dataset_2023 data_leaf.rds file without copying or extracting either input
into the repository. Performs a strict 1-to-1 join by ``file_id`` for the
target leaf (default: ``ESWW0070020_1``) and fails on missing, duplicate,
or unexpected frame counts without dropping rows.

All differences, absolute differences, and percentage differences vs. RDS
are computed on raw unrounded values. When the RDS denominator is zero, the
percentage column is written as literal ``NA``.
"""

from __future__ import annotations

import argparse
import csv
import io
import math
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any

import pandas as pd

DEFAULT_LEAF_UID = "ESWW0070020_1"
DEFAULT_EXPECTED_FRAMES = 14
DEFAULT_OUTPUT_CSV = Path("docs/k3_esww0070020_1_published_comparison.csv")

CSV_COLUMNS: tuple[str, ...] = (
    "frame",
    "leaf_uid",
    "file_id",
    "placl_colab",
    "placl_rds",
    "placl_diff",
    "placl_abs_diff",
    "placl_pct_diff_vs_rds",
    "la_tot_colab",
    "la_tot_rds",
    "la_tot_diff",
    "la_tot_abs_diff",
    "la_tot_pct_diff_vs_rds",
)


def _parse_finite_float(value: Any, field_name: str, source_label: str) -> float:
    """Parse a value as a finite float; reject null, NaN, Inf, or non-numeric."""
    if pd.isna(value):
        raise ValueError(f"Missing {field_name} value in {source_label}")
    if isinstance(value, bool):
        raise ValueError(f"Boolean is not valid for {field_name} in {source_label}")
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Non-numeric {field_name} value {value!r} in {source_label}"
        ) from exc
    if not math.isfinite(parsed):
        raise ValueError(
            f"Non-finite {field_name} value {value!r} in {source_label}"
        )
    return parsed


def _parse_exact_number(value: Any, field_name: str, source_label: str) -> int | float:
    """Parse a finite numeric value, preserving exact integers as ``int``."""
    parsed = _parse_finite_float(value, field_name, source_label)
    if parsed.is_integer():
        return int(parsed)
    return parsed


def load_colab_leaf_data(
    zip_path: Path,
    leaf_uid: str = DEFAULT_LEAF_UID,
    expected_frames: int = DEFAULT_EXPECTED_FRAMES,
) -> dict[str, dict[str, int | float]]:
    """Read per-frame leaf_data tables from the Colab result ZIP in memory."""
    archive_path = Path(zip_path)
    if not archive_path.is_file():
        raise FileNotFoundError(f"Colab result ZIP not found: {archive_path}")

    expected_parent_suffix = f"ts/{leaf_uid}/leaf_data"
    expected_file_suffix = f"_{leaf_uid}.txt"
    records: dict[str, dict[str, int | float]] = {}

    with zipfile.ZipFile(archive_path, "r") as zf:
        members = [
            name
            for name in sorted(zf.namelist())
            if not name.endswith("/")
            and not name.startswith("__MACOSX/")
            and PurePosixPath(name).parent.as_posix().endswith(expected_parent_suffix)
            and name.endswith(".txt")
        ]

        for member in members:
            file_id = PurePosixPath(member).name
            if not file_id.endswith(expected_file_suffix):
                raise ValueError(
                    f"Unexpected leaf_data filename {file_id!r} for leaf_uid {leaf_uid!r} "
                    f"in ZIP member {member!r}"
                )
            if file_id in records:
                raise ValueError(
                    f"Duplicate file_id {file_id!r} in Colab ZIP for leaf_uid {leaf_uid!r}"
                )

            df = pd.read_csv(io.BytesIO(zf.read(member)))
            required_cols = {"placl", "la_tot"}
            missing_cols = required_cols - set(df.columns)
            if missing_cols:
                raise ValueError(
                    f"Colab leaf_data member {member!r} is missing required columns: "
                    f"{sorted(missing_cols)}"
                )
            if len(df) != 1:
                raise ValueError(
                    f"Expected exactly 1 row in Colab leaf_data member {member!r}, "
                    f"found {len(df)}"
                )

            row = df.iloc[0]
            records[file_id] = {
                "placl": _parse_finite_float(row["placl"], "placl", member),
                "la_tot": _parse_exact_number(row["la_tot"], "la_tot", member),
            }

    if len(records) != expected_frames:
        raise ValueError(
            f"Expected {expected_frames} Colab leaf_data frames for {leaf_uid!r}, "
            f"found {len(records)}"
        )
    return records


def load_published_leaf_rds(
    rds_path: Path,
    leaf_uid: str = DEFAULT_LEAF_UID,
    expected_frames: int = DEFAULT_EXPECTED_FRAMES,
) -> dict[str, dict[str, int | float]]:
    """Read target leaf rows from the published data_leaf.rds file."""
    path = Path(rds_path)
    if not path.is_file():
        raise FileNotFoundError(f"Published RDS file not found: {path}")

    import pyreadr

    result = pyreadr.read_r(str(path))
    if not result:
        raise ValueError(f"No object found in RDS file: {path}")
    table = next(iter(result.values()))
    if not isinstance(table, pd.DataFrame):
        raise TypeError(f"Expected a DataFrame in RDS file: {path}")

    required_cols = {"leaf_UID", "file_id", "placl", "la_tot"}
    missing_cols = required_cols - set(table.columns)
    if missing_cols:
        raise ValueError(
            f"Published RDS is missing required columns: {sorted(missing_cols)}"
        )

    subset = table.loc[table["leaf_UID"].astype("string").str.strip() == leaf_uid]
    if len(subset) != expected_frames:
        raise ValueError(
            f"Expected {expected_frames} published RDS rows for {leaf_uid!r}, "
            f"found {len(subset)}"
        )

    records: dict[str, dict[str, int | float]] = {}
    for idx, row in subset.iterrows():
        raw_file_id = row["file_id"]
        if pd.isna(raw_file_id):
            raise ValueError(
                f"Missing file_id in published RDS row {idx} for {leaf_uid!r}"
            )
        file_id = str(raw_file_id).strip()
        if not file_id:
            raise ValueError(
                f"Empty file_id in published RDS row {idx} for {leaf_uid!r}"
            )
        if file_id in records:
            raise ValueError(
                f"Duplicate file_id {file_id!r} in published RDS for {leaf_uid!r}"
            )

        source_label = f"{path.name}:{file_id}"
        records[file_id] = {
            "placl": _parse_finite_float(row["placl"], "placl", source_label),
            "la_tot": _parse_exact_number(row["la_tot"], "la_tot", source_label),
        }

    return records


def _pct_diff_vs_rds(diff: int | float, rds_value: int | float) -> float | str:
    """Return percentage difference vs. RDS, or 'NA' if RDS is zero."""
    if rds_value == 0:
        return "NA"
    return (float(diff) / float(rds_value)) * 100.0


def _format_csv_value(value: int | float | str) -> str:
    """Format numeric values without rounding; keep strings such as 'NA' intact."""
    if isinstance(value, str):
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    return repr(float(value))


def build_comparison_rows(
    colab_records: dict[str, dict[str, int | float]],
    rds_records: dict[str, dict[str, int | float]],
    leaf_uid: str = DEFAULT_LEAF_UID,
    expected_frames: int = DEFAULT_EXPECTED_FRAMES,
) -> list[dict[str, Any]]:
    """Perform strict 1-to-1 join by file_id and compute unrounded differences."""
    colab_ids = set(colab_records)
    rds_ids = set(rds_records)
    if colab_ids != rds_ids:
        only_in_colab = sorted(colab_ids - rds_ids)
        only_in_rds = sorted(rds_ids - colab_ids)
        raise ValueError(
            f"1-to-1 file_id mismatch for {leaf_uid!r}: "
            f"only_in_colab={only_in_colab}, only_in_rds={only_in_rds}"
        )
    if len(colab_ids) != expected_frames:
        raise ValueError(
            f"Expected {expected_frames} matched frames for {leaf_uid!r}, "
            f"found {len(colab_ids)}"
        )

    rows: list[dict[str, Any]] = []
    for idx, file_id in enumerate(sorted(colab_ids), start=1):
        colab = colab_records[file_id]
        rds = rds_records[file_id]

        placl_colab = float(colab["placl"])
        placl_rds = float(rds["placl"])
        placl_diff = placl_colab - placl_rds
        placl_abs_diff = abs(placl_diff)
        placl_pct_diff = _pct_diff_vs_rds(placl_diff, placl_rds)

        la_tot_colab = colab["la_tot"]
        la_tot_rds = rds["la_tot"]
        la_tot_diff = la_tot_colab - la_tot_rds
        la_tot_abs_diff = abs(la_tot_diff)
        la_tot_pct_diff = _pct_diff_vs_rds(la_tot_diff, la_tot_rds)

        rows.append(
            {
                "frame": f"F{idx:02d}",
                "leaf_uid": leaf_uid,
                "file_id": file_id,
                "placl_colab": placl_colab,
                "placl_rds": placl_rds,
                "placl_diff": placl_diff,
                "placl_abs_diff": placl_abs_diff,
                "placl_pct_diff_vs_rds": placl_pct_diff,
                "la_tot_colab": la_tot_colab,
                "la_tot_rds": la_tot_rds,
                "la_tot_diff": la_tot_diff,
                "la_tot_abs_diff": la_tot_abs_diff,
                "la_tot_pct_diff_vs_rds": la_tot_pct_diff,
            }
        )
    return rows


def write_comparison_csv(rows: list[dict[str, Any]], output_path: Path) -> None:
    """Write comparison rows to UTF-8 CSV with full unrounded precision."""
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


def compare_k3_to_published(
    zip_path: Path,
    rds_path: Path,
    output_path: Path,
    leaf_uid: str = DEFAULT_LEAF_UID,
    expected_frames: int = DEFAULT_EXPECTED_FRAMES,
) -> list[dict[str, Any]]:
    """Load both read-only inputs, verify strict 1-to-1 join, and write CSV."""
    colab_records = load_colab_leaf_data(
        zip_path=zip_path,
        leaf_uid=leaf_uid,
        expected_frames=expected_frames,
    )
    rds_records = load_published_leaf_rds(
        rds_path=rds_path,
        leaf_uid=leaf_uid,
        expected_frames=expected_frames,
    )
    rows = build_comparison_rows(
        colab_records=colab_records,
        rds_records=rds_records,
        leaf_uid=leaf_uid,
        expected_frames=expected_frames,
    )
    write_comparison_csv(rows=rows, output_path=output_path)
    return rows


def _format_summary_pct(value: float | str) -> str:
    if isinstance(value, str):
        return value
    return f"{value:+.2f}%"


def _print_summary(rows: list[dict[str, Any]], leaf_uid: str, output_path: Path) -> None:
    print(f"Compared {len(rows)} frames for {leaf_uid} -> {output_path}")

    max_placl_abs = max(rows, key=lambda r: float(r["placl_abs_diff"]))
    print(
        f"Max abs placl diff: {max_placl_abs['frame']} ({max_placl_abs['file_id']}) "
        f"diff={float(max_placl_abs['placl_diff']):+.6f} "
        f"({_format_summary_pct(max_placl_abs['placl_pct_diff_vs_rds'])})"
    )

    placl_pct_rows = [r for r in rows if not isinstance(r["placl_pct_diff_vs_rds"], str)]
    if placl_pct_rows:
        max_placl_pct = max(
            placl_pct_rows, key=lambda r: abs(float(r["placl_pct_diff_vs_rds"]))
        )
        print(
            f"Max abs % placl diff: {max_placl_pct['frame']} ({max_placl_pct['file_id']}) "
            f"diff={float(max_placl_pct['placl_diff']):+.6f} "
            f"({_format_summary_pct(max_placl_pct['placl_pct_diff_vs_rds'])})"
        )

    max_latot_abs = max(rows, key=lambda r: float(r["la_tot_abs_diff"]))
    print(
        f"Max abs la_tot diff: {max_latot_abs['frame']} ({max_latot_abs['file_id']}) "
        f"diff={max_latot_abs['la_tot_diff']:+,} "
        f"({_format_summary_pct(max_latot_abs['la_tot_pct_diff_vs_rds'])})"
    )

    latot_pct_rows = [r for r in rows if not isinstance(r["la_tot_pct_diff_vs_rds"], str)]
    if latot_pct_rows:
        max_latot_pct = max(
            latot_pct_rows, key=lambda r: abs(float(r["la_tot_pct_diff_vs_rds"]))
        )
        print(
            f"Max abs % la_tot diff: {max_latot_pct['frame']} ({max_latot_pct['file_id']}) "
            f"diff={max_latot_pct['la_tot_diff']:+,} "
            f"({_format_summary_pct(max_latot_pct['la_tot_pct_diff_vs_rds'])})"
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare K3 Colab retry06_distance leaf_data outputs against "
            "published data_leaf.rds using a strict 1-to-1 file_id join."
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
        "--rds",
        type=Path,
        required=True,
        dest="rds_path",
        help="Path to the published dataset_2023 data_leaf.rds file (read-only).",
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
        "--expected-frames",
        type=int,
        default=DEFAULT_EXPECTED_FRAMES,
        help=f"Exact required frame count (default: {DEFAULT_EXPECTED_FRAMES}).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    rows = compare_k3_to_published(
        zip_path=args.zip_path,
        rds_path=args.rds_path,
        output_path=args.output,
        leaf_uid=args.leaf_uid,
        expected_frames=args.expected_frames,
    )
    _print_summary(rows, leaf_uid=args.leaf_uid, output_path=args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
