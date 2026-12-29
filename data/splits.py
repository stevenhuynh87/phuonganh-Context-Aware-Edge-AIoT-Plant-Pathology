"""Reproducible cross-season plot-level splits and JSON manifests for PLACL forecasting."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from data.eth_index import DEFAULT_DATA_ROOT, _select_leaf_rds, _sha256
from data.placl_pair_counts import (
    DEFAULT_HORIZONS,
    DEFAULT_TOLERANCE_HOURS,
    load_leaf_rds,
    match_forecast_pairs,
    validate_and_prepare_leaf_table,
)

DEFAULT_SEED = 42
DEFAULT_SPLITS_DIR = Path("splits")
DEFAULT_MODE = "cross_season"
TRAIN_VAL_SEASON = 2023
TEST_SEASON = 2024
REQUIRED_SPLIT_COLUMNS = ("leaf_UID", "plot_UID", "trt", "file_id", "timestamp", "placl")
SPLIT_NAMES = ("train", "val", "test")


def _horizon_key(hours: float) -> str:
    return str(int(hours)) if float(hours).is_integer() else f"{hours:g}"


def plot_sort_key(plot_uid: str, seed: int = DEFAULT_SEED) -> tuple[str, str]:
    """Return deterministic SHA-256 ordering key for a plot within a stratum."""
    digest = hashlib.sha256(f"{seed}:{plot_uid}".encode("utf-8")).hexdigest()
    return (digest, plot_uid)


def _portable_path(path: Path) -> str:
    """Return a POSIX path relative to cwd when possible, otherwise filename only."""
    try:
        return path.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return path.name


def _require_non_blank_strings(series: pd.Series, column_name: str) -> pd.Series:
    text = series.astype("string")
    if text.isna().any() or (text.str.strip() == "").any():
        raise ValueError(f"Missing or blank {column_name} found in records.")
    return text.str.strip()


def load_leaf_and_design(
    data_root: str | Path = DEFAULT_DATA_ROOT,
    rds_path: str | Path | None = None,
    design_path: str | Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load one data_leaf.rds table and join plot-level treatment from experimental_design.csv."""
    root = Path(data_root)
    selected_rds = Path(rds_path) if rds_path is not None else _select_leaf_rds(root)
    leaf = load_leaf_rds(selected_rds)

    if "plot_UID" not in leaf.columns:
        raise ValueError("Leaf table is missing required column: plot_UID")
    leaf = leaf.copy()
    leaf["plot_UID"] = _require_non_blank_strings(leaf["plot_UID"], "plot_UID")

    selected_design = (
        Path(design_path)
        if design_path is not None
        else root / "meta" / "experimental_design.csv"
    )
    if not selected_design.is_file():
        raise FileNotFoundError(f"Metadata file not found: {selected_design}")

    design = pd.read_csv(selected_design)
    required_design = {"plot_UID", "trt"}
    missing_design = required_design - set(design.columns)
    if missing_design:
        raise ValueError(
            f"experimental_design.csv is missing required columns: {sorted(missing_design)}"
        )

    design = design.copy()
    design["plot_UID"] = _require_non_blank_strings(design["plot_UID"], "plot_UID")
    if design["plot_UID"].duplicated().any():
        raise ValueError("Duplicate plot_UID values in experimental_design.csv")

    design_cols = ["plot_UID", "trt"]
    has_harvest_year = "harvest_year" in design.columns
    if has_harvest_year:
        design_cols.append("harvest_year")

    design_subset = design.loc[:, design_cols].copy()
    design_subset["trt"] = design_subset["trt"].astype("string").str.strip()
    if has_harvest_year:
        design_subset = design_subset.rename(columns={"harvest_year": "_design_harvest_year"})

    # Use treatment labels from experimental_design.csv.
    if "trt" in leaf.columns:
        leaf = leaf.drop(columns=["trt"])

    merged = leaf.merge(
        design_subset,
        on="plot_UID",
        how="left",
        validate="many_to_one",
    )

    if merged["trt"].isna().any() or (merged["trt"] == "").any():
        bad_plots = sorted(
            merged.loc[merged["trt"].isna() | (merged["trt"] == ""), "plot_UID"]
            .unique()
            .tolist()
        )
        raise ValueError(
            f"Missing or blank trt after joining experimental_design.csv for plots: {bad_plots[:10]}"
        )

    if has_harvest_year:
        harvest_year = pd.to_numeric(merged["_design_harvest_year"], errors="coerce")
        if harvest_year.isna().any():
            raise ValueError("Missing or non-numeric harvest_year for matched leaf records.")
        ts = pd.to_datetime(merged["timestamp"], errors="coerce")
        if ts.isna().any():
            raise ValueError("Missing or unparseable timestamp found in leaf records.")
        mismatch_mask = harvest_year.astype(int) != ts.dt.year.astype(int)
        if mismatch_mask.any():
            bad_rows = int(mismatch_mask.sum())
            raise ValueError(
                f"harvest_year does not match timestamp year for {bad_rows} leaf record(s)."
            )
        merged = merged.drop(columns=["_design_harvest_year"])

    provenance: dict[str, Any] = {
        "rds_path": _portable_path(selected_rds),
        "rds_sha256": _sha256(selected_rds),
        "experimental_design_path": _portable_path(selected_design),
        "experimental_design_sha256": _sha256(selected_design),
        "single_rds_only": True,
    }
    return merged, provenance


def _check_single_value_per_key(
    df: pd.DataFrame, key_col: str, value_col: str
) -> None:
    counts = df.groupby(key_col, sort=False, observed=True)[value_col].nunique(dropna=False)
    bad = counts[counts > 1]
    if not bad.empty:
        sample = sorted(str(k) for k in bad.index.tolist())[:10]
        raise ValueError(
            f"{key_col} maps to multiple {value_col} values: {sample}"
        )


def make_splits(
    index: pd.DataFrame,
    mode: str = DEFAULT_MODE,
    seed: int = DEFAULT_SEED,
    horizons: Sequence[float] = DEFAULT_HORIZONS,
    tolerance_hours: float = DEFAULT_TOLERANCE_HOURS,
    provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create deterministic cross-season plot_UID splits and forecast pair counts."""
    if mode != DEFAULT_MODE:
        raise ValueError(f"Unsupported split mode: {mode!r}. Expected {DEFAULT_MODE!r}.")

    horizon_list = [float(h) for h in horizons]
    if not horizon_list:
        raise ValueError("horizons must not be empty.")
    horizon_keys = [_horizon_key(h) for h in horizon_list]
    if len(set(horizon_keys)) != len(horizon_keys):
        raise ValueError(f"Duplicate horizons specified: {horizon_list}")

    missing_cols = set(REQUIRED_SPLIT_COLUMNS) - set(index.columns)
    if missing_cols:
        raise ValueError(
            f"Input table is missing required columns: {sorted(missing_cols)}"
        )

    prepared, _ = validate_and_prepare_leaf_table(index)
    work = prepared.copy()
    raw_idx = index.reset_index(drop=True)
    work["plot_UID"] = _require_non_blank_strings(raw_idx["plot_UID"], "plot_UID")
    work["trt"] = _require_non_blank_strings(raw_idx["trt"], "trt")

    if "year" in raw_idx.columns:
        explicit_year = pd.to_numeric(raw_idx["year"], errors="coerce")
        if explicit_year.isna().any():
            raise ValueError("Missing or non-numeric year column in input table.")
        if (explicit_year.astype(int) != work["year"].astype(int)).any():
            raise ValueError("Explicit year column disagrees with timestamp-derived year.")

    if work["file_id"].duplicated().any():
        dups = sorted(work.loc[work["file_id"].duplicated(), "file_id"].unique().tolist())
        raise ValueError(f"Duplicate file_id values found: {dups[:10]}")

    if work.duplicated(subset=["leaf_UID", "timestamp"]).any():
        raise ValueError("Duplicate (leaf_UID, timestamp) observations found.")

    _check_single_value_per_key(work, "leaf_UID", "plot_UID")
    _check_single_value_per_key(work, "leaf_UID", "year")
    _check_single_value_per_key(work, "leaf_UID", "trt")
    _check_single_value_per_key(work, "plot_UID", "year")
    _check_single_value_per_key(work, "plot_UID", "trt")

    seasons_present = sorted(int(y) for y in work["year"].unique())
    expected_seasons = [TRAIN_VAL_SEASON, TEST_SEASON]
    if seasons_present != expected_seasons:
        raise ValueError(
            f"cross_season mode requires exactly seasons {expected_seasons}, "
            f"got {seasons_present}."
        )

    # Leaf metadata table (one row per leaf_UID, preserving leaves with zero pairs).
    leaf_meta = (
        work.groupby(["leaf_UID", "plot_UID", "year", "trt"], sort=True, observed=True)
        .size()
        .rename("frame_count")
        .reset_index()
        .sort_values("leaf_UID", kind="mergesort")
        .reset_index(drop=True)
    )

    # Stratified plot_UID split on 2023 using SHA256("<seed>:<plot_UID>").
    plots_2023 = (
        leaf_meta.loc[leaf_meta["year"] == TRAIN_VAL_SEASON, ["plot_UID", "trt"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )
    plot_to_split: dict[str, str] = {}
    stratification_2023: list[dict[str, Any]] = []

    for trt in sorted(plots_2023["trt"].unique().tolist()):
        trt_plots = plots_2023.loc[plots_2023["trt"] == trt, "plot_UID"].tolist()
        ordered_plots = sorted(trt_plots, key=lambda p: plot_sort_key(p, seed=seed))
        n_val = int(round(len(ordered_plots) / 5))
        val_plots = sorted(ordered_plots[:n_val])
        train_plots = sorted(ordered_plots[n_val:])

        for p in val_plots:
            plot_to_split[str(p)] = "val"
        for p in train_plots:
            plot_to_split[str(p)] = "train"

        trt_leaves = leaf_meta.loc[
            (leaf_meta["year"] == TRAIN_VAL_SEASON) & (leaf_meta["trt"] == trt)
        ]
        val_set = set(val_plots)
        train_set = set(train_plots)
        stratification_2023.append(
            {
                "trt": str(trt),
                "total_plots": len(ordered_plots),
                "train_plots": len(train_plots),
                "val_plots": len(val_plots),
                "train_leaves": int(trt_leaves["plot_UID"].isin(train_set).sum()),
                "val_leaves": int(trt_leaves["plot_UID"].isin(val_set).sum()),
                "val_plot_UIDs": val_plots,
            }
        )

    plots_2024 = sorted(
        leaf_meta.loc[leaf_meta["year"] == TEST_SEASON, "plot_UID"].unique().tolist()
    )
    for p in plots_2024:
        plot_to_split[str(p)] = "test"

    leaf_meta["split"] = leaf_meta["plot_UID"].map(plot_to_split)
    if leaf_meta["split"].isna().any():
        raise ValueError("Some leaves were not assigned to a split.")

    # Post-assignment invariants: no overlap and strict season separation.
    leaf_sets = {
        name: set(leaf_meta.loc[leaf_meta["split"] == name, "leaf_UID"].tolist())
        for name in SPLIT_NAMES
    }
    plot_sets = {
        name: set(leaf_meta.loc[leaf_meta["split"] == name, "plot_UID"].tolist())
        for name in SPLIT_NAMES
    }
    for i, a in enumerate(SPLIT_NAMES):
        for b in SPLIT_NAMES[i + 1 :]:
            if leaf_sets[a] & leaf_sets[b]:
                raise ValueError(f"leaf_UID overlap between {a} and {b}.")
            if plot_sets[a] & plot_sets[b]:
                raise ValueError(f"plot_UID overlap between {a} and {b}.")

    if not set(leaf_meta.loc[leaf_meta["split"] == "train", "year"]).issubset({TRAIN_VAL_SEASON}):
        raise ValueError("train split must contain only 2023 records.")
    if not set(leaf_meta.loc[leaf_meta["split"] == "val", "year"]).issubset({TRAIN_VAL_SEASON}):
        raise ValueError("val split must contain only 2023 records.")
    if set(leaf_meta.loc[leaf_meta["split"] == "test", "year"]) != {TEST_SEASON}:
        raise ValueError("test split must contain only 2024 records.")

    # Count forecast pairs per leaf and horizon.
    leaf_to_year = dict(
        zip(leaf_meta["leaf_UID"].astype(str), leaf_meta["year"].astype(int))
    )
    leaf_to_split = dict(
        zip(leaf_meta["leaf_UID"].astype(str), leaf_meta["split"].astype(str))
    )
    pair_counts_by_leaf: dict[str, dict[str, int]] = {
        str(uid): {k: 0 for k in horizon_keys}
        for uid in leaf_meta["leaf_UID"].tolist()
    }

    for h, h_key in zip(horizon_list, horizon_keys):
        pairs = match_forecast_pairs(
            index,
            horizon_hours=h,
            tolerance_hours=tolerance_hours,
        )
        if pairs.empty:
            continue
        if (pairs["abs_error_hours"] > float(tolerance_hours) + 1e-12).any():
            raise ValueError(
                f"Matched pair exceeds tolerance_hours={tolerance_hours} at horizon {h_key}h."
            )
        for row in pairs.itertuples(index=False):
            uid = str(row.leaf_UID)
            if uid not in leaf_to_split:
                raise ValueError(f"Pair leaf_UID not found in split manifest: {uid}")
            if int(row.year) != leaf_to_year[uid]:
                raise ValueError(
                    f"Pair year {row.year} disagrees with leaf year {leaf_to_year[uid]} for {uid}."
                )
            pair_counts_by_leaf[uid][h_key] += 1

    # Assemble per-leaf manifest records sorted by leaf_UID.
    manifest_leaves: list[dict[str, Any]] = []
    for row in leaf_meta.itertuples(index=False):
        uid = str(row.leaf_UID)
        pc = pair_counts_by_leaf[uid]
        total_pairs = int(sum(pc.values()))
        manifest_leaves.append(
            {
                "leaf_UID": uid,
                "plot_UID": str(row.plot_UID),
                "year": int(row.year),
                "trt": str(row.trt),
                "split": str(row.split),
                "frame_count": int(row.frame_count),
                "pair_counts": pc,
                "total_pairs": total_pairs,
                "has_any_pair": total_pairs > 0,
            }
        )

    config: dict[str, Any] = {
        "mode": mode,
        "train_val_season": TRAIN_VAL_SEASON,
        "test_season": TEST_SEASON,
        "group_by": "plot_UID",
        "stratify_by": "trt",
        "seed": int(seed),
        "val_rule": "round(n_plots / 5) plots per trt after sorting ascending by SHA256('<seed>:<plot_UID>')",
        "horizons_hours": [int(h) if float(h).is_integer() else float(h) for h in horizon_list],
        "tolerance_hours": float(tolerance_hours),
        "tie_break": "closest future frame within inclusive window; ties select earlier timestamp then file_id",
        "pair_matcher": "data.placl_pair_counts.match_forecast_pairs",
        "retain_zero_pair_leaves": True,
    }

    split_seasons = {
        "train": [TRAIN_VAL_SEASON],
        "val": [TRAIN_VAL_SEASON],
        "test": [TEST_SEASON],
    }

    splits_payload: dict[str, dict[str, Any]] = {}
    summary_by_split: dict[str, dict[str, Any]] = {}
    plot_uids_by_split: dict[str, list[str]] = {}

    for name in SPLIT_NAMES:
        subset = [rec for rec in manifest_leaves if rec["split"] == name]
        plots_sorted = sorted({rec["plot_UID"] for rec in subset})
        leaf_uids_sorted = [rec["leaf_UID"] for rec in subset]
        frame_count = int(sum(rec["frame_count"] for rec in subset))
        leaves_with_any_pair = int(sum(1 for rec in subset if rec["has_any_pair"]))
        zero_pair_count = len(subset) - leaves_with_any_pair
        horizons_summary = {
            k: {
                "leaves": int(sum(1 for rec in subset if rec["pair_counts"][k] > 0)),
                "pairs": int(sum(rec["pair_counts"][k] for rec in subset)),
            }
            for k in horizon_keys
        }
        total_pairs = int(sum(v["pairs"] for v in horizons_summary.values()))

        split_leaves = [
            {
                "leaf_UID": rec["leaf_UID"],
                "plot_UID": rec["plot_UID"],
                "year": rec["year"],
                "trt": rec["trt"],
                "frame_count": rec["frame_count"],
                "pair_counts": rec["pair_counts"],
                "total_pairs": rec["total_pairs"],
                "has_any_pair": rec["has_any_pair"],
            }
            for rec in subset
        ]

        splits_payload[name] = {
            "split": name,
            "mode": mode,
            "seasons": split_seasons[name],
            "seed": int(seed),
            "group_by": "plot_UID",
            "stratify_by": "trt",
            "horizons_hours": config["horizons_hours"],
            "tolerance_hours": float(tolerance_hours),
            "plot_count": len(plots_sorted),
            "leaf_count": len(subset),
            "frame_count": frame_count,
            "leaves_with_any_pair": leaves_with_any_pair,
            "zero_pair_leaf_count": zero_pair_count,
            "total_pairs": total_pairs,
            "horizons": horizons_summary,
            "plot_UIDs": plots_sorted,
            "leaf_UIDs": leaf_uids_sorted,
            "leaves": split_leaves,
        }
        summary_by_split[name] = {
            "seasons": split_seasons[name],
            "plot_count": len(plots_sorted),
            "leaf_count": len(subset),
            "frame_count": frame_count,
            "leaves_with_any_pair": leaves_with_any_pair,
            "zero_pair_leaf_count": zero_pair_count,
            "total_pairs": total_pairs,
            "horizons": horizons_summary,
        }
        plot_uids_by_split[name] = plots_sorted

    combined_horizons = {
        k: {
            "leaves": int(sum(1 for rec in manifest_leaves if rec["pair_counts"][k] > 0)),
            "pairs": int(sum(rec["pair_counts"][k] for rec in manifest_leaves)),
        }
        for k in horizon_keys
    }
    combined_leaves_with_any_pair = int(sum(1 for rec in manifest_leaves if rec["has_any_pair"]))
    combined_summary: dict[str, Any] = {
        "plot_count": int(sum(summary_by_split[n]["plot_count"] for n in SPLIT_NAMES)),
        "leaf_count": len(manifest_leaves),
        "frame_count": int(sum(rec["frame_count"] for rec in manifest_leaves)),
        "leaves_with_any_pair": combined_leaves_with_any_pair,
        "zero_pair_leaf_count": len(manifest_leaves) - combined_leaves_with_any_pair,
        "total_pairs": int(sum(v["pairs"] for v in combined_horizons.values())),
        "horizons": combined_horizons,
    }

    summary = {
        "by_split": summary_by_split,
        "total": combined_summary,
    }
    clean_provenance = dict(provenance) if provenance is not None else {}

    manifest_payload = {
        "config": config,
        "provenance": clean_provenance,
        "stratification_2023": stratification_2023,
        "summary": summary,
        "plot_UIDs_by_split": plot_uids_by_split,
        "leaves": manifest_leaves,
    }

    return {
        "config": config,
        "provenance": clean_provenance,
        "stratification_2023": stratification_2023,
        "summary": summary,
        "splits": splits_payload,
        "manifest": manifest_payload,
    }


def write_split_manifests(
    result: dict[str, Any],
    output_dir: str | Path = DEFAULT_SPLITS_DIR,
) -> dict[str, Path]:
    """Write deterministic UTF-8 JSON manifests to output_dir."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    payloads: dict[str, dict[str, Any]] = {
        "manifest": result["manifest"],
        "train": result["splits"]["train"],
        "val": result["splits"]["val"],
        "test": result["splits"]["test"],
    }
    written: dict[str, Path] = {}
    for key, payload in payloads.items():
        path = out / f"{key}.json"
        text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
        path.write_text(text, encoding="utf-8", newline="\n")
        written[key] = path
    return written


def format_split_summary(result: dict[str, Any]) -> str:
    """Format a concise console summary of split and forecast pair counts."""
    cfg = result["config"]
    h_keys = [_horizon_key(h) for h in cfg["horizons_hours"]]
    lines = [
        "--- PLACL CROSS-SEASON SPLIT SUMMARY ---",
        (
            f"Mode: {cfg['mode']} | Group by: {cfg['group_by']} | "
            f"Stratify by: {cfg['stratify_by']} | Seed: {cfg['seed']} | "
            f"Tolerance: +/-{_horizon_key(cfg['tolerance_hours'])}h"
        ),
        "",
        "Split | Season | Plots | Leaves | Frames | Zero-pair | "
        + " | ".join(f"+{k}h (leaves/pairs)" for k in h_keys)
        + " | Total pairs",
    ]
    for name in SPLIT_NAMES:
        s = result["summary"]["by_split"][name]
        season_str = ",".join(str(y) for y in s["seasons"])
        h_cols = " | ".join(
            f"{s['horizons'][k]['leaves']}/{s['horizons'][k]['pairs']}" for k in h_keys
        )
        lines.append(
            f"{name} | {season_str} | {s['plot_count']} | {s['leaf_count']} | "
            f"{s['frame_count']} | {s['zero_pair_leaf_count']} | {h_cols} | {s['total_pairs']}"
        )

    tot = result["summary"]["total"]
    tot_h = " | ".join(
        f"{tot['horizons'][k]['leaves']}/{tot['horizons'][k]['pairs']}" for k in h_keys
    )
    lines.append(
        f"total | 2023,2024 | {tot['plot_count']} | {tot['leaf_count']} | "
        f"{tot['frame_count']} | {tot['zero_pair_leaf_count']} | {tot_h} | {tot['total_pairs']}"
    )

    val_plots = result["manifest"]["plot_UIDs_by_split"]["val"]
    lines.append("")
    lines.append(f"Validation plots (2023, n={len(val_plots)}): {', '.join(val_plots)}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate reproducible cross-season plot_UID splits and JSON manifests."
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help="Path to datasets/eth root directory.",
    )
    parser.add_argument(
        "--rds",
        type=Path,
        default=None,
        help="Optional explicit path to a single data_leaf.rds file.",
    )
    parser.add_argument(
        "--design",
        type=Path,
        default=None,
        help="Optional explicit path to experimental_design.csv.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_SPLITS_DIR,
        help="Output directory for JSON manifests (default: splits).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Seed for SHA-256 plot ordering within each trt stratum (default: 42).",
    )
    parser.add_argument(
        "--horizons",
        nargs="+",
        type=float,
        default=list(DEFAULT_HORIZONS),
        help="Target forecast horizons in hours (default: 24 48 72).",
    )
    parser.add_argument(
        "--tolerance-hours",
        type=float,
        default=DEFAULT_TOLERANCE_HOURS,
        help="Half-width of inclusive matching window in hours (default: 6).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print summary without writing JSON manifest files.",
    )
    args = parser.parse_args(argv)

    df, provenance = load_leaf_and_design(
        data_root=args.data_root,
        rds_path=args.rds,
        design_path=args.design,
    )
    result = make_splits(
        df,
        mode=DEFAULT_MODE,
        seed=args.seed,
        horizons=args.horizons,
        tolerance_hours=args.tolerance_hours,
        provenance=provenance,
    )
    print(format_split_summary(result))
    if not args.dry_run:
        written = write_split_manifests(result, output_dir=args.out_dir)
        print("")
        print("Wrote manifests: " + ", ".join(p.as_posix() for p in written.values()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
