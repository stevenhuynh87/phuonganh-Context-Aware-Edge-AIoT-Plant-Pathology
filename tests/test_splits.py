"""Synthetic unit tests, manifest checks, and optional RDS check for data.splits."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from data.eth_index import DEFAULT_DATA_ROOT
from data.placl_pair_counts import match_forecast_pairs
from data.splits import (
    DEFAULT_SEED,
    DEFAULT_SPLITS_DIR,
    load_leaf_and_design,
    make_splits,
    plot_sort_key,
    write_split_manifests,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SPLITS_DIR = REPO_ROOT / DEFAULT_SPLITS_DIR
EXPECTED_VAL_PLOTS = [
    "ESWW0070040",
    "ESWW0070054",
    "ESWW0070063",
    "ESWW0070114",
    "ESWW0070138",
    "ESWW0070145",
    "ESWW0070228",
    "ESWW0070229",
]


def _make_synthetic_df() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    frame_counter = 0

    def add_leaf(
        plot_uid: str,
        leaf_uid: str,
        trt: str,
        start_ts: str,
        offsets_hours: list[float],
        placls: list[float] | None = None,
    ) -> None:
        nonlocal frame_counter
        base = pd.Timestamp(start_ts)
        for idx, offset in enumerate(offsets_hours):
            frame_counter += 1
            ts = base + pd.Timedelta(hours=offset)
            placl_val = 0.1 + 0.05 * idx if placls is None else placls[idx]
            rows.append(
                {
                    "plot_UID": plot_uid,
                    "leaf_UID": leaf_uid,
                    "trt": trt,
                    "file_id": f"{ts.strftime('%Y%m%d_%H%M%S')}_{leaf_uid}_{frame_counter}",
                    "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                    "placl": placl_val,
                }
            )

    # 2023 plots: 5 plots in group A -> round(5/5)=1 val, 4 train;
    #             10 plots in group B -> round(10/5)=2 val, 8 train.
    for i in range(5):
        plot_uid = f"P23_A_{i:02d}"
        add_leaf(plot_uid, f"{plot_uid}_1", "A", "2023-06-01 08:00:00", [0, 24, 48, 72])
    for i in range(10):
        plot_uid = f"P23_B_{i:02d}"
        if i == 0:
            # Singleton leaf (0 valid pairs across all horizons).
            add_leaf(plot_uid, f"{plot_uid}_1", "B", "2023-06-02 08:00:00", [0])
        elif i == 1:
            # Out-of-window gap (40h -> outside [18,30], [42,54], [66,78]).
            add_leaf(plot_uid, f"{plot_uid}_1", "B", "2023-06-02 08:00:00", [0, 40])
        else:
            add_leaf(plot_uid, f"{plot_uid}_1", "B", "2023-06-02 08:00:00", [0, 24, 48, 72])
        add_leaf(plot_uid, f"{plot_uid}_2", "B", "2023-06-02 09:00:00", [0, 24, 48, 72])

    # 2024 plots (test only), including one zero-pair leaf.
    for i in range(3):
        plot_uid = f"P24_A_{i:02d}"
        add_leaf(plot_uid, f"{plot_uid}_1", "A", "2024-06-01 08:00:00", [0, 24, 48])
    add_leaf("P24_A_00", "P24_A_00_SINGLE", "A", "2024-06-01 10:00:00", [0])

    return pd.DataFrame(rows)


def _expected_val_for_trt(plots: list[str], seed: int = DEFAULT_SEED) -> list[str]:
    ordered = sorted(
        plots,
        key=lambda p: (hashlib.sha256(f"{seed}:{p}".encode("utf-8")).hexdigest(), p),
    )
    return sorted(ordered[: int(round(len(ordered) / 5))])


def test_sha256_plot_stratification_and_round_rule() -> None:
    df = _make_synthetic_df()
    result = make_splits(df, mode="cross_season", seed=42)

    expected_a = _expected_val_for_trt([f"P23_A_{i:02d}" for i in range(5)], seed=42)
    expected_b = _expected_val_for_trt([f"P23_B_{i:02d}" for i in range(10)], seed=42)

    strat = {row["trt"]: row for row in result["stratification_2023"]}
    assert strat["A"]["total_plots"] == 5
    assert strat["A"]["val_plots"] == 1
    assert strat["A"]["train_plots"] == 4
    assert strat["A"]["val_plot_UIDs"] == expected_a

    assert strat["B"]["total_plots"] == 10
    assert strat["B"]["val_plots"] == 2
    assert strat["B"]["train_plots"] == 8
    assert strat["B"]["val_plot_UIDs"] == expected_b

    assert plot_sort_key("P23_A_00", 42)[0] == hashlib.sha256(b"42:P23_A_00").hexdigest()

    splits = result["splits"]
    plot_sets = {name: set(splits[name]["plot_UIDs"]) for name in ("train", "val", "test")}
    leaf_sets = {name: set(splits[name]["leaf_UIDs"]) for name in ("train", "val", "test")}

    assert plot_sets["train"].isdisjoint(plot_sets["val"])
    assert plot_sets["train"].isdisjoint(plot_sets["test"])
    assert plot_sets["val"].isdisjoint(plot_sets["test"])
    assert leaf_sets["train"].isdisjoint(leaf_sets["val"])
    assert leaf_sets["train"].isdisjoint(leaf_sets["test"])
    assert leaf_sets["val"].isdisjoint(leaf_sets["test"])

    assert all(rec["year"] == 2023 for rec in splits["train"]["leaves"])
    assert all(rec["year"] == 2023 for rec in splits["val"]["leaves"])
    assert all(rec["year"] == 2024 for rec in splits["test"]["leaves"])


def test_retains_zero_pair_leaves_in_manifest() -> None:
    df = _make_synthetic_df()
    result = make_splits(df, mode="cross_season", seed=42)

    manifest_leaves = {rec["leaf_UID"]: rec for rec in result["manifest"]["leaves"]}
    expected_zero = {"P23_B_00_1", "P23_B_01_1", "P24_A_00_SINGLE"}

    assert expected_zero.issubset(manifest_leaves.keys())
    for uid in expected_zero:
        rec = manifest_leaves[uid]
        assert rec["total_pairs"] == 0
        assert rec["has_any_pair"] is False
        assert rec["pair_counts"] == {"24": 0, "48": 0, "72": 0}

    assert result["summary"]["total"]["zero_pair_leaf_count"] == len(expected_zero)
    assert result["summary"]["total"]["leaf_count"] == df["leaf_UID"].nunique()


def test_pair_matching_reuses_closest_and_earlier_tie_break() -> None:
    base_23 = pd.Timestamp("2023-06-01 08:00:00")
    base_24 = pd.Timestamp("2024-06-01 08:00:00")
    rows = [
        # Equidistant +22h and +26h candidates for the +24h horizon.
        ("P23_1", "L23_TIE", "A", "20230601_080000_0", base_23, 0.1),
        ("P23_1", "L23_TIE", "A", "20230602_060000_1", base_23 + pd.Timedelta(hours=22), 0.2),
        ("P23_1", "L23_TIE", "A", "20230602_100000_2", base_23 + pd.Timedelta(hours=26), 0.3),
        # 2024 leaf with +21h and +24h candidates (closest is +24h).
        ("P24_1", "L24_CLOSE", "A", "20240601_080000_0", base_24, 0.1),
        ("P24_1", "L24_CLOSE", "A", "20240602_050000_1", base_24 + pd.Timedelta(hours=21), 0.2),
        ("P24_1", "L24_CLOSE", "A", "20240602_080000_2", base_24 + pd.Timedelta(hours=24), 0.3),
    ]
    df = pd.DataFrame(rows, columns=["plot_UID", "leaf_UID", "trt", "file_id", "timestamp", "placl"])

    pairs_24 = match_forecast_pairs(df, horizon_hours=24, tolerance_hours=6)
    tie_row = pairs_24.loc[pairs_24["leaf_UID"] == "L23_TIE"].iloc[0]
    close_row = pairs_24.loc[pairs_24["leaf_UID"] == "L24_CLOSE"].iloc[0]
    assert tie_row["target_file_id"] == "20230602_060000_1"
    assert close_row["target_file_id"] == "20240602_080000_2"

    result = make_splits(df, mode="cross_season", seed=42)
    by_leaf = {rec["leaf_UID"]: rec for rec in result["manifest"]["leaves"]}
    assert by_leaf["L23_TIE"]["pair_counts"]["24"] == 1
    assert by_leaf["L24_CLOSE"]["pair_counts"]["24"] == 1
    assert result["summary"]["total"]["horizons"]["24"]["pairs"] == len(pairs_24)


def test_reproducibility_invariant_to_row_order() -> None:
    df = _make_synthetic_df()
    first = make_splits(df, mode="cross_season", seed=42)
    second = make_splits(df, mode="cross_season", seed=42)
    reversed_df = df.iloc[::-1].reset_index(drop=True)
    third = make_splits(reversed_df, mode="cross_season", seed=42)

    assert first["manifest"] == second["manifest"]
    assert first["manifest"] == third["manifest"]
    assert first["splits"] == third["splits"]


def test_write_split_manifests_roundtrip(tmp_path: Path) -> None:
    df = _make_synthetic_df()
    result = make_splits(df, mode="cross_season", seed=42)
    written = write_split_manifests(result, output_dir=tmp_path)

    assert set(written.keys()) == {"manifest", "train", "val", "test"}
    for key, path in written.items():
        assert path.is_file()
        loaded = json.loads(path.read_text(encoding="utf-8"))
        expected = result["manifest"] if key == "manifest" else result["splits"][key]
        assert loaded == expected


def test_validation_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    df = _make_synthetic_df()

    with pytest.raises(ValueError, match="Unsupported split mode"):
        make_splits(df, mode="random_leaf")

    # Reject data_leaf_aug.rds before reading.
    aug_rds = tmp_path / "data_leaf_aug.rds"
    aug_rds.write_bytes(b"placeholder")
    design_csv = tmp_path / "experimental_design.csv"
    design_csv.write_text("plot_UID,trt\nP1,A\n", encoding="utf-8")
    with pytest.raises(ValueError, match="data_leaf_aug.rds"):
        load_leaf_and_design(rds_path=aug_rds, design_path=design_csv)

    # Reject duplicate plot_UID in experimental_design.csv.
    fake_rds = tmp_path / "data_leaf.rds"
    fake_rds.write_bytes(b"placeholder")
    dup_design = tmp_path / "dup_design.csv"
    dup_design.write_text("plot_UID,trt\nP1,A\nP1,B\n", encoding="utf-8")
    monkeypatch.setattr(
        "data.splits.load_leaf_rds",
        lambda _p: pd.DataFrame(
            [
                {
                    "plot_UID": "P1",
                    "leaf_UID": "P1_1",
                    "file_id": "f1",
                    "timestamp": "2023-06-01 08:00:00",
                    "placl": 0.1,
                }
            ]
        ),
    )
    with pytest.raises(ValueError, match="Duplicate plot_UID"):
        load_leaf_and_design(rds_path=fake_rds, design_path=dup_design)

    # Reject missing trt after join.
    missing_trt_design = tmp_path / "missing_trt.csv"
    missing_trt_design.write_text("plot_UID,trt\nOTHER,A\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Missing or blank trt"):
        load_leaf_and_design(rds_path=fake_rds, design_path=missing_trt_design)

    # Reject harvest_year mismatch.
    bad_year_design = tmp_path / "bad_year.csv"
    bad_year_design.write_text("plot_UID,trt,harvest_year\nP1,A,2024\n", encoding="utf-8")
    with pytest.raises(ValueError, match="harvest_year does not match"):
        load_leaf_and_design(rds_path=fake_rds, design_path=bad_year_design)

    # Reject cross-season plot_UID.
    cross_plot = df.copy()
    cross_plot.loc[cross_plot["plot_UID"] == "P24_A_00", "plot_UID"] = "P23_A_00"
    with pytest.raises(ValueError, match="plot_UID maps to multiple year"):
        make_splits(cross_plot, mode="cross_season")

    # Reject leaf_UID belonging to multiple plots.
    cross_leaf = df.copy()
    idx_2023 = cross_leaf.index[cross_leaf["plot_UID"] == "P23_A_00"][0]
    cross_leaf.loc[idx_2023, "plot_UID"] = "P23_A_01"
    with pytest.raises(ValueError, match="leaf_UID maps to multiple plot_UID"):
        make_splits(cross_leaf, mode="cross_season")


def _load_committed_json(name: str) -> dict[str, Any]:
    path = SPLITS_DIR / f"{name}.json"
    assert path.is_file(), f"Missing committed manifest: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def test_committed_manifests_counts_leakage_and_provenance() -> None:
    manifest = _load_committed_json("manifest")
    train = _load_committed_json("train")
    val = _load_committed_json("val")
    test = _load_committed_json("test")

    # No machine-local absolute paths in provenance.
    prov_text = json.dumps(manifest["provenance"])
    assert "C:" not in prov_text and "Users" not in prov_text
    assert manifest["provenance"]["single_rds_only"] is True

    # Exact leaf/plot/frame/zero-pair counts.
    assert train["plot_count"] == 29
    assert train["leaf_count"] == 286
    assert train["frame_count"] == 3868
    assert train["zero_pair_leaf_count"] == 0

    assert val["plot_count"] == 8
    assert val["leaf_count"] == 99
    assert val["frame_count"] == 1444
    assert val["zero_pair_leaf_count"] == 1

    assert test["plot_count"] == 58
    assert test["leaf_count"] == 644
    assert test["frame_count"] == 6456
    assert test["zero_pair_leaf_count"] == 24

    total = manifest["summary"]["total"]
    assert total["plot_count"] == 95
    assert total["leaf_count"] == 1029
    assert total["frame_count"] == 11768
    assert total["leaves_with_any_pair"] == 1004
    assert total["zero_pair_leaf_count"] == 25
    assert total["total_pairs"] == 22230
    assert len(manifest["leaves"]) == 1029

    # Zero leaf_UID and plot_UID overlap across splits.
    all_splits = {"train": train, "val": val, "test": test}
    names = ("train", "val", "test")
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            assert set(all_splits[a]["leaf_UIDs"]).isdisjoint(all_splits[b]["leaf_UIDs"])
            assert set(all_splits[a]["plot_UIDs"]).isdisjoint(all_splits[b]["plot_UIDs"])

    # Strict season separation.
    assert all(rec["year"] == 2023 for rec in train["leaves"])
    assert all(rec["year"] == 2023 for rec in val["leaves"])
    assert all(rec["year"] == 2024 for rec in test["leaves"])

    # Exact validation plots and per-trt stratification counts.
    assert val["plot_UIDs"] == EXPECTED_VAL_PLOTS
    assert manifest["plot_UIDs_by_split"]["val"] == EXPECTED_VAL_PLOTS
    strat = {row["trt"]: row for row in manifest["stratification_2023"]}
    assert strat["0F0I"]["train_plots"] == 3 and strat["0F0I"]["val_plots"] == 1
    assert strat["0FI1"]["train_plots"] == 16 and strat["0FI1"]["val_plots"] == 4
    assert strat["F0I"]["train_plots"] == 2 and strat["F0I"]["val_plots"] == 1
    assert strat["FI2"]["train_plots"] == 8 and strat["FI2"]["val_plots"] == 2

    # Exact pair counts per split and horizon.
    assert train["horizons"] == {
        "24": {"leaves": 286, "pairs": 2568},
        "48": {"leaves": 285, "pairs": 2399},
        "72": {"leaves": 285, "pairs": 2217},
    }
    assert train["total_pairs"] == 7184

    assert val["horizons"] == {
        "24": {"leaves": 98, "pairs": 1008},
        "48": {"leaves": 98, "pairs": 884},
        "72": {"leaves": 98, "pairs": 829},
    }
    assert val["total_pairs"] == 2721

    assert test["horizons"] == {
        "24": {"leaves": 619, "pairs": 4607},
        "48": {"leaves": 619, "pairs": 3996},
        "72": {"leaves": 613, "pairs": 3722},
    }
    assert test["total_pairs"] == 12325

    assert total["horizons"] == {
        "24": {"leaves": 1003, "pairs": 8183},
        "48": {"leaves": 1002, "pairs": 7279},
        "72": {"leaves": 996, "pairs": 6768},
    }

    # Consistency between manifest.json and individual split files.
    for name, payload in all_splits.items():
        manifest_subset = [
            {k: v for k, v in rec.items() if k != "split"}
            for rec in manifest["leaves"]
            if rec["split"] == name
        ]
        assert payload["leaves"] == manifest_subset
        assert payload["plot_UIDs"] == manifest["plot_UIDs_by_split"][name]


def test_real_rds_reproduces_committed_manifests() -> None:
    rds_2023 = DEFAULT_DATA_ROOT / "processed" / "res" / "dataset_2023" / "data_leaf.rds"
    design_csv = DEFAULT_DATA_ROOT / "meta" / "experimental_design.csv"
    if not rds_2023.is_file() or not design_csv.is_file():
        pytest.skip(f"Local ETH metadata missing under {DEFAULT_DATA_ROOT}")

    df, provenance = load_leaf_and_design(DEFAULT_DATA_ROOT)
    assert provenance["single_rds_only"] is True
    assert len(df) == 11768

    result = make_splits(
        df,
        mode="cross_season",
        seed=DEFAULT_SEED,
        provenance=provenance,
    )
    assert result["manifest"] == _load_committed_json("manifest")
    for name in ("train", "val", "test"):
        assert result["splits"][name] == _load_committed_json(name)
