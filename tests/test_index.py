import pandas as pd
import pytest

from data import eth_index, weather
from data.eth_index import audit_eth_dataset, build_index, count_sequences
from data.weather import load_station
from data.weather_coverage import parse_weather_timestamps_utc


def _missing_real_index_inputs(root=eth_index.DEFAULT_DATA_ROOT) -> list[str]:
    """Return missing required local input file descriptions for build_index()."""
    missing: list[str] = []
    rds_candidates = [
        root / "processed" / "res" / "dataset_2023" / "data_leaf.rds",
        root / "processed" / "res" / "dataset_2024" / "data_leaf.rds",
    ]
    if not any(path.is_file() for path in rds_candidates):
        missing.append("processed/res/dataset_2023|2024/data_leaf.rds")
    if not (root / "meta" / "experimental_design.csv").is_file():
        missing.append("meta/experimental_design.csv")
    return missing


@pytest.fixture(scope="module")
def index_df():
    """Build the index once from the real local ETH dataset for this test module.

    Skips only when the required local metadata files are absent; missing
    dependencies (e.g. pyreadr) or invalid existing schemas must still fail.
    """
    missing = _missing_real_index_inputs()
    if missing:
        pytest.skip(f"Local ETH metadata files absent: {', '.join(missing)}")
    return build_index()


def test_build_index(index_df):
    """The real index should be non-empty and expose the required schema."""
    assert not index_df.empty

    expected_cols = [
        "leaf_id",
        "sequence_id",
        "plot",
        "genotype",
        "season",
        "date_time",
        "image_path",
        "mask_path",
        "severity",
        "pathogens",
    ]
    for col in expected_cols:
        assert col in index_df.columns, f"Missing required column: {col}"

    assert index_df["leaf_id"].notna().any()
    assert index_df["sequence_id"].notna().any()
    assert index_df["date_time"].notna().any()

    # Image paths are derived from the real file_id. The raw JPGs may not yet
    # be downloaded locally, so do not require image_exists to be True.
    image_paths = index_df["image_path"].dropna().astype(str)
    assert not image_paths.empty
    assert image_paths.str.endswith(".JPG").all()


def test_count_sequences_counts_unique_ids_and_paths():
    """Test count semantics on a small controlled example, not hard-coded dataset totals."""
    sample = pd.DataFrame(
        {
            "sequence_id": ["leaf_A", "leaf_A", "leaf_B", None],
            "image_path": ["a.JPG", "a.JPG", "b.JPG", pd.NA],
        }
    )

    counts = count_sequences(sample)

    assert counts["total_sequences"] == 2
    assert counts["total_images"] == 2


def test_count_sequences_matches_real_index(index_df):
    """Reported counts should reflect the index currently built from the dataset."""
    counts = count_sequences(index_df)

    assert counts["total_sequences"] == index_df["sequence_id"].nunique(dropna=True)
    assert counts["total_images"] == index_df["image_path"].dropna().nunique()


def test_load_station():
    """Weather loader should read the downloaded metadata CSV and standardize columns.

    Skips only when local weather_covariates.csv is absent; invalid existing files must fail.
    """
    weather_csv = weather.DEFAULT_DATA_ROOT / "meta" / weather.WEATHER_FILENAME
    if not weather_csv.is_file():
        pytest.skip(f"Local ETH weather file absent: {weather_csv}")

    df_weather = load_station()

    assert not df_weather.empty
    assert list(df_weather.columns) == ["timestamp", "T", "RH"]
    assert df_weather["timestamp"].notna().all()
    assert pd.api.types.is_datetime64_any_dtype(df_weather["timestamp"])
    assert str(df_weather["timestamp"].dt.tz) == "UTC"
    assert pd.api.types.is_numeric_dtype(df_weather["T"])
    assert pd.api.types.is_numeric_dtype(df_weather["RH"])


def _write_synthetic_design(root):
    meta_dir = root / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "plot_UID": ["PLOT_1"],
            "plot": [1],
            "genotype_name": ["GENO_A"],
            "harvest_year": [2024],
        }
    ).to_csv(meta_dir / "experimental_design.csv", index=False)


def test_build_index_camera_timezone_conversion_and_raw_preservation(tmp_path, monkeypatch):
    """Verify fixed UTC+02:00 -> UTC conversion from file_id and raw timestamp preservation.

    Covers summer (+02:00), previous UTC date across midnight, and January at fixed +02:00.
    """
    _write_synthetic_design(tmp_path)
    raw_timestamps = [
        "2024-06-15 16:32:30 UTC",
        "2024-06-16 00:15:00 UTC",
        "2024-01-15 10:15:00 UTC",
    ]
    synthetic_leaf = pd.DataFrame(
        {
            "plot_UID": ["PLOT_1", "PLOT_1", "PLOT_1"],
            "leaf_UID": ["LEAF_SUMMER", "LEAF_MIDNIGHT", "LEAF_WINTER"],
            "timestamp": raw_timestamps,
            "file_id": [
                "20240615_163230_LEAF_SUMMER.JPG",
                "20240616_001500_LEAF_MIDNIGHT.JPG",
                "20240115_101500_LEAF_WINTER.JPG",
            ],
        }
    )
    monkeypatch.setattr(eth_index, "_read_leaf_table", lambda _root: synthetic_leaf.copy())

    result = build_index(tmp_path).set_index("leaf_id")

    assert {"date_time", "date_time_utc", "date_time_raw"}.issubset(result.columns)
    assert str(result["date_time"].dt.tz) == "UTC+02:00"
    assert str(result["date_time_utc"].dt.tz) == "UTC"

    # Summer (+02:00): 16:32:30 -> 14:32:30 UTC
    assert result.loc["LEAF_SUMMER", "date_time"] == pd.Timestamp(
        "2024-06-15 16:32:30", tz="UTC+02:00"
    )
    assert result.loc["LEAF_SUMMER", "date_time_utc"] == pd.Timestamp(
        "2024-06-15 14:32:30", tz="UTC"
    )
    assert result.loc["LEAF_SUMMER", "date_time_raw"] == "2024-06-15 16:32:30 UTC"

    # Midnight in UTC+02:00 rolls back to previous UTC date (2024-06-15 22:15:00 UTC)
    assert result.loc["LEAF_MIDNIGHT", "date_time"] == pd.Timestamp(
        "2024-06-16 00:15:00", tz="UTC+02:00"
    )
    assert result.loc["LEAF_MIDNIGHT", "date_time_utc"] == pd.Timestamp(
        "2024-06-15 22:15:00", tz="UTC"
    )
    assert result.loc["LEAF_MIDNIGHT", "date_time"].date().isoformat() == "2024-06-16"
    assert result.loc["LEAF_MIDNIGHT", "date_time_utc"].date().isoformat() == "2024-06-15"
    assert result.loc["LEAF_MIDNIGHT", "date_time_raw"] == "2024-06-16 00:15:00 UTC"

    # January uses the same fixed UTC+02:00 offset: 10:15:00 -> 08:15:00 UTC
    assert result.loc["LEAF_WINTER", "date_time"] == pd.Timestamp(
        "2024-01-15 10:15:00", tz="UTC+02:00"
    )
    assert result.loc["LEAF_WINTER", "date_time_utc"] == pd.Timestamp(
        "2024-01-15 08:15:00", tz="UTC"
    )
    assert result.loc["LEAF_WINTER", "date_time_raw"] == "2024-01-15 10:15:00 UTC"

    # Unmodified raw values are preserved rather than reparsed into datetime dtype.
    assert not pd.api.types.is_datetime64_any_dtype(result["date_time_raw"])


def test_build_index_utc_hour_alignment_regression(tmp_path, monkeypatch):
    """Regression: timestamp-only alignment via date_time_utc selects corrected UTC hour.

    This checks timestamp-only alignment against Section 7 UTC weather parsing and does
    not claim a physically confirmed weather averaging bin.
    """
    _write_synthetic_design(tmp_path)
    synthetic_leaf = pd.DataFrame(
        {
            "plot_UID": ["PLOT_1"],
            "leaf_UID": ["LEAF_REG"],
            "timestamp": ["2024-06-15 16:32:30 UTC"],
            "file_id": ["20240615_163230_LEAF_REG.JPG"],
        }
    )
    monkeypatch.setattr(eth_index, "_read_leaf_table", lambda _root: synthetic_leaf.copy())

    weather_df = pd.DataFrame(
        {
            "timestamp": [
                "2024-06-15 14:00:00",  # Corrected UTC hour for 16:32:30 UTC+02:00
                "2024-06-15 16:00:00",  # Old mislabelled wall-clock hour
            ],
            "mean_tmp": [19.5, 24.0],
            "mean_rh": [62.0, 41.0],
        }
    )
    parsed_weather, _ = parse_weather_timestamps_utc(weather_df)

    index = build_index(tmp_path)
    selected_hour = index["date_time_utc"].dt.floor("h").iloc[0]

    assert selected_hour == pd.Timestamp("2024-06-15 14:00:00", tz="UTC")
    assert selected_hour != pd.Timestamp("2024-06-15 16:00:00", tz="UTC")

    matched = parsed_weather.loc[parsed_weather["timestamp_utc"] == selected_hour]
    assert len(matched) == 1
    assert float(matched["mean_tmp"].iloc[0]) == 19.5
    assert float(matched["mean_rh"].iloc[0]) == 62.0


def test_legacy_audit_eth_dataset_uses_date_time_utc(tmp_path, monkeypatch):
    """Legacy audit_eth_dataset observation-hour lookup should use date_time_utc."""
    _write_synthetic_design(tmp_path)
    synthetic_leaf = pd.DataFrame(
        {
            "plot_UID": ["PLOT_1"],
            "leaf_UID": ["LEAF_AUDIT"],
            "timestamp": ["2024-06-15 16:32:30 UTC"],
            "file_id": ["20240615_163230_LEAF_AUDIT.JPG"],
        }
    )
    monkeypatch.setattr(eth_index, "_read_leaf_table", lambda _root: synthetic_leaf.copy())

    weather_csv = tmp_path / "meta" / "weather_covariates.csv"

    # Only the corrected UTC hour (14:00) is present -> 100% coverage.
    pd.DataFrame(
        {"timestamp": ["2024-06-15 14:00:00"], "mean_tmp": [19.5], "mean_rh": [62.0]}
    ).to_csv(weather_csv, index=False)
    audit_corrected = audit_eth_dataset(tmp_path)
    assert audit_corrected["weather_coverage_pct"] == 100.0
    assert audit_corrected["weather_coverage_metric"] == "legacy_timestamp_only_observation_hour"
    assert audit_corrected["k2_weather_met"] is None
    assert audit_corrected["k2_sequences_met"] is None
    assert "not_evaluated" in audit_corrected["k2_evaluation_status"]

    # Only the old mislabelled wall-clock hour (16:00) is present -> 0% coverage.
    pd.DataFrame(
        {"timestamp": ["2024-06-15 16:00:00"], "mean_tmp": [24.0], "mean_rh": [41.0]}
    ).to_csv(weather_csv, index=False)
    audit_mislabelled = audit_eth_dataset(tmp_path)
    assert audit_mislabelled["weather_coverage_pct"] == 0.0
    assert audit_mislabelled["k2_weather_met"] is None
    assert audit_mislabelled["k2_sequences_met"] is None


def test_legacy_audit_eth_dataset_never_marks_k2_met_even_above_thresholds(tmp_path, monkeypatch):
    """Legacy audit keeps K2 flags as None even when >100 sequences and 100% obs-hour coverage."""
    _write_synthetic_design(tmp_path)
    n_seqs = 105
    synthetic_leaf = pd.DataFrame(
        {
            "plot_UID": ["PLOT_1"] * n_seqs,
            "leaf_UID": [f"LEAF_{i:03d}" for i in range(n_seqs)],
            "timestamp": ["2024-06-15 16:32:30 UTC"] * n_seqs,
            "file_id": [f"20240615_163230_LEAF_{i:03d}.JPG" for i in range(n_seqs)],
        }
    )
    monkeypatch.setattr(eth_index, "_read_leaf_table", lambda _root: synthetic_leaf.copy())

    weather_csv = tmp_path / "meta" / "weather_covariates.csv"
    pd.DataFrame(
        {"timestamp": ["2024-06-15 14:00:00"], "mean_tmp": [19.5], "mean_rh": [62.0]}
    ).to_csv(weather_csv, index=False)

    audit = audit_eth_dataset(
        tmp_path,
        min_weather_coverage_pct=90.0,
        min_sequences=100,
    )
    assert audit["total_sequences"] == n_seqs
    assert audit["total_images"] == n_seqs
    assert audit["weather_coverage_pct"] == 100.0
    assert audit["weather_coverage_metric"] == "legacy_timestamp_only_observation_hour"
    assert audit["k2_weather_met"] is None
    assert audit["k2_sequences_met"] is None
    assert "not_evaluated" in audit["k2_evaluation_status"]


def test_build_index_fails_on_invalid_existing_design_schema(tmp_path, monkeypatch):
    """Invalid existing metadata schema must raise ValueError rather than skipping."""
    meta_dir = tmp_path / "meta"
    meta_dir.mkdir(parents=True)
    pd.DataFrame({"wrong_col": ["PLOT_1"]}).to_csv(
        meta_dir / "experimental_design.csv", index=False
    )
    synthetic_leaf = pd.DataFrame(
        {
            "plot_UID": ["PLOT_1"],
            "leaf_UID": ["LEAF_1"],
            "timestamp": ["2024-06-15 16:32:30 UTC"],
            "file_id": ["20240615_163230_LEAF_1.JPG"],
        }
    )
    monkeypatch.setattr(eth_index, "_read_leaf_table", lambda _root: synthetic_leaf.copy())

    with pytest.raises(ValueError, match="plot_UID"):
        build_index(tmp_path)


def test_real_index_rds_clock_agrees_with_file_id_and_utc_columns(index_df):
    """All real local RDS displayed clock times should agree with file_id prefixes."""
    assert {"date_time", "date_time_utc", "date_time_raw"}.issubset(index_df.columns)
    assert str(index_df["date_time"].dt.tz) == "UTC+02:00"
    assert str(index_df["date_time_utc"].dt.tz) == "UTC"

    rds_wall_clock = eth_index._parse_naive_datetime(index_df["date_time_raw"]).dt.strftime(
        "%Y%m%d_%H%M%S"
    )
    file_id_clock = index_df["file_id"].astype("string").str.strip().str.slice(0, 15)
    assert (rds_wall_clock == file_id_clock).all()
    assert (index_df["date_time"].dt.tz_convert("UTC") == index_df["date_time_utc"]).all()
