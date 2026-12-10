"""Offline synthetic unit tests for k3_one_sequence.py (no real models or network)."""

from __future__ import annotations

import csv
import json
import struct
import sys
from pathlib import Path
from typing import Any

import pytest

# Allow running pytest directly from the scratch folder without installing a package.
SCRATCH_ROOT = Path(__file__).resolve().parents[1]
if str(SCRATCH_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRATCH_ROOT))

import k3_one_sequence as k3


def _make_jpeg_bytes(width: int, height: int, tag: bytes = b"") -> bytes:
    """Build minimal valid JPEG bytes carrying exact SOF0 width/height."""
    sof0_payload = struct.pack(">BHHBBBB", 8, height, width, 1, 1, 0x11, 0)
    sof0 = b"\xff\xc0" + struct.pack(">H", len(sof0_payload) + 2) + sof0_payload
    return b"\xff\xd8" + sof0 + b"\xff\xd9" + tag


def _make_png_bytes(width: int, height: int) -> bytes:
    """Build minimal valid PNG bytes carrying exact IHDR width/height."""
    ihdr = b"IHDR" + struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + ihdr + b"\x00\x00\x00\x00"


def _make_fake_toolkit(root: Path) -> Path:
    """Create stub files matching REQUIRED_TOOLKIT_FILES."""
    tk = root / "sympathique-wheat"
    for rel in k3.REQUIRED_TOOLKIT_FILES:
        fpath = tk / rel
        fpath.parent.mkdir(parents=True, exist_ok=True)
        fpath.write_text(f"# stub {rel}\n", encoding="utf-8")
    return tk


def _setup_valid_workspace(tmp_path: Path) -> tuple[dict[str, Any], list[str]]:
    """Build a complete verified synthetic config, raw manifest, weights, and toolkit stub."""
    target_uid = "ESWW0070020_1"
    stems = [
        f"20230519_084200_{target_uid}",
        f"20230522_091500_{target_uid}",
        f"20230525_102000_{target_uid}",
    ]
    raw_dir = tmp_path / "raw_verified" / target_uid
    raw_dir.mkdir(parents=True)

    manifest_files = []
    for idx, stem in enumerate(stems):
        fname = f"{stem}.JPG"
        fpath = raw_dir / fname
        payload = _make_jpeg_bytes(8192, 5464, tag=f"frame-{idx}".encode("ascii"))
        fpath.write_bytes(payload)
        manifest_files.append(
            {
                "filename": fname,
                "relative_path": fname,
                "bytes": len(payload),
                "sha256": k3.compute_sha256(fpath),
                "width": 8192,
                "height": 5464,
                "provenance": "raw_camera_frame",
            }
        )

    manifest_path = tmp_path / "raw_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "manifest_status": "verified",
                "target_leaf_uid": target_uid,
                "year": 2023,
                "raw_dir": str(raw_dir),
                "files": manifest_files,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    weights_dir = tmp_path / "models"
    weights_dir.mkdir(parents=True)
    det_weight = weights_dir / "best.pt"
    det_weight.write_bytes(b"synthetic-yolo-weights")
    leaf_seg_weight = weights_dir / "seg_fpn_mitb2_0.001_1024_seg_tracking_v1.torchscript"
    leaf_seg_weight.write_bytes(b"synthetic-seg-weights")
    leaf_det_weight = weights_dir / "yolo11m-pose-key_tracking_v2.pt"
    leaf_det_weight.write_bytes(b"synthetic-det-weights")

    toolkit_dir = _make_fake_toolkit(tmp_path)
    config = {
        "target_leaf_uid": target_uid,
        "year": 2023,
        "toolkit_dir": str(toolkit_dir),
        "expected_toolkit_commit": k3.EXPECTED_TOOLKIT_COMMIT,
        "raw_manifest_path": str(manifest_path),
        "output_root": str(tmp_path / "Output"),
        "telemetry_dir": str(tmp_path / "telemetry"),
        "detector_conf": 0.3,
        "detector_save_txt": True,
        "detector_save_conf": True,
        "predictor_config_name": "flattened_leaves",
        "predictor_keypoints_thresh": 0.18,
        "min_reference_marks_per_frame": 7,
        "min_aligned_frames": 2,
        "expected_raw_width": 8192,
        "expected_raw_height": 5464,
        "reference_rds_stems": stems[:2],
        "detector_weights": {
            "status": "verified",
            "path": str(det_weight),
            "bytes": det_weight.stat().st_size,
            "sha256": k3.compute_sha256(det_weight),
            "checksum_source": "observed_from_official_download",
            "source_url": "https://example.invalid/verified-in-test/best.pt",
        },
        "leaf_toolkit_weights": {
            "status": "verified",
            "symptoms_seg": {
                "status": "verified",
                "model_name": "tracking_latest",
                "path": str(leaf_seg_weight),
                "bytes": leaf_seg_weight.stat().st_size,
                "sha256": k3.compute_sha256(leaf_seg_weight),
                "checksum_source": "observed_from_official_download",
            },
            "symptoms_det": {
                "status": "verified",
                "model_name": "tracking_latest",
                "path": str(leaf_det_weight),
                "bytes": leaf_det_weight.stat().st_size,
                "sha256": k3.compute_sha256(leaf_det_weight),
                "checksum_source": "observed_from_official_download",
            },
        },
    }
    return config, stems


def _write_leaf_csv(path: Path, n_lesion: int = 2) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {col: "1.0" for col in k3.EXPECTED_LEAF_DATA_COLUMNS}
    row.update({"la_tot": "100000", "placl": "0.15", "n_lesion": str(n_lesion)})
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(k3.EXPECTED_LEAF_DATA_COLUMNS))
        writer.writeheader()
        writer.writerow(row)


def _write_lesion_csv(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    row = {col: "1.0" for col in k3.EXPECTED_LESION_DATA_MIN_COLUMNS}
    row["label"] = "1"
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(k3.EXPECTED_LESION_DATA_MIN_COLUMNS))
        writer.writeheader()
        writer.writerow(row)


def _make_happy_executors(target_uid: str, stems: list[str]) -> dict[str, Any]:
    """Create synthetic stage executors that write valid outputs under Output root."""

    def exec_01(*, staged_image_paths, detector_weights_path, output_root, config):
        labels_dir = output_root / "detect" / "predict" / "labels"
        labels_dir.mkdir(parents=True, exist_ok=True)
        for img_path in staged_image_paths:
            stem = Path(img_path).stem
            lines = [f"0 0.5 0.5 0.1 0.1 {0.1 + 0.05 * i:.3f} 0.500 0.95" for i in range(8)]
            (labels_dir / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return {"effective_kwargs": {"conf": 0.3, "save_txt": True, "save_conf": True}, "deviation": "test-01"}

    def exec_03(*, toolkit_dir, labels_dir, staged_raw_dir, output_root):
        seq = output_root / target_uid
        for sub in ("crop", "result/piecewise", "roi", "keypoints"):
            (seq / sub).mkdir(parents=True, exist_ok=True)
        (output_root / "unmatched_projective.txt").write_text("", encoding="utf-8")
        (output_root / "unmatched_piecewise.txt").write_text("", encoding="utf-8")
        for idx, stem in enumerate(stems):
            (seq / "crop" / f"{stem}.JPG").write_bytes(_make_jpeg_bytes(8192, 2048))
            (seq / "result" / "piecewise" / f"{stem}.JPG").write_bytes(_make_jpeg_bytes(4999, 791))
            (seq / "roi" / f"{stem}.json").write_text(json.dumps({"rotation_matrix": [], "bounding_box": []}), encoding="utf-8")
            if idx > 0:
                (seq / "keypoints" / f"{stem}.txt").write_text("x,y\n10,20\n30,40\n", encoding="utf-8")
        return {"effective_kwargs": {"n_cpus": 1}, "deviation": "test-03"}

    def exec_04(*, output_root, target_leaf_uid, config):
        for sub in ("symptoms_seg/pred", "symptoms_det/pred"):
            d = output_root / target_leaf_uid / "predictions" / sub
            d.mkdir(parents=True, exist_ok=True)
            for stem in stems:
                (d / f"{stem}.png").write_bytes(_make_png_bytes(8192, 2048))
        return {"effective_kwargs": {"keypoints_thresh": 0.18}, "deviation": "test-04"}

    def exec_05(*, toolkit_dir, output_root, target_leaf_uid):
        Image = pytest.importorskip("PIL.Image", reason="Pillow required for Stage 05 PNG pixel validation tests")
        d = output_root / target_leaf_uid / "mask_aligned" / "piecewise"
        d.mkdir(parents=True, exist_ok=True)
        for stem in stems:
            Image.new("L", (4999, 791), 42).save(d / f"{stem}.png")
        return {"effective_kwargs": {"n_classes": 6, "kpt_cls": [5, 6]}, "deviation": "test-05"}

    def exec_06(*, toolkit_dir, output_root, target_leaf_uid):
        ts_dir = output_root / "ts" / target_leaf_uid
        (output_root / "ts" / "failed_samples.txt").parent.mkdir(parents=True, exist_ok=True)
        (output_root / "ts" / "failed_samples.txt").write_text("", encoding="utf-8")
        for idx, stem in enumerate(stems):
            n_les = 0 if idx == 0 else 2
            _write_leaf_csv(ts_dir / "leaf_data" / f"{stem}.txt", n_lesion=n_les)
            if n_les >= 1:
                _write_lesion_csv(ts_dir / "lesion_data" / f"{stem}.txt")
        return {"effective_kwargs": {"n_cpus": 1}, "deviation": "test-06"}

    return {
        "01_detect": exec_01,
        "03_align_img": exec_03,
        "04_predict": exec_04,
        "05_align_msk": exec_05,
        "06_track": exec_06,
    }


def test_no_heavy_ml_imports_at_module_load() -> None:
    """Importing k3_one_sequence must not import torch, ultralytics, or leaf."""
    for heavy in ("torch", "ultralytics", "leaf"):
        assert heavy not in sys.modules


def test_validate_raw_manifest_rejects_crops_derived_paths_bad_hash_and_wrong_target(tmp_path: Path) -> None:
    """Reject preprocessed 8192x2048 crops, derived paths, unverified status, bad SHA, and wrong leaf."""
    config, _ = _setup_valid_workspace(tmp_path)
    manifest = json.loads(Path(config["raw_manifest_path"]).read_text(encoding="utf-8"))

    ok = k3.validate_raw_manifest(manifest, target_leaf_uid="ESWW0070020_1", year=2023)
    assert ok["passed"] is True
    assert ok["file_count"] == 3

    # Pending manifest status is rejected.
    pending = dict(manifest, manifest_status="pending")
    res_pending = k3.validate_raw_manifest(pending, target_leaf_uid="ESWW0070020_1", year=2023)
    assert res_pending["passed"] is False
    assert any("not 'verified'" in e for e in res_pending["errors"])

    # Preprocessed crop (8192x2048) disguised as raw is rejected.
    crop_dir = tmp_path / "raw_crop_attempt"
    crop_dir.mkdir()
    crop_entries = []
    for idx, name in enumerate(["20230519_084200_ESWW0070020_1.JPG", "20230522_091500_ESWW0070020_1.JPG"]):
        p = crop_dir / name
        data = _make_jpeg_bytes(8192, 2048, tag=f"crop-{idx}".encode())
        p.write_bytes(data)
        crop_entries.append(
            {
                "filename": name,
                "relative_path": name,
                "bytes": len(data),
                "sha256": k3.compute_sha256(p),
                "provenance": "raw_camera_frame",
            }
        )
    res_crop = k3.validate_raw_manifest(
        {"manifest_status": "verified", "target_leaf_uid": "ESWW0070020_1", "year": 2023, "raw_dir": str(crop_dir), "files": crop_entries},
        target_leaf_uid="ESWW0070020_1",
        year=2023,
    )
    assert res_crop["passed"] is False
    assert any("preprocessed inference crop" in e for e in res_crop["errors"])

    # Path inside forbidden directory ('crop') and non-raw provenance are rejected.
    forbidden_dir = tmp_path / "processed" / "crop"
    forbidden_dir.mkdir(parents=True)
    bad_prov_entry = dict(manifest["files"][0], provenance="annotated_roi")
    res_bad_dir = k3.validate_raw_manifest(
        {"manifest_status": "verified", "target_leaf_uid": "ESWW0070020_1", "year": 2023, "raw_dir": str(forbidden_dir), "files": [bad_prov_entry, manifest["files"][1]]},
        target_leaf_uid="ESWW0070020_1",
        year=2023,
    )
    assert res_bad_dir["passed"] is False
    assert any("preprocessed/prediction" in e for e in res_bad_dir["errors"])
    assert any("provenance" in e for e in res_bad_dir["errors"])

    # Wrong SHA-256 and wrong target leaf_UID are rejected.
    tampered = json.loads(json.dumps(manifest))
    tampered["files"][0]["sha256"] = "0" * 64
    res_sha = k3.validate_raw_manifest(tampered, target_leaf_uid="ESWW0070020_1", year=2023)
    assert res_sha["passed"] is False
    assert any("SHA-256 mismatch" in e for e in res_sha["errors"])

    res_wrong_uid = k3.validate_raw_manifest(manifest, target_leaf_uid="ESWW0070099_2", year=2023)
    assert res_wrong_uid["passed"] is False


def test_config_validation_and_windows_platform_block(tmp_path: Path, monkeypatch) -> None:
    """Reject 2024, silent threshold edits, and Windows execution without explicit test override."""
    config, _ = _setup_valid_workspace(tmp_path)
    assert k3.validate_config(config) == []

    bad_year = dict(config, year=2024)
    assert any("Only 2023 is implemented" in e for e in k3.validate_config(bad_year))

    bad_conf = dict(config, detector_conf=0.2)
    assert any("detector_conf" in e for e in k3.validate_config(bad_conf))

    bad_kpt = dict(config, predictor_keypoints_thresh=0.5)
    assert any("predictor_keypoints_thresh" in e for e in k3.validate_config(bad_kpt))

    monkeypatch.setattr(k3.platform, "system", lambda: "Windows")
    pre_win = k3.run_preflight(config, allow_non_linux=False, check_git_commit=False)
    assert pre_win["passed"] is False
    assert pre_win["platform"]["passed"] is False
    assert "unsupported on Windows" in pre_win["platform"]["error"]

    pre_override = k3.run_preflight(config, allow_non_linux=True, check_git_commit=False)
    assert pre_override["passed"] is True


def test_yolo_label_and_telemetry_parsers(tmp_path: Path) -> None:
    """Validate reference-mark label rules and nvidia-smi / /proc/meminfo parsers."""
    good_lbl = tmp_path / "good.txt"
    good_lbl.write_text("\n".join(f"0 0.5 0.5 0.1 0.1 0.{i} 0.5 0.9" for i in range(1, 8)) + "\n", encoding="utf-8")
    assert k3.validate_yolo_label_file(good_lbl, min_marks=7)["passed"] is True

    few_lbl = tmp_path / "few.txt"
    few_lbl.write_text("0 0.5 0.5 0.1 0.1 0.2 0.5 0.9\n" * 4, encoding="utf-8")
    res_few = k3.validate_yolo_label_file(few_lbl, min_marks=7)
    assert res_few["passed"] is False
    assert res_few["mark_count"] == 4

    gpus = k3.parse_nvidia_smi_csv("Tesla T4, 15360, 120, 15240, 535.104.05\n")
    assert len(gpus) == 1
    assert gpus[0]["name"] == "Tesla T4"
    assert gpus[0]["memory_total_mib"] == 15360.0

    with pytest.raises(ValueError, match="expected 5 fields"):
        k3.parse_nvidia_smi_csv("broken,line\n")

    mem = k3.parse_proc_meminfo("MemTotal:       13302920 kB\nMemAvailable:   11000000 kB\n")
    assert mem["ram_total_bytes"] == 13302920 * 1024
    assert mem["ram_available_bytes"] == 11000000 * 1024


def test_run_pipeline_and_validate_happy_path_preserves_raw_inputs(tmp_path: Path) -> None:
    """Full synthetic 2023 run (01->03->04->05->06) passes, logs telemetry, and never mutates raw."""
    config, stems = _setup_valid_workspace(tmp_path)
    executors = _make_happy_executors(config["target_leaf_uid"], stems)

    run_rep = k3.run_pipeline(
        config,
        allow_non_linux=True,
        check_git_commit=False,
        stage_executors=executors,
    )
    assert run_rep["passed"] is True
    assert run_rep["exit_code"] == 0
    assert [st["stage"] for st in run_rep["stages"]] == list(k3.STAGE_ORDER_2023)
    assert all(st["status"] == "PASS" for st in run_rep["stages"])
    assert "02_crop" in run_rep["skipped_stages_2023"]
    assert run_rep["raw_inputs_preserved"]["passed"] is True
    assert any("153" in note for note in run_rep["known_author_code_behaviors"])
    assert Path(run_rep["report_path"]).is_file()

    val_rep = k3.run_validate(config)
    assert val_rep["passed"] is True
    assert val_rep["stage_checks"]["06_track"]["leaf_data_count"] == 3
    assert val_rep["stage_checks"]["06_track"]["lesion_data_count"] == 2
    assert val_rep["reference_rds_comparison"]["in_produced_only"] == [stems[2]]


def test_stage_failure_zero_sequence_wrong_target_and_raw_mutation_all_fail(tmp_path: Path) -> None:
    """Catch exceptions, zero-sequence outputs, wrong sequence target, and raw mutations."""
    # 1. Stage 04 exception stops pipeline with non-zero exit code.
    cfg1, stems1 = _setup_valid_workspace(tmp_path / "case_exc")
    execs1 = _make_happy_executors(cfg1["target_leaf_uid"], stems1)

    def _boom(**_kwargs):
        raise RuntimeError("simulated leaf-toolkit CUDA OOM")

    execs1["04_predict"] = _boom
    rep1 = k3.run_pipeline(cfg1, allow_non_linux=True, check_git_commit=False, stage_executors=execs1)
    assert rep1["passed"] is False
    assert rep1["exit_code"] == 1
    assert [st["stage"] for st in rep1["stages"]] == ["01_detect", "03_align_img", "04_predict"]
    assert rep1["stages"][-1]["error_type"] == "RuntimeError"
    assert rep1["raw_inputs_preserved"]["passed"] is True

    # 2. Zero-sequence Stage 06 output MUST fail (no zero-sequence PASS).
    cfg2, stems2 = _setup_valid_workspace(tmp_path / "case_zero")
    execs2 = _make_happy_executors(cfg2["target_leaf_uid"], stems2)

    def _zero_stage_06(*, toolkit_dir, output_root, target_leaf_uid):
        (output_root / "ts").mkdir(parents=True, exist_ok=True)
        return {"effective_kwargs": {}, "deviation": "zero-test"}

    execs2["06_track"] = _zero_stage_06
    rep2 = k3.run_pipeline(cfg2, allow_non_linux=True, check_git_commit=False, stage_executors=execs2)
    assert rep2["passed"] is False
    assert rep2["exit_code"] == 1
    assert any("Zero-sequence" in e for e in rep2["stages"][-1]["post_stage_validation"]["errors"])

    # 3. Wrong target sequence directory under Output/ts MUST fail.
    cfg3, stems3 = _setup_valid_workspace(tmp_path / "case_wrong_target")
    execs3 = _make_happy_executors(cfg3["target_leaf_uid"], stems3)

    def _wrong_target_06(*, toolkit_dir, output_root, target_leaf_uid):
        wrong_dir = output_root / "ts" / "ESWW9999999_9"
        for stem in stems3:
            _write_leaf_csv(wrong_dir / "leaf_data" / f"{stem}.txt", n_lesion=0)
        return {"effective_kwargs": {}, "deviation": "wrong-target-test"}

    execs3["06_track"] = _wrong_target_06
    rep3 = k3.run_pipeline(cfg3, allow_non_linux=True, check_git_commit=False, stage_executors=execs3)
    assert rep3["passed"] is False
    assert any("Unexpected non-target" in e for e in rep3["stages"][-1]["post_stage_validation"]["errors"])

    # 4. Mutating a raw input file during run MUST be caught.
    cfg4, stems4 = _setup_valid_workspace(tmp_path / "case_mutate")
    execs4 = _make_happy_executors(cfg4["target_leaf_uid"], stems4)
    orig_01 = execs4["01_detect"]

    def _mutate_raw(**kwargs):
        res = orig_01(**kwargs)
        manifest = json.loads(Path(cfg4["raw_manifest_path"]).read_text(encoding="utf-8"))
        raw_file = Path(manifest["raw_dir"]) / manifest["files"][0]["filename"]
        raw_file.write_bytes(raw_file.read_bytes() + b"tampered")
        return res

    execs4["01_detect"] = _mutate_raw
    rep4 = k3.run_pipeline(cfg4, allow_non_linux=True, check_git_commit=False, stage_executors=execs4)
    assert rep4["passed"] is False
    assert rep4["raw_inputs_preserved"]["passed"] is False


def test_stale_preexisting_output_rejected_in_preflight_and_run(tmp_path: Path) -> None:
    """Pre-existing non-empty output_root must fail preflight and run to block stale-output PASS."""
    config, stems = _setup_valid_workspace(tmp_path)
    stale_file = Path(config["output_root"]) / "ts" / config["target_leaf_uid"] / "leaf_data" / f"{stems[0]}.txt"
    _write_leaf_csv(stale_file, n_lesion=1)

    pre = k3.run_preflight(config, allow_non_linux=True, check_git_commit=False)
    assert pre["passed"] is False
    assert pre["output_root_clean"]["passed"] is False
    assert "stale-output PASS" in pre["output_root_clean"]["error"]

    execs = _make_happy_executors(config["target_leaf_uid"], stems)
    rep = k3.run_pipeline(config, allow_non_linux=True, check_git_commit=False, stage_executors=execs)
    assert rep["passed"] is False
    assert rep["aborted_at"] == "preflight"
    assert rep["stages"] == []


def test_both_symptom_models_required_and_real_leaf_api_binding(tmp_path: Path) -> None:
    """Require both symptom models and verify real Predictor->SymptomsDetection/Segmentation flow."""
    config, stems = _setup_valid_workspace(tmp_path)

    # Missing symptoms_det in config must fail verify_model_assets.
    cfg_missing_det = json.loads(json.dumps(config))
    del cfg_missing_det["leaf_toolkit_weights"]["symptoms_det"]
    res_missing = k3.verify_model_assets(cfg_missing_det)
    assert res_missing["passed"] is False
    assert any("symptoms_det" in e for e in res_missing["errors"])

    seg_spec = config["leaf_toolkit_weights"]["symptoms_seg"]
    det_spec = config["leaf_toolkit_weights"]["symptoms_det"]
    crop_dir = tmp_path / "Output" / config["target_leaf_uid"] / "crop"
    pred_dir = tmp_path / "Output" / config["target_leaf_uid"] / "predictions"
    crop_dir.mkdir(parents=True)
    for stem in stems:
        (crop_dir / f"{stem}.JPG").write_bytes(_make_jpeg_bytes(8192, 2048))

    events: list[str] = []
    seen_det_kwargs: dict[str, Any] = {}
    seen_seg_kwargs: dict[str, Any] = {}

    class _FakePredictor:
        """Mirrors real leaf.inference.Predictor: stores merged param dicts only, no model attrs."""

        def __init__(self, *, config_name: str, symptoms_seg_params: dict[str, Any], symptoms_det_params: dict[str, Any]) -> None:
            assert config_name == "flattened_leaves"
            self.symptoms_seg_params = {"tile_size": 1024, "export_pattern_pred": "cfg/seg", **symptoms_seg_params}
            self.symptoms_det_params = {"batch_size": 1, "export_pattern_pred": "cfg/det", **symptoms_det_params}

    def _make_model_cls(kind: str, model_path_val: str | None, seen_box: dict[str, Any]):
        class _FakeLeafModel:
            def __init__(self, **kwargs: Any) -> None:
                seen_box.clear()
                seen_box.update(kwargs)
                self.export_pattern_pred = Path(kwargs["export_pattern_pred"])
                if model_path_val is not None:
                    self.model_path = model_path_val

            def predict(self, src_dir: str) -> None:
                events.append(f"{kind}_predict")
                assert Path(src_dir) == crop_dir
                self.export_pattern_pred.mkdir(parents=True, exist_ok=True)
                for stem in stems:
                    (self.export_pattern_pred / f"{stem}.png").write_bytes(_make_png_bytes(8192, 2048))

        return _FakeLeafModel

    # 1. Happy path: det -> verify .model_path -> predict -> empty cache -> seg -> verify -> predict -> empty cache.
    meta = k3.run_leaf_symptom_models(
        crop_dir=crop_dir,
        pred_dir=pred_dir,
        seg_spec=seg_spec,
        det_spec=det_spec,
        predictor_cls=_FakePredictor,
        symptoms_det_cls=_make_model_cls("det", det_spec["path"], seen_det_kwargs),
        symptoms_seg_cls=_make_model_cls("seg", seg_spec["path"], seen_seg_kwargs),
        empty_cache_fn=lambda: events.append("empty_cache"),
    )
    assert events == ["det_predict", "empty_cache", "seg_predict", "empty_cache"]
    assert seen_det_kwargs["keypoints_thresh"] == 0.18
    assert seen_det_kwargs["batch_size"] == 1
    assert seen_seg_kwargs["tile_size"] == 1024
    assert seen_det_kwargs["export_pattern_pred"] == str(pred_dir / "symptoms_det" / "pred")
    assert seen_seg_kwargs["export_pattern_pred"] == str(pred_dir / "symptoms_seg" / "pred")
    binding = meta["effective_kwargs"]["loaded_model_binding"]
    assert binding["symptoms_det"]["sha256"] == det_spec["sha256"]
    assert binding["symptoms_seg"]["sha256"] == seg_spec["sha256"]
    assert binding["symptoms_det"]["same_path"] is True
    assert binding["symptoms_seg"]["same_path"] is True

    # 2. Tampered .model_path SHA-256 on SymptomsDetection must fail BEFORE predict() is called.
    events.clear()
    wrong_det = tmp_path / "models" / "unexpected_det.pt"
    wrong_det.write_bytes(b"different-det-weights")
    det_spec_no_bytes = {k: v for k, v in det_spec.items() if k != "bytes"}
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        k3.run_leaf_symptom_models(
            crop_dir=crop_dir,
            pred_dir=pred_dir,
            seg_spec=seg_spec,
            det_spec=det_spec_no_bytes,
            predictor_cls=_FakePredictor,
            symptoms_det_cls=_make_model_cls("det", str(wrong_det), seen_det_kwargs),
            symptoms_seg_cls=_make_model_cls("seg", seg_spec["path"], seen_seg_kwargs),
            empty_cache_fn=lambda: events.append("empty_cache"),
        )
    assert events == []

    # 3. Missing .model_path on SymptomsSegmentation must fail BEFORE seg predict() is called.
    events.clear()
    with pytest.raises(RuntimeError, match="model_path"):
        k3.run_leaf_symptom_models(
            crop_dir=crop_dir,
            pred_dir=pred_dir,
            seg_spec=seg_spec,
            det_spec=det_spec,
            predictor_cls=_FakePredictor,
            symptoms_det_cls=_make_model_cls("det", det_spec["path"], seen_det_kwargs),
            symptoms_seg_cls=_make_model_cls("seg", None, seen_seg_kwargs),
            empty_cache_fn=lambda: events.append("empty_cache"),
        )
    assert events == ["det_predict", "empty_cache"]


def test_stage_01_skips_under_7_mark_frame_when_at_least_2_usable_remain(tmp_path: Path) -> None:
    """Mirror RoiAligner.py#L159: skip <7-mark frame with warning if >=2 usable frames remain."""
    config, stems = _setup_valid_workspace(tmp_path)
    target_uid = config["target_leaf_uid"]
    kept_stems = stems[1:]  # 2 usable frames out of 3

    execs = _make_happy_executors(target_uid, kept_stems)

    def _exec_01_one_low_mark(*, staged_image_paths, detector_weights_path, output_root, config):
        labels_dir = output_root / "detect" / "predict" / "labels"
        labels_dir.mkdir(parents=True, exist_ok=True)
        for img_path in staged_image_paths:
            stem = Path(img_path).stem
            n_marks = 4 if stem == stems[0] else 8
            lines = [f"0 0.5 0.5 0.1 0.1 {0.1 + 0.05 * i:.3f} 0.500 0.95" for i in range(n_marks)]
            (labels_dir / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return {"effective_kwargs": {"conf": 0.3}, "deviation": "low-mark-test"}

    execs["01_detect"] = _exec_01_one_low_mark
    rep = k3.run_pipeline(config, allow_non_linux=True, check_git_commit=False, stage_executors=execs)
    assert rep["passed"] is True
    s01_val = rep["stages"][0]["post_stage_validation"]
    assert s01_val["usable_frame_count"] == 2
    assert len(s01_val["skipped_insufficient_marks"]) == 1
    assert s01_val["skipped_insufficient_marks"][0]["stem"] == stems[0]

    # When fewer than 2 usable frames remain, Stage 01 MUST fail.
    cfg_fail, stems_fail = _setup_valid_workspace(tmp_path / "too_few_usable")
    execs_fail = _make_happy_executors(cfg_fail["target_leaf_uid"], stems_fail)

    def _exec_01_only_one_usable(*, staged_image_paths, detector_weights_path, output_root, config):
        labels_dir = output_root / "detect" / "predict" / "labels"
        labels_dir.mkdir(parents=True, exist_ok=True)
        for idx, img_path in enumerate(staged_image_paths):
            stem = Path(img_path).stem
            n_marks = 8 if idx == 0 else 3
            lines = [f"0 0.5 0.5 0.1 0.1 {0.1 + 0.05 * i:.3f} 0.500 0.95" for i in range(n_marks)]
            (labels_dir / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return {"effective_kwargs": {"conf": 0.3}, "deviation": "too-few-test"}

    execs_fail["01_detect"] = _exec_01_only_one_usable
    rep_fail = k3.run_pipeline(cfg_fail, allow_non_linux=True, check_git_commit=False, stage_executors=execs_fail)
    assert rep_fail["passed"] is False
    assert rep_fail["stages"][0]["status"] == "FAIL"
    assert any("usable frame" in e for e in rep_fail["stages"][0]["post_stage_validation"]["errors"])


def test_numpy_in1d_compat_matches_historical_semantics_and_stage06_integration(tmp_path: Path) -> None:
    """Verify np.in1d compat layer handles 1D/2D/empty/duplicate/kwargs identically to NumPy 1.x in1d and works in _exec_stage_06_track."""
    import types
    import numpy as np

    # 1. When a module already provides native in1d, compat must NOT overwrite it.
    native_fn = lambda a, b: (a, b)
    fake_np_native = types.SimpleNamespace(__version__="1.26.4", in1d=native_fn, isin=np.isin, asarray=np.asarray)
    meta_native = k3.ensure_numpy_in1d_compat(fake_np_native)
    assert meta_native["numpy_in1d_compat_added"] is False
    assert fake_np_native.in1d is native_fn

    # 2. Test real local NumPy when np.in1d is missing (NumPy 2.x) and restore afterward cleanly.
    had_in1d_originally = hasattr(np, "in1d")
    orig_in1d = getattr(np, "in1d", None)
    try:
        if had_in1d_originally:
            delattr(np, "in1d")
        assert not hasattr(np, "in1d")

        meta = k3.ensure_numpy_in1d_compat(np)
        assert meta["numpy_in1d_compat_added"] is True
        assert callable(np.in1d)

        def _ref_in1d(ar1: Any, ar2: Any, *, invert: bool = False) -> np.ndarray:
            flat_1 = list(np.asarray(ar1).ravel())
            set_2 = set(np.asarray(ar2).ravel().tolist())
            vals = [(x not in set_2) if invert else (x in set_2) for x in flat_1]
            return np.array(vals, dtype=bool)

        # 1D arrays with duplicates & negatives & floats & strings.
        cases = [
            (np.array([1, 2, 2, -3, 0, 2, 5]), [2, -3, 9]),
            (np.array([1.5, 2.0, 2.0, 3.25]), [2.0, 3.25, 2.0]),
            (np.array(["a", "b", "a", "c"]), ["b", "c"]),
            # 2D and 3D arrays: in1d MUST flatten first argument to 1D (unlike np.isin).
            (np.array([[1, 2, 3], [4, 2, 1]]), [1, 4]),
            (np.arange(12).reshape(2, 2, 3), [0, 5, 11]),
            # 0-D scalar input.
            (np.array(5), [1, 5]),
            # Empty inputs (1D and 2D).
            (np.array([], dtype=int), [1, 2]),
            (np.array([1, 2, 3]), np.array([], dtype=int)),
            (np.array([], dtype=int), np.array([], dtype=int)),
            (np.zeros((0, 4), dtype=int), [0, 1]),
        ]
        for ar1, ar2 in cases:
            for invert in (False, True):
                got = np.in1d(ar1, ar2, invert=invert)
                exp = _ref_in1d(ar1, ar2, invert=invert)
                assert got.ndim == 1
                assert got.dtype == np.bool_
                assert got.shape == exp.shape
                assert np.array_equal(got, exp)

        # Keyword args, assume_unique=True, and kind={'sort', 'table'} on integer arrays.
        uniq_a = np.array([[10, 20], [30, 40]], dtype=np.int32)
        uniq_b = np.array([20, 40, 50], dtype=np.int32)
        for kind_opt in (None, "sort", "table"):
            for invert in (False, True):
                res_kw = np.in1d(
                    ar1=uniq_a,
                    ar2=uniq_b,
                    assume_unique=True,
                    invert=invert,
                    kind=kind_opt,
                )
                exp_kw = _ref_in1d(uniq_a, uniq_b, invert=invert)
                assert res_kw.ndim == 1 and res_kw.shape == (4,)
                assert np.array_equal(res_kw, exp_kw)

        # Mirror exact utils/base.py:877 pattern: np.in1d(output, idx).reshape(output.shape)
        label_map = np.array([[0, 1, 1], [2, 3, 2], [0, 3, 1]], dtype=np.int32)
        for idx_list, expected_kept in (
            ([1, 3], np.array([[0, 0, 0], [2, 0, 2], [0, 0, 0]], dtype=np.int32)),
            ([], label_map),
        ):
            out = np.in1d(label_map, idx_list).reshape(label_map.shape)
            cleaned = np.where(out, 0, label_map)
            assert cleaned.shape == label_map.shape
            assert np.array_equal(cleaned, expected_kept)

        # 3. End-to-end _exec_stage_06_track() call attaching np.in1d before importing SymptomTracker.
        delattr(np, "in1d")
        assert not hasattr(np, "in1d")

        tk_dir = tmp_path / "tk_in1d"
        proc_dir = tk_dir / "Processors"
        utils_dir = tk_dir / "utils"
        proc_dir.mkdir(parents=True)
        utils_dir.mkdir(parents=True)
        (proc_dir / "__init__.py").write_text("", encoding="utf-8")
        (utils_dir / "__init__.py").write_text("", encoding="utf-8")
        (utils_dir / "lesion.py").write_text(
            "import numpy as np\n"
            "cv2 = object()\n"
            "def select_roi(rect, img, mask):\n"
            "    return mask, np.full(img.shape, 255, dtype=np.int16), [0.0, 0.0]\n",
            encoding="utf-8",
        )
        (proc_dir / "SymptomTracker.py").write_text(
            "import numpy as np\n"
            "class SymptomTracker:\n"
            "    def __init__(self, **kw): self.kw = kw\n"
            "    def prepare_workspace(self): pass\n"
            "    def get_series(self): return (['m1'], ['i1'])\n"
            "    def process_series(self, work_q, result_q):\n"
            "        output = np.array([[0, 1, 1], [2, 0, 3]], dtype=np.int32)\n"
            "        out_match = np.in1d(output, [1, 3]).reshape(output.shape)\n"
            "        out_empty = np.in1d(output, []).reshape(output.shape)\n"
            "        assert out_match.tolist() == [[False, True, True], [False, False, True]]\n"
            "        assert out_empty.tolist() == [[False, False, False], [False, False, False]]\n"
            "        assert hasattr(np, 'in1d')\n"
            "        result_q.put('ESWW0070020_1')\n",
            encoding="utf-8",
        )
        # Clear any cached stub Processors/utils modules before importing test stub.
        for mod_name in list(sys.modules):
            if mod_name in ("Processors", "utils") or mod_name.startswith(("Processors.", "utils.")):
                sys.modules.pop(mod_name, None)

        meta_06 = k3._exec_stage_06_track(
            toolkit_dir=tk_dir,
            output_root=tmp_path / "Output",
            target_leaf_uid="ESWW0070020_1",
        )
        assert meta_06["effective_kwargs"]["numpy_in1d_compat_added"] is True
        assert "np.asarray(ar1).ravel() + np.isin" in meta_06["deviation"]
    finally:
        for mod_name in list(sys.modules):
            if mod_name in ("Processors", "utils") or mod_name.startswith(("Processors.", "utils.")):
                sys.modules.pop(mod_name, None)
        if had_in1d_originally:
            setattr(np, "in1d", orig_in1d)
        elif hasattr(np, "in1d"):
            delattr(np, "in1d")


def _fake_connected_components_with_stats_8conn(patch_mask: Any, connectivity: int = 8):
    """Exact 8-connected components reference matching cv2.connectedComponentsWithStats."""
    import numpy as np

    assert connectivity == 8
    h, w = patch_mask.shape
    labels = np.zeros((h, w), dtype=np.int32)
    areas: list[int] = [int(np.sum(patch_mask == 0))]
    centroids: list[tuple[float, float]] = [(0.0, 0.0)]
    if areas[0] > 0:
        bg_y, bg_x = np.where(patch_mask == 0)
        centroids[0] = (float(np.mean(bg_x)), float(np.mean(bg_y)))

    comp_id = 0
    for r0 in range(h):
        for c0 in range(w):
            if patch_mask[r0, c0] == 0 or labels[r0, c0] != 0:
                continue
            comp_id += 1
            stack = [(r0, c0)]
            labels[r0, c0] = comp_id
            coords_r: list[int] = []
            coords_c: list[int] = []
            while stack:
                rr, cc = stack.pop()
                coords_r.append(rr)
                coords_c.append(cc)
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        nr, nc = rr + dr, cc + dc
                        if 0 <= nr < h and 0 <= nc < w and patch_mask[nr, nc] != 0 and labels[nr, nc] == 0:
                            labels[nr, nc] = comp_id
                            stack.append((nr, nc))
            areas.append(len(coords_r))
            centroids.append((float(sum(coords_c)) / len(coords_c), float(sum(coords_r)) / len(coords_r)))

    n_comps = comp_id + 1
    stats = np.zeros((n_comps, 5), dtype=np.int32)
    for idx, area in enumerate(areas):
        stats[idx, 4] = area
    ctr_arr = np.array(centroids, dtype=np.float64)
    return n_comps, labels, stats, ctr_arr


def test_select_roi_numpy2_compat_preserves_int16_255_and_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify select_roi compat produces legacy NumPy 1.x int16/255 output without global NumPy patching."""
    import types
    import numpy as np

    # 1. Confirm local NumPy 2 enforces NEP 50 OverflowError (trigger for compat).
    assert k3._detect_int8_scalar_255_overflow(np) is True

    # 2. When NumPy 1.x promotion does NOT overflow, native select_roi MUST stay untouched.
    fake_np1 = types.SimpleNamespace(
        __version__="1.26.4",
        ones=lambda shape, dtype="float64": np.ones(shape, dtype=np.int16),
    )
    orig_marker = lambda rect, img, mask: ("native", rect)
    fake_lesion_1x = types.SimpleNamespace(select_roi=orig_marker)
    res_1x = k3.ensure_select_roi_numpy2_compat(fake_lesion_1x, np_module=fake_np1, cv2_module=object())
    assert res_1x["select_roi_compat_applied"] is False
    assert fake_lesion_1x.select_roi is orig_marker

    # 3. Build NumPy 1.x-equivalent reference select_roi (np.ones(..., int16) * 255) & verify compat outputs.
    fake_cv2 = types.SimpleNamespace(connectedComponentsWithStats=_fake_connected_components_with_stats_8conn)

    def _legacy_numpy1_select_roi_ref(rect: tuple[int, int, int, int], img: np.ndarray, mask: np.ndarray):
        x, y, w, h = rect
        # Exact legacy NumPy 1.x outcome of np.ones(img.shape).astype('int8') * 255 -> int16 filled with 255.
        empty_img = np.ones(img.shape, dtype=np.int16) * 255
        empty_mask_all = np.zeros(mask.shape)
        patch_mask_all = mask[y:y + h, x:x + w]
        n_comps, output, stats, centroids = fake_cv2.connectedComponentsWithStats(patch_mask_all, connectivity=8)
        if n_comps > 2:
            sizes = list(stats[:, 4][1:])
            max_idx = int(np.argmax(sizes))
            ctr_obj = [centroids[max_idx + 1][0] + x, centroids[max_idx + 1][1] + y]
        else:
            ctr_obj = [centroids[1][0] + x, centroids[1][1] + y]
        empty_img[y:y + h, x:x + w, :] = img[y:y + h, x:x + w, :]
        empty_mask_all[y:y + h, x:x + w] = patch_mask_all
        return empty_mask_all.astype("uint8"), empty_img, ctr_obj

    fake_lesion = types.SimpleNamespace(np=np, cv2=fake_cv2, select_roi=orig_marker)
    compat_info = k3.ensure_select_roi_numpy2_compat(fake_lesion)
    assert compat_info["select_roi_compat_applied"] is True
    assert compat_info["empty_img_dtype"] == "int16"

    # Global NumPy must NOT be monkey-patched.
    assert k3._detect_int8_scalar_255_overflow(np) is True

    # Test with realistic uint8 BGR image including values >= 128 (which wrap if cast to int8).
    img = np.zeros((10, 12, 3), dtype=np.uint8)
    img[:, :, 0] = 10
    img[:, :, 1] = 180
    img[:, :, 2] = 250

    # Case A: single lesion component inside ROI (n_comps == 2).
    mask_single = np.zeros((10, 12), dtype=np.uint8)
    mask_single[3:6, 4:8] = 255
    mask_single[0, 0] = 255  # Outside ROI: must remain 0 in mask_all.
    rect_a = (3, 2, 6, 5)
    got_mask_a, got_img_a, got_ctr_a = fake_lesion.select_roi(rect_a, img, mask_single)
    ref_mask_a, ref_img_a, ref_ctr_a = _legacy_numpy1_select_roi_ref(rect_a, img, mask_single)

    assert got_img_a.dtype == np.int16 and got_img_a.dtype != np.uint8 and got_img_a.dtype != np.int8
    assert got_mask_a.dtype == np.uint8
    assert np.array_equal(got_img_a, ref_img_a)
    assert np.array_equal(got_mask_a, ref_mask_a)
    assert got_ctr_a == pytest.approx(ref_ctr_a)
    # Check exact pixel semantics: 255 outside ROI, exact >=128 uint8 values preserved inside ROI (no int8 wrap).
    assert got_img_a[0, 0].tolist() == [255, 255, 255]
    assert got_img_a[3, 4].tolist() == [10, 180, 250]
    assert got_mask_a[0, 0] == 0

    # Case B: multiple components inside ROI (n_comps > 2) picks largest component centroid.
    mask_multi = np.zeros((10, 12), dtype=np.uint8)
    mask_multi[2:3, 2:3] = 255       # Small noise pixel (area 1)
    mask_multi[4:7, 6:10] = 255      # Main lesion (area 12)
    rect_b = (1, 1, 10, 7)
    got_mask_b, got_img_b, got_ctr_b = fake_lesion.select_roi(rect_b, img, mask_multi)
    ref_mask_b, ref_img_b, ref_ctr_b = _legacy_numpy1_select_roi_ref(rect_b, img, mask_multi)
    assert got_img_b.dtype == np.int16
    assert np.array_equal(got_img_b, ref_img_b)
    assert np.array_equal(got_mask_b, ref_mask_b)
    assert got_ctr_b == pytest.approx(ref_ctr_b)

    # 4. Full _exec_stage_06_track() integration: unpatched utils/lesion.py#L56 line raises OverflowError,
    # while _exec_stage_06_track applies scoped compat, executes downstream sampling, and restores select_roi.
    tk_dir = tmp_path / "tk_select_roi"
    (tk_dir / "utils").mkdir(parents=True)
    (tk_dir / "Processors").mkdir(parents=True)
    (tk_dir / "utils" / "__init__.py").write_text("", encoding="utf-8")
    (tk_dir / "Processors" / "__init__.py").write_text("", encoding="utf-8")
    monkeypatch.setitem(sys.modules, "cv2", fake_cv2)

    (tk_dir / "utils" / "lesion.py").write_text(
        "import cv2\n"
        "import numpy as np\n"
        "def select_roi(rect, img, mask):\n"
        "    x, y, w, h = rect\n"
        "    empty_img = np.ones(img.shape).astype('int8') * 255\n"
        "    empty_mask_all = np.zeros(mask.shape)\n"
        "    empty_img[y:y + h, x:x + w, :] = img[y:y + h, x:x + w, :]\n"
        "    empty_mask_all[y:y + h, x:x + w] = mask[y:y + h, x:x + w]\n"
        "    return empty_mask_all.astype('uint8'), empty_img, [x + w / 2.0, y + h / 2.0]\n",
        encoding="utf-8",
    )
    (tk_dir / "Processors" / "SymptomTracker.py").write_text(
        "import numpy as np\n"
        "from utils import lesion as lesion_utils\n"
        "class SymptomTracker:\n"
        "    def __init__(self, **kw): self.kw = kw\n"
        "    def prepare_workspace(self): pass\n"
        "    def get_series(self): return (['m1'], ['i1'])\n"
        "    def process_series(self, work_q, result_q):\n"
        "        img = np.full((8, 8, 3), 200, dtype=np.uint8)\n"
        "        mask = np.zeros((8, 8), dtype=np.uint8)\n"
        "        mask[2:5, 2:5] = 255\n"
        "        mask_all, empty_img, ctr = lesion_utils.select_roi(rect=(2, 2, 3, 3), img=img, mask=mask)\n"
        "        assert empty_img.dtype == np.int16\n"
        "        assert empty_img[0, 0].tolist() == [255, 255, 255]\n"
        "        assert empty_img[3, 3].tolist() == [200, 200, 200]\n"
        "        assert mask_all.dtype == np.uint8 and int(mask_all[3, 3]) == 255\n"
        "        assert ctr == [3.0, 3.0]\n"
        "        result_q.put('ESWW0070020_1')\n",
        encoding="utf-8",
    )

    had_in1d_orig = hasattr(np, "in1d")
    orig_in1d_fn = getattr(np, "in1d", None)
    try:
        for mod_name in list(sys.modules):
            if mod_name == "Processors" or mod_name.startswith("Processors.") or mod_name == "utils" or mod_name.startswith("utils."):
                sys.modules.pop(mod_name, None)

        meta_06 = k3._exec_stage_06_track(
            toolkit_dir=tk_dir,
            output_root=tmp_path / "Output",
            target_leaf_uid="ESWW0070020_1",
        )
        assert meta_06["effective_kwargs"]["select_roi_compat_applied"] is True
        assert meta_06["effective_kwargs"]["select_roi_empty_img_dtype"] == "int16"
        assert "utils.lesion.select_roi()" in meta_06["deviation"]
        assert "dtype=np.int16" in meta_06["deviation"]

        # Original utils.lesion.select_roi is restored on exit (and still hits OverflowError on NumPy 2 if called unpatched).
        import utils.lesion as imported_lesion
        assert not getattr(imported_lesion.select_roi, "_k3_select_roi_compat_wrapped", False)
        with pytest.raises(OverflowError, match="255 out of bounds for int8"):
            imported_lesion.select_roi((2, 2, 3, 3), np.zeros((8, 8, 3), dtype=np.uint8), np.zeros((8, 8), dtype=np.uint8))
    finally:
        for mod_name in list(sys.modules):
            if mod_name == "Processors" or mod_name.startswith("Processors.") or mod_name == "utils" or mod_name.startswith("utils."):
                sys.modules.pop(mod_name, None)
        if had_in1d_orig:
            setattr(np, "in1d", orig_in1d_fn)
        elif hasattr(np, "in1d"):
            delattr(np, "in1d")
