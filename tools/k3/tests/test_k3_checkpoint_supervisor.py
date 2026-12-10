"""Offline synthetic behavioral tests for k3_one_sequence progress.json and k3_supervisor."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import signal
import struct
import sys
import textwrap
import threading
import time
import types
import zipfile
from pathlib import Path
from typing import Any

import pytest

SCRATCH_ROOT = Path(__file__).resolve().parents[1]
if str(SCRATCH_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRATCH_ROOT))

import k3_one_sequence as k3
import k3_supervisor as sup


def _make_jpeg_bytes(width: int, height: int, tag: bytes = b"") -> bytes:
    sof0_payload = struct.pack(">BHHBBBB", 8, height, width, 1, 1, 0x11, 0)
    sof0 = b"\xff\xc0" + struct.pack(">H", len(sof0_payload) + 2) + sof0_payload
    return b"\xff\xd8" + sof0 + b"\xff\xd9" + tag


def _make_png_bytes(width: int, height: int) -> bytes:
    ihdr = b"IHDR" + struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + ihdr + b"\x00\x00\x00\x00"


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


def _setup_workspace(tmp_path: Path) -> tuple[dict[str, Any], list[str], Path]:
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
    det_w = weights_dir / "best.pt"
    seg_w = weights_dir / "seg.torchscript"
    sym_det_w = weights_dir / "det.pt"
    det_w.write_bytes(b"det-weights")
    seg_w.write_bytes(b"seg-weights")
    sym_det_w.write_bytes(b"sym-det-weights")

    tk = tmp_path / "sympathique-wheat"
    for rel in k3.REQUIRED_TOOLKIT_FILES:
        p = tk / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f"# stub {rel}\n", encoding="utf-8")

    config = {
        "target_leaf_uid": target_uid,
        "year": 2023,
        "toolkit_dir": str(tk),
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
        "detector_weights": {
            "status": "verified",
            "path": str(det_w),
            "bytes": det_w.stat().st_size,
            "sha256": k3.compute_sha256(det_w),
            "checksum_source": "observed_from_official_download",
        },
        "leaf_toolkit_weights": {
            "status": "verified",
            "symptoms_seg": {
                "status": "verified",
                "model_name": "tracking_latest",
                "path": str(seg_w),
                "bytes": seg_w.stat().st_size,
                "sha256": k3.compute_sha256(seg_w),
                "checksum_source": "observed_from_official_download",
            },
            "symptoms_det": {
                "status": "verified",
                "model_name": "tracking_latest",
                "path": str(sym_det_w),
                "bytes": sym_det_w.stat().st_size,
                "sha256": k3.compute_sha256(sym_det_w),
                "checksum_source": "observed_from_official_download",
            },
        },
    }
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    return config, stems, config_path


def _make_executors(target_uid: str, stems: list[str], *, inspect_progress: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    def _record_progress(stage_name: str, telemetry_dir: Path) -> None:
        if inspect_progress is not None:
            prog = json.loads((telemetry_dir / "progress.json").read_text(encoding="utf-8"))
            inspect_progress.append({"observed_during": stage_name, "payload": prog})

    def exec_01(*, staged_image_paths, detector_weights_path, output_root, config):
        _record_progress("01_detect", Path(config["telemetry_dir"]))
        labels_dir = output_root / "detect" / "predict" / "labels"
        labels_dir.mkdir(parents=True, exist_ok=True)
        for img_path in staged_image_paths:
            stem = Path(img_path).stem
            lines = [f"0 0.5 0.5 0.1 0.1 {0.1 + 0.05 * i:.3f} 0.500 0.95" for i in range(8)]
            (labels_dir / f"{stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return {"effective_kwargs": {"conf": 0.3}, "deviation": "test-01"}

    def exec_03(*, toolkit_dir, labels_dir, staged_raw_dir, output_root):
        _record_progress("03_align_img", output_root.parent / "telemetry")
        seq = output_root / target_uid
        for sub in ("crop", "result/piecewise", "roi", "keypoints"):
            (seq / sub).mkdir(parents=True, exist_ok=True)
        (output_root / "unmatched_projective.txt").write_text("", encoding="utf-8")
        (output_root / "unmatched_piecewise.txt").write_text("", encoding="utf-8")
        for idx, stem in enumerate(stems):
            (seq / "crop" / f"{stem}.JPG").write_bytes(_make_jpeg_bytes(8192, 2048))
            (seq / "result" / "piecewise" / f"{stem}.JPG").write_bytes(_make_jpeg_bytes(4999, 791))
            (seq / "roi" / f"{stem}.json").write_text("{}", encoding="utf-8")
            if idx > 0:
                (seq / "keypoints" / f"{stem}.txt").write_text("x,y\n10,20\n", encoding="utf-8")
        return {"effective_kwargs": {"n_cpus": 1}, "deviation": "test-03"}

    def exec_04(*, output_root, target_leaf_uid, config):
        _record_progress("04_predict", Path(config["telemetry_dir"]))
        for sub in ("symptoms_seg/pred", "symptoms_det/pred"):
            d = output_root / target_leaf_uid / "predictions" / sub
            d.mkdir(parents=True, exist_ok=True)
            for stem in stems:
                (d / f"{stem}.png").write_bytes(_make_png_bytes(8192, 2048))
        return {"effective_kwargs": {"keypoints_thresh": 0.18}, "deviation": "test-04"}

    def exec_05(*, toolkit_dir, output_root, target_leaf_uid):
        Image = pytest.importorskip("PIL.Image", reason="Pillow required for Stage 05 PNG pixel validation tests")
        _record_progress("05_align_msk", output_root.parent / "telemetry")
        d = output_root / target_leaf_uid / "mask_aligned" / "piecewise"
        d.mkdir(parents=True, exist_ok=True)
        for stem in stems:
            Image.new("L", (4999, 791), 42).save(d / f"{stem}.png")
        return {"effective_kwargs": {"n_classes": 6}, "deviation": "test-05"}

    def exec_06(*, toolkit_dir, output_root, target_leaf_uid):
        _record_progress("06_track", output_root.parent / "telemetry")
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


def _write_fake_runner(
    script_path: Path,
    *,
    stage_03_sleep: float = 0.0,
    pid_file: Path | None = None,
    fail_stage_03: bool = False,
    fail_stage_06: bool = False,
    fail_validate: bool = False,
) -> Path:
    pytest.importorskip("PIL.Image", reason="Pillow required for Stage 05 PNG pixel validation tests")
    pid_file_literal = repr(str(pid_file)) if pid_file is not None else "None"
    body = textwrap.dedent(f"""\
        import argparse
        import json
        import os
        import struct
        import sys
        import time
        from pathlib import Path

        sys.path.insert(0, {str(SCRATCH_ROOT)!r})
        import k3_one_sequence as k3

        def _jpg(w, h, tag=b""):
            sof0 = struct.pack(">BHHBBBB", 8, h, w, 1, 1, 0x11, 0)
            return b"\\xff\\xd8\\xff\\xc0" + struct.pack(">H", len(sof0) + 2) + sof0 + b"\\xff\\xd9" + tag

        def _png(w, h):
            ihdr = b"IHDR" + struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0)
            return b"\\x89PNG\\r\\n\\x1a\\n" + struct.pack(">I", 13) + ihdr + b"\\x00\\x00\\x00\\x00"

        def _leaf(p, n_les):
            p.parent.mkdir(parents=True, exist_ok=True)
            cols = list(k3.EXPECTED_LEAF_DATA_COLUMNS)
            vals = {{c: "1.0" for c in cols}}
            vals["la_tot"] = "100000"
            vals["placl"] = "0.15"
            vals["n_lesion"] = str(n_les)
            p.write_text(",".join(cols) + "\\n" + ",".join(vals[c] for c in cols) + "\\n", encoding="utf-8")

        def _les(p):
            p.parent.mkdir(parents=True, exist_ok=True)
            cols = list(k3.EXPECTED_LESION_DATA_MIN_COLUMNS)
            vals = {{c: "1.0" for c in cols}}
            vals["label"] = "1"
            p.write_text(",".join(cols) + "\\n" + ",".join(vals[c] for c in cols) + "\\n", encoding="utf-8")

        def make_execs(cfg):
            uid = cfg["target_leaf_uid"]
            manifest = json.loads(Path(cfg["raw_manifest_path"]).read_text(encoding="utf-8"))
            stems = [Path(f["filename"]).stem for f in manifest["files"]]

            def s01(*, staged_image_paths, detector_weights_path, output_root, config):
                ld = output_root / "detect" / "predict" / "labels"
                ld.mkdir(parents=True, exist_ok=True)
                for p in staged_image_paths:
                    lines = [f"0 0.5 0.5 0.1 0.1 {{0.1 + 0.05 * i:.3f}} 0.500 0.95" for i in range(8)]
                    (ld / f"{{Path(p).stem}}.txt").write_text("\\n".join(lines) + "\\n", encoding="utf-8")
                return {{"effective_kwargs": {{}}, "deviation": "fake-01"}}

            def s03(*, toolkit_dir, labels_dir, staged_raw_dir, output_root):
                pf = {pid_file_literal}
                if pf is not None:
                    Path(pf).write_text(str(os.getpid()), encoding="utf-8")
                if {stage_03_sleep} > 0:
                    time.sleep({stage_03_sleep})
                if {fail_stage_03}:
                    raise RuntimeError("simulated stage 03 failure")
                seq = output_root / uid
                for sub in ("crop", "result/piecewise", "roi", "keypoints"):
                    (seq / sub).mkdir(parents=True, exist_ok=True)
                (output_root / "unmatched_projective.txt").write_text("", encoding="utf-8")
                (output_root / "unmatched_piecewise.txt").write_text("", encoding="utf-8")
                for idx, st in enumerate(stems):
                    (seq / "crop" / f"{{st}}.JPG").write_bytes(_jpg(8192, 2048, b"crop"))
                    (seq / "result" / "piecewise" / f"{{st}}.JPG").write_bytes(_jpg(4999, 791, b"aligned"))
                    (seq / "roi" / f"{{st}}.json").write_text("{{}}", encoding="utf-8")
                    if idx > 0:
                        (seq / "keypoints" / f"{{st}}.txt").write_text("x,y\\n1,2\\n", encoding="utf-8")
                return {{"effective_kwargs": {{}}, "deviation": "fake-03"}}

            def s04(*, output_root, target_leaf_uid, config):
                for sub in ("symptoms_seg/pred", "symptoms_det/pred"):
                    d = output_root / target_leaf_uid / "predictions" / sub
                    d.mkdir(parents=True, exist_ok=True)
                    for st in stems:
                        (d / f"{{st}}.png").write_bytes(_png(8192, 2048))
                return {{"effective_kwargs": {{}}, "deviation": "fake-04"}}

            def s05(*, toolkit_dir, output_root, target_leaf_uid):
                d = output_root / target_leaf_uid / "mask_aligned" / "piecewise"
                d.mkdir(parents=True, exist_ok=True)
                for st in stems:
                    from PIL import Image
                    Image.new("L", (4999, 791), 42).save(d / f"{{st}}.png")
                return {{"effective_kwargs": {{}}, "deviation": "fake-05"}}

            def s06(*, toolkit_dir, output_root, target_leaf_uid):
                if {fail_stage_06}:
                    raise AttributeError("module 'numpy' has no attribute 'in1d'")
                ts = output_root / "ts" / target_leaf_uid
                (output_root / "ts" / "failed_samples.txt").parent.mkdir(parents=True, exist_ok=True)
                (output_root / "ts" / "failed_samples.txt").write_text("", encoding="utf-8")
                for idx, st in enumerate(stems):
                    n_les = 0 if idx == 0 else 2
                    _leaf(ts / "leaf_data" / f"{{st}}.txt", n_les)
                    if n_les >= 1:
                        _les(ts / "lesion_data" / f"{{st}}.txt")
                return {{
                    "effective_kwargs": {{
                        "n_cpus": 1,
                        "numpy_version": "2.4.6",
                        "numpy_in1d_compat_added": True,
                        "numpy_in1d_compat_implementation": "compat_ravel_plus_isin(ar1, ar2, assume_unique=False, invert=False, *, kind=None)",
                        "select_roi_compat_applied": True,
                        "select_roi_compat_implementation": "scoped_utils_lesion_select_roi_int16_fill_255",
                        "select_roi_empty_img_dtype": "int16",
                    }},
                    "deviation": (
                        "fake-06 Added NumPy 2 compatibility wrapper numpy.in1d(...) via np.asarray(ar1).ravel() + np.isin(...) "
                        "and scoped utils.lesion.select_roi() int16 fill 255 compat"
                    ),
                }}

            return {{"01_detect": s01, "03_align_img": s03, "04_predict": s04, "05_align_msk": s05, "06_track": s06}}

        p = argparse.ArgumentParser()
        p.add_argument("cmd", choices=["preflight", "run", "retry-track", "validate"])
        p.add_argument("--config", required=True)
        p.add_argument("--source-run-dir", default=None)
        p.add_argument("--expected-source-run-id", default=None)
        p.add_argument("--allow-non-linux", action="store_true")
        p.add_argument("--skip-git-commit-check", action="store_true")
        args = p.parse_args()
        cfg = k3.load_json_file(Path(args.config))

        if args.cmd == "preflight":
            rep = k3.run_preflight(cfg, allow_non_linux=args.allow_non_linux, check_git_commit=not args.skip_git_commit_check)
        elif args.cmd == "run":
            rep = k3.run_pipeline(cfg, allow_non_linux=args.allow_non_linux, check_git_commit=not args.skip_git_commit_check, stage_executors=make_execs(cfg))
        elif args.cmd == "retry-track":
            rep = k3.run_stage_06_retry(
                cfg,
                source_run_dir=Path(args.source_run_dir),
                expected_source_run_id=args.expected_source_run_id,
                allow_non_linux=args.allow_non_linux,
                check_git_commit=not args.skip_git_commit_check,
                stage_06_executor=make_execs(cfg)["06_track"],
            )
        else:
            if {fail_validate}:
                ts_leaf = Path(cfg["output_root"]) / "ts" / cfg["target_leaf_uid"] / "leaf_data"
                for f in ts_leaf.glob("*.txt"):
                    f.unlink()
            rep = k3.run_validate(cfg)
        raise SystemExit(0 if rep["passed"] else 1)
    """)
    script_path.write_text(body, encoding="utf-8")
    return script_path


def _snapshot_tree_digests(root: Path) -> dict[str, bytes]:
    return {
        p.relative_to(root).as_posix(): p.read_bytes()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def test_progress_json_written_before_and_after_each_stage_and_on_failure(tmp_path: Path) -> None:
    """progress.json updates atomically before/after every stage, on failure, and on preflight abort."""
    config, stems, _ = _setup_workspace(tmp_path / "happy")
    observed: list[dict[str, Any]] = []
    execs = _make_executors(config["target_leaf_uid"], stems, inspect_progress=observed)

    rep = k3.run_pipeline(config, allow_non_linux=True, check_git_commit=False, stage_executors=execs)
    assert rep["passed"] is True
    assert len(observed) == len(k3.STAGE_ORDER_2023)
    for idx, stage in enumerate(k3.STAGE_ORDER_2023):
        p = observed[idx]["payload"]
        assert observed[idx]["observed_during"] == stage
        assert p["status"] == "RUNNING"
        assert p["current_stage"] == stage
        assert p["passed"] is None
        assert p["completed_stages"] == list(k3.STAGE_ORDER_2023[:idx])

    final_prog = json.loads((Path(config["telemetry_dir"]) / "progress.json").read_text(encoding="utf-8"))
    assert final_prog["status"] == "PASS"
    assert final_prog["passed"] is True
    assert final_prog["exit_code"] == 0
    assert final_prog["completed_stages"] == list(k3.STAGE_ORDER_2023)

    cfg_fail, stems_fail, _ = _setup_workspace(tmp_path / "fail_s04")
    execs_fail = _make_executors(cfg_fail["target_leaf_uid"], stems_fail)

    def _boom(**_kwargs):
        raise RuntimeError("simulated CUDA error")

    execs_fail["04_predict"] = _boom
    rep_fail = k3.run_pipeline(cfg_fail, allow_non_linux=True, check_git_commit=False, stage_executors=execs_fail)
    assert rep_fail["passed"] is False
    prog_fail = json.loads((Path(cfg_fail["telemetry_dir"]) / "progress.json").read_text(encoding="utf-8"))
    assert prog_fail["status"] == "FAIL"
    assert prog_fail["failed_stage"] == "04_predict"
    assert prog_fail["completed_stages"] == ["01_detect", "03_align_img"]

    cfg_stale, stems_stale, _ = _setup_workspace(tmp_path / "stale")
    _write_leaf_csv(Path(cfg_stale["output_root"]) / "ts" / cfg_stale["target_leaf_uid"] / "leaf_data" / f"{stems_stale[0]}.txt")
    rep_stale = k3.run_pipeline(cfg_stale, allow_non_linux=True, check_git_commit=False, stage_executors=_make_executors(cfg_stale["target_leaf_uid"], stems_stale))
    assert rep_stale["passed"] is False
    prog_stale = json.loads((Path(cfg_stale["telemetry_dir"]) / "progress.json").read_text(encoding="utf-8"))
    assert prog_stale["status"] == "FAIL"
    assert prog_stale["aborted_at"] == "preflight"


def test_supervisor_periodic_sync_and_happy_path_complete_with_full_generated_output_and_checksums(tmp_path: Path) -> None:
    """Preserve generated JPG/PNG/table Output tree and ZIP with SHA-256 verification while excluding raw inputs & weights."""
    config, stems, cfg_path = _setup_workspace(tmp_path / "work")
    startup_dir = tmp_path / "startup"
    startup_dir.mkdir()
    (startup_dir / "source_provenance.json").write_text('{"runner_sha256": "abc"}\n', encoding="utf-8")

    runner = _write_fake_runner(tmp_path / "fake_runner.py", stage_03_sleep=0.25)
    persist_dir = tmp_path / "fake_drive"
    run_id = "20261207T000001Z"

    res = sup.run_supervised(
        config_path=cfg_path,
        persist_dir=persist_dir,
        run_id=run_id,
        runner_path=runner,
        startup_dir=startup_dir,
        sync_interval_sec=0.05,
        allow_non_linux=True,
        skip_git_commit_check=True,
        allow_unmounted_for_tests=True,
    )
    assert res["status"] == "COMPLETE"
    assert res["complete"] is True
    assert res["is_partial"] is False
    assert res["exit_code"] == 0
    assert res["periodic_sync_count"] >= 1

    persist_run = persist_dir / "runs" / run_id
    zip_name = f"k3_results_ESWW0070020_1_{run_id}.zip"
    for rel in (
        "checkpoint_status.json",
        "evidence_checksums.json",
        "output_inventory.json",
        "startup/source_provenance.json",
        zip_name,
        "telemetry/progress.json",
        "telemetry/preflight_report.json",
        "telemetry/run_report.json",
        "telemetry/validation_report.json",
        f"Output/ESWW0070020_1/crop/{stems[0]}.JPG",
        f"Output/ESWW0070020_1/result/piecewise/{stems[0]}.JPG",
        f"Output/ESWW0070020_1/predictions/symptoms_seg/pred/{stems[0]}.png",
        f"Output/ESWW0070020_1/predictions/symptoms_det/pred/{stems[0]}.png",
        f"Output/ESWW0070020_1/mask_aligned/piecewise/{stems[0]}.png",
        f"Output/ts/ESWW0070020_1/leaf_data/{stems[0]}.txt",
    ):
        assert (persist_run / rel).is_file(), f"Missing generated artifact on persistence: {rel}"

    # Verify ZIP includes both generated images/masks and telemetry, excluding _staged_raw and weights.
    with zipfile.ZipFile(persist_run / zip_name, "r") as zf:
        znames = set(zf.namelist())
    assert f"Output/ESWW0070020_1/result/piecewise/{stems[0]}.JPG" in znames
    assert f"Output/ESWW0070020_1/mask_aligned/piecewise/{stems[0]}.png" in znames
    assert f"Output/ts/ESWW0070020_1/leaf_data/{stems[0]}.txt" in znames
    assert "startup/source_provenance.json" in znames
    assert not any("_staged_raw" in z or z.endswith(".pt") or z.endswith(".torchscript") for z in znames)

    # Raw inputs and model weights must NOT exist under persist_run.
    assert not (persist_run / "Output" / "_staged_raw").exists()
    assert list(persist_run.rglob("*.pt")) == []
    assert list(persist_run.rglob("*.torchscript")) == []

    checksums = json.loads((persist_run / "evidence_checksums.json").read_text(encoding="utf-8"))
    assert checksums["passed"] is True
    for entry in checksums["files"]:
        f = persist_run / entry["relative_path"]
        assert f.stat().st_size == entry["bytes"]
        assert sup.compute_sha256(f) == entry["sha256"]


def test_supervisor_incomplete_export_blocks_complete(tmp_path: Path) -> None:
    """Deleting a generated aligned JPG or omitting it from ZIP MUST fail evidence verification."""
    config, stems, cfg_path = _setup_workspace(tmp_path / "inc")
    runner = _write_fake_runner(tmp_path / "fake_inc_runner.py")
    persist_dir = tmp_path / "fake_drive"
    run_id = "20261207T000010Z"

    res = sup.run_supervised(
        config_path=cfg_path,
        persist_dir=persist_dir,
        run_id=run_id,
        runner_path=runner,
        sync_interval_sec=0.05,
        allow_non_linux=True,
        skip_git_commit_check=True,
        allow_unmounted_for_tests=True,
    )
    assert res["status"] == "COMPLETE"

    persist_run = persist_dir / "runs" / run_id
    checksums = json.loads((persist_run / "evidence_checksums.json").read_text(encoding="utf-8"))
    aligned_rel = f"Output/ESWW0070020_1/result/piecewise/{stems[0]}.JPG"
    (persist_run / aligned_rel).unlink()

    recheck = sup.verify_persisted_evidence(
        persist_run,
        checksums["files"],
        output_root=Path(config["output_root"]),
        target_leaf_uid=config["target_leaf_uid"],
        expected_zip_name=f"k3_results_ESWW0070020_1_{run_id}.zip",
    )
    assert recheck["passed"] is False
    assert any(aligned_rel in err for err in recheck["errors"])


def test_supervisor_collision_rejects_occupied_run_id_and_nonempty_dirs_without_modifying_old_run(tmp_path: Path) -> None:
    """Collision on occupied run_id, telemetry_dir, or output_root rejects BEFORE any write."""
    config, _stems, cfg_path = _setup_workspace(tmp_path / "col")
    runner = _write_fake_runner(tmp_path / "fake_col_runner.py")
    persist_dir = tmp_path / "fake_drive"
    run_id = "20261207T000011Z"

    existing_run = persist_dir / "runs" / run_id
    (existing_run / "telemetry").mkdir(parents=True)
    (existing_run / "checkpoint_status.json").write_text('{"status": "COMPLETE", "sentinel": 1}\n', encoding="utf-8")
    (existing_run / "telemetry" / "run_report.json").write_text('{"passed": true}\n', encoding="utf-8")
    before = _snapshot_tree_digests(existing_run)

    res = sup.run_supervised(
        config_path=cfg_path,
        persist_dir=persist_dir,
        run_id=run_id,
        runner_path=runner,
        allow_non_linux=True,
        skip_git_commit_check=True,
        allow_unmounted_for_tests=True,
    )
    assert res["status"] == "FAILED"
    assert res["complete"] is False
    assert res["is_partial"] is True
    assert res["exit_code"] == 1
    assert "occupied run_id" in res["failure_reason"]
    assert _snapshot_tree_digests(existing_run) == before
    assert not Path(config["telemetry_dir"]).exists()
    assert not Path(config["output_root"]).exists()

    # Non-empty output_root or telemetry_dir with fresh run_id must also reject without touching files.
    fresh_id = "20261207T000012Z"
    Path(config["telemetry_dir"]).mkdir(parents=True)
    sentinel = Path(config["telemetry_dir"]) / "old_note.txt"
    sentinel.write_text("keep-me\n", encoding="utf-8")
    res2 = sup.run_supervised(
        config_path=cfg_path,
        persist_dir=persist_dir,
        run_id=fresh_id,
        runner_path=runner,
        allow_non_linux=True,
        skip_git_commit_check=True,
        allow_unmounted_for_tests=True,
    )
    assert res2["status"] == "FAILED"
    assert res2["exit_code"] == 1
    assert sentinel.read_text(encoding="utf-8") == "keep-me\n"
    assert not (persist_dir / "runs" / fresh_id).exists()


def test_drive_mount_validation_rejects_local_lookalike_and_accepts_mounted_drive(tmp_path: Path) -> None:
    """Reject local unmounted lookalike /content/drive/... directories; accept only real Drive mounts."""
    mount_root = tmp_path / "content" / "drive"
    persist_dir = mount_root / "MyDrive" / "Plant_Pathology" / "K3_S01" / "ESWW0070020_1"
    (mount_root / "MyDrive").mkdir(parents=True)
    mounts_file = tmp_path / "proc_mounts"

    # Unmounted rootfs only -> local lookalike MUST be rejected.
    mounts_file.write_text(
        "/dev/sda1 / ext4 rw,relatime 0 0\n"
        "tmpfs /tmp tmpfs rw,nosuid 0 0\n",
        encoding="utf-8",
    )
    bad = sup.validate_drive_mount(
        persist_dir,
        allow_unmounted_for_tests=False,
        mount_root=mount_root,
        mounts_path=mounts_file,
    )
    assert bad["passed"] is False
    assert "lookalike" in bad["error"]

    # Active fuse.drive mount at mount_root -> accepted.
    mounts_file.write_text(
        f"/dev/sda1 / ext4 rw 0 0\ndrive {mount_root.as_posix()} fuse.drive rw 0 0\n",
        encoding="utf-8",
    )
    good = sup.validate_drive_mount(
        persist_dir,
        allow_unmounted_for_tests=False,
        mount_root=mount_root,
        mounts_path=mounts_file,
    )
    assert good["passed"] is True

    # Outside MyDrive -> rejected even if mounted.
    outside = mount_root / "OtherDir" / "run"
    bad_outside = sup.validate_drive_mount(
        outside,
        allow_unmounted_for_tests=False,
        mount_root=mount_root,
        mounts_path=mounts_file,
    )
    assert bad_outside["passed"] is False

    # run_supervised without test override against unmounted lookalike must fail before creating runs/<run_id>.
    config, _stems, cfg_path = _setup_workspace(tmp_path / "unmounted_run")
    runner = _write_fake_runner(tmp_path / "fake_unmounted_runner.py")
    mounts_file.write_text("/dev/sda1 / ext4 rw 0 0\n", encoding="utf-8")
    res = sup.run_supervised(
        config_path=cfg_path,
        persist_dir=persist_dir,
        run_id="20261207T000013Z",
        runner_path=runner,
        allow_non_linux=True,
        skip_git_commit_check=True,
        allow_unmounted_for_tests=False,
        mount_root=mount_root,
        mounts_path=mounts_file,
    )
    assert res["status"] == "FAILED"
    assert res["complete"] is False
    assert res["exit_code"] == 1
    assert not (persist_dir / "runs" / "20261207T000013Z").exists()
    local_chk = json.loads((Path(config["telemetry_dir"]) / "checkpoint_status.json").read_text(encoding="utf-8"))
    assert local_chk["status"] == "FAILED"


def test_supervisor_persist_io_failure_writes_local_failure_and_preserves_old_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sync/Drive OSError marks truthful local FAILED without leaving COMPLETE or touching older runs."""
    config, _stems, cfg_path = _setup_workspace(tmp_path / "ioerr")
    runner = _write_fake_runner(tmp_path / "fake_io_runner.py")
    persist_dir = tmp_path / "fake_drive"

    old_run = persist_dir / "runs" / "20261206T999999Z"
    old_run.mkdir(parents=True)
    (old_run / "old_evidence.txt").write_text("preserved\n", encoding="utf-8")
    old_before = _snapshot_tree_digests(old_run)

    def _boom_sync(*_args, **_kwargs):
        raise OSError("simulated Drive disconnect")

    monkeypatch.setattr(sup, "sync_run_snapshot", _boom_sync)
    res = sup.run_supervised(
        config_path=cfg_path,
        persist_dir=persist_dir,
        run_id="20261207T000014Z",
        runner_path=runner,
        allow_non_linux=True,
        skip_git_commit_check=True,
        allow_unmounted_for_tests=True,
    )
    assert res["status"] == "FAILED"
    assert res["complete"] is False
    assert res["is_partial"] is True
    assert res["exit_code"] == 1
    assert "Persistence I/O failure" in res["failure_reason"]
    assert _snapshot_tree_digests(old_run) == old_before
    local_chk = json.loads((Path(config["telemetry_dir"]) / "checkpoint_status.json").read_text(encoding="utf-8"))
    assert local_chk["status"] == "FAILED"
    assert local_chk["complete"] is False


def test_supervisor_abrupt_child_termination_preserves_partial_progress_and_never_complete(tmp_path: Path) -> None:
    """Wait until Stage 01 PASS and Stage 03 RUNNING are persisted, kill child abruptly, assert valid partial progress."""
    config, stems, cfg_path = _setup_workspace(tmp_path / "abrupt")
    pid_file = tmp_path / "child.pid"
    runner = _write_fake_runner(tmp_path / "fake_abrupt_runner.py", stage_03_sleep=10.0, pid_file=pid_file)
    persist_dir = tmp_path / "fake_drive"
    run_id = "20261207T000015Z"
    persist_prog = persist_dir / "runs" / run_id / "telemetry" / "progress.json"

    killer_error: list[str] = []

    def _kill_after_s03_persisted() -> None:
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            if persist_prog.is_file() and pid_file.is_file():
                try:
                    data = json.loads(persist_prog.read_text(encoding="utf-8"))
                    if data.get("completed_stages") == ["01_detect"] and data.get("current_stage") == "03_align_img":
                        pid = int(pid_file.read_text(encoding="utf-8").strip())
                        os.kill(pid, signal.SIGTERM)
                        return
                except (OSError, ValueError, json.JSONDecodeError):
                    pass
            time.sleep(0.03)
        killer_error.append("Timed out waiting for Stage 01 PASS / Stage 03 RUNNING persistence.")

    t = threading.Thread(target=_kill_after_s03_persisted, daemon=True)
    t.start()
    res = sup.run_supervised(
        config_path=cfg_path,
        persist_dir=persist_dir,
        run_id=run_id,
        runner_path=runner,
        sync_interval_sec=0.05,
        allow_non_linux=True,
        skip_git_commit_check=True,
        allow_unmounted_for_tests=True,
    )
    t.join(timeout=5.0)

    assert killer_error == []
    assert res["status"] == "FAILED"
    assert res["complete"] is False
    assert res["is_partial"] is True
    assert res["exit_code"] == 1

    saved_prog = json.loads(persist_prog.read_text(encoding="utf-8"))
    assert saved_prog["completed_stages"] == ["01_detect"]
    assert saved_prog["current_stage"] == "03_align_img"
    assert (persist_dir / "runs" / run_id / "Output" / "detect" / "predict" / "labels" / f"{stems[0]}.txt").is_file()


def test_supervisor_partial_or_failed_run_never_labelled_complete(tmp_path: Path) -> None:
    """Failed Stage 03 persists Stage 01 artifacts + progress.json but marks FAILED, never COMPLETE."""
    config, stems, cfg_path = _setup_workspace(tmp_path / "fail_run")
    runner = _write_fake_runner(tmp_path / "fake_fail_runner.py", fail_stage_03=True)
    persist_dir = tmp_path / "fake_drive"
    run_id = "20261207T000002Z"

    res = sup.run_supervised(
        config_path=cfg_path,
        persist_dir=persist_dir,
        run_id=run_id,
        runner_path=runner,
        sync_interval_sec=0.05,
        allow_non_linux=True,
        skip_git_commit_check=True,
        allow_unmounted_for_tests=True,
    )
    assert res["status"] == "FAILED"
    assert res["complete"] is False
    assert res["is_partial"] is True
    assert res["exit_code"] == 1

    persist_run = persist_dir / "runs" / run_id
    chk = json.loads((persist_run / "checkpoint_status.json").read_text(encoding="utf-8"))
    assert chk["status"] == "FAILED"
    assert chk["complete"] is False
    assert chk["is_partial"] is True
    assert (persist_run / f"Output/detect/predict/labels/{stems[0]}.txt").is_file()
    prog = json.loads((persist_run / "telemetry/progress.json").read_text(encoding="utf-8"))
    assert prog["failed_stage"] == "03_align_img"


def test_supervisor_validation_failure_and_tampering_block_complete(tmp_path: Path) -> None:
    """Validation failure and persisted file tampering both prevent COMPLETE."""
    cfg_v, _stems_v, cfg_path_v = _setup_workspace(tmp_path / "fail_val")
    runner_v = _write_fake_runner(tmp_path / "fake_val_fail_runner.py", fail_validate=True)
    persist_dir = tmp_path / "fake_drive"
    res_v = sup.run_supervised(
        config_path=cfg_path_v,
        persist_dir=persist_dir,
        run_id="20261207T000003Z",
        runner_path=runner_v,
        allow_non_linux=True,
        skip_git_commit_check=True,
        allow_unmounted_for_tests=True,
    )
    assert res_v["status"] == "FAILED"
    assert res_v["complete"] is False
    assert res_v["exit_code"] == 1

    cfg_t, _stems_t, cfg_path_t = _setup_workspace(tmp_path / "tamper")
    runner_t = _write_fake_runner(tmp_path / "fake_tamper_runner.py")
    run_id_t = "20261207T000004Z"
    res_t = sup.run_supervised(
        config_path=cfg_path_t,
        persist_dir=persist_dir,
        run_id=run_id_t,
        runner_path=runner_t,
        allow_non_linux=True,
        skip_git_commit_check=True,
        allow_unmounted_for_tests=True,
    )
    assert res_t["complete"] is True
    persist_run_t = persist_dir / "runs" / run_id_t
    checksums = json.loads((persist_run_t / "evidence_checksums.json").read_text(encoding="utf-8"))
    (persist_run_t / "telemetry/run_report.json").write_text('{"passed": true, "tampered": true}\n', encoding="utf-8")
    recheck = sup.verify_persisted_evidence(
        persist_run_t,
        checksums["files"],
        output_root=Path(cfg_t["output_root"]),
        target_leaf_uid=cfg_t["target_leaf_uid"],
        expected_zip_name=f"k3_results_ESWW0070020_1_{run_id_t}.zip",
    )
    assert recheck["passed"] is False
    assert any("telemetry/run_report.json" in err for err in recheck["errors"])


def test_asset_cache_download_metadata_and_gpu_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise metadata integrity, cache/download ceiling/digest preservation, script staging, and GPU checks."""
    # 1. Immutable eth_raw_metadata.json check (pass on real file, fail on tampered copy).
    real_meta = SCRATCH_ROOT / "eth_raw_metadata.json"
    meta_ok = sup.verify_eth_raw_metadata(real_meta)
    assert meta_ok["file_count"] == 14 and meta_ok["total_bytes"] == 262591943
    bad_meta = tmp_path / "eth_raw_metadata.json"
    bad_meta.write_text('{"target_leaf_uid": "ESWW0070020_1", "year": 2023, "files": []}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        sup.verify_eth_raw_metadata(bad_meta)

    # 2. Fake PIL.Image.verify() if Pillow is not installed locally (testing our guard without modifying PIL).
    pil_pkg = types.ModuleType("PIL")
    img_mod = types.ModuleType("PIL.Image")

    class _FakeImg:
        def __init__(self, path: Path) -> None:
            raw = path.read_bytes()
            if b"CORRUPT_PIL" in raw:
                raise OSError("corrupt JPEG payload")
            self.size = (8192, 5464)

        def __enter__(self) -> "_FakeImg":
            return self

        def __exit__(self, *_a) -> None:
            return None

        def verify(self) -> None:
            return None

    img_mod.open = lambda p: _FakeImg(Path(p))
    pil_pkg.Image = img_mod
    monkeypatch.setitem(sys.modules, "PIL", pil_pkg)
    monkeypatch.setitem(sys.modules, "PIL.Image", img_mod)

    # 3. Corrupted existing local file & corrupt Drive cache MUST fail and remain preserved untouched.
    local_asset = tmp_path / "work" / "best.pt"
    local_asset.parent.mkdir(parents=True)
    local_asset.write_bytes(b"old-corrupt-local")
    with pytest.raises(ValueError, match="Byte mismatch"):
        sup.ensure_verified_asset(local_asset, expected_bytes=10, expected_sha256="0" * 64, min_free_bytes=0)
    assert local_asset.read_bytes() == b"old-corrupt-local"

    good_bytes = _make_jpeg_bytes(8192, 5464, b"-valid-raw")
    good_sha = sup._sha256_bytes(good_bytes) if hasattr(sup, "_sha256_bytes") else __import__("hashlib").sha256(good_bytes).hexdigest()
    bad_cache = tmp_path / "cache" / "bad_frame.JPG"
    bad_cache.parent.mkdir(parents=True)
    bad_cache.write_bytes(b"corrupt-cache-data")
    with pytest.raises(ValueError, match="Byte mismatch"):
        sup.ensure_verified_asset(
            tmp_path / "work" / "bad_frame.JPG",
            expected_bytes=len(good_bytes),
            expected_sha256=good_sha,
            cache_path=bad_cache,
            min_free_bytes=0,
        )
    assert bad_cache.read_bytes() == b"corrupt-cache-data"

    # Valid Drive cache is reused without invoking download_fn.
    good_cache = tmp_path / "cache" / "good_frame.JPG"
    good_cache.write_bytes(good_bytes)
    reused_dest = tmp_path / "work" / "good_frame.JPG"
    reused = sup.ensure_verified_asset(
        reused_dest,
        expected_bytes=len(good_bytes),
        expected_sha256=good_sha,
        cache_path=good_cache,
        download_fn=lambda *_a: (_ for _ in ()).throw(AssertionError("Should not download when cache is valid")),
        min_free_bytes=0,
        image_dims=(8192, 5464),
        verify_pil=True,
    )
    assert reused["source"] == "verified_drive_cache"
    assert reused_dest.read_bytes() == good_bytes

    # Oversized and truncated downloads reject cleanly and leave no dest file behind.
    dl_target = tmp_path / "work" / "dl_test.bin"
    with pytest.raises(ValueError, match="exceeded"):
        sup.ensure_verified_asset(
            dl_target,
            expected_bytes=10,
            download_fn=lambda p, _m: (p.write_bytes(b"x" * 11), 11)[1],
            min_free_bytes=0,
        )
    assert not dl_target.exists()

    with pytest.raises(ValueError, match="Byte mismatch"):
        sup.ensure_verified_asset(
            dl_target,
            expected_bytes=10,
            download_fn=lambda p, _m: (p.write_bytes(b"short"), 5)[1],
            min_free_bytes=0,
        )
    assert not dl_target.exists()

    # Wrong SHA-256 on downloaded model rejects and caches nothing.
    model_dest = tmp_path / "work" / "model.pt"
    model_cache = tmp_path / "cache" / "model.pt"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        sup.ensure_verified_asset(
            model_dest,
            expected_bytes=5,
            expected_sha256="a" * 64,
            cache_path=model_cache,
            download_fn=lambda p, _m: (p.write_bytes(b"12345"), 5)[1],
            min_free_bytes=0,
        )
    assert not model_dest.exists() and not model_cache.exists()

    # 4. Script staging refuses stale/mismatched upload and replaces working copy when valid.
    src_dir = tmp_path / "uploads"
    ws_dir = tmp_path / "ws_run"
    src_dir.mkdir()
    ws_dir.mkdir()
    (src_dir / "tool.py").write_text("print('v2')\n", encoding="utf-8")
    (ws_dir / "tool.py").write_text("print('old_stale')\n", encoding="utf-8")
    v2_sha = sup.compute_sha256(src_dir / "tool.py")
    with pytest.raises(ValueError, match="Script SHA-256 mismatch"):
        sup.stage_verified_scripts(src_dir, ws_dir, {"tool.py": "0" * 64})
    assert (ws_dir / "tool.py").read_text(encoding="utf-8") == "print('old_stale')\n"

    sup.stage_verified_scripts(src_dir, ws_dir, {"tool.py": v2_sha})
    assert (ws_dir / "tool.py").read_text(encoding="utf-8") == "print('v2')\n"

    # 5. GPU runtime verification requires both nvidia-smi AND CUDA tensor probe.
    no_smi = lambda *a, **kw: types.SimpleNamespace(returncode=1, stdout="", stderr="not found")
    ok_smi = lambda *a, **kw: types.SimpleNamespace(returncode=0, stdout="Tesla T4, 15360 MiB, 580.82", stderr="")
    fake_torch_no_cuda = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False))
    fake_torch_ok = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: True),
        zeros=lambda *_a, **_kw: types.SimpleNamespace(item=lambda: 0.0),
    )

    with pytest.raises(RuntimeError, match="GPU verification failed"):
        sup.verify_gpu_runtime(allow_cpu_heavy_run=False, nvidia_smi_runner=no_smi, torch_module=fake_torch_ok)
    with pytest.raises(RuntimeError, match="torch.cuda.is_available"):
        sup.verify_gpu_runtime(allow_cpu_heavy_run=False, nvidia_smi_runner=ok_smi, torch_module=fake_torch_no_cuda)

    gpu_ok = sup.verify_gpu_runtime(allow_cpu_heavy_run=False, nvidia_smi_runner=ok_smi, torch_module=fake_torch_ok)
    assert gpu_ok["passed"] is True
    assert gpu_ok["cuda_tensor_probe_ok"] is True


def test_supervisor_false_final_mount_check_downgrades_complete_to_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mount vanishing between evidence verification and final checkpoint write MUST NOT return COMPLETE."""
    config, _stems, cfg_path = _setup_workspace(tmp_path / "work")
    runner = _write_fake_runner(tmp_path / "fake_final_unmount_runner.py")

    mount_root = tmp_path / "content" / "drive"
    persist_dir = mount_root / "MyDrive" / "Plant_Pathology" / "K3_S01" / "ESWW0070020_1"
    persist_dir.mkdir(parents=True)
    mounts_file = tmp_path / "proc_mounts"
    mounts_file.write_text(
        f"/dev/sda1 / ext4 rw 0 0\ndrive {mount_root.as_posix()} fuse.drive rw,nosuid,nodev 0 0\n",
        encoding="utf-8",
    )

    orig_verify = sup.verify_persisted_evidence

    def _verify_then_unmount(*args: Any, **kwargs: Any) -> dict[str, Any]:
        rep = orig_verify(*args, **kwargs)
        assert rep["passed"] is True
        # Drop Drive mount specifically AFTER evidence verification and BEFORE final checkpoint write.
        mounts_file.write_text("/dev/sda1 / ext4 rw 0 0\n", encoding="utf-8")
        return rep

    monkeypatch.setattr(sup, "verify_persisted_evidence", _verify_then_unmount)

    run_id = "20261207T000020Z"
    res = sup.run_supervised(
        config_path=cfg_path,
        persist_dir=persist_dir,
        run_id=run_id,
        runner_path=runner,
        sync_interval_sec=0.05,
        allow_non_linux=True,
        skip_git_commit_check=True,
        allow_unmounted_for_tests=False,
        mount_root=mount_root,
        mounts_path=mounts_file,
    )
    assert res["status"] == "FAILED"
    assert res["complete"] is False
    assert res["is_partial"] is True
    assert res["exit_code"] == 1
    assert "Final Drive mount check failed" in str(res["failure_reason"])

    local_chk = json.loads((Path(config["telemetry_dir"]) / "checkpoint_status.json").read_text(encoding="utf-8"))
    assert local_chk["status"] == "FAILED"
    assert local_chk["complete"] is False
    assert local_chk["is_partial"] is True
    assert "Final Drive mount check failed" in str(local_chk["failure_reason"])

    persisted_chk = json.loads(
        (persist_dir / "runs" / run_id / "checkpoint_status.json").read_text(encoding="utf-8")
    )
    assert persisted_chk["status"] != "COMPLETE"
    assert persisted_chk["complete"] is False


def test_observed_raw_frame_digests_reject_same_size_valid_jpeg_across_all_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Enforce 14 project-observed raw SHA-256 digests and reject same-size altered valid JPEGs."""
    # 1. Verify all 14 project-observed raw SHA-256 digests and crosscheck recovered notebook if present.
    assert len(sup.OBSERVED_RAW_FRAMES_2023_ESWW0070020_1) == 14
    assert sum(int(spec["bytes"]) for spec in sup.OBSERVED_RAW_FRAMES_2023_ESWW0070020_1.values()) == 262591943
    for fname, meta in sup.OBSERVED_RAW_FRAMES_2023_ESWW0070020_1.items():
        spec = sup.resolve_observed_raw_frame_spec(fname, expected_bytes=int(meta["bytes"]))
        assert spec["sha256"] == meta["sha256"]
        assert "not_publisher_provided" in spec["checksum_source"]

    recovered_nb_path = SCRATCH_ROOT / "S01_K3_one_sequence_recovered_20261207.ipynb"
    if recovered_nb_path.is_file():
        recovered_nb = json.loads(recovered_nb_path.read_text(encoding="utf-8"))
        cell6_out = "".join(
            "".join(out.get("text", []))
            for out in recovered_nb["cells"][5]["outputs"]
            if out.get("name") == "stdout"
        )
        parsed = re.findall(r"^\d+\s+(2023\d+_\d+_ESWW0070020_1\.JPG)\s+(\d+)\s+([0-9a-f]{64})$", cell6_out, re.M)
        assert len(parsed) == 14
        assert sum(int(b) for _, b, _ in parsed) == 262591943
        for fname, nbytes, sha in parsed:
            spec = sup.resolve_observed_raw_frame_spec(fname, expected_bytes=int(nbytes))
            assert spec["sha256"] == sha

    # 2. Mock PIL.Image for valid 8192x5464 JPEG headers without installing Pillow locally.
    pil_pkg = types.ModuleType("PIL")
    img_mod = types.ModuleType("PIL.Image")

    class _ValidDimImg:
        def __init__(self, path: Path) -> None:
            raw = path.read_bytes()
            assert raw.startswith(b"\xff\xd8")
            self.size = (8192, 5464)

        def __enter__(self) -> "_ValidDimImg":
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

        def verify(self) -> None:
            return None

    img_mod.open = lambda p: _ValidDimImg(Path(p))
    pil_pkg.Image = img_mod
    monkeypatch.setitem(sys.modules, "PIL", pil_pkg)
    monkeypatch.setitem(sys.modules, "PIL.Image", img_mod)

    frame_ok = _make_jpeg_bytes(8192, 5464, b"AAAA")
    frame_altered = _make_jpeg_bytes(8192, 5464, b"BBBB")
    assert len(frame_ok) == len(frame_altered)
    assert frame_ok != frame_altered
    expected_sha = hashlib.sha256(frame_ok).hexdigest()

    # Existing local same-size altered JPEG must fail SHA-256 and stay untouched.
    local_bad = tmp_path / "local" / "20230525_172420_ESWW0070020_1.JPG"
    local_bad.parent.mkdir(parents=True)
    local_bad.write_bytes(frame_altered)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        sup.ensure_verified_asset(
            local_bad,
            expected_bytes=len(frame_ok),
            expected_sha256=expected_sha,
            min_free_bytes=0,
            image_dims=(8192, 5464),
            verify_pil=True,
        )
    assert local_bad.read_bytes() == frame_altered

    # Drive cache same-size altered JPEG must fail SHA-256 and leave cache untouched & dest absent.
    cache_bad = tmp_path / "cache" / "20230525_172420_ESWW0070020_1.JPG"
    cache_bad.parent.mkdir(parents=True)
    cache_bad.write_bytes(frame_altered)
    dest_missing = tmp_path / "dest_from_bad_cache.JPG"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        sup.ensure_verified_asset(
            dest_missing,
            expected_bytes=len(frame_ok),
            expected_sha256=expected_sha,
            cache_path=cache_bad,
            min_free_bytes=0,
            image_dims=(8192, 5464),
            verify_pil=True,
        )
    assert cache_bad.read_bytes() == frame_altered
    assert not dest_missing.exists()

    # Fresh download returning same-size altered JPEG must fail SHA-256 and write nothing.
    dl_bad_dest = tmp_path / "dl_bad.JPG"
    dl_bad_cache = tmp_path / "dl_bad_cache.JPG"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        sup.ensure_verified_asset(
            dl_bad_dest,
            expected_bytes=len(frame_ok),
            expected_sha256=expected_sha,
            cache_path=dl_bad_cache,
            download_fn=lambda p, _m: (p.write_bytes(frame_altered), len(frame_altered))[1],
            min_free_bytes=0,
            image_dims=(8192, 5464),
            verify_pil=True,
        )
    assert not dl_bad_dest.exists() and not dl_bad_cache.exists()

    # Fresh download + cache reuse of exact matching JPEG passes cleanly.
    dl_ok_dest = tmp_path / "dl_ok.JPG"
    dl_ok_cache = tmp_path / "dl_ok_cache.JPG"
    res_dl = sup.ensure_verified_asset(
        dl_ok_dest,
        expected_bytes=len(frame_ok),
        expected_sha256=expected_sha,
        cache_path=dl_ok_cache,
        download_fn=lambda p, _m: (p.write_bytes(frame_ok), len(frame_ok))[1],
        min_free_bytes=0,
        image_dims=(8192, 5464),
        verify_pil=True,
    )
    assert res_dl["source"] == "fresh_verified_download"
    assert res_dl["sha256"] == expected_sha
    res_cache = sup.ensure_verified_asset(
        tmp_path / "dl_ok_copy.JPG",
        expected_bytes=len(frame_ok),
        expected_sha256=expected_sha,
        cache_path=dl_ok_cache,
        min_free_bytes=0,
        image_dims=(8192, 5464),
        verify_pil=True,
    )
    assert res_cache["source"] == "verified_drive_cache"


def test_drive_mount_validation_rejects_local_parent_ext4_xfs_and_shadowed_submounts(tmp_path: Path) -> None:
    """Reject local non-root ext4/xfs parent mounts, non-FUSE mounts, and shadowed tmpfs submounts."""
    parent_content = tmp_path / "content"
    mount_root = parent_content / "drive"
    persist_dir = mount_root / "MyDrive" / "Plant_Pathology" / "K3_S01" / "ESWW0070020_1"
    persist_dir.mkdir(parents=True)
    mounts_file = tmp_path / "proc_mounts"

    # 1. Non-root ext4 mounted on parent /content MUST be rejected.
    mounts_file.write_text(
        f"/dev/sda1 / ext4 rw 0 0\n/dev/sdb1 {parent_content.as_posix()} ext4 rw,relatime 0 0\n",
        encoding="utf-8",
    )
    r_ext4_parent = sup.validate_drive_mount(
        persist_dir, allow_unmounted_for_tests=False, mount_root=mount_root, mounts_path=mounts_file
    )
    assert r_ext4_parent["passed"] is False

    # 2. Non-root xfs mounted on parent /content MUST be rejected.
    mounts_file.write_text(
        f"/dev/sda1 / ext4 rw 0 0\n/dev/nvme0n1 {parent_content.as_posix()} xfs rw,relatime 0 0\n",
        encoding="utf-8",
    )
    r_xfs_parent = sup.validate_drive_mount(
        persist_dir, allow_unmounted_for_tests=False, mount_root=mount_root, mounts_path=mounts_file
    )
    assert r_xfs_parent["passed"] is False

    # 3. Local ext4 mounted directly at /content/drive MUST be rejected.
    mounts_file.write_text(
        f"/dev/sda1 / ext4 rw 0 0\n/dev/sdb1 {mount_root.as_posix()} ext4 rw 0 0\n",
        encoding="utf-8",
    )
    r_ext4_root = sup.validate_drive_mount(
        persist_dir, allow_unmounted_for_tests=False, mount_root=mount_root, mounts_path=mounts_file
    )
    assert r_ext4_root["passed"] is False

    # 4. Real fuse.drive shadowed by tmpfs submount under MyDrive MUST be rejected.
    mounts_file.write_text(
        f"/dev/sda1 / ext4 rw 0 0\n"
        f"drive {mount_root.as_posix()} fuse.drive rw,nosuid,nodev 0 0\n"
        f"tmpfs {(mount_root / 'MyDrive').as_posix()} tmpfs rw 0 0\n",
        encoding="utf-8",
    )
    r_shadowed = sup.validate_drive_mount(
        persist_dir, allow_unmounted_for_tests=False, mount_root=mount_root, mounts_path=mounts_file
    )
    assert r_shadowed["passed"] is False

    # 5. Valid Colab table with /content ext4 + /content/drive fuse.drive MUST pass.
    mounts_file.write_text(
        f"/dev/sda1 / ext4 rw 0 0\n"
        f"/dev/sdb1 {parent_content.as_posix()} ext4 rw,relatime 0 0\n"
        f"drive {mount_root.as_posix()} fuse.drive rw,nosuid,nodev,relatime 0 0\n",
        encoding="utf-8",
    )
    r_valid = sup.validate_drive_mount(
        persist_dir, allow_unmounted_for_tests=False, mount_root=mount_root, mounts_path=mounts_file
    )
    assert r_valid["passed"] is True
    assert r_valid["mount"]["fstype"] == "fuse.drive"


def test_leaf_model_cache_staging_and_subprocess_cwd_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify <cwd>/models staging, no overwrite on mismatch, fast fail on missing cache, and runner cwd."""
    work_root = tmp_path / "ws_run"
    config, _stems, cfg_path = _setup_workspace(work_root)

    # Move symptom weights to models_verified/ so models/<name> does NOT yet exist.
    verified_dir = work_root / "models_verified"
    verified_dir.mkdir(parents=True)
    for key in ("symptoms_seg", "symptoms_det"):
        orig_p = Path(config["leaf_toolkit_weights"][key]["path"])
        moved_p = verified_dir / orig_p.name
        orig_p.replace(moved_p)
        config["leaf_toolkit_weights"][key]["path"] = str(moved_p)
    cfg_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    # Runner exercising real k3.run_leaf_symptom_models + cwd-relative `models/<filename>` lookup.
    cwd_record_file = tmp_path / "observed_cwd.txt"
    runner_script = tmp_path / "leaf_cwd_runner.py"
    base_fake = _write_fake_runner(tmp_path / "base_fake.py").read_text(encoding="utf-8")
    patch_block = textwrap.dedent(f"""\
        def _patched_make_execs(cfg):
            execs = make_execs(cfg)
            def _cwd_checked_s04(*, output_root, target_leaf_uid, config):
                Path({str(cwd_record_file)!r}).write_text(os.getcwd(), encoding="utf-8")
                class _FakePred:
                    def __init__(self, **kw):
                        self.symptoms_det_params = dict(kw["symptoms_det_params"])
                        self.symptoms_seg_params = dict(kw["symptoms_seg_params"])
                class _FakeBaseLeafModel:
                    fname = ""
                    def __init__(self, **kw):
                        self.export_dir = Path(kw["export_pattern_pred"])
                        p = Path("models") / self.fname  # mirrors pinned leaf-toolkit download_file(..., root='models')
                        if not p.is_file():
                            raise RuntimeError(f"Unverified download attempted; missing cwd cache: {{p.resolve()}}")
                        self.model_path = str(p.resolve())
                    def predict(self, crop_dir):
                        self.export_dir.mkdir(parents=True, exist_ok=True)
                        manifest = json.loads(Path(cfg["raw_manifest_path"]).read_text(encoding="utf-8"))
                        for item in manifest["files"]:
                            st = Path(item["filename"]).stem
                            (self.export_dir / f"{{st}}.png").write_bytes(_png(8192, 2048))
                class _FakeDet(_FakeBaseLeafModel):
                    fname = Path(config["leaf_toolkit_weights"]["symptoms_det"]["path"]).name
                class _FakeSeg(_FakeBaseLeafModel):
                    fname = Path(config["leaf_toolkit_weights"]["symptoms_seg"]["path"]).name
                leaf_w = config["leaf_toolkit_weights"]
                return k3.run_leaf_symptom_models(
                    crop_dir=output_root / target_leaf_uid / "crop",
                    pred_dir=output_root / target_leaf_uid / "predictions",
                    seg_spec=leaf_w["symptoms_seg"],
                    det_spec=leaf_w["symptoms_det"],
                    predictor_cls=_FakePred,
                    symptoms_det_cls=_FakeDet,
                    symptoms_seg_cls=_FakeSeg,
                )
            execs["04_predict"] = _cwd_checked_s04
            return execs
    """)
    runner_script.write_text(
        base_fake.replace(
            "stage_executors=make_execs(cfg)",
            "stage_executors=_patched_make_execs(cfg)",
        ).replace("p = argparse.ArgumentParser()", patch_block + "\np = argparse.ArgumentParser()"),
        encoding="utf-8",
    )

    persist_dir = tmp_path / "fake_drive"

    # 1. Missing work_root/models/ symptom cache MUST fail before preflight or Drive run dir creation.
    res_missing = sup.run_supervised(
        config_path=cfg_path,
        persist_dir=persist_dir,
        run_id="20261207T000030Z",
        runner_path=runner_script,
        working_dir=work_root,
        allow_non_linux=True,
        skip_git_commit_check=True,
        allow_unmounted_for_tests=True,
    )
    assert res_missing["status"] == "FAILED"
    assert res_missing["phase"] == "leaf_model_cache_guard"
    assert res_missing["exit_code"] == 1
    assert not (persist_dir / "runs" / "20261207T000030Z").exists()

    # 2. Pre-existing mismatched file in models/ must NOT be overwritten by stage_leaf_model_cache.
    bad_cached = work_root / "models" / Path(config["leaf_toolkit_weights"]["symptoms_seg"]["path"]).name
    bad_cached.write_bytes(b"corrupt-seg-cache")
    with pytest.raises(ValueError, match="Byte mismatch"):
        sup.stage_leaf_model_cache(work_root / "models", config["leaf_toolkit_weights"])
    assert bad_cached.read_bytes() == b"corrupt-seg-cache"
    bad_cached.unlink()

    # 3. Clean stage_leaf_model_cache + caller in unrelated cwd still binds subprocess cwd to work_root.
    staged = sup.stage_leaf_model_cache(work_root / "models", config["leaf_toolkit_weights"])
    for task in ("symptoms_seg", "symptoms_det"):
        if staged["models"][task]["link_mode"] == "copy":
            config["leaf_toolkit_weights"][task]["path"] = staged["models"][task]["cache_path"]
    config["telemetry_dir"] = str(work_root / "telemetry_ok")
    config["output_root"] = str(work_root / "Output_ok")
    cfg_ok_path = work_root / "config_ok.json"
    cfg_ok_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    unrelated_caller = tmp_path / "unrelated_caller"
    unrelated_caller.mkdir()
    monkeypatch.chdir(unrelated_caller)

    res_ok = sup.run_supervised(
        config_path=cfg_ok_path,
        persist_dir=persist_dir,
        run_id="20261207T000031Z",
        runner_path=runner_script,
        working_dir=work_root,
        sync_interval_sec=0.05,
        allow_non_linux=True,
        skip_git_commit_check=True,
        allow_unmounted_for_tests=True,
    )
    assert res_ok["status"] == "COMPLETE"
    assert res_ok["complete"] is True
    assert Path(cwd_record_file.read_text(encoding="utf-8")).resolve() == work_root.resolve()
    run_rep = json.loads((persist_dir / "runs" / "20261207T000031Z" / "telemetry" / "run_report.json").read_text(encoding="utf-8"))
    s04 = [s for s in run_rep["stages"] if s["stage"] == "04_predict"][0]
    binding = s04["effective_kwargs"]["loaded_model_binding"]
    assert binding["symptoms_det"]["same_path"] is True
    assert binding["symptoms_seg"]["same_path"] is True
    assert binding["symptoms_det"]["sha256"] == config["leaf_toolkit_weights"]["symptoms_det"]["sha256"]
    assert binding["symptoms_seg"]["sha256"] == config["leaf_toolkit_weights"]["symptoms_seg"]["sha256"]


def test_supervisor_stage06_retry_reuses_verified_outputs_preserves_source_and_validates_all(
    tmp_path: Path,
) -> None:
    """Retry ONLY 06_track from failed source run in fresh run/Output dirs, keeping source untouched and validating all stages."""
    ws = tmp_path / "shared_ws"
    config, stems, cfg_src_path = _setup_workspace(ws)
    persist_dir = tmp_path / "fake_drive"

    # 1. Simulate the failed Colab run where Stages 01/03/04/05 PASS and 06_track fails on np.in1d.
    src_run_id = "20261207T112325Z"
    fail_runner = _write_fake_runner(tmp_path / "fake_fail_06.py", fail_stage_06=True)
    res_src = sup.run_supervised(
        config_path=cfg_src_path,
        persist_dir=persist_dir,
        run_id=src_run_id,
        runner_path=fail_runner,
        working_dir=ws,
        sync_interval_sec=0.05,
        allow_non_linux=True,
        skip_git_commit_check=True,
        allow_unmounted_for_tests=True,
    )
    assert res_src["status"] == "FAILED"
    assert res_src["completed_stages"] == ["01_detect", "03_align_img", "04_predict", "05_align_msk"]
    assert res_src["failed_stage"] == "06_track"

    source_run_dir = persist_dir / "runs" / src_run_id
    src_snapshot_before = _snapshot_tree_digests(source_run_dir)

    # 2. Configure fresh retry Output + telemetry directories sharing only verified inputs/models.
    retry_cfg = json.loads(json.dumps(config))
    retry_cfg["output_root"] = str(ws / "Output_retry06")
    retry_cfg["telemetry_dir"] = str(ws / "telemetry_retry06")
    cfg_retry_path = ws / "config_retry06.json"
    cfg_retry_path.write_text(json.dumps(retry_cfg, indent=2) + "\n", encoding="utf-8")

    startup_dir = tmp_path / "retry_startup"
    startup_dir.mkdir()
    (startup_dir / "source_provenance.json").write_text('{"execution_mode": "retry"}\n', encoding="utf-8")

    retry_runner = _write_fake_runner(tmp_path / "fake_retry_ok.py", fail_stage_06=False)
    retry_run_id = "20261207T120000Z_retry06"
    res_retry = sup.run_supervised(
        config_path=cfg_retry_path,
        persist_dir=persist_dir,
        run_id=retry_run_id,
        runner_path=retry_runner,
        working_dir=ws,
        startup_dir=startup_dir,
        retry_stage06_from_run_dir=source_run_dir,
        sync_interval_sec=0.05,
        allow_non_linux=True,
        skip_git_commit_check=True,
        allow_unmounted_for_tests=True,
    )
    assert res_retry["status"] == "COMPLETE"
    assert res_retry["complete"] is True
    assert res_retry["is_partial"] is False
    assert res_retry["exit_code"] == 0
    assert res_retry["execution_mode"] == "stage_06_track_retry_from_verified_prior_outputs"
    assert res_retry["is_end_to_end_fresh_run"] is False
    assert res_retry["source_run_id"] == src_run_id

    # Source run directory on Drive MUST remain 100% byte-identical.
    assert _snapshot_tree_digests(source_run_dir) == src_snapshot_before

    persist_retry = persist_dir / "runs" / retry_run_id
    run_rep = json.loads((persist_retry / "telemetry" / "run_report.json").read_text(encoding="utf-8"))
    assert run_rep["execution_mode"] == "stage_06_track_retry_from_verified_prior_outputs"
    assert run_rep["is_end_to_end_fresh_run"] is False
    assert run_rep["reused_stages"] == ["01_detect", "03_align_img", "04_predict", "05_align_msk"]
    assert run_rep["executed_stages"] == ["06_track"]
    assert [s["status"] for s in run_rep["stages"]] == [
        "REUSED_FROM_PRIOR_RUN",
        "REUSED_FROM_PRIOR_RUN",
        "REUSED_FROM_PRIOR_RUN",
        "REUSED_FROM_PRIOR_RUN",
        "PASS",
    ]
    assert run_rep["stages"][4]["effective_kwargs"]["numpy_in1d_compat_added"] is True

    prov = json.loads((persist_retry / "retry_provenance.json").read_text(encoding="utf-8"))
    assert prov["source_run_id"] == src_run_id
    assert prov["validate_passed"] is True
    assert prov["numpy_in1d_compat"]["numpy_in1d_compat_added"] is True
    assert prov["select_roi_compat"]["select_roi_compat_applied"] is True
    assert prov["select_roi_compat"]["empty_img_dtype"] == "int16"

    val_rep = json.loads((persist_retry / "telemetry" / "validation_report.json").read_text(encoding="utf-8"))
    assert val_rep["passed"] is True
    assert all(val_rep["stage_checks"][s]["passed"] is True for s in k3.STAGE_ORDER_2023)

    ev_chk = json.loads((persist_retry / "evidence_checksums.json").read_text(encoding="utf-8"))
    assert ev_chk["passed"] is True
    ev_paths = {item["relative_path"] for item in ev_chk["files"]}
    assert "retry_provenance.json" in ev_paths
    assert "telemetry/retry_provenance.json" in ev_paths
    assert f"Output/ts/ESWW0070020_1/leaf_data/{stems[0]}.txt" in ev_paths
    assert f"Output/ESWW0070020_1/mask_aligned/piecewise/{stems[0]}.png" in ev_paths


def test_supervisor_stage06_retry_rejects_tampered_source_and_preserves_clean_output_guard(
    tmp_path: Path,
) -> None:
    """Retry NEVER weakens clean Output guard or collision guard and rejects tampered source runs/models/outputs."""
    ws = tmp_path / "guard_ws"
    config, stems, cfg_src_path = _setup_workspace(ws)
    persist_dir = tmp_path / "fake_drive"
    src_run_id = "20261207T112325Z"

    fail_runner = _write_fake_runner(tmp_path / "fake_guard_fail06.py", fail_stage_06=True)
    res_src = sup.run_supervised(
        config_path=cfg_src_path,
        persist_dir=persist_dir,
        run_id=src_run_id,
        runner_path=fail_runner,
        working_dir=ws,
        sync_interval_sec=0.05,
        allow_non_linux=True,
        skip_git_commit_check=True,
        allow_unmounted_for_tests=True,
    )
    assert res_src["status"] == "FAILED"
    source_run_dir = persist_dir / "runs" / src_run_id
    src_before = _snapshot_tree_digests(source_run_dir)

    ok_runner = _write_fake_runner(tmp_path / "fake_guard_ok.py", fail_stage_06=False)

    # 1. Reusing source run_id MUST be rejected before touching anything.
    retry_cfg = json.loads(json.dumps(config))
    retry_cfg["output_root"] = str(ws / "Output_r1")
    retry_cfg["telemetry_dir"] = str(ws / "telemetry_r1")
    cfg_r1 = ws / "config_r1.json"
    cfg_r1.write_text(json.dumps(retry_cfg, indent=2) + "\n", encoding="utf-8")
    res_same_id = sup.run_supervised(
        config_path=cfg_r1,
        persist_dir=persist_dir,
        run_id=src_run_id,
        runner_path=ok_runner,
        working_dir=ws,
        retry_stage06_from_run_dir=source_run_dir,
        allow_non_linux=True,
        skip_git_commit_check=True,
        allow_unmounted_for_tests=True,
    )
    assert res_same_id["status"] == "FAILED"
    assert res_same_id["phase"] == "pre_write_collision_guard"
    assert _snapshot_tree_digests(source_run_dir) == src_before

    # 2. Pre-existing non-empty output_root MUST still be rejected by preflight check_output_root_clean.
    stale_out = ws / "Output_r_stale"
    (stale_out / "old_dir").mkdir(parents=True)
    (stale_out / "old_dir" / "leftover.txt").write_text("stale\n", encoding="utf-8")
    stale_cfg = json.loads(json.dumps(config))
    stale_cfg["output_root"] = str(stale_out)
    stale_cfg["telemetry_dir"] = str(ws / "telemetry_r_stale")
    rep_stale = k3.run_stage_06_retry(
        stale_cfg,
        source_run_dir=source_run_dir,
        allow_non_linux=True,
        check_git_commit=False,
    )
    assert rep_stale["passed"] is False
    assert rep_stale["aborted_at"] == "preflight"
    assert rep_stale["preflight"]["output_root_clean"]["passed"] is False

    # 3. Tampered model hash in source_run/config.json MUST reject before copying any files.
    tamper_cfg_copy = tmp_path / "tampered_model_src_run"
    for rel, raw in src_before.items():
        p = tamper_cfg_copy / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(raw)
    bad_src_cfg = json.loads((tamper_cfg_copy / "config.json").read_text(encoding="utf-8"))
    bad_src_cfg["leaf_toolkit_weights"]["symptoms_det"]["sha256"] = "0" * 64
    (tamper_cfg_copy / "config.json").write_text(json.dumps(bad_src_cfg, indent=2), encoding="utf-8")

    retry_cfg2 = json.loads(json.dumps(config))
    retry_cfg2["output_root"] = str(ws / "Output_r2")
    retry_cfg2["telemetry_dir"] = str(ws / "telemetry_r2")
    cfg_r2 = ws / "config_r2.json"
    cfg_r2.write_text(json.dumps(retry_cfg2, indent=2) + "\n", encoding="utf-8")
    res_bad_model = sup.run_supervised(
        config_path=cfg_r2,
        persist_dir=persist_dir,
        run_id="20261207T120001Z_badmodel",
        runner_path=ok_runner,
        working_dir=ws,
        retry_stage06_from_run_dir=tamper_cfg_copy,
        allow_non_linux=True,
        skip_git_commit_check=True,
        allow_unmounted_for_tests=True,
    )
    assert res_bad_model["status"] == "FAILED"
    assert res_bad_model["complete"] is False
    assert res_bad_model["exit_code"] == 1
    assert not (ws / "Output_r2" / "ts").exists()

    # 4. Tampered prerequisite aligned mask in source_run/Output MUST reject against inventory & Stage 05 check.
    tamper_mask_copy = tmp_path / "tampered_mask_src_run"
    for rel, raw in src_before.items():
        p = tamper_mask_copy / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(raw)
    mask_target = tamper_mask_copy / f"Output/ESWW0070020_1/mask_aligned/piecewise/{stems[0]}.png"
    mask_target.write_bytes(b"corrupt-png-bytes")

    retry_cfg3 = json.loads(json.dumps(config))
    retry_cfg3["output_root"] = str(ws / "Output_r3")
    retry_cfg3["telemetry_dir"] = str(ws / "telemetry_r3")
    cfg_r3 = ws / "config_r3.json"
    cfg_r3.write_text(json.dumps(retry_cfg3, indent=2) + "\n", encoding="utf-8")
    res_bad_mask = sup.run_supervised(
        config_path=cfg_r3,
        persist_dir=persist_dir,
        run_id="20261207T120002Z_badmask",
        runner_path=ok_runner,
        working_dir=ws,
        retry_stage06_from_run_dir=tamper_mask_copy,
        allow_non_linux=True,
        skip_git_commit_check=True,
        allow_unmounted_for_tests=True,
    )
    assert res_bad_mask["status"] == "FAILED"
    assert res_bad_mask["complete"] is False
    assert res_bad_mask["exit_code"] == 1

    # 5. Failed retry run (partial tracking outputs like 20261207T131525Z_retry06) MUST NOT be chained as source.
    retry_cfg_partial = json.loads(json.dumps(config))
    retry_cfg_partial["output_root"] = str(ws / "Output_r4_fail")
    retry_cfg_partial["telemetry_dir"] = str(ws / "telemetry_r4_fail")
    cfg_r4 = ws / "config_r4.json"
    cfg_r4.write_text(json.dumps(retry_cfg_partial, indent=2) + "\n", encoding="utf-8")
    res_failed_retry = sup.run_supervised(
        config_path=cfg_r4,
        persist_dir=persist_dir,
        run_id="20261207T131525Z_retry06",
        runner_path=fail_runner,
        working_dir=ws,
        retry_stage06_from_run_dir=source_run_dir,
        allow_non_linux=True,
        skip_git_commit_check=True,
        allow_unmounted_for_tests=True,
    )
    assert res_failed_retry["status"] == "FAILED"

    retry_cfg_chain = json.loads(json.dumps(config))
    retry_cfg_chain["output_root"] = str(ws / "Output_r5_chain")
    retry_cfg_chain["telemetry_dir"] = str(ws / "telemetry_r5_chain")
    cfg_r5 = ws / "config_r5.json"
    cfg_r5.write_text(json.dumps(retry_cfg_chain, indent=2) + "\n", encoding="utf-8")
    res_chain = sup.run_supervised(
        config_path=cfg_r5,
        persist_dir=persist_dir,
        run_id="20261207T140000Z_chain_attempt",
        runner_path=ok_runner,
        working_dir=ws,
        retry_stage06_from_run_dir=persist_dir / "runs" / "20261207T131525Z_retry06",
        allow_non_linux=True,
        skip_git_commit_check=True,
        allow_unmounted_for_tests=True,
    )
    assert res_chain["status"] == "FAILED"
    assert res_chain["complete"] is False
    chain_rep = json.loads((persist_dir / "runs" / "20261207T140000Z_chain_attempt" / "telemetry" / "run_report.json").read_text(encoding="utf-8"))
    assert chain_rep["aborted_at"] == "source_run_verification"
    assert any("retry run" in err for err in chain_rep["source_run_verification"]["errors"])


