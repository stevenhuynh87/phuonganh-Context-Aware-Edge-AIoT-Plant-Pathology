"""Offline wiring checks for explicit corrected-crop full runs."""
import json
import ast
import hashlib
from pathlib import Path
import sys
import subprocess
from types import ModuleType
from contextlib import nullcontext

from _k3_test_env import ensure_k3_syspath

ensure_k3_syspath()
import k3_one_sequence as k3
import k3_crop_coordinates as coordinates
from test_k3_one_sequence import _setup_valid_workspace, _make_happy_executors


def test_stage03_recrops_only_after_alignment_and_records_deviation(tmp_path, monkeypatch):
    events = []
    uid = "ESWW0070020_1"
    class Aligner:
        def __init__(self, **kwargs):
            pass
        def prepare_workspace(self):
            pass
        def get_series(self):
            return [["labels"]], [[f"20230601_155601_{uid}.JPG"]]
        def process_series(self, work_queue, result_queue):
            events.append("aligned")
    module = ModuleType("Processors.RoiAligner")
    module.RoiAligner = Aligner
    monkeypatch.setitem(sys.modules, "Processors.RoiAligner", module)
    monkeypatch.setattr(k3, "_ensure_toolkit_on_syspath", lambda path: None)
    monkeypatch.setattr(k3, "_sift_api_compat", lambda path: nullcontext({"sift_api_compat_applied": False}))
    def regenerate(raw_dir, seq_dir):
        assert events == ["aligned"]
        assert raw_dir == tmp_path / "raw"
        assert seq_dir == tmp_path / "Output" / uid
        events.append("recropped")
        return {"mode": "original_roi_v1", "frames": 1}
    monkeypatch.setattr(coordinates, "regenerate_inference_crops", regenerate)
    report = k3._exec_stage_03_align_img(toolkit_dir=tmp_path, labels_dir=tmp_path / "labels",
                                      staged_raw_dir=tmp_path / "raw", output_root=tmp_path / "Output",
                                      correct_crop_coordinates=True)
    assert events == ["aligned", "recropped"]
    assert report["effective_kwargs"]["crop_coordinate_correction"]["frames"] == 1
    assert "not an exact reproduction" in report["deviation"]


def test_stage05_calls_origin_adapter_with_matching_frame_names(tmp_path, monkeypatch):
    uid, stem = "ESWW0070020_1", "20230601_155601_ESWW0070020_1"
    for folder, suffix in [("result/piecewise", ".JPG"), ("predictions/symptoms_seg/pred", ".png"), ("predictions/symptoms_det/pred", ".png")]:
        directory = tmp_path / uid / folder
        directory.mkdir(parents=True)
        (directory / (stem + suffix)).touch()
    calls = []
    monkeypatch.setattr(k3, "_ensure_toolkit_on_syspath", lambda path: None)
    monkeypatch.setattr(coordinates, "corrected_transform_mask", lambda **kwargs: calls.append(kwargs))
    report = k3._exec_stage_05_align_msk(toolkit_dir=tmp_path / "toolkit", output_root=tmp_path,
                                      target_leaf_uid=uid, correct_crop_coordinates=True)
    assert len(calls) == 1
    assert Path(calls[0]["path_to_seg_mask"]).stem == Path(calls[0]["path_to_det_mask"]).stem == stem
    assert calls[0]["toolkit_dir"] == tmp_path / "toolkit"
    assert calls[0]["n_classes"] == 6 and calls[0]["kpt_cls"] == (5, 6)
    assert report["effective_kwargs"]["crop_coordinate_mode"] == "original_roi_v1"


def test_corrected_mode_requires_metadata_and_records_execution_mode(tmp_path, monkeypatch):
    config, stems = _setup_valid_workspace(tmp_path)
    config["crop_coordinate_mode"] = "original_roi_v1"
    monkeypatch.setattr(coordinates, "validate_crop_metadata", lambda seq, names, **kwargs: {"passed": True, "errors": [], "checked_stems": names})
    result = k3.run_pipeline(config, allow_non_linux=True, check_git_commit=False,
                             stage_executors=_make_happy_executors(config["target_leaf_uid"], stems))
    assert result["passed"]
    assert result["execution_mode"] == "end_to_end_2023_corrected_crop"
    assert result["is_end_to_end_fresh_run"] is True
    assert "crop_adapter" in result["code_hashes"]
    validation = k3.run_validate(config)
    assert validation["passed"]
    assert validation["stage_checks"]["03_align_img"]["crop_coordinate_check"]["checked_stems"] == stems
    monkeypatch.setattr(coordinates, "validate_crop_metadata", lambda seq, names, **kwargs: {"passed": False, "errors": ["Crop metadata mismatch"]})
    validation = k3.run_validate(config)
    assert validation["passed"] is False
    assert "Crop metadata mismatch" in validation["stage_checks"]["03_align_img"]["errors"]


def test_unknown_coordinate_mode_is_not_silently_legacy(tmp_path):
    config, _ = _setup_valid_workspace(tmp_path)
    config["crop_coordinate_mode"] = "original_ro1_typo"
    assert any("crop_coordinate_mode" in error for error in k3.validate_config(config))


def test_corrected_notebook_checks_all_companion_versions_and_runs_fresh():
    root = Path(__file__).resolve().parents[1]
    notebook = json.loads((root / "S01_K3_CorrectedCrop_20261208.ipynb").read_text(encoding="utf-8"))
    sources = ["".join(cell["source"]) for cell in notebook["cells"]]
    checks = None
    for node in ast.walk(ast.parse(sources[2])):
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "APPROVED_SCRIPT_HASHES" for target in node.targets):
            checks = ast.literal_eval(node.value)
    assert set(checks) == {"k3_one_sequence.py", "k3_supervisor.py", "k3_crop_coordinates.py", "colab_probe.py", "eth_raw_metadata.json"}
    for filename, expected in checks.items():
        assert hashlib.sha256((root / filename).read_bytes()).hexdigest() == expected, filename
    assert "original_roi_v1" in sources[5]
    assert "--retry-stage06" not in sources[6]
    assert "_cropfix" in sources[2]
    assert "ALLOW_CPU_HEAVY_RUN = False" in sources[2]
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            assert cell["execution_count"] is None and cell["outputs"] == []


def test_corrected_notebook_summary_handles_failure_without_final_reports(tmp_path, capsys):
    root = Path(__file__).resolve().parents[1]
    notebook = json.loads((root / "S01_K3_CorrectedCrop_20261208.ipynb").read_text(encoding="utf-8"))
    run = tmp_path / "runs/new_cropfix"
    (run / "telemetry").mkdir(parents=True)
    (run / "checkpoint_status.json").write_text(json.dumps({"status": "FAILED", "complete": False, "is_partial": True}))
    (run / "telemetry/run_report.json").write_text(json.dumps({"execution_mode": "end_to_end_2023_corrected_crop", "stages": [{"stage": "06_track", "status": "FAIL", "error_message": "test failure"}]}))
    exec(compile("".join(notebook["cells"][7]["source"]), "summary", "exec"), {"PERSIST_DIR": tmp_path, "RUN_TAG": "new_cropfix", "json": json})
    output = capsys.readouterr().out
    assert "Status: FAILED" in output and "test failure" in output
    assert "Not created: telemetry/validation_report.json" in output


def test_notebook_imports_do_not_create_author_bytecode(tmp_path):
    root = Path(__file__).resolve().parents[1]
    notebook = json.loads((root / "S01_K3_CorrectedCrop_20261208.ipynb").read_text(encoding="utf-8"))
    # Exercise the actual notebook setting in a child that was NOT launched -B.
    source = "".join(notebook["cells"][1]["source"])
    setting = next(node for node in ast.parse(source).body if isinstance(node, ast.Assign)
                   and any(isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name)
                           and t.value.id == "sys" and t.attr == "dont_write_bytecode" for t in node.targets))
    code = ast.unparse(setting)
    assert ast.literal_eval(setting.value) is True
    module = tmp_path / "author_probe.py"
    module.write_text("value = 7\n")
    script = "import sys; " + code + "; sys.path.insert(0, " + repr(str(tmp_path)) + "); import author_probe; assert author_probe.value == 7"
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert not (tmp_path / "__pycache__").exists()
    probe_cell = "".join(notebook["cells"][4]["source"])
    assert probe_cell.index("sys.dont_write_bytecode = True") < probe_cell.index("import numpy")
    assert "post_probe_checkout" in probe_cell
