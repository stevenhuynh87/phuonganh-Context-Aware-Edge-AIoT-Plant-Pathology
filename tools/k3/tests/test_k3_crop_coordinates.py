"""Synthetic correction tests; no ETH images, models or real OpenCV execution."""
import hashlib
import json
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from _k3_test_env import ensure_k3_syspath, import_pil_image, resolve_pinned_toolkit_dir

ensure_k3_syspath()
import k3_crop_coordinates as crop


BOX = [[2445, 43], [3258, 43], [3258, 5028], [2445, 5028]]
ROTATION = [[0.008617749458813084, -0.9999628665076844, 6792.600249515695],
            [0.9999628665076844, 0.008617749458813084, -1387.3915927369526]]
STEM = "20230601_155601_ESWW0070020_1"


def geometry(box=None, rotation=None):
    return {"bounding_box": BOX if box is None else box,
            "rotation_matrix": ROTATION if rotation is None else rotation}


def prepare(tmp_path):
    Image = import_pil_image()
    raw = tmp_path / "raw"
    seq = tmp_path / "Output_new/ESWW0070020_1"
    raw.mkdir()
    for directory in ["crop", "roi", "result/piecewise", "predictions/symptoms_seg/pred", "predictions/symptoms_det/pred"]:
        (seq / directory).mkdir(parents=True)
    Image.new("RGB", (8192, 5464), (120, 80, 40)).save(raw / f"{STEM}.JPG")
    Image.new("RGB", (8192, 2048), (0, 0, 0)).save(seq / "crop" / f"{STEM}.JPG")
    Image.new("RGB", (10, 20)).save(seq / "result/piecewise" / f"{STEM}.JPG")
    (seq / "roi" / f"{STEM}.json").write_text(json.dumps(geometry()))
    return raw, seq


def fake_cv2():
    Image = import_pil_image()
    def write(path, array):
        Image.fromarray(array[:, :, ::-1]).save(path)
        return True
    return SimpleNamespace(COLOR_RGB2BGR=1, cvtColor=lambda a, _: a[:, :, ::-1], imwrite=write)


def test_inverse_coordinate_crop_fully_covers_real_supplied_geometry():
    result = crop.derive_crop_geometry(geometry())
    assert result["crop_y_start"] == 2950
    assert result["crop_y_end"] == 4998
    assert result["author_crop_y_start"] == 1511
    assert result["full_roi_covered"]
    points = np.asarray(result["roi_original"])
    assert points[:, 1].min() >= result["crop_y_start"]
    assert points[:, 1].max() <= result["crop_y_end"]


@pytest.mark.parametrize("low,high,start", [(0, 100, 0), (5300, 5464, 3416), (1000, 3048, 1000)])
def test_crop_clamps_or_fits_without_resizing(low, high, start):
    result = crop.derive_crop_geometry(geometry([[100, low], [500, low], [500, high], [100, high]], [[1, 0, 0], [0, 1, 0]]))
    assert result["crop_y_start"] == start
    assert result["crop_height"] == 2048
    assert result["full_roi_covered"]


@pytest.mark.parametrize("box,error", [
    ([[0, 0], [100, 0], [100, 3000], [0, 3000]], "exceeds"),
    ([[-10, 0], [100, 0], [100, 100], [-10, 100]], "outside"),
    ([[0, 5400], [100, 5400], [100, 5500], [0, 5500]], "outside"),
])
def test_invalid_roi_is_rejected(box, error):
    with pytest.raises(ValueError, match=error):
        crop.derive_crop_geometry(geometry(box, [[1, 0, 0], [0, 1, 0]]))


def test_crop_regeneration_records_hashes_and_preserves_raw_roi(tmp_path):
    Image = import_pil_image()
    raw, seq = prepare(tmp_path)
    before_raw = crop.sha256(raw / f"{STEM}.JPG")
    before_roi = crop.sha256(seq / "roi" / f"{STEM}.json")
    original = crop.sha256(seq / "crop" / f"{STEM}.JPG")
    result = crop.regenerate_inference_crops(raw, seq, cv2_module=fake_cv2())
    assert result["frame_count"] == 1
    record = crop.validate_crop_sidecar(seq, STEM)
    assert record["original_generated_crop_sha256"] == original
    assert record["crop_sha256"] != original
    assert record["raw_sha256"] == before_raw == crop.sha256(raw / f"{STEM}.JPG")
    assert record["roi_sha256"] == before_roi == crop.sha256(seq / "roi" / f"{STEM}.json")
    assert crop.validate_crop_metadata(seq, [STEM])["passed"]
    assert not crop.validate_crop_metadata(seq, [STEM, "missing"])["passed"]
    with pytest.raises(ValueError, match="already exists"):
        crop.regenerate_inference_crops(raw, seq, cv2_module=fake_cv2())
    Image.new("RGB", (8192, 2048), "red").save(seq / "crop" / f"{STEM}.JPG")
    with pytest.raises(ValueError, match="checksum"):
        crop.validate_crop_sidecar(seq, STEM)


def test_persisted_source_run_rejected_without_writes(tmp_path):
    import_pil_image()
    seq = tmp_path / "runs/old/Output/leaf"
    seq.mkdir(parents=True)
    with pytest.raises(ValueError, match="persisted source"):
        crop.regenerate_inference_crops(tmp_path, seq)
    assert not (seq / "crop_metadata").exists()


def test_mask_adapter_embeds_predictions_at_recorded_origin(tmp_path, monkeypatch):
    Image = import_pil_image()
    pinned = resolve_pinned_toolkit_dir("Processors/MaskAligner.py")
    raw, seq = prepare(tmp_path)
    crop.regenerate_inference_crops(raw, seq, cv2_module=fake_cv2())
    seg = Image.new("L", (8192, 2048), 0)
    seg.putpixel((100, 0), 1)
    seg_path = seq / "predictions/symptoms_seg/pred" / f"{STEM}.png"
    det_path = seq / "predictions/symptoms_det/pred" / f"{STEM}.png"
    seg.save(seg_path)
    Image.new("L", seg.size, 0).save(det_path)
    import os
    module = ModuleType("Processors.MaskAligner")
    module.__file__ = str(pinned / "Processors/MaskAligner.py")
    observed = {}
    def warp(array, rotation, shape):
        observed["nonzero_y"] = np.where(array != 0)[0].tolist()
        return array
    module.Image, module.np, module.cv2 = Image, np, SimpleNamespace(warpAffine=warp)
    module.Path, module.os, module.json = Path, os, json
    module.base_utils = SimpleNamespace(remove_points_from_mask=lambda mask, classes: mask)
    module.imageio = SimpleNamespace(imwrite=lambda path, array: observed.update(saved_shape=array.shape))
    package = ModuleType("Processors")
    package.MaskAligner = module
    monkeypatch.setitem(sys.modules, "Processors", package)
    monkeypatch.setitem(sys.modules, "Processors.MaskAligner", module)
    original_hash = crop.sha256(pinned / "Processors/MaskAligner.py")
    crop.corrected_transform_mask(toolkit_dir=pinned, base_dir=seq.parent, path_to_seg_mask=seg_path, path_to_det_mask=det_path)
    assert observed["nonzero_y"] == [2950]
    assert observed["saved_shape"] == (4985, 813)
    assert crop.sha256(pinned / "Processors/MaskAligner.py") == original_hash
    assert not hasattr(module, "_recorded_crop_middle")
    with pytest.raises(ValueError, match="verified pinned"):
        crop._build_mask_adapter(module, "def transform_mask(): pass\n")


def test_sidecar_tampered_origin_cannot_drive_embedding(tmp_path):
    raw, seq = prepare(tmp_path)
    crop.regenerate_inference_crops(raw, seq, cv2_module=fake_cv2())
    path = seq / "crop_metadata" / f"{STEM}.json"
    record = json.loads(path.read_text())
    record["crop_y_start"] = 1511
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="geometry mismatch"):
        crop.validate_crop_sidecar(seq, STEM)


def test_zero_area_roi_cannot_be_accepted_as_covered():
    with pytest.raises(ValueError, match="zero area"):
        crop.derive_crop_geometry(geometry([[100, 100], [200, 100], [200, 100], [100, 100]], [[1, 0, 0], [0, 1, 0]]))


def test_recorded_raw_hash_is_crosschecked_against_manifest(tmp_path):
    raw, seq = prepare(tmp_path)
    crop.regenerate_inference_crops(raw, seq, cv2_module=fake_cv2())
    expected = {STEM: crop.sha256(raw / f"{STEM}.JPG")}
    assert crop.validate_crop_metadata(seq, [STEM], expected_raw_hashes=expected)["passed"]
    path = seq / "crop_metadata" / f"{STEM}.json"
    record = json.loads(path.read_text())
    record["raw_sha256"] = "0" * 64
    path.write_text(json.dumps(record))
    result = crop.validate_crop_metadata(seq, [STEM], expected_raw_hashes=expected)
    assert not result["passed"]
    assert "verified manifest" in result["errors"][0]


def test_mask_adapter_refuses_writing_inside_persisted_runs(tmp_path):
    base = tmp_path / "runs/old/Output"
    base.mkdir(parents=True)
    with pytest.raises(ValueError, match="persisted source"):
        crop.corrected_transform_mask(toolkit_dir=tmp_path / "toolkit", base_dir=base,
                                      path_to_seg_mask=f"{STEM}.png", path_to_det_mask=f"{STEM}.png")
    assert list(base.iterdir()) == []
