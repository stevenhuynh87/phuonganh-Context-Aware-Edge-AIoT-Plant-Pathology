"""Explicit 2023 crop origins for the pinned K3 pipeline.

The author checkout is never edited. New crops are paired with the same recorded
origin during mask embedding. Model classes, thresholds and tracking are unchanged.
"""
from __future__ import annotations

import ast
import hashlib
import importlib
import json
from pathlib import Path

MASK_ALIGNER_NORMALIZED_SHA256 = "00203a8b0f18826a99f4982911e6f4f14ff6ec6cb38ec6dea419dacb99ebaf0d"
CORRECTION_VERSION = "original_coordinate_crop_v1"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def derive_crop_geometry(data, raw_width=8192, raw_height=5464, crop_height=2048):
    import numpy as np

    box = np.asarray(data["bounding_box"], dtype=float)
    rotation = np.asarray(data["rotation_matrix"], dtype=float)
    if box.shape != (4, 2) or rotation.shape != (2, 3):
        raise ValueError("Expected four ROI corners and a 2x3 affine matrix")
    if not np.isfinite(box).all() or not np.isfinite(rotation).all():
        raise ValueError("ROI coordinates must be finite")
    if raw_height < crop_height or min(raw_width, crop_height) <= 0:
        raise ValueError("Invalid image/crop dimensions")
    inverse = np.linalg.inv(np.vstack([rotation, [0, 0, 1]]))
    original = (inverse @ np.column_stack([box, np.ones(4)]).T).T[:, :2]
    area = abs(np.dot(original[:, 0], np.roll(original[:, 1], 1)) -
               np.dot(original[:, 1], np.roll(original[:, 0], 1))) / 2
    if area <= 1e-6:
        raise ValueError("Inverse ROI has zero area")
    low, high = original.min(axis=0), original.max(axis=0)
    tolerance = 1e-6
    if low[0] < -tolerance or low[1] < -tolerance or high[0] > raw_width + tolerance or high[1] > raw_height + tolerance:
        raise ValueError(f"Inverse ROI lies outside raw image: {low.tolist()} .. {high.tolist()}")
    if high[1] - low[1] > crop_height + tolerance:
        raise ValueError("Inverse ROI height exceeds the unchanged 2048-pixel inference crop")
    centre = float(original[:, 1].mean())
    requested_start = int(centre) - crop_height // 2
    start = max(0, min(raw_height - crop_height, requested_start))
    # Quantization may put an exactly-fitting ROI one pixel outside a centred crop.
    # Shift to the closest feasible integer origin, never resize the image.
    feasible_low = max(0, int(np.ceil(high[1] - crop_height - tolerance)))
    feasible_high = min(raw_height - crop_height, int(np.floor(low[1] + tolerance)))
    if feasible_low > feasible_high:
        raise ValueError("No integer crop origin fully contains the inverse ROI")
    start = max(feasible_low, min(feasible_high, start))
    end = start + crop_height
    if low[1] < start - tolerance or high[1] > end + tolerance:
        raise ValueError("Corrected crop does not fully cover inverse ROI")
    return {
        "correction_version": CORRECTION_VERSION,
        "crop_coordinate_mode": "original_roi_v1",
        "raw_width": int(raw_width), "raw_height": int(raw_height),
        "crop_width": int(raw_width), "crop_height": int(crop_height),
        "crop_y_start": int(start), "crop_y_end": int(end),
        "requested_crop_y_start": requested_start,
        "origin_adjusted_for_bounds_or_pixel_rounding": start != requested_start,
        "author_crop_y_start": int(box[:, 1].mean()) - crop_height // 2,
        "roi_original": original.tolist(), "bbox_rotated": box.tolist(),
        "rotation_matrix": rotation.tolist(), "full_roi_covered": True,
    }


def regenerate_inference_crops(staged_raw_dir, seq_dir, *, cv2_module=None):
    """Replace freshly generated inference crops, recording original/raw hashes.

    Only call after Stage03 in a NEW pipeline output. Persisted source runs and
    directories already bearing correction metadata are rejected before writes.
    """
    import numpy as np
    from PIL import Image

    staged_raw_dir, seq_dir = Path(staged_raw_dir).resolve(), Path(seq_dir).resolve()
    if any(parent.name.lower() == "runs" for parent in (seq_dir, *seq_dir.parents)):
        raise ValueError("Refusing to modify a persisted source run")
    metadata_dir = seq_dir / "crop_metadata"
    if metadata_dir.exists():
        raise ValueError("Crop correction metadata already exists; use a new output")
    aligned = sorted((seq_dir / "result/piecewise").glob("*.JPG"))
    if not aligned:
        raise ValueError("No aligned frames to recrop")
    plans = []
    for image_path in aligned:
        stem = image_path.stem
        raw = staged_raw_dir / f"{stem}.JPG"
        roi = seq_dir / "roi" / f"{stem}.json"
        crop = seq_dir / "crop" / f"{stem}.JPG"
        if not crop.is_file():
            raise ValueError(f"Expected a newly generated Stage03 crop: {crop.name}")
        with Image.open(raw) as image:
            if image.mode != "RGB" or image.size != (8192, 5464):
                raise ValueError(f"Raw image must be RGB 8192x5464: {raw}")
        geometry = derive_crop_geometry(json.loads(roi.read_text()))
        plans.append((raw, roi, crop, geometry, sha256(raw), sha256(roi), sha256(crop)))
    if cv2_module is None:
        import cv2 as cv2_module
    metadata_dir.mkdir(exist_ok=False)
    records = []
    for raw, roi, crop, geometry, raw_hash, roi_hash, old_hash in plans:
        with Image.open(raw) as image:
            array = np.asarray(image)
            corrected = array[geometry["crop_y_start"]:geometry["crop_y_end"], :, :]
            if not cv2_module.imwrite(str(crop), cv2_module.cvtColor(corrected, cv2_module.COLOR_RGB2BGR)):
                raise OSError(f"Failed writing corrected inference crop: {crop}")
        with Image.open(crop) as image:
            if image.size != (8192, 2048):
                raise ValueError("Corrected JPEG has wrong dimensions")
        if sha256(raw) != raw_hash or sha256(roi) != roi_hash:
            raise RuntimeError("Raw image or ROI changed during crop regeneration")
        record = {**geometry, "stem": crop.stem, "raw_path": str(raw), "raw_sha256": raw_hash,
                  "roi_sha256": roi_hash, "original_generated_crop_sha256": old_hash,
                  "crop_sha256": sha256(crop)}
        sidecar = metadata_dir / f"{crop.stem}.json"
        sidecar.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        records.append(record)
    return {"correction_version": CORRECTION_VERSION, "frame_count": len(records),
            "metadata_dir": str(metadata_dir), "frames": records}


def validate_crop_sidecar(seq_dir, stem):
    seq_dir = Path(seq_dir)
    sidecar = seq_dir / "crop_metadata" / f"{stem}.json"
    record = json.loads(sidecar.read_text())
    if record.get("correction_version") != CORRECTION_VERSION or record.get("crop_coordinate_mode") != "original_roi_v1" or record.get("stem") != stem:
        raise ValueError("Crop metadata version/stem mismatch")
    roi = seq_dir / "roi" / f"{stem}.json"
    crop = seq_dir / "crop" / f"{stem}.JPG"
    if record.get("roi_sha256") != sha256(roi) or record.get("crop_sha256") != sha256(crop):
        raise ValueError("Crop/ROI checksum no longer matches recorded crop origin")
    geometry = derive_crop_geometry(json.loads(roi.read_text()))
    for field in ("crop_y_start", "crop_y_end", "crop_height", "crop_width", "raw_height", "raw_width", "full_roi_covered"):
        if record.get(field) != geometry[field]:
            raise ValueError(f"Crop metadata geometry mismatch: {field}")
    from PIL import Image
    with Image.open(crop) as image:
        if image.size != (8192, 2048):
            raise ValueError("Recorded crop has wrong dimensions")
    return record


def validate_crop_metadata(seq_dir, aligned_stems, *, expected_raw_hashes=None):
    """Validate all sidecars and exact frame membership without touching inputs."""
    seq_dir = Path(seq_dir)
    folder = seq_dir / "crop_metadata"
    errors, frames = [], []
    expected = set(aligned_stems)
    observed = {path.stem for path in folder.glob("*.json")}
    if not expected:
        errors.append("No aligned stems supplied for crop coverage validation")
    if expected != observed:
        errors.append(f"Crop metadata membership mismatch: missing={sorted(expected-observed)}, extra={sorted(observed-expected)}")
    for stem in sorted(expected & observed):
        try:
            record = validate_crop_sidecar(seq_dir, stem)
            if expected_raw_hashes is not None and record.get("raw_sha256") != expected_raw_hashes.get(stem):
                raise ValueError("Recorded raw checksum differs from verified manifest")
            frames.append({"stem": stem, "crop_y_start": record["crop_y_start"],
                           "crop_y_end": record["crop_y_end"], "full_roi_covered": True})
        except (ValueError, OSError, KeyError) as exc:
            errors.append(f"{stem}: {exc}")
    return {"passed": not errors, "errors": errors, "frames": frames,
            "frame_count": len(frames), "crop_coordinate_mode": "original_roi_v1"}


def _build_mask_adapter(module, source):
    """Compile only the verified author's function, replacing one origin line."""
    normalized = source.replace("\r\n", "\n")
    if hashlib.sha256(normalized.encode()).hexdigest() != MASK_ALIGNER_NORMALIZED_SHA256:
        raise ValueError("MaskAligner source is not the verified pinned version")
    tree = ast.parse(normalized)
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "transform_mask")
    lines = normalized.splitlines(keepends=True)
    body = "".join(lines[function.lineno - 1:function.end_lineno])
    origin_line = "mw, mh = map(int, np.mean(box, axis=0))"
    if body.count(origin_line) != 1:
        raise ValueError("Expected exactly one pinned mask-origin statement")
    body = body.replace(origin_line, "mw, mh = 0, _recorded_crop_middle")
    namespace = dict(vars(module))
    exec(compile(body, module.__file__ + ":crop_origin_adapter", "exec"), namespace)
    return namespace


def corrected_transform_mask(*, toolkit_dir, base_dir, path_to_seg_mask, path_to_det_mask, n_classes=6, kpt_cls=(5, 6)):
    """Use author transforms/point overlay with the explicitly recorded crop origin."""
    path_to_seg_mask, path_to_det_mask = Path(path_to_seg_mask), Path(path_to_det_mask)
    if path_to_seg_mask.stem != path_to_det_mask.stem:
        raise ValueError("Segmentation and detection stems differ")
    stem = path_to_seg_mask.stem
    leaf = "_".join(stem.split("_")[2:4])
    seq_dir = Path(base_dir) / leaf
    if any(parent.name.lower() == "runs" for parent in (seq_dir.resolve(), *seq_dir.resolve().parents)):
        raise ValueError("Refusing to modify a persisted source run")
    record = validate_crop_sidecar(seq_dir, stem)
    from PIL import Image
    for path in (path_to_seg_mask, path_to_det_mask):
        with Image.open(path) as image:
            if image.size != (8192, 2048):
                raise ValueError(f"Prediction size differs from corrected crop: {path}")
    source_path = Path(toolkit_dir).resolve() / "Processors/MaskAligner.py"
    module = importlib.import_module("Processors.MaskAligner")
    if Path(module.__file__).resolve() != source_path:
        raise ValueError("Imported MaskAligner comes from a different checkout")
    namespace = _build_mask_adapter(module, source_path.read_text())
    namespace["_recorded_crop_middle"] = record["crop_y_start"] + 1024
    # The author's function resolves globals in this copied namespace. No module
    # attribute, numpy function or checkout file is modified.
    return namespace["transform_mask"](str(base_dir), str(path_to_seg_mask), str(path_to_det_mask), n_classes, kpt_cls)
