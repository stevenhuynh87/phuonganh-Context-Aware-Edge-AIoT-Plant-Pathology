"""Single-sequence (2023) K3 reproduction runner for SYMPATHIQUE-Wheat on Google Colab.

Executes or validates one 2023 wheat leaf sequence from raw full-frame camera
images through the pinned author toolkit (`and-jonas/sympathique-wheat` at
commit `d580937d47a0083e177c0f9aa3effe22638ee139`):

    01_detect -> 03_align_img -> 04_predict -> 05_align_msk -> 06_track

Stage 02 (`02_crop.py`) is intentionally skipped for 2023 per the author script.
2024 (`01 -> 02 -> 04 -> 03 -> 05 -> 06`) is explicitly not implemented here.

Design rules:
- No heavy imports (`torch`, `ultralytics`, `leaf`, `cv2`, `PIL`) at module load
  so offline preflight, validation, and unit tests run in lightweight Python.
- Never download files or guess URLs/checksums inside this runner.
- Preserve raw input files untouched (verified by SHA-256 before and after run).
- Keep author files unchanged. The explicit original_roi_v1 mode corrects crop
  coordinates and records the deviation; detection/prediction/tracking thresholds
  and labels are unchanged, including the documented
  `SymptomTracker.py#L172` `mask_leaf` filter (`frame_ != 153` vs insect `127`).
- Fail with non-zero exit code on missing inputs, zero-sequence outputs, or any
  stage error; never report zero-sequence execution as PASS.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import queue
import re
import shutil
import struct
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable

EXPECTED_TOOLKIT_COMMIT = "d580937d47a0083e177c0f9aa3effe22638ee139"
PINNED_LEAF_TOOLKIT_COMMIT = "175cffff03c7c6838f2011ba807b372d7e0b5aee"
SUPPORTED_YEAR = 2023
STAGE_ORDER_2023 = (
    "01_detect",
    "03_align_img",
    "04_predict",
    "05_align_msk",
    "06_track",
)
STAGE_06_PREREQUISITE_STAGES = (
    "01_detect",
    "03_align_img",
    "04_predict",
    "05_align_msk",
)

EXPECTED_RAW_WIDTH = 8192
EXPECTED_RAW_HEIGHT = 5464
PREPROCESSED_CROP_HEIGHT = 2048

AUTHOR_YOLO_CONF = 0.3
AUTHOR_YOLO_SAVE_TXT = True
AUTHOR_YOLO_SAVE_CONF = True
AUTHOR_MIN_REFERENCE_MARKS = 7
AUTHOR_PREDICTOR_CONFIG_NAME = "flattened_leaves"
AUTHOR_PREDICTOR_MODEL_NAME = "tracking_latest"
AUTHOR_PREDICTOR_KEYPOINTS_THRESH = 0.18
AUTHOR_MASK_N_CLASSES = 6
AUTHOR_MASK_KPT_CLS = (5, 6)

LEAF_UID_RE = re.compile(r"^[A-Z0-9]+_\d+$")
RAW_FILENAME_RE = re.compile(r"^(\d{4})(\d{2})(\d{2})_(\d{6})_([A-Z0-9]+_\d+)\.JPG$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

FORBIDDEN_RAW_PATH_PARTS = frozenset(
    {
        "crop",
        "result",
        "piecewise",
        "projective",
        "predictions",
        "mask_aligned",
        "roi",
        "overlay",
        "preview",
        "processed",
        "keypoints",
        "symptoms_seg",
        "symptoms_det",
        "ts",
        "output",
        "runs",
        "labels",
        "mask",
        "init_mask",
        "instance_mask",
        "leaf_mask",
        "leaf_data",
        "lesion_data",
    }
)

REQUIRED_TOOLKIT_FILES = (
    "01_detect.py",
    "02_crop.py",
    "03_align_img.py",
    "04_predict.py",
    "05_align_msk.py",
    "06_track.py",
    "Processors/RoiAligner.py",
    "Processors/MaskAligner.py",
    "Processors/SymptomTracker.py",
    "utils/base.py",
    "utils/lesion.py",
)

EXPECTED_LEAF_DATA_COLUMNS = (
    "la_tot",
    "la_damaged",
    "la_healthy",
    "la_damaged_f",
    "la_healthy_f",
    "la_insect",
    "n_pycn",
    "n_rust",
    "n_lesion",
    "placl",
    "pycn_density",
    "rust_density",
    "mean_dist",
    "std_dist",
    "cv_dist",
    "mean_shortest_dist",
    "std_shortest_dist",
    "cv_shortest_dist",
)

EXPECTED_LESION_DATA_MIN_COLUMNS = (
    "label",
    "area",
    "perimeter",
    "solidity",
    "analyzable_perimeter",
    "occluded_perimeter",
    "n_pycn",
    "pycn_density_lesion",
    "rust_density_lesion",
)

KNOWN_AUTHOR_CODE_BEHAVIORS = (
    "02_crop.py intentionally skips 2023 ('Leaf masks not required. Skipping.').",
    "Processors/RoiAligner.py#L141-L142 and Processors/MaskAligner.py#L68 hardcode "
    "raw full-frame dimensions 8192x5464 and inference crop height 2048.",
    "Processors/RoiAligner.py#L159 skips any frame with fewer than 7 retained "
    "reference marks after deduplication and outlier rejection.",
    "Processors/SymptomTracker.py#L172 filters mask_leaf with (frame_ >= 41) & (frame_ != 153), "
    "which does not exclude insect-damage pixels encoded at 127. Preserved unmodified for "
    "author-algorithm fidelity and reported explicitly.",
)


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write a JSON object via same-directory temp file + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp"
    content = json.dumps(payload, indent=2) + "\n"
    try:
        with tmp_path.open("w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def compute_sha256(path: Path) -> str:
    """Return lowercase hexadecimal SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract_leaf_uid_from_filename(filename: str) -> str:
    """Extract leaf_UID matching author toolkit convention '_'.join(stem.split('_')[2:4])."""
    stem = Path(filename).stem
    parts = stem.split("_")
    if len(parts) < 4:
        raise ValueError(f"Filename does not follow YYYYMMDD_HHMMSS_<plot>_<nr> convention: {filename}")
    return "_".join(parts[2:4])


def read_image_dimensions(path: Path) -> tuple[int, int]:
    """Read (width, height) from JPEG or PNG binary headers using stdlib only."""
    with path.open("rb") as fh:
        header = fh.read(32)
        if len(header) < 2:
            raise ValueError(f"Image file too small to contain valid header: {path.name}")

        # PNG signature + IHDR chunk (requires at least 24 bytes)
        if header[:8] == b"\x89PNG\r\n\x1a\n":
            if len(header) < 24 or header[12:16] != b"IHDR":
                raise ValueError(f"Invalid PNG IHDR chunk in {path.name}")
            width, height = struct.unpack(">II", header[16:24])
            return int(width), int(height)

        # JPEG SOI marker (valid minimal JPEG SOF0 can be < 24 bytes)
        if header[:2] == b"\xff\xd8":
            fh.seek(2)
            sof_markers = {
                0xC0, 0xC1, 0xC2, 0xC3,
                0xC5, 0xC6, 0xC7,
                0xC9, 0xCA, 0xCB,
                0xCD, 0xCE, 0xCF,
            }
            while True:
                marker_prefix = fh.read(1)
                if not marker_prefix:
                    break
                if marker_prefix != b"\xff":
                    continue
                marker_byte = fh.read(1)
                while marker_byte == b"\xff":
                    marker_byte = fh.read(1)
                if not marker_byte:
                    break
                marker = marker_byte[0]
                if marker in (0xD8, 0xD9, 0x01) or (0xD0 <= marker <= 0xD7):
                    continue
                length_bytes = fh.read(2)
                if len(length_bytes) < 2:
                    break
                seg_len = struct.unpack(">H", length_bytes)[0]
                if seg_len < 2:
                    raise ValueError(f"Corrupt JPEG segment length in {path.name}")
                if marker in sof_markers:
                    sof_data = fh.read(5)
                    if len(sof_data) < 5:
                        raise ValueError(f"Truncated JPEG SOF segment in {path.name}")
                    height, width = struct.unpack(">HH", sof_data[1:5])
                    return int(width), int(height)
                fh.seek(seg_len - 2, os.SEEK_CUR)
            raise ValueError(f"No JPEG SOF dimension marker found in {path.name}")

    raise ValueError(f"Unsupported or unreadable image header (expected JPEG or PNG): {path.name}")


def parse_nvidia_smi_csv(stdout: str) -> list[dict[str, Any]]:
    """Parse `nvidia-smi --query-gpu=... --format=csv,noheader,nounits` output."""
    gpus: list[dict[str, Any]] = []
    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            raise ValueError(f"Unexpected nvidia-smi CSV row (expected 5 fields): {line!r}")

        def _parse_num(val: str) -> float | None:
            if val in ("", "N/A", "[N/A]", "Not Supported"):
                return None
            return float(val)

        gpus.append(
            {
                "name": parts[0],
                "memory_total_mib": _parse_num(parts[1]),
                "memory_used_mib": _parse_num(parts[2]),
                "memory_free_mib": _parse_num(parts[3]),
                "driver_version": parts[4],
            }
        )
    return gpus


def parse_proc_meminfo(content: str) -> dict[str, int | None]:
    """Parse Linux /proc/meminfo into total and available RAM bytes."""
    values_kib: dict[str, int] = {}
    for line in content.splitlines():
        if ":" not in line:
            continue
        key, rest = line.split(":", 1)
        tokens = rest.strip().split()
        if tokens and tokens[0].isdigit():
            values_kib[key.strip()] = int(tokens[0])
    total_kib = values_kib.get("MemTotal")
    avail_kib = values_kib.get("MemAvailable", values_kib.get("MemFree"))
    return {
        "ram_total_bytes": total_kib * 1024 if total_kib is not None else None,
        "ram_available_bytes": avail_kib * 1024 if avail_kib is not None else None,
    }


def query_gpu_telemetry() -> dict[str, Any]:
    """Query GPU status via nvidia-smi without failing on CPU-only environments."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return {"available": False, "gpus": [], "note": "nvidia-smi not found (CPU runtime or no NVIDIA driver)."}
    try:
        proc = subprocess.run(
            [
                exe,
                "--query-gpu=name,memory.total,memory.used,memory.free,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except Exception as exc:  # pragma: no cover - defensive runtime guard
        return {"available": False, "gpus": [], "note": f"nvidia-smi invocation error: {exc}"}

    if proc.returncode != 0:
        return {
            "available": False,
            "gpus": [],
            "note": f"nvidia-smi exited with code {proc.returncode}: {proc.stderr.strip()}",
        }
    try:
        gpus = parse_nvidia_smi_csv(proc.stdout)
    except ValueError as exc:
        return {"available": False, "gpus": [], "note": str(exc)}
    return {"available": len(gpus) > 0, "gpus": gpus}


def query_ram_telemetry() -> dict[str, Any]:
    """Collect host RAM bytes from /proc/meminfo on Linux (no external deps required)."""
    meminfo_path = Path("/proc/meminfo")
    if meminfo_path.is_file():
        try:
            return parse_proc_meminfo(meminfo_path.read_text(encoding="utf-8", errors="replace"))
        except OSError:
            pass
    return {"ram_total_bytes": None, "ram_available_bytes": None, "note": "RAM telemetry unavailable without /proc/meminfo."}


def query_disk_telemetry(target_path: Path) -> dict[str, Any]:
    """Return disk_usage bytes for target_path or its nearest existing ancestor."""
    probe = target_path.resolve()
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    return {
        "path": str(probe),
        "total_bytes": int(usage.total),
        "used_bytes": int(usage.used),
        "free_bytes": int(usage.free),
    }


def collect_pip_freeze() -> dict[str, Any]:
    """Capture `python -m pip freeze` lines for run provenance."""
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "pip", "freeze"],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except Exception as exc:  # pragma: no cover - defensive runtime guard
        return {"ok": False, "packages": [], "error": str(exc)}
    if proc.returncode != 0:
        return {"ok": False, "packages": [], "error": proc.stderr.strip()}
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    return {"ok": True, "count": len(lines), "packages": lines}


def load_json_file(path: Path) -> dict[str, Any]:
    """Load a JSON object from disk with a clear error message."""
    if not path.is_file():
        raise FileNotFoundError(f"JSON file not found: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


def validate_config(config: dict[str, Any]) -> list[str]:
    """Validate runner configuration invariants without silently relaxing author defaults."""
    errors: list[str] = []
    if config.get("crop_coordinate_mode", "author_legacy") not in ("author_legacy", "original_roi_v1"):
        errors.append("crop_coordinate_mode must be 'author_legacy' or 'original_roi_v1'.")
    if config.get("distance_profile_mode", "author_uint8") not in ("author_uint8", "float64_v1"):
        errors.append("distance_profile_mode must be 'author_uint8' or 'float64_v1'.")
    if config.get("crop_coordinate_mode") == "original_roi_v1" and not Path(__file__).with_name("k3_crop_coordinates.py").is_file():
        errors.append("Corrected crop mode requires companion k3_crop_coordinates.py next to the runner.")

    target_uid = config.get("target_leaf_uid")
    if not isinstance(target_uid, str) or not LEAF_UID_RE.fullmatch(target_uid):
        errors.append(f"Invalid target_leaf_uid: {target_uid!r} (expected e.g. 'ESWW0070020_1').")

    year = config.get("year")
    if year != SUPPORTED_YEAR:
        errors.append(
            f"Unsupported year={year!r}. Only 2023 is implemented "
            "(2024 order 01->02->04->03->05->06 is intentionally not implemented yet)."
        )

    for key in ("toolkit_dir", "raw_manifest_path", "output_root", "telemetry_dir"):
        val = config.get(key)
        if not isinstance(val, str) or not val.strip():
            errors.append(f"Config missing required path field: {key}")

    expected_commit = config.get("expected_toolkit_commit", EXPECTED_TOOLKIT_COMMIT)
    if expected_commit != EXPECTED_TOOLKIT_COMMIT:
        errors.append(
            f"expected_toolkit_commit={expected_commit!r} differs from pinned "
            f"commit {EXPECTED_TOOLKIT_COMMIT}."
        )

    # Enforce author 2023 detection and prediction defaults; forbid silent threshold drift.
    if config.get("detector_conf", AUTHOR_YOLO_CONF) != AUTHOR_YOLO_CONF:
        errors.append(
            f"detector_conf must remain {AUTHOR_YOLO_CONF} to mirror 01_detect.py (no silent threshold change)."
        )
    if config.get("detector_save_txt", AUTHOR_YOLO_SAVE_TXT) is not True:
        errors.append("detector_save_txt must be True to mirror 01_detect.py.")
    if config.get("detector_save_conf", AUTHOR_YOLO_SAVE_CONF) is not True:
        errors.append("detector_save_conf must be True to mirror 01_detect.py.")
    if config.get("predictor_config_name", AUTHOR_PREDICTOR_CONFIG_NAME) != AUTHOR_PREDICTOR_CONFIG_NAME:
        errors.append(f"predictor_config_name must remain {AUTHOR_PREDICTOR_CONFIG_NAME!r}.")
    if config.get("predictor_keypoints_thresh", AUTHOR_PREDICTOR_KEYPOINTS_THRESH) != AUTHOR_PREDICTOR_KEYPOINTS_THRESH:
        errors.append(
            f"predictor_keypoints_thresh must remain {AUTHOR_PREDICTOR_KEYPOINTS_THRESH} to mirror 04_predict.py."
        )

    min_marks = config.get("min_reference_marks_per_frame", AUTHOR_MIN_REFERENCE_MARKS)
    if not isinstance(min_marks, int) or min_marks < AUTHOR_MIN_REFERENCE_MARKS:
        errors.append(
            f"min_reference_marks_per_frame must be an integer >= {AUTHOR_MIN_REFERENCE_MARKS} "
            "(matching RoiAligner.py#L159)."
        )

    min_aligned = config.get("min_aligned_frames", 2)
    if not isinstance(min_aligned, int) or min_aligned < 2:
        errors.append("min_aligned_frames must be an integer >= 2 (a time series requires >= 2 frames).")

    return errors


def validate_raw_manifest(
    manifest: dict[str, Any],
    *,
    target_leaf_uid: str,
    year: int = SUPPORTED_YEAR,
    expected_width: int = EXPECTED_RAW_WIDTH,
    expected_height: int = EXPECTED_RAW_HEIGHT,
) -> dict[str, Any]:
    """Strictly verify raw input manifest, file bytes, SHA-256 hashes, and raw dimensions.

    Rejects preprocessed crops (8192x2048), aligned ROIs, prediction masks,
    annotated files, pending/unverified manifests, and cross-sequence files.
    """
    errors: list[str] = []
    warnings: list[str] = []
    verified_files: list[dict[str, Any]] = []

    if manifest.get("manifest_status") != "verified":
        errors.append(
            f"Raw manifest status is {manifest.get('manifest_status')!r}, not 'verified'. "
            "Do not run until authoritative raw file list and checksums are verified."
        )

    if manifest.get("target_leaf_uid") != target_leaf_uid:
        errors.append(
            f"Manifest target_leaf_uid={manifest.get('target_leaf_uid')!r} != config {target_leaf_uid!r}."
        )
    if manifest.get("year") != year:
        errors.append(f"Manifest year={manifest.get('year')!r} != config {year!r}.")

    raw_dir_val = manifest.get("raw_dir")
    if not isinstance(raw_dir_val, str) or not raw_dir_val.strip():
        errors.append("Manifest missing required 'raw_dir'.")
        return {"passed": False, "errors": errors, "warnings": warnings, "files": []}

    raw_dir = Path(raw_dir_val).resolve()
    if not raw_dir.is_dir():
        errors.append(f"Raw input directory does not exist: {raw_dir}")
        return {"passed": False, "errors": errors, "warnings": warnings, "files": []}

    # Reject raw_dir whose path indicates preprocessed or prediction outputs.
    lower_dir_parts = {p.lower() for p in raw_dir.parts}
    forbidden_in_dir = sorted(lower_dir_parts & FORBIDDEN_RAW_PATH_PARTS)
    if forbidden_in_dir:
        errors.append(
            f"raw_dir appears to point inside preprocessed/prediction output directories "
            f"({forbidden_in_dir}): {raw_dir}"
        )

    entries = manifest.get("files")
    if not isinstance(entries, list) or len(entries) < 2:
        errors.append("Manifest 'files' must contain at least 2 raw frames for a leaf sequence.")
        return {"passed": False, "errors": errors, "warnings": warnings, "files": []}

    seen_names: set[str] = set()
    seen_stems: set[str] = set()
    resolved_manifest_paths: set[Path] = set()

    for idx, entry in enumerate(entries):
        if not isinstance(entry, dict):
            errors.append(f"Manifest entry #{idx} is not a JSON object.")
            continue

        filename = entry.get("filename")
        rel_path = entry.get("relative_path", filename)
        expected_bytes = entry.get("bytes")
        expected_sha = entry.get("sha256")
        provenance = entry.get("provenance")

        if not isinstance(filename, str) or not isinstance(rel_path, str):
            errors.append(f"Manifest entry #{idx} missing string 'filename'/'relative_path'.")
            continue

        if Path(rel_path).is_absolute() or ".." in Path(rel_path).parts:
            errors.append(f"Unsafe relative_path in manifest entry #{idx}: {rel_path!r}")
            continue

        match = RAW_FILENAME_RE.fullmatch(filename)
        if not match:
            errors.append(
                f"Filename {filename!r} must match YYYYMMDD_HHMMSS_<plot>_<nr>.JPG "
                "(uppercase .JPG required by author Linux glob)."
            )
            continue

        file_year, _, _, _, file_uid = match.groups()
        if int(file_year) != year:
            errors.append(f"Filename year {file_year} does not match expected {year}: {filename}")
        if file_uid != target_leaf_uid:
            errors.append(f"Filename leaf_UID {file_uid!r} != target {target_leaf_uid!r}: {filename}")

        if filename in seen_names or Path(filename).stem in seen_stems:
            errors.append(f"Duplicate filename/stem in manifest: {filename}")
            continue
        seen_names.add(filename)
        seen_stems.add(Path(filename).stem)

        rel_parts_lower = {p.lower() for p in Path(rel_path).parts[:-1]}
        bad_parts = sorted(rel_parts_lower & FORBIDDEN_RAW_PATH_PARTS)
        if bad_parts:
            errors.append(
                f"Manifest entry {rel_path!r} lies under forbidden derived directory {bad_parts}."
            )

        if provenance != "raw_camera_frame":
            errors.append(
                f"Manifest entry {filename} has provenance={provenance!r}; "
                "must be 'raw_camera_frame' (preprocessed crops, ROIs, and predictions are rejected)."
            )

        if not isinstance(expected_bytes, int) or expected_bytes <= 0:
            errors.append(f"Manifest entry {filename} must declare positive integer 'bytes'.")
        if not isinstance(expected_sha, str) or not SHA256_RE.fullmatch(expected_sha.lower()):
            errors.append(f"Manifest entry {filename} must declare a 64-hex lowercase 'sha256'.")

        file_path = (raw_dir / rel_path).resolve()
        try:
            file_path.relative_to(raw_dir)
        except ValueError:
            errors.append(f"Resolved path escapes raw_dir: {file_path}")
            continue

        if not file_path.is_file():
            errors.append(f"Manifest raw file missing on disk: {file_path}")
            continue

        resolved_manifest_paths.add(file_path)
        actual_bytes = file_path.stat().st_size
        if isinstance(expected_bytes, int) and actual_bytes != expected_bytes:
            errors.append(
                f"Byte size mismatch for {filename}: expected {expected_bytes}, actual {actual_bytes}."
            )

        actual_sha = compute_sha256(file_path)
        if isinstance(expected_sha, str) and SHA256_RE.fullmatch(expected_sha.lower()):
            if actual_sha != expected_sha.lower():
                errors.append(
                    f"SHA-256 mismatch for {filename}: expected {expected_sha.lower()}, actual {actual_sha}."
                )

        try:
            width, height = read_image_dimensions(file_path)
        except ValueError as exc:
            errors.append(f"Could not verify raw image dimensions for {filename}: {exc}")
            continue

        if width == expected_width and height == PREPROCESSED_CROP_HEIGHT:
            errors.append(
                f"Rejected preprocessed inference crop as raw input: {filename} has dimensions "
                f"{width}x{height} (expected full-frame raw {expected_width}x{expected_height})."
            )
            continue
        if (width, height) != (expected_width, expected_height):
            errors.append(
                f"Rejected non-raw image dimensions for {filename}: got {width}x{height}, "
                f"expected full-frame raw {expected_width}x{expected_height}."
            )
            continue

        verified_files.append(
            {
                "filename": filename,
                "stem": Path(filename).stem,
                "path": str(file_path),
                "bytes": actual_bytes,
                "sha256": actual_sha,
                "width": width,
                "height": height,
                "provenance": provenance,
            }
        )

    # Report any extra unmanifested image files sitting in raw_dir.
    extra_images = sorted(
        str(p.relative_to(raw_dir))
        for p in raw_dir.rglob("*")
        if p.is_file()
        and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        and p.resolve() not in resolved_manifest_paths
    )
    if extra_images:
        warnings.append(
            f"Unmanifested image file(s) found in raw_dir (excluded from staged single-sequence input): "
            f"{extra_images[:10]}"
        )

    verified_files.sort(key=lambda item: item["stem"])
    return {
        "passed": len(errors) == 0 and len(verified_files) >= 2,
        "target_leaf_uid": target_leaf_uid,
        "year": year,
        "raw_dir": str(raw_dir),
        "file_count": len(verified_files),
        "total_bytes": sum(item["bytes"] for item in verified_files),
        "files": verified_files,
        "errors": errors,
        "warnings": warnings,
    }


def verify_toolkit_checkout(
    toolkit_dir: Path,
    expected_commit: str = EXPECTED_TOOLKIT_COMMIT,
    *,
    check_git_commit: bool = True,
) -> dict[str, Any]:
    """Verify author toolkit files, pinned commit hash, clean tree, and file SHA-256 digests."""
    errors: list[str] = []
    warnings: list[str] = []
    file_hashes: dict[str, str] = {}

    resolved = toolkit_dir.resolve()
    if not resolved.is_dir():
        return {
            "passed": False,
            "toolkit_dir": str(resolved),
            "expected_commit": expected_commit,
            "observed_commit": None,
            "git_dirty": None,
            "file_hashes": {},
            "errors": [f"Toolkit directory not found: {resolved}"],
            "warnings": [],
        }

    for rel in REQUIRED_TOOLKIT_FILES:
        fpath = resolved / rel
        if not fpath.is_file():
            errors.append(f"Missing required author toolkit file: {rel}")
        else:
            file_hashes[rel] = compute_sha256(fpath)

    observed_commit: str | None = None
    git_dirty: bool | None = None
    if check_git_commit:
        git_exe = shutil.which("git")
        if not git_exe:
            errors.append("git executable not found; cannot verify pinned toolkit commit.")
        else:
            rev = subprocess.run(
                [git_exe, "-C", str(resolved), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            if rev.returncode != 0:
                errors.append(
                    f"Failed to read git commit in {resolved}: {rev.stderr.strip()}"
                )
            else:
                observed_commit = rev.stdout.strip()
                if observed_commit != expected_commit:
                    errors.append(
                        f"Toolkit commit mismatch: expected {expected_commit}, got {observed_commit}."
                    )

            status = subprocess.run(
                [git_exe, "-C", str(resolved), "status", "--porcelain"],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            if status.returncode == 0:
                dirty_lines = [line for line in status.stdout.splitlines() if line.strip()]
                git_dirty = len(dirty_lines) > 0
                if git_dirty:
                    errors.append(
                        "Author toolkit checkout has local modifications; keep original scripts unmodified. "
                        f"Modified entries: {dirty_lines[:10]}"
                    )

    return {
        "passed": len(errors) == 0,
        "toolkit_dir": str(resolved),
        "expected_commit": expected_commit,
        "observed_commit": observed_commit,
        "git_dirty": git_dirty,
        "file_hashes": file_hashes,
        "errors": errors,
        "warnings": warnings,
    }


def _verify_single_weight_asset(
    spec: Any,
    label: str,
    *,
    expected_model_name: str | None = None,
) -> tuple[dict[str, Any] | None, list[str]]:
    """Verify one weight asset entry (status, existence, optional byte size, observed SHA-256)."""
    errors: list[str] = []
    if not isinstance(spec, dict):
        return None, [f"Missing required weight configuration object: {label}."]

    status = spec.get("status")
    if status != "verified":
        errors.append(
            f"{label}.status is {status!r} (must be 'verified' after official download and SHA-256 freeze)."
        )

    if expected_model_name is not None:
        mname = spec.get("model_name", AUTHOR_PREDICTOR_MODEL_NAME)
        if mname != expected_model_name:
            errors.append(f"{label}.model_name={mname!r} must remain {expected_model_name!r}.")

    path_val = spec.get("path")
    sha_val = spec.get("sha256")
    expected_bytes = spec.get("bytes")
    if not isinstance(path_val, str) or not path_val.strip():
        errors.append(f"{label}.path is missing.")
        return None, errors

    wpath = Path(path_val).resolve()
    if not wpath.is_file():
        errors.append(f"{label} weight file not found: {wpath}")
        return None, errors

    actual_bytes = wpath.stat().st_size
    if expected_bytes is not None:
        if not isinstance(expected_bytes, int) or expected_bytes <= 0:
            errors.append(f"{label}.bytes must be a positive integer if set.")
        elif actual_bytes != expected_bytes:
            errors.append(
                f"{label} byte size mismatch: expected {expected_bytes}, actual {actual_bytes}."
            )

    actual_sha = compute_sha256(wpath)
    if not isinstance(sha_val, str) or not SHA256_RE.fullmatch(sha_val.lower()):
        errors.append(f"{label}.sha256 must be a verified 64-hex SHA-256 digest.")
    elif actual_sha != sha_val.lower():
        errors.append(
            f"{label} SHA-256 mismatch: expected {sha_val.lower()}, actual {actual_sha}."
        )

    info = {
        "path": str(wpath),
        "bytes": actual_bytes,
        "sha256": actual_sha,
        "source_url": spec.get("source_url"),
        "checksum_source": spec.get("checksum_source", "observed_from_official_download"),
    }
    if expected_model_name is not None:
        info["model_name"] = spec.get("model_name", expected_model_name)
    return info, errors


def verify_model_assets(config: dict[str, Any]) -> dict[str, Any]:
    """Verify detector weights (`models/best.pt`) and BOTH leaf-toolkit symptom weights."""
    errors: list[str] = []
    warnings: list[str] = []
    result: dict[str, Any] = {}

    det_info, det_errs = _verify_single_weight_asset(
        config.get("detector_weights"),
        "detector_weights",
    )
    errors.extend(det_errs)
    if det_info is not None:
        result["detector_weights"] = det_info

    leaf_w = config.get("leaf_toolkit_weights")
    if not isinstance(leaf_w, dict):
        errors.append("Config missing 'leaf_toolkit_weights' object.")
    else:
        if leaf_w.get("status") != "verified":
            errors.append(
                f"leaf_toolkit_weights.status is {leaf_w.get('status')!r} "
                "(must be 'verified' after official symptom weights are resolved and hashed)."
            )
        seg_info, seg_errs = _verify_single_weight_asset(
            leaf_w.get("symptoms_seg"),
            "leaf_toolkit_weights.symptoms_seg",
            expected_model_name=AUTHOR_PREDICTOR_MODEL_NAME,
        )
        det_sym_info, det_sym_errs = _verify_single_weight_asset(
            leaf_w.get("symptoms_det"),
            "leaf_toolkit_weights.symptoms_det",
            expected_model_name=AUTHOR_PREDICTOR_MODEL_NAME,
        )
        errors.extend(seg_errs)
        errors.extend(det_sym_errs)
        result["leaf_toolkit_weights"] = {
            "symptoms_seg": seg_info,
            "symptoms_det": det_sym_info,
        }

    return {"passed": len(errors) == 0, "details": result, "errors": errors, "warnings": warnings}


def check_output_root_clean(output_root: Path) -> dict[str, Any]:
    """Reject pre-existing non-empty Output directory to prevent stale-output PASS."""
    resolved = output_root.resolve()
    if resolved.exists():
        if not resolved.is_dir():
            return {
                "passed": False,
                "output_root": str(resolved),
                "error": f"output_root exists and is not a directory: {resolved}",
            }
        existing_entries = sorted(p.name for p in resolved.iterdir())
        if existing_entries:
            return {
                "passed": False,
                "output_root": str(resolved),
                "existing_entries": existing_entries[:20],
                "error": (
                    f"Pre-existing non-empty output_root rejected to prevent stale-output PASS: "
                    f"{resolved} (contains {len(existing_entries)} entries: {existing_entries[:5]}). "
                    "Use a fresh output_root directory."
                ),
            }
    return {"passed": True, "output_root": str(resolved), "existing_entries": []}


def verify_loaded_model_path(
    model_instance: Any,
    expected_spec: dict[str, Any],
    label: str,
) -> dict[str, Any]:
    """Verify the actual `.model_path` attribute exposed by a concrete leaf model."""
    raw_path = getattr(model_instance, "model_path", None)
    if not isinstance(raw_path, (str, Path)) or not str(raw_path).strip():
        raise RuntimeError(
            f"Loaded {label} model does not expose a valid '.model_path' attribute."
        )
    loaded_path = Path(raw_path).resolve()
    if not loaded_path.is_file():
        raise RuntimeError(f"Loaded {label} model_path does not exist on disk: {loaded_path}")

    actual_bytes = loaded_path.stat().st_size
    expected_bytes = expected_spec.get("bytes")
    if isinstance(expected_bytes, int) and actual_bytes != expected_bytes:
        raise RuntimeError(
            f"Loaded {label} model_path byte size mismatch ({loaded_path}): "
            f"expected {expected_bytes}, actual {actual_bytes}."
        )

    actual_sha = compute_sha256(loaded_path)
    expected_sha = str(expected_spec["sha256"]).lower()
    if actual_sha != expected_sha:
        raise RuntimeError(
            f"Loaded {label} model_path SHA-256 mismatch ({loaded_path}): "
            f"expected {expected_sha}, loaded {actual_sha}."
        )

    configured_path = Path(expected_spec["path"]).resolve()
    return {
        "loaded_path": str(loaded_path),
        "configured_path": str(configured_path),
        "same_path": loaded_path == configured_path,
        "sha256": actual_sha,
        "bytes": actual_bytes,
    }


def run_leaf_symptom_models(
    *,
    crop_dir: Path,
    pred_dir: Path,
    seg_spec: dict[str, Any],
    det_spec: dict[str, Any],
    predictor_cls: Any,
    symptoms_det_cls: Any,
    symptoms_seg_cls: Any,
    empty_cache_fn: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Mirror Predictor.predict() for symptoms_det and symptoms_seg with model_path hash checks.

    Predictor.__init__ merges `flattened_leaves` config into `predictor.symptoms_det_params`
    and `predictor.symptoms_seg_params`; Predictor.predict() instantiates local
    SymptomsDetection and SymptomsSegmentation objects. Running them directly here
    preserves all merged config parameters while verifying each instance's actual
    `.model_path` SHA-256 before inference and clearing CUDA cache between models.
    """
    init_kwargs = {
        "config_name": AUTHOR_PREDICTOR_CONFIG_NAME,
        "symptoms_seg_params": {"model_name": seg_spec.get("model_name", AUTHOR_PREDICTOR_MODEL_NAME)},
        "symptoms_det_params": {
            "model_name": det_spec.get("model_name", AUTHOR_PREDICTOR_MODEL_NAME),
            "keypoints_thresh": AUTHOR_PREDICTOR_KEYPOINTS_THRESH,
        },
    }
    predictor = predictor_cls(**init_kwargs)

    det_params = dict(predictor.symptoms_det_params)
    seg_params = dict(predictor.symptoms_seg_params)
    det_export_dir = pred_dir / "symptoms_det" / "pred"
    seg_export_dir = pred_dir / "symptoms_seg" / "pred"
    det_export_dir.mkdir(parents=True, exist_ok=True)
    seg_export_dir.mkdir(parents=True, exist_ok=True)

    det_call_kwargs = {**det_params, "export_pattern_pred": str(det_export_dir)}
    seg_call_kwargs = {**seg_params, "export_pattern_pred": str(seg_export_dir)}

    # 1. SymptomsDetection: instantiate with merged cfg, verify .model_path, predict, clear cache.
    s_det = symptoms_det_cls(**det_call_kwargs)
    det_binding = verify_loaded_model_path(s_det, det_spec, "symptoms_det")
    s_det.predict(str(crop_dir))
    del s_det
    if empty_cache_fn is not None:
        empty_cache_fn()

    # 2. SymptomsSegmentation: instantiate with merged cfg, verify .model_path, predict, clear cache.
    s_seg = symptoms_seg_cls(**seg_call_kwargs)
    seg_binding = verify_loaded_model_path(s_seg, seg_spec, "symptoms_seg")
    s_seg.predict(str(crop_dir))
    del s_seg
    if empty_cache_fn is not None:
        empty_cache_fn()

    return {
        "effective_kwargs": {
            "predictor_init": init_kwargs,
            "merged_symptoms_det_params": det_params,
            "merged_symptoms_seg_params": seg_params,
            "crop_dir": str(crop_dir),
            "symptoms_det_export_pattern_pred": str(det_export_dir),
            "symptoms_seg_export_pattern_pred": str(seg_export_dir),
            "loaded_model_binding": {
                "symptoms_det": det_binding,
                "symptoms_seg": seg_binding,
            },
        },
        "deviation": (
            "Instantiated Predictor(config_name='flattened_leaves', ...) to merge author config "
            "(preserving keypoints_thresh=0.18 and tracking_latest), then ran SymptomsDetection and "
            "SymptomsSegmentation directly under unified Output/<leaf_UID>/predictions/ so each "
            "concrete model's `.model_path` SHA-256 is verified before predict() and CUDA cache is cleared."
        ),
    }


def validate_yolo_label_file(
    label_path: Path,
    *,
    min_marks: int = AUTHOR_MIN_REFERENCE_MARKS,
) -> dict[str, Any]:
    """Validate one YOLO pose reference-mark label file required by RoiAligner."""
    errors: list[str] = []
    if not label_path.is_file():
        return {"passed": False, "path": str(label_path), "mark_count": 0, "errors": ["Label file missing."]}

    lines = [line.strip() for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    valid_rows = 0
    for idx, line in enumerate(lines):
        cols = line.split()
        # RoiAligner.py#L140-L142 reads coords.iloc[:, 5] and coords.iloc[:, 6]
        if len(cols) < 7:
            errors.append(
                f"{label_path.name} line {idx + 1} has {len(cols)} columns; RoiAligner requires >= 7 columns (indices 5 and 6)."
            )
            continue
        try:
            x_norm = float(cols[5])
            y_norm = float(cols[6])
        except ValueError:
            errors.append(f"{label_path.name} line {idx + 1} has non-numeric keypoint coordinates.")
            continue
        if not (math.isfinite(x_norm) and math.isfinite(y_norm) and 0.0 <= x_norm <= 1.0 and 0.0 <= y_norm <= 1.0):
            errors.append(f"{label_path.name} line {idx + 1} keypoint outside normalized [0, 1] range.")
            continue
        valid_rows += 1

    if valid_rows < min_marks:
        errors.append(
            f"{label_path.name} has {valid_rows} valid reference marks (< {min_marks} required by RoiAligner.py#L159)."
        )

    return {
        "passed": len(errors) == 0,
        "path": str(label_path),
        "mark_count": valid_rows,
        "errors": errors,
    }


def stage_isolated_raw_dir(verified_files: list[dict[str, Any]], staging_dir: Path) -> Path:
    """Create a clean staging directory exposing ONLY manifest-verified raw .JPG files.

    Uses symlinks when supported (Linux/Colab), falling back to read-only copies
    so original raw files are never mutated and non-target files cannot leak into
    RoiAligner.get_series().
    """
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)
    for item in verified_files:
        src = Path(item["path"])
        dst = staging_dir / item["filename"]
        try:
            os.symlink(src, dst)
        except OSError:
            shutil.copy2(src, dst)
    return staging_dir


def verify_raw_inputs_preserved(verified_files: list[dict[str, Any]]) -> dict[str, Any]:
    """Confirm every raw input file still matches its pre-run byte size and SHA-256."""
    errors: list[str] = []
    for item in verified_files:
        fpath = Path(item["path"])
        if not fpath.is_file():
            errors.append(f"Raw input disappeared after run: {fpath}")
            continue
        if fpath.stat().st_size != item["bytes"]:
            errors.append(f"Raw input byte count changed: {fpath}")
            continue
        if compute_sha256(fpath) != item["sha256"]:
            errors.append(f"Raw input SHA-256 changed: {fpath}")
    return {"passed": len(errors) == 0, "checked_files": len(verified_files), "errors": errors}


def _check_runtime_platform(allow_non_linux: bool) -> dict[str, Any]:
    sys_name = platform.system()
    is_linux = sys_name == "Linux"
    if is_linux or allow_non_linux:
        return {"passed": True, "system": sys_name, "release": platform.release()}
    return {
        "passed": False,
        "system": sys_name,
        "release": platform.release(),
        "error": (
            f"Heavy K3 execution is unsupported on {sys_name}; run on Google Colab Linux "
            "(or pass --allow-non-linux only for synthetic/offline testing)."
        ),
    }


def run_preflight(
    config: dict[str, Any],
    *,
    allow_non_linux: bool = False,
    check_git_commit: bool = True,
) -> dict[str, Any]:
    """Run all offline preflight checks and write preflight_report.json."""
    started = utc_now_iso()
    config_errors = validate_config(config)
    platform_check = _check_runtime_platform(allow_non_linux or bool(config.get("allow_non_linux", False)))

    manifest_check: dict[str, Any] = {"passed": False, "errors": ["Skipped due to config errors."], "warnings": []}
    toolkit_check: dict[str, Any] = {"passed": False, "errors": ["Skipped due to config errors."], "warnings": []}
    model_check: dict[str, Any] = {"passed": False, "errors": ["Skipped due to config errors."], "warnings": []}

    if not config_errors:
        manifest_path = Path(config["raw_manifest_path"])
        try:
            manifest_data = load_json_file(manifest_path)
            manifest_check = validate_raw_manifest(
                manifest_data,
                target_leaf_uid=config["target_leaf_uid"],
                year=config["year"],
                expected_width=int(config.get("expected_raw_width", EXPECTED_RAW_WIDTH)),
                expected_height=int(config.get("expected_raw_height", EXPECTED_RAW_HEIGHT)),
            )
        except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
            manifest_check = {"passed": False, "errors": [str(exc)], "warnings": [], "files": []}

        toolkit_check = verify_toolkit_checkout(
            Path(config["toolkit_dir"]),
            expected_commit=config.get("expected_toolkit_commit", EXPECTED_TOOLKIT_COMMIT),
            check_git_commit=check_git_commit,
        )
        model_check = verify_model_assets(config)

    output_root = Path(config.get("output_root", "Output"))
    output_clean_check = check_output_root_clean(output_root)
    telemetry_dir = Path(config.get("telemetry_dir", "telemetry"))
    telemetry_dir.mkdir(parents=True, exist_ok=True)

    # Compare manifest stems against optional local RDS reference stems (informational only).
    rds_comparison: dict[str, Any] | None = None
    ref_stems = config.get("reference_rds_stems")
    if isinstance(ref_stems, list) and manifest_check.get("files"):
        manifest_stems = sorted(item["stem"] for item in manifest_check["files"])
        ref_set = set(ref_stems)
        man_set = set(manifest_stems)
        rds_comparison = {
            "note": "Informational comparison only; processed RDS stems are not assumed to be the complete raw sequence.",
            "manifest_frame_count": len(manifest_stems),
            "reference_rds_stem_count": len(ref_stems),
            "in_manifest_only": sorted(man_set - ref_set),
            "in_reference_rds_only": sorted(ref_set - man_set),
        }

    passed = (
        len(config_errors) == 0
        and platform_check["passed"]
        and output_clean_check["passed"]
        and manifest_check["passed"]
        and toolkit_check["passed"]
        and model_check["passed"]
    )

    report = {
        "command": "preflight",
        "crop_coordinate_mode": config.get("crop_coordinate_mode", "author_legacy"),
        "timestamp_utc": started,
        "passed": passed,
        "target_leaf_uid": config.get("target_leaf_uid"),
        "year": config.get("year"),
        "stage_order_2023": list(STAGE_ORDER_2023),
        "skipped_stages_2023": {"02_crop": "Intentionally skipped for 2023 per 02_crop.py"},
        "runner_sha256": compute_sha256(Path(__file__).resolve()),
        "python_version": sys.version,
        "platform": platform_check,
        "gpu": query_gpu_telemetry(),
        "ram": query_ram_telemetry(),
        "disk_output_root": query_disk_telemetry(output_root),
        "output_root_clean": output_clean_check,
        "config_errors": config_errors,
        "raw_manifest": manifest_check,
        "reference_rds_comparison": rds_comparison,
        "toolkit": toolkit_check,
        "models": model_check,
        "known_author_code_behaviors": list(KNOWN_AUTHOR_CODE_BEHAVIORS),
    }

    report_path = telemetry_dir / "preflight_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    report["report_path"] = str(report_path)
    return report


def _ensure_toolkit_on_syspath(toolkit_dir: Path) -> None:
    resolved = str(toolkit_dir.resolve())
    if resolved not in sys.path:
        sys.path.insert(0, resolved)


def _exec_stage_01_detect(
    *,
    staged_image_paths: list[str],
    detector_weights_path: Path,
    output_root: Path,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Run YOLO reference-mark detector on manifest-restricted paths with author 2023 kwargs."""
    from ultralytics import YOLO  # Lazy import (heavy dependency)

    detect_project = output_root / "detect"
    detect_project.mkdir(parents=True, exist_ok=True)
    kwargs: dict[str, Any] = {
        "conf": AUTHOR_YOLO_CONF,
        "save_txt": AUTHOR_YOLO_SAVE_TXT,
        "save_conf": AUTHOR_YOLO_SAVE_CONF,
        "project": str(detect_project),
        "name": "predict",
        "exist_ok": True,
    }
    if config.get("device") is not None:
        kwargs["device"] = config["device"]

    model = YOLO(str(detector_weights_path))
    model.predict(staged_image_paths, **kwargs)

    labels_dir = detect_project / "predict" / "labels"
    return {
        "effective_kwargs": kwargs,
        "labels_dir": str(labels_dir),
        "deviation": (
            "Invoked YOLO(weights).predict(manifest_paths, project=Output/detect, name='predict', exist_ok=True) "
            "directly instead of 01_detect.py os.chdir('raw/2023/...') so raw/ is never mutated and "
            "only manifest-verified frames are processed. Preserves conf=0.3, save_txt=True, save_conf=True."
        ),
    }


@contextmanager
def _sift_api_compat(toolkit_dir: Path):
    """Temporarily use the public SIFT factory when the old contrib alias is absent."""
    import ast
    import importlib
    import textwrap
    import cv2

    metadata = {"opencv_version": getattr(cv2, "__version__", None),
                "sift_api_compat_applied": False, "contrast_threshold": 0.04}
    if callable(getattr(getattr(cv2, "xfeatures2d", None), "SIFT_create", None)):
        metadata["factory"] = "cv2.xfeatures2d.SIFT_create"
        yield metadata
        return
    if not callable(getattr(cv2, "SIFT_create", None)):
        raise RuntimeError("OpenCV provides neither the old SIFT alias nor cv2.SIFT_create")
    cv2.SIFT_create(contrastThreshold=0.04)
    module = importlib.import_module("utils.Stitcher")
    path = Path(toolkit_dir).resolve() / "utils/Stitcher.py"
    if Path(module.__file__).resolve() != path:
        raise RuntimeError("Stitcher was imported from a different toolkit checkout")
    source = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    digest = hashlib.sha256(source.encode()).hexdigest()
    if digest != "ec73653e4f951705c0dfd4b4f785679722790bdcb149f00cd10a94bfaa8e5dcf":
        raise RuntimeError("Stitcher source differs from the verified pinned version")
    cls = next(node for node in ast.parse(source).body if isinstance(node, ast.ClassDef) and node.name == "Stitcher")
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "detectAndDescribe")
    body = textwrap.dedent("".join(source.splitlines(keepends=True)[method.lineno - 1:method.end_lineno]))
    old_factory = "cv2.xfeatures2d.SIFT_create"
    if body.count(old_factory) != 1:
        raise RuntimeError("Expected one pinned SIFT factory call")
    namespace = dict(vars(module))
    exec(compile(body.replace(old_factory, "cv2.SIFT_create"), str(path) + ":sift_adapter", "exec"), namespace)
    original = module.Stitcher.detectAndDescribe
    metadata.update(sift_api_compat_applied=True, factory="cv2.SIFT_create", stitcher_sha256=digest)
    module.Stitcher.detectAndDescribe = namespace["detectAndDescribe"]
    try:
        yield metadata
    finally:
        module.Stitcher.detectAndDescribe = original


def _exec_stage_03_align_img(
    *,
    toolkit_dir: Path,
    labels_dir: Path,
    staged_raw_dir: Path,
    output_root: Path,
    correct_crop_coordinates: bool = False,
) -> dict[str, Any]:
    """Run author 2023 RoiAligner in-process via explicit class API."""
    import numpy as np  # Lazy import

    numpy_nan_alias_added = False
    if not hasattr(np, "NAN"):
        np.NAN = np.nan
        numpy_nan_alias_added = True

    _ensure_toolkit_on_syspath(toolkit_dir)
    from Processors.RoiAligner import RoiAligner  # Lazy import

    init_kwargs = {
        "path_labels": str(labels_dir),
        "path_images": str(staged_raw_dir),
        "path_output": str(output_root),
        "n_cpus": 1,
    }
    with _sift_api_compat(toolkit_dir) as sift_compat:
        aligner = RoiAligner(**init_kwargs)
        aligner.prepare_workspace()
        label_series, image_series = aligner.get_series()
        if len(label_series) != 1 or len(image_series) != 1:
            raise RuntimeError(
                f"Expected exactly 1 sequence in RoiAligner.get_series(), found "
                f"{len(label_series)} label series and {len(image_series)} image series."
            )
        work_q: queue.Queue[Any] = queue.Queue()
        result_q: queue.Queue[Any] = queue.Queue()
        work_q.put({"lseries": label_series[0], "iseries": image_series[0]})
        work_q.put("STOP")
        aligner.process_series(work_q, result_q)

    crop_correction = None
    if correct_crop_coordinates:
        from k3_crop_coordinates import regenerate_inference_crops
        uid = extract_leaf_uid_from_filename(Path(image_series[0][0]).name)
        crop_correction = regenerate_inference_crops(staged_raw_dir, output_root / uid)

    effective_kwargs = {
        **init_kwargs,
        "numpy_version": getattr(np, "__version__", None),
        "numpy_nan_alias_added": numpy_nan_alias_added,
        "crop_coordinate_correction": crop_correction,
        "sift_compat": sift_compat,
    }
    deviation = (
        "Called RoiAligner.prepare_workspace(), get_series(), and process_series() in-process with n_cpus=1 "
        "and unified Output root. Avoids deadlock in unmodified RoiAligner.process_all() at commit "
        "d580937d (where process_series never calls result.put()) while executing the exact author alignment code."
    )
    if numpy_nan_alias_added:
        deviation += (
            " Restored legacy NumPy 1.x constant alias numpy.NAN = numpy.nan for NumPy 2 compatibility "
            "with unmodified author utils/base.py#L553 (no algorithm or threshold change)."
        )
    if crop_correction is not None:
        deviation += (
            " Replaced newly generated inference crops using original-image ROI coordinates "
            "(inverse affine projection), fixed 2048-pixel height and recorded crop origins. "
            "This is an explicit coordinate correction, not an exact reproduction of author crop placement."
        )
    if sift_compat["sift_api_compat_applied"]:
        deviation += (" Temporarily replaced the removed cv2.xfeatures2d.SIFT_create alias with cv2.SIFT_create "
                      "in the pinned Stitcher method, retaining contrastThreshold=0.04; restored the method on exit.")

    return {
        "effective_kwargs": effective_kwargs,
        "deviation": deviation,
    }


def _exec_stage_04_predict(
    *,
    output_root: Path,
    target_leaf_uid: str,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Run SymptomsDetection and SymptomsSegmentation using Predictor-merged config."""
    import torch  # Lazy import
    from leaf.inference import Predictor  # Lazy import
    from leaf.models import SymptomsDetection, SymptomsSegmentation  # Lazy import

    leaf_w = config["leaf_toolkit_weights"]

    def _empty_cuda_cache() -> None:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return run_leaf_symptom_models(
        crop_dir=output_root / target_leaf_uid / "crop",
        pred_dir=output_root / target_leaf_uid / "predictions",
        seg_spec=leaf_w["symptoms_seg"],
        det_spec=leaf_w["symptoms_det"],
        predictor_cls=Predictor,
        symptoms_det_cls=SymptomsDetection,
        symptoms_seg_cls=SymptomsSegmentation,
        empty_cache_fn=_empty_cuda_cache,
    )


def _exec_stage_05_align_msk(
    *,
    toolkit_dir: Path,
    output_root: Path,
    target_leaf_uid: str,
    correct_crop_coordinates: bool = False,
) -> dict[str, Any]:
    """Run author Processors.MaskAligner.transform_mask with deterministic stem pairing."""
    _ensure_toolkit_on_syspath(toolkit_dir)
    if correct_crop_coordinates:
        from functools import partial
        from k3_crop_coordinates import corrected_transform_mask
        transform_mask = partial(corrected_transform_mask, toolkit_dir=toolkit_dir)
    else:
        from Processors.MaskAligner import transform_mask  # Lazy import

    seq_dir = output_root / target_leaf_uid
    piecewise_stems = sorted(p.stem for p in (seq_dir / "result" / "piecewise").glob("*.JPG"))
    if not piecewise_stems:
        raise RuntimeError(f"No aligned piecewise JPGs found under {seq_dir / 'result' / 'piecewise'}.")

    seg_by_stem = {p.stem: p for p in (seq_dir / "predictions" / "symptoms_seg" / "pred").glob("*.png")}
    det_by_stem = {p.stem: p for p in (seq_dir / "predictions" / "symptoms_det" / "pred").glob("*.png")}

    missing_seg = sorted(set(piecewise_stems) - set(seg_by_stem))
    missing_det = sorted(set(piecewise_stems) - set(det_by_stem))
    if missing_seg or missing_det:
        raise RuntimeError(
            f"Missing prediction masks for aligned frames: missing_seg={missing_seg}, missing_det={missing_det}."
        )

    processed_stems: list[str] = []
    for stem in piecewise_stems:
        if correct_crop_coordinates:
            transform_mask(base_dir=str(output_root), path_to_seg_mask=str(seg_by_stem[stem]),
                           path_to_det_mask=str(det_by_stem[stem]), n_classes=AUTHOR_MASK_N_CLASSES,
                           kpt_cls=AUTHOR_MASK_KPT_CLS)
        else:
            transform_mask(str(output_root), str(seg_by_stem[stem]), str(det_by_stem[stem]),
                           AUTHOR_MASK_N_CLASSES, AUTHOR_MASK_KPT_CLS)
        processed_stems.append(stem)

    return {
        "effective_kwargs": {
            "base_dir": str(output_root),
            "n_classes": AUTHOR_MASK_N_CLASSES,
            "kpt_cls": list(AUTHOR_MASK_KPT_CLS),
            "stems_count": len(processed_stems),
            "crop_coordinate_mode": "original_roi_v1" if correct_crop_coordinates else "author_legacy",
        },
        "deviation": (
            "Paired symptoms_seg and symptoms_det masks explicitly by sorted stem and invoked transform_mask() "
            "serially under unified Output root instead of unsorted glob zip in 05_align_msk.py."
            + (" Applied a source-guarded in-memory adapter to embed masks at the recorded original-image crop origin; "
               "author files, mask classes and subsequent alignment steps remain unchanged."
               if correct_crop_coordinates else "")
        ),
    }


def ensure_numpy_in1d_compat(np_module: Any | None = None) -> dict[str, Any]:
    """Attach a NumPy 1.x-compatible ``in1d`` wrapper only when ``np.in1d`` is absent.

    Preserves historical ``np.in1d(ar1, ar2, assume_unique=False, invert=False, *, kind=None)``
    semantics: flattens ``ar1`` via ``np.asarray(ar1).ravel()`` and returns a 1D boolean
    ndarray, forwarding ``assume_unique``, ``invert``, and ``kind`` to ``np.isin``.
    """
    if np_module is None:
        import numpy as np_module  # Lazy import

    numpy_version = getattr(np_module, "__version__", None)
    if hasattr(np_module, "in1d"):
        return {
            "numpy_version": numpy_version,
            "numpy_in1d_compat_added": False,
            "implementation": "native_numpy_in1d",
        }

    def _compat_in1d(
        ar1: Any,
        ar2: Any,
        assume_unique: bool = False,
        invert: bool = False,
        *,
        kind: str | None = None,
    ) -> Any:
        ar1_1d = np_module.asarray(ar1).ravel()
        return np_module.isin(
            ar1_1d,
            ar2,
            assume_unique=assume_unique,
            invert=invert,
            kind=kind,
        )

    _compat_in1d.__name__ = "in1d"
    np_module.in1d = _compat_in1d
    return {
        "numpy_version": numpy_version,
        "numpy_in1d_compat_added": True,
        "implementation": "compat_ravel_plus_isin(ar1, ar2, assume_unique=False, invert=False, *, kind=None)",
    }


def _detect_int8_scalar_255_overflow(np_module: Any) -> bool:
    """Return True when NEP 50 rejects multiplying an ``int8`` array by Python int 255."""
    try:
        _ = np_module.ones((1,), dtype="int8") * 255
        return False
    except OverflowError:
        return True


def ensure_select_roi_numpy2_compat(
    lesion_module: Any,
    *,
    np_module: Any | None = None,
    cv2_module: Any | None = None,
) -> dict[str, Any]:
    """Wrap ``lesion_module.select_roi`` in-memory only when ``int8 * 255`` raises OverflowError.

    In legacy NumPy 1.x, ``utils/lesion.py#L56`` (``np.ones(img.shape).astype('int8') * 255``)
    promoted ``int8`` + scalar ``255`` to ``np.int16`` with all entries equal to ``255``.
    NumPy 2.x (NEP 50) raises ``OverflowError: Python integer 255 out of bounds for int8``.
    This scoped wrapper preserves the exact legacy ``int16`` dtype and ``255`` fill value
    (not ``uint8``) and all connected-components logic in ``utils/lesion.py#L43-L86``
    without modifying author files on disk or monkey-patching NumPy globally.
    """
    np_mod = np_module if np_module is not None else getattr(lesion_module, "np", None)
    if np_mod is None:
        import numpy as np_mod  # Lazy import

    numpy_version = getattr(np_mod, "__version__", None)
    if not _detect_int8_scalar_255_overflow(np_mod):
        return {
            "numpy_version": numpy_version,
            "select_roi_compat_applied": False,
            "implementation": "native_author_select_roi",
            "empty_img_dtype": "int16",
        }

    cv2_mod = cv2_module if cv2_module is not None else getattr(lesion_module, "cv2", None)
    if cv2_mod is None:
        import cv2 as cv2_mod  # Lazy import

    orig_fn = getattr(lesion_module, "select_roi", None)
    if getattr(orig_fn, "_k3_select_roi_compat_wrapped", False):
        return {
            "numpy_version": numpy_version,
            "select_roi_compat_applied": True,
            "implementation": "scoped_utils_lesion_select_roi_int16_fill_255",
            "empty_img_dtype": "int16",
        }

    def _compat_select_roi(rect: Any, img: Any, mask: Any) -> tuple[Any, Any, list[Any]]:
        x, y, w, h = rect

        # Legacy NumPy 1.x result of `np.ones(img.shape).astype('int8') * 255`:
        # dtype=int16, fill value=255.
        empty_img = np_mod.full(img.shape, 255, dtype=np_mod.int16)
        empty_mask = np_mod.zeros(mask.shape)
        empty_mask_all = np_mod.zeros(mask.shape)

        patch_mask_all = mask[y:y + h, x:x + w]
        n_comps, output, stats, centroids = cv2_mod.connectedComponentsWithStats(
            patch_mask_all, connectivity=8
        )

        if n_comps > 2:
            sizes = list(stats[:, 4][1:])
            max_idx = np_mod.argmax(sizes)
            lesion_mask = np_mod.uint8(np_mod.where(output == max_idx + 1, 255, 0))
            ctr_obj = [centroids[max_idx + 1][0] + x, centroids[max_idx + 1][1] + y]
        else:
            lesion_mask = np_mod.uint8(np_mod.where(output == 1, 255, 0))
            ctr_obj = [centroids[1][0] + x, centroids[1][1] + y]

        empty_img[y:y + h, x:x + w, :] = img[y:y + h, x:x + w, :]
        empty_mask[y:y + h, x:x + w] = lesion_mask
        empty_mask_all[y:y + h, x:x + w] = patch_mask_all

        mask_all = empty_mask_all.astype("uint8")
        return mask_all, empty_img, ctr_obj

    _compat_select_roi._k3_select_roi_compat_wrapped = True  # type: ignore[attr-defined]
    _compat_select_roi._k3_original_select_roi = orig_fn  # type: ignore[attr-defined]
    lesion_module.select_roi = _compat_select_roi
    return {
        "numpy_version": numpy_version,
        "select_roi_compat_applied": True,
        "implementation": "scoped_utils_lesion_select_roi_int16_fill_255",
        "empty_img_dtype": "int16",
    }


@contextmanager
def _distance_profile_precision(toolkit_dir: Path, lesion_module: Any, *, enabled: bool):
    """Preserve floating distance samples explicitly; retain uint8 image/mask paths."""
    metadata = {"mode": "float64_v1" if enabled else "author_uint8", "applied": False}
    if not enabled:
        yield metadata
        return
    import ast
    import textwrap
    path = Path(toolkit_dir).resolve() / "utils/lesion.py"
    if Path(lesion_module.__file__).resolve() != path:
        raise RuntimeError("Lesion module comes from a different toolkit checkout")
    source = path.read_text(encoding="utf-8").replace("\r\n", "\n")
    digest = hashlib.sha256(source.encode()).hexdigest()
    if digest != "b367bcfe35abcec928214573bca1f57a6bec891dbce47988e0ac9b6e2806c013":
        raise RuntimeError("Lesion source differs from the pinned version")
    function = next(node for node in ast.parse(source).body if isinstance(node, ast.FunctionDef)
                    and node.name == "extract_normals_pixel_values")
    body = textwrap.dedent("".join(source.splitlines(keepends=True)[function.lineno - 1:function.end_lineno]))
    old = "line_scan = np.zeros([max_length_contour, 1], dtype=np.uint8)"
    if body.count(old) != 1:
        raise RuntimeError("Expected exactly one pinned scalar profile allocation")
    new = "line_scan = np.zeros([max_length_contour, 1], dtype=(np.float64 if np.issubdtype(img.dtype, np.floating) else np.uint8))"
    namespace = dict(vars(lesion_module))
    exec(compile(body.replace(old, new), str(path) + ":distance_precision_adapter", "exec"), namespace)
    original = lesion_module.extract_normals_pixel_values
    lesion_module.extract_normals_pixel_values = namespace["extract_normals_pixel_values"]
    metadata.update(applied=True, source_sha256=digest, dtype="float64 for floating 2-D maps; uint8 otherwise")
    try:
        yield metadata
    finally:
        lesion_module.extract_normals_pixel_values = original


def _exec_stage_06_track(
    *,
    toolkit_dir: Path,
    output_root: Path,
    target_leaf_uid: str,
    preserve_distance_profiles: bool = False,
) -> dict[str, Any]:
    """Run author Processors.SymptomTracker in-process under unified Output root."""
    in1d_compat = ensure_numpy_in1d_compat()
    _ensure_toolkit_on_syspath(toolkit_dir)
    from utils import lesion as lesion_utils  # Lazy import
    from Processors.SymptomTracker import SymptomTracker  # Lazy import

    orig_select_roi = getattr(lesion_utils, "select_roi", None)
    select_roi_compat = ensure_select_roi_numpy2_compat(lesion_utils)

    seq_dir = output_root / target_leaf_uid
    init_kwargs = {
        "path_aligned_masks": str(seq_dir / "mask_aligned" / "piecewise"),
        "path_images": str(seq_dir / "result" / "piecewise"),
        "path_kpts": str(seq_dir / "keypoints"),
        "path_output": str(output_root / "ts"),
        "n_cpus": 1,
    }
    try:
        tracker = SymptomTracker(**init_kwargs)
        tracker.prepare_workspace()
        mask_series, image_series = tracker.get_series()
        if len(mask_series) != 1 or len(image_series) != 1:
            raise RuntimeError(
                f"Expected exactly 1 sequence in SymptomTracker.get_series(), found "
                f"{len(mask_series)} mask series and {len(image_series)} image series."
            )

        work_q: queue.Queue[Any] = queue.Queue()
        result_q: queue.Queue[Any] = queue.Queue()
        work_q.put({"mseries": mask_series[0], "iseries": image_series[0]})
        work_q.put("STOP")
        with _distance_profile_precision(toolkit_dir, lesion_utils, enabled=preserve_distance_profiles) as distance_profile:
            tracker.process_series(work_q, result_q)

        completed_id = result_q.get_nowait() if not result_q.empty() else None
        if completed_id != target_leaf_uid:
            raise RuntimeError(
                f"SymptomTracker did not report completion for target {target_leaf_uid!r} (got {completed_id!r})."
            )
    finally:
        if select_roi_compat["select_roi_compat_applied"] and orig_select_roi is not None:
            lesion_utils.select_roi = orig_select_roi

    effective_kwargs = {
        **init_kwargs,
        "numpy_version": in1d_compat["numpy_version"],
        "numpy_in1d_compat_added": in1d_compat["numpy_in1d_compat_added"],
        "numpy_in1d_compat_implementation": in1d_compat["implementation"],
        "select_roi_compat_applied": select_roi_compat["select_roi_compat_applied"],
        "select_roi_compat_implementation": select_roi_compat["implementation"],
        "select_roi_empty_img_dtype": select_roi_compat["empty_img_dtype"],
        "distance_profile": distance_profile,
    }
    deviation = (
        "Targeted single sequence under unified Output/<leaf_UID>/ and invoked SymptomTracker.process_series() "
        "in-process with n_cpus=1 so exceptions surface cleanly. Preserves unmodified author tracking code "
        "including SymptomTracker.py#L172 (frame_ != 153 vs insect pixel 127)."
    )
    if in1d_compat["numpy_in1d_compat_added"]:
        deviation += (
            " Added NumPy 2 compatibility wrapper numpy.in1d(ar1, ar2, assume_unique=False, invert=False, *, kind=None) "
            "via np.asarray(ar1).ravel() + np.isin(...) for unmodified author utils/base.py#L877 "
            "(no algorithm or threshold change)."
        )
    if select_roi_compat["select_roi_compat_applied"]:
        deviation += (
            " Applied scoped in-memory NumPy 2 (NEP 50) compatibility wrapper on utils.lesion.select_roi() "
            "replacing only utils/lesion.py#L56 overflow `np.ones(img.shape).astype('int8') * 255` with legacy "
            "NumPy 1.x equivalent `np.full(img.shape, 255, dtype=np.int16)` (restored on exit; no global NumPy patch "
            "or author file/algorithm/threshold change)."
        )
    if distance_profile["applied"]:
        deviation += (" Explicit precision correction: floating 2-D distance profiles retain float64 samples above255 "
                      "before the author's existing int32 filtering; RGB/mask allocations and thresholds are unchanged. "
                      "This can change normal selection relative to legacy uint8 truncation/wrap and is not a bitwise reproduction.")

    return {
        "effective_kwargs": effective_kwargs,
        "deviation": deviation,
    }


def _validate_stage_01_outputs(
    output_root: Path,
    manifest_stems: list[str],
    min_marks: int,
    min_usable_frames: int = 2,
) -> dict[str, Any]:
    """Validate Stage 01 YOLO labels; log <7-mark frames as skipped like RoiAligner.py#L159."""
    labels_dir = output_root / "detect" / "predict" / "labels"
    errors: list[str] = []
    warnings: list[str] = []
    per_frame: list[dict[str, Any]] = []
    skipped_insufficient: list[dict[str, Any]] = []
    usable_stems: list[str] = []

    if not labels_dir.is_dir():
        return {
            "passed": False,
            "labels_dir": str(labels_dir),
            "count": 0,
            "usable_frame_count": 0,
            "skipped_insufficient_marks": [],
            "errors": ["Labels dir missing."],
            "warnings": [],
        }

    label_files = sorted(labels_dir.glob("*.txt"))
    observed_stems = sorted(p.stem for p in label_files)
    observed_set = set(observed_stems)
    manifest_set = set(manifest_stems)

    extra_stems = sorted(observed_set - manifest_set)
    if extra_stems:
        errors.append(f"Stage 01 produced unexpected extra label files: {extra_stems}")

    # Manifest frames with no label file written (0 detections at conf=0.3) are logged as skipped.
    missing_stems = sorted(manifest_set - observed_set)
    for mstem in missing_stems:
        entry = {"stem": mstem, "mark_count": 0, "reason": "no_label_file_written"}
        skipped_insufficient.append(entry)
        warnings.append(f"Stage 01 frame {mstem} produced no detections (0 marks; skipped like RoiAligner).")

    for lf in label_files:
        check = validate_yolo_label_file(lf, min_marks=min_marks)
        per_frame.append(check)
        format_errors = [
            e for e in check["errors"] if "valid reference marks" not in e
        ]
        if format_errors:
            errors.extend(format_errors)
            continue
        if check["mark_count"] < min_marks:
            skipped_insufficient.append(
                {
                    "stem": lf.stem,
                    "mark_count": check["mark_count"],
                    "reason": f"fewer_than_{min_marks}_reference_marks",
                }
            )
            warnings.append(
                f"Stage 01 frame {lf.stem} has {check['mark_count']} marks (< {min_marks}); "
                "logged as skipped to match RoiAligner.py#L159."
            )
        else:
            usable_stems.append(lf.stem)

    if len(usable_stems) < min_usable_frames:
        errors.append(
            f"Stage 01 produced {len(usable_stems)} usable frame(s) with >= {min_marks} marks "
            f"(< min_aligned_frames={min_usable_frames})."
        )

    return {
        "passed": len(errors) == 0,
        "labels_dir": str(labels_dir),
        "count": len(label_files),
        "stems": observed_stems,
        "usable_frame_count": len(usable_stems),
        "usable_stems": sorted(usable_stems),
        "skipped_insufficient_marks": skipped_insufficient,
        "per_frame": per_frame,
        "errors": errors,
        "warnings": warnings,
    }


def _validate_stage_03_outputs(
    output_root: Path,
    target_leaf_uid: str,
    manifest_stems: list[str],
    min_aligned_frames: int,
    correct_crop_coordinates: bool = False,
    expected_raw_hashes: dict[str, str] | None = None,
) -> dict[str, Any]:
    seq_dir = output_root / target_leaf_uid
    errors: list[str] = []
    crop_stems = sorted(p.stem for p in (seq_dir / "crop").glob("*.JPG")) if (seq_dir / "crop").is_dir() else []
    pw_stems = (
        sorted(p.stem for p in (seq_dir / "result" / "piecewise").glob("*.JPG"))
        if (seq_dir / "result" / "piecewise").is_dir()
        else []
    )
    roi_json_stems = sorted(p.stem for p in (seq_dir / "roi").glob("*.json")) if (seq_dir / "roi").is_dir() else []
    kpt_stems = (
        sorted(p.stem for p in (seq_dir / "keypoints").glob("*.txt"))
        if (seq_dir / "keypoints").is_dir()
        else []
    )

    if len(pw_stems) < min_aligned_frames:
        errors.append(
            f"Stage 03 produced {len(pw_stems)} aligned piecewise frames (< min_aligned_frames={min_aligned_frames})."
        )
    if not crop_stems:
        errors.append("Stage 03 produced zero inference crops.")

    manifest_set = set(manifest_stems)
    unexpected_pw = sorted(set(pw_stems) - manifest_set)
    if unexpected_pw:
        errors.append(f"Stage 03 aligned frames outside manifest: {unexpected_pw}")

    missing_crops = sorted(set(pw_stems) - set(crop_stems))
    missing_roi = sorted(set(pw_stems) - set(roi_json_stems))
    if missing_crops:
        errors.append(f"Stage 03 missing crop JPGs for aligned stems: {missing_crops}")
    if missing_roi:
        errors.append(f"Stage 03 missing roi JSONs for aligned stems: {missing_roi}")

    # Every aligned frame after the first reference frame needs a keypoints/<stem>.txt for SymptomTracker.
    if len(pw_stems) > 1:
        expected_kpt_stems = set(pw_stems[1:])
        missing_kpts = sorted(expected_kpt_stems - set(kpt_stems))
        if missing_kpts:
            errors.append(f"Stage 03 missing keypoints files required by Stage 06: {missing_kpts}")

    unmatched_proj = (
        [l.strip() for l in (output_root / "unmatched_projective.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
        if (output_root / "unmatched_projective.txt").is_file()
        else []
    )
    unmatched_pw = (
        [l.strip() for l in (output_root / "unmatched_piecewise.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
        if (output_root / "unmatched_piecewise.txt").is_file()
        else []
    )

    crop_check = None
    if correct_crop_coordinates:
        from k3_crop_coordinates import validate_crop_metadata
        crop_check = validate_crop_metadata(seq_dir, pw_stems, expected_raw_hashes=expected_raw_hashes)
        errors.extend(crop_check["errors"])
        missing_aligned = sorted(manifest_set - set(pw_stems))
        if missing_aligned:
            errors.append(f"Corrected full-sequence run is missing manifest frames: {missing_aligned}")

    return {
        "passed": len(errors) == 0,
        "crop_count": len(crop_stems),
        "piecewise_aligned_count": len(pw_stems),
        "piecewise_stems": pw_stems,
        "roi_json_count": len(roi_json_stems),
        "keypoints_count": len(kpt_stems),
        "crop_coordinate_check": crop_check,
        "unmatched_projective": unmatched_proj,
        "unmatched_piecewise": unmatched_pw,
        "errors": errors,
    }


def _validate_stage_04_outputs(output_root: Path, target_leaf_uid: str, aligned_stems: list[str]) -> dict[str, Any]:
    pred_dir = output_root / target_leaf_uid / "predictions"
    seg_dir = pred_dir / "symptoms_seg" / "pred"
    det_dir = pred_dir / "symptoms_det" / "pred"
    errors: list[str] = []

    seg_stems = sorted(p.stem for p in seg_dir.glob("*.png")) if seg_dir.is_dir() else []
    det_stems = sorted(p.stem for p in det_dir.glob("*.png")) if det_dir.is_dir() else []

    if not seg_stems:
        errors.append("Stage 04 produced zero symptoms_seg PNG predictions.")
    if not det_stems:
        errors.append("Stage 04 produced zero symptoms_det PNG predictions.")

    missing_seg = sorted(set(aligned_stems) - set(seg_stems))
    missing_det = sorted(set(aligned_stems) - set(det_stems))
    if missing_seg:
        errors.append(f"Stage 04 missing symptoms_seg predictions for aligned stems: {missing_seg}")
    if missing_det:
        errors.append(f"Stage 04 missing symptoms_det predictions for aligned stems: {missing_det}")

    return {
        "passed": len(errors) == 0,
        "symptoms_seg_count": len(seg_stems),
        "symptoms_det_count": len(det_stems),
        "errors": errors,
    }


def _validate_stage_05_outputs(output_root: Path, target_leaf_uid: str, aligned_stems: list[str]) -> dict[str, Any]:
    mask_dir = output_root / target_leaf_uid / "mask_aligned" / "piecewise"
    errors: list[str] = []

    mask_files = sorted(mask_dir.glob("*.png")) if mask_dir.is_dir() else []
    mask_stems = sorted(p.stem for p in mask_files)
    if not mask_stems:
        errors.append("Stage 05 produced zero aligned PNG masks.")

    missing_masks = sorted(set(aligned_stems) - set(mask_stems))
    extra_masks = sorted(set(mask_stems) - set(aligned_stems))
    if missing_masks:
        errors.append(f"Stage 05 missing aligned masks for stems: {missing_masks}")
    if extra_masks:
        errors.append(f"Stage 05 produced unexpected aligned masks: {extra_masks}")

    for mf in mask_files:
        try:
            w, h = read_image_dimensions(mf)
            if w <= 0 or h <= 0:
                errors.append(f"Aligned mask has invalid dimensions ({w}x{h}): {mf.name}")
            from PIL import Image
            with Image.open(mf) as image:
                if image.mode != "L":
                    errors.append(f"Aligned mask must be 8-bit grayscale: {mf.name} ({image.mode})")
                    continue
                histogram = image.histogram()
            nonzero = sum(histogram[1:])
            if nonzero == 0:
                errors.append(f"Aligned mask has zero non-background area; tracking denominator would be zero: {mf.name}")
            elif nonzero == histogram[127]:
                errors.append(f"Aligned mask has zero non-insect area; density denominator would be zero: {mf.name}")
        except (ValueError, OSError, ImportError) as exc:
            errors.append(f"Unreadable aligned mask PNG {mf.name}: {exc}")

    return {
        "passed": len(errors) == 0,
        "aligned_mask_count": len(mask_stems),
        "aligned_mask_stems": mask_stems,
        "errors": errors,
    }


def _validate_csv_table(
    path: Path,
    required_columns: tuple[str, ...],
    *,
    require_single_row: bool = False,
) -> tuple[list[dict[str, str]], list[str]]:
    errors: list[str] = []
    if not path.is_file() or path.stat().st_size == 0:
        return [], [f"CSV output missing or empty: {path.name}"]

    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        fieldnames = reader.fieldnames or []
        missing_cols = [col for col in required_columns if col not in fieldnames]
        if missing_cols:
            errors.append(f"{path.name} missing required columns: {missing_cols}")
        rows = list(reader)

    if not rows:
        errors.append(f"{path.name} contains zero data rows.")
    elif require_single_row and len(rows) != 1:
        errors.append(f"{path.name} expected 1 leaf summary row, got {len(rows)}.")

    return rows, errors


def _validate_stage_06_outputs(
    output_root: Path,
    target_leaf_uid: str,
    aligned_stems: list[str],
    min_aligned_frames: int,
) -> dict[str, Any]:
    ts_root = output_root / "ts"
    errors: list[str] = []
    warnings: list[str] = []

    if not ts_root.is_dir():
        return {
            "passed": False,
            "leaf_data_count": 0,
            "lesion_data_count": 0,
            "errors": [f"Stage 06 output directory missing: {ts_root}"],
            "warnings": [],
        }

    seq_dirs = sorted(p.name for p in ts_root.iterdir() if p.is_dir())
    if not seq_dirs:
        errors.append("Zero-sequence failure: Output/ts contains no processed leaf sequence directory.")
    if target_leaf_uid not in seq_dirs:
        errors.append(f"Target sequence directory Output/ts/{target_leaf_uid} not found (found {seq_dirs}).")
    unexpected_seqs = [s for s in seq_dirs if s != target_leaf_uid]
    if unexpected_seqs:
        errors.append(f"Unexpected non-target sequence directories in Output/ts: {unexpected_seqs}")

    target_ts_dir = ts_root / target_leaf_uid
    leaf_dir = target_ts_dir / "leaf_data"
    lesion_dir = target_ts_dir / "lesion_data"

    leaf_files = sorted(leaf_dir.glob("*.txt")) if leaf_dir.is_dir() else []
    lesion_files = sorted(lesion_dir.glob("*.txt")) if lesion_dir.is_dir() else []
    leaf_stems = sorted(p.stem for p in leaf_files)
    lesion_stems = sorted(p.stem for p in lesion_files)

    if len(leaf_files) < min_aligned_frames:
        errors.append(
            f"Stage 06 produced {len(leaf_files)} leaf_data files (< min_aligned_frames={min_aligned_frames})."
        )

    missing_leaf = sorted(set(aligned_stems) - set(leaf_stems))
    if missing_leaf:
        warnings.append(
            f"Stage 06 skipped leaf_data for {len(missing_leaf)} aligned frame(s) (e.g. complement_mask IndexError): {missing_leaf}"
        )

    expected_lesion_stems: list[str] = []
    for lf in leaf_files:
        try:
            uid = extract_leaf_uid_from_filename(lf.name)
            if uid != target_leaf_uid:
                errors.append(f"leaf_data file {lf.name} belongs to {uid!r}, not target {target_leaf_uid!r}.")
        except ValueError as exc:
            errors.append(str(exc))

        rows, csv_errs = _validate_csv_table(lf, EXPECTED_LEAF_DATA_COLUMNS, require_single_row=True)
        errors.extend(csv_errs)
        if rows:
            row = rows[0]
            try:
                la_tot = float(row["la_tot"])
                placl = float(row["placl"])
                n_lesion = int(float(row["n_lesion"]))
            except (KeyError, ValueError):
                errors.append(f"{lf.name} has non-numeric la_tot/placl/n_lesion values.")
                continue
            if not (math.isfinite(la_tot) and la_tot > 0):
                errors.append(f"{lf.name} has invalid la_tot={la_tot}.")
            if not (math.isfinite(placl) and 0.0 <= placl <= 1.0):
                errors.append(f"{lf.name} has out-of-range placl={placl}.")
            if n_lesion >= 1:
                expected_lesion_stems.append(lf.stem)

    missing_lesion = sorted(set(expected_lesion_stems) - set(lesion_stems))
    if missing_lesion:
        errors.append(
            f"Stage 06 missing lesion_data files for frames with n_lesion >= 1: {missing_lesion}"
        )

    for lesf in lesion_files:
        _, csv_errs = _validate_csv_table(lesf, EXPECTED_LESION_DATA_MIN_COLUMNS, require_single_row=False)
        errors.extend(csv_errs)

    failed_samples_path = ts_root / "failed_samples.txt"
    failed_samples = (
        [l.strip() for l in failed_samples_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if failed_samples_path.is_file()
        else []
    )
    if failed_samples:
        warnings.append(f"SymptomTracker logged failed_samples.txt entries: {failed_samples}")

    return {
        "passed": len(errors) == 0,
        "sequence_dirs": seq_dirs,
        "leaf_data_count": len(leaf_files),
        "leaf_data_stems": leaf_stems,
        "lesion_data_count": len(lesion_files),
        "lesion_data_stems": lesion_stems,
        "frames_with_n_lesion_ge_1": len(expected_lesion_stems),
        "failed_samples": failed_samples,
        "errors": errors,
        "warnings": warnings,
    }


def run_pipeline(
    config: dict[str, Any],
    *,
    allow_non_linux: bool = False,
    check_git_commit: bool = True,
    stage_executors: dict[str, Callable[..., dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Run preflight, then execute 2023 stages 01->03->04->05->06 with full telemetry."""
    preflight = run_preflight(
        config,
        allow_non_linux=allow_non_linux,
        check_git_commit=check_git_commit,
    )
    telemetry_dir = Path(config.get("telemetry_dir", "telemetry"))
    telemetry_dir.mkdir(parents=True, exist_ok=True)
    run_report_path = telemetry_dir / "run_report.json"
    progress_path = telemetry_dir / "progress.json"

    def _write_progress(
        *,
        status: str,
        passed: bool | None,
        exit_code: int | None,
        started_utc: str,
        finished_utc: str | None,
        current_stage: str | None,
        stages: list[dict[str, Any]],
        output_root_str: str | None,
        aborted_at: str | None = None,
        total_wall_seconds: float | None = None,
        raw_inputs_preserved: dict[str, Any] | None = None,
        report_path: str | None = None,
    ) -> None:
        completed = [st["stage"] for st in stages if st.get("status") == "PASS"]
        failed_stages = [st["stage"] for st in stages if st.get("status") == "FAIL"]
        payload: dict[str, Any] = {
            "schema_version": 1,
            "command": "run",
            "crop_coordinate_mode": config.get("crop_coordinate_mode", "author_legacy"),
            "status": status,
            "passed": passed,
            "exit_code": exit_code,
            "aborted_at": aborted_at,
            "pid": os.getpid(),
            "target_leaf_uid": config.get("target_leaf_uid"),
            "year": config.get("year"),
            "output_root": output_root_str,
            "telemetry_dir": str(telemetry_dir.resolve()),
            "stage_order_2023": list(STAGE_ORDER_2023),
            "skipped_stages_2023": {"02_crop": "Intentionally skipped for 2023 per 02_crop.py"},
            "started_utc": started_utc,
            "updated_utc": utc_now_iso(),
            "finished_utc": finished_utc,
            "total_wall_seconds": total_wall_seconds,
            "current_stage": current_stage,
            "completed_stages": completed,
            "failed_stage": failed_stages[-1] if failed_stages else None,
            "stages": stages,
            "raw_inputs_preserved": raw_inputs_preserved,
            "report_path": report_path,
        }
        atomic_write_json(progress_path, payload)

    if not preflight["passed"]:
        aborted_ts = utc_now_iso()
        failed_report = {
            "command": "run",
            "timestamp_utc": aborted_ts,
            "passed": False,
            "exit_code": 1,
            "aborted_at": "preflight",
            "preflight": preflight,
            "stages": [],
            "deviations_from_author_entrypoints": [],
            "known_author_code_behaviors": list(KNOWN_AUTHOR_CODE_BEHAVIORS),
            "progress_path": str(progress_path),
        }
        atomic_write_json(run_report_path, failed_report)
        failed_report["report_path"] = str(run_report_path)
        _write_progress(
            status="FAIL",
            passed=False,
            exit_code=1,
            started_utc=aborted_ts,
            finished_utc=aborted_ts,
            current_stage=None,
            stages=[],
            output_root_str=config.get("output_root"),
            aborted_at="preflight",
            total_wall_seconds=0.0,
            report_path=str(run_report_path),
        )
        return failed_report

    executors = {
        "01_detect": _exec_stage_01_detect,
        "03_align_img": _exec_stage_03_align_img,
        "04_predict": _exec_stage_04_predict,
        "05_align_msk": _exec_stage_05_align_msk,
        "06_track": _exec_stage_06_track,
    }
    corrected_crop = config.get("crop_coordinate_mode") == "original_roi_v1"
    if corrected_crop:
        from functools import partial
        executors["03_align_img"] = partial(_exec_stage_03_align_img, correct_crop_coordinates=True)
        executors["05_align_msk"] = partial(_exec_stage_05_align_msk, correct_crop_coordinates=True)
    if config.get("distance_profile_mode") == "float64_v1":
        from functools import partial
        executors["06_track"] = partial(_exec_stage_06_track, preserve_distance_profiles=True)
    if stage_executors:
        executors.update(stage_executors)

    target_uid = config["target_leaf_uid"]
    toolkit_dir = Path(config["toolkit_dir"]).resolve()
    output_root = Path(config["output_root"]).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    verified_files = preflight["raw_manifest"]["files"]
    manifest_stems = [item["stem"] for item in verified_files]
    min_marks = int(config.get("min_reference_marks_per_frame", AUTHOR_MIN_REFERENCE_MARKS))
    min_aligned = int(config.get("min_aligned_frames", 2))
    detector_weights_path = Path(config["detector_weights"]["path"]).resolve()

    run_started = utc_now_iso()
    run_t0 = time.perf_counter()
    stage_records: list[dict[str, Any]] = []
    deviations: list[str] = []
    aligned_stems: list[str] = []
    overall_passed = True

    _write_progress(
        status="RUNNING",
        passed=None,
        exit_code=None,
        started_utc=run_started,
        finished_utc=None,
        current_stage=None,
        stages=stage_records,
        output_root_str=str(output_root),
    )

    staging_dir = stage_isolated_raw_dir(verified_files, output_root / "_staged_raw" / target_uid)
    staged_image_paths = [str(staging_dir / item["filename"]) for item in verified_files]

    stage_specs: list[tuple[str, Callable[[], dict[str, Any]], Callable[[], dict[str, Any]]]] = [
        (
            "01_detect",
            lambda: executors["01_detect"](
                staged_image_paths=staged_image_paths,
                detector_weights_path=detector_weights_path,
                output_root=output_root,
                config=config,
            ),
            lambda: _validate_stage_01_outputs(output_root, manifest_stems, min_marks, min_aligned),
        ),
        (
            "03_align_img",
            lambda: executors["03_align_img"](
                toolkit_dir=toolkit_dir,
                labels_dir=output_root / "detect" / "predict" / "labels",
                staged_raw_dir=staging_dir,
                output_root=output_root,
            ),
            lambda: _validate_stage_03_outputs(output_root, target_uid, manifest_stems, min_aligned,
                                               correct_crop_coordinates=corrected_crop,
                                               expected_raw_hashes={item["stem"]: item["sha256"] for item in verified_files}),
        ),
        (
            "04_predict",
            lambda: executors["04_predict"](
                output_root=output_root,
                target_leaf_uid=target_uid,
                config=config,
            ),
            lambda: _validate_stage_04_outputs(output_root, target_uid, aligned_stems),
        ),
        (
            "05_align_msk",
            lambda: executors["05_align_msk"](
                toolkit_dir=toolkit_dir,
                output_root=output_root,
                target_leaf_uid=target_uid,
            ),
            lambda: _validate_stage_05_outputs(output_root, target_uid, aligned_stems),
        ),
        (
            "06_track",
            lambda: executors["06_track"](
                toolkit_dir=toolkit_dir,
                output_root=output_root,
                target_leaf_uid=target_uid,
            ),
            lambda: _validate_stage_06_outputs(output_root, target_uid, aligned_stems, min_aligned),
        ),
    ]

    for stage_name, exec_fn, post_check_fn in stage_specs:
        st_start = utc_now_iso()
        t0 = time.perf_counter()
        gpu_before = query_gpu_telemetry()
        ram_before = query_ram_telemetry()
        disk_before = query_disk_telemetry(output_root)

        record: dict[str, Any] = {
            "stage": stage_name,
            "status": "RUNNING",
            "exit_code": None,
            "started_utc": st_start,
            "finished_utc": None,
            "wall_seconds": None,
            "gpu_before": gpu_before,
            "ram_before": ram_before,
            "disk_before": disk_before,
        }
        stage_records.append(record)
        _write_progress(
            status="RUNNING",
            passed=None,
            exit_code=None,
            started_utc=run_started,
            finished_utc=None,
            current_stage=stage_name,
            stages=stage_records,
            output_root_str=str(output_root),
        )

        try:
            exec_meta = exec_fn()
            post_check = post_check_fn()
            if stage_name == "01_detect" and post_check["passed"]:
                # If Ultralytics omitted a .txt for a 0-detection frame, stage only labeled frames
                # for RoiAligner.get_series() so len(images) == len(labels) holds cleanly.
                labeled_set = set(post_check.get("stems", []))
                if labeled_set != set(manifest_stems):
                    labeled_files = [item for item in verified_files if item["stem"] in labeled_set]
                    staging_dir = stage_isolated_raw_dir(
                        labeled_files, output_root / "_staged_raw" / f"{target_uid}_labeled"
                    )
            if stage_name == "03_align_img":
                aligned_stems = list(post_check.get("piecewise_stems", []))
            if exec_meta.get("deviation"):
                deviations.append(f"{stage_name}: {exec_meta['deviation']}")
            record["effective_kwargs"] = exec_meta.get("effective_kwargs")
            record["post_stage_validation"] = post_check
            if post_check["passed"]:
                record["status"] = "PASS"
                record["exit_code"] = 0
            else:
                record["status"] = "FAIL"
                record["exit_code"] = 1
                overall_passed = False
        except Exception as exc:
            record["status"] = "FAIL"
            record["exit_code"] = 1
            record["error_type"] = type(exc).__name__
            record["error_message"] = str(exc)
            record["traceback"] = traceback.format_exc()
            overall_passed = False

        record["finished_utc"] = utc_now_iso()
        record["wall_seconds"] = round(time.perf_counter() - t0, 4)
        record["gpu_after"] = query_gpu_telemetry()
        record["ram_after"] = query_ram_telemetry()
        record["disk_after"] = query_disk_telemetry(output_root)

        _write_progress(
            status="RUNNING" if overall_passed else "FAIL",
            passed=None if overall_passed else False,
            exit_code=None if overall_passed else 1,
            started_utc=run_started,
            finished_utc=None,
            current_stage=None,
            stages=stage_records,
            output_root_str=str(output_root),
        )

        if not overall_passed:
            break

    raw_preserved = verify_raw_inputs_preserved(verified_files)
    if not raw_preserved["passed"]:
        overall_passed = False

    run_finished = utc_now_iso()
    total_wall = round(time.perf_counter() - run_t0, 4)
    run_report = {
        "command": "run",
        "crop_coordinate_mode": config.get("crop_coordinate_mode", "author_legacy"),
        "execution_mode": "end_to_end_2023_corrected_crop" if corrected_crop else "end_to_end_2023",
        "is_end_to_end_fresh_run": True,
        "started_utc": run_started,
        "finished_utc": run_finished,
        "total_wall_seconds": total_wall,
        "passed": overall_passed,
        "exit_code": 0 if overall_passed else 1,
        "target_leaf_uid": target_uid,
        "year": config["year"],
        "stage_order_2023": list(STAGE_ORDER_2023),
        "skipped_stages_2023": {"02_crop": "Intentionally skipped for 2023 per 02_crop.py"},
        "code_hashes": {
            "runner": compute_sha256(Path(__file__).resolve()),
            "toolkit": preflight["toolkit"]["file_hashes"],
            **({"crop_adapter": compute_sha256(Path(__file__).with_name("k3_crop_coordinates.py"))}
               if corrected_crop else {}),
        },
        "pip_freeze": collect_pip_freeze(),
        "raw_inputs_preserved": raw_preserved,
        "deviations_from_author_entrypoints": deviations,
        "known_author_code_behaviors": list(KNOWN_AUTHOR_CODE_BEHAVIORS),
        "stages": stage_records,
        "progress_path": str(progress_path),
    }
    atomic_write_json(run_report_path, run_report)
    run_report["report_path"] = str(run_report_path)
    _write_progress(
        status="PASS" if overall_passed else "FAIL",
        passed=overall_passed,
        exit_code=0 if overall_passed else 1,
        started_utc=run_started,
        finished_utc=run_finished,
        current_stage=None,
        stages=stage_records,
        output_root_str=str(output_root),
        total_wall_seconds=total_wall,
        raw_inputs_preserved=raw_preserved,
        report_path=str(run_report_path),
    )
    return run_report


def run_validate(config: dict[str, Any]) -> dict[str, Any]:
    """Validate final artifacts under output_root against the verified raw manifest."""
    started = utc_now_iso()
    config_errors = validate_config(config)
    telemetry_dir = Path(config.get("telemetry_dir", "telemetry"))
    telemetry_dir.mkdir(parents=True, exist_ok=True)
    val_report_path = telemetry_dir / "validation_report.json"

    if config_errors:
        report = {
            "command": "validate",
            "timestamp_utc": started,
            "passed": False,
            "exit_code": 1,
            "config_errors": config_errors,
        }
        val_report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        report["report_path"] = str(val_report_path)
        return report

    target_uid = config["target_leaf_uid"]
    output_root = Path(config["output_root"]).resolve()
    min_marks = int(config.get("min_reference_marks_per_frame", AUTHOR_MIN_REFERENCE_MARKS))
    min_aligned = int(config.get("min_aligned_frames", 2))

    manifest_data = load_json_file(Path(config["raw_manifest_path"]))
    manifest_check = validate_raw_manifest(
        manifest_data,
        target_leaf_uid=target_uid,
        year=config["year"],
        expected_width=int(config.get("expected_raw_width", EXPECTED_RAW_WIDTH)),
        expected_height=int(config.get("expected_raw_height", EXPECTED_RAW_HEIGHT)),
    )
    manifest_stems = [item["stem"] for item in manifest_check.get("files", [])]

    s01 = _validate_stage_01_outputs(output_root, manifest_stems, min_marks, min_aligned)
    s03 = _validate_stage_03_outputs(output_root, target_uid, manifest_stems, min_aligned,
                                   correct_crop_coordinates=config.get("crop_coordinate_mode") == "original_roi_v1",
                                   expected_raw_hashes={item["stem"]: item["sha256"] for item in manifest_check.get("files", [])})
    aligned_stems = s03.get("piecewise_stems", [])
    s04 = _validate_stage_04_outputs(output_root, target_uid, aligned_stems)
    s05 = _validate_stage_05_outputs(output_root, target_uid, aligned_stems)
    s06 = _validate_stage_06_outputs(output_root, target_uid, aligned_stems, min_aligned)

    rds_comparison: dict[str, Any] | None = None
    ref_stems = config.get("reference_rds_stems")
    if isinstance(ref_stems, list):
        produced_leaf_stems = set(s06.get("leaf_data_stems", []))
        ref_set = set(ref_stems)
        rds_comparison = {
            "note": "Comparison against local RDS reference stems only; does not assume RDS stems are the complete raw sequence.",
            "produced_leaf_data_count": len(produced_leaf_stems),
            "reference_rds_stem_count": len(ref_set),
            "in_produced_only": sorted(produced_leaf_stems - ref_set),
            "in_reference_rds_only": sorted(ref_set - produced_leaf_stems),
        }

    passed = (
        manifest_check["passed"]
        and s01["passed"]
        and s03["passed"]
        and s04["passed"]
        and s05["passed"]
        and s06["passed"]
    )
    report = {
        "command": "validate",
        "crop_coordinate_mode": config.get("crop_coordinate_mode", "author_legacy"),
        "timestamp_utc": started,
        "passed": passed,
        "exit_code": 0 if passed else 1,
        "target_leaf_uid": target_uid,
        "year": config["year"],
        "output_root": str(output_root),
        "raw_manifest_recheck": manifest_check,
        "stage_checks": {
            "01_detect": s01,
            "03_align_img": s03,
            "04_predict": s04,
            "05_align_msk": s05,
            "06_track": s06,
        },
        "reference_rds_comparison": rds_comparison,
        "known_author_code_behaviors": list(KNOWN_AUTHOR_CODE_BEHAVIORS),
    }
    val_report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    report["report_path"] = str(val_report_path)
    return report


def _collect_stage06_prerequisite_files(
    output_root: Path,
    target_leaf_uid: str,
) -> list[tuple[Path, str]]:
    """Collect only verified Stages 01/03/04/05 artifacts needed for Stage 06 retry."""
    seq_dir = output_root / target_leaf_uid
    collected: list[tuple[Path, str]] = []
    dir_specs = (
        (output_root / "detect" / "predict" / "labels", "detect/predict/labels", "*.txt"),
        (seq_dir / "crop", f"{target_leaf_uid}/crop", "*.JPG"),
        (seq_dir / "result" / "piecewise", f"{target_leaf_uid}/result/piecewise", "*.JPG"),
        (seq_dir / "roi", f"{target_leaf_uid}/roi", "*.json"),
        (seq_dir / "crop_metadata", f"{target_leaf_uid}/crop_metadata", "*.json"),
        (seq_dir / "keypoints", f"{target_leaf_uid}/keypoints", "*.txt"),
        (seq_dir / "predictions" / "symptoms_seg" / "pred", f"{target_leaf_uid}/predictions/symptoms_seg/pred", "*.png"),
        (seq_dir / "predictions" / "symptoms_det" / "pred", f"{target_leaf_uid}/predictions/symptoms_det/pred", "*.png"),
        (seq_dir / "mask_aligned" / "piecewise", f"{target_leaf_uid}/mask_aligned/piecewise", "*.png"),
    )
    for src_dir, rel_base, pattern in dir_specs:
        if not src_dir.is_dir():
            continue
        for src in sorted(src_dir.glob(pattern)):
            if src.is_file() and not src.name.startswith("."):
                collected.append((src, f"{rel_base}/{src.name}"))

    for root_txt in ("unmatched_projective.txt", "unmatched_piecewise.txt"):
        fpath = output_root / root_txt
        if fpath.is_file():
            collected.append((fpath, root_txt))
    return collected


def verify_source_run_for_stage06_retry(
    source_run_dir: Path,
    config: dict[str, Any],
    *,
    expected_source_run_id: str | None = None,
    current_toolkit_hashes: dict[str, str] | None = None,
    current_manifest_files: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Read-only verification of prior run outputs, code/config/model identity, and checksums."""
    resolved_src = source_run_dir.resolve()
    errors: list[str] = []
    if not resolved_src.is_dir():
        return {
            "passed": False,
            "source_run_dir": str(resolved_src),
            "source_run_id": expected_source_run_id or resolved_src.name,
            "errors": [f"Source run directory not found: {resolved_src}"],
        }

    source_run_id = resolved_src.name
    if expected_source_run_id is not None and source_run_id != expected_source_run_id:
        errors.append(
            f"Source run_id mismatch: expected {expected_source_run_id!r}, got {source_run_id!r}"
        )

    required_rels = (
        "checkpoint_status.json",
        "config.json",
        "raw_manifest.json",
        "output_inventory.json",
        "telemetry/preflight_report.json",
        "telemetry/run_report.json",
    )
    source_report_hashes: dict[str, str] = {}
    parsed_json: dict[str, dict[str, Any]] = {}
    for rel in required_rels:
        fpath = resolved_src / rel
        if not fpath.is_file():
            errors.append(f"Missing required source provenance file: {rel}")
            continue
        source_report_hashes[rel] = compute_sha256(fpath)
        try:
            loaded = load_json_file(fpath)
        except (ValueError, json.JSONDecodeError) as exc:
            errors.append(f"Unreadable source JSON {rel}: {exc}")
            continue
        parsed_json[rel] = loaded

    for opt_rel in ("startup/source_provenance.json", "startup/model_assets.json", "evidence_checksums.json"):
        opt_p = resolved_src / opt_rel
        if opt_p.is_file():
            source_report_hashes[opt_rel] = compute_sha256(opt_p)

    source_output_root = resolved_src / "Output"
    if not source_output_root.is_dir():
        errors.append(f"Missing source Output directory: {source_output_root}")

    if errors:
        return {
            "passed": False,
            "source_run_dir": str(resolved_src),
            "source_run_id": source_run_id,
            "source_report_hashes": source_report_hashes,
            "errors": errors,
        }

    pre_rep = parsed_json["telemetry/preflight_report.json"]
    run_rep = parsed_json["telemetry/run_report.json"]
    src_cfg = parsed_json["config.json"]
    src_manifest = parsed_json["raw_manifest.json"]
    src_inv = parsed_json["output_inventory.json"]
    target_uid = str(config["target_leaf_uid"])
    min_marks = int(config.get("min_reference_marks_per_frame", AUTHOR_MIN_REFERENCE_MARKS))
    min_aligned = int(config.get("min_aligned_frames", 2))

    if pre_rep.get("passed") is not True:
        errors.append("Source preflight_report.json does not have passed=True.")

    if run_rep.get("command") == "retry-track" or run_rep.get("is_end_to_end_fresh_run") is False:
        errors.append(
            "Source run is itself a Stage 06 retry run (partial tracking outputs must NOT be chained); "
            "must reference the original verified Stages 01-05 source run."
        )

    if run_rep.get("target_leaf_uid") != target_uid or int(run_rep.get("year", -1)) != int(config["year"]):
        errors.append(
            f"Source run_report target/year mismatch: ({run_rep.get('target_leaf_uid')}, {run_rep.get('year')})"
        )
    if src_cfg.get("crop_coordinate_mode", "author_legacy") != config.get("crop_coordinate_mode", "author_legacy"):
        errors.append("Source and retry crop coordinate modes differ; predictions cannot be relocated or reused across modes.")

    stages_by_name = {
        str(st.get("stage")): st
        for st in (run_rep.get("stages") or [])
        if isinstance(st, dict)
    }
    for st_name in STAGE_06_PREREQUISITE_STAGES:
        st = stages_by_name.get(st_name)
        if st is None:
            errors.append(f"Source run_report missing prerequisite stage {st_name}.")
        elif (
            st.get("status") != "PASS"
            or st.get("exit_code") != 0
            or (st.get("post_stage_validation") or {}).get("passed") is not True
        ):
            errors.append(f"Source prerequisite stage {st_name} did not PASS cleanly.")

    st06 = stages_by_name.get("06_track")
    if st06 is None:
        errors.append("Source run_report missing 06_track stage entry.")
    elif st06.get("status") == "PASS":
        errors.append("Source run 06_track already PASS; Stage 06 retry is intended for incomplete/failed 06_track.")

    # Verify unmodified author toolkit hashes against current checkout.
    src_toolkit_hashes = (run_rep.get("code_hashes") or {}).get("toolkit")
    if not isinstance(src_toolkit_hashes, dict):
        errors.append("Source run_report missing code_hashes.toolkit.")
    elif current_toolkit_hashes is not None and src_toolkit_hashes != current_toolkit_hashes:
        errors.append("Source run_report toolkit hashes do not match current unmodified author toolkit checkout.")

    # Verify config scientific settings & observed model SHA-256 digests match source run.
    for cfg_key in (
        "target_leaf_uid",
        "year",
        "expected_toolkit_commit",
        "detector_conf",
        "detector_save_txt",
        "detector_save_conf",
        "predictor_config_name",
        "predictor_keypoints_thresh",
        "min_reference_marks_per_frame",
        "min_aligned_frames",
        "expected_raw_width",
        "expected_raw_height",
    ):
        if src_cfg.get(cfg_key) != config.get(cfg_key):
            errors.append(
                f"Source config mismatch on {cfg_key}: {src_cfg.get(cfg_key)!r} != {config.get(cfg_key)!r}"
            )

    cur_det = config.get("detector_weights") or {}
    src_det = src_cfg.get("detector_weights") or {}
    if src_det.get("sha256") != cur_det.get("sha256") or src_det.get("bytes") != cur_det.get("bytes"):
        errors.append("Source config detector_weights SHA-256/bytes do not match current config.")

    cur_leaf_w = config.get("leaf_toolkit_weights") or {}
    src_leaf_w = src_cfg.get("leaf_toolkit_weights") or {}
    for model_key in ("symptoms_seg", "symptoms_det"):
        c_spec = cur_leaf_w.get(model_key) or {}
        s_spec = src_leaf_w.get(model_key) or {}
        if s_spec.get("sha256") != c_spec.get("sha256") or s_spec.get("bytes") != c_spec.get("bytes"):
            errors.append(f"Source config leaf_toolkit_weights.{model_key} SHA-256/bytes mismatch.")

    s04_binding = ((stages_by_name.get("04_predict") or {}).get("effective_kwargs") or {}).get("loaded_model_binding")
    if isinstance(s04_binding, dict):
        for model_key in ("symptoms_seg", "symptoms_det"):
            b = s04_binding.get(model_key) or {}
            c_spec = cur_leaf_w.get(model_key) or {}
            if b.get("same_path") is not True or b.get("sha256") != c_spec.get("sha256") or b.get("bytes") != c_spec.get("bytes"):
                errors.append(f"Source Stage 04 loaded_model_binding.{model_key} mismatch.")

    # Verify source raw_manifest matches current verified manifest files & digests.
    if current_manifest_files is None:
        cur_m_data = load_json_file(Path(config["raw_manifest_path"]))
        cur_m_chk = validate_raw_manifest(
            cur_m_data,
            target_leaf_uid=target_uid,
            year=config["year"],
            expected_width=int(config.get("expected_raw_width", EXPECTED_RAW_WIDTH)),
            expected_height=int(config.get("expected_raw_height", EXPECTED_RAW_HEIGHT)),
        )
        current_manifest_files = cur_m_chk.get("files", [])
    cur_manifest_sig = sorted(
        (str(item["filename"]), int(item["bytes"]), str(item["sha256"]).lower())
        for item in (current_manifest_files or [])
    )
    src_manifest_files = src_manifest.get("files") or []
    src_manifest_sig = sorted(
        (str(item.get("filename")), int(item.get("bytes", -1)), str(item.get("sha256", "")).lower())
        for item in src_manifest_files
        if isinstance(item, dict)
    )
    if (
        src_manifest.get("manifest_status") != "verified"
        or src_manifest.get("target_leaf_uid") != target_uid
        or int(src_manifest.get("year", -1)) != int(config["year"])
        or src_manifest_sig != cur_manifest_sig
    ):
        errors.append("Source raw_manifest.json does not match current verified raw manifest inputs.")

    manifest_stems = [row[0].rsplit(".", 1)[0] for row in cur_manifest_sig]

    # Re-validate actual files in source Output/ across all 4 prerequisite stages.
    s01 = _validate_stage_01_outputs(source_output_root, manifest_stems, min_marks, min_aligned)
    s03 = _validate_stage_03_outputs(source_output_root, target_uid, manifest_stems, min_aligned,
                                   correct_crop_coordinates=config.get("crop_coordinate_mode") == "original_roi_v1",
                                   expected_raw_hashes={Path(item.get("filename", item.get("path", ""))).stem: item["sha256"]
                                                        for item in (current_manifest_files or [])})
    aligned_stems = s03.get("piecewise_stems", [])
    s04 = _validate_stage_04_outputs(source_output_root, target_uid, aligned_stems)
    s05 = _validate_stage_05_outputs(source_output_root, target_uid, aligned_stems)
    for st_name, chk in (("01_detect", s01), ("03_align_img", s03), ("04_predict", s04), ("05_align_msk", s05)):
        if not chk["passed"]:
            errors.extend(f"Source {st_name}: {e}" for e in chk["errors"])

    # Cross-check disk counts & byte totals against source output_inventory.json and run_report post-validation.
    inv_stages = src_inv.get("stages")
    if not isinstance(inv_stages, dict):
        errors.append("Source output_inventory.json missing 'stages' dictionary.")
    else:
        inv_map = (
            ("01_detect_labels", source_output_root / "detect" / "predict" / "labels"),
            ("03_align_crop", source_output_root / target_uid / "crop"),
            ("03_align_piecewise", source_output_root / target_uid / "result" / "piecewise"),
            ("03_align_roi", source_output_root / target_uid / "roi"),
            ("03_align_keypoints", source_output_root / target_uid / "keypoints"),
            ("04_predict_seg", source_output_root / target_uid / "predictions" / "symptoms_seg" / "pred"),
            ("04_predict_det", source_output_root / target_uid / "predictions" / "symptoms_det" / "pred"),
            ("05_align_mask", source_output_root / target_uid / "mask_aligned" / "piecewise"),
        )
        for inv_key, disk_dir in inv_map:
            rec = inv_stages.get(inv_key)
            if not isinstance(rec, dict):
                errors.append(f"Source output_inventory.json missing stage {inv_key}.")
                continue
            disk_files = (
                [p for p in disk_dir.iterdir() if p.is_file() and not p.name.startswith(".")]
                if disk_dir.is_dir()
                else []
            )
            disk_count = len(disk_files)
            disk_bytes = sum(p.stat().st_size for p in disk_files)
            if disk_count != int(rec.get("file_count", -1)) or disk_bytes != int(rec.get("total_bytes", -1)):
                errors.append(
                    f"Source inventory mismatch for {inv_key}: disk=({disk_count}, {disk_bytes} B) != "
                    f"inventory=({rec.get('file_count')}, {rec.get('total_bytes')} B)"
                )

    prereq_records: list[dict[str, Any]] = []
    total_bytes = 0
    for src_file, rel_path in _collect_stage06_prerequisite_files(source_output_root, target_uid):
        sz = src_file.stat().st_size
        total_bytes += sz
        prereq_records.append(
            {
                "relative_path": rel_path,
                "bytes": sz,
                "sha256": compute_sha256(src_file),
            }
        )

    return {
        "passed": len(errors) == 0,
        "verified_utc": utc_now_iso(),
        "source_run_id": source_run_id,
        "source_run_dir": str(resolved_src),
        "source_runner_sha256": (run_rep.get("code_hashes") or {}).get("runner"),
        "source_report_hashes": source_report_hashes,
        "prerequisite_stage_checks": {
            "01_detect": s01,
            "03_align_img": s03,
            "04_predict": s04,
            "05_align_msk": s05,
        },
        "prerequisite_file_count": len(prereq_records),
        "total_prerequisite_bytes": total_bytes,
        "prerequisite_files": prereq_records,
        "errors": errors,
    }


def run_stage_06_retry(
    config: dict[str, Any],
    *,
    source_run_dir: Path,
    expected_source_run_id: str | None = None,
    allow_non_linux: bool = False,
    check_git_commit: bool = True,
    stage_06_executor: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Retry ONLY Stage 06 (`06_track`) in a fresh Output dir from verified Stages 01/03/04/05."""
    preflight = run_preflight(
        config,
        allow_non_linux=allow_non_linux,
        check_git_commit=check_git_commit,
    )
    telemetry_dir = Path(config.get("telemetry_dir", "telemetry"))
    telemetry_dir.mkdir(parents=True, exist_ok=True)
    run_report_path = telemetry_dir / "run_report.json"
    progress_path = telemetry_dir / "progress.json"
    source_run_id = expected_source_run_id or source_run_dir.resolve().name

    def _write_retry_progress(
        *,
        status: str,
        passed: bool | None,
        exit_code: int | None,
        started_utc: str,
        finished_utc: str | None,
        current_stage: str | None,
        stages: list[dict[str, Any]],
        output_root_str: str | None,
        aborted_at: str | None = None,
        total_wall_seconds: float | None = None,
        raw_inputs_preserved: dict[str, Any] | None = None,
        report_path: str | None = None,
    ) -> None:
        completed = [
            st["stage"]
            for st in stages
            if st.get("status") in ("PASS", "REUSED_FROM_PRIOR_RUN")
        ]
        failed_stages = [st["stage"] for st in stages if st.get("status") == "FAIL"]
        payload: dict[str, Any] = {
            "schema_version": 1,
            "command": "retry-track",
            "execution_mode": "stage_06_track_retry_from_verified_prior_outputs",
            "is_end_to_end_fresh_run": False,
            "source_run_id": source_run_id,
            "reused_stages": list(STAGE_06_PREREQUISITE_STAGES),
            "executed_stages": ["06_track"],
            "status": status,
            "passed": passed,
            "exit_code": exit_code,
            "aborted_at": aborted_at,
            "pid": os.getpid(),
            "target_leaf_uid": config.get("target_leaf_uid"),
            "year": config.get("year"),
            "output_root": output_root_str,
            "telemetry_dir": str(telemetry_dir.resolve()),
            "stage_order_2023": list(STAGE_ORDER_2023),
            "skipped_stages_2023": {"02_crop": "Intentionally skipped for 2023 per 02_crop.py"},
            "started_utc": started_utc,
            "updated_utc": utc_now_iso(),
            "finished_utc": finished_utc,
            "total_wall_seconds": total_wall_seconds,
            "current_stage": current_stage,
            "completed_stages": completed,
            "failed_stage": failed_stages[-1] if failed_stages else None,
            "stages": stages,
            "raw_inputs_preserved": raw_inputs_preserved,
            "report_path": report_path,
        }
        atomic_write_json(progress_path, payload)

    if not preflight["passed"]:
        aborted_ts = utc_now_iso()
        failed_report = {
            "command": "retry-track",
            "execution_mode": "stage_06_track_retry_from_verified_prior_outputs",
            "is_end_to_end_fresh_run": False,
            "source_run_id": source_run_id,
            "timestamp_utc": aborted_ts,
            "passed": False,
            "exit_code": 1,
            "aborted_at": "preflight",
            "preflight": preflight,
            "stages": [],
            "deviations_from_author_entrypoints": [],
            "known_author_code_behaviors": list(KNOWN_AUTHOR_CODE_BEHAVIORS),
            "progress_path": str(progress_path),
        }
        atomic_write_json(run_report_path, failed_report)
        failed_report["report_path"] = str(run_report_path)
        _write_retry_progress(
            status="FAIL",
            passed=False,
            exit_code=1,
            started_utc=aborted_ts,
            finished_utc=aborted_ts,
            current_stage=None,
            stages=[],
            output_root_str=config.get("output_root"),
            aborted_at="preflight",
            total_wall_seconds=0.0,
            report_path=str(run_report_path),
        )
        return failed_report

    src_check = verify_source_run_for_stage06_retry(
        source_run_dir,
        config,
        expected_source_run_id=expected_source_run_id,
        current_toolkit_hashes=preflight["toolkit"]["file_hashes"],
        current_manifest_files=preflight["raw_manifest"]["files"],
    )
    if not src_check["passed"]:
        aborted_ts = utc_now_iso()
        failed_report = {
            "command": "retry-track",
            "execution_mode": "stage_06_track_retry_from_verified_prior_outputs",
            "is_end_to_end_fresh_run": False,
            "source_run_id": src_check.get("source_run_id"),
            "timestamp_utc": aborted_ts,
            "passed": False,
            "exit_code": 1,
            "aborted_at": "source_run_verification",
            "preflight": preflight,
            "source_run_verification": src_check,
            "stages": [],
            "deviations_from_author_entrypoints": [],
            "known_author_code_behaviors": list(KNOWN_AUTHOR_CODE_BEHAVIORS),
            "progress_path": str(progress_path),
        }
        atomic_write_json(run_report_path, failed_report)
        failed_report["report_path"] = str(run_report_path)
        _write_retry_progress(
            status="FAIL",
            passed=False,
            exit_code=1,
            started_utc=aborted_ts,
            finished_utc=aborted_ts,
            current_stage=None,
            stages=[],
            output_root_str=config.get("output_root"),
            aborted_at="source_run_verification",
            total_wall_seconds=0.0,
            report_path=str(run_report_path),
        )
        return failed_report

    target_uid = config["target_leaf_uid"]
    toolkit_dir = Path(config["toolkit_dir"]).resolve()
    output_root = Path(config["output_root"]).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    verified_files = preflight["raw_manifest"]["files"]
    manifest_stems = [item["stem"] for item in verified_files]
    min_marks = int(config.get("min_reference_marks_per_frame", AUTHOR_MIN_REFERENCE_MARKS))
    min_aligned = int(config.get("min_aligned_frames", 2))

    source_output_root = source_run_dir.resolve() / "Output"
    copied_prereq_records: list[dict[str, Any]] = []
    for rec in src_check["prerequisite_files"]:
        rel_path = str(rec["relative_path"])
        src_p = source_output_root / rel_path
        dst_p = output_root / rel_path
        dst_p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_p, dst_p)
        actual_bytes = dst_p.stat().st_size
        actual_sha = compute_sha256(dst_p)
        if actual_bytes != int(rec["bytes"]) or actual_sha != str(rec["sha256"]):
            raise RuntimeError(
                f"Copied prerequisite integrity mismatch for {rel_path}: "
                f"({actual_bytes}, {actual_sha}) != ({rec['bytes']}, {rec['sha256']})"
            )
        copied_prereq_records.append(
            {
                "relative_path": rel_path,
                "bytes": actual_bytes,
                "sha256": actual_sha,
            }
        )

    reval_01 = _validate_stage_01_outputs(output_root, manifest_stems, min_marks, min_aligned)
    reval_03 = _validate_stage_03_outputs(output_root, target_uid, manifest_stems, min_aligned,
                                        correct_crop_coordinates=config.get("crop_coordinate_mode") == "original_roi_v1",
                                        expected_raw_hashes={item["stem"]: item["sha256"] for item in preflight["raw_manifest"]["files"]})
    aligned_stems = list(reval_03.get("piecewise_stems", []))
    reval_04 = _validate_stage_04_outputs(output_root, target_uid, aligned_stems)
    reval_05 = _validate_stage_05_outputs(output_root, target_uid, aligned_stems)
    for st_name, chk in (
        ("01_detect", reval_01),
        ("03_align_img", reval_03),
        ("04_predict", reval_04),
        ("05_align_msk", reval_05),
    ):
        if not chk["passed"]:
            raise RuntimeError(f"Copied prerequisite validation failed for {st_name}: {chk['errors']}")

    run_started = utc_now_iso()
    run_t0 = time.perf_counter()
    stage_records: list[dict[str, Any]] = [
        {
            "stage": "01_detect",
            "status": "REUSED_FROM_PRIOR_RUN",
            "exit_code": 0,
            "reused_from_run_id": src_check["source_run_id"],
            "post_stage_validation": reval_01,
        },
        {
            "stage": "03_align_img",
            "status": "REUSED_FROM_PRIOR_RUN",
            "exit_code": 0,
            "reused_from_run_id": src_check["source_run_id"],
            "post_stage_validation": reval_03,
        },
        {
            "stage": "04_predict",
            "status": "REUSED_FROM_PRIOR_RUN",
            "exit_code": 0,
            "reused_from_run_id": src_check["source_run_id"],
            "post_stage_validation": reval_04,
        },
        {
            "stage": "05_align_msk",
            "status": "REUSED_FROM_PRIOR_RUN",
            "exit_code": 0,
            "reused_from_run_id": src_check["source_run_id"],
            "post_stage_validation": reval_05,
        },
    ]

    exec_06_fn = stage_06_executor or _exec_stage_06_track
    if stage_06_executor is None and config.get("distance_profile_mode") == "float64_v1":
        from functools import partial
        exec_06_fn = partial(_exec_stage_06_track, preserve_distance_profiles=True)
    s06_record: dict[str, Any] = {
        "stage": "06_track",
        "status": "RUNNING",
        "exit_code": None,
        "started_utc": utc_now_iso(),
        "finished_utc": None,
        "wall_seconds": None,
        "gpu_before": query_gpu_telemetry(),
        "ram_before": query_ram_telemetry(),
        "disk_before": query_disk_telemetry(output_root),
    }
    stage_records.append(s06_record)
    _write_retry_progress(
        status="RUNNING",
        passed=None,
        exit_code=None,
        started_utc=run_started,
        finished_utc=None,
        current_stage="06_track",
        stages=stage_records,
        output_root_str=str(output_root),
    )

    t0 = time.perf_counter()
    deviations: list[str] = [
        f"01_detect,03_align_img,04_predict,05_align_msk: Reused {len(copied_prereq_records)} SHA-256 verified prerequisite artifacts from prior run {src_check['source_run_id']} (Stage 06 retry, NOT a fresh end-to-end run)."
    ]
    overall_passed = True
    try:
        exec_meta = exec_06_fn(
            toolkit_dir=toolkit_dir,
            output_root=output_root,
            target_leaf_uid=target_uid,
        )
        post_check = _validate_stage_06_outputs(output_root, target_uid, aligned_stems, min_aligned)
        if exec_meta.get("deviation"):
            deviations.append(f"06_track: {exec_meta['deviation']}")
        s06_record["effective_kwargs"] = exec_meta.get("effective_kwargs")
        s06_record["post_stage_validation"] = post_check
        if post_check["passed"]:
            s06_record["status"] = "PASS"
            s06_record["exit_code"] = 0
        else:
            s06_record["status"] = "FAIL"
            s06_record["exit_code"] = 1
            overall_passed = False
    except Exception as exc:
        s06_record["status"] = "FAIL"
        s06_record["exit_code"] = 1
        s06_record["error_type"] = type(exc).__name__
        s06_record["error_message"] = str(exc)
        s06_record["traceback"] = traceback.format_exc()
        overall_passed = False

    s06_record["finished_utc"] = utc_now_iso()
    s06_record["wall_seconds"] = round(time.perf_counter() - t0, 4)
    s06_record["gpu_after"] = query_gpu_telemetry()
    s06_record["ram_after"] = query_ram_telemetry()
    s06_record["disk_after"] = query_disk_telemetry(output_root)

    raw_preserved = verify_raw_inputs_preserved(verified_files)
    if not raw_preserved["passed"]:
        overall_passed = False

    run_finished = utc_now_iso()
    total_wall = round(time.perf_counter() - run_t0, 4)
    runner_sha = compute_sha256(Path(__file__).resolve())
    retry_provenance = {
        "execution_mode": "stage_06_track_retry_from_verified_prior_outputs",
        "is_end_to_end_fresh_run": False,
        "source_run_id": src_check["source_run_id"],
        "source_run_dir": src_check["source_run_dir"],
        "source_runner_sha256": src_check.get("source_runner_sha256"),
        "retry_runner_sha256": runner_sha,
        "source_report_hashes": src_check.get("source_report_hashes"),
        "reused_stages": list(STAGE_06_PREREQUISITE_STAGES),
        "executed_stages": ["06_track"],
        "copied_prerequisite_file_count": len(copied_prereq_records),
        "copied_prerequisite_total_bytes": sum(r["bytes"] for r in copied_prereq_records),
        "copied_prerequisite_files": copied_prereq_records,
        "numpy_in1d_compat": {
            "numpy_version": (s06_record.get("effective_kwargs") or {}).get("numpy_version"),
            "numpy_in1d_compat_added": (s06_record.get("effective_kwargs") or {}).get("numpy_in1d_compat_added"),
            "implementation": (s06_record.get("effective_kwargs") or {}).get("numpy_in1d_compat_implementation"),
        },
        "select_roi_compat": {
            "numpy_version": (s06_record.get("effective_kwargs") or {}).get("numpy_version"),
            "select_roi_compat_applied": (s06_record.get("effective_kwargs") or {}).get("select_roi_compat_applied"),
            "implementation": (s06_record.get("effective_kwargs") or {}).get("select_roi_compat_implementation"),
            "empty_img_dtype": (s06_record.get("effective_kwargs") or {}).get("select_roi_empty_img_dtype"),
        },
        "stage_06_status": s06_record["status"],
    }
    run_report = {
        "command": "retry-track",
        "execution_mode": "stage_06_track_retry_from_verified_prior_outputs",
        "is_end_to_end_fresh_run": False,
        "source_run_id": src_check["source_run_id"],
        "reused_stages": list(STAGE_06_PREREQUISITE_STAGES),
        "executed_stages": ["06_track"],
        "retry_provenance": retry_provenance,
        "started_utc": run_started,
        "finished_utc": run_finished,
        "total_wall_seconds": total_wall,
        "passed": overall_passed,
        "exit_code": 0 if overall_passed else 1,
        "target_leaf_uid": target_uid,
        "year": config["year"],
        "stage_order_2023": list(STAGE_ORDER_2023),
        "skipped_stages_2023": {"02_crop": "Intentionally skipped for 2023 per 02_crop.py"},
        "code_hashes": {
            "runner": runner_sha,
            "toolkit": preflight["toolkit"]["file_hashes"],
        },
        "pip_freeze": collect_pip_freeze(),
        "raw_inputs_preserved": raw_preserved,
        "deviations_from_author_entrypoints": deviations,
        "known_author_code_behaviors": list(KNOWN_AUTHOR_CODE_BEHAVIORS),
        "stages": stage_records,
        "progress_path": str(progress_path),
    }
    atomic_write_json(run_report_path, run_report)
    run_report["report_path"] = str(run_report_path)
    _write_retry_progress(
        status="PASS" if overall_passed else "FAIL",
        passed=overall_passed,
        exit_code=0 if overall_passed else 1,
        started_utc=run_started,
        finished_utc=run_finished,
        current_stage=None,
        stages=stage_records,
        output_root_str=str(output_root),
        total_wall_seconds=total_wall,
        raw_inputs_preserved=raw_preserved,
        report_path=str(run_report_path),
    )
    return run_report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Single-sequence (2023) K3 reproduction runner for SYMPATHIQUE-Wheat."
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    for cmd_name in ("preflight", "run", "retry-track", "validate"):
        p = sub.add_parser(cmd_name, help=f"Execute {cmd_name} for one 2023 leaf sequence.")
        p.add_argument("--config", required=True, help="Path to JSON configuration file.")
        if cmd_name == "retry-track":
            p.add_argument(
                "--source-run-dir",
                required=True,
                help="Path to prior run directory whose verified Stages 01/03/04/05 outputs will be reused.",
            )
            p.add_argument(
                "--expected-source-run-id",
                default=None,
                help="Optional expected source run ID guard (e.g. 20261207T112325Z).",
            )
        if cmd_name in ("preflight", "run", "retry-track"):
            p.add_argument(
                "--allow-non-linux",
                action="store_true",
                help="Override Linux-only check (for offline/synthetic testing only; not for real Windows K3 runs).",
            )
            p.add_argument(
                "--skip-git-commit-check",
                action="store_true",
                help="Skip git rev-parse/status check (for offline synthetic testing only).",
            )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        config = load_json_file(Path(args.config))
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.subcommand == "preflight":
        report = run_preflight(
            config,
            allow_non_linux=args.allow_non_linux,
            check_git_commit=not args.skip_git_commit_check,
        )
    elif args.subcommand == "run":
        report = run_pipeline(
            config,
            allow_non_linux=args.allow_non_linux,
            check_git_commit=not args.skip_git_commit_check,
        )
    elif args.subcommand == "retry-track":
        report = run_stage_06_retry(
            config,
            source_run_dir=Path(args.source_run_dir),
            expected_source_run_id=args.expected_source_run_id,
            allow_non_linux=args.allow_non_linux,
            check_git_commit=not args.skip_git_commit_check,
        )
    else:
        report = run_validate(config)

    print(json.dumps({"command": report["command"], "passed": report["passed"], "report_path": report.get("report_path")}, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
