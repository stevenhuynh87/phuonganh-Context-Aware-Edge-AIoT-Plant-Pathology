"""Operational supervisor, checkpoint sync, and asset/evidence guards for K3 Colab runs.

Orchestrates ``preflight``, ``run``, and ``validate`` against ``k3_one_sequence.py``,
validates real mounted Drive boundaries and pre-write run-ID isolation, incrementally
persists lightweight telemetry AND generated Output JPG/PNG/table files atomically,
verifies persisted Drive + ZIP inventories and SHA-256 digests before ``COMPLETE``,
and enforces verified asset/cache reuse. The author checkout stays unchanged;
the runner explicitly records any selected crop-coordinate correction.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

# Immutable ETH metadata identity (verified 31-folder WebDAV raw listing for 2023 ESWW0070020_1).
OBSERVED_ETH_RAW_METADATA_SHA256 = (
    "840db0f63550365f71a03aa98e4280d3297ef59a3defb3d35028dfb3670c7fff"
)
EXPECTED_TARGET_LEAF_UID = "ESWW0070020_1"
EXPECTED_YEAR = 2023
EXPECTED_RAW_FILE_COUNT = 14
EXPECTED_RAW_TOTAL_BYTES = 262591943
EXPECTED_RAW_DIMENSIONS = (8192, 5464)

# Project-observed digests from prior official-source downloads (NOT publisher-provided checksums).
OBSERVED_MODEL_ASSETS: dict[str, dict[str, Any]] = {
    "detector": {
        "filename": "best.pt",
        "bytes": 23391255,
        "sha256": "c6728cb76552d3a0a0552f034065d0b2bead158254453b48f86baa6cd0635259",
        "checksum_source": "project_observed_official_download_not_publisher_provided",
    },
    "symptoms_seg": {
        "filename": "seg_fpn_mitb2_0.001_1024_seg_tracking_v1.torchscript",
        "bytes": 105347205,
        "sha256": "7326ccc9911c8e3d5236b3b25704411d7523406d2e08a22b17123d097d011459",
        "checksum_source": "project_observed_official_download_not_publisher_provided",
    },
    "symptoms_det": {
        "filename": "yolo11m-pose-key_tracking_v2.pt",
        "bytes": 42326483,
        "sha256": "c3e6ccfe0315a1d9994d69a3ae32193c1ee4179afe52f573c02d4ce0463231e0",
        "checksum_source": "project_observed_official_download_not_publisher_provided",
    },
}

# 14 project-observed raw frame digests for 2023 ESWW0070020_1 recorded from earlier official
# WebDAV downloads in S01_K3_one_sequence_recovered_20261207.ipynb (NOT publisher-provided checksums).
OBSERVED_RAW_FRAMES_2023_ESWW0070020_1: dict[str, dict[str, Any]] = {
    "20230525_172420_ESWW0070020_1.JPG": {
        "bytes": 14056119,
        "sha256": "408f21db585309e48043f0a69d3803b388951fbc6bfe7553011bcf1d9a0f8e4c",
        "checksum_source": "project_observed_official_webdav_download_not_publisher_provided",
        "observed_in": "S01_K3_one_sequence_recovered_20261207.ipynb",
    },
    "20230527_102010_ESWW0070020_1.JPG": {
        "bytes": 16630267,
        "sha256": "d4b3e1d643ddd7702f121f3f5c290ea3b455e7d1dbfdc3790839b302ef0dd607",
        "checksum_source": "project_observed_official_webdav_download_not_publisher_provided",
        "observed_in": "S01_K3_one_sequence_recovered_20261207.ipynb",
    },
    "20230527_164909_ESWW0070020_1.JPG": {
        "bytes": 18447908,
        "sha256": "4a2aa3e0c68f5d3a3e529de069b6f6e1facf7a72b01f4ae2a08d030e98fbf781",
        "checksum_source": "project_observed_official_webdav_download_not_publisher_provided",
        "observed_in": "S01_K3_one_sequence_recovered_20261207.ipynb",
    },
    "20230529_122541_ESWW0070020_1.JPG": {
        "bytes": 18251812,
        "sha256": "3295aa7103f72044858ba3943cb77154e2a9f45731b91fdb8a79ee2d3548e01a",
        "checksum_source": "project_observed_official_webdav_download_not_publisher_provided",
        "observed_in": "S01_K3_one_sequence_recovered_20261207.ipynb",
    },
    "20230530_122548_ESWW0070020_1.JPG": {
        "bytes": 18561374,
        "sha256": "8805e7a7ec4a2fa87e0a7d174cddd6ec67a87f61b5b3d8c8247b825d452552e6",
        "checksum_source": "project_observed_official_webdav_download_not_publisher_provided",
        "observed_in": "S01_K3_one_sequence_recovered_20261207.ipynb",
    },
    "20230531_094332_ESWW0070020_1.JPG": {
        "bytes": 18948133,
        "sha256": "5bc3e9752dab301f8c0f9161b9e387c3b9d8444b337e758704509c06dc8d07c5",
        "checksum_source": "project_observed_official_webdav_download_not_publisher_provided",
        "observed_in": "S01_K3_one_sequence_recovered_20261207.ipynb",
    },
    "20230531_164152_ESWW0070020_1.JPG": {
        "bytes": 15712511,
        "sha256": "5c39a0de97378f907ed31b41fa2422f2a42a01082f933668f863303821502a30",
        "checksum_source": "project_observed_official_webdav_download_not_publisher_provided",
        "observed_in": "S01_K3_one_sequence_recovered_20261207.ipynb",
    },
    "20230601_155601_ESWW0070020_1.JPG": {
        "bytes": 37230898,
        "sha256": "adf3b22f09fe037e0a0f7a6b16929fb07a3c37883a42d3ebc72d3b8a705448ef",
        "checksum_source": "project_observed_official_webdav_download_not_publisher_provided",
        "observed_in": "S01_K3_one_sequence_recovered_20261207.ipynb",
    },
    "20230602_104754_ESWW0070020_1.JPG": {
        "bytes": 17585647,
        "sha256": "a3e1644f8720e796b6d5f7285c12dc1a165301e9ed46553b9ae18dc5c7f19dcc",
        "checksum_source": "project_observed_official_webdav_download_not_publisher_provided",
        "observed_in": "S01_K3_one_sequence_recovered_20261207.ipynb",
    },
    "20230603_105040_ESWW0070020_1.JPG": {
        "bytes": 16559423,
        "sha256": "3ef2da6944f85a1d733a8294184c57809cae00443d1a421b02ebd22a1fdf3689",
        "checksum_source": "project_observed_official_webdav_download_not_publisher_provided",
        "observed_in": "S01_K3_one_sequence_recovered_20261207.ipynb",
    },
    "20230604_132542_ESWW0070020_1.JPG": {
        "bytes": 17593590,
        "sha256": "fc1921ef58c180aba226d9d1ae2c51284f79ba455832c0bd1064f4eb3c7ac473",
        "checksum_source": "project_observed_official_webdav_download_not_publisher_provided",
        "observed_in": "S01_K3_one_sequence_recovered_20261207.ipynb",
    },
    "20230606_084622_ESWW0070020_1.JPG": {
        "bytes": 18823893,
        "sha256": "d7e2414b61d05cf47596904dd54f61448136b6603ba57ad8e1397ae98413abe1",
        "checksum_source": "project_observed_official_webdav_download_not_publisher_provided",
        "observed_in": "S01_K3_one_sequence_recovered_20261207.ipynb",
    },
    "20230607_162917_ESWW0070020_1.JPG": {
        "bytes": 18321819,
        "sha256": "c21f8923a07ca83845bd8139f274fb842180296eaf8f006f0f8aa92812e17c10",
        "checksum_source": "project_observed_official_webdav_download_not_publisher_provided",
        "observed_in": "S01_K3_one_sequence_recovered_20261207.ipynb",
    },
    "20230608_162957_ESWW0070020_1.JPG": {
        "bytes": 15868549,
        "sha256": "61f6c38f0a2aeef9c6c80c8142a129680d49dc44841aaa3ce8124342c0f342b2",
        "checksum_source": "project_observed_official_webdav_download_not_publisher_provided",
        "observed_in": "S01_K3_one_sequence_recovered_20261207.ipynb",
    },
}

REQUIRED_SUCCESS_TELEMETRY = (
    "telemetry/preflight_report.json",
    "telemetry/run_report.json",
    "telemetry/validation_report.json",
    "telemetry/progress.json",
)

REQUIRED_GENERATED_STAGE_KEYS = (
    "01_detect_labels",
    "03_align_crop",
    "03_align_piecewise",
    "03_align_roi",
    "04_predict_seg",
    "04_predict_det",
    "05_align_mask",
    "06_track_leaf_data",
)

STAGE_INVENTORY_PATHS: tuple[tuple[str, str], ...] = (
    ("01_detect_labels", "detect/predict/labels"),
    ("03_align_crop", "{uid}/crop"),
    ("03_align_piecewise", "{uid}/result/piecewise"),
    ("03_align_roi", "{uid}/roi"),
    ("03_crop_metadata", "{uid}/crop_metadata"),
    ("03_align_keypoints", "{uid}/keypoints"),
    ("04_predict_seg", "{uid}/predictions/symptoms_seg/pred"),
    ("04_predict_det", "{uid}/predictions/symptoms_det/pred"),
    ("05_align_mask", "{uid}/mask_aligned/piecewise"),
    ("06_track_leaf_data", "ts/{uid}/leaf_data"),
    ("06_track_lesion_data", "ts/{uid}/lesion_data"),
)

EXCLUDED_OUTPUT_DIR_NAMES = frozenset({"_staged_raw", "raw_verified", "raw", "models", "models_verified"})
EXCLUDED_WEIGHT_SUFFIXES = frozenset({".pt", ".torchscript", ".pth", ".ckpt", ".safetensors", ".onnx"})
NON_PERSISTENT_FSTYPES = frozenset({"rootfs", "tmpfs", "ramfs", "proc", "sysfs", "devtmpfs", "cgroup", "cgroup2", "overlay"})
# Grounded in googlecolab/colabtools (google/colab/drive.py checks `type fuse.drive` in /bin/mount).
RECOGNIZED_DRIVE_FSTYPES = frozenset({"fuse.drive", "fuse.drivefs", "fuse.google-drive-ocamlfuse"})
RECOGNIZED_DRIVE_SOURCES = frozenset({"drive", "drivefs", "google-drive-ocamlfuse"})
IMAGE_STORE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png"})


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def compute_sha256(path: Path) -> str:
    """Compute lowercase hexadecimal SHA-256 checksum for a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_bytes(path: Path, data: bytes) -> dict[str, Any]:
    """Write bytes atomically via temp file + flush + fsync + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.{os.getpid()}.{time.time_ns()}.tmp"
    try:
        with tmp_path.open("wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return {
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically serialize and write a JSON object."""
    raw = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
    atomic_write_bytes(path, raw)


def atomic_copy_file(src: Path, dst: Path, *, rel_label: str | None = None) -> dict[str, Any]:
    """Atomically copy ``src`` to ``dst`` via temp file + fsync + os.replace."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.stat().st_size <= 16 * 1024 * 1024:
        res = atomic_write_bytes(dst, src.read_bytes())
        return {
            "relative_path": rel_label or dst.name,
            "bytes": res["bytes"],
            "sha256": res["sha256"],
        }
    tmp_path = dst.parent / f".{dst.name}.{os.getpid()}.{time.time_ns()}.tmp"
    digest = hashlib.sha256()
    total = 0
    try:
        with src.open("rb") as rfh, tmp_path.open("wb") as wfh:
            for chunk in iter(lambda: rfh.read(1024 * 1024), b""):
                wfh.write(chunk)
                digest.update(chunk)
                total += len(chunk)
            wfh.flush()
            os.fsync(wfh.fileno())
        os.replace(tmp_path, dst)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return {
        "relative_path": rel_label or dst.name,
        "bytes": total,
        "sha256": digest.hexdigest(),
    }


def _safe_read_json(path: Path) -> dict[str, Any] | None:
    """Best-effort JSON read returning None if missing or incomplete."""
    try:
        if not path.is_file():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _dir_file_stats(directory: Path) -> dict[str, int]:
    """Count regular files and total bytes directly under a stage directory."""
    if not directory.is_dir():
        return {"file_count": 0, "total_bytes": 0}
    files = [p for p in directory.iterdir() if p.is_file() and not p.name.startswith(".")]
    return {
        "file_count": len(files),
        "total_bytes": sum(p.stat().st_size for p in files),
    }


def build_output_inventory(output_root: Path, target_leaf_uid: str) -> dict[str, Any]:
    """Record file counts and byte totals across all 2023 stage directories."""
    stages: dict[str, dict[str, Any]] = {}
    for key, template in STAGE_INVENTORY_PATHS:
        rel_dir = template.format(uid=target_leaf_uid)
        stats = _dir_file_stats(output_root / rel_dir)
        stages[key] = {"relative_dir": rel_dir, **stats}

    root_markers: dict[str, dict[str, Any]] = {}
    for rel_file in (
        "unmatched_projective.txt",
        "unmatched_piecewise.txt",
        "ts/failed_samples.txt",
    ):
        fpath = output_root / rel_file
        root_markers[rel_file] = {
            "exists": fpath.is_file(),
            "bytes": fpath.stat().st_size if fpath.is_file() else 0,
        }

    return {
        "generated_utc": utc_now_iso(),
        "target_leaf_uid": target_leaf_uid,
        "output_root": str(output_root),
        "stages": stages,
        "root_markers": root_markers,
    }


def collect_generated_output_files(output_root: Path) -> list[tuple[Path, str]]:
    """Recursively collect generated Output files (images, masks, tables), excluding raw inputs & weights."""
    collected: list[tuple[Path, str]] = []
    if not output_root.is_dir():
        return collected

    for src in sorted(output_root.rglob("*")):
        if not src.is_file():
            continue
        rel = src.relative_to(output_root)
        if any(part.startswith(".") for part in rel.parts):
            continue
        if any(part.lower() in EXCLUDED_OUTPUT_DIR_NAMES for part in rel.parts[:-1]):
            continue
        if src.suffix.lower() in EXCLUDED_WEIGHT_SUFFIXES:
            continue
        collected.append((src, f"Output/{rel.as_posix()}"))
    return collected


def _norm_parts(path: Path) -> tuple[str, ...]:
    return Path(os.path.normpath(os.path.abspath(str(path)))).parts


def validate_drive_mount(
    persist_dir: Path,
    *,
    allow_unmounted_for_tests: bool = False,
    mount_root: Path = Path("/content/drive"),
    mounts_path: Path = Path("/proc/mounts"),
    check_writable: bool = True,
) -> dict[str, Any]:
    """Validate that ``persist_dir`` resides on an active mounted Google Drive (unless explicitly overridden in tests)."""
    if allow_unmounted_for_tests:
        if check_writable:
            probe_target = persist_dir if persist_dir.is_dir() else persist_dir.parent
            if probe_target.is_dir():
                probe_file = probe_target / f".test_mount_probe_{os.getpid()}_{time.time_ns()}.tmp"
                probe_file.write_text("ok\n", encoding="utf-8")
                probe_file.unlink()
        return {
            "passed": True,
            "mode": "test_override",
            "persist_dir": str(persist_dir),
            "error": None,
        }

    resolved_persist = _norm_parts(persist_dir)
    expected_mydrive = _norm_parts(mount_root / "MyDrive")
    if len(resolved_persist) < len(expected_mydrive) or resolved_persist[: len(expected_mydrive)] != expected_mydrive:
        return {
            "passed": False,
            "mode": "strict_drive_mount",
            "persist_dir": str(persist_dir),
            "error": f"persist_dir {persist_dir} is outside required Drive root {mount_root / 'MyDrive'}.",
        }

    if not mounts_path.is_file():
        return {
            "passed": False,
            "mode": "strict_drive_mount",
            "persist_dir": str(persist_dir),
            "error": f"Mount table {mounts_path} is unavailable; cannot verify real Google Drive mount.",
        }

    mount_root_parts = _norm_parts(mount_root)
    best_mount: dict[str, Any] | None = None
    for raw_line in mounts_path.read_text(encoding="utf-8", errors="replace").splitlines():
        toks = raw_line.split()
        if len(toks) < 3:
            continue
        source_dev, mp_raw, fstype = toks[0], toks[1].replace("\\040", " "), toks[2].lower()
        mp_parts = _norm_parts(Path(mp_raw))
        if len(resolved_persist) >= len(mp_parts) and resolved_persist[: len(mp_parts)] == mp_parts:
            if best_mount is None or len(mp_parts) >= len(best_mount["mp_parts"]):
                best_mount = {
                    "source": source_dev,
                    "mountpoint": mp_raw,
                    "fstype": fstype,
                    "mp_parts": mp_parts,
                }

    if best_mount is None:
        return {
            "passed": False,
            "mode": "strict_drive_mount",
            "persist_dir": str(persist_dir),
            "error": (
                f"No mount entry covering {persist_dir} found in {mounts_path}; "
                "a local lookalike directory is not allowed."
            ),
        }

    mp_parts = best_mount["mp_parts"]
    at_or_under_mount_root = (
        len(mp_parts) >= len(mount_root_parts) and mp_parts[: len(mount_root_parts)] == mount_root_parts
    )
    fstype = str(best_mount["fstype"])
    source_dev = str(best_mount["source"])
    is_recognized_drive = (
        fstype not in NON_PERSISTENT_FSTYPES
        and (
            (fstype in RECOGNIZED_DRIVE_FSTYPES and not source_dev.startswith("/dev/"))
            or (fstype == "fuse" and source_dev.lower() in RECOGNIZED_DRIVE_SOURCES)
        )
    )
    matched_mount = {
        "source": source_dev,
        "mountpoint": str(best_mount["mountpoint"]),
        "fstype": fstype,
    }
    if not at_or_under_mount_root or not is_recognized_drive:
        return {
            "passed": False,
            "mode": "strict_drive_mount",
            "persist_dir": str(persist_dir),
            "mount": matched_mount,
            "error": (
                f"Effective mount {matched_mount['mountpoint']} ({fstype}, source={source_dev}) "
                f"for {persist_dir} is not an active Google Drive mount at or below {mount_root}; "
                "a local filesystem or lookalike directory is not allowed."
            ),
        }

    if check_writable:
        mydrive_parts = _norm_parts(mount_root / "MyDrive")
        probe_dir: Path | None = None
        for cand in (persist_dir, *persist_dir.parents):
            if cand.is_dir() and _norm_parts(cand)[: len(mydrive_parts)] == mydrive_parts:
                probe_dir = cand
                break
        if probe_dir is None:
            return {
                "passed": False,
                "mode": "strict_drive_mount",
                "persist_dir": str(persist_dir),
                "mount": matched_mount,
                "error": f"Mounted Drive directory is missing: {mount_root / 'MyDrive'}",
            }
        probe_file = probe_dir / f".drive_write_probe_{os.getpid()}_{time.time_ns()}.tmp"
        try:
            probe_file.write_text("ok\n", encoding="utf-8")
            probe_file.unlink()
        except OSError as exc:
            return {
                "passed": False,
                "mode": "strict_drive_mount",
                "persist_dir": str(persist_dir),
                "mount": matched_mount,
                "error": f"Drive directory {probe_dir} is not writable: {exc}",
            }

    return {
        "passed": True,
        "mode": "strict_drive_mount",
        "persist_dir": str(persist_dir),
        "mount": matched_mount,
        "error": None,
    }


def resolve_observed_raw_frame_spec(
    filename: str,
    *,
    expected_bytes: int | None = None,
) -> dict[str, Any]:
    """Return copy of project-observed SHA-256/byte spec for one of the 14 target raw frames."""
    if filename not in OBSERVED_RAW_FRAMES_2023_ESWW0070020_1:
        raise KeyError(f"No project-observed SHA-256 digest recorded for raw frame: {filename!r}")
    spec = dict(OBSERVED_RAW_FRAMES_2023_ESWW0070020_1[filename])
    if expected_bytes is not None and int(expected_bytes) != int(spec["bytes"]):
        raise ValueError(
            f"Metadata byte size mismatch for {filename}: {expected_bytes} != {spec['bytes']}"
        )
    return spec


def verify_eth_raw_metadata(meta_path: Path) -> dict[str, Any]:
    """Verify immutable eth_raw_metadata.json SHA-256, target, 14 observed filenames/bytes, and total."""
    if not meta_path.is_file():
        raise FileNotFoundError(f"eth_raw_metadata.json not found: {meta_path}")
    actual_sha = compute_sha256(meta_path)
    if actual_sha != OBSERVED_ETH_RAW_METADATA_SHA256:
        raise ValueError(
            f"eth_raw_metadata.json SHA-256 mismatch: {actual_sha} != {OBSERVED_ETH_RAW_METADATA_SHA256}"
        )
    data = json.loads(meta_path.read_text(encoding="utf-8"))
    if data.get("target_leaf_uid") != EXPECTED_TARGET_LEAF_UID:
        raise ValueError(f"Unexpected target_leaf_uid in {meta_path}: {data.get('target_leaf_uid')!r}")
    if int(data.get("year", -1)) != EXPECTED_YEAR:
        raise ValueError(f"Unexpected year in {meta_path}: {data.get('year')!r}")
    files = data.get("files")
    if not isinstance(files, list) or len(files) != EXPECTED_RAW_FILE_COUNT:
        raise ValueError(
            f"Expected {EXPECTED_RAW_FILE_COUNT} raw files in {meta_path}, found {len(files) if isinstance(files, list) else 'invalid'}"
        )
    seen_names: set[str] = set()
    for item in files:
        fname = Path(str(item["href"])).name
        resolve_observed_raw_frame_spec(fname, expected_bytes=int(item["bytes"]))
        seen_names.add(fname)
    if seen_names != set(OBSERVED_RAW_FRAMES_2023_ESWW0070020_1):
        raise ValueError("Metadata file set differs from OBSERVED_RAW_FRAMES_2023_ESWW0070020_1.")
    total_bytes = sum(int(item["bytes"]) for item in files)
    if total_bytes != EXPECTED_RAW_TOTAL_BYTES:
        raise ValueError(f"Total raw bytes mismatch: {total_bytes} != {EXPECTED_RAW_TOTAL_BYTES}")
    return {
        "passed": True,
        "path": str(meta_path),
        "sha256": actual_sha,
        "target_leaf_uid": EXPECTED_TARGET_LEAF_UID,
        "year": EXPECTED_YEAR,
        "file_count": len(files),
        "total_bytes": total_bytes,
    }


def stage_verified_scripts(
    source_dir: Path,
    dest_dir: Path,
    expected_hashes: dict[str, str],
) -> dict[str, Any]:
    """Verify expected SHA-256 hashes of source scripts before staging clean copies into ``dest_dir``."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    staged: dict[str, dict[str, Any]] = {}
    for fname, exp_sha in sorted(expected_hashes.items()):
        src = source_dir / fname
        if not src.is_file():
            raise FileNotFoundError(f"Required uploaded script missing: {src}")
        obs_sha = compute_sha256(src)
        if obs_sha != exp_sha.lower():
            raise ValueError(f"Script SHA-256 mismatch for {fname}: {obs_sha} != {exp_sha.lower()}")
        dst = dest_dir / fname
        rec = atomic_copy_file(src, dst, rel_label=fname)
        staged[fname] = {
            "source_path": str(src),
            "staged_path": str(dst),
            "bytes": rec["bytes"],
            "sha256": rec["sha256"],
        }
    return {"staged_utc": utc_now_iso(), "scripts": staged}


def _check_image_integrity(path: Path, expected_dims: tuple[int, int] | None) -> tuple[int, int] | None:
    """Verify PIL readability and exact pixel dimensions without leaving file handles open."""
    from PIL import Image

    with Image.open(path) as im:
        dims = tuple(int(v) for v in im.size)
        im.verify()
    if expected_dims is not None and dims != tuple(expected_dims):
        raise ValueError(f"Dimension mismatch for {path.name}: {dims} != {expected_dims}")
    return (dims[0], dims[1])


def _verify_asset_file(
    path: Path,
    *,
    expected_bytes: int,
    expected_sha256: str | None,
    image_dims: tuple[int, int] | None,
    verify_pil: bool,
) -> dict[str, Any]:
    actual_bytes = path.stat().st_size
    if actual_bytes != expected_bytes:
        raise ValueError(f"Byte mismatch for {path.name}: {actual_bytes} != {expected_bytes}")
    actual_sha = compute_sha256(path)
    if expected_sha256 is not None:
        exp_sha_norm = str(expected_sha256).strip().lower()
        if not exp_sha_norm:
            raise ValueError(f"Blank expected_sha256 provided for {path.name}.")
        if actual_sha != exp_sha_norm:
            raise ValueError(f"SHA-256 mismatch for {path.name}: {actual_sha} != {exp_sha_norm}")
    dims = _check_image_integrity(path, image_dims) if verify_pil else None
    return {"bytes": actual_bytes, "sha256": actual_sha, "dimensions": dims}


def stage_leaf_model_cache(
    models_dir: Path,
    verified_models: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Bind verified symptom weights into ``models_dir`` (``<cwd>/models/``) used by leaf-toolkit.

    Pinned leaf-toolkit (175cffff...) resolves SymptomsDetection/SymptomsSegmentation weights via
    BaseModel.download_file(url, root='models') relative to the process cwd. Staging symlinks
    (or atomic verified copies when symlinks are unsupported) inside ``models_dir`` ensures
    leaf-toolkit reuses exact SHA-256 verified weights instead of redownloading unverified copies.
    Existing files or symlinks are never silently overwritten on mismatch.
    """
    models_dir.mkdir(parents=True, exist_ok=True)
    staged: dict[str, dict[str, Any]] = {}
    for task in ("symptoms_seg", "symptoms_det"):
        if task not in verified_models:
            raise KeyError(f"Missing verified model entry for {task!r}")
        spec = verified_models[task]
        src = Path(spec["path"]).resolve()
        if not src.is_file():
            raise FileNotFoundError(f"Verified model source missing for {task}: {src}")
        exp_bytes = int(spec["bytes"])
        exp_sha = str(spec["sha256"]).lower()
        _verify_asset_file(src, expected_bytes=exp_bytes, expected_sha256=exp_sha, image_dims=None, verify_pil=False)

        dst = models_dir / src.name
        if dst.exists() or dst.is_symlink():
            if not dst.is_file():
                raise ValueError(f"Existing leaf model cache entry is broken or not a file: {dst}")
            _verify_asset_file(dst, expected_bytes=exp_bytes, expected_sha256=exp_sha, image_dims=None, verify_pil=False)
            link_mode = "existing_verified"
        else:
            try:
                dst.symlink_to(src)
                link_mode = "symlink"
            except OSError:
                atomic_copy_file(src, dst, rel_label=src.name)
                link_mode = "copy"

        _verify_asset_file(dst, expected_bytes=exp_bytes, expected_sha256=exp_sha, image_dims=None, verify_pil=False)
        staged[task] = {
            "cache_path": str(dst),
            "resolved_path": str(dst.resolve()),
            "source_path": str(src),
            "bytes": exp_bytes,
            "sha256": exp_sha,
            "link_mode": link_mode,
        }
    return {"staged_utc": utc_now_iso(), "models_dir": str(models_dir.resolve()), "models": staged}


def verify_leaf_model_cache_for_cwd(work_cwd: Path, config: dict[str, Any]) -> dict[str, Any]:
    """Verify ``<work_cwd>/models/<filename>`` exists and matches configured verified weights."""
    leaf_w = config.get("leaf_toolkit_weights")
    models_dir = work_cwd.resolve() / "models"
    errors: list[str] = []
    checked: dict[str, dict[str, Any]] = {}
    if not isinstance(leaf_w, dict):
        return {
            "passed": False,
            "working_dir": str(work_cwd.resolve()),
            "models_dir": str(models_dir),
            "checked": checked,
            "errors": ["config['leaf_toolkit_weights'] missing or invalid."],
        }

    for task in ("symptoms_seg", "symptoms_det"):
        spec = leaf_w.get(task)
        if not isinstance(spec, dict) or not spec.get("path"):
            errors.append(f"config['leaf_toolkit_weights'][{task!r}] missing path specification.")
            continue
        configured_path = Path(str(spec["path"])).resolve()
        cache_file = models_dir / configured_path.name
        if not cache_file.is_file():
            errors.append(
                f"Expected leaf-toolkit cwd cache missing: {cache_file} "
                "(would trigger unverified download by leaf-toolkit)."
            )
            continue
        try:
            exp_bytes = int(spec["bytes"])
            exp_sha = str(spec["sha256"]).lower()
            meta = _verify_asset_file(
                cache_file,
                expected_bytes=exp_bytes,
                expected_sha256=exp_sha,
                image_dims=None,
                verify_pil=False,
            )
        except (OSError, TypeError, ValueError) as exc:
            errors.append(f"leaf-toolkit cwd cache mismatch for {task} ({cache_file}): {exc}")
            continue
        resolved_cache = cache_file.resolve()
        if resolved_cache != configured_path:
            errors.append(
                f"leaf-toolkit cwd cache target mismatch for {task}: "
                f"{resolved_cache} != configured {configured_path}"
            )
            continue
        checked[task] = {
            "cache_path": str(cache_file),
            "resolved_path": str(resolved_cache),
            "bytes": meta["bytes"],
            "sha256": meta["sha256"],
        }

    return {
        "passed": len(errors) == 0,
        "working_dir": str(work_cwd.resolve()),
        "models_dir": str(models_dir),
        "checked": checked,
        "errors": errors,
    }


def stream_download_with_ceiling(
    url: str,
    tmp_path: Path,
    max_bytes: int,
    *,
    headers: dict[str, str] | None = None,
    timeout: int = 120,
) -> int:
    """Stream download ``url`` into ``tmp_path``, aborting if stream exceeds ``max_bytes``."""
    req = urllib.request.Request(url, headers=headers or {})
    total = 0
    with urllib.request.urlopen(req, timeout=timeout) as resp, tmp_path.open("wb") as fh:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(f"Download for {url} exceeded ceiling {max_bytes} bytes (read {total}).")
            fh.write(chunk)
        fh.flush()
        os.fsync(fh.fileno())
    return total


def ensure_verified_asset(
    dest_path: Path,
    *,
    expected_bytes: int,
    expected_sha256: str | None = None,
    cache_path: Path | None = None,
    download_fn: Callable[[Path, int], int] | None = None,
    min_free_bytes: int = 10_000_000_000,
    image_dims: tuple[int, int] | None = None,
    verify_pil: bool = False,
) -> dict[str, Any]:
    """Reuse verified local/Drive asset or download atomically; NEVER overwrite existing files silently."""
    # 1. Existing local asset must be verified; mismatch stops without modifying it.
    if dest_path.exists():
        if not dest_path.is_file():
            raise ValueError(f"Existing asset path is not a regular file: {dest_path}")
        meta = _verify_asset_file(
            dest_path,
            expected_bytes=expected_bytes,
            expected_sha256=expected_sha256,
            image_dims=image_dims,
            verify_pil=verify_pil,
        )
        return {"source": "existing_local", "path": str(dest_path), **meta}

    # 2. Separate Drive cache asset must be verified; corrupt cache stops without overwriting it.
    if cache_path is not None and cache_path.exists():
        if not cache_path.is_file():
            raise ValueError(f"Existing cache path is not a regular file: {cache_path}")
        _verify_asset_file(
            cache_path,
            expected_bytes=expected_bytes,
            expected_sha256=expected_sha256,
            image_dims=image_dims,
            verify_pil=verify_pil,
        )
        existing_anc = next((p for p in (dest_path.parent, *dest_path.parent.parents) if p.is_dir()), dest_path.anchor)
        free = shutil.disk_usage(existing_anc).free
        if free < expected_bytes + min_free_bytes:
            raise OSError(f"Insufficient free space ({free} B) to stage {dest_path.name}.")
        atomic_copy_file(cache_path, dest_path, rel_label=dest_path.name)
        meta = _verify_asset_file(
            dest_path,
            expected_bytes=expected_bytes,
            expected_sha256=expected_sha256,
            image_dims=image_dims,
            verify_pil=verify_pil,
        )
        return {"source": "verified_drive_cache", "cache_path": str(cache_path), "path": str(dest_path), **meta}

    # 3. Download into a temp file with strict byte ceiling and full verification before replace.
    if download_fn is None:
        raise FileNotFoundError(f"Asset absent locally and in cache, and no download_fn provided: {dest_path}")

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(dest_path.parent).free
    if free < expected_bytes + min_free_bytes:
        raise OSError(
            f"Insufficient free disk space in {dest_path.parent}: {free} < {expected_bytes + min_free_bytes}."
        )

    tmp_path = dest_path.parent / f".{dest_path.name}.{os.getpid()}.{time.time_ns()}.dl.tmp"
    try:
        reported_bytes = int(download_fn(tmp_path, expected_bytes))
        if reported_bytes > expected_bytes or tmp_path.stat().st_size > expected_bytes:
            raise ValueError(f"Download for {dest_path.name} exceeded published byte ceiling {expected_bytes}.")
        meta = _verify_asset_file(
            tmp_path,
            expected_bytes=expected_bytes,
            expected_sha256=expected_sha256,
            image_dims=image_dims,
            verify_pil=verify_pil,
        )
        os.replace(tmp_path, dest_path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise

    if cache_path is not None and not cache_path.exists():
        atomic_copy_file(dest_path, cache_path, rel_label=cache_path.name)

    return {
        "source": "fresh_verified_download",
        "path": str(dest_path),
        "cache_path": str(cache_path) if cache_path is not None else None,
        **meta,
    }


def verify_gpu_runtime(
    *,
    allow_cpu_heavy_run: bool = False,
    nvidia_smi_runner: Callable[..., Any] | None = None,
    torch_module: Any | None = None,
) -> dict[str, Any]:
    """Verify working GPU via nvidia-smi enumeration, torch.cuda.is_available(), and CUDA tensor probe."""
    runner = nvidia_smi_runner or subprocess.run
    try:
        proc = runner(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        smi_ok = proc.returncode == 0 and bool((proc.stdout or "").strip())
        smi_out = (proc.stdout or proc.stderr or "").strip()
    except (OSError, subprocess.SubprocessError) as exc:
        smi_ok = False
        smi_out = f"{type(exc).__name__}: {exc}"

    if torch_module is None:
        try:
            import torch as _torch
            torch_mod = _torch
        except Exception as exc:
            torch_mod = None
            cuda_available = False
            probe_error: str | None = f"torch import failed: {type(exc).__name__}: {exc}"
    else:
        torch_mod = torch_module

    cuda_probe_ok = False
    cuda_available = False
    if torch_mod is not None:
        try:
            cuda_available = bool(torch_mod.cuda.is_available())
            if cuda_available:
                tensor = torch_mod.zeros(1, device="cuda")
                val = float(tensor.item())
                cuda_probe_ok = val == 0.0
                probe_error = None if cuda_probe_ok else f"Unexpected CUDA tensor probe value: {val}"
            else:
                probe_error = "torch.cuda.is_available() returned False"
        except Exception as exc:
            probe_error = f"{type(exc).__name__}: {exc}"

    passed = smi_ok and cuda_available and cuda_probe_ok
    result = {
        "passed": passed,
        "nvidia_smi_ok": smi_ok,
        "nvidia_smi_output": smi_out,
        "torch_cuda_available": cuda_available,
        "cuda_tensor_probe_ok": cuda_probe_ok,
        "error": None if passed else (probe_error or f"GPU unavailable: {smi_out}"),
    }
    if not passed and not allow_cpu_heavy_run:
        raise RuntimeError(f"GPU verification failed: {result['error']}")
    return result


def _create_results_zip(
    *,
    telemetry_dir: Path,
    persist_run_dir: Path,
    output_root: Path,
    target_leaf_uid: str,
    run_id: str,
) -> Path:
    """Bundle telemetry, startup provenance, and FULL generated Output tree (no raw inputs or weights)."""
    zip_name = f"k3_results_{target_leaf_uid}_{run_id}.zip"
    zip_path = telemetry_dir / zip_name
    tmp_zip = telemetry_dir / f".{zip_name}.{os.getpid()}.{time.time_ns()}.tmp"
    try:
        with zipfile.ZipFile(tmp_zip, "w") as zf:
            if telemetry_dir.is_dir():
                for log_file in sorted(telemetry_dir.iterdir()):
                    if (
                        log_file.is_file()
                        and not log_file.name.startswith(".")
                        and log_file.name != "checkpoint_status.json"
                        and log_file.suffix.lower() != ".zip"
                    ):
                        zf.write(log_file, arcname=f"telemetry/{log_file.name}", compress_type=zipfile.ZIP_DEFLATED)

            startup_dir = persist_run_dir / "startup"
            if startup_dir.is_dir():
                for sfile in sorted(startup_dir.iterdir()):
                    if sfile.is_file() and not sfile.name.startswith("."):
                        zf.write(sfile, arcname=f"startup/{sfile.name}", compress_type=zipfile.ZIP_DEFLATED)

            for src, rel_arc in collect_generated_output_files(output_root):
                ctype = (
                    zipfile.ZIP_STORED
                    if src.suffix.lower() in IMAGE_STORE_SUFFIXES
                    else zipfile.ZIP_DEFLATED
                )
                zf.write(src, arcname=rel_arc, compress_type=ctype)
        os.replace(tmp_zip, zip_path)
    except Exception:
        try:
            tmp_zip.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return zip_path


def sync_run_snapshot(
    config: dict[str, Any],
    persist_run_dir: Path,
    *,
    run_id: str,
    config_path: Path | None = None,
    include_zip: bool = False,
    synced_output_state: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Incrementally sync telemetry, startup records, and generated Output files atomically."""
    target_uid = str(config["target_leaf_uid"])
    telemetry_dir = Path(config["telemetry_dir"])
    output_root = Path(config["output_root"])

    persist_run_dir.mkdir(parents=True, exist_ok=True)
    cache_state = synced_output_state if synced_output_state is not None else {}
    records_by_rel: dict[str, dict[str, Any]] = {}
    sync_errors: list[str] = []

    def _copy_item(src: Path, rel_path: str) -> None:
        if not src.is_file():
            return
        try:
            rec = atomic_copy_file(src, persist_run_dir / rel_path, rel_label=rel_path)
            records_by_rel[rel_path] = rec
        except OSError as exc:
            sync_errors.append(f"{rel_path}: {exc}")

    if config_path is not None and config_path.is_file():
        _copy_item(config_path, "config.json")

    raw_manifest_raw = config.get("raw_manifest_path")
    if raw_manifest_raw:
        _copy_item(Path(str(raw_manifest_raw)), "raw_manifest.json")

    retry_prov_src = telemetry_dir / "retry_provenance.json"
    if retry_prov_src.is_file():
        _copy_item(retry_prov_src, "retry_provenance.json")

    if telemetry_dir.is_dir():
        for src in sorted(telemetry_dir.iterdir()):
            if (
                src.is_file()
                and not src.name.startswith(".")
                and src.name != "checkpoint_status.json"
                and src.suffix.lower() != ".zip"
            ):
                _copy_item(src, f"telemetry/{src.name}")

    startup_dir = persist_run_dir / "startup"
    if startup_dir.is_dir():
        for src in sorted(startup_dir.iterdir()):
            if src.is_file() and not src.name.startswith("."):
                rel_s = f"startup/{src.name}"
                records_by_rel[rel_s] = {
                    "relative_path": rel_s,
                    "bytes": src.stat().st_size,
                    "sha256": compute_sha256(src),
                }

    for src, rel_path in collect_generated_output_files(output_root):
        try:
            st = src.stat()
        except OSError as exc:
            sync_errors.append(f"{rel_path}: {exc}")
            continue
        sig = (st.st_mtime_ns, st.st_size)
        prev = cache_state.get(rel_path)
        dst = persist_run_dir / rel_path
        if (
            not include_zip
            and prev is not None
            and prev.get("sig") == sig
            and dst.is_file()
            and dst.stat().st_size == st.st_size
        ):
            records_by_rel[rel_path] = prev["record"]
            continue
        _copy_item(src, rel_path)
        if rel_path in records_by_rel:
            cache_state[rel_path] = {"sig": sig, "record": records_by_rel[rel_path]}

    inventory = build_output_inventory(output_root, target_uid)
    inv_path = persist_run_dir / "output_inventory.json"
    try:
        atomic_write_json(inv_path, inventory)
        records_by_rel["output_inventory.json"] = {
            "relative_path": "output_inventory.json",
            "bytes": inv_path.stat().st_size,
            "sha256": compute_sha256(inv_path),
        }
    except OSError as exc:
        sync_errors.append(f"output_inventory.json: {exc}")

    zip_record: dict[str, Any] | None = None
    if include_zip:
        try:
            zip_local = _create_results_zip(
                telemetry_dir=telemetry_dir,
                persist_run_dir=persist_run_dir,
                output_root=output_root,
                target_leaf_uid=target_uid,
                run_id=run_id,
            )
            zip_record = atomic_copy_file(zip_local, persist_run_dir / zip_local.name, rel_label=zip_local.name)
            records_by_rel[zip_local.name] = zip_record
        except OSError as exc:
            sync_errors.append(f"results_zip: {exc}")

    return {
        "synced_utc": utc_now_iso(),
        "persist_run_dir": str(persist_run_dir),
        "copied_files": [records_by_rel[k] for k in sorted(records_by_rel)],
        "zip_record": zip_record,
        "sync_errors": sync_errors,
        "passed": len(sync_errors) == 0,
    }


def verify_persisted_evidence(
    persist_run_dir: Path,
    expected_records: list[dict[str, Any]],
    *,
    output_root: Path | None = None,
    target_leaf_uid: str = EXPECTED_TARGET_LEAF_UID,
    expected_zip_name: str | None = None,
) -> dict[str, Any]:
    """Recompute persisted file sizes/SHA-256 and check Output + ZIP completeness and raw/weight exclusions."""
    errors: list[str] = []
    verified_files: list[dict[str, Any]] = []
    records_by_rel: dict[str, dict[str, Any]] = {}

    if not expected_records:
        errors.append("No synced file records provided for persistence verification.")

    for rec in expected_records:
        rel_path = str(rec["relative_path"])
        if rel_path in records_by_rel:
            continue
        target = persist_run_dir / rel_path
        if not target.is_file():
            errors.append(f"Missing persisted file: {rel_path}")
            continue
        actual_bytes = target.stat().st_size
        actual_sha = compute_sha256(target)
        if actual_bytes != int(rec["bytes"]):
            errors.append(f"Byte mismatch for {rel_path}: {actual_bytes} != {rec['bytes']}")
        if actual_sha != str(rec["sha256"]):
            errors.append(f"SHA-256 mismatch for {rel_path}: {actual_sha} != {rec['sha256']}")
        item = {"relative_path": rel_path, "bytes": actual_bytes, "sha256": actual_sha}
        verified_files.append(item)
        records_by_rel[rel_path] = item

    # Confirm no raw inputs or model weights leaked into persistence directory.
    if persist_run_dir.is_dir():
        for p in persist_run_dir.rglob("*"):
            if not p.is_file():
                continue
            rel = p.relative_to(persist_run_dir)
            if any(part.lower() in EXCLUDED_OUTPUT_DIR_NAMES for part in rel.parts[:-1]):
                errors.append(f"Forbidden raw/cache directory found in persistence: {rel.as_posix()}")
            if p.suffix.lower() in EXCLUDED_WEIGHT_SUFFIXES:
                errors.append(f"Forbidden weight file found in persistence: {rel.as_posix()}")

    # Verify required reports on persisted storage.
    for req_rel in REQUIRED_SUCCESS_TELEMETRY:
        data = _safe_read_json(persist_run_dir / req_rel)
        if data is None:
            errors.append(f"Missing or unreadable required report on persist storage: {req_rel}")
        elif data.get("passed") is not True:
            errors.append(f"Required report is not passed=True on persist storage: {req_rel}")

    # Verify full generated Output inventory & stage counts.
    expected_output_map: dict[str, int] = {}
    if output_root is not None:
        inv = build_output_inventory(output_root, target_leaf_uid)
        for stage_key in REQUIRED_GENERATED_STAGE_KEYS:
            cnt = int(inv["stages"].get(stage_key, {}).get("file_count", 0))
            if cnt < 1:
                errors.append(f"Missing generated outputs for required stage category {stage_key}.")

        for src, rel_out in collect_generated_output_files(output_root):
            expected_output_map[rel_out] = src.stat().st_size
            persisted_out = persist_run_dir / rel_out
            if not persisted_out.is_file():
                errors.append(f"Missing generated output file on persist storage: {rel_out}")
                continue
            p_bytes = persisted_out.stat().st_size
            p_sha = compute_sha256(persisted_out)
            if p_bytes != src.stat().st_size or p_sha != compute_sha256(src):
                errors.append(f"Generated output digest/size mismatch on persist storage: {rel_out}")

    # Verify ZIP archive contains every generated Output file and telemetry report cleanly.
    if expected_zip_name:
        zip_path = persist_run_dir / expected_zip_name
        if not zip_path.is_file():
            errors.append(f"Missing persisted results archive: {expected_zip_name}")
        else:
            try:
                with zipfile.ZipFile(zip_path, "r") as zf:
                    zip_sizes = {info.filename: info.file_size for info in zf.infolist() if not info.is_dir()}
                    for zname in zip_sizes:
                        zpath = Path(zname)
                        if any(part.lower() in EXCLUDED_OUTPUT_DIR_NAMES for part in zpath.parts[:-1]):
                            errors.append(f"Forbidden raw folder inside ZIP: {zname}")
                        if zpath.suffix.lower() in EXCLUDED_WEIGHT_SUFFIXES:
                            errors.append(f"Forbidden weight file inside ZIP: {zname}")
                    for req_rel in REQUIRED_SUCCESS_TELEMETRY:
                        if req_rel not in zip_sizes:
                            errors.append(f"Missing {req_rel} inside results archive {expected_zip_name}.")
                    for rel_out, exp_sz in expected_output_map.items():
                        if rel_out not in zip_sizes:
                            errors.append(f"Missing generated output {rel_out} inside results archive {expected_zip_name}.")
                        elif zip_sizes[rel_out] != exp_sz:
                            errors.append(f"ZIP byte mismatch for {rel_out}: {zip_sizes[rel_out]} != {exp_sz}")
            except (OSError, zipfile.BadZipFile) as exc:
                errors.append(f"Unreadable results archive {expected_zip_name}: {exc}")

    payload = {
        "verified_utc": utc_now_iso(),
        "persist_run_dir": str(persist_run_dir),
        "passed": len(errors) == 0,
        "verified_file_count": len(verified_files),
        "errors": errors,
        "files": verified_files,
    }
    atomic_write_json(persist_run_dir / "evidence_checksums.json", payload)
    return payload


def _write_checkpoint_status_safe(
    *,
    telemetry_dir: Path,
    persist_run_dir: Path | None,
    payload: dict[str, Any],
) -> None:
    """Write checkpoint_status.json locally, and best-effort to Drive if available."""
    atomic_write_json(telemetry_dir / "checkpoint_status.json", payload)
    if persist_run_dir is not None:
        atomic_write_json(persist_run_dir / "checkpoint_status.json", payload)


def _build_runner_cmd(
    *,
    python_executable: str,
    runner_path: Path,
    subcommand: str,
    config_path: Path,
    allow_non_linux: bool,
    skip_git_commit_check: bool,
    source_run_dir: Path | None = None,
    expected_source_run_id: str | None = None,
) -> list[str]:
    cmd = [python_executable, "-B", str(runner_path), subcommand, "--config", str(config_path)]
    if subcommand == "retry-track":
        if source_run_dir is None:
            raise ValueError("source_run_dir is required for subcommand='retry-track'")
        cmd.extend(["--source-run-dir", str(source_run_dir)])
        if expected_source_run_id:
            cmd.extend(["--expected-source-run-id", expected_source_run_id])
    if subcommand in ("preflight", "run", "retry-track"):
        if allow_non_linux:
            cmd.append("--allow-non-linux")
        if skip_git_commit_check:
            cmd.append("--skip-git-commit-check")
    return cmd


def _run_subprocess_streaming(
    cmd: list[str],
    *,
    log_fh: Any,
    header: str,
    cwd: Path | None = None,
    on_poll: Any | None = None,
    poll_sleep_sec: float = 0.2,
) -> int:
    cwd_str = str(cwd) if cwd is not None else None
    log_fh.write(f"\n=== [{utc_now_iso()}] {header} (cwd={cwd_str}): {' '.join(cmd)} ===\n")
    log_fh.flush()
    proc = subprocess.Popen(
        cmd,
        cwd=cwd_str,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        while True:
            rc = proc.poll()
            if on_poll is not None:
                on_poll()
            if rc is not None:
                return int(rc)
            time.sleep(poll_sleep_sec)
    except BaseException:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        raise


def _build_retry_provenance_payload(
    *,
    run_id: str,
    source_run_dir: Path,
    runner_path: Path,
    run_report: dict[str, Any],
    validate_passed: bool | None = None,
    validation_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build top-level retry provenance linking source run, compat layer, and retry validation."""
    embedded = run_report.get("retry_provenance") if isinstance(run_report.get("retry_provenance"), dict) else {}
    stages = run_report.get("stages") if isinstance(run_report.get("stages"), list) else []
    s06 = next((st for st in stages if isinstance(st, dict) and st.get("stage") == "06_track"), {})
    s06_kwargs = s06.get("effective_kwargs") if isinstance(s06.get("effective_kwargs"), dict) else {}
    return {
        "schema_version": 1,
        "retry_run_id": run_id,
        "execution_mode": "stage_06_track_retry_from_verified_prior_outputs",
        "is_end_to_end_fresh_run": False,
        "recorded_utc": utc_now_iso(),
        "source_run_id": embedded.get("source_run_id") or source_run_dir.name,
        "source_run_dir": str(source_run_dir),
        "supervisor_sha256": compute_sha256(Path(__file__).resolve()),
        "retry_runner_sha256": compute_sha256(runner_path),
        "source_runner_sha256": embedded.get("source_runner_sha256"),
        "source_report_hashes": embedded.get("source_report_hashes"),
        "reused_stages": embedded.get("reused_stages", ["01_detect", "03_align_img", "04_predict", "05_align_msk"]),
        "executed_stages": embedded.get("executed_stages", ["06_track"]),
        "copied_prerequisite_file_count": embedded.get("copied_prerequisite_file_count"),
        "copied_prerequisite_total_bytes": embedded.get("copied_prerequisite_total_bytes"),
        "numpy_in1d_compat": embedded.get(
            "numpy_in1d_compat",
            {
                "numpy_version": s06_kwargs.get("numpy_version"),
                "numpy_in1d_compat_added": s06_kwargs.get("numpy_in1d_compat_added"),
                "implementation": s06_kwargs.get("numpy_in1d_compat_implementation"),
            },
        ),
        "select_roi_compat": embedded.get(
            "select_roi_compat",
            {
                "numpy_version": s06_kwargs.get("numpy_version"),
                "select_roi_compat_applied": s06_kwargs.get("select_roi_compat_applied"),
                "implementation": s06_kwargs.get("select_roi_compat_implementation"),
                "empty_img_dtype": s06_kwargs.get("select_roi_empty_img_dtype"),
            },
        ),
        "stage_06_status": s06.get("status"),
        "distance_profile": s06_kwargs.get("distance_profile"),
        "stage_06_deviation": next(
            (d for d in (run_report.get("deviations_from_author_entrypoints") or []) if str(d).startswith("06_track:")),
            None,
        ),
        "run_report_passed": run_report.get("passed"),
        "validate_passed": validate_passed,
        "validation_stage_summary": (
            {
                k: v.get("passed")
                for k, v in (validation_report.get("stage_checks") or {}).items()
                if isinstance(v, dict)
            }
            if isinstance(validation_report, dict)
            else None
        ),
        "aborted_at": run_report.get("aborted_at"),
    }


def run_supervised(
    *,
    config_path: Path,
    persist_dir: Path,
    run_id: str,
    runner_path: Path,
    working_dir: Path | None = None,
    startup_dir: Path | None = None,
    retry_stage06_from_run_dir: Path | None = None,
    sync_interval_sec: float = 20.0,
    allow_non_linux: bool = False,
    skip_git_commit_check: bool = False,
    allow_unmounted_for_tests: bool = False,
    mount_root: Path = Path("/content/drive"),
    mounts_path: Path = Path("/proc/mounts"),
    python_executable: str = sys.executable,
) -> dict[str, Any]:
    """Execute preflight -> run/retry-track -> validate with collision, Drive mount, cwd cache, and full Output checks."""
    cfg_resolved = config_path.resolve()
    runner_resolved = runner_path.resolve()
    work_cwd = working_dir.resolve() if working_dir is not None else cfg_resolved.parent
    is_retry = retry_stage06_from_run_dir is not None
    source_run_resolved = retry_stage06_from_run_dir.resolve() if retry_stage06_from_run_dir is not None else None
    exec_subcommand = "retry-track" if is_retry else "run"
    config = json.loads(cfg_resolved.read_text(encoding="utf-8"))

    telemetry_dir = Path(config["telemetry_dir"]).resolve()
    output_root = Path(config["output_root"]).resolve()
    persist_root = persist_dir.resolve()
    persist_run_dir = persist_root / "runs" / run_id
    started_utc = utc_now_iso()

    def _base_status(
        *,
        status: str,
        complete: bool,
        is_partial: bool,
        exit_code: int | None,
        phase: str,
        finished_utc: str | None = None,
        failure_reason: str | None = None,
        periodic_sync_count: int = 0,
        subcommand_results: dict[str, dict[str, Any]] | None = None,
        evidence_verification: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        prog = _safe_read_json(telemetry_dir / "progress.json") or {}
        return {
            "schema_version": 1,
            "run_id": run_id,
            "execution_mode": (
                "stage_06_track_retry_from_verified_prior_outputs"
                if is_retry
                else ("end_to_end_2023_corrected_crop"
                      if config.get("crop_coordinate_mode") == "original_roi_v1" else "end_to_end_2023")
            ),
            "crop_coordinate_mode": config.get("crop_coordinate_mode", "author_legacy"),
            "is_end_to_end_fresh_run": not is_retry,
            "source_run_id": source_run_resolved.name if source_run_resolved is not None else None,
            "source_run_dir": str(source_run_resolved) if source_run_resolved is not None else None,
            "reused_stages": (
                ["01_detect", "03_align_img", "04_predict", "05_align_msk"] if is_retry else []
            ),
            "executed_stages": ["06_track"] if is_retry else ["01_detect", "03_align_img", "04_predict", "05_align_msk", "06_track"],
            "target_leaf_uid": config.get("target_leaf_uid"),
            "year": config.get("year"),
            "status": status,
            "complete": complete,
            "is_partial": is_partial,
            "exit_code": exit_code,
            "phase": phase,
            "started_utc": started_utc,
            "updated_utc": utc_now_iso(),
            "finished_utc": finished_utc,
            "current_stage": prog.get("current_stage"),
            "completed_stages": prog.get("completed_stages", []),
            "failed_stage": prog.get("failed_stage"),
            "periodic_sync_count": periodic_sync_count,
            "subcommands": subcommand_results or {},
            "working_dir": str(work_cwd),
            "telemetry_dir": str(telemetry_dir),
            "output_root": str(output_root),
            "persist_run_dir": str(persist_run_dir),
            "failure_reason": failure_reason,
            "evidence_verification": evidence_verification,
        }

    # Pre-write collision guard BEFORE touching any directory or writing any byte.
    collision_errors: list[str] = []
    if persist_run_dir.exists():
        collision_errors.append(f"persist run directory already exists (occupied run_id): {persist_run_dir}")
    if is_retry and source_run_resolved is not None:
        if source_run_resolved == persist_run_dir.resolve():
            collision_errors.append(f"retry run_id must be distinct from source run directory: {persist_run_dir}")
        if not source_run_resolved.is_dir():
            collision_errors.append(f"retry_stage06_from_run_dir does not exist: {source_run_resolved}")
    if telemetry_dir.exists() and any(telemetry_dir.iterdir()):
        collision_errors.append(f"telemetry_dir is already non-empty: {telemetry_dir}")
    if output_root.exists() and any(output_root.iterdir()):
        collision_errors.append(f"output_root is already non-empty: {output_root}")
    if collision_errors:
        return _base_status(
            status="FAILED",
            complete=False,
            is_partial=True,
            exit_code=1,
            phase="pre_write_collision_guard",
            finished_utc=utc_now_iso(),
            failure_reason="; ".join(collision_errors),
        )

    # Validate active mounted Drive BEFORE creating any run directory inside persist_dir.
    mount_check = validate_drive_mount(
        persist_dir,
        allow_unmounted_for_tests=allow_unmounted_for_tests,
        mount_root=mount_root,
        mounts_path=mounts_path,
        check_writable=True,
    )
    if not mount_check["passed"]:
        telemetry_dir.mkdir(parents=True, exist_ok=True)
        payload = _base_status(
            status="FAILED",
            complete=False,
            is_partial=True,
            exit_code=1,
            phase="drive_mount_guard",
            finished_utc=utc_now_iso(),
            failure_reason=str(mount_check["error"]),
        )
        _write_checkpoint_status_safe(telemetry_dir=telemetry_dir, persist_run_dir=None, payload=payload)
        return payload

    # Verify leaf-toolkit <cwd>/models cache matches verified weights BEFORE launching runner.
    cache_check = verify_leaf_model_cache_for_cwd(work_cwd, config)
    if not cache_check["passed"]:
        telemetry_dir.mkdir(parents=True, exist_ok=True)
        payload = _base_status(
            status="FAILED",
            complete=False,
            is_partial=True,
            exit_code=1,
            phase="leaf_model_cache_guard",
            finished_utc=utc_now_iso(),
            failure_reason="; ".join(cache_check["errors"]),
        )
        _write_checkpoint_status_safe(telemetry_dir=telemetry_dir, persist_run_dir=None, payload=payload)
        return payload

    # Now claim fresh local & persisted run directories atomically.
    telemetry_dir.mkdir(parents=True, exist_ok=True)
    stdout_log_path = telemetry_dir / "supervisor_stdout.log"
    sync_interval = max(0.02, float(sync_interval_sec))
    poll_sleep = min(0.2, sync_interval / 4.0)
    periodic_sync_count = 0
    subcommand_results: dict[str, dict[str, Any]] = {}
    synced_output_state: dict[str, dict[str, Any]] = {}

    final_status = "FAILED"
    final_exit = 1
    failure_reason: str | None = None
    evidence_check: dict[str, Any] | None = None

    try:
        persist_run_dir.mkdir(parents=True, exist_ok=False)
        if startup_dir is not None and startup_dir.is_dir():
            for sfile in sorted(startup_dir.iterdir()):
                if sfile.is_file() and not sfile.name.startswith("."):
                    atomic_copy_file(sfile, persist_run_dir / "startup" / sfile.name, rel_label=f"startup/{sfile.name}")

        _write_checkpoint_status_safe(
            telemetry_dir=telemetry_dir,
            persist_run_dir=persist_run_dir,
            payload=_base_status(
                status="INITIALIZING",
                complete=False,
                is_partial=True,
                exit_code=None,
                phase="init",
                periodic_sync_count=periodic_sync_count,
                subcommand_results=subcommand_results,
            ),
        )
    except OSError as exc:
        failure_reason = f"Failed to initialize persistence directory: {exc}"
        payload = _base_status(
            status="FAILED",
            complete=False,
            is_partial=True,
            exit_code=1,
            phase="init",
            finished_utc=utc_now_iso(),
            failure_reason=failure_reason,
        )
        _write_checkpoint_status_safe(telemetry_dir=telemetry_dir, persist_run_dir=None, payload=payload)
        return payload

    def _checked_sync(*, include_zip: bool = False) -> dict[str, Any]:
        mc = validate_drive_mount(
            persist_dir,
            allow_unmounted_for_tests=allow_unmounted_for_tests,
            mount_root=mount_root,
            mounts_path=mounts_path,
            check_writable=False,
        )
        if not mc["passed"]:
            raise OSError(str(mc["error"]))
        return sync_run_snapshot(
            config,
            persist_run_dir,
            run_id=run_id,
            config_path=cfg_resolved,
            include_zip=include_zip,
            synced_output_state=synced_output_state,
        )

    progress_path = telemetry_dir / "progress.json"
    last_prog_sig: tuple[int, int] | None = None
    last_sync_mono = 0.0

    with stdout_log_path.open("a", encoding="utf-8") as log_fh:
        try:
            # 1. Preflight
            _write_checkpoint_status_safe(
                telemetry_dir=telemetry_dir,
                persist_run_dir=persist_run_dir,
                payload=_base_status(
                    status="RUNNING_PREFLIGHT",
                    complete=False,
                    is_partial=True,
                    exit_code=None,
                    phase="preflight",
                    periodic_sync_count=periodic_sync_count,
                    subcommand_results=subcommand_results,
                ),
            )
            pre_rc = _run_subprocess_streaming(
                _build_runner_cmd(
                    python_executable=python_executable,
                    runner_path=runner_resolved,
                    subcommand="preflight",
                    config_path=cfg_resolved,
                    allow_non_linux=allow_non_linux,
                    skip_git_commit_check=skip_git_commit_check,
                ),
                log_fh=log_fh,
                header="preflight",
                cwd=work_cwd,
            )
            pre_rep = _safe_read_json(telemetry_dir / "preflight_report.json") or {}
            pre_ok = pre_rc == 0 and pre_rep.get("passed") is True
            subcommand_results["preflight"] = {"returncode": pre_rc, "passed": pre_ok}
            snap = _checked_sync()
            if not snap["passed"]:
                raise OSError(f"Sync errors after preflight: {snap['sync_errors']}")

            if not pre_ok:
                failure_reason = f"preflight failed (rc={pre_rc}, passed={pre_rep.get('passed')})"
            else:
                # 2. Run pipeline with incremental periodic + settled-progress sync
                _write_checkpoint_status_safe(
                    telemetry_dir=telemetry_dir,
                    persist_run_dir=persist_run_dir,
                    payload=_base_status(
                        status="RUNNING_PIPELINE",
                        complete=False,
                        is_partial=True,
                        exit_code=None,
                        phase="run",
                        periodic_sync_count=periodic_sync_count,
                        subcommand_results=subcommand_results,
                    ),
                )
                last_sync_mono = time.monotonic()
                settle_delay = min(0.25, sync_interval)
                pending_prog_sig: tuple[int, int] | None = None
                pending_prog_mono = 0.0

                def _poll_sync() -> None:
                    nonlocal last_prog_sig, last_sync_mono, periodic_sync_count, pending_prog_sig, pending_prog_mono
                    now = time.monotonic()
                    sig: tuple[int, int] | None = None
                    if progress_path.is_file():
                        try:
                            st = progress_path.stat()
                            sig = (st.st_mtime_ns, st.st_size)
                        except OSError:
                            sig = None
                    if sig != pending_prog_sig:
                        pending_prog_sig = sig
                        pending_prog_mono = now
                    prog_settled = sig is not None and sig != last_prog_sig and (now - pending_prog_mono) >= settle_delay
                    if prog_settled or ((now - last_sync_mono) >= sync_interval):
                        last_prog_sig = sig
                        last_sync_mono = now
                        periodic_sync_count += 1
                        _write_checkpoint_status_safe(
                            telemetry_dir=telemetry_dir,
                            persist_run_dir=persist_run_dir,
                            payload=_base_status(
                                status="RUNNING_PIPELINE",
                                complete=False,
                                is_partial=True,
                                exit_code=None,
                                phase="run",
                                periodic_sync_count=periodic_sync_count,
                                subcommand_results=subcommand_results,
                            ),
                        )
                        p_snap = _checked_sync()
                        if not p_snap["passed"]:
                            raise OSError(f"Periodic sync errors: {p_snap['sync_errors']}")

                run_rc = _run_subprocess_streaming(
                    _build_runner_cmd(
                        python_executable=python_executable,
                        runner_path=runner_resolved,
                        subcommand=exec_subcommand,
                        config_path=cfg_resolved,
                        allow_non_linux=allow_non_linux,
                        skip_git_commit_check=skip_git_commit_check,
                        source_run_dir=source_run_resolved,
                        expected_source_run_id=source_run_resolved.name if source_run_resolved is not None else None,
                    ),
                    log_fh=log_fh,
                    header=exec_subcommand,
                    cwd=work_cwd,
                    on_poll=_poll_sync,
                    poll_sleep_sec=poll_sleep,
                )
                run_rep = _safe_read_json(telemetry_dir / "run_report.json") or {}
                run_ok = run_rc == 0 and run_rep.get("passed") is True
                subcommand_results[exec_subcommand] = {"returncode": run_rc, "passed": run_ok}
                if is_retry and source_run_resolved is not None:
                    atomic_write_json(
                        telemetry_dir / "retry_provenance.json",
                        _build_retry_provenance_payload(
                            run_id=run_id,
                            source_run_dir=source_run_resolved,
                            runner_path=runner_resolved,
                            run_report=run_rep,
                            validate_passed=None,
                            validation_report=None,
                        ),
                    )
                r_snap = _checked_sync()
                if not r_snap["passed"]:
                    raise OSError(f"Post-run sync errors: {r_snap['sync_errors']}")

                if not run_ok:
                    failure_reason = f"{exec_subcommand} failed (rc={run_rc}, passed={run_rep.get('passed')})"
                else:
                    # 3. Validate
                    _write_checkpoint_status_safe(
                        telemetry_dir=telemetry_dir,
                        persist_run_dir=persist_run_dir,
                        payload=_base_status(
                            status="RUNNING_VALIDATE",
                            complete=False,
                            is_partial=True,
                            exit_code=None,
                            phase="validate",
                            periodic_sync_count=periodic_sync_count,
                            subcommand_results=subcommand_results,
                        ),
                    )
                    val_rc = _run_subprocess_streaming(
                        _build_runner_cmd(
                            python_executable=python_executable,
                            runner_path=runner_resolved,
                            subcommand="validate",
                            config_path=cfg_resolved,
                            allow_non_linux=allow_non_linux,
                            skip_git_commit_check=skip_git_commit_check,
                        ),
                        log_fh=log_fh,
                        header="validate",
                        cwd=work_cwd,
                    )
                    val_rep = _safe_read_json(telemetry_dir / "validation_report.json") or {}
                    val_ok = val_rc == 0 and val_rep.get("passed") is True
                    subcommand_results["validate"] = {"returncode": val_rc, "passed": val_ok}
                    if is_retry and source_run_resolved is not None:
                        atomic_write_json(
                            telemetry_dir / "retry_provenance.json",
                            _build_retry_provenance_payload(
                                run_id=run_id,
                                source_run_dir=source_run_resolved,
                                runner_path=runner_resolved,
                                run_report=run_rep,
                                validate_passed=val_ok,
                                validation_report=val_rep,
                            ),
                        )

                    log_fh.flush()
                    snap = _checked_sync(include_zip=val_ok)

                    if not val_ok:
                        failure_reason = f"validate failed (rc={val_rc}, passed={val_rep.get('passed')})"
                    elif not snap["passed"]:
                        failure_reason = f"final Drive/persist sync errors: {snap['sync_errors']}"
                    else:
                        zip_name = snap["zip_record"]["relative_path"] if snap.get("zip_record") else None
                        evidence_check = verify_persisted_evidence(
                            persist_run_dir,
                            snap["copied_files"],
                            output_root=output_root,
                            target_leaf_uid=str(config["target_leaf_uid"]),
                            expected_zip_name=zip_name,
                        )
                        if evidence_check["passed"]:
                            final_status = "COMPLETE"
                            final_exit = 0
                        else:
                            failure_reason = f"persisted evidence verification failed: {evidence_check['errors']}"
        except KeyboardInterrupt:
            final_status = "INCOMPLETE"
            final_exit = 130
            failure_reason = "Interrupted during supervised execution."
            try:
                _checked_sync()
            except OSError:
                pass
        except OSError as exc:
            final_status = "FAILED"
            final_exit = 1
            failure_reason = f"Persistence I/O failure: {exc}"

    final_payload = _base_status(
        status=final_status,
        complete=(final_status == "COMPLETE"),
        is_partial=(final_status != "COMPLETE"),
        exit_code=final_exit,
        phase="done",
        finished_utc=utc_now_iso(),
        failure_reason=failure_reason,
        periodic_sync_count=periodic_sync_count,
        subcommand_results=subcommand_results,
        evidence_verification=evidence_check,
    )
    atomic_write_json(telemetry_dir / "checkpoint_status.json", final_payload)
    final_drive_error: str | None = None
    try:
        mc = validate_drive_mount(
            persist_dir,
            allow_unmounted_for_tests=allow_unmounted_for_tests,
            mount_root=mount_root,
            mounts_path=mounts_path,
            check_writable=False,
        )
        if not mc["passed"]:
            final_drive_error = f"Final Drive mount check failed: {mc['error']}"
        else:
            atomic_write_json(persist_run_dir / "checkpoint_status.json", final_payload)
    except OSError as exc:
        final_drive_error = f"Final Drive checkpoint write failed: {exc}"

    if final_drive_error is not None:
        # Preserve truthful local failure if Drive vanished or failed mount check on final write.
        final_payload["final_drive_checkpoint_error"] = final_drive_error
        if final_payload["status"] == "COMPLETE":
            final_payload["status"] = "FAILED"
            final_payload["complete"] = False
            final_payload["is_partial"] = True
            final_payload["exit_code"] = 1
            final_payload["failure_reason"] = final_drive_error
            final_payload["updated_utc"] = utc_now_iso()
        elif not final_payload.get("failure_reason"):
            final_payload["failure_reason"] = final_drive_error
        atomic_write_json(telemetry_dir / "checkpoint_status.json", final_payload)
    return final_payload


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="K3 supervised runner with Drive checkpoint sync.")
    parser.add_argument("--config", required=True, help="Path to K3 config.json.")
    parser.add_argument("--persist-dir", required=True, help="Persistent root directory (mounted Google Drive).")
    parser.add_argument("--run-id", required=True, help="Unique run identifier (e.g. RUN_TAG).")
    parser.add_argument(
        "--runner",
        default=str(Path(__file__).resolve().with_name("k3_one_sequence.py")),
        help="Path to k3_one_sequence.py runner.",
    )
    parser.add_argument(
        "--cwd",
        default=None,
        help="Explicit working directory for runner subprocesses (defaults to config parent; must contain models/ cache for leaf-toolkit).",
    )
    parser.add_argument("--startup-dir", default=None, help="Optional directory containing startup provenance files.")
    parser.add_argument(
        "--retry-stage06-from-run",
        default=None,
        help="Optional persisted prior run directory whose verified Stages 01/03/04/05 outputs are reused for a Stage 06 retry.",
    )
    parser.add_argument("--sync-interval", type=float, default=20.0, help="Periodic snapshot sync interval (seconds).")
    parser.add_argument("--allow-non-linux", action="store_true", help="Forward --allow-non-linux (tests only).")
    parser.add_argument("--skip-git-commit-check", action="store_true", help="Forward --skip-git-commit-check (tests only).")
    parser.add_argument(
        "--allow-unmounted-persist-for-tests",
        action="store_true",
        help="Explicit test-only override allowing unmounted persistence paths (never enable on Colab).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    result = run_supervised(
        config_path=Path(args.config),
        persist_dir=Path(args.persist_dir),
        run_id=args.run_id,
        runner_path=Path(args.runner),
        working_dir=Path(args.cwd) if args.cwd else None,
        startup_dir=Path(args.startup_dir) if args.startup_dir else None,
        retry_stage06_from_run_dir=Path(args.retry_stage06_from_run) if args.retry_stage06_from_run else None,
        sync_interval_sec=args.sync_interval,
        allow_non_linux=args.allow_non_linux,
        skip_git_commit_check=args.skip_git_commit_check,
        allow_unmounted_for_tests=args.allow_unmounted_persist_for_tests,
    )
    print(
        json.dumps(
            {
                "run_id": result["run_id"],
                "status": result["status"],
                "complete": result["complete"],
                "is_partial": result["is_partial"],
                "exit_code": result["exit_code"],
                "persist_run_dir": result["persist_run_dir"],
                "failure_reason": result.get("failure_reason"),
            },
            indent=2,
        )
    )
    return int(result["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
