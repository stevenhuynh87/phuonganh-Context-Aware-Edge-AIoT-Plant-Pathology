"""Lightweight Colab runtime probe for K3 planning (no secrets, env vars, or tokens)."""

from __future__ import annotations

import importlib
import importlib.metadata
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

PACKAGES_TO_CHECK = (
    "torch",
    "torchvision",
    "ultralytics",
    "leaf-toolkit",
    "opencv-python",
    "opencv-contrib-python",
    "scikit-image",
    "scikit-learn",
    "scipy",
    "numpy",
    "pandas",
    "Pillow",
    "imageio",
    "natsort",
    "matplotlib",
    "tqdm",
    "pytest",
)

MODULES_TO_IMPORT = (
    "torch",
    "ultralytics",
    "leaf",
    "cv2",
    "skimage",
    "scipy",
    "numpy",
    "pandas",
    "PIL",
    "imageio",
    "natsort",
)


def probe_gpu() -> dict[str, Any]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return {"available": False, "output": None, "note": "nvidia-smi not found"}
    proc = subprocess.run(
        [
            exe,
            "--query-gpu=name,memory.total,memory.used,memory.free,driver_version",
            "--format=csv",
        ],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    return {
        "available": proc.returncode == 0,
        "returncode": proc.returncode,
        "output": proc.stdout.strip() if proc.returncode == 0 else proc.stderr.strip(),
    }


def probe_packages() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for dist_name in PACKAGES_TO_CHECK:
        try:
            versions[dist_name] = importlib.metadata.version(dist_name)
        except importlib.metadata.PackageNotFoundError:
            versions[dist_name] = None
    return versions


def probe_imports() -> dict[str, dict[str, Any]]:
    status: dict[str, dict[str, Any]] = {}
    for mod_name in MODULES_TO_IMPORT:
        try:
            mod = importlib.import_module(mod_name)
            status[mod_name] = {
                "ok": True,
                "version": getattr(mod, "__version__", None),
            }
        except Exception as exc:
            status[mod_name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    return status


def probe_leaf_models() -> dict[str, Any]:
    """Inspect installed leaf.models classes without downloading weights."""
    try:
        leaf_models = importlib.import_module("leaf.models")
    except Exception as exc:
        return {"installed": False, "note": f"{type(exc).__name__}: {exc}"}

    return {
        "installed": True,
        "module_file": getattr(leaf_models, "__file__", None),
        "has_SymptomsDetection": hasattr(leaf_models, "SymptomsDetection"),
        "has_SymptomsSegmentation": hasattr(leaf_models, "SymptomsSegmentation"),
    }


def collect_probe(target_dir: str | Path = ".") -> dict[str, Any]:
    target = Path(target_dir).resolve()
    usage = shutil.disk_usage(target)
    ram_info: dict[str, int | None] = {"ram_total_bytes": None, "ram_available_bytes": None}
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        kv: dict[str, int] = {}
        for line in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if ":" in line:
                k, rest = line.split(":", 1)
                toks = rest.strip().split()
                if toks and toks[0].isdigit():
                    kv[k.strip()] = int(toks[0]) * 1024
        ram_info["ram_total_bytes"] = kv.get("MemTotal")
        ram_info["ram_available_bytes"] = kv.get("MemAvailable", kv.get("MemFree"))

    return {
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
        },
        "disk": {
            "path": str(target),
            "total_bytes": int(usage.total),
            "used_bytes": int(usage.used),
            "free_bytes": int(usage.free),
        },
        "ram": ram_info,
        "gpu": probe_gpu(),
        "package_versions": probe_packages(),
        "import_probe": probe_imports(),
        "leaf_models": probe_leaf_models(),
    }


def main() -> int:
    target = sys.argv[1] if len(sys.argv) > 1 else "."
    print(json.dumps(collect_probe(target), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
