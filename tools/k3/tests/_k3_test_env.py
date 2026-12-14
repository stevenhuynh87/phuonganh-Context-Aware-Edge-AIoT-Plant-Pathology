"""Portable path and optional-dependency helpers for offline K3 tests."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import pytest

K3_ROOT = Path(__file__).resolve().parents[1]
TESTS_DIR = Path(__file__).resolve().parent


def ensure_k3_syspath() -> None:
    """Ensure tools/k3 and tools/k3/tests are importable from any working directory."""
    for entry in (str(K3_ROOT), str(TESTS_DIR)):
        if entry not in sys.path:
            sys.path.insert(0, entry)


def import_pil_image(reason: str = "Pillow required for PNG/JPEG pixel tests") -> Any:
    """Import PIL.Image or skip cleanly when Pillow is not installed."""
    return pytest.importorskip("PIL.Image", reason=reason)


def resolve_pinned_toolkit_dir(required_relpath: str) -> Path:
    """Locate the sibling pinned sympathique-wheat checkout or skip cleanly if absent."""
    env_dir = os.environ.get("SYMPATHIQUE_WHEAT_DIR")
    if env_dir is not None and env_dir.strip() != "":
        cand = Path(env_dir)
        if (cand / required_relpath).is_file():
            return cand
        pytest.skip(f"Pinned sympathique-wheat source not found under SYMPATHIQUE_WHEAT_DIR={env_dir} ({required_relpath})")

    sibling = Path(__file__).resolve().parents[3].parent / "sympathique-wheat"
    if (sibling / required_relpath).is_file():
        return sibling
    pytest.skip(f"Pinned sympathique-wheat checkout not present locally ({required_relpath}); set SYMPATHIQUE_WHEAT_DIR to run pinned-source adapter tests")
