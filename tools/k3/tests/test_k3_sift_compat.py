"""SIFT factory compatibility and restoration tests using a fake OpenCV API."""
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from _k3_test_env import ensure_k3_syspath, resolve_pinned_toolkit_dir

ensure_k3_syspath()
import k3_one_sequence as k3


def fake_api(monkeypatch, toolkit_dir):
    calls = []
    def create(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(detectAndCompute=lambda image, mask: ([SimpleNamespace(pt=(1, 2))], np.ones((1, 128))))
    cv2 = SimpleNamespace(__version__="5.test", xfeatures2d=SimpleNamespace(), SIFT_create=create,
                          COLOR_BGR2GRAY=1, cvtColor=lambda image, flag: image,
                          drawKeypoints=lambda gray, points, image: image)
    module = ModuleType("utils.Stitcher")
    module.__file__ = str(toolkit_dir / "utils/Stitcher.py")
    module.np, module.cv2 = np, cv2
    class Stitcher:
        isv3 = True
        def detectAndDescribe(self, image, mask=None):
            raise AssertionError("Old method must not execute in modern compatibility test")
    module.Stitcher = Stitcher
    monkeypatch.setitem(sys.modules, "cv2", cv2)
    monkeypatch.setitem(sys.modules, "utils.Stitcher", module)
    return cv2, module, calls


@pytest.mark.parametrize("raise_inside", [False, True])
def test_modern_factory_preserves_arguments_and_restores_method(monkeypatch, raise_inside):
    pinned = resolve_pinned_toolkit_dir("utils/Stitcher.py")
    cv2, module, calls = fake_api(monkeypatch, pinned)
    original = module.Stitcher.detectAndDescribe
    try:
        with k3._sift_api_compat(pinned) as metadata:
            assert metadata["sift_api_compat_applied"]
            points, features = module.Stitcher().detectAndDescribe("image", mask="mask")
            np.testing.assert_array_equal(points, [[1, 2]])
            assert features.shape == (1, 128)
            assert calls == [{"contrastThreshold": 0.04}, {"contrastThreshold": 0.04}]
            assert not hasattr(cv2.xfeatures2d, "SIFT_create")
            if raise_inside:
                raise RuntimeError("test alignment error")
    except RuntimeError as exc:
        assert raise_inside and str(exc) == "test alignment error"
    assert module.Stitcher.detectAndDescribe is original


def test_existing_legacy_factory_is_left_unchanged(tmp_path, monkeypatch):
    cv2, module, calls = fake_api(monkeypatch, tmp_path)
    native = lambda **kwargs: None
    cv2.xfeatures2d.SIFT_create = native
    original = module.Stitcher.detectAndDescribe
    with k3._sift_api_compat(tmp_path) as metadata:
        assert not metadata["sift_api_compat_applied"]
        assert module.Stitcher.detectAndDescribe is original
    assert cv2.xfeatures2d.SIFT_create is native
    assert calls == []


def test_no_factory_fails_before_alignment(tmp_path, monkeypatch):
    cv2, module, calls = fake_api(monkeypatch, tmp_path)
    del cv2.SIFT_create
    with pytest.raises(RuntimeError, match="neither"):
        with k3._sift_api_compat(tmp_path):
            pytest.fail("Should not enter alignment")


def test_changed_author_source_is_rejected(tmp_path, monkeypatch):
    cv2, module, calls = fake_api(monkeypatch, tmp_path)
    path = tmp_path / "utils/Stitcher.py"
    path.parent.mkdir()
    path.write_text("# different source")
    module.__file__ = str(path)
    original = module.Stitcher.detectAndDescribe
    with pytest.raises(RuntimeError, match="verified pinned"):
        with k3._sift_api_compat(tmp_path):
            pytest.fail("Should not accept changed author code")
    assert module.Stitcher.detectAndDescribe is original
