"""Distance samples above255 must not wrap; RGB and mask paths stay uint8."""
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from _k3_test_env import ensure_k3_syspath, resolve_pinned_toolkit_dir

ensure_k3_syspath()
import k3_one_sequence as k3


def module(pinned_dir):
    m = ModuleType("utils.lesion")
    m.__file__ = str(pinned_dir / "utils/lesion.py")
    m.np = np
    m.base_utils = SimpleNamespace(is_multi_channel_img=lambda img: img.ndim == 3,
                                  flatten_contour_data=lambda normal, asarray: [[0, 0], [1, 0]])
    m.extract_normals_pixel_values = lambda *args, **kwargs: None
    return m


@pytest.mark.parametrize("value", [255.5, 451.75, 1024.25])
def test_float_profiles_retain_range_and_fraction(value):
    pinned = resolve_pinned_toolkit_dir("utils/lesion.py")
    m = module(pinned)
    original = m.extract_normals_pixel_values
    with k3._distance_profile_precision(pinned, m, enabled=True) as metadata:
        values = m.extract_normals_pixel_values(np.full((2, 2), value), [None], length_out=1)
        assert metadata["applied"]
        assert values.dtype == np.float64
        np.testing.assert_allclose(values, value)
    assert m.extract_normals_pixel_values is original


@pytest.mark.parametrize("shape,value", [((2, 2), 255), ((2, 2, 3), 213)])
def test_mask_and_rgb_keep_legacy_uint8(shape, value):
    pinned = resolve_pinned_toolkit_dir("utils/lesion.py")
    m = module(pinned)
    with k3._distance_profile_precision(pinned, m, enabled=True):
        values = m.extract_normals_pixel_values(np.full(shape, value, dtype=np.uint8), [None], length_out=1)
        assert values.dtype == np.uint8
        np.testing.assert_array_equal(values, value)


def test_exception_restores_method_and_disabled_mode_is_noop(tmp_path):
    pinned = resolve_pinned_toolkit_dir("utils/lesion.py")
    m = module(pinned)
    original = m.extract_normals_pixel_values
    with pytest.raises(RuntimeError):
        with k3._distance_profile_precision(pinned, m, enabled=True):
            raise RuntimeError("synthetic tracking failure")
    assert m.extract_normals_pixel_values is original
    with k3._distance_profile_precision(tmp_path, m, enabled=False) as metadata:
        assert not metadata["applied"]
        assert m.extract_normals_pixel_values is original
