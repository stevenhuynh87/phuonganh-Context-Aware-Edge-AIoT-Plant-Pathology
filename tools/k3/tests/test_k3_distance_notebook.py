import ast
import hashlib
import json
from pathlib import Path


def test_retry_distance_notebook_is_bound_to_corrected_source_and_current_scripts():
    root = Path(__file__).resolve().parents[1]
    n = json.loads((root / "S01_K3_RetryDistance_20261209.ipynb").read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) for c in n["cells"]]
    assert "20261209T153150502617Z_cropfix" in cells[1]
    assert "sys.dont_write_bytecode = True" in cells[1]
    checks = next(ast.literal_eval(node.value) for node in ast.parse(cells[2]).body
                  if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "APPROVED_SCRIPT_HASHES" for t in node.targets))
    assert len(checks) == 5 and "k3_crop_coordinates.py" in checks
    for name, digest in checks.items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest
    assert "'crop_coordinate_mode': 'original_roi_v1'" in cells[5]
    assert "'distance_profile_mode': 'float64_v1'" in cells[5]
    assert "'min_aligned_frames': 14" in cells[5]
    assert "--retry-stage06-from-run" in cells[6]
    assert "NOT a fresh" in cells[0] or "NOT a fresh" in "".join(cells)
    for c in n["cells"]:
        if c["cell_type"] == "code":
            compile("".join(c["source"]), "cell", "exec")
            assert c["execution_count"] is None and c["outputs"] == []
