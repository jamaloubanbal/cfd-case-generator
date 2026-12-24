"""The mesh shown in the app is the one the case will have, not the model's guess."""

import copy
import json
import shutil
from pathlib import Path

import pytest

from app import shapes
from app.mesh_info import block_mesh_cells, real_mesh
from app.validation import run_checks
from tests.fixtures import CYLINDER_ANALYSIS, SIMPLE_FOAM_ANALYSIS

DIAMOND = json.loads((Path(__file__).parent.parent / "examples" / "obstacles_diamond_cylinder.json").read_text())["analysis"]


def test_blocks_are_added_up_and_comments_ignored():
    text = """blocks (
        // hex (0 1 2 3 4 5 6 7) (9 9 9) simpleGrading (1 1 1)
        hex (0 1 2 3 4 5 6 7) (10 20 1) simpleGrading (1 1 1)
        hex ( 8 9 10 11 12 13 14 15) ( 5  4  1) simpleGrading (1 ((0.5 0.5 3) (0.5 0.5 0.3)) 1)
    );"""
    assert block_mesh_cells(text) == 220


def test_the_models_guess_is_not_used():
    a = copy.deepcopy(CYLINDER_ANALYSIS)
    a["suggested_mesh"] = {"type": "snappyHexMesh", "approximate_cell_count": 250_000}
    m = real_mesh(a)
    assert m["tool"] == "blockMesh" and m["cells"] != 250_000
    assert any(c["title"] == f"{m['cells']:,} cells (2-D)" for c in run_checks(a))


@pytest.mark.skipif(not shutil.which("gmsh"), reason="gmsh is not installed")
def test_obstacle_mesh_is_counted_with_gmsh():
    m = real_mesh(DIAMOND)
    assert m["tool"] == "gmsh" and 15_000 < m["cells"] < 60_000 and m["domain"] == "50 cm × 16 cm"


def test_without_gmsh_the_count_is_unknown_not_invented(monkeypatch):
    def missing(*a, **k):
        raise FileNotFoundError("gmsh")
    shapes._count_plane.cache_clear()
    monkeypatch.setattr(shapes.subprocess, "run", missing)
    assert real_mesh(DIAMOND)["cells"] is None
    assert any(c["title"] == "Mesh made by gmsh" for c in run_checks(DIAMOND))


def test_stl_mesh_says_what_is_known():
    a = copy.deepcopy(SIMPLE_FOAM_ANALYSIS)
    a.update(geometry_type="stl_import", _stl_name="body", _stl_bbox=(0, 1, 0, 1, 0, 1))
    m = real_mesh(a)
    assert m["cells"] is None and "background cells" in m["note"] and m["domain"].count("×") == 2
