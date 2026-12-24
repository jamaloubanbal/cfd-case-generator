"""SALOME mesh import: role mapping from group names (no OpenFOAM needed)."""

import copy
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from app.agent import clean
from app.mesh_import import ImportedMesh, Patch, apply_roles, attach, check_roles, heuristic_roles, import_unv
from scripts.make_sample_unv import write


def _p(name):
    return Patch(name, 10, 1.0, (1.0, 0.0, 0.0))


@pytest.mark.parametrize("name, role", [
    ("Entree", "inlet"), ("entrée", "inlet"), ("Inflow", "inlet"), ("Sortie", "outlet"),
    ("outlet_1", "outlet"), ("Parois", "wall"), ("hull", "wall"), ("frontAndBack", "empty"),
    ("farfield", "symmetry"), ("hot", "hot_wall"), ("Froid", "cold_wall"), ("xyz", "wall"),
])
def test_group_names_map_to_roles(name, role):
    assert heuristic_roles([_p(name)])[name] == role


def test_role_checks():
    assert check_roles({"a": "inlet", "b": "outlet", "c": "wall"}, "simpleFoam") == []
    assert "no outlet patch" in check_roles({"a": "inlet", "c": "wall"}, "simpleFoam")
    assert check_roles({"h": "hot_wall", "c": "cold_wall"}, "buoyantSimpleFoam") == []


def _mesh(tmp_path, *patches, n_cells=100):
    (tmp_path / "boundary").write_text("".join(f"\n    {p.name}\n    {{\n        type patch;\n    }}\n" for p in patches))
    return ImportedMesh(tmp_path, list(patches), n_cells, (0, 1, 0, 1, 0, 1))


@pytest.mark.parametrize("faces, ok", [([200], True), ([100, 100], True), ([100], False), ([200, 200], True),
                                       ([150], False), ([600], False)])
def test_empty_needs_both_flat_sides_in_one_group_or_in_two(tmp_path, faces, ok):
    sides = [Patch(f"side{i}", n, 1.0, (0.0, 0.0, 0.0)) for i, n in enumerate(faces)]
    mesh = _mesh(tmp_path, _p("inlet"), _p("outlet"), *sides)
    roles = {"inlet": "inlet", "outlet": "outlet", **{p.name: "empty" for p in sides}}
    assert (check_roles(roles, "simpleFoam", mesh) == []) is ok


def test_a_symmetry_group_that_is_not_flat_does_not_become_a_symmetry_plane(tmp_path):
    mesh = _mesh(tmp_path, _p("top"), Patch("sides", 20, 1.0, (0.0, 0.0, 0.0), planar=False))
    patches = apply_roles(mesh, {"top": "symmetry", "sides": "symmetry"})
    assert [p["of_type"] for p in patches] == ["symmetryPlane", "symmetry"]
    text = (tmp_path / "boundary").read_text()
    assert "type symmetryPlane;" in text and "type symmetry;" in text


@pytest.mark.openfoam
@pytest.mark.skipif(not shutil.which("ideasUnvToFoam"), reason="OpenFOAM not found")
@pytest.mark.parametrize("group, role", [("frontAndBack", "empty"), ("Symmetry", "symmetry")])
def test_a_2d_mesh_with_both_sides_in_one_group_runs(tmp_path, group, role):
    from app.generators import GENERATORS
    from tests.fixtures import SIMPLE_FOAM_ANALYSIS
    write(tmp_path / "slab.unv", boxes=[((0.0, 0.2, 0.0, 1.0, 0.0, 0.01), (10, 20, 1))], sides=group)
    mesh = import_unv(tmp_path / "slab.unv")
    roles = heuristic_roles(mesh.patches)
    assert roles[group] == role and check_roles(roles, "simpleFoam", mesh) == []
    case = tmp_path / "case"
    a = attach(copy.deepcopy(SIMPLE_FOAM_ANALYSIS), mesh, apply_roles(mesh, roles))
    GENERATORS["simpleFoam"]().generate(a, case)
    control = case / "system/controlDict"
    control.write_text(re.sub(r"endTime\s+[\d.]+;", "endTime 3;", control.read_text()))
    run = subprocess.run(["simpleFoam", "-case", str(case)], capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stdout[-1500:] + run.stderr[-1500:]


def test_agent_clean_keeps_an_imported_mesh(tmp_path: Path):
    """The agent's clean() used to delete constant/polyMesh even when nothing rebuilds it."""
    (tmp_path / "constant" / "polyMesh").mkdir(parents=True)
    (tmp_path / "system").mkdir()
    clean(tmp_path)
    assert (tmp_path / "constant" / "polyMesh").exists()
    (tmp_path / "system" / "blockMeshDict").write_text("")
    clean(tmp_path)
    assert not (tmp_path / "constant" / "polyMesh").exists()
