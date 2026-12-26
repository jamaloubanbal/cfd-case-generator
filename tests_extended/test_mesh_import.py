"""SALOME mesh import: role mapping from group names (no OpenFOAM needed)."""

import copy
import re
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from app.agent import clean
from app.mesh_import import (
    ImportedMesh, Patch, apply_roles, attach, check_roles, heuristic_roles, import_unv, max_non_orthogonality,
)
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


@pytest.mark.parametrize("solver, skewed", [("simpleFoam", 2), ("pimpleFoam", 1)])
@pytest.mark.parametrize("angle, corrected", [(0.0, False), (0.9, False), (1.1, True), (40.0, True), (None, True)])
def test_extra_pressure_solves_only_on_a_skewed_mesh(tmp_path, solver, skewed, angle, corrected):
    from app.generators import GENERATORS
    from tests.fixtures import PIMPLE_FOAM_ANALYSIS, SIMPLE_FOAM_ANALYSIS
    (tmp_path / "mesh").mkdir()
    mesh = _mesh(tmp_path / "mesh", _p("inlet"), _p("outlet"), _p("walls"))
    mesh.non_ortho = angle
    a = copy.deepcopy(SIMPLE_FOAM_ANALYSIS if solver == "simpleFoam" else PIMPLE_FOAM_ANALYSIS)
    GENERATORS[solver]().generate(attach(a, mesh, apply_roles(mesh, heuristic_roles(mesh.patches))), tmp_path / "case")
    text = (tmp_path / "case/system/fvSolution").read_text()
    assert int(re.search(r"nNonOrthogonalCorrectors (\d+);", text)[1]) == (skewed if corrected else 0)
    assert re.search(r"smoother\s+DICGaussSeidel;", text)


def test_the_built_in_geometries_keep_their_pressure_solver(tmp_path):
    from app.generators import GENERATORS
    from tests.fixtures import SIMPLE_FOAM_ANALYSIS
    GENERATORS["simpleFoam"]().generate(copy.deepcopy(SIMPLE_FOAM_ANALYSIS), tmp_path)
    text = (tmp_path / "system/fvSolution").read_text()
    assert "nNonOrthogonalCorrectors 2;" in text and "DICGaussSeidel" not in text


def test_only_imported_meshes_limit_the_velocity_scheme(tmp_path):
    from app.generators import GENERATORS
    from tests.fixtures import SIMPLE_FOAM_ANALYSIS
    GENERATORS["simpleFoam"]().generate(copy.deepcopy(SIMPLE_FOAM_ANALYSIS), tmp_path)
    assert "div(phi,U)      Gauss linearUpwind grad(U);" in (tmp_path / "system/fvSchemes").read_text()


@pytest.mark.openfoam
@pytest.mark.skipif(not shutil.which("ideasUnvToFoam"), reason="OpenFOAM not found")
def test_no_false_velocity_peak_on_tetrahedra(tmp_path):
    """A straight box duct, 5 m/s at the inlet: plain linearUpwind gave 6.5 m/s and seven times the pressure drop."""
    from app.generators import GENERATORS
    from app.postprocess import FoamCase
    from tests.fixtures import SIMPLE_FOAM_ANALYSIS
    mesh = import_unv(Path(__file__).resolve().parent.parent / "examples/meshes/box_duct_salome.unv")
    a = copy.deepcopy(SIMPLE_FOAM_ANALYSIS)
    a.update(turb_model="kOmegaSST", characteristic_length=0.2,
             boundary_conditions=[{"patch_name": "inlet", "type": "fixedValue", "values": {"U": [5.0, 0, 0]}}])
    GENERATORS["simpleFoam"]().generate(attach(a, mesh, apply_roles(mesh, heuristic_roles(mesh.patches))), tmp_path / "case")
    run = subprocess.run(["simpleFoam", "-case", str(tmp_path / "case")], capture_output=True, text=True, timeout=120)
    assert "solution converged" in run.stdout
    case = FoamCase(tmp_path / "case")
    U, p = (case.field(f, case.latest_time()) for f in ("U", "p"))
    assert np.linalg.norm(U, axis=1).max() < 5.5 and np.ptp(p) < 2.0


@pytest.mark.parametrize("shift, angle", [(0.0, 0.0), (0.5, 26.565)])
def test_non_orthogonality_of_two_cells(shift, angle):
    case = SimpleNamespace(neighbour=np.array([1]), owner=np.array([0, 0, 1]), face_areas=np.array([[2.0, 0, 0]] * 3),
                           cell_centres=np.array([[0.0, 0, 0], [1.0, shift, 0]]))
    assert max_non_orthogonality(case) == pytest.approx(angle, abs=1e-3)


@pytest.mark.openfoam
@pytest.mark.skipif(not shutil.which("ideasUnvToFoam"), reason="OpenFOAM not found")
@pytest.mark.parametrize("name", ["l_duct", "box_duct_salome"])
def test_non_orthogonality_agrees_with_checkmesh(tmp_path, name):
    from app.generators import GENERATORS
    from tests.fixtures import SIMPLE_FOAM_ANALYSIS
    mesh = import_unv(Path(__file__).parent.parent / f"examples/meshes/{name}.unv")
    a = attach(copy.deepcopy(SIMPLE_FOAM_ANALYSIS), mesh, apply_roles(mesh, heuristic_roles(mesh.patches)))
    GENERATORS["simpleFoam"]().generate(a, tmp_path / "case")
    out = subprocess.run(["checkMesh", "-case", str(tmp_path / "case")], capture_output=True, text=True).stdout
    assert mesh.non_ortho == pytest.approx(float(re.search(r"non-orthogonality Max: (\S+)", out)[1]), abs=0.5)


def test_agent_clean_keeps_an_imported_mesh(tmp_path: Path):
    """The agent's clean() used to delete constant/polyMesh even when nothing rebuilds it."""
    (tmp_path / "constant" / "polyMesh").mkdir(parents=True)
    (tmp_path / "system").mkdir()
    clean(tmp_path)
    assert (tmp_path / "constant" / "polyMesh").exists()
    (tmp_path / "system" / "blockMeshDict").write_text("")
    clean(tmp_path)
    assert not (tmp_path / "constant" / "polyMesh").exists()


@pytest.mark.parametrize("name", ["sides_1", "flanks", "walls_of_the_slice", "Symmetry_1"])
def test_the_flat_sides_of_a_slice_are_not_walls(monkeypatch, name):
    """A group called 'sides' gave two walls 5 degrees apart: neither code converged, and nothing said why."""
    from app import mesh_import
    patches = [_p("inlet"), _p("outlet"), _p("walls"), Patch(name, 10, 1.0, (0.0, 0.0, 1.0), slice_side=True)]
    assert heuristic_roles(patches)[name] == "symmetry" and heuristic_roles(patches)["walls"] == "wall"
    monkeypatch.setattr(mesh_import, "llm_roles", lambda patches, *a, **k: {p.name: "wall" for p in patches if p.slice_side})
    roles, notes = mesh_import.map_roles(patches, "Water in a pipe", backend="ollama")
    assert roles[name] == "symmetry" and any("instead of 'wall'" in n for n in notes)
    assert mesh_import.map_roles(patches, f"The group {name} is a wall")[0][name] == "wall"        # the user decides


@pytest.mark.openfoam
@pytest.mark.skipif(shutil.which("ideasUnvToFoam") is None, reason="needs OpenFOAM")
def test_the_groups_of_a_gmsh_file_are_read(tmp_path):
    """Gmsh numbers the block of the groups 2477, not 2467: every face ended up in 'defaultFaces'."""
    salome = (Path(__file__).parent.parent / "examples/meshes/l_duct.unv").read_text()
    gmsh = salome.replace("\n  2467\n", "\n  2477\n")
    assert gmsh != salome
    (tmp_path / "gmsh.unv").write_text(gmsh)
    want, got = import_unv(Path(__file__).parent.parent / "examples/meshes/l_duct.unv"), import_unv(tmp_path / "gmsh.unv")
    assert [(p.name, p.n_faces) for p in got.patches] == [(p.name, p.n_faces) for p in want.patches]
    assert len(got.patches) > 1 and (tmp_path / "gmsh.unv").read_text() == gmsh      # the user's file stays as it is
