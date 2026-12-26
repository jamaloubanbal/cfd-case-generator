"""An imported mesh that is a thin slice around an axis gets OpenFOAM's wedge patches."""

import copy
import re
import shutil
import subprocess

import numpy as np
import pytest

from app import saturne
from app.foam_to_unv import polymesh_to_unv
from app.generators import GENERATORS
from app.mesh_import import apply_roles, attach, check_roles, heuristic_roles, import_unv, mesh_hint
from app.postprocess import FoamCase
from app.postprocess.render import front_polygons
from tests.fixtures import SIMPLE_FOAM_ANALYSIS

pytestmark = [pytest.mark.openfoam,
              pytest.mark.skipif(not shutil.which("ideasUnvToFoam"), reason="OpenFOAM not found")]
ONE = {"front": "Symmetry", "back": "Symmetry"}
HALF = np.radians(2.5)


def _turn(p):                                     # one side on the x-y plane, as a sweep from it gives
    return np.c_[p[:, 0], p[:, 1] * np.cos(HALF) - p[:, 2] * np.sin(HALF), p[:, 1] * np.sin(HALF) + p[:, 2] * np.cos(HALF)]


def _along_z(p):
    return np.c_[p[:, 1], p[:, 2], p[:, 0]]


def _oblique(p):
    return np.c_[.8 * p[:, 0] - .6 * p[:, 1], .6 * p[:, 0] + .8 * p[:, 1], p[:, 2]]


@pytest.fixture(scope="module")
def pipe(tmp_path_factory):
    """The built-in pipe (a slice of 5 degrees) on a coarse mesh."""
    case = tmp_path_factory.mktemp("pipe") / "pipe"
    GENERATORS["simpleFoam"]().generate({**copy.deepcopy(SIMPLE_FOAM_ANALYSIS), "geometry_type": "pipe",
                                         "suggested_mesh": {"refinement": 0.4}}, case)
    subprocess.run(["blockMesh"], cwd=case, check=True, capture_output=True)
    return case


def _imported(pipe, tmp_path, rename, move=None):
    src = tmp_path / "src"
    shutil.copytree(pipe / "constant", src / "constant")
    if move:
        points, q = src / "constant/polyMesh/points", move(FoamCase(pipe).points)
        head = points.read_text().split("}")[0] + "}"
        points.write_text(head + f"\n{len(q)}\n(\n" + "\n".join("(%.14g %.14g %.14g)" % tuple(x) for x in q) + "\n)\n")
    polymesh_to_unv(src, tmp_path / "slice.unv", rename=rename)
    mesh = import_unv(tmp_path / "slice.unv")
    roles = heuristic_roles(mesh.patches)
    assert check_roles(roles, "simpleFoam", mesh) == []
    a = attach(copy.deepcopy(SIMPLE_FOAM_ANALYSIS), mesh, apply_roles(mesh, roles))
    case = tmp_path / "case"
    GENERATORS["simpleFoam"]().generate(a, case)
    return mesh, a["_mesh_patches"], case


@pytest.mark.parametrize("rename, move, shown", [(ONE, None, True), ({}, None, True), (ONE, _turn, True), (ONE, _along_z, False)])
def test_both_sides_become_wedges_that_openfoam_accepts(pipe, tmp_path, rename, move, shown):
    mesh, patches, case = _imported(pipe, tmp_path, rename, move)
    assert sum(p["of_type"] == "wedge" for p in patches) == 2
    assert "axisymmetric" in mesh.notes[0] and "axisymmetric" in mesh_hint(mesh)
    out = subprocess.run(["checkMesh", "-constant"], cwd=case, capture_output=True, text=True).stdout
    assert "Mesh OK" in out and len(re.findall(r"Wedge \S+ with angle 2\.5", out)) == 2
    foam = FoamCase(case)
    assert foam.n_cells == FoamCase(pipe).n_cells
    if shown:
        assert len(front_polygons(foam)[0]) == foam.n_cells
    else:                                         # around z: the picture is a cut
        with pytest.raises(ValueError):
            front_polygons(foam)


def test_an_oblique_axis_is_said(pipe, tmp_path):
    mesh, patches, _ = _imported(pipe, tmp_path, ONE, _oblique)
    assert "not along x, y or z" in mesh.notes[0]
    assert "wedge" not in [p["of_type"] for p in patches]


def test_a_wall_on_one_side_is_not_a_slice(pipe, tmp_path):
    mesh, _, _ = _imported(pipe, tmp_path, {})
    kinds = {p["name"]: p["of_type"] for p in apply_roles(mesh, {**heuristic_roles(mesh.patches), "front": "wall", "back": "symmetry"})}
    assert kinds["front"] == "wall" and kinds["back"] == "symmetryPlane"


def test_code_saturne_gets_the_group_of_the_file(pipe, tmp_path):
    _, patches, _ = _imported(pipe, tmp_path, ONE)
    assert [p.get("group") for p in patches if p["of_type"] == "wedge"] == ["Symmetry", "Symmetry"]


def test_the_imported_slice_gives_the_flow_of_the_built_in_pipe(pipe, tmp_path):
    """With symmetry sides the speed on the axis stayed at its starting value (1.006 instead of 1.17 on the full mesh)."""
    _, _, case = _imported(pipe, tmp_path, ONE)
    axis = []
    for d in (pipe, case):
        subprocess.run(["simpleFoam"], cwd=d, check=True, capture_output=True, timeout=200)
        c = FoamCase(d)
        U, X = c.field("U", c.latest_time())[:, 0], c.centroids
        r = np.hypot(X[:, 1], X[:, 2])
        axis.append(U[(r < 1.5 * r.min()) & (X[:, 0] > .8 * X[:, 0].max())].mean())
    assert axis[0] > 1.05
    assert axis[1] == pytest.approx(axis[0], rel=0.02)


@pytest.mark.skipif(saturne.find_executable() is None, reason="code_saturne not found")
def test_code_saturne_solves_a_slice(pipe, tmp_path):
    """Steady SIMPLE, used for other imported meshes, blew up on slices: 40 m/s in a pipe fed at 0.01 m/s."""
    polymesh_to_unv(pipe, tmp_path / "slice.unv", rename=ONE)
    mesh = import_unv(tmp_path / "slice.unv")
    d = 2 * np.hypot(*FoamCase(pipe).points[:, 1:].T).max()
    raw = {**copy.deepcopy(SIMPLE_FOAM_ANALYSIS), "turb_model": "laminar", "characteristic_length": d, "Re": 100,
           "fluid": {"name": "oil", "nu": d / 100, "rho": 900.0},
           "boundary_conditions": [{"patch_name": "inlet", "type": "fixedValue", "values": {"U": [1.0, 0, 0]}}]}
    a = attach(raw, mesh, apply_roles(mesh, heuristic_roles(mesh.patches)))
    case = saturne.generate(a, tmp_path / "slice.unv", tmp_path / "study", iterations=400)
    saturne.run(case, timeout=300)
    result = saturne.review(case)
    assert {c.name: c.status for c in result.checks}["Convergence"] == "pass", result.checks
    assert result.facts["max_U"] == pytest.approx(2.0, rel=0.02)              # laminar pipe: twice the mean on the axis


@pytest.mark.skipif(saturne.find_executable() is None, reason="code_saturne not found")
def test_a_slice_may_use_small_local_time_steps(pipe, tmp_path):
    """The step could not fall below a tenth of the reference: Courant 180 in thin cells, and no convergence."""
    polymesh_to_unv(pipe, tmp_path / "slice.unv", rename={"front": "sides", "back": "sides"})
    mesh = import_unv(tmp_path / "slice.unv")
    a = attach(copy.deepcopy(SIMPLE_FOAM_ANALYSIS), mesh, apply_roles(mesh, heuristic_roles(mesh.patches)))
    xml = (saturne.generate(a, tmp_path / "slice.unv", tmp_path / "study") / "DATA/setup.xml").read_text()
    assert float(re.search(r"<time_step_min_factor>([^<]+)<", xml)[1]) == 0.001
    assert re.search(r"<iterations>\s*4000\s*<", xml)
