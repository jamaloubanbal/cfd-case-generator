"""Heated cavities: thin cells at the walls where the heat layer is thin, and the heat balance in the review."""

import copy
import math
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from app.generators import GENERATORS
from app.heated_cavity import heat_layer
from app.postprocess.wall_heat import wall_heat
from app.review import Review, _check_wall_heat, _is_closed
from tests.fixtures import BSF_ANALYSIS

_THERMO = "mixture\n{\n    transport\n    {\n        mu   1.8e-05;   // Pr 9;\n        Pr   0.72;\n    }\n    thermodynamics\n    {\n        Cp   1000;\n    }\n}\n"
_K = 1000 * 1.8e-5 / 0.72                          # 0.025 W/(m K)


def _cavity(size, hot=320.0, cold=300.0, model="kOmegaSST", **mesh):
    a = copy.deepcopy(BSF_ANALYSIS)
    a.update(characteristic_length=size, turb_model=model, suggested_mesh=mesh)
    a["boundary_conditions"] = [{"patch_name": "hotWall", "type": "wall", "values": {"T": hot}},
                                {"patch_name": "coldWall", "type": "wall", "values": {"T": cold}}]
    return a


def _context(*args, **kw):
    return GENERATORS["buoyantSimpleFoam"]()._build_context(_cavity(*args, **kw))


def test_heat_layer():
    assert heat_layer(320, 300, 0.05, 1.5e-5) == pytest.approx(0.05 / 5.9, rel=0.05)      # Ra 2.6e5
    assert heat_layer(300, 300, 1, 1.5e-5) == math.inf


def test_a_small_cavity_keeps_its_equal_cells():
    ctx = _context(0.04)
    assert (ctx["nx"], ctx["ny"], ctx["grading_x_both"]) == (50, 50, "1") and "_wall_cell" not in ctx


@pytest.mark.parametrize("size", [0.2, 0.6, 2.5])
def test_a_large_cavity_gets_thin_cells_at_the_walls(size):
    ctx = _context(size)
    assert ctx["nx"] == ctx["ny"] == 80
    assert ctx["_y1_actual"] < heat_layer(320, 300, size, float(ctx["nu"])) / 5
    assert ctx["_y1_actual"] == pytest.approx(ctx["_wall_cell"], rel=0.05)


def test_a_laminar_run_on_thin_cells_gets_time_to_settle():
    assert _context(0.2, model="laminar")["n_iterations"] == 10000 and "n_iterations" not in _context(0.03, model="laminar")


def test_refinement_scales_the_wall_cells_too():
    one, two = _context(0.6), _context(0.6, refinement=2)
    assert two["nx"] == 2 * one["nx"] and two["_y1_actual"] == pytest.approx(one["_y1_actual"] / 2, rel=0.03)


def test_stated_cell_counts_are_kept():
    ctx = _context(0.6, nx=60, ny=70)
    assert (ctx["nx"], ctx["ny"]) == (60, 70) and ctx["_y1_actual"] < 0.003
    assert _context(0.6, nx=600, ny=100)["grading_x_both"] == "1"        # equal cells are thin enough already


@pytest.mark.openfoam
def test_the_thin_cells_are_in_the_mesh(tmp_path):
    if not shutil.which("blockMesh"):
        pytest.skip("OpenFOAM is not available")
    analysis = _cavity(0.6)
    GENERATORS["buoyantSimpleFoam"]().generate(analysis, tmp_path)
    subprocess.run(["blockMesh"], cwd=tmp_path, check=True, capture_output=True)
    assert "Mesh OK" in subprocess.run(["checkMesh"], cwd=tmp_path, capture_output=True, text=True).stdout
    from app.postprocess import FoamCase
    points = FoamCase(tmp_path).points
    target = GENERATORS["buoyantSimpleFoam"]()._build_context(analysis)["_y1_actual"]
    for axis in (0, 1):
        steps = np.diff(np.unique(np.round(points[:, axis], 7)))
        assert steps[0] == pytest.approx(target, rel=0.02) and steps[-1] == pytest.approx(steps[0], rel=0.01)


def _case(tmp_path, near_hot, near_cold, cell=0.002, alphat=0.0, kinds=("fixedValue", "fixedValue"), opening=False,
          every=100):
    """A 1 m wide, 1 m high and 0.1 m deep case with one cell at each wall, *cell* thick, and the temperatures of
    those cells at each saved result."""
    times = [str(every * (i + 1)) for i in range(len(near_hot))]
    (tmp_path / "constant").mkdir()
    (tmp_path / "constant/thermophysicalProperties").write_text(_THERMO)
    for t in times:
        (tmp_path / t).mkdir()
        (tmp_path / t / "alphat").write_text("")
        (tmp_path / t / "T").write_text("".join(f"{p}\n{{\n    type {k};\n}}\n" for p, k in zip(("hotWall", "coldWall"), kinds)))
    boundary = {"hotWall": {"type": "wall", "nFaces": 1}, "coldWall": {"type": "wall", "nFaces": 1},
                "sides": {"type": "empty", "nFaces": 2}}
    if opening:
        boundary["outlet"] = {"type": "patch", "nFaces": 1}
    inside = dict(zip(times, zip(near_hot, near_cold)))
    return SimpleNamespace(
        path=tmp_path, boundary=boundary, times=lambda: ["0", *times], owner=np.array([0, 1]),
        points=np.array([[0, 0, 0], [1, 1, 0.1]]), patch_faces=lambda p: np.array([0 if p == "hotWall" else 1]),
        face_areas=np.array([[-0.1, 0, 0], [0.1, 0, 0]]), face_centres=np.array([[0, 0.5, 0.05], [1, 0.5, 0.05]]),
        cell_centres=np.array([[cell / 2, 0.5, 0.05], [1 - cell / 2, 0.5, 0.05]]),
        field=lambda name, t: np.array(inside[t]),
        patch_field=lambda name, t, p: np.array([alphat if name == "alphat" else 320.0 if p == "hotWall" else 300.0]))


def _review(case, geometry="cavity"):
    r = Review(case.path)
    _check_wall_heat(r, case, case.times()[-1], {"geometry_type": geometry})
    return r


def test_the_heat_of_a_wall(tmp_path):
    hot = wall_heat(_case(tmp_path, [319], [301], alphat=1.8e-5 / 0.72), "100", ["hotWall"])["hotWall"]
    assert hot.power == pytest.approx(2 * _K * 1 / 0.001 * 0.1)          # the wall function doubles it
    assert (hot.modelled, hot.cell, hot.area) == pytest.approx((2, 0.002, 0.1))


def test_balanced_and_steady_heat_passes(tmp_path):
    r = _review(_case(tmp_path, [319, 319, 319], [301, 301, 301]))
    assert r.checks[-1].status == "pass" and "25 W per metre of depth" in r.checks[-1].message
    assert r.facts["wall_heat"]["nusselt"] == {"hot": 50, "cold": 50}    # 1 K over 1 mm against 20 K over 1 m


@pytest.mark.parametrize("hot, cold, cell, words", [
    ([319] * 3, [300.8] * 3, 0.002, "must agree"),
    ([319.2, 319.1, 319], [300.8, 300.9, 301], 0.002, "still changing"),
    ([315] * 3, [305] * 3, 0.02, "too thick"),                            # balanced and steady, but one cell over the layer
])
def test_a_heat_result_that_cannot_be_used_is_a_warning(tmp_path, hot, cold, cell, words):
    check = _review(_case(tmp_path, hot, cold, cell)).checks[-1]
    assert check.status == "warn" and words in check.message


def test_an_early_result_does_not_count_as_a_change_at_the_end(tmp_path):
    r = _review(_case(tmp_path, [318, 319], [302, 301], every=8000))
    assert r.checks[-1].status == "pass" and "last_change" not in r.facts["wall_heat"]


def test_the_heat_can_be_settled_while_the_air_still_moves(tmp_path):
    case = _case(tmp_path, [319] * 3, [301] * 3)
    r = Review(tmp_path)
    r.add("Steady flow", "warn", "")
    r.facts["estimated_change_to_come"] = {"velocity": 0.3, "temperature": 0.01}
    _check_wall_heat(r, case, "300", {"geometry_type": "cavity"})
    assert "The heat has settled, although" in r.checks[-1].message and r.verdict == "questionable"


@pytest.mark.parametrize("changes", [{"opening": True}, {"kinds": ("fixedValue", "fixedGradient")}])
def test_no_heat_balance_for_open_cases_or_other_heat_sources(tmp_path, changes):
    case = _case(tmp_path, [319], [301], **changes)
    assert not _review(case).checks and _is_closed(case) == ("opening" not in changes)


def test_an_own_mesh_gets_the_heat_without_a_nusselt_number(tmp_path):
    r = _review(_case(tmp_path, [319], [301]), "imported_mesh")
    assert "2.5 W and the cold walls take 2.5 W (over the depth of the 2-D mesh)" in r.checks[-1].message
    assert "nusselt" not in r.facts["wall_heat"]
