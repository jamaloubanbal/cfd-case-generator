"""A case whose inlet speed the AI left out or set to zero, and a result in which nothing moves."""

import copy
import shutil
import subprocess

import pytest

from app.generators import GENERATORS
from app.review import review, save_request
from app.sanitize import AnalysisError, sanitize_analysis
from tests.fixtures import SIMPLE_FOAM_ANALYSIS

TEXT = "Laminar water flow in a round pipe of radius 1 cm and length 0.5 m, mean speed 0.05 m/s."


def _raw(inlet=(0.0, 0.0, 0.0), velocity=0.3, **changes):
    a = copy.deepcopy(SIMPLE_FOAM_ANALYSIS)
    a.update(geometry_type="pipe", geometry_params={"pipe_radius": 0.01, "pipe_length": 0.5}, turb_model="laminar",
             characteristic_length=0.02, characteristic_velocity=velocity, Re=1000.0)
    a["fluid"] = {"name": "water", "nu": 1e-6, "rho": 1000.0}
    a["boundary_conditions"][0]["values"] = {} if inlet is None else {"U": list(inlet)}
    a.update(changes)
    return a


def _speed(a):
    return next(bc["values"]["U"][0] for bc in a["boundary_conditions"] if bc["patch_name"].startswith("inlet"))


@pytest.mark.parametrize("inlet", [(0.0, 0.0, 0.0), None])
def test_the_speed_of_the_description_replaces_a_missing_one(inlet):
    a, notes = sanitize_analysis(_raw(inlet), TEXT)
    assert _speed(a) == pytest.approx(0.05) and a["Re"] == pytest.approx(1000)
    assert any("gave no inlet speed: using 0.05 m/s" in n for n in notes)


def test_an_inlet_left_out_entirely_is_added():
    raw = _raw()
    raw["boundary_conditions"] = raw["boundary_conditions"][1:]
    assert _speed(sanitize_analysis(raw, TEXT)[0]) == pytest.approx(0.05)


def test_without_a_stated_speed():
    a, _ = sanitize_analysis(_raw(), "Laminar water flow in a pipe of radius 1 cm at Re = 500")
    assert _speed(a) == pytest.approx(500 * 1e-6 / 0.02)
    a, notes = sanitize_analysis(_raw(), "Laminar water flow in a pipe of radius 1 cm")
    assert _speed(a) == pytest.approx(0.3) and any("characteristic velocity" in n for n in notes)
    with pytest.raises(AnalysisError, match="no inlet speed"):
        sanitize_analysis(_raw(velocity=0.0), "Water in a pipe of radius 1 cm")


def test_the_speed_given_for_another_boundary():
    """A free stream is an inflow under another name; a moving wall is a flow of its own."""
    raw = _raw()
    raw["boundary_conditions"][0] = {"patch_name": "freestream", "type": "fixedValue", "values": {"U": [7.0, 0.0, 0.0]}}
    a, _ = sanitize_analysis(raw, "Water around a body")
    assert _speed(a) == pytest.approx(7.0)
    raw = _raw(geometry_type="channel", geometry_params={})
    raw["boundary_conditions"][2]["values"] = {"U": [0.2, 0.0, 0.0]}
    a, notes = sanitize_analysis(raw, "Water between two plates, the walls move at 0.2 m/s")
    assert _speed(a) == 0 and not any("no inlet speed" in n for n in notes)


def test_a_given_speed_and_cases_without_an_inlet_are_left_alone():
    a, notes = sanitize_analysis(_raw((0.05, 0.0, 0.0)), TEXT)
    assert _speed(a) == 0.05 and not any("inlet speed" in n for n in notes)
    lid = _raw(geometry_type="cavity", geometry_params={}, boundary_conditions=[
        {"patch_name": "top", "type": "fixedValue", "values": {"U": [1.0, 0.0, 0.0]}}])
    a, notes = sanitize_analysis(lid, "Lid-driven cavity at Re = 100")
    assert not any(bc["patch_name"] == "inlet" for bc in a["boundary_conditions"])


@pytest.mark.skipif(not shutil.which("blockMesh"), reason="OpenFOAM not sourced")
@pytest.mark.parametrize("text", [TEXT, ""])
def test_a_result_in_which_nothing_moves_is_not_trustworthy(tmp_path, text):
    a = _raw(suggested_mesh={"refinement": 0.5})
    GENERATORS["simpleFoam"]().generate(a, tmp_path)
    save_request(tmp_path, a, text)
    subprocess.run(["./Allrun"], cwd=tmp_path, capture_output=True)
    r = review(tmp_path)
    assert r.verdict == "unreliable"
    assert any(c.status == "fail" and "Nothing moves" in c.message for c in r.checks)
    assert any(c.status == "fail" and c.name == "Request" for c in r.checks) is bool(text)
