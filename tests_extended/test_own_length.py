"""Own meshes: the length behind the Reynolds number comes from the description, not from a guess of the model."""

import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from app.mesh_import import mesh_hint
from app.sanitize import sanitize_analysis, stated_step_height
from tests.fixtures import SIMPLE_FOAM_ANALYSIS


def _sanitized(description, length, speed=10.0, nu=1.5e-5, own="imported_mesh"):
    a = copy.deepcopy(SIMPLE_FOAM_ANALYSIS)
    a.update(characteristic_length=length, characteristic_velocity=speed, Re=speed * length / nu)
    a["fluid"]["nu"] = nu
    for bc in a["boundary_conditions"]:
        if "inlet" in bc["patch_name"].lower():
            bc["values"]["U"] = [speed, 0, 0]
    out, notes = sanitize_analysis(a, description, own_geometry=own)
    U = next(bc["values"]["U"] for bc in out["boundary_conditions"] if "inlet" in bc["patch_name"].lower())
    return out, U[0], notes


@pytest.mark.parametrize("text, height", [
    ("a backward-facing step 3 cm high", .03), ("The step is 2 cm high", .02), ("step height of 15 mm", .015),
    ("step height H = 1 cm", .01), ("a 1 cm high backward-facing step", .01), ("a step of height 0.5 m", .5),
    ("a backward-facing step", None), ("a time step of 0.01 m high", None), ("step 5 m from the inlet", None),
    ("a step 1 cm high, then a step 2 cm high", None), ("step 3 of 5, 2 m high channel", None)])
def test_step_heights_in_words(text, height):
    assert stated_step_height(text) == (None if height is None else pytest.approx(height))


def test_a_step_on_an_own_mesh_uses_its_height():
    out, U, notes = _sanitized("Air at 10 m/s over a backward-facing step 3 cm high, on my own mesh.", .075)
    assert out["characteristic_length"] == pytest.approx(.03) and out["Re"] == pytest.approx(20000, rel=1e-3) and U == 10
    assert any("Reynolds number on the step height" in n for n in notes)


def test_a_stated_reynolds_number_keeps_the_right_speed():
    out, U, _ = _sanitized("Air over a backward-facing step 3 cm high at Re = 20000, on my own mesh.", .075)
    assert U == pytest.approx(10, rel=.01)                         # was 4 m/s with the wrong length
    out, U, _ = _sanitized("Water in a round pipe of 6 cm diameter at Re = 60000, on my own mesh.", .053, 1.0, 1e-6)
    assert U == pytest.approx(1.0, rel=.01) and out["characteristic_length"] == pytest.approx(.06)


@pytest.mark.parametrize("text, own", [
    ("Air at 10 m/s over a backward-facing step 3 cm high.", None),
    ("Air at 10 m/s over a step 3 cm high, Reynolds number based on the channel height.", "imported_mesh"),
    ("Air at 10 m/s past a hole of 2 cm diameter in a duct.", "imported_mesh"),
    ("Air at 10 m/s through my duct.", "imported_mesh")])
def test_otherwise_the_length_of_the_model_stays(text, own):
    assert _sanitized(text, .075, own=own)[0]["characteristic_length"] == pytest.approx(.075)


@pytest.mark.parametrize("basis, length", [
    ("based on the pipe diameter", .06), ("based on the inner diameter of the pipe", .06), ("based on its diameter", .06),
    ("based on the diameter of the orifice", .053), ("based on the hole diameter", .053), ("based on the channel height", .053)])
@pytest.mark.parametrize("number", ["60000", "6.0e4"])
def test_a_reynolds_number_based_on_the_pipe_diameter_says_the_length(basis, length, number):
    text = f"Water at 1 m/s in a round pipe of 6 cm diameter, Re = {number} {basis}, on my own mesh."
    assert _sanitized(text, .053, 1.0, 1e-6)[0]["characteristic_length"] == pytest.approx(length)


@pytest.mark.parametrize("points, words", [
    ([(x, y, z) for x in (0, 1) for y in (0, .01) for z in (0, .05, .1)], "one cell thick along y"),
    ([(x, y, z) for x in (0, 1) for y in (0, .005, .01) for z in (0, .05, .1)] + [(.5, .005, .05)], "square duct")])
def test_the_model_is_told_the_height_of_a_flat_mesh(monkeypatch, points, words):
    monkeypatch.setattr("app.mesh_import.FoamCase", lambda path: SimpleNamespace(points=np.array(points, float)))
    mesh = SimpleNamespace(poly_mesh=Path("a/b/c"), n_cells=4, bbox=(0, 1, 0, .01, 0, .1), patches=[
        SimpleNamespace(name="In", area=.001, normal=(-1, 0, 0), slice_side=False), SimpleNamespace(name="Sides", area=.2, normal=(0, 0, 0), slice_side=False)])
    hint = mesh_hint(mesh)
    assert words in hint and ("'In' 0.1 m" in hint) == ("thick" in words) and "'Sides' 2" not in hint
