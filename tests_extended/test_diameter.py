"""Pipes and cylinders: the size written in the description, and a Reynolds number on the diameter."""

import copy

import pytest

from app.sanitize import sanitize_analysis, stated_diameter
from tests.fixtures import SIMPLE_FOAM_ANALYSIS


def _raw(shape="pipe", radius=0.01, length=0.01, speed=0.05, **params):
    a = copy.deepcopy(SIMPLE_FOAM_ANALYSIS)
    a.update(geometry_type=shape, geometry_params={f"{shape}_radius": radius, **params}, turb_model="laminar",
             characteristic_length=length, characteristic_velocity=speed, Re=speed * length / 1e-6)
    a["fluid"] = {"name": "water", "nu": 1e-6, "rho": 1000.0}
    a["boundary_conditions"][0]["values"]["U"] = [speed, 0.0, 0.0]
    return a


def _speed(a):
    return a["boundary_conditions"][0]["values"]["U"][0]


@pytest.mark.parametrize("text, diameter", [
    ("a pipe of 5 cm diameter and 2 m length", 0.05), ("a 1 m long pipe, 2 cm in diameter", 0.02),
    ("a round pipe of radius 1 cm and length 0.5 m", 0.02), ("pipe with an inner diameter of 25 mm", 0.025),
    ("a cylinder (diameter D = 0.1 m)", 0.1), ("a 10-mm-diameter wire", 0.01), ("pipe, D = 2,5 cm, 3 m long", 0.025),
    ("a 2 inch diameter pipe", 0.0508), ("radius 1 cm, so a diameter of 2 cm", 0.02),
    ("a pipe 2 m long at 1 m/s", None), ("a pipe of 5 cm diameter that narrows to 3 cm diameter", None),
    ("a bend radius of 20 cm", None), ("a 5 cm pipe with a radius of curvature of 0.2 m", None),
    ("cells across the diameter, 1 m upstream", None),
])
def test_diameter_in_the_description(text, diameter):
    assert stated_diameter(text) == (None if diameter is None else pytest.approx(diameter))


def test_the_reynolds_number_uses_the_diameter():
    a, notes = sanitize_analysis(_raw(), "Water at 0.05 m/s in a round pipe of radius 1 cm and length 0.5 m")
    assert a["characteristic_length"] == pytest.approx(0.02) and a["Re"] == pytest.approx(1000) and _speed(a) == 0.05
    assert any("on the pipe diameter" in n for n in notes)


def test_a_stated_reynolds_number_no_longer_doubles_the_speed():
    a, _ = sanitize_analysis(_raw("cylinder", 0.005, 0.005, 0.02), "Water flow past a cylinder at Re = 100")
    assert _speed(a) * 0.01 / 1e-6 == pytest.approx(100) and a["Re"] == pytest.approx(100)


def test_the_flow_model_follows_the_right_reynolds_number():
    a, _ = sanitize_analysis(_raw(speed=0.75), "Water at 0.75 m/s in a pipe of radius 1 cm")          # Re = 15 000, not 7 500
    assert a["turb_model"] == "kOmegaSST"


def test_a_wrong_size_is_replaced_by_the_stated_one():
    a, notes = sanitize_analysis(_raw(radius=0.005), "Water at 0.05 m/s in a pipe of radius 1 cm")
    assert a["geometry_params"]["pipe_radius"] == pytest.approx(0.01) and any("diameter of 0.02 m" in n for n in notes)


def test_right_answers_and_other_shapes_are_left_alone():
    a, notes = sanitize_analysis(_raw(length=0.02), "Water at 0.05 m/s in a pipe of radius 1 cm")
    assert a["Re"] == pytest.approx(1000) and not notes
    a, _ = sanitize_analysis(_raw(), "Water at 0.05 m/s in a pipe of radius 1 cm, Re based on the radius")
    assert a["characteristic_length"] == 0.01
    a, _ = sanitize_analysis(_raw("backstep", length=0.3), "Water over a step, with a pipe of 2 cm diameter")
    assert a["characteristic_length"] == 0.3
