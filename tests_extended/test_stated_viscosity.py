"""The kinematic viscosity written in the description beats the model's."""

import copy

import pytest

from app.sanitize import sanitize_analysis, stated_viscosity
from tests.fixtures import SIMPLE_FOAM_ANALYSIS


@pytest.mark.parametrize("text, value", [
    ("a kinematic viscosity of 1.2e-5 m²/s: a duct", 1.2e-5), ("water at 20 °C (kinematic viscosity 1.0e-6 m²/s)", 1e-6),
    ("nu = 1.5 × 10⁻⁵ m2/s", 1.5e-5), ("ν=1.5e-5 m^2/s", 1.5e-5), ("viscosity 1 mm²/s", 1e-6), ("oil of 12 cSt", 1.2e-5),
    ("viscosity 10^-6 m²/s", 1e-6), ("nu = 1.5 x 10^{-5} m^2 s^-1", 1.5e-5), ("1.5e-5 m²/s viscosity", 1.5e-5),
    ("viscosity 1e-6 m²/s and diffusivity 2e-7 m²/s", 1e-6),
    ("water (ν = 1e-6 m²/s) and air (ν = 1.5e-5 m²/s)", None), ("thermal diffusivity of 2e-5 m²/s", None),
    ("dynamic viscosity 1e-3 Pa.s", None), ("low viscosity, k = 0.01 m²/s²", None), ("air at 10 m/s, area 2 m²", None), (None, None)])
def test_reading_the_viscosity(text, value):
    assert stated_viscosity(text) == (pytest.approx(value) if value else None)


@pytest.mark.parametrize("answered", [1.2, 1.5e-5, None])          # exponent dropped, air instead, nothing
def test_the_viscosity_of_the_description_is_used(answered):
    a = copy.deepcopy(SIMPLE_FOAM_ANALYSIS)
    a["fluid"]["nu"] = answered
    a["characteristic_length"] = 1.0
    out, notes = sanitize_analysis(a, "Air with a kinematic viscosity of 1.2e-5 m²/s flows through a channel.")
    assert out["fluid"]["nu"] == pytest.approx(1.2e-5)
    assert any("description gives a kinematic viscosity" in n for n in notes)


def test_a_model_that_read_it_right_gets_no_note():
    a = copy.deepcopy(SIMPLE_FOAM_ANALYSIS)
    a["fluid"]["nu"] = 1.2e-5
    _, notes = sanitize_analysis(a, "Air with a kinematic viscosity of 1.2e-5 m²/s flows through a channel.")
    assert not any("description gives a kinematic viscosity" in n for n in notes)


def test_an_own_mesh_is_not_called_a_flat_plate():
    a = copy.deepcopy(SIMPLE_FOAM_ANALYSIS)
    text = "Air flows along a flat plate."
    assert not any("flat plate" in n for n in sanitize_analysis(copy.deepcopy(a), text, own_geometry="imported_mesh")[1])
