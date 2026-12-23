"""A speed written in the description, in any common unit, against the case and its Reynolds number."""
import re

import numpy as np
import pytest

from app.review import Review, _check_request
from app.sanitize import sanitize_analysis, stated_speed

CONFLICT = ("Water at 1 cm/s in a 2 m long, 60 cm high channel flows past a 10 cm diamond-shaped obstacle. "
            "Steady, laminar, Re = 20.")


@pytest.mark.parametrize("text, expected", [
    ("Water at 1 cm/s", 0.01), ("7.5 mm/s (0.0075 m/s)", 0.0075), ("a train at 36 km/h", 10.0),
    ("0,5 m/s", 0.5), ("5e-3 m/s", 5e-3), ("5 × 10⁻³ m/s", 5e-3), ("10^-3 m/s", 1e-3), ("2 m s-1", 2.0),
    ("100 ft/s", 30.48), ("30 mph", 13.4112), ("g = 9.81 m/s², inflow 2 m/s", 2.0),
    ("g = 9.81 m/s2", None), ("nu = 1e-6 m²/s", None), ("1 m/s and 2 cm/s", None), ("a 5 m slot", None), (None, None)])
def test_stated_speed(text, expected):
    assert stated_speed(text) == (pytest.approx(expected) if expected else None)


def _analysis(speed=0.01, nu=1e-6, length=0.1):
    return {"solver": "simpleFoam", "turb_model": "laminar", "geometry_type": "channel",
            "fluid": {"name": "water", "nu": nu, "rho": 1000}, "characteristic_length": length,
            "characteristic_velocity": speed, "Re": speed * length / nu,
            "boundary_conditions": [{"patch_name": "inlet", "type": "fixedValue", "values": {"U": [speed, 0, 0]}}]}


def _flags(analysis, text):
    a, _ = sanitize_analysis(analysis, text)
    return [u for u in a["unsupported"] if u.startswith("**Speed and Reynolds")]


def test_speed_and_reynolds_that_cannot_both_hold_are_shown_before_the_run():
    flag, = _flags(_analysis(), CONFLICT.replace("diamond-shaped obstacle", "wide inlet"))
    assert "0.01 m/s and Re = 20" in flag and "gives Re = 1e+03" in flag and "uses 0.0002 m/s" in flag


@pytest.mark.parametrize("text", ["Water at 1 cm/s in a 10 cm channel, Re = 1000", "Water at 1 cm/s in a channel",
                                  "Channel flow at Re = 20", "Channel flow at 1 cm/s and 2 cm/s, Re = 20"])
def test_consistent_or_incomplete_inputs_are_not_flagged(text):
    assert _flags(_analysis(), text) == []


class _Case:
    boundary = {"inlet": {"type": "patch", "nFaces": 2}}

    def __init__(self, speed):
        self.speed = speed

    def patch_field(self, name, time, patch):
        return np.array([[self.speed, 0.0, 0.0]] * 2)


def _request_check(tmp_path, speed, text):
    r = Review(tmp_path)
    _check_request(r, _Case(speed), _analysis(speed), text, tmp_path)
    return next(c for c in r.checks if c.name == "Request")


def test_reviewer_reads_centimetres_per_second(tmp_path):
    """The demo of v1.2.0: run at 0.0002 m/s for "1 cm/s, Re = 20" and reviewed as matching the description."""
    c = _request_check(tmp_path, 2e-4, CONFLICT)
    assert c.status == "fail" and "0.01 m/s" in c.message and "do not agree" in c.message
    assert _request_check(tmp_path, 0.01, "Water at 1 cm/s").status == "pass"


def test_wrong_reynolds_without_a_contradiction_keeps_its_plain_message(tmp_path):
    c = _request_check(tmp_path, 0.02, "Water at 1 cm/s, Re = 1000")
    assert c.status == "fail" and not re.search("do not agree", c.message)
