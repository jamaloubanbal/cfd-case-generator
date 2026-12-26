"""Bodies in the flow, a steady flow and a simulated time named in the description reach the case, or a warning says they do not."""

import copy
import re

import pytest

from app.generators.inter_foam import InterFoamGenerator
from app.generators.pimple_foam import PimpleFoamGenerator
from app.obstacle_words import missing
from app.run_request import stated_duration, wants_steady
from app.sanitize import sanitize_analysis
from app.validation import run_checks
from tests.fixtures import INTER_FOAM_ANALYSIS, PIMPLE_FOAM_ANALYSIS


def _model_answer(base, **changes):
    return {**copy.deepcopy(base), **changes}


# ── Bodies in the flow ────────────────────────────────────────────────────────

@pytest.mark.parametrize("text, geometry, warns", [
    ("Water around a diamond 2 cm across and a cylinder of 2 cm diameter", "channel", True),
    ("Water around a diamond 2 cm across and a cylinder of 2 cm diameter", "cylinder", True),
    ("Air past a 2 cm diameter circular cylinder", "cylinder", False),
    ("Flow past a cylinder. The cylinder is 2 cm wide", "cylinder", False),
    ("Water past a square cylinder of side 1 cm", "cylinder", True),
    ("Water past a square cylinder of side 1 cm", "rectangular_obstacle", False),
    ("Flow past two cylinders side by side", "cylinder", True),
    ("Flow past one cylinder behind another cylinder", "cylinder", True),
    ("Air around a building 10 m high", "channel", True),
    ("Air past a sphere", "rectangular_obstacle", True),
    ("Water flows inside a cylinder", "pipe", False),
    ("Air at 2 m/s through a square duct", "channel", False),
    ("A water column 15 cm wide collapses", "dambreak", False),
])
def test_a_body_left_out_of_the_case_is_reported(text, geometry, warns):
    assert bool(missing({"geometry_type": geometry}, text)) is warns


def test_a_channel_with_all_its_obstacles_is_not_reported():
    text = "around a diamond and a cylinder"
    assert missing({"geometry_type": "shapes_2d", "shapes": {"obstacles": [{}, {}]}}, text) is None
    assert "has 1 obstacle:" in missing({"geometry_type": "shapes_2d", "shapes": {"obstacles": [{}]}}, text)


def test_the_warning_reaches_the_user_and_an_own_mesh_gets_none():
    text = "Water at 0.02 m/s in a channel around a diamond and a cylinder"
    answer = _model_answer(PIMPLE_FOAM_ANALYSIS, geometry_type="channel")
    assert any("**Obstacles:**" in u for u in sanitize_analysis(answer, text)[0]["unsupported"])
    assert not any("**Obstacles:**" in u for u in sanitize_analysis(answer, text, own_geometry="imported_mesh")[0]["unsupported"])


# ── A steady flow ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize("text, steady", [
    ("Steady flow at 0.5 m/s", True), ("Steady-state RANS", True), ("The flow is steady.", True),
    ("Unsteady flow", False), ("quasi-steady flow", False), ("until a steady state is reached", False),
    ("Run until the flow becomes steady", False), ("A steady wind of 10 m/s past a building", False),
    ("Steady inflow, show the vortex shedding", False), ("Steady flow, simulate 2 s", False), ("Flow at 2 m/s", False),
])
def test_when_the_text_asks_for_a_steady_flow(text, steady):
    assert wants_steady(text) is steady


@pytest.mark.parametrize("geometry, text, solver", [
    ("backstep", "Steady flow at 10 m/s over a step", "simpleFoam"), ("backstep", "Flow at 10 m/s over a step", "pimpleFoam"),
    ("cylinder", "Steady flow at 1 m/s past a cylinder", "pimpleFoam"),                # its wake is not
])
def test_the_steady_solver_replaces_a_transient_one_the_text_does_not_want(geometry, text, solver):
    clean, notes = sanitize_analysis(_model_answer(PIMPLE_FOAM_ANALYSIS, geometry_type=geometry), text)
    assert clean["solver"] == solver and clean["is_transient"] is (solver == "pimpleFoam")
    assert any("asks for a steady flow" in n for n in notes) is (solver == "simpleFoam")


# ── A simulated time ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("text, seconds", [
    ("Simulate 1 second.", 1), ("Simulate the first 2 s of the collapse", 2), ("Run for 0.5 s", 0.5), ("Simulate 500 ms", 0.5),
    ("Simulate a channel 2.5 m long at 0.05 m/s for 3 s", 3), ("Simulate until t = 5 s", 5), ("Simulate 2 minutes", 120),
    ("Write every 0.1 s, simulate 2 s", 2), ("The simulation runs from t=0s to t=0.1s with a timestep of 0.001 s", 0.1),
    ("Runs from time 0 to 10 with a time step of 0.01", 10), ("Finaltime is 0.3. Use nu = 1e-3", 0.3), ("do a RAS simulation", None), ("Simulate air at 2 m/s", None), ("Use a time step of 0.01 s", None),
    ("Simulate a pump delivering 3 m3/h", None), ("It runs at 10 m s-1", None), ("Simulate a tank 1 m high", None),
])
def test_the_simulated_time_in_the_text(text, seconds):
    assert stated_duration(text) == seconds


@pytest.mark.parametrize("generator, answer", [(InterFoamGenerator, INTER_FOAM_ANALYSIS), (PimpleFoamGenerator, PIMPLE_FOAM_ANALYSIS)])
def test_the_case_runs_for_the_time_asked_for(generator, answer, tmp_path):
    clean, notes = sanitize_analysis(_model_answer(answer), "Simulate 1.5 seconds")
    generator().generate(clean, tmp_path)
    control = (tmp_path / "system/controlDict").read_text()
    assert float(re.search(r"^endTime\s+([^;]+);", control, re.M)[1]) == 1.5 and "Simulated time: 1.5 s, as described." in notes


def test_a_simulated_time_is_reported_when_the_solver_is_steady():
    clean, _ = sanitize_analysis(_model_answer(PIMPLE_FOAM_ANALYSIS, solver="simpleFoam", geometry_type="channel"), "Flow at 2 m/s, simulate 3 s")
    assert any("simulated time of 3 s" in u for u in clean["unsupported"])


def test_the_physics_checks_show_the_time_step_of_the_dam_break(tmp_path):
    clean, _ = sanitize_analysis(_model_answer(INTER_FOAM_ANALYSIS), "A dam break in a closed tank")
    InterFoamGenerator().generate(clean, tmp_path)
    used = float(re.search(r"^deltaT\s+([^;]+);", (tmp_path / "system/controlDict").read_text(), re.M)[1])
    shown = next(c for c in run_checks(clean) if c["title"] == "Time step")
    assert f"first time step is {used:.2g} s" in shown["detail"]
