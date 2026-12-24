"""A developed inlet for which the AI gave the maximum speed, and a run whose idle velocity component looks stalled."""

import copy
import shutil

import pytest

from app import live_run
from app.generators import GENERATORS
from app.live_run import RunJob, assess
from app.review import review, save_request
from app.sanitize import sanitize_analysis, stated_mean_speed
from tests.fixtures import SIMPLE_FOAM_ANALYSIS

PIPE = "Laminar water flow in a round pipe of radius 1 cm and length 0.5 m, {}, with a parabolic velocity profile at the inlet."
MEAN = PIPE.format("mean speed 0.05 m/s")


def _raw(speed, **changes):
    a = copy.deepcopy(SIMPLE_FOAM_ANALYSIS)
    a.update(geometry_type="pipe", geometry_params={"pipe_radius": 0.01, "pipe_length": 0.5}, turb_model="laminar",
             characteristic_length=0.02, characteristic_velocity=0.05, Re=1000.0)
    a["fluid"] = {"name": "water", "nu": 1e-6, "rho": 1000.0}
    a["boundary_conditions"][0]["values"]["U"] = [0.0, 0.0, speed]
    a.update(changes)
    return a


def _speed(a):
    return a["boundary_conditions"][0]["values"]["U"][0]


@pytest.mark.parametrize("text, mean", [
    ("mean speed 0.05 m/s", 0.05), ("an average velocity of 2 m/s", 2.0), ("0.05 m/s on average", 0.05),
    ("bulk velocity: 3 m/s", 3.0), ("mean speed 0.05 m/s, peak 0.1 m/s", 0.05), ("0.1 m/s peak and 0.05 m/s mean", 0.05),
    ("average 0.05 m/s and maximum 0.1 m/s", 0.05), ("water at 0.05 m/s", None), ("maximum speed 0.1 m/s", None),
])
def test_the_mean_speed_in_the_description(text, mean):
    assert stated_mean_speed(text) == mean


@pytest.mark.parametrize("text", ["mean speed 0.05 m/s", "at 0.05 m/s", "mean speed 0.05 m/s and peak speed 0.1 m/s"])
def test_the_maximum_is_not_taken_as_the_mean(text):
    a, notes = sanitize_analysis(_raw(0.1), PIPE.format(text))
    assert _speed(a) == pytest.approx(0.05) and a["Re"] == pytest.approx(1000) and a["characteristic_velocity"] == 0.05
    assert any("mean speed is 0.05 m/s" in n for n in notes)
    assert not any("Inlet speed" in u for u in a["unsupported"])


def test_other_speeds_are_left_alone():
    assert _speed(sanitize_analysis(_raw(0.05), MEAN)[0]) == 0.05
    a, notes = sanitize_analysis(_raw(0.1), PIPE.format("maximum velocity 0.1 m/s"))                  # flagged, not changed
    assert _speed(a) == 0.1 and any("maximum speed" in u for u in a["unsupported"])
    assert _speed(sanitize_analysis(_raw(0.13), PIPE.format("at 0.05 m/s"))[0]) == 0.13               # not a maximum/mean ratio
    assert _speed(sanitize_analysis(_raw(0.1), "Water at 0.05 m/s in a pipe of radius 1 cm")[0]) == 0.1       # uniform inlet


def _steps(**res):
    return [{"time": i, "res": dict(res)} for i in range(1, 200)]


def test_an_idle_component_does_not_make_a_run_look_stalled():
    steps = _steps(Ux=9e-9, Uy=4.9e-4, Uz=3.6e-2, p=6e-7)
    assert assess(steps, False).state == "stalled"
    assert assess(steps, False, idle=frozenset({"Uy", "Uz"})).state == "converged"
    assert assess(_steps(Ux=2e-2, Uz=3e-2, p=1e-3), False, idle=frozenset({"Uz"})).state == "stalled"


@pytest.mark.openfoam
@pytest.mark.skipif(not shutil.which("blockMesh"), reason="OpenFOAM not sourced")
@pytest.mark.parametrize("text, inlet", [(MEAN, 0.1), (PIPE.format("maximum velocity 0.1 m/s"), 0.05)])
def test_the_monitor_and_the_review_agree_on_the_pipe(tmp_path, text, inlet):
    a, _ = sanitize_analysis(_raw(inlet), text)
    case = tmp_path / "case"
    GENERATORS["simpleFoam"]().generate(a, case)
    save_request(case, a, text)
    job = RunJob(case, tmp_path / "work").start()
    job._thread.join(300)
    snap = job.snapshot()
    assert snap.status == "success" and snap.steps[-1]["res"]["Uz"] > live_run.CONVERGED
    assert "Uz" in snap.idle and assess(snap.steps, snap.transient, snap.failed, snap.idle).state == "converged"
    r = review(case)
    assert r.verdict == "trustworthy", [(c.name, c.message) for c in r.checks]
    job.frames = []                                  # as for a 3-D mesh, which has no flow snapshots
    assert "Uz" in job.snapshot().idle
