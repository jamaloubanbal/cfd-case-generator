"""Continuing a finished or stopped run from its last saved result."""

import json
import re
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from app import live_run
from app.agent import _lower_targets, continue_from, shorten_run
from app.live_run import RunJob, Segment
from app.review import review
from app.ui.live_monitor import _frame

CONTROL = "application     simpleFoam;\nstartFrom       startTime;\nendTime         200;\n"
END = "// ***** //\n"


def _write(path, text=END):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


@pytest.fixture
def ran(tmp_path):
    """A laminar case with results at 100 and 200, as OpenFOAM leaves them."""
    case = tmp_path / "case"
    _write(case / "system/controlDict", CONTROL)
    _write(case / "constant/turbulenceProperties", "simulationType laminar;\n")
    _write(case / "log.simpleFoam", "Time = 200\nEnd\n")
    for f in ("U", "p", "nut"):                     # a laminar solver reads no nut and saves none
        _write(case / "0" / f)
    for t in ("100", "200"):
        for f in ("U", "p", "phi", "uniform/time"):
            _write(case / t / f)
    return case


def test_continues_from_the_last_complete_result(ran):
    assert continue_from(ran) == "200"
    (ran / "200/p").write_text("internalField nonuniform List<scalar> 5 (1 2")       # stopped while writing
    assert continue_from(ran) == "100"


def test_in_parallel_every_core_must_have_saved_its_part(ran):
    for core in ("processor0", "processor1"):
        for t in ("0", "100", "200"):
            shutil.copytree(ran / t, ran / core / t)
    (ran / "processor1/200/U").unlink()
    assert continue_from(ran) == "100"


def test_a_converged_run_is_not_continued(ran):
    (ran / "log.simpleFoam").write_text("SIMPLE solution converged in 200 iterations\nEnd\n")
    assert continue_from(ran) is None


def test_a_converged_run_whose_flow_still_drifts_can_go_on(ran, monkeypatch):
    (ran / "log.simpleFoam").write_text("SIMPLE solution converged in 200 iterations\nEnd\n")
    monkeypatch.setattr("app.review.is_drifting", lambda *a: True)
    assert continue_from(ran) == "200"
    solution = ran / "system/fvSolution"
    solution.write_text("SIMPLE\n{\n    residualControl\n    {\n        p    1e-5;\n        U    2e-05;\n    }\n}\n"
                        "relaxationFactors { equations { U 0.7; } }\n")
    _lower_targets(ran)
    assert re.findall(r"[pU]\s+([\d.e-]+);", solution.read_text()) == ["1e-07", "2e-07", "0.7"]


def test_the_steps_that_are_computed_again_are_not_drawn_twice(ran, tmp_path):
    job = RunJob(ran, tmp_path)
    job.status = "stopped"
    job.segments = [Segment([{"time": t, "res": {"p": 1e-3}} for t in range(1, 246)])]
    job.frames = [SimpleNamespace(time=100.0), SimpleNamespace(time=200.0), SimpleNamespace(time=245.0)]
    live_run.register(job)
    new = job.continued(300)
    assert live_run.lookup(job.id) is new and new.end == 500 and len(new.frames) == 2
    assert new._tail.poll() == [] and job.can_continue_from() is None      # no second run in the same folder
    new.segments.append(Segment([{"time": t, "res": {"p": 1e-4}} for t in range(201, 501)]))
    df, markers, title = _frame(new.segments, False)
    assert (df["x"] == df["t"]).all() and title == "Iteration"
    assert [m["label"] for m in markers] == ["continued from 200"]
    live_run._RUNS.pop(job.id)


@pytest.mark.openfoam
@pytest.mark.skipif(not shutil.which("blockMesh"), reason="OpenFOAM not sourced")
@pytest.mark.parametrize("solver, geometry, cores", [("simpleFoam", "backstep", 1), ("simpleFoam", "backstep", 2),
                                                     ("pimpleFoam", "cylinder", 1)])
def test_a_continued_run_goes_on_where_the_first_part_ended(tmp_path, solver, geometry, cores):
    from app.generators import GENERATORS
    from app.sanitize import sanitize_analysis
    name = {"backstep": "backward_facing_step", "cylinder": "cylinder_vortex_shedding"}[geometry]
    raw = json.loads((Path(__file__).parents[1] / f"examples/{name}.json").read_text())
    a, _ = sanitize_analysis({**raw.get("analysis", raw), "n_cores": cores}, "")
    case = tmp_path / "case"
    GENERATORS[solver]().generate(a, case)
    shorten_run(case)
    first = RunJob(case, tmp_path / "work").start()
    first._thread.join(200)
    start = float(first.can_continue_from())
    job = first.continued(150 if solver == "simpleFoam" else start).start()
    job._thread.join(200)
    steps = job.snapshot().steps
    assert job.status == "success", job.messages
    assert steps[0]["time"] > start and steps[-1]["time"] == pytest.approx(job.end)
    assert job.frames[-1].time == pytest.approx(job.end)          # the last step is saved
    if solver == "simpleFoam":
        assert steps[0]["time"] == 61 and review(case).facts["iterations"] == 210
        before = first.snapshot().steps[-1]["res"]
        assert steps[0]["res"]["Ux"] == pytest.approx(before["Ux"], rel=0.3)      # a fresh start has 1
