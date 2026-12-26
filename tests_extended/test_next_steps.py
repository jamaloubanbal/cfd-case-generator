"""What to do next after a review: written by the app, only where a check did not pass."""

import json

import pytest

from app import review as rv
from app.next_steps import next_steps
from app.review import Review


def _review(tmp_path, facts=None, **checks):
    r = Review(tmp_path)
    for name, (status, message) in checks.items():
        r.add(name.replace("_", " ").replace("yplus", "y⁺"), status, message)
    r.facts.update(facts or {})
    return r


_HEAT = {"wall_heat": {"difference": 0.001}, "estimated_change_to_come": {"velocity": 0.2, "temperature": 0.01}}
_WARN = ("warn", "")


def test_nothing_to_do_when_every_check_passes(tmp_path):
    r = _review(tmp_path, Convergence=("pass", ""), Request=("info", "No inflow boundary"), Wall_yplus=("info", ""))
    assert next_steps(r, {"geometry_type": "cavity"}, can_continue=True) == []


@pytest.mark.parametrize("facts, checks, analysis, options, first, count", [
    ({}, {"Steady_flow": _WARN}, {}, {"can_continue": True}, "Continue the run", 1),
    ({}, {"Convergence": _WARN}, {}, {}, "Run the case again with more iterations", 1),
    (_HEAT, {"Steady_flow": _WARN}, {"geometry_type": "cavity"}, {"can_continue": True}, "Continue the run", 2),
    ({}, {"Steady_flow": _WARN}, {"geometry_type": "cylinder"}, {"can_continue": True}, "Ask for a time-dependent flow", 1),
    ({"solver": "rhoSimpleFoam"}, {"Convergence": _WARN}, {"geometry_type": "cylinder"}, {}, "Use this result only as a rough idea", 1),
    ({"y_plus": {"mean": 0.5}}, {"Convergence": _WARN, "Wall_yplus": _WARN}, {}, {"can_continue": True}, "Choose the k-ω SST", 1),
    ({"y_plus": {"mean": 400}}, {"Wall_yplus": _WARN}, {}, {}, "Raise the mesh refinement factor", 1),
    ({"y_plus": {"mean": 400}}, {"Wall_yplus": _WARN}, {"geometry_type": "imported_mesh"}, {}, "Make the cells at the walls thinner in your", 1),
    ({"wall_heat": {"wall_cell_over_layer": 0.8}}, {"Convergence": _WARN, "Wall_heat": _WARN}, {}, {"can_continue": True},
     "Leave the number of cells out", 1),
    ({}, {"Convergence": ("fail", "The solver log has no final 'End': the run crashed or was stopped."), "Fields": _WARN}, {},
     {"quick": True}, "Read the end of the solver log", 1),
    ({}, {"Request": ("fail", ""), "Convergence": _WARN}, {}, {}, "Compare the inlet speed", 2),
    ({}, {"Time_step": _WARN, "Convergence": _WARN}, {}, {"transient": True}, "Use shorter time steps: lower maxCo", 1),
    ({}, {"Convergence": _WARN, "Mass_balance": _WARN}, {}, {"quick": True}, "This was a quick check", 1),
])
def test_the_step_for_each_problem(tmp_path, facts, checks, analysis, options, first, count):
    steps = next_steps(_review(tmp_path, facts, **checks), analysis, **options)
    assert steps[0].startswith(first) and len(steps) == count


def test_code_saturne_gets_no_openfoam_file_names(tmp_path):
    r = _review(tmp_path, Convergence=_WARN)
    assert next_steps(r, {}, transient=True, openfoam=False) == ["Use shorter time steps and run again."]


def test_the_llm_explains_but_does_not_advise(tmp_path, monkeypatch):
    asked = {}

    def answer(system, user, schema, **_):
        asked.update(json.loads(user), schema=schema)
        return {"verdict": "trustworthy", "summary": "Fine.", "suggestions": ["Add an inlet."]}
    monkeypatch.setattr("app.llm.ask_json", answer)
    r = _review(tmp_path, _HEAT, Steady_flow=_WARN)
    r.steps = ["Continue the run."]
    rv.explain(r, "ollama")
    assert "suggestions" not in asked["schema"]["properties"] and asked["next_steps"] == r.steps
    assert asked["results"]["estimated_change_to_come"] == {"velocity": "20 %", "temperature": "1 %"}      # not 0.2 and 0.01
    text = rv.to_markdown(r)
    assert "Add an inlet" not in text and "## What to do next\n\n- Continue the run." in text and "Fine." in text
