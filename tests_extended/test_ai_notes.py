"""The notes of the language model that reach the user agree with the final case."""

import copy

import pytest

from app.ai_notes import FromText, assumptions
from app.generators.simple_foam import SimpleFoamGenerator
from app.sanitize import sanitize_analysis
from tests.fixtures import SIMPLE_FOAM_ANALYSIS

_CASE = {"solver": "simpleFoam", "geometry_type": "channel", "turb_model": "kOmegaSST", "is_transient": False, "inlet_profile": "uniform"}
_OWN = {**_CASE, "geometry_type": "imported_mesh", "inlet_profile": "developed"}


def _notes(note, case=_CASE, **changes):
    return assumptions({**case, **changes, "warnings": [note]})


def test_the_notes_of_a_pipe_on_the_users_own_mesh():
    assert _notes("User provided mesh is used; geometry_type set to channel as a proxy for pipe flow.", _OWN) == ["User provided mesh is used."]
    assert _notes("Inlet velocity profile assumed uniform as fully developed profile requires specific mapping or long entry length.", _OWN) == []


@pytest.mark.parametrize("note, changes", [
    ("Assuming laminar flow due to low Re.", {}), ("The flow is assumed turbulent.", {"turb_model": "laminar"}),
    ("kEpsilon model selected as a standard approach.", {}), ("pimpleFoam is used to resolve the wake.", {}),
    ("Assuming the flow is incompressible and steady.", {"solver": "pimpleFoam", "is_transient": True}),
    ("A blockMesh with approximately 100,000 cells is suggested.", {}),
    ("The geometry is assumed to be a cylinder.", {}), ("The inlet is assumed to be at the bottom of the tank.", {"geometry_type": "dambreak"}),
    ("Fully developed profile assumed at the inlet.", {}),
])
def test_a_note_the_case_contradicts_is_left_out(note, changes):
    assert _notes(note, **changes) == []


@pytest.mark.parametrize("note, changes", [
    ("Assumed channel length of 0.1 m as it was not specified.", {}), ("Outlet pressure assumed to be 101325 Pa.", {}),
    ("Assuming laminar flow due to low Re.", {"turb_model": "laminar"}), ("Pipe wall assumed smooth.", {"geometry_type": "imported_mesh"}),
    ("The channel is assumed long enough to ensure fully developed flow.", {}), ("Inlet assumed uniform.", {}),
    ("Geometry approximated as a channel, the bend is left out.", {}),                          # an honest limit
    ("rhoCentralFoam was requested but is not available; the closest solver is used.", {"solver": "rhoSimpleFoam"}),
])
def test_a_note_that_holds_or_tells_a_limit_stays(note, changes):
    assert _notes(note, **changes) == [note]


@pytest.mark.parametrize("note, shown", [
    ("T_ref assumed as 293 K", "Reference temperature assumed as 293 K."),
    ("Slip conditions are mapped to walls due to schema constraints.", "Slip conditions are mapped to walls."),
    ("rhoCentralFoam is not in the schema enum; mapped to simpleFoam.", "rhoCentralFoam is not in the app's options; mapped to simpleFoam."),
    ("The schema does not support LES; the schema enumeration has RANS models.", "The app does not support LES; the app's options has RANS models."),
    ("The mesh size is not given. A blockMesh with 9,000 cells is suggested. This is only a guess. Air at 20 °C.", "Air at 20 °C."),
])
def test_notes_are_in_plain_words(note, shown):
    assert _notes(note) == [shown] and assumptions({**_CASE, "warnings": [shown]}) == [shown]


def test_what_comes_from_the_text_is_no_correction_and_the_readme_has_the_same_notes(tmp_path):
    answer = {**copy.deepcopy(SIMPLE_FOAM_ANALYSIS), "geometry_type": "channel",
              "warnings": ["Inlet velocity profile assumed uniform.", "Air at 20 °C assumed."]}
    clean, notes = sanitize_analysis(answer, "Air flow in a channel with a fully developed profile at the inlet")
    assert [n for n in notes if isinstance(n, FromText)] == [n for n in notes if n.startswith("Inlet: fully developed")] != []
    assert clean["warnings"] == ["Air at 20 °C assumed."]
    SimpleFoamGenerator().generate({**clean, "warnings": answer["warnings"]}, tmp_path)            # an analysis saved by an older version
    readme = (tmp_path / "README.md").read_text()
    assert "Assumptions made by the AI" in readme and "Air at 20 °C assumed." in readme and "assumed uniform" not in readme


@pytest.mark.parametrize("text, answer, from_text", [("Air in a channel with rough walls, ks = 0.5 mm", {}, True), ("Air in a channel", {"wall_roughness": 0.0005}, False)])
def test_a_roughness_of_the_text_is_told_apart_from_the_models(text, answer, from_text):
    raw = {**copy.deepcopy(SIMPLE_FOAM_ANALYSIS), "geometry_type": "channel", "turb_model": "kEpsilon", **answer}
    [note] = [n for n in sanitize_analysis(raw, text)[1] if n.startswith("Rough walls")]
    assert isinstance(note, FromText) is from_text
