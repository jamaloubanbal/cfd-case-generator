"""With the user's own mesh or STL file, only what *that* geometry lacks is reported as missing."""

import copy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from app.sanitize import sanitize_analysis
from tests.fixtures import CYLINDER_ANALYSIS, SIMPLE_FOAM_ANALYSIS

BEND = "Steady water flow at 10 m/s in a 3-D pipe with a 40 degree bend around an obstacle, k-epsilon model."
DEVELOPED = BEND + " The inlet has a fully developed velocity profile."


def _clean(text, own=None, base=SIMPLE_FOAM_ANALYSIS):
    return sanitize_analysis(copy.deepcopy(base), text, own_geometry=own)


def test_shapes_are_only_missing_from_the_built_in_geometries():
    assert sum("**Geometry:**" in u or "**Dimensions:**" in u for u in _clean(BEND)[0]["unsupported"]) == 3
    for own in ("imported_mesh", "stl_import"):
        a, _ = _clean(BEND, own)
        assert a["geometry_type"] == own and a["unsupported"] == [] and "_own_geometry" not in a


def test_what_no_geometry_can_provide_is_still_reported():
    a, _ = _clean(BEND + " Use LES.", "imported_mesh")
    assert len(a["unsupported"]) == 1 and "LES" in a["unsupported"][0]


def test_nothing_else_in_the_analysis_changes():
    for base in (SIMPLE_FOAM_ANALYSIS, CYLINDER_ANALYSIS):
        plain, notes = _clean(BEND, base=base)
        own, own_notes = _clean(BEND, "imported_mesh", base=base)
        assert own_notes == notes
        assert {k for k in plain if plain[k] != own[k]} <= {"geometry_type", "unsupported"} and plain.keys() == own.keys()


@pytest.mark.parametrize("base", [SIMPLE_FOAM_ANALYSIS, CYLINDER_ANALYSIS])
def test_the_developed_inlet_depends_on_the_users_geometry_not_on_the_guess(base):
    a, notes = _clean(DEVELOPED, "imported_mesh", base)
    assert a["inlet_profile"] == "developed" and not a["unsupported"] and any("fully developed" in n for n in notes)
    a, notes = _clean(DEVELOPED, "stl_import", base)
    assert a["inlet_profile"] == "uniform" and len(a["unsupported"]) == 1 and "Inlet profile" in a["unsupported"][0]
    assert not any("fully developed" in n for n in notes)


def test_the_page_shows_no_false_warning_for_an_imported_mesh(monkeypatch):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    group = lambda name: SimpleNamespace(name=name, n_faces=4, area=1.0, normal=(1.0, 0.0, 0.0), role=None, planar=True, diameter=None, slice_side=False)      # noqa: E731
    mesh = SimpleNamespace(patches=[group("inlet"), group("outlet"), group("wall")], n_cells=64, notes=[], non_ortho=0.0,
                           bbox=(0.0, 1.0, 0.0, 1.0, 0.0, 1.0), poly_mesh=Path("/nonexistent"))
    roles = {"inlet": "inlet", "outlet": "outlet", "wall": "wall"}
    with patch("app.ui.problem_input.analyze_cfd_problem", return_value=copy.deepcopy(SIMPLE_FOAM_ANALYSIS)), \
            patch("app.mesh_import.map_roles", return_value=(roles, [])):
        at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app/main.py"), default_timeout=60)
        at.session_state["imported_mesh"], at.session_state["mesh_filename"] = mesh, "bend.unv"
        at.session_state["geometry_source"] = "mesh"
        at.run()
        at.sidebar.selectbox(key="provider_choice").set_value("claude").run()
        at.text_area(key="user_description").input(BEND).run()
        next(b for b in at.button if b.key == "btn_analyse").click().run()
    a = at.session_state["analysis"]
    assert a["geometry_type"] == "imported_mesh" and a["_mesh_cells"] == 64 and a["unsupported"] == []
    assert not any("not exactly what you described" in e.value for e in at.error)
