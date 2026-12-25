"""
Headless Streamlit tests (streamlit.testing.v1.AppTest) — no browser, no API key.

The LLM call is mocked; everything else (sanitising, parameter editor, physics
checks, case generation, zip) runs for real.
"""

import copy
import io
import zipfile
from pathlib import Path
from unittest.mock import patch

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from tests.fixtures import CYLINDER_ANALYSIS, SIMPLE_FOAM_ANALYSIS  # noqa: E402

MAIN = str(Path(__file__).resolve().parent.parent / "app" / "main.py")
TIMEOUT = 60


def _app() -> AppTest:
    return AppTest.from_file(MAIN, default_timeout=TIMEOUT)


def _no_exceptions(at: AppTest) -> None:
    assert not at.exception, [e.value for e in at.exception]


def test_app_renders_without_analysis():
    at = _app().run()
    _no_exceptions(at)
    assert "CFD Case Generator" in at.title[0].value


def test_full_flow_analyse_generate(monkeypatch):
    for env in ("ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GROQ_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(env, raising=False)
    raw = copy.deepcopy(SIMPLE_FOAM_ANALYSIS)
    raw["fluid"]["nu"] = 15.0           # wrong units → must be auto-corrected

    with patch("app.ui.problem_input.analyze_cfd_problem", return_value=raw) as mock_llm:
        at = _app().run()
        # Gemini is preselected when no key is set; this flow uses Claude
        at.sidebar.selectbox(key="provider_choice").set_value("claude").run()
        at.sidebar.text_input[0].input("sk-ant-test").run()
        at.text_area(key="user_description").input("Air in a 2-D channel at 1 m/s").run()
        next(b for b in at.button if b.key == "btn_analyse").click().run()
        _no_exceptions(at)
        mock_llm.assert_called_once()

        assert at.session_state["analysis"]["fluid"]["nu"] == pytest.approx(1.5e-5)
        assert any("Automatic corrections" in i.value for i in at.info)

        next(b for b in at.button if b.key == "btn_generate").click().run()
        _no_exceptions(at)

    zip_bytes = at.session_state["zip_bytes"]
    names = zipfile.ZipFile(io.BytesIO(zip_bytes)).namelist()
    assert any(n.endswith("system/blockMeshDict") for n in names)
    assert any(n.endswith("Allrun") for n in names)


@pytest.mark.parametrize("key, text, message", [
    ("", "Air in a 2-D channel at 1 m/s", "Set up the AI model"), ("sk-ant-test", "", "Describe your problem")])
def test_analyse_is_always_clickable_and_says_what_is_missing(monkeypatch, key, text, message):
    """The browser sends a box's text only when it loses the focus: on a disabled button that first click was lost."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with patch("app.ui.problem_input.analyze_cfd_problem") as mock_llm:
        at = _app().run()
        at.sidebar.selectbox(key="provider_choice").set_value("claude").run()
        at.sidebar.text_input[0].input(key).run()
        at.text_area(key="user_description").input(text).run()
        analyse = next(b for b in at.button if b.key == "btn_analyse")
        assert not analyse.disabled
        analyse.click().run()
        _no_exceptions(at)
        mock_llm.assert_not_called()
        assert any(message in w.value for w in at.warning)


def test_inlet_profile_can_be_chosen_where_it_is_available():
    at = _app()
    at.session_state["analysis"] = copy.deepcopy(SIMPLE_FOAM_ANALYSIS)
    at.run()
    at.selectbox(key="pe_inlet_profile").set_value("developed").run()
    next(b for b in at.button if b.key == "btn_generate").click().run()
    _no_exceptions(at)
    zf = zipfile.ZipFile(io.BytesIO(at.session_state["zip_bytes"]))
    assert "fixedProfile" in zf.read(next(n for n in zf.namelist() if n.endswith("0/U"))).decode()
    at = _app()
    at.session_state["analysis"] = copy.deepcopy(CYLINDER_ANALYSIS)
    at.run()
    assert not [s for s in at.selectbox if s.key == "pe_inlet_profile"]


def test_a_developed_inlet_with_an_stl_becomes_uniform_and_says_so(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    with patch("app.ui.problem_input.analyze_cfd_problem", return_value=copy.deepcopy(SIMPLE_FOAM_ANALYSIS)):
        at = _app()
        at.session_state["geometry_source"] = "stl"
        at.session_state["stl_bytes"] = b"solid x\nendsolid x\n"
        at.session_state["stl_bbox"] = (0.0, 1.0, 0.0, 1.0, 0.0, 1.0)
        at.run()
        at.sidebar.selectbox(key="provider_choice").set_value("claude").run()
        at.text_area(key="user_description").input("Air at 1 m/s, fully developed at the inlet").run()
        next(b for b in at.button if b.key == "btn_analyse").click().run()
        _no_exceptions(at)
    a = at.session_state["analysis"]
    assert a["inlet_profile"] == "uniform" and any("Inlet profile" in u for u in a["unsupported"])


def test_mesh_editor_override_reaches_generated_case():
    at = _app()
    at.session_state["analysis"] = copy.deepcopy(SIMPLE_FOAM_ANALYSIS)
    at.run()
    at.number_input(key="pe_nx").set_value(130).run()
    next(b for b in at.button if b.key == "btn_generate").click().run()
    _no_exceptions(at)
    zf = zipfile.ZipFile(io.BytesIO(at.session_state["zip_bytes"]))
    bmd = zf.read(next(n for n in zf.namelist() if n.endswith("system/blockMeshDict"))).decode()
    assert "(130 " in bmd


@pytest.mark.parametrize("openfoam", [True, False])
def test_the_cores_are_chosen_in_the_run_tab(monkeypatch, openfoam):
    """They reach the case, stay for the next one, and more than the computer has cannot be run (mpirun refuses)."""
    monkeypatch.setattr("app.ui.run_panel.openfoam_available", lambda: openfoam)
    monkeypatch.setattr("app.ui.run_panel.physical_cores", lambda: 4)

    def run_button():
        return next((b for b in at.button if b.key == "btn_run_case"), None)

    at = _app()
    at.session_state["analysis"] = copy.deepcopy(SIMPLE_FOAM_ANALYSIS)
    at.run()
    assert at.number_input(key="run_cores").value == 1 and "pe_n_cores" not in {w.key for w in at.number_input}
    at.number_input(key="run_cores").set_value(4).run()
    assert (run_button() is not None) == openfoam and not (openfoam and run_button().disabled)
    next(b for b in at.button if b.key == "btn_generate").click().run()
    _no_exceptions(at)
    zf = zipfile.ZipFile(io.BytesIO(at.session_state["zip_bytes"]))
    assert "numberOfSubdomains  4;" in zf.read(next(n for n in zf.namelist() if n.endswith("decomposeParDict"))).decode()
    at.number_input(key="run_cores").set_value(5).run()
    assert any("the computer that runs the app has 4" in w.value for w in at.warning) and not (openfoam and not run_button().disabled)
    at.session_state["analysis"] = None
    at.run()
    at.session_state["analysis"] = copy.deepcopy(CYLINDER_ANALYSIS)
    at.run()
    _no_exceptions(at)
    assert at.number_input(key="run_cores").value == 5


def test_multiblock_geometry_offers_refinement_not_nx():
    at = _app()
    at.session_state["analysis"] = copy.deepcopy(CYLINDER_ANALYSIS)
    at.run()
    _no_exceptions(at)
    keys = {w.key for w in at.number_input}
    assert "pe_nx" not in keys
    assert any(s.key == "pe_mesh_refinement" for s in at.slider)


def test_setup_shows_the_geometry_drawing_and_survives_a_failing_one():
    def run():
        at = _app()
        at.session_state["analysis"] = copy.deepcopy(CYLINDER_ANALYSIS)
        at.run()
        _no_exceptions(at)
        return at

    at = run()
    assert any(h.value == "Geometry: Cylinder in cross-flow, built by the app" for h in at.subheader)
    assert at.session_state["_geometry_drawing"][1][0].startswith(b"\x89PNG")
    with patch("app.ui.geometry.drawing", side_effect=RuntimeError("no")):
        assert any("No drawing is available" in c.value for c in run().caption)


def test_setup_shows_the_real_mesh():
    from app.mesh_info import real_mesh
    at = _app()
    at.session_state["analysis"] = copy.deepcopy(CYLINDER_ANALYSIS)
    at.run()
    _no_exceptions(at)
    cells = f"{real_mesh(CYLINDER_ANALYSIS)['cells']:,}"
    assert any(cells in t.value.to_string() for t in at.table)
