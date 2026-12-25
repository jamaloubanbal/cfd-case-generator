"""Setup tab: one choice says where the geometry comes from, and what is chosen is what runs."""

import copy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from app.mesh_import import ImportedMesh, Patch  # noqa: E402
from tests.fixtures import _BOX_STL_BYTES, SIMPLE_FOAM_ANALYSIS  # noqa: E402

MAIN = str(Path(__file__).resolve().parents[1] / "app" / "main.py")
MESH = ImportedMesh(Path("/nonexistent"), [Patch(n, 4, 1., (1., 0., 0.)) for n in ("inlet", "outlet", "wall")], 64, (0., 1., 0., 1., 0., 1.), ["A note."])
ROLES = {n: n for n in ("inlet", "outlet", "wall")}


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    monkeypatch.setattr("app.ui.geometry_source.shutil.which", lambda name: "/bin/true")
    with patch("app.ui.problem_input.analyze_cfd_problem", side_effect=lambda *a, **k: copy.deepcopy(SIMPLE_FOAM_ANALYSIS)) as model, \
            patch("app.mesh_import.map_roles", return_value=(ROLES, [])):
        at = AppTest.from_file(MAIN, default_timeout=60).run()
        at.sidebar.selectbox(key="provider_choice").set_value("claude").run()
        at.text_area(key="user_description").input("Air at 1 m/s through a channel.").run()
        yield at, model


def _click(at, key):
    next(b for b in at.button if b.key == key).click().run()
    assert not at.exception, [e.value for e in at.exception]


def _choose(at, kind):
    at.radio(key="geometry_source").set_value(kind).run()
    assert not at.exception, [e.value for e in at.exception]


def _load_mesh(at):
    at.session_state["imported_mesh"], at.session_state["mesh_filename"] = MESH, "duct.unv"
    at.run()


def _warned(at, words):
    return any(words in w.value for w in at.warning)


def test_the_default_needs_no_file(app):
    at, model = app
    assert at.radio(key="geometry_source").value == "text" and any("from your description" in c.value for c in at.caption)
    _click(at, "btn_analyse")
    assert model.called and any(h.value.endswith("built by the app") for h in at.subheader)


def test_an_own_mesh_must_be_loaded_first(app):
    at, model = app
    _choose(at, "mesh")
    _click(at, "btn_analyse")
    assert not model.called and _warned(at, "Load your file")


def test_the_choice_decides_and_a_change_asks_for_a_new_analysis(app):
    at, model = app
    _choose(at, "mesh")
    _load_mesh(at)
    assert any("duct.unv** · 64 cells" in m.value for m in at.markdown) and _warned(at, "A note.")
    _click(at, "btn_analyse")
    assert at.session_state["analysis"]["geometry_type"] == "imported_mesh" and any(h.value == "Geometry: your mesh duct.unv" for h in at.subheader)

    _choose(at, "text")                                            # the mesh stays loaded, but is not used
    assert _warned(at, "has changed since the analysis") and _warned(at, "your mesh duct.unv")
    assert not any(b.key in ("btn_generate", "btn_run_case") for b in at.button)
    _choose(at, "mesh")                                            # back: nothing to load or analyse again
    assert not _warned(at, "has changed") and any(b.key == "btn_generate" for b in at.button) and model.call_count == 1

    _choose(at, "text")
    _click(at, "btn_analyse")
    assert at.session_state["analysis"]["geometry_type"] == "channel" and not _warned(at, "has changed")


def test_another_file_also_asks_for_a_new_analysis(app):
    at, _ = app
    _choose(at, "mesh")
    _load_mesh(at)
    _click(at, "btn_analyse")
    at.session_state["mesh_loaded"] = 1                            # as after loading a file, even one of the same name
    at.run()
    assert _warned(at, "has changed since the analysis")


def test_a_text_about_an_own_mesh_with_the_default_choice(app):
    at, _ = app
    for text, warned in (("Water in a pipe, on my own mesh.", True), ("Air around my STL shape", True), ("Use the uploaded mesh.", True),
                         ("Air at 1 m/s through a channel; make the mesh fine near the walls.", False)):
        at.text_area(key="user_description").input(text).run()
        assert _warned(at, "speaks of your own mesh") is warned, text


def test_a_file_is_read_once_then_shown_on_one_line(monkeypatch):
    """The loading itself, with a stand-in for the upload box."""
    box = {"file": None, "keys": []}

    def uploader(label, key=None, **kw):
        box["keys"].append(key)
        return box["file"]
    monkeypatch.setattr("streamlit.file_uploader", uploader)

    def page():
        from app.ui.geometry_source import render_geometry_source
        render_geometry_source()

    at = AppTest.from_function(page, default_timeout=60).run()
    _choose(at, "stl")
    box["file"] = SimpleNamespace(name="bad.stl", file_id="1", getvalue=lambda: b"nothing")
    at.run()
    assert "Could not read bad.stl" in at.error[0].value and at.session_state["upload_error"][0] == "1"
    box["file"] = SimpleNamespace(name="body.stl", file_id="2", getvalue=lambda: _BOX_STL_BYTES)
    at.run()
    assert not at.exception and not at.error and any("**body.stl**" in m.value for m in at.markdown) and at.session_state["stl_name"] == "body"
    box.update(file=None, keys=[])
    at.run()
    assert not box["keys"]                                         # the box has gone
    _click(at, "stl_change_file")
    assert box["keys"][-1] == "stl_upload_1"                       # a new, empty one
    _click(at, "stl_keep")
    assert any("**body.stl**" in m.value for m in at.markdown)
