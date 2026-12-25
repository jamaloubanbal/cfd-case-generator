"""Own mesh: a pipe diameter in the text that no round opening of the mesh has is reported (wrong text or wrong mesh)."""

from types import SimpleNamespace

import numpy as np
import pytest

from app.mesh_import import ImportedMesh, Patch, round_diameter, wrong_pipe_size
from app.review import Review, _check_size
from app.sanitize import stated_pipe_diameter


def _case(*rings, scale=1.0, squash=1.0, tilt=0.0):
    """Patches made of triangles around a centre: {p0: ring of n corners on a circle of radius 1, ...}."""
    points, faces, boundary = [], [], {}
    for k, n in enumerate(rings):
        a = 2 * np.pi * np.arange(n) / n + np.pi / n
        ring = np.c_[np.cos(a), squash * np.sin(a), 0 * a]
        ring[:, 2] = tilt * ring[:, 0]
        first = len(points)
        points += [np.zeros(3), *ring]
        boundary[f"p{k}"] = {"type": "patch", "nFaces": n, "startFace": len(faces)}
        faces += [np.array([first, first + 1 + i, first + 1 + (i + 1) % n]) for i in range(n)]
    x = scale * np.array(points)
    q = x[np.array(faces)]
    return SimpleNamespace(points=x, faces=faces, boundary=boundary, face_centres=q.mean(axis=1),
                           face_areas=np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]) / 2,
                           patch_faces=lambda p: slice(boundary[p]["startFace"], boundary[p]["startFace"] + boundary[p]["nFaces"]))


@pytest.mark.parametrize("n, diameter", [(40, .1), (8, .1), (4, None)])
def test_only_a_disc_has_a_diameter(n, diameter):
    assert round_diameter(_case(n, scale=.05), "p0") == (diameter and pytest.approx(diameter))
    assert round_diameter(_case(40, scale=.05, squash=.7), "p0") is None                     # an ellipse
    assert round_diameter(_case(40, scale=.05, tilt=1.0), "p0") is None                      # a slanted cut of a pipe


def test_a_tilted_disc_is_measured_and_a_curved_wall_is_not():
    case = _case(40, scale=.05)
    c, s = np.cos(.6), np.sin(.6)
    R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    case.points, case.face_centres, case.face_areas = (x @ R.T + (0, 0, off) for x, off in
                                                       ((case.points, 3), (case.face_centres, 3), (case.face_areas, 0)))
    assert round_diameter(case, "p0") == pytest.approx(.1)
    case.face_areas[::2] *= -1
    assert round_diameter(case, "p0") is None


@pytest.mark.parametrize("text, diameter", [
    ("Water through a round pipe of 6 cm diameter, on my own mesh.", .06), ("a tube with a radius of 15 mm", .03),
    ("Pipe bend, diameter D = 0.1 m, bend radius 0.3 m", .1), ("Air through my duct at 2 m/s", None),
    ("A pipe of 5 cm diameter that widens to a diameter of 8 cm", None), ("A 2 cm diameter orifice in a pipe", None),
    ("Flow across a bundle of tubes of 1 cm diameter", None), ("a pipe with an outer diameter of 6 cm", None),
    ("Flow past a cylinder of 1 cm diameter in a pipe", None), ("a pipe 3 m long", None)])
def test_the_diameter_of_the_pipe_in_words(text, diameter):
    assert stated_pipe_diameter(text) == (diameter and pytest.approx(diameter))


def test_the_warning():
    text = "Water at 1 m/s through a round pipe of 6 cm diameter, on my own mesh."
    assert wrong_pipe_size({"In": .0598, "Wall": None}, text) is None
    assert wrong_pipe_size({"In": .02, "Out": .06}, text) is None                             # one of the openings has it
    assert wrong_pipe_size({"In": None, "Wall": None}, text) is None and wrong_pipe_size({"In": .02}, None) is None
    said = wrong_pipe_size({"In": .25, "Out": .25, "Wall": None}, text)
    assert "6 cm" in said and "'In' is 25 cm wide, 'Out' is 25 cm wide" in said and "same case" in said and "Wall" not in said
    assert "drawn in millimetres" in wrong_pipe_size({"In": 60.}, text)


def test_the_review_says_it():
    case, text = _case(40, 40, scale=.03), "Water at 1 m/s through a round pipe of {} cm diameter."

    def checks(size, geometry="imported_mesh"):
        r = Review(None)
        _check_size(r, case, {"geometry_type": geometry}, text.format(size))
        return [(c.name, c.status) for c in r.checks]
    assert checks(6) == [("Mesh size", "pass")] and checks(20) == [("Mesh size", "warn")] and checks(20, "pipe") == []


def test_the_page_warns_before_the_analysis():
    from streamlit.testing.v1 import AppTest

    def page():
        from app.ui.problem_input import render_problem_input
        render_problem_input()

    at = AppTest.from_function(page, default_timeout=60)
    at.session_state["imported_mesh"] = ImportedMesh(None, [Patch("In", 9, 1., (1, 0, 0), diameter=.06)], 9, (0,) * 6)
    at.session_state["geometry_source"] = "mesh"
    at.run()
    assert not at.exception and not at.warning
    at.text_area[0].set_value("Water through a round pipe of 20 cm diameter.").run()
    assert not at.exception and "do not match" in at.warning[0].value and "'In' is 6 cm wide" in at.warning[0].value
    at.text_area[0].set_value("Water through a round pipe of 6 cm diameter.").run()
    assert not at.exception and not at.warning
