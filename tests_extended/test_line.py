"""Values along a line through a mesh, and the field explorer of the Results tab."""

import copy
import io
import shutil
import types

import numpy as np
import pandas as pd
import pytest

from app.postprocess.line import profile
from app.postprocess.measurements import compare, guess, metres, read_table
from tests_extended.test_cut import ROOT, _duct, _u_bend
from tests.fixtures import SIMPLE_FOAM_ANALYSIS


def _with(case, field):
    """Give *case* the field *field(x, y, z)*, also on its boundaries."""
    case.field = lambda name, time: field(*case.centroids.T)
    case.patch_field = lambda name, time, patch: field(*case.face_geometry[0][case.patch_faces(patch)].T)
    return case


def _box(n, size=(4., 1., 1.)):
    return _duct(lambda s, a, b: (size[0] * s, size[1] * a, size[2] * b), n)


def test_face_and_cell_geometry_is_exact():
    case = _duct(lambda s, a, b: (4 * s, a * (1 + s), b), (6, 3, 4))            # a duct that widens
    n, w = len(case.neighbour), np.zeros((case.n_cells, 3))
    np.add.at(w, case.owner, case.face_geometry[1])
    np.add.at(w, case.neighbour, -case.face_geometry[1][:n])
    assert np.abs(w).max() < 1e-12                                             # every cell is closed
    assert np.allclose(case.face_geometry[1], case.face_areas)
    case = _duct(lambda s, a, b: (s, a * (1 + s), b), (1, 1, 1))                 # centroid of a trapezium
    assert case.centroids[0] == pytest.approx([5 / 9, 7 / 9, 1 / 2])


def test_a_linear_field_is_exact_and_a_parabola_nearly():
    a, b = np.array([.3, .11, .2]), np.array([3.7, .83, .9])                     # a slanted line
    p = profile(_with(_box((12, 8, 7)), lambda x, y, z: 3 * x - 2 * y + 5 * z), "T", "1", a, b)
    assert p.values == pytest.approx(p.points @ [3, -2, 5]) and p.outside == 0
    assert np.all(np.diff(p.distance) > 0) and np.allclose(p.points, a + p.distance[:, None] * (b - a) / np.linalg.norm(b - a))
    p = profile(_with(_box((3, 20, 3)), lambda x, y, z: 4 * y * (1 - y)), "T", "1", (2.1, 0, .4), (2.1, 1, .4))
    y = p.points[:, 1]
    assert len(y) == 22 and y[[0, -1]] == pytest.approx([0, 1]) and p.values[[0, -1]] == pytest.approx([0, 0])
    assert np.abs(p.values - 4 * y * (1 - y)).max() < 1e-12                      # at the cell centres: their own values


def test_a_line_between_cells_and_one_on_a_wall():
    case = _with(_box((5, 4, 4)), lambda x, y, z: np.column_stack([y, 0 * y, x]))
    for at in (.5, 0., 1.):                                                    # on faces of the mesh: no point twice
        p = profile(case, "U", "1", (0, at, at), (4, at, at))
        assert len(p.distance) == 5 + 2 and p.outside == pytest.approx(0) and p.values.shape == (7, 3)
        assert p.values[1:-1, 0] == pytest.approx(at) and p.values[:, 2] == pytest.approx(p.points[:, 0])


def test_the_part_outside_the_mesh_has_no_value():
    case = _with(_duct(_u_bend, (60, 4, 5)), lambda x, y, z: 1 + 0 * x)
    p = profile(case, "T", "1", (.5, .4, -5), (.5, .4, 5))                       # through both legs of the bend
    gap = np.isnan(p.values)
    assert gap.sum() == 1 and p.outside == pytest.approx(1 - 2 * (np.sqrt(16 - .25) - np.sqrt(9 - .25)) / 10, abs=2e-3)
    assert np.all(p.values[~gap] == 1) and abs(p.points[gap][0, 2]) < .01
    with pytest.raises(ValueError, match="does not cross"):
        profile(case, "T", "1", (0, .5, 0), (1, .5, 0))
    with pytest.raises(ValueError, match="same point"):
        profile(case, "T", "1", (0, .5, 3.5), (0, .5, 3.5))


@pytest.mark.parametrize("dimensions, unit", [("0 1 -1 0 0 0 0", "m/s"), ("0 2 -2 0 0 0 0", "m²/s²"), ("1 -1 -2 0 0 0 0", "Pa"),
                                              ("0 0 0 1 0 0 0", "K"), ("0 0 -1 0 0 0 0", "1/s"), ("0 0 0 0 0 0 0", ""),
                                              ("1 -3 0 0 0 0 0", "kg/m³"), ("", "")])
def test_units(dimensions, unit):
    from app.ui.explore import _unit
    assert _unit(dimensions) == unit


@pytest.mark.openfoam
@pytest.mark.skipif(not shutil.which("ideasUnvToFoam"), reason="OpenFOAM not sourced")
def test_the_results_tab_draws_another_plane_and_a_profile(tmp_path):
    from streamlit.testing.v1 import AppTest
    from app.agent import shorten_run
    from app.generators import GENERATORS
    from app.live_run import RunJob
    from app.mesh_import import apply_roles, attach, import_unv
    mesh = import_unv(ROOT / "examples/meshes/l_duct.unv")
    a = attach(copy.deepcopy(SIMPLE_FOAM_ANALYSIS), mesh, apply_roles(mesh, {"Entree": "inlet", "Sortie": "outlet", "Parois": "wall"}))
    case = tmp_path / "case"
    GENERATORS["simpleFoam"]().generate(a, case)
    shorten_run(case)
    RunJob(case, tmp_path / "work").start()._thread.join(300)

    def box(kind, label):
        return next(w for w in getattr(at, kind) if w.label.startswith(label))

    def csv():
        from app.postprocess import FoamCase
        c = FoamCase(case)
        ends = [[box("number_input", f"{e} {x}").value for x in "xyz"] for e in ("Start", "End")]
        return ends, profile(c, "U", c.latest_time(), *ends)

    at = AppTest.from_string(f"from pathlib import Path\nfrom app.ui.explore import render_fields\nrender_fields(Path({str(case)!r}))",
                             default_timeout=60).run()
    assert not at.exception and "at z = 10 cm" in at.caption[0].value
    box("checkbox", "Draw a profile").check().run()
    ends, line = csv()
    assert not at.exception and not at.warning and ends[0][2] == ends[1][2] == .1
    inside = line.values[~np.isnan(line.values[:, 0])]
    assert np.linalg.norm(inside[[0, -1]], axis=1) == pytest.approx([0, 0])      # the walls
    box("number_input", "End y").set_value(.05).run()
    box("selectbox", "Plane across").select(1).run()
    assert not at.exception and "at y = " in at.caption[0].value and "not in this plane" in at.caption[0].value
    kept = [list(ends[0]), [ends[1][0], .05, ends[1][2]]]                        # one number typed: the whole line stays
    assert csv()[0] == kept
    box("button", "Put the line back").click().run()
    ends, line = csv()                                                          # now across the plane shown
    assert not at.exception and "not in this plane" not in at.caption[0].value and ends[0][1] == ends[1][1] and line.outside < 1e-6
    box("selectbox", "Field").select("Pressure p").run()
    assert not at.exception and any("divided by the density" in c.value for c in at.caption)
    box("number_input", "Start x").set_value(9.).run()
    box("number_input", "End x").set_value(9.).run()
    assert not at.exception and any("does not cross the mesh" in w.value for w in at.warning)


def test_the_picture_shows_which_part_of_the_line_is_in_the_mesh(monkeypatch):
    from app.postprocess.cut import cut
    from app.ui import explore
    case, figures = _with(_duct(_u_bend, (60, 4, 5)), lambda x, y, z: 1 + 0 * x), []
    monkeypatch.setattr(explore.st, "pyplot", figures.append)

    def draw(plane, *ends):
        try:
            line = profile(case, "T", "1", *ends)
        except ValueError:
            line = None
        explore._picture(case, (plane.polygons, plane.cells), plane, np.ones(case.n_cells), "t", "l", "viridis", ends, line)
        ax = figures[-1].axes[0]
        return ax, {s: [ln.get_xydata() for ln in ax.lines if ln.get_linestyle() == s] for s in ("-", ":")}, \
            [ln.get_xydata() for ln in ax.lines if ln.get_marker() == "o"]

    front = cut(case)                                                           # y = 0.5: the plane of the bend
    ax, lines, dots = draw(front, (.5, front.position, -5), (.5, front.position, 5))
    assert len(lines["-"]) == 2 and len(lines[":"]) == 1                        # both legs solid, the rest dotted
    assert np.sort(np.abs(lines["-"][0][:, 1])) == pytest.approx([np.sqrt(9 - .25), np.sqrt(16 - .25)], abs=.01)
    ax, lines, dots = draw(front, (.5, front.position, -100), (.5, front.position, 100))
    assert not dots and np.ptp(ax.get_ylim()) < 8 * 1.25                        # cut off at the edge of the picture
    ax, lines, dots = draw(front, (.5, 2., 3.5), (.5, -1., 3.5))                # goes through the plane
    assert lines == {"-": [], ":": []} and dots[0][0] == pytest.approx([.5, 3.5])
    ax, lines, dots = draw(front, (.5, .1, -5), (.5, .1, 5))                    # beside it
    assert lines == {"-": [], ":": []} and not dots
    r = types.SimpleNamespace(case=case, flat=None, wedge=False)
    for k, at in ((0, 1.), (1, .5), (2, 3.2)):                                  # the default line lies in one leg
        plane = cut(case, at=(k, at))
        ends = explore._default_line(r, plane, (plane.polygons, plane.cells))
        assert explore._in_plane(case, plane, ends) and profile(case, "T", "1", *ends).outside < .01


def test_the_csv_file_holds_the_whole_vector():
    from app.ui.explore import _csv
    case = _with(_box((5, 4, 4)), lambda x, y, z: np.column_stack([3 * y, 4 * y, 0 * x]))
    p = profile(case, "U", "1", (2.1, 0, .4), (2.1, 1, .4))
    table = pd.read_csv(io.StringIO(_csv(p, "U", "m/s")))
    assert list(table) == ["distance [m]", "x [m]", "y [m]", "z [m]", "Ux [m/s]", "Uy [m/s]", "Uz [m/s]", "|U| [m/s]"]
    assert table["|U| [m/s]"].to_numpy() == pytest.approx(5 * table["y [m]"].to_numpy()) and len(table) == 6


@pytest.mark.parametrize("text, names, rows, skipped", [
    ("z [mm];Speed\n0,5;1,25\n1,0;2,5\n", ["z [mm]", "Speed"], [[.5, 1.25], [1, 2.5]], 0),
    ("# made by hand\n# y U\n0 1\n1 2.5e-1\n", ["y", "U"], [[0, 1], [1, .25]], 0),
    ("0,5 1,25\n0,7 1,5\n", ["column 1", "column 2"], [[.5, 1.25], [.7, 1.5]], 0),
    ("1, 2\n3, 4\n", ["column 1", "column 2"], [[1, 2], [3, 4]], 0),
    ("\ufeffy (cm),\"U\",\n1.5,2,\nmean,3,\n", ["y (cm)", "U"], [[1.5, 2]], 1),
    ("y\tU\n1\t2\n", ["y", "U"], [[1, 2]], 0)])
def test_measurement_files(text, names, rows, skipped):
    table = read_table(text.encode())
    assert list(table) == names and table.values.tolist() == rows and table.attrs["skipped"] == skipped


@pytest.mark.parametrize("data", [b"", b"only words here\nand here", b"1\n2\n3", b"PK\x03\x04\x00\x00"])
def test_a_file_without_a_table_is_refused_with_a_reason(data):
    with pytest.raises(ValueError, match="table|columns|text file"):
        read_table(data)


def test_column_guesses():
    names = ["distance [m]", "y [mm]", "z (cm)", "Ux [m/s]", "|U| [m/s]"]
    assert (guess(names, "z"), guess(names, "|U|"), guess(names, "Ux", "y [mm]")) == ("z (cm)", "|U| [m/s]", "Ux [m/s]")
    assert guess(["a", "b"], "z") == "a" and guess(["a", "b"], "U", "a") == "b"
    assert [metres(n) for n in names[:4]] == [1, .001, .01, 1]


def test_the_difference_to_measurements():
    case = _with(_duct(_u_bend, (60, 4, 10)), lambda x, y, z: 2 * z)
    line = profile(case, "T", "1", (.02, .4, -5), (.02, .4, 5))                  # through both legs: z = -4..-3 and 3..4
    z = np.array([-4.5, -3.99, -3.5, 0., 3.2, 3.6, 3.99])
    c = compare(line, line.values, z + 5, 2 * z + np.array([0, 0, .1, 0, .1, -.4, 0]))
    assert np.isnan(c.simulated).tolist() == [True, True, False, True, False, False, True]      # outside, or in the first half cell
    assert c.simulated[[2, 4, 5]] == pytest.approx(2 * z[[2, 4, 5]], abs=.01)
    assert c.rms == pytest.approx(np.sqrt((.01 + .01 + .16) / 3), abs=.01) and c.mean == pytest.approx(.2 / 3, abs=.01) and c.worst == 5
    assert compare(line, line.values, np.array([5.]), np.array([1.])) is None


def test_measurements_on_the_page(monkeypatch):
    """A file in millimetres from the wall, with values divided by a reference speed."""
    from streamlit.testing.v1 import AppTest
    y = np.linspace(.1, .9, 9)
    file = types.SimpleNamespace(file_id="a", getvalue=lambda: ("d [mm];U/U0\n" + "".join(f"{1000 * v:g};{4 * v * (1 - v):g}\n" for v in y)).encode())
    monkeypatch.setattr("streamlit.file_uploader", lambda *a, **k: file)

    def page():
        import numpy as np
        from app.postprocess.line import profile
        from app.ui.explore import _profile
        from tests_extended.test_line import _box, _with
        case = _with(_box((3, 40, 3)), lambda x, y, z: np.column_stack([10 * 4 * y * (1 - y), 0 * y, 0 * y]))
        ends = (2.1, 0., .4), (2.1, 1., .4)
        _profile(profile(case, "U", "1", *ends), "U", None, "1", "Speed |U| [m/s]", "m/s", ends, lambda n: n)

    at = AppTest.from_function(page, default_timeout=60).run()
    assert not at.exception and at.number_input[0].value == .001 and at.selectbox[0].value == "d [mm]"
    at.number_input[2].set_value(10.).run()                                      # U0
    assert not at.exception and "9 of 9 measured points compared" in at.markdown[0].value and not at.warning
    assert float(at.markdown[0].value.split("RMS): **")[1].split()[0]) < .02
    at.number_input[0].set_value(1.).run()                                       # metres: far outside the line
    assert any("None of the 9 measured points" in w.value and "length unit" in w.value for w in at.warning)


def test_the_app_hides_the_browser_message_on_number_boxes():
    from pathlib import Path
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(Path(__file__).parents[1] / "app" / "main.py"), default_timeout=60).run()
    assert not at.exception and any("cfdNumberBoxes" in str(e.proto) for e in at.get("html"))
