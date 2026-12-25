"""The plane cut that shows a 3-D mesh in the Setup drawing and in the live flow view."""

import copy
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from app.geometry_view import Boundary, _ends, _imported, png
from app.postprocess import FoamCase
from app.postprocess.cut import cut, flat_axis
from tests.fixtures import SIMPLE_FOAM_ANALYSIS

ROOT = Path(__file__).resolve().parent.parent


def _duct(shape, n=(12, 4, 4)):
    """A square duct of n cells: *shape* maps (s along it, a and b across, all 0..1) to x, y, z.  Openings: s = 0, 1."""
    N = [k + 1 for k in n]
    pid = np.arange(np.prod(N)).reshape(N)
    cid = np.arange(np.prod(n)).reshape(n)
    points = np.array([shape(i / n[0], j / n[1], k / n[2]) for i in range(N[0]) for j in range(N[1]) for k in range(N[2])], float)
    inner, outer = [], {"in": [], "out": [], "walls": []}
    for ax in range(3):
        for idx in np.ndindex(*[n[a] + (a == ax) for a in range(3)]):
            u, v = np.eye(3, dtype=int)[[a for a in range(3) if a != ax]]
            face = np.array([pid[tuple(idx + d)] for d in (0 * u, u, u + v, v)])
            lo = cid[tuple(np.array(idx) - np.eye(3, dtype=int)[ax])] if idx[ax] else None
            hi = cid[idx] if idx[ax] < n[ax] else None
            if lo is not None and hi is not None:
                inner.append((face, lo, hi))
            else:
                outer["walls" if ax else "in" if lo is None else "out"].append((face, lo if hi is None else hi))
    faces, owner, boundary = [f for f, _, _ in inner], [o for _, o, _ in inner], {}
    for name, group in outer.items():
        boundary[name] = {"type": "wall" if name == "walls" else "patch", "startFace": len(faces), "nFaces": len(group)}
        faces += [f for f, _ in group]
        owner += [o for _, o in group]
    middle = {c: np.array([shape(*((np.array(i) + .5) / n))]) for i, c in np.ndenumerate(cid)}      # face normals point out of the owner
    faces = [f if np.cross(points[f[2]] - points[f[0]], points[f[3]] - points[f[1]]) @ (points[f].mean(0) - middle[o][0]) > 0
             else f[::-1] for f, o in zip(faces, owner)]
    case = FoamCase(".")                                          # nothing is read: the mesh is given here
    case.__dict__.update(points=points, faces=faces, owner=np.array(owner), neighbour=np.array([h for _, _, h in inner], dtype=int),
                         boundary=boundary, n_cells=cid.size)
    return case


def _u_bend(s, a, b):                                         # half a turn in the x-z plane, radius 3 to 4, 1 m wide
    t = np.pi * s
    return (3 + b) * np.sin(t), a, -(3 + b) * np.cos(t)


def _area(polygons):
    return sum(abs(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - p[:, 1] * np.roll(p[:, 0], -1))) / 2 for p in polygons)


def test_a_bend_is_cut_in_its_own_plane():
    case = _duct(_u_bend, (60, 4, 5))
    c = cut(case)
    assert c.normal == 1 and c.position == pytest.approx(.5) and c.axes == (0, 2)
    assert len(c.polygons) == len(c.cells) == 60 * 5
    assert _area(c.polygons) == pytest.approx(np.pi / 2 * (4 ** 2 - 3 ** 2), rel=2e-3)
    assert {n: len(e) for n, e in c.edges.items()} == {"in": 5, "out": 5, "walls": 120}
    assert "y = 50 cm: x to the right, z upwards" in c.text


def test_the_values_belong_to_the_cells_drawn():
    case = _duct(lambda s, a, b: (10 * s, a, b), (10, 4, 4))
    c = cut(case)
    for p, cell in zip(c.polygons, c.cells):
        assert int(p[:, 0].mean()) == np.unravel_index(cell, (10, 4, 4))[0]


@pytest.mark.parametrize("shape, normal", [
    (lambda s, a, b: (10 * s, a, b), 2), (lambda s, a, b: (a, b, 10 * s), 1), (lambda s, a, b: (a, 10 * s, b), 2),
    (lambda s, a, b: (10 * s, a, 3 * b), 1)])
def test_straight_ducts_are_seen_from_the_side(shape, normal):
    c = cut(_duct(shape))
    assert c.normal == normal and set(c.edges) == {"in", "out", "walls"}


def test_a_mesh_that_is_one_cell_thick():
    assert flat_axis(_duct(_u_bend)) is None
    case = _duct(lambda s, a, b: (10 * s, 30 * a, b), (12, 1, 4))      # thicker than long: still the flat direction
    assert flat_axis(case) == 1 and cut(case).normal == 1


def test_empty_sides_that_do_not_face_z_are_not_drawn_as_lines():
    from app.postprocess.render import front_polygons
    case = _duct(lambda s, a, b: (10 * s, a, b), (12, 1, 4))
    case.boundary["walls"]["type"] = "empty"
    with pytest.raises(ValueError):                                     # the caller then cuts it
        front_polygons(case)
    assert _area(cut(case).polygons) == pytest.approx(10)


def test_a_developed_inlet_counts_as_an_opening():
    case = _duct(lambda s, a, b: (10 * s, 5 * a, 5 * b + 20 * s * (1 - s)))
    case.boundary["in"]["type"] = case.boundary["out"]["type"] = "mappedPatch"
    assert {"in", "out"} <= set(cut(case).edges)


def test_the_plane_goes_through_the_openings_when_they_are_not_in_the_middle():
    c = cut(_duct(lambda s, a, b: (10 * s, 5 * a, 5 * b + 20 * s * (1 - s))))        # arches over the middle plane
    assert {"in", "out"} <= set(c.edges)


def test_names_go_outside_the_openings_and_along_the_wall(monkeypatch):
    case = _duct(_u_bend, (60, 4, 5))
    monkeypatch.setattr("app.postprocess.foam.FoamCase", lambda path: case)
    patch = lambda name, normal: SimpleNamespace(name=name, normal=normal)      # noqa: E731
    mesh = SimpleNamespace(poly_mesh=Path("a/b/c"), patches=[patch("in", (-1, 0, 0)), patch("out", (-1, 0, 0)), patch("walls", (0, 0, 0))])
    d = _imported(mesh, {"in": "inlet", "out": "outlet", "walls": "wall"}, SIMPLE_FOAM_ANALYSIS)
    b = {x.name: x for x in d.boundaries}
    assert b["in"].velocity[0] > 0 and b["in"].outward == (-1, 0) and b["walls"].outward is None
    assert "Cut through the mesh" in d.caption and png(d)[0][:4] == b"\x89PNG"
    slanted = np.array([[0, 0], [1, 1], [np.nan] * 2, [1, 1], [2, 2]], float)
    assert np.ptp(_ends(Boundary("x", "inlet", slanted)), axis=0) == pytest.approx([2, 2])


@pytest.mark.openfoam
@pytest.mark.skipif(not shutil.which("ideasUnvToFoam"), reason="OpenFOAM not sourced")
def test_the_flow_of_a_3d_run_is_kept_on_the_cut(tmp_path):
    from app.generators import GENERATORS
    from app.live_run import RunJob
    from app.mesh_import import apply_roles, attach, import_unv
    from app.ui.live_flow import _figure, _values
    mesh = import_unv(ROOT / "examples/meshes/l_duct.unv")
    a = attach(copy.deepcopy(SIMPLE_FOAM_ANALYSIS), mesh, apply_roles(mesh, {"Entree": "inlet", "Sortie": "outlet", "Parois": "wall"}))
    GENERATORS["simpleFoam"]().generate(a, tmp_path / "case")
    job = RunJob(tmp_path / "case", tmp_path / "work").start()
    job._thread.join(300)
    (polygons, index), frames, note = job.flow()
    assert "Cut through the mesh at z" in note and frames and len(polygons) == len(index) == len(job.flow_cut.cells) < mesh.n_cells
    assert frames[-1].fields["U"].shape == (len(polygons), 3) and np.linalg.norm(frames[-1].fields["U"], axis=1).max() > 0
    assert _figure((polygons, index), _values(frames[-1], "Speed |U|"), "viridis", 0, 1, "t", "l")
    assert _results_picture(tmp_path / "case") == (1, "Cut through the mesh at z = 10 cm: x to the right, y upwards.")


@pytest.mark.openfoam
@pytest.mark.skipif(not (shutil.which("ideasUnvToFoam") and shutil.which("mpirun")), reason="OpenFOAM or MPI not found")
def test_the_flow_of_a_parallel_run_shows_before_its_parts_are_joined(tmp_path):
    from app.agent import shorten_run
    from app.generators import GENERATORS
    from app.live_run import RunJob
    from app.mesh_import import apply_roles, attach, import_unv
    from app.postprocess import FoamCase
    from app.postprocess.foam import DecomposedCase
    mesh = import_unv(ROOT / "examples/meshes/l_duct.unv")
    a = {**copy.deepcopy(SIMPLE_FOAM_ANALYSIS), "n_cores": 2}
    a = attach(a, mesh, apply_roles(mesh, {"Entree": "inlet", "Sortie": "outlet", "Parois": "wall"}))
    case = tmp_path / "case"
    GENERATORS["simpleFoam"]().generate(a, case)
    shorten_run(case)
    job = RunJob(case, tmp_path / "work")
    job._seen = set()
    for command in (["decomposePar"], ["mpirun", "-np", "2", "simpleFoam", "-parallel"]):
        job._capture_frames()
        assert job.flow()[1] == []                                  # nothing written yet
        subprocess.run([*command], cwd=case, check=True, capture_output=True, timeout=200)
    job._capture_frames()
    frames, last = job.flow()[1], DecomposedCase(case).latest_time()
    assert FoamCase(case).times() == ["0"] and frames and frames[-1].time == float(last)
    parts = {f: DecomposedCase(case).field(f, last) for f in ("U", "p", "k")}
    u = case / "processor1" / last / "U"
    text = u.read_text()
    u.write_text(text[:len(text) // 2])                             # one core is still writing
    job._seen, n = set(), len(frames)
    job._capture_frames()
    assert last not in job._seen
    u.write_text(text)
    subprocess.run(["reconstructPar"], cwd=case, check=True, capture_output=True, timeout=200)
    for f, v in parts.items():
        np.testing.assert_allclose(v, FoamCase(case).field(f, last), rtol=1e-6)
    job._seen = {f"{fr.time:g}" for fr in frames}
    job._capture_frames()
    assert len(job.flow()[1]) >= n and not {last} - job._seen       # the joined result is not shown twice


def _results_picture(case_dir):
    """(pictures, caption) that the Results tab shows for a finished case."""
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_string(f"from pathlib import Path\nfrom app.ui.explore import render_fields\nrender_fields(Path({str(case_dir)!r}))",
                             default_timeout=60).run()
    assert not at.exception
    return len([e for e in at.main if e.type in ("imgs", "image", "image_list")]), at.caption[0].value


@pytest.mark.openfoam
@pytest.mark.skipif(not shutil.which("snappyHexMesh"), reason="OpenFOAM not sourced")
def test_an_stl_run_is_cut_in_its_final_mesh(tmp_path):
    from app.generators import GENERATORS
    from app.live_run import RunJob
    from app.postprocess import FoamCase
    from tests.test_openfoam_integration import _STL_ANALYSIS_BASE, _shorten_run
    GENERATORS["simpleFoam"]().generate(copy.deepcopy(_STL_ANALYSIS_BASE), tmp_path / "case")
    _shorten_run(tmp_path / "case")
    job = RunJob(tmp_path / "case", tmp_path / "work").start()
    job._thread.join(400)
    case = FoamCase(tmp_path / "case")
    c, (mesh, frames, _) = cut(case), job.flow()
    assert np.array_equal(job.flow_cut.cells, c.cells) and frames and len(frames[-1].fields["U"]) == len(mesh[0])
    outer = c.polygons and _area([np.array([[0, 0], [1, 0], [1, 1], [0, 1]]) * np.ptp(case.points[:, list(c.axes)], axis=0)])
    assert 0 < _area(c.polygons) < .999 * outer                     # the body is a hole in the picture
