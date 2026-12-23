"""The geometry drawing shows what goes into the case: same sizes, same boundaries, for every geometry."""

import copy
import struct

import numpy as np
import pytest

from app.generators import GENERATORS
from app.generators.base import GEOMETRY_PATCHES
from app.geometry_view import GEOMETRY_LABELS, drawing, length, png, stl_triangles
from tests.fixtures import SIMPLE_FOAM_ANALYSIS

SOLVER = {"cavity": "buoyantSimpleFoam", "plume": "buoyantSimpleFoam", "dambreak": "interFoam"}
BLOCK = [g for g in GEOMETRY_PATCHES if g not in ("imported_mesh", "stl_import", "shapes_2d")]


def _analysis(geometry, **params):
    a = copy.deepcopy(SIMPLE_FOAM_ANALYSIS)
    a.update(geometry_type=geometry, solver=SOLVER.get(geometry, "simpleFoam"), geometry_params=params)
    return a


def _area(p):
    x, y = p[:, 0], p[:, 1]
    return abs(np.sum(x * np.roll(y, -1) - y * np.roll(x, -1))) / 2


@pytest.mark.parametrize("geometry", BLOCK)
def test_every_boundary_of_the_case_is_drawn(geometry):
    d = drawing(_analysis(geometry))
    expected = {p["name"] for p in GEOMETRY_PATCHES[geometry] if p["of_type"] not in ("empty", "wedge")}
    assert expected <= {b.name for b in d.boundaries} <= expected | {"axis"}
    assert png(d)[0].startswith(b"\x89PNG")


def test_every_geometry_has_a_label():
    assert set(GEOMETRY_PATCHES) == set(GEOMETRY_LABELS)


def test_cylinder_has_the_requested_radius_and_the_fluid_leaves_it_out():
    d = drawing(_analysis("cylinder", cylinder_radius=0.02))
    body, = d.bodies
    assert body.size == pytest.approx([0.04, 0.04], rel=0.01)
    x0, y0, x1, y1 = d.box
    assert sum(map(_area, d.fluid)) == pytest.approx((x1 - x0) * (y1 - y0) - np.pi * 0.02**2, rel=1e-3)


def test_backstep_and_t_junction_outlines():
    d = drawing(_analysis("backstep", channel_height=0.04, step_height=0.01))
    inlet = next(b for b in d.boundaries if b.name == "inlet")
    assert inlet.size == pytest.approx([0, 0.03])
    d = drawing(_analysis("t_junction", branch_width=0.05))
    down = next(b for b in d.boundaries if b.name == "inlet2")
    assert down.size == pytest.approx([0.05, 0]) and down.velocity[0] == 0 and down.velocity[1] < 0


def test_water_column_is_the_one_in_the_case():
    a = _analysis("dambreak")
    ctx = GENERATORS["interFoam"]()._build_context(a)
    assert drawing(a).water == (ctx["x_water"], ctx["y_water"])


def test_obstacles_from_a_description():
    a = _analysis("shapes_2d")
    a["shapes"] = {"length": 5, "height": 2, "obstacles": [
        {"shape": "rectangle", "center": [1, 1], "width": 0.2, "height": 0.2, "angle_deg": 45},
        {"shape": "circle", "center": [3, 1], "radius": 0.15}]}
    square, circle = drawing(a).bodies
    assert square.size == pytest.approx([0.2 * 2**0.5] * 2) and circle.size == pytest.approx([0.3, 0.3], rel=1e-3)


def _tetra_stl(binary):
    p = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
    tri = [(p[a], p[b], p[c]) for a, b, c in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))]
    if binary:
        return b" " * 80 + struct.pack("<I", 4) + b"".join(struct.pack("<12fH", 0, 0, 0, *sum(t, ()), 0) for t in tri)
    return ("solid t\n" + "".join("facet normal 0 0 0\nouter loop\n" + "".join("vertex %g %g %g\n" % v for v in t)
                                  + "endloop\nendfacet\n" for t in tri) + "endsolid t\n").encode()


@pytest.mark.parametrize("binary", [True, False])
def test_stl_side_view(binary):
    data = _tetra_stl(binary)
    assert stl_triangles(data).shape == (4, 3, 3)
    a = _analysis("stl_import")
    a.update(_stl_bytes=data, _stl_name="t", _stl_bbox=(0, 1, 0, 1, 0, 1))
    d = drawing(a)
    assert len(d.solid) == 4 and d.box[0] < 0 and d.box[2] > 1


def test_nothing_to_draw_without_the_file():
    assert drawing(_analysis("stl_import")) is None and drawing(_analysis("imported_mesh")) is None


def test_lengths_are_readable():
    assert [length(v) for v in (2.5, 0.025, 0.0025)] == ["2.5 m", "2.5 cm", "2.5 mm"]
