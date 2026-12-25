"""Backflow along a wall, and the note about it in the review."""

from types import SimpleNamespace

import numpy as np
import pytest

from app.postprocess.foam import FoamCase
from app.postprocess.separation import separated_share
from app.review import Review, _check_separation

NX, NY = 20, 10


def _channel(tmp_path, shear=0.0):
    """A 2-D channel mesh of NX × NY cells (x along the walls); *shear* slants its cells."""
    pts = [(x + shear * y, y, z) for z in (0, 1) for y in range(NY + 1) for x in range(NX + 1)]
    layer = (NX + 1) * (NY + 1)

    def p(i, j, k=0):
        return k * layer + j * (NX + 1) + i

    def c(i, j):
        return j * NX + i
    inner, sides = [], {"bottom": [], "top": [], "ends": [], "flat": []}
    for j in range(NY):
        for i in range(NX):
            east = [p(i + 1, j), p(i + 1, j + 1), p(i + 1, j + 1, 1), p(i + 1, j, 1)]
            north = [p(i, j + 1), p(i, j + 1, 1), p(i + 1, j + 1, 1), p(i + 1, j + 1)]
            (inner if i < NX - 1 else sides["ends"]).append((east, c(i, j), c(i + 1, j) if i < NX - 1 else None))
            (inner if j < NY - 1 else sides["top"]).append((north, c(i, j), c(i, j + 1) if j < NY - 1 else None))
            if i == 0:
                sides["ends"].append(([p(0, j), p(0, j, 1), p(0, j + 1, 1), p(0, j + 1)], c(0, j), None))
            if j == 0:
                sides["bottom"].append(([p(i, 0), p(i + 1, 0), p(i + 1, 0, 1), p(i, 0, 1)], c(i, 0), None))
            sides["flat"] += [([p(i, j), p(i, j + 1), p(i + 1, j + 1), p(i + 1, j)], c(i, j), None),
                              ([p(i, j, 1), p(i + 1, j, 1), p(i + 1, j + 1, 1), p(i, j + 1, 1)], c(i, j), None)]
    faces, mesh = inner + sum(sides.values(), []), tmp_path / "constant/polyMesh"
    mesh.mkdir(parents=True)

    def write(name, rows):
        (mesh / name).write_text(f"FoamFile\n{{\n    object {name};\n}}\n{len(rows)}\n(\n" + "\n".join(rows) + "\n)\n")
    write("points", ["(%g %g %g)" % q for q in pts])
    write("faces", [f"{len(f)}({' '.join(map(str, f))})" for f, _, _ in faces])
    write("owner", [str(o) for _, o, _ in faces])
    write("neighbour", [str(n) for _, _, n in inner])
    start, rows = len(inner), []
    for name, f in sides.items():
        kind = "wall" if name in ("bottom", "top") else "patch"
        rows.append(f"{name}\n{{\n type {kind};\n nFaces {len(f)};\n startFace {start};\n}}")
        start += len(f)
    write("boundary", rows)
    return FoamCase(tmp_path)


def _flow(backwards=slice(0, 0)):
    """Along +x, slower at the walls; backwards in the two lowest rows of cells of some columns."""
    U = np.zeros((NY, NX, 3))
    U[..., 0] = np.sin(np.pi * (np.arange(NY) + 0.5) / NY)[:, None]
    U[:2, backwards, 0] = -0.1
    return U.reshape(-1, 3)


@pytest.mark.parametrize("shear", [0.0, 0.3])
def test_the_share_of_the_wall_with_backflow(tmp_path, shear):
    case = _channel(tmp_path, shear)
    assert separated_share(case, _flow(), ["bottom", "top"]) == 0
    U = _flow(slice(5, 11))                                           # 6 of 20 columns, on one wall of two
    assert separated_share(case, U, ["bottom", "top"]) == pytest.approx(6 / 40)
    assert separated_share(case, U, ["top"]) == 0
    assert separated_share(case, -U, ["bottom"]) == pytest.approx(6 / 20)          # no global direction needed


def test_a_flow_that_turns_sideways_at_the_wall_is_not_separated(tmp_path):
    U = _flow()
    U[:NX, 2] = 5 * U[:NX, 0]                                         # the swirl of a bend
    assert separated_share(_channel(tmp_path), U, ["bottom", "top"]) == 0


@pytest.mark.parametrize("model, y_plus, backwards, noted", [
    ("kOmegaSST", 40, slice(5, 11), True), ("kOmegaSST", 1, slice(5, 11), False),
    ("kEpsilon", 40, slice(5, 11), False), ("kOmegaSST", 40, slice(0, 0), False)])
def test_the_note_needs_the_model_the_mesh_and_a_separation(tmp_path, model, y_plus, backwards, noted):
    case, r = _channel(tmp_path), Review(tmp_path)
    r.facts["y_plus"] = {"mean": y_plus}
    seen = SimpleNamespace(**{k: getattr(case, k) for k in ("boundary", "owner", "neighbour", "n_cells", "centroids", "face_geometry")},
                           patch_faces=case.patch_faces, field=lambda name, t: _flow(backwards))
    _check_separation(r, seen, "100", {"turb_model": model}, tmp_path)
    assert [c.name for c in r.checks] == (["Separation"] if noted else [])
    assert r.verdict == "trustworthy"                                 # a note, not a warning
