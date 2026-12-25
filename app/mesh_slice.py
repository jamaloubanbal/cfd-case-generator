"""
An imported mesh that is a thin slice around an axis (one cell thick, for an axisymmetric flow).

OpenFOAM has its own patch type for the two flat sides of such a slice, ``wedge``.  With ``symmetry`` the
steady solver hardly changes the thin cells next to the axis: it adds the largest component of a boundary's
coefficient to every velocity component (fvMatrix::relax).  The built-in pipe, imported with ``symmetry``
sides, kept its starting speed on the axis (1.006 m/s instead of 1.17), with small residuals.  ``wedge``
needs each side in a patch of its own, and both at the same angle to a coordinate plane.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from app.postprocess import FoamCase

_THINNEST, _WIDEST = 0.05, 20.0                   # angle of the slice, degrees (0: a plane 2-D mesh)
_SAME = 1e-5                                      # normals of one flat side may differ by this much


def _flat(n: np.ndarray) -> bool:
    return bool(len(n)) and bool((np.linalg.norm(n - n[0], axis=1) < _SAME).all())


def prepare_slice(case_dir: Path) -> tuple[tuple[str, ...], str | None]:
    """Find the two flat sides of a slice; split them into two patches and turn the slice onto a coordinate
    plane where that is needed.  Returns the names of the two patches (none: not a slice) and a note."""
    case, sides = FoamCase(case_dir), []
    for name, b in case.boundary.items():
        area = case.face_areas[case.patch_faces(name)]
        if not len(area) or len(area) not in (case.n_cells, 2 * case.n_cells):
            continue
        n = area / np.linalg.norm(area, axis=1, keepdims=True)
        first = n @ n[0] > 0
        if len(n) == case.n_cells and _flat(n):
            sides.append((name, None, n[0]))
        elif first.sum() == case.n_cells and _flat(n[first]) and _flat(n[~first]):
            sides += [(name, first, n[0]), (name, first, n[~first][0])]
    if len(sides) != 2:
        return (), None
    (name, first, n1), (_, _, n2) = sides
    axis = np.cross(n1, n2)
    angle = np.degrees(np.arctan2(np.linalg.norm(axis), -(n1 @ n2)))
    if not _THINNEST < angle < _WIDEST:
        return (), None
    axis, middle = axis / np.linalg.norm(axis), (n1 - n2) / np.linalg.norm(n1 - n2)
    turned = np.zeros(3)
    turned[np.abs(middle).argmax()] = np.sign(middle[np.abs(middle).argmax()])
    if np.abs(axis).max() < 1 - 1e-6:             # an oblique axis: OpenFOAM's wedge cannot take it
        return (), ("The mesh is a thin slice around an axis that is not along x, y or z. The flow next to the axis may "
                    "come out wrong: turn the mesh in SALOME so that its axis is along x, y or z.")
    notes, mesh = [], Path(case_dir) / "constant" / "polyMesh"
    if np.linalg.norm(middle - turned) > 1e-6:
        turn = float(np.arctan2(np.cross(middle, turned) @ axis, middle @ turned))
        _turn(mesh / "points", case.points, axis, _on_axis(case, sides), turn)
        notes.append(f"turned by {abs(np.degrees(turn)):.3g}° around its axis, so that its middle lies on a coordinate plane")
    names = tuple(s[0] for s in sides)
    if first is not None:
        names = (f"{name}_1", f"{name}_2")
        _split(mesh, name, names, case.patch_faces(name).start, first)
        notes.append(f"its two flat sides, one group '{name}' in the file, are now '{names[0]}' and '{names[1]}'")
    return names, ("The mesh is a thin slice around an axis: an axisymmetric case." + (
        " For OpenFOAM: " + "; ".join(notes) + "." if notes else ""))


def _on_axis(case: FoamCase, sides) -> np.ndarray:
    """A point of the line where the planes of the two sides meet."""
    centre = []
    for name, first, n in sides:
        faces = case.patch_faces(name)
        area = case.face_areas[faces]
        centre.append(case.face_centres[faces][(area @ n > 0).argmax()] @ n)
    n1, n2 = sides[0][2], sides[1][2]
    return np.linalg.lstsq(np.array([n1, n2]), np.array(centre), rcond=None)[0]


def _turn(file: Path, points: np.ndarray, axis: np.ndarray, origin: np.ndarray, angle: float) -> None:
    p = points - origin
    p = (p * np.cos(angle) + np.cross(axis, p) * np.sin(angle)
         + np.outer(p @ axis, axis) * (1 - np.cos(angle))) + origin
    text = file.read_text()
    head = text[:re.search(r"\n\s*\d+\s*\(", text).start()]
    file.write_text(head + f"\n{len(p)}\n(\n" + "\n".join("(%.12g %.12g %.12g)" % tuple(q) for q in p) + "\n)\n")


def _split(mesh: Path, name: str, names: tuple[str, str], start: int, first: np.ndarray) -> None:
    """Put the faces of one side before those of the other, and make each side a patch."""
    order = np.concatenate([np.nonzero(first)[0], np.nonzero(~first)[0]])
    for file in (mesh / "faces", mesh / "owner"):
        lines = file.read_text().split("\n")
        at = next(i for i, line in enumerate(lines) if line.strip() == "(") + 1 + start
        block = lines[at:at + len(order)]
        lines[at:at + len(order)] = [block[i] for i in order]
        file.write_text("\n".join(lines))
    for zones in mesh.glob("*Zones"):             # they number the old faces, and nothing uses them
        zones.unlink()
    boundary = mesh / "boundary"
    text, half = boundary.read_text(), len(order) // 2
    entry = re.search(rf"\n(\s*){re.escape(name)}\s*\{{[^}}]*\}}", text)
    parts = "".join(f"\n{entry[1]}{n}\n    {{\n        type            patch;\n        nFaces          {half};\n"
                    f"        startFace       {start + k * half};\n    }}" for k, n in enumerate(names))
    text = text[:entry.start()] + parts + text[entry.end():]
    count = re.search(r"\n\s*(\d+)\s*\(", text)
    boundary.write_text(text[:count.start(1)] + str(int(count[1]) + 1) + text[count.end(1):])
