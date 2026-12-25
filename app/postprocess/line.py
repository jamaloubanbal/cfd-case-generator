"""
Values along a straight line through a mesh (a profile).

Every cell the line crosses gives one point, in the middle of the part of the line inside that cell, so the
spacing of the points is that of the mesh.  The value there is the cell's value plus its gradient (least squares
over the neighbouring cells and boundary faces) times the distance to the cell centre, kept between the values
around it.  Where the line meets a boundary, the boundary value is added (zero speed on a wall).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .foam import FoamCase

_NO_VALUE = ("empty", "wedge", "symmetry", "symmetryPlane", "cyclic", "cyclicAMI", "processor")


@dataclass
class Profile:
    distance: np.ndarray                   # from the start of the line [m]
    points: np.ndarray                     # (n, 3) [m]
    values: np.ndarray                     # (n,) or (n, 3); a row of NaN where the line leaves the mesh
    in_cell: np.ndarray                    # True for the points in a cell, False for boundary values and NaN rows
    outside: float                         # part of the line that lies outside the mesh, 0..1
    inside: list[tuple[float, float]]      # the parts in the mesh: distances from the start [m]


def _reach(case: FoamCase, a: np.ndarray, d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each cell, where the line a + s d (s in 0..1) enters and leaves it; enters > leaves: not crossed."""
    centre, area = case.face_geometry
    size = np.ptp(case.points, axis=0).max()
    norm = np.maximum(np.linalg.norm(area, axis=1), 1e-300)
    n = area / norm[:, None]
    ahead, rate = ((centre - a) * n).sum(1), n @ d          # inside the owner: s * rate <= ahead
    along = np.abs(rate) < 1e-9 * np.linalg.norm(d)         # the line runs parallel to the face
    s = np.divide(ahead, rate, out=np.zeros_like(rate), where=~along)
    enter, leave = np.zeros(case.n_cells), np.ones(case.n_cells)
    nb = len(case.neighbour)
    for cells, sign, k in ((case.owner, 1, slice(None)), (case.neighbour, -1, slice(nb))):
        r, p = sign * rate[k], along[k]
        out, into = ~p & (r > 0), ~p & (r < 0)
        np.minimum.at(leave, cells[out], s[k][out])
        np.maximum.at(enter, cells[into], s[k][into])
        leave[cells[p & (sign * ahead[k] < -1e-7 * size)]] = -1.0
    return enter, leave


def _boundary_hits(case: FoamCase, a: np.ndarray, d: np.ndarray) -> np.ndarray:
    """Where (s in 0..1) the line a + s d goes through the boundary: its faces are cut in triangles."""
    corner, after, first = case.corners
    start = len(case.neighbour)
    if start == len(first):
        return np.zeros(0)
    k = slice(first[start], None)
    size = np.diff(np.append(first[start:], len(corner)))
    p0 = np.repeat(case.face_geometry[0][start:], size, axis=0)
    e1, e2 = case.points[corner[k]] - p0, case.points[after[k]] - p0
    h = np.cross(d, e2)
    det = (e1 * h).sum(1)
    ok = np.abs(det) > 1e-12 * np.linalg.norm(e1, axis=1) * np.linalg.norm(h, axis=1)
    f = np.divide(1.0, det, out=np.zeros_like(det), where=ok)
    t = a - p0
    q = np.cross(t, e1)
    u, w = f * (t * h).sum(1), f * (q @ d)
    return (f * (e2 * q).sum(1))[ok & (u >= -1e-9) & (w >= -1e-9) & (u + w <= 1 + 1e-9)]


def profile(case: FoamCase, name: str, time: str, start, end, values: np.ndarray | None = None) -> Profile:
    """The field *name* at *time* from *start* to *end*.  *values*: its cell values, if already read."""
    a, d = np.asarray(start, float), np.asarray(end, float) - np.asarray(start, float)
    length = float(np.linalg.norm(d))
    if length < 1e-9 * np.ptp(case.points, axis=0).max():
        raise ValueError("The start and the end of the line are the same point.")
    enter, leave = _reach(case, a, d)
    found = np.nonzero(leave - enter > 1e-9)[0]
    parts, reached = [], 0.0                                # (cell, from, to), without the cells already covered:
    for c in found[np.lexsort((leave[found], enter[found]))]:    # along a face, the line is in two cells at once
        lo = max(enter[c], reached)
        if leave[c] - lo > 0.01 * (leave[c] - enter[c]):
            parts.append((c, lo, leave[c]))
            reached = leave[c]
    if not parts:
        raise ValueError("The line does not cross the mesh.")

    v = case.field(name, time) if values is None else values
    v = np.asarray(v, float)
    if len(v) != case.n_cells:
        raise ValueError(f"{name} has no value per cell.")
    face_centre = case.face_geometry[0]
    nb = len(case.neighbour)
    cells = np.array([p[0] for p in parts])
    near = np.nonzero(np.isin(case.owner, cells) | np.isin(np.append(case.neighbour, np.full(len(case.owner) - nb, -1)), cells))[0]
    faces_of: dict[int, list[int]] = {int(c): [] for c in cells}
    for f in near:
        for c in (case.owner[f], case.neighbour[f] if f < nb else -1):
            if int(c) in faces_of:
                faces_of[int(c)].append(int(f))
    patch_of = [(b["startFace"], b["startFace"] + b["nFaces"], n) for n, b in case.boundary.items()
                if b["type"] not in _NO_VALUE]
    patches: dict[str, np.ndarray] = {}

    def on_boundary(f: int):
        for first, stop, patch in patch_of:
            if first <= f < stop:
                if patch not in patches:
                    patches[patch] = np.asarray(case.patch_field(name, time, patch), float)
                return patches[patch][f - first]
        return None

    centres = case.centroids
    rows: list[tuple[float, np.ndarray, bool]] = []         # distance, value, in a cell

    def boundary_point(c: int, s: float) -> None:
        """Add the boundary value if the line leaves the mesh here, through a face of cell *c*."""
        x = a + s * d
        for f in faces_of[c]:
            if f >= nb and abs((face_centre[f] - x) @ case.face_geometry[1][f]) \
                    <= 1e-6 * length * np.linalg.norm(case.face_geometry[1][f]):
                w = on_boundary(f)
                if w is not None:
                    rows.append((s, w, False))
                    return

    hits = _boundary_hits(case, a, d)
    outside, last, inside = 0.0, None, []
    for i, (c, lo, hi) in enumerate(parts):
        c = int(c)
        gap = lo - (last[2] if last else 0.0)
        # irregular cells (snappyHexMesh) also leave small gaps: the line left the mesh only if it met the boundary
        near_end = 0.1 * min(hi - lo, last[2] - last[1]) if last else 0.0
        left = last is not None and gap > 1e-6 and bool(np.any((hits > last[2] - near_end) & (hits < lo + near_end)))
        if left:
            boundary_point(int(last[0]), last[2])
            rows.append(((lo + last[2]) / 2, np.full(np.shape(v)[1:], np.nan), False))
        if left or last is None:
            outside += gap
            inside.append((lo * length, hi * length))
            boundary_point(c, lo)
        inside[-1] = inside[-1][0], hi * length
        s, dx, dv = (lo + hi) / 2, [], []
        for f in faces_of[c]:
            if f < nb:
                other = case.neighbour[f] if case.owner[f] == c else case.owner[f]
                dx.append(centres[other] - centres[c])
                dv.append(v[other] - v[c])
            else:
                w = on_boundary(f)
                if w is not None:
                    dx.append(face_centre[f] - centres[c])
                    dv.append(w - v[c])
        value = v[c]
        if dx:
            weight = 1 / np.linalg.norm(dx, axis=1)
            dv = np.array(dv)
            gradient = np.linalg.lstsq(np.array(dx) * weight[:, None], (dv.T * weight).T, rcond=1e-6)[0]
            step = (a + s * d - centres[c]) @ gradient
            value = v[c] + np.clip(step, np.minimum(dv.min(0), 0), np.maximum(dv.max(0), 0))
        rows.append((s, value, True))
        last = parts[i]
    boundary_point(int(last[0]), last[2])
    outside += 1 - last[2]
    s = np.array([r[0] for r in rows])
    return Profile(s * length, a + s[:, None] * d, np.array([r[1] for r in rows]), np.array([r[2] for r in rows]),
                   float(max(0.0, outside)), inside)
