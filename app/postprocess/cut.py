"""
A plane cut through a 3-D mesh, so that it can be shown like a 2-D one.

The plane is perpendicular to x, y or z.  It is chosen to pass through as many inlets and outlets as possible: for a
pipe with a bend that is the plane of the bend.  Each cell it crosses gives one polygon, coloured by that cell's
value: nothing is interpolated.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .foam import FoamCase

_AXES = "xyz"
_CLOSED = ("wall", "empty", "wedge", "symmetry", "symmetryPlane")


@dataclass
class Cut:
    normal: int                            # 0, 1, 2: the plane is perpendicular to x, y, z
    position: float                        # its coordinate along that axis [m]
    polygons: list[np.ndarray]             # one per cell on the plane, (n, 2) in metres
    cells: np.ndarray                      # their cell numbers
    edges: dict[str, np.ndarray]           # boundary name → (n, 2, 2) line pieces where the plane crosses it

    @property
    def axes(self) -> tuple[int, int]:
        """The directions drawn to the right and upwards."""
        return {0: (1, 2), 1: (0, 2), 2: (0, 1)}[self.normal]

    @property
    def text(self) -> str:
        from app.geometry_view import length
        right, up = (_AXES[i] for i in self.axes)
        return (f"Cut through the mesh at {_AXES[self.normal]} = {length(self.position) if self.position else '0'}: "
                f"{right} to the right, {up} upwards.")


def flat_axis(case: FoamCase) -> int | None:
    """The direction in which the mesh is one cell thick (a 2-D case), if there is one."""
    for k in (2, 1, 0):
        c = case.points[:, k]
        lo, hi = c.min(), c.max()
        if np.all(np.minimum(c - lo, hi - c) < 1e-6 * (hi - lo)):
            return k
    return None


def _choose(case: FoamCase, openings: list[str]) -> tuple[int, float]:
    lo, hi = case.points.min(0), case.points.max(0)
    middle, size = (lo + hi) / 2, hi - lo
    k = flat_axis(case)
    if k is not None:
        return k, middle[k]
    boxes = []
    for name in openings:
        q = case.points[np.unique(np.concatenate(case.faces[case.patch_faces(name)]))]
        boxes.append((q.min(0), q.max(0)))
    best = None
    for k in (2, 1, 0):                                          # equally good: seen along z, then y
        for n, at in enumerate([middle[k]] + [(a[k] + b[k]) / 2 for a, b in boxes]):
            crossed = sum(a[k] + .1 * (b[k] - a[k]) < at < b[k] - .1 * (b[k] - a[k]) and b[k] - a[k] > 1e-3 * size.max()
                          for a, b in boxes)
            rank = (-crossed, round(size[k] / size.max(), 2), n > 0)       # most openings, widest view, middle
            if best is None or rank < best[0]:
                best = rank, k, at
    return best[1], best[2]


def cut(case: FoamCase, openings: list[str] | None = None) -> Cut:
    """Cut the mesh of *case*.  *openings*: its inlets and outlets (default: every boundary that is
    neither a wall nor a side without flow)."""
    if openings is None:
        openings = [n for n, b in case.boundary.items() if b["type"] not in _CLOSED]
    k, position = _choose(case, [n for n in openings if case.boundary[n]["nFaces"]])
    # a symmetric mesh has points exactly on its middle plane: step aside by a hair, into the cells next to it
    d = case.points[:, k] - (position + 1.2345e-5 * np.ptp(case.points[:, k]))
    size = np.fromiter(map(len, case.faces), int, len(case.faces))
    a = np.concatenate(case.faces)
    first = np.concatenate([[0], np.cumsum(size)[:-1]])
    b = np.empty_like(a)                                          # the next corner of the same face
    b[:-1] = a[1:]
    b[first + size - 1] = a[first]
    e = np.nonzero((d[a] > 0) != (d[b] > 0))[0]                   # edges that cross the plane: two per crossed face
    t = d[a[e]] / (d[a[e]] - d[b[e]])
    axes = list({0: (1, 2), 1: (0, 2), 2: (0, 1)}[k])
    pa, pb = case.points[a[e]][:, axes], case.points[b[e]][:, axes]
    pieces = (pa + t[:, None] * (pb - pa)).reshape(-1, 2, 2)
    face = np.repeat(np.arange(len(size)), size)[e][::2]
    edges = {}
    for name in case.boundary:
        sl = case.patch_faces(name)
        on = (face >= sl.start) & (face < sl.stop)
        if on.any():
            edges[name] = pieces[on]
    inner = face < len(case.neighbour)
    cell = np.concatenate([case.owner[face], case.neighbour[face[inner]]])
    if not len(cell):
        raise ValueError("the plane crosses no cell")
    points = np.concatenate([pieces, pieces[inner]]).reshape(-1, 2)
    cells, index = np.unique(np.repeat(cell, 2), return_inverse=True)
    count = np.bincount(index)
    centre = np.column_stack([np.bincount(index, points[:, i]) / count for i in (0, 1)])
    v = points - centre[index]
    order = np.lexsort((np.arctan2(v[:, 1], v[:, 0]), index))     # around each cell
    return Cut(k, float(position), np.split(points[order], np.cumsum(count)[:-1]), cells, edges)
