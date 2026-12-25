"""
Where the flow runs backwards along a wall: a separated flow.

"Backwards" needs a direction to compare with, and in a bend or behind a step the direction of the
inlet is not it.  So each wall face is compared with the flow in front of it: from the wall, go from
cell to cell along the normal, take the fastest cell on the way, and see whether the flow next to the
wall runs against it.
"""

from __future__ import annotations

import numpy as np

from app.postprocess.foam import FoamCase

_MAX_FACES = 3000             # a sample is enough for a share of the wall
_MAX_STEPS = 400
_UPWARDS = 0.4                # cosine to the normal: the next cell lies away from the wall, not beside
_AGAINST = -0.5               # cosine: clearly opposed, not flowing sideways as in the swirl of a bend


def _neighbours(case: FoamCase) -> np.ndarray:
    """For each cell the cells it shares a face with, one row per cell, filled up with -1."""
    nb = len(case.neighbour)
    a = np.concatenate([case.owner[:nb], case.neighbour])
    b = np.concatenate([case.neighbour, case.owner[:nb]])
    order = np.argsort(a, kind="stable")
    a, b = a[order], b[order]
    count = np.bincount(a, minlength=case.n_cells)
    column = np.arange(len(a)) - np.repeat(np.cumsum(count) - count, count)
    out = np.full((case.n_cells, count.max()), -1)
    out[a, column] = b
    return out


def separated_share(case: FoamCase, U: np.ndarray, walls: list[str]) -> float:
    """Share of the area of *walls* (0 to 1) along which the flow is separated."""
    every = np.arange(len(case.owner))
    faces = np.concatenate([every[case.patch_faces(p)] for p in walls])
    faces = faces[::max(1, -(-len(faces) // _MAX_FACES))]
    area = case.face_geometry[1][faces]
    size = np.linalg.norm(area, axis=1)
    inward = -area / size[:, None]
    around, middle = _neighbours(case), case.centroids
    speed = np.linalg.norm(U, axis=1)
    first = case.owner[faces]
    cell, fastest = first.copy(), first.copy()
    going = np.arange(len(faces))
    for _ in range(_MAX_STEPS):
        options = around[cell[going]]
        way = middle[options] - middle[cell[going]][:, None]
        up = (way * inward[going][:, None]).sum(2) / np.maximum(np.linalg.norm(way, axis=2), 1e-300)
        up[options < 0] = -1
        best = up.argmax(1)
        row = np.arange(len(going))
        ok = up[row, best] > _UPWARDS                                        # else: the other side is reached
        going, best, row = going[ok], best[ok], row[ok]
        if not len(going):
            break
        cell[going] = options[row, best]
        faster = speed[cell[going]] > speed[fastest[going]]
        fastest[going[faster]] = cell[going[faster]]
    near = U[first] - (U[first] * inward).sum(1)[:, None] * inward
    far = U[fastest]
    cosine = (near * far).sum(1) / np.maximum(np.linalg.norm(near, axis=1) * np.linalg.norm(far, axis=1), 1e-300)
    return float(size[cosine < _AGAINST].sum() / size.sum())
