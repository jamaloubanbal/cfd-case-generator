"""
Exact 2-D rendering of OpenFOAM meshes and cell fields with matplotlib.

Each cell is drawn as its front-face polygon (the face on the ``empty`` or
``wedge`` patch with the lowest z), so the picture is the real mesh: holes
such as a cylinder or airfoil stay empty and nothing is interpolated.
"""

from __future__ import annotations

import numpy as np

from .foam import FoamCase


def _around_x(case: FoamCase, sides: list[str]) -> bool:
    """Whether the sides of a slice meet on the x axis, with the slice around the x-y plane."""
    for name in sides:
        s = case.patch_faces(name)
        n = case.face_areas[s] / np.linalg.norm(case.face_areas[s], axis=1, keepdims=True)
        size = np.ptp(case.points, axis=0).max()
        if np.abs(n[:, 0]).max() > 1e-4 or np.abs(n[:, 2]).min() < 0.9 \
                or np.abs((case.face_centres[s] * n).sum(1)).max() > 1e-4 * size:
            return False
    return True


def front_polygons(case: FoamCase) -> tuple[list[np.ndarray], np.ndarray]:
    """Return (polygons in the x–y plane, owning cell index per polygon).

    For axisymmetric wedge meshes the radial coordinate √(y²+z²) is used.
    """
    planes = [n for n, b in case.boundary.items() if b["type"] in ("empty", "wedge")]
    if not planes:
        raise ValueError("not a 2-D case (no empty or wedge patch)")
    from .cut import flat_axis
    if flat_axis(case) in (0, 1) and not any(case.boundary[n]["type"] == "wedge" for n in planes):
        raise ValueError("a 2-D case that does not lie in the x–y plane")          # ``cut`` shows it
    is_wedge = any(case.boundary[n]["type"] == "wedge" for n in planes)
    if is_wedge and not _around_x(case, [n for n in planes if case.boundary[n]["type"] == "wedge"]):
        raise ValueError("a slice that is not around the x axis")                  # ``cut`` shows it
    if is_wedge:
        planes = [min((n for n in planes if case.boundary[n]["type"] == "wedge"),
                      key=lambda n: case.face_centres[case.patch_faces(n)][:, 2].mean())]

    pts = case.points
    polys, cells = [], []
    for name in planes:
        sl = case.patch_faces(name)
        fc = case.face_centres[sl]
        z_front = fc[:, 2].min()
        for i, face_idx in enumerate(range(sl.start, sl.stop)):
            if not is_wedge and abs(fc[i, 2] - z_front) > 1e-9 * max(1.0, abs(z_front)):
                continue
            p = pts[case.faces[face_idx]]
            xy = np.column_stack([p[:, 0], np.hypot(p[:, 1], p[:, 2])]) if is_wedge else p[:, :2]
            polys.append(xy)
            cells.append(case.owner[face_idx])
    return polys, np.array(cells)


def plot_cells(ax, case: FoamCase, values: np.ndarray | None = None, *, cmap="viridis",
               edges: bool = False, edge_width: float = 0.15, vmin=None, vmax=None,
               label: str | None = None, mesh: tuple[list[np.ndarray], np.ndarray] | None = None):
    """Draw the mesh (``values=None``) or a cell field on *ax*; returns the collection.

    *mesh*: polygons and their cells, for a 3-D case (``cut``); default: the front of the 2-D mesh."""
    from matplotlib.collections import PolyCollection

    polys, cells = mesh or front_polygons(case)
    if values is None:
        coll = PolyCollection(polys, facecolors="white", edgecolors="0.25", linewidths=edge_width)
    else:
        # Edges drawn in the face colour hide anti-aliasing seams between cells
        coll = PolyCollection(polys, array=np.asarray(values)[cells], cmap=cmap,
                              edgecolors="0.3" if edges else "face",
                              linewidths=edge_width if edges else 0.4)
        coll.set_clim(vmin, vmax)
    if mesh:
        coll.set_snap(False)                      # rounding to pixels leaves white lines between unequal cells
    ax.add_collection(coll)
    allp = np.vstack(polys)
    ax.set_xlim(allp[:, 0].min(), allp[:, 0].max())
    ax.set_ylim(allp[:, 1].min(), allp[:, 1].max())
    ax.set_aspect("equal")
    if values is not None and label:
        ax.figure.colorbar(coll, ax=ax, label=label, shrink=0.85, pad=0.02)
    return coll
