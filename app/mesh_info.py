"""The mesh a case will really have: who makes it, how many cells, how large the domain is.

Not the model's guess: built-in geometries are counted in the ``blockMeshDict`` that goes into the case, obstacles
described in words by meshing the flow plane with gmsh (half a second), imported meshes are counted when they are read.
"""

from __future__ import annotations

import math
import re


def block_mesh_cells(text: str) -> int:
    """Number of cells of a blockMeshDict: the product of the three counts of every block."""
    counts = re.findall(r"hex\s*\([\d\s]+\)\s*\(\s*(\d+)\s+(\d+)\s+(\d+)\s*\)", re.sub(r"//[^\n]*", "", text))
    return sum(math.prod(map(int, c)) for c in counts)


def real_mesh(analysis: dict) -> dict:
    """``{"tool", "cells", "domain", "note"}``; *cells* is None when only making the mesh can tell."""
    from app.generators import GENERATORS
    from app.geometry_view import drawing, length
    geometry = analysis.get("geometry_type")
    if geometry == "imported_mesh":
        return {"tool": "your mesh file", "cells": int(analysis.get("_mesh_cells") or 0) or None, "domain": None, "note": ""}
    if geometry == "shapes_2d":
        from app.shapes import count_cells
        out = {"tool": "gmsh", "cells": count_cells(analysis), "note": ""}
    else:
        gen = GENERATORS[analysis["solver"]]()
        ctx = gen._build_context(analysis)
        geometry = ctx["geometry_type"]
        cells = block_mesh_cells(gen.render_geometry_block_mesh(geometry, ctx))
        if geometry == "stl_import":
            return {"tool": "snappyHexMesh", "cells": None,
                    "domain": " × ".join(length(float(ctx[k])) for k in ("domain_x", "domain_y", "domain_z")),
                    "note": f"{cells:,} background cells, refined near the body (at most {int(ctx['snappy_max_cells']):,})"}
        out = {"tool": "blockMesh", "cells": cells, "note": ""}
    x0, y0, x1, y1 = drawing(analysis).box
    return {**out, "domain": f"{length(x1 - x0)} × {length(y1 - y0)}"
            + (" (axisymmetric)" if geometry in ("pipe", "plume") else "")}
