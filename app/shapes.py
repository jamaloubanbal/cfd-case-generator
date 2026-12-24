"""
Geometry from a description: a 2-D channel with obstacles, meshed with gmsh.

The LLM does not write meshing code.  It fills a small spec, validated here:

    {"length": 15, "height": 5,
     "obstacles": [{"shape": "rectangle", "center": [2.5, 2.5], "width": 1, "height": 1,
                    "angle_deg": 45},                       # a diamond
                   {"shape": "circle", "center": [6, 2], "radius": 0.3},
                   {"shape": "polygon", "vertices": [[9, 1], [10, 1], [9.5, 2]]}]}

and this module writes the gmsh script from the numbers alone, meshes the domain as one
layer of prisms (2-D), exports it as UNV and hands it to the same import path as a SALOME
mesh (app/mesh_import.py).  Boundary groups: inlet (x = 0), outlet (x = length), walls
(bottom and top), obstacles, front and back (the 2-D planes).
"""

from __future__ import annotations

import math
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

SHAPES = ("rectangle", "circle", "polygon")
MAX_OBSTACLES = 8
MAX_VERTICES = 32
MAX_CELLS = 400_000
GMSH_TIMEOUT = 300

SPEC_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "length": {"type": "number"},
        "height": {"type": "number"},
        "obstacles": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "shape": {"type": "string", "enum": list(SHAPES)},
                "center": {"anyOf": [{"type": "array", "items": {"type": "number"}}, {"type": "null"}]},
                "width": {"anyOf": [{"type": "number"}, {"type": "null"}]},
                "height": {"anyOf": [{"type": "number"}, {"type": "null"}]},
                "radius": {"anyOf": [{"type": "number"}, {"type": "null"}]},
                "angle_deg": {"anyOf": [{"type": "number"}, {"type": "null"}]},
                "vertices": {"anyOf": [{"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
                                       {"type": "null"}]},
            },
            "required": ["shape", "center", "width", "height", "radius", "angle_deg", "vertices"],
            "additionalProperties": False,
        }},
    },
    "required": ["length", "height", "obstacles"],
    "additionalProperties": False,
}


class ShapeError(ValueError):
    """The spec cannot be meshed (message says why, for the user)."""


def _num(v, what: str) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        raise ShapeError(f"{what} must be a number") from None
    if not math.isfinite(x):
        raise ShapeError(f"{what} must be finite")
    return x


def outline(ob: dict) -> list[tuple[float, float]] | None:
    """Corner points of a rectangle or polygon (None for a circle)."""
    if ob["shape"] == "polygon":
        return [tuple(v) for v in ob["vertices"]]
    if ob["shape"] == "rectangle":
        cx, cy = ob["center"]
        w, h, a = ob["width"] / 2, ob["height"] / 2, math.radians(ob.get("angle_deg") or 0.0)
        c, s = math.cos(a), math.sin(a)
        return [(cx + x * c - y * s, cy + x * s + y * c) for x, y in ((-w, -h), (w, -h), (w, h), (-w, h))]
    return None


def _bounds(ob: dict) -> tuple[float, float, float, float]:
    if ob["shape"] == "circle":
        (cx, cy), r = ob["center"], ob["radius"]
        return cx - r, cy - r, cx + r, cy + r
    pts = outline(ob)
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


def _size(ob: dict) -> float:
    x0, y0, x1, y1 = _bounds(ob)
    return max(x1 - x0, y1 - y0)


def _simple_polygon(pts: list[tuple[float, float]]) -> bool:
    """No two non-adjacent edges cross, and the area is not zero."""
    n = len(pts)
    area = sum(pts[i][0] * pts[(i + 1) % n][1] - pts[(i + 1) % n][0] * pts[i][1] for i in range(n)) / 2
    if abs(area) < 1e-12:
        return False

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    for i in range(n):
        a, b = pts[i], pts[(i + 1) % n]
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            c, d = pts[j], pts[(j + 1) % n]
            if (cross(a, b, c) * cross(a, b, d) < 0) and (cross(c, d, a) * cross(c, d, b) < 0):
                return False
    return True


def validate(spec: dict) -> tuple[dict, list[str]]:
    """Return a clean spec and notes; raise ShapeError when it cannot be meshed."""
    if not isinstance(spec, dict):
        raise ShapeError("the shapes spec must be an object")
    L, H = _num(spec.get("length"), "length"), _num(spec.get("height"), "height")
    if L <= 0 or H <= 0:
        raise ShapeError("length and height must be positive")
    if max(L / H, H / L) > 200:
        raise ShapeError("the channel is too elongated (length/height over 200)")
    obs_in = spec.get("obstacles") or []
    if not isinstance(obs_in, list) or not obs_in:
        raise ShapeError("at least one obstacle is needed (otherwise use the channel geometry)")
    if len(obs_in) > MAX_OBSTACLES:
        raise ShapeError(f"at most {MAX_OBSTACLES} obstacles")
    notes, obs = [], []
    for i, o in enumerate(obs_in, 1):
        what = f"obstacle {i}"
        shape = (o or {}).get("shape")
        if shape not in SHAPES:
            raise ShapeError(f"{what}: shape must be one of {', '.join(SHAPES)}")
        ob: dict = {"shape": shape}
        if shape == "polygon":
            verts = o.get("vertices") or []
            if not 3 <= len(verts) <= MAX_VERTICES:
                raise ShapeError(f"{what}: a polygon needs 3 to {MAX_VERTICES} vertices")
            ob["vertices"] = [(_num(v[0], f"{what} vertex"), _num(v[1], f"{what} vertex"))
                              for v in verts if isinstance(v, (list, tuple)) and len(v) >= 2]
            if len(ob["vertices"]) != len(verts) or not _simple_polygon(ob["vertices"]):
                raise ShapeError(f"{what}: the polygon's edges cross or it has no area")
        else:
            c = o.get("center") or []
            if len(c) < 2:
                raise ShapeError(f"{what}: center [x, y] is needed")
            ob["center"] = (_num(c[0], f"{what} center"), _num(c[1], f"{what} center"))
            if shape == "circle":
                ob["radius"] = _num(o.get("radius"), f"{what} radius")
                if ob["radius"] <= 0:
                    raise ShapeError(f"{what}: radius must be positive")
            else:
                ob["width"] = _num(o.get("width"), f"{what} width")
                ob["height"] = _num(o.get("height"), f"{what} height")
                ob["angle_deg"] = _num(o.get("angle_deg") or 0.0, f"{what} angle")
                if ob["width"] <= 0 or ob["height"] <= 0:
                    raise ShapeError(f"{what}: width and height must be positive")
        x0, y0, x1, y1 = _bounds(ob)
        gap = 0.02 * min(L, H)
        if x0 < gap or y0 < gap or x1 > L - gap or y1 > H - gap:
            raise ShapeError(f"{what} touches or crosses the channel boundary "
                             f"(it spans x {x0:g}–{x1:g}, y {y0:g}–{y1:g}; the channel is "
                             f"0–{L:g} × 0–{H:g})")
        if _size(ob) < 1e-3 * max(L, H):
            raise ShapeError(f"{what} is too small to mesh next to a {L:g} × {H:g} channel")
        obs.append(ob)
    for i in range(len(obs)):                      # bounding boxes, slightly enlarged, must not meet
        a = _bounds(obs[i])
        for j in range(i + 1, len(obs)):
            b = _bounds(obs[j])
            m = 0.01 * min(L, H)
            if a[0] - m < b[2] and b[0] - m < a[2] and a[1] - m < b[3] and b[1] - m < a[3]:
                raise ShapeError(f"obstacles {i + 1} and {j + 1} overlap or touch; merge them into one "
                                 "polygon or move them apart")
    return {"length": L, "height": H, "obstacles": obs}, notes


def cell_sizes(spec: dict, target_cells: int = 40_000, refinement: float = 1.0,
               wall_y1: float = float("inf")) -> tuple[float, float]:
    """(far-field size, size next to the obstacles): fine enough to resolve the smallest
    obstacle with ~40 cells around it, coarse enough to stay near *target_cells*; both divided by
    *refinement*, but cells at a wall are not refined below the height *wall_y1* of the wall functions."""
    L, H = spec["length"], spec["height"]
    smallest = min(_size(o) for o in spec["obstacles"])
    near = smallest * math.pi / 40
    far = max(near * 2, math.sqrt(2 * L * H / target_cells))     # triangles: ~2 per square
    far = min(far, H / 10)
    near = min(near, far)
    if refinement != 1.0:
        floor = min(near, wall_y1) if math.isfinite(wall_y1) else 0.0
        near = max(near / refinement, floor)
        far = max(far / refinement, near)
    return far, near


BL_GROWTH = 1.2
BL_MAX_LAYERS = 30


def boundary_layer(y1: float, near: float) -> tuple[float, int, float] | None:
    """(first height, layers, total thickness) of wall layers growing from *y1* by BL_GROWTH
    until they reach the surrounding cell size; None when *y1* is not well below it."""
    if not math.isfinite(y1) or y1 <= 0 or y1 > 0.6 * near:
        return None
    n = min(BL_MAX_LAYERS, math.ceil(math.log(near / y1) / math.log(BL_GROWTH)))
    return y1, n, y1 * (BL_GROWTH ** n - 1) / (BL_GROWTH - 1)


def geo_text(spec: dict, far: float, near: float, thickness: float,
             layers: tuple[float, int, float] | None = None) -> str:
    """gmsh script: the channel minus the obstacles, extruded one layer in z."""
    L, H = spec["length"], spec["height"]
    lines = ["// generated by cfd-case-generator (app/shapes.py)", 'SetFactory("Built-in");',
             f"Point(1) = {{0, 0, 0, {far}}};", f"Point(2) = {{{L}, 0, 0, {far}}};",
             f"Point(3) = {{{L}, {H}, 0, {far}}};", f"Point(4) = {{0, {H}, 0, {far}}};",
             "Line(1) = {1, 2};", "Line(2) = {2, 3};", "Line(3) = {3, 4};", "Line(4) = {4, 1};",
             "Curve Loop(1) = {1, 2, 3, 4};"]
    p, c, loops, obstacle_curves, corner_pts = 5, 5, ["1"], [], []
    for k, ob in enumerate(spec["obstacles"], start=2):
        curves = []
        if ob["shape"] == "circle":
            (cx, cy), r = ob["center"], ob["radius"]
            centre = p
            lines.append(f"Point({p}) = {{{cx}, {cy}, 0, {near}}};")
            pts = []
            for i in range(4):
                a = i * math.pi / 2
                lines.append(f"Point({p + 1 + i}) = {{{cx + r * math.cos(a)}, {cy + r * math.sin(a)}, 0, {near}}};")
                pts.append(p + 1 + i)
            for i in range(4):
                lines.append(f"Circle({c}) = {{{pts[i]}, {centre}, {pts[(i + 1) % 4]}}};")
                curves.append(c)
                c += 1
            p += 5
        else:
            pts = []
            for x, y in outline(ob):
                lines.append(f"Point({p}) = {{{x}, {y}, 0, {near}}};")
                pts.append(p)
                p += 1
            corner_pts += pts
            for i in range(len(pts)):
                lines.append(f"Line({c}) = {{{pts[i]}, {pts[(i + 1) % len(pts)]}}};")
                curves.append(c)
                c += 1
        lines.append(f"Curve Loop({k}) = {{{', '.join(map(str, curves))}}};")
        loops.append(str(k))
        obstacle_curves += curves
    n_side = 4 + len(obstacle_curves)
    if layers:                     # wall-function cells: quads growing from the walls (hexes after extrusion)
        y1, _, total = layers
        lines += ["Field[1] = BoundaryLayer;",
                  f"Field[1].CurvesList = {{1, 3, {', '.join(map(str, obstacle_curves))}}};",
                  f"Field[1].Size = {y1};", f"Field[1].Ratio = {BL_GROWTH};",
                  f"Field[1].Thickness = {total};", "Field[1].Quads = 1;",
                  *([f"Field[1].FanPointsList = {{{', '.join(map(str, corner_pts))}}};"] if corner_pts else []),
                  # the channel walls' layers end at the inlet and outlet: without these
                  # end points gmsh made 89°-non-orthogonal cells there (solver crash)
                  "Field[1].PointsList = {1, 2, 3, 4};",
                  "BoundaryLayer Field = 1;"]
    lines += [f"Plane Surface(1) = {{{', '.join(loops)}}};",
              f"out[] = Extrude {{0, 0, {thickness}}} {{ Surface{{1}}; Layers{{1}}; Recombine; }};",
              # out[0] top face, out[1] volume, out[2..] one face per boundary curve, in loop order
              "Physical Surface(\"walls\") = {out[2], out[4]};",
              "Physical Surface(\"outlet\") = {out[3]};",
              "Physical Surface(\"inlet\") = {out[5]};",
              "Physical Surface(\"obstacles\") = {out[{6:%d}]};" % (n_side + 1),
              "Physical Surface(\"front\") = {1};",
              "Physical Surface(\"back\") = {out[0]};",
              "Physical Volume(\"fluid\") = {out[1]};",
              "Mesh.MeshSizeExtendFromBoundary = 1;", "Mesh.MeshSizeFromPoints = 1;",
              "Mesh.Algorithm = 6;", "Mesh.SaveGroupsOfElements = 1;"]
    return "\n".join(lines) + "\n"


def mesh(spec: dict, work: Path, target_cells: int = 40_000, wall_y1: float = float("inf"),
         refinement: float = 1.0):
    """Mesh the spec in *work*; return the ImportedMesh (app/mesh_import.py)."""
    from app.mesh_import import import_unv

    if not shutil.which("gmsh"):
        raise ShapeError("gmsh is not installed (apt install gmsh), so the geometry cannot be meshed")
    work.mkdir(parents=True, exist_ok=True)
    far, near = cell_sizes(spec, target_cells, refinement, wall_y1)
    thickness = min(far, spec["height"] / 10)
    geo = work / "domain.geo"
    geo.write_text(geo_text(spec, far, near, thickness, boundary_layer(wall_y1, near)))
    unv = work / "domain.unv"
    r = subprocess.run(["gmsh", "-3", str(geo), "-format", "unv", "-o", str(unv)],
                       capture_output=True, text=True, timeout=GMSH_TIMEOUT)
    if r.returncode != 0 or not unv.exists():
        err = next((ln for ln in (r.stderr + r.stdout).splitlines() if "Error" in ln), r.stderr[-300:])
        raise ShapeError(f"gmsh could not mesh the geometry: {err.strip()}")
    # gmsh writes the groups as dataset 2477; ideasUnvToFoam reads 2467 (same record layout)
    unv.write_text(unv.read_text().replace("\n  2477\n", "\n  2467\n"))
    m = import_unv(unv, "shapes")
    _check_size(m.n_cells)
    return m


def _check_size(cells: int) -> None:
    if cells > MAX_CELLS:
        raise ShapeError(f"the mesh has {cells:,} cells (limit {MAX_CELLS:,}); lower the mesh refinement "
                         "factor, enlarge the obstacles or shrink the channel")


def wall_height(analysis: dict) -> float:
    """Height of the first cell at the walls that the turbulence model needs (inf: no wall functions)."""
    from app.generators.base import _wall_y1
    return _wall_y1(analysis.get("Re"), float(analysis.get("characteristic_velocity") or 0.0),
                    float((analysis.get("fluid") or {}).get("nu") or 0.0), analysis.get("turb_model", "laminar"))


def _refinement(analysis: dict) -> float:
    from app.generators.base import mesh_refinement
    return mesh_refinement(analysis)


def count_cells(analysis: dict) -> int | None:
    """Cells the mesh of ``analysis["shapes"]`` will have: the flow plane is meshed with the same script (the case
    is one layer of it).  None when gmsh is missing or fails."""
    try:
        spec, _ = validate(analysis.get("shapes"))
        y1 = wall_height(analysis)
        far, near = cell_sizes(spec, refinement=_refinement(analysis), wall_y1=y1)
        return _count_plane(geo_text(spec, far, near, min(far, spec["height"] / 10), boundary_layer(y1, near)))
    except (ShapeError, OSError, subprocess.SubprocessError):
        return None


@lru_cache(maxsize=64)
def _count_plane(geo: str) -> int | None:
    with tempfile.TemporaryDirectory(prefix="cfdgen_count_") as d:
        script, out = Path(d) / "domain.geo", Path(d) / "domain.msh"
        script.write_text(geo)
        r = subprocess.run(["gmsh", "-2", str(script), "-format", "msh2", "-o", str(out)],
                           capture_output=True, text=True, timeout=30)
        if r.returncode != 0 or not out.exists():
            return None
        elements = out.read_text().split("$Elements\n")[1].split("$EndElements")[0].splitlines()[1:]
    # "number type n_tags physical surface ..."; type 2 triangle, 3 quadrangle; surface 1 is the flow plane
    return sum(e[1] in ("2", "3") and e[4] == "1" for e in map(str.split, elements)) or None


def attach_mesh(analysis: dict):
    """Mesh ``analysis["shapes"]`` and return ``(analysis on that mesh, cleanup)``; call
    *cleanup* once the case has been generated (it deletes the temporary mesh)."""
    from app.mesh_import import apply_roles, attach, check_roles, heuristic_roles

    spec, _ = validate(analysis.get("shapes"))
    if _refinement(analysis) > 1:                    # refuse at once, not after minutes of meshing
        _check_size(count_cells(analysis) or 0)
    work = Path(tempfile.mkdtemp(prefix="cfdgen_shapes_"))
    dirs = [work]

    def cleanup() -> None:
        for d in dirs:
            shutil.rmtree(d, ignore_errors=True)

    try:
        m = mesh(spec, work, wall_y1=wall_height(analysis), refinement=_refinement(analysis))
        dirs.append(m.poly_mesh.parent.parent)
        roles = heuristic_roles(m.patches)           # the group names are ours: inlet, outlet, ...
        problems = check_roles(roles, analysis["solver"], m)
        if problems:
            raise ShapeError("; ".join(problems))
        a = attach(analysis, m, apply_roles(m, roles))
    except Exception:
        cleanup()
        raise
    a["_shapes_geo"] = (work / "domain.geo").read_text()
    return a, cleanup
