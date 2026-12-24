"""
The geometry of a case, drawn to scale from what the case itself will contain.

Built-in geometries: the generator renders its ``blockMeshDict`` and the drawing reads the vertices, blocks,
arcs and named boundaries from that text, so picture and case cannot disagree.  Obstacles described in words
(``shapes_2d``): the validated layout that gmsh meshes.  STL files: their side view in the box built around
them.  Imported meshes: the boundary faces of the mesh itself, with the roles chosen for them; a 3-D mesh is cut
by a plane through its inlets and outlets.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np

# role → style.  Line style, weight and the written name tell boundaries apart, not colour alone.
LIGHT = {"ink": "#0b0b0b", "soft": "#52514e", "faint": "#898781", "card": "#fcfcfb", "fluid": "#e3eefb", "body": "#c9c8c2",
         "inlet": "#2a78d6", "outlet": "#d9622b", "open": "#1a8f66", "hot": "#d03b3b", "cold": "#2a78d6", "water": "#7fb2ea"}
DARK = {"ink": "#ffffff", "soft": "#c3c2b7", "faint": "#898781", "card": "#1a1a19", "fluid": "#1d2f45", "body": "#55544f",
        "inlet": "#5a9df0", "outlet": "#ee8450", "open": "#3cbf8f", "hot": "#ee6a6a", "cold": "#5a9df0", "water": "#2f68a8"}
_STYLE = {"inlet": ("inlet", 3.0, "-"), "outlet": ("outlet", 3.0, "-"), "wall": ("ink", 2.2, "-"), "obstacle": ("ink", 2.2, "-"),
          "hot_wall": ("hot", 3.4, "-"), "cold_wall": ("cold", 3.4, "-"), "symmetry": ("faint", 1.4, (0, (5, 3))),
          "freestream": ("open", 2.0, (0, (5, 2))), "atmosphere": ("open", 2.0, (0, (5, 2))), "open_top": ("open", 2.0, (0, (5, 2))),
          "axis": ("faint", 1.4, (0, (9, 3, 2, 3)))}
_MEANING = {"symmetry": "slip", "freestream": "open", "atmosphere": "open", "open_top": "open", "axis": "symmetry axis"}

GEOMETRY_LABELS = {
    "channel": "Channel", "flat_plate": "Flat plate", "plume": "Buoyant plume (axisymmetric)", "cavity": "Cavity",
    "t_junction": "T-junction", "rectangular_obstacle": "Channel with a rectangular obstacle",
    "backstep": "Backward-facing step", "dambreak": "Dam break", "cylinder": "Cylinder in cross-flow",
    "pipe": "Pipe (axisymmetric)", "airfoil": "Wing section", "shapes_2d": "Channel with obstacles",
    "stl_import": "STL file (snappyHexMesh)", "imported_mesh": "Imported mesh",
}
_AXIS = "Only one side of the axis is solved; the flow is the same all around it."
_CAPTIONS = {
    "airfoil": "A wing section is represented by a flat plate with the requested chord and thickness, not by its real "
               "profile. For the exact shape, import a mesh or an STL file.",
    "pipe": _AXIS, "plume": _AXIS,
    "stl_import": "Side view (x–y) of the STL file in the box that is meshed around it.",
    "imported_mesh": "Side view (x–y) of the imported mesh, with the roles in the table.",
}


@dataclass
class Boundary:
    name: str
    role: str
    line: np.ndarray                       # points along it, in metres
    velocity: tuple[float, float] | None = None
    outward: tuple[float, float] | None = None         # of an opening, where known: its name goes on that side

    @property
    def closed(self) -> bool:
        """A body inside the flow (its outline ends where it starts)."""
        return len(self.line) > 2 and bool(np.array_equal(self.line[0], self.line[-1]))

    @property
    def size(self) -> np.ndarray:
        return np.nanmax(self.line, 0) - np.nanmin(self.line, 0)


@dataclass
class Drawing:
    fluid: list[np.ndarray]                # polygons that together fill the flow domain
    boundaries: list[Boundary]
    water: tuple[float, float] | None = None
    notes: dict[str, str] = field(default_factory=dict)      # patch → text shown beside its name
    lengths: list[tuple] = field(default_factory=list)       # (x0, y0, x1, y1, text) inside dimensions
    solid: list[np.ndarray] = field(default_factory=list)    # projected STL triangles
    caption: str = ""

    @property
    def box(self) -> tuple[float, float, float, float]:
        p = np.vstack([b.line for b in self.boundaries])
        return (*np.nanmin(p, 0), *np.nanmax(p, 0))

    @property
    def bodies(self) -> list[Boundary]:
        return [b for b in self.boundaries if b.closed]


# ── Reading the blockMeshDict ────────────────────────────────────────────────

def _section(text: str, name: str) -> str:
    """The balanced parentheses after *name*."""
    m = re.search(rf"^\s*{name}\s*\(", text, re.M)
    if not m:
        return ""
    depth, i = 1, m.end()
    while depth and i < len(text):
        depth += {"(": 1, ")": -1}.get(text[i], 0)
        i += 1
    return text[m.end():i - 1]


def _arc(a, mid, b, n: int = 24) -> np.ndarray:
    """Points of the circular arc from *a* through *mid* to *b*."""
    (ax, ay), (bx, by), (cx, cy) = a, mid, b
    d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-30:
        return np.array([a, b])
    ux = ((ax**2 + ay**2) * (by - cy) + (bx**2 + by**2) * (cy - ay) + (cx**2 + cy**2) * (ay - by)) / d
    uy = ((ax**2 + ay**2) * (cx - bx) + (bx**2 + by**2) * (ax - cx) + (cx**2 + cy**2) * (bx - ax)) / d
    t0, tm, t1 = (math.atan2(y - uy, x - ux) for x, y in (a, mid, b))
    sweep = (t1 - t0) % (2 * math.pi)
    if (tm - t0) % (2 * math.pi) > sweep:
        sweep -= 2 * math.pi
    t = t0 + sweep * np.linspace(0, 1, n)
    r = math.hypot(ax - ux, ay - uy)
    return np.column_stack([ux + r * np.cos(t), uy + r * np.sin(t)])


def _joined(lines: list[np.ndarray], tol: float) -> list[np.ndarray]:
    """Pieces that share an end become one line."""
    lines = [np.asarray(x, float) for x in lines]
    merged = True
    while merged:
        merged = False
        for i in range(len(lines)):
            for j in range(i + 1, len(lines)):
                a, b = lines[i], lines[j]
                for p, q in ((a, b), (a, b[::-1]), (a[::-1], b), (a[::-1], b[::-1])):
                    if np.linalg.norm(p[-1] - q[0]) <= tol and np.linalg.norm(p[0] - p[-1]) > tol:
                        lines[i] = np.vstack([p, q[1:]])
                        del lines[j]
                        merged = True
                        break
                if merged:
                    break
            if merged:
                break
    return lines


def _straightened(line: np.ndarray, tol: float) -> np.ndarray:
    """Without the points that lie on a straight run (block corners); a closed line ends exactly where it starts."""
    keep = [line[0]]
    for i in range(1, len(line) - 1):
        a, b = line[i] - keep[-1], line[i + 1] - line[i]
        if abs(a[0] * b[1] - a[1] * b[0]) > 1e-6 * np.linalg.norm(a) * np.linalg.norm(b):
            keep.append(line[i])
    end = keep[0] if np.linalg.norm(line[-1] - line[0]) <= tol else line[-1]
    return np.array([*keep, end])


def _velocity(p: dict) -> tuple[float, float] | None:
    U = [float(x) for x in re.findall(r"[-+\d.eE]+", p.get("U") or "")][:2]
    return (U[0], U[1]) if len(U) == 2 and any(U) else None


def _from_block_mesh(text: str, patches: list[dict]) -> Drawing:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    num = r"([-+\d.eE]+)"
    v = np.array([[float(x) for x in m] for m in re.findall(rf"\(\s*{num}\s+{num}\s+{num}\s*\)", _section(text, "vertices"))])
    xy = v[:, :2]
    arcs = {}
    for a, b, *mid in re.findall(rf"arc\s+(\d+)\s+(\d+)\s*\(\s*{num}\s+{num}\s+{num}\s*\)", _section(text, "edges")):
        a, b = int(a), int(b)
        arcs[a, b] = _arc(xy[a], (float(mid[0]), float(mid[1])), xy[b])
        arcs[b, a] = arcs[a, b][::-1]
    tol = 1e-6 * float(np.ptp(xy, axis=0).max())

    def edge(a, b):
        return arcs.get((a, b), np.array([xy[a], xy[b]]))
    fluid = []
    for m in re.findall(r"hex\s*\(([\d\s]+)\)", _section(text, "blocks")):
        q = [int(i) for i in m.split()][:4]
        fluid.append(np.vstack([edge(q[i], q[(i + 1) % 4])[:-1] for i in range(4)]))
    roles = {p["name"]: p for p in patches}
    out = []
    for name, body in re.findall(r"(\w+)\s*\{(.*?)\}", _section(text, "boundary"), re.S):
        p = roles.get(name, {})
        role = "axis" if name == "axis" else p.get("role", "wall")
        pieces = []
        for f in re.findall(r"\(\s*(\d+\s+\d+\s+\d+\s+\d+)\s*\)", body):
            q = [int(i) for i in f.split()]
            ends: list[int] = []
            for i in q:                                    # a side face is a line in this view
                if not any(np.linalg.norm(xy[i] - xy[j]) <= max(tol, 2e-2 * abs(v[i, 2] - v[j, 2])) for j in ends):
                    ends.append(i)
            if len(ends) == 2:
                pieces.append(edge(*ends))
        out += [Boundary(name, role, _straightened(ln, 3 * tol), _velocity(p)) for ln in _joined(pieces, 3 * tol)]
    return Drawing(fluid, out)


# ── One drawing per analysis ─────────────────────────────────────────────────

def _shapes(analysis: dict) -> Drawing:
    from app.shapes import outline, validate
    spec, _ = validate(analysis.get("shapes"))
    L, H = spec["length"], spec["height"]
    U = next((bc["values"]["U"] for bc in analysis.get("boundary_conditions") or []
              if "inlet" in str(bc.get("patch_name")).lower() and (bc.get("values") or {}).get("U")), None)
    b = [Boundary("inlet", "inlet", np.array([[0, 0], [0, H]], float), tuple(U[:2]) if U else None),
         Boundary("outlet", "outlet", np.array([[L, 0], [L, H]], float)),
         Boundary("walls", "wall", np.array([[0, 0], [L, 0]], float)), Boundary("walls", "wall", np.array([[0, H], [L, H]], float))]
    for ob in spec["obstacles"]:
        if ob["shape"] == "circle":
            t = np.linspace(0, 2 * np.pi, 73)
            pts = np.asarray(ob["center"]) + ob["radius"] * np.column_stack([np.cos(t), np.sin(t)])
            pts[-1] = pts[0]
        else:
            pts = np.array([*outline(ob), outline(ob)[0]], float)
        b.append(Boundary("obstacles", "obstacle", pts))
    return Drawing([np.array([[0, 0], [L, 0], [L, H], [0, H]], float)], b)


def stl_triangles(data: bytes) -> np.ndarray:
    """(n, 3, 3) corner points of a binary or ASCII STL file."""
    if len(data) >= 84:
        n = int(np.frombuffer(data, "<u4", 1, 80)[0])
        if 0 < n and len(data) >= 84 + 50 * n:
            t = np.frombuffer(data, np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), n, 84)
            return t["v"].astype(float)
    v = re.findall(rb"^\s*vertex\s+(\S+)\s+(\S+)\s+(\S+)", data, re.M)
    if not v or len(v) % 3:
        raise ValueError("no triangles in the STL file")
    return np.array(v, float).reshape(-1, 3, 3)


def _stl(analysis: dict) -> Drawing | None:
    from app.generators import GENERATORS
    if not analysis.get("_stl_bytes"):
        return None
    ctx = GENERATORS[analysis["solver"]]()._build_context(analysis)
    x0, x1, y0, y1 = (float(ctx[f"bg_{k}"]) for k in ("xmin", "xmax", "ymin", "ymax"))
    U = _velocity({"U": ctx["inlet_U"]})
    b = [Boundary("inlet", "inlet", np.array([[x0, y0], [x0, y1]]), U), Boundary("outlet", "outlet", np.array([[x1, y0], [x1, y1]])),
         Boundary("top", "symmetry", np.array([[x0, y1], [x1, y1]])), Boundary("bottom", "symmetry", np.array([[x0, y0], [x1, y0]]))]
    return Drawing([np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])], b, solid=list(stl_triangles(analysis["_stl_bytes"])[:, :, :2]))


def _imported(mesh, roles: dict[str, str], analysis: dict) -> Drawing | None:
    """Boundary faces seen along z: faces seen edge-on are lines, the front plane is the fluid.  3-D: a plane cut."""
    from app.generators.base import BaseCaseGenerator
    from app.postprocess.cut import cut, flat_axis
    from app.postprocess.foam import FoamCase
    case = FoamCase(mesh.poly_mesh.parent.parent)
    size = float(np.ptp(case.points[:, :2], axis=0).max())
    speed_in = BaseCaseGenerator._get_inlet_speed(analysis.get("boundary_conditions") or [])
    fluid, out, seen = [], [], {p.name: p for p in mesh.patches}
    if flat_axis(case) != 2:
        openings = [n for n in case.boundary if roles.get(n) in ("inlet", "outlet")]
        c = cut(case, openings)
        for name, pieces in c.edges.items():
            role, n = roles.get(name, "wall"), np.asarray(seen[name].normal if name in seen else (0, 0, 0))[list(c.axes)]
            line = np.concatenate([pieces, np.full((len(pieces), 1, 2), np.nan)], axis=1).reshape(-1, 2)[:-1]
            out.append(Boundary(name, role, line, tuple(-n * speed_in) if role == "inlet" and speed_in and n.any() else None,
                                tuple(n) if name in openings else None))
        hidden = [n for n in openings if n not in c.edges]
        return Drawing(c.polygons, out, caption=c.text + (f" Not on this cut: {', '.join(hidden)}." if hidden else ""))
    for name in case.boundary:
        sl, segments = case.patch_faces(name), []
        for f in case.faces[sl]:
            q = case.points[f][:, :2]
            i, j = np.unravel_index(np.argmax(np.linalg.norm(q[:, None] - q[None], axis=2)), (len(q), len(q)))
            along = q[j] - q[i]
            if np.abs(np.cross(np.append(along, 0), np.column_stack([q - q[i], np.zeros(len(q))]))[:, 2]).max() < 1e-6 * size * np.linalg.norm(along):
                segments += [q[i], q[j], [np.nan, np.nan]]
            else:
                fluid.append(q)
        if segments:
            role, n = roles.get(name, "wall"), seen[name].normal if name in seen else (0, 0, 0)
            U = (-n[0] * speed_in, -n[1] * speed_in) if role == "inlet" and speed_in else None
            out.append(Boundary(name, role, np.array(segments[:-1], float), U))
    return Drawing(fluid, out) if fluid and out else None


def drawing(analysis: dict, mesh=None, roles: dict[str, str] | None = None) -> Drawing | None:
    """What the case of *analysis* will contain.  *mesh*, *roles*: the imported mesh and its roles.  None: nothing
    to draw (the STL file or mesh is no longer loaded)."""
    from app.generators import GENERATORS
    geometry = analysis.get("geometry_type")
    if geometry == "imported_mesh":
        d = _imported(mesh, roles or {}, analysis) if mesh is not None else None
    elif geometry == "stl_import":
        d = _stl(analysis)
    elif geometry == "shapes_2d":
        d = _shapes(analysis)
    else:
        gen = GENERATORS[analysis["solver"]]()
        ctx = gen._build_context(analysis)
        geometry = ctx["geometry_type"]
        d = _from_block_mesh(gen.render_geometry_block_mesh(geometry, ctx), ctx["patches"])
        if geometry == "dambreak":
            d.water = (float(ctx["x_water"]), float(ctx["y_water"]))
        if geometry == "cavity" and ctx.get("T_hot"):
            d.notes.update(hotWall=f"{float(ctx['T_hot']):g} K", coldWall=f"{float(ctx['T_cold']):g} K")
        elif geometry == "cavity":                          # driven by its lid: the side walls keep their names only
            for b in d.boundaries:
                b.role = "wall"
        if geometry == "backstep":
            xs, hs = float(ctx["xs"]), float(ctx["Hs"])
            d.lengths.append((xs, 0, xs, hs, f"step {length(hs)}"))
    if d:
        d.caption = d.caption or _CAPTIONS.get(geometry, "")
    return d


# ── Drawing it ───────────────────────────────────────────────────────────────

def length(v: float) -> str:
    """1.5 m, 2 cm, 0.4 mm."""
    unit, k = ("m", 1) if abs(v) >= 1 else ("cm", 100) if abs(v) >= 0.01 else ("mm", 1000)
    return f"{v * k:.3g} {unit}"


def speed(v: float) -> str:
    unit, k = ("m/s", 1) if abs(v) >= 0.1 else ("cm/s", 100) if abs(v) >= 0.01 else ("mm/s", 1000)
    return f"{v * k:.3g} {unit}"


def _body_text(b: Boundary) -> str:
    w, h = b.size
    r = np.linalg.norm(b.line - (b.line.min(0) + b.line.max(0)) / 2, axis=1)
    if len(b.line) > 20 and np.ptp(r) < 0.02 * r.mean():
        return f"D = {length(2 * r.max())}"
    sides = np.linalg.norm(np.diff(b.line, axis=0), axis=1)
    if len(sides) == 4 and np.ptp(sides) < 0.01 * sides.mean():
        angle = math.degrees(math.atan2(*(b.line[1] - b.line[0])[::-1])) % 90
        if 44 < angle < 46:                                  # a diamond: its size is the one across
            return f"square turned 45°,\n{length(w)} across"
        return f"{length(sides[0])} square" + (f",\nturned {angle:.0f}°" if 1 < angle < 89 else "")
    return f"{length(w)} × {length(h)}"


def _ends(b: Boundary) -> np.ndarray:
    """The two ends of a boundary's straight run: of its longest piece when it turns corners."""
    q = b.line
    if np.isnan(q).any():                                  # loose faces of an imported mesh: their overall extent
        lo, hi = np.nanmin(q, 0), np.nanmax(q, 0)
        p = q[~np.isnan(q[:, 0])]
        first = p[np.argmax(((p - p.mean(0)) ** 2).sum(1))]
        last = p[np.argmax(((p - first) ** 2).sum(1))]
        run = last - first
        if np.abs((p - first) @ [-run[1], run[0]]).max() < 1e-3 * (run @ run):               # a straight, maybe oblique, opening
            return np.array([first, last])
        # a wall that turns: the side of its box along which most of it runs, the bottom one if equal
        a, b = q[::3], q[1::3]
        run, near = np.linalg.norm(b - a, axis=1), .02 * (hi - lo).max()
        sides = [(1, lo[1]), (1, hi[1]), (0, lo[0]), (0, hi[0])]
        on = [(np.abs(a[:, k] - v) < near) & (np.abs(b[:, k] - v) < near) for k, v in sides]
        best = int(np.argmax([round(run[m].sum() / run.sum(), 2) for m in on]))
        if on[best].any():
            p = np.concatenate([a[on[best]], b[on[best]]])
            return np.array([p.min(0), p.max(0)])
        return np.array([lo, hi]) if np.ptp([lo, hi], axis=0).min() < 1e-6 * max(hi - lo) else np.array([lo, [hi[0], lo[1]]])
    i = int(np.argmax(np.linalg.norm(np.diff(q, axis=0), axis=1)))
    return q[i:i + 2]


def _paint(ax, d: Drawing, c: dict, sx: float, sy: float) -> None:
    """Fluid, water, bodies, boundaries and inflow arrows.  *sx*, *sy*: drawing units per metre."""
    from matplotlib.collections import PolyCollection
    from matplotlib.patches import Polygon
    k = np.array([sx, sy])
    ax.add_collection(PolyCollection([p * k for p in d.fluid], facecolors=c["fluid"], edgecolors=c["fluid"], linewidths=.6, zorder=1), autolim=False)
    if d.solid:
        ax.add_collection(PolyCollection([p * k for p in d.solid], facecolors=c["body"], edgecolors=c["body"], linewidths=.4, zorder=2), autolim=False)
    if d.water:
        w, h = d.water
        ax.add_patch(Polygon(np.array([[0, 0], [w, 0], [w, h], [0, h]]) * k, closed=True, fc=c["water"], ec="none", zorder=2))
    for b in d.bodies:
        ax.add_patch(Polygon(b.line * k, closed=True, fc=c["body"], ec="none", zorder=2))
    for b in d.boundaries:
        col, lw, ls = _STYLE.get(b.role, _STYLE["wall"])
        q = b.line * k
        ax.plot(q[:, 0], q[:, 1], color=c[col], lw=lw, ls=ls, solid_capstyle="round", solid_joinstyle="round",
                zorder=4 if b.role in ("inlet", "outlet") else 3)


def figure(d: Drawing, dark: bool = False, width: float = 9.0):
    """A matplotlib figure: the domain to scale, its boundaries, its dimensions and, for a small body, a close-up."""
    from matplotlib.figure import Figure
    c = DARK if dark else LIGHT
    x0, y0, x1, y1 = d.box
    L, H = x1 - x0, y1 - y0
    # to scale unless the domain is a thin strip, which would be a line: then the short side is enlarged and it says so
    thin = 0.08 if d.bodies or d.solid else 0.16                       # a stretched body misleads: only if unavoidable
    stretch = next((s for s in (1, 2, 5, 10, 20, 50, 100, 200, 500) if min(L, H) * s >= thin * max(L, H)), 1000)
    sx, sy = (stretch if H > L else 1), (stretch if L >= H else 1)
    W, V = L * sx, H * sy
    zoom = len(d.bodies) == 1 and stretch == 1 and max(d.bodies[0].size) < 0.14 * max(W, V)
    side = 2.7 if zoom else 0.0                                         # inches for the close-up
    ml, mr, mt, mb = 1.3, 1.2, .5, .72
    pw = width - ml - mr - side
    ph = pw * V / W
    if ph > 4.2:
        pw, ph = 4.2 * W / V, 4.2
    ph_box = max(ph, 2.0 if zoom else 0)
    fw, fh = ml + pw + mr + side, mt + ph_box + mb
    fig = Figure(figsize=(fw, fh), facecolor=c["card"])
    ax = fig.add_axes([ml / fw, (mb + (ph_box - ph) / 2) / fh, pw / fw, ph / fh])
    u = W / pw                                                          # drawing units per inch
    ax.set_xlim(x0 * sx, x0 * sx + W)
    ax.set_ylim(y0 * sy, y0 * sy + V)
    ax.axis("off")
    _paint(ax, d, c, sx, sy)
    for a in ax.get_children():
        a.set_clip_on(False)
    txt = dict(color=c["ink"], fontsize=9.5, zorder=6, clip_on=False)
    X0, Y0, X1, Y1 = x0 * sx, y0 * sy, x0 * sx + W, y0 * sy + V

    # inflow arrows, along each inlet, in the direction of the flow
    for b in d.boundaries:
        if not b.velocity:
            continue
        U = np.array(b.velocity)
        e = U / np.linalg.norm(U)
        if b.role != "inlet":                                           # a moving wall: one arrow along it, inside
            q = _ends(b).mean(0) * (sx, sy)
            q = q + .16 * u * np.sign([(X0 + X1) / 2 - q[0], (Y0 + Y1) / 2 - q[1]]) * (np.abs(e[::-1]) > .5)
            ax.annotate("", q + e * .6 * u, q - e * .6 * u, zorder=5, annotation_clip=False,
                        arrowprops=dict(arrowstyle="-|>", color=c["ink"], lw=1.5, shrinkA=0, shrinkB=0, mutation_scale=11))
            continue
        a0, a1 = _ends(b) * (sx, sy)
        n = int(np.clip(np.linalg.norm(a1 - a0) / u / .32, 1, 7))
        for t in (np.arange(n) + .5) / n:
            q = a0 + t * (a1 - a0)
            ax.annotate("", q + e * .36 * u, q, zorder=5, annotation_clip=False,
                        arrowprops=dict(arrowstyle="-|>", color=c["inlet"], lw=1.3, shrinkA=0, shrinkB=0, mutation_scale=9))

    # names on the outer boundaries, once per name and side
    axis = next((b for b in d.boundaries if b.role == "axis"), None)
    radial = None if axis is None else int(axis.size[0] > axis.size[1])            # 0: radius along x, 1: along y
    done = set()
    for b in sorted(d.boundaries, key=lambda b: -np.linalg.norm(b.size * (sx, sy))):
        if b.closed:
            continue
        a0, a1 = _ends(b) * (sx, sy)
        mid, run = (a0 + a1) / 2, abs(a1 - a0)
        name = b.name + (f"\n{d.notes[b.name]}" if b.name in d.notes else "")
        if b.velocity:
            name += f"\n{'moving at ' if b.role != 'inlet' else ''}{speed(math.hypot(*b.velocity))}"
            across = float(np.linalg.norm(b.size))
            if b.role == "inlet" and across < .99 * (H if run[1] > run[0] else L):       # its size is not the domain's
                name += f"\n{length(across)} {'radius' if radial == int(run[1] > run[0]) else 'high' if run[1] > run[0] else 'wide'}"
        elif b.role in _MEANING and b.name != "axis":
            name += f"\n({_MEANING[b.role]})"
        elif b.role == "axis":
            name = _MEANING["axis"]
        col = dict(txt, color=c[_STYLE.get(b.role, _STYLE["wall"])[0]] if b.role in ("inlet", "outlet", "hot_wall", "cold_wall") else c["ink"])
        if run[0] >= run[1]:
            top = b.outward[1] > 0 if b.outward else mid[1] > (Y0 + Y1) / 2
            if (b.name, top) in done or (b.name, not top) in done and b.role == "wall" and b.name == "walls":
                continue
            done.add((b.name, top))
            if radial == 0 and b.role == "inlet":                                       # beside its small source
                ax.text(X0 - .12 * u, mid[1], name, ha="right", va="center", linespacing=1.35, **col)
                continue
            ax.text(mid[0], mid[1] + (.09 if top else -.09) * u, name.replace("\n", "  "), ha="center", va="bottom" if top else "top", **col)
        else:
            left = b.outward[0] < 0 if b.outward else mid[0] < (X0 + X1) / 2
            if (b.name, left) in done or b.name == "walls":
                continue
            done.add((b.name, left))
            if b.role == "axis":
                ax.text(mid[0] - .12 * u, mid[1], name, rotation=90, ha="right", va="center", **col)
            else:
                ax.text(mid[0] + (-.12 if left else .12) * u, mid[1], name, ha="right" if left else "left", va="center", linespacing=1.35, **col)

    # overall dimensions
    dim = dict(arrowstyle="<->", color=c["faint"], lw=.9, shrinkA=0, shrinkB=0, mutation_scale=8)
    y = Y0 - .42 * u
    ax.annotate("", (X1, y), (X0, y), arrowprops=dim, annotation_clip=False)
    note = f"   (height drawn × {stretch})" if stretch > 1 and L >= H else f"   (width drawn × {stretch})" if stretch > 1 else ""
    ax.text((X0 + X1) / 2, y - .06 * u, ("radius " if radial == 0 else "") + length(L) + note, ha="center", va="top", **dict(txt, color=c["soft"]))
    x = X1 + .9 * u
    ax.annotate("", (x, Y1), (x, Y0), arrowprops=dim, annotation_clip=False)
    ax.text(x + .06 * u, (Y0 + Y1) / 2, ("radius " if radial == 1 else "") + length(H), rotation=90, ha="left", va="center", **dict(txt, color=c["soft"]))
    for ax0, ay0, ax1, ay1, text in d.lengths:
        off = .16 * u
        ax.annotate("", (ax1 * sx + off, ay1 * sy), (ax0 * sx + off, ay0 * sy), arrowprops=dim, annotation_clip=False, zorder=6)
        ax.text(ax0 * sx + off + .07 * u, (ay0 + ay1) / 2 * sy, text, ha="left", va="center", **dict(txt, color=c["soft"]))
    if d.water:
        w, h = d.water
        ax.text(w * sx / 2, h * sy / 2, f"water\n{length(w)} wide\n{length(h)} high", ha="center", va="center", **txt)
        ax.text((w + x1) / 2 * sx, (Y0 + Y1) / 2, "air", ha="center", va="center", **dict(txt, color=c["soft"]))

    if not zoom:
        bodies = [(b.line, _body_text(b)) for b in d.bodies]
        if d.solid:
            p = np.vstack(d.solid)
            bodies.append((p, " × ".join(length(v) for v in np.ptp(p, axis=0))))
        for i, (line, text) in enumerate(sorted(bodies, key=lambda x: x[0][:, 0].min())):   # below, above, below...
            lo, hi = line.min(0) * (sx, sy), line.max(0) * (sx, sy)
            ax.text((lo[0] + hi[0]) / 2, lo[1] - .08 * u if i % 2 else hi[1] + .08 * u, text, ha="center",
                    va="top" if i % 2 else "bottom", **dict(txt, fontsize=9))
        return fig
    body = d.bodies[0]
    m, half = (body.line.min(0) + body.line.max(0)) / 2, .95 * max(body.size)
    s = 1.95
    zx = fig.add_axes([(fw - side + .42) / fw, (mb + (ph_box - s) / 2) / fh, s / fw, s / fh], facecolor=c["fluid"])
    _paint(zx, d, c, 1, 1)
    zx.set_xlim(m[0] - half, m[0] + half)
    zx.set_ylim(m[1] - half, m[1] + half)
    zx.set_xticks([])
    zx.set_yticks([])
    for sp in zx.spines.values():
        sp.set_color(c["faint"])
    zx.text(m[0], body.line[:, 1].min() - .06 * half, _body_text(body), ha="center", va="top", **dict(txt, fontsize=9))
    fig.text((fw - side + .42) / fw, (mb + (ph_box + s) / 2 + .07) / fh, "Close-up: " + body.name, color=c["soft"], fontsize=9.5)
    from matplotlib.patches import Rectangle
    ax.add_patch(Rectangle(m - half, 2 * half, 2 * half, fill=False, ec=c["faint"], lw=1, zorder=5, clip_on=False))
    return fig


def png(d: Drawing, dark: bool = False) -> tuple[bytes, int]:
    """The figure as a sharp PNG and the width in pixels to show it at."""
    import io
    fig, buf = figure(d, dark), io.BytesIO()
    fig.savefig(buf, dpi=200, facecolor=fig.get_facecolor())
    return buf.getvalue(), round(fig.get_figwidth() * 96)
