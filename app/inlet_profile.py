"""
Inlet with a fully developed profile: the flow that a long duct upstream would deliver.

The inlet speed stays the *mean* speed; the profile across the inlet follows from the distance d to the
nearest wall (h: the largest such distance, the pipe radius or the half height of a channel).

* laminar: u ~ 1 - (1 - d/h)^2, the exact solution in a round pipe and between two plates;
* turbulent: the logarithmic law of the wall, with the friction velocity of Haaland's friction factor (rough
  walls included) and a linear sublayer next to the wall; k falls linearly from its wall value to the axis, and
  epsilon, omega and nuTilda follow from Nikuradse's mixing length.

For other cross-sections (a square duct, say) both are approximations.  Built-in geometries use OpenFOAM's
``fixedProfile`` condition; on an imported mesh every inlet face gets its value, scaled so that the mean over the
faces is exact.
"""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np

SOLVERS = ("simpleFoam", "pimpleFoam")
GEOMETRIES = ("channel", "pipe", "backstep", "t_junction", "rectangular_obstacle", "shapes_2d", "imported_mesh")
_KAPPA, _CMU = 0.41, 0.09


def supported(analysis: dict) -> bool:
    geometry = analysis.get("_own_geometry") or analysis.get("geometry_type")      # (the first: while sanitising)
    return analysis.get("solver") in SOLVERS and geometry in GEOMETRIES


NOT_AVAILABLE = ("**Inlet profile:** a developed (parabolic or turbulent) profile is available for incompressible flow in "
                 "channels, pipes, steps, T-junctions and imported meshes; this case has the same speed over the whole inlet.")


# ── What the description asks for ────────────────────────────────────────────

_SHAPE = r"(?:(?:fully[- ]|well[- ])?developed|parabolic|poiseuille|logarithmic|log[- ]law)"
_INLET = r"(?:inlets?|inflow|entrance|entry)\b(?![- ]+(?:length|region|effect|zone))"
_WORDS = r"(?:[\w-]+ ){0,3}"
_ASKED = [re.compile(p, re.I) for p in (             # searched one by one: a refused match must not hide another
    rf"\b{_SHAPE} {_WORDS}?(?:profile|flow|velocity|distribution)s? (?:is |are )?(?:\w+ )?(?:at|on|for|through) "
    rf"(?:the |its |both |each )?{_WORDS}?{_INLET}",
    rf"\b{_SHAPE} {_WORDS}?{_INLET}",
    rf"\b{_INLET}(?:[ ,:=(-]+[\w./^²-]+){{0,7}}?[ ,:=(]+{_SHAPE}\b",
    rf"\b(?:enter(?:s|ing)?|incoming)\b(?: [\w-]+){{0,6}}? {_SHAPE}\b",
    rf"\b{_SHAPE} {_WORDS}?(?:enters|entering)\b")]
_DENIED = re.compile(r"\b(?:not|never|without|until|till|before|become[s]?|becoming|reach(?:es)?|whether|"
                     r"distance|length|far|downstream|away|outlet|uniform|develops|want|see|point|from the)\b|n't\b", re.I)
_MAXIMUM = re.compile(r"\b(?:max(?:imum)?|peak|cent(?:re|er)[- ]?line|cent(?:re|er)|axis|axial) (?:inlet )?(?:velocity|speed)", re.I)


def asked_for(description: str | None) -> bool:
    """Whether the description asks for a developed (parabolic, ...) profile *at the inlet*."""
    for sentence in re.split(r"[.;\n]+(?:\s|$)", description or ""):
        for m in (m for pattern in _ASKED for m in pattern.finditer(sentence)):
            if not _DENIED.search(sentence[max(0, m.start() - 25):m.end()]):
                return True
    return False


def states_maximum(description: str | None) -> bool:
    return bool(_MAXIMUM.search(description or ""))


# ── The profile ──────────────────────────────────────────────────────────────

def friction_factor(re_h: float, rel_rough: float = 0.0) -> float:
    """Darcy friction factor of turbulent flow (Haaland)."""
    return (-1.8 * math.log10((rel_rough / 3.7) ** 1.11 + 6.9 / max(re_h, 2300.0))) ** -2


def fields(d, area, h: float, speed: float, nu: float, d_h: float, laminar: bool, ks: float = 0.0) -> dict:
    """u, k, epsilon, omega and nuTilda (arrays) at the wall distances *d*.

    *area*: the share of the cross-section each value stands for; the mean of u over it is *speed*.
    *d_h*: hydraulic diameter, 4 x area / length of its edge on walls."""
    d, area = np.clip(np.asarray(d, float), 0.0, h), np.asarray(area, float)
    eta = d / h
    if laminar:
        u = 1.0 - (1.0 - eta) ** 2
    else:
        ratio = math.sqrt(friction_factor(speed * d_h / nu, ks / d_h) / 8.0)       # u_tau / speed
        log = np.log(np.maximum(eta, 1e-9)) / _KAPPA
        y_plus = ratio * speed * d / nu
        u = np.clip(np.minimum(1.0 + ratio * (log - np.average(log, weights=area)), ratio * y_plus), 0.0, None)
    out = {"U": speed * u / np.average(u, weights=area)}
    if laminar:
        return out
    u_tau, floor = ratio * speed, 1e-4 * h
    y = np.maximum(d, floor)
    mix = h * (0.14 - 0.08 * (1 - y / h) ** 2 - 0.06 * (1 - y / h) ** 4)            # Nikuradse
    k_log = u_tau ** 2 * (1 / math.sqrt(_CMU) - 2.4 * eta)
    k = np.maximum(k_log * np.minimum(1.0, (y * u_tau / nu / 11.0) ** 2), 1e-6 * u_tau ** 2)      # less in the sublayer
    root = _CMU ** 0.25 * np.sqrt(k_log)
    out.update(k=k,
               epsilon=np.maximum(_CMU ** 0.75 * k ** 1.5 / mix, 2 * nu * k / y ** 2),
               omega=np.hypot(root / (math.sqrt(_CMU) * mix), 6 * nu / (0.075 * y ** 2)),
               nuTilda=root * mix)
    return out


# ── OpenFOAM boundary conditions ─────────────────────────────────────────────

_FIELDS = ("U", "k", "epsilon", "omega", "nuTilda")


def _vector(text: str) -> np.ndarray:
    return np.array([float(c) for c in text.strip("() ").split()])


def _value(name: str, x: float, direction) -> str:
    return "(" + " ".join(f"{x * c:.6g}" for c in direction) + ")" if name == "U" else f"{x:.6g}"


def _spans(ctx: dict) -> dict:
    """Built-in geometries: inlet patch -> (axis across the inlet, start, end, wall at the start too, height of
    the cell next to the wall)."""
    from app.generators.base import _first_cell_height
    geo, H, y1 = ctx["geometry_type"], ctx["domain_y"], float(ctx.get("_y1_actual") or 0.0)
    if geo == "pipe":
        return {"inlet": ("y", 0.0, ctx["pipe_r"] * ctx["pipe_cos_half"], False, y1)}
    if geo == "backstep":
        return {"inlet": ("y", ctx["Hs"], H, True, y1)}
    if geo == "t_junction":                                      # the branch has equal cells across
        return {"inlet1": ("y", 0.0, H, True, y1),
                "inlet2": ("x", ctx["xl"], ctx["xr"], True, (ctx["xr"] - ctx["xl"]) / ctx["nx_branch"])}
    if geo == "rectangular_obstacle":
        y1 = _first_cell_height(ctx["yo1"], ctx["ny_bot"], ctx["_y1_target"], both=True)
    return {"inlet": ("y", 0.0, H, True, y1)}


def _table_entries(span, U: np.ndarray, nu: float, laminar: bool, ks: float) -> dict:
    axis, a, b, both, y1 = span
    h = (b - a) / 2 if both else b - a
    near = np.concatenate([[0.0], np.geomspace(1e-4, 1.0, 50)]) * h                # distances to the wall
    if laminar:
        near = np.linspace(0.0, h, 51)
    edges = np.concatenate([[0.0], (near[1:] + near[:-1]) / 2, [h]])
    area = np.diff(edges) if both else np.diff(-(h - edges) ** 2)                  # plane, or rings of a pipe
    speed = float(np.linalg.norm(U))
    f = fields(near, area, h, speed, nu, 4 * h if both else 2 * h, laminar, ks)
    if 0 < y1 < h:
        # the solver takes the value at the centre of each face; next to the wall it is above the face's mean,
        # which gave up to 1.4 % too much flow
        y = (np.arange(200) + 0.5) / 200 * y1
        ring = np.ones(200) if both else h - y
        share = y1 / h if both else 1 - (1 - y1 / h) ** 2
        f["U"] = f["U"] / (1 + share * (np.interp(y1 / 2, near, f["U"])
                                        - np.average(np.interp(y, near, f["U"]), weights=ring)) / speed)
    x = np.concatenate([a + near, (b - near)[-2::-1]]) if both else (b - near)[::-1]
    out = {}
    for name, v in f.items():
        v = np.concatenate([v, v[-2::-1]]) if both else v[::-1]
        mean = _value(name, speed if name == "U" else float(np.average(f[name], weights=area)), U / speed)
        rows = " ".join(f"({p:.8g} {_value(name, q, U / speed)})" for p, q in zip(x, v))
        out[name] = (f"        type            fixedProfile;            // fully developed flow, mean speed {speed:.6g} m/s\n"
                     f"        profile         table ({rows});\n"
                     f"        direction       ({'1 0 0' if axis == 'x' else '0 1 0'});\n"
                     f"        origin          0;\n"
                     f"        value           uniform {mean};")
    return out


def wall_distance(case, patch: str, walls: list[str]) -> tuple[np.ndarray, float, float]:
    """(distance of each face of *patch* to the edges it shares with *walls*, the largest distance on the patch,
    the length of those edges); the length is 0 when the patch touches no wall."""
    def edges(faces):
        return {(min(a, b), max(a, b)) for f in faces for a, b in zip(f, np.roll(f, -1))}
    mine = case.faces[case.patch_faces(patch)]
    rim = edges(mine)
    rim &= set().union(*(edges(case.faces[case.patch_faces(w)]) for w in walls)) if walls else set()
    centres = case.face_centres[case.patch_faces(patch)]
    if not rim:
        return np.zeros(len(centres)), 0.0, 0.0
    ends = np.array(sorted(rim))
    a, ab = case.points[ends[:, 0]], case.points[ends[:, 1]] - case.points[ends[:, 0]]
    ab2 = (ab ** 2).sum(axis=1)

    def distance(p):
        t = np.clip(((p - a) * ab).sum(axis=1) / ab2, 0.0, 1.0)
        return math.sqrt(((p - a - t[:, None] * ab) ** 2).sum(axis=1).min())
    d = np.array([distance(p) for p in centres])
    corners = case.points[np.unique(np.concatenate(mine))]
    return d, max(d.max(), max(distance(p) for p in corners)), float(np.sqrt(ab2).sum())


def _face_entries(case, patch: str, walls: list[str], U: np.ndarray, nu: float, laminar: bool, ks: float) -> dict:
    d, h, edge = wall_distance(case, patch, walls)
    if not edge:
        raise ValueError(f"the inlet '{patch}' touches no wall, so a developed profile is not defined there: "
                         "choose a uniform inlet.")
    area = np.linalg.norm(case.face_areas[case.patch_faces(patch)], axis=1)
    speed = float(np.linalg.norm(U))
    out = {}
    for name, v in fields(d, area, h, speed, nu, 4 * area.sum() / edge, laminar, ks).items():
        kind = "vector" if name == "U" else "scalar"
        out[name] = (f"        type            fixedValue;              // fully developed flow, mean speed {speed:.6g} m/s\n"
                     f"        value           nonuniform List<{kind}> {len(v)}("
                     + " ".join(_value(name, x, U / speed) for x in v) + ");")
    return out


def add(ctx: dict, analysis: dict) -> None:
    """Give the inlet patches of *ctx* their developed profile, if *analysis* asks for one."""
    if analysis.get("inlet_profile") != "developed":
        return
    if not supported(analysis):
        raise ValueError(f"a developed inlet profile is not available for {analysis.get('solver')} with the "
                         f"'{analysis.get('geometry_type')}' geometry: choose a uniform inlet.")
    nu, laminar = float(ctx["nu"]), ctx["turb_model"] == "laminar"
    ks = float(ctx.get("wall_roughness") or 0.0)
    case = spans = None
    if ctx["geometry_type"] == "imported_mesh":
        from app.postprocess import FoamCase
        case = FoamCase(Path(analysis["_mesh_dir"]).parent.parent)
        walls = [p["name"] for p in ctx["patches"] if p["role"] in ("wall", "obstacle")]
    else:
        spans = _spans(ctx)
    for p in ctx["patches"]:
        U = _vector(p.get("U") or ctx["inlet_U"]) if p["role"] == "inlet" else np.zeros(3)
        if not U.any():
            continue
        entries = (_face_entries(case, p["name"], walls, U, nu, laminar, ks) if case
                   else _table_entries(spans[p["name"]], U, nu, laminar, ks))
        p["developed"] = {name: entries.get(name) for name in _FIELDS}
        ctx["developed_inlet"] = True
