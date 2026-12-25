"""The fields of a finished run: a picture on a plane, and the values along a line (Results tab)."""

from __future__ import annotations

import re
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from app.postprocess import FoamCase
from app.postprocess.cut import cut, flat_axis
from app.postprocess.line import profile
from app.postprocess.render import front_polygons, plot_cells

_AXES = "xyz"
_NAMES = {"p": "Pressure p", "p_rgh": "Pressure p_rgh (without the weight of the fluid)", "T": "Temperature T",
          "alpha.water": "Water fraction", "k": "Turbulent kinetic energy k", "epsilon": "Dissipation rate ε",
          "omega": "Specific dissipation rate ω", "nut": "Eddy viscosity νt", "rho": "Density"}
_COLOURS = {"p": "coolwarm", "p_rgh": "coolwarm", "T": "inferno", "alpha.water": "Blues", "k": "magma"}
_KEPT = 4                                         # fields kept in memory


class _Results:
    """The mesh and the last fields read, kept between two clicks (reading a large mesh takes seconds)."""

    def __init__(self, case_dir: Path):
        self.case = FoamCase(case_dir)
        self.times = [t for t in self.case.times() if float(t) > 0] or self.case.times()
        self._fields: dict[tuple[str, str], np.ndarray] = {}
        try:
            self.front, self.auto = front_polygons(self.case), None
        except ValueError:                        # 3-D, or a 2-D mesh that is not in the x-y plane
            self.front, self.auto = None, cut(self.case)
        self.flat = flat_axis(self.case)
        self.wedge = self.front is not None and any(b["type"] == "wedge" for b in self.case.boundary.values())

    def values(self, name: str, time: str) -> np.ndarray:
        if (name, time) not in self._fields:
            while len(self._fields) >= _KEPT:
                self._fields.pop(next(iter(self._fields)))
            self._fields[name, time] = self.case.field(name, time)
        return self._fields[name, time]

    def names(self, time: str) -> dict[str, tuple[str, str]]:
        """Cell fields written at *time*: name → (class, unit)."""
        out = {}
        for path in sorted((self.case.path / time).iterdir()):
            if path.is_file():
                with path.open(errors="replace") as f:
                    head = f.read(3000)
                kind = re.search(r"class\s+(volScalarField|volVectorField)\s*;", head)
                dims = re.search(r"\bdimensions\s*\[([^\]]*)\]", head)
                if kind:
                    out[path.name] = kind.group(1), _unit(dims.group(1) if dims else "")
        return out


def _unit(dimensions: str) -> str:
    """'0 2 -2 0 0 0 0' → 'm²/s²' ('' without a dimension)."""
    n = [float(v) for v in dimensions.split()][:4]
    if n[:4] == [1, -1, -2, 0]:
        return "Pa"
    power = {1: "", 2: "²", 3: "³"}
    up, down = [], []
    for e, u in zip(n, ("kg", "m", "s", "K")):
        if e:
            (up if e > 0 else down).append(u + power.get(abs(e), f"^{abs(e):g}"))
    return ("·".join(up) or "1") + ("/" + "·".join(down) if down else "") if up or down else ""


def _results(case_dir: Path) -> _Results:
    stamp = (str(case_dir), tuple(FoamCase(case_dir).times()))
    kept = st.session_state.get("results_fields")
    if kept is None or kept[0] != stamp:
        kept = st.session_state["results_fields"] = stamp, _Results(case_dir)
    return kept[1]


def _views(r: _Results, time: str) -> dict[str, tuple[str, int | None, str]]:
    """Choices of the field menu: label → (field, component or None, unit)."""
    fields = r.names(time)
    order = sorted(fields, key=lambda f: (f != "U", list(_NAMES).index(f) if f in _NAMES else 99, f))
    out = {}
    for f in order:
        kind, unit = fields[f]
        if kind == "volScalarField":
            out[_NAMES.get(f, f)] = f, None, unit
        else:
            out["Speed |U|" if f == "U" else f"|{f}|"] = f, None, unit
            for i, x in enumerate(_AXES):
                if i != r.flat and not (r.wedge and i == 2):
                    out[f"Velocity U{x}" if f == "U" else f"{f}{x}"] = f, i, unit
    return out


def _pick(values: np.ndarray, component: int | None) -> np.ndarray:
    if values.ndim == 1:
        return values
    return np.linalg.norm(values, axis=1) if component is None else values[:, component]


@st.fragment                                      # a click here does not read the rest of the page again
def render_fields(case_dir: Path) -> None:
    """The latest result as a picture, with the choice of field, time, plane and line."""
    try:
        _fields(case_dir)
    except Exception as exc:                      # no result written
        st.caption(f"Field picture not available for this case ({type(exc).__name__}).")


def _fields(case_dir: Path) -> None:
    r = _results(case_dir)
    key = lambda name: f"res_{name}_{case_dir.parent.name}"       # noqa: E731  (a new run starts from its own defaults)
    boxes = st.columns([3, 2, 2, 2] if r.front is None and r.flat is None else [3, 2, 4])
    time = boxes[1].selectbox("Time" if len(r.times) > 1 else "Result at", r.times[::-1], key=key("time"))
    views = _views(r, time)
    label = boxes[0].selectbox("Field", list(views), key=key("field"))
    name, component, unit = views[label]
    plane = r.auto
    if r.front is None and r.flat is None:        # 3-D: the plane can be chosen
        k = boxes[2].selectbox("Plane across", [0, 1, 2], index=r.auto.normal, format_func=lambda i: _AXES[i], key=key("axis"),
                               help="The plane is perpendicular to this direction.")
        lo, hi = (float(f(r.case.points[:, k])) for f in (np.min, np.max))
        at = boxes[3].number_input(f"at {_AXES[k]} [m]", lo, hi, r.auto.position if k == r.auto.normal else (lo + hi) / 2,
                                   step=(hi - lo) / 50, format="%.5g", key=key(f"at{k}"),
                                   help=f"The mesh goes from {lo:.4g} to {hi:.4g} m.")
        if (k, at) != (r.auto.normal, r.auto.position):
            try:
                plane = cut(r.case, at=(k, at))
            except ValueError:
                st.warning(f"The plane {_AXES[k]} = {at:.4g} m does not cross the mesh.", icon="⚠️")
                return
    values = r.values(name, time)
    shown = _pick(values, component)
    if np.ndim(shown) == 0 or len(shown) != r.case.n_cells:
        st.caption(f"{label} has no value per cell in this result.")
        return
    mesh = r.front if plane is None else (plane.polygons, plane.cells)
    picture = st.container()
    ends = None
    if st.checkbox("Draw a profile: the values along a line", key=key("line")):
        ends = _line_boxes(r, plane, mesh, key)
    title = f"{label} at t = {float(time):g}"
    axis_label = f"{label} [{unit}]" if unit else label
    with picture:
        _picture(r.case, mesh, plane, shown, title, axis_label, "RdBu_r" if component is not None else
                 _COLOURS.get(name, "viridis"), ends)
        notes = ([plane.text] if plane else []) + \
                (["The pressure is divided by the density: multiply it by the density to get Pa."]
                 if name in ("p", "p_rgh") and unit == "m²/s²" else [])
        if notes:
            st.caption(" ".join(notes))
    if ends:
        _profile(r, case_dir, name, component, time, values, label, axis_label, unit, plane, ends, key)


def _picture(case, mesh, plane, values, title, label, colours, ends) -> None:
    from matplotlib.figure import Figure          # not pyplot, which is not thread-safe
    w, h = np.ptp(np.vstack(mesh[0]), axis=0)
    fig = Figure(figsize=(9, 3.6 if plane is None else min(max(9 * h / w, 3.6), 6)))
    ax = fig.add_subplot()
    limit = max(np.abs(values[mesh[1]]).max(), 1e-300) if colours == "RdBu_r" else None      # white = zero
    plot_cells(ax, case, values, cmap=colours, label=label, mesh=mesh, vmin=limit and -limit, vmax=limit)
    right, up = plane.axes if plane else (0, 1)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel(f"{_AXES[right]} [m]")
    ax.set_ylabel(f"{_AXES[up]} [m]")
    if ends:
        p = np.array(ends)[:, [right, up]]
        ax.plot(p[:, 0], p[:, 1], "-o", color="red", lw=1.5, ms=4, mec="white", mew=0.6, clip_on=False)
        middle = np.mean([ax.get_xlim(), ax.get_ylim()], axis=1)
        for q, text, side in zip(p, ("start", "end"), (-1, 1)):       # on either side of the line, towards the inside
            ax.annotate(text, q, xytext=(5 * side, -9 if q[1] > middle[1] else 3), textcoords="offset points", color="red",
                        fontsize=8, ha="left" if side > 0 else "right", bbox={"fc": "white", "ec": "none", "alpha": 0.75, "pad": 1})
    fig.tight_layout()
    st.pyplot(fig)


def _line_boxes(r: _Results, plane, mesh, key) -> tuple[list[float], list[float]]:
    """The two ends of the line.  Default: straight across the picture, halfway along its longer side."""
    corners = np.vstack(mesh[0])
    lo, hi = corners.min(0), corners.max(0)
    right, up = plane.axes if plane else (0, 1)
    along, across = (0, 1) if hi[0] - lo[0] >= hi[1] - lo[1] else (1, 0)
    start = np.zeros(3)
    if plane:
        start[plane.normal] = plane.position
    elif not r.wedge:
        start[2] = (r.case.points[:, 2].min() + r.case.points[:, 2].max()) / 2
    start[(right, up)[along]] = (lo[along] + hi[along]) / 2
    end = start.copy()
    start[(right, up)[across]], end[(right, up)[across]] = lo[across], hi[across]
    free = [i for i in range(3) if i != r.flat and not (r.wedge and i == 2)]
    step = float((hi - lo).max()) / 50
    typed = st.session_state.setdefault(key("typed"), {})     # kept when the plane moves; the defaults follow it
    where = f"{plane.normal}_{plane.position}" if plane else ""
    out = []
    for name, point in (("Start", start), ("End", end)):
        for box, i in zip(st.columns(len(free)), free):
            default = typed.get((name, i), float(f"{point[i]:.6g}"))
            point[i] = box.number_input(f"{name} {_AXES[i]} [m]", value=default, step=step, format="%.5g", key=key(f"{name}{i}_{where}"))
            if point[i] != default:
                typed[name, i] = float(point[i])
        out.append([float(v) for v in point])
    return out[0], out[1]


def _profile(r, case_dir, name, component, time, values, label, axis_label, unit, plane, ends, key) -> None:
    try:
        line = profile(r.case, name, time, *ends, values=values)
    except ValueError as exc:
        st.warning(str(exc), icon="⚠️")
        return
    a, b = np.array(ends)
    moving = np.nonzero(np.abs(b - a) > 1e-9 * np.linalg.norm(b - a))[0]
    if len(moving) == 1:                          # along x, y or z: show that coordinate
        x, xtitle = line.points[:, moving[0]], f"{_AXES[moving[0]]} [m]"
    else:
        x, xtitle = line.distance, "distance from the start [m]"
    y = _pick(line.values, component)
    inside = ~np.isnan(y)
    df = pd.DataFrame({"x": x, "y": y, "part": np.cumsum(~inside)})[inside]
    st.altair_chart(alt.Chart(df).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=18)).encode(
        x=alt.X("x:Q", title=xtitle, scale=alt.Scale(zero=False)), y=alt.Y("y:Q", title=axis_label, scale=alt.Scale(zero=False)),
        detail="part:N", order="x:Q",
        tooltip=[alt.Tooltip("x:Q", title=xtitle, format=".4g"), alt.Tooltip("y:Q", title=axis_label, format=".4g")],
    ).properties(height=300), width="stretch")
    text = f"{len(df)} points: one in each cell the line crosses, plus the boundary value where it meets a wall or an opening."
    if line.outside > 1e-3:
        text += f" {100 * line.outside:.0f} % of the line is outside the mesh."
    if plane and max(abs(p[plane.normal] - plane.position) for p in ends) > 1e-3 * np.ptp(r.case.points):
        text += " The line is not in the plane shown: the picture shows where it is seen from the front."
    st.caption(text)
    st.download_button("Download the profile (CSV)", _csv(line, name, unit), key=key("csv"),
                       file_name=f"profile_{name}_t{float(time):g}.csv", mime="text/csv")


def _csv(line, name: str, unit: str) -> str:
    u = f" [{unit}]" if unit else ""
    table = {"distance [m]": line.distance, **{f"{x} [m]": line.points[:, i] for i, x in enumerate(_AXES)}}
    if line.values.ndim == 1:
        table[f"{name}{u}"] = line.values
    else:                                         # a vector: all of it, whatever is drawn
        table.update({f"{name}{x}{u}": line.values[:, i] for i, x in enumerate(_AXES)})
        table[f"|{name}|{u}"] = np.linalg.norm(line.values, axis=1)
    return pd.DataFrame(table).dropna().to_csv(index=False, float_format="%.6g")
