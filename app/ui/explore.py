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
from app.postprocess.measurements import compare, guess, metres, read_table
from app.postprocess.render import front_polygons, plot_cells

_AXES = "xyz"
_NAMES = {"p": "Pressure p", "p_rgh": "Pressure p_rgh (without the weight of the fluid)", "T": "Temperature T",
          "alpha.water": "Water fraction", "k": "Turbulent kinetic energy k", "epsilon": "Dissipation rate ε",
          "omega": "Specific dissipation rate ω", "nut": "Eddy viscosity νt", "rho": "Density"}
_COLOURS = {"p": "coolwarm", "p_rgh": "coolwarm", "T": "inferno", "alpha.water": "Blues", "k": "magma"}
_SERIES = {"Simulation": "#1f77d0", "Measurements": "#e8590c"}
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
    ends = line = problem = None
    if st.checkbox("Draw a profile: the values along a line", key=key("line")):
        ends = _line_boxes(r, plane, mesh, key)
        try:
            line = profile(r.case, name, time, *ends, values=values)
        except ValueError as exc:                 # it misses the mesh
            problem = str(exc)
    title = f"{label} at t = {float(time):g}"
    axis_label = f"{label} [{unit}]" if unit else label
    with picture:
        _picture(r.case, mesh, plane, shown, title, axis_label, "RdBu_r" if component is not None else
                 _COLOURS.get(name, "viridis"), ends, line)
        notes = ([plane.text] if plane else []) + \
                (["The pressure is divided by the density: multiply it by the density to get Pa."]
                 if name in ("p", "p_rgh") and unit == "m²/s²" else [])
        if ends and not _in_plane(r.case, plane, ends):
            dot, corners = _crossing(plane, ends), np.vstack(mesh[0])
            seen = dot is not None and np.all((corners.min(0) <= dot[list(plane.axes)]) & (dot[list(plane.axes)] <= corners.max(0)))
            notes.append("The line of the profile is not in this plane: " + (
                "the red dot is where it goes through it." if seen else "it does not reach it." if dot is None else
                "it goes through it beside the mesh."))
        if notes:
            st.caption(" ".join(notes))
    if problem:
        st.warning(problem, icon="⚠️")
    elif line:
        _profile(line, name, component, time, axis_label, unit, ends, key)


def _in_plane(case, plane, ends) -> bool:
    return plane is None or max(abs(p[plane.normal] - plane.position) for p in ends) < 1e-3 * np.ptp(case.points, axis=0).max()


def _crossing(plane, ends) -> np.ndarray | None:
    """Where the line goes through the plane."""
    a, b = np.array(ends, float)
    k = plane.normal
    if a[k] == b[k]:
        return None
    s = (plane.position - a[k]) / (b[k] - a[k])
    return a + s * (b - a) if 0 <= s <= 1 else None


def _picture(case, mesh, plane, values, title, label, colours, ends, line=None) -> None:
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
    if ends and _in_plane(case, plane, ends):
        _draw_line(ax, np.array(ends, float)[:, [right, up]], line.inside if line else [])
    elif ends and (dot := _crossing(plane, ends)) is not None:
        ax.plot(dot[right], dot[up], "o", color="red", ms=7, mec="white", mew=1)      # cut off if it is beyond the picture
    fig.tight_layout()
    st.pyplot(fig)


def _draw_line(ax, p: np.ndarray, inside: list[tuple[float, float]]) -> None:
    """The line of the profile: solid where it is in the mesh, dotted elsewhere.  A line that goes far beyond
    the mesh is cut off at the edge of the picture, which grows by a tenth at most."""
    for lim, set_lim, q in ((ax.get_xlim(), ax.set_xlim, p[:, 0]), (ax.get_ylim(), ax.set_ylim, p[:, 1])):
        size = 0.1 * max(np.ptp(ax.get_xlim()), np.ptp(ax.get_ylim()))
        lo, hi = max(min(lim[0], q.min() - size / 2), lim[0] - size), min(max(lim[1], q.max() + size / 2), lim[1] + size)
        set_lim(lo if q.min() < lim[0] else lim[0], hi if q.max() > lim[1] else lim[1])
    ax.plot(p[:, 0], p[:, 1], ":", color="red", lw=1.2)
    length = np.linalg.norm(p[1] - p[0])
    for part in inside:
        q = p[0] + np.outer(np.array(part) / length, p[1] - p[0])
        ax.plot(q[:, 0], q[:, 1], "-", color="red", lw=2)
    x, y = ax.get_xlim(), ax.get_ylim()
    for q, text, side in zip(p, ("start", "end"), (-1, 1)):           # on either side of the line, inside the picture
        side = -side if not 0.08 < (q[0] - x[0]) / (x[1] - x[0]) + 0.04 * side < 0.92 else side
        if x[0] <= q[0] <= x[1] and y[0] <= q[1] <= y[1]:
            ax.plot(*q, "o", color="red", ms=4, mec="white", mew=0.6, clip_on=False)
            ax.annotate(text, q, xytext=(5 * side, -9 if q[1] > np.mean(y) else 3), textcoords="offset points", color="red",
                        fontsize=8, ha="left" if side > 0 else "right", bbox={"fc": "white", "ec": "none", "alpha": 0.75, "pad": 1})


def _default_line(r: _Results, plane, mesh) -> tuple[list[float], list[float]]:
    """Straight across the picture, halfway along its longer side, from one edge of the mesh to the other."""
    corners = np.vstack(mesh[0])
    lo, hi = corners.min(0), corners.max(0)
    right, up = plane.axes if plane else (0, 1)
    along, across = (0, 1) if hi[0] - lo[0] >= hi[1] - lo[1] else (1, 0)

    def widest(axis: int, polygons) -> list[float]:       # the plane can cut the mesh in several places: take one
        parts: list[list[float]] = []
        for a, b in sorted((q[:, axis].min(), q[:, axis].max()) for q in polygons):
            if parts and a <= parts[-1][1] + 1e-6 * (hi - lo).max():
                parts[-1][1] = max(b, parts[-1][1])
            else:
                parts.append([a, b])
        return max(parts, key=lambda q: q[1] - q[0])

    middle = sum(widest(along, mesh[0])) / 2
    edges = widest(across, [q for q in mesh[0] if q[:, along].min() <= middle <= q[:, along].max()])
    start = np.zeros(3)
    if plane:
        start[plane.normal] = plane.position
    elif not r.wedge:
        start[2] = (r.case.points[:, 2].min() + r.case.points[:, 2].max()) / 2
    start[(right, up)[along]] = middle
    end = start.copy()
    start[(right, up)[across]], end[(right, up)[across]] = edges
    zero = 1e-9 * (hi - lo).max()                 # rounding errors of the mesh: 0, not -6e-18
    return tuple([float(f"{v:.6g}") if abs(v) > zero else 0.0 for v in q] for q in (start, end))


def _line_boxes(r: _Results, plane, mesh, key) -> tuple[list[float], list[float]]:
    """The two ends of the line.  It goes across the plane shown, until the user types an end: then the whole
    line stays where it is when the plane changes."""
    own = st.session_state.get(key("own_line"))
    ends = own or _default_line(r, plane, mesh)
    where = "own" if own else f"{plane.normal}_{plane.position}" if plane else ""
    turn = st.session_state.get(key("line_turn"), 0)
    free = [i for i in range(3) if i != r.flat and not (r.wedge and i == 2)]
    lo, hi = r.case.points.min(0), r.case.points.max(0)
    out = []
    for name, point in zip(("Start", "End"), ends):
        point = list(point)
        for box, i in zip(st.columns(len(free)), free):
            point[i] = float(box.number_input(f"{name} {_AXES[i]} [m]", value=point[i], step=float(hi[i] - lo[i]) / 50, format="%.5g",
                                              key=key(f"{name}{i}_{where}_{turn}"),
                                              help=f"The mesh goes from {lo[i]:.4g} to {hi[i]:.4g} m along {_AXES[i]}."))
        out.append(point)
    if out != [list(p) for p in ends]:
        st.session_state[key("own_line")] = tuple(out)
        own = out

    def reset() -> None:
        st.session_state[key("own_line")] = None
        st.session_state[key("line_turn")] = turn + 1

    if own:
        st.button("Put the line back across the plane shown", key=key("line_reset"), on_click=reset)
    return out[0], out[1]


def _profile(line, name, component, time, axis_label, unit, ends, key) -> None:
    a, b = np.array(ends)
    length = np.linalg.norm(b - a)
    moving = np.nonzero(np.abs(b - a) > 1e-9 * length)[0]
    if len(moving) == 1:                          # along x, y or z: show that coordinate
        k = moving[0]
        first, last, along = a[k], b[k], _AXES[k]
        xtitle = f"{along} [m]"
    else:
        first, last, along = 0.0, length, "distance"
        xtitle = "distance from the start [m]"
    x = first + line.distance / length * (last - first)
    y = _pick(line.values, component)
    ok = ~np.isnan(y)
    df = pd.DataFrame({"x": x, "y": y, "part": np.cumsum(~ok), "series": "Simulation"})[ok]
    # the whole line, in grey where it is outside the mesh
    marks = np.concatenate([[0], np.ravel(line.inside), [length]]).reshape(-1, 2)
    marks = marks[np.diff(marks)[:, 0] > 1e-3 * length] / length * (last - first) + first
    scale = alt.Scale(domain=sorted([float(first), float(last)]), nice=False)
    chart = st.container()
    column = name if line.values.ndim == 1 else f"|{name}|" if component is None else f"{name}{_AXES[component]}"
    points = _measurements(along, xtitle, column, axis_label, key)
    colour = alt.Color("series:N", legend=alt.Legend(orient="top", title=None) if points is not None else None,
                       scale=alt.Scale(domain=list(_SERIES), range=list(_SERIES.values())))
    curve = alt.Chart(df).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=18)).encode(
        x=alt.X("x:Q", title=xtitle, scale=scale), y=alt.Y("y:Q", title=axis_label, scale=alt.Scale(zero=False)),
        detail="part:N", order="x:Q", color=colour,
        tooltip=[alt.Tooltip("x:Q", title=xtitle, format=".4g"), alt.Tooltip("y:Q", title=axis_label, format=".4g")])
    if len(marks):
        grey = alt.Chart(pd.DataFrame(marks, columns=["from", "to"])).mark_rect(color="#888888", opacity=0.2) \
            .encode(x=alt.X("from:Q", title=xtitle, scale=scale), x2="to:Q")
        curve = grey + curve
    if points is not None:
        shown = points[points["x"].between(*sorted([first, last]))]
        curve = curve + alt.Chart(shown).mark_point(size=45, strokeWidth=1.8, filled=False).encode(
            x=alt.X("x:Q", title=xtitle, scale=scale), y=alt.Y("y:Q", title=axis_label), color=colour,
            tooltip=[alt.Tooltip("x:Q", title=xtitle, format=".4g"), alt.Tooltip("y:Q", title="measured", format=".4g")])
    chart.altair_chart(curve.properties(height=300), width="stretch")
    text = f"{len(df)} points: one in each cell the line crosses, plus the boundary value where it meets a wall or an opening."
    if len(marks):
        text += f" Grey: {100 * line.outside:.0f} % of the line is outside the mesh, so there is no value."
    chart.caption(text)
    if points is not None:
        _differences(line, y, points, (first, last, length), xtitle, axis_label, unit, name, time, key)
    st.download_button("Download the profile (CSV)", _csv(line, name, unit), key=key("csv"),
                       file_name=f"profile_{name}_t{float(time):g}.csv", mime="text/csv")


def _measurements(along: str, xtitle: str, column: str, axis_label: str, key) -> pd.DataFrame | None:
    """Measured points read from a file: columns x (as on the curve) and y."""
    file = st.file_uploader("Compare with measurements: a table with a position and a value (CSV or text file)",
                            type=["csv", "txt", "dat"], key=key("measured"))
    if file is None:
        return None
    try:
        table = read_table(file.getvalue())
    except ValueError as exc:
        st.warning(str(exc), icon="⚠️")
        return None
    names = list(table)
    own = lambda n: key(f"{n}_{file.file_id}")    # noqa: E731  (another file: new guesses)
    one = st.columns(2)
    where = guess(names, along)
    where = one[0].selectbox("Column of the positions", names, index=names.index(where), key=own("mx"))
    value = guess(names, column, where)
    value = one[1].selectbox(f"Column of the values ({axis_label})", names, index=names.index(value), key=own(f"my_{column}_{where}"))
    two = st.columns(3)
    factor = two[0].number_input("1 in the position column = … m", value=metres(where), format="%.6g", key=own(f"mf_{where}"),
                                 help="0.001 for millimetres. If the positions are divided by a length, such as r/D, that length in metres.")
    shift = two[1].number_input(f"Position 0 is at {xtitle.replace(' [m]', '')} = … m", value=0.0, format="%.6g", key=own(f"ms_{along}"),
                                help="For positions counted from an axis or a wall: where that axis or wall is on the curve above.")
    scale = two[2].number_input("Multiply the values by", value=1.0, format="%.6g", key=own("mv"),
                                help="If the values are divided by a reference, such as U/U0, that reference.")
    points = pd.DataFrame({"x": table[where] * factor + shift, "y": table[value] * scale, "series": "Measurements"}).dropna()
    if table.attrs["skipped"]:
        st.caption(f"{table.attrs['skipped']} lines of the file were not read: they are not rows of numbers like the others.")
    return points.reset_index(drop=True)


def _differences(line, y, points, axis, xtitle, axis_label, unit, name, time, key) -> None:
    first, last, length = axis
    x, measured = points["x"].to_numpy(), points["y"].to_numpy()
    c = compare(line, y, (x - first) / (last - first) * length, measured)
    if c is None:
        st.warning(f"None of the {len(points)} measured points can be compared with the simulation: they are at {xtitle.replace(' [m]', '')} = "
                   f"{x.min():.4g} to {x.max():.4g} m, and the line goes from {min(first, last):.4g} to {max(first, last):.4g} m. "
                   "Check the length unit and where position 0 is.", icon="⚠️")
        return
    used, u = ~np.isnan(c.simulated), f" {unit}" if unit else ""
    largest = np.abs(measured[used]).max()
    text = (f"**{used.sum()} of {len(points)} measured points compared.** Typical difference (RMS): **{c.rms:.3g}{u}**"
            + (f", {100 * c.rms / largest:.2g} % of the largest measured value" if largest > 0 else "")
            + f". On average the simulation is {abs(c.mean):.2g}{u} {'above' if c.mean > 0 else 'below'} the measurements. Largest "
              f"difference: {c.simulated[c.worst] - measured[c.worst]:+.3g}{u} at {xtitle.replace(' [m]', '')} = {x[c.worst]:.4g} m.")
    st.markdown(text)
    if not used.all():
        st.caption(f"{(~used).sum()} points are left out: they are outside the mesh or the line, or between a boundary and the middle of the first cell, "
                   "where the simulation has no profile.")
    table = pd.DataFrame({xtitle: x, f"measured{' [' + unit + ']' if unit else ''}": measured, "simulation": c.simulated,
                          "simulation - measured": c.simulated - measured})
    st.download_button("Download the comparison (CSV)", table.to_csv(index=False, float_format="%.6g"), key=key("compare"),
                       file_name=f"comparison_{name}_t{float(time):g}.csv", mime="text/csv")


def _csv(line, name: str, unit: str) -> str:
    u = f" [{unit}]" if unit else ""
    table = {"distance [m]": line.distance, **{f"{x} [m]": line.points[:, i] for i, x in enumerate(_AXES)}}
    if line.values.ndim == 1:
        table[f"{name}{u}"] = line.values
    else:                                         # a vector: all of it, whatever is drawn
        table.update({f"{name}{x}{u}": line.values[:, i] for i, x in enumerate(_AXES)})
        table[f"|{name}|{u}"] = np.linalg.norm(line.values, axis=1)
    return pd.DataFrame(table).dropna().to_csv(index=False, float_format="%.6g")
