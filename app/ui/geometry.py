"""Setup tab: the geometry the case will contain, drawn to scale with its boundaries and dimensions."""

from __future__ import annotations

import streamlit as st

from app.geometry_view import GEOMETRY_LABELS, drawing, png
from app.ui.geometry_source import file_name


def _dark() -> bool:
    try:
        return st.context.theme.type == "dark"
    except Exception:                     # no browser (tests)
        return False


def render_geometry(slot, working: dict) -> None:
    """Fill *slot* with the drawing of *working*: the analysis with the edits of the parameter editor."""
    analysis, mesh, roles = dict(working), None, None
    geometry = analysis.get("geometry_type", "channel")
    if geometry == "imported_mesh":
        mesh, roles = st.session_state.get("imported_mesh"), st.session_state.get("mesh_roles")
    elif geometry == "stl_import":
        analysis.update(_stl_bytes=st.session_state.get("stl_bytes"), _stl_name=st.session_state.get("stl_name", "geometry"),
                        _stl_bbox=st.session_state.get("stl_bbox"))
    dark = _dark()
    key = (repr(working), dark, id(mesh), repr(roles), st.session_state.get("stl_filename"))
    if (st.session_state.get("_geometry_drawing") or (None,))[0] != key:       # every click reruns the page
        try:
            d = drawing(analysis, mesh, roles)
            shown = (*png(d, dark), d.caption) if d else None
        except Exception:                 # a missing picture must not hide the rest of the setup
            shown = None
        st.session_state["_geometry_drawing"] = (key, shown)
    shown = st.session_state["_geometry_drawing"][1]
    with slot.container():
        st.divider()
        own = geometry in ("imported_mesh", "stl_import") and file_name("mesh" if geometry == "imported_mesh" else "stl")
        st.subheader(f"Geometry: your {'mesh' if geometry == 'imported_mesh' else 'STL shape'} {own}" if own else
                     f"Geometry: {GEOMETRY_LABELS.get(geometry, geometry)}, built by the app")
        if shown is None:
            st.caption("No drawing is available for this geometry.")
            return
        image, width, caption = shown
        st.image(image, width=width)
        st.caption(" ".join(x for x in ("Drawn from the dimensions and boundaries that go into the case.", caption) if x))
