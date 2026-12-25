"""Where the geometry comes from: the description, the user's SALOME mesh or the user's STL shape."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import streamlit as st

from app.mesh_import import import_unv
from app.stl_parser import stl_bounding_box

SOURCES = {"text": "From my text", "mesh": "My SALOME mesh (.unv)", "stl": "My STL shape"}
_OWN = {"mesh": "imported_mesh", "stl": "stl_import"}
_OWN_FILE = re.compile(r"\b(?:my|our|the (?:uploaded|imported|attached))\s+(?:own\s+)?(?:\w+\s+)?(?:mesh|stl)\b", re.I)


def source() -> str:
    return st.session_state.get("geometry_source") or "text"


def file_name(kind: str | None = None) -> str | None:
    """The file loaded for *kind* (the chosen source by default); None when there is none."""
    kind = kind or source()
    if kind == "mesh" and st.session_state.get("imported_mesh") is not None:
        return st.session_state.get("mesh_filename", "mesh.unv")
    if kind == "stl" and st.session_state.get("stl_bytes"):
        return st.session_state.get("stl_filename", "geometry.stl")
    return None


def own_geometry() -> str | None:
    """'imported_mesh' or 'stl_import' when the user's own file is chosen and loaded."""
    return _OWN[source()] if file_name() else None


def identity() -> tuple:
    """Changes when another source is chosen or another file is loaded."""
    kind = source()
    return kind, file_name(), st.session_state.get(f"{kind}_loaded", 0)


def described(who: tuple) -> str:
    kind, name, _ = who
    return "built by the app from your text" if kind == "text" else f"your {'mesh' if kind == 'mesh' else 'STL shape'} {name}"


def changed_since_analysis() -> bool:
    return st.session_state.get("analysis_source", identity()) != identity()


def render_changed() -> None:
    before, now = st.session_state["analysis_source"], identity()
    missing = f" Load your {'mesh' if now[0] == 'mesh' else 'STL file'} first." if now[0] != "text" and not now[1] else ""
    st.warning(f"**The geometry has changed since the analysis** (it was: {described(before)}).{missing} Click *Analyse my "
               "problem* again" + (", or go back to the previous choice." if before[0] != now[0] else "."), icon="⚠️")


def render_geometry_source() -> None:
    kind = st.radio("Geometry", list(SOURCES), format_func=SOURCES.get, horizontal=True, key="geometry_source")
    if kind == "text":
        st.caption("The app builds the geometry and the mesh from your description.")
        return
    if kind == "mesh" and not shutil.which("ideasUnvToFoam") and not file_name():
        st.info("Converting .unv files needs OpenFOAM. Start the app from a terminal where "
                "OpenFOAM is sourced (`source /usr/share/openfoam/etc/bashrc`).", icon="ℹ️")
        return
    name = file_name(kind)
    if name is None or st.session_state.get(f"{kind}_change"):
        _upload(kind, name)
    else:
        (_mesh_line if kind == "mesh" else _stl_line)(name)


def _upload(kind: str, name: str | None) -> None:
    n = st.session_state.get(f"{kind}_loaded", 0)              # a new, empty box after each file
    if kind == "mesh":
        f = st.file_uploader("In SALOME, give each boundary a group (inlet, outlet, walls…), then *File → Export → UNV*",
                             type=["unv"], key=f"unv_upload_{n}",
                             help="The groups become the boundaries of the case. The AI chooses their roles from the names and "
                                  "your description; you can correct them after the analysis.")
    else:
        f = st.file_uploader("The surface of a body: the app meshes the flow around it", type=["stl"], key=f"stl_upload_{n}",
                             help="Binary or ASCII STL, in metres. The mesh is made with snappyHexMesh in a box around the body. The name of "
                                  "the file is used for its boundary ('body.stl' → 'body').")
    if name and st.button(f"Keep {name}", key=f"{kind}_keep"):
        st.session_state[f"{kind}_change"] = False
        st.rerun()
    if f is None:
        return
    failed = st.session_state.get("upload_error") or (None, "")
    if failed[0] != f.file_id:                                 # every click reruns the page: read a bad file only once
        try:
            _load(kind, f.name, f.getvalue())
        except (RuntimeError, ValueError) as exc:
            failed = st.session_state["upload_error"] = (f.file_id, str(exc))
        else:
            st.session_state.update({f"{kind}_loaded": n + 1, f"{kind}_change": False})
            st.rerun()
    st.error(f"Could not read {f.name}: {failed[1]}", icon="🚨")


def _load(kind: str, name: str, data: bytes) -> None:
    if kind == "stl":
        st.session_state.update(stl_bbox=stl_bounding_box(data), stl_bytes=data, stl_name=Path(name).stem, stl_filename=name)
        return
    with st.spinner("Converting the mesh with ideasUnvToFoam…"):
        mesh = import_unv(data, name.rsplit(".", 1)[0])
    for k in ("mesh_roles", "mesh_role_notes"):
        st.session_state.pop(k, None)
    st.session_state.update(imported_mesh=mesh, mesh_filename=name, unv_bytes=data)


def _line(kind: str, text: str):
    """One line for the loaded file; returns the place of its details."""
    row = st.container(horizontal=True, vertical_alignment="center")
    row.markdown(text)
    details = row.popover("Details")
    if row.button("Change", key=f"{kind}_change_file", help="Load another file."):
        st.session_state[f"{kind}_change"] = True
        st.rerun()
    return details


def _extent(bbox) -> str:
    return " × ".join(f"{bbox[i + 1] - bbox[i]:.4g}" for i in (0, 2, 4)) + " m"


def _mesh_line(name: str) -> None:
    mesh = st.session_state["imported_mesh"]
    with _line("mesh", f"✅ **{name}** · {mesh.n_cells:,} cells · {_extent(mesh.bbox)}"):
        st.table([{"Group": p.name, "Faces": p.n_faces, "Area (m²)": f"{p.area:.4g}",
                   "Outward normal": "(" + ", ".join(f"{c:.2f}" for c in p.normal) + ")"} for p in mesh.patches])
    for n in mesh.notes:
        st.warning(n, icon="⚠️")


def _stl_line(name: str) -> None:
    b = st.session_state["stl_bbox"]
    with _line("stl", f"✅ **{name}** · {_extent(b)}"):
        st.markdown("The body goes from " + ", ".join(f"{a} = {b[2 * i]:.4g} to {b[2 * i + 1]:.4g} m" for i, a in enumerate("xyz")) + ".")
        st.markdown("The mesh extends 2 body sizes upstream and on each side, and 5 downstream. snappyHexMesh refines it "
                    "near the surface (2 levels) and adds 3 layers of thin cells.")


def render_file_not_used(description: str) -> None:
    """The text speaks of the user's own mesh, but the app is about to build one."""
    if source() == "text" and _OWN_FILE.search(description or ""):
        st.warning(f"**Your text speaks of your own mesh or STL file, but the geometry is set to *{SOURCES['text']}*.** "
                   "Choose your file under *Geometry* above to use it.", icon="⚠️")
