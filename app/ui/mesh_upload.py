"""The user's own mesh: does it fit the text, and the boundary roles of its groups."""

from __future__ import annotations

import streamlit as st

from app.mesh_import import ROLES, check_roles, wrong_pipe_size
from app.ui.geometry_source import own_geometry


def render_size_warning(description: str) -> None:
    """Under the description, before the analysis: does the text belong to this mesh?"""
    mesh = st.session_state.get("imported_mesh") if own_geometry() == "imported_mesh" else None
    problem = wrong_pipe_size({p.name: p.diameter for p in mesh.patches}, description) if mesh is not None else None
    if problem:
        st.warning(f"**The text and the mesh do not match:** {problem}", icon="⚠️")


def render_role_editor(analysis: dict) -> None:
    """After the analysis: show the group → role mapping and let the user change it."""
    mesh = st.session_state.get("imported_mesh")
    roles = st.session_state.get("mesh_roles")
    if analysis.get("geometry_type") != "imported_mesh" or mesh is None or roles is None:
        return
    st.markdown("**Boundary roles of the imported mesh** (change a role if it is wrong)")
    rows = [{"Group": p.name, "Faces": p.n_faces, "Role": roles.get(p.name, "wall")} for p in mesh.patches]
    edited = st.data_editor(
        rows, key="role_editor", hide_index=True, disabled=["Group", "Faces"],
        column_config={"Role": st.column_config.SelectboxColumn("Role", options=list(ROLES), required=True)},
    )
    st.session_state["mesh_roles"] = {r["Group"]: r["Role"] for r in edited}
    for n in st.session_state.get("mesh_role_notes", []):
        st.caption(f"ℹ️ {n}")
    for problem in check_roles(st.session_state["mesh_roles"], analysis.get("solver", ""), mesh):
        st.warning(f"Boundary roles: {problem}.", icon="⚠️")
