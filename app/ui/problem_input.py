"""Problem description and the "Analyse" step."""

from __future__ import annotations

import streamlit as st

from app.llm import analyze_cfd_problem
from app.sanitize import AnalysisError, sanitize_analysis
from app.ui.geometry_source import identity, own_geometry, render_file_not_used, source
from app.ui.mesh_upload import render_size_warning

_STL_HINT = (
    "\n\n[Note: the user has uploaded a custom STL geometry. This is an external flow "
    "around a user-provided 3-D body. Choose a solver and boundary conditions appropriate "
    "for external aerodynamics. Set geometry_type to 'channel' — the actual geometry is "
    "meshed with snappyHexMesh.]"
)


def render_problem_input() -> None:
    """Description text area + Analyse button; runs and sanitises the analysis."""
    description = st.text_area(
        label="Problem Description",
        placeholder=(
            "Example: Steady-state airflow around a 2D cylinder at Re=200 with a freestream "
            "velocity of 1 m/s. The fluid is air at standard conditions."
        ),
        height=150,
        key="user_description",
    )

    render_file_not_used(description)
    render_size_warning(description)

    # Never disabled: the description and the API key only reach the app when their box loses the
    # focus, so a first click on a disabled button would be lost.
    if st.button("Analyse my problem", type="primary", key="btn_analyse"):
        if not st.session_state.get("ai_ready", False):          # set by the sidebar
            st.warning("Set up the AI model in the sidebar first (its status line says what is missing).", icon="🔑")
        elif not description.strip():
            st.warning("Describe your problem in the box above first.", icon="✏️")
        elif source() != "text" and own_geometry() is None:
            st.warning("Load your file under *Geometry* above first, or choose *From my text*.", icon="🧩")
        else:
            _run_analysis(description)


def _run_analysis(description: str) -> None:
    from app.mesh_import import map_roles, mesh_hint
    own = own_geometry()
    mesh = st.session_state["imported_mesh"] if own == "imported_mesh" else None
    error = None
    with st.spinner("Analysing your CFD problem..."):
        try:
            raw = analyze_cfd_problem(
                description + (mesh_hint(mesh) if mesh else _STL_HINT if own else ""),
                backend=st.session_state.get("backend", "claude"),
                model=st.session_state.get("model"),
                api_key=st.session_state.get("api_key"),
                base_url=st.session_state.get("base_url"),
                ollama_timeout=st.session_state.get("ollama_timeout", 300),
            )
            analysis, notes = sanitize_analysis(
                raw, description, own_geometry=own)
        except AnalysisError as exc:
            error = f"**The analysis could not be used:** {exc}"
        except RuntimeError as exc:
            error = f"**API error:** {exc}"
        except ValueError as exc:
            error = f"**Parsing error:** {exc}"
    # Report after the spinner has closed (st.stop() inside it left the spinner on screen)
    if error:
        st.error(error.replace("(--model)", "(Model field in the sidebar)")
                      .replace("--model, the sidebar, ", "the Model field in the sidebar, "))
        st.stop()

    if mesh is not None:
        if analysis["solver"] == "interFoam":
            st.error("Free-surface (interFoam) cases are not supported on imported meshes yet.")
            st.stop()
        analysis["_mesh_cells"] = mesh.n_cells
        with st.spinner("Mapping the mesh groups to boundary roles…"):
            roles, role_notes = map_roles(
                mesh.patches, description, backend=st.session_state.get("backend"),
                model=st.session_state.get("model"), api_key=st.session_state.get("api_key") or None,
                base_url=st.session_state.get("base_url"))
        st.session_state.update(mesh_roles=roles, mesh_role_notes=role_notes)

    st.session_state["analysis"] = analysis
    st.session_state["analysis_source"] = identity()
    st.session_state["analysis_notes"] = notes
    st.session_state["zip_bytes"] = None
    st.session_state.pop("case_explanation", None)
    st.session_state.pop("run_anyway", None)
    # Reset parameter-editor widgets so they pick up the new analysis: drop the old
    # values and give the widgets new keys (the browser would resend the old ones)
    for k in [k for k in st.session_state if k.startswith("pe_")]:
        del st.session_state[k]
    st.session_state["editor_generation"] = st.session_state.get("editor_generation", 0) + 1
    # The previous run's results belong to the previous case
    job = st.session_state.get("run_job")
    if job is not None and not job.running:
        for k in ("run_job", "run_review"):
            st.session_state.pop(k, None)
        st.query_params.pop("run", None)
