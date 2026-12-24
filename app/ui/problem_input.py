"""STL upload, problem description and the "Analyse" step."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from app import inlet_profile
from app.llm import analyze_cfd_problem
from app.sanitize import AnalysisError, sanitize_analysis
from app.stl_parser import stl_bounding_box

_STL_KEYS = ("stl_bytes", "stl_name", "stl_bbox", "stl_filename")

_STL_HINT = (
    "\n\n[Note: the user has uploaded a custom STL geometry. This is an external flow "
    "around a user-provided 3-D body. Choose a solver and boundary conditions appropriate "
    "for external aerodynamics. Set geometry_type to 'channel' — the actual geometry is "
    "meshed with snappyHexMesh.]"
)


def render_stl_upload() -> None:
    """Optional STL upload; stores bytes / name / bounding box in session state."""
    with st.expander("🗂 Upload STL geometry (optional — enables snappyHexMesh workflow)", expanded=False):
        st.caption(
            "Upload a surface STL file to generate a **snappyHexMesh** case around your geometry. "
            "The background mesh bounds are computed from the STL bounding box. Describe the "
            "flow physics below as usual — solver and BCs are still chosen by the LLM."
        )
        stl_file = st.file_uploader(
            "STL file", type=["stl"], key="stl_upload",
            help="Binary or ASCII STL. The file stem is used as the patch name ('body.stl' → 'body').",
        )
        if stl_file is not None:
            data = stl_file.read()
            try:
                bbox = stl_bounding_box(data)
            except ValueError as exc:
                st.error(f"Could not parse STL: {exc}", icon="🚨")
                return
            xmin, xmax, ymin, ymax, zmin, zmax = bbox
            st.session_state.update(
                stl_bytes=data, stl_name=Path(stl_file.name).stem,
                stl_bbox=bbox, stl_filename=stl_file.name,
            )
            st.success(
                f"**{stl_file.name}** loaded — {len(data):,} bytes  \n"
                f"Bounding box: x [{xmin:.4g}, {xmax:.4g}] ({xmax - xmin:.4g} m) · "
                f"y [{ymin:.4g}, {ymax:.4g}] ({ymax - ymin:.4g} m) · "
                f"z [{zmin:.4g}, {zmax:.4g}] ({zmax - zmin:.4g} m)",
                icon="✅",
            )
            st.info(
                "Background mesh extends **2× upstream**, **5× downstream** and **2× on each side** "
                "of the STL. snappyHexMesh refines to the surface (2 levels) and adds 3 prism layers.",
                icon="ℹ️",
            )
        elif "stl_bytes" in st.session_state:
            st.info(f"Using previously uploaded **{st.session_state.get('stl_filename', 'geometry.stl')}**. "
                    "Re-upload to replace, or clear below.")
            if st.button("Clear STL", key="clear_stl"):
                for k in _STL_KEYS:
                    st.session_state.pop(k, None)
                st.rerun()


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

    # Never disabled: the description and the API key only reach the app when their box loses the
    # focus, so a first click on a disabled button would be lost.
    if st.button("Analyse my problem", type="primary", key="btn_analyse"):
        if not st.session_state.get("ai_ready", False):          # set by the sidebar
            st.warning("Set up the AI model in the sidebar first (its status line says what is missing).", icon="🔑")
        elif not description.strip():
            st.warning("Describe your problem in the box above first.", icon="✏️")
        else:
            _run_analysis(description)


def _run_analysis(description: str) -> None:
    from app.mesh_import import map_roles, mesh_hint
    mesh = st.session_state.get("imported_mesh")
    has_stl = bool(st.session_state.get("stl_bytes")) and mesh is None   # an imported mesh wins
    error = None
    with st.spinner("Analysing your CFD problem..."):
        try:
            raw = analyze_cfd_problem(
                description + (mesh_hint(mesh) if mesh else _STL_HINT if has_stl else ""),
                backend=st.session_state.get("backend", "claude"),
                model=st.session_state.get("model"),
                api_key=st.session_state.get("api_key"),
                base_url=st.session_state.get("base_url"),
                ollama_timeout=st.session_state.get("ollama_timeout", 300),
            )
            analysis, notes = sanitize_analysis(raw, description)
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

    if has_stl:
        analysis["geometry_type"] = "stl_import"
        if analysis.get("inlet_profile") == "developed":         # an external flow: no duct upstream
            analysis["inlet_profile"] = "uniform"
            analysis["unsupported"] = (analysis.get("unsupported") or []) + [inlet_profile.NOT_AVAILABLE]
            notes = [n for n in notes if not n.startswith("Inlet: fully developed")]
    if mesh is not None:
        if analysis["solver"] == "interFoam":
            st.error("Free-surface (interFoam) cases are not supported on imported meshes yet.")
            st.stop()
        analysis.update(geometry_type="imported_mesh", _mesh_cells=mesh.n_cells)
        with st.spinner("Mapping the mesh groups to boundary roles…"):
            roles, role_notes = map_roles(
                mesh.patches, description, backend=st.session_state.get("backend"),
                model=st.session_state.get("model"), api_key=st.session_state.get("api_key") or None,
                base_url=st.session_state.get("base_url"))
        st.session_state.update(mesh_roles=roles, mesh_role_notes=role_notes)

    st.session_state["analysis"] = analysis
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
