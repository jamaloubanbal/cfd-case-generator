"""Read-only summary of the (sanitised) LLM analysis."""

from __future__ import annotations

import streamlit as st

from app.ai_notes import FromText


def _fmt(value, spec: str) -> str:
    return format(value, spec) if isinstance(value, (int, float)) and not isinstance(value, bool) else "—"


def render_mesh(slot, working: dict) -> None:
    """Fill *slot* with the mesh the case will really have, after the edits of the parameter editor."""
    from app.mesh_info import real_mesh
    try:
        with slot, st.spinner("Counting the cells of the mesh…"):
            m = real_mesh(working)
    except Exception:                     # shown when the case is generated; the summary must stay visible
        slot.caption("The mesh is described once the case is generated.")
        return
    rows = {"Made with": m["tool"], "Cells": f"{m['cells']:,}" if m["cells"] else m["note"] or "known once it is made",
            "Domain": m["domain"]}
    rows = {k: v for k, v in rows.items() if v}
    slot.table({"Parameter": list(rows), "Value": list(rows.values())})


def render_analysis_summary(analysis: dict, notes: list[str]):
    """Draw the summary; returns the slot for the mesh, filled by ``render_mesh`` after the parameter editor."""
    st.divider()
    st.subheader("Analysis Summary")

    if analysis.get("_model_used"):
        st.caption(f"ℹ️ `{st.session_state.get('model', 'The selected model')}` was unavailable "
                   f"(busy or retired), so `{analysis['_model_used']}` answered instead.")
    unsupported = analysis.get("unsupported") or []
    if unsupported:
        st.error("**This case is not exactly what you described.** The generator cannot represent:\n"
                 + "\n".join(f"- {u}" for u in unsupported)
                 + "\n\nThe solver may still run, but it solves a different problem; the repair agent "
                   "cannot fix this.", icon="⚠️")
    st.info(f"**Solver:** `{analysis.get('solver', 'unknown')}`  \n"
            f"{analysis.get('solver_justification', '')}")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Fluid Properties**")
        fluid = analysis.get("fluid", {})
        st.table({
            "Property": ["Name", "Kinematic viscosity ν (m²/s)", "Density ρ (kg/m³)"],
            "Value": [fluid.get("name", "—"), _fmt(fluid.get("nu"), ".2e"), _fmt(fluid.get("rho"), ".3g")],
        })
        if analysis.get("Re") is not None:
            st.markdown(f"**Reynolds number:** `{analysis['Re']:.4g}`")
        if analysis.get("wall_roughness"):
            st.markdown(f"**Wall roughness:** k_s = `{analysis['wall_roughness'] * 1e3:.3g} mm`")
        if analysis.get("inlet_profile") == "developed":
            st.markdown("**Inlet:** fully developed profile (the inlet speed is its mean)")
        st.markdown(f"**Flow regime:** {'Transient' if analysis.get('is_transient') else 'Steady-state'}")

    with col2:
        st.markdown("**Mesh**")
        mesh_slot = st.empty()

    st.markdown("**Boundary Conditions**")
    bcs = analysis.get("boundary_conditions", [])
    if bcs:
        st.table([
            {
                "Patch": bc.get("patch_name", "—"),
                "Type": bc.get("type", "—"),
                "Values": ", ".join(f"{k}={v}" for k, v in (bc.get("values") or {}).items()
                                    if v is not None) or "—",
            }
            for bc in bcs
        ])
    else:
        st.markdown("*No boundary conditions extracted.*")

    schemes = analysis.get("numerical_schemes") or {}
    if schemes:
        with st.expander("Numerical Schemes (as suggested by the LLM)"):
            for key, val in schemes.items():
                if key != "justification":
                    st.markdown(f"- **{key}:** `{val}`")
            if "justification" in schemes:
                st.caption(schemes["justification"])
            st.caption("The generated case uses validated, solver-specific schemes from the templates.")

    asked = [n for n in notes if isinstance(n, FromText)]
    changed = [n for n in notes if not isinstance(n, FromText)]
    if asked:
        st.success("**Taken from your description:**\n" + "\n".join(f"- {n}" for n in asked), icon="📝")
    if changed:
        st.info("**Changed by the app** — where the AI's answer was implausible, incomplete or did not match your "
                "description:\n" + "\n".join(f"- {n}" for n in changed), icon="🛠️")

    warnings = analysis.get("warnings") or []
    if warnings:
        st.warning("**Assumptions made by the AI** (change the description if one is wrong):\n" + "\n".join(f"- {w}" for w in warnings))
    return mesh_slot
