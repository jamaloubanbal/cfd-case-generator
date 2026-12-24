"""'Adjust Parameters' panel — returns the analysis with user overrides applied."""

from __future__ import annotations

import streamlit as st

from app import inlet_profile
from app.editor import apply_overrides, defaults_from_analysis
from app.generators.base import MAX_REFINEMENT, MIN_REFINEMENT

_TURB = ["laminar", "kEpsilon", "kOmegaSST", "SpalartAllmaras"]

# widget key → override key understood by app.editor.apply_overrides
_OVERRIDE_KEYS = {
    "pe_inlet_speed": "inlet_speed",
    "pe_nu": "nu",
    "pe_turb_model": "turb_model",
    "pe_inlet_profile": "inlet_profile",
    "pe_nx": "nx",
    "pe_ny": "ny",
    "pe_domain_x": "domain_x",
    "pe_domain_y": "domain_y",
    "pe_mesh_refinement": "mesh_refinement",
    "pe_n_cores": "n_cores",
    "pe_snappy_refine_min": "snappy_refine_min",
    "pe_snappy_refine_max": "snappy_refine_max",
    "pe_snappy_feature_level": "snappy_feature_level",
    "pe_snappy_n_layers": "snappy_n_layers",
    "pe_snappy_upstream": "snappy_upstream",
    "pe_snappy_downstream": "snappy_downstream",
    "pe_snappy_side": "snappy_side",
}


def _k(name: str) -> str:
    """Widget key for the current analysis.

    Deleting the widget values from session_state on a new analysis is not enough:
    the browser keeps the old widget values and sends them back on the next rerun,
    so a previous case's speed, viscosity or turbulence model leaked into the new
    one. A new suffix per analysis makes them brand-new widgets."""
    gen = st.session_state.get("editor_generation", 0)
    return name if gen == 0 else f"{name}_{gen}"


def _number(where, label: str, lo, hi, *, value, **kw):
    """number_input whose range always contains *value*.

    Defaults come from the LLM or the mesh sizer and can fall outside the usual
    range (e.g. nx = 4000 for a long rod-bundle channel); Streamlit raises in
    that case, so widen the bounds instead of crashing or silently clamping."""
    return where.number_input(label, min_value=min(lo, value), max_value=max(hi, value),
                              value=value, **kw)


def render_parameter_editor(analysis: dict) -> dict:
    """Render the editor and return a *working* analysis with overrides applied."""
    st.divider()
    defs = defaults_from_analysis(analysis)
    solver = analysis.get("solver", "")
    is_stl = analysis.get("geometry_type") == "stl_import"

    with st.expander("✏️ Adjust Parameters", expanded=False):
        st.caption("Override the LLM's values before generating. "
                   "Physics checks update automatically when you change a value.")

        st.markdown("**Flow**")
        c1, c2, c3 = st.columns(3)
        with c1:
            speed = float(defs["inlet_speed"] or 0.0)
            if speed > 0:
                _number(st, "Inlet speed (m/s)", 1e-4, 1e4,
                                value=min(max(speed, 1e-4), 1e4), format="%.4g", key=_k("pe_inlet_speed"),
                                help="Magnitude of the inlet velocity vector (direction is kept).")
            else:                    # dam break, natural convection, closed cavity: nothing to edit
                st.session_state.pop(_k("pe_inlet_speed"), None)
                st.caption("**Inlet speed:** none. This case has no inflow; the flow is driven "
                           "by gravity, buoyancy or a moving wall.")
        with c2:
            _number(st, "Kinematic viscosity ν (m²/s)", 1e-8, 1e-2,
                            value=float(defs["nu"]), format="%.3e", key=_k("pe_nu"),
                            help="Air ≈ 1.5 × 10⁻⁵  ·  Water ≈ 1 × 10⁻⁶")
        with c3:
            if solver != "interFoam":
                turb = defs["turb_model"] if defs["turb_model"] in _TURB else "kEpsilon"
                st.selectbox("Turbulence model", options=_TURB, index=_TURB.index(turb),
                             key=_k("pe_turb_model"),
                             help="laminar: low Re, no turbulence model · kEpsilon: internal flows · kOmegaSST: separation / external aero · "
                                  "SpalartAllmaras: attached external aero")
            else:
                st.markdown("*interFoam uses a laminar model.*")

        if speed > 0 and inlet_profile.supported(analysis):
            st.selectbox("Inlet profile", ["uniform", "developed"], key=_k("pe_inlet_profile"),
                         index=int(analysis.get("inlet_profile") == "developed"),
                         format_func={"uniform": "Uniform: the same speed over the whole inlet",
                                      "developed": "Fully developed: as after a long straight duct"}.get,
                         help="The inlet speed is the mean speed in both cases. Developed: parabolic when laminar, "
                              "logarithmic when turbulent.")
        if solver != "interFoam":
            r1, _ = st.columns([1, 2])
            _number(r1, "Wall roughness k_s (mm), 0 = smooth", 0.0, 100.0,
                            value=float(analysis.get("wall_roughness") or 0.0) * 1e3, step=0.01,
                            format="%.3g", key=_k("pe_roughness_mm"),
                            help="Equivalent sand-grain height (commercial steel ≈ 0.045 mm, cast iron ≈ "
                                 "0.26 mm, concrete ≈ 1 mm). Turbulent flow only: laminar friction "
                                 "does not depend on it.")

        if analysis.get("geometry_type") == "imported_mesh":
            st.markdown("**Mesh**")
            st.caption("Mesh imported from SALOME: change it in SALOME and import it again.")
        elif is_stl:
            _snappy_inputs(defs)
        else:
            _mesh_inputs(defs)

        st.markdown("**Parallel**")
        p1, p2 = st.columns([1, 3])
        with p1:
            _number(st, "CPU cores", 1, 256, step=1,
                            value=int(defs.get("n_cores", 1)), key=_k("pe_n_cores"),
                            help="1 = serial. >1 = MPI run: decomposePar → mpirun → reconstructPar.")
        with p2:
            n = int(st.session_state.get(_k("pe_n_cores"), 1))
            if n > 1:
                st.info(f"Allrun will run: `decomposePar` → `mpirun -np {n} {solver} -parallel` "
                        "→ `reconstructPar`", icon="⚙️")
            else:
                st.caption("Serial: `blockMesh` → solver")

    overrides = {out: st.session_state[_k(key)] for key, out in _OVERRIDE_KEYS.items()
                 if _k(key) in st.session_state}
    if _k("pe_roughness_mm") in st.session_state:
        overrides["wall_roughness"] = st.session_state[_k("pe_roughness_mm")] * 1e-3 or None
    if _k("pe_snappy_max_cells_m") in st.session_state:
        overrides["snappy_max_cells"] = int(st.session_state[_k("pe_snappy_max_cells_m")] * 1e6)
    # nx/ny/domain only apply to single-block meshes; drop stale values otherwise
    if not defs["single_block"]:
        for k in ("nx", "ny", "domain_x", "domain_y"):
            overrides.pop(k, None)
    return apply_overrides(analysis, overrides)


def _mesh_inputs(defs: dict) -> None:
    st.markdown("**Mesh**")
    if defs["single_block"]:
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            _number(st, "nx (streamwise cells)", 10, 2000, step=10,
                            value=int(defs["nx"]), key=_k("pe_nx"))
        with m2:
            _number(st, "ny (wall-normal cells)", 5, 1000, step=5,
                            value=int(defs["ny"]), key=_k("pe_ny"))
        with m3:
            _number(st, "Domain length x (m)", 1e-3, 1e4,
                            value=float(defs["domain_x"]), format="%.4g", key=_k("pe_domain_x"))
        with m4:
            _number(st, "Domain height y (m)", 1e-3, 1e4,
                            value=float(defs["domain_y"]), format="%.4g", key=_k("pe_domain_y"))
    else:
        st.caption(
            f"This geometry's mesh is sized from its own dimensions "
            f"({defs['domain_x']:.4g} m × {defs['domain_y']:.4g} m). Use the refinement factor "
            "to make the cells smaller or larger."
            + {"pipe": " At low turbulent Reynolds numbers the turbulence model fixes the cell size at the wall: "
                       "the factor then only changes the cells along the pipe.",
               "shapes_2d": " In turbulent flow the cells at the walls keep the size the turbulence model needs."
               }.get(defs["geometry_type"], "")
        )
        st.slider("Mesh refinement factor", min_value=MIN_REFINEMENT, max_value=MAX_REFINEMENT,
                  value=float(defs.get("mesh_refinement", 1.0)), step=0.25, key=_k("pe_mesh_refinement"),
                  help="2 = twice as many cells in each direction (≈4× in 2-D).")


def _snappy_inputs(defs: dict) -> None:
    st.markdown("**snappyHexMesh Refinement**")
    st.caption("The background mesh spans the STL bounding box × the expansion factors; "
               "snappyHexMesh then refines it towards the surface.")
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        _number(st, "Min refine level", 0, 6, step=1,
                        value=int(defs["snappy_refine_min"]), key=_k("pe_snappy_refine_min"))
    with s2:
        _number(st, "Max refine level", 1, 8, step=1,
                        value=int(defs["snappy_refine_max"]), key=_k("pe_snappy_refine_max"),
                        help="Each level halves the cell size.")
    with s3:
        _number(st, "Feature edge level", 1, 8, step=1,
                        value=int(defs["snappy_feature_level"]), key=_k("pe_snappy_feature_level"))
    with s4:
        _number(st, "Prism layers", 0, 10, step=1,
                        value=int(defs["snappy_n_layers"]), key=_k("pe_snappy_n_layers"),
                        help="0 disables boundary-layer cells.")
    s5, s6, s7, s8 = st.columns(4)
    with s5:
        _number(st, "Max cells (×10⁶)", 0.1, 50.0, step=0.5,
                        value=float(defs["snappy_max_cells"]) / 1e6, format="%.2g",
                        key=_k("pe_snappy_max_cells_m"))
    with s6:
        _number(st, "Upstream (×L)", 0.5, 20.0, step=0.5,
                        value=float(defs["snappy_upstream"]), format="%.1f", key=_k("pe_snappy_upstream"))
    with s7:
        _number(st, "Downstream (×L)", 0.5, 30.0, step=0.5,
                        value=float(defs["snappy_downstream"]), format="%.1f", key=_k("pe_snappy_downstream"))
    with s8:
        _number(st, "Side / top (×L)", 0.5, 20.0, step=0.5,
                        value=float(defs["snappy_side"]), format="%.1f", key=_k("pe_snappy_side"))
