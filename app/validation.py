"""
Physics-based pre-download validation checks.

``run_checks(analysis)`` returns a list of result dicts::

    {
        "level":  "ok" | "info" | "warning" | "error",
        "title":  str,   # short label (shown as bold header)
        "detail": str,   # one-sentence explanation with computed values
    }

All checks are purely computational — no file I/O, no network calls.
"""

import math
from app.naming import is_inlet_name

# ─────────────────────────────────────────────────────────────────────────────
# Physical constants
# ─────────────────────────────────────────────────────────────────────────────

# Speed of sound in air at ~20 °C, standard pressure  [m/s]
_C_SOUND_AIR: float = 343.0

# Blasius turbulent flat-plate skin-friction correlation:
#   Cf ≈ _CF_A × Re^_CF_B   (valid Re ~ 5×10⁵ – 10⁷)
_CF_A: float = 0.026
_CF_B: float = -1.0 / 7.0


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def run_checks(analysis: dict) -> list[dict]:
    """
    Run all physics validation checks on *analysis*.

    Parameters
    ----------
    analysis : dict
        Structured analysis dict as returned by ``analyze_cfd_problem``.

    Returns
    -------
    list[dict]
        Ordered list of check results, each with keys
        ``level``, ``title``, ``detail``.
    """
    checks: list[dict] = []

    # ── Extract common quantities ────────────────────────────────────────────
    solver       = analysis.get("solver") or ""
    turb         = analysis.get("turb_model") or "kEpsilon"
    geometry     = analysis.get("geometry_type") or "channel"
    fluid        = analysis.get("fluid") or {}
    nu           = float(fluid.get("nu") or 1.5e-5)
    rho          = float(fluid.get("rho") or 1.225)
    fluid_name   = (fluid.get("name") or "").lower()
    is_transient = bool(analysis.get("is_transient", False))
    char_len     = float(analysis.get("characteristic_length") or 1.0)

    bcs          = analysis.get("boundary_conditions") or []
    inlet_speed  = _get_inlet_speed(bcs)

    Re = analysis.get("Re")
    if Re is None and nu > 0 and inlet_speed > 1e-9:
        Re = inlet_speed * char_len / nu

    mp = _estimate_mesh(analysis, char_len)

    # ── 1. Reynolds number / flow regime ────────────────────────────────────
    if Re is not None:
        checks.append(_check_reynolds(float(Re), solver, turb, geometry))
        # Steady solver behind a bluff body: the wake sheds vortices above Re ≈ 50, so the
        # residuals oscillate and never converge (a Mach 0.5 example past a block did that).
        if (geometry in ("cylinder", "rectangular_obstacle") and float(Re) > 50
                and solver in ("simpleFoam", "rhoSimpleFoam")):
            alt = ("pimpleFoam (transient)" if solver == "simpleFoam" else
                   "a geometry without a bluff-body wake, or a transient compressible solver")
            checks.append(_r("warning", "Unsteady wake",
                             f"Re = {float(Re):.3g}: the wake of a {geometry.replace('_', ' ')} sheds "
                             f"vortices, so a steady solver ({solver}) will most likely not converge "
                             f"and its result is a non-physical average. Use {alt}."))

    # ── 2. Mach number (gases only; skip buoyant and two-phase) ─────────────
    if (
        _is_gas(rho, nu, fluid_name)
        and solver not in ("interFoam", "buoyantSimpleFoam")
    ):
        checks.append(_check_mach(inlet_speed, solver))

    # Imported meshes: the user built the mesh, so the generator's mesh estimates do not apply
    if geometry == "imported_mesh":
        if is_transient:
            checks.append(_r("info", "Courant number (imported mesh)",
                             "The time step adapts to maxCo; check the Courant number in the log."))
        checks.append(_r("info", f"Imported mesh ({int(analysis.get('_mesh_cells') or 0):,} cells)",
                         "Mesh made in SALOME: y⁺ and resolution are not estimated here; "
                         "checkMesh verifies its quality when the case runs."))
        return checks

    # ── 3. Wall y⁺ estimate (skip two-phase, buoyancy-driven, zero-speed) ───
    if (
        Re is not None
        and inlet_speed > 1e-9
        and solver not in ("interFoam", "buoyantSimpleFoam")
    ):
        checks.append(_check_yplus(float(Re), inlet_speed, nu, mp, turb))

    if analysis.get("wall_roughness") and Re and inlet_speed > 1e-9 and turb != "laminar":
        checks.append(_check_roughness(float(analysis["wall_roughness"]), float(Re), inlet_speed, nu))

    # ── 4. Courant number (transient solvers only) ───────────────────────────
    if is_transient:
        checks.append(_check_free_surface_step(char_len, mp) if solver == "interFoam" else _check_cfl(inlet_speed, mp))

    # ── 5. Mesh resolution adequacy ─────────────────────────────────────────
    laminar_duct = analysis.get("geometry_type") if analysis.get("turb_model") == "laminar" else None
    checks.append(_check_resolution(mp, Re, laminar_duct))

    return checks


# ─────────────────────────────────────────────────────────────────────────────
# Individual check functions — each returns a single result dict
# ─────────────────────────────────────────────────────────────────────────────

def _check_reynolds(Re: float, solver: str, turb: str, geometry: str) -> dict:
    """Validate flow regime and turbulence-model compatibility."""
    re_str = f"Re = {Re:.4g}"

    if turb == "laminar":
        if Re < 2_000:
            return _r("ok", f"Laminar regime ({re_str})",
                      "The flow is laminar and is solved without a turbulence model.")
        if Re < 4_000:
            return _r("warning", f"Transitional regime ({re_str})",
                      "Re is in the transitional range: a laminar solution may not be "
                      "representative. Compare against a RANS model.")
        return _r("warning", f"Turbulent flow with laminar model ({re_str})",
                  "Re > 4 000 is normally turbulent. A laminar simulation will "
                  "under-predict mixing and wall friction — choose a RANS model.")

    if Re < 1_000:
        return _r(
            "warning",
            f"Laminar regime ({re_str})",
            f"Re < 1 000: the flow is laminar. A RANS turbulence model will "
            "over-predict diffusion. Consider switching turbulenceProperties "
            "to simulationType laminar.",
        )

    if Re < 4_000:
        return _r(
            "warning",
            f"Transitional regime ({re_str})",
            f"Re is between 1 000 and 4 000: RANS models are unreliable in the "
            "transitional regime. Treat results qualitatively.",
        )

    # Turbulent — check model suitability for separation-prone geometries
    if (
        turb == "kEpsilon"
        and geometry in ("backstep", "rectangular_obstacle")
        and Re > 1e4
    ):
        return _r(
            "info",
            f"Turbulent — model tip ({re_str})",
            f"k-ε tends to overpredict turbulent mixing near flow separation "
            f"({geometry} geometry). k-ω SST usually gives better results here.",
        )

    return _r(
        "ok",
        f"Turbulent regime ({re_str})",
        f"Re is well inside the turbulent range and {turb} is an appropriate model.",
    )


def _check_roughness(ks: float, Re: float, inlet_speed: float, nu: float) -> dict:
    """Roughness regime from k_s⁺ = k_s·u_τ/ν (u_τ from a smooth-wall friction estimate)."""
    u_tau = inlet_speed * math.sqrt(0.026 * max(Re, 1e3) ** (-1 / 7) / 2)
    ksp = ks * u_tau / nu
    regime = ("hydraulically smooth: the roughness hides in the viscous sublayer" if ksp < 5 else
              "transitional: friction rises with roughness and still depends on Re" if ksp < 70 else
              "fully rough: friction no longer depends on Re")
    return _r("info", f"Rough walls (k_s = {ks * 1e3:.3g} mm, k_s⁺ ≈ {ksp:.0f})",
              f"Regime {regime}. Rough wall functions are used; the wall cells are kept taller "
              "than the roughness.")


def _check_mach(inlet_speed: float, solver: str) -> dict:
    """Check whether compressibility effects are significant."""
    Ma = inlet_speed / _C_SOUND_AIR
    ma_str = f"Ma = {Ma:.3f}"

    if solver in ("simpleFoam", "pimpleFoam") and Ma > 0.3:
        return _r(
            "error",
            f"Compressible flow ({ma_str})",
            f"Ma > 0.3 but solver is incompressible ({solver}). "
            "Density variations will be significant — switch to rhoSimpleFoam.",
        )

    if solver in ("simpleFoam", "pimpleFoam") and Ma > 0.1:
        err_pct = Ma ** 2 / 2 * 100
        return _r(
            "info",
            f"Mild compressibility ({ma_str})",
            f"Ma is between 0.1 and 0.3: incompressible assumption introduces "
            f"≈ {err_pct:.1f} % density error. Results are still usable but "
            "consider rhoSimpleFoam for higher accuracy.",
        )

    if solver == "rhoSimpleFoam" and Ma < 0.1:
        return _r(
            "info",
            f"Low Mach number ({ma_str})",
            "Ma < 0.1 with rhoSimpleFoam: a compressible solver is unnecessary "
            "here. simpleFoam converges faster at low Mach numbers.",
        )

    if solver == "rhoSimpleFoam":
        return _r(
            "ok",
            f"Compressible flow ({ma_str})",
            f"Ma = {Ma:.3f}: the density changes with the pressure, and rhoSimpleFoam computes it.",
        )

    return _r(
        "ok",
        f"Mach number OK ({ma_str})",
        f"Ma = {Ma:.3f} < 0.3: incompressible assumption is valid.",
    )


def _check_yplus(
    Re: float,
    inlet_speed: float,
    nu: float,
    mp: dict,
    turb: str,
) -> dict:
    """
    Estimate the wall y⁺ of the first mesh cell and compare with the
    valid range for the chosen wall function.

    Uses the Blasius turbulent flat-plate Cf correlation and the first-cell
    height of the generated (wall-graded) mesh.
    """
    if turb == "laminar":
        return _r("ok", "Wall treatment (laminar)",
                  "No wall functions: the laminar boundary layer is resolved directly by the mesh.")

    domain_y = mp["domain_y"]
    ny       = mp["ny"]

    # First wall-cell height of the generated mesh, including its wall grading
    # (falls back to uniform spacing if the generator could not report it)
    y1 = mp.get("y1") or domain_y / ny

    # Friction velocity u_τ = U × sqrt(Cf / 2)
    Cf    = _CF_A * (max(Re, 1_000) ** _CF_B)
    u_tau = inlet_speed * math.sqrt(max(Cf, 0.0) / 2.0)

    yplus = u_tau * y1 / nu if nu > 0 else 0.0
    label = f"y⁺ ≈ {yplus:.0f}"

    if turb == "SpalartAllmaras":
        # nutUSpaldingWallFunction: Spalding universal law, valid y⁺ = 1–300
        if yplus > 300:
            return _r(
                "warning",
                f"Wall resolution ({label})",
                f"y⁺ ≈ {yplus:.0f} exceeds 300: nutUSpaldingWallFunction (SA) "
                "becomes inaccurate. Refine the near-wall mesh (add grading or "
                "increase ny).",
            )
        return _r(
            "ok",
            f"Wall resolution ({label})",
            f"y⁺ ≈ {yplus:.0f}: within the valid range for "
            "nutUSpaldingWallFunction (1–300).",
        )

    else:
        # nutkWallFunction (kEpsilon, kOmegaSST): log-law, valid y⁺ = 30–300
        if yplus < 5:
            return _r(
                "info",
                f"Wall resolution ({label})",
                f"y⁺ ≈ {yplus:.0f}: the near-wall mesh is very fine. Standard "
                "wall functions target y⁺ = 30–300. Consider coarsening near "
                "walls or switching to a low-Re turbulence model.",
            )
        if yplus < 30:
            return _r(
                "warning",
                f"Wall resolution ({label})",
                f"y⁺ ≈ {yplus:.0f}: falls in the buffer layer (5 < y⁺ < 30). "
                "nutkWallFunction is inaccurate here. Refine to y⁺ < 5 "
                "(resolve sublayer) or coarsen to y⁺ > 30 (wall function regime).",
            )
        if yplus > 300:
            return _r(
                "warning",
                f"Wall resolution ({label})",
                f"y⁺ ≈ {yplus:.0f}: exceeds the valid range for nutkWallFunction "
                "(30–300). The near-wall cells are too coarse even with wall grading: "
                "increase the mesh refinement (or ny).",
            )
        return _r(
            "ok",
            f"Wall resolution ({label})",
            f"y⁺ ≈ {yplus:.0f}: within the valid range for nutkWallFunction (30–300).",
        )


def _check_cfl(inlet_speed: float, mp: dict) -> dict:
    """
    Estimate the Courant number using the same formula as PimpleFoamGenerator:
        Δt = 0.4 × Δx / U_inlet   →   CFL ≈ 0.4

    Because the generator derives Δt from a fixed CFL target, the CFL is
    always close to 0.4. This check makes the expected Δt visible to the user.
    """
    domain_x  = mp["domain_x"]
    nx        = mp["nx"]
    cell_dx   = domain_x / nx
    cfl_target = 0.4
    delta_t   = cfl_target * cell_dx / max(inlet_speed, 1e-9)
    cfl_est   = inlet_speed * delta_t / cell_dx

    return _r(
        "ok",
        f"Courant number (CFL ≈ {cfl_est:.2f})",
        f"Time step Δt ≈ {delta_t:.3g} s targets CFL ≈ {cfl_target}. "
        "PIMPLE outer correctors allow CFL > 1 — adjust nOuterCorrectors in "
        "system/fvSolution if needed.",
    )


def _check_free_surface_step(char_len: float, mp: dict) -> dict:
    """The water falls from rest: no inlet speed gives the time step, the speed of a gravity wave does."""
    from app.generators.inter_foam import InterFoamGenerator
    step = InterFoamGenerator.first_time_step(char_len, mp["domain_x"] / mp["nx"])
    return _r("ok", "Time step",
              f"The first time step is {step:.2g} s; the solver then adapts it so that the Courant number stays below 0.5.")


def _check_resolution(mp: dict, Re, laminar_duct: str | None = None) -> dict:
    """
    Estimate the number of mesh cells covering the boundary layer and flag
    if the resolution is likely inadequate.
    """
    nx     = mp["nx"]
    ny     = mp["ny"]
    real   = mp.get("real")
    if real and not real["cells"]:
        return _r("info", f"Mesh made by {real['tool']}",
                  real["note"] or "The number of cells is known once the mesh is made.")
    ncells = real["cells"] if real else nx * ny
    label  = f"{'' if real else '~'}{ncells:,} cells (2-D)"
    if real and real["tool"] == "gmsh":
        from app.shapes import MAX_CELLS
        if ncells > MAX_CELLS:
            return _r("error", label, f"More than the {MAX_CELLS:,} cells allowed here: lower the mesh refinement factor.")

    if laminar_duct in ("channel", "pipe") and ncells <= 500_000:
        # The laminar profile fills the duct: no thin layer to find, only cells across count.  Measured in a channel:
        # pressure loss 4.5 % low with 6 cells, 1.6 % with 10, 0.8 % with 14, 0.4 % with 20.
        across = ny if laminar_duct == "channel" else 2 * ny
        if across < 12:
            return _r("info", label, f"Only {across} cells across the {laminar_duct}: the pressure loss comes out a few percent too low. "
                                     "14 or more keep it within 1%.")
        return _r("ok", label, f"{across} cells across the {laminar_duct}: enough for the laminar velocity profile.")

    if Re is not None and not (real and real["tool"] == "gmsh"):       # gmsh sizes its wall cells itself
        Re_f = float(Re)
        # Turbulent BL thickness (Prandtl 1/7-power):  δ/L ≈ 0.37 Re^(-1/5)
        bl_frac      = 0.37 * (max(Re_f, 1_000) ** (-0.2))
        cells_in_bl  = bl_frac * ny
        if cells_in_bl < 3:
            return _r(
                "info",
                label,
                f"Estimated boundary layer spans ≈ {cells_in_bl:.1f} cells. "
                "Increase ny or add near-wall grading for better resolution.",
            )

    if ncells < 5_000:
        return _r(
            "info",
            label,
            f"Cell count ({ncells:,}) is modest. Results may lack detail in "
            "high-gradient regions — consider increasing nx or ny.",
        )

    if ncells > 500_000:
        return _r(
            "info",
            label,
            f"{ncells:,} cells: a 2-D run of this size may be slow. "
            "Consider running in parallel (decomposePar + mpirun -np N).",
        )

    return _r(
        "ok",
        label,
        f"Mesh size ({ncells:,} cells) is appropriate for a 2-D case.",
    )


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _r(level: str, title: str, detail: str) -> dict:
    """Construct a check result dict."""
    return {"level": level, "title": title, "detail": detail}


def _get_inlet_speed(bcs: list) -> float:
    """Extract the scalar inlet speed from the boundary conditions list."""
    for bc in bcs:
        if is_inlet_name(bc.get("patch_name")):
            val = (bc.get("values") or {}).get("U")
            if isinstance(val, list):
                return math.sqrt(sum(float(v) ** 2 for v in val))
            if val is not None:
                try:
                    return float(val)
                except (TypeError, ValueError):
                    pass
    return 1.0


def _is_gas(rho: float, nu: float, fluid_name: str) -> bool:
    """Return True if the fluid is likely a gas rather than a liquid."""
    liquid_keywords = ("water", "liquid", "oil", "diesel", "petrol", "glycol",
                       "ethanol", "mercury", "glycerin")
    if any(w in fluid_name for w in liquid_keywords):
        return False
    # Liquids have density >> 50 kg/m³
    if rho > 50.0:
        return False
    return True


def _estimate_mesh(analysis: dict, char_len: float) -> dict:
    """
    Domain dimensions and cell counts of the mesh the generator will build
    (including any parameter-editor overrides), for use in validation checks.
    """
    from app.editor import mesh_summary
    s = mesh_summary(analysis)
    mp = {"domain_x": s["domain_x"], "domain_y": s["domain_y"], "nx": s["nx"], "ny": s["ny"], "y1": s.get("y1")}
    from app.mesh_info import real_mesh
    try:
        mp["real"] = real_mesh(analysis)
    except Exception:                              # malformed analysis: the estimate has to do
        pass
    return mp
