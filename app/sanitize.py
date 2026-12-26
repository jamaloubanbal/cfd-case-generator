"""
Validate and repair an LLM analysis before it reaches the case generators.

Structured outputs guarantee the *shape* of the analysis, not that its numbers
make physical sense (e.g. a viscosity in the wrong units, a cylinder larger
than its channel, a solver paired with a geometry it cannot use).  This module
checks every value the generators consume and either fixes it with an
explicit, user-visible note or raises :class:`AnalysisError` when the analysis
cannot be used at all.

    clean, notes = sanitize_analysis(raw_analysis)
"""

from __future__ import annotations

import copy
import math
import re
from typing import Any

from app.ai_notes import FromText, assumptions
from app.schema import GEOMETRIES, GEOMETRY_PARAM_KEYS, SOLVERS, TURB_MODELS
from app import heated_cavity, inlet_profile, obstacle_words, run_request
from app.naming import is_inlet_name


class AnalysisError(ValueError):
    """The analysis is unusable (e.g. unknown solver) and cannot be repaired."""


# Geometry restrictions: these geometries need one solver, these solvers only fit these
_GEOMETRY_SOLVER = {"cavity": "buoyantSimpleFoam", "plume": "buoyantSimpleFoam", "dambreak": "interFoam"}
_SOLVER_GEOMETRIES = {"buoyantSimpleFoam": ("cavity", "plume"), "interFoam": ("dambreak",)}

# Plausible physical ranges (SI units)
_NU_RANGE = (1e-8, 1e-2)          # m²/s — from gases at high pressure to heavy oils
_RHO_RANGE = (1e-3, 2.5e4)        # kg/m³
_T_RANGE = (1.0, 5000.0)          # K
_P_RANGE = (1.0, 1e9)             # Pa (absolute)
_SPEED_MAX = 5000.0               # m/s
_LENGTH_RANGE = (1e-6, 1e5)       # m


def _to_float(value: Any) -> float | None:
    """Convert numbers / numeric strings to a finite float, else None."""
    if isinstance(value, bool):
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _in_range(value: Any, lo: float, hi: float) -> float | None:
    f = _to_float(value)
    return f if f is not None and lo <= f <= hi else None


def sanitize_analysis(analysis: Any, description: str | None = None,
                      own_geometry: str | None = None) -> tuple[dict, list[str]]:
    """Return ``(clean_analysis, notes)``.

    *notes* lists every automatic correction in plain English so the UI can
    show the user what was changed.  The input is never mutated.

    *description* is the user's original text; a Reynolds number stated in it takes
    precedence over the model's numbers.

    *own_geometry* is 'imported_mesh' or 'stl_import' when the user brings the geometry.  The shape the model
    guessed still helps to choose the solver, but what the case can represent depends on the user's geometry: a
    bend, say, is missing from the built-in channel, not from an imported mesh.

    Raises
    ------
    AnalysisError
        If *analysis* is not a dict or names an unsupported solver.
    """
    if not isinstance(analysis, dict):
        raise AnalysisError("The model did not return a JSON object.")
    a = copy.deepcopy(analysis)
    a["_own_geometry"] = own_geometry
    notes: list[str] = []

    # ── Solver, turbulence model, geometry ───────────────────────────────────
    solver = a.get("solver")
    if solver not in SOLVERS:
        raise AnalysisError(
            f"Unsupported solver {solver!r}. Supported solvers: {', '.join(SOLVERS)}."
        )

    model_solver = solver

    if a.get("turb_model") not in TURB_MODELS:
        notes.append(f"Unknown turbulence model {a.get('turb_model')!r} — using kEpsilon.")
        a["turb_model"] = "kEpsilon"

    # A steady flow asked for: small models choose the transient solver for a step or a bend.  Behind bluff bodies the
    # wake may never be steady: the model's choice stays.
    if solver == "pimpleFoam" and a.get("geometry_type") not in (*_SHEDDING_RE, "shapes_2d") and run_request.wants_steady(description):
        notes.append("The description asks for a steady flow — using simpleFoam instead of the transient pimpleFoam.")
        solver = a["solver"] = "simpleFoam"
        a["is_transient"] = False

    # Solver/geometry conflicts.  The cavity and dam-break geometries only make sense for
    # natural convection and free-surface flow, so when one of them is chosen the geometry
    # is the stronger signal and the solver is fixed to match (the LLM evaluation showed
    # models picking the right geometry with the wrong solver more often than the reverse).
    geometry = a.get("geometry_type")
    if own_geometry == "imported_mesh" and solver != "interFoam" and heated_cavity.closed_and_buoyant(description) \
            and (solver != "buoyantSimpleFoam" or _has_inflow(a)):
        # A model gave a closed, heated cavity an inlet speed: it knew only that the user has a mesh of their own
        notes.append("The description is natural convection without any inlet: using buoyantSimpleFoam, without an inlet speed"
                     + (f" (the model chose {solver})." if solver != "buoyantSimpleFoam" else "."))
        solver = a["solver"] = "buoyantSimpleFoam"
        geometry = a["geometry_type"] = "cavity"
        a["boundary_conditions"] = [{**b, "values": {k: v for k, v in (b.get("values") or {}).items() if k != "U"}}
                                    for b in a.get("boundary_conditions") or [] if isinstance(b, dict)]
    if geometry not in ("stl_import", "imported_mesh"):          # user-supplied meshes keep their geometry
        # A buoyant source in open surroundings is a plume, whatever box the model chose
        # (a model once made a hot-air plume a side-heated closed cavity).
        if geometry != "plume" and (solver == "buoyantSimpleFoam" or geometry == "cavity") \
                and _PLUME.search(description or ""):
            notes.append(f"The description is a plume from a source, not a closed box — using the "
                         f"'plume' geometry with buoyantSimpleFoam (instead of {geometry!r}).")
            geometry, solver = "plume", "buoyantSimpleFoam"
            a["solver"] = solver
        if geometry != "flat_plate" and not own_geometry and solver in _INCOMPRESSIBLE + ("rhoSimpleFoam",) \
                and _FLAT_PLATE.search(description or ""):
            notes.append(f"A boundary layer on a flat plate: using the 'flat_plate' geometry (one wall, "
                         f"free-slip far field) instead of {geometry!r}.")
            geometry = a["geometry_type"] = "flat_plate"
        lid = _is_lid_driven(a, geometry, description)
        if lid:
            if solver not in _INCOMPRESSIBLE:
                notes.append(f"A lid-driven cavity is incompressible flow driven by a moving wall — "
                             f"using simpleFoam instead of {solver}.")
                solver = a["solver"] = "simpleFoam"
            if geometry != "cavity":
                notes.append(f"Lid-driven cavity: using the 'cavity' geometry (got {geometry!r}).")
            geometry = a["geometry_type"] = "cavity"
            a["lid_driven"] = True
        geometry_solver = None if lid else _GEOMETRY_SOLVER.get(geometry)
        # (a cavity with an inlet velocity is forced flow: keep the solver, see below)
        if geometry_solver and solver != geometry_solver and not (
                geometry == "cavity" and _has_inflow(a)):
            notes.append(f"The '{geometry}' geometry is for {geometry_solver}, not {solver} — "
                         f"using {geometry_solver}.")
            solver = a["solver"] = geometry_solver
        elif solver == "buoyantSimpleFoam" and geometry != "plume" and _has_inflow(a):
            notes.append("buoyantSimpleFoam is for natural convection in a closed cavity, but the "
                         "flow has an inlet velocity (forced convection) — using simpleFoam.")
            solver = a["solver"] = "simpleFoam"
        allowed = _SOLVER_GEOMETRIES.get(solver)
        if allowed and geometry not in allowed:
            notes.append(f"{solver} requires the '{allowed[0]}' geometry (got {geometry!r}).")
            geometry = allowed[0]
        elif not allowed and not lid and (geometry not in GEOMETRIES or geometry in _GEOMETRY_SOLVER):
            notes.append(f"Geometry {geometry!r} is not available for {solver} — using 'channel'.")
            geometry = "channel"
        a["geometry_type"] = geometry
    if a.get("geometry_type") == "shapes_2d":
        from app.shapes import ShapeError, validate
        try:
            a["shapes"], _ = validate(obstacle_words.diamond_across(a.get("shapes"), description, notes))
        except ShapeError as exc:
            raise AnalysisError(f"The obstacle layout cannot be meshed: {exc}.") from exc
    else:
        a["shapes"] = None

    # ── Pipe and cylinder: the size in the description, and Re on the diameter ──
    _diameter(a, description, notes)

    # ── Fluid properties ─────────────────────────────────────────────────────
    fluid = a.get("fluid") if isinstance(a.get("fluid"), dict) else {}
    name = str(fluid.get("name") or ("water" if solver == "interFoam" else "air"))
    is_liquid = any(w in name.lower() for w in ("water", "oil", "liquid", "glycerin"))
    default_nu, default_rho = (1.0e-6, 1000.0) if is_liquid else (1.5e-5, 1.225)

    nu = _in_range(fluid.get("nu"), *_NU_RANGE)
    stated_nu = _in_range(stated_viscosity(description), *_NU_RANGE) if solver != "interFoam" else None
    if stated_nu and (nu is None or abs(nu / stated_nu - 1) > 0.01):
        # A model dropped the exponent of "1.2e-5 m²/s"; the default for the fluid then replaced a value the text has
        notes.append(f"The description gives a kinematic viscosity of {stated_nu:g} m²/s — using it "
                     f"(the model answered {fluid.get('nu')!r}).")
        nu = stated_nu
    if nu is None and _viscosity_matches_stated_re(a, fluid.get("nu"), description):
        # A "numerical" fluid (U = 1, D = 1.5, ν = 0.015 for Re = 100) is deliberate when U·L/ν
        # gives the Reynolds number the user asked for; replacing it slowed the flow 1000-fold.
        nu = float(fluid["nu"])
        notes.append(f"Kinematic viscosity {nu:g} m²/s is unusual for a real fluid but gives the "
                     "requested Reynolds number with the given velocity and length — kept.")
    if nu is None:
        notes.append(
            f"Kinematic viscosity {fluid.get('nu')!r} is outside {_NU_RANGE[0]:g}–{_NU_RANGE[1]:g} m²/s "
            f"(wrong units?) — using {default_nu:g} m²/s for {name}."
        )
        nu = default_nu
    rho = _in_range(fluid.get("rho"), *_RHO_RANGE)
    if rho is None:
        notes.append(f"Density {fluid.get('rho')!r} is implausible — using {default_rho:g} kg/m³.")
        rho = default_rho
    a["fluid"] = {**fluid, "name": name, "nu": nu, "rho": rho}

    # ── Characteristic scales ────────────────────────────────────────────────
    char_len = _in_range(a.get("characteristic_length"), *_LENGTH_RANGE)
    if char_len is None:
        notes.append(f"Characteristic length {a.get('characteristic_length')!r} is invalid — using 1 m.")
        char_len = 1.0
    if own_geometry:
        char_len = _own_length(char_len, description, notes)
    a["characteristic_length"] = char_len

    char_vel = _in_range(a.get("characteristic_velocity"), 0.0, _SPEED_MAX)
    a["characteristic_velocity"] = char_vel if char_vel is not None else 1.0

    # ── Boundary conditions ──────────────────────────────────────────────────
    bcs_out = []
    for bc in a.get("boundary_conditions") or []:
        if not isinstance(bc, dict) or not bc.get("patch_name"):
            continue
        values = {}
        for key, val in (bc.get("values") or {}).items():
            if val is None:
                continue
            if key == "U":
                vec = val if isinstance(val, (list, tuple)) else [val]
                comps = [_to_float(c) for c in vec][:3]
                if not comps or any(c is None for c in comps):
                    notes.append(f"Ignored non-numeric velocity {val!r} on patch {bc['patch_name']}.")
                    continue
                comps = (comps + [0.0, 0.0, 0.0])[:3]
                speed = math.sqrt(sum(c * c for c in comps))
                if speed > _SPEED_MAX:
                    scale = _SPEED_MAX / speed
                    comps = [c * scale for c in comps]
                    notes.append(f"Velocity on {bc['patch_name']} capped at {_SPEED_MAX:g} m/s.")
                values["U"] = comps
            elif key == "T":
                t = _in_range(val, *_T_RANGE)
                if t is None:
                    notes.append(f"Ignored implausible temperature {val!r} K on {bc['patch_name']}.")
                    continue
                values["T"] = t
            elif key == "alpha.water":
                f = _to_float(val)
                if f is not None:
                    values["alpha.water"] = min(max(f, 0.0), 1.0)
            else:
                values[key] = val
        bcs_out.append({**bc, "values": values})
    a["boundary_conditions"] = bcs_out

    # ── Reference state (compressible / buoyant) ─────────────────────────────
    for key, rng, label in (("T_ref", _T_RANGE, "temperature"), ("p_ref", _P_RANGE, "pressure")):
        if a.get(key) is not None and _in_range(a.get(key), *rng) is None:
            notes.append(f"Implausible reference {label} {a.get(key)!r} — using the default.")
            a[key] = None
        elif a.get(key) is not None:
            a[key] = float(a[key])

    # ── Lid-driven cavity: the lid velocity, a square box, Re from the description ──
    if a.get("lid_driven"):
        _lid_setup(a, nu, description, notes)

    # ── Plume: canonical source and ambient; Sutherland viscosity on request ──
    if a.get("geometry_type") == "plume":
        _plume_setup(a, notes, description)
    if re.search(r"sutherland", description or "", re.I) and not is_liquid \
            and solver == "buoyantSimpleFoam":
        a["fluid"]["sutherland"] = True

    # ── A through-flow case needs a flow ─────────────────────────────────────
    _missing_inflow(a, nu, description, notes)

    # ── Inlet velocities must point into the domain ──────────────────────────
    _fix_inlet_directions(a, notes)
    _mean_inlet_speed(a, description, notes)

    # ── Mach number: a stated Mach sets the velocity; Ma > 0.3 needs a compressible solver
    if not is_liquid:
        solver = _consistent_mach(a, solver, description, notes)

    # ── Reynolds number: consistent with U·L/ν and with the user's request ───
    a["Re"] = _consistent_reynolds(a, solver, char_len, nu, description, notes)
    if solver == "buoyantSimpleFoam" and a.get("geometry_type") != "plume":
        heated_cavity.follow_the_text(a, description, notes)
        char_len = a["characteristic_length"]
        if a.get("geometry_type") == "cavity" and not own_geometry:       # (the size of an own mesh is what it is)
            _consistent_rayleigh(a, description, nu, notes)

    # ── Flow model must match the regime (only where Re leaves no doubt) ─────
    # A RANS model the user names is their choice, not a model mistake: keep it, and say so
    asked = _stated_rans_model(description)
    if asked and a["turb_model"] != asked:
        notes.append(f"The description asks for the {asked} model — using it (instead of "
                     f"{a['turb_model']}).")
        a["turb_model"] = asked
    if (description and not asked and a["turb_model"] == "kEpsilon" and a["solver"] == "buoyantSimpleFoam"
            and a.get("geometry_type") == "cavity" and not own_geometry):
        # the wall cells must resolve the thin layer that carries the heat; k-ε wall functions need thick ones
        notes.append("Heated cavity: k-ω SST instead of kEpsilon, whose wall functions do not suit the thin cells "
                     "this flow needs (ask for k-ε in the description to keep it).")
        a["turb_model"] = "kOmegaSST"
    if asked and a["Re"] is not None and a["Re"] < _LAMINAR_BELOW:
        notes.append(f"Re = {a['Re']:.3g} is laminar, but {asked} is kept because the description "
                     "asks for it.")
    elif a["solver"] in _INCOMPRESSIBLE + ("rhoSimpleFoam",) and a["Re"] is not None:
        if a["Re"] < _LAMINAR_BELOW and a["turb_model"] != "laminar":
            notes.append(f"Re = {a['Re']:.3g} is laminar — using the laminar model instead of "
                         f"{a['turb_model']}.")
            a["turb_model"] = "laminar"
        elif a["Re"] > _TURBULENT_ABOVE and a["turb_model"] == "laminar":
            notes.append(f"Re = {a['Re']:.3g} is turbulent — using the k-ω SST model instead of "
                         "laminar flow.")
            a["turb_model"] = "kOmegaSST"

    # ── Bluff body above the shedding threshold needs a transient solver ─────
    crit = _SHEDDING_RE.get(a.get("geometry_type"))
    # Laminar and RANS alike: the wake of a bluff body sheds vortices at any Re above the
    # threshold, and steady RANS of it oscillated without converging (3 of 30 benchmark
    # descriptions); unsteady RANS resolves the shedding.
    if (crit and a["solver"] == "simpleFoam"
            and a["Re"] is not None and a["Re"] > crit):
        model = "" if a["turb_model"] == "laminar" else f" (unsteady RANS, {a['turb_model']})"
        notes.append(
            f"Re = {a['Re']:.3g} is above the vortex-shedding threshold (Re ≈ {crit:g}) for a "
            f"{a['geometry_type'].replace('_', ' ')}: the wake is unsteady and a steady solver "
            f"cannot converge, so the transient pimpleFoam{model} is used instead of simpleFoam."
        )
        a["solver"] = "pimpleFoam"
        a["is_transient"] = True

    # ── Geometry parameters: positive numbers that fit inside the domain ─────
    a["geometry_params"] = _sanitize_geometry_params(
        a.get("geometry_params"), a.get("geometry_type"), char_len, notes,
    )

    # ── Wall roughness (sand-grain height) for turbulent flow ────────────────
    a["wall_roughness"] = _roughness(a, description, notes)

    # ── Single-box meshes: domain from the geometry, cell counts from the description ─
    _consistent_domain(a, description, notes)

    # ── Inlet profile: uniform, or fully developed when the description asks for it ──
    asked = inlet_profile.asked_for(description) or a.get("inlet_profile") == "developed"
    a["inlet_profile"] = "developed" if asked and inlet_profile.supported(a) else "uniform"
    if a["inlet_profile"] == "developed":
        note = f"Inlet: fully developed profile, with the inlet speed as its mean ({_first_inlet_speed(a['boundary_conditions']):.4g} m/s)."
        notes.append(FromText(note) if inlet_profile.asked_for(description) else note)

    a["is_transient"] = bool(a.get("is_transient", solver in ("pimpleFoam", "interFoam")))
    if a["solver"] != model_solver:                      # the model's sentence still praises the solver it chose
        a["solver_justification"] = next((n for n in reversed(notes) if a["solver"] in n and model_solver in n),
                                         f"The app uses {a['solver']} instead of {model_solver}, the model's choice.")
    a["duration"] = run_request.stated_duration(description) if a["solver"] in ("pimpleFoam", "interFoam") else None
    if a["duration"]:
        notes.append(FromText(f"Simulated time: {a['duration']:g} s, as described."))
    a["warnings"] = [str(w) for w in (a.get("warnings") or []) if w]
    if a.pop("_own_geometry"):
        a["geometry_type"] = own_geometry
    a["warnings"] = assumptions(a)
    a["unsupported"] = unsupported_requests(a, description)
    return a, notes


_FLAT_PLATE = re.compile(r"\bflat[- ]plate\b|\bblasius\b|\bboundary[- ]layer (?:on|over|along) a (?:flat |thin )?plate\b"
                         r"|\bzero[- ]pressure[- ]gradient boundary[- ]layer\b", re.I)


# ── Wall roughness ───────────────────────────────────────────────────────────

_NUM = r"(\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)"
_ROUGH_ABS = re.compile(r"(?:roughness(?: height)?|\bk_?s\b|sand[- ]grain(?: height)?)\s*(?:of|=|:|is|≈|~)?\s*"
                        + _NUM + r"\s*(mm|µm|um|microns?|cm|m)\b", re.I)
_ROUGH_REL = re.compile(r"(?:relative roughness|[εe]\s*/\s*D|k_?s\s*/\s*D)\s*(?:of|=|:|is|≈|~)?\s*" + _NUM, re.I)
_UNIT = {"mm": 1e-3, "µm": 1e-6, "um": 1e-6, "micron": 1e-6, "microns": 1e-6, "cm": 1e-2, "m": 1.0}
# equivalent sand-grain roughness of common pipe and duct surfaces [m] (Moody / White tables)
_MATERIALS = (
    (r"riveted steel", 3e-3), (r"concrete", 1e-3), (r"\bwood(?:en)?\b|wood stave", 5e-4),
    (r"cast iron", 2.6e-4), (r"galvani[sz]ed", 1.5e-4), (r"commercial steel|carbon steel|welded steel", 4.5e-5),
    (r"stainless steel", 1.5e-5), (r"drawn tubing|\bPVC\b|plastic|glass|copper", 1.5e-6),
)


def _roughness(a: dict, description: str | None, notes: list[str]) -> float | None:
    """Equivalent sand-grain height k_s [m]: a height or relative roughness written in the
    description, else a named material, else the model's value; none for laminar flow."""
    text = description or ""
    L = _to_float(a.get("characteristic_length")) or 1.0
    ks, src = None, None
    m = _ROUGH_ABS.search(text)
    if m:
        ks, src = float(m.group(1)) * _UNIT[m.group(2).lower()], f"“{m.group(0).strip()}”"
    elif (m := _ROUGH_REL.search(text)):
        ks, src = float(m.group(1)) * L, f"relative roughness {m.group(1)} × {L:g} m"
    else:
        for pattern, value in _MATERIALS:
            if (m := re.search(pattern, text, re.I)):
                ks, src = value, m.group(0)
                break
    model = _to_float(a.get("wall_roughness"))
    if ks is None and model and model > 0:
        ks, src = model, "the model's estimate"
    if not ks or ks <= 0:
        return None
    if a.get("turb_model") == "laminar":
        notes.append(f"Wall roughness ({src}) ignored: it does not change laminar friction.")
        return None
    if ks > 0.1 * L:
        notes.append(f"Wall roughness {ks:g} m is more than 10 % of the {L:g} m length scale — "
                     f"reduced to {0.1 * L:g} m.")
        ks = 0.1 * L
    if ks < 2e-6:
        notes.append(f"Wall roughness {ks * 1e6:.1f} µm ({src}): hydraulically smooth — smooth walls used.")
        return None
    note = f"Rough walls: k_s = {ks * 1e3:.3g} mm ({src})."
    notes.append(note if src == "the model's estimate" else FromText(note))
    return ks


# ── Lid-driven cavity ───────────────────────────────────────────────────────

_LID = re.compile(r"\blid[- ]driven\b|\bdriven cavity\b|\bmoving lid\b|\b(?:top )?lid moves\b"
                  r"|\bshear[- ]driven cavity\b", re.I)


def _moving_wall_speed(bc: dict) -> float:
    U = (bc.get("values") or {}).get("U")
    if not isinstance(U, (list, tuple)) or is_inlet_name(bc.get("patch_name")):
        return 0.0
    comps = [_to_float(c) or 0.0 for c in U]
    return math.sqrt(sum(c * c for c in comps))


def _is_lid_driven(a: dict, geometry: str | None, description: str | None) -> bool:
    """A closed box driven by a moving wall (no inlet), as opposed to natural convection."""
    if _LID.search(description or ""):
        return True
    bcs = [b for b in a.get("boundary_conditions") or [] if isinstance(b, dict)]
    return geometry == "cavity" and not _has_inflow(a) and any(_moving_wall_speed(b) > 0 for b in bcs)


def _lid_setup(a: dict, nu: float, description: str | None, notes: list[str]) -> None:
    """The lid is the top wall, moving in +x; the box is square (side L); a Reynolds number
    stated in the description sets the lid speed, Re = U·L/ν."""
    gp = a["geometry_params"] if isinstance(a.get("geometry_params"), dict) else {}
    L = _to_float(gp.get("channel_length")) or _to_float(gp.get("channel_height")) \
        or _to_float(a.get("characteristic_length")) or 1.0
    U = max((_moving_wall_speed(b) for b in a["boundary_conditions"]), default=0.0) \
        or _to_float(a.get("characteristic_velocity")) or 1.0
    re_user = stated_reynolds(description)
    if re_user and abs(U * L / nu / re_user - 1) > _RE_TOLERANCE:
        notes.append(f"Lid speed set to {re_user * nu / L:.4g} m/s for Re = {re_user:g} "
                     f"(L = {L:g} m, ν = {nu:g} m²/s; the model gave {U:.4g} m/s).")
        U = re_user * nu / L
    a["boundary_conditions"] = [{"patch_name": "top", "type": "wall", "values": {"U": [U, 0.0, 0.0]}}]
    gp.update(channel_length=L, channel_height=L)
    a["geometry_params"] = gp
    mesh = a["suggested_mesh"] = dict(a.get("suggested_mesh") or {})
    mesh.update(domain_x=L, domain_y=L, nx=128, ny=128)   # stated cell counts override (below)
    a.update(characteristic_length=L, characteristic_velocity=U, Re=U * L / nu)
    if a["Re"] < 8000 and a.get("turb_model") != "laminar" \
            and not _stated_rans_model(description):          # steady and laminar up to Re ≈ 8000
        notes.append(f"Re = {a['Re']:.3g}: a lid-driven cavity is laminar below Re ≈ 8000 — using "
                     f"the laminar model instead of {a.get('turb_model')}.")
        a["turb_model"] = "laminar"


# ── Plume ────────────────────────────────────────────────────────────────────

def _plume_setup(a: dict, notes: list[str], description: str | None = None) -> None:
    """One upward source (inlet: U = [0, w, 0], T) and the ambient temperature (T_ref).

    Models describe plumes with whatever patches they know (hotWall/coldWall, a sideways
    inlet...); the plume geometry has a fixed set, so only the two states are kept."""
    bcs = a.get("boundary_conditions") or []
    inlet = next((b for b in bcs if is_inlet_name(b.get("patch_name"))), None)
    temps = [(b.get("patch_name", "").lower(), b["values"]["T"]) for b in bcs if "T" in b.get("values", {})]
    t_src = (inlet or {}).get("values", {}).get("T")
    if t_src is None:
        hot = [t for n, t in temps if "hot" in n or "source" in n]
        t_src = hot[0] if hot else (max(t for _, t in temps) if temps else None)
    t_amb = _to_float(a.get("T_ref"))
    if t_amb is None:
        cold = [t for n, t in temps if t != t_src]
        t_amb = min(cold) if cold else 293.15
    if t_src is None:
        t_src = t_amb + 50.0
        notes.append(f"No source temperature given — assuming {t_src:g} K.")
    U = (inlet or {}).get("values", {}).get("U") or [0.0, 0.0, 0.0]
    w = math.sqrt(sum(float(c) ** 2 for c in U))
    sideways = w > 1e-6 and abs(float(U[1])) < 0.99 * w
    if w < 1e-6:
        w = 0.1
        notes.append("No source velocity given — assuming 0.1 m/s.")
    elif description and not re.search(r"\d\s*(?:m/s|m s-1|m\.s-1|cm/s)", description):
        notes.append(f"The description gives no source velocity — the model assumed {w:g} m/s; "
                     "state it to change it.")
    if sideways:
        notes.append(f"The plume source blows upwards: using U = (0, {w:g}, 0) m/s.")
    a["boundary_conditions"] = [
        {"patch_name": "inlet", "type": "patch", "values": {"U": [0.0, w, 0.0], "T": float(t_src)}},
        {"patch_name": "ambient", "type": "patch", "values": {"T": float(t_amb)}},
    ]
    a["T_ref"] = float(t_amb)
    gp = a.setdefault("geometry_params", {}) if isinstance(a.get("geometry_params"), dict) else {}
    a["geometry_params"] = gp
    r0 = _to_float(gp.get("source_radius"))
    if not r0 or r0 <= 0:
        H = _to_float(gp.get("channel_height")) or 3.0
        L = _to_float(a.get("characteristic_length"))
        r0 = L / 2 if L and L / 2 <= H / 20 else H / 100
        gp["source_radius"] = r0
        notes.append(f"No source radius given — assuming {r0:g} m.")
    a["characteristic_length"] = 2 * r0              # Re and the generator's defaults use the diameter
    # k-ω SST unless k-ε is asked for: on a round-plume benchmark both made the plume too
    # narrow, SST less so (centreline velocity +21 % vs +28 %, temperature +67 % vs +82 %).
    wants_ke = re.search(r"k\s*[-−–]?\s*(?:ε|epsilon)", description or "", re.I)
    if a.get("turb_model") != "kOmegaSST" and not (wants_ke and a.get("turb_model") == "kEpsilon"):
        notes.append(f"Plume turbulence: k-ω SST instead of {a.get('turb_model')} — it spreads round "
                     "plumes more realistically than k-ε (ask for k-ε in the description to keep it).")
        a["turb_model"] = "kOmegaSST"
    a["is_transient"] = False


# ── Domain and cell counts of single-box meshes ──────────────────────────────

_SINGLE_BOX = ("channel", "cavity", "dambreak")
# "80 × 200", "80x200", "80 by 200" (cell counts, so not followed by a length unit)
_CELLS_PATTERN = re.compile(r"\b(\d{1,5})\s*(?:[×xX*]|by)\s*(\d{1,5})(?:\s*(?:[×xX*]|by)\s*(\d{1,5}))?\b"
                            r"(?!\s*(?:m\b|mm\b|cm\b|m²|m2\b|meters?\b|metres?\b))")


def stated_cells(description: str | None) -> tuple[int, int] | None:
    """(nx, ny) from "a mesh of 80 × 200 cells" in the description (a third count of 1 is allowed)."""
    for sentence in re.split(r"[.;\n]+(?:\s|$)", description or ""):
        if not re.search(r"\b(?:cells?|mesh|grid)\b", sentence, re.I):
            continue
        for m in _CELLS_PATTERN.finditer(sentence):
            nx, ny, nz = int(m.group(1)), int(m.group(2)), m.group(3)
            if nx >= 4 and ny >= 4 and (nz is None or int(nz) == 1):
                return nx, ny
    return None


def _consistent_domain(a: dict, description: str | None, notes: list[str]) -> None:
    """For single-box geometries the mesh block *is* the geometry, so the model's
    ``suggested_mesh`` must agree with its ``geometry_params`` and with cell counts the
    user wrote. (A model once put the requested 1 m × 3 m in geometry_params and
    20 m × 10 m in suggested_mesh; the generator used the latter.)"""
    if a.get("geometry_type") == "plume":
        mesh = a["suggested_mesh"] = dict(a.get("suggested_mesh") or {})
        cells = stated_cells(description)
        for k in ("nx", "ny", "domain_x", "domain_y"):   # the plume mesh is built from geometry_params
            mesh.pop(k, None)
        if cells:
            mesh["nx"], mesh["ny"] = cells
            notes.append(FromText(f"Plume mesh: {cells[0]} radial × {cells[1]} vertical cells, as described."))
        return
    if a.get("geometry_type") not in _SINGLE_BOX:
        return
    mesh = a["suggested_mesh"] = dict(a.get("suggested_mesh") or {})
    gp = a.get("geometry_params") or {}
    L, H = gp.get("channel_length"), gp.get("channel_height")
    dx, dy = _to_float(mesh.get("domain_x")), _to_float(mesh.get("domain_y"))
    resized = False
    if L and H and (not dx or not dy or abs(dx / L - 1) > 0.05 or abs(dy / H - 1) > 0.05):
        if dx and dy:
            notes.append(f"The mesh was sized {dx:g} m × {dy:g} m but the geometry is "
                         f"{L:g} m × {H:g} m — using the geometry's size.")
        mesh["domain_x"], mesh["domain_y"] = L, H
        resized = bool(dx and dy)

    cells = stated_cells(description)
    nx, ny = _to_float(mesh.get("nx")), _to_float(mesh.get("ny"))
    if cells:
        if (nx, ny) != (float(cells[0]), float(cells[1])):
            if nx and ny:
                notes.append(f"The description asks for {cells[0]} × {cells[1]} cells — using that "
                             f"instead of the model's {int(nx)} × {int(ny)}.")
            mesh["nx"], mesh["ny"] = cells
    elif resized and nx and ny:
        # keep the model's cell count, with near-square cells in the new domain
        n = nx * ny
        L, H = mesh["domain_x"], mesh["domain_y"]
        mesh["nx"] = max(4, round(math.sqrt(n * L / H)))
        mesh["ny"] = max(4, round(n / mesh["nx"]))


# ── Requests the generated case cannot represent ─────────────────────────────

_PLUME = re.compile(r"\b(plumes?|jets?|nozzles?|injections?|injected|injecting|orifices?|holes?|"
                    r"slots?|chimneys?|burners?)\b", re.I)
_TRANSIENT_WORDS = re.compile(r"\b(transient|unsteady|time[- ]dependent|time[- ]accurate|"
                              r"evolution over time|puffing)\b", re.I)
_GEOMETRY_WORDS = {
    "cavity": "a closed box heated or cooled through its side walls",
    "channel": "a straight channel with an inlet on the left and an outlet on the right",
    "dambreak": "a closed tank with a water column",
}


def unsupported_requests(a: dict, description: str | None) -> list[str]:
    """What the description asks for that the generated case does not contain.

    Shown before the run so the user is not left with a case that solves a different
    problem (and a repair agent that cannot fix a modelling mismatch)."""
    text = description or ""
    if not text.strip():
        return []
    out = []
    geometry = a.get("geometry_type")
    own_mesh = geometry in ("stl_import", "imported_mesh", "t_junction", "shapes_2d")   # (its branch is an inlet)
    m = _PLUME.search(text)
    if m and not own_mesh and geometry != "plume":
        shape = _GEOMETRY_WORDS.get(geometry, f"the built-in '{geometry}' geometry")
        out.append(f"**Geometry:** the description mentions a {m.group(1).lower()}, but no built-in "
                   f"geometry has one; the case uses {shape} instead. To model it, mesh your domain "
                   "in SALOME with an `inlet` group on the opening and import it.")
    if re.search(r"sutherland", text, re.I) and not (a.get("fluid") or {}).get("sutherland"):
        out.append("**Viscosity:** Sutherland's law is only available for buoyant (heated) gas "
                   "flows; this case uses a constant viscosity.")
    if re.search(r"\b(LES|DNS|large[- ]eddy|direct numerical)\b", text, re.I):
        out.append(f"**Turbulence:** LES and DNS are not supported; the case uses "
                   f"{a.get('turb_model', 'a RANS model')}.")
    if a.get("solver") == "buoyantSimpleFoam" and geometry == "cavity" and heated_cavity.FROM_BELOW.search(text):
        out.append("**Heating:** the description heats the cavity from below, but the built-in cavity has its hot and cold "
                   "walls at the sides; the case solves that different flow. To model yours, import your own mesh.")
    out += _scope_mismatches(a, text, own_mesh)
    out += _extra_openings(a, text)
    if inlet_profile.asked_for(text):
        if not inlet_profile.supported(a):
            out.append(inlet_profile.NOT_AVAILABLE)
        elif inlet_profile.states_maximum(text) and not stated_mean_speed(text):
            out.append("**Inlet speed:** the description gives a maximum speed, but the case takes the inlet speed as the mean of "
                       "the profile. The maximum is 2 times the mean in a laminar pipe and 1.5 times between two walls: "
                       "correct the inlet speed if needed.")
    out += _speed_and_reynolds_disagree(a, text)
    steady = a.get("solver") in ("buoyantSimpleFoam", "rhoSimpleFoam", "simpleFoam")
    if steady and _TRANSIENT_WORDS.search(text):
        out.append(f"**Time dependence:** the description asks for a time-dependent flow but "
                   f"{a['solver']} is steady"
                   + (" (there is no transient buoyant solver yet)." if a["solver"] == "buoyantSimpleFoam"
                      else "."))
    elif steady and run_request.stated_duration(text):
        out.append(f"**Time dependence:** the description gives a simulated time of {run_request.stated_duration(text):g} s, but "
                   f"{a['solver']} computes the steady flow, not how it develops.")
    return out


# Physics and geometry the generators do not have (each found building a different problem
# silently in the FoamBench robustness audit, evals/foambench.py)
_SOLVER_NAME = re.compile(r"\b([a-z][A-Za-z]*Foam)\b")
_SOLVER_EQUIVALENT = {"pisoFoam": "pimpleFoam", "icoFoam": "pimpleFoam",
                      "buoyantBoussinesqSimpleFoam": "buoyantSimpleFoam"}
_PHYSICS_GAPS = [
    (re.compile(r"\b(supersonic|hypersonic|shock(?:[- ]?waves?|s)?)\b", re.I),
     "**Compressibility:** supersonic flow with shocks needs a density-based solver (such as "
     "rhoCentralFoam); this tool's compressible solver, rhoSimpleFoam, is for subsonic and "
     "mildly transonic flow."),
    (re.compile(r"\b(combustion|flames?|reacting|chemical reactions?|chemistry|fuel)\b", re.I),
     "**Combustion:** reacting flows (species, chemistry) are not supported; the case has no "
     "reactions."),
    (re.compile(r"\bshallow[- ]water\b", re.I),
     "**Equations:** the shallow-water equations are not supported; the case solves the full "
     "flow equations in the given geometry."),
    (re.compile(r"non[- ]newtonian|generali[sz]ed[- ]newtonian|power[- ]law|cross\b.{0,20}viscosity|"
                r"carreau|bingham|herschel|casson|shear[- ]thinning|shear[- ]thickening", re.I),
     "**Viscosity:** non-Newtonian viscosity models are not supported; the case uses a "
     "constant viscosity."),
]
_THREE_D = re.compile(r"\b(3-?D|three[- ]dimensional)\b", re.I)
_TWO_D = re.compile(r"\b(2-?D|two[- ]dimensional|effectively 2)", re.I)
_OBSTACLE_WORDS = re.compile(r"\b(obstacles?|bumps?|blocks?|bod(?:y|ies)|bluff)\b", re.I)
_NO_OBSTACLE = ("channel", "cavity", "dambreak", "pipe", "flat_plate", "plume", "t_junction")
_DUCT_WORDS = re.compile(r"\b(bends?|elbows?|bent|curved (?:duct|pipe|channel)|venturi|diffuser|"
                         r"contraction)\b", re.I)
_TUTORIAL_GEOMETRY = re.compile(r"\b(standard|tutorial|original)\b[^.]{0,60}\b(geometry|mesh)\b", re.I)


# More openings than the geometry has.  The words decide: small models often invent a second inlet, so
# the model's own list only counts when the text also has a flow entering at some other place.
_NOT_A_QUANTITY = r"(?![- ]+(?:velocit|speed|temperature|pressure|condition|profile|angle|mach|flow rate|value|turbulen|length))"
_EXTRA_OPENING = (r"\b(?:(?:second|2nd|another|additional|extra|secondary|third|3rd)\s+(?:[\w-]+\s+){0,2}?%(one)s\b|"
                  r"(?:two|2|both|three|3|four|4|several|multiple)\s+(?:[\w-]+\s+){0,2}?%(one)ss\b|"
                  r"also\s+(?:(?:is|as|has|have|acts?\s+as|be|used\s+as|with|add)\s+)?an?\s+(?:[\w-]+\s+)?%(one)s\b|"
                  r"\ban?\s+%(one)s\s+(?:too|as\s+well)\b)") + _NOT_A_QUANTITY
_EXTRA = {kind: re.compile(_EXTRA_OPENING % {"one": kind}, re.I) for kind in ("inlet", "outlet")}
_THIRD_INLET = re.compile(r"\b(?:third|3rd|three|3|four|4)\s+(?:[\w-]+\s+){0,2}?inlets?\b" + _NOT_A_QUANTITY, re.I)
_ENTERS_ELSEWHERE = re.compile(
    r"\b(?:inlet|inflow|enter(?:s|ing)?|blow(?:s|n|ing)?|inject(?:s|ed|ing)?|comes? in|supplied)\b[^.;]*"
    r"\b(?:below|bottom|floor|above|top|ceiling|roof|side)\b|"
    r"\b(?:below|bottom|floor|above|top|ceiling|roof|side)\b[^.;]*\b(?:inlet|inflow|enters?|blown|injected|supplied)\b", re.I)


# "10 cm from the inlet and 5 cm above the bottom wall" places a body; it is no inlet at the bottom
_PLACED_FROM_INLET = re.compile(r"\d\s*(?:mm|cm|m|D|H)\s+(?:away\s+|downstream\s+)?(?:from|of|behind|after)\s+(?:the\s+)?inlet\b", re.I)


def _extra_openings(a: dict, text: str) -> list[str]:
    """Inlets or outlets asked for that the chosen geometry has no place for (they are left out)."""
    from app.generators.base import GEOMETRY_PATCHES
    geometry = a.get("geometry_type")
    if geometry == "imported_mesh":                            # its groups are the user's own
        return []
    has = [p["role"] for p in GEOMETRY_PATCHES.get(geometry, GEOMETRY_PATCHES["channel"])].count("inlet")
    named = sum(is_inlet_name(bc.get("patch_name")) for bc in a.get("boundary_conditions") or [])
    asked = {"inlet": bool((_THIRD_INLET if has > 1 else _EXTRA["inlet"]).search(text)
                           or (named > max(has, 1) and _ENTERS_ELSEWHERE.search(_PLACED_FROM_INLET.sub("", text)))),
             "outlet": bool(_EXTRA["outlet"].search(text))}
    count = {"inlet": {0: "no inlet", 1: "one inlet"}.get(has, f"{has} inlets"), "outlet": "one outlet at most"}
    return [f"**Extra {kind}:** the description asks for more {kind}s than the '{geometry}' geometry has "
            f"({count[kind]}); the extra one is left out of the case. "
            + ("For two streams that meet, describe a T-junction; otherwise mesh" if kind == "inlet" and has < 2 else "Mesh")
            + " your domain in SALOME, with one group per opening, and import it."
            for kind, extra in asked.items() if extra]


def _scope_mismatches(a: dict, text: str, own_mesh: bool) -> list[str]:
    out = []
    solver, geometry = a.get("solver"), a.get("geometry_type")
    for name in dict.fromkeys(_SOLVER_NAME.findall(text)):
        if name in SOLVERS or _SOLVER_EQUIVALENT.get(name) == solver:
            continue
        out.append(f"**Solver:** the description asks for {name}, which this tool does not "
                   f"generate; the case uses {solver}.")
    out += [msg for rx, msg in _PHYSICS_GAPS if rx.search(text)]
    if own_mesh:
        return out
    if _THREE_D.search(text) and not _TWO_D.search(text):
        out.append(f"**Dimensions:** the description asks for a 3-D flow; the built-in "
                   f"'{geometry}' geometry is 2-D (one cell thick). Import a 3-D mesh to model it.")
    left_out = obstacle_words.missing(a, text)
    if left_out:
        out.append(left_out)
    elif geometry in _NO_OBSTACLE and _OBSTACLE_WORDS.search(text):
        out.append(f"**Geometry:** the description has an obstacle or body, but the "
                   f"'{geometry}' geometry has none.")
    if _DUCT_WORDS.search(text):
        out.append("**Geometry:** bends, elbows, nozzles and other shaped ducts have no built-in "
                   "geometry; the case uses a straight one. Import a mesh to model it.")
    if _TUTORIAL_GEOMETRY.search(text):
        out.append(f"**Geometry:** a specific tutorial geometry or mesh was asked for; it is "
                   f"approximated by the built-in '{geometry}' geometry, not reproduced.")
    return out


# Geometries whose main inlet is the x = 0 face (flow must enter in +x)
_INLET_PLUS_X = {"channel", "t_junction", "rectangular_obstacle", "backstep", "cylinder", "flat_plate",
                 "pipe", "airfoil", "stl_import"}
# Laminar Reynolds number above which the wake sheds vortices periodically
_SHEDDING_RE = {"cylinder": 47.0, "rectangular_obstacle": 50.0}
_RE_TOLERANCE = 0.10
# Unambiguous regimes; between the two the model's choice is kept (transitional flow)
_LAMINAR_BELOW = 1_000.0
_RANS_NAMES = [("SpalartAllmaras", r"spalart[- ]?allmaras"),
               ("kOmegaSST", r"k[- ]?(?:omega|ω)(?:[- ]?sst)?\b|\bsst\b"),
               ("kEpsilon", r"k[- ]?(?:epsilon|ε)\b")]


def _stated_rans_model(description: str | None) -> str | None:
    """The RANS model the description names, if exactly one is named."""
    text = description or ""
    found = [m for m, rx in _RANS_NAMES if re.search(rx, text, re.I)]
    return found[0] if len(found) == 1 else None
_TURBULENT_ABOVE = 10_000.0
_INCOMPRESSIBLE = ("simpleFoam", "pimpleFoam")

_SUPERSCRIPT = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")
_NUMBER_AFTER = (
    r"\s*(?:=|≈|~|:|of|is|at)?\s*"
    r"(?P<num>\d[\d,]*(?:\.\d+)?)"
    r"(?:\s*[eE](?P<exp>[-+]?\d+))?"                                   # 1e6
    r"(?:\s*(?:\^|\*\*)\s*(?P<pow>[-+]?\d+)|(?P<sup>[⁰¹²³⁴⁵⁶⁷⁸⁹⁻]+))?"   # 10^5, 10⁵
    r"(?:\s*[x×*]\s*10\s*(?:(?:\^|\*\*)\s*(?P<pow10>[-+]?\d+)|(?P<sup10>[⁰¹²³⁴⁵⁶⁷⁸⁹⁻]+)))?"  # 2 × 10⁶
    r"(?:\s*(?P<word>million|thousand|billion|[kKM])\b)?"            # 2 million, 50k
)
_RE_PATTERN = re.compile(r"\b(?:Re(?:_\w+)?|Reynolds(?:\s+number)?)" + _NUMBER_AFTER)
_RA_PATTERN = re.compile(r"\b(?:Ra|Rayleigh(?:\s+number)?)" + _NUMBER_AFTER)
_WORDS = {"thousand": 1e3, "k": 1e3, "K": 1e3, "million": 1e6, "M": 1e6, "billion": 1e9}


_MACH_PATTERN = re.compile(r"\b(?:Mach|Ma)(?:\s+number)?\s*(?:=|≈|~|:|of|is|at)?\s*(\d+(?:\.\d+)?)")
_COMPRESSIBLE_ABOVE = 0.3


def stated_mach(description: str | None) -> float | None:
    """Mach number written in the description ("Mach 0.8", "Ma = 0.5")."""
    m = _MACH_PATTERN.search(description or "")
    value = _to_float(m.group(1)) if m else None
    return value if value and 0 < value < 10 else None


def _consistent_mach(a: dict, solver: str, description: str | None, notes: list[str]) -> str:
    """Gas flows only.  Returns the (possibly changed) solver.

    * A Mach number stated in the description sets the inlet speed (models wrote e.g.
      0.82 m/s or 600 m/s for "Mach 0.8").
    * A steady incompressible solver above Ma ≈ 0.3 is replaced by rhoSimpleFoam.
    """
    T = _to_float(a.get("T_ref")) or 300.0
    a_sound = math.sqrt(1.4 * 287.0 * T)
    speed = _first_inlet_speed(a["boundary_conditions"])
    ma_user = stated_mach(description)
    if ma_user and speed > 0 and abs(speed / a_sound / ma_user - 1) > _RE_TOLERANCE:
        scale = ma_user * a_sound / speed
        for bc in a["boundary_conditions"]:
            if is_inlet_name(bc["patch_name"]) and bc["values"].get("U"):
                bc["values"]["U"] = [c * scale for c in bc["values"]["U"]]
        notes.append(f"The description asks for Mach {ma_user:g} but the inlet speed {speed:.4g} m/s is "
                     f"Mach {speed / a_sound:.3g} at {T:g} K — inlet speed set to {ma_user * a_sound:.4g} m/s.")
        speed = ma_user * a_sound
        a["characteristic_velocity"] = speed
    mach = speed / a_sound if speed > 0 else 0.0
    if mach > _COMPRESSIBLE_ABOVE and solver == "simpleFoam":
        notes.append(f"Ma = {mach:.2f} > {_COMPRESSIBLE_ABOVE}: density changes matter, so the compressible "
                     "rhoSimpleFoam is used instead of simpleFoam.")
        solver = a["solver"] = "rhoSimpleFoam"
    elif mach > _COMPRESSIBLE_ABOVE and solver == "pimpleFoam":
        notes.append(f"Ma = {mach:.2f} > {_COMPRESSIBLE_ABOVE} with an incompressible transient solver: "
                     "results will be inaccurate (no transient compressible solver is available).")
    return solver


# Speeds written in a description, in any common unit ("5e-3 m/s", "7.5 mm/s", "36 km/h").
# "9.81 m/s²" is an acceleration, not a speed.
_SPEED_UNITS = {"m": 1.0, "cm": 1e-2, "mm": 1e-3, "µm": 1e-6, "μm": 1e-6, "um": 1e-6, "km": 1e3, "ft": 0.3048}
_SPEED_PATTERN = re.compile(
    r"(?<![\d.,^])(?:(?P<num>\d+(?:[.,]\d+)?(?:e[-+−]?\d+)?)\s*(?:[x×·*]\s*10\s*(?:\^\s*\(?(?P<pow>[-+−]?\d+)\)?"
    r"|(?P<sup>⁻?[⁰¹²³⁴⁵⁶⁷⁸⁹]+)))?|10\s*(?:\^\s*\(?(?P<pow10>[-+−]?\d+)\)?|(?P<sup10>⁻?[⁰¹²³⁴⁵⁶⁷⁸⁹]+)))\s*"
    r"(?:(?P<unit>mm|cm|km|[µμu]m|ft|m)(?:\s*/\s*s(?:ec(?:ond)?)?|[.·\s]s(?:-1|\^-1|⁻¹))"
    r"|(?P<hour>km\s*/\s*hr?|kph|mph|knots?))(?![\w²³^*])", re.I)
_PER_HOUR = {"k": 1 / 3.6, "m": 0.44704, "n": 0.514444}          # km/h and kph, mph, knots


# "kinematic viscosity of 1.5e-5 m²/s", "ν = 1 mm²/s", "nu = 1.0 × 10⁻⁶ m2/s", "(1e-6 m^2/s)", "12 cSt"
_VISCOSITY_PATTERN = re.compile(
    r"(?<![\w.,^])(?:(?P<num>\d+(?:[.,]\d+)?(?:e[-+−]?\d+)?)\s*(?:[x×·*]\s*10\s*(?:\^\s*[({]?(?P<pow>[-+−]?\d+)[)}]?"
    r"|(?P<sup>⁻?[⁰¹²³⁴⁵⁶⁷⁸⁹]+)))?|10\s*(?:\^\s*[({]?(?P<pow10>[-+−]?\d+)[)}]?|(?P<sup10>⁻?[⁰¹²³⁴⁵⁶⁷⁸⁹]+)))\s*"
    r"(?:(?P<unit>mm|cm|m)\s*(?:²|\^?2)\s*(?:/\s*s(?:ec(?:ond)?)?|[.·*\s]?\s*s\s*(?:\^?-1|⁻¹))|(?P<cst>cSt|centistokes))"
    r"(?![\w²³^*])", re.I)
_VISCOSITY_UNITS = {"m": 1.0, "cm": 1e-4, "mm": 1e-6}
_VISCOSITY_NAMES = re.compile(r"(?P<viscosity>viscosit|ν|\bnu\b)|diffusivit|\balpha\b|α|circulation", re.I)


def stated_viscosity(description: str | None) -> float | None:
    """The kinematic viscosity written in the description [m²/s]; None without one, or with several that differ."""
    text, found = description or "", []
    for m in _VISCOSITY_PATTERN.finditer(text):
        before = re.split(r"[.;\n]\s+(?=[A-Z])|\n", text[max(0, m.start() - 90):m.start()])[-1]
        names = list(_VISCOSITY_NAMES.finditer(before))          # what the number belongs to: the last word before it
        if m["cst"] or (names[-1]["viscosity"] if names else re.match(r"[\s(]*(?:kinematic )?viscosit", text[m.end():], re.I)):
            found.append(_with_power(m) * (1e-6 if m["cst"] else _VISCOSITY_UNITS[m["unit"].lower()]))
    return _single(found)


def _with_power(m: re.Match) -> float:
    """The number of a match with the groups num, pow, sup, pow10 and sup10 ("5e-3", "1.5 × 10⁻⁵", "10^-6")."""
    value = float((m["num"] or "1").lower().replace(",", ".").replace("−", "-"))
    power = m["pow"] or m["pow10"] or (m["sup"] or m["sup10"] or "").translate(_SUPERSCRIPT)
    return value * 10.0 ** int(power.replace("−", "-")) if power else value


_MEAN_BEFORE = re.compile(r"\b(?:mean|averaged?|bulk)\b(?:(?!\band\b)[^.;,()\d]){0,30}$", re.I)
_MEAN_AFTER = re.compile(r"[\s(]*(?:on average|mean|average|bulk)\b", re.I)


def stated_speed(description: str | None) -> float | None:
    """The speed written in the description [m/s]; None without one, or with several that differ."""
    return _single(speed for speed, _ in _speeds(description))


def stated_mean_speed(description: str | None) -> float | None:
    """The speed that the description calls the mean (average, bulk) one [m/s]."""
    text = description or ""
    return _single(speed for speed, m in _speeds(text)
                   if _MEAN_BEFORE.search(text[:m.start()]) or _MEAN_AFTER.match(text, m.end()))


def _single(values) -> float | None:
    values = list(values)
    return values[0] if values and all(math.isclose(v, values[0], rel_tol=1e-6) for v in values) else None


def _speeds(description: str | None) -> list[tuple[float, re.Match]]:
    speeds = []
    for m in _SPEED_PATTERN.finditer(description or ""):
        value = _with_power(m)
        if m["hour"]:
            hour = m["hour"].lower()
            value *= _PER_HOUR["n" if hour.startswith("knot") else hour[0]]
        else:
            value *= _SPEED_UNITS[m["unit"].lower()]
        speeds.append((value, m))
    return speeds


def _speed_and_reynolds_disagree(a: dict, text: str) -> list[str]:
    """The description states a speed and a Reynolds number that cannot both hold for the case's length
    and viscosity.  The case can only keep one of them, so the user is told before the run."""
    want, re_want = stated_speed(text), stated_reynolds(text)
    L, nu = _to_float(a.get("characteristic_length")), _to_float((a.get("fluid") or {}).get("nu"))
    speed = _first_inlet_speed(a.get("boundary_conditions") or []) or _to_float(a.get("characteristic_velocity"))
    if not (want and re_want and L and nu and speed) or abs(want * L / nu / re_want - 1) <= _RE_TOLERANCE:
        return []
    return [f"**Speed and Reynolds number:** the description says {want:g} m/s and Re = {re_want:g}, but with "
            f"L = {L:g} m and ν = {nu:g} m²/s that speed gives Re = {want * L / nu:.3g}. The case uses "
            f"{speed:.3g} m/s (Re = {speed * L / nu:.3g}). Check the speed, the size and the fluid."]


def stated_reynolds(description: str | None) -> float | None:
    """Reynolds number written in the user's description, e.g. "Re = 100", "Reynolds number
    of 2,000", "Re = 2 million", "Re = 5e5", "Re = 10^5", "Re = 2 × 10⁶"."""
    return _stated_number(_RE_PATTERN, description)


def stated_rayleigh(description: str | None) -> float | None:
    """Rayleigh number written in the description ("Ra = 1e5", "Rayleigh number of 10^6")."""
    return _stated_number(_RA_PATTERN, description)


def _consistent_rayleigh(a: dict, description: str | None, nu: float, notes: list[str]) -> None:
    """Natural convection: a stated Ra sets the cavity size (the temperatures are kept).
    Models picked e.g. a 1 m cavity with ΔT = 50 K for "Ra = 1e5", which is Ra ≈ 5e9."""
    ra_user = stated_rayleigh(description)
    if not ra_user:
        return
    from app.generators.buoyant_simple_foam import BuoyantSimpleFoamGenerator
    T_hot, T_cold, T_mean = BuoyantSimpleFoamGenerator._extract_temperatures(a)
    dT = abs(T_hot - T_cold)
    if dT <= 0 or nu <= 0:
        return
    alpha = nu / 0.71                                   # thermal diffusivity of air, Pr = 0.71
    L = _to_float(a.get("characteristic_length")) or 1.0
    ra = 9.81 / T_mean * dT * L ** 3 / (nu * alpha)
    if abs(ra / ra_user - 1) <= _RE_TOLERANCE:
        return
    if box := heated_cavity.stated_box(description):          # sizes written in the text are kept
        each = [9.81 / T_mean * dT * s ** 3 / (nu * alpha) for s in box]
        if not any(abs(r / ra_user - 1) <= _RE_TOLERANCE for r in each):
            notes.append(f"The description gives Ra = {ra_user:g}, but its sizes and temperatures give Ra = {each[0]:.3g} on the "
                         f"width and {each[1]:.3g} on the height. The sizes are kept: check the numbers.")
        return
    L_new = (ra_user * nu * alpha * T_mean / (9.81 * dT)) ** (1.0 / 3.0)
    notes.append(f"The description asks for Ra = {ra_user:g} but a {L:.3g} m cavity with ΔT = {dT:g} K "
                 f"gives Ra = {ra:.3g} — cavity size set to {L_new:.4g} m.")
    a["characteristic_length"] = round(L_new, 6)
    for key in ("channel_length", "channel_height"):
        if isinstance(a.get("geometry_params"), dict):
            a["geometry_params"].pop(key, None)


def _stated_number(pattern: re.Pattern, description: str | None) -> float | None:
    if not description:
        return None
    m = pattern.search(description)
    if not m:
        return None
    value = _to_float(m.group("num").replace(",", ""))
    if value is None:
        return None
    if m.group("exp"):
        value *= 10.0 ** int(m.group("exp"))
    power = m.group("pow") or (m.group("sup") or "").translate(_SUPERSCRIPT)
    if power:
        value = value ** int(power)
    power10 = m.group("pow10") or (m.group("sup10") or "").translate(_SUPERSCRIPT)
    if power10:
        value *= 10.0 ** int(power10)
    if m.group("word"):
        value *= _WORDS[m.group("word")]
    return value if value > 0 else None


def _fix_inlet_directions(a: dict, notes: list[str]) -> None:
    """Small models sometimes put the inlet velocity in the wrong component (e.g. (0, U, 0))."""
    geometry = a.get("geometry_type")
    if geometry not in _INLET_PLUS_X:
        return
    for bc in a["boundary_conditions"]:
        name, U = bc["patch_name"], bc["values"].get("U")
        if not is_inlet_name(name) or not U:
            continue
        speed = math.sqrt(sum(c * c for c in U))
        if speed == 0:
            continue
        if geometry == "t_junction" and name == "inlet2":          # branch inlet on the top face
            if U[1] > -0.1 * speed:
                bc["values"]["U"] = [0.0, -speed, 0.0]
                notes.append(f"Inlet velocity on {name} {_vec(U)} did not enter the branch — "
                             f"using (0, -{speed:g}, 0).")
        elif U[0] < 0.1 * speed:
            bc["values"]["U"] = [speed, 0.0, 0.0]
            notes.append(f"Inlet velocity on {name} {_vec(U)} did not point into the domain (+x) — "
                         f"using ({speed:g}, 0, 0).")


_WALL_NAME = re.compile(r"wall|lid|plate|belt|top|bottom|floor|ceiling|upper|lower", re.I)


def _missing_inflow(a: dict, nu: float, description: str | None, notes: list[str]) -> None:
    """Give the inlet a speed when the model gave zero or none.

    A model once answered (0, 0, 0) for "mean speed 0.05 m/s": the case ran without any flow.  Without an inlet
    entry the generators fall back to 1 m/s, which nobody asked for either."""
    if a["solver"] not in _INCOMPRESSIBLE + ("rhoSimpleFoam",) or a.get("geometry_type") in ("cavity", "dambreak", "plume"):
        return
    bcs = a["boundary_conditions"]
    speed_of = lambda bc: math.sqrt(sum(c * c for c in bc["values"].get("U") or []))      # noqa: E731
    inlets = [bc for bc in bcs if is_inlet_name(bc["patch_name"])]
    if any(speed_of(bc) > 0 for bc in inlets):
        return
    if any(bc["values"].get("U") for bc in inlets) and any(speed_of(bc) > 0 and _WALL_NAME.search(bc["patch_name"]) for bc in bcs):
        return                                                    # no inflow, but a wall that moves
    re_user, length = stated_reynolds(description), a["characteristic_length"]
    sources = [(stated_speed(description), "the description's speed"),
               (max((speed_of(bc) for bc in bcs), default=0.0), "the speed it gave for another boundary"),
               (re_user * nu / length if re_user else None, f"the speed for Re = {re_user or 0:g}"),
               (a["characteristic_velocity"], "its characteristic velocity; check it")]
    speed, source = next(((s, why) for s, why in sources if s), (None, ""))
    if speed is None:
        raise AnalysisError("no inlet speed was found, so nothing would flow. Add the speed (or the Reynolds number) to the description")
    if not inlets:
        inlets = [{"patch_name": "inlet", "type": "fixedValue", "values": {}}]
        bcs.extend(inlets)
    for bc in inlets:
        bc["values"]["U"] = [speed, 0.0, 0.0]
    a["characteristic_velocity"] = a["characteristic_velocity"] or speed
    notes.append(f"The model gave no inlet speed: using {speed:.4g} m/s ({source}).")


def _mean_inlet_speed(a: dict, description: str | None, notes: list[str]) -> None:
    """With a developed profile the inlet speed is the mean one, but models also answer its maximum.

    "Mean speed 0.05 m/s, parabolic profile" came back as 0.1 m/s, which doubled the flow rate.  A speed that the
    description calls the mean always wins; any other single speed only when the model's is 1.5 or 2 times it, the
    ratio of maximum to mean between two walls and in a pipe."""
    if not (inlet_profile.asked_for(description) or a.get("inlet_profile") == "developed") or not inlet_profile.supported(a):
        return
    inlets = [bc for bc in a["boundary_conditions"] if is_inlet_name(bc["patch_name"]) and any(bc["values"].get("U") or [])]
    speeds = [math.sqrt(sum(c * c for c in bc["values"]["U"])) for bc in inlets]
    speed, mean = _single(speeds), stated_mean_speed(description)
    want = mean or (None if inlet_profile.states_maximum(description) else stated_speed(description))
    if not speed or not want or math.isclose(speed, want, rel_tol=0.01):
        return
    if not mean and not any(math.isclose(speed, r * want, rel_tol=0.01) for r in (1.5, 2.0)):
        return
    for bc in inlets:
        bc["values"]["U"] = [c * want / speed for c in bc["values"]["U"]]
    a["characteristic_velocity"] = want
    notes.append(f"The model gave an inlet speed of {speed:.4g} m/s, but the description's mean speed is {want:.4g} m/s: using "
                 f"{want:.4g} m/s. The profile adds the higher speed in the middle by itself.")


def _vec(U) -> str:
    return "(" + ", ".join(f"{c:g}" for c in U) + ")"


_SIZE = r"(\d+(?:[.,]\d+)?(?:e[-+]?\d+)?)[ -]?(mm|cm|µm|μm|um|m|inch(?:es)?|ft)\b"
_SIZE_UNITS = {"mm": 1e-3, "cm": 1e-2, "µm": 1e-6, "μm": 1e-6, "um": 1e-6, "m": 1.0, "inch": 0.0254, "inches": 0.0254, "ft": 0.3048}
_ROUND = r"(?P<{}>diameter|radius)\b(?! of curvature)"
_ROUND_SIZE = (
    re.compile(_SIZE + r"[ -](?:(?:in|inner|outer|internal|external|inside|outside|nominal|pipe|cylinder)[ -]){0,2}"
               + _ROUND.format("what"), re.I),
    re.compile(r"(?<!bend )(?<!curvature )" + _ROUND.format("what") + r"(?: ?\(?[DdRr]\)?)? ?(?:of|=|:|is|≈)? ?" + _SIZE, re.I),
    re.compile(r"\b(?P<what>D) ?= ?" + _SIZE))


def stated_diameter(description: str | None) -> float | None:
    """The diameter [m] written in the description, as a diameter or a radius; None without one or with several."""
    found = []
    for pattern in _ROUND_SIZE:
        for m in pattern.finditer(description or ""):
            number, unit = (g for g in m.groups() if g != m["what"])
            size = float(number.lower().replace(",", ".")) * _SIZE_UNITS[unit.lower()]
            found.append(size * (2 if m["what"].lower() == "radius" else 1))
    if not found or found[0] <= 0 or any(not math.isclose(d, found[0], rel_tol=1e-6) for d in found):
        return None
    return found[0]


_NOT_THE_BORE = re.compile(r"\b(?:orifice|hole|cylinder|sphere|ball|particle|nozzle|throat|venturi|jet|bundle|bank|shell|rod|wire|probe|valve|"
                           r"annul\w+|coaxial|concentric|outer|external|outside|nominal|roughness)s?\b", re.I)


def stated_pipe_diameter(description: str | None) -> float | None:
    """The inner diameter [m] of the one pipe in the description; None when the size could be that of something else."""
    text = description or ""
    return stated_diameter(text) if _ROUND_DUCT.search(text) and not _NOT_THE_BORE.search(text) else None


_STEP_HEIGHT = (                                        # "step 2 cm high", "step height H = 2 cm", "2 cm high step"
    re.compile(r"(?<!time )\bstep,? (?:(?:is|of|that|which|with|a|height) ){0,4}" + _SIZE + r"[ -](?:high|tall|(?:in )?height)\b", re.I),
    re.compile(r"\bstep(?:'s)? height(?: ?\(?[HhSs]\)?)? ?(?:of|=|:|is|≈)? ?" + _SIZE, re.I),
    re.compile(r"(?<!time )\bstep (?:of|with a) height (?:of )?" + _SIZE, re.I),
    re.compile(_SIZE + r"[ -](?:high|tall) (?:(?:backward|forward)[ -]facing )?step\b", re.I))
_ROUND_DUCT = re.compile(r"\b(?:pipe|pipeline|tube|elbow)s?\b", re.I)


def stated_step_height(description: str | None) -> float | None:
    """The height [m] of a step written in the description; None without one or with several."""
    found = [float(m.group(1).lower().replace(",", ".")) * _SIZE_UNITS[m.group(2).lower()]
             for pattern in _STEP_HEIGHT for m in pattern.finditer(description or "")]
    return found[0] if found and found[0] > 0 and all(math.isclose(h, found[0], rel_tol=1e-6) for h in found) else None


_RE_BASIS = re.compile(r"\bRe\w*\b(?:[^.]|\.(?=\d)){0,40}\bbased on\b(?: the| its)?", re.I)
_THE_STEP = re.compile(r" step\b", re.I)
_THE_BORE = re.compile(r" (?:(?:pipe|tube|elbow|inner|internal|inside)(?:'s)? ){0,2}diameter\b(?! of (?!(?:the |this )?(?:pipe|tube|elbow)\b))", re.I)


def _own_length(length: float, description: str | None, notes: list[str]) -> float:
    """Own mesh or STL file: the length behind Re is the step height or pipe diameter that the description gives.

    A model once took the square root of the inlet area of a mesh one cell thick: Re came out 2.5 times too large,
    and a Reynolds number stated in the description would have changed the inlet speed by as much."""
    step = stated_step_height(description)
    want = step or (stated_diameter(description) if _ROUND_DUCT.search(description or "") else None)
    if not want or math.isclose(length, want, rel_tol=0.01):
        return length
    basis = _RE_BASIS.search(description or "")
    if basis and not (_THE_STEP if step else _THE_BORE).match(description, basis.end()):          # on some other length
        return length
    notes.append(f"Reynolds number on the {'step height' if step else 'pipe diameter'}, {want:g} m (the model used a length of {length:g} m).")
    return want


def _diameter(a: dict, description: str | None, notes: list[str]) -> None:
    """A pipe's or a cylinder's Reynolds number uses its diameter.

    Small models give the radius as the characteristic length: Re is then half its usual value, and a Reynolds
    number stated in the description would double the velocity."""
    shape = a.get("geometry_type")
    if shape not in ("pipe", "cylinder"):
        return
    key = f"{shape}_radius"
    gp = a["geometry_params"] = dict(a["geometry_params"]) if isinstance(a.get("geometry_params"), dict) else {}
    radius, stated = _to_float(gp.get(key)), stated_diameter(description)
    if stated and radius and abs(2 * radius / stated - 1) > 0.01:
        notes.append(f"The description gives a {shape} diameter of {stated:g} m: using it instead of the model's {2 * radius:g} m.")
    if stated:
        radius = gp[key] = stated / 2
    if not radius or radius <= 0 or re.search(r"\bbased on (?:the |its )?(?:\w+ )?radius\b", description or "", re.I):
        return
    length = _to_float(a.get("characteristic_length"))
    if not length or abs(length / (2 * radius) - 1) > 0.01:
        if length:
            notes.append(f"Reynolds number on the {shape} diameter, {2 * radius:g} m (the model used a length of {length:g} m).")
        a["characteristic_length"] = 2 * radius


def _consistent_reynolds(a: dict, solver: str, char_len: float, nu: float,
                         description: str | None, notes: list[str]) -> float | None:
    """Make Re, the inlet velocity, the length and the viscosity agree.

    * The user's description states Re → it wins: the inlet velocities are rescaled
      (incompressible solvers only — for compressible flow that would change the Mach number).
    * Otherwise the velocity wins: the model's Re is replaced by U·L/ν when they disagree.
    """
    re_model = _to_float(a.get("Re"))
    re_model = re_model if re_model and re_model > 0 else None
    speed = _first_inlet_speed(a["boundary_conditions"])
    re_flow = speed * char_len / nu if speed > 0 else None
    if re_flow is None:
        return re_model

    re_user = stated_reynolds(description)
    if re_user and abs(re_flow / re_user - 1) > _RE_TOLERANCE:
        if solver in _INCOMPRESSIBLE:
            scale = re_user / re_flow
            for bc in a["boundary_conditions"]:
                if is_inlet_name(bc["patch_name"]) and bc["values"].get("U"):
                    bc["values"]["U"] = [c * scale for c in bc["values"]["U"]]
            a["characteristic_velocity"] = speed * scale
            notes.append(
                f"The model's inputs give Re = U·L/ν = {re_flow:.3g}, but the description asks for "
                f"Re = {re_user:g}: inlet velocity rescaled from {speed:.4g} to {speed * scale:.4g} m/s "
                f"(L = {char_len:g} m, ν = {nu:g} m²/s)."
            )
            return re_user
        notes.append(f"The description asks for Re = {re_user:g} but U·L/ν = {re_flow:.3g}; the "
                     "velocity is kept (it sets the Mach number) — check the inputs.")
        return re_flow

    if re_model and abs(re_flow / re_model - 1) > _RE_TOLERANCE:
        notes.append(f"The model reported Re = {re_model:.3g}, but its inlet velocity, length and "
                     f"viscosity give U·L/ν = {re_flow:.3g} — using {re_flow:.3g}.")
    return re_flow


def _viscosity_matches_stated_re(a: dict, nu_raw: Any, description: str | None) -> bool:
    """True if an out-of-range ν is consistent with a Reynolds number stated in the description."""
    nu, re_user = _to_float(nu_raw), stated_reynolds(description)
    L = _to_float(a.get("characteristic_length"))
    if not (nu and nu > 0 and re_user and L and L > 0) or nu > 1e3:
        return False
    speeds = []
    for bc in a.get("boundary_conditions") or []:
        U = (bc.get("values") or {}).get("U") if isinstance(bc, dict) else None
        if is_inlet_name((bc or {}).get("patch_name")) and isinstance(U, (list, tuple)):
            comps = [_to_float(c) or 0.0 for c in U]
            speeds.append(math.sqrt(sum(c * c for c in comps)))
    speed = max(speeds, default=0.0) or _to_float(a.get("characteristic_velocity")) or 0.0
    return speed > 0 and abs(speed * L / nu / re_user - 1) <= _RE_TOLERANCE


def _has_inflow(a: dict) -> bool:
    """True if any inlet patch has a non-zero numeric velocity (raw, before sanitising)."""
    for bc in a.get("boundary_conditions") or []:
        if not isinstance(bc, dict) or not is_inlet_name(bc.get("patch_name")):
            continue
        U = (bc.get("values") or {}).get("U")
        if isinstance(U, (list, tuple)):
            comps = [_to_float(c) for c in U]
            if all(c is not None for c in comps) and any(abs(c) > 1e-9 for c in comps):
                return True
    return False


def _first_inlet_speed(bcs: list) -> float:
    for bc in bcs:
        if is_inlet_name(bc.get("patch_name", "")) and "U" in bc["values"]:
            return math.sqrt(sum(c * c for c in bc["values"]["U"]))
    return 0.0


def _sanitize_geometry_params(raw: Any, geometry: str | None, char_len: float,
                              notes: list[str]) -> dict:
    gp: dict = dict(raw) if isinstance(raw, dict) else {}
    # Keys the generators read beyond the schema (STL / snappy tuning)
    for key in list(gp):
        if key in GEOMETRY_PARAM_KEYS or key == "xo1":
            f = _to_float(gp[key])
            if gp[key] is not None and (f is None or f <= 0):
                notes.append(f"Ignored invalid geometry parameter {key}={gp[key]!r}.")
                f = None
            gp[key] = f

    def fix(key: str, limit: float, why: str) -> None:
        if gp.get(key) is not None and gp[key] > limit:
            notes.append(f"{key}={gp[key]:g} m {why} — reduced to {limit:g} m.")
            gp[key] = limit

    if geometry == "cylinder":
        H = gp.get("channel_height")
        L = gp.get("channel_length")
        if H:
            fix("cylinder_radius", 0.2 * H, f"does not fit in a {H:g} m high domain")
        if L and gp.get("cx") is not None:
            fix("cx", 0.6 * L, f"leaves no wake region in a {L:g} m long domain")
    elif geometry == "airfoil":
        chord = gp.get("chord") or char_len
        fix("thickness", 0.4 * chord, f"is too thick for a {chord:g} m chord")
    elif geometry == "backstep":
        H, L = gp.get("channel_height"), gp.get("channel_length")
        if H:
            fix("step_height", 0.8 * H, f"must be smaller than the {H:g} m channel height")
        if L:
            # the recirculation reattaches 6–8 step heights downstream: keep at least 15 of them
            # (a fixed 70 % of the length moved a correctly placed step with 30 heights left)
            h = gp.get("step_height")
            limit = L - 15 * h if h and L - 15 * h > 0.3 * L else 0.7 * L
            fix("step_x", limit, f"leaves no room downstream in a {L:g} m channel")
    elif geometry == "pipe":
        L = gp.get("pipe_length")
        if L:
            fix("pipe_radius", 0.5 * L, f"is larger than half the {L:g} m pipe length")
    elif geometry == "dambreak":
        _water_column(gp, notes)
    return gp


def _water_column(gp: dict, notes: list[str]) -> None:
    """Complete the tank and the water column in it, and say what was assumed.  (The column's size used to be
    dropped without a word: every case started with 30 % of the tank's length and half its height.)"""
    L, H, w, h = (gp.get(k) for k in ("channel_length", "channel_height", "x_water", "y_water"))
    if not (L or H or w or h):
        notes.append("No tank or water size given — the water column takes 30 % of the tank's length and half its height.")
        return
    if not L:
        L = 4 * w if w else 2 * (H or 2 * h)
        notes.append(f"No tank length given — using {L:g} m.")
    if not H:
        H = 2 * h if h else L / 2
        notes.append(f"No tank height given — using {H:g} m.")
    if h and h > 0.9 * H:
        notes.append(f"The {h:g} m high water column leaves no air above it in a {H:g} m high tank — "
                     f"using a {1.25 * h:g} m high tank.")
        H = 1.25 * h
    if w and w > L:
        notes.append(f"The water column ({w:g} m) is wider than the {L:g} m long tank — it fills the tank's length.")
        w = L
    if not w:
        w = round(0.3 * L, 6)
        notes.append(f"No width given for the water column — using {w:g} m (30 % of the tank's length).")
    if not h:
        h = round(0.5 * H, 6)
        notes.append(f"No height given for the water column — using {h:g} m (half the tank's height).")
    gp.update(channel_length=L, channel_height=H, x_water=w, y_water=h)
