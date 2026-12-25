"""
BuoyantSimpleFoam case generator.

Generates a steady-state buoyancy-driven flow case (natural convection).
Extra files: 0/T, 0/alphat, constant/radiationProperties, constant/g.
"""

import math
from pathlib import Path

from .base import BaseCaseGenerator
from app.heated_cavity import heat_layer, wall_temperatures
from app.naming import is_inlet_name


# Sutherland's law for air, mu = As sqrt(T) / (1 + Ts/T)
SUTHERLAND_AIR = (1.458e-6, 110.4)
PLUME_ITERATIONS = 15000
TURBULENT_ITERATIONS = 10000      # a tall turbulent cavity was still changing by 2 % per 100 iterations after 2000
CELLS_IN_LAYER = 10               # equal cells are kept as long as this many fit into the layer that carries the heat
CELLS_IN_TALL_LAYER = 5           # …and in a tall narrow cavity this many: thin cells gave the same heat there (1.5 m x 0.1 m)
THIN_WALL_CELLS = 80              # else cells across a square cavity, thin at the walls…
WALL_CELL = 1 / 14                # …where they have this share of that layer: Nusselt number at Ra 1e6 and 1e7 within 1 %
LONGEST_CELL = 4                  # length over width of the cells along the long side of a tall or wide cavity


def plume_temperatures(analysis: dict) -> tuple[float, float]:
    """(source T, ambient T) of a plume: the inlet's T, and T_ref or another patch's T."""
    src = amb = None
    for bc in analysis.get("boundary_conditions") or []:
        t = (bc.get("values") or {}).get("T")
        if t is None:
            continue
        if is_inlet_name(bc.get("patch_name")):
            src = float(t)
        elif amb is None:
            amb = float(t)
    amb = float(analysis.get("T_ref") or amb or 293.15)
    return (src if src is not None else amb + 50.0), amb


class BuoyantSimpleFoamGenerator(BaseCaseGenerator):
    """Generate a complete buoyantSimpleFoam case directory."""

    solver_name = "buoyantSimpleFoam"
    default_geometry_type = "cavity"

    def generate(self, analysis: dict, output_dir: Path) -> None:
        output_dir.mkdir(parents=True, exist_ok=True)
        ctx = self._build_context(analysis)

        # --- 0/ field files ---
        turb = ctx["turb_model"]
        for fname in ("U", "p", "p_rgh", "T", "alphat"):
            self.write(output_dir, f"0/{fname}", self.render(f"0/{fname}", ctx))
        if turb in ("kEpsilon", "kOmegaSST"):
            self.write(output_dir, "0/k", self.render("0/k", ctx))
        if turb == "kEpsilon":
            self.write(output_dir, "0/epsilon", self.render("0/epsilon", ctx))
        elif turb == "kOmegaSST":
            self.write(output_dir, "0/omega", self.render("_shared/0/omega", ctx))
        elif turb == "SpalartAllmaras":
            self.write(output_dir, "0/nuTilda", self.render("_shared/0/nuTilda", ctx))
        self.write(output_dir, "0/nut", self.render("0/nut", ctx))

        # --- system/ ---
        self.write(output_dir, "system/controlDict",   self.render("system/controlDict",   ctx))
        self.write(output_dir, "system/fvSchemes",     self.render("system/fvSchemes",     ctx))
        self.write(output_dir, "system/fvSolution",    self.render("system/fvSolution",    ctx))
        self.write_mesh(output_dir, ctx, analysis)
        if ctx["geometry_type"] == "plume":            # hydrostatic start (see Allrun)
            self.write(output_dir, "system/setExprFieldsDict", self.render("system/setExprFieldsDict", ctx))

        # --- constant/ ---
        self.write(output_dir, "constant/thermophysicalProperties",   self.render("constant/thermophysicalProperties",   ctx))
        self.write(output_dir, "constant/turbulenceProperties", self.render("constant/turbulenceProperties", ctx))
        self.write(output_dir, "constant/radiationProperties",  self.render("constant/radiationProperties",  ctx))
        self.write(output_dir, "constant/g",                    self.render("constant/g",                    ctx))

        # --- run scripts + README ---
        self.write_run_scripts(output_dir, ctx)

        # --- post-processing dicts ---
        self.write_postprocessing_files(output_dir, ctx)

        # --- snappyHexMesh files (only when geometry_type == 'stl_import') ---
        if ctx.get("geometry_type") == "stl_import":
            self.write_snappy_files(output_dir, ctx, analysis)

    # ------------------------------------------------------------------

    # Specific gas constant for air: R0 / mol_weight = 8314 / 28.9 ≈ 287.7 J/(kg·K)
    _R_AIR = 8314.0 / 28.9

    def _build_context(self, analysis: dict) -> dict:
        ctx = self._base_context(analysis)

        fluid = analysis.get("fluid", {})
        nu = float(fluid.get("nu") or 1.5e-5)

        char_len = analysis.get("characteristic_length", 1.0)
        char_vel = analysis.get("characteristic_velocity", 0.1)
        inlet_speed = ctx["inlet_speed"]

        # Extract temperatures first — needed for ideal-gas rho computation below
        T_hot, T_cold, T_initial = self._extract_temperatures(analysis)

        # Compute mu from the ideal-gas EOS (p = rho*R*T) rather than trusting
        # fluid.rho from the LLM, which is often in wrong units (e.g. g/cm³).
        # rho_ref = p_atm / (R_air * T_initial)
        rho = 101325.0 / (self._R_AIR * max(T_initial, 200.0))
        mu = nu * rho

        # Turbulence quantities.  In natural convection there is no inlet, so
        # the relevant velocity scale is the free-fall (buoyant) velocity
        # U_b = sqrt(g·β·ΔT·L) with β = 1/T_mean for an ideal gas.  Using a
        # tiny placeholder velocity instead gives k/ε ~1000× too small and the
        # kEpsilon run diverges (negative temperature) within a few iterations.
        g = 9.81
        beta = 1.0 / max(T_initial, 1.0)
        dT = abs(T_hot - T_cold)
        U_buoyant = math.sqrt(g * beta * max(dT, 1.0) * max(char_len, 1e-6))
        U_scale = max(inlet_speed if inlet_speed > 0.01 else 0.0, U_buoyant, 0.01)
        I = 0.05
        k_inlet = 1.5 * (U_scale * I) ** 2
        L_mix = char_len * 0.07
        eps_inlet = (0.09 ** 0.75) * (k_inlet ** 1.5) / max(L_mix, 1e-8)

        # Domain sizing: square cavity (equal width and height)
        domain_x = round(char_len, 4)
        domain_y = round(char_len, 4)
        domain_z = round(char_len * 0.1, 4)
        nx = max(20, int(char_len / char_len * 50))
        ny = max(20, int(char_len / char_len * 50))
        nz = 1
        domain_x, domain_y, nx, ny = self._mesh_overrides(ctx, analysis, domain_x, domain_y, nx, ny)
        counts = analysis.get("suggested_mesh") or {}
        if ctx["geometry_type"] == "cavity" and counts.get("nx") is None and counts.get("ny") is None:
            # Square cells all along a tall cavity cost time and gain nothing: the flow changes across it
            ratio = domain_y / domain_x
            if ratio > 1:
                ny = max(nx, round(ny / min(ratio, LONGEST_CELL)))
            else:
                nx = max(ny, round(nx * max(ratio, 1 / LONGEST_CELL)))

        if ctx["geometry_type"] == "cavity":
            # The larger the cavity, the thinner the layer that carries the heat: 50 equal cells put one 15 mm cell
            # over the whole layer of a 0.75 m cavity, and the heat came out 30 % below the measured one.
            layer, refine = heat_layer(T_hot, T_cold, domain_y, nu), ctx["_refine"]
            enough = CELLS_IN_TALL_LAYER if domain_y > LONGEST_CELL * domain_x else CELLS_IN_LAYER
            if domain_x / nx * refine > layer / enough:
                if counts.get("nx") is None and counts.get("ny") is None:
                    nx, ny = (max(round(THIN_WALL_CELLS * refine), n) for n in (nx, ny))    # the long side has enough
                ctx["_wall_cell"] = layer * WALL_CELL / refine           # refinement scales the whole mesh, wall cells too

        omega_inlet = eps_inlet / (0.09 * max(k_inlet, 1e-30))
        nuTilda_inlet = nu * 3.0
        ctx.update(
            nu=f"{nu:.6e}",
            mu=f"{mu:.6e}",
            rho=rho,
            p_ref=101325,
            k_inlet=f"{k_inlet:.6e}",
            eps_inlet=f"{eps_inlet:.6e}",
            omega_inlet=f"{omega_inlet:.6e}",
            nuTilda_inlet=f"{nuTilda_inlet:.6e}",
            T_hot=T_hot,
            T_cold=T_cold,
            T_initial=T_initial,
            domain_x=domain_x,
            domain_y=domain_y,
            domain_z=domain_z,
            nx=nx,
            ny=ny,
            nz=nz,
        )
        if ctx["turb_model"] != "laminar" or "_wall_cell" in ctx:       # thin cells settle slowly too
            ctx["n_iterations"] = TURBULENT_ITERATIONS
        ctx["hot_on_right"] = analysis.get("hot_side") == "right"
        self._build_geometry_extra(ctx["geometry_type"], analysis, ctx)
        if ctx["geometry_type"] == "plume":
            self._plume_context(analysis, ctx, nu)
        if (analysis.get("fluid") or {}).get("sutherland"):
            ctx.update(sutherland=True, sutherland_As=f"{SUTHERLAND_AIR[0]:.6e}", sutherland_Ts=SUTHERLAND_AIR[1])
        return ctx

    def _plume_context(self, analysis: dict, ctx: dict, nu: float) -> None:
        """Source and ambient states of an open plume.

        The ambient air is still, so its turbulence is set low (eddy viscosity about half
        the molecular one): the plume's own shear produces the turbulence. Much smaller
        values (k ~ 1e-6, ε ~ 1e-9) made k-ε crash in the first milliseconds."""
        T_src, T_amb = plume_temperatures(analysis)
        w = max(ctx["inlet_speed"], 1e-3)
        r0 = float(ctx["source_r"])
        rho_amb = 101325.0 / (self._R_AIR * T_amb)
        # velocity scale: the larger of the source velocity and the buoyant velocity
        U = max(w, math.sqrt(9.81 * abs(T_src - T_amb) / T_amb * 2 * r0))
        k_in = 1.5 * (0.01 * U) ** 2                       # 1 % turbulence at the source
        eps_in = 0.09 ** 0.75 * k_in ** 1.5 / (0.07 * 2 * r0)
        k_amb = 1.5 * (0.005 * U) ** 2
        eps_amb = 0.09 * k_amb ** 2 / (0.5 * nu)
        ctx.update(
            T_hot=T_src, T_cold=T_amb, T_initial=T_amb, T_inlet=T_src, T_amb=T_amb,
            rho=rho_amb, mu=f"{nu * rho_amb:.6e}", rho_g=round(rho_amb * 9.81, 6),
            k_inlet=f"{k_in:.6e}", eps_inlet=f"{eps_in:.6e}",
            omega_inlet=f"{eps_in / (0.09 * k_in):.6e}",
            k_amb=f"{k_amb:.6e}", eps_amb=f"{eps_amb:.6e}", omega_amb=f"{eps_amb / (0.09 * k_amb):.6e}",
            # the far plume converges slowly: about 10 000 iterations on the default mesh
            n_iterations=PLUME_ITERATIONS,
        )

    @staticmethod
    def _extract_temperatures(analysis: dict) -> tuple:
        """Return (T_hot, T_cold, T_initial) from the analysis dict."""
        T_hot, T_cold = wall_temperatures(analysis.get("boundary_conditions") or [])
        if T_hot is None:
            T_hot = 350.0 if T_cold is None or T_cold < 350.0 else T_cold + 50.0
        if T_cold is None:
            T_cold = 300.0 if T_hot > 300.0 else T_hot - 50.0
        T_initial = 0.5 * (T_hot + T_cold)
        return T_hot, T_cold, T_initial
