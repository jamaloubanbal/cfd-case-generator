"""
Result reviewer: judges a case *after* it has run.

A run that finishes without errors can still be wrong: at the wrong inlet speed, not
converged, losing mass, or with a mesh the turbulence model's wall treatment does not
suit. ``review(case_dir)`` reads the results and computes, in Python:

* **request vs simulation**: the speed, Re and Mach in the description against the files;
* **convergence**: final residuals, whether the solver met its tolerances, the Courant number;
* **steady flow**: how much the velocity still changes between the last two saved results;
* **mass balance**: net flux through the open boundaries;
* **wall y⁺**: from the near-wall cells, against the model's valid range;
* **separation**: a note where k-ω SST with wall functions may place it wrongly;
* **field sanity**: NaN, velocities far above the inflow, negative k, alpha out of [0, 1].

``explain(review, …)`` then asks an LLM (optional) for a verdict, a plain-language
explanation.  What to do next comes from ``next_steps.py``, not from the LLM.  ``write_report`` saves it all to ``review.md``.

The request is read from ``cfdgen_analysis.json``, which the CLI and the web app save in
every generated case (``save_request``).
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from app.naming import is_inlet_name

REQUEST_FILE = "cfdgen_analysis.json"
_RANK = {"pass": 0, "info": 0, "warn": 1, "fail": 2}
_VERDICT = {0: "trustworthy", 1: "questionable", 2: "unreliable"}
_TRANSIENT = {"pimpleFoam", "interFoam"}
_NO_FLOW = 1e-9                         # m/s: below this nothing flows (micro-channels have about 1e-6)
_STILL_CHANGING = 0.01                  # velocity change per 100 iterations; settled runs end below 0.003
_HEAT_APART = 0.05           # closed buoyant case: heat given and taken may differ by this share
_HEAT_MOVED = 0.02           # …and their mean may move by this share over the last saved results
_CELLS_IN_HEAT_LAYER = 3     # wall cells must be at least this many times thinner than the layer that carries the heat
_STILL_TO_COME = 0.05                   # estimated change if the run went on for as long again (see postprocess/drift.py)
_Y_PLUS_RESOLVED = 5                    # mean y⁺ up to which the flow is calculated down to the wall
_SEPARATED = 0.01                       # share of the wall area with backflow worth a note
_Y_PLUS_LAMINAR = 11.53       # where the viscous and log layers meet (κ = 0.41, E = 9.8), as in OpenFOAM


@dataclass
class Check:
    name: str
    status: str            # pass | info | warn | fail
    message: str


@dataclass
class Review:
    case_dir: Path
    checks: list[Check] = field(default_factory=list)
    facts: dict = field(default_factory=dict)
    explanation: dict | None = None        # LLM: verdict, summary
    steps: list[str] = field(default_factory=list)        # what to do next (next_steps.py)

    @property
    def verdict(self) -> str:
        worst = max((_RANK[c.status] for c in self.checks), default=0)
        if self.explanation and self.explanation.get("verdict") in _VERDICT.values():
            llm = {v: k for k, v in _VERDICT.items()}[self.explanation["verdict"]]
            worst = max(worst, llm)        # the LLM may be stricter, never more lenient
        return _VERDICT[worst]

    def add(self, name: str, status: str, message: str) -> None:
        self.checks.append(Check(name, status, message))


# ── Saving the request with the case ─────────────────────────────────────────

def save_request(case_dir: Path, analysis: dict, description: str | None) -> None:
    """Store the (sanitised) analysis and the user's description in the case."""
    clean = {k: v for k, v in analysis.items() if not k.startswith("_")}
    data = {"description": description or "", "analysis": clean}
    Path(case_dir, REQUEST_FILE).write_text(json.dumps(data, indent=2, default=str))


def _load_request(case_dir: Path) -> tuple[dict, str]:
    p = case_dir / REQUEST_FILE
    if not p.exists():
        return {}, ""
    data = json.loads(p.read_text())
    return data.get("analysis") or {}, data.get("description") or ""


# ── Helpers ──────────────────────────────────────────────────────────────────

def _application(case_dir: Path) -> str:
    m = re.search(r"^\s*application\s+(\w+)\s*;", (case_dir / "system/controlDict").read_text(), re.M)
    return m.group(1) if m else ""


def _nu(case_dir: Path, analysis: dict) -> float | None:
    tp = case_dir / "constant/transportProperties"
    if tp.exists():
        m = re.search(r"^\s*nu\s+(?:\[[^\]]*\]\s*)?([\d.eE+\-]+)\s*;", tp.read_text(), re.M)
        if m:
            return float(m.group(1))
    nu = (analysis.get("fluid") or {}).get("nu")
    return float(nu) if nu else None


def _last_float(pattern: str, text: str) -> float | None:
    found = re.findall(pattern, text)
    return float(found[-1]) if found else None


# ── The review ───────────────────────────────────────────────────────────────

def review(case_dir: str | Path, quick: bool = False) -> Review:
    """Deterministic review of a case that has run (*quick*: it was shortened on purpose)."""
    from app.agent import continue_from
    from app.next_steps import next_steps

    r = _checks(Path(case_dir))
    analysis, _ = _load_request(r.case_dir)
    transient = r.facts.get("solver") in _TRANSIENT or bool(analysis.get("is_transient"))
    try:
        can_continue = continue_from(r.case_dir) is not None
    except (OSError, ValueError, KeyError):
        can_continue = False
    r.steps = next_steps(r, analysis, transient=transient, can_continue=can_continue, quick=quick)
    return r


def _checks(case_dir: Path) -> Review:
    from app.postprocess import FoamCase
    from app.log_parser import parse_foam_log

    r = Review(case_dir)
    analysis, description = _load_request(case_dir)
    app = _application(case_dir)
    log_path = case_dir / f"log.{app}"
    if not log_path.exists():
        r.add("Run", "fail", f"No solver log (log.{app}): the case has not been run.")
        return r
    log = log_path.read_text(errors="replace")
    case = FoamCase(case_dir)
    t = case.latest_time()
    if float(t) == 0:
        r.add("Run", "fail", "The solver wrote no results (only the 0/ directory exists).")
        return r
    r.facts.update(solver=app, latest_time=float(t), cells=case.n_cells)
    transient = app in _TRANSIENT or bool(analysis.get("is_transient"))

    _check_convergence(r, log, transient, parse_foam_log(log), _idle_components(case, t),
                       _planned_end(case_dir))
    if not transient and r.checks[-1].status != "fail":
        if "converged in" not in r.checks[-1].message:
            _check_settled(r, case, t)
        _check_drift(r, case, t, app)
    unsettled = [c for c in r.checks if c.name in ("Convergence", "Steady flow") and c.status in ("warn", "fail")]
    if not transient and unsettled and analysis.get("geometry_type") in ("cylinder", "rectangular_obstacle"):
        unsettled[-1].message += (" Likely cause: the wake of the bluff body sheds vortices, so the flow has "
                         "no steady solution; use a transient solver (pimpleFoam).")
    inlet_speed = _check_request(r, case, analysis, description, case_dir)
    _check_left_out(r, analysis)
    _check_size(r, case, analysis, description)
    _check_mass(r, case, t)
    _check_yplus(r, case, t, analysis, case_dir)
    if not transient and app == "buoyantSimpleFoam":
        _check_wall_heat(r, case, t, analysis)
    if not transient:
        _check_separation(r, case, t, analysis, case_dir)
    u_ref = inlet_speed or _buoyant_velocity(case, t, analysis) or analysis.get("characteristic_velocity")
    _check_fields(r, case, t, u_ref)
    return r


def _idle_components(case, t: str) -> set[str]:
    """Velocity components that are ~0 everywhere (e.g. Uz on a wedge): their normalised
    residuals are noise and say nothing about convergence."""
    try:
        return idle_components(case.field("U", t))
    except Exception:
        return set()


def idle_components(U) -> set[str]:
    U = np.atleast_2d(U)
    scale = float(np.abs(U).max()) or 1.0
    return {f"U{c}" for i, c in enumerate("xyz") if float(np.abs(U[:, i]).max()) < 1e-3 * scale}


def _planned_end(case_dir: Path) -> float | None:
    control = case_dir / "system" / "controlDict"
    end = re.search(r"^\s*endTime\s+([\d.eE+-]+)\s*;", control.read_text(errors="replace"), re.M) if control.exists() else None
    return float(end[1]) if end else None


def _check_convergence(r: Review, log: str, transient: bool, parsed: dict,
                       idle: set[str] = frozenset(), planned_end: float | None = None) -> None:
    finished = bool(re.search(r"^End\s*$", log, re.M))
    # pcorr only corrects the fluxes of moving or two-phase cases, at the start or the restart of a run
    final = {f: v[-1] for f, v in parsed["residuals"].items() if v and f not in idle and not f.startswith("pcorr")}
    n_steps = len(parsed["times"]) or parsed["n_iters"]
    if parsed["times"] and not transient:              # a continued run: its log starts later
        n_steps = max(n_steps, int(parsed["times"][-1]))
    r.facts.update(iterations=n_steps,
                   final_residuals={f: float(f"{v:.3g}") for f, v in final.items()})
    if not finished:
        r.add("Convergence", "fail", "The solver log has no final 'End': the run crashed or was stopped.")
        return
    if any(not math.isfinite(v) for v in final.values()):
        r.add("Convergence", "fail", "Residuals became NaN or infinite.")
        return
    worst_f, worst = max(final.items(), key=lambda kv: kv[1], default=("", 0.0))
    last = parsed["times"][-1] if parsed["times"] else None         # a time limit or the Stop button also ends with 'End'
    early = last is not None and planned_end is not None and last < 0.999 * planned_end
    if transient:
        co = _last_float(r"Courant Number mean:\s*[\d.eE+\-]+\s*max:\s*([\d.eE+\-]+)", log)
        r.facts["max_courant"] = co
        if co is not None and co > 1.0:
            r.add("Time step", "warn", f"Final Courant number {co:.2g} > 1: time accuracy is poor; "
                                       "lower maxCo or deltaT.")
        else:
            r.add("Time step", "pass", f"Final Courant number {co:.2g}." if co is not None else
                  "Courant number not reported.")
        # Per-step initial residuals measure the change over a step (large in vortex shedding),
        # not convergence; above ~0.1 they signal a time step that is too large.
        r.add("Convergence", "pass" if worst < 0.1 else "warn",
              (f"Transient run stopped at {last:.4g} s, before its end at {planned_end:.4g} s" if early else "Transient run finished")
              + f"; largest initial residual in the last step {worst_f} = {worst:.2g}"
              + ("." if worst < 0.1 else ": the time step is probably too large (lower maxCo)."))
        return
    ended = f"Stopped after {last:g} of {planned_end:g} iterations" if early else "Reached endTime"
    if re.search(r"solution converged in", log):
        r.add("Convergence", "pass", f"Steady solution converged in {n_steps} iterations "
                                     f"(residual control met; largest {worst_f} = {worst:.2g}).")
    elif worst < 1e-3:
        r.add("Convergence", "pass", f"{ended} with all residuals below 1e-3 (largest {worst_f} = {worst:.2g}).")
    elif worst < 1e-1:
        r.add("Convergence", "warn", f"{ended} without converging: {worst_f} residual {worst:.2g}. "
                                     "Run longer or check the mesh and schemes.")
    else:
        r.add("Convergence", "fail", f"Not converged: {worst_f} residual {worst:.2g} at the end.")


def _check_settled(r: Review, case, t: str) -> None:
    """Steady run that stopped at endTime: does the velocity still change?  Small residuals do not
    exclude it: they measure one iteration, and a slow drift adds up over hundreds of them."""
    earlier = [s for s in case.times() if 0 < float(s) <= float(t) - 50]       # closer results say too little
    if not earlier:
        return
    try:
        old, new = (np.atleast_2d(case.field("U", s)) for s in (earlier[-1], t))
    except Exception:
        return
    speed = float(np.sqrt((new ** 2).sum(1).mean()))
    if old.shape != new.shape or not np.isfinite(speed) or speed < _NO_FLOW:
        return
    steps = float(t) - float(earlier[-1])
    change = float(np.sqrt(((new - old) ** 2).sum(1).mean())) / speed * 100 / steps
    if not math.isfinite(change):
        return
    r.facts["velocity_change_per_100_iterations"] = float(f"{change:.3g}")
    said = f"{change:.1%}" if change >= 0.001 else "less than 0.1%"
    if change > _STILL_CHANGING:
        r.add("Steady flow", "warn", f"The flow was still changing when the run stopped: the velocity moved by {said} "
                                     f"per 100 iterations (iterations {earlier[-1]} to {t}). This is not a final "
                                     "result: run longer. If it never settles, the flow may have no steady solution.")
    else:
        r.add("Steady flow", "pass", f"The flow has settled: the velocity moved by {said} per 100 iterations at the end.")


def still_to_come(case, t: str, app: str) -> dict[str, float]:
    """Estimated further change of the velocity (and of the temperature in buoyant flow), as a share of the field."""
    from app.postprocess import drift
    log = case.path / f"log.{app}"
    settling = (drift.settling_rate(log.read_text(errors="replace"), float(t), _idle_components(case, t))
                if log.exists() else None)
    found = {what: drift.estimate(case, name, t, settling) for name, what in
             (("U", "velocity"), ("T", "temperature"))[:2 if app == "buoyantSimpleFoam" else 1]}
    return {what: d.ahead for what, d in found.items() if d}


def is_drifting(case, t: str, app: str) -> bool:
    return any(v > _STILL_TO_COME for v in still_to_come(case, t, app).values())


def _check_drift(r: Review, case, t: str, app: str) -> None:
    """Small changes per iteration that add up: also for a run that met its residual targets, which are blind to them."""
    ahead = still_to_come(case, t, app)
    if not ahead:
        return
    r.facts["estimated_change_to_come"] = {what: float(f"{v:.3g}") for what, v in ahead.items()}
    if r.checks[-1].name == "Steady flow" and r.checks[-1].status == "warn":
        return                                                # already said, and early estimates are too low
    parts = [f"the {what} {{}}by about {v:.0%}" for what, v in ahead.items() if v >= 0.005]
    said = " and ".join(p.format("" if i else "would still change ") for i, p in enumerate(parts))
    if max(ahead.values()) > _STILL_TO_COME:
        r.checks = [c for c in r.checks if c.name != "Steady flow"]
        r.add("Steady flow", "warn", f"The flow still drifts slowly: if the run went on for as many iterations again, {said} "
                                     "(an estimate from the last three saved results). Small residuals do not show this. "
                                     "This is not a final result: continue the run.")
    elif max(ahead.values()) >= 0.01:
        extra = f"If the run went on for as many iterations again, {said} (an estimate)."
        if r.checks[-1].name == "Steady flow":
            r.checks[-1].message += " " + extra
        else:
            r.add("Steady flow", "pass", extra)


def _inlet_patches(case) -> list[str]:
    return [p for p, b in case.boundary.items() if b["type"] == "patch" and is_inlet_name(p)]


def _check_size(r: Review, case, analysis: dict, description: str) -> None:
    """Imported mesh: is it the pipe of the description?"""
    from app.mesh_import import round_diameter, wrong_pipe_size
    from app.sanitize import stated_pipe_diameter
    if analysis.get("geometry_type") != "imported_mesh" or not stated_pipe_diameter(description):
        return
    found = {p: round_diameter(case, p) for p, b in case.boundary.items() if b["nFaces"]}
    if problem := wrong_pipe_size(found, description):
        r.add("Mesh size", "warn", problem[0].upper() + problem[1:])
    elif any(found.values()):
        r.add("Mesh size", "pass", "The mesh has the pipe diameter of the description.")


_COMPARED = ("**Speed and Reynolds number:**", "**Inlet speed:**")           # _check_request has the numbers themselves


def _check_left_out(r: Review, analysis: dict) -> None:
    """What the app said before the run that this case cannot represent: a good solution of another problem is not
    the answer to the one asked."""
    left_out = [str(u).replace("**", "") for u in analysis.get("unsupported") or []
                if not str(u).startswith(_COMPARED)]
    if left_out:
        r.add("Description", "warn", "The case is not the one you described. " + " ".join(left_out)
              + " The other checks only judge the case as it was run.")


def _check_request(r: Review, case, analysis: dict, description: str, case_dir: Path) -> float | None:
    """Speed / Re / Mach in the description against what the files actually simulate."""
    from app.inlet_profile import states_maximum
    from app.sanitize import stated_mach, stated_mean_speed, stated_reynolds, stated_speed

    inlets = _inlet_patches(case)
    if not inlets and analysis.get("geometry_type") == "imported_mesh":
        inlets = [p for p, b in case.boundary.items() if b["type"] == "patch"
                  and "fixedValue" in _patch_type(case_dir, p)]
    speeds, highest = [], 0.0
    for p in inlets:
        try:
            U = np.atleast_2d(case.patch_field("U", "0", p))
            speed = np.linalg.norm(U, axis=1)
            area = np.linalg.norm(case.face_areas[case.patch_faces(p)], axis=1) if np.ptp(speed) else None
            speeds.append(float(np.average(speed, weights=area)))
            # at time 0 a built-in profile only holds its mean; the solver writes the real one
            last = np.atleast_2d(case.patch_field("U", case.latest_time(), p))
            highest = max(highest, float(np.linalg.norm(last, axis=1).max()))
        except Exception:
            continue
    speed = max(speeds) if speeds else None
    if not speed:
        if speeds and (stated_speed(description) or stated_reynolds(description) or stated_mach(description)):
            r.add("Request", "fail", "The simulation does not match the description: the inlet speed is zero.")
        else:
            r.add("Request", "info", "No inflow boundary: speed, Re and Mach are not compared.")
        return None
    r.facts["inlet_speed"] = round(speed, 6)
    if not description:
        r.add("Request", "info", f"Inlet speed {speed:.4g} m/s (no description saved with the case).")
        return speed

    problems, ok = [], []
    mean = stated_mean_speed(description)
    want = mean or stated_speed(description)
    if want and not mean and analysis.get("inlet_profile") == "developed" and states_maximum(description):
        (ok if abs(highest / want - 1) < 0.05 else problems).append(
            f"maximum inlet speed {highest:.4g} m/s, description says {want:g} m/s")
        want = None
    elif want:
        (ok if abs(speed / want - 1) < 0.05 else problems).append(
            f"inlet speed {speed:.4g} m/s, description says {want:g} m/s")
    nu, L = _nu(case_dir, analysis), analysis.get("characteristic_length")
    if nu and L:
        re_sim = speed * float(L) / nu
        r.facts["Re"] = float(f"{re_sim:.4g}")
        re_want = stated_reynolds(description)
        if re_want:
            (ok if abs(re_sim / re_want - 1) < 0.05 else problems).append(
                f"Re {re_sim:.4g}, description says {re_want:g}")
            if want and problems and abs(want * float(L) / nu / re_want - 1) > 0.05:
                problems.append(f"with L = {float(L):g} m and ν = {nu:g} m²/s, {want:g} m/s gives "
                                f"Re {want * float(L) / nu:.4g}, so the stated speed and Re do not agree")
    T = float(analysis.get("T_ref") or 300.0)
    ma_sim = speed / math.sqrt(1.4 * 287.0 * T)
    r.facts["Ma"] = float(f"{ma_sim:.3g}")
    ma_want = stated_mach(description)
    if ma_want:
        (ok if abs(ma_sim / ma_want - 1) < 0.05 else problems).append(
            f"Mach {ma_sim:.3g}, description says {ma_want:g}")
    if problems:
        r.add("Request", "fail", "The simulation does not match the description: " + "; ".join(problems) + ".")
    elif ok:
        r.add("Request", "pass", "Matches the description: " + "; ".join(ok) + ".")
    else:
        r.add("Request", "info", f"Inlet speed {speed:.4g} m/s; the description states no speed, Re or Mach.")
    return speed


def _patch_type(case_dir: Path, patch: str, field: str = "0/U") -> str:
    text = (case_dir / field).read_text()
    m = re.search(rf"\b{re.escape(patch)}\s*\{{[^}}]*?type\s+(\w+)", text, re.S)
    return m.group(1) if m else ""


def _buoyant_velocity(case, t: str, analysis: dict) -> float | None:
    """Free-fall velocity sqrt(g·ΔT/T·L) for natural convection (no inflow to compare with)."""
    if not (case.path / t / "T").exists():
        return None
    T = np.asarray(case.field("T", t), dtype=float)
    L = float(analysis.get("characteristic_length") or 0) or float(np.ptp(case.points[:, 1]))
    dT, Tm = float(np.ptp(T)), float(T.mean())
    return math.sqrt(9.81 * dT / Tm * L) if dT > 0 and Tm > 0 else None


def _is_closed(case) -> bool:
    """No opening and temperatures: natural convection in a box."""
    return ((case.path / "constant/thermophysicalProperties").exists()
            and not any(b["type"] == "patch" and b["nFaces"] for b in case.boundary.values()))


def _check_wall_heat(r: Review, case, t: str, analysis: dict) -> None:
    """Closed buoyant case: what the hot walls give and the cold walls take, whether the two agree and have stopped
    changing, and whether the wall cells are thin enough to resolve the layer that carries the heat."""
    from app.postprocess.wall_heat import wall_heat
    if not _is_closed(case):
        return
    walls = [p for p, b in case.boundary.items() if b["type"] == "wall" and b["nFaces"]]
    kinds = {p: _patch_type(case.path, p, f"{t}/T") for p in walls}
    fixed = [p for p in walls if kinds[p] == "fixedValue"]
    if len(fixed) < 2 or any(k not in ("fixedValue", "zeroGradient") for k in kinds.values()):
        return                                                   # another source of heat: nothing to balance
    results, end = [], float(t)
    recent = end - max(500, end / 4)                             # an older result says nothing about the end
    for time in sorted((x for x in case.times() if 0 < float(x) <= end and float(x) >= recent), key=float)[-3:]:
        try:
            heat = wall_heat(case, time, fixed)
        except (OSError, ValueError, KeyError):
            continue
        if heat:
            results.append((time, heat, sum(max(h.power, 0) for h in heat.values()),
                            -sum(min(h.power, 0) for h in heat.values())))
    if not results or results[-1][0] != t:
        return
    _, heat, given, taken = results[-1]
    hot, cold = max(heat.values(), key=lambda h: h.temperature), min(heat.values(), key=lambda h: h.temperature)
    difference = hot.temperature - cold.temperature
    if difference <= 0 or not math.isfinite(given + taken) or min(given, taken) <= 0:
        return
    apart = abs(given - taken) / max(given, taken)
    means = [(g + k) / 2 for _, _, g, k in results]
    moved = (max(means) - min(means)) / means[-1] if len(means) > 1 else None
    facts = {"given_W": float(f"{given:.4g}"), "taken_W": float(f"{taken:.4g}"), "difference": round(apart, 4)}
    if moved is not None:
        facts["last_change"] = round(moved, 4)
    said = f"The warm walls give {given:.3g} W and the cold walls take {taken:.3g} W"
    if any(b["type"] in ("empty", "wedge") for b in case.boundary.values()):
        said += " (over the depth of the 2-D mesh)"
    if analysis.get("geometry_type") == "cavity" and len(heat) == 2:
        depth, width = float(np.ptp(case.points[:, 2])), float(np.ptp(case.points[:, 0]))
        nu = [abs(h.power) / h.area * width / (h.conductivity * difference) for h in (hot, cold)]
        facts["nusselt"] = {"hot": round(nu[0], 2), "cold": round(nu[1], 2)}
        said = (f"The hot wall gives {given / depth:.3g} W per metre of depth and the cold wall takes {taken / depth:.3g} "
                f"(average Nusselt number {nu[0]:.3g} and {nu[1]:.3g})")
    said += f", {apart:.1%} apart" + (f"; their mean moved by {moved:.1%} over the last {len(means)} saved results."
                                      if moved is not None else ".")
    problems = []
    if apart > _HEAT_APART:
        problems.append("In a closed steady case the two must agree: this is not a final result.")
    if moved is not None and moved > _HEAT_MOVED:
        problems.append("The heat is still changing.")
    # Without help from a wall function the wall cells must resolve the layer: height of the layer = k ΔT / q
    coarse = [(h.cell, h.conductivity * difference / (abs(h.power) / h.area)) for h in (hot, cold)
              if h.modelled < 1.5 and h.power]
    coarse = [(c, layer) for c, layer in coarse if c > layer / _CELLS_IN_HEAT_LAYER]
    if coarse:
        cell, layer = max(coarse, key=lambda x: x[0] / x[1])
        facts["wall_cell_over_layer"] = round(cell / layer, 2)
        problems.append(f"The wall cells ({cell * 1000:.2g} mm) are too thick for the layer of air that carries the heat "
                        f"(about {layer * 1000:.2g} mm), so the heat can be far off even if it balances: use thinner cells "
                        "at the walls.")
    r.facts["wall_heat"] = facts
    unsteady = any(c.name == "Steady flow" and c.status == "warn" for c in r.checks)
    ahead = (r.facts.get("estimated_change_to_come") or {}).get("temperature", 1.0)
    if not problems and unsteady and moved is not None and ahead <= _STILL_TO_COME:
        said += " The heat has settled, although the air still moves around in parts of the case."
    r.add("Wall heat", "warn" if problems else "pass", " ".join([said, *problems]))


def _check_mass(r: Review, case, t: str) -> None:
    open_patches = [p for p, b in case.boundary.items() if b["type"] == "patch" and b["nFaces"]]
    if not (case.path / t / "phi").exists() or not open_patches:
        return
    flux = {p: float(np.sum(case.patch_field("phi", t, p))) for p in open_patches}
    inflow = -sum(min(f, 0.0) for f in flux.values())
    if inflow <= 0 or len(open_patches) < 2:
        return             # no through-flow (e.g. a closed tank venting to the atmosphere)
    imbalance = abs(sum(flux.values())) / inflow
    r.facts["mass_imbalance"] = float(f"{imbalance:.3g}")
    msg = f"Net flux through the open boundaries is {imbalance:.2%} of the inflow."
    r.add("Mass balance", "pass" if imbalance < 0.01 else "warn" if imbalance < 0.05 else "fail",
          msg if imbalance < 0.01 else msg + " The solution is not converged or the outlet is reversed.")


def _turbulence_model(case_dir: Path, analysis: dict) -> str:
    model = analysis.get("turb_model") or ""
    tp = case_dir / "constant/turbulenceProperties"
    if tp.exists() and re.search(r"simulationType\s+laminar", tp.read_text()):
        model = "laminar"
    elif not model and tp.exists():                 # no saved analysis: read the case's model
        m = re.search(r"RASModel\s+(\w+)\s*;", tp.read_text())
        model = m.group(1) if m else model
    return model


def _check_yplus(r: Review, case, t: str, analysis: dict, case_dir: Path) -> None:
    model = _turbulence_model(case_dir, analysis)
    walls = [p for p, b in case.boundary.items() if b["type"] == "wall" and b["nFaces"]]
    nu = _nu(case_dir, analysis)
    if model == "laminar" or not walls or not nu:
        return
    if analysis.get("geometry_type") == "plume":      # the floor only sees slow entrainment
        r.add("Wall y⁺", "info", "Not assessed: the plume is a free flow; the floor's wall functions "
                                 "do not affect it.")
        return
    try:
        U = case.field("U", t)
        k = case.field("k", t) if (case.path / t / "k").exists() else None
        cc, fc, fa, owner = case.cell_centres, case.face_centres, case.face_areas, case.owner
    except Exception:
        return
    # The rule of OpenFOAM's yPlus.  With a k-based wall function (nutk…): from k, u_τ = C_μ^¼·√k, in the
    # log layer; from the wall shear, u_τ² = (ν + ν_t,wall)·|U_t|/d, below it, where k → 0 and the k-based
    # value is far too small (NACA 0012 resolved to the wall: 0.03 instead of 0.5).  Otherwise the shear.
    yp, area = [], []
    for p in walls:
        s = case.patch_faces(p)
        n = fa[s] / np.linalg.norm(fa[s], axis=1, keepdims=True)
        own = owner[s]
        d = np.abs(np.einsum("ij,ij->i", cc[own] - fc[s], n))
        du = U[own] - np.atleast_2d(case.patch_field("U", t, p))
        ut = np.linalg.norm(du - np.einsum("ij,ij->i", du, n)[:, None] * n, axis=1)
        has_nut = (case.path / t / "nut").exists()
        nut_w = np.clip(np.asarray(case.patch_field("nut", t, p), float), 0, None) if has_nut else 0.0
        y = np.sqrt((nu + nut_w) * ut * d) / nu
        if k is not None and (not has_nut or _patch_type(case.path, p, f"{t}/nut").startswith("nutk")):
            y_k = d * 0.09 ** 0.25 * np.sqrt(np.clip(k[own], 0, None)) / nu
            y = np.where(y_k >= _Y_PLUS_LAMINAR, y_k, y)
        yp.append(y)
        area.append(np.linalg.norm(fa[s], axis=1))
    means = [float(np.average(y, weights=a)) for y, a in zip(yp, area)]
    by_wall = (" The walls differ: " + ", ".join(f"'{p}' {float(f'{m:.2g}'):g}" for p, m in zip(walls, means))
               + ". Judge the one that matters to you." if max(means) > 3 * min(means) else "")
    yp, area = np.concatenate(yp), np.concatenate(area)
    mean, p95 = float(np.average(yp, weights=area)), float(np.percentile(yp, 95))
    r.facts["y_plus"] = {"mean": round(mean, 2), "p95": round(p95, 2)}
    if len(means) > 1:
        r.facts["y_plus"]["walls"] = {p: round(m, 2) for p, m in zip(walls, means)}
    span = f"mean {mean:.3g}, 95th percentile {p95:.3g}"
    if model == "kEpsilon":
        if mean < 11:
            r.add("Wall y⁺", "warn", f"y⁺ {span}: too fine for k-ε wall functions (30–300). "
                                     + ("Use kOmegaSST: thicker cells would miss the layer that carries the heat."
                                        if _is_closed(case) else "Use kOmegaSST or a coarser first cell."))
        elif mean > 300:
            r.add("Wall y⁺", "warn", f"y⁺ {span}: above the wall-function range (30–300); refine near walls.")
        else:
            r.add("Wall y⁺", "pass", f"y⁺ {span}: suitable for k-ε wall functions.")
    else:                      # kOmegaSST, SpalartAllmaras: resolved (≤ 5) or wall functions
        if mean <= _Y_PLUS_RESOLVED:
            r.add("Wall y⁺", "pass", f"y⁺ {span}: the viscous sublayer is resolved.")
        elif mean > 300:
            r.add("Wall y⁺", "warn", f"y⁺ {span}: above 300; refine near walls.")
        elif mean < 30:
            # k-ω SST in round pipes, friction against Haaland: -6 % at y⁺ 38-44, -9 % at 22-26, -13 % at 18, -18 % at 12-13
            low = (" The wall friction and the pressure loss can come out too low: by about 10% at y⁺ 25 and 20% at y⁺ 12 in pipes."
                   if model == "kOmegaSST" and mean > 10 else "")
            r.add("Wall y⁺", "info", f"y⁺ {span}: in the buffer layer, between the two ranges that suit {model} (below 5, or 30–300)."
                                     + low)
        elif p95 > 300:
            r.add("Wall y⁺", "pass", f"y⁺ {span}: in the wall-function range (30–300) on average, above it on a part of the walls.")
        else:
            r.add("Wall y⁺", "pass", f"y⁺ {span}: in the wall-function range.")
    r.checks[-1].message += by_wall


def _check_separation(r: Review, case, t: str, analysis: dict, case_dir: Path) -> None:
    """k-ω SST with wall functions: a separated flow can settle on a wrong answer that passes every
    other check, so say it.  Information only: such meshes are often fine."""
    y_plus = r.facts.get("y_plus", {})
    if _turbulence_model(case_dir, analysis) != "kOmegaSST" or y_plus.get("mean", 0) <= _Y_PLUS_RESOLVED:
        return
    from app.postprocess.separation import separated_share
    walls = [p for p, b in case.boundary.items() if b["type"] == "wall" and b["nFaces"]]
    n_walls = len(walls)
    if "walls" in y_plus:                         # those with wall functions
        walls = [p for p in walls if y_plus["walls"].get(p, 0) > _Y_PLUS_RESOLVED]
    try:
        share = separated_share(case, case.field("U", t), walls)
    except Exception:
        return
    if share < _SEPARATED:
        return
    r.facts["separated_wall_share"] = round(share, 3)
    of = "the wall area" if len(walls) == n_walls else "the area of " + ", ".join(f"'{p}'" for p in walls)
    r.add("Separation", "info", f"The flow runs backwards along {share:.0%} of {of}. With wall functions, k-ω SST can "
                                "place a separation wrongly on a smooth wall, even on the wrong side. If it matters, compare "
                                "with a mesh resolved to the wall (y⁺ about 1). At a sharp edge its start is fixed by the shape.")


def _check_fields(r: Review, case, t: str, u_ref: float | None) -> None:
    problems = []
    U = case.field("U", t)
    Umag = np.linalg.norm(np.atleast_2d(U), axis=1)
    if not np.all(np.isfinite(Umag)):
        r.add("Fields", "fail", "The velocity field contains NaN or infinite values.")
        return
    r.facts["max_U"] = float(f"{Umag.max():.4g}")
    if Umag.max() < _NO_FLOW:
        r.add("Fields", "fail", "Nothing moves: the velocity is zero everywhere. Check the inlet speed.")
        return
    if u_ref and Umag.max() > 10 * float(u_ref):
        problems.append(f"max |U| {Umag.max():.3g} m/s is over 10× the reference {float(u_ref):.3g} m/s")
    for name, lo, hi in (("k", 0.0, None), ("alpha.water", -1e-3, 1 + 1e-3)):
        if (case.path / t / name).exists():
            v = np.asarray(case.field(name, t), dtype=float)
            if lo is not None and v.min() < lo:
                problems.append(f"{name} has values down to {v.min():.3g}")
            if hi is not None and v.max() > hi:
                problems.append(f"{name} has values up to {v.max():.3g}")
    if problems:
        r.add("Fields", "warn", "Suspicious values: " + "; ".join(problems) + ".")
    else:
        r.add("Fields", "pass", f"Values are finite and plausible (max |U| {Umag.max():.3g} m/s).")


# ── LLM explanation ──────────────────────────────────────────────────────────

EXPLAIN_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": list(_VERDICT.values())},
        "summary": {"type": "string"},
    },
    "required": ["verdict", "summary"],
    "additionalProperties": False,
}

_EXPLAIN_SYSTEM = (
    "You are a senior CFD engineer reviewing an OpenFOAM result for a user who is not a CFD "
    "expert. You get the user's request, the case settings, automatic checks computed from "
    "the results and the next steps the user already sees. Give a verdict (trustworthy, questionable "
    "or unreliable) and a short plain-language summary of what the simulation shows and how far it "
    "can be trusted (3–5 sentences). Rely on the checks: one with status pass or info is not a "
    "problem, one with warn or fail always lowers the trust. "
    "Do not invent numbers that are not given. Say what is wrong, not what to change: the next steps cover "
    "that, and nothing you write may contradict them (never mention a finer mesh, for example, unless they do)."
)


_SHARES = {"velocity_change_per_100_iterations", "estimated_change_to_come", "velocity", "temperature", "mass_imbalance",
           "separated_wall_share", "difference", "last_change"}


def _in_percent(facts: dict) -> dict:
    """The facts with shares written as percentages: a model read 0.0124 as 0.0124 %."""
    return {k: _in_percent(v) if isinstance(v, dict) else
            f"{100 * v:.3g} %" if k in _SHARES and isinstance(v, (int, float)) else v for k, v in facts.items()}


def explain(rev: Review, backend: str, model: str | None = None, api_key: str | None = None,
            base_url: str | None = None) -> dict:
    """Ask an LLM to judge and explain the review; stores and returns the explanation."""
    from app.llm import ask_json

    analysis, description = _load_request(rev.case_dir)
    keep = ("solver", "turb_model", "geometry_type", "fluid", "Re", "characteristic_length",
            "characteristic_velocity", "is_transient")
    payload = {
        "request": description,
        "settings": {k: analysis.get(k) for k in keep if k in analysis},
        "results": _in_percent(rev.facts),
        "checks": [{"check": c.name, "status": c.status, "detail": c.message} for c in rev.checks],
        "next_steps": rev.steps,
    }
    out = ask_json(_EXPLAIN_SYSTEM, json.dumps(payload, indent=1, default=str), EXPLAIN_SCHEMA,
                   backend=backend, model=model, api_key=api_key, base_url=base_url)
    rev.explanation = {"verdict": out.get("verdict"), "summary": str(out.get("summary", ""))}
    return rev.explanation


# ── Report ───────────────────────────────────────────────────────────────────

_ICON = {"pass": "✔", "info": "ℹ", "warn": "⚠", "fail": "✘"}


def to_markdown(rev: Review) -> str:
    lines = [f"# Result review — {rev.verdict}", "", "| | Check | Result |", "|---|---|---|"]
    lines += [f"| {_ICON[c.status]} | {c.name} | {c.message} |" for c in rev.checks]
    if rev.steps:
        lines += ["", "## What to do next", ""] + [f"- {s}" for s in rev.steps]
    if rev.explanation:
        lines += ["", "## Explanation", "", rev.explanation["summary"]]
    lines += ["", "<details><summary>Numbers</summary>", "", "```json",
              json.dumps(rev.facts, indent=2), "```", "</details>", ""]
    return "\n".join(lines)


def write_report(rev: Review) -> Path:
    path = rev.case_dir / "review.md"
    path.write_text(to_markdown(rev))
    return path


def print_review(rev: Review, out=print) -> None:
    out(f"Result review: {rev.verdict.upper()}")
    for c in rev.checks:
        out(f"  {_ICON[c.status]} {c.name}: {c.message}")
    if rev.steps:
        out("What to do next:")
        for s in rev.steps:
            out(f"  → {s}")
    if rev.explanation:
        out("  " + rev.explanation["summary"])
