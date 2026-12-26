"""
MCP server: lets an AI assistant (Claude Desktop, Claude Code, Cursor...) set up, run and
judge OpenFOAM cases through this tool.

The assistant does the reading: it fills the analysis JSON itself (``analysis_schema``
gives the format), and the server applies the same sanitiser, generators, repair agent
and result reviewer as the web app, so an assistant cannot produce a case the app would
not.  ``describe_problem`` is there for clients that prefer the server's own LLM.

    pip install -e ".[mcp]"
    source /usr/share/openfoam/etc/bashrc        # OpenFOAM must be on PATH to run cases
    cfdgen-mcp                                   # stdio transport

Cases are written only inside one workspace folder (``CFDGEN_MCP_WORKSPACE``, default
``~/cfdgen_cases``), under names the server checks; runs use the rule-based repair agent
(no LLM-written edits, no code execution).
"""

from __future__ import annotations

import os
import re
import secrets
import shutil
from pathlib import Path

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from app import live_run
from app.generators import GENERATORS
from app.sanitize import AnalysisError, sanitize_analysis
from app.schema import ANALYSIS_SCHEMA, GEOMETRIES, SOLVERS, TURB_MODELS
from app.validation import run_checks

_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_RUNS: dict[str, live_run.RunJob] = {}

server = MCPServer(
    "cfd-case-generator",
    instructions=(
        "Sets up, runs and judges OpenFOAM CFD cases. Typical flow: analysis_schema → write an "
        "analysis for the user's problem → prepare_setup (read the corrections and anything "
        "'not_represented' back to the user) → generate_case → start_run → run_status until it "
        "ends → review_case. Never claim a result is valid without review_case."),
)


def workspace() -> Path:
    root = Path(os.environ.get("CFDGEN_MCP_WORKSPACE", Path.home() / "cfdgen_cases")).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    return root.resolve()


def _case_path(name: str) -> Path:
    if not _NAME.match(name or ""):
        raise ToolError("case name: letters, digits, '_', '-', '.' only (max 64), no folders")
    return workspace() / name


def _prepare(analysis: dict, description: str) -> tuple[dict, dict]:
    try:
        clean, notes = sanitize_analysis(analysis, description or None)
    except AnalysisError as exc:
        raise ToolError(f"unusable analysis: {exc}") from exc
    report = {
        "corrections": notes,
        "not_represented": [u.replace("**", "") for u in clean.get("unsupported") or []],
        "checks": [{"level": c["level"], "title": c["title"], "detail": c["detail"]}
                   for c in run_checks(clean)],
    }
    return clean, report


@server.tool()
def analysis_schema() -> dict:
    """The JSON schema of an analysis (the CFD setup the server turns into a case), with the
    supported solvers, geometries and turbulence models."""
    return {"schema": ANALYSIS_SCHEMA, "solvers": list(SOLVERS), "geometries": list(GEOMETRIES),
            "turbulence_models": list(TURB_MODELS),
            "notes": ("Velocities in m/s, lengths in m, nu in m²/s. Pass the user's own words as "
                      "'description' to the other tools: stated Reynolds/Mach numbers, sizes and "
                      "cell counts are read from it and enforced.")}


@server.tool()
def prepare_setup(analysis: dict, description: str = "") -> dict:
    """Check and correct an analysis without writing anything: returns the corrected analysis,
    the corrections made, what the case cannot represent, and the physics checks."""
    clean, report = _prepare(analysis, description)
    return {"analysis": clean, **report}


@server.tool()
def describe_problem(description: str, backend: str = "gemini", model: str | None = None) -> dict:
    """Let the server's own LLM (claude, gemini, groq or ollama; needs its API key in the
    server's environment) turn a description into an analysis, then prepare it."""
    from app.llm import analyze_cfd_problem
    try:
        raw = analyze_cfd_problem(description, backend=backend, model=model)
    except Exception as exc:                       # missing key, unreachable model...: tell the client
        raise ToolError(f"{backend}: {exc}") from exc
    clean, report = _prepare(raw, description)
    return {"analysis": clean, **report}


@server.tool()
def generate_case(name: str, analysis: dict, description: str = "", overwrite: bool = False) -> dict:
    """Write a complete OpenFOAM case into the workspace under *name* (sanitised first)."""
    from app.review import save_request
    out = _case_path(name)
    if out.exists() and any(out.iterdir()):
        if not overwrite:
            raise ToolError(f"case '{name}' exists; pass overwrite=true to replace it")
        if any(j.case_dir == out and j.running for j in _RUNS.values()):
            raise ToolError(f"case '{name}' is running; stop it first")
        shutil.rmtree(out)
    clean, report = _prepare(analysis, description)
    GENERATORS[clean["solver"]]().generate(clean, out)
    save_request(out, clean, description or None)
    files = sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file())
    return {"case": name, "path": str(out), "solver": clean["solver"], "geometry": clean["geometry_type"],
            "turbulence": clean["turb_model"], "files": files, **report}


@server.tool()
def start_run(name: str) -> dict:
    """Run a generated case in the background with the rule-based repair agent. Poll
    run_status with the returned run_id."""
    case = _case_path(name)
    if not (case / "Allrun").exists():
        raise ToolError(f"no generated case '{name}' in the workspace")
    if not shutil.which("blockMesh"):
        raise ToolError("OpenFOAM is not on the server's PATH: source its etc/bashrc before "
                           "starting the server")
    if any(j.case_dir == case and j.running for j in _RUNS.values()):
        raise ToolError(f"case '{name}' is already running")
    # Own registry, not live_run.register(): that one deletes a run's folder 12 h after it ends,
    # which suits the web app's temporary copies but not the user's cases in the workspace.
    job = live_run.RunJob(case, case).start()
    run_id = secrets.token_urlsafe(8)
    _RUNS[run_id] = job
    return {"run_id": run_id, "case": name, "application": job.application, "transient": job.transient,
            "end": job.end}


def _job(run_id: str) -> live_run.RunJob:
    job = _RUNS.get(run_id)
    if job is None:
        raise ToolError(f"unknown run_id '{run_id}'")
    return job


@server.tool()
def run_status(run_id: str) -> dict:
    """Progress of a run: status, latest time or iteration, latest residuals, the convergence
    trend, and the repair agent's messages."""
    job = _job(run_id)
    snap = job.snapshot()
    steps = snap.steps
    last = steps[-1] if steps else None
    trend = live_run.assess(steps, snap.transient, snap.failed, snap.idle)
    return {"status": snap.status, "phase": snap.phase, "elapsed_s": round(snap.elapsed),
            "time": last.get("time") if last else None, "end": snap.end,
            "residuals": {k: float(f"{v:.3g}") for k, v in (last or {}).get("res", {}).items()},
            "trend": trend.state, "trend_message": trend.message,
            "repairs": [s.fix for s in snap.segments if s.fix], "messages": snap.messages[-10:],
            "error": snap.error}


@server.tool()
def stop_run(run_id: str) -> dict:
    """Stop a running case."""
    job = _job(run_id)
    job.stop()
    return {"run_id": run_id, "stopping": True}


@server.tool()
def review_case(name: str) -> dict:
    """Judge a case that has run: trustworthy, questionable or unreliable, with each check."""
    from app.review import review, write_report
    try:
        rev = review(_case_path(name))
    except FileNotFoundError as exc:
        raise ToolError(f"case '{name}' has no results to review yet ({exc.filename})") from exc
    write_report(rev)
    return {"verdict": rev.verdict,
            "checks": [{"name": c.name, "status": c.status, "message": c.message} for c in rev.checks],
            "next_steps": rev.steps,
            "facts": {k: v for k, v in rev.facts.items() if isinstance(v, (int, float, str, bool))}}


@server.tool()
def list_cases() -> dict:
    """Cases in the workspace, and whether each is running."""
    running = {j.case_dir.name for j in _RUNS.values() if j.running}
    return {"workspace": str(workspace()),
            "cases": [{"name": p.name, "running": p.name in running}
                      for p in sorted(workspace().iterdir()) if (p / "Allrun").exists()]}


def main() -> None:
    server.run("stdio")


if __name__ == "__main__":
    main()
