"""Run tab (start / stop a run, live monitor) and Results tab (review, field, download)."""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

import streamlit as st

from app.agent import RUN_TIMEOUT, met_targets, shorten_run
from app import live_run
from app.live_run import RunJob
from app.ui.explore import render_fields
from app.ui.live_monitor import _TIMEOUT_TEXT, render_job
from app.utils import physical_cores, zip_directory

JOB = "run_job"


def openfoam_available() -> bool:
    return bool(os.environ.get("WM_PROJECT_DIR")) and shutil.which("blockMesh") is not None


def _code() -> str:
    return "code_saturne" if st.session_state.get("cfd_code") == "code_saturne" else "openfoam"


def restore_run() -> None:
    """Find the run named in the URL (?run=…) after a page reload, which starts a new session."""
    live_run.sweep()
    rid = st.query_params.get("run")
    if not rid or st.session_state.get(JOB) is not None:
        return
    job = live_run.lookup(rid)
    if job is not None:
        st.session_state[JOB] = job
        st.session_state["run_restored"] = True
    else:
        del st.query_params["run"]
        st.session_state["run_expired"] = True


def reconnect_notice() -> None:
    """One line under the header after a reload: where the run is, or that it has expired."""
    job: RunJob | None = st.session_state.get(JOB)
    if st.session_state.pop("run_restored", False) and job is not None:
        st.info("Reconnected to your run" + (": it is still running, see the **② Run** tab."
                                              if job.running else ": its results are in the **③ Results** tab."),
                icon="🔗")
    if st.session_state.pop("run_expired", False):
        st.warning("The run in this link is no longer available: finished runs are kept "
                   f"{live_run.KEEP_S // 3600} hours, and the server may have restarted.", icon="⏳")


# ── Run tab ──────────────────────────────────────────────────────────────────

def render_run_tab(working: dict | None) -> None:
    job: RunJob | None = st.session_state.get(JOB)
    running = bool(job and job.running)
    if working is None and not job:
        st.info("The geometry has changed since the analysis: analyse the problem again in the **Setup** tab."
                if st.session_state.get("analysis") else
                "Describe your problem in the **Setup** tab first; the case is then run from here.",
                icon="ℹ️")
        return

    if working is not None:
        code = _code()
        if code == "openfoam" and not openfoam_available():
            st.info("OpenFOAM was not found. To run cases from the browser, start the app from a "
                    "terminal where OpenFOAM is sourced:\n\n"
                    "```bash\nsource /usr/share/openfoam/etc/bashrc 2>/dev/null\n"
                    "streamlit run app/main.py\n```", icon="ℹ️")
            _cores_input(st.columns([1, 2])[0])
        elif code == "code_saturne" and _saturne_exe() is None:
            st.info("code_saturne was not found: set CODE_SATURNE to its bin/code_saturne.", icon="ℹ️")
        else:
            _controls(working, code, running)
    err = st.session_state.pop("run_start_error", None)
    if err:
        st.error(f"**The case could not be written:** {err}")
    render_job(JOB, _continue_box)


def _saturne_exe():
    from app import saturne
    return saturne.find_executable()


def chosen_cores() -> int:
    """CPU cores chosen in the Run tab; kept for the next case, as they depend on the computer."""
    return int(st.session_state.get("run_cores", st.session_state.get("last_cores", 1)))


def _cores_input(where) -> bool:
    """The CPU cores box. False: the computer has fewer cores, so mpirun would refuse to start."""
    have = physical_cores()
    if "run_cores" not in st.session_state:
        st.session_state["run_cores"] = chosen_cores()
    n = where.number_input("CPU cores", 1, 256, step=1, key="run_cores",
                           help=f"The computer that runs the app has {have}. More cores make a large mesh "
                                "faster; the results stay the same up to small numerical differences. Also used "
                                "for the case you download in the Setup tab.")
    st.session_state["last_cores"] = n           # a widget that is not drawn loses its value
    if n > have:
        st.warning(f"**{n} cores chosen, but the computer that runs the app has {have}.** Choose {have} or fewer to run here. "
                   "The case you download in the Setup tab can use more, on a larger computer.", icon="⚠️")
    return n <= have


def _controls(working: dict, code: str, running: bool) -> None:
    from app.ui.case_output import _saturne_unsupported
    enough_cores = True
    if code == "openfoam":
        st.caption("Generates the case and runs it; the residuals update live. If the run fails, the "
                   "repair agent diagnoses the failure from the logs and fixes it (rules first, then the "
                   "LLM), and the chart marks each restart.")
        c1, c2, c3 = st.columns([2, 1, 2], gap="medium")
        quick = c1.radio("Run length", ["Quick check (≈60 iterations / 15 time steps)", "Full run"],
                         key="run_length", help="A full run can take minutes to hours.").startswith("Quick")
        backend = st.session_state.get("backend", "claude")
        enough_cores = _cores_input(c2)
        use_llm = c3.checkbox(f"Let the LLM fix what the rules cannot ({backend})", value=True,
                              key="run_use_llm", help="Uses the backend and model selected in the sidebar.")
    else:
        st.caption("Generates the code_saturne study and runs it; the residuals update live. Steady runs "
                   "take one to a few minutes.")
        quick, use_llm, backend = False, False, None
    unsupported = _saturne_unsupported(working)
    if unsupported:
        st.warning(unsupported, icon="⚠️")
    mismatch = working.get("unsupported") or []
    if mismatch and not unsupported:
        st.warning(f"This case differs from your description in {len(mismatch)} way"
                   f"{'s' * (len(mismatch) > 1)} (see the **Setup** tab): "
                   + "; ".join(u.split(":**")[0].strip("*") for u in mismatch).lower() + ".", icon="⚠️")
        if not st.checkbox("Run it anyway", key="run_anyway"):
            unsupported = "mismatch"
    if st.button("▶ Run case", type="primary", key="btn_run_case", disabled=running or bool(unsupported) or not enough_cores,
                 help="A run is in progress." if running else None):
        _start(working, code, quick, backend if use_llm else None)
        st.rerun()


def _continue_box(job: RunJob) -> None:
    """Run a finished or stopped case further, from its last saved result."""
    start = job.can_continue_from() if openfoam_available() else None
    if start is None:
        return
    t = float(start)
    left = (job.end or 0) - t                                  # stopped early: what was still to do
    c1, c2 = st.columns([1, 3], vertical_alignment="bottom")
    if job.transient:
        more = c1.number_input("More simulated time [s]", min_value=0.0, value=float(f"{left if left > 0.05 * t else t:.3g}"),
                               format="%g", key=f"more_time_{start}")
    else:
        more = c1.number_input("More iterations", 100, 100_000, max(100, 100 * round(left / 100)) if left > 0 and not met_targets(job.case_dir) else
                               min(100_000, max(1000, 100 * round(t / 100))),
                               step=100, key=f"more_iterations_{start}")
    where = f"{t + more:.4g} s" if job.transient else f"iteration {t + more:.0f}"
    if c2.button("⏩ Continue the run", key="btn_continue_run", disabled=not more > 0,
                 help=f"Goes on from the last saved result ({start}{' s' if job.transient else ''}) to {where}, with the settings "
                      "and cores of this run. Changes made in the Setup tab are not used: for those, press Run case."):
        st.session_state.pop("run_review", None)
        st.session_state[JOB] = job.continued(more).start()
        st.rerun()


def _start(working: dict, code: str, quick: bool, backend: str | None) -> None:
    from app.ui.case_output import generate_case_dir
    old: RunJob | None = st.session_state.pop(JOB, None)
    if old is not None:
        live_run.forget(old)
    st.session_state.pop("run_review", None)
    work = Path(tempfile.mkdtemp(prefix="cfdgen_run_"))
    try:
        with st.spinner("Writing the case…"):
            if code == "openfoam":
                case_dir = work / working.get("solver", "case")
                generate_case_dir(working, case_dir, {"bytes": st.session_state.get("stl_bytes"),
                                                      "name": st.session_state.get("stl_name", "geometry"),
                                                      "bbox": st.session_state.get("stl_bbox")})
                if quick:
                    shorten_run(case_dir)
            else:
                from app import saturne
                generate_case_dir(working, work / "code_saturne")
                case_dir = work / "code_saturne" / saturne.CASE
        llm = None
        if backend:
            llm = {"backend": backend, "model": st.session_state.get("model"),
                   "api_key": st.session_state.get("api_key") or None,
                   "base_url": st.session_state.get("base_url")}
        job = RunJob(case_dir, work, code, quick=quick, llm=llm)
        st.query_params["run"] = live_run.register(job)      # survives a page reload
        st.session_state[JOB] = job.start()
    except Exception as exc:
        shutil.rmtree(work, ignore_errors=True)
        st.session_state["run_start_error"] = str(exc)


# ── Results tab ──────────────────────────────────────────────────────────────

_REVIEW_ICON = {"pass": "✅", "info": "ℹ️", "warn": "⚠️", "fail": "❌"}


def render_results_tab() -> None:
    job: RunJob | None = st.session_state.get(JOB)
    if job is None:
        st.info("No run yet. Start one in the **Run** tab; its review, field picture and files appear here.",
                icon="ℹ️")
        return
    if job.running:
        st.info("The case is still running: see the **Run** tab. Results appear here when it finishes.",
                icon="⏳")
        return
    if not job.case_dir.exists():
        st.session_state.pop(JOB, None)
        st.query_params.pop("run", None)
        return
    if job.code == "code_saturne":
        _saturne_results(job)
    else:
        _openfoam_results(job)


def _openfoam_results(job: RunJob) -> None:
    case_dir = job.case_dir
    n = len(job.result.attempts) if job.result else 0
    if job.status == "success":
        st.success(("Quick check passed" if job.quick else "Run completed")
                   + (f" after {n} automatic fix{'es' if n > 1 else ''}." if n else " without any fix."),
                   icon="✅")
    elif job.status == "stopped":
        st.warning("The run was stopped before the end: the results below are partial.", icon="⏹️")
    elif job.status == "timeout":
        st.warning(_TIMEOUT_TEXT.format(RUN_TIMEOUT // 60) + " The results below are partial.", icon="⏱️")
    else:
        st.error("The continued run failed: see the **Run** tab." if job.continued_from else
                 f"Not repaired after {n} attempt(s). See the agent report below.", icon="🚨")

    report = case_dir / "agent_report.md"
    if n and report.exists():
        with st.expander("Agent report (diagnoses and diffs)", expanded=job.status != "success"):
            st.markdown(report.read_text())
    if job.status in ("success", "stopped", "timeout") or job.continued_from:
        with st.spinner("Reading the results (a few seconds on large meshes)…"):
            _show_review(case_dir, job.quick or job.status != "success")
            if job.can_continue_from() and any(c.name in ("Convergence", "Steady flow") and c.status == "warn"
                                               for c in getattr(st.session_state.get("run_review"), "checks", [])):
                st.caption("To run it longer, use **⏩ Continue the run** in the **② Run** tab.")
            render_fields(case_dir)
    st.download_button("Download the case as run (zip)", data=zip_directory(case_dir),
                       file_name=f"{case_dir.name}_run.zip", mime="application/zip", key="btn_download_run")


def _saturne_results(job: RunJob) -> None:
    from app import saturne
    if job.status == "success":
        _show_review(job.case_dir, False, review_fn=saturne.review)
    elif job.status == "stopped":
        st.warning("The run was stopped before the end.", icon="⏹️")
    else:
        st.error(job.error or "code_saturne failed.", icon="🚨")
    st.download_button("Download the study as run (zip)", data=zip_directory(job.case_dir.parent),
                       file_name="code_saturne_run.zip", mime="application/zip", key="btn_download_cs_run")


def _show_review(case_dir: Path, quick: bool, review_fn=None) -> None:
    """The result reviewer: checks computed from the results, plus an optional LLM explanation."""
    from app.review import explain, review, write_report

    rev = st.session_state.get("run_review")
    if rev is None or rev.case_dir != case_dir:
        try:
            rev = st.session_state["run_review"] = review_fn(case_dir) if review_fn else review(case_dir, quick)
        except Exception as exc:
            st.caption(f"Result review not available ({type(exc).__name__}: {exc}).")
            return
    st.markdown(f"**Result review: {rev.verdict}**"
                + (" — the run was shortened, so convergence is not expected." if quick else ""))
    st.table([{"": _REVIEW_ICON[c.status], "Check": c.name, "Result": c.message} for c in rev.checks])
    if rev.steps:
        st.markdown("**What to do next**\n\n" + "\n".join(f"- {s}" for s in rev.steps))
    backend = st.session_state.get("backend")
    if rev.explanation is None and st.button("Explain the result in plain words (LLM)",
                                             key="btn_review_explain"):
        with st.spinner("Asking the LLM to judge the result…"):
            try:
                explain(rev, backend, model=st.session_state.get("model"),
                        api_key=st.session_state.get("api_key") or None,
                        base_url=st.session_state.get("base_url"))
            except Exception as exc:
                st.error(f"The LLM explanation failed: {exc}")
        write_report(rev)
    if rev.explanation:
        st.info(rev.explanation["summary"])
