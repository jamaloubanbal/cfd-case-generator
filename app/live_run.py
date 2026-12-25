"""
A case run in a background thread, so the web app can show it live.

``RunJob`` runs an OpenFOAM case through the repair agent (or a code_saturne study) and
collects, while it runs, one record per time step from the solver output. Each run attempt
of the repair loop is kept as a *segment*, labelled with the fix the agent applied before the
next attempt, so the monitor can show where the agent stepped in. No Streamlit calls here:
the UI only reads :meth:`RunJob.snapshot`.
"""

from __future__ import annotations

import math
import re
import secrets
import shutil
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.log_parser import LogTail

CONVERGED = 1e-4          # steady: all initial residuals below this


@dataclass
class Segment:
    steps: list[dict]
    fix: str | None = None          # what the agent changed before the next attempt


@dataclass
class Frame:
    """The fields of one written time directory, kept because OpenFOAM purges old ones."""
    time: float
    fields: dict[str, np.ndarray]                # of every cell; of a 3-D mesh, only of the cells on the cut
    idle: frozenset[str] = frozenset()           # velocity components that are ~0 in the whole mesh


_FRAME_FIELDS = ("U", "p", "p_rgh", "T", "alpha.water", "k")
_MAX_FRAMES = 240


@dataclass
class Snapshot:
    status: str                     # running | success | failed | stopped | error
    phase: str
    segments: list[Segment]
    transient: bool
    end: float | None               # endTime (OpenFOAM) / iterations or end time (code_saturne)
    elapsed: float
    messages: list[str]
    error: str | None = None
    failed: bool = False            # the current solver log shows a crash
    idle: frozenset[str] = frozenset()   # velocity components that are ~0: their residuals are noise

    @property
    def steps(self) -> list[dict]:
        return self.segments[-1].steps if self.segments else []


def _written(path: Path) -> bool:
    """Whether OpenFOAM has finished writing this field file (it ends with a comment line)."""
    return path.exists() and path.read_bytes()[-200:].rstrip().endswith(b"//")


def _controls(case_dir: Path) -> tuple[str, bool, float | None]:
    """Solver application, transient?, endTime from system/controlDict."""
    t = (case_dir / "system" / "controlDict").read_text()
    app = re.search(r"^application\s+(\w+);", t, re.M).group(1)
    end = re.search(r"^endTime\s+([^;]+);", t, re.M)
    return app, app in ("pimpleFoam", "interFoam", "pisoFoam"), float(end.group(1)) if end else None


class RunJob:
    def __init__(self, case_dir: Path, work_dir: Path, code: str = "openfoam", *, quick: bool = False,
                 llm: dict | None = None):
        self.case_dir, self.work_dir, self.code, self.quick = Path(case_dir), Path(work_dir), code, quick
        self.llm = llm                   # {"backend", "model", "api_key", "base_url"} or None
        self.status, self.phase, self.error = "running", "starting", None
        self.messages: list[str] = []
        self.segments: list[Segment] = []
        self.result = None               # RepairResult (OpenFOAM)
        self._lock = threading.Lock()
        self._proc = None
        self._stop = False
        self._t0 = time.time()
        self._t1: float | None = None
        self.frames: list[Frame] = []    # flow snapshots of the current attempt (2-D OpenFOAM cases)
        self.flow_mesh = None            # (polygons, owning cell per polygon) of the 2-D mesh or of the cut
        self.flow_cut = None             # 3-D: the plane shown (app.postprocess.cut.Cut)
        self.flow_note: str | None = None  # 3-D: which plane is shown, or why there is no flow view
        self._seen: set[str] = set()     # the times already among the frames
        self._more: float | None = None  # continued run: how much longer (iterations or seconds)
        self.continued_from: str | None = None
        self._frames_done = threading.Event()
        self._idle_end: frozenset[str] | None = None   # idle velocity components at the end, without snapshots
        if code == "openfoam":
            self.application, self.transient, self.end = _controls(self.case_dir)
            self._tail = LogTail(self.case_dir / f"log.{self.application}")
        else:
            self.application, self.transient, self.end = "code_saturne", *_saturne_controls(self.case_dir)
            self._tail = None
        self._thread = threading.Thread(target=self._work, daemon=True)
        self._resumable: tuple[str | None] | None = None
        self.id: str | None = None       # set by register(): the run's key in the URL (?run=…)

    # ── continuing a finished or stopped run ──
    def can_continue_from(self) -> str | None:
        """The saved time this run can continue from, or None."""
        from app.agent import continue_from
        if self.code != "openfoam" or self.running or self.status not in ("success", "stopped", "timeout"):
            return None
        if self._resumable is None:                 # reads every saved file: once is enough
            try:
                self._resumable = (continue_from(self.case_dir),)
            except (OSError, AttributeError):       # the case was deleted meanwhile
                self._resumable = (None,)
        return self._resumable[0]

    def continued(self, more: float) -> "RunJob":
        """A job that continues this run in the same folder, under the same id, for *more* iterations
        (steady) or seconds (transient).  It keeps the residuals and flow pictures drawn so far."""
        start = self.can_continue_from()
        if start is None:
            raise ValueError("this run cannot be continued")
        job, t = RunJob(self.case_dir, self.work_dir, self.code, llm=self.llm), float(start)
        job._more, job.continued_from, job.end, job.id = more, start, t + more, self.id
        job.messages = [*self.messages, f"▶ continued from {start} to {t + more:.6g}"]
        job.segments = [Segment(list(s.steps), s.fix) for s in self.segments]
        if job.segments:                            # steps after the last saved result are computed again
            last = job.segments[-1]
            last.steps, last.fix = [s for s in last.steps if s["time"] <= t], f"continued from {start}"
        job.frames = [f for f in self.frames if f.time <= t]
        job._seen = {name for name in self._seen if float(name) <= t}
        job.flow_mesh, job.flow_cut, job.flow_note = self.flow_mesh, self.flow_cut, self.flow_note
        job._tail = LogTail(self.case_dir / "log.none")      # the log on disk is still the one of the earlier part
        self._resumable = (None,)                   # another browser tab must not continue it a second time
        if job.id:
            with _RUNS_LOCK:
                _RUNS[job.id] = job
        return job

    # ── control ──
    def start(self) -> "RunJob":
        self._thread.start()
        return self

    def stop(self) -> None:
        from app.agent import stop_process
        self._stop = True
        if self._proc is not None:
            stop_process(self._proc)

    @property
    def running(self) -> bool:
        return self._thread.is_alive()

    # ── worker thread ──
    def _set_proc(self, proc) -> None:
        self._proc = proc
        if self._stop:
            self.stop()

    def _work(self) -> None:
        try:
            self._run_openfoam() if self.code == "openfoam" else self._run_saturne()
        except Exception as exc:                   # shown in the UI, never kills the app
            self.status, self.error = "error", f"{type(exc).__name__}: {exc}"
        finally:
            self._t1 = time.time()

    def _run_openfoam(self) -> None:
        from app.agent import repair

        if self._more is not None:
            return self._continue_openfoam()

        def on_attempt(d, att) -> None:            # the run's logs still exist here
            with self._lock:
                self._tail.poll(final=True)
                fix = None
                if att is not None:
                    more = f" (+{len(att.changes) - 1} more)" if len(att.changes) > 1 else ""
                    fix = f"{att.fixer}: {att.changes[0].splitlines()[0]}{more}"
                self.segments.append(Segment(self._tail.steps, fix))
                self._tail = LogTail(self.case_dir / f"log.{self.application}")
                if att is not None:                 # a new attempt follows: new mesh, new fields
                    self.frames, self.flow_mesh, self.flow_cut, self._seen = [], None, None, set()

        llm = self.llm or {}
        watcher = threading.Thread(target=self._watch_frames, daemon=True)
        watcher.start()
        try:
            self.result = repair(self.case_dir, backend=llm.get("backend"), model=llm.get("model"),
                                 api_key=llm.get("api_key"), base_url=llm.get("base_url"),
                                 log=self.messages.append, on_process=self._set_proc,
                                 on_attempt=on_attempt, stop=lambda: self._stop)
        finally:
            self._frames_done.set()
            watcher.join(timeout=30)
        self.status = ("stopped" if self._stop else "success" if self.result.success
                       else "timeout" if self.result.timed_out else "failed")

    def _continue_openfoam(self) -> None:
        """No repair here: the case has run before, and a repair would start it again from zero."""
        from app.agent import TIMED_OUT, continue_run, diagnose, met_targets
        if met_targets(self.case_dir):
            self.messages.append("the run had met its residual targets but its flow still drifts: targets lowered 100 times")

        def on_process(proc) -> None:               # the earlier log has been set aside by now
            with self._lock:
                self._tail = LogTail(self.case_dir / f"log.{self.application}")
            self._set_proc(proc)
        watcher = threading.Thread(target=self._watch_frames, daemon=True)
        watcher.start()
        try:
            code = continue_run(self.case_dir, self._more, on_process=on_process)
        finally:
            self._frames_done.set()
            watcher.join(timeout=30)
        with self._lock:
            self._tail.poll(final=True)
            self.segments.append(Segment(self._tail.steps))
        found = diagnose(self.case_dir, code)
        self.status = ("stopped" if self._stop else "timeout" if code == TIMED_OUT
                       else "success" if found.ok else "failed")
        self.messages.append({"success": "✔ the continued run finished", "stopped": "■ stopped by the user",
                              "timeout": "⏱ time limit reached"}.get(self.status, f"✖ {found.application}: {found.message[:160]}"))

    def _run_saturne(self) -> None:
        from app import saturne
        self.messages.append("Running code_saturne…")
        saturne.run(self.case_dir, on_process=self._set_proc)
        with self._lock:
            self.segments = [Segment(_saturne_steps(self.case_dir))]
        if self._stop:
            self.status = "stopped"
        elif not self.segments[0].steps:
            self.status, self.error = "failed", "code_saturne wrote no residuals: see RESU/run/run_solver.log"
        else:
            self.status = "success"
            self.messages.append("✔ code_saturne finished")

    # ── read by the UI ──
    def snapshot(self) -> Snapshot:
        with self._lock:
            if self.code == "openfoam":
                current = self._tail.poll() if self.running else []
                segments = self.segments + ([Segment(list(current))] if current else [])
                phase = self._phase_openfoam(bool(current))
                failed = self._tail.failed
            else:
                failed = False
                segments = self.segments if not self.running else [Segment(_saturne_steps(self.case_dir))]
                phase = "solving" if segments and segments[0].steps else "preparing"
        return Snapshot(self.status if not self.running else "running", phase, segments, self.transient,
                        self.end, (self._t1 or time.time()) - self._t0, list(self.messages), self.error, failed,
                        self._idle())

    def _idle(self) -> frozenset[str]:
        """Velocity components that are ~0 in the last fields written, as the result review sees them."""
        from app.postprocess import FoamCase
        from app.review import idle_components
        if self.code != "openfoam":
            return frozenset()
        with self._lock:
            last = self.frames[-1] if self.frames else None
        if last is not None:
            return last.idle
        if self.running:
            return frozenset()
        if self._idle_end is None:                  # no flow snapshots: read the final fields once
            try:
                case = FoamCase(self.case_dir)
                self._idle_end = frozenset(idle_components(case.field("U", case.times()[-1])))
            except Exception:                       # nothing written, or a uniform field
                self._idle_end = frozenset()
        return self._idle_end

    # ── flow snapshots (OpenFOAM) ──
    def _watch_frames(self) -> None:
        while not self._frames_done.wait(1.0):
            self._capture_frames()
        self._capture_frames()                      # the last time written

    def _capture_frames(self) -> None:
        from app.postprocess import FoamCase
        from app.postprocess.cut import cut
        from app.postprocess.foam import DecomposedCase
        from app.postprocess.render import front_polygons
        from app.review import idle_components
        try:
            # in parallel, the joined times only exist at the end: read the parts meanwhile
            whole, parts = FoamCase(self.case_dir), DecomposedCase(self.case_dir)
            for case, name in [(c, t) for c in (whole, parts) for t in c.times()]:
                if name in self._seen or float(name) == 0:
                    continue
                dirs = [p / name for p in parts.processors] if case is parts else [self.case_dir / name]
                if not all(_written(d / "U") for d in dirs):
                    continue                        # still being written
                written = [f for f in _FRAME_FIELDS if (dirs[0] / f).exists()]
                if case is parts and not all(_written(d / f) for d in dirs for f in written):
                    continue
                if self.flow_mesh is None:          # only now: snappyHexMesh replaces the first mesh
                    try:
                        self.flow_mesh = front_polygons(case)
                    except ValueError:              # a 3-D mesh: show the plane through its inlets and outlets
                        try:
                            c = cut(case)
                        except ValueError:
                            self.flow_note = "No flow picture is available for this mesh."
                            self._frames_done.set()
                            return
                        self.flow_cut, self.flow_note = c, c.text
                        self.flow_mesh = (c.polygons, np.arange(len(c.cells)))
                fields, idle = {}, frozenset()
                for f in written:
                    v = case.field(f, name)
                    if np.ndim(v) and len(v) == case.n_cells:
                        if f == "U":
                            idle = frozenset(idle_components(v))
                        fields[f] = np.asarray(v if self.flow_cut is None else v[self.flow_cut.cells], dtype=np.float32)
                self._seen.add(name)
                with self._lock:
                    self.frames.append(Frame(float(name), fields, idle))
                    self.frames.sort(key=lambda fr: fr.time)
                    if len(self.frames) > _MAX_FRAMES:        # keep the run's whole span, coarser
                        self.frames = self.frames[::2] + ([self.frames[-1]] if len(self.frames) % 2 == 0 else [])
        except Exception:                           # a directory purged or rewritten meanwhile
            return

    def flow(self) -> tuple[object, list[Frame], str | None]:
        """Mesh polygons, the frames captured so far, and a note (the plane shown, or why there are none)."""
        with self._lock:
            return self.flow_mesh, list(self.frames), self.flow_note

    def _phase_openfoam(self, solving: bool) -> str:
        if not self.running:
            return "finished"
        if solving:
            return f"solving ({self.application})"
        logs = sorted(self.case_dir.glob("log.*"), key=lambda p: p.stat().st_mtime)
        return f"running {logs[-1].name.removeprefix('log.')}" if logs else "preparing the mesh"


# ── code_saturne output ──────────────────────────────────────────────────────

def _saturne_controls(case_dir: Path) -> tuple[bool, float | None]:
    xml = (case_dir / "DATA" / "setup.xml").read_text()
    end = re.search(r"<maximum_time>\s*([^<]+)<", xml)
    if end:
        return True, float(end.group(1))
    it = re.search(r"<iterations>\s*(\d+)\s*<", xml)
    return False, float(it.group(1)) if it else None


_INSTANT_RE = re.compile(r"^ INSTANT\s+(\S+)\s+TIME STEP NUMBER\s+(\d+)", re.M)
_CS_RES_RE = re.compile(r"^c  (\S+)\s+\S+\s+\d+\s+\S+\s+\S+\s+(\S+)\s*$", re.M)
_CS_FLOW_RE = re.compile(r"^(Inlet|Free outlet|Free inlet|Convective inlet)\s+\d+\s+(\d+)\s+(\S+)\s*$", re.M)


def _saturne_steps(case_dir: Path) -> list[dict]:
    """Time-step records from run_solver.log, which code_saturne writes as it runs (its
    residuals.csv is only flushed at the end). The residual is the "Time residual" column, the
    one residuals.csv holds; "mass" is the inflow/outflow imbalance relative to the inflow."""
    from app import saturne
    log = case_dir / "RESU" / saturne.RUN_ID / "run_solver.log"
    try:
        text = log.read_text(errors="replace")
    except FileNotFoundError:
        return []
    transient = "maximum_time" in (case_dir / "DATA" / "setup.xml").read_text()
    marks = list(_INSTANT_RE.finditer(text))
    steps = []
    for m, nxt in zip(marks, marks[1:] + [None]):
        block = text[m.end():nxt.start() if nxt else len(text)]
        if nxt is None and "Time residual" not in block:
            break                                   # block still being written
        res = {}
        for r in _CS_RES_RE.finditer(block):
            try:
                res[r.group(1).lower()] = float(r.group(2))
            except ValueError:
                res[r.group(1).lower()] = float("nan")
        if not res:
            continue
        flows = [float(f.group(3)) for f in _CS_FLOW_RE.finditer(block) if int(f.group(2))]
        inflow = -sum(f for f in flows if f < 0)
        mass = abs(sum(flows)) / inflow if inflow > 0 else None
        steps.append({"time": float(m.group(1)) if transient else int(m.group(2)), "co": None,
                      "cont": None, "exec": None, "mass": mass, "res": res})
    return steps


# ── Is it converging? ────────────────────────────────────────────────────────

@dataclass
class Assessment:
    state: str                      # waiting | converged | converging | stalled | diverging | bounded
    message: str
    eta_steps: float | None = None  # steady: iterations still needed at the current rate


def _worst(step: dict, idle: frozenset[str] = frozenset()) -> float:
    vals = [v for f, v in step["res"].items() if f not in idle]
    return max(vals) if vals else float("nan")


def assess(steps: list[dict], transient: bool, failed: bool = False,
           idle: frozenset[str] = frozenset()) -> Assessment:
    """Trend of the largest initial residual over the recent steps (a straight-line fit of its
    logarithm): converging, stalled or diverging; for transient runs, whether the per-step
    residuals stay bounded and the Courant number reasonable.  *idle* fields are left out."""
    if failed:
        return Assessment("diverging", "The solver crashed (NaN or floating-point error).")
    if len(steps) < 10:
        return Assessment("waiting", "Too few steps yet to judge the trend.")
    worst = np.array([_worst(s, idle) for s in steps])
    if not np.all(np.isfinite(worst)):
        return Assessment("diverging", "A residual became NaN or infinite.")
    n = max(10, len(steps) // 5)
    y = np.log10(np.clip(worst[-n:], 1e-30, None))
    slope = float(np.polyfit(np.arange(n), y, 1)[0]) * 100          # decades per 100 steps
    level = float(worst[-1])
    if transient:
        co = [s["co"] for s in steps[-n:] if s.get("co") is not None]
        if co and max(co) > 5:
            return Assessment("diverging", f"Courant number {max(co):.1f}: the time step is too large.")
        if level > 0.5 and slope > 0.5:
            return Assessment("diverging", f"Residuals growing ({slope:+.2f} decades / 100 steps).")
        return Assessment("bounded", f"Per-step residuals bounded (largest {level:.1e})"
                          + (f", Courant ≤ {max(co):.2f}." if co else "."))
    if worst[-1] < CONVERGED:
        return Assessment("converged", f"All residuals below {CONVERGED:g}.")
    if level > 1 or slope > 0.3:
        return Assessment("diverging", f"Largest residual rising ({slope:+.2f} decades / 100 iterations).")
    if slope < -0.05:
        eta = (math.log10(level) - math.log10(CONVERGED)) / (-slope) * 100
        return Assessment("converging", f"Falling {-slope:.2f} decades / 100 iterations.", eta)
    return Assessment("stalled", f"Residuals flat around {level:.1e}: the flow may be unsteady "
                      "(a transient solver may be needed) or the mesh too coarse.")


# ── Runs that outlive a browser session ──────────────────────────────────────
# A page reload starts a new Streamlit session, but the solver keeps running in this
# process. Runs are kept here, keyed by an unguessable id that the page puts in its URL,
# so the reloaded page can find its run again.

KEEP_S = 12 * 3600                       # finished runs (and their files) are kept 12 hours
_RUN_DIR_PREFIX = "cfdgen_run_"
_RUNS: dict[str, RunJob] = {}
_RUNS_LOCK = threading.Lock()
_last_sweep = 0.0


def register(job: RunJob) -> str:
    job.id = secrets.token_urlsafe(12)
    with _RUNS_LOCK:
        _RUNS[job.id] = job
    return job.id


def lookup(run_id: str | None) -> RunJob | None:
    with _RUNS_LOCK:
        return _RUNS.get(run_id or "")


def forget(job: RunJob) -> None:
    """Drop a finished run and delete its files (a new run replaces it)."""
    with _RUNS_LOCK:
        _RUNS.pop(job.id or "", None)
    if not job.running:
        shutil.rmtree(job.work_dir, ignore_errors=True)


def sweep(now: float | None = None, tmp: Path | None = None, force: bool = False) -> None:
    """Forget runs that finished more than KEEP_S ago and delete their files, and delete
    run folders left by earlier server processes. At most once an hour unless *force*."""
    global _last_sweep
    now = time.time() if now is None else now
    if not force and now - _last_sweep < 3600:
        return
    _last_sweep = now
    with _RUNS_LOCK:
        old = [k for k, j in _RUNS.items() if not j.running and now - (j._t1 or j._t0) > KEEP_S]
        expired = [_RUNS.pop(k) for k in old]
        active = {j.work_dir.resolve() for j in _RUNS.values()}
    for job in expired:
        shutil.rmtree(job.work_dir, ignore_errors=True)
    for d in Path(tmp or tempfile.gettempdir()).glob(_RUN_DIR_PREFIX + "*"):
        try:
            if d.is_dir() and d.resolve() not in active and now - d.stat().st_mtime > KEEP_S:
                shutil.rmtree(d, ignore_errors=True)
        except OSError:
            pass
