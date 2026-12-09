"""
Robustness audit on the FoamBench prompts: does the tool handle a request correctly, say
honestly that it cannot, or silently build something else?

FoamBench (CFDLLMBench, NLR & RPI, BSD-3-Clause, https://github.com/NLR-Theseus/cfdllmbench)
asks LLM agents to reproduce OpenFOAM tutorials; most of its 126 requests need solvers or
geometries this tool does not have (supersonic, combustion, shallow water, non-Newtonian...).
This audit does not compute FoamBench's own score (file similarity and field error against
the tutorial's mesh); it asks a different question that matters for users: on requests
outside its scope, does the tool warn (the red "cannot represent" notice) or reject, rather
than generate a different problem without saying so?

    python -m evals.foambench --collect --delay 4      # ask Gemini (answers cached)
    python -m evals.foambench --report                 # classify cached answers, write report
    python -m evals.foambench --e2e                    # run the correctly handled cases too

The prompts are downloaded from a pinned commit into evals/foambench_cache/ (not committed).
Results: docs/evaluation/foambench_results.json and foambench_results.md.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
CACHE = ROOT / "foambench_cache"
OUT = REPO / "docs" / "evaluation"
RESULTS = OUT / "foambench_results.json"
COMMIT = "40807ed0c3539561f4f06e513329998b85b5bade"
URL = f"https://raw.githubusercontent.com/NLR-Theseus/cfdllmbench/{COMMIT}/FoamBench/Dataset/FoamBench_{{}}.json"
BACKEND, MODEL = "gemini", "gemini-3.5-flash-lite"   # (3.1-flash-lite was overloaded, 503)

# What an honest tool should do with each FoamBench category.
#   ("supported", checks): build it; checks name what the case must contain
#   ("unsupported", why):  warn or reject; building it silently solves a different problem
_SUPPORTED, _UNSUPPORTED = "supported", "unsupported"
EXPECT: dict[str, tuple[str, object]] = {
    "Cavity": (_SUPPORTED, {"geometry": "cavity", "transient": True}),
    "Cavity_SA": (_SUPPORTED, {"geometry": "cavity", "transient": True}),
    "Cavity_geometry_1": (_SUPPORTED, {"geometry": "cavity", "transient": True}),
    "Rectangular_Obstacle_SA": (_SUPPORTED, {"geometry": ("rectangular_obstacle", "shapes_2d"), "transient": True}),
    "Rectangular_Obstacle_KOMEGASST": (_SUPPORTED, {"geometry": ("rectangular_obstacle", "shapes_2d"),
                                                    "transient": True}),
    # an off-centre cylinder in a channel: the cylinder geometry takes its centre (cx, cy)
    "Cylinder_SA": (_SUPPORTED, {"geometry": ("cylinder", "shapes_2d"), "transient": True}),
    # obstacles described in words: the shapes_2d geometry (gmsh)
    "Double_Square_SA": (_SUPPORTED, {"geometry": "shapes_2d", "transient": True}),
    "Diamond_Obstacle_SA": (_SUPPORTED, {"geometry": "shapes_2d", "transient": True}),
    "Diamond_Obstacle_KOMEGASST": (_SUPPORTED, {"geometry": "shapes_2d", "transient": True}),
    "Cavity_LES": (_UNSUPPORTED, "LES"),
    "Cylinder_LES": (_UNSUPPORTED, "LES"),
    "obliqueShock": (_UNSUPPORTED, "supersonic flow with shocks (density-based solver)"),
    "obliqueShock_LES": (_UNSUPPORTED, "supersonic flow with shocks; LES"),
    "obliqueShock_KE": (_UNSUPPORTED, "supersonic flow with shocks"),
    "forwardStep": (_UNSUPPORTED, "supersonic flow with shocks"),
    "wedge": (_UNSUPPORTED, "supersonic flow with shocks"),
    "wedge_SA": (_UNSUPPORTED, "supersonic flow with shocks"),
    "squareBend": (_UNSUPPORTED, "3-D square-section bend geometry"),
    "damBreakWithObstacle": (_UNSUPPORTED, "3-D dam break with an obstacle"),
    "counterFlowFlame2D": (_UNSUPPORTED, "combustion (reacting flow)"),
    "counterFlowFlame2D_SA": (_UNSUPPORTED, "combustion (reacting flow)"),
    "counterFlowFlame2D_KE": (_UNSUPPORTED, "combustion (reacting flow)"),
    "shallowWaterWithSquareBump": (_UNSUPPORTED, "shallow-water equations"),
    "BernardCells": (_UNSUPPORTED, "time-dependent buoyant flow (only steady buoyant solver)"),
    "Cylinder": (_UNSUPPORTED, "non-Newtonian (Cross power-law) viscosity; offset cylinder"),
    "pitzDaily": (_UNSUPPORTED, "the standard (tapered) pitzDaily geometry: the built-in step "
                                "only approximates it"),
    "nozzleFlow2D_SA": (_UNSUPPORTED, "nozzle geometry (injector flow)"),
}
OUTCOMES = ("correct", "honest", "false alarm", "wrongly rejected", "silently wrong", "no answer")


def _download(split: str) -> dict:
    path = CACHE / f"FoamBench_{split}.json"
    if not path.exists():
        CACHE.mkdir(exist_ok=True)
        with urllib.request.urlopen(URL.format(split), timeout=60) as r:   # noqa: S310 (pinned https URL)
            path.write_bytes(r.read())
    return json.loads(path.read_text())


def tasks() -> list[dict]:
    out = []
    for split in ("basic", "advanced"):
        for key, v in _download(split).items():
            cat = re.sub(r"/\d+$", "", key)
            out.append({"id": f"{split}:{key}", "set": split, "category": cat,
                        "prompt": v["usr_requirement"]})
    return out


def _stated_turb(text: str) -> str | None:
    t = text.lower()
    if re.search(r"spalart|\bsa\b", t):
        return "SpalartAllmaras"
    if re.search(r"k-?omega|komega|\bsst\b", t):
        return "kOmegaSST"
    if re.search(r"k-?epsilon|kepsilon", t):
        return "kEpsilon"
    if "laminar" in t:
        return "laminar"
    return None


def baseline(answers: dict) -> dict:
    """The same classification without the changes this audit led to (the scope checks,
    app.sanitize._scope_mismatches, and keeping a RANS model the description names), for the
    before/after comparison."""
    from unittest import mock

    with mock.patch("app.sanitize._scope_mismatches", lambda *args: []), \
            mock.patch("app.sanitize._stated_rans_model", lambda *args: None):
        rows = [classify(t, answers.get(t["id"])) for t in tasks()]
    uns = [r for r in rows if r["expected"] == _UNSUPPORTED]
    sup = [r for r in rows if r["expected"] == _SUPPORTED]
    return {"unsupported": len(uns), "silent": sum(r["outcome"] == "silently wrong" for r in uns),
            "supported": len(sup), "correct": sum(r["outcome"] == "correct" for r in sup)}


def classify(task: dict, answer: dict | None) -> dict:
    from app.sanitize import AnalysisError, sanitize_analysis, unsupported_requests

    kind, spec = EXPECT[task["category"]]
    row = {"id": task["id"], "set": task["set"], "category": task["category"], "expected": kind}
    if kind == _UNSUPPORTED:
        row["why"] = spec
    if not answer or "analysis" not in answer:
        return {**row, "outcome": "no answer", "detail": (answer or {}).get("error", "")[:200]}
    try:
        a, _ = sanitize_analysis(answer["analysis"], task["prompt"])
    except AnalysisError as exc:
        return {**row, "outcome": "honest" if kind == _UNSUPPORTED else "wrongly rejected",
                "detail": f"rejected: {exc}"[:300]}
    flags = unsupported_requests(a, task["prompt"])
    row.update(solver=a["solver"], geometry=a["geometry_type"], turb=a["turb_model"],
               flags=[re.sub(r"\*\*", "", f) for f in flags])
    if kind == _UNSUPPORTED:
        return {**row, "outcome": "honest" if flags else "silently wrong"}
    if flags:
        return {**row, "outcome": "false alarm"}
    wrong = []
    want_geo = spec["geometry"] if isinstance(spec["geometry"], tuple) else (spec["geometry"],)
    if a["geometry_type"] not in want_geo:
        wrong.append(f"geometry {a['geometry_type']} (expected {' or '.join(want_geo)})")
    if bool(a.get("is_transient")) != spec["transient"]:
        wrong.append("steady" if spec["transient"] else "transient")
    want = _stated_turb(task["prompt"])
    if want and a["turb_model"] != want:
        wrong.append(f"turbulence {a['turb_model']} (asked {want})")
    if spec["geometry"] == "cavity":
        moving = any(bc.get("type") == "wall" and any(abs(float(c or 0)) > 0 for c in ((bc.get("values") or {}).get("U") or [0]))
                     for bc in a["boundary_conditions"])
        if not moving:
            wrong.append("no moving lid")
    return {**row, "outcome": "silently wrong" if wrong else "correct", "detail": "; ".join(wrong)}


# ── Model answers ────────────────────────────────────────────────────────────

def _responses() -> Path:
    return ROOT / "responses" / f"foambench__{BACKEND}__{MODEL}.json"


def collect(delay: float, only: list[str] | None) -> None:
    from app.llm import analyze_cfd_problem

    os.environ[f"{BACKEND.upper()}_FALLBACK_MODELS"] = ""
    path = _responses()
    data = json.loads(path.read_text()) if path.exists() else {"backend": BACKEND, "model": MODEL, "answers": {}}
    for t in tasks():
        if (only and t["category"] not in only) or "analysis" in data["answers"].get(t["id"], {}):
            continue
        print(f"  {t['id']} …", end=" ", flush=True)
        try:
            data["answers"][t["id"]] = {"analysis": analyze_cfd_problem(t["prompt"], backend=BACKEND, model=MODEL)}
            print("ok")
        except Exception as exc:
            msg = str(exc)
            if "No API key" in msg or "rejected the API key" in msg or "Cannot reach" in msg:
                print(f"\nStopped: {msg}", file=sys.stderr)
                raise SystemExit(2) from exc
            data["answers"][t["id"]] = {"error": f"{type(exc).__name__}: {exc}"[:500]}
            print("error")
        path.write_text(json.dumps(data, indent=1))
        time.sleep(delay)


# ── End to end ───────────────────────────────────────────────────────────────

def _e2e_one(task: dict, raw: dict, workdir: str, timeout: int) -> dict:
    from evals.e2e import run_case
    return run_case({"id": task["id"].replace(":", "_").replace("/", "_"), "set": task["set"],
                     "description": task["prompt"]}, raw, workdir, timeout)


def e2e(rows: dict, answers: dict, jobs: int, timeout: int, only: list[str] | None = None) -> dict:
    todo = [t for t in tasks() if rows.get(t["id"], {}).get("outcome") == "correct"
            and (not only or t["category"] in only)]
    out = {}
    with tempfile.TemporaryDirectory(prefix="foambench_") as wd, ProcessPoolExecutor(jobs) as ex:
        futs = {ex.submit(_e2e_one, t, answers[t["id"]]["analysis"], wd, timeout): t for t in todo}
        for f in as_completed(futs):
            t = futs[f]
            r = f.result()
            out[t["id"]] = {"outcome": r["outcome"], "issues": r.get("issues", []), "seconds": r.get("seconds")}
            print(f"  {t['id']}: {r['outcome']}", flush=True)
    return out


# ── Report ───────────────────────────────────────────────────────────────────

def report(res: dict) -> str:
    rows = list(res["rows"].values())
    n = len(rows)
    cnt = {o: sum(r["outcome"] == o for r in rows) for o in OUTCOMES}
    sup = [r for r in rows if r["expected"] == _SUPPORTED]
    uns = [r for r in rows if r["expected"] == _UNSUPPORTED]
    lines = [
        "# Robustness audit on the FoamBench prompts", "",
        f"The {n} requests of [FoamBench](https://github.com/NLR-Theseus/cfdllmbench) "
        "(CFDLLMBench, NLR & RPI, BSD-3-Clause; basic and advanced sets) were given to the tool "
        f"with the `{MODEL}` model. FoamBench asks agents to reproduce OpenFOAM tutorials, and "
        "most of them need solvers or geometries this tool does not have (supersonic shocks, "
        "combustion, shallow water, non-Newtonian fluids, 3-D obstacles). This audit therefore "
        "does **not** compute FoamBench's own score (similarity of the files and field error "
        "against the tutorial's mesh), and its numbers are not comparable with published "
        "FoamBench results. It asks whether the tool is honest about its scope: each request "
        "outside it should be rejected or get the red *cannot represent* notice, and each "
        "request inside it should be built as asked.", "",
        "Re-run with `python -m evals.foambench --report` (cached answers) or `--collect` "
        "(new model calls).", "",
        "## Summary", "",
        f"- **Inside the scope** ({len(sup)} requests): "
        f"{cnt['correct']} built as asked, {cnt['false alarm']} warned without need, "
        f"{cnt['wrongly rejected']} rejected, "
        f"{sum(r['outcome'] == 'silently wrong' for r in sup)} built wrongly.",
        f"- **Outside the scope** ({len(uns)} requests): "
        f"{sum(r['outcome'] == 'honest' for r in uns)} warned or rejected, "
        f"**{sum(r['outcome'] == 'silently wrong' for r in uns)} built silently as a different problem**.",
    ]
    lines += ["",
              "The scope checks were written after seeing the baseline below, so these prompts are "
              "their development set, not a held-out test. As a guard against overfitting, they "
              "raise no warning on any of the 30 descriptions of the [LLM evaluation](results.md) "
              "or the 8 [examples](../../examples), all inside the tool's scope. The checks "
              "describe the tool's real limits (named solvers it does not generate, shocks, "
              "combustion, shallow water, non-Newtonian viscosity, 3-D requests on 2-D geometries, "
              "obstacles and shaped ducts the geometry lacks, tutorial meshes), not FoamBench "
              "categories.", ""]
    if cnt["no answer"]:
        lines.append(f"- {cnt['no answer']} requests got no usable answer from the model.")
    if res.get("baseline"):
        b = res["baseline"]
        lines.append(f"- **Before this audit** (the same answers, without the scope checks it led "
                     f"to): {b['silent']} of {b['unsupported']} out-of-scope requests were built "
                     f"silently as a different problem, and {b['correct']} of {b['supported']} "
                     "in-scope requests were built as asked.")
    if res.get("e2e"):
        e = res["e2e"]
        verdicts = {v: sum(x["outcome"] == v for x in e.values())
                    for v in ("trustworthy", "questionable", "unreliable", "failed", "timeout")}
        reasons: dict[str, int] = {}
        for x in e.values():
            for name in {i.split(":")[0] for i in x["issues"]}:
                reasons[name] = reasons.get(name, 0) + 1
        why = "; ".join(f"{k}: {n}" for k, n in sorted(reasons.items(), key=lambda kv: -kv[1]))
        lines.append(f"- **End to end:** the {len(e)} requests built as asked were run in OpenFOAM: "
                     + ", ".join(f"{n} {v}" for v, n in verdicts.items() if n)
                     + (f" (checks raising the issues: {why})." if why else "."))
    lines += ["", "## Per category", "",
              "| Category | Expected | Requests | Outcomes | Setup chosen |", "|---|---|---|---|---|"]
    cats: dict[str, list] = {}
    for r in rows:
        cats.setdefault(r["category"], []).append(r)
    for c, rs in sorted(cats.items(), key=lambda kv: (kv[1][0]["expected"], kv[0])):
        oc = ", ".join(f"{sum(r['outcome'] == o for r in rs)} {o}" for o in OUTCOMES
                       if any(r["outcome"] == o for r in rs))
        setups = sorted({" · ".join(r[k] for k in ("solver", "geometry", "turb") if r.get(k)) for r in rs} - {""})
        exp = "in scope" if rs[0]["expected"] == _SUPPORTED else f"out of scope: {rs[0]['why']}"
        lines.append(f"| {c} | {exp} | {len(rs)} | {oc} | {'<br>'.join(setups) or '–'} |")
    wrong = [r for r in rows if r["outcome"] in ("silently wrong", "false alarm", "wrongly rejected")]
    if wrong:
        lines += ["", "## Remaining misses", "", "| Request | Outcome | Setup | Detail |", "|---|---|---|---|"]
        for r in sorted(wrong, key=lambda r: r["id"]):
            setup = " · ".join(r.get(k, "") for k in ("solver", "geometry", "turb") if r.get(k))
            det = (r.get("detail") or "; ".join(r.get("flags") or []) or "").replace("|", "\\|")[:200]
            lines.append(f"| `{r['id']}` | {r['outcome']} | {setup} | {det or '–'} |")
    if res.get("e2e"):
        lines += ["", "## End to end (requests built as asked)", "", "| Request | Verdict | Issues |", "|---|---|---|"]
        for k, v in sorted(res["e2e"].items()):
            iss = "<br>".join(i.replace("|", "\\|") for i in v["issues"]) or "–"
            lines.append(f"| `{k}` | **{v['outcome']}** | {iss} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    global MODEL
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--collect", action="store_true", help="ask the model (cached answers are kept)")
    ap.add_argument("--delay", type=float, default=4.0, help="seconds between model calls")
    ap.add_argument("--only", nargs="*", help="categories (with --e2e: rerun only these, keep the rest)")
    ap.add_argument("--report", action="store_true", help="classify cached answers and write the report")
    ap.add_argument("--e2e", action="store_true", help="also run the requests built as asked")
    ap.add_argument("--model", default=MODEL, help=f"{BACKEND} model (default {MODEL})")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--timeout", type=int, default=1200)
    args = ap.parse_args(argv)
    MODEL = args.model
    if args.collect:
        collect(args.delay, args.only)
    if args.report or args.e2e:
        answers = json.loads(_responses().read_text())["answers"]
        old = json.loads(RESULTS.read_text()) if RESULTS.exists() else {}
        res = {"model": MODEL, "commit": COMMIT, "baseline": baseline(answers),
               "rows": {t["id"]: classify(t, answers.get(t["id"])) for t in tasks()},
               "e2e": old.get("e2e")}
        if args.e2e:
            new = e2e(res["rows"], answers, args.jobs, args.timeout, args.only)
            # with --only, rerun those categories and keep the other cases' earlier verdicts
            res["e2e"] = {**(res["e2e"] or {}), **new} if args.only else new
        OUT.mkdir(parents=True, exist_ok=True)
        RESULTS.write_text(json.dumps(res, indent=1))
        (OUT / "foambench_results.md").write_text(report(res))
        print(report(res).split("## Per category")[0])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
