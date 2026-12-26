# CFD Case Generator — Guide

The [README](../README.md) gives the overview. This guide covers everything in detail.

- [Supported cases](#supported-cases)
- [How it works](#how-it-works)
- [LLM backends](#llm-backends)
- [Your own geometry: SALOME mesh import](#your-own-geometry-salome-mesh-import)
- [Running a generated case](#running-a-generated-case)
- [Use it from an AI assistant (MCP)](#use-it-from-an-ai-assistant-mcp)
- [Run-and-fix agent](#run-and-fix-agent)
- [Validation](#validation)
- [LLM evaluation](#llm-evaluation)
- [Robustness audit (FoamBench prompts)](#robustness-audit-foambench-prompts)
- [Examples and gallery](#examples-and-gallery)
- [Testing](#testing)
- [Project structure](#project-structure)
- [Known limitations](#known-limitations)

---

## Supported cases

Target: **OpenFOAM v1912** (ESI, openfoam.com), including the Debian/Ubuntu `openfoam` package.

| Solver | Physics | Geometries |
|---|---|---|
| `simpleFoam` | Steady incompressible | lid-driven cavity (moving top wall), flat plate (boundary layer, freestream far field), channel, T-junction, rectangular obstacle, backward-facing step, cylinder (O-grid), pipe (axisymmetric wedge), airfoil (C/H-grid), **channel with obstacles described in words** (rectangles, rotated rectangles such as a diamond, circles, polygons; meshed with gmsh), STL import (snappyHexMesh) |
| `pimpleFoam` | Transient incompressible | same as simpleFoam |
| `rhoSimpleFoam` | Steady compressible (Ma > 0.3) | same as simpleFoam |
| `buoyantSimpleFoam` | Steady buoyancy-driven flow | differentially heated cavity; axisymmetric plume from a hot source into open surroundings (wedge, RANS) |
| `interFoam` | Two-phase free surface (VOF) | dam break |

**Obstacles from a description (`shapes_2d`).** When no built-in geometry matches ("two
square cylinders side by side", "a diamond-shaped obstacle", "a triangle and a circle in a
channel"), the model fills a small spec: channel length and height, and up to 8 obstacles
(`rectangle` with optional `angle_deg`, `circle`, `polygon`). The LLM writes no meshing code:
`app/shapes.py` checks the spec (inside the channel, not touching each other, polygon edges
not crossing), writes the gmsh script from its numbers, refines the mesh near the obstacles,
and passes the mesh through the same import path as a SALOME mesh. The script is kept in the
case as `domain.geo` (open it in gmsh to see or edit the geometry). Needs `gmsh` installed
(`apt install gmsh`; included in the Docker image).

Flow models: `laminar`, or RANS with `kEpsilon`, `kOmegaSST` or `SpalartAllmaras` (interFoam is
laminar).

### Verified in OpenFOAM

`tests/test_openfoam_integration.py` generates each case below and runs its own `Allrun`
script. It checks that `blockMesh` / `snappyHexMesh` succeed, `checkMesh` reports
*Mesh OK*, no faces are left unassigned, and the solver runs and exits without NaNs.

| | channel/cavity/dambreak | t_junction | rect. obstacle | backstep | cylinder | pipe | airfoil | STL |
|---|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| simpleFoam (laminar + 3 RANS models) | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| pimpleFoam (laminar + 3 RANS models) | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | |
| rhoSimpleFoam (laminar + 3 RANS models) | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | |
| buoyantSimpleFoam (laminar + 3 RANS models) | ✅ | | | | | | | |
| buoyantSimpleFoam, plume (k-ω SST) | ✅ | | | | | | | |
| simpleFoam, lid-driven cavity (moving wall) and flat plate (freestream far field), laminar | ✅ | | | | | | | |
| simpleFoam, rough walls (k-ε, nutkRoughWallFunction) | | | | | | ✅ | | |
| interFoam | ✅ | | | | | | | |
| parallel run (decomposePar → mpirun → reconstructPar) | ✅ | | | | | | | |

These are short smoke runs (30 iterations or 15 time steps): they show that a case meshes,
starts and stays numerically stable. Accuracy is checked by the [validation](#validation)
benchmarks, which run to convergence.

---

## How it works

```mermaid
flowchart LR
    A[Problem description] --> B[LLM analysis<br/>JSON-schema constrained]
    B --> C[Sanitiser<br/>units, ranges, regimes]
    C --> D[Parameter editor<br/>+ physics checks]
    D --> E[Case generator<br/>Jinja2 templates]
    E --> F[Run<br/>+ repair agent]
```

1. **Structured analysis.** The model must answer with an object matching
   [`app/schema.py`](../app/schema.py), enforced by structured outputs. The response is
   never free-form text that needs parsing.
2. **Sanitising.** [`app/sanitize.py`](../app/sanitize.py) checks what a schema cannot, and
   shows the user every correction:
   - viscosities in the wrong units, implausible temperatures or speeds
   - solver/geometry conflicts; a cavity, plume or dam-break geometry decides the solver, a
     buoyant source in open surroundings ("plume", "vent", "injection"...) becomes the plume
     geometry even when the model picked the closed cavity, and a natural-convection solver
     with an inlet velocity (outside a plume) becomes simpleFoam
   - plumes: one upward source and the ambient temperature, k-ω SST (k-ε on request), and
     Sutherland's viscosity law when the description asks for it
   - heated cavities: k-ω SST where the model chose k-ε (k-ε on request); laminar and Spalart-Allmaras are kept
   - natural convection: the hot and cold wall temperatures and the cavity's width and height written in the
     description replace different ones from the model; the hot wall is on the right when the description says so
     (else on the left); a cavity heated from below is reported as not represented
     ([`heated_cavity.py`](../app/heated_cavity.py))
   - turbulent natural convection may take 10,000 iterations (laminar on equal cells: 2,000; the run stops earlier once converged), and
     the default mesh of a tall or wide cavity has longer cells along it than across (4 times)
   - the larger a heated cavity, the thinner the layer of air along its walls that carries the heat: where 50 equal cells
     would leave fewer than about 10 in that layer (from roughly 5 cm on), the default becomes 80 cells across (80 × 80 for a
     square), thin at all four walls. In a cavity more than 4 times as high as wide, 5 in the layer are enough. Stated cell counts are kept, with thin wall cells
   - for single-box meshes, the domain follows the geometry's dimensions and cell counts
     written in the description ("80 × 200 cells") are used
   - what the case cannot represent (a geometry feature, an extra inlet or outlet, a viscosity law, LES, a transient
     request on a steady solver) is listed in red before the run, which then needs a
     confirmation. With your own mesh or STL file, only what that geometry lacks is listed
   - bodies in the flow that the description names (cylinders, a diamond, a building, a sphere…) but the case leaves out
     are in that red list too, with the advice to give the place and the size of each
     ([`obstacle_words.py`](../app/obstacle_words.py))
   - the AI's own notes ("assumed …") are shown only where the final case agrees with them, in plain words: they are written
     before these checks. What the app took from the text is listed apart from what it changed ([`ai_notes.py`](../app/ai_notes.py))
   - a diamond given as so much "across" (or from corner to corner) has that size between opposite corners, also when the
     model took it for the side
   - a steady flow asked for ("steady", "steady-state") replaces the transient pimpleFoam by simpleFoam, except behind
     bluff bodies, whose wake may never be steady ([`run_request.py`](../app/run_request.py))
   - a simulated time written in the description ("simulate 2 s", "end time 0.5 s") becomes the end time of a transient
     case; without one the app chooses it. On a steady solver it is reported as not represented
   - geometry that does not fit its domain
   - inlet velocities that do not point into the domain
   - an inlet speed that is zero or missing: the speed of the description is used, else the AI's
     characteristic velocity, and the app says so; without any, the analysis is refused
   - with your own mesh or STL file, the length behind the Reynolds number: the step height or the pipe
     diameter of the description, not the AI's guess
   - wall roughness (turbulent flow): a sand-grain height or relative roughness written in the
     description, or a named material (commercial steel, cast iron, concrete…), sets k_s for
     rough wall functions (nutkRoughWallFunction); the wall cells are kept taller than it
   - inlet profile: uniform, or fully developed when the description asks for it ("a fully
     developed profile at the inlet"); see [Inlet profile](#inlet-profile)
   - a kinematic viscosity written in the description (`1.5e-5 m²/s`, `1 mm²/s`, `12 cSt`, …) replaces a
     different one from the model (not in free-surface cases, which have two fluids)
   - a viscosity outside the range of real fluids is corrected, unless U·L/ν with it gives
     the Reynolds number the description asks for (a deliberate "numerical" fluid)
   - pipes and cylinders: Re uses the diameter, also when the AI gives the radius as the length, and
     a diameter or radius written in the description replaces a different one from the AI
   - a Reynolds number that disagrees with U·L/ν: a value stated in the description wins and
     the velocity is rescaled; otherwise Re is recomputed from the velocity
   - a Mach number stated in the description sets the velocity; above Ma ≈ 0.3 the
     compressible rhoSimpleFoam is used
   - laminar vs RANS where Re leaves no doubt (laminar below 1 000, k-ω SST above 10 000)
   - a steady solver for a bluff body above the vortex-shedding threshold (switched to the
     transient pimpleFoam)

   Most of these rules came from the [LLM evaluation](#llm-evaluation), which exposed
   systematic mistakes of real models.
3. **Review.** The web app shows the analysis and runs physics checks: Reynolds and Mach
   regime, y⁺ of the generated (wall-graded) mesh, Courant number, mesh resolution. Inlet
   speed, viscosity, flow model and mesh resolution can be overridden.
4. **Generation.** Solver-specific generators in [`app/generators/`](../app/generators)
   compute derived quantities and render the templates in [`templates/`](../templates):
   turbulence inlet values, wall-graded block meshes (growth rate ≤ 1.2; the cylinder adds
   radial cells until the wall cell reaches the wall-function target), time steps from wave
   or Courant limits, run lengths long enough for vortex shedding, and the hierarchical
   decomposition for parallel runs (an imported mesh can lie along any axis: the split with the
   smallest cuts is used).
5. **Run and repair.** The [run-and-fix agent](#run-and-fix-agent) runs the case and repairs
   it if it fails.

---

## LLM backends

| Backend | Key | Default model | Notes |
|---|---|---|---|
| **Claude** | `ANTHROPIC_API_KEY` ([console.anthropic.com](https://console.anthropic.com)) | `claude-opus-5-5` | Override with `CFD_CLAUDE_MODEL`. Declined requests are retried server-side on a fallback model. |
| **Google Gemini** (free tier) | `GEMINI_API_KEY` ([aistudio.google.com/apikey](https://aistudio.google.com/apikey)) | `gemini-3.1-flash-lite` | Less busy than `gemini-3.8-flash`; 100 % in the [evaluation](#llm-evaluation). |
| **Groq** (free tier) | `GROQ_API_KEY` ([console.groq.com/keys](https://console.groq.com/keys)) | `openai/gpt-oss-120b` | |
| **OpenRouter** | `OPENROUTER_API_KEY` ([openrouter.ai/keys](https://openrouter.ai/keys)) | — | Choose a `:free` model with `--model`. |
| **Ollama** (local, no key) | — | `qwen2.5:7b` | Install [Ollama](https://ollama.com) ≥ 0.5, `ollama pull qwen2.5:7b`. Override with `CFD_OLLAMA_MODEL`. |
| Any OpenAI-compatible server (LM Studio, vLLM, …) | `OPENAI_COMPAT_API_KEY` | `--model` | `--base-url`, default `http://localhost:1234/v1` |

Pick the backend in the web app's sidebar, or with `--backend` on the command line:

```bash
export GEMINI_API_KEY="…"
cfdgen describe "Laminar flow past a cylinder at Re = 100" -o cylinder/ --backend gemini --run
```

- Every backend gets the same JSON schema. Providers without strict JSON-schema support fall
  back to JSON mode with the schema in the prompt.
- Free tiers can be busy (HTTP 503) or rate-limited (429): requests are retried after
  5/15/30 s. A cloud request waits up to 300 s (`--timeout`, `CFD_LLM_TIMEOUT`).
- If a model is still unavailable (or retired), the next model in the provider's fallback list
  answers, and the app says so. Gemini: `gemini-3.1-flash-lite` → `gemini-3.8-flash` →
  `gemini-3-flash-preview`; Groq: `openai/gpt-oss-120b` → `qwen/qwen3.8-27b` → `openai/gpt-oss-20b`. Override
  with `GEMINI_FALLBACK_MODELS` / `GROQ_FALLBACK_MODELS` (comma-separated; empty disables).
  The evaluations disable fallback so that scores belong to the named model.
- If every model in the list has been retired, the app asks the provider which models it
  offers today and tries the two newest text models (speech, image, embedding and safety
  models are skipped), and says which one answered.
- Providers rename free models often. If a model no longer exists, the error lists the text
  models the provider currently offers, newest first. Set `GEMINI_MODEL` / `GROQ_MODEL` /
  `OPENROUTER_MODEL` to change the default.
- Free tiers may use prompts to improve the provider's models.
- Small local models make more mistakes (see the [evaluation](#llm-evaluation)); the
  sanitiser catches many, but review the analysis before running.

---

## Inlet profile

By default the speed is the same over the whole inlet. For a duct fed by a long straight pipe or
channel, ask for a *fully developed* inlet in the description, or choose it under *Adjust
Parameters* → *Inlet profile* ([`app/inlet_profile.py`](../app/inlet_profile.py)).

- The inlet speed stays the **mean** speed. When the AI answers the maximum of the profile although the
  description gives the mean, the mean is used and the correction is shown. A description that gives a
  maximum speed is flagged.
- Laminar: the parabolic profile. Turbulent: the logarithmic law with Haaland's friction factor
  (rough walls included), and matching k, ε, ω or ν̃ from Nikuradse's mixing length.
- Exact shapes in round pipes and between parallel walls; an approximation for other sections,
  such as a square duct.
- Available for incompressible flow (`simpleFoam`, `pimpleFoam`) in the channel, pipe, step,
  T-junction and obstacle geometries, drawn channels and imported meshes. Not with code_saturne yet.

In straight ducts 30 widths long, the laminar pipe has the exact friction factor from the first
diameters (0.1281 against 0.1280). In turbulent flow, friction 1 to 4 widths after the inlet is
7 to 12 % above its value at the end of the duct, against 43 to 60 % with a uniform inlet.

---

## Your own geometry: SALOME mesh import

Mesh any geometry in [SALOME](https://www.salome-platform.org) and use it instead of a built-in
geometry ([`app/mesh_import.py`](../app/mesh_import.py)).

**In SALOME:**
1. Build the geometry and a **3-D volume mesh** (e.g. NETGEN, with viscous layers if needed).
2. Create a **group of faces for every boundary** (Mesh → Create Group, type *Face*) and name
   it: `inlet`, `outlet`, `walls`, `entree`, `paroi`, `farfield`, … Faces in no group end up
   in a `defaultFaces` patch. A name that starts with a digit is changed on import (`3` becomes `group_3`, with a
   note), because OpenFOAM cannot read it.
3. For a 2-D case, mesh a slab one cell thick and put its two flat sides in a group such as
   `frontAndBack` (role *empty*), or each side in its own group.
4. Export: *File → Export → UNV*.

**In the app:**
- **Web app:** at the top of the Setup tab, set *Geometry* to *My SALOME mesh*, upload the `.unv`, describe the flow and click
  *Analyse*. What is chosen there is what runs: with *From my text*, a loaded mesh is kept but not used, and after a
  change the problem has to be analysed again. A table shows the role chosen for each group; change any wrong role before
  generating. If the text gives a pipe diameter and no round opening of the mesh has it (within 10 %), a warning
  appears under the text, before the analysis, and again in the result review. Other shapes and sizes are not compared.
- **Command line:**
  ```bash
  cfdgen describe "Air at 5 m/s through this duct" --mesh duct.unv -o duct/ --backend gemini --run
  cfdgen generate analysis.json --mesh duct.unv --role Inflow=inlet -o duct/   # no LLM: names decide
  ```

**What happens:**
1. **Conversion.** OpenFOAM's `ideasUnvToFoam` converts the mesh, and each group becomes a
   patch.
2. **Role mapping.** The LLM maps each patch to a role from its name, size and orientation and
   from your description: `inlet`, `outlet`, `wall`, `symmetry`, `empty`, `hot_wall` or
   `cold_wall`. A role written in the description ("group 3 is the cold wall") comes first. The flat sides of a mesh
   one cell thick are `empty` rather than `wall`, whatever their name. Without an LLM, a keyword heuristic (English and French) decides. Every
   difference between the two is reported.
3. **Patch types.** These are set from the roles (`wall`, `symmetryPlane`, `empty`; `symmetry`
   when a symmetry group is not flat, e.g. several sides in one group). A thin slice around an axis,
   one cell thick (up to 20°), is an axisymmetric case: its two flat sides, with the role `symmetry` or
   `empty`, become OpenFOAM's `wedge` patches. If both sides are in one group, the import splits it, and
   it turns the slice onto a coordinate plane where needed; a note says so. The axis must be along x, y
   or z ([`mesh_slice.py`](../app/mesh_slice.py) says why `symmetry` gives a wrong flow next to the axis).
4. **Inlet direction.** Each inlet blows along its inward normal, so ducts need not point
   along x.
5. **Case and checks.** The case uses the imported mesh (`Allrun` skips `blockMesh`). Mesh
   quality is checked by `checkMesh` when the case runs, not estimated beforehand. If every
   cell is square to its neighbours (non-orthogonality under 1°), the case skips the extra
   pressure solves that only correct for skewed cells: same converged result, much faster.
   The pressure solver also uses a smoother that copes with very flat wall cells.
   Steady incompressible cases use the `linearUpwindV` velocity scheme instead of `linearUpwind`:
   it is more accurate in bends on a coarse mesh and avoids false velocity peaks on tetrahedra (on the
   box duct below, at most 5.2 m/s instead of 6.5 m/s for a 5 m/s inlet).

**Real SALOME export:** [`examples/meshes/box_duct_salome.unv`](../examples/meshes/box_duct_salome.unv)
was produced by SALOME 9.16 itself: a NETGEN tetrahedral mesh of a box duct with groups
`entree`, `sortie` and `parois`, scripted without the GUI by
[`scripts/salome_box_duct.py`](../scripts/salome_box_duct.py). It imports, passes `checkMesh`,
converges in 151 iterations and conserves mass (net flux 0.00 % of the inflow).

**Example:** [`examples/meshes/l_duct.unv`](../examples/meshes/l_duct.unv) is an L-shaped duct
(4 608 cells) with groups `Entree`, `Sortie` and `Parois`. It is written by
[`scripts/make_sample_unv.py`](../scripts/make_sample_unv.py) in the format SALOME exports. It
runs in CI as part of the core OpenFOAM suite. In a k-ω SST run, the outflow matches the inflow
to 0.1 %.

**Not supported yet:** free-surface (interFoam) cases on imported meshes, and SALOME's MED
format (export UNV instead).

---

## code_saturne backend

A SALOME mesh can also be solved with [code_saturne](https://www.code-saturne.org), EDF's
open-source CFD code, which reads UNV meshes natively (groups become boundary zones):

```bash
export CODE_SATURNE=~/code_saturne/9.2-alpha/code_saturne-9.2-alpha/arch/Linux_x86_64/bin/code_saturne
cfdgen describe "Air at 2 m/s through this duct" --mesh examples/meshes/box_duct_salome.unv \
    --code code_saturne -o duct_cs/ --backend gemini --run
```

**In the web app**, choose *code_saturne* under **CFD code** in the sidebar (offered when
code_saturne is found; start the app with `CODE_SATURNE` set and OpenFOAM sourced). *Generate*
then produces a code_saturne study, and the *Run in code_saturne* panel runs it and shows the
reviewer's verdict and the residuals.

[`app/saturne.py`](../app/saturne.py) turns the same sanitised analysis and boundary roles
into a code_saturne study (`MESH/`, `CASE/DATA/setup.xml`). The XML is written by
code_saturne's own GUI model layer, run headless in code_saturne's Python, so it is valid for
the installed version. The run is judged from code_saturne's outputs (residuals.csv, the
boundary mass-flow table and field ranges) with the same verdicts as the OpenFOAM reviewer.

**Scope:** incompressible flow, steady or time-dependent (laminar, k-ε, k-ω SST, Spalart-Allmaras) on a SALOME
mesh or on the built-in channel, T-junction, obstacle, backward-facing step, cylinder and
airfoil geometries. A built-in geometry is meshed by the OpenFOAM generator and `blockMesh`,
then written as UNV by [`app/foam_to_unv.py`](../app/foam_to_unv.py), which rebuilds each
cell's vertex order from OpenFOAM's faces and turns every patch into a group (EnSight was
tried first, but code_saturne drops its boundary parts). 2-D front/back planes become
symmetry zones; groups named like code_saturne selection keywords (`cylinder`, `box`, …)
are renamed. Reading meshes and meshing still need OpenFOAM installed.

| Case (code_saturne) | Result |
|---|---|
| SALOME box duct, k-ε | trustworthy, 14 s |
| 2-D channel, k-ε | trustworthy (2000 iterations, ~3 min) |
| T-junction, two inlets, k-ε | trustworthy |
| Cylinder, Re = 40, laminar | converges; recirculation longer than OpenFOAM's and the literature (open) — see the [code comparison](validation/code_comparison.md) |
| Cylinder, Re = 100, vortex shedding | Strouhal number 0.1652, OpenFOAM 0.1653 (0.06 %) |
| Backward-facing step, k-ω SST | **not converged**: velocity residual stalls at ~0.02 with steady SIMPLE, pseudo-transient and lower relaxation; k-ε still converging after 1000 iterations. Open |
| Axisymmetric pipe | not offered: no wedge equivalent; the run diverged |

**Time-dependent flow** (pimpleFoam analyses) uses code_saturne's adaptive time step
(Courant ≤ 0.8) up to the same end time as the OpenFOAM case, and monitoring probes give time
series (e.g. the Strouhal number). Parallel runs (`saturne.run(..., n_procs=N)`) hung at
start-up in the development environment (MPICH), so runs are serial by default.

**Numerics, and what was checked:**

- Steady SIMPLE with first-order upwind convection for velocity. On SALOME's tetrahedral
  meshes, the default centred scheme and the second-order SOLU scheme oscillated without
  converging; upwind converges (residuals < 1e-4 on the box duct).
- On a 66 600-cell version of the box duct, the core velocity agrees with OpenFOAM within
  **1 %**; the pressure drop is 35 % higher (0.38 vs 0.28 Pa/m) at y⁺ ≈ 20, where the two
  codes' wall functions differ.
- On very coarse tetrahedral meshes (~5 cells across), the last cell layer at the outlet
  shows spurious backflow; the interior is unaffected. A hexahedral mesh does not show it.

Tested by `tests/test_saturne.py` (skipped where code_saturne is not installed, as in CI).

---

## Use it from an AI assistant (MCP)

`cfdgen-mcp` is a [Model Context Protocol](https://modelcontextprotocol.io) server (stdio).
With it, an assistant such as Claude Code, Claude Desktop or Cursor reads the user's problem,
writes the analysis itself and drives the rest of the pipeline. It gets no shortcut around
the safeguards: every setup goes through the sanitiser, and runs use the rule-based repair
agent.

```bash
pip install -e ".[mcp]"
# Claude Code (OpenFOAM must be sourced in the server's shell to run cases)
claude mcp add cfdgen -- bash -c 'source /usr/share/openfoam/etc/bashrc && exec cfdgen-mcp'
```

Claude Desktop (`claude_desktop_config.json`) or Cursor (`.cursor/mcp.json`):

```json
{"mcpServers": {"cfdgen": {
  "command": "bash",
  "args": ["-c", "source /usr/share/openfoam/etc/bashrc && exec /path/to/.venv/bin/cfdgen-mcp"],
  "env": {"CFDGEN_MCP_WORKSPACE": "/home/me/cfdgen_cases"}}}}
```

| Tool | What it does |
|---|---|
| `analysis_schema` | The analysis format, with the supported solvers, geometries and turbulence models |
| `prepare_setup` | Sanitise an analysis without writing anything: corrections, what cannot be represented, physics checks |
| `describe_problem` | Let the server's own LLM write the analysis (needs that backend's key in the server's environment) |
| `generate_case` | Write the OpenFOAM case into the workspace |
| `start_run` / `run_status` / `stop_run` | Run it in the background with the repair agent; poll residuals, convergence trend and repairs |
| `review_case` | The result reviewer's verdict (trustworthy, questionable or unreliable) and its checks |
| `list_cases` | Cases in the workspace |

### Example session

The user asks the assistant: *"Water at 0.2 mm/s in a 2 m long, 60 cm high channel flows past a
diamond-shaped obstacle (a square turned 45 degrees, 10 cm across) and a cylinder of 5 cm radius
further downstream. Steady, laminar, Re = 20. Simulate it and tell me if the result can be trusted."* The assistant reads
`analysis_schema`, writes the analysis (geometry `shapes_2d`: a 45°-rotated square and a
circle), and calls the tools. The results below are what the server returned (shortened):

```text
prepare_setup   corrections: none · not_represented: none
                checks: Laminar regime (Re = 20) · Wall treatment (laminar) · 16,618 cells (2-D)
generate_case   diamond_re20: simpleFoam · shapes_2d · laminar · 22 files (incl. domain.geo)
start_run       run_id pjXllxqw3io · simpleFoam · steady · up to 1000 iterations
run_status      10 s   solving   iteration 375   converging: falling 0.28 decades / 100 iterations
run_status      20 s   solving   iteration 759   converged: all residuals below 1e-4
run_status      21 s   success   iteration 800   converged
review_case     trustworthy
                Convergence   pass  converged in 800 iterations (residual control met)
                Request       pass  inlet speed 0.0002 m/s and Re 20, as in the description
                Mass balance  pass  net flux 0.00 % of the inflow
                Fields        pass  finite and plausible (max |U| 0.000333 m/s)
```

The same tools also stop an assistant from overpromising. Asked for *"supersonic Mach 3 air
flow over a 15 degree wedge with rhoCentralFoam"*, `prepare_setup` corrects the inlet speed
to Mach 3 and returns, in `not_represented`:

```text
Solver: the description asks for rhoCentralFoam, which this tool does not generate; the case uses rhoSimpleFoam.
Compressibility: supersonic flow with shocks needs a density-based solver (such as rhoCentralFoam);
this tool's compressible solver, rhoSimpleFoam, is for subsonic and mildly transonic flow.
```

The server's instructions ask the assistant to read these back to the user before going on.

Cases are written only inside the workspace (`CFDGEN_MCP_WORKSPACE`, default
`~/cfdgen_cases`), under plain names (no folders or `..`). Existing cases are replaced only
with `overwrite=true`, and never while running. `python scripts/mcp_smoke.py <folder>` checks
the whole chain through a real MCP client.

---

## Running a generated case

```bash
source /usr/share/openfoam/etc/bashrc 2>/dev/null   # or your installation's etc/bashrc
cd my_case/
./Allrun                                  # writes log.blockMesh, log.<solver>, …
touch case.foam && paraview --no-mpi case.foam
./Allclean
```

- `Allrun` works without OpenFOAM's `RunFunctions`, which the Debian/Ubuntu package does not
  ship.
- With the Debian/Ubuntu `paraview` package, ParaView can hang silently at startup while
  initialising MPI; `--no-mpi` avoids it (or add `alias paraview='paraview --no-mpi'` to
  `~/.bashrc`).
- Upload or paste `log.<solver>` into the web app's **Log analyser** tab to plot its residuals
  and judge its convergence (useful for runs done elsewhere, e.g. on a cluster).

Command line:

```bash
cfdgen describe "Laminar flow past a 2-D cylinder at Re = 100" -o cylinder/ --run   # LLM
cfdgen generate examples/dam_break.json -o dambreak/ --run    # from an analysis JSON, no LLM
cfdgen check examples/backward_facing_step.json               # physics checks only
```

---

## Run-and-fix agent

[`app/agent.py`](../app/agent.py) runs a case. If it fails, it diagnoses the failure from the
OpenFOAM logs (missing entry, divergence, patch mismatch, syntax error, …), fixes it and
reruns, up to 3 times:

1. **Rules** for failures with a known remedy: a missing `…Final` or `pcorr` solver entry, a
   missing divergence scheme, divergence (stronger under-relaxation with α_p ≈ 1 − α_U and
   SIMPLEC off, pressure limits for compressible flow, or a smaller Courant number for
   transient runs). A rule is tried once per kind of failure (twice for divergence); if the
   failure persists, the LLM gets the next attempt.
2. **An LLM** for the rest: it gets the error, the end of the log and the relevant
   dictionaries, and returns one corrected file. Near-miss paths (`0/fvSchemes`) are mapped
   onto the files it was shown (`system/fvSchemes`).

**Safety rails** (tested in `tests_extended/test_agent.py`): the LLM may only rewrite existing
dictionaries in `system/`, `constant/` and `0/`, never `Allrun` or the mesh. Content with
code-execution directives (`#codeStream`, `#calc`, `coded…` conditions, `systemCall`) is
rejected, because OpenFOAM can compile and run C++ written in a dictionary. A "fix" that
changes `endTime` is rejected too. Every attempt is logged with a diff in `agent_report.md`.

**In the web app:** the page has four tabs: **Setup** (description, analysis, parameters,
physics checks, case download), **Run**, **Results** and **Log analyser**. In **Run**, choose a
quick check (about 60 iterations or 15 time steps) or a full run, the number of CPU cores (at most
those of the computer that runs the app; also used for the downloaded case), and whether the LLM
selected in the sidebar may fix what the rules cannot, then *Run case*. The run goes on in the
background and the live monitor refreshes every 1.5 s:

- status cards: trend (🟢 converging / stable, 🟡 stalled, 🔴 diverging), iteration or
  simulated time, progress to `endTime`, elapsed time and time left. A velocity component that is
  practically zero (the sideways one in a pipe) is left out of the trend: its residual is noise;
- the initial residual of every field on a log scale, with the 10⁻⁴ convergence line for
  steady runs; when the agent repairs a failed run, each restart is a red line labelled with
  the fix, and the attempts follow one another on the x axis;
- the maximum Courant number (transient runs) and the continuity error per step; for
  code_saturne, the inflow/outflow mass imbalance;
- the agent's messages, and a *Stop* button that ends the solver and its child processes.
- when a run ends at its last iteration, is stopped or reaches the time limit, *Continue the run* goes on from the
  last complete result for as many iterations (or seconds) as you choose, with the settings and cores of that run. The
  residuals and the flow pictures follow on, and the earlier log is kept as `log.<solver>.until_<time>`. A
  steady run that has met its residual targets can only be continued if its flow still drifts (see *Steady flow* in
  the [review](#result-review)); its targets are then lowered 100 times, or it would stop again at once.
- beside the residuals, the **flow** (OpenFOAM cases; a 3-D mesh is shown on a plane cut through its
  inlets and outlets, named under the picture): the latest result drawn cell by
  cell each time the solver writes one, as speed, cross-flow velocity (vortex shedding),
  pressure, temperature or water fraction (dam break). The fields of every write are kept as
  the run goes, since OpenFOAM purges old time directories, so after the run a slider replays
  it, and *Make an animation* turns it into a GIF to download (up to 60 frames spread over the
  run, one colour range for all; about 15 s to draw). code_saturne writes its fields only at the end, so it has no live flow view.

The trend comes from a straight-line fit of the log of the largest residual over the last
fifth of the steps (`app/live_run.py`, `assess`); a converging steady run also gets an
estimate of the iterations left to 10⁻⁴. When the run ends, **Results** shows the agent report
with diffs, the result review, the fields and a download of the case as run. Running
needs the app to be started from a terminal where OpenFOAM is sourced. code_saturne writes its
log every few steps (`listing_printing_frequency`) so the monitor can follow it; its
`residuals.csv` is only written at the end.

**Looking at the fields** (Results tab, OpenFOAM cases). Everything is read from the saved results, so
nothing has to be run again:

- choose the field (speed, velocity components, pressure, turbulence, temperature…) and the saved time;
- on a 3-D mesh, choose the plane: across x, y or z, and its position. It starts on the plane through the
  inlets and outlets. Slanted planes are not available;
- *Draw a profile* gives the values along a straight line between two points, as a curve and a CSV file
  (for a velocity, the file holds all its components). There is one point in each cell the line crosses,
  so its detail is that of the mesh: the value there is the cell's value corrected with its gradient. Where the line
  meets a wall or an opening, the boundary value is added; with wall functions, the speed therefore drops from the first
  cell to zero in one step. The line is solid on the picture where it is inside the mesh and dotted elsewhere; the
  curve is grey there. It goes across the plane shown until you type an end point; then it stays where you put
  it, and in another plane only the point where it goes through that plane is drawn.
- **Compare with measurements**, under the profile: load a table with a position and a value in each row (CSV or
  text; separated by commas, semicolons, tabs or spaces; decimal comma or point). The points are drawn on the curve.
  Choose the two columns, then say what 1 in the position column is in metres (0.001 for mm, the diameter for r/D),
  where position 0 is, and what to multiply the values by (the reference speed for U/U0). A unit in the
  name of the position column, such as `z [mm]`, is used by itself. The page gives the RMS, mean and largest difference, and
  a CSV file of the comparison. Points outside the mesh, or between a boundary and the middle of the first cell, are left out
  and counted. The app cannot check that the line is where the measurements were made.

On the laminar benchmarks below, 80 % of the way along, profiles drawn this way are within 0.1 % (channel) and
0.2 % (pipe) of the maximum speed of the exact parabola.

**From the command line:**

```bash
cfdgen generate examples/dam_break.json -o dambreak/ --fix gemini   # run, repair if needed
cfdgen fix my_case/ --backend gemini                                # repair an existing case
cfdgen fix my_case/                                                 # rules only, no LLM
```

**Fault-injection benchmark** ([`evals/faults.py`](../evals/faults.py)): 10 realistic faults,
mostly bugs this project actually had, are injected into working cases.

| Repair mode | Faults repaired |
|---|---:|
| Rules only | 6 / 10 |
| Rules + `qwen2.5:7b` (local) | 8 / 10 |
| **Rules + `gemini-3.1-flash-lite`** | **10 / 10** |

Per fault: [`docs/evaluation/agent_results.md`](evaluation/agent_results.md). qwen was at 7/10
before near-miss paths were mapped: it often had the right diagnosis but the wrong path.

```bash
python -m evals.faults --check                                 # each fault breaks its case
python -m evals.faults --mode rules
python -m evals.faults --mode both --backend gemini --model gemini-3.1-flash-lite
```

---

## Result review

A run that finishes without errors can still be wrong. [`app/review.py`](../app/review.py)
judges a case after it has run, from its results and the request saved with it
(`cfdgen_analysis.json`, written into every generated case):

| Check | How |
|---|---|
| Request | Inlet speed read from `0/U`, Re and Mach computed from it, against the speed (m/s, cm/s, mm/s, km/h, ft/s, mph or knots), Re or Mach stated in the description |
| Description | What the app said before the run that the case cannot represent (a body left out, a missing inlet, …): a warning, so such a result is at best "questionable" |
| Convergence | Steady: residual control met, or final residuals; transient: final Courant number |
| Steady flow | Steady runs that stop at `endTime`: the change of the velocity between the last two saved results; a warning above 1 % per 100 iterations. All steady runs, also those that met their residual targets: the change still to come if the run went on for as many iterations again, estimated from how fast the changes between the last three saved results die out or, where the flow swings while it settles, from how fast the residuals fell over the last third of the run; a warning above 5 % of the velocity, or of the temperature range in buoyant flow. Small residuals alone do not exclude a slow drift. The estimate needs three saved results; in nine test cases 9 in 10 were within a factor of about 2 of what came ([`drift.py`](../app/postprocess/drift.py)) |
| Mass balance | Net `phi` through the open boundaries, as a fraction of the inflow |
| Wall y⁺ | From the wall-adjacent cells as in OpenFOAM's `yPlus`: with k-based wall functions from k in the log layer and from the wall shear below it, otherwise from the wall shear; against the model's range. If the walls differ by more than a factor of 3, the value of each is given: the mean can hide a fine wall behind a coarse one |
| Wall heat | Closed cases with natural convection: the heat given by the warm walls and taken by the cold ones, with the average Nusselt number for the built-in cavity. A warning if they differ by more than 5 %, if their mean moved by more than 2 % over the last three saved results, or if the wall cells are thicker than a third of the layer that carries the heat ([`wall_heat.py`](../app/postprocess/wall_heat.py)). It can pass while *Steady flow* warns: the heat may have settled although the air still moves in the corners |
| Separation | A note, which does not change the verdict: steady k-ω SST with wall functions (mean y⁺ above 5) and backflow along at least 1 % of the area of the walls with a mean y⁺ above 5. On a smooth wall such a case can settle on a wrong answer that passes all other checks; a mesh with y⁺ about 1 tells. Backflow is judged against the fastest flow in front of each wall face ([`separation.py`](../app/postprocess/separation.py)) |
| Fields | NaN, velocities over 10× the inflow, negative k, alpha outside [0, 1] |

The verdict is *trustworthy* (all pass), *questionable* (a warning) or *unreliable* (a
failure). With `--backend`, an LLM receives the checks and key numbers and returns a verdict
(which can only be stricter) and a plain-language explanation. What to do next for each check that
does not pass comes from the app itself ([`next_steps.py`](../app/next_steps.py)), not from the LLM, so it
never changes the problem that was asked for. The report is saved to `review.md`.

```bash
cfdgen review my_case/                       # checks only
cfdgen review my_case/ --backend gemini      # plus the LLM's explanation
```

`--run` and `--fix` review the case automatically after it runs (`describe` uses its LLM for
the explanation). In the web app, the review appears in the **Results** tab, with a
button for the LLM's explanation.

Example of what it catches: a former example, Mach 0.5 flow past a square block, ran to
`endTime` without converging (pressure residual oscillating around 0.3), which the "it runs"
tests had never detected. The cause was physical: the block's wake sheds vortices, so the
flow has no steady solution. The example was replaced by Mach 0.5 flow over a backward-facing
step. The physics checks now warn about steady solvers behind bluff bodies, and the reviewer
names that cause when such a case does not converge.

---

## Validation

**Two codes:** `python -m validation.compare` solves the benchmarks the code_saturne backend
supports (laminar channel, cylinder at Re = 40) with code_saturne and measures them with the
same functions, reading its EnSight output through `app/postprocess/ensight.py`; results in
[`docs/validation/code_comparison.md`](validation/code_comparison.md).

[`validation/`](../validation) generates each benchmark through the same code path as the app,
runs it in OpenFOAM to convergence and compares it with reference data. Post-processing is
done in Python by [`app/postprocess`](../app/postprocess) because OpenFOAM's function objects
crash with an `IOstream "sha1"` error in the v1912 Debian build.

| Benchmark | Quantity | Reference | Error |
|---|---|---|---:|
| Plane Poiseuille flow, Re = 100 | centreline velocity, pressure gradient, profile | analytical | ≤ 0.14 % |
| Hagen–Poiseuille pipe (axisymmetric), Re = 100 | centreline velocity, pressure gradient, profile | analytical | ≤ 0.18 % |
| Natural convection cavity, Ra = 10⁵ | Nusselt number, u_max, v_max | de Vahl Davis (1983) | ≤ 0.33 % |
| Vortex shedding behind a cylinder, Re = 100 | Strouhal number | Williamson (1996) | +1.4 % |
| Turbulent backward-facing step, Re_H = 37 400 (k-ω SST) | reattachment length x_r / H | Driver & Seegmiller (1985) experiment | −5.6 % |

The cylinder's St is expected to be slightly high: symmetry planes 10 D from the cylinder
(5 % blockage) speed up the shedding compared with the unbounded reference. The step's 5.91 vs. the measured 6.26 is typical of RANS models, which predict
separation less precisely; refining the mesh from 23 600 to 42 100 cells changes it by only
1.3 %, so the deviation comes from the turbulence model, not the mesh. All four results
are identical on a laptop (6 cores) and on GitHub's CI runners (2 cores). Full report with
plots: [`docs/validation/results.md`](validation/results.md).

```bash
source /usr/share/openfoam/etc/bashrc
python -m validation.run          # ≈ 13 min on 6 cores; writes docs/validation/
```

---

## LLM evaluation

[`evals/`](../evals) scores how often a model turns a description into the *right* CFD setup:
solver, geometry, laminar vs RANS, steady vs transient, the Reynolds number actually simulated
(U·L/ν within 15 %) and the fluid. Each answer is scored raw and after the sanitiser, i.e. what
the app actually generates.

| Model | Held-out: raw | **Held-out: after sanitiser** | Dev set: after sanitiser | Time per answer |
|---|---:|---:|---:|---:|
| `gemini-3.1-flash-lite` (free cloud tier) | 100 % | **100 %** | 100 % | 3 s |
| `qwen2.5:7b` (local) | 40 % | **80 %** | 80 % | 65 s |
| `mistral` 7B (local) | 40 % | **60 %** | 70 % | 83 s |
| `llama3.1:8b` (local) | 20 % | **40 %** | 60 % | 65 s |

- The 20 **development** cases ([`evals/cases.json`](../evals/cases.json)) exposed systematic
  mistakes that the sanitiser now repairs: laminar flow at Re = 13 million, turbulence models at
  Re = 40, an incompressible solver at Mach 0.73, 0.82 m/s for "Mach 0.8", and the sanitiser
  itself breaking correct geometries when the solver was wrong.
- The 10 **held-out** cases ([`evals/cases_holdout.json`](../evals/cases_holdout.json)) were
  written after those rules and committed before any model saw them, so they give the unbiased
  numbers. The sanitiser was not changed after seeing them.
- Not fixed on purpose: local models misread dam-break descriptions (they used gravity as an
  inlet velocity). Catching that would need keyword rules fitted to the test sentences.

Per-case results: [`docs/evaluation/results.md`](evaluation/results.md).

```bash
python -m evals.run --backend ollama --model qwen2.5:7b      # answers are cached in evals/responses/
python -m evals.run --backend gemini --model gemini-3.1-flash-lite --delay 6
python -m evals.run --report                                 # re-score cached answers
```

---

## End-to-end benchmark

[`evals/e2e.py`](../evals/e2e.py) goes one step further than the LLM evaluation: each of the
30 descriptions is taken from the model's cached answer (no API call), sanitised, generated,
run with the rule-based repair agent and judged by the [result reviewer](#result-review).

```bash
python -m evals.e2e --jobs 6            # ~25 min on 6 cores; results in docs/evaluation/e2e_results.md
```

With Gemini's answers, **25 of 30 give a trustworthy result** (8 of 10 held-out). The first
run scored 12/30 and exposed problems no other test had found: free-surface and vortex-shedding
runs taking over an hour, a stated Rayleigh number being ignored, too coarse wall cells at high
Re, steady solvers chosen for flows behind bluff bodies (now switched to unsteady RANS), and
false alarms in the reviewer. The remaining 5 are genuine: wall cells too coarse around a
building and a block at Re 10⁶–10⁷ (the obstacle mesh is not refined towards the obstacle;
doing so at that Re needs ~mm cells and runs of hours), the same around the airfoil body, a
transonic airfoil (outside the tool's scope), and a natural-convection room that needs more
iterations.

---

## Robustness audit (FoamBench prompts)

[`evals/foambench.py`](../evals/foambench.py) feeds the 126 requests of
[FoamBench](https://github.com/NLR-Theseus/cfdllmbench) (CFDLLMBench, BSD-3-Clause), a published
benchmark for LLM agents that reproduce OpenFOAM tutorials, to the tool. Most of them need
physics this tool does not have, so the audit asks whether the tool is honest about its scope
rather than computing FoamBench's own score. Before the audit, 102 of the 108 out-of-scope
requests (supersonic shocks, combustion, shallow water, non-Newtonian fluids, 3-D geometries,
tutorial meshes) were built silently as a different problem. The scope checks it led to now
flag all of them, with no false alarm on the 38 in-scope descriptions of the other
evaluations; the 18 in-scope requests are all built as asked, and run end to end in OpenFOAM
(10 trustworthy; 8 questionable, all k-ε lid-driven cavities at Re ≈ 200 whose wall y⁺ is
too low for the k-ε model the request names). Full results:
[foambench_results.md](evaluation/foambench_results.md).

```bash
python -m evals.foambench --report        # cached answers, no API call
python -m evals.foambench --collect       # ask Gemini again (prompts downloaded from a pinned commit)
python -m evals.foambench --e2e           # run the in-scope requests in OpenFOAM
```

## Examples and gallery

Each file in [`examples/`](../examples) holds a description and the matching analysis, written by
hand in the LLM's output format, so cases can be generated without an API key
(`cfdgen generate examples/<name>.json`). [`scripts/make_gallery.py`](../scripts/make_gallery.py)
runs them in OpenFOAM and renders [`docs/gallery/`](gallery) cell by cell from the results.

---

## Testing

The default suite is kept small: the OpenFOAM runs plus one fast regression test per bug found.

```bash
pip install -r requirements-dev.txt
source /usr/share/openfoam/etc/bashrc
pytest                                  # core: 39 OpenFOAM cases + regression tests (~2 min)
pytest -m benchmark -v                  # validation against reference data (~12 min)
pytest tests_extended                   # generators, LLM, sanitiser, UI, CLI, agent, … (~25 s)
```

| Suite | What it covers |
|---|---|
| `tests/test_openfoam_integration.py` | 39 generated cases (incl. two on imported meshes, one a real SALOME export) meshed and run in OpenFOAM (skipped without OpenFOAM) |
| `tests/test_regressions.py` | One test per bug found by the OpenFOAM runs; no OpenFOAM needed |
| `tests/test_benchmarks.py` | Validation benchmarks within tolerance (opt-in) |
| `tests_extended/` | Template rendering, grading maths, sanitiser, LLM requests (mocked), headless Streamlit UI, CLI, post-processing reader, agent diagnosis and safety rails, evaluation scoring |

CI ([`.github/workflows/tests.yml`](../.github/workflows/tests.yml)) runs the core and extended
suites on Python 3.10 and 3.12; the OpenFOAM suite and the validation benchmarks run on Ubuntu
with the distribution's `openfoam` package, and the validation report is uploaded as an
artifact.

---

## Project structure

```
app/
├── main.py                 # Streamlit entry point (composes app/ui/*)
├── cli.py                  # cfdgen command-line interface
├── ui/                     # sidebar, problem input, analysis view, geometry drawing, parameter editor,
│                           # physics checks, case output, run / results tabs,
│                           # live monitor and log analyser
├── live_run.py             # background run (repair agent or code_saturne), live data, trend
├── mcp_server.py           # MCP server (cfdgen-mcp): tools for AI assistants
├── llm.py                  # Claude, Ollama and OpenAI-compatible backends (structured outputs)
├── schema.py               # JSON schema the LLM must follow
├── sanitize.py             # unit / range / regime / compatibility repair of the analysis
├── agent.py                # run-and-fix agent
├── review.py               # result reviewer (checks + LLM verdict)
├── saturne.py              # code_saturne backend (SALOME meshes)
├── mesh_import.py          # SALOME (.unv) mesh import and boundary-role mapping
├── heated_cavity.py        # natural convection: sizes, temperatures and hot side from the text
├── obstacle_words.py       # bodies in the flow the text names, against those the case has
├── ai_notes.py             # the AI's notes that hold for the final case; notes on what the text gave
├── run_request.py          # a steady flow or a simulated time asked for in the text
├── mesh_slice.py           # Imported slices around an axis: wedge patches
├── editor.py               # parameter-editor overrides → analysis
├── validation.py           # physics checks (Re, Ma, y+, CFL, resolution)
├── generators/             # one generator per solver + shared base (meshing maths)
├── postprocess/            # pure-Python OpenFOAM mesh/field reader + 2-D renderer
├── log_parser.py           # residual extraction from solver logs
├── stl_parser.py           # STL bounding box for snappyHexMesh background meshes
├── mesh_info.py            # the mesh the case will really have (tool, cells, domain)
└── geometry_view.py        # the geometry of the case, drawn to scale (Setup tab)
templates/
├── <solver>/               # 0/, constant/, system/ Jinja2 templates per solver
├── geometries/<name>/      # blockMeshDict per geometry
├── _macros/                # boundary-condition macros shared by all field files
└── _shared/                # Allrun/Allclean, decomposeParDict, snappyHexMesh, sampling
validation/                 # benchmark definitions + runner (python -m validation.run)
evals/                      # LLM evaluation (run.py) and agent fault benchmark (faults.py)
examples/                   # problem descriptions with their analyses
scripts/make_gallery.py     # runs the examples and renders docs/gallery/
scripts/make_sample_unv.py  # writes the sample mesh examples/meshes/l_duct.unv
scripts/salome_box_duct.py  # SALOME script that produced examples/meshes/box_duct_salome.unv
docs/                       # this guide, gallery, screenshots, validation and evaluation reports
tests/                      # core tests (fixtures.py: shared analyses)
tests_extended/             # extended tests, run manually
```

---

## Known limitations

- **OpenFOAM flavour.** Templates target ESI OpenFOAM (v1912+). OpenFOAM.org (v10+ uses
  `physicalProperties`, different solver names) is not supported.
- **Results are a starting point.** Meshes are coarse 2-D (one cell thick) or axisymmetric.
  For production use, check mesh independence and y⁺, and validate against reference data.
- **Turbulence modelling.** Laminar or RANS (`kEpsilon`, `kOmegaSST`, `SpalartAllmaras`) with
  wall functions; no LES/DES and no low-Re wall resolution. The channel, pipe, cylinder,
  rectangular obstacle (all four faces) and gmsh obstacle meshes size their wall cells for the
  wall-function target; at very high Re the other geometries' first cell can exceed y⁺ ≈ 300
  (the y⁺ check reports this; increase the mesh refinement: the factor in "Adjust Parameters" divides the
  cell sizes, but never makes the wall cells of a pipe or an obstacle smaller than the wall functions need). The thin wall cells limit the
  time step of transient runs (Courant ≤ 0.8 for time accuracy), so long transient RANS runs
  at high Re take hours on a laptop. (Allowing Courant 5 with PIMPLE outer passes was tried
  and reverted: the result reviewer rightly flags Co > 1 as poor time accuracy.)
- **Validation coverage.** Laminar steady and unsteady flow, natural convection and one
  turbulent (RANS) separated flow. No compressible or free-surface benchmark yet.
- **Boundary conditions.** Uniform inflow, zero-gradient / fixed-pressure outlets, no-slip
  (smooth or rough) walls. Turbulent inflow profiles and mapped BCs are not generated.
- **Airfoil geometry.** A rectangular-section body of the requested chord and thickness on a
  coarse far-field mesh, not a true NACA profile. Import a SALOME mesh or an STL for an exact
  shape.
- **Obstacles from a description (`shapes_2d`).** 2-D only, at most 8 obstacles, none touching
  the channel walls (a ramp or a step on a wall is not representable). For RANS, gmsh grows
  quad boundary-layer cells from the obstacles and channel walls (first cell for y⁺ ≈ 40,
  growth 1.2, fans at sharp corners).
- **Imported meshes.** UNV only (not MED), no free-surface cases, and no automatic y⁺/resolution
  estimate (checkMesh runs instead).
- **Developed inlets** assume a straight duct upstream: no swirl or skewed profile, and the same
  option for every inlet of the case.
- **Wall roughness** is one sand-grain height for all walls, with OpenFOAM's rough wall functions
  (not with code_saturne yet).
- **Radiation** is off in `buoyantSimpleFoam` (`radiationProperties` → `none`).
- **Plumes** are steady RANS: the time-averaged plume, not its puffing. RANS models make round
  plumes too narrow, with a centreline velocity and temperature above the self-similar
  correlations; k-ω SST (the default) less so than standard k-ε. On the default 80 × 200 mesh the far plume needs about 10 000
  iterations (15 000 are allowed). A transient buoyant solver is not generated: it needs
  millisecond time steps near the source.
- **Local LLMs** misread some descriptions (free-surface flows especially); use a cloud model
  or review the analysis.
