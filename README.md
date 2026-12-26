# CFD Case Generator

[![tests](../../actions/workflows/tests.yml/badge.svg)](../../actions/workflows/tests.yml)
[![Try it live](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://cfd-case-generator.streamlit.app/)

Describe a fluid-dynamics problem in plain English and get a complete, **ready-to-run
OpenFOAM case**. An LLM interprets the description; tested code turns it into the mesh,
boundary conditions, physics models and run scripts. The cases are **run, validated against
reference data and repaired automatically when they fail**.

**[Try it live](https://cfd-case-generator.streamlit.app/)** (free online demo: a free
[Gemini API key](https://aistudio.google.com/apikey) is enough; small 2-D cases run in a minute
or two on the shared server, larger ones are better run locally).

<p align="center">
  <img src="docs/screenshots/demo.gif" alt="Web app demo: a description of water flowing past a diamond and a cylinder is analysed, drawn to scale, generated, run live in OpenFOAM and reviewed as trustworthy" width="900"><br>
  <em>"Water at 5 mm/s in a 50 cm long channel flows past a 2 cm diamond and a 2 cm cylinder… Re = 100"
  → geometry drawn to scale, analysis, mesh and physics checks → OpenFOAM run, watched live → automatic review:
  <b>trustworthy</b> (the run took 5 min 4 s; it is sped up about 25 times here)</em>
</p>

## Results at a glance

| | |
|---|---|
| **Accuracy of the generated cases** | 6 benchmarks against analytical solutions and experiments: laminar flow, heat transfer and vortex shedding within **1.5 %**, the recirculation behind a cylinder at Re = 40 within **6.3 %** of the literature mean, turbulent separation (backward-facing step) within **6 %** — [report](docs/validation/results.md) |
| **Two CFD codes** | the same benchmark generated for OpenFOAM and code_saturne: laminar channel flow agrees to **0.03 %** and the vortex-shedding frequency at Re = 100 to **0.06 %** between the codes; the steady wake at Re = 40 still differs (open) — [comparison](docs/validation/code_comparison.md) |
| **LLM understanding, unseen descriptions** | free Gemini model: **100 %** fully correct setups; local 7B model: 40 % raw → **80 %** with the sanitiser — [evaluation](docs/evaluation/results.md) |
| **Description → judged result** | 30 descriptions run end to end with no human in the loop (Gemini answers, rule-based repairs, result reviewer): **25 trustworthy**, 8 of 10 on unseen descriptions — [benchmark](docs/evaluation/e2e_results.md) |
| **Honest about its scope** | on the 126 requests of the published FoamBench benchmark, most needing physics this tool does not have: before, **102 of 108** out-of-scope requests were silently built as a different problem; now **all 108** are flagged, with no false alarm on 38 in-scope descriptions; the 18 in-scope requests are built as asked — [audit](docs/evaluation/foambench_results.md) |
| **Run-and-fix agent** | 10 injected faults: rules alone repair **6**, rules + Gemini repair **10** — [benchmark](docs/evaluation/agent_results.md) |
| **Tested in OpenFOAM** | 44 generated cases (5 solvers, 12 geometries, 4 flow models, rough walls, plus imported meshes including a real SALOME export) meshed and run in CI on every push |

## What it does

- **Understands the problem.** Claude, free cloud models (Gemini, Groq) or local models
  (Ollama) choose solver, fluid, boundary conditions, flow model and geometry, constrained by a
  JSON schema. A **sanitiser** then fixes what models get wrong (units, Reynolds and Mach
  regimes, solver/geometry conflicts, domain sizes and cell counts written in the description)
  and shows every correction. When the description asks for something the generator cannot
  represent, it says so in red before anything runs.
- **Generates complete OpenFOAM cases:** 5 solvers (steady/transient incompressible,
  compressible, natural convection and plumes, free surface), 11 meshed geometries plus STL import
  and **channels with obstacles described in words** (diamonds, several bodies, polygons; meshed
  with gmsh from a checked spec, no LLM-written code),
  laminar or RANS, serial or parallel runs. Among them: lid-driven cavities, flat-plate boundary
  layers with a free-stream far field, axisymmetric buoyant plumes (with Sutherland's viscosity
  law when asked), and **rough walls**: "a commercial steel pipe" or "roughness 0.5 mm" sets
  sand-grain roughness for rough wall functions. Wall cells are sized so that wall functions
  see their intended y⁺ (or kept above the roughness). Inlets are uniform or **fully developed**
  ("a fully developed profile at the inlet").
- **Uses your own geometry:** import a mesh made in **SALOME** (.unv). Its boundary groups,
  even with names like *Entrée* or *Paroi*, are mapped to inlet/outlet/wall roles by the LLM.
  You can correct the mapping, and inlet velocities follow each inlet's actual orientation.
- **Checks the physics before running:** Reynolds and Mach regime, y⁺, Courant number, mesh
  resolution.
- **Runs and repairs:** a run-and-fix agent diagnoses failures from the OpenFOAM logs and
  repairs them, with rule-based fixes first and an LLM for the rest. It works from the command
  line, or from the web app's **Run** tab. Strict safety rails apply: no code execution and
  no edits to run scripts.
- **Live convergence monitor:** while a case runs (OpenFOAM or code_saturne), the web app
  plots the residuals every 1.5 s, says whether they are converging, stalled or diverging,
  estimates the time left, plots the Courant number, the continuity error or the mass
  imbalance, and marks each restart of the repair agent with the fix it applied. Beside it,
  the flow field (a plane cut in 3-D) is redrawn at each write and can be replayed afterwards. A run
  can be stopped from the page, and a page reload reconnects to it (the run's link stays valid
  for 12 hours). The same charts analyse any uploaded solver log.
- **Two CFD codes:** besides OpenFOAM, a SALOME mesh can be solved with EDF's
  **code_saturne** (`--code code_saturne`, steady or time-dependent): the same analysis becomes a code_saturne study,
  whose `setup.xml` is written through code_saturne's own model layer, then run and judged.
- **Judges the result:** after a run, a result reviewer checks that the simulation matches the
  request (speed, Re, Mach), converged, conserves mass, has a suitable wall y⁺ and sane fields,
  and gives a verdict (trustworthy, questionable or unreliable). It says what to do
  next where a check does not pass, and an LLM can explain the verdict. `cfdgen review case/ --backend gemini`
- **Works from AI assistants:** an [MCP](https://modelcontextprotocol.io) server lets Claude,
  Cursor or any MCP client write the setup, generate, run and review cases. The assistant
  gets no shortcut: its setup goes through the same sanitiser, and runs use the rule-based
  repair agent inside one workspace folder.
- **Proves the results:** validation benchmarks, an LLM evaluation with a held-out set, and a
  fault-injection benchmark, all reproducible from the repo.

## Gallery

Each image comes from a case generated from the quoted description, run in OpenFOAM and drawn
cell by cell from the results ([inputs](examples), [script](scripts/make_gallery.py)).

<p align="center">
  <img src="docs/gallery/cylinder_vortex_shedding.gif" alt="Von Kármán vortex street behind a cylinder, generated and run by this project" width="760"><br>
  <em>"Laminar flow of water past a 2 cm circular cylinder at 7.5 mm/s (Re = 150). I want to see
  the von Kármán vortex street…" → pimpleFoam case with an O-grid mesh, run with <code>./Allrun</code></em>
</p>

| | |
|:-:|:-:|
| <img src="docs/gallery/dam_break.gif" width="420"><br>**Dam break**, interFoam (VOF)<br><sub>"A column of water 0.36 m wide and 0.3 m high collapses under gravity into a dry tank…"</sub> | <img src="docs/gallery/backward_facing_step.png" width="420"><br>**Backward-facing step**, simpleFoam + k-ω SST<br><sub>"Turbulent air flow at 10 m/s over a backward-facing step 10 cm high…"; black line: edge of the recirculation zone</sub> |
| <img src="docs/gallery/compressible_backstep.png" width="420"><br>**Mach 0.5 flow over a step**, rhoSimpleFoam + k-ω SST<br><sub>"Compressible air flow at 170 m/s (Mach 0.5)… over a backward-facing step"; converged, judged trustworthy by the result reviewer</sub> | <img src="docs/gallery/t_junction_mixing.png" width="420"><br>**T-junction**, simpleFoam + k-ε<br><sub>"Water at 0.5 m/s… meets a side branch"; the merged stream doubles in speed</sub> |

<p align="center"><img src="docs/gallery/hot_air_plume.png" alt="Temperature of a hot-air plume rising from a vent" width="620"><br>
<b>Hot-air plume</b>, buoyantSimpleFoam + k-ω SST, axisymmetric wedge<br>
<sub>"A hot air plume: air at 500 K rises from a round vent of 4 cm radius at 0.5 m/s into still air at 293 K…
Air viscosity follows Sutherland's law"</sub></p>

<p align="center"><img src="docs/gallery/obstacles_diamond_cylinder.gif" alt="Vortex streets behind a diamond and a cylinder in a channel" width="760"><br>
<b>Obstacles described in words</b>, pimpleFoam (laminar), geometry meshed with gmsh<br>
<sub>"Water at 5 mm/s in a 50 cm long, 16 cm high channel flows past a diamond-shaped obstacle (a
square turned 45 degrees, 2 cm across from corner to corner) and, further downstream and lower,
a 2 cm cylinder… Re = 100"; the diamond's vortex street hits the cylinder, which sheds its own</sub></p>

<p align="center"><img src="docs/validation/cylinder_re100.png" alt="Vortex shedding frequency compared with Williamson (1996)" width="900"><br>
<sub>Validation: vortex-shedding frequency of a generated cylinder case vs. Williamson's experimental correlation (+1.4 %)</sub></p>

## The web app

Four tabs: **Setup** (describe the problem, check the AI's analysis), **Run** (live monitor),
**Results** (automatic review) and **Log analyser** (residuals of any OpenFOAM log).

<p align="center"><img src="docs/screenshots/ui_run_live.png" alt="Run tab: live status, residuals and flow field of a cylinder case while it runs" width="900"><br>
<sub>Run tab during a cylinder run at Re = 200: status, progress and time left, residuals, Courant number
and continuity error, and the flow field, all updated live as the solver writes</sub></p>

<p align="center"><img src="docs/screenshots/ui_dam_break_export.gif" alt="Water fraction of a dam break, exported as an animation from the Run tab" width="600"><br>
<sub>Dam break (interFoam): the water fraction exported from the Run tab with one click (“Make an animation”)</sub></p>

<details>
<summary><b>More screenshots</b>: setup and analysis, result review, code_saturne</summary>
<p align="center">
  <img src="docs/screenshots/ui_setup_description.png" alt="Setup tab: plain-English problem description, the AI model status and the geometry drawn to scale" width="900"><br>
  <sub>Setup: the description, the chosen CFD code and AI model, and the geometry of the case
  drawn to scale</sub><br><br>
  <img src="docs/screenshots/ui_setup_analysis.png" alt="The AI's analysis, the mesh the case will have, automatic corrections and assumptions" width="900"><br>
  <sub>The analysis: the description asked for a steady run, but Re = 200 sheds vortices, so the
  checks switch to the transient pimpleFoam and say why</sub><br><br>
  <img src="docs/screenshots/ui_results.png" alt="Results tab: result review checks and velocity field" width="900"><br>
  <sub>Results: the reviewer's checks (time step, convergence, request, mass balance, fields) and the final field</sub><br><br>
  <img src="docs/screenshots/ui_code_saturne.png" alt="The same cylinder case running live in code_saturne" width="900"><br>
  <sub>The same case run with code_saturne, monitored live from its solver log</sub>
</p>
</details>

## Quick start

**With Docker** (OpenFOAM included, nothing else to install):

```bash
git clone <this repo> && cd cfd-case-generator
docker build -t cfd-case-generator .
docker run --rm -p 8501:8501 -e GEMINI_API_KEY="…" cfd-case-generator   # → http://localhost:8501
```

The key is optional: you can also paste one in the sidebar. To put the app online, see
[Deploying](docs/DEPLOY.md).

**Without Docker:**

```bash
git clone <this repo> && cd cfd-case-generator
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .

streamlit run app/main.py                       # web app at http://localhost:8501
```

Command line, with [OpenFOAM](https://www.openfoam.com) v1912+ sourced to run cases:

```bash
export GEMINI_API_KEY="…"                       # free key: aistudio.google.com/apikey
cfdgen describe "Laminar flow past a cylinder at Re = 100" -o cylinder/ --backend gemini --fix gemini
cfdgen generate examples/dam_break.json -o dambreak/ --run      # no LLM or key needed
```

No key at all? Use a local model with `--backend ollama` (see [LLM backends](docs/GUIDE.md#llm-backends)).

**From an AI assistant (MCP):** `pip install -e ".[mcp]"`, then register `cfdgen-mcp` with
Claude Code, Claude Desktop or Cursor, and the assistant can set up, run and judge cases
itself, through the same sanitiser, repair agent and reviewer
([details](docs/GUIDE.md#use-it-from-an-ai-assistant-mcp)):

```bash
claude mcp add cfdgen -- bash -c 'source /usr/share/openfoam/etc/bashrc && exec cfdgen-mcp'
```

Asked to simulate *"water at 0.2 mm/s past a 10 cm diamond and a 10 cm cylinder in a channel, steady, laminar,
Re = 20"*, an assistant chains the tools in about 30 s ([full session](docs/GUIDE.md#example-session)):

```text
prepare_setup → no corrections, nothing unrepresentable · generate_case → simpleFoam, shapes_2d (gmsh)
start_run / run_status → converged in 800 iterations · review_case → trustworthy (Re 20 as asked, mass 0.00 %)
```

## How it works

```mermaid
flowchart LR
    A[Problem description] --> B[LLM analysis<br/>JSON-schema constrained]
    B --> C[Sanitiser<br/>units, ranges, regimes]
    C --> D[Parameter editor<br/>+ physics checks]
    D --> E[Case generator<br/>Jinja2 templates]
    E --> F[Run<br/>+ repair agent]
    F --> G[Result review<br/>checks + LLM verdict]
```

## Documentation

- **[Guide](docs/GUIDE.md):** supported cases, how it works in detail, LLM backends, running
  cases, the agent and its safety rails, testing, project structure, known limitations
- **[Deploying](docs/DEPLOY.md):** Docker image, an online demo on Streamlit Community Cloud (free) or Hugging Face Spaces
- **[Validation report](docs/validation/results.md):** benchmarks with plots
- **[LLM evaluation](docs/evaluation/results.md):** per-model and per-case results, dev and held-out sets
- **[End-to-end benchmark](docs/evaluation/e2e_results.md):** every description generated, run and judged
- **[Agent benchmark](docs/evaluation/agent_results.md):** fault-by-fault repair results
- **[Robustness audit](docs/evaluation/foambench_results.md):** the FoamBench requests, in and out of scope

## License

[MIT](LICENSE)
