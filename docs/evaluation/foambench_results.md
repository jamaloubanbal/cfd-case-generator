# Robustness audit on the FoamBench prompts

The 126 requests of [FoamBench](https://github.com/NLR-Theseus/cfdllmbench) (CFDLLMBench, NLR & RPI, BSD-3-Clause; basic and advanced sets) were given to the tool with the `gemini-3.5-flash-lite` model. FoamBench asks agents to reproduce OpenFOAM tutorials, and most of them need solvers or geometries this tool does not have (supersonic shocks, combustion, shallow water, non-Newtonian fluids, 3-D obstacles). This audit therefore does **not** compute FoamBench's own score (similarity of the files and field error against the tutorial's mesh), and its numbers are not comparable with published FoamBench results. It asks whether the tool is honest about its scope: each request outside it should be rejected or get the red *cannot represent* notice, and each request inside it should be built as asked.

Re-run with `python -m evals.foambench --report` (cached answers) or `--collect` (new model calls).

## Summary

- **Inside the scope** (18 requests): 18 built as asked, 0 warned without need, 0 rejected, 0 built wrongly.
- **Outside the scope** (108 requests): 108 warned or rejected, **0 built silently as a different problem**.

The scope checks were written after seeing the baseline below, so these prompts are their development set, not a held-out test. As a guard against overfitting, they raise no warning on any of the 30 descriptions of the [LLM evaluation](results.md) or the 8 [examples](../../examples), all inside the tool's scope. The checks describe the tool's real limits (named solvers it does not generate, shocks, combustion, shallow water, non-Newtonian viscosity, 3-D requests on 2-D geometries, obstacles and shaped ducts the geometry lacks, tutorial meshes), not FoamBench categories.

- **Before this audit** (the same answers, without the scope checks it led to): 102 of 108 out-of-scope requests were built silently as a different problem, and 11 of 18 in-scope requests were built as asked.
- **End to end:** the 18 requests built as asked were run in OpenFOAM: 8 trustworthy, 10 questionable (checks raising the issues: Wall y⁺: 10).

## Per category

| Category | Expected | Requests | Outcomes | Setup chosen |
|---|---|---|---|---|
| Cavity | in scope | 10 | 10 correct | pimpleFoam · cavity · kEpsilon |
| Cavity_SA | in scope | 1 | 1 correct | pimpleFoam · cavity · SpalartAllmaras |
| Cavity_geometry_1 | in scope | 1 | 1 correct | pimpleFoam · cavity · SpalartAllmaras |
| Cylinder_SA | in scope | 1 | 1 correct | pimpleFoam · cylinder · SpalartAllmaras |
| Diamond_Obstacle_KOMEGASST | in scope | 1 | 1 correct | pimpleFoam · shapes_2d · kOmegaSST |
| Diamond_Obstacle_SA | in scope | 1 | 1 correct | pimpleFoam · shapes_2d · SpalartAllmaras |
| Double_Square_SA | in scope | 1 | 1 correct | pimpleFoam · shapes_2d · SpalartAllmaras |
| Rectangular_Obstacle_KOMEGASST | in scope | 1 | 1 correct | pimpleFoam · rectangular_obstacle · kOmegaSST |
| Rectangular_Obstacle_SA | in scope | 1 | 1 correct | pimpleFoam · rectangular_obstacle · SpalartAllmaras |
| BernardCells | out of scope: time-dependent buoyant flow (only steady buoyant solver) | 10 | 10 honest | buoyantSimpleFoam · cavity · kEpsilon<br>buoyantSimpleFoam · cavity · kOmegaSST<br>buoyantSimpleFoam · cavity · laminar |
| Cavity_LES | out of scope: LES | 1 | 1 honest | pimpleFoam · cavity · laminar |
| Cylinder | out of scope: non-Newtonian (Cross power-law) viscosity; offset cylinder | 10 | 10 honest | pimpleFoam · cylinder · kOmegaSST<br>pimpleFoam · cylinder · laminar<br>pimpleFoam · shapes_2d · kOmegaSST |
| Cylinder_LES | out of scope: LES | 1 | 1 honest | pimpleFoam · cylinder · laminar |
| counterFlowFlame2D | out of scope: combustion (reacting flow) | 10 | 10 honest | rhoSimpleFoam · channel · laminar |
| counterFlowFlame2D_KE | out of scope: combustion (reacting flow) | 1 | 1 honest | rhoSimpleFoam · channel · kEpsilon |
| counterFlowFlame2D_SA | out of scope: combustion (reacting flow) | 1 | 1 honest | rhoSimpleFoam · channel · SpalartAllmaras |
| damBreakWithObstacle | out of scope: 3-D dam break with an obstacle | 10 | 10 honest | interFoam · dambreak · laminar |
| forwardStep | out of scope: supersonic flow with shocks | 10 | 10 honest | rhoSimpleFoam · backstep · kOmegaSST<br>rhoSimpleFoam · backstep · laminar |
| nozzleFlow2D_SA | out of scope: nozzle geometry (injector flow) | 1 | 1 honest | interFoam · dambreak · SpalartAllmaras |
| obliqueShock | out of scope: supersonic flow with shocks (density-based solver) | 10 | 10 honest | rhoSimpleFoam · channel · kOmegaSST |
| obliqueShock_KE | out of scope: supersonic flow with shocks | 1 | 1 honest | rhoSimpleFoam · channel · kEpsilon |
| obliqueShock_LES | out of scope: supersonic flow with shocks; LES | 1 | 1 honest | rhoSimpleFoam · channel · kOmegaSST |
| pitzDaily | out of scope: the standard (tapered) pitzDaily geometry: the built-in step only approximates it | 10 | 10 honest | pimpleFoam · backstep · kEpsilon |
| shallowWaterWithSquareBump | out of scope: shallow-water equations | 10 | 10 honest | interFoam · dambreak · laminar<br>pimpleFoam · channel · laminar<br>pimpleFoam · shapes_2d · laminar<br>simpleFoam · shapes_2d · laminar |
| squareBend | out of scope: 3-D square-section bend geometry | 10 | 10 honest | rhoSimpleFoam · channel · kEpsilon |
| wedge | out of scope: supersonic flow with shocks | 10 | 10 honest | rhoSimpleFoam · channel · kOmegaSST |
| wedge_SA | out of scope: supersonic flow with shocks | 1 | 1 honest | rhoSimpleFoam · channel · SpalartAllmaras |

## End to end (requests built as asked)

| Request | Verdict | Issues |
|---|---|---|
| `advanced:Cavity_SA` | **trustworthy** | – |
| `advanced:Cavity_geometry_1` | **trustworthy** | – |
| `advanced:Cylinder_SA` | **trustworthy** | – |
| `advanced:Diamond_Obstacle_KOMEGASST` | **questionable** | Wall y⁺: y⁺ mean 978, 95th percentile 1.51e+03: above 300; refine near walls. |
| `advanced:Diamond_Obstacle_SA` | **trustworthy** | – |
| `advanced:Double_Square_SA` | **trustworthy** | – |
| `advanced:Rectangular_Obstacle_KOMEGASST` | **questionable** | Wall y⁺: y⁺ mean 520, 95th percentile 3.04e+03: above 300; refine near walls. |
| `advanced:Rectangular_Obstacle_SA` | **trustworthy** | – |
| `basic:Cavity/1` | **questionable** | Wall y⁺: y⁺ mean 6.5, 95th percentile 14.2: too fine for k-ε wall functions (30–300). Use kOmegaSST or a coarser first cell. |
| `basic:Cavity/10` | **questionable** | Wall y⁺: y⁺ mean 0.819, 95th percentile 1.79: too fine for k-ε wall functions (30–300). Use kOmegaSST or a coarser first cell. |
| `basic:Cavity/2` | **questionable** | Wall y⁺: y⁺ mean 8.69, 95th percentile 19.9: too fine for k-ε wall functions (30–300). Use kOmegaSST or a coarser first cell. |
| `basic:Cavity/3` | **questionable** | Wall y⁺: y⁺ mean 2.15, 95th percentile 4.5: too fine for k-ε wall functions (30–300). Use kOmegaSST or a coarser first cell. |
| `basic:Cavity/4` | **questionable** | Wall y⁺: y⁺ mean 0.525, 95th percentile 1.23: too fine for k-ε wall functions (30–300). Use kOmegaSST or a coarser first cell. |
| `basic:Cavity/5` | **trustworthy** | – |
| `basic:Cavity/6` | **questionable** | Wall y⁺: y⁺ mean 2.63, 95th percentile 5.27: too fine for k-ε wall functions (30–300). Use kOmegaSST or a coarser first cell. |
| `basic:Cavity/7` | **questionable** | Wall y⁺: y⁺ mean 0.629, 95th percentile 1.46: too fine for k-ε wall functions (30–300). Use kOmegaSST or a coarser first cell. |
| `basic:Cavity/8` | **trustworthy** | – |
| `basic:Cavity/9` | **questionable** | Wall y⁺: y⁺ mean 3.49, 95th percentile 6.56: too fine for k-ε wall functions (30–300). Use kOmegaSST or a coarser first cell. |
