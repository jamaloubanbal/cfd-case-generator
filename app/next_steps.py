"""
What to do next after a result review: one or two steps for each check that did not pass.

The app writes them itself.  A language model asked for suggestions gave some for results that had passed every
check, and told users to add an inlet to a closed cavity or to change its size.  These steps never change the
problem that was asked for, and name only what the app or the case files offer.
"""

from __future__ import annotations

MOST = 4
_BLUFF = ("cylinder", "rectangular_obstacle")


def next_steps(rev, analysis: dict, *, transient: bool = False, can_continue: bool = False, quick: bool = False,
               openfoam: bool = True) -> list[str]:
    """Steps for the checks of *rev* with a warning or a failure, the most important first; none if all passed.
    *quick*: the run was shortened on purpose, which explains all but a crash and a wrong request."""
    bad = {c.name: c for c in rev.checks if c.status in ("warn", "fail")}
    geometry, own_mesh = analysis.get("geometry_type"), analysis.get("geometry_type") == "imported_mesh"
    facts, steps = rev.facts, []

    if "Request" in bad:
        steps.append("Compare the inlet speed, the sizes and the fluid in the Setup tab with your description, correct them "
                     "and run again. The other checks judge a different flow from the one you asked for.")
    if "Description" in bad:
        steps.append("Change the description, or bring your own mesh, so that the case has what was left out (the red list in the "
                     "Setup tab says how), and run again. The numbers of this result belong to a different flow.")
    if "Mesh size" in bad:
        steps.append("Check the size of the mesh: the app reads its coordinates as metres. Export it again in metres if needed.")
    crashed = "Run" in bad or "Convergence" in bad and any(w in bad["Convergence"].message for w in ("no final 'End'", "NaN"))
    if crashed:
        return [*steps, "Read the end of the solver log for the reason."
                + (" If you did not stop the run yourself, run the case again in the app: its repair agent looks for the cause "
                   "and corrects the settings." if openfoam else "")]

    if quick:
        return [*steps, "This was a quick check. Choose \"Full run\" in the Run tab for a result that can be judged."]

    unsettled = "Steady flow" in bad or "Convergence" in bad
    heat = facts.get("wall_heat") or {}
    thick = "wall_cell_over_layer" in heat
    y_plus = (facts.get("y_plus") or {}).get("mean")
    other_model = "Wall y⁺" in bad and y_plus is not None and y_plus < 30            # k-ε on fine wall cells
    if other_model:
        steps.append("Choose the k-ω SST turbulence model (kOmegaSST in the Setup tab) and run again: it suits a mesh this "
                     "fine at the walls.")
    if transient:
        if "Time step" in bad or "Convergence" in bad:
            steps.append("Use shorter time steps" + (": lower maxCo or deltaT in system/controlDict" if openfoam else "")
                         + " and run again.")
    elif unsettled and geometry in _BLUFF:
        steps.append("Ask for a time-dependent flow in the description: behind this body the flow probably swings from side to "
                     "side, and more iterations would not settle it." if facts.get("solver") != "rhoSimpleFoam" else
                     "Use this result only as a rough idea: behind this body the flow probably swings from side to side, and the "
                     "app has no time-dependent solver for compressible flow.")
    elif thick or other_model:
        pass                                            # more iterations would only settle a result that has to be redone
    elif unsettled or "Wall heat" in bad:
        go_on = ("Continue the run for more iterations (\"Continue the run\" in the Run tab)" if can_continue
                 else "Run the case again with more iterations")
        steps.append(f"{go_on}, then look at the review again."
                     + ("" if heat and "Wall heat" not in bad else " If the residuals no longer fall, try a finer mesh."))
        still = (facts.get("estimated_change_to_come") or {}).get("temperature", 1.0) <= 0.05
        if heat and "Wall heat" not in bad and "Steady flow" in bad and still:
            steps.append("If the air never comes to rest, you can still use the heat through the walls, which has settled. "
                         "Do not rely on the speeds in the parts that keep moving.")

    if thick:
        steps.append("Make the cells at the heated walls thinner in your meshing program and load the mesh again." if own_mesh else
                     "Leave the number of cells out of the description: the app then makes thin cells at the walls.")
    if "Wall y⁺" in bad and y_plus is not None and not other_model:
        steps.append("Make the cells at the walls thinner in your meshing program and load the mesh again." if own_mesh else
                     "Raise the mesh refinement factor in the Setup tab and run again: the cells at the walls are too thick.")
    if "Mass balance" in bad and not unsettled:
        steps.append("Repeat the case with a finer mesh and see whether as much flows out as in.")
    if "Fields" in bad:
        steps.append("Look for the extreme values in the Results tab. Check the units of the speeds and sizes in the Setup tab; "
                     "if they are right, try a finer mesh there.")
    return steps[:MOST]
