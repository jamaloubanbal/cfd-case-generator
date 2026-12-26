"""A description that asks for an inlet or outlet the geometry does not have must be told so."""

import json
from pathlib import Path

import pytest

from app.sanitize import _extra_openings, sanitize_analysis

STEP = json.loads((Path(__file__).parent.parent / "examples" / "backward_facing_step.json").read_text())


def _flags(geometry, text, n_inlets=1):
    bcs = [{"patch_name": f"inlet{i + 1}"} for i in range(n_inlets)]
    return _extra_openings({"geometry_type": geometry, "boundary_conditions": bcs}, text)


@pytest.mark.parametrize("extra", [[], ["bottom"], ["inlet2"]])     # whatever the model answered
def test_a_second_inlet_on_the_step_is_reported(extra):
    a = json.loads(json.dumps(STEP["analysis"]))
    a["boundary_conditions"] += [{"patch_name": n, "type": "fixedValue", "values": {"U": [0, 10, 0]}} for n in extra]
    text = STEP["description"] + " The bottom of the geometry is also an inlet of air flow at 10 m/s"
    out, _ = sanitize_analysis(a, text)
    assert [u for u in out["unsupported"] if u.startswith("**Extra inlet:**")]
    out, _ = sanitize_analysis(a, STEP["description"])
    assert not out["unsupported"]


@pytest.mark.parametrize("geometry, text, n", [
    ("channel", "There are two inlets, one at the top.", 1), ("backstep", "The floor is an inlet too.", 1),
    ("channel", "Add another air inlet on the lower wall.", 1), ("shapes_2d", "with a second inlet at the top", 1),
    ("channel", "Air enters from the left at 10 m/s and from below at 5 m/s.", 2),
    ("t_junction", "a mixer with three inlets", 2), ("t_junction", "one inlet and two outlets", 1),
    ("backstep", "The top is also an outlet.", 1),
])
def test_extra_openings_are_reported(geometry, text, n):
    assert _flags(geometry, text, n)


@pytest.mark.parametrize("geometry, text, n", [
    ("channel", "Also set an inlet temperature of 300 K.", 1), ("channel", "a second inlet velocity of 5 m/s", 1),
    ("channel", "Vertical channel, inlet at the bottom and outlet at the top.", 1),
    ("channel", "both inlet and outlet are 5 cm high", 1), ("channel", "The channel is 1 m long.", 2),
    ("t_junction", "two inlets, water enters from the side branch", 2),
    ("shapes_2d", "a cylinder centred 20 cm from the inlet and 5 cm above the bottom wall", 2),
    ("backstep", "a step 0.4 m downstream of the inlet on the bottom wall", 2),
    ("plume", "hot air is blown from a vent in the floor", 1), ("imported_mesh", "two inlets and two outlets", 2),
])
def test_ordinary_descriptions_are_not(geometry, text, n):
    assert not _flags(geometry, text, n)
