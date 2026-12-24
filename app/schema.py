"""
JSON schema for the LLM's CFD analysis.

The same schema is sent to both backends so the model is *constrained* to
produce a valid object instead of being asked nicely:

* Claude — ``output_config={"format": {"type": "json_schema", "schema": ...}}``, in the
  form of :func:`compact` because of a limit on nullable fields
* Ollama — ``"format": <schema>`` (structured outputs, Ollama ≥ 0.5)

Structured outputs do not support numeric bounds (``minimum``/``maximum``), so
physical plausibility is enforced afterwards by :mod:`app.sanitize`.
"""

from __future__ import annotations

SOLVERS: tuple[str, ...] = (
    "simpleFoam", "pimpleFoam", "buoyantSimpleFoam", "interFoam", "rhoSimpleFoam",
)
TURB_MODELS: tuple[str, ...] = ("laminar", "kEpsilon", "kOmegaSST", "SpalartAllmaras")
GEOMETRIES: tuple[str, ...] = (
    "channel", "cavity", "t_junction", "rectangular_obstacle", "backstep",
    "dambreak", "cylinder", "pipe", "airfoil", "plume", "flat_plate", "shapes_2d",
)

GEOMETRY_PARAM_KEYS: tuple[str, ...] = (
    "channel_length", "channel_height",
    "branch_width", "branch_height",
    "obstacle_width", "obstacle_height",
    "step_height", "step_x",
    "cylinder_radius", "cx", "cy",
    "pipe_radius", "pipe_length",
    "chord", "thickness", "r_far", "wake_length",
    "source_radius",
    "x_water", "y_water",
)

_NUM = {"type": "number"}
_NULLABLE_NUM = {"anyOf": [{"type": "number"}, {"type": "null"}]}
_STR = {"type": "string"}

from app.shapes import SPEC_SCHEMA as SHAPES_SPEC_SCHEMA  # noqa: E402


def _obj(properties: dict) -> dict:
    """Strict object: every property required, no extras (structured-output rule)."""
    return {
        "type": "object",
        "properties": properties,
        "required": list(properties),
        "additionalProperties": False,
    }


ANALYSIS_SCHEMA: dict = _obj({
    "solver": {"type": "string", "enum": list(SOLVERS)},
    "solver_justification": _STR,
    "fluid": _obj({
        "name": _STR,
        "nu": _NUM,
        "rho": _NUM,
    }),
    "boundary_conditions": {
        "type": "array",
        "items": _obj({
            "patch_name": _STR,
            "type": _STR,
            # Only the fields the generators consume; null when not applicable.
            "values": _obj({
                "U": {"anyOf": [{"type": "array", "items": _NUM}, {"type": "null"}]},
                "p": _NULLABLE_NUM,
                "T": _NULLABLE_NUM,
                "alpha.water": _NULLABLE_NUM,
            }),
        }),
    },
    "numerical_schemes": _obj({
        "ddtSchemes": _STR,
        "gradSchemes": _STR,
        "divSchemes": _STR,
        "laplacianSchemes": _STR,
        "interpolationSchemes": _STR,
        "snGradSchemes": _STR,
        "justification": _STR,
    }),
    "Re": _NULLABLE_NUM,
    "is_transient": {"type": "boolean"},
    "suggested_mesh": _obj({
        "type": {"type": "string", "enum": ["blockMesh", "snappyHexMesh"]},
        "approximate_cell_count": {"type": "integer"},
        "domain_description": _STR,
    }),
    "characteristic_length": _NUM,
    "characteristic_velocity": _NUM,
    "Ma": _NULLABLE_NUM,
    "T_ref": _NULLABLE_NUM,
    "p_ref": _NULLABLE_NUM,
    "wall_roughness": _NULLABLE_NUM,
    "turb_model": {"type": "string", "enum": list(TURB_MODELS)},
    "geometry_type": {"type": "string", "enum": list(GEOMETRIES)},
    "geometry_params": _obj({k: _NULLABLE_NUM for k in GEOMETRY_PARAM_KEYS}),
    "shapes": {"anyOf": [SHAPES_SPEC_SCHEMA, {"type": "null"}]},     # geometry "shapes_2d" only
    "warnings": {"type": "array", "items": _STR},
})


# ── The same schema for Claude ───────────────────────────────────────────────
#
# Claude models up to 5.5 accept at most 16 fields with alternatives (such as "number or null") in one
# request; the analysis has twice as many.  compact() rewrites a schema without any: the numbers that may be
# unknown become one list of name/value pairs, and a list or object that may be null becomes a list that may
# be empty.  expand() turns the answer back into the original form.

MAX_ALTERNATIVES = 16
_KNOWN = "known_numbers"
COMPACT_NOTE = f"""

Output format: where the instructions above say null, the schema has no null. Put each optional number in the
"{_KNOWN}" list of its object, as its name and its value, and leave out the names that are unknown, not stated or not
applicable. For an optional list or object give an empty list; an optional object that applies is a list of one."""


def alternatives(schema) -> int:
    """How many fields of *schema* have alternatives (``anyOf`` or a list of types)."""
    if isinstance(schema, dict):
        return (("anyOf" in schema or isinstance(schema.get("type"), list))
                + sum(alternatives(v) for v in schema.values()))
    return sum(alternatives(v) for v in schema) if isinstance(schema, list) else 0


def _or_null(schema: dict) -> dict | None:
    """The schema X of "X or null", else None."""
    options = schema.get("anyOf") or []
    rest = [o for o in options if o != {"type": "null"}]
    return rest[0] if len(options) == 2 and len(rest) == 1 else None


def compact(schema: dict) -> dict:
    if schema.get("type") == "array":
        return {**schema, "items": compact(schema["items"])}
    if schema.get("type") != "object":
        return schema
    properties, numbers = {}, []
    for name, sub in schema["properties"].items():
        inner = _or_null(sub)
        if inner is None:
            properties[name] = compact(sub)
        elif inner == _NUM:
            numbers.append(name)
        elif inner["type"] == "array":
            properties[name] = compact(inner)
        else:
            properties[name] = {"type": "array", "items": compact(inner)}
    if numbers:
        properties[_KNOWN] = {"type": "array", "items": _obj({"name": {"type": "string", "enum": numbers}, "value": _NUM})}
    return _obj(properties)


def expand(answer, schema: dict):
    """*answer*, given in the form of ``compact(schema)``, in the form of *schema*."""
    if schema.get("type") == "array" and isinstance(answer, list):
        return [expand(x, schema["items"]) for x in answer]
    if schema.get("type") != "object" or not isinstance(answer, dict):
        return answer
    # the capitals of an enum value are not guaranteed
    known = {str(p.get("name")).lower(): p.get("value") for p in answer.get(_KNOWN) or [] if isinstance(p, dict)}
    out = {}
    for name, sub in schema["properties"].items():
        inner = _or_null(sub)
        if inner is None:
            if name in answer:
                out[name] = expand(answer[name], sub)
        elif inner == _NUM:
            out[name] = known.get(name.lower())
        elif inner["type"] == "array":
            out[name] = expand(answer.get(name), inner) or None
        else:
            out[name] = expand((answer.get(name) or [None])[0], inner)
    return out
