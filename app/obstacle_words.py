"""Bodies in the flow that the description names, against those the case has."""

from __future__ import annotations

import re

_COUNT = {"a": 1, "an": 1, "one": 1, "the": 1, "single": 1, "two": 2, "both": 2, "three": 3, "four": 4, "five": 5, "six": 6,
          "several": 2, "multiple": 2, "many": 2}
_ROUND = r"cylinders?"
_ANGULAR = r"diamonds?|rhombus(?:es)?|triangles?|triangular (?:cylinder|prism|body|bar|obstacle)s?|wedge[- ]shaped (?:body|bar|obstacle)s?|hexagons?|pentagons?|trapezoids?|ellips(?:e|es|oids?)"
_SQUARE = r"(?:square|rectangular) (?:cylinder|prism|rod|bar|pillar|column|body)s?|cubes?"
_BLOCK = r"pillars?|rods?|fins?|ribs?|baffles?|buildings?|houses?|towers?|fences?"
_OTHER = r"spheres?|balls?|cars?|trucks?|vehicles?|bridges?"
_BODY = re.compile(rf"\b(?P<square>{_SQUARE})\b|\b(?P<angular>{_ANGULAR})\b|\b(?P<round>{_ROUND})\b|"
                   rf"(?<=\baround )(?:an? |the |two |three )?(?:(?P<block1>{_BLOCK})|(?P<other1>{_OTHER}))\b|"
                   rf"(?<=\bpast )(?:an? |the |two |three )?(?:(?P<block2>{_BLOCK})|(?P<other2>{_OTHER}))\b", re.I)
_BEFORE = re.compile(r"(?<![\d.,])\b(?P<n>\d(?!\s*(?:[a-zµμ]{1,2}\b|inch|met|[.,\d%°]))|" + "|".join(_COUNT) + r")\b(?:[\s-]+(?!and\b|or\b)[\w-]+){0,3}[\s-]*$", re.I)
# the flow is in it, between its walls, or it is no body in the flow
_NOT_IN_THE_FLOW = re.compile(r"\b(?:inside|within|through|in|between)\s+(?:an?|the|two|this)\s+(?:[\w-]+\s+){0,3}$", re.I)
_NOT_A_BODY = re.compile(r"^\s+(?:wall|head|pressure|liner|bore|block|shape of the (?:pipe|duct|channel))s?\b", re.I)


def named(description: str | None) -> list[tuple[str, str, int]]:
    """(words, kind, how many) of the bodies named, each once."""
    text, out = description or "", {}
    for m in _BODY.finditer(text):
        kind = m.lastgroup.rstrip("12")
        words = m.group(m.lastgroup)
        if _NOT_A_BODY.search(text[m.end():]) or kind == "round" and _NOT_IN_THE_FLOW.search(text[:m.start()]):
            continue
        n = _BEFORE.search(text[max(0, m.start() - 40):m.start()])
        n = (int(n["n"]) if n["n"].isdigit() else _COUNT[n["n"].lower()]) if n else 1
        if words.lower().endswith("s") and not words.lower().endswith("rhombus"):
            n = max(n, 2)
        single = words.lower().rstrip("s")
        if re.search(r"\b(?:another|(?:a |the )second)\s+(?:[\w-]+\s+)?$", text[:m.start()], re.I) and single in out:
            n = out[single][2] + 1
        out[single] = (words, kind, max(n, out.get(single, ("", "", 0))[2]))
    return list(out.values())


def missing(analysis: dict, description: str | None) -> str | None:
    """A sentence on the bodies the case leaves out; None when it has them all."""
    bodies, geometry = named(description), analysis.get("geometry_type")
    if not bodies:
        return None
    if geometry == "shapes_2d":
        has, asked = len((analysis.get("shapes") or {}).get("obstacles") or []), sum(n for *_, n in bodies)
        if has >= max(n for *_, n in bodies) and has >= len(bodies):
            return None
        case = f"has {has} obstacle{'s' if has != 1 else ''}"
    else:
        fits = {"cylinder": ("round",), "rectangular_obstacle": ("square", "block")}.get(geometry, ())
        if fits and len(bodies) == 1 and bodies[0][1] in fits and bodies[0][2] == 1:
            return None
        if geometry in ("cylinder", "rectangular_obstacle"):
            case = f"has a single {'round cylinder' if geometry == 'cylinder' else 'rectangular block'}"
        else:
            case = "has nothing in the flow"
    names = " and ".join(dict.fromkeys((f"{n} " if n > 1 and w.lower().endswith("s") else "a ") + w for w, _, n in bodies))
    return (f"**Obstacles:** the description names {names}, but the case {case}: it solves a different flow. Say where each one is "
            "(distance of its centre from the inlet and from the bottom wall) and its size, and analyse again; or import your own mesh.")
