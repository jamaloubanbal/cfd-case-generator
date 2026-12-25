"""
Natural convection between a hot and a cold wall: what the description says about it.

Models swap height and width, round 12.4 °C to 285.15 K, or name the walls "left_wall" and "right_wall".
The sizes, the two temperatures and the hot side are therefore read from the text where it gives them.
"""

from __future__ import annotations

import math
import re

_NUMBER = r"(\d+(?:[.,]\d+)?(?:e[-+]?\d+)?)"
_UNITS = {"mm": 1e-3, "cm": 1e-2, "m": 1.0}
_SIZE = _NUMBER + r"[ -]?(mm|cm|m)\b"
_BE = r" ?(?:of|=|:|is|≈)? ?"
_HEIGHT = (re.compile(_SIZE + r"[ -]\(?(?:in )?(?:high|tall|height)\b", re.I),
           re.compile(r"\bheight(?: ?\(?H\)?)?" + _BE + _SIZE, re.I), re.compile(r"\bH ?= ?" + _SIZE))
_WIDTH = (re.compile(_SIZE + r"[ -]\(?(?:in )?(?:wide|width)\b", re.I),
          re.compile(r"\bwidth(?: ?\(?[WL]\)?)?" + _BE + _SIZE, re.I), re.compile(r"\bW ?= ?" + _SIZE))

_TEMPERATURE = re.compile(r"(?<![\w.,])([-−]?\d+(?:[.,]\d+)?)\s*(?:([°º]\s*C|℃|deg(?:rees?)?\.?\s*C(?:elsius)?|celsius|C)|(K|kelvins?))(?!\w)")
_DIFFERENCE = re.compile(r"differ|\bΔ|\bdelta|\bdT\b|hotter|colder|warmer|cooler|\bgradient", re.I)
_NOT_A_WALL = re.compile(r"\b(?:initial\w*|ambient|surround\w*|propert\w*|evaluated|reference|mean|average|film|room|outside|viscosity|density)\b", re.I)
_WALL = re.compile(r"\b(?:walls?|sides?|plates?|faces?|groups?|patch(?:es)?|hot|cold|heated|cooled|warm)\b", re.I)
_CLAUSE = re.compile(r"[;\n]|,(?!\d)|\.(?!\d)|\b(?:and|while|whereas|but)\b", re.I)
_HOT = re.compile(r"\b(?:hot|hotter|heated|warm|warmer)\b", re.I)
_COLD = re.compile(r"\b(?:cold|colder|cooled|cool|cooler)\b", re.I)
_SIDE = re.compile(r"\b(left|right)\b", re.I)
_BOTH = re.compile(r"\b(?:left (?:and|/) (?:the )?right|right (?:and|/) (?:the )?left)\b", re.I)
_NATURAL = re.compile(r"\b(?:natural|free) convection\b|\bbuoyancy[- ]driven\b|\bnaturally convect", re.I)
_THROUGH_FLOW = re.compile(r"\b(?:inlet|inflow|outlet|outflow|forced|mixed|blown|fan|enters?|wind|jet|plume)\b|\d\s*(?:m/s|km/h)\b", re.I)
FROM_BELOW = re.compile(r"\b(?:heated|hot) (?:from )?(?:below|beneath|underneath)\b|\bRayleigh[-–— ]B[ée]nard\b|"
                        r"\b(?:hot|heated) (?:bottom|floor|lower)\b|"
                        r"\b(?:bottom|floor|lower)(?: (?:wall|plate|side))? (?:is |at )?(?:hot|heated)\b", re.I)


def closed_and_buoyant(description: str | None) -> bool:
    """Natural convection, and not a word about a flow through the domain."""
    text = description or ""
    return bool(_NATURAL.search(text)) and not _THROUGH_FLOW.search(text)


def _one_size(patterns, text: str) -> float | None:
    found = [float(m[1].lower().replace(",", ".")) * _UNITS[m[2].lower()] for p in patterns for m in p.finditer(text)]
    return found[0] if found and found[0] > 0 and all(math.isclose(f, found[0], rel_tol=1e-6) for f in found) else None


def stated_box(description: str | None) -> tuple[float, float] | None:
    """(width, height) [m] of the cavity when the description names both, once each."""
    width, height = (_one_size(p, description or "") for p in (_WIDTH, _HEIGHT))
    return (width, height) if width and height else None


def _temperatures(text: str) -> list[float]:
    """Absolute temperatures [K] of a piece of text."""
    out = []
    for m in _TEMPERATURE.finditer(text):
        t = float(m[1].replace("−", "-").replace(",", ".")) + (273.15 if m[2] else 0.0)
        if t > (0 if m[2] else 100):                          # "a difference of 20 K" is not a wall at 20 K
            out.append(round(t, 4))
    return out


def stated_wall_temperatures(description: str | None) -> tuple[float, float] | None:
    """(hot, cold) [K] when the description gives exactly two wall temperatures."""
    clauses = [c for c in _CLAUSE.split(description or "") if not _DIFFERENCE.search(c) and not _NOT_A_WALL.search(c)]
    walls = {t for c in clauses if _WALL.search(c) for t in _temperatures(c)}
    every = {t for c in clauses for t in _temperatures(c)}
    pair = walls if len(walls) == 2 else every if len(every) == 2 else None
    return (max(pair), min(pair)) if pair else None


def wall_temperatures(bcs: list[dict]) -> tuple[float | None, float | None]:
    """(hot, cold) [K] of the model's boundary conditions, whatever it called the walls: of two temperatures the
    higher one is the hot wall's.  None for a wall without a temperature."""
    temps = []
    for bc in bcs or []:
        try:
            temps.append((str(bc.get("patch_name") or "").lower(), float((bc.get("values") or {})["T"])))
        except (KeyError, TypeError, ValueError):
            continue
    named = [t for n, t in temps if re.search(r"hot|heat|warm|cold|cool", n)]
    values = named if len(named) >= 2 else [t for _, t in temps]
    if len(values) >= 2:
        return max(values), min(values)
    if not values:
        return None, None
    return (None, values[0]) if re.search(r"cold|cool|right|inlet", temps[0][0]) else (values[0], None)


def hot_side(description: str | None, bcs: list[dict]) -> str | None:
    """'left' or 'right': where the hot wall is, from the text or else from walls the model named left and right."""
    text, found, temps = description or "", set(), {}
    if not _BOTH.search(text):                                # "the left and right walls are hot and cold"
        for clause in _CLAUSE.split(text):
            sides = {s.lower() for s in _SIDE.findall(clause)}
            if len(sides) != 1 or not re.search(r"\b(?:walls?|sides?|plates?|faces?)\b|\b(?:left|right) (?:one )?(?:is|at)\b", clause, re.I):
                continue
            side, hot, cold = sides.pop(), bool(_HOT.search(clause)), bool(_COLD.search(clause))
            if hot != cold:
                found.add(side if hot else {"left": "right", "right": "left"}[side])
            if len(t := _temperatures(clause)) == 1:
                temps[side] = t[0]
    if len(found) == 1:
        return found.pop()
    if len(temps) < 2:
        temps = {s[0]: bc["values"]["T"] for bc in bcs if "T" in (bc.get("values") or {})
                 and len(s := _SIDE.findall(str(bc["patch_name"]).lower().replace("_", " "))) == 1}
    if len(temps) == 2 and temps["left"] != temps["right"]:
        return max(temps, key=temps.get)
    return None


def heat_layer(hot: float, cold: float, height: float, nu: float, prandtl: float = 0.713) -> float:
    """Thickness [m] of the air along the heated walls that carries the heat: height / Nusselt number, with
    Nu = 0.142 Ra^0.299 (a fit for square cavities; above Ra ~ 1e9 it is on the high, so on the safe side)."""
    if not (hot > cold and height > 0 and nu > 0):
        return math.inf
    rayleigh = 9.81 * (hot - cold) / ((hot + cold) / 2) * height ** 3 * prandtl / nu ** 2
    return height / max(1.0, 0.142 * rayleigh ** 0.299)


def _set_temperatures(a: dict, hot: float, cold: float) -> None:
    """The two walls get their temperatures; every other wall is adiabatic."""
    bcs = a["boundary_conditions"]
    heated = [b for b in bcs if "T" in b["values"]]
    pick = lambda rx: next((b for b in bcs if re.search(rx, b["patch_name"], re.I)), None)        # noqa: E731
    wall_h, wall_c = pick("hot|heat|warm"), pick("cold|cool")
    if (wall_h is None or wall_c is None) and len(heated) >= 2:
        wall_h, wall_c = max(heated, key=lambda b: b["values"]["T"]), min(heated, key=lambda b: b["values"]["T"])
    for b in heated:
        b["values"].pop("T")
    if wall_h is None or wall_c is None or wall_h is wall_c:
        wall_h, wall_c = ({"patch_name": n, "type": "wall", "values": {}} for n in ("hotWall", "coldWall"))
        bcs += [wall_h, wall_c]
    wall_h["values"]["T"], wall_c["values"]["T"] = hot, cold


def follow_the_text(a: dict, description: str | None, notes: list[str]) -> None:
    """Correct the analysis of a natural-convection case in place where the description says otherwise."""
    stated = stated_wall_temperatures(description)
    now = wall_temperatures(a["boundary_conditions"])
    side = hot_side(description, a["boundary_conditions"])
    if stated and any(n is None or abs(n - s) > 0.05 for n, s in zip(now, stated)):
        was = ", ".join("none" if n is None else f"{n:.2f} K" for n in now)
        notes.append(f"Wall temperatures from the description: hot {stated[0]:.2f} K ({stated[0] - 273.15:.4g} °C), cold "
                     f"{stated[1]:.2f} K ({stated[1] - 273.15:.4g} °C). The model gave {was}.")
        _set_temperatures(a, *stated)
    if a.get("geometry_type") != "cavity" or a.get("_own_geometry"):
        return
    if side == "right":
        a["hot_side"] = "right"
    if box := stated_box(description):
        _set_box(a, *box, notes)


def _set_box(a: dict, width: float, height: float, notes: list[str]) -> None:
    gp = a["geometry_params"] = dict(a.get("geometry_params") or {})
    mesh = a["suggested_mesh"] = dict(a.get("suggested_mesh") or {})
    length = a["characteristic_length"]
    had = (gp.get("channel_length") or mesh.get("domain_x") or length, gp.get("channel_height") or mesh.get("domain_y") or length)
    try:
        had = tuple(float(v) for v in had)
    except (TypeError, ValueError):
        had = (length, length)
    same = lambda x, y: math.isclose(x, y, rel_tol=0.01)                                           # noqa: E731
    if not (same(had[0], width) and same(had[1], height)):
        notes.append(f"The cavity is {width:g} m wide and {height:g} m high, as described (the model made it {had[0]:g} m wide "
                     f"and {had[1]:g} m high).")
        mesh.pop("nx", None), mesh.pop("ny", None)            # counts for another shape
    gp.update(channel_length=width, channel_height=height)
    mesh.update(domain_x=width, domain_y=height)
    if not same(length, width) and not same(length, height):
        a["characteristic_length"] = width
