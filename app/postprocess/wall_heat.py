"""
Heat through the walls of a closed, buoyant case (buoyantSimpleFoam), from the wall-adjacent cells.

q = c_p (mu / Pr + alphat) (T_wall - T_cell) / d: what OpenFOAM's wallHeatFlux gives for a constant c_p.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np


@dataclass
class WallHeat:
    power: float              # W into the air through the mesh as it is (a 2-D mesh: its own depth)
    area: float               # m2
    temperature: float        # K, mean of the wall
    conductivity: float       # W/(m K) of still air at the wall
    modelled: float           # wall conductivity with the wall function over that of still air (1: it adds nothing)
    cell: float               # m, mean thickness of the wall cells


def _properties(case):
    """(c_p, conductivity as a function of the temperature), or None for a form not written by this app."""
    path = case.path / "constant/thermophysicalProperties"
    if not path.exists():
        return None
    text = re.sub(r"//[^\n]*", "", path.read_text())

    def number(key):
        m = re.search(rf"^\s*{key}\s+([\d.eE+\-]+)\s*;", text, re.M)
        return float(m.group(1)) if m else None
    cp, mu, pr, a_s, t_s, mol = map(number, ("Cp", "mu", "Pr", "As", "Ts", "molWeight"))
    if cp and mu and pr:
        return cp, lambda T: cp * mu / pr
    if cp and a_s and t_s and mol:                                    # Sutherland: OpenFOAM's modified Eucken relation
        r = 8314.47 / mol
        cv = cp - r
        return cp, lambda T: a_s * math.sqrt(T) / (1 + t_s / T) * cv * (1.32 + 1.77 * r / cv)
    return None


def wall_heat(case, t: str, walls: list[str]) -> dict[str, WallHeat]:
    """The heat of each of *walls* (fixed temperature) at time *t*; empty when it cannot be worked out."""
    known = _properties(case)
    if not known:
        return {}
    cp, conductivity = known
    T = np.asarray(case.field("T", t), float)
    has_alphat = (case.path / t / "alphat").exists()
    out = {}
    for w in walls:
        s = case.patch_faces(w)
        own, vectors = case.owner[s], case.face_areas[s]
        area = np.linalg.norm(vectors, axis=1)
        d = np.abs(np.einsum("ij,ij->i", case.cell_centres[own] - case.face_centres[s], vectors / area[:, None]))
        T_wall = np.broadcast_to(np.asarray(case.patch_field("T", t, w), float), area.shape)
        still = conductivity(float(np.average(T_wall, weights=area)))
        extra = np.clip(np.asarray(case.patch_field("alphat", t, w), float), 0, None) if has_alphat else 0.0
        k = np.broadcast_to(still + cp * extra, area.shape)
        out[w] = WallHeat(float(np.sum(k * (T_wall - T[own]) / d * area)), float(area.sum()),
                          float(np.average(T_wall, weights=area)), still,
                          float(np.average(k, weights=area)) / still, 2 * float(np.average(d, weights=area)))
    return out
