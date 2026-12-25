"""Measurements given as a text table (CSV, or columns separated by spaces), and their distance to a profile."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .line import Profile

_MAX_ROWS = 50_000
_METRES = {"mm": 1e-3, "cm": 1e-2, "m": 1.0}


def _numbers(parts: list[str], comma: bool) -> list[float] | None:
    try:
        return [float(p.replace(",", ".") if comma else p) if p else np.nan for p in parts]
    except ValueError:
        return None


def read_table(data: bytes) -> pd.DataFrame:
    """The columns of numbers of a text file.  Separators: ; , tab or spaces; decimal comma or point.  Lines
    that start with # or % are comments; the last one, or the first line, can give the names of the columns."""
    if b"\0" in data[:2000]:
        raise ValueError("This is not a text file. Save the table as CSV first.")
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("latin-1")
    lines, comment = [], ""
    for line in map(str.strip, text.splitlines()):
        if line[:1] in ("#", "%"):
            comment = comment if lines else line.lstrip("#% ")
        elif line:
            lines.append(line)
    if len(lines) > _MAX_ROWS:
        raise ValueError(f"The file has more than {_MAX_ROWS} lines.")
    body = lines[1:] or lines
    if not body:
        raise ValueError("The file holds no table.")
    if ";" in body[0]:
        sep, comma = ";", True
    elif "\t" in body[0]:
        sep, comma = "\t", True
    elif re.search(r"\d,\d+\s+[-+\d]", body[0]) and not re.search(r",\s", body[0]):       # 0,5 1,25
        sep, comma = None, True
    else:
        sep, comma = ("," if "," in body[0] else None), False

    def split(line: str) -> list[str]:
        return [p.strip().strip('"') for p in line.split(sep)]

    rows = [_numbers(split(line), comma) for line in lines]
    width = max((len(r) for r in rows if r), default=0)
    names = split(lines[0]) if rows[0] is None else split(comment) if comment else []
    names = [n or f"column {i + 1}" for i, n in enumerate(names)]
    if len(names) != width or len(set(names)) != width:
        names = [f"column {i + 1}" for i in range(width)]
    good = [r for r in rows if r and len(r) == width]
    if width < 2 or not good:
        raise ValueError("The file needs at least two columns of numbers: a position and a value.")
    table = pd.DataFrame(good, columns=names).dropna(axis=1, how="all")
    if table.shape[1] < 2:
        raise ValueError("The file needs at least two columns of numbers: a position and a value.")
    table.attrs["skipped"] = len(lines) - len(good) - (rows[0] is None)
    return table


def metres(name: str) -> float:
    """1 of this column in metres, from a unit in its name: 'z [mm]' → 0.001 (1 without a unit)."""
    m = re.search(r"[\[(]\s*(mm|cm|m)\s*[\])]", name)
    return _METRES[m.group(1)] if m else 1.0


def guess(names: list[str], wanted: str, other: str | None = None) -> str:
    """The column called *wanted* ('z' finds 'z [mm]'), or the first one that is not *other*."""
    plain = {n: re.sub(r"[\[(].*", "", n).strip().lower() for n in names}
    return next((n for n in names if n != other and plain[n] == wanted.lower()), next(n for n in names if n != other))


@dataclass
class Comparison:
    simulated: np.ndarray                  # at each measured point; NaN where there is nothing to compare with
    rms: float
    mean: float
    worst: int                             # index of the point with the largest difference


def compare(line: Profile, values: np.ndarray, distance: np.ndarray, measured: np.ndarray) -> Comparison | None:
    """The profile at the measured points (*distance* from the start of the line), by straight lines between the
    cells.  Nothing is compared outside the mesh, nor between a wall and the first cell, where a wall function
    replaces the profile.  None: no point can be compared."""
    simulated = np.full(len(distance), np.nan)
    for lo, hi in line.inside:
        k = line.in_cell & (line.distance >= lo) & (line.distance <= hi)
        if k.sum() > 1:
            s = line.distance[k]
            slack = 1e-6 * (s[-1] - s[0])
            here = (distance >= s[0] - slack) & (distance <= s[-1] + slack)
            simulated[here] = np.interp(distance[here], s, values[k])
    d = simulated - measured
    if np.all(np.isnan(d)):
        return None
    return Comparison(simulated, float(np.sqrt(np.nanmean(d ** 2))), float(np.nanmean(d)), int(np.nanargmax(np.abs(d))))
