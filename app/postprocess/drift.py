"""
How much a steady solution would still change if the run went on for as many iterations again.

Residuals measure one iteration.  A flow can change by less than 0.1 % per 100 iterations and still end up
several percent away, because it does so for thousands of them (the slow warming of a tall heated cavity).
Three saved results tell how fast the changes die out, and so how much is still to come.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

_CLOSEST = 10                 # iterations: a result saved nearer to the last one says nothing about the trend
_NOTHING = 1e-9


@dataclass
class Drift:
    ahead: float              # estimated change to come, relative to the size of the field (0.02: 2 %)
    rate: float               # change per 100 iterations at the end, relative
    times: tuple[str, str, str]


def _values(case, name: str, t: str) -> np.ndarray:
    v = np.asarray(case.field(name, t), dtype=float)
    return np.atleast_2d(v) if name == "U" else v.reshape(-1, 1)


def estimate(case, name: str = "U", last: str | None = None) -> Drift | None:
    """The drift of field *name*; None without three comparable results.  The size of a vector field is its
    root mean square, that of a scalar (temperature) the range of its values."""
    times = [t for t in case.times() if float(t) > 0 and (last is None or float(t) <= float(last))]
    times.sort(key=float)
    if not times:
        return None
    end = times[-1]
    before = [t for t in times if float(t) <= float(end) - _CLOSEST]
    if len(before) < 2:
        return None
    picked = (before[-2], before[-1], end)
    try:
        a, b, c = (_values(case, name, t) for t in picked)
    except (OSError, ValueError, KeyError):
        return None
    if not a.shape == b.shape == c.shape:
        return None
    size = float(np.sqrt((c ** 2).sum(1).mean())) if c.shape[1] > 1 else float(np.ptp(c))
    if not math.isfinite(size) or size < _NOTHING:
        return None
    t1, t2, t3 = map(float, picked)
    first, second = b - a, c - b
    norm = lambda d: float(np.sqrt((d ** 2).sum(1).mean()))                                    # noqa: E731
    n1, n2 = norm(first), norm(second)
    if not (math.isfinite(n1) and math.isfinite(n2)):
        return None
    if n2 == 0:
        return Drift(0.0, 0.0, picked)
    r1, r2 = n1 / size / (t2 - t1), n2 / size / (t3 - t2)              # per iteration, half-way between two results
    decay = math.log(r1 / r2) / ((t3 - t1) / 2) if r1 > r2 else 0.0
    now = r2 * math.exp(-decay * (t3 - t2) / 2)
    # A flow that swings around a fixed state comes back: only the part that keeps its direction adds up
    same_way = max(0.0, float((first * second).sum(1).mean()) / (n1 * n2)) if n1 else 1.0
    ahead = now * same_way * ((1 - math.exp(-decay * t3)) / decay if decay > 0 else t3)
    return Drift(ahead, r2 * 100, picked)
