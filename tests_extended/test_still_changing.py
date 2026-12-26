"""The review tells a settled steady flow from one that still changes, although all residuals are small."""

import math
from pathlib import Path

import numpy as np
import pytest

from app.postprocess.drift import estimate, settling_rate
from app.review import Review, _check_drift, _check_settled


def _check(tmp_path, fields: dict, final: str):
    class Case:
        times = staticmethod(lambda: sorted(fields, key=float))
        field = staticmethod(lambda name, t: fields[t])
    r = Review(tmp_path)
    _check_settled(r, Case, final)
    return r


def _flow(change=0.0, n=50):
    return np.column_stack([np.full(n, 1 + change), np.zeros(n), np.zeros(n)])


@pytest.mark.parametrize("change, status, verdict", [(0.03, "warn", "questionable"), (0.002, "pass", "trustworthy")])
def test_a_flow_that_still_changes_is_not_trustworthy(tmp_path, change, status, verdict):
    r = _check(tmp_path, {"0": _flow(), "900": _flow(), "1000": _flow(change)}, "1000")
    assert (r.checks[0].name, r.checks[0].status, r.verdict) == ("Steady flow", status, verdict)
    assert r.facts["velocity_change_per_100_iterations"] == pytest.approx(change, rel=0.05)


def test_the_change_is_counted_per_100_iterations(tmp_path):
    r = _check(tmp_path, {"1000": _flow(), "3000": _flow(0.03)}, "3000")          # 3 % in 2000 iterations
    assert r.checks[0].status == "pass"


def test_a_result_saved_just_before_the_end_is_not_used(tmp_path):
    """Stopped by the user at 903: 900 would say 'no change', 800 tells the truth."""
    r = _check(tmp_path, {"800": _flow(), "900": _flow(0.03), "903": _flow(0.03)}, "903")
    assert r.checks[0].status == "warn" and "800 to 903" in r.checks[0].message


@pytest.mark.parametrize("fields", [
    {"0": _flow(), "1000": _flow()},                                              # the start is not a result
    {"900": _flow(n=40), "1000": _flow()},                                        # another mesh
    {"900": _flow() * 0, "1000": _flow() * 0},                                    # nothing flows
])
def test_no_statement_without_two_comparable_results(tmp_path, fields):
    assert not _check(tmp_path, fields, "1000").checks


# ── Slow drift: small changes that add up ────────────────────────────────────

class _Saved:
    """Results at *times* of a flow (and temperature) that approaches its final state as exp(-t / slow)."""
    path = Path("no-such-case")                       # no solver log

    def __init__(self, times, slow, start=0.5, swing=0.0):
        self.saved, self.slow, self.start, self.swing = [str(t) for t in times], slow, start, swing

    def times(self):
        return ["0", *self.saved]

    def field(self, name, t):
        off = self.start * math.exp(-float(t) / self.slow) + self.swing * (-1) ** self.saved.index(t)
        x = np.linspace(0, 1, 50)
        return _flow() * (1 + off * x[:, None]) if name == "U" else 300 + 50 * x + 50 * off * x ** 2


@pytest.mark.parametrize("times", [(9600, 9800, 10000), (9000, 9900, 9944)])                # evenly saved, and stopped in between
def test_the_change_to_come_is_estimated(times):
    case = _Saved(times, slow=5000)
    end, twice = case.field("U", str(times[-1])), 0.5 * math.exp(-2 * times[-1] / 5000)
    later = _flow() * (1 + twice * np.linspace(0, 1, 50)[:, None])
    really = np.sqrt(((later - end) ** 2).sum(1).mean() / (end ** 2).sum(1).mean())
    assert estimate(case).ahead == pytest.approx(really, rel=0.02)


def test_a_swing_around_a_fixed_state_is_not_a_drift():
    assert estimate(_Saved((800, 900, 1000), slow=50, swing=0.002)).ahead < 1e-6


def _log(end, slow, field="h", floor=0.0):
    return "".join(f"Time = {i}\n\nDILUPBiCGStab:  Solving for {field}, Initial residual = {math.exp(-i / slow) + floor:.6e}, Final "
                   "residual = 1e-09, No Iterations 1\nGAMG:  Solving for p_rgh, Initial residual = 0.01, Final residual = 1e-05, "
                   "No Iterations 2\n" for i in range(1, end + 1))


def test_the_settling_rate_comes_from_the_last_third_of_the_log_without_the_pressure():
    assert settling_rate(_log(1500, 400), 1500) == pytest.approx(1 / 400, rel=0.01)
    assert settling_rate(_log(1500, 400), 1500, ignore={"h"}) is None
    assert settling_rate(_log(1500, 100, floor=0.01), 1500) < 1e-4                      # it stopped falling
    assert settling_rate(_log(20, 400), 20) is None and settling_rate("", 100) is None


class _Swinging(_Saved):
    """Settles as exp(-t / slow) while it swings with *period*."""
    def field(self, name, t):
        t = float(t)
        x = np.linspace(0, 1, 50)[:, None]
        return _flow() * (1 + self.start * math.exp(-t / self.slow) * math.cos(2 * math.pi * t / self.swing) * x)


def test_a_piece_of_a_fading_swing_is_not_taken_for_a_lasting_drift():
    """Whatever part of the swing the three results show; at most 0.3 % really comes."""
    cases = [_Swinging((t - 400, t - 200, t), slow=800, swing=1000) for t in range(3900, 4900, 100)]
    alone, with_log = [estimate(c).ahead for c in cases], [estimate(c, settling=1 / 800).ahead for c in cases]
    assert max(alone) > 0.03 and max(with_log) < 0.012
    assert min(alone) == 0 and min(with_log) > 0                                        # nor for a settled flow


def test_a_lasting_swing_is_still_not_a_drift():
    assert estimate(_Saved((800, 900, 1000), slow=50, swing=0.002), settling=0.0).ahead < 1e-6


def test_a_slow_drift_is_found_although_the_residuals_fall():
    really = estimate(_Saved((9600, 9800, 10000), slow=5000)).ahead
    assert estimate(_Saved((9600, 9800, 10000), slow=5000), settling=1 / 20000).ahead == pytest.approx(really, rel=0.02)


@pytest.mark.parametrize("times", [(900, 1000), (900, 995, 1000), ()])                       # 995 is too close to the end
def test_no_estimate_without_three_results(times):
    assert estimate(_Saved(times, slow=500)) is None


@pytest.mark.parametrize("slow, status", [(9000, "warn"), (3500, "pass"), (500, None)])
def test_a_run_that_met_its_targets_but_drifts_is_not_trustworthy(tmp_path, slow, status):
    r = Review(tmp_path)
    r.add("Convergence", "pass", "Steady solution converged in 10000 iterations.")
    _check_drift(r, _Saved((9600, 9800, 10000), slow), "10000", "buoyantSimpleFoam")
    found = [c.status for c in r.checks if c.name == "Steady flow"]
    assert found == ([status] if status else []) and r.verdict == ("questionable" if status == "warn" else "trustworthy")
    assert set(r.facts["estimated_change_to_come"]) == {"velocity", "temperature"}
    if status == "warn":
        assert "drifts slowly" in r.checks[-1].message and "would still change by about" in r.checks[-1].message and "and the temperature by about" in r.checks[-1].message


def test_one_steady_flow_line_only(tmp_path):
    r, case = Review(tmp_path), _Saved((9600, 9800, 10000), slow=9000)
    _check_settled(r, case, "10000")
    assert r.checks[-1].status == "pass"                                                    # under 1 % per 100 iterations
    _check_drift(r, case, "10000", "simpleFoam")
    assert [(c.name, c.status) for c in r.checks] == [("Steady flow", "warn")]
