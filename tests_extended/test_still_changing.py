"""The review tells a settled steady flow from one that still changes, although all residuals are small."""

import numpy as np
import pytest

from app.review import Review, _check_settled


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
