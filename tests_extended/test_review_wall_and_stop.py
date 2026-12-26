"""Wall y⁺ as OpenFOAM computes it, and a stop request that the solver notices."""

import numpy as np
import pytest

from app import agent
from app.review import Review, _check_convergence, _check_yplus

NU, D = 1e-5, 1e-3


def _yplus(tmp_path, u, k, nut, patch_type="nutkWallFunction", model="kOmegaSST", message=False):
    """One wall cell of height 2D: speed *u*, turbulence *k* and wall viscosity *nut*."""
    (tmp_path / "5").mkdir(exist_ok=True)
    (tmp_path / "5/k").write_text("")
    (tmp_path / "5/nut").write_text(f"boundaryField\n{{\n    wall\n    {{\n        type {patch_type};\n    }}\n}}\n")

    class Case:
        path = tmp_path
        boundary = {"wall": {"type": "wall", "nFaces": 1}}
        cell_centres, face_centres = np.array([[0, D, 0.0]]), np.array([[0, 0, 0.0]])
        face_areas, owner = np.array([[0, -1.0, 0]]), np.array([0])
        field = staticmethod(lambda name, t: np.array([[u, 0, 0.0]]) if name == "U" else np.array([k]))
        patch_field = staticmethod(lambda name, t, p: np.array([[0, 0, 0.0]]) if name == "U" else np.array([nut]))
        patch_faces = staticmethod(lambda p: slice(0, 1))
    r = Review(tmp_path)
    _check_yplus(r, Case, "5", {"turb_model": model, "fluid": {"nu": NU}}, tmp_path)
    return r.checks[-1].message if message else r.facts["y_plus"]["mean"]


def test_y_plus_in_the_viscous_sublayer_comes_from_the_wall_shear(tmp_path):
    # u⁺ = y⁺ there: u = 0.09 m/s at D gives u_τ = 0.03 m/s and y⁺ = 3; k ≈ 0 would give about 0.05
    assert _yplus(tmp_path, u=0.09, k=1e-6, nut=0.0) == pytest.approx(3.0, abs=0.01)


def test_y_plus_in_the_log_layer_comes_from_k_with_a_k_based_wall_function(tmp_path):
    k = (0.5 / 0.09 ** 0.25) ** 2                                         # u_τ = 0.5 m/s: y⁺ = 50
    assert _yplus(tmp_path, u=1.0, k=k, nut=0.0) == pytest.approx(50.0, abs=0.01)
    shear = np.sqrt(NU * 1.0 * D) / NU
    assert _yplus(tmp_path, u=1.0, k=k, nut=0.0, patch_type="nutUSpaldingWallFunction") == pytest.approx(shear, abs=0.01)


@pytest.mark.parametrize("y_plus, model, said, not_said", [
    (12, "kOmegaSST", "too low", "in the wall-function range"), (12, "SpalartAllmaras", "buffer layer", "too low"), (50, "kOmegaSST", "in the wall-function range", "too low")])
def test_between_the_ranges_the_friction_is_said_to_be_low(tmp_path, y_plus, model, said, not_said):
    """18 % too low in a pipe at y⁺ = 13, where the review said that the wall treatment copes."""
    k = (y_plus * NU / D / 0.09 ** 0.25) ** 2
    text = _yplus(tmp_path, u=1.0, k=k, nut=0.0, model=model, message=True)
    assert said in text and not_said not in text


def test_walls_that_differ_are_listed(tmp_path):
    """A coarse wall far away hid a plate resolved to the wall: only their common mean was given."""
    class Case:
        path = tmp_path
        boundary = {"plate": {"type": "wall", "nFaces": 1}, "far": {"type": "wall", "nFaces": 1}}
        cell_centres, face_centres = np.array([[0, D, 0.0], [5, 10 * D, 0]]), np.array([[0, 0, 0.0], [5, 0, 0]])
        face_areas, owner = np.array([[0, -1.0, 0], [0, -1.0, 0]]), np.array([0, 1])
        field = staticmethod(lambda name, t: np.array([[0.01, 0, 0.0], [1, 0, 0]]))
        patch_field = staticmethod(lambda name, t, p: np.array([[0, 0, 0.0]]) if name == "U" else np.array([0.0]))
        patch_faces = staticmethod(lambda p: slice(0, 1) if p == "plate" else slice(1, 2))
    r = Review(tmp_path)
    _check_yplus(r, Case, "5", {"turb_model": "kOmegaSST", "fluid": {"nu": NU}}, tmp_path)
    assert r.facts["y_plus"]["walls"] == pytest.approx({"plate": 1.0, "far": 31.62}, abs=0.01)
    assert "'plate' 1, 'far' 32" in r.checks[0].message


def test_a_stop_soon_after_the_case_was_written_is_dated_past_openfoams_skew(tmp_path):
    """OpenFOAM ignores a change dated less than 10 s after the file it read."""
    control = tmp_path / "system/controlDict"
    control.parent.mkdir()
    control.write_text("stopAt          endTime;\n")
    written = control.stat().st_mtime
    seen = []

    class Solver:
        pid = -1
        def wait(self, timeout=None):
            seen.append((control.read_text(), control.stat().st_mtime))
            return 0
        def poll(self):
            return 0
    agent._write_now_and_stop(tmp_path, Solver(), grace=1)
    text, stamp = seen[0]
    assert "writeNow" in text and stamp - written > agent.MODIFICATION_SKEW
    assert "endTime" in control.read_text()


@pytest.mark.parametrize("transient, last, residual, said", [
    (False, 760, 1e-5, "Stopped after 760 of 1000 iterations with all residuals below 1e-3"),
    (False, 760, 0.01, "Stopped after 760 of 1000 iterations without converging"),
    (False, 1000, 1e-5, "Reached endTime with all residuals below 1e-3"),
    (True, 760, 0.01, "Transient run stopped at 760 s, before its end at 1000 s; largest"),
    (True, 999.9, 0.01, "Transient run finished; largest")])
def test_a_run_stopped_before_its_end_is_said_to_be(tmp_path, transient, last, residual, said):
    """A run that met the time limit of the app was said to have reached its end."""
    r = Review(tmp_path)
    _check_convergence(r, "End\n", transient, {"times": [1.0, last], "residuals": {"p": [1.0, residual]}, "n_iters": 2}, planned_end=1000.0)
    assert r.checks[-1].message.startswith(said)
