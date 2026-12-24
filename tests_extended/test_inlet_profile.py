"""Inlet with a fully developed profile (app/inlet_profile.py)."""

import copy
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from app import inlet_profile
from app.editor import apply_overrides
from app.generators import GENERATORS
from app.postprocess import FoamCase
from app.sanitize import sanitize_analysis
from tests.fixtures import PIMPLE_FOAM_ANALYSIS, SIMPLE_FOAM_ANALYSIS

ROOT = Path(__file__).resolve().parent.parent
needs_foam = pytest.mark.skipif(not shutil.which("blockMesh"), reason="OpenFOAM not sourced")


def _analysis(base=SIMPLE_FOAM_ANALYSIS, **changes):
    a = copy.deepcopy(base)
    a.update(inlet_profile="developed", **changes)
    return a


@pytest.mark.parametrize("text, asked", [
    ("Water flows in a pipe with a fully developed velocity profile at the inlet.", True),
    ("The inlet has a parabolic velocity profile with a mean of 1 m/s.", True),
    ("Air enters the duct fully developed at 3 m/s.", True),
    ("A parabolic inlet of 1 m/s and a pressure outlet.", True),
    ("A step 0.4 m downstream of the inlet, with a fully developed velocity profile at the inlet.", True),
    ("Uniform inlet at 1 m/s; the flow becomes fully developed downstream.", False),
    ("I want the entrance length before the flow is fully developed.", False),
    ("The inlet is uniform and the profile is fully developed at the outlet.", False),
    ("The flow at the inlet is not fully developed.", False),
    ("Fully developed turbulent flow in a channel at Re = 10000.", False),
])
def test_the_description_asks_for_a_developed_inlet(text, asked):
    assert inlet_profile.asked_for(text) is asked


def test_sanitize_sets_the_profile_or_says_that_it_cannot():
    text = "Air at 1 m/s with a fully developed profile at the inlet."
    a, notes = sanitize_analysis(copy.deepcopy(SIMPLE_FOAM_ANALYSIS), text)
    assert a["inlet_profile"] == "developed" and any("fully developed" in n for n in notes)
    raw = copy.deepcopy(SIMPLE_FOAM_ANALYSIS) | {"geometry_type": "cylinder", "geometry_params": {"cylinder_radius": 0.5}}
    a, _ = sanitize_analysis(raw, text)
    assert a["inlet_profile"] == "uniform" and any("Inlet profile" in u for u in a["unsupported"])
    a, _ = sanitize_analysis(copy.deepcopy(SIMPLE_FOAM_ANALYSIS), "Parabolic inlet with a maximum velocity of 1 m/s.")
    assert any("Inlet speed" in u for u in a["unsupported"])


def test_the_default_stays_uniform_and_the_editor_can_switch(tmp_path):
    a, _ = sanitize_analysis(copy.deepcopy(SIMPLE_FOAM_ANALYSIS), "Air in a channel at 1 m/s")
    GENERATORS["simpleFoam"]().generate(a, tmp_path / "u")
    assert "fixedProfile" not in (tmp_path / "u/0/U").read_text()
    GENERATORS["simpleFoam"]().generate(apply_overrides(a, {"inlet_profile": "developed"}), tmp_path / "d")
    for name in ("U", "k", "epsilon"):
        assert "fixedProfile" in (tmp_path / "d/0" / name).read_text()


def test_laminar_profiles_are_the_exact_solutions():
    r = (np.arange(400) + 0.5) / 400
    pipe = inlet_profile.fields(1 - r, r, 1.0, 1.0, 1e-3, 2.0, laminar=True)["U"]
    assert np.allclose(pipe, 2 * (1 - r ** 2), rtol=1e-4)
    plane = inlet_profile.fields(r, np.ones(400), 1.0, 1.0, 1e-3, 4.0, laminar=True)["U"]
    assert np.allclose(plane, 1.5 * (1 - (1 - r) ** 2), rtol=1e-4)


def test_turbulent_profile_keeps_the_mean_and_the_wall_law():
    """Pipe at Re = 1e5: the centre is about 1.2 times the mean, and u+ = ln(y+)/0.41 + 5 to 6 in the log layer."""
    r, nu = (np.arange(4000) + 0.5) / 4000, 2e-5
    f = inlet_profile.fields(1 - r, r, 1.0, 1.0, nu, 2.0, laminar=False)
    assert np.average(f["U"], weights=r) == pytest.approx(1.0)
    assert f["U"].max() == pytest.approx(1.2, abs=0.03)
    u_tau = np.sqrt(inlet_profile.friction_factor(1e5) / 8)
    y_plus = 0.1 * u_tau / nu
    assert 5.0 < np.interp(0.9, r, f["U"]) / u_tau - np.log(y_plus) / 0.41 < 6.0
    assert all((f[k] > 0).all() for k in ("k", "epsilon", "omega", "nuTilda"))


def test_not_available_everywhere():
    with pytest.raises(ValueError, match="not available"):
        inlet_profile.add({}, _analysis(geometry_type="airfoil"))
    from app.saturne import check_supported
    with pytest.raises(ValueError, match="developed"):
        check_supported(_analysis())


@needs_foam
@pytest.mark.parametrize("base, geometry, params, patches", [
    (SIMPLE_FOAM_ANALYSIS, "pipe", {"pipe_radius": 0.05, "pipe_length": 1.0}, ["inlet"]),
    (SIMPLE_FOAM_ANALYSIS, "backstep", {"channel_length": 2, "channel_height": 0.2, "step_height": 0.1, "step_x": 0.4}, ["inlet"]),
    (PIMPLE_FOAM_ANALYSIS, "t_junction", {"channel_length": 1, "channel_height": 0.1, "branch_width": 0.05, "branch_height": 0.3},
     ["inlet1", "inlet2"]),
])
def test_built_in_geometries_get_the_stated_mean_speed(tmp_path, base, geometry, params, patches):
    a = _analysis(base, geometry_type=geometry, geometry_params=params, characteristic_length=0.1, Re=6.7e3, suggested_mesh={})
    GENERATORS[a["solver"]]().generate(a, tmp_path)
    control = tmp_path / "system/controlDict"
    text = control.read_text()
    text = "\n".join(line if not line.startswith(("endTime ", "writeInterval ", "writeControl ")) else "" for line in text.splitlines())
    step = next(line.split()[1].rstrip(";") for line in text.splitlines() if line.startswith("deltaT"))
    control.write_text(text + f"\nendTime {2 * float(step):g};\nwriteControl timeStep;\nwriteInterval 1;\n")
    for command in ("blockMesh", a["solver"]):
        r = subprocess.run([command], cwd=tmp_path, capture_output=True, text=True)
        assert r.returncode == 0, (r.stdout + r.stderr)[-1500:]
    case = FoamCase(tmp_path)
    for patch in patches:
        area = case.face_areas[case.patch_faces(patch)]
        U = case.patch_field("U", case.latest_time(), patch)
        mean = -(U * area).sum() / np.linalg.norm(area, axis=1).sum()            # positive: into the domain
        assert mean == pytest.approx(1.0, rel=5e-3) and np.linalg.norm(U, axis=1).max() > 1.08


@needs_foam
def test_imported_mesh_square_duct(tmp_path):
    """One value per inlet face, along the inward normal, with the stated mean; the review reads that mean."""
    from app.mesh_import import apply_roles, attach, import_unv, map_roles
    from app.review import _check_request, Review
    mesh = import_unv(ROOT / "examples/meshes/l_duct.unv")
    a = attach(_analysis(turb_model="kOmegaSST"), mesh, apply_roles(mesh, map_roles(mesh.patches)[0]))
    GENERATORS["simpleFoam"]().generate(a, tmp_path)
    case = FoamCase(tmp_path)
    U, area = case.patch_field("U", "0", "Entree"), case.face_areas[case.patch_faces("Entree")]
    assert len(U) == 64 and (U[:, 0] > 0).all() and not U[:, 1:].any()
    assert -(U * area).sum() / np.linalg.norm(area, axis=1).sum() == pytest.approx(1.0, abs=1e-4)
    d, h, edge = inlet_profile.wall_distance(case, "Entree", ["Parois"])
    assert (d.min(), h, edge) == pytest.approx((0.0125, 0.1, 0.8))
    assert "nonuniform List<scalar> 64(" in (tmp_path / "0/omega").read_text()
    assert _check_request(Review(tmp_path), case, a, "", tmp_path) == pytest.approx(1.0, abs=1e-4)


@needs_foam
def test_an_inlet_without_walls_is_refused(tmp_path):
    from app.mesh_import import apply_roles, attach, import_unv
    mesh = import_unv(ROOT / "examples/meshes/l_duct.unv")
    a = attach(_analysis(), mesh, apply_roles(mesh, {"Entree": "inlet", "Sortie": "outlet", "Parois": "symmetry"}))
    with pytest.raises(ValueError, match="touches no wall"):
        GENERATORS["simpleFoam"]().generate(a, tmp_path)


@pytest.mark.openfoam
@needs_foam
def test_laminar_pipe_has_the_exact_friction_from_the_inlet_on(tmp_path):
    """Darcy friction factor 64/Re between 1 and 4 diameters; about twice that with a uniform inlet."""
    a = _analysis(geometry_type="pipe", geometry_params={"pipe_radius": 0.05, "pipe_length": 1.0}, turb_model="laminar",
                  characteristic_length=0.1, Re=500.0, suggested_mesh={})
    a["fluid"]["nu"] = 2e-4
    GENERATORS["simpleFoam"]().generate(a, tmp_path)
    r = subprocess.run(["./Allrun"], cwd=tmp_path, capture_output=True, text=True)
    assert r.returncode == 0, (r.stdout + r.stderr)[-1500:]
    case = FoamCase(tmp_path)
    x, y = case.cell_centres[:, 0], case.cell_centres[:, 1]
    axis = y < y.min() * 1.01
    p = np.interp([0.1, 0.4], np.sort(x[axis]), case.field("p", case.latest_time())[axis][np.argsort(x[axis])])
    assert (p[0] - p[1]) / 0.3 * 0.1 * 2 == pytest.approx(64 / 500, rel=0.01)
