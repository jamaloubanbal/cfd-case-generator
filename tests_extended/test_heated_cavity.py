"""Natural convection: sizes, temperatures, the hot side and numbered mesh groups, taken from the description."""

import copy
import re
import shutil
import subprocess

import pytest

from app import heated_cavity
from app.generators import GENERATORS
from app.generators.buoyant_simple_foam import BuoyantSimpleFoamGenerator as Buoyant
from app.mesh_import import Patch, apply_roles, attach, check_roles, import_unv, map_roles, stated_roles
from app.sanitize import sanitize_analysis
from tests.fixtures import BSF_ANALYSIS

TEXT = ("Natural convection of air in a closed cavity, 1.5 m high and 0.1 m wide. The left wall is cold at 12.4 °C, "
        "the right wall is hot at 47.3 °C. Steady, k-omega SST model.")


def _model(left=285.15, right=320.45, **changes):
    a = copy.deepcopy(BSF_ANALYSIS)
    a["boundary_conditions"] = [{"patch_name": "left_wall", "type": "wall", "values": {"T": left}},
                                {"patch_name": "right_wall", "type": "wall", "values": {"T": right}},
                                {"patch_name": "top_wall", "type": "wall", "values": {}}]
    a.update(changes)
    return a


def test_a_model_that_lays_the_cavity_on_its_side_and_rounds_a_temperature_is_corrected(tmp_path):
    raw = _model(characteristic_length=0.1, geometry_params={"channel_length": 1.5, "channel_height": 0.1},
                 suggested_mesh={"type": "blockMesh", "domain_x": 1.5, "domain_y": 0.1})
    a, notes = sanitize_analysis(raw, TEXT)
    assert (a["suggested_mesh"]["domain_x"], a["suggested_mesh"]["domain_y"]) == (0.1, 1.5)
    assert heated_cavity.wall_temperatures(a["boundary_conditions"]) == pytest.approx((320.45, 285.55))
    assert a["hot_side"] == "right"
    assert any("0.1 m wide and 1.5 m high" in n for n in notes) and any("12.4 °C" in n for n in notes)
    Buoyant().generate(a, tmp_path)
    mesh = (tmp_path / "system/blockMeshDict").read_text()
    assert re.search(r"hotWall\s*\{[^}]*\(1 2 6 5\)", mesh) and re.search(r"coldWall\s*\{[^}]*\(0 4 7 3\)", mesh)
    T = (tmp_path / "0/T").read_text()
    assert re.search(r"hotWall\s*\{[^}]*320\.45", T) and re.search(r"coldWall\s*\{[^}]*285\.55", T)


def test_a_right_answer_is_left_alone():
    raw = _model(left=285.55, characteristic_length=0.1, geometry_params={"channel_length": 0.1, "channel_height": 1.5},
                 suggested_mesh={"type": "blockMesh", "domain_x": 0.1, "domain_y": 1.5, "nx": 40, "ny": 200})
    a, notes = sanitize_analysis(raw, TEXT)
    assert not [n for n in notes if "cavity" in n or "temperature" in n.lower()]
    assert (a["suggested_mesh"]["nx"], a["suggested_mesh"]["ny"]) == (40, 200)


@pytest.mark.parametrize("bcs, expected", [
    ([("left_wall", 290.0), ("right_wall", 330.0)], (330.0, 290.0)),            # "left" does not mean hot
    ([("hotWall", 300.0), ("coldWall", 340.0)], (340.0, 300.0)),
    ([("hotWall", 330.0), ("coldWall", 300.0), ("top", 250.0)], (330.0, 300.0)),
    ([("hotWall", 330.0)], (330.0, None)), ([("coldWall", 290.0)], (None, 290.0)), ([], (None, None)),
])
def test_the_hot_wall_gets_the_higher_temperature(bcs, expected):
    assert heated_cavity.wall_temperatures([{"patch_name": n, "values": {"T": t}} for n, t in bcs]) == expected


@pytest.mark.parametrize("text, pair", [
    ("hot wall at 60 °C, cold wall at 20 °C, air initially at 40 °C", (333.15, 293.15)),
    ("walls at 300 K and 350 K", (350.0, 300.0)),
    ("the cold wall is at −10 °C and the hot wall at 20,5 °C", (293.65, 263.15)),
    ("a temperature difference of 20 K, cold wall at 290 K", None),
    ("hot wall 330 K, cold wall 300 K, third wall 310 K", None),
    ("the left wall is hot", None),
])
def test_wall_temperatures_in_the_text(text, pair):
    got = heated_cavity.stated_wall_temperatures(text)
    assert got == (pytest.approx(pair) if pair else None)


@pytest.mark.parametrize("text, side", [
    ("The left wall is cold, the right wall is hot.", "right"), ("hot left wall and cold right wall", "left"),
    ("left wall at 300 K, right wall at 340 K", "right"), ("the left and right walls are hot and cold", None),
    ("hot air rises on the right", None), ("a hot and a cold wall", None),
])
def test_hot_side_in_the_text(text, side):
    assert heated_cavity.hot_side(text, []) == side


def test_stated_sizes_are_kept_when_the_rayleigh_number_disagrees():
    a, notes = sanitize_analysis(_model(characteristic_length=0.1), TEXT + " Ra = 5e9.")
    assert (a["suggested_mesh"]["domain_x"], a["suggested_mesh"]["domain_y"]) == (0.1, 1.5)
    assert any("sizes are kept" in n for n in notes)


def test_a_cavity_heated_from_below_is_reported():
    a, _ = sanitize_analysis(_model(), "Rayleigh-Bénard convection in a box heated from below")
    assert any("from below" in u for u in a["unsupported"])
    assert not any("from below" in u for u in sanitize_analysis(_model(), TEXT)[0]["unsupported"])


def test_mesh_and_iterations_of_a_tall_cavity():
    a, _ = sanitize_analysis(_model(), TEXT)
    ctx = Buoyant()._build_context(a)
    assert ctx["n_iterations"] == 10000
    height, width = 1.5 / ctx["ny"], 0.1 / ctx["nx"]
    assert 3.5 < height / width <= 4.05 and "_wall_cell" not in ctx
    square = Buoyant()._build_context(copy.deepcopy(BSF_ANALYSIS) | {"turb_model": "laminar", "characteristic_length": 0.02})
    assert (square["nx"], square["ny"]) == (50, 50) and "n_iterations" not in square


_SQUARE = "Natural convection of air in a square cavity, 1 m high and 1 m wide, hot wall 40 °C, cold wall 20 °C."


@pytest.mark.parametrize("model, text, own, expected", [
    ("kEpsilon", _SQUARE, None, "kOmegaSST"),
    ("kEpsilon", _SQUARE + " Use the k-epsilon model.", None, "kEpsilon"),
    ("kOmegaSST", _SQUARE + " Use k-ε.", None, "kEpsilon"),
    ("laminar", _SQUARE, None, "laminar"),
    ("SpalartAllmaras", _SQUARE, None, "SpalartAllmaras"),
    ("kEpsilon", None, None, "kEpsilon"),                                  # no text: the analysis is the request
    ("kEpsilon", _SQUARE, "imported_mesh", "kEpsilon"),                    # its wall cells are what they are
])
def test_k_omega_sst_is_the_default_of_a_heated_cavity(model, text, own, expected):
    a, notes = sanitize_analysis(_model(turb_model=model), text, own_geometry=own)
    assert a["turb_model"] == expected
    assert any(n.startswith("Heated cavity: k-ω SST") for n in notes) == (model == "kEpsilon" and expected == "kOmegaSST")


# ── Imported meshes ──────────────────────────────────────────────────────────

def _p(name, **more):
    return Patch(name, 10, 1.0, (1.0, 0.0, 0.0), **more)


def test_roles_that_the_description_gives():
    patches = [_p(f"group_{i}", group=str(i)) for i in range(1, 6)] + [_p("lid")]
    said = stated_roles(patches, "In the mesh, group 3 is the cold wall at 12.4 °C, group 1 is the hot wall, groups 2 and 4 "
                                 "are adiabatic walls and group 5 is the two flat sides.")
    assert said == {"group_1": "hot_wall", "group_2": "wall", "group_3": "cold_wall", "group_4": "wall", "group_5": "empty"}
    assert stated_roles(patches, "The group is hot. Air enters on the left.") == {}


@pytest.mark.parametrize("text, solver", [
    (TEXT, "buoyantSimpleFoam"), ("Natural convection with an inlet at 0.1 m/s", "simpleFoam"), ("Air in a duct", "simpleFoam"),
])
def test_natural_convection_on_an_own_mesh_has_no_inlet(text, solver):
    raw = _model(solver="simpleFoam", geometry_type="channel")
    raw["boundary_conditions"].append({"patch_name": "inlet", "type": "patch", "values": {"U": [0.1, 0.0, 0.0]}})
    a, notes = sanitize_analysis(raw, text, own_geometry="imported_mesh")
    assert a["solver"] == solver and a["geometry_type"] == "imported_mesh"
    assert any("without any inlet" in n for n in notes) is (solver == "buoyantSimpleFoam")


def test_flat_sides_are_never_silently_walls(monkeypatch):
    sides = _p("sides", flat_side=True)
    assert map_roles([sides])[0] == {"sides": "empty"}
    monkeypatch.setattr("app.mesh_import.llm_roles", lambda *a, **k: {"sides": "wall"})
    roles, notes = map_roles([sides], "", backend="ollama")
    assert roles == {"sides": "empty"} and any("one cell thick" in n for n in notes)


@pytest.mark.openfoam
@pytest.mark.skipif(not shutil.which("ideasUnvToFoam"), reason="OpenFOAM not found")
def test_a_mesh_with_numbered_groups_runs(tmp_path):
    from app.foam_to_unv import polymesh_to_unv
    a, _ = sanitize_analysis(_model(suggested_mesh={"nx": 10, "ny": 40}), TEXT)
    Buoyant().generate(a, tmp_path / "box")
    subprocess.run(["blockMesh", "-case", str(tmp_path / "box")], check=True, capture_output=True)
    unv = tmp_path / "numbered.unv"
    polymesh_to_unv(tmp_path / "box", unv, rename={"hotWall": "1", "top": "2", "coldWall": "3", "bottom": "4", "frontAndBack": "5"})
    lines = unv.read_text().rstrip().split("\n")              # and a numbered group of volumes, as SALOME writes it
    cells = range(1, 401)
    lines[-1:] = [f"{9:10d}" + f"{0:10d}" * 6 + f"{len(cells):10d}", "5",
                  *("".join(f"{8:10d}{e:10d}{0:10d}{0:10d}" for e in (i, i + 1)) for i in cells[::2]), "    -1"]
    unv.write_text("\n".join(lines) + "\n")
    mesh = import_unv(unv)
    assert {p.group for p in mesh.patches} >= {"1", "2", "3", "4"} and any("starts with a digit" in n for n in mesh.notes)
    roles, _ = map_roles(mesh.patches, "Group 1 is the hot wall, group 3 is the cold wall.")
    assert check_roles(roles, "buoyantSimpleFoam", mesh) == []
    case = tmp_path / "case"
    GENERATORS["buoyantSimpleFoam"]().generate(attach(a, mesh, apply_roles(mesh, roles)), case)
    assert re.search(r"group_1\s*\{[^}]*320\.45", (case / "0/T").read_text())
    control = case / "system/controlDict"
    control.write_text(re.sub(r"endTime\s+[\d.]+;", "endTime 3;", control.read_text()))
    run = subprocess.run(["buoyantSimpleFoam", "-case", str(case)], capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stdout[-1500:] + run.stderr[-1500:]
