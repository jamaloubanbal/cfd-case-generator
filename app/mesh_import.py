"""
Import a mesh made in SALOME (or any tool that writes I-DEAS universal files, .unv).

    mesh = import_unv("my_mesh.unv")                 # converts with OpenFOAM's ideasUnvToFoam
    roles = map_roles(mesh.patches, description, backend="gemini")   # LLM; heuristic fallback
    mesh = apply_roles(mesh, roles)                  # sets OpenFOAM patch types

Boundary groups defined in SALOME become patches.  Each patch needs a role (inlet, outlet,
wall, …) for the boundary conditions; the LLM infers it from the group names and the problem
description, a keyword heuristic covers the no-LLM case, and the user can correct it.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from app.mesh_slice import prepare_slice
from app.postprocess import FoamCase


def mesh_hint(mesh: "ImportedMesh") -> str:
    """Analysis hint with the mesh's dimensions, so the LLM picks a sensible length scale."""
    from app.postprocess.cut import flat_axis
    x0, x1, y0, y1, z0, z1 = mesh.bbox
    try:
        k = flat_axis(FoamCase(mesh.poly_mesh.parent.parent))
    except FileNotFoundError:                         # a hint only: its absence must not stop the analysis
        k = None
    if any(p.slice_side for p in mesh.patches):
        length = ("the diameter the user names (of the pipe, nozzle or body), otherwise twice the radius of the inlet. The mesh "
                  "is a thin slice around an axis, so the case is axisymmetric: do not use its thickness or an area")
    elif k is None:
        length = ("the diameter of a round pipe, the hydraulic diameter of any other inlet (≈ square root of the inlet area "
                  "for a square duct)")
    else:                                             # its thickness is arbitrary, and so is every area that includes it
        thickness = mesh.bbox[2 * k + 1] - mesh.bbox[2 * k]
        heights = ", ".join(f"'{p.name}' {p.area / thickness:.4g} m" for p in mesh.patches
                            if abs(p.normal[k]) < 0.5 < np.linalg.norm(p.normal))      # (not both flat sides in one group)
        length = (f"the size the user names (such as a step height or a body's diameter), otherwise the height of the inlet. "
                  f"The mesh is one cell thick along {'xyz'[k]}, so the case is 2-D: do not use its thickness or an area. "
                  f"Lengths of the groups in the 2-D plane: {heights}. So: the height of the inlet")
    groups = "; ".join(f"'{p.name}' area {p.area:.4g} m² facing ({p.normal[0]:.2f}, {p.normal[1]:.2f}, "
                       f"{p.normal[2]:.2f})" for p in mesh.patches)
    return (f"\n\n[Note: the user supplies their own mesh (made in SALOME), {mesh.n_cells} cells, "
            f"extent {x1 - x0:.4g} × {y1 - y0:.4g} × {z1 - z0:.4g} m. Boundary groups: {groups}. "
            "Choose the solver, fluid, flow model and inlet speed. Use as characteristic_length the "
            f"following: {length} for internal flow, or the body size for external flow, not the domain length. Name the inlet "
            "boundary condition 'inlet' and the outlet 'outlet'. Set geometry_type to 'channel' (the "
            "geometry comes from the mesh). Natural convection between a hot and a cold wall, without a flow through the mesh, is "
            "different: solver buoyantSimpleFoam, geometry_type 'cavity', no inlet and no inlet speed, the temperatures on 'hotWall' "
            "and 'coldWall', and the distance between these two walls as characteristic_length.]")


ROLES = ("inlet", "outlet", "wall", "symmetry", "empty", "hot_wall", "cold_wall")
_OF_TYPE = {"inlet": "patch", "outlet": "patch", "wall": "wall", "hot_wall": "wall",
            "cold_wall": "wall", "symmetry": "symmetryPlane", "empty": "empty"}
_MACRO_ROLE = {"empty": "frontAndBack"}          # role names used by the BC macros

_CONTROL_DICT = """FoamFile { version 2.0; format ascii; class dictionary; object controlDict; }
application simpleFoam; startTime 0; endTime 1; deltaT 1; writeControl timeStep; writeInterval 1;
"""


@dataclass
class Patch:
    name: str
    n_faces: int
    area: float
    normal: tuple[float, float, float]     # mean outward unit normal
    role: str | None = None
    planar: bool = True                    # every face has the same normal
    diameter: float | None = None          # of a flat round group [m]
    slice_side: bool = False               # one of the two flat sides of a thin slice around an axis
    group: str | None = None               # its group in the file, when the import split or renamed that group
    flat_side: bool = False                # holds one or both flat sides of a 2-D mesh one cell thick


@dataclass
class ImportedMesh:
    poly_mesh: Path                        # directory holding the converted constant/polyMesh
    patches: list[Patch]
    n_cells: int
    bbox: tuple[float, float, float, float, float, float]
    notes: list[str] = field(default_factory=list)
    non_ortho: float | None = None         # largest non-orthogonality, degrees (None: not measured)


def max_non_orthogonality(case: FoamCase) -> float:
    """Largest angle (degrees) between a face's normal and the line joining its two cell centres."""
    nb = case.neighbour
    if not nb.size:
        return 0.0
    d = case.cell_centres[nb] - case.cell_centres[case.owner[:nb.size]]
    s = case.face_areas[:nb.size]
    cos = np.einsum("ij,ij->i", d, s) / (np.linalg.norm(d, axis=1) * np.linalg.norm(s, axis=1))
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))).max())


def round_diameter(case: FoamCase, patch: str) -> float | None:
    """Diameter of a patch that is a flat disc (its corners are on the circle); None for any other shape."""
    faces = case.patch_faces(patch)
    sf = case.face_areas[faces]
    area = np.linalg.norm(sf, axis=1)
    total = area.sum()
    if not total > 0 or np.linalg.norm(sf.sum(axis=0)) < 0.999 * total:
        return None
    centre = area @ case.face_centres[faces] / total
    corners = case.points[np.unique(np.concatenate(case.faces[faces]))]
    radius = float(np.linalg.norm(corners - centre, axis=1).max())
    return 2 * radius if 0.85 < total / (np.pi * radius ** 2) < 1.02 else None       # (a square: 0.64)


def _size(metres: float) -> str:
    return f"{metres * 1000:.3g} mm" if metres < 0.01 else f"{metres * 100:.3g} cm" if metres < 1 else f"{metres:.3g} m"


def wrong_pipe_size(diameters: dict[str, float | None], description: str | None) -> str | None:
    """A sentence when no round group of the mesh ({name: diameter}) has the pipe diameter of the description: the
    text or the mesh is then probably that of another case, or the mesh is in another unit."""
    from app.sanitize import stated_pipe_diameter
    want, found = stated_pipe_diameter(description), {n: d for n, d in diameters.items() if d}
    if not want or not found or any(abs(d / want - 1) < 0.1 for d in found.values()):
        return None
    sizes = ", ".join(f"'{n}' is {_size(d)} wide" for n, d in list(found.items())[:4])
    ratio = next(iter(found.values())) / want
    unit = next((u for r, u in ((1000, "millimetres"), (100, "centimetres"), (39.37, "inches")) if abs(ratio / r - 1) < 0.02), None)
    return (f"the description gives a pipe diameter of {_size(want)}, but in the mesh {sizes}. "
            + (f"The mesh seems to be drawn in {unit}: it must be in metres." if unit else
               "Check that the text and the mesh belong to the same case."))


def _readable_names(file: Path) -> dict[str, str]:
    """Rename patches (file 'boundary') or zones that OpenFOAM cannot read back (a name starting with a digit: SALOME
    groups are often just numbered, and every solver then stops while reading the mesh).  Returns {new: name in the file}."""
    text, renamed = file.read_text(), {}
    names = re.findall(r"\n[ \t]*(\S+)\s*\{", text[text.index("\n(") if "\n(" in text else 0:])
    for old in names:
        if re.match(r"[A-Za-z_]", old):
            continue
        new = "group_" + re.sub(r"[^\w.-]", "_", old)
        while new in names or new in renamed:
            new += "_"
        text = re.sub(rf"(\n[ \t]*){re.escape(old)}(\s*\{{)", rf"\g<1>{new}\g<2>", text, count=1)
        renamed[new] = old
    if renamed:
        file.write_text(text)
    return renamed


def _flat_side(n: np.ndarray, n_cells: int) -> bool:
    """Do these faces (unit normals *n*) cover one or both flat sides of a mesh one cell thick along x, y or z?"""
    if len(n) not in (n_cells, 2 * n_cells) or n_cells < 2:
        return False
    along = np.abs(n[0]).argmax()
    if not (np.abs(n[:, along]) > 1 - 1e-9).all():
        return False
    both = abs(float(n[:, along].sum()))                      # the two sides face opposite ways
    return both > n_cells - 0.5 if len(n) == n_cells else both < 0.5


def _gmsh_groups(unv: Path) -> None:
    """Gmsh writes its groups as dataset 2477, which ideasUnvToFoam skips; it reads 2467, the same record layout."""
    data = unv.read_bytes()
    read = re.sub(rb"(?m)^( *-1[ \r]*\n *)2477(?=[ \r]*$)", rb"\g<1>2467", data) if b"2477" in data else data
    if read != data:
        unv.write_bytes(read)


def import_unv(unv: str | Path | bytes, name: str = "mesh") -> ImportedMesh:
    """Convert a .unv file to an OpenFOAM polyMesh in a temporary directory and describe it."""
    if not shutil.which("ideasUnvToFoam"):
        raise RuntimeError("OpenFOAM's ideasUnvToFoam was not found: source OpenFOAM's etc/bashrc first.")
    work = Path(tempfile.mkdtemp(prefix="cfdgen_mesh_"))
    (work / "system").mkdir()
    (work / "system" / "controlDict").write_text(_CONTROL_DICT)
    src = work / f"{re.sub(r'[^A-Za-z0-9_.-]', '_', name)}.unv"
    if isinstance(unv, bytes):
        src.write_bytes(unv)
    else:
        shutil.copy(unv, src)
    _gmsh_groups(src)
    proc = subprocess.run(["ideasUnvToFoam", src.name], cwd=work, capture_output=True, text=True)
    boundary = work / "constant" / "polyMesh" / "boundary"
    if proc.returncode != 0 or not boundary.exists():
        tail = "\n".join((proc.stdout + proc.stderr).splitlines()[-15:])
        raise ValueError(f"ideasUnvToFoam could not convert the file:\n{tail}")

    renamed = _readable_names(boundary)
    for zones in boundary.parent.glob("*Zones"):              # groups of volumes, and of faces inside the mesh
        _readable_names(zones)
    before = set(FoamCase(work).boundary)
    sides, note = prepare_slice(work)
    case = FoamCase(work)
    pts = case.points
    patches = []
    for pname, b in case.boundary.items():
        sl = case.patch_faces(pname)
        sf = case.face_areas[sl]
        total = sf.sum(axis=0)
        area = float(np.linalg.norm(sf, axis=1).sum())
        mag = np.linalg.norm(total)
        normal = tuple(float(c) for c in (total / mag if mag > 1e-12 * max(area, 1e-30) else (0.0, 0.0, 0.0)))
        n = sf / np.linalg.norm(sf, axis=1, keepdims=True)
        planar = bool(len(n)) and bool((((n - n[0]) ** 2).sum(axis=1) < 1e-16).all())   # as symmetryPlane checks it
        group = pname if pname in before else pname.rsplit("_", 1)[0]
        group = renamed.get(group, group)
        patches.append(Patch(pname, b["nFaces"], area, normal, planar=planar, diameter=round_diameter(case, pname),
                             slice_side=pname in sides, group=group if group != pname else None, flat_side=_flat_side(n, case.n_cells)))
    notes = [note] if note else []
    if renamed:
        notes.append("OpenFOAM cannot read a group name that starts with a digit: " + ", ".join(
            f"'{old}' is now '{new}'" for new, old in renamed.items()) + ".")
    if "defaultFaces" in case.boundary:
        notes.append("Some boundary faces belong to no group of the mesh; they were put in 'defaultFaces'. "
                     "Give every boundary a group in SALOME (a physical surface in Gmsh), or assign 'defaultFaces' a role.")
    bbox = (*pts.min(axis=0), *pts.max(axis=0))
    bbox = (bbox[0], bbox[3], bbox[1], bbox[4], bbox[2], bbox[5])
    return ImportedMesh(work / "constant" / "polyMesh", patches, case.n_cells,
                        tuple(float(v) for v in bbox), notes, max_non_orthogonality(case))


# ── Assigning boundary roles ─────────────────────────────────────────────────

_KEYWORDS = [  # (role, regex on the lower-case group name) — English, French, common CFD names
    ("empty", r"front|back|empty|avant|arriere|frontandback|span"),
    ("symmetry", r"sym|farfield|far_field|slip"),
    ("hot_wall", r"hot|chaud|heat"),
    ("cold_wall", r"cold|froid|cool"),
    ("inlet", r"inlet|inflow|entr(e|é)e|entry|in\b|^in_|_in$|admission|source"),
    ("outlet", r"outlet|outflow|sortie|exit|out\b|^out_|_out$|pressure"),
    ("wall", r"wall|paroi|mur|hull|body|surface|obstacle|cylind|airfoil|blade|solid|bottom|top|side"),
]


def heuristic_roles(patches: list[Patch]) -> dict[str, str]:
    """Roles from group names alone; anything unrecognised becomes a wall."""
    roles = {}
    for p in patches:
        name = p.name.lower()
        roles[p.name] = next((r for r, rx in _KEYWORDS if re.search(rx, name)), "wall")
        if p.flat_side and roles[p.name] == "wall":       # "sides": walls there would stop a 2-D flow
            roles[p.name] = "empty"
        if p.slice_side and roles[p.name] == "wall":      # the same for the flat sides of a slice around an axis
            roles[p.name] = "symmetry"
    return roles


_NAMES = r"['\"“‘]?[\w.-]*\w['\"”’]?"
_GROUP_IS = re.compile(rf"\b(?:groupe?s?|patch(?:es)?|boundar(?:y|ies))\s+({_NAMES}(?:\s*(?:,|and|et|&)\s*{_NAMES})*)\s*"
                       r"(?:is|are|est|sont|=|:)\s*((?:(?!\b(?:and|et)\s+(?:the\s+)?(?:groupe?s?|patch|boundar))(?:[^,;.\n]|[.,](?=\d)))+)", re.I)
_WORDS = [  # (role, what the text calls such a group)
    ("empty", r"\bempty\b|\bflat (?:sides?|faces?)|\bfront\b|\bback\b|2-?D (?:sides?|planes?)"),
    ("symmetry", r"symmetr|free[- ]?slip|slip wall"),
    ("wall", r"adiabatic|insulated|isol[ée]e?|adiabatique"),
    ("hot_wall", r"\bhot\b|\bheated\b|\bwarm\b|chaud"),
    ("cold_wall", r"\bcold\b|\bcooled\b|froid"),
    ("inlet", r"\binlet\b|\binflow\b|entr[ée]e"),
    ("outlet", r"\boutlet\b|\boutflow\b|\bexit\b|sortie"),
    ("wall", r"\bwalls?\b|paroi"),
]


def stated_roles(patches: list[Patch], description: str) -> dict[str, str]:
    """Roles that the description itself gives: "group 3 is the cold wall", "groups 2 and 4 are adiabatic walls"."""
    said: dict[str, set[str]] = {}
    for m in _GROUP_IS.finditer(description or ""):
        role = next((r for r, rx in _WORDS if re.search(rx, m[2], re.I)), None)
        for name in re.split(r"\s*(?:,|&|\band\b|\bet\b)\s*", m[1]) if role else ():
            said.setdefault(name.strip("'\"“”‘’").lower(), set()).add(role)
    out = {}
    for p in patches:
        roles = {r for n in {p.name.lower(), (p.group or p.name).lower()} for r in said.get(n, ())}
        if len(roles) == 1:
            out[p.name] = roles.pop()
    return out


ROLE_SCHEMA = {
    "type": "object",
    "properties": {"patches": {"type": "array", "items": {
        "type": "object",
        "properties": {"name": {"type": "string"},
                       "role": {"type": "string", "enum": list(ROLES)},
                       "reason": {"type": "string"}},
        "required": ["name", "role", "reason"], "additionalProperties": False}}},
    "required": ["patches"],
    "additionalProperties": False,
}

_ROLE_SYSTEM = """\
You assign boundary-condition roles to the boundary patches of a CFD mesh made in SALOME.
Patch names are the user's group names, possibly in French (entrée = inlet, sortie = outlet,
paroi = wall). Each patch has its face count, area and mean outward normal.
Roles: inlet (flow enters), outlet (flow leaves), wall (no-slip solid), symmetry (slip or far
field), empty (front/back planes of a one-cell-thick 2-D mesh), hot_wall / cold_wall (heated or
cooled walls in natural convection). Use the problem description to decide. A flow normally
needs at least one inlet and one outlet unless it is natural convection in a closed cavity.
Return one entry per patch, with the exact patch name.
"""


def llm_roles(patches: list[Patch], description: str, backend: str, model: str | None = None,
              api_key: str | None = None, base_url: str | None = None) -> dict[str, str]:
    from app.llm import ask_json
    lines = [f"- {p.name}{f' (group {p.group} in the description)' if p.group else ''}: {p.n_faces} faces, area {p.area:.4g} m², outward normal "
             f"({p.normal[0]:.2f}, {p.normal[1]:.2f}, {p.normal[2]:.2f})" for p in patches]
    answer = ask_json(_ROLE_SYSTEM, f"Problem: {description}\n\nPatches:\n" + "\n".join(lines),
                      ROLE_SCHEMA, backend=backend, model=model, api_key=api_key, base_url=base_url)
    names = {p.name for p in patches}
    return {e["name"]: e["role"] for e in answer.get("patches", [])
            if e.get("name") in names and e.get("role") in ROLES}


def map_roles(patches: list[Patch], description: str = "", backend: str | None = None,
              **llm_kwargs) -> tuple[dict[str, str], list[str]]:
    """Roles for every patch: the LLM if *backend* is given, the keyword heuristic otherwise
    (and for any patch the LLM skipped).  Returns (roles, notes)."""
    roles, notes, said = heuristic_roles(patches), [], stated_roles(patches, description)
    if backend:
        try:
            llm = llm_roles(patches, description, backend, **llm_kwargs)
        except Exception as exc:                    # LLM unavailable: keep the heuristic
            notes.append(f"LLM role mapping failed ({exc}); used the name-based heuristic.")
        else:
            for name, role in llm.items():
                if role != roles[name]:
                    notes.append(f"{name}: LLM chose '{role}' (name heuristic: '{roles[name]}').")
                roles[name] = role
            missing = [p.name for p in patches if p.name not in llm]
            missing = [n for n in missing if n not in said]
            if missing:
                notes.append("LLM gave no role for " + ", ".join(missing) + "; used the heuristic.")
    changed = [f"{n} = {r}" for n, r in said.items() if roles[n] != r]
    roles.update(said)
    if changed:
        notes.append("From the description: " + ", ".join(changed) + ".")
    for p in patches:
        if p.flat_side and roles[p.name] == "wall" and p.name not in said:
            roles[p.name] = "empty"
            notes.append(f"{p.name}: these are the flat sides of a mesh one cell thick, so 'empty' (2-D) instead of 'wall'.")
        if p.slice_side and roles[p.name] == "wall" and p.name not in said:
            roles[p.name] = "symmetry"
            notes.append(f"{p.name}: a flat side of a thin slice around an axis, so 'symmetry' (axisymmetric) instead of 'wall'.")
    return roles, notes


def check_roles(roles: dict[str, str], solver: str, mesh: ImportedMesh | None = None) -> list[str]:
    """Problems with a role assignment (empty list: usable).  With *mesh*, also whether the 'empty'
    groups (one or several) hold both flat sides of a mesh one cell thick."""
    values = list(roles.values())
    problems = []
    if solver == "buoyantSimpleFoam":
        if not ({"hot_wall", "cold_wall"} <= set(values)):
            problems.append("natural convection needs a hot_wall and a cold_wall")
    else:
        for need in ("inlet", "outlet"):
            if need not in values:
                problems.append(f"no {need} patch")
    if mesh is not None and "empty" in values:
        sides, rest = divmod(sum(p.n_faces for p in mesh.patches if roles.get(p.name) == "empty"), mesh.n_cells)
        if rest or sides not in (2, 4):                 # two faces per cell in 2-D, four in 1-D
            problems.append("'empty' needs both flat sides, front and back, of a mesh one cell thick")
    return problems


def apply_roles(mesh: ImportedMesh, roles: dict[str, str]) -> list[dict]:
    """Write the OpenFOAM patch types into the mesh and return patch descriptors for the
    case generator: {name, of_type, role, normal}."""
    boundary = mesh.poly_mesh / "boundary"
    text = boundary.read_text()
    out = []
    sides = [roles.get(p.name, "wall") for p in mesh.patches if p.slice_side]
    wedge = len(sides) == 2 and set(sides) <= {"symmetry", "empty"}      # both mean: nothing happens across the sides
    for p in mesh.patches:
        role = roles.get(p.name, "wall")
        of_type = _OF_TYPE[role]
        if role == "symmetry" and not p.planar:          # e.g. both sides in one group: symmetryPlane would stop
            of_type = "symmetry"
        if wedge and p.slice_side:
            role = of_type = "wedge"
        text = re.sub(rf"(\n\s*{re.escape(p.name)}\s*\{{[^}}]*?\btype\s+)\w+;", rf"\g<1>{of_type};", text)
        text = re.sub(rf"(\n\s*{re.escape(p.name)}\s*\{{[^}}]*?)\n\s*inGroups[^;]*;", r"\1", text)
        out.append({"name": p.name, "of_type": of_type, "role": _MACRO_ROLE.get(role, role),
                    "normal": list(p.normal), "area": p.area} | ({"group": p.group} if p.group else {}))
    boundary.write_text(text)
    return out


def attach(analysis: dict, mesh: ImportedMesh, patches: list[dict]) -> dict:
    """Return a copy of *analysis* that generates its case on the imported mesh."""
    if analysis.get("solver") == "interFoam":
        raise ValueError("Free-surface (interFoam) cases are not supported on imported meshes yet.")
    a = dict(analysis)
    a.update(geometry_type="imported_mesh", _mesh_dir=str(mesh.poly_mesh), _mesh_patches=patches,
             _mesh_bbox=mesh.bbox, _mesh_cells=mesh.n_cells, _mesh_non_ortho=mesh.non_ortho)
    return a
