"""The notes the language model adds to its answer, kept only where the final case agrees with them.

The model writes them before the app checks its answer: "inlet assumed uniform" stayed on the page although the case
had the developed profile, and "geometry_type set to channel" although it used the user's own mesh.
"""

from __future__ import annotations

import re


class FromText(str):
    """A note of the app on something it took from the description; not a correction."""


_PLAIN = {"geometry_type": "geometry", "turb_model": "turbulence model", "is_transient": "time dependence", "T_ref": "reference temperature",
          "p_ref": "reference pressure", "characteristic_length": "reference length", "characteristic_velocity": "reference speed",
          "kEpsilon": "k-ε", "kOmegaSST": "k-ω SST", "SpalartAllmaras": "Spalart-Allmaras"}
_MODELS = {"kEpsilon": re.compile(r"k[- ]?(?:epsilon|ε)", re.I), "kOmegaSST": re.compile(r"k[- ]?(?:omega|ω)|\bSST\b", re.I),
           "SpalartAllmaras": re.compile(r"spalart", re.I)}
_SAYS = re.compile(r"\b(?:assum\w*|treat\w*|set|used|using|uses|chosen|selected|model+ed|solved|approximated|considered|is|are|as|due)\b", re.I)
_FOLLOWS = re.compile(r"^(?:however|this|these|that|it|therefore|thus|hence|so|but|for example|consider)\b", re.I)
_THE_MESH = re.compile(r"\bcells?\b|\bblockMesh\b|\bmesh (?:size|type|count|resolution|density)\b", re.I)
_FORMAT = re.compile(r",?\s*\b(?:due to|as per|per|because of|to (?:strictly )?(?:comply|conform|fit|match)(?: with| to)?|within)\s[^.;,]*"
                     r"\b(?:schema|enum(?:s|eration)?)\b[^.;,]*", re.I)
_OPTIONS = re.compile(r"\b(?:the |available |allowed |standard |strict |output |solver )*\b(?:schema|enum(?:s|eration)?)\b"
                      r"(?: (?:solvers?|enum(?:s|eration)?|list|options?|choices)\b)*", re.I)
_UNAVAILABLE = re.compile(r"\b(?:request\w*|mapped|maps|substitut\w*|replaced|not\b.{0,30}(?:support|available|standard))", re.I)
_A_SHAPE = (r"(?:channel|pipe|duct|cavity|box|cylinder|step|backstep|t[-_ ]junction|airfoil|plate|obstacle|domain)")
_NOT_MY_GEOMETRY = re.compile(
    rf"\bgeometry[_ ]type\b|\bprox(?:y|ies)\b|\b(?:approximated|modell?ed|treated|represented|simplified|mapped)\b[^.;]*\b{_A_SHAPE}\b|"
    rf"\b{_A_SHAPE} (?:geometry|setup|dimensions?|size|length|width|height)\b", re.I)


def _another_solver(s: str, solver: str | None) -> bool:
    """It names another solver as the one used; that a requested one is not available stays worth saying."""
    named = re.findall(r"\b[a-z]\w*Foam\b", s)
    return bool(named) and solver not in named and not _UNAVAILABLE.search(s)


def _contradicts(s: str, a: dict) -> bool:
    from app.generators.base import GEOMETRY_PATCHES
    from app.schema import GEOMETRIES
    solver, geometry = a.get("solver"), a.get("geometry_type")
    model = "laminar" if solver == "interFoam" else a.get("turb_model")
    says = bool(_SAYS.search(s))
    named = [m for m, rx in _MODELS.items() if rx.search(s)]
    if named and model not in named:
        return True
    laminar, turbulent = re.search(r"\blaminar\b", s, re.I), re.search(r"\bturbulent\b", s, re.I)
    if says and (laminar and not turbulent and model != "laminar" or turbulent and not laminar and model == "laminar"):
        return True
    steady, in_time = re.search(r"(?<![\w-])steady\b", s, re.I), re.search(r"\b(?:transient|unsteady|time-dependent)\b", s, re.I)
    if says and (steady and not in_time and a.get("is_transient") or
                 re.search(r"\bassum\w*", s, re.I) and in_time and not steady and not a.get("is_transient")):
        return True
    profile = a.get("inlet_profile")
    if re.search(r"\b(?:inlet|velocity|profile)\b", s, re.I) and (
            profile == "developed" and re.search(r"\buniform\b", s, re.I) or
            profile == "uniform" and says and re.search(r"\binlet\b[^.;]*\bfully[- ]developed\b|\bfully[- ]developed\b[^.;]*\binlet\b", s, re.I)
            and not re.search(r"\blength|\blong\b", s, re.I)):
        return True
    if geometry in ("imported_mesh", "stl_import"):
        return bool(_NOT_MY_GEOMETRY.search(s))
    said = re.search(r"\bgeometry\b[^.;]{0,60}", s, re.I)
    shapes = [g for g in GEOMETRIES if said and re.search(rf"\b{re.sub('_', '[-_ ]', g)}\b", said[0], re.I)]
    if shapes and geometry not in shapes and says:
        return True
    roles = {p["role"] for p in GEOMETRY_PATCHES.get(geometry) or ()}
    return bool(roles and "inlet" not in roles and re.search(r"\binlets?\b|\boutlets?\b", s, re.I))


def _in_plain_words(s: str) -> str:
    s = re.sub(r"\bthe app's options (?=does|supports|requires|only|allows)", "the app ", _OPTIONS.sub("the app's options", _FORMAT.sub("", s)))
    for name, words in _PLAIN.items():
        s = re.sub(rf"\b{name}\b", words, s)
    return re.sub(r"\b[a-z]+(?:_[a-z]+)+\b", lambda m: m[0].replace("_", " "), s)


def assumptions(analysis: dict) -> list[str]:
    """The model's notes that hold for *analysis* as it is now, without the names of the answer format."""
    out = []
    for note in analysis.get("warnings") or []:
        kept, dropped = [], False
        for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z])", str(note).strip()):
            if dropped and _FOLLOWS.search(sentence):
                continue
            dropped = _another_solver(sentence, analysis.get("solver"))
            parts = [] if dropped else [p for p in re.split(r"(?<=;)\s+", sentence)
                                        if not _THE_MESH.search(p) and not _contradicts(p, analysis)]
            dropped = not parts
            kept += parts
        text = _in_plain_words(" ".join(kept)).rstrip("; ")
        if text:
            text = (text if re.match(r"\w*Foam\b|k-", text) else text[0].upper() + text[1:]) + ("" if text[-1] in ".!?" else ".")
            if text not in out:
                out.append(text)
    return out
