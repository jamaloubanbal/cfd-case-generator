"""How the description wants the flow computed: to a steady state, or over a given time."""

from __future__ import annotations

import re

# "steady" said of the flow or the solution; not of what comes in ("a steady wind"), nor of a state it reaches in time
_STEADY = re.compile(r"(?<![\w-])steady(?:[- ]state)?\b(?![- ]+(?:inlet|inflow|velocit|speed|stream|wind|heat|supply|rotation))", re.I)
_NOT_YET = re.compile(r"\b(?:until|till|reach(?:es|ed|ing)?|approach(?:es|ing)?|towards?|becom(?:es|ing)|not|never|non|quasi|before|"
                      r"develops? (?:in)?to|no)\b[^.;,]{0,25}$", re.I)
_IN_THE_END = re.compile(r"^[^.;,]{0,15}\b(?:reached|attained|established|sets in)\b", re.I)
_IN_TIME = re.compile(r"\b(?:transient|unsteady|time[- ](?:dependent|accurate|step)|evolution|puffing|shed(?:s|ding)?|oscillat\w*|"
                      r"periodic\w*|pulsat\w*|puls(?:e|es|ing)|vortex street|start[- ]?up|pimpleFoam|pisoFoam|icoFoam)\b", re.I)

_NUMBER = r"(?<![\w.])(\d+(?:\.\d+)?(?:e[-+]?\d+)?|\.\d+|an?|one|two|three|five|ten)"
_UNIT = r"(ms|milliseconds?|s|secs?|seconds?|min|minutes?|hours?|h)\b(?!\s*[-⁻^/])"
_WORDS = {"a": 1.0, "an": 1.0, "one": 1.0, "two": 2.0, "three": 3.0, "five": 5.0, "ten": 10.0}
_SECONDS = {"ms": 1e-3, "mi": 60.0, "s": 1.0, "h": 3600.0}
_DURATION = re.compile(
    r"(?:\b(?:simulat\w*|run|runs|comput\w*|calculat\w*|solve|model)\b(?:"
    r"(?:[^.;]|\.(?=\d)){0,150}?\b(?:for|over|during|until|till)\s+(?:t\s*=\s*)?|"           # simulate … for 2 s
    r"[^.;\d]{0,30}?)|"                                                                     # simulate the first 2 s
    r"\bduration\s*(?:of|=|:|is)?\s*|\b(?:until|till|to)\s+t\s*=\s*)"
    r"(?:the\s+)?(?:first\s+)?(?:about\s+)?" + _NUMBER + r"\s*-?" + _UNIT, re.I)
_END = re.compile(                                                                          # the unit may be left out
    r"(?:\b(?:end|final|total|simulation|simulated|physical)\s*time\s*(?:of|=|:|is)?\s*|"
    r"\bfrom\s+(?:time|t)?\s*=?\s*0(?:\.0*)?\s*(?:s|seconds)?\s+(?:to|until|till)\s+(?:time|t)?\s*=?\s*)"
    r"(?<![\w.])(\d+(?:\.\d+)?(?:e[-+]?\d+)?)(?:\s*" + _UNIT + r"|(?=\s*(?:[.,;)]|$|with\b|and\b)))", re.I)
_NOT_THE_END = re.compile(r"\b(?:every|each|per|step|interval|deltaT|write|after|within|response|period)\b", re.I)


def wants_steady(description: str | None) -> bool:
    """The description asks for a steady flow and says nothing that needs a flow in time."""
    text = description or ""
    if _IN_TIME.search(text) or stated_duration(text):
        return False
    return any(not _NOT_YET.search(text[:m.start()]) and not _IN_THE_END.search(text[m.end():]) for m in _STEADY.finditer(text))


def stated_duration(description: str | None) -> float | None:
    """The simulated time asked for, in seconds; None when there is none or more than one."""
    found = set()
    for m in (*_DURATION.finditer(description or ""), *_END.finditer(description or "")):
        if _NOT_THE_END.search(m.group(0)):
            continue
        number, unit = m.group(1).lower(), (m.group(2) or "s").lower()
        scale = _SECONDS["ms" if unit.startswith(("ms", "milli")) else "mi" if unit.startswith("mi") else unit[0]]
        value = (_WORDS[number] if number in _WORDS else float(number)) * scale
        if value > 0:
            found.add(value)
    return found.pop() if len(found) == 1 else None
