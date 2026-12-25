"""
LLM backend integration for CFD problem analysis.

Supported backends
------------------
- ``claude``  — Anthropic Claude API (cloud, requires ANTHROPIC_API_KEY)
- ``ollama``  — Ollama local inference server (free, no key required)

Both backends receive the JSON schema from :mod:`app.schema` as a structured-
output constraint, so the response is always a parseable object of the right
shape.  Physical plausibility is checked separately by :mod:`app.sanitize`.

Public API
----------
    analyze_cfd_problem(user_description, backend, model, api_key) -> dict
    explain_case(analysis, user_description, backend, model, api_key) -> str
    list_ollama_models(base_url) -> list[str]
    ollama_is_reachable(base_url) -> bool
"""

from __future__ import annotations

import json
import os
import re
import sys
import time

import anthropic
import requests

from app.schema import ANALYSIS_SCHEMA, COMPACT_NOTE, MAX_ALTERNATIVES, alternatives, compact, expand

# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

#: Claude model used when none is given; override with the CFD_CLAUDE_MODEL env var.
DEFAULT_CLAUDE_MODEL = os.environ.get("CFD_CLAUDE_MODEL", "claude-opus-5-5")

#: Models that accept server-side refusal fallbacks and the ``effort`` setting.
#: For these, a request declined by a safety classifier is transparently
#: re-run on a fallback model instead of failing.
_FALLBACK_MODELS = frozenset({
    "claude-fable-5-2", "claude-fable-5-1",
    "claude-opus-5-5", "claude-opus-5",
    "claude-sonnet-5-5",
})
_FALLBACK_BETA = "server-side-fallback-2026-07-01"

_OLLAMA_BASE_URL = "http://localhost:11434"

#: Local model used when none is given; override with the CFD_OLLAMA_MODEL env var.
#: qwen2.5:7b follows the schema and physics rules noticeably better than mistral.
DEFAULT_OLLAMA_MODEL = os.environ.get("CFD_OLLAMA_MODEL", "qwen2.5:7b")

# ─────────────────────────────────────────────────────────────────────────────
# Analysis prompt (shared by both backends; the schema enforces the format)
# ─────────────────────────────────────────────────────────────────────────────

_SYSTEM_PROMPT = """\
You are an expert CFD engineer specialising in OpenFOAM (ESI v1912). The user describes a
CFD problem in plain language; analyse it and fill in the JSON object defined by the output
schema. Use SI units throughout.

Field meanings:
- fluid.nu: kinematic viscosity [m²/s] (air ≈ 1.5e-5, water ≈ 1e-6); fluid.rho: density [kg/m³].
- boundary_conditions: one entry per patch. values.U is the velocity vector [m/s] as
  [Ux, Uy, Uz]; values.T is temperature [K]; values.p pressure; values."alpha.water" the
  water volume fraction. Use null for fields that do not apply to the patch.
  Include at least an inlet, an outlet and a wall or symmetry patch. For a T-junction use
  patch names inlet1 (main inlet) and inlet2 (branch inlet, flow enters in -y).
- characteristic_length [m] (e.g. cylinder diameter, chord, cavity height) and
  characteristic_velocity [m/s]; Re and Ma based on them (null if not applicable).
- wall_roughness [m]: equivalent sand-grain roughness height k_s of the walls for turbulent
  flow (e.g. commercial steel 4.5e-5, cast iron 2.6e-4, concrete 1e-3); null for smooth walls.
- T_ref [K] and p_ref [Pa]: freestream temperature and outlet pressure (required for
  rhoSimpleFoam, null otherwise unless known).
- geometry_params: lengths in metres for the chosen geometry only; null for anything not
  stated or not relevant — the generator then uses a sensible default.
    channel_length/channel_height: domain size. branch_width/branch_height: T-junction branch.
    obstacle_width/obstacle_height: rectangular obstacle. step_height/step_x: backward step.
    cylinder_radius/cx/cy: cylinder radius and centre. pipe_radius/pipe_length: pipe.
    chord/thickness/r_far/wake_length: airfoil (defaults 12 % chord, 15 chords, 10 chords).
    flat_plate: channel_length = plate length, channel_height = height of the domain above it.
    source_radius: plume source radius; channel_length/channel_height: the plume domain's
    radius (axis to open side) and height.
    dambreak: channel_length/channel_height = the tank; x_water/y_water = width and height of
    the water column at the start. Never put the water's size in the tank's.
- shapes: only for geometry "shapes_2d", else null. A 2-D channel from x = 0 (inlet) to
  length (outlet), y = 0 to height (walls), with obstacles inside it: "rectangle" (center,
  width, height, angle_deg; a diamond is a square at 45
  degrees whose side is its size across, corner to corner, divided by 1.414), "circle" (center, radius)
  or "polygon" (vertices, in order). Unused obstacle fields are null. Obstacles must not
  touch each other or the channel walls. Name the patches inlet, outlet, walls, obstacles.

Solver choice:
- rhoSimpleFoam: steady compressible flow (Ma above ~0.3, or described as high-speed,
  transonic or supersonic).
- simpleFoam: steady incompressible single-phase flow. A lid-driven cavity is simpleFoam
  on the "cavity" geometry: give the moving "top" wall its velocity, e.g. U = [1, 0, 0].
- pimpleFoam: transient incompressible flow (e.g. vortex shedding).
- buoyantSimpleFoam: ONLY when buoyancy from temperature differences is the primary driver.
  Forced flow with heat transfer uses simpleFoam. Two geometries:
  "cavity" for natural convection in a closed box (give hotWall/coldWall T values), and
  "plume" for hot (or light) gas rising from a round source, vent, hole or nozzle into open
  surroundings: give the inlet patch its U (upwards, [0, w, 0]) and T, and an "ambient"
  patch with the surrounding T. Plumes use kOmegaSST.
- interFoam: two-phase liquid/gas free-surface flow. Always uses the "dambreak" geometry;
  add an atmosphere patch for the open top.

Turbulence model: laminar when the flow is laminar — pipe Re < 2300, channel Re < ~2000 (based on height), 2-D cylinder Re < ~190, natural convection Ra < ~1e8 — and otherwise a RANS model: kEpsilon for internal flows, forced heat transfer, jets, T-junctions; kOmegaSST for natural convection in a heated cavity;
kOmegaSST for external aerodynamics, separation, adverse pressure gradients (backstep,
obstacles, rhoSimpleFoam); SpalartAllmaras for attached external aero at moderate Re.
Not SpalartAllmaras for buoyancy-driven flow. interFoam ignores the model (laminar).

Geometry: channel (duct or general external flow without a circular body), cavity,
t_junction, rectangular_obstacle (bluff body in a channel), backstep (sudden expansion),
dambreak, cylinder (2-D circular cylinder in cross-flow), pipe (axisymmetric internal pipe
flow), airfoil (wing section, blade, NACA profile), plume (axisymmetric buoyant plume or
jet from a round source on the floor, open sides and top), flat_plate (boundary layer on a
flat plate in a uniform stream: Blasius, zero-pressure-gradient boundary layer),
shapes_2d (2-D flow in a channel past obstacles that no other geometry matches: several
obstacles, a diamond, triangle or other polygon, an off-centre or rotated body; fill
"shapes").

When information is missing, make a physically reasonable assumption and record it in
warnings.
"""


# ─────────────────────────────────────────────────────────────────────────────
# Shared helpers
# ─────────────────────────────────────────────────────────────────────────────

def _extract_json(raw: str) -> dict:
    """Parse JSON from a raw model response, stripping markdown fences if present.

    Raises
    ------
    json.JSONDecodeError
        If the cleaned string is not valid JSON.
    """
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(line for line in lines if not line.startswith("```"))
    return json.loads(text)


def _response_text(message) -> str:
    """Return the text of a Messages API response (skipping thinking blocks)."""
    for block in message.content:
        if getattr(block, "type", None) == "text":
            return block.text
    for block in message.content:              # e.g. test doubles without .type
        if isinstance(getattr(block, "text", None), str):
            return block.text
    raise RuntimeError("Claude returned no text content.")


def _check_stop_reason(message) -> None:
    """Turn refusals and truncation into clear errors instead of bad JSON."""
    reason = getattr(message, "stop_reason", None)
    if reason == "refusal":
        details = getattr(message, "stop_details", None)
        explanation = getattr(details, "explanation", None) or "no explanation given"
        raise RuntimeError(f"Claude declined this request ({explanation}).")
    if reason == "max_tokens":
        raise RuntimeError("Claude's response was cut off (max_tokens). Try a shorter description.")


def _claude_create(client: anthropic.Anthropic, model: str, *, effort: str, **params):
    """Call the Messages API, enabling refusal fallbacks where the model supports them."""
    output_config = dict(params.pop("output_config", {}) or {})
    if model in _FALLBACK_MODELS:
        output_config["effort"] = effort
        return client.beta.messages.create(
            model=model,
            betas=[_FALLBACK_BETA],
            fallbacks="default",
            output_config=output_config,
            **params,
        )
    if output_config:
        params["output_config"] = output_config
    return client.messages.create(model=model, **params)


def _claude_client(api_key: str | None) -> anthropic.Anthropic:
    resolved_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
    if not resolved_key:
        raise RuntimeError(
            "No Anthropic API key found. Enter your key in the sidebar "
            "or set the ANTHROPIC_API_KEY environment variable."
        )
    return anthropic.Anthropic(api_key=resolved_key)


# ─────────────────────────────────────────────────────────────────────────────
# Claude backend
# ─────────────────────────────────────────────────────────────────────────────

def _analyze_claude(user_description: str, model: str, api_key: str | None,
                    system: str = _SYSTEM_PROMPT, schema: dict = ANALYSIS_SCHEMA) -> dict:
    """Run the analysis via the Claude API with a JSON-schema-constrained response."""
    client = _claude_client(api_key)
    too_many = alternatives(schema) > MAX_ALTERNATIVES
    sent = compact(schema) if too_many else schema
    try:
        message = _claude_create(
            client, model,
            effort="medium",
            max_tokens=16000,
            system=system + COMPACT_NOTE if too_many else system,
            messages=[{"role": "user", "content": user_description}],
            output_config={"format": {"type": "json_schema", "schema": sent}},
        )
    except anthropic.APIError as exc:
        raise RuntimeError(f"Anthropic API error: {exc}") from exc

    _check_stop_reason(message)
    try:
        answer = _extract_json(_response_text(message))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Claude returned invalid JSON: {exc}") from exc
    return expand(answer, schema) if too_many else answer


# ─────────────────────────────────────────────────────────────────────────────
# Ollama backend
# ─────────────────────────────────────────────────────────────────────────────

def _ollama_parse_with_retry(
    user_description: str,
    model: str,
    base_url: str,
    timeout: int = 300,
    max_attempts: int = 3,
    system: str = _SYSTEM_PROMPT,
    schema: dict = ANALYSIS_SCHEMA,
) -> dict:
    """POST to Ollama /api/generate with the analysis schema as ``format``.

    Ollama ≥ 0.5 constrains generation to the schema.  Older servers ignore
    unknown schemas, so invalid JSON is still retried a few times.
    """
    last_error: Exception | None = None
    endpoint = f"{base_url.rstrip('/')}/api/generate"
    prompt = f"{system}\n\nUser problem:\n{user_description}"

    for attempt in range(1, max_attempts + 1):
        try:
            resp = requests.post(
                endpoint,
                json={
                    "model": model,
                    "prompt": prompt,
                    "format": schema,
                    "stream": False,
                    "options": {"temperature": 0},
                },
                timeout=timeout,
            )
            resp.raise_for_status()
            return _extract_json(resp.json().get("response", ""))

        except requests.exceptions.ConnectionError as exc:
            raise RuntimeError(
                f"Cannot reach Ollama at {base_url}. Make sure Ollama is running: ollama serve"
            ) from exc
        except requests.exceptions.Timeout as exc:
            raise RuntimeError(
                f"Ollama request timed out after {timeout} s (model: {model}). "
                "Increase the timeout in the sidebar or try a smaller/faster model."
            ) from exc
        except requests.exceptions.HTTPError as exc:
            raise RuntimeError(f"Ollama HTTP error: {exc}") from exc
        except json.JSONDecodeError as exc:
            last_error = exc
            if attempt < max_attempts:
                time.sleep(1.0 * attempt)

    raise ValueError(
        f"Failed to parse valid JSON from Ollama ({model}) after {max_attempts} attempts. "
        f"Last error: {last_error}"
    )


def analyze_cfd_problem_ollama(
    user_description: str,
    model: str = DEFAULT_OLLAMA_MODEL,
    base_url: str = _OLLAMA_BASE_URL,
    timeout: int = 300,
) -> dict:
    """Analyse a CFD problem using a locally running Ollama model."""
    return _ollama_parse_with_retry(user_description, model, base_url, timeout=timeout)


def ollama_is_reachable(base_url: str = _OLLAMA_BASE_URL) -> bool:
    """Return True if the Ollama server responds within 2 seconds."""
    try:
        requests.get(f"{base_url.rstrip('/')}/api/tags", timeout=2)
        return True
    except requests.exceptions.RequestException:
        return False


def list_ollama_models(base_url: str = _OLLAMA_BASE_URL) -> list[str]:
    """Return locally available Ollama model names (empty if unreachable)."""
    try:
        resp = requests.get(f"{base_url.rstrip('/')}/api/tags", timeout=4)
        resp.raise_for_status()
        return [m["name"] for m in resp.json().get("models", []) if "name" in m]
    except requests.exceptions.RequestException:
        return []


# ─────────────────────────────────────────────────────────────────────────────
# OpenAI-compatible backends (Gemini, Groq, OpenRouter, LM Studio, …)
# ─────────────────────────────────────────────────────────────────────────────

#: Providers that speak the OpenAI chat-completions protocol.  Default models are
#: suggestions that had free tiers at the time of writing — providers rename models
#: often, so override with --model / the sidebar, or the <PROVIDER>_MODEL env var.
OPENAI_COMPATIBLE_PROVIDERS: dict[str, dict] = {
    "gemini": {
        "label": "Google Gemini (free tier)",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "key_env": "GEMINI_API_KEY",
        "model": os.environ.get("GEMINI_MODEL", "gemini-3.1-flash-lite"),   # often less busy than 3.8-flash; 100 % in evals/ (2026-11)
        "key_url": "https://aistudio.google.com/apikey",
        "fallbacks": ["gemini-3.1-flash-lite", "gemini-3.8-flash", "gemini-3-flash-preview"],
    },
    "groq": {
        "label": "Groq (free tier)",
        "base_url": "https://api.groq.com/openai/v1",
        "key_env": "GROQ_API_KEY",
        "model": os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b"),
        "key_url": "https://console.groq.com/keys",
        "fallbacks": ["openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b"],   # 2026-11
    },
    "openrouter": {
        "label": "OpenRouter",
        "base_url": "https://openrouter.ai/api/v1",
        "key_env": "OPENROUTER_API_KEY",
        "model": os.environ.get("OPENROUTER_MODEL", ""),   # pick one ending in ":free"
        "key_url": "https://openrouter.ai/keys",
    },
    "openai-compatible": {
        "label": "Other OpenAI-compatible server",
        "base_url": os.environ.get("OPENAI_COMPAT_BASE_URL", "http://localhost:1234/v1"),  # LM Studio
        "key_env": "OPENAI_COMPAT_API_KEY",
        "model": os.environ.get("OPENAI_COMPAT_MODEL", ""),
        "key_url": None,
    },
}


#: Seconds to wait for a cloud provider's answer (free tiers can be slow); one retry on timeout.
COMPAT_TIMEOUT = int(os.environ.get("CFD_LLM_TIMEOUT", "300"))


def _compat_settings(backend: str, model: str | None, api_key: str | None,
                     base_url: str | None) -> tuple[str, str, str | None, str]:
    p = OPENAI_COMPATIBLE_PROVIDERS[backend]
    key = api_key or os.environ.get(p["key_env"])
    if not key and backend != "openai-compatible":        # local servers often need no key
        hint = f" Get a free key at {p['key_url']}" if p["key_url"] else ""
        raise RuntimeError(f"No API key for {p['label']}: set {p['key_env']} or enter it in the sidebar.{hint}")
    chosen = model or p["model"]
    if not chosen:
        raise RuntimeError(f"Choose a model for {p['label']} (--model, or {p['key_env'].replace('API_KEY', 'MODEL')}).")
    return (base_url or p["base_url"]).rstrip("/"), chosen, key, p["label"]


# Temporary provider errors worth waiting for: rate limit, overload, gateway problems
_BUSY_STATUSES = {429, 500, 502, 503, 504}
_BUSY_RETRY_DELAYS = (5.0, 15.0, 30.0)


def _compat_chat(backend: str, base_url: str, model: str, api_key: str | None,
                 system: str, user: str, response_format: dict | None, timeout: int) -> str:
    """One chat-completions call; returns the message text.  Raises requests.HTTPError on 4xx/5xx."""
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    body = {"model": model, "temperature": 0,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    if response_format:
        body["response_format"] = response_format
    for delay in (*_BUSY_RETRY_DELAYS, None):
        resp = requests.post(f"{base_url}/chat/completions", json=body, headers=headers, timeout=timeout)
        if resp.status_code not in _BUSY_STATUSES or delay is None:
            break
        # Overloaded (503) or rate-limited (429): wait as the server asks, or back off
        retry_after = str(resp.headers.get("Retry-After", "")) if hasattr(resp.headers, "get") else ""
        wait = min(float(retry_after), 120.0) if retry_after.replace(".", "", 1).isdigit() else delay
        print(f"  {model} is busy (HTTP {resp.status_code}) — retrying in {wait:.0f} s …",
              file=sys.stderr, flush=True)
        time.sleep(wait)
    resp.raise_for_status()
    choice = resp.json()["choices"][0]
    if choice.get("finish_reason") == "length":
        raise RuntimeError(f"{model}'s response was cut off. Try a shorter description.")
    return choice["message"].get("content") or ""


def list_compat_models(backend: str, api_key: str | None = None, base_url: str | None = None) -> list[str]:
    """Model ids the provider currently offers (GET /models); empty list if unavailable."""
    p = OPENAI_COMPATIBLE_PROVIDERS[backend]
    key = api_key or os.environ.get(p["key_env"])
    try:
        resp = requests.get(f"{(base_url or p['base_url']).rstrip('/')}/models",
                            headers={"Authorization": f"Bearer {key}"} if key else {}, timeout=15)
        resp.raise_for_status()
        ids = [m.get("id", "") for m in resp.json().get("data", [])]
    except (requests.exceptions.RequestException, ValueError):
        return []
    return sorted(i.removeprefix("models/") for i in ids if i)


def _compat_error(exc: Exception, label: str) -> RuntimeError:
    if isinstance(exc, requests.exceptions.HTTPError) and exc.response is not None:
        code = exc.response.status_code
        detail = exc.response.text[:300]
        if code in (401, 403):
            return RuntimeError(f"{label} rejected the API key ({code}). Check the key. {detail}")
        if code in (500, 502, 503, 504):
            return RuntimeError(f"{label} is overloaded or unavailable ({code}) even after retrying. "
                                "This is usually temporary: try again in a few minutes, or use "
                                "another model (--model) or backend. " + detail[:120])
        if code == 429:
            return RuntimeError(f"{label} rate limit reached (429) — free tiers allow a limited number "
                                f"of requests per minute/day. Wait and retry. {detail}")
        if code == 404:
            return RuntimeError(f"{label}: model or endpoint not found (404) — check the model name. {detail}")
        return RuntimeError(f"{label} HTTP error {code}: {detail}")
    if isinstance(exc, requests.exceptions.ConnectionError):
        return RuntimeError(f"Cannot reach {label}. Check the URL / your connection.")
    if isinstance(exc, requests.exceptions.Timeout):
        return RuntimeError(f"{label} did not answer in time.")
    return RuntimeError(f"{label} error: {exc}")


def _model_not_found(backend: str, model: str, key: str | None, url: str, label: str) -> RuntimeError:
    """Providers rename free models often: show what is available instead of a bare 404."""
    available = list_compat_models(backend, key, url)
    var = OPENAI_COMPATIBLE_PROVIDERS[backend]["key_env"].replace("API_KEY", "MODEL")
    msg = f"{label}: model {model!r} is not available."
    text = text_models(available)
    if text:
        msg += " Available text models (newest first): " + ", ".join(text[:12])
    return RuntimeError(msg + f". Choose one with --model, the sidebar, or the {var} variable.")


def text_models(available: list[str]) -> list[str]:
    """Chat models only (no image, speech, embedding or safety models), newest first: names
    sort by version when compared as number lists."""
    skip = ("image", "audio", "tts", "embed", "vision", "whisper", "guard", "veo", "imagen",
            "orpheus", "speech", "transcribe", "moderation")
    text = [m for m in available if not any(s in m.lower() for s in skip)]

    def version(m: str) -> list[float]:
        return [float(x) for x in re.findall(r"\d+(?:\.\d+)?", m)] or [0.0]
    return sorted(text, key=version, reverse=True)


class _ModelUnavailable(Exception):
    """This model cannot answer now (busy after retries, or no longer offered)."""


class _ModelGone(_ModelUnavailable):
    """The provider no longer offers this model (404)."""


#: when every configured model is gone, how many of the provider's current models to try
AUTO_MODELS = 2


def _fallback_chain(backend: str, first: str) -> list[str]:
    """*first*, then the provider's fallback models (env <BACKEND>_FALLBACK_MODELS overrides)."""
    env = os.environ.get(f"{backend.upper().replace('-', '_')}_FALLBACK_MODELS")
    fallbacks = ([m.strip() for m in env.split(",") if m.strip()] if env is not None
                 else OPENAI_COMPATIBLE_PROVIDERS[backend].get("fallbacks", []))
    return [first] + [m for m in fallbacks if m != first]


def _analyze_compat(user_description: str, backend: str, model: str | None, api_key: str | None,
                    base_url: str | None, timeout: int | None = None,
                    system: str = _SYSTEM_PROMPT, schema: dict = ANALYSIS_SCHEMA) -> dict:
    """Ask the chosen model; if it is unavailable, fall back to the provider's other models.

    The answering model is reported as ``"_model_used"`` when a fallback answered.
    """
    url, first, key, label = _compat_settings(backend, model, api_key, base_url)
    chain = _fallback_chain(backend, first)
    problems, gone = [], 0
    i = 0
    while i < len(chain):
        m = chain[i]
        try:
            result = _compat_json_once(user_description, backend, url, m, key, label, timeout,
                                       system, schema)
        except _ModelUnavailable as exc:
            problems.append(str(exc))
            gone += isinstance(exc, _ModelGone)
            if i + 1 == len(chain) and gone == len(chain):
                # every configured model was retired: try what the provider offers today
                extra = [x for x in text_models(list_compat_models(backend, key, url)) if x not in chain]
                chain += extra[:AUTO_MODELS]
            if i + 1 < len(chain):
                print(f"  {m} is unavailable — trying {chain[i + 1]} …", file=sys.stderr, flush=True)
            i += 1
            continue
        if m != first:
            print(f"  answered by {m} (fallback for {first})", file=sys.stderr, flush=True)
            result["_model_used"] = m
        return result
    if len(problems) == 1:
        raise RuntimeError(problems[0])
    raise RuntimeError(f"{label}: no model available right now. " + " | ".join(problems))


def _compat_json_once(user_description: str, backend: str, url: str, model: str, key: str | None,
                      label: str, timeout: int | None, system: str, schema: dict) -> dict:
    """Analyse via an OpenAI-compatible API.

    Providers differ in how much of structured output they support, so this tries, in
    order: a strict JSON schema; JSON mode with the schema in the prompt; plain text with
    the schema in the prompt.  A 400 response moves to the next mode.
    """
    schema_prompt = (f"{system}\nReturn ONLY a JSON object that matches this JSON schema "
                     f"(no markdown, no extra text):\n{json.dumps(schema)}")
    modes = [
        (system, {"type": "json_schema",
                  "json_schema": {"name": "response", "schema": schema, "strict": True}}),
        (schema_prompt, {"type": "json_object"}),
        (schema_prompt, None),
    ]
    timeout = timeout or COMPAT_TIMEOUT
    last_error: Exception | None = None
    timed_out = False
    for mode_system, fmt in modes:
        for _attempt in range(2):                          # one retry on invalid JSON / timeout
            try:
                return _extract_json(_compat_chat(backend, url, model, key, mode_system,
                                                  user_description, fmt, timeout))
            except json.JSONDecodeError as exc:
                last_error = exc
            except requests.exceptions.HTTPError as exc:
                if exc.response is not None and exc.response.status_code == 400:
                    last_error = exc
                    break                                  # mode not supported → next mode
                if exc.response is not None and exc.response.status_code == 404:
                    raise _ModelGone(str(_model_not_found(backend, model, key, url, label))) from exc
                if exc.response is not None and exc.response.status_code in _BUSY_STATUSES:
                    raise _ModelUnavailable(str(_compat_error(exc, f"{label} ({model})"))) from exc
                raise _compat_error(exc, label) from exc
            except requests.exceptions.Timeout as exc:
                if timed_out:                              # second timeout → give up
                    raise RuntimeError(
                        f"{label} did not answer within {timeout} s (twice). Free tiers are "
                        "sometimes slow or busy: try again later, use --timeout 600, or "
                        "another backend.") from exc
                timed_out = True
                last_error = exc
            except requests.exceptions.RequestException as exc:
                raise _compat_error(exc, label) from exc
    if isinstance(last_error, requests.exceptions.HTTPError):
        raise _compat_error(last_error, label) from last_error
    raise ValueError(f"{label} ({model}) did not return valid JSON: {last_error}")


# ─────────────────────────────────────────────────────────────────────────────
# Unified public entry point
# ─────────────────────────────────────────────────────────────────────────────

BACKENDS = ("claude", "ollama", *OPENAI_COMPATIBLE_PROVIDERS)


def ask_json(system: str, user: str, schema: dict, backend: str = "claude", model: str | None = None,
             api_key: str | None = None, base_url: str | None = None,
             timeout: int | None = None) -> dict:
    """Ask any backend for a JSON object matching *schema* (used by the repair agent)."""
    if backend == "claude":
        return _analyze_claude(user, model or DEFAULT_CLAUDE_MODEL, api_key, system=system, schema=schema)
    if backend == "ollama":
        return _ollama_parse_with_retry(user, model or DEFAULT_OLLAMA_MODEL, _OLLAMA_BASE_URL,
                                        timeout=timeout or 600, system=system, schema=schema)
    if backend in OPENAI_COMPATIBLE_PROVIDERS:
        return _analyze_compat(user, backend, model, api_key, base_url, timeout,
                               system=system, schema=schema)
    raise ValueError(f"Unknown backend {backend!r}. Choose one of: {', '.join(BACKENDS)}.")


def analyze_cfd_problem(
    user_description: str,
    backend: str = "claude",
    model: str | None = None,
    api_key: str | None = None,
    ollama_timeout: int = 300,
    base_url: str | None = None,
    timeout: int | None = None,
) -> dict:
    """
    Analyse a CFD problem using the chosen LLM backend.

    Parameters
    ----------
    user_description : str
        Free-text description of the CFD problem.
    backend : str
        ``"claude"`` (default), ``"ollama"``, or an OpenAI-compatible provider:
        ``"gemini"``, ``"groq"``, ``"openrouter"``, ``"openai-compatible"``.
    model : str | None
        Model identifier.  Defaults to :data:`DEFAULT_CLAUDE_MODEL` for Claude
        and :data:`DEFAULT_OLLAMA_MODEL` for Ollama.
    api_key : str | None
        API key; falls back to ANTHROPIC_API_KEY / GEMINI_API_KEY / GROQ_API_KEY / ….
    ollama_timeout : int
        HTTP timeout in seconds for Ollama requests.
    base_url : str | None
        Override the endpoint of an OpenAI-compatible provider.
    timeout : int | None
        Seconds to wait for an OpenAI-compatible provider (default :data:`COMPAT_TIMEOUT`).

    Returns
    -------
    dict
        Raw analysis matching :data:`app.schema.ANALYSIS_SCHEMA`.  Pass it
        through :func:`app.sanitize.sanitize_analysis` before generating.

    Raises
    ------
    ValueError
        If *backend* is not recognised or the response is not valid JSON.
    RuntimeError
        On API / network errors, refusals or truncated responses.
    """
    if backend == "claude":
        return _analyze_claude(user_description, model or DEFAULT_CLAUDE_MODEL, api_key)
    if backend == "ollama":
        return analyze_cfd_problem_ollama(user_description, model or DEFAULT_OLLAMA_MODEL, timeout=ollama_timeout)
    if backend in OPENAI_COMPATIBLE_PROVIDERS:
        return _analyze_compat(user_description, backend, model, api_key, base_url, timeout)
    raise ValueError(f"Unknown backend {backend!r}. Choose one of: {', '.join(BACKENDS)}.")


# ─────────────────────────────────────────────────────────────────────────────
# Case explanation (flow-physics narrative)
# ─────────────────────────────────────────────────────────────────────────────

_EXPLAIN_SYSTEM = """\
You are an expert CFD engineer. Given a structured JSON analysis of a CFD problem, write a
concise, practical "What to expect" explanation for the user in plain English, using short
paragraphs with **bold** headers.

Cover exactly these four sections (use the exact headers):

**Flow regime & physics**
The Reynolds number regime, whether the flow is laminar/transitional/turbulent, and the
dominant physical mechanisms (inertia, viscosity, buoyancy, free surface, etc.).

**Expected flow features**
What the results should show: boundary layers, separation, recirculation, vortex shedding,
shocks, free-surface dynamics — whatever is relevant.

**Convergence tips**
2–3 practical tips: which residuals to watch, typical iteration count, whether oscillatory
convergence is expected, relaxation-factor advice.

**Post-processing checklist**
2–3 quantities or plots to inspect (e.g. Cp distribution, velocity profiles, streamlines,
residual history).

Keep the total under 300 words. Do not include JSON or code blocks.
"""


def _explain_user_message(analysis: dict, user_description: str) -> str:
    return (
        f"User description:\n{user_description}\n\n"
        f"Analysis JSON:\n{json.dumps(analysis, indent=2, default=str)}"
    )


def _explain_claude(analysis: dict, user_description: str, model: str, api_key: str | None) -> str:
    """Call Claude to generate a plain-English case explanation."""
    client = _claude_client(api_key)
    message = _claude_create(
        client, model,
        effort="low",
        # Thinking tokens count towards max_tokens on current models, so leave
        # headroom beyond the ~400 words of visible output.
        max_tokens=4096,
        system=_EXPLAIN_SYSTEM,
        messages=[{"role": "user", "content": _explain_user_message(analysis, user_description)}],
    )
    _check_stop_reason(message)
    return _response_text(message).strip()


def _explain_ollama(analysis: dict, user_description: str, model: str,
                    base_url: str, timeout: int) -> str:
    """Call Ollama to generate a plain-English case explanation."""
    prompt = f"{_EXPLAIN_SYSTEM}\n\n{_explain_user_message(analysis, user_description)}"
    resp = requests.post(
        f"{base_url.rstrip('/')}/api/generate",
        json={"model": model, "prompt": prompt, "stream": False},
        timeout=timeout,
    )
    resp.raise_for_status()
    return resp.json().get("response", "").strip()


def explain_case(
    analysis: dict,
    user_description: str,
    backend: str = "claude",
    model: str | None = None,
    api_key: str | None = None,
    ollama_base_url: str = _OLLAMA_BASE_URL,
    ollama_timeout: int = 120,
    base_url: str | None = None,
) -> str:
    """
    Generate a plain-English "What to expect" explanation for the CFD case.

    Returns
    -------
    str
        Markdown-formatted explanation (no JSON).

    Raises
    ------
    RuntimeError
        On API / network errors.
    """
    if backend == "claude":
        return _explain_claude(analysis, user_description, model or DEFAULT_CLAUDE_MODEL, api_key)
    if backend == "ollama":
        return _explain_ollama(analysis, user_description, model or DEFAULT_OLLAMA_MODEL,
                               ollama_base_url, ollama_timeout)
    if backend in OPENAI_COMPATIBLE_PROVIDERS:
        url, chosen, key, label = _compat_settings(backend, model, api_key, base_url)
        try:
            return _compat_chat(backend, url, chosen, key, _EXPLAIN_SYSTEM,
                                _explain_user_message(analysis, user_description), None, 180).strip()
        except requests.exceptions.RequestException as exc:
            raise _compat_error(exc, label) from exc
    raise ValueError(f"Unknown backend {backend!r}.")
