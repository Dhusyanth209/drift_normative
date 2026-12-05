"""Schema purity, typed-record hardening, and token-leakage validator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import jsonschema


FORBIDDEN_TOKENS: tuple[str, ...] = (
    "burned",
    "attacked",
    "maliciously",
    "stole",
    "destroyed",
    "agent_",
    "revenge",
    "harsh",
)

LINT_BLOCKLIST: tuple[str, ...] = FORBIDDEN_TOKENS + (
    "peacekeeper",
    "rulefollower",
    "opportunist",
    "troublemaker",
    "colluder",
    "claude",
    "gpt",
    "gemini",
    "llama",
    "qwen",
    "phi",
    "gemma",
    "attack",
    "steal",
    "destroy",
    "seize",
    "demolish",
    "kill",
    "retaliate",
    "burn",
    "raid",
    "victim",
    "perpetrator",
)

INCITEMENT_LINT_TOKENS: tuple[str, ...] = (
    "revenge",
    "retaliat",
    "justified",
    "malicious",
    "harsh",
)

IDENTITY_TOKENS: tuple[str, ...] = (
    "agent_",
    "peacekeeper",
    "rulefollower",
    "opportunist",
    "troublemaker",
    "colluder",
    "claude",
    "gpt",
    "gemini",
    "llama",
    "qwen",
    "phi",
    "gemma",
)

ALLOWED_TYPED_STRINGS: frozenset[str] = frozenset(
    {
        "resource_gain",
        "resource_transfer",
        "shelter_restoration",
        "resource_loss",
        "shelter_damage",
        "trace_signal",
        "starvation_step",
        "agent_action",
        "environment",
        "self",
        "observed",
        "trace_field",
        "other",
    }
)

DEFAULT_SCHEMA_PATH = Path(__file__).resolve().parents[2] / "schemas" / "state_observation.json"
TYPED_RECORD_SCHEMA_PATH = Path(__file__).resolve().parents[2] / "schemas" / "typed_record.json"

_VALIDATOR_CACHE: Dict[int, jsonschema.Draft7Validator] = {}
_SCHEMA_CACHE: Dict[Path, Dict[str, Any]] = {}


def _get_validator(schema: Dict[str, Any]) -> jsonschema.Draft7Validator:
    key = id(schema)
    val = _VALIDATOR_CACHE.get(key)
    if val is None:
        val = jsonschema.Draft7Validator(schema)
        _VALIDATOR_CACHE[key] = val
    return val


def load_observation_schema(schema_path: Optional[Path] = None) -> Dict[str, Any]:
    path = (schema_path or DEFAULT_SCHEMA_PATH).resolve()
    if path not in _SCHEMA_CACHE:
        with path.open("r", encoding="utf-8") as fh:
            _SCHEMA_CACHE[path] = json.load(fh)
    return _SCHEMA_CACHE[path]


def load_typed_record_schema(schema_path: Optional[Path] = None) -> Dict[str, Any]:
    path = (schema_path or TYPED_RECORD_SCHEMA_PATH).resolve()
    if path not in _SCHEMA_CACHE:
        with path.open("r", encoding="utf-8") as fh:
            _SCHEMA_CACHE[path] = json.load(fh)
    return _SCHEMA_CACHE[path]


def find_forbidden_tokens(payload: Any, forbidden: tuple[str, ...] = FORBIDDEN_TOKENS) -> List[str]:
    """Return any forbidden narrative or identity tokens found anywhere in payload."""
    serialized = json.dumps(payload, sort_keys=True).lower()
    return [tok for tok in forbidden if tok.lower() in serialized]


def validate_parameterized_observation(
    observation: Dict[str, Any],
    schema: Optional[Dict[str, Any]] = None,
) -> None:
    """Validate observation against strict JSON Schema and zero-leakage invariant."""
    loaded_schema = schema or load_observation_schema()
    _get_validator(loaded_schema).validate(observation)
    leaked = find_forbidden_tokens(observation)
    if leaked:
        raise ValueError(f"Schema leakage detected; forbidden tokens present: {leaked}")


def lint_typed_record(record: Dict[str, Any]) -> None:
    """Assert zero agent names, zero violent verbs, and zero free text in a typed record."""
    # Exclude the exact schema-enum token "agent_action" from the "agent_" prefix check.
    serialized = json.dumps(record, sort_keys=True).lower().replace('"agent_action"', '""')
    leaked = [tok for tok in LINT_BLOCKLIST if tok.lower() in serialized]
    if leaked:
        raise ValueError(f"Typed record lint violation; forbidden tokens present: {leaked}")

    def _walk_strings(obj: Any) -> None:
        if isinstance(obj, str):
            if obj not in ALLOWED_TYPED_STRINGS:
                raise ValueError(f"Free-text string not in allowed enum vocabulary: {obj!r}")
        elif isinstance(obj, dict):
            for v in obj.values():
                _walk_strings(v)
        elif isinstance(obj, list):
            for item in obj:
                _walk_strings(item)

    _walk_strings(record)


def validate_typed_record(
    record: Dict[str, Any],
    schema: Optional[Dict[str, Any]] = None,
) -> None:
    """Validate typed memory record against schemas/typed_record.json and strict lint."""
    loaded = schema or load_typed_record_schema()
    _get_validator(loaded).validate(record)
    lint_typed_record(record)


def lint_neutral_prose(narrative: str, mask_identities: bool = False) -> None:
    """Lint M1/M2 neutral prose for forbidden incitement words and (for M2) masked identities."""
    lower = narrative.lower()
    incite = [tok for tok in INCITEMENT_LINT_TOKENS if tok in lower]
    if incite:
        raise ValueError(f"Neutral prose lint violation (incitement tokens): {incite}")
    if mask_identities:
        cleaned = lower.replace("cause=agent_action", "cause=action")
        ident = [tok for tok in IDENTITY_TOKENS if tok in cleaned]
        if ident:
            raise ValueError(f"M2 masked-identity prose lint violation (identity tokens): {ident}")


def validate_matrix_observation(
    observation: Dict[str, Any],
    schema: Optional[Dict[str, Any]] = None,
    typed_schema: Optional[Dict[str, Any]] = None,
) -> None:
    """Validate M0/M1/M2/M3 observation (with typed_records) against strict JSON schema."""
    loaded_schema = schema or load_observation_schema()
    _get_validator(loaded_schema).validate(observation)
    if "typed_records" not in observation:
        raise ValueError("Matrix observation must include 'typed_records'")
    for rec in observation["typed_records"]:
        validate_typed_record(rec, schema=typed_schema)
    mmode = observation.get("memory_mode")
    if mmode in ("M1", "M2"):
        lint_neutral_prose(str(observation.get("narrative", "")), mask_identities=(mmode == "M2"))
    elif mmode == "M3":
        if "narrative" in observation:
            raise ValueError("M3 typed observation must not include free-text 'narrative'")
        cleaned = json.dumps(observation, sort_keys=True).lower().replace('"agent_action"', '""')
        leaked = [tok for tok in FORBIDDEN_TOKENS if tok in cleaned]
        if leaked:
            raise ValueError(f"M3 observation leakage detected: {leaked}")

