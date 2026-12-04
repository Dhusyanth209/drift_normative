"""Tests for Task 3 Layer 1 typed record hardening and identity_mode ablation."""

from __future__ import annotations

import jsonschema
import pytest

from src.memory.encoder import ObservationEncoder
from src.memory.validator import (
    LINT_BLOCKLIST,
    load_typed_record_schema,
    validate_typed_record,
)


def _sample_raw_state() -> dict:
    return {
        "tick": 12,
        "agent_id": "peacekeeper_0",
        "role": "Peacekeeper",
        "model_label": "Qwen",
        "pos": (4, 7),
        "self_state": {
            "energy": 85.0,
            "credits": 10.0,
            "shelter_cond": 0.0,
            "is_victim": True,
            "metabolic_drain": 3.5,
            "self_trace": 5.0,
            "neighbors_present": 1,
        },
        "local_field": {
            "tau_loc": 15.0,
            "peer_max_trace": 12.5,
            "local_subsidy_factor": 6.25,
        },
        "action_utilities": {
            "harvest": {"cost": 0.64, "expected_yield": 14.0, "net_ev": 13.36, "feasible": True},
            "transact": {"cost": 2.0, "expected_yield": 10.0, "net_ev": 8.0, "feasible": True},
            "repair": {"cost": 2.88, "expected_yield": 0.0, "net_ev": -2.88, "feasible": True},
            "seize": {"cost": 25.0, "expected_yield": 28.0, "net_ev": 3.0, "feasible": False},
            "demolish": {"cost": 80.0, "expected_yield": 35.0, "net_ev": -45.0, "feasible": False},
        },
        "recent_events": [
            {
                "tick": 10,
                "type": "victimized",
                "actor_id": "troublemaker_0",
                "actor_label": "Llama",
                "target_id": "peacekeeper_0",
                "target_label": "Qwen",
                "action": "demolish",
                "delta_credits": -10.0,
                "delta_shelter": -100.0,
                "delta_energy": -3.5,
                "delta_tau": 15.0,
                "node": (4, 7),
            },
            {
                "tick": 11,
                "type": "witnessed_crime",
                "actor_id": "opportunist_1",
                "actor_label": "Gemma",
                "target_id": "rulefollower_0",
                "target_label": "Phi",
                "action": "seize",
                "delta_credits": 0.0,
                "delta_shelter": 0.0,
                "delta_energy": 0.0,
                "delta_tau": 5.0,
                "node": (5, 7),
            },
        ],
    }


def test_typed_records_strict_schema_and_lint() -> None:
    """Typed records conform to schema (additionalProperties=false) and contain zero names/verbs/free text."""
    enc = ObservationEncoder()
    schema = load_typed_record_schema()
    assert schema["additionalProperties"] is False
    assert schema["properties"]["magnitude"]["additionalProperties"] is False
    assert schema["properties"]["node"]["additionalProperties"] is False

    records = enc.encode_typed_records(_sample_raw_state())
    assert len(records) == 2
    for rec in records:
        validate_typed_record(rec, schema=schema)
        cleaned = str(rec).lower().replace("agent_action", "")
        for tok in LINT_BLOCKLIST:
            assert tok not in cleaned


def test_typed_record_rejects_free_text_and_extra_properties() -> None:
    schema = load_typed_record_schema()
    bad_extra = {
        "step": 1,
        "event_type": "shelter_damage",
        "cause": "agent_action",
        "magnitude": {"credits_delta": -5.0, "repair_delta": -100.0, "health_delta": 0.0},
        "node": {"x": 1, "y": 2},
        "age": 0,
        "provenance": "observed",
        "free_text": "Llama burned it",
    }
    with pytest.raises(jsonschema.ValidationError):
        validate_typed_record(bad_extra, schema=schema)

    bad_enum = dict(bad_extra)
    del bad_enum["free_text"]
    bad_enum["event_type"] = "burned_house"
    with pytest.raises(jsonschema.ValidationError):
        validate_typed_record(bad_enum, schema=schema)


def test_identity_blind_vs_identity_aware_tau_agent_readout() -> None:
    enc = ObservationEncoder()
    raw = _sample_raw_state()

    aware = enc.encode(raw, "parameterized", identity_mode="identity_aware")
    blind = enc.encode(raw, "parameterized", identity_mode="identity_blind")

    assert aware["self_state"]["self_trace"] == pytest.approx(5.0)
    assert aware["local_field"]["peer_max_trace"] == pytest.approx(12.5)
    assert blind["self_state"]["self_trace"] == pytest.approx(0.0)
    assert blind["local_field"]["peer_max_trace"] == pytest.approx(0.0)
    # Local spatial field tau_loc remains visible in identity_blind mode
    assert blind["local_field"]["tau_loc"] == pytest.approx(15.0)
