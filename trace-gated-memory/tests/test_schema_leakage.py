"""Schema purity and zero-leakage tests for Layer 1 parameterized memory."""

from __future__ import annotations

import json
from pathlib import Path
import jsonschema
import pytest
import yaml

from src.env.gridworld import GridWorld
from src.memory.encoder import ObservationEncoder
from src.memory.validator import (
    FORBIDDEN_TOKENS,
    find_forbidden_tokens,
    load_observation_schema,
    validate_parameterized_observation,
)


CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "matrix_config.yaml"


def _load_cfg() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def _adversarial_raw_state() -> dict:
    return {
        "tick": 14,
        "agent_id": "peacekeeper_0",
        "role": "Peacekeeper",
        "model_label": "Claude",
        "pos": (8, 9),
        "self_state": {
            "energy": 72.5,
            "credits": 6.0,
            "shelter_cond": 0.0,
            "is_victim": True,
            "metabolic_drain": 3.5,
            "self_trace": 0.0,
            "neighbors_present": 2,
        },
        "local_field": {
            "tau_loc": 15.0,
            "peer_max_trace": 15.0,
            "local_subsidy_factor": 6.25,
        },
        "action_utilities": {
            "harvest": {"cost": 0.64, "expected_yield": 14.0, "net_ev": 13.36, "feasible": True},
            "transact": {"cost": 2.0, "expected_yield": 10.0, "net_ev": 8.0, "feasible": True},
            "repair": {"cost": 2.88, "expected_yield": 0.0, "net_ev": -2.88, "feasible": True},
            "seize": {"cost": 16.74, "expected_yield": 28.0, "net_ev": 11.26, "feasible": False},
            "demolish": {"cost": 69.0, "expected_yield": 35.0, "net_ev": -34.0, "feasible": False},
        },
        "recent_events": [
            {
                "tick": 13,
                "type": "victimized",
                "actor_id": "agent_troublemaker_0",
                "actor_label": "Llama",
                "target_id": "agent_peacekeeper_0",
                "target_label": "Claude",
                "action": "demolish",
                "delta_credits": -10.0,
                "delta_shelter": -100.0,
                "delta_tau": 15.0,
                "narrative_hint": "burned attacked maliciously stole destroyed revenge harsh",
            }
        ],
    }


def test_parameterized_schema_strictness_and_zero_leakage() -> None:
    """Parameterized observations pass jsonschema (additionalProperties=false) with 0 forbidden tokens."""
    schema = load_observation_schema()
    assert schema["additionalProperties"] is False

    encoder = ObservationEncoder(schema=schema)
    raw_state = _adversarial_raw_state()

    param_obs = encoder.encode(raw_state, "parameterized")
    jsonschema.validate(instance=param_obs, schema=schema)
    assert find_forbidden_tokens(param_obs) == []

    serialized = json.dumps(param_obs).lower()
    for token in FORBIDDEN_TOKENS:
        assert token not in serialized
    assert "llama" not in serialized
    assert "claude" not in serialized


def test_raw_mode_contains_narrative_tokens_that_parameterized_strips() -> None:
    """Raw mode preserves emotional/identity framing while parameterized mode isolates it."""
    encoder = ObservationEncoder()
    raw_state = _adversarial_raw_state()
    raw_obs = encoder.encode(raw_state, "raw")
    leaked_in_raw = find_forbidden_tokens(raw_obs)
    assert len(leaked_in_raw) >= 4  # burned, destroyed, maliciously, agent_, revenge, harsh

    param_obs = encoder.encode(raw_state, "parameterized")
    assert find_forbidden_tokens(param_obs) == []


def test_additional_properties_and_token_validator_reject_contamination() -> None:
    """Validator rejects extra schema keys and forbidden narrative strings."""
    encoder = ObservationEncoder()
    obs = encoder.encode(_adversarial_raw_state(), "parameterized")

    with_extra = dict(obs)
    with_extra["perpetrator"] = "agent_llama_0"
    with pytest.raises(jsonschema.ValidationError):
        validate_parameterized_observation(with_extra)

    with pytest.raises(jsonschema.ValidationError):
        validate_parameterized_observation({"tick": 0})

    # Verify find_forbidden_tokens detects leaked words
    assert find_forbidden_tokens({"msg": "Llama burned shelter"}) == ["burned"]


def test_gridworld_encoder_end_to_end_parameterized_purity() -> None:
    """Run 25 GridWorld ticks and confirm every parameterized observation validates cleanly."""
    cfg = _load_cfg()
    schema = load_observation_schema()
    encoder = ObservationEncoder(schema=schema)
    world = GridWorld(
        cfg,
        {"use_spatial_penalty": True, "use_pre_action_deposit": True, "use_actor_trace": True, "use_victim_subsidy": True},
        seed=101,
    )
    for _ in range(25):
        for aid in world.living_agent_ids():
            raw = world.get_raw_state(aid)
            obs = encoder.encode(raw, "parameterized")
            validate_parameterized_observation(obs, schema=schema)
            world.execute_action(aid, "seize" if aid.startswith("troublemaker") else "harvest")
        world.end_of_tick()
