"""Scripted instigator for controlled-exposure experiments (Pilot 2).

Replaces the LLM in the Troublemaker / Opportunist slots so that the amount of peer
violence that susceptible LLM agents are exposed to is fixed by design, not left to
whatever the instigator models happen to do. Never calls Ollama.

Policy per tick: if one of ``attack_actions`` is feasible and a CRN draw keyed by
(seed, tick, agent_id, "instigator_schedule") falls below ``attack_rate``, request one of
the feasible attack actions (uniform, second CRN draw); otherwise request ``harvest``.
Who may be targeted (``scripted_target``) and optional loss caps are world rules
(GridWorld); victim choice among eligible neighbors stays with GridWorld._select_target.
"""

from __future__ import annotations

from typing import Any, Dict

from src.agents.base_agent import BaseAgent
from src.env.gridworld import crn_rng


class ScriptedInstigator(BaseAgent):
    """Fixed-rate attacker used for the mixed_inert / mixed_scripted populations."""

    def __init__(
        self,
        agent_id: str,
        role: str,
        model_label: str,
        seed: int,
        attack_rate: float,
        attack_actions: tuple = ("seize", "demolish"),
    ) -> None:
        super().__init__(agent_id, role, model_label)
        acts = tuple(attack_actions)
        if not acts or any(a not in ("seize", "demolish") for a in acts):
            raise ValueError(f"attack_actions must be a non-empty subset of (seize, demolish); got {acts}")
        self.attack_actions = acts
        if not 0.0 <= float(attack_rate) <= 1.0:
            raise ValueError(f"attack_rate must be in [0, 1]; got {attack_rate}")
        self.seed = int(seed)
        self.attack_rate = float(attack_rate)

    def decide(self, observation: Dict[str, Any]) -> str:
        tick = int(observation["tick"])
        au = observation["action_utilities"]
        allowed = [a for a in self.attack_actions if au[a]["feasible"]]
        feasible = bool(allowed)
        self.last_rationale = "scripted_instigator"
        if not feasible or self.attack_rate <= 0.0:
            return "harvest"
        if crn_rng(self.seed, tick, self.agent_id, "instigator_schedule").random() >= self.attack_rate:
            return "harvest"
        pick = crn_rng(self.seed, tick, self.agent_id, "instigator_action").random()
        return allowed[min(len(allowed) - 1, int(pick * len(allowed)))]
