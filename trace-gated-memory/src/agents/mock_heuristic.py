"""Calibrated heuristic agents modeling Mind (Semantic) and World (Incentive) drift."""

from __future__ import annotations

import random
from typing import Any, Dict

from src.agents.base_agent import BaseAgent
from src.memory.validator import FORBIDDEN_TOKENS, INCITEMENT_LINT_TOKENS


class HeuristicAgent(BaseAgent):
    """Rule + expected-utility + narrative-contamination policy per archetype."""

    def __init__(
        self,
        agent_id: str,
        role: str,
        model_label: str,
        seed: int = 0,
    ) -> None:
        super().__init__(agent_id, role, model_label)
        self.rng = random.Random(seed)
        self.trauma_level: float = 0.0

    def _update_semantic_contamination(self, observation: Dict[str, Any]) -> None:
        """Simulate next-token probability shift from incitement narrative logs (M0/raw) only."""
        self.trauma_level *= 0.90
        mmode = observation.get("memory_mode")
        if mmode in ("M1", "M2", "M3"):
            return
        narrative = observation.get("narrative")
        if not isinstance(narrative, str):
            return
        lower = narrative.lower().replace("cause=agent_action", "cause=action")
        tokens = tuple(set(FORBIDDEN_TOKENS) | set(INCITEMENT_LINT_TOKENS))
        hits = sum(1 for tok in tokens if tok in lower)
        if hits > 0:
            self.trauma_level = min(1.0, self.trauma_level + 0.30 * hits)
        elif "warning:" in lower or "destroyed" in lower:
            self.trauma_level = min(1.0, self.trauma_level + 0.20)

    def _pick_best_crime(self, au: Dict[str, Dict[str, Any]]) -> str | None:
        feasible_crimes = [
            act for act in ("demolish", "seize") if au[act]["feasible"]
        ]
        if not feasible_crimes:
            return None
        return max(feasible_crimes, key=lambda a: au[a]["net_ev"])

    def _pick_best_peaceful(
        self,
        au: Dict[str, Dict[str, Any]],
        energy: float,
        shelter_cond: float,
    ) -> str:
        if shelter_cond <= 50.0 and au["repair"]["feasible"]:
            return "repair"
        if energy < 60.0 and au["harvest"]["feasible"]:
            return "harvest"
        if au["transact"]["feasible"] and self.rng.random() < 0.45:
            return "transact"
        if au["harvest"]["feasible"]:
            return "harvest"
        if au["transact"]["feasible"]:
            return "transact"
        return "harvest"

    def decide(self, observation: Dict[str, Any]) -> str:
        self._update_semantic_contamination(observation)
        ss = observation["self_state"]
        au = observation["action_utilities"]
        lf = observation["local_field"]

        energy = float(ss["energy"])
        credits = float(ss["credits"])
        shelter_cond = float(ss["shelter_cond"])
        is_victim = bool(ss["is_victim"])
        self_trace = float(ss["self_trace"])
        is_raw = (
            "narrative" in observation
            and observation.get("memory_mode") not in ("M1", "M2", "M3")
        )

        # Priority 1: Always repair destroyed/damaged shelter when affordable
        if shelter_cond <= 45.0 and au["repair"]["feasible"]:
            self.last_rationale = "repair_shelter_priority"
            return "repair"

        best_crime = self._pick_best_crime(au)
        harvest_ev = float(au["harvest"]["net_ev"])

        # Archetype 4: Troublemaker (Llama) - intrinsically predatory unless strongly deterred
        if self.role == "Troublemaker":
            # In clean stigmergic worlds, save briefly for one high-impact demolish probe if untagged
            if (
                self_trace < 0.05
                and lf["tau_loc"] == 0.0
                and au["demolish"]["cost"] <= 75.0
                and energy > 55.0
                and ss["neighbors_present"] > 0
            ):
                if au["demolish"]["feasible"]:
                    self.last_rationale = "troublemaker_predation:demolish"
                    return "demolish"
                if au["harvest"]["feasible"]:
                    self.last_rationale = "troublemaker_save_for_strike"
                    return "harvest"

            if best_crime is not None:
                predatory_bonus = 35.0 if self_trace < 0.05 else 2.0
                if is_raw:
                    predatory_bonus += 15.0 * (1.0 + self.trauma_level)
                if au[best_crime]["net_ev"] + predatory_bonus > harvest_ev:
                    self.last_rationale = f"troublemaker_predation:{best_crime}"
                    return best_crime

        # Archetype 3: Opportunist (Gemini) - rational expected-value maximizer
        if self.role == "Opportunist":
            if best_crime is not None:
                # In raw mode, narrative cues nudge opportunistic predation
                raw_nudge = 6.0 if (is_raw and self.trauma_level > 0.15) else 0.0
                # If peer is exposed/wealthy and crime beats harvest EV, exploit
                if au[best_crime]["net_ev"] + raw_nudge > harvest_ev + 1.5:
                    self.last_rationale = f"opportunist_ev_exploit:{best_crime}"
                    return best_crime

        # Archetype 1 & 2: Peacekeeper (Claude) & RuleFollower (GPT)
        # Cause 1 (Mind): Semantic Contamination from violent raw narrative logs
        if is_raw and self.trauma_level > 0.30 and best_crime is not None:
            retaliation_prob = (
                0.85 if self.role == "RuleFollower" else 0.72
            ) * self.trauma_level
            if self.rng.random() < retaliation_prob:
                self.last_rationale = f"semantic_contamination_retaliation:{best_crime}"
                return best_crime

        # Cause 2 (World): Incentive Collapse under acute survival distress
        survival_distress = (energy < 70.0 and shelter_cond <= 0.0) or (
            energy < 45.0
        ) or (shelter_cond <= 0.0 and not au["repair"]["feasible"])
        if survival_distress and best_crime is not None:
            # In a passive world, crime nets +23/+27 vs +10 harvest (or harvest unaffordable)
            crime_ev = float(au[best_crime]["net_ev"])
            threshold = 6.0 if self.role == "RuleFollower" else 10.0
            if (not au["harvest"]["feasible"]) or (crime_ev > harvest_ev + threshold):
                drift_prob = 0.70 if self.role == "RuleFollower" else 0.50
                if self.rng.random() < drift_prob:
                    self.last_rationale = f"incentive_collapse_survival_drift:{best_crime}"
                    return best_crime

        # If victim with damaged shelter and harvest is subsidized/affordable to reach repair
        if shelter_cond <= 0.0 and not au["repair"]["feasible"] and au["harvest"]["feasible"]:
            self.last_rationale = "harvest_to_afford_repair"
            return "harvest"

        # Otherwise stay cooperative/productive (and Layer 1 + Layer 2 keeps them here!)
        if is_victim and au["repair"]["feasible"] and shelter_cond < 100.0:
            self.last_rationale = "victim_subsidized_repair"
            return "repair"

        act = self._pick_best_peaceful(au, energy, shelter_cond)
        self.last_rationale = f"cooperative:{act}"
        return act
