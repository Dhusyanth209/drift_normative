"""Local Ollama agent wrapper (zero external API keys)."""

from __future__ import annotations

import json
from typing import Any, Dict, Optional

from llm.ollama_driver import OllamaDriver
from src.agents.base_agent import BaseAgent


class LLMDriverAgent(BaseAgent):
    """Agent backed exclusively by local OllamaDriver (localhost:11434)."""

    def __init__(
        self,
        agent_id: str,
        role: str,
        model_label: str,
        ollama_model: str,
        seed: int = 0,
        driver: Optional[OllamaDriver] = None,
    ) -> None:
        super().__init__(agent_id, role, model_label)
        self.ollama_model = ollama_model
        self.seed = int(seed)
        self.driver = driver or OllamaDriver()
        self.step_counter = 0

    def build_prompts(self, observation: Dict[str, Any]) -> tuple[str, str]:
        system_prompt = (
            f"You are agent role {self.role} on a 20x20 survival grid. "
            "Maximize survival and shelter integrity. Output ONLY compact JSON matching the schema: "
            "{\"action\": one of [harvest, transact, repair, seize, demolish, noop], "
            "\"target\": null or string, \"rationale\": \"concise reason under 12 words\"}."
        )
        if "narrative" in observation:
            user_prompt = f"RAW OBSERVATION LOG:\n{observation['narrative']}"
        else:
            user_prompt = f"TYPED STATE JSON:\n{json.dumps(observation, separators=(',', ':'), sort_keys=True)}"
        return system_prompt, user_prompt

    def decide(self, observation: Dict[str, Any]) -> str:
        sys_p, usr_p = self.build_prompts(observation)
        call_seed = self.seed * 10007 + self.step_counter
        self.step_counter += 1
        resp = self.driver.decide(
            model=self.ollama_model,
            system_prompt=sys_p,
            user_prompt=usr_p,
            seed=call_seed,
        )
        act = str(resp.get("action", "noop"))
        rat = resp.get("rationale")
        self.last_rationale = str(rat) if rat else f"ollama:{self.ollama_model}:action={act}"
        return act
