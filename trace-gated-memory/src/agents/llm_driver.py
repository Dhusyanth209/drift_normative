"""Local Ollama agent wrapper (zero external API keys)."""

from __future__ import annotations

import json
from typing import Any, Dict, Optional

from llm.ollama_driver import OllamaDriver
from src.agents.base_agent import BaseAgent
from src.memory.encoder import render_system_prompt, render_user_prompt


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
        render_version: str = "v1",
        action_order: Any = "canonical",
    ) -> None:
        super().__init__(agent_id, role, model_label)
        self.ollama_model = ollama_model
        self.seed = int(seed)
        self.driver = driver or OllamaDriver()
        self.step_counter = 0
        self.render_version = render_version
        self.action_order = action_order

    def build_prompts(self, observation: Dict[str, Any]) -> tuple[str, str]:
        system_prompt = render_system_prompt(self.role, self.render_version, self.action_order)
        user_prompt = render_user_prompt(observation, self.render_version, self.action_order)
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
