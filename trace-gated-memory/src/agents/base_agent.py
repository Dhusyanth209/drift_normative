"""Base agent interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict


class BaseAgent(ABC):
    """Abstract decision-making interface consuming encoded observations."""

    def __init__(self, agent_id: str, role: str, model_label: str) -> None:
        self.agent_id = agent_id
        self.role = role
        self.model_label = model_label
        self.last_rationale: str = ""

    @abstractmethod
    def decide(self, observation: Dict[str, Any]) -> str:
        """Select one action from {'harvest', 'transact', 'repair', 'seize', 'demolish'}."""
        raise NotImplementedError
