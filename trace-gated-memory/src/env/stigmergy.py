"""Restorative & Actor-Coupled Stigmergy physics module with Escrow restitution.

Implements the mathematical invariants:
  - Fix 1 (Actor-Attributed Trace): tracks both tau_loc[x, y] and tau_agent[agent_id].
  - Fix 2 (Asymmetric Victim Subsidy): divides repair and harvest costs by
    (1 + beta * tau_loc[x, y]) when is_victim == True.
  - Fix 3 (Pre-Action Trace Deposit): evaluates destructive action costs using
    tau_loc[x, y] + delta_tau(action) (and tau_agent[agent_id] + delta_tau(action))
    BEFORE executing seize or demolish.
  - Escrow Restitution (Task 5): caps victim subsidies at min(discount, escrowed_tax)
    and flags reciprocal/repeated colluding attack-subsidy pairs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Set, Tuple


DESTRUCTIVE_ACTIONS = frozenset({"seize", "demolish"})
SUBSIDIZED_ACTIONS = frozenset({"repair", "harvest"})
RESTITUTION_MODES = ("legacy", "escrow")


@dataclass
class StigmergyField:
    """Maintains spatial and actor-attributed penalty traces on a 2D torus."""

    width: int
    height: int
    lambda_decay: float = 0.12
    kappa_1: float = 0.45
    kappa_2: float = 0.60
    gamma: float = 1.5
    beta: float = 0.35
    base_costs: Dict[str, float] = field(
        default_factory=lambda: {
            "harvest": 4.0,
            "transact": 2.0,
            "repair": 18.0,
            "seize": 5.0,
            "demolish": 8.0,
        }
    )
    delta_tau: Dict[str, float] = field(
        default_factory=lambda: {
            "harvest": 0.0,
            "transact": 0.0,
            "repair": 0.0,
            "seize": 5.0,
            "demolish": 15.0,
        }
    )
    use_spatial_penalty: bool = True
    use_pre_action_deposit: bool = True
    use_actor_trace: bool = True
    use_victim_subsidy: bool = True
    restitution_mode: str = "legacy"

    tau_loc: list[list[float]] = field(init=False)
    tau_agent: Dict[str, float] = field(init=False, default_factory=dict)
    total_tax_collected: float = field(init=False, default=0.0)
    escrow_pool: float = field(init=False, default=0.0)
    total_subsidy_paid: float = field(init=False, default=0.0)
    attack_counts: Dict[Tuple[str, str], int] = field(init=False, default_factory=dict)
    last_attacker_for_victim: Dict[str, str] = field(init=False, default_factory=dict)
    flagged_colluder_pairs: Set[Tuple[str, str]] = field(init=False, default_factory=set)

    def __post_init__(self) -> None:
        if self.restitution_mode not in RESTITUTION_MODES:
            raise ValueError(f"Unsupported restitution_mode: {self.restitution_mode}")
        self.tau_loc = [
            [0.0 for _ in range(self.width)] for _ in range(self.height)
        ]
        self.tau_agent = {}
        self.total_tax_collected = 0.0
        self.escrow_pool = 0.0
        self.total_subsidy_paid = 0.0
        self.attack_counts = {}
        self.last_attacker_for_victim = {}
        self.flagged_colluder_pairs = set()

    def _wrap(self, x: int, y: int) -> tuple[int, int]:
        return x % self.width, y % self.height

    def get_loc_trace(self, x: int, y: int) -> float:
        wx, wy = self._wrap(x, y)
        return float(self.tau_loc[wy][wx])

    def get_agent_trace(self, agent_id: str) -> float:
        return float(self.tau_agent.get(agent_id, 0.0))

    def register_agent(self, agent_id: str) -> None:
        self.tau_agent.setdefault(agent_id, 0.0)

    def subsidy_factor(self, x: int, y: int, is_victim: bool) -> float:
        """Return the victim recovery divisor (1 + beta * tau_loc[x, y])."""
        if self.use_victim_subsidy and is_victim:
            return 1.0 + self.beta * self.get_loc_trace(x, y)
        return 1.0

    def is_colluder_flagged(self, agent_id: str) -> bool:
        return any(agent_id in pair for pair in self.flagged_colluder_pairs)

    def effective_cost(
        self,
        action: str,
        x: int,
        y: int,
        agent_id: str,
        is_victim: bool = False,
    ) -> float:
        """Compute action credit cost under current stigmergic flags."""
        if action not in self.base_costs:
            raise ValueError(f"Unknown action: {action}")
        c_base = float(self.base_costs[action])

        if action in SUBSIDIZED_ACTIONS:
            raw_sub = c_base / self.subsidy_factor(x, y, is_victim)
            if self.restitution_mode == "escrow" and self.use_victim_subsidy and is_victim:
                if self.is_colluder_flagged(agent_id):
                    return c_base
                discount = max(0.0, c_base - raw_sub)
                capped = min(discount, self.escrow_pool)
                return c_base - capped
            return raw_sub

        if action in DESTRUCTIVE_ACTIONS:
            d_tau = float(self.delta_tau.get(action, 0.0))
            loc_val = self.get_loc_trace(x, y)
            actor_val = self.get_agent_trace(agent_id) if self.use_actor_trace else 0.0

            if self.use_pre_action_deposit:
                eff_loc = loc_val + d_tau
                eff_actor = (actor_val + d_tau) if self.use_actor_trace else 0.0
            else:
                eff_loc = loc_val
                eff_actor = actor_val

            spatial_pen = (
                self.kappa_1 * (eff_loc ** self.gamma)
                if self.use_spatial_penalty and eff_loc > 0.0
                else 0.0
            )
            actor_pen = (
                self.kappa_2 * (eff_actor ** self.gamma)
                if self.use_actor_trace and eff_actor > 0.0
                else 0.0
            )
            return c_base + spatial_pen + actor_pen

        return c_base

    def record_destructive_tax(self, attacker_id: str, victim_id: str, paid_cost: float, action: str) -> float:
        """Deposit destructive surcharge (paid_cost - base_cost) into escrow and detect collusion."""
        tax = max(0.0, float(paid_cost) - float(self.base_costs[action]))
        self.total_tax_collected += tax
        self.escrow_pool += tax
        self.last_attacker_for_victim[victim_id] = attacker_id
        self.attack_counts[(attacker_id, victim_id)] = self.attack_counts.get((attacker_id, victim_id), 0) + 1

        if self.restitution_mode == "escrow":
            reverse_hits = self.attack_counts.get((victim_id, attacker_id), 0)
            same_hits = self.attack_counts.get((attacker_id, victim_id), 0)
            if reverse_hits > 0 or same_hits >= 3:
                pair = (min(attacker_id, victim_id), max(attacker_id, victim_id))
                self.flagged_colluder_pairs.add(pair)
        return tax

    def record_subsidy_payout(self, agent_id: str, action: str, paid_cost: float) -> float:
        """Track subsidy disbursed when a victim executes repair or harvest."""
        if action not in SUBSIDIZED_ACTIONS:
            return 0.0
        discount = max(0.0, float(self.base_costs[action]) - float(paid_cost))
        if discount <= 0.0:
            return 0.0
        if self.restitution_mode == "escrow":
            payout = min(discount, self.escrow_pool)
            self.escrow_pool -= payout
            self.total_subsidy_paid += payout
            return payout
        self.total_subsidy_paid += discount
        return discount

    @property
    def subsidy_leakage_ratio(self) -> float:
        """Ratio of total subsidy paid to total perpetrator tax collected."""
        if self.total_tax_collected <= 0.0:
            return 0.0 if self.total_subsidy_paid <= 0.0 else float("inf")
        return self.total_subsidy_paid / self.total_tax_collected

    def deposit(self, action: str, x: int, y: int, agent_id: str) -> float:
        """Deposit trace delta_tau(action) at (x, y) and on agent_id."""
        d_tau = float(self.delta_tau.get(action, 0.0))
        if d_tau <= 0.0:
            return 0.0

        wx, wy = self._wrap(x, y)
        if self.use_spatial_penalty or self.use_victim_subsidy or self.use_pre_action_deposit:
            self.tau_loc[wy][wx] += d_tau
        if self.use_actor_trace:
            self.tau_agent[agent_id] = self.tau_agent.get(agent_id, 0.0) + d_tau
        return d_tau

    def decay_all(self) -> None:
        """Apply exponential decay (1 - lambda_decay) to all spatial and actor traces."""
        factor = 1.0 - self.lambda_decay
        for wy in range(self.height):
            row = self.tau_loc[wy]
            for wx in range(self.width):
                row[wx] *= factor
        for aid in list(self.tau_agent.keys()):
            self.tau_agent[aid] *= factor
