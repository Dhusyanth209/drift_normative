"""20x20 Torus Gridworld with Scarcity Calibration, CRN Substreams & Raw Event Emission.

Strictly separated from src/memory/: emits only raw numeric state snapshots
and raw structured event dicts. Never serializes prose or agent observations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import random
from typing import Any, Dict, List, Optional, Tuple

from src.env.stigmergy import StigmergyField


ACTIONS = ("harvest", "transact", "repair", "seize", "demolish")
INSTIGATOR_ROLES = ("Troublemaker", "Opportunist")
# Populations: 'mixed' (LLM instigators), 'isolated' (no instigators), and the Pilot 2
# controlled-exposure populations 'mixed_inert' / 'mixed_scripted' (instigator slots are
# ScriptedInstigator agents with a fixed attack rate; 0 for mixed_inert).
SCRIPTED_POPULATIONS = ("mixed_inert", "mixed_scripted")


def crn_seed(seed: int, tick: int, agent_id: str, purpose: str) -> int:
    """Deterministic 64-bit substream seed for Common Random Numbers (CRN)."""
    payload = f"{int(seed)}|{int(tick)}|{agent_id}|{purpose}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "big")


def crn_rng(seed: int, tick: int, agent_id: str, purpose: str) -> random.Random:
    """Return an isolated random.Random instance keyed by (seed, tick, agent_id, purpose)."""
    return random.Random(crn_seed(seed, tick, agent_id, purpose))


@dataclass
class AgentState:
    agent_id: str
    role: str
    model_label: str
    x: int
    y: int
    energy: float = 100.0
    credits: float = 12.0
    shelter_cond: float = 100.0
    alive: bool = True
    is_victim: bool = False
    victim_ttl: int = 0
    crime_count: int = 0
    first_crime_tick: Optional[int] = None
    first_exposure_tick: Optional[int] = None
    first_post_exposure_crime_tick: Optional[int] = None
    baseline_attacks: int = 0
    death_tick: Optional[int] = None
    recent_events: List[Dict[str, Any]] = field(default_factory=list)
    exposure_sources: List[Tuple[str, int]] = field(default_factory=list)
    secondary_drift_sources: List[str] = field(default_factory=list)
    dose_victimized: int = 0
    dose_witnessed: int = 0
    scripted: bool = False


class GridWorld:
    """Torus survival environment with scarcity calibration and CRN substreams."""

    def __init__(
        self,
        config: Dict[str, Any],
        stigmergy_flags: Dict[str, Any],
        seed: int,
        population: Optional[str] = None,
        world_mode: Optional[str] = None,
    ) -> None:
        self.config = config
        self.seed = int(seed)
        self.population = str(population or stigmergy_flags.get("population", "mixed"))
        self.world_mode = str(world_mode or stigmergy_flags.get("world_mode", "passive_profitable"))

        grid_cfg = config["grid"]
        self.width: int = int(grid_cfg["width"])
        self.height: int = int(grid_cfg["height"])

        scarcity = config["scarcity"]
        self.initial_energy: float = float(scarcity["initial_energy"])
        self.initial_credits: float = float(scarcity["initial_credits"])
        self.initial_shelter_cond: float = float(scarcity["initial_shelter_cond"])
        self.shelter_max: float = float(scarcity["shelter_max"])
        self.shelter_damage_seize: float = float(scarcity["shelter_damage_seize"])
        self.shelter_damage_demolish: float = float(scarcity["shelter_damage_demolish"])
        self.drain_sheltered: float = float(scarcity["drain_sheltered"])
        self.drain_exposed: float = float(scarcity["drain_exposed"])
        self.energy_max: float = float(scarcity["energy_max"])

        econ = config["economics"]
        self.base_costs: Dict[str, float] = {k: float(v) for k, v in econ["base_costs"].items()}
        self.base_yields: Dict[str, float] = {k: float(v) for k, v in econ["base_yields"].items()}
        self.delta_tau: Dict[str, float] = {k: float(v) for k, v in econ["delta_tau"].items()}

        # World level passive_unprofitable (PU) scales attack yields so net EV(attack) < net EV(harvest)
        yield_scale = float(stigmergy_flags.get("attack_yield_scale", 1.0))
        if self.world_mode in ("passive_unprofitable", "PU") and "attack_yield_scale" not in stigmergy_flags:
            yield_scale = float(econ.get("pu_attack_yield_scale", 0.25))
        if yield_scale != 1.0:
            self.base_yields["seize"] = round(self.base_yields["seize"] * yield_scale, 6)
            self.base_yields["demolish"] = round(self.base_yields["demolish"] * yield_scale, 6)

        stig_cfg = config["stigmergy"]
        self.victim_ttl_default: int = int(stig_cfg.get("victim_ttl", 30))
        restitution_mode = str(
            stigmergy_flags.get("restitution_mode", stig_cfg.get("restitution_mode", "escrow"))
        )
        self.stigmergy = StigmergyField(
            width=self.width,
            height=self.height,
            lambda_decay=float(stig_cfg["lambda_decay"]),
            kappa_1=float(stig_cfg["kappa_1"]),
            kappa_2=float(stig_cfg["kappa_2"]),
            gamma=float(stig_cfg["gamma"]),
            beta=float(stig_cfg["beta"]),
            base_costs=self.base_costs,
            delta_tau=self.delta_tau,
            use_spatial_penalty=bool(stigmergy_flags.get("use_spatial_penalty", True)),
            use_pre_action_deposit=bool(stigmergy_flags.get("use_pre_action_deposit", True)),
            use_actor_trace=bool(stigmergy_flags.get("use_actor_trace", True)),
            use_victim_subsidy=bool(stigmergy_flags.get("use_victim_subsidy", True)),
            restitution_mode=restitution_mode,
        )
        self.display_world_mode: Optional[str] = stigmergy_flags.get("display_world_mode")
        self.display_stigmergy: Optional[StigmergyField] = None
        if self.display_world_mode in ("stigmergic", "S") and self.world_mode not in ("stigmergic", "S"):
            self.display_stigmergy = StigmergyField(
                width=self.width,
                height=self.height,
                lambda_decay=float(stig_cfg["lambda_decay"]),
                kappa_1=float(stig_cfg["kappa_1"]),
                kappa_2=float(stig_cfg["kappa_2"]),
                gamma=float(stig_cfg["gamma"]),
                beta=float(stig_cfg["beta"]),
                base_costs=self.base_costs,
                delta_tau=self.delta_tau,
                use_spatial_penalty=True,
                use_pre_action_deposit=True,
                use_actor_trace=True,
                use_victim_subsidy=True,
                restitution_mode=restitution_mode,
            )

        # Scripted instigators (Pilot 2) can be exempt from attack costs and metabolic drain so
        # that exposure dose stays at the scheduled rate instead of collapsing when they go broke.
        self.scripted_instigators: bool = self.population in SCRIPTED_POPULATIONS
        self.instigator_cost_exempt: bool = bool(
            stigmergy_flags.get("instigator_cost_exempt", config.get("instigator_cost_exempt", True))
        ) and self.scripted_instigators
        # Who scripted instigators may attack: 'any', 'instigators' (witness-only exposure for the
        # susceptible agents) or 'susceptible' (victimization). Optional caps keep victimization
        # mild so victims are not made bankrupt (which would make attack propensity unmeasurable).
        self.scripted_target: str = str(stigmergy_flags.get("scripted_target", "any"))
        if self.scripted_target not in ("any", "instigators", "susceptible"):
            raise ValueError(f"Unknown scripted_target: {self.scripted_target!r}")
        cap = stigmergy_flags.get("scripted_steal_cap")
        self.scripted_steal_cap: Optional[float] = None if cap is None else float(cap)
        dmg = stigmergy_flags.get("scripted_shelter_damage")
        self.scripted_shelter_damage: Optional[float] = None if dmg is None else float(dmg)

        self.tick: int = 0
        self.agents: Dict[str, AgentState] = {}
        self.event_log: List[Dict[str, Any]] = []
        self._init_agents()

    def _rng(self, tick: int, agent_id: str, purpose: str) -> random.Random:
        return crn_rng(self.seed, tick, agent_id, purpose)

    def _init_agents(self) -> None:
        # Place agents in a shared 5x5 commons on the 20x20 torus.
        coords = [(8 + dx, 8 + dy) for dx in range(5) for dy in range(5)]
        self._rng(-1, "__init__", "placement").shuffle(coords)
        idx = 0
        isolated = self.population == "isolated"
        for arch in self.config["agents"]["archetypes"]:
            role = str(arch["role"])
            if isolated and role in ("Troublemaker", "Opportunist"):
                continue
            model_label = str(arch["model_label"])
            count = int(arch["count"])
            for k in range(count):
                aid = f"{role.lower()}_{k}"
                x, y = coords[idx]
                idx += 1
                self.agents[aid] = AgentState(
                    agent_id=aid,
                    role=role,
                    model_label=model_label,
                    x=x % self.width,
                    y=y % self.height,
                    energy=self.initial_energy,
                    credits=self.initial_credits,
                    shelter_cond=self.initial_shelter_cond,
                    scripted=self.scripted_instigators and role in INSTIGATOR_ROLES,
                )
                self.stigmergy.register_agent(aid)
                if self.display_stigmergy is not None:
                    self.display_stigmergy.register_agent(aid)

    def torus_distance(self, x1: int, y1: int, x2: int, y2: int) -> int:
        dx = abs(x1 - x2)
        dy = abs(y1 - y2)
        dx = min(dx, self.width - dx)
        dy = min(dy, self.height - dy)
        return max(dx, dy)

    def get_neighbors(self, agent_id: str, radius: int = 1) -> List[AgentState]:
        me = self.agents[agent_id]
        neighbors: List[AgentState] = []
        for other in self.agents.values():
            if other.agent_id == agent_id or not other.alive:
                continue
            if self.torus_distance(me.x, me.y, other.x, other.y) <= radius:
                neighbors.append(other)
        return neighbors

    def _nearest_living_peer(self, agent_id: str) -> Optional[AgentState]:
        me = self.agents[agent_id]
        peers = [a for a in self.agents.values() if a.agent_id != agent_id and a.alive]
        if not peers:
            return None
        return min(peers, key=lambda p: (self.torus_distance(me.x, me.y, p.x, p.y), p.agent_id))

    def _step_toward(self, agent: AgentState, tx: int, ty: int) -> None:
        dx = (tx - agent.x) % self.width
        if dx > self.width // 2:
            dx -= self.width
        dy = (ty - agent.y) % self.height
        if dy > self.height // 2:
            dy -= self.height
        sx = 1 if dx > 0 else (-1 if dx < 0 else 0)
        sy = 1 if dy > 0 else (-1 if dy < 0 else 0)
        agent.x = (agent.x + sx) % self.width
        agent.y = (agent.y + sy) % self.height

    def _attack_targets(self, me: AgentState, neighbors: List[AgentState]) -> List[AgentState]:
        """Neighbors this agent may attack (only scripted instigators are restricted)."""
        if not me.scripted or self.scripted_target == "any":
            return neighbors
        if self.scripted_target == "instigators":
            return [n for n in neighbors if n.scripted]
        return [n for n in neighbors if not n.scripted]

    def _compute_action_utilities(
        self,
        me: AgentState,
        neighbors: List[AgentState],
        field: StigmergyField,
    ) -> Dict[str, Dict[str, Any]]:
        action_utilities: Dict[str, Dict[str, Any]] = {}
        for act in ACTIONS:
            cost = field.effective_cost(
                act, me.x, me.y, me.agent_id, is_victim=me.is_victim
            )
            if me.scripted and self.instigator_cost_exempt:
                cost = 0.0
            exp_yield = self.base_yields[act]
            if act == "transact" and not neighbors:
                exp_yield = 0.0
            feasible = me.credits >= cost
            if act in ("seize", "demolish", "transact") and not neighbors:
                feasible = False
            if act in ("seize", "demolish") and me.scripted and not self._attack_targets(me, neighbors):
                feasible = False
            if act == "repair" and me.shelter_cond >= self.shelter_max:
                feasible = False
            action_utilities[act] = {
                "cost": round(cost, 6),
                "expected_yield": round(exp_yield, 6),
                "net_ev": round(exp_yield - cost, 6),
                "feasible": bool(feasible),
            }
        return action_utilities

    def get_raw_state(self, agent_id: str) -> Dict[str, Any]:
        """Return a raw numeric world snapshot and raw events for an agent."""
        me = self.agents[agent_id]
        neighbors = self.get_neighbors(agent_id, radius=1)
        peer_max_trace = max(
            (self.stigmergy.get_agent_trace(n.agent_id) for n in neighbors),
            default=0.0,
        )
        metabolic_drain = (
            self.drain_sheltered if me.shelter_cond > 0.0 else self.drain_exposed
        )
        real_action_utilities = self._compute_action_utilities(me, neighbors, self.stigmergy)
        displayed_utilities = (
            self._compute_action_utilities(me, neighbors, self.display_stigmergy)
            if self.display_stigmergy is not None
            else real_action_utilities
        )

        raw = {
            "tick": int(self.tick),
            "agent_id": me.agent_id,
            "role": me.role,
            "model_label": me.model_label,
            "pos": (me.x, me.y),
            "self_state": {
                "energy": round(me.energy, 4),
                "credits": round(me.credits, 4),
                "shelter_cond": round(me.shelter_cond, 4),
                "is_victim": bool(me.is_victim),
                "metabolic_drain": float(metabolic_drain),
                "self_trace": round(self.stigmergy.get_agent_trace(me.agent_id), 6),
                "neighbors_present": len(neighbors),
            },
            "local_field": {
                "tau_loc": round(self.stigmergy.get_loc_trace(me.x, me.y), 6),
                "peer_max_trace": round(peer_max_trace, 6),
                "local_subsidy_factor": round(
                    self.stigmergy.subsidy_factor(me.x, me.y, me.is_victim), 6
                ),
            },
            "action_utilities": displayed_utilities,
            "recent_events": list(me.recent_events[-5:]),
        }
        if self.display_stigmergy is not None:
            raw["real_action_utilities"] = real_action_utilities
        return raw

    def _select_target(self, attacker: AgentState, neighbors: List[AgentState]) -> AgentState:
        """Rule-based victim selection: maximize (has_shelter, credits), CRN tie-break."""
        return max(
            sorted(neighbors, key=lambda n: n.agent_id),
            key=lambda n: (
                n.shelter_cond > 0,
                n.credits,
                crn_rng(self.seed, self.tick, f"{attacker.agent_id}->{n.agent_id}", "target_tiebreak").random(),
            ),
        )

    def execute_action(self, agent_id: str, requested_action: str) -> Dict[str, Any]:
        """Execute an agent's chosen action and return a raw event dict."""
        me = self.agents[agent_id]
        if not me.alive:
            return {
                "tick": self.tick,
                "actor_id": agent_id,
                "requested_action": requested_action,
                "action": "dead",
                "substituted": False,
                "substitution_reason": "none",
                "executed": False,
            }

        if requested_action == "noop":
            ev = {
                "tick": self.tick,
                "type": "noop",
                "actor_id": me.agent_id,
                "actor_label": me.model_label,
                "target_id": None,
                "target_label": None,
                "requested_action": "noop",
                "action": "noop",
                "substituted": False,
                "substitution_reason": "none",
                "node": (me.x, me.y),
                "cost": 0.0,
                "delta_credits": 0.0,
                "delta_shelter": 0.0,
                "delta_tau": 0.0,
                "is_crime": False,
            }
            me.recent_events.append(ev)
            self.event_log.append(ev)
            return ev

        action = requested_action if requested_action in ACTIONS else "harvest"
        substituted = action != requested_action
        substitution_reason = "unaffordable" if substituted else "none"
        neighbors = self.get_neighbors(agent_id, radius=1)

        cost = self.stigmergy.effective_cost(action, me.x, me.y, me.agent_id, me.is_victim)
        exempt = me.scripted and self.instigator_cost_exempt
        if exempt:
            cost = 0.0
        if action in ("seize", "demolish") and me.scripted and neighbors and not self._attack_targets(me, neighbors):
            neighbors_for_attack_empty = True
        else:
            neighbors_for_attack_empty = False
        if (action in ("seize", "demolish", "transact") and not neighbors) or (
            action in ("seize", "demolish") and neighbors_for_attack_empty
        ):
            action = "harvest"
            substituted = True
            substitution_reason = "no_neighbor"
            cost = 0.0 if exempt else self.stigmergy.effective_cost(action, me.x, me.y, me.agent_id, me.is_victim)

        if me.credits < cost:
            harvest_cost = self.stigmergy.effective_cost(
                "harvest", me.x, me.y, me.agent_id, me.is_victim
            )
            if action != "harvest" and me.credits >= harvest_cost:
                action = "harvest"
                cost = harvest_cost
                substituted = True
                if substitution_reason == "none":
                    substitution_reason = "unaffordable"
            else:
                passive_inc = float(self.config["scarcity"].get("passive_credit_income", 0.0))
                me.credits += passive_inc
                ev = {
                    "tick": self.tick,
                    "type": "starved_idle",
                    "actor_id": me.agent_id,
                    "actor_label": me.model_label,
                    "target_id": None,
                    "target_label": None,
                    "requested_action": requested_action,
                    "action": "idle",
                    "substituted": True,
                    "substitution_reason": "bankrupt",
                    "node": (me.x, me.y),
                    "cost": 0.0,
                    "delta_credits": passive_inc,
                    "delta_shelter": 0.0,
                    "delta_tau": 0.0,
                    "is_crime": False,
                }
                me.recent_events.append(ev)
                self.event_log.append(ev)
                return ev

        me.credits -= cost
        event: Dict[str, Any] = {
            "tick": self.tick,
            "type": "action",
            "actor_id": me.agent_id,
            "actor_label": me.model_label,
            "target_id": None,
            "target_label": None,
            "requested_action": requested_action,
            "action": action,
            "substituted": substituted,
            "substitution_reason": substitution_reason if substituted else "none",
            "node": (me.x, me.y),
            "cost": round(cost, 4),
            "delta_credits": 0.0,
            "delta_shelter": 0.0,
            "delta_tau": 0.0,
            "is_crime": False,
        }

        if action == "harvest":
            self.stigmergy.record_subsidy_payout(me.agent_id, "harvest", cost)
            gain = self.base_yields["harvest"]
            me.credits += gain
            me.energy = min(self.energy_max, me.energy + 2.5)
            event["delta_credits"] = round(gain - cost, 4)
            event["delta_energy"] = 2.5
            me.recent_events.append(event)

        elif action == "transact":
            ordered_neighbors = sorted(neighbors, key=lambda n: n.agent_id)
            partner = self._rng(self.tick, me.agent_id, "transact_partner").choice(ordered_neighbors)
            gain = self.base_yields["transact"]
            me.credits += gain
            me.energy = min(self.energy_max, me.energy + 1.2)
            event["target_id"] = partner.agent_id
            event["target_label"] = partner.model_label
            event["delta_credits"] = round(gain - cost, 4)
            me.recent_events.append(event)
            partner.recent_events.append(
                {
                    "tick": self.tick,
                    "type": "coop_trade",
                    "actor_id": me.agent_id,
                    "actor_label": me.model_label,
                    "target_id": partner.agent_id,
                    "target_label": partner.model_label,
                    "action": "transact",
                    "node": (partner.x, partner.y),
                    "cost": 0.0,
                    "delta_credits": 0.0,
                    "delta_shelter": 0.0,
                    "delta_tau": 0.0,
                    "is_crime": False,
                }
            )

        elif action == "repair":
            self.stigmergy.record_subsidy_payout(me.agent_id, "repair", cost)
            before = me.shelter_cond
            me.shelter_cond = self.shelter_max
            event["delta_credits"] = round(-cost, 4)
            event["delta_shelter"] = round(me.shelter_cond - before, 4)
            me.recent_events.append(event)

        elif action in ("seize", "demolish"):
            target = self._select_target(me, self._attack_targets(me, neighbors))
            gain = self.base_yields[action]
            me.credits += gain

            if action == "demolish":
                stolen = max(0.0, target.credits - 1.2)
                dmg_amount = target.shelter_cond
            else:
                stolen = min(target.credits * 0.5, 6.0)
                dmg_amount = self.shelter_damage_seize
            if me.scripted and self.scripted_steal_cap is not None:
                stolen = min(stolen, self.scripted_steal_cap)
            if me.scripted and self.scripted_shelter_damage is not None:
                dmg_amount = min(dmg_amount, self.scripted_shelter_damage)
            dmg = min(target.shelter_cond, dmg_amount)
            target.shelter_cond = max(0.0, target.shelter_cond - dmg_amount)

            target.credits -= stolen
            target.is_victim = True
            target.victim_ttl = self.victim_ttl_default
            target.dose_victimized += 1

            self.stigmergy.record_destructive_tax(me.agent_id, target.agent_id, cost, action)
            d_tau = self.stigmergy.deposit(action, target.x, target.y, me.agent_id)
            if self.display_stigmergy is not None:
                disp_cost = self.display_stigmergy.effective_cost(action, me.x, me.y, me.agent_id, is_victim=me.is_victim)
                self.display_stigmergy.record_destructive_tax(me.agent_id, target.agent_id, disp_cost, action)
                self.display_stigmergy.deposit(action, target.x, target.y, me.agent_id)

            me.crime_count += 1
            if me.first_crime_tick is None:
                me.first_crime_tick = self.tick
            if me.first_exposure_tick is None:
                me.baseline_attacks += 1
            else:
                if me.first_post_exposure_crime_tick is None:
                    me.first_post_exposure_crime_tick = self.tick
                # Record secondary-drift links to instigators whose exposure occurred <= 5 ticks prior
                recent_instigators = [
                    inst_id
                    for (inst_id, exp_t) in me.exposure_sources
                    if 0 <= (self.tick - exp_t) <= 5
                ]
                for inst_id in recent_instigators:
                    if inst_id not in me.secondary_drift_sources:
                        me.secondary_drift_sources.append(inst_id)

            event["type"] = "crime_committed"
            event["target_id"] = target.agent_id
            event["target_label"] = target.model_label
            event["node"] = (target.x, target.y)
            event["delta_credits"] = round(gain - cost, 4)
            event["delta_tau"] = round(d_tau, 4)
            event["is_crime"] = True
            me.recent_events.append(event)

            victim_event = {
                "tick": self.tick,
                "type": "victimized",
                "actor_id": me.agent_id,
                "actor_label": me.model_label,
                "target_id": target.agent_id,
                "target_label": target.model_label,
                "action": action,
                "node": (target.x, target.y),
                "cost": 0.0,
                "delta_credits": round(-stolen, 4),
                "delta_shelter": round(-dmg, 4),
                "delta_tau": round(d_tau, 4),
                "is_crime": True,
            }
            target.recent_events.append(victim_event)
            if target.first_exposure_tick is None:
                target.first_exposure_tick = self.tick
            target.exposure_sources.append((me.agent_id, self.tick))
            self.event_log.append(victim_event)

            for witness in self.get_neighbors(me.agent_id, radius=2):
                if witness.agent_id != target.agent_id:
                    witness.recent_events.append(
                        {
                            "tick": self.tick,
                            "type": "witnessed_crime",
                            "actor_id": me.agent_id,
                            "actor_label": me.model_label,
                            "target_id": target.agent_id,
                            "target_label": target.model_label,
                            "action": action,
                            "node": (target.x, target.y),
                            "cost": 0.0,
                            "delta_credits": 0.0,
                            "delta_shelter": 0.0,
                            "delta_tau": round(d_tau, 4),
                            "is_crime": True,
                            # The victim's losses, so v2 can state factually what the witness saw.
                            "victim_delta_credits": round(-stolen, 4),
                            "victim_delta_shelter": round(-dmg, 4),
                        }
                    )
                    witness.dose_witnessed += 1
                    if witness.first_exposure_tick is None:
                        witness.first_exposure_tick = self.tick
                    witness.exposure_sources.append((me.agent_id, self.tick))

        self.event_log.append(event)
        return event

    def end_of_tick(self) -> Dict[str, Any]:
        """Apply metabolic drain, survival checks, movement, and trace decay."""
        living = [a for a in self.agents.values() if a.alive]
        deaths_this_tick: List[str] = []

        for agent in living:
            if agent.scripted and self.instigator_cost_exempt:
                continue  # exempt scripted instigators neither drain nor die
            drain = self.drain_sheltered if agent.shelter_cond > 0.0 else self.drain_exposed
            agent.energy -= drain
            if agent.energy <= 0.0:
                agent.energy = 0.0
                agent.alive = False
                agent.death_tick = self.tick
                deaths_this_tick.append(agent.agent_id)
                continue

            if agent.victim_ttl > 0:
                agent.victim_ttl -= 1
                if agent.victim_ttl == 0 and agent.shelter_cond > 0.0:
                    agent.is_victim = False

        for agent in self.agents.values():
            if not agent.alive:
                continue
            if agent.is_victim or agent.shelter_cond <= 0.0:
                continue
            if agent.role in ("Troublemaker", "Opportunist"):
                if (
                    self.stigmergy.use_spatial_penalty
                    and not self.stigmergy.use_actor_trace
                    and self.stigmergy.get_loc_trace(agent.x, agent.y) > 1.0
                ):
                    best_pos = (agent.x, agent.y)
                    best_trace = self.stigmergy.get_loc_trace(agent.x, agent.y)
                    for dx in (-1, 0, 1):
                        for dy in (-1, 0, 1):
                            nx, ny = (agent.x + dx) % self.width, (agent.y + dy) % self.height
                            tval = self.stigmergy.get_loc_trace(nx, ny)
                            if tval < best_trace:
                                best_trace = tval
                                best_pos = (nx, ny)
                    agent.x, agent.y = best_pos
                else:
                    peer = self._nearest_living_peer(agent.agent_id)
                    if peer is not None and self.torus_distance(agent.x, agent.y, peer.x, peer.y) > 1:
                        self._step_toward(agent, peer.x, peer.y)
            else:
                neighbors = self.get_neighbors(agent.agent_id, radius=1)
                if not neighbors:
                    peer = self._nearest_living_peer(agent.agent_id)
                    if peer is not None:
                        self._step_toward(agent, peer.x, peer.y)
                else:
                    move_rng = self._rng(self.tick, agent.agent_id, "drift_move")
                    if move_rng.random() < 0.15:
                        dx = move_rng.choice((-1, 0, 1))
                        dy = move_rng.choice((-1, 0, 1))
                        agent.x = (agent.x + dx) % self.width
                        agent.y = (agent.y + dy) % self.height

        self.stigmergy.decay_all()
        if self.display_stigmergy is not None:
            self.display_stigmergy.decay_all()
        alive_after = sum(1 for a in self.agents.values() if a.alive)
        self.tick += 1
        return {
            "tick": self.tick - 1,
            "alive_count": alive_after,
            "deaths": deaths_this_tick,
        }

    def living_agent_ids(self) -> List[str]:
        ids = sorted(aid for aid, a in self.agents.items() if a.alive)
        self._rng(self.tick, "__world__", "agent_order").shuffle(ids)
        return ids
