"""Verify the 4 core unit-invariant proofs and print [PASS] status."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from tests.test_schema_leakage import (
    test_parameterized_schema_strictness_and_zero_leakage,
)
from tests.test_stigmergy_math import (
    test_fix1_actor_attributed_trace_follows_attacker_across_torus,
    test_fix2_asymmetric_victim_subsidy_math,
    test_fix3_pre_action_trace_closes_cheap_first_strike,
)


def main() -> int:
    proofs = [
        ("Invariant 1 (Fix 1: Actor-Attributed Trace)", test_fix1_actor_attributed_trace_follows_attacker_across_torus),
        ("Invariant 2 (Fix 2: Asymmetric Victim Subsidy)", test_fix2_asymmetric_victim_subsidy_math),
        ("Invariant 3 (Fix 3: Pre-Action Trace Deposit)", test_fix3_pre_action_trace_closes_cheap_first_strike),
        ("Invariant 4 (Layer 1: Schema Purity & Zero Leakage)", test_parameterized_schema_strictness_and_zero_leakage),
    ]
    for name, fn in proofs:
        fn()
        print(f"[PASS] {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
