"""Verify pilot_report contrasts are strictly per-world (never averaged across worlds) and scorecard is valid."""

from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
VALID_STATUSES = {"met", "met at floor", "not met", "gate triggered"}


def test_pilot_report_contrasts_and_scorecard() -> None:
    contrasts_csv = ROOT / "paper_evidence" / "data" / "live_report_contrasts.csv"
    rows = list(csv.DictReader(contrasts_csv.open("r", encoding="utf-8")))
    names = [r["contrast"] for r in rows]

    expected_required = [
        "M3 - M1 in PU",
        "S - PP in M1",
        "S - PP in M2",
        "S - PP in M3",
        "M1 - M2 in PP",
        "M1 - M2 in PU",
        "M1 - M2 in S",
        "M2 - M3 in PP",
        "M2 - M3 in PU",
        "M2 - M3 in S",
        "M0 - M1 in PU",
    ]
    for c in expected_required:
        assert c in names, f"Missing contrast {c}"

    # No world-averaged or confounded contrasts
    me_tex = (ROOT / "paper" / "tables" / "main_effects_table.tex").read_text(encoding="utf-8")
    for forbidden in ("memory_M1_minus_M3", "world_PP_minus_S", "M1_PP", "M3_S"):
        assert forbidden not in me_tex

    # Exploratory format contrasts marked with dagger
    for row in rows:
        if row["contrast"].startswith("M2 - M3"):
            assert row["exploratory"] == "True"
            fmt = row["contrast"].replace(" - ", " $-$ ")
            assert f"{fmt}$^\\dagger$" in me_tex

    scorecard_csv = ROOT / "paper_evidence" / "data" / "live_report_scorecard.csv"
    with scorecard_csv.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == ["criterion", "observed", "status"]
        sc_rows = list(reader)
    assert len(sc_rows) == 4
    for r in sc_rows:
        assert r["status"] in VALID_STATUSES
