"""Verify small-n (<5 events) cells in attribution_table.tex print counts only without % or CI."""

from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def test_attribution_small_n_cells_suppress_pct_and_ci() -> None:
    attr_csv = ROOT / "paper_evidence" / "data" / "live_report_attribution.csv"
    rows = {r["condition_id"]: r for r in csv.DictReader(attr_csv.open("r", encoding="utf-8"))}
    tex = (ROOT / "paper" / "tables" / "attribution_table.tex").read_text(encoding="utf-8")

    for line in tex.splitlines():
        if "&" not in line or "Cell" in line:
            continue
        first_col = line.split("&", 1)[0].strip().replace("\\_", "_")
        if first_col in rows and int(rows[first_col]["total_first_violations"]) < 5:
            assert "\\%" not in line, f"Small-n cell {first_col} must not print percentage: {line}"
            assert "[" not in line and "]" not in line, f"Small-n cell {first_col} must not print CI: {line}"
    assert "CI" not in tex
