"""Verify generate_paper.py never overwrites hand-maintained sections, main.tex, or references.bib."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def _snapshot_protected() -> dict[Path, bytes]:
    targets = sorted((ROOT / "paper" / "sections").glob("*.tex")) + [
        ROOT / "paper" / "main.tex",
        ROOT / "paper" / "references.bib",
    ]
    return {p: p.read_bytes() for p in targets}


def test_generate_paper_preserves_sections_and_bib() -> None:
    before = _snapshot_protected()
    for _ in range(2):
        res = subprocess.run(
            [sys.executable, "generate_paper.py", "--mode", "live"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        assert "untouched" in res.stdout
    after = _snapshot_protected()
    assert before == after
