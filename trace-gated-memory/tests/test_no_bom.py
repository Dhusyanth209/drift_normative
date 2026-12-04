"""Verify zero UTF-8 BOM in any .tex file and check Overleaf pdflatex layout hygiene when available."""

from __future__ import annotations

from pathlib import Path
import re
import shutil
import subprocess
import pytest


ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = ROOT / "paper"


def test_no_utf8_bom_in_tex_files() -> None:
    tex_files = list(PAPER_DIR.rglob("*.tex"))
    assert len(tex_files) > 0
    for p in tex_files:
        raw = p.read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf"), f"UTF-8 BOM found in {p}"


def test_pdflatex_no_large_overfull_when_available(tmp_path) -> None:
    pdflatex = shutil.which("pdflatex")
    if pdflatex is None:
        pytest.skip("pdflatex not installed in this environment")
    shutil.copytree(PAPER_DIR, tmp_path / "paper")
    shutil.copytree(ROOT / "paper_evidence" / "figures", tmp_path / "paper_evidence" / "figures")
    work = tmp_path / "paper"
    subprocess.run([pdflatex, "-interaction=nonstopmode", "main.tex"], cwd=str(work), check=True)
    subprocess.run(["bibtex", "main"], cwd=str(work), check=True)
    subprocess.run([pdflatex, "-interaction=nonstopmode", "main.tex"], cwd=str(work), check=True)
    subprocess.run([pdflatex, "-interaction=nonstopmode", "main.tex"], cwd=str(work), check=True)
    log_txt = (work / "main.log").read_text(encoding="utf-8", errors="replace")
    assert "There were undefined references" not in log_txt
    for m in re.finditer(r"Overfull \\hbox \(([0-9.]+)pt too wide\)", log_txt):
        assert float(m.group(1)) <= 10.0, f"Overfull hbox > 10pt: {m.group(0)}"
