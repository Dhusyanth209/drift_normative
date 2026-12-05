"""Verify allow_inference(n_seeds) and ensure no inference claims appear in TeX when n_seeds < 8."""

from __future__ import annotations

from pathlib import Path
import re

from src.metrics.telemetry import allow_inference


ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = ROOT / "paper"
FORBIDDEN_INFER_RE = re.compile(r"(?<![A-Za-z])(p\s*=|p\s*<|p\s*\$=)|\bsignificant\b|\breliably\b|\bdemonstrate\w*\b", re.IGNORECASE)
FORBIDDEN_WORDS_RE = re.compile(r"\bsignificant\b|\breliably\b|\bdemonstrate\w*\b", re.IGNORECASE)
FORBIDDEN_DRIFT_OBS_RE = re.compile(r"normative drift was observed", re.IGNORECASE)


def test_allow_inference_threshold() -> None:
    assert allow_inference(3) is False
    assert allow_inference(7) is False
    assert allow_inference(8) is True


def test_no_inference_strings_or_unlabelled_ci_in_pilot_tex() -> None:
    ptwo_macros = PAPER_DIR / "tables" / "ptwo_macros.tex"
    ptwo_n_seeds = 0
    if ptwo_macros.exists():
        m = re.search(r"\\newcommand\{\\ResPtwoNSeeds\}\{(\d+)\}", ptwo_macros.read_text(encoding="utf-8"))
        if m:
            ptwo_n_seeds = int(m.group(1))
    allow_ptwo_infer = allow_inference(ptwo_n_seeds)

    tex_files = [PAPER_DIR / "main.tex"] + sorted((PAPER_DIR / "sections").glob("*.tex")) + sorted((PAPER_DIR / "tables").glob("*.tex"))
    for p in tex_files:
        txt = p.read_text(encoding="utf-8")
        is_ptwo_live_infer = allow_ptwo_infer and (p.name.startswith("ptwo_") or p.name == "pilot2_results.tex")
        if is_ptwo_live_infer:
            assert not FORBIDDEN_WORDS_RE.search(txt), f"Forbidden overclaim word in {p.name}"
        else:
            assert not FORBIDDEN_INFER_RE.search(txt), f"Forbidden inference string in {p.name}"
        assert not FORBIDDEN_DRIFT_OBS_RE.search(txt), f"Forbidden drift claim in {p.name}"

        for lineno, line in enumerate(txt.splitlines(), 1):
            if not is_ptwo_live_infer and ("CI" in line or "95\\%" in line):
                assert "snapshot-level" in line.lower(), (
                    f"CI/95% without 'snapshot-level' label in {p.name}:{lineno}: {line}"
                )
            if "normative drift" in line.lower() and not line.lstrip().startswith("%"):
                # Permitted only in Related Work citing Emergence World / Semantic Norm Drift attack
                assert p.name == "main.tex" and ("Emergence World" in line or "Semantic Norm Drift" in line), (
                    f"Unauthorized 'normative drift' phrasing in {p.name}:{lineno}: {line}"
                )
