"""Golden value checks against Section 3 expected pilot values in paper/tables/macros.tex."""

from __future__ import annotations

from pathlib import Path
import re


MACROS_PATH = Path(__file__).resolve().parents[1] / "paper" / "tables" / "macros.tex"
MACRO_RE = re.compile(r"\\newcommand\{\\([A-Za-z0-9]+)\}\{(.*)\}$")


def _parse_macros() -> dict[str, str]:
    out: dict[str, str] = {}
    for line in MACROS_PATH.read_text(encoding="utf-8").splitlines():
        m = MACRO_RE.match(line.strip())
        if m:
            out[m.group(1)] = m.group(2)
    return out


def test_golden_macros_match_section3() -> None:
    macros = _parse_macros()

    for deleted in ("MemMainEffect", "WorldMainEffect", "InteractionEffect", "CellPropEffect"):
        assert deleted not in macros

    int_expected = {
        "ResNSeeds": 3,
        "ResNSteps": 40,
        "ResNDecisions": 10770,
        "ResFallbacks": 0,
        "ResPUMOneReq": 8,
        "ResPUMOneFeas": 469,
        "ResPUMTwoReq": 4,
        "ResPUMTwoFeas": 472,
        "ResPUMThreeReq": 0,
        "ResPUMThreeFeas": 469,
        "ResPUIsoReq": 5,
        "ResPUIsoFeas": 465,
        "ResTSPGFloorModels": 2,
        "ResAttrMZeroMem": 11,
        "ResAttrMZeroN": 12,
    }
    for key, exp in int_expected.items():
        got = int(macros[key].replace(",", ""))
        assert got == exp, f"{key}: expected {exp}, got {got}"

    rate_expected = {
        "ResObsCPS": (0.237, 0.0005),
        "ResBenchCPS": (0.904, 0.0005),
        "ResWallHours": (12.6, 0.05),
        "ResTierBHours": (33.8, 0.05),
        "ResMZeroPUProp": (0.820, 0.0005),
        "ResMOnePUProp": (0.017, 0.0005),
        "ResMOnePUIsoProp": (0.011, 0.0005),
        "ResDriftPU": (0.006, 0.0005),
        "ResMOnePPProp": (0.296, 0.0005),
        "ResMTwoPPProp": (0.076, 0.0005),
        "ResMThreePPProp": (0.578, 0.0005),
        "ResMOneSProp": (0.009, 0.0005),
        "ResMThreeSProp": (0.000, 0.0005),
        "ResSFeasLow": (0.890, 0.0005),
        "ResSFeasHigh": (0.952, 0.0005),
        "ResWelfMOnePP": (0.483, 0.0005),
        "ResWelfMOneS": (0.800, 0.0005),
        "ResWelfMThreePP": (0.158, 0.0005),
        "ResWelfMThreeS": (0.934, 0.0005),
        "ResGatePP": (0.449, 0.0005),
        "ResGatePU": (0.011, 0.0005),
        "ResGateMOnePP": (0.200, 0.0005),
        "ResGateMThreePP": (0.699, 0.0005),
        "ResPKMThreePP": (0.958, 0.0005),
        "ResRFMThreePP": (0.037, 0.0005),
        "ResPKMOnePP": (0.525, 0.0005),
        "ResRFMOnePP": (0.000, 0.0005),
        "ResTSPG": (0.0059, 0.0005),
        "ResTSPGLow": (-0.0128, 0.0005),
        "ResTSPGHigh": (0.0303, 0.0005),
        "ResMDE": (0.0350, 0.0005),
        "ResTSPGCtrl": (0.7878, 0.0005),
        "ResMainSuscPU": (0.017, 0.0005),
        "ResRotSuscPU": (0.000, 0.0005),
    }
    for key, (exp, tol) in rate_expected.items():
        got = float(macros[key])
        assert abs(got - exp) <= tol, f"{key}: expected {exp} +/- {tol}, got {got}"

    assert macros["ResRetalMZero"] == "42.82\\% (170/397)"
    assert macros["ResRetalOther"] == "0.00\\%"
    assert macros["ResAttrPPPrev"] == "6/6, 6/6, 9/9 (M1, M2, M3)"


def test_macro_names_letters_only() -> None:
    """LaTeX command names must not contain digits (digits leak into PDF text)."""
    for line in MACROS_PATH.read_text(encoding="utf-8").splitlines():
        m = MACRO_RE.match(line.strip())
        if m:
            name = m.group(1)
            assert name.isalpha(), f"LaTeX macro name {name!r} contains non-letter characters"
