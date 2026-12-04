"""Verify zero local absolute paths or usernames leak into release files."""

from __future__ import annotations

from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
LEAK_RE = re.compile(r"(C:\\Users|C:/Users|/Users/|adith|OneDrive)", re.IGNORECASE)
EXCLUDED_RAW_LIVE_MANIFESTS = {
    "live_run_manifest.json",
    "live_rotation_swap_peacekeeper_troublemaker_manifest.json",
}


def test_no_local_paths_in_release_files() -> None:
    checked = 0
    for p in ROOT.rglob("*"):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT).as_posix()
        if rel.startswith((".venv/", ".pytest_cache/", "__pycache__/", ".git/", "archive/")):
            continue
        if p.name.endswith(".bak") or p.name in EXCLUDED_RAW_LIVE_MANIFESTS:
            continue
        if p.suffix.lower() not in (".py", ".md", ".yaml", ".tex", ".bib", ".json", ".csv", ".txt"):
            continue
        if rel == "tests/test_no_local_paths.py":
            continue
        checked += 1
        txt = p.read_text(encoding="utf-8", errors="ignore")
        assert not LEAK_RE.search(txt), f"Local path or username found in {rel}"
    assert checked > 20
