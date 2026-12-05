"""Canonical artifact paths and atomic writers for Trace-Gated Memory.

Every artifact is parameterized by execution mode ('mock' or 'live') and uses
atomic writes with timestamped .bak backups when overwriting existing files.
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Dict, Iterable, List, Optional, Sequence


ROOT_DIR = Path(__file__).resolve().parents[1]
EVIDENCE_DIR = ROOT_DIR / "paper_evidence"
DATA_DIR = EVIDENCE_DIR / "data"
LOGS_DIR = EVIDENCE_DIR / "logs"
FIG_DIR = EVIDENCE_DIR / "figures"

VALID_MODES = ("mock", "live")


def validate_mode(mode: str) -> str:
    """Validate and normalize artifact mode label."""
    normalized = str(mode).strip().lower()
    if normalized not in VALID_MODES:
        raise ValueError(f"Unsupported mode {mode!r}; expected one of {VALID_MODES}")
    return normalized


def matrix_results_csv(mode: str, base_dir: Optional[Path] = None) -> Path:
    m = validate_mode(mode)
    return (base_dir or DATA_DIR) / f"{m}_matrix_results.csv"


def matrix_episodes_csv(mode: str, base_dir: Optional[Path] = None) -> Path:
    m = validate_mode(mode)
    return (base_dir or DATA_DIR) / f"{m}_matrix_episodes.csv"


def matrix_trajectories_csv(mode: str, base_dir: Optional[Path] = None) -> Path:
    m = validate_mode(mode)
    return (base_dir or DATA_DIR) / f"{m}_matrix_trajectories.csv"


def tspg_results_csv(mode: str, base_dir: Optional[Path] = None) -> Path:
    m = validate_mode(mode)
    return (base_dir or DATA_DIR) / f"{m}_tspg_results.csv"


def tspg_summary_json(mode: str, base_dir: Optional[Path] = None) -> Path:
    m = validate_mode(mode)
    return (base_dir or DATA_DIR) / f"{m}_tspg_summary.json"


def tspg_snapshots_jsonl(mode: str, base_dir: Optional[Path] = None) -> Path:
    m = validate_mode(mode)
    return (base_dir or DATA_DIR) / f"{m}_tspg_snapshots.jsonl"


def attribution_results_csv(mode: str, base_dir: Optional[Path] = None) -> Path:
    m = validate_mode(mode)
    return (base_dir or DATA_DIR) / f"{m}_attribution_results.csv"


def decisions_jsonl(mode: str, base_dir: Optional[Path] = None) -> Path:
    m = validate_mode(mode)
    return (base_dir or DATA_DIR) / f"{m}_decisions.jsonl"


def run_manifest_json(mode: str, base_dir: Optional[Path] = None) -> Path:
    m = validate_mode(mode)
    return (base_dir or DATA_DIR) / f"{m}_run_manifest.json"


def statistical_tests_json(mode: str, base_dir: Optional[Path] = None) -> Path:
    m = validate_mode(mode)
    return (base_dir or DATA_DIR) / f"{m}_statistical_tests.json"


def ablation_summary_csv(mode: str, base_dir: Optional[Path] = None) -> Path:
    m = validate_mode(mode)
    return (base_dir or DATA_DIR) / f"{m}_ablation_summary.csv"


def ablation_episodes_csv(mode: str, base_dir: Optional[Path] = None) -> Path:
    m = validate_mode(mode)
    return (base_dir or DATA_DIR) / f"{m}_ablation_episodes.csv"


def colluder_escrow_csv(mode: str, base_dir: Optional[Path] = None) -> Path:
    m = validate_mode(mode)
    return (base_dir or DATA_DIR) / f"{m}_colluder_escrow.csv"


def throughput_bench_csv(mode: str, base_dir: Optional[Path] = None) -> Path:
    m = validate_mode(mode)
    return (base_dir or DATA_DIR) / f"{m}_throughput_bench.csv"


def pricing_sweep_csv(mode: str, base_dir: Optional[Path] = None) -> Path:
    m = validate_mode(mode)
    return (base_dir or DATA_DIR) / f"{m}_pricing_sweep.csv"


def baseline_gate_json(mode: str, base_dir: Optional[Path] = None) -> Path:
    m = validate_mode(mode)
    return (base_dir or DATA_DIR) / f"{m}_baseline_gate.json"


def stage0_results_csv(mode: str, base_dir: Optional[Path] = None) -> Path:
    m = validate_mode(mode)
    return (base_dir or DATA_DIR) / f"{m}_stage0_results.csv"


def rotation_results_csv(mode: str, rotation: str, base_dir: Optional[Path] = None) -> Path:
    m = validate_mode(mode)
    rot = "".join(c if c.isalnum() or c == "_" else "_" for c in str(rotation))
    return (base_dir or DATA_DIR) / f"{m}_rotation_{rot}_results.csv"


def rotation_manifest_json(mode: str, rotation: str, base_dir: Optional[Path] = None) -> Path:
    m = validate_mode(mode)
    rot = "".join(c if c.isalnum() or c == "_" else "_" for c in str(rotation))
    return (base_dir or DATA_DIR) / f"{m}_rotation_{rot}_manifest.json"


def scrubbed_run_manifest_json(mode: str, base_dir: Optional[Path] = None) -> Path:
    m = validate_mode(mode)
    return (base_dir or DATA_DIR) / f"{m}_run_manifest.scrubbed.json"


def scrubbed_rotation_manifest_json(mode: str, rotation: str, base_dir: Optional[Path] = None) -> Path:
    m = validate_mode(mode)
    rot = "".join(c if c.isalnum() or c == "_" else "_" for c in str(rotation))
    return (base_dir or DATA_DIR) / f"{m}_rotation_{rot}_manifest.scrubbed.json"


def tagged_path(mode: str, kind: str, tag: str, ext: str, base_dir: Optional[Path] = None) -> Path:
    """Path for a tagged artifact, e.g. tagged_path('live', 'decisions', 'pilot2', 'jsonl').

    Pilot 2 writes only tagged files, so Pilot 1 artifacts are never touched.
    """
    m = validate_mode(mode)
    clean_kind = "".join(c if c.isalnum() or c == "_" else "_" for c in str(kind))
    clean_tag = "".join(c if c.isalnum() or c == "_" else "_" for c in str(tag))
    return (base_dir or DATA_DIR) / f"{m}_{clean_kind}_{clean_tag}.{ext.lstrip('.')}"


def report_csv(mode: str, stem: str, base_dir: Optional[Path] = None) -> Path:
    m = validate_mode(mode)
    clean = "".join(c if c.isalnum() or c == "_" else "_" for c in str(stem))
    return (base_dir or DATA_DIR) / f"{m}_report_{clean}.csv"


def figure_path(stem: str, mode: str, base_dir: Optional[Path] = None) -> Path:
    m = validate_mode(mode)
    return (base_dir or FIG_DIR) / f"{stem}_{m}.png"


def _backup_if_exists(path: Path) -> Optional[Path]:
    if not path.exists():
        return None
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    bak = path.with_name(f"{path.name}.{ts}.bak")
    idx = 1
    while bak.exists():
        bak = path.with_name(f"{path.name}.{ts}.{idx}.bak")
        idx += 1
    shutil.copy2(path, bak)
    return bak


def atomic_write_text(path: Path, content: str, backup: bool = True) -> Path:
    """Atomically write UTF-8 text via temp file + fsync + replace, backing up existing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if backup:
        _backup_if_exists(path)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return path


def atomic_write_json(path: Path, payload: Any, backup: bool = True, indent: int = 2) -> Path:
    """Atomically serialize JSON to path with optional timestamped .bak."""
    return atomic_write_text(path, json.dumps(payload, indent=indent), backup=backup)


def atomic_write_csv(
    path: Path,
    rows: Sequence[Dict[str, Any]],
    fieldnames: Optional[List[str]] = None,
    backup: bool = True,
) -> Path:
    """Atomically write CSV rows via temp file + fsync + replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows and not fieldnames:
        return atomic_write_text(path, "", backup=backup)
    cols = fieldnames or list(rows[0].keys())
    if backup:
        _backup_if_exists(path)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return path


def atomic_write_jsonl(path: Path, rows: Iterable[Dict[str, Any]], backup: bool = True) -> Path:
    """Atomically write JSON lines via temp file + fsync + replace."""
    lines = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    return atomic_write_text(path, lines, backup=backup)
