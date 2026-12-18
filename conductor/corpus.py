"""Corpus policy — load and verify CORPUS.yaml."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
CORPUS_PATH = ROOT / "CORPUS.yaml"


def load_corpus(path: Path | None = None) -> dict[str, Any]:
    p = path or CORPUS_PATH
    return yaml.safe_load(p.read_text())


def verify_corpus(path: Path | None = None) -> tuple[bool, list[str]]:
    data = load_corpus(path)
    messages: list[str] = []
    ok = True
    for src in data.get("sources", []):
        sid = src.get("id", "?")
        tier = src.get("tier")
        ship = src.get("ship_weights")
        if tier not in ("A", "B", "C"):
            messages.append(f"ERROR {sid}: invalid tier {tier}")
            ok = False
        if tier == "A" and ship is not True:
            messages.append(f"WARN  {sid}: Tier A should have ship_weights: true")
        if tier in ("B", "C") and ship is True:
            messages.append(f"ERROR {sid}: Tier {tier} must not ship weights")
            ok = False
        if not src.get("license"):
            messages.append(f"ERROR {sid}: missing license")
            ok = False
    return ok, messages


def shippable_source_ids(path: Path | None = None) -> set[str]:
    data = load_corpus(path)
    return {s["id"] for s in data.get("sources", []) if s.get("ship_weights")}
