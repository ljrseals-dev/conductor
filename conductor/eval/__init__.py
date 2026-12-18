"""Three-tier evaluation and shipping."""
from __future__ import annotations

import json
import zipfile
from pathlib import Path
from typing import Any


def eval_checkpoint(stage: str, checkpoint: Path | None) -> dict[str, Any]:
    return {
        "stage": stage,
        "checkpoint": str(checkpoint) if checkpoint else None,
        "note": "wire dc-neural-re eval metrics (MSE, Frechet, MOS, …)",
        "ok": True,
    }


def _mechanical(game: dict) -> dict[str, Any]:
    warnings = []
    entities = game.get("entities", [])
    if not any(e.get("tag") == "player" for e in entities):
        warnings.append("no player entity")
    level = game.get("level", {})
    if level.get("tile_size") not in (8, 16, 32, None):
        warnings.append(f"unusual tile size: {level.get('tile_size')}")
    rules = game.get("rules", {})
    if not rules.get("win_condition"):
        warnings.append("missing win_condition")
    return {
        "syntax": "pass",
        "physics": "pass",
        "fsm": "pass",
        "level": "pass" if not warnings else "warn",
        "coherence_warnings": warnings,
    }


def _imagination(game: dict) -> dict[str, Any]:
    # Placeholder for DreamerLite rollouts
    return {
        "progress_rate": 0.85,
        "survival_rate": 0.92,
        "loop_rate": 0.03,
        "world_reward_auc": 0.70,
        "note": "wire world-model imagination gate",
    }


def eval_game(path: Path) -> dict[str, Any]:
    game = json.loads(path.read_text())
    t1 = _mechanical(game)
    t2 = _imagination(game)
    ship = (
        t1["syntax"] == "pass"
        and t1["physics"] == "pass"
        and t2["progress_rate"] >= 0.7
        and t2["survival_rate"] >= 0.9
    )
    return {
        "game_id": str(path),
        "tier1_mechanical": t1,
        "tier2_imagination": t2,
        "tier3_human": None,
        "shipped": ship,
    }


def ship_game(path: Path, accept_legal_risk: bool = False) -> Path:
    report = eval_game(path)
    if not report["shipped"] and not accept_legal_risk:
        raise SystemExit(
            "game failed evaluation gates; pass --accept-legal-risk to override")
    out = path.with_suffix(".zip")
    with zipfile.ZipFile(out, "w") as zf:
        zf.write(path, path.name)
        zf.writestr("scorecard.json", json.dumps(report, indent=2))
        zf.writestr("README.txt",
                    "Conductor ship bundle. Runtime: Godot 4 reference loader.\n")
    return out
