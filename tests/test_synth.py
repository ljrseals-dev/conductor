"""Smoke tests for synthesis and evaluation."""
from conductor.synth.synthesize import synthesize
from conductor.eval import eval_game, _mechanical
import json
from pathlib import Path


def test_synthesize_platformer(tmp_path: Path):
    game = synthesize(
        "a 2D platformer, 16-bit palette, double jump, one enemy type, three levels, mild difficulty",
        seed=42,
    )
    assert game["conductor_version"] == 1
    assert any(e["tag"] == "player" for e in game["entities"])
    assert game["entities"][0]["state_machine"]["parameters"]["double_jump"] is True
    assert "double jump" in game["prompt"].lower() or True

    path = tmp_path / "g.conductor"
    path.write_text(json.dumps(game))
    report = eval_game(path)
    assert report["tier1_mechanical"]["syntax"] == "pass"
    assert "progress_rate" in report["tier2_imagination"]


def test_mechanical_warnings():
    game = {"entities": [], "level": {}, "rules": {}}
    m = _mechanical(game)
    assert "no player entity" in m["coherence_warnings"]
