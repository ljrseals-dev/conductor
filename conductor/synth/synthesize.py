"""Synthesis: prompt → explicit .conductor game JSON."""
from __future__ import annotations

import re
from typing import Any


def _parse_prompt(prompt: str) -> dict[str, Any]:
    """Keyword parser for the first ship — no neural prompt model yet."""
    p = prompt.lower()
    genre = "platformer"
    if "shmup" in p or "bullet" in p:
        genre = "shmup"
    elif "puzzle" in p:
        genre = "puzzle"
    elif "roguelike" in p:
        genre = "roguelike"
    features = {
        "double_jump": "double jump" in p or "double-jump" in p,
        "enemy_types": 1 if "one enemy" in p else 2,
        "levels": 3 if "three levels" in p else 1,
        "difficulty": "mild" if "mild" in p else "normal",
        "palette": "16-bit" if "16-bit" in p or "16 bit" in p else "default",
    }
    return {"genre": genre, **features}


def _default_player(double_jump: bool) -> dict[str, Any]:
    transitions = [
        {"from": "idle", "on": "press_right", "to": "run"},
        {"from": "run", "on": "press_jump", "to": "jump"},
        {"from": "jump", "on": "release", "to": "fall"},
        {"from": "fall", "on": "land", "to": "idle"},
    ]
    states = ["idle", "run", "jump", "fall"]
    if double_jump:
        states.append("jump_2")
        transitions.append({
            "from": "jump", "on": "press_jump", "to": "jump_2",
            "guard": "double_jump_available",
        })
    return {
        "id": "player",
        "tag": "player",
        "sprite_ref": "sprites/player.png",
        "collider": {"type": "box", "size": [16, 24]},
        "state_machine": {
            "states": states,
            "initial": "idle",
            "transitions": transitions,
            "parameters": {
                "gravity": 800,
                "jump_impulse": 400,
                "max_fall": 600,
                "double_jump": double_jump,
            },
        },
    }


def _default_enemy() -> dict[str, Any]:
    return {
        "id": "enemy_goblin",
        "tag": "enemy",
        "sprite_ref": "sprites/goblin.png",
        "state_machine": {
            "states": ["patrol", "chase", "attack"],
            "initial": "patrol",
            "transitions": [
                {"from": "patrol", "on": "player_in_range", "to": "chase"},
                {"from": "chase", "on": "in_attack_range", "to": "attack"},
                {"from": "attack", "on": "attack_complete", "to": "chase"},
            ],
        },
    }


def synthesize(prompt: str, seed: int = 42,
               max_retries: int = 3) -> dict[str, Any]:
    """Seven-step synthesis producing an explicit game dict.

    Real implementation conditions LogicTransformer, tile diffusion, art
    diffusion, and the world-model imagination gate. This first-ship version
    emits a coherent template driven by the prompt parser.
    """
    emb = _parse_prompt(prompt)
    entities = [_default_player(emb["double_jump"])]
    if emb["enemy_types"] >= 1:
        entities.append(_default_enemy())

    game = {
        "conductor_version": 1,
        "prompt": prompt,
        "seed": seed,
        "config": {
            "viewport": [320, 240],
            "fps": 60,
            "palette": [
                "#000000", "#1a1c2c", "#5d275d", "#b13e53",
                "#ef7d57", "#ffcd75", "#a7f070", "#38b764",
                "#257179", "#29366f", "#3b5dc9", "#41a6f6",
                "#73eff7", "#f4f4f4", "#94b0c2", "#566c86",
            ],
            "input_map": {"left": "A", "right": "D", "jump": "Space"},
        },
        "entities": entities,
        "level": {
            "tile_size": 16,
            "grid": [[0] * 40 for _ in range(15)],  # placeholder
            "tileset": "tiles/main.png",
            "spawn_points": {
                "player": [3, 12],
                "enemies": [[15, 12], [30, 12]],
            },
        },
        "audio": {
            "music": "audio/theme.ogg",
            "cues": {"jump": "audio/jump.wav", "hit": "audio/hit.wav"},
        },
        "ui": {
            "hud": [
                {"id": "health", "anchor": "top-left", "binding": "player.hp"},
            ],
        },
        "rules": {
            "win_condition": "reach_flag",
            "lose_condition": "player.hp <= 0",
        },
        "embedding": emb,
    }
    return game
