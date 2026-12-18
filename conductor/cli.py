"""Conductor CLI — entry point for corpus, lake, train, synth, eval, ship."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import click


@click.group()
@click.version_option(version="0.1.0")
def main() -> None:
    """Conductor: offline AI video-game maker."""
    pass


@main.group()
def corpus() -> None:
    """Corpus management."""
    pass


@corpus.command("list")
def corpus_list() -> None:
    """Show configured sources from CORPUS.yaml."""
    from .corpus import load_corpus
    data = load_corpus()
    for src in data.get("sources", []):
        ship = "SHIP" if src.get("ship_weights") else "NO-SHIP"
        click.echo(f"  [{src['tier']}] {src['id']:24} {ship:8} {src.get('license','')}")


@corpus.command("verify")
def corpus_verify() -> None:
    """Lint every source's license/tier/ship_weights."""
    from .corpus import verify_corpus
    ok, messages = verify_corpus()
    for m in messages:
        click.echo(m)
    if not ok:
        raise SystemExit(1)
    click.echo("corpus ok")


@main.group()
def lake() -> None:
    """Data lake."""
    pass


@lake.command("build")
@click.option("--corpus-dir", default="data/corpus", type=click.Path())
@click.option("--out", default="data/lake.h5", type=click.Path())
def lake_build(corpus_dir: str, out: str) -> None:
    """Rebuild the HDF5 lake from corpus."""
    from .lake import build_lake
    build_lake(Path(corpus_dir), Path(out))
    click.echo(f"lake written → {out}")


@lake.command("stats")
@click.option("--lake", default="data/lake.h5", type=click.Path())
def lake_stats(lake: str) -> None:
    """Per-source stats."""
    from .lake import lake_stats as stats
    for line in stats(Path(lake)):
        click.echo(line)


@main.command("train")
@click.argument("stage", type=click.Choice(
    ["logic", "motion", "art", "level", "world", "all"]))
@click.option("--checkpoint-dir", default="checkpoints", type=click.Path())
def train(stage: str, checkpoint_dir: str) -> None:
    """Train one stage or all stages sequentially."""
    from .train import run_stage
    stages = (["logic", "motion", "art", "level", "world"]
              if stage == "all" else [stage])
    for s in stages:
        click.echo(f"=== {s} ===")
        result = run_stage(s, Path(checkpoint_dir))
        if not result.get("ok"):
            raise SystemExit(f"stage {s} failed: {result.get('reason')}")
        click.echo(f"  checkpoint → {result.get('checkpoint')}")


@main.command("synth")
@click.argument("prompt")
@click.option("--seed", default=42, type=int)
@click.option("--out", default="output/game.conductor", type=click.Path())
@click.option("--max-retries", default=3, type=int)
def synth(prompt: str, seed: int, out: str, max_retries: int) -> None:
    """Synthesize a game from a short prompt."""
    from .synth.synthesize import synthesize
    game = synthesize(prompt, seed=seed, max_retries=max_retries)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(game, indent=2))
    click.echo(f"wrote {out}")


@main.command("eval")
@click.argument("target")
@click.option("--checkpoint", default=None, type=click.Path())
def evaluate(target: str, checkpoint: str | None) -> None:
    """Evaluate a model stage or a .conductor game."""
    if target in ("logic", "motion", "art", "level", "world"):
        from .eval import eval_checkpoint
        report = eval_checkpoint(target, Path(checkpoint) if checkpoint else None)
        click.echo(json.dumps(report, indent=2))
    else:
        from .eval import eval_game
        report = eval_game(Path(target))
        click.echo(json.dumps(report, indent=2))
        if not report.get("shipped"):
            raise SystemExit(1)


@main.command("run")
@click.argument("game_file", type=click.Path(exists=True))
def run_game(game_file: str) -> None:
    """Launch the Godot reference runtime on a .conductor file."""
    click.echo(f"(placeholder) would launch Godot loader on {game_file}")
    click.echo("Install Godot 4 and point runtimes/godot at the project.")


@main.command("ship")
@click.argument("game_file", type=click.Path(exists=True))
@click.option("--accept-legal-risk", is_flag=True)
def ship(game_file: str, accept_legal_risk: bool) -> None:
    """Bundle a game for distribution with scorecard and legal audit."""
    from .eval import ship_game
    path = ship_game(Path(game_file), accept_legal_risk=accept_legal_risk)
    click.echo(f"shipped → {path}")


@main.command("doctor")
def doctor() -> None:
    """Check environment, GPU, optional Godot install."""
    import shutil
    import torch
    click.echo(f"python: {sys.version.split()[0]}")
    click.echo(f"torch:  {torch.__version__}")
    click.echo(f"cuda:   {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        click.echo(f"  device: {torch.cuda.get_device_name(0)}")
    godot = shutil.which("godot") or shutil.which("godot4")
    click.echo(f"godot:  {godot or 'not found (optional)'}")
    click.echo("doctor ok")


@main.command("inspect")
@click.argument("game_file", type=click.Path(exists=True))
def inspect(game_file: str) -> None:
    """Print the anatomy of a .conductor file."""
    data = json.loads(Path(game_file).read_text())
    click.echo(json.dumps({
        "forge_version": data.get("forge_version") or data.get("conductor_version"),
        "config": data.get("config"),
        "entity_count": len(data.get("entities", [])),
        "entities": [e.get("id") for e in data.get("entities", [])],
        "level_tile_size": data.get("level", {}).get("tile_size"),
        "rules": data.get("rules"),
    }, indent=2))


if __name__ == "__main__":
    main()
