"""Training stages — thin wrappers around dc-neural-re architectures."""
from __future__ import annotations

from pathlib import Path
from typing import Any


def run_stage(stage: str, checkpoint_dir: Path) -> dict[str, Any]:
    """Dispatch to the appropriate stage trainer.

    Real training uses LogicTransformer / MotionVAE / tile diffusion /
    world model from the companion dc-neural-re package. This stub writes
    a placeholder checkpoint and a run.json so the CLI and ship path work.
    """
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    ckpt = checkpoint_dir / f"{stage}.pt"
    run = checkpoint_dir / f"{stage}.run.json"

    # Placeholder: real code would call the corresponding train_* module
    # from dc-neural-re and write torch state_dict + metrics.
    import json
    from datetime import datetime, timezone
    meta = {
        "stage": stage,
        "git_commit": "unknown",
        "corpus_version": 1,
        "seed": 42,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "metrics": {"note": "placeholder — wire dc-neural-re trainers"},
        "checkpoint": str(ckpt),
    }
    run.write_text(json.dumps(meta, indent=2))
    ckpt.write_bytes(b"CONDUCTOR_PLACEHOLDER_CHECKPOINT")
    return {"ok": True, "checkpoint": str(ckpt)}
