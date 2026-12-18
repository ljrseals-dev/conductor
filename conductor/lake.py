"""HDF5 data lake builder and stats."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterator

import h5py
import numpy as np
import yaml


def split_of(source_id: str, session_id: str) -> str:
    h = hashlib.sha1(f"{source_id}:{session_id}".encode()).hexdigest()
    return {
        "0": "train", "1": "train", "2": "train", "3": "train",
        "4": "train", "5": "train", "6": "train", "7": "val",
        "8": "val", "9": "test", "a": "test", "b": "test",
        "c": "train", "d": "train", "e": "train", "f": "test",
    }[h[0]]


def build_lake(corpus_dir: Path, out: Path) -> None:
    index: dict = {"version": 1, "sources": [], "sessions": []}
    out.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out, "w") as f:
        if not corpus_dir.exists():
            # empty lake for bootstrap
            out.with_suffix(".index.json").write_text(json.dumps(index, indent=2))
            return
        for source in sorted(corpus_dir.iterdir()):
            if not source.is_dir():
                continue
            meta_path = source / "META.yaml"
            meta = yaml.safe_load(meta_path.read_text()) if meta_path.exists() else {
                "source_id": source.name, "tier": "A", "ship_weights": True
            }
            index["sources"].append(meta)
            g_src = f.create_group(source.name)
            for k, v in meta.items():
                if isinstance(v, (str, int, float, bool)):
                    g_src.attrs[k] = v

            for session in sorted(source.glob("session_*")):
                g = g_src.create_group(session.name)
                states_p = session / "states.npy"
                actions_p = session / "actions.npy"
                if states_p.exists():
                    states = np.load(states_p)
                    g.create_dataset("states", data=states, compression="gzip")
                    n = len(states)
                    state_dim = int(states.shape[-1]) if states.ndim > 1 else 0
                else:
                    n, state_dim = 0, 0
                if actions_p.exists():
                    actions = np.load(actions_p)
                    g.create_dataset("actions", data=actions, compression="gzip")
                    action_dim = int(actions.shape[-1]) if actions.ndim > 1 else 0
                else:
                    action_dim = 0
                index["sessions"].append({
                    "source": source.name,
                    "session": session.name,
                    "n_frames": n,
                    "state_dim": state_dim,
                    "action_dim": action_dim,
                    "split": split_of(source.name, session.name),
                })
    out.with_suffix(".index.json").write_text(json.dumps(index, indent=2))


def lake_stats(lake_path: Path) -> Iterator[str]:
    index_path = lake_path.with_suffix(".index.json")
    if not index_path.exists():
        yield "no index yet — run conductor lake build"
        return
    index = json.loads(index_path.read_text())
    yield f"sources: {len(index.get('sources', []))}"
    yield f"sessions: {len(index.get('sessions', []))}"
    for s in index.get("sessions", []):
        yield (f"  {s['source']}/{s['session']}  "
               f"frames={s['n_frames']}  split={s.get('split')}")
