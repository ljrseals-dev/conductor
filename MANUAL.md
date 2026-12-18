Conductor

A Manual for Training and Building an AI Video-Game Maker from Homebrew, Open-Source, and Public-Domain Games

Version 0.1 · companion to dc-neural-re

---

Table of Contents

· Part I — Foundations
  · 1. Orientation: what you are actually building
  · 2. The Legal Layer: what data you may use and why
  · 3. The Corpus: a game taxonomy worth learning from
· Part II — Decomposition
  · 4. The Anatomy of a Game
  · 5. Extraction Pipelines
  · 6. The Data Lake
· Part III — The Model Zoo
  · 7. Per-Component Models
  · 8. Multi-Modal and Conditional Models
  · 9. The World Model
· Part IV — Conductor
  · 10. Offline Training on One Machine
  · 11. Synthesis: turning models into a game
  · 12. Conductor CLI
· Part V — Judgment
  · 13. Evaluation: playability, fun, and the human loop
  · 14. Case Study — build a platformer from scratch
· Appendices
  · A. Repository layout
  · B. Command reference
  · C. Legal quick-reference
  · D. Reading list

---

Part I — Foundations

1. Orientation: what you are actually building

"An offline AI video game maker" means three things, and they are often confused. Be precise about which one you mean at every step.

1. A reverse-engineering system. Given games you already have, extract the logic, motion, art, audio, level structure, and UI conventions into machine-readable form.
2. A generator. Given a short prompt ("a platformer with a double jump and one enemy type, 2D, 16-bit palette"), synthesize a playable game without a network connection and without calling a hosted API.
3. A judge. Given a synthesized game, decide whether it is playable, whether it is fun, and whether it resembles the corpus it was trained on.

The first two are engineering problems. The third is the hardest and is the one that usually sinks projects that "work" but produce nothing worth playing. A manual that does not make evaluation the center of gravity is a manual about a demo, not a product.

The system in this manual is called Conductor. It assumes the dc-neural-re pipeline from the companion repository already exists (capture, extraction, RAM bridges, LogicTransformer, MotionVAE, GamingVQA, RIFENet, DDPM, BCPolicy, DreamerLite). Conductor bolts on top of that: a corpus, a data lake, a synthesis layer, an evaluation layer, and a CLI.

1.1 What "offline" costs you

Offline is not a deployment detail. It is a design constraint that propagates upward:

Constraint Consequence
No cloud inference Every model must fit on the target machine — often a single consumer GPU, sometimes CPU-only
No cloud training You train once and ship weights; no fine-tuning by the end user
No cloud storage The corpus lives on disk; the data lake must be compressed and queryable locally
No telemetry Evaluation must be self-contained; no "we'll learn from user play"
No license server Model weights and code ship together; you cannot revoke

The single most important architectural decision follows from the last two rows: Conductor must evaluate a game without human labelers in the loop. This is why Chapter 13 (evaluation) is not an afterthought.

1.2 What "a game" means here

A game has at least seven learnable components. Conductor treats them as separate because they have different data shapes and different neural architecture families:

Component Data shape Candidate model
Logic (rules, AI) state → next-state transitions Transformer (LogicTransformer)
Motion (animation, physics) trajectories VAE / diffusion over curves (MotionVAE)
Art (sprites, tiles, tilesets) 2D images + palette Diffusion / VQ-VAE
Audio (SFX, music) waveforms, MIDI DDSP / MusicGen-lite
Level (layout, pacing) 2D/3D structure graph graph VAE, or tile-level diffusion
UI (HUD, menus) layout + text layout transformer
Content (text, dialogue) strings small LM

A "game maker" that only models one of these is not a game maker. Conductor builds all seven, but it lets you skip components you do not need — for instance, you can ship a game with placeholder art and only synthesize logic, if that is what you are prototyping.

1.3 What Conductor is not

· Not a from-scratch model-trainer for any single component. Use dc-neural-re for the neural architectures. Conductor is the orchestration layer above them.
· Not a decompiler. The LogicTransformer learns behavior, not source. It will reproduce what a game does under observed conditions; it will not recover the original C.
· Not a way to launder copyrighted assets. See Chapter 2.

---

2. The Legal Layer: what data you may use and why

This is the chapter most projects get wrong. The legal question is not "can I download this ROM" — it is "can I train on this, distribute the weights, and ship the resulting game."

2.1 The three legal acts

Every project in this space performs some combination of:

1. Analysis — you examine a game's behavior. Almost everywhere this is legal for personal study. Recording gameplay of a game you own, running an emulator, inspecting memory — none of this is copyright infringement in most jurisdictions.
2. Training — you feed data derived from the game to a model. This is where the law is unsettled. There are ongoing lawsuits about whether training on copyrighted works is fair use. A model trained on a commercial ROM is not a model you can safely ship.
3. Distribution — you ship weights, code, and any generated assets. If the weights encode copyrighted expression, you have a distribution problem.

The rule of thumb for an offline maker that ships: train on legally clean data — homebrew, open source, public domain, or synthetic — and use commercial games only for personal study of behavioral primitives.

2.2 The clean sources, ranked

Tier Source Why it is clean Can you ship the weights?
A Homebrew games released under a permissive license Explicit permission Yes
A Open-source games (Doom, Quake, LÖVE demos, Godot examples) The game logic is source you can read Yes
A Public-domain / CC0 assets (OpenGameArt, Kenney, etc.) Public domain or permissive Yes
A Synthetic / procedurally generated games You made them Yes
B Gameplay recordings of games you own, analyzed but not memorized Fair-use-adjacent; depends on jurisdiction No, do not ship weights trained only on these
C Commercial ROMs redistributed or scraped Infringing No — this is illegal

Conductor is designed around Tier A because an offline maker that ships its weights needs Tier A.

2.3 Why Tier A is sufficient

A common objection: "homebrew games aren't as good as Super Mario Bros." True, but irrelevant for a first system. The structure of a platformer is legible in almost any platformer, including a bad one:

· Jump physics — a homebrew platformer has a gravity value, a jump impulse, a double-jump flag. The LogicTransformer learns these in minutes because the state space is small.
· Level grammar — the layout conventions (flat run, gap, platform, enemy, flag) are present in every platformer ever made, including the ones you can download under CC0.
· Motion — the animation of a jump has a canonical arc. MotionVAE learns it from a handful of homebrew titles.
· Art style — the 16-bit palette is a convention, not a copy. A diffusion model trained on CC0 pixel art produces CC0 pixel art.

The commercial games are better but the primitives are the same. For an offline maker the primitives are enough; for the polish, you need a human artist anyway — a diffusion model does not make a Mario, it makes "a Mario-shaped thing," and that is not what ships.

2.4 The corpus policy

Conductor ships with a CORPUS.yaml that specifies every source, its license, its tier, and what it may contribute to:

```yaml
# CORPUS.yaml
corpus_version: 1
sources:
  - id: kenney-platformer
    tier: A
    license: CC0
    url: https://kenney.nl/assets/platformer-pack-redux
    contributes: [art, tilesets, ui]
    ship_weights: true

  - id: doom-shareware
    tier: A
    license: "id-Software / GPL"
    url: https://github.com/id-Software/DOOM
    contributes: [logic, level]
    ship_weights: true

  - id: love-demos
    tier: A
    license: MIT
    url: https://love2d.org/wiki/Category:Demos
    contributes: [logic, motion, ui]
    ship_weights: true

  - id: my-personal-recordings
    tier: B
    license: personal-use
    url: local
    contributes: [motion, timing]     # behavioral study only
    ship_weights: false               # DO NOT ship weights trained on this

  - id: my-own-platformer
    tier: A
    license: MIT
    url: local
    contributes: [logic, level, art, audio]
    ship_weights: true
```

Every model checkpoint in Conductor carries a source_ids field. The CLI refuses to ship a checkpoint whose source_ids includes a Tier B or C source unless --accept-legal-risk is passed.

2.5 The "my own game" trick

If you want to train on richer data than Tier A usually provides, the cleanest move is make it yourself. A weekend platformer in Godot with three levels and ten sprites gives you a Tier A corpus you fully own, and — importantly — you control the labels. You know exactly where the jump impulse is in the code. You know which sprite is the player. You know the level graph because you authored it.

For training data quality, a small fully instrumented game beats a large unlabeled one. Conductor is designed around this: a --instrument mode emits ground-truth annotations alongside the recording.

---

3. The Corpus: a game taxonomy worth learning from

Not all games teach the same things. Conductor organizes its corpus by what each genre teaches a generative model.

3.1 The seven genres

Genre What it teaches Recommended Tier-A source
Platformer horizontal motion, jump physics, level grammar, hazard placement Homebrew LÖVE demos, Kenney platformers
Top-down shooter radial motion, projectile spawning, collision grammar Open-source (OpenRaider, Witchaven forks)
Puzzle discrete state machines, level pacing, win/lose logic Public-domain puzzle collections, Sudoku generators
RPG / adventure dialogue trees, inventory logic, quest graphs OpenMW (clean-room), FreedroidRPG
Shmup (bullet hell) dense motion, particle behavior, spawn waves Danmakufu community scripts (CC-BY)
Roguelike procedural level grammar, item tables, turn logic NetHack (public domain), Dungeon Crawl
2D fighting frame data, combo logic, hitbox grammar M.U.G.E.N. community chars (varies — read the license)

For the first system, platformer + puzzle + shmup cover 80% of the interesting learning problem. They cover motion, discrete logic, dense particles, level grammar, and pacing. The others are additive.

3.2 The "why this order" principle

Genres overlap in their primitives but differ in their densities. Start with genres whose primitives are:

· low-dimensional (a platformer's state is ~10 floats; a fighting game's is ~100),
· well-structured (a platformer's level is a tile grid; an RPG's is a graph),
· dense in the corpus (there are more open platformers than open fighting games).

Build the model zoo genre by genre. Each new genre reveals a missing primitive; when a puzzle game needs an "inventory" and you do not have one, you add it to the data lake, not the model.

3.3 What a "clean" game recording looks like

A Tier-A recording that Conductor can consume has:

```
data/corpus/kenney-platformer/
├── session_0/
│   ├── states.npy       (N, state_dim) — physics + entity positions
│   ├── actions.npy      (N, action_dim) — inputs as one-hot or floats
│   ├── rewards.npy      (N,) — optional; from instrumented game
│   ├── dones.npy        (N,) — episode ends
│   ├── frames/          (N images, PNG)
│   ├── audio/           (N WAV chunks)
│   ├── level.json       — the level graph, if available
│   └── meta.yaml        — source_id, license, tier, split
├── session_1/...
└── README.md            — what this game is and what it teaches
```

If the game is open source, you have level.json and the actual physics constants from code. If the game is a recording of a closed-source game, you may only have states.npy (extracted from memory) and frames/. Both are usable; the first is 10x more valuable for logic training.

---

Part II — Decomposition

4. The Anatomy of a Game

To synthesize a game you must understand what a game is in a form a neural network can consume and emit. Conductor represents a game as a scene graph plus a state machine plus a set of temporal behaviors.

4.1 The canonical game representation

```
Game
├── Config
│   ├── viewport (w, h, fps)
│   ├── palette (list of RGB)
│   └── input_map (name → binding)
├── Entities
│   └── [Entity]*
│       ├── id, tag ("player", "enemy", "platform", "projectile", ...)
│       ├── transform (position, velocity, rotation, scale)
│       ├── sprite_ref → Sprite
│       ├── collider (box / circle / polygon)
│       ├── state_machine (per-entity, e.g. player: idle/run/jump/fall)
│       ├── behaviors (per-state, e.g. "on_jump: vy -= 8")
│       └── tags (physics-affecting flags: gravity, solid, trigger)
├── Level
│   ├── tiles (2D grid or 3D mesh)
│   ├── spawn_points (named)
│   └── triggers (zones that fire events)
├── Audio
│   ├── music (list of tracks)
│   └── sfx (name → clip)
├── UI
│   ├── hud (elements with anchors and bindings)
│   └── menus (screens and transitions)
└── Rules
    ├── win_condition
    ├── lose_condition
    └── scoring
```

This is the target format. Conductor synthesizes games in this format; its CLI emits a .conductor file (JSON, human-readable) that a runtime (Godot, LÖVE, Phaser) can load.

4.2 Why this format and not a neural "latent game"

A common temptation is to let a neural network output a latent code and have a decoder turn it into a game. This is elegant and works for narrow demos, but it fails at the edges:

· You cannot debug a latent game. When a synthesized game has a bug ("the enemy never dies"), you cannot open the latent code and fix the health variable. In the explicit format you can.
· You cannot edit a latent game. A user who wants "the same game but with double jump" cannot reach into a latent and change it. In the explicit format, double_jump: true is a line.
· You cannot evaluate a latent game. You cannot reason about "the jump impulse is too high" if the number is not exposed. In the explicit format, gravity is a field.

Conductor uses neural models to synthesize fields of the explicit format, and non-neural code to run the game. The neural output is a JSON file; the runtime is deterministic.

4.3 The state machine as the logic primitive

Every entity has a state machine. A platformer's player might be:

```
idle --press_right--> run
run  --press_jump--> jump
jump --release--> fall
fall --land--> idle
jump --press_jump_again (if double_jump)--> jump_2
```

The LogicTransformer learns this state machine from (state_t, action_t, state_{t+1}) triples. Conductor converts its output back to an explicit state machine by clustering the transformer's latent state:

```python
from models.logic_model import LogicTransformer
import torch

def extract_state_machine(checkpoint, states, actions, n_states=8):
    """Cluster transformer hidden states to recover the entity FSM."""
    model = LogicTransformer(...).eval()
    model.load_state_dict(torch.load(checkpoint)["model"])

    hiddens = []
    with torch.no_grad():
        for s, a in zip(states, actions):
            # forward pass, take last hidden state
            h = model.encode(torch.tensor(s[None, None]),
                             torch.tensor(a[None, None]))[:, -1]
            hiddens.append(h.squeeze(0).numpy())

    from sklearn.cluster import KMeans
    labels = KMeans(n_clusters=n_states).fit_predict(hiddens)
    # transitions
    transitions = {}
    for t in range(len(labels) - 1):
        transitions.setdefault(int(labels[t]), set()).add(int(labels[t + 1]))
    return labels, transitions
```

The explicit state machine is then emitted into the game JSON. This is Conductor's answer to "how do I get from a neural net to a playable game": cluster the latent, name the clusters, emit the graph.

---

5. Extraction Pipelines

Each component of the anatomy has its own extraction pipeline. This chapter is the map; the code lives in tools/ of the companion repo.

5.1 Logic extraction

Goal: from recordings of a game, extract the rules that govern (state, action) → next-state.

Input: states.npy, actions.npy from a session.
Output: logic.json — an explicit state machine per entity, plus transition probabilities.

Pipeline:

1. Normalize — z-score each state dimension; drop dimensions with near-zero variance.
2. Train LogicTransformer (from dc-neural-re) to predict state_{t+1} from (state_t, action_t).
3. Cluster hidden states into K machine states (KMeans or HDBSCAN).
4. Name clusters — use reward/done signals and hand-check. For the player: idle / run / jump / fall. For an enemy: patrol / chase / attack.
5. Emit a transition graph with frequencies (edge = (from, action, to) with count).

Failure modes:

· Continuous state confuses clustering. Split by discrete physical events (collision, input press) first.
· Noisy RAM. Low-pass filter state trajectories; or train with a small recurrent dropout.
· Multiple FSMs entangled in one state vector. Run clustering on per-entity state slices, not on the whole vector.

5.2 Motion extraction

Goal: extract animation and physics curves for MotionVAE training and for interpolation.

Input: frames/ (or state trajectories for physics).
Output: motion.h5 — trajectories per entity, plus their semantic labels.

Pipeline:

1. Segment the recording into events by detecting sharp changes in state (jump start, landing, hit). Each event yields a short trajectory window (10–30 frames).
2. Label events — from the level JSON, or by clustering trajectory shapes.
3. Fit MotionVAE per event class. The latent space then indexes animation primitives.
4. Emit motion.json — for each class, the distribution parameters (mean, std) of the trajectory.

Conductor does not train MotionVAE from scratch; it conditions the dc-neural-re VAE on event class by using class-conditional latents.

5.3 Art extraction

Goal: extract sprites, tiles, tilesets, and palettes for generation.

Input: frames/ (screen recordings).
Output: art/ — sprites (PNG), tiles (PNG), palettes (JSON).

Pipeline:

1. Extract palette — k-means over frame pixels; keep K=16 (for 16-bit look).
2. Extract sprites — background subtraction against a per-level "clean" frame; connected components of differing pixels; bounding boxes → sprite PNGs.
3. Extract tiles — if the game is a tile-based 2D platformer, the level grid is often recoverable from level.json if the game is open source, or via pattern matching if not.
4. Deduplicate — perceptual hash (pHash) over sprites; keep unique.

What you ship: the tilesets generated by the diffusion model trained on Tier-A art. The palettes extracted from any recording (palettes are not copyrightable). The sprites from Tier-A art only.

5.4 Audio extraction

Goal: SFX and music for synthesis.

Input: frames/ recordings, or a direct audio capture.
Output: audio/ — WAV files, labeled.

Pipeline:

1. Segment — voice-activity detection and event-correlation. SFX are short (0.1–0.5s); music is continuous.
2. Classify — by event correlation (jump → whoosh), or by spectral clustering.
3. For training audio generation: use DDSP or a small MusicGen; train per-SFX-class.

For the first ship, do not train audio. Use CC0 audio from OpenGameArt/Kenney and just re-generate cues (which event triggers which SFX). The neural problem here is much harder for much less payoff than logic or art.

5.5 Level extraction

Goal: the level graph — the structure a generator needs to produce new levels.

Input: level.json if available; otherwise derive from RAM (tile map is often in a fixed address range).
Output: level_graph.json — nodes (rooms/screens) + edges (transitions) + per-node content.

Pipeline:

1. If open source: parse the .tmx / .tmj / .map file directly. You get the tile grid.
2. If RAM-derived: identify the tilemap address by scanning for a buffer whose dimensions match the screen's grid (via a known tile size of 8, 16, or 32 px).
3. Derive the graph: connected components of walkable tiles; edges at screen boundaries.
4. Annotate: entity spawns per node, enemy density, item placements.

The level graph is what a graph VAE learns. For the first ship, a tile-level diffusion model trained on the tile grids works well and is easier to implement.

5.6 UI extraction

Goal: HUD layout and menu flow.

Input: frames/ + state (to correlate HUD element to state var).
Output: ui.json — element positions, anchors, bindings.

Pipeline:

1. Static region detection — pixels that change with state variables (health → HP bar). Correlate per-pixel change timeseries with state variable change timeseries.
2. Anchor detection — is the element relative to top-left, top-right, etc.?
3. Binding — which state var drives the element.

For a first ship, template UI is fine. The hard problem is not the layout; it is the flow (menus → game → pause → game over). Model that as a state machine; the layout is trivial.

5.7 Content extraction

Text (dialogue, labels) from frames/ via OCR (Tesseract, easyocr), or from the source code if open source. Train a small LM (a fine-tuned GPT-2 style model, or a tiny-dialogue model) for generating text.

For the first ship, content is optional. You can synthesize a game with no text.

---

6. The Data Lake

Conductor's data lake is a single HDF5 file per corpus plus a JSON index. Why not SQLite, Parquet, or a directory of .npy?

· HDF5 supports hierarchical groups, per-dataset compression, and lazy slicing — which the training code needs. A single file is easy to ship.
· JSON index is human-readable and diffable — which the review process needs.
· Parquet is better for tabular query but worse for image and audio blob storage. SQLite is better for transactional updates but worse for sequential read of training batches.

6.1 The lake schema

```python
# tools/build_lake.py
import h5py, json
from pathlib import Path
import numpy as np

def build_lake(corpus_dir: Path, out: Path) -> None:
    index = {"version": 1, "sources": [], "sessions": []}
    with h5py.File(out, "w") as f:
        for source in sorted(corpus_dir.iterdir()):
            if not source.is_dir():
                continue
            meta = yaml.safe_load((source / "META.yaml").read_text())
            index["sources"].append(meta)
            g_src = f.create_group(source.name)
            g_src.attrs.update(meta)

            for session in sorted(source.glob("session_*")):
                g = g_src.create_group(session.name)
                states = np.load(session / "states.npy")
                g.create_dataset("states", data=states, compression="gzip")
                actions = np.load(session / "actions.npy")
                g.create_dataset("actions", data=actions, compression="gzip")
                # frames — chunked for streaming
                frames_dir = session / "frames"
                if frames_dir.exists():
                    files = sorted(frames_dir.glob("*.png"))
                    n = len(files)
                    g.create_dataset("frame_index",
                                     data=np.arange(n, dtype=np.int64))
                    g.create_dataset("frames_count",
                                     data=np.array([n]))
                index["sessions"].append({
                    "source": source.name,
                    "session": session.name,
                    "n_frames": int(len(states)),
                    "state_dim": int(states.shape[-1]),
                    "action_dim": int(actions.shape[-1]),
                })
    out.with_suffix(".index.json").write_text(json.dumps(index, indent=2))
```

Why not store frames in HDF5: a single 4 GB HDF5 file with image blobs is slow to shard and hard to version. Frames stay as PNGs; the HDF5 stores their paths. This makes the lake git-lfs-friendly and lets you delete the frames without losing the states.

6.2 The splits

The lake assigns every session a split deterministically:

```python
def split_of(source_id: str, session_id: str) -> str:
    h = hashlib.sha1(f"{source_id}:{session_id}".encode()).hexdigest()
    return {"0": "train", "1": "train", "2": "train",
            "3": "train", "4": "train", "5": "train",
            "6": "train", "7": "val",   "8": "val",
            "9": "test", "a": "test",   "b": "test",
            "c": "train", "d": "train", "e": "train", "f": "test"}[h[0]]
```

Deterministic so that the split is reproducible across machines and across the training/eval pipeline.

Do not split by frame. Splitting a single session into train/val lets the model memorize the session. Split by session, and if possible by source (leave-one-game-out is a stronger test).

6.3 The metadata contract

Every session's META.yaml:

```yaml
source_id: kenney-platformer
session: session_0
license: CC0
tier: A
ship_weights: true
n_frames: 6000
state_dim: 12
action_dim: 16
tags: [platformer, 2d, 16bit]
notes: "All levels instrumented; jump impulse = 8.0 units/s"
```

Conductor's training code reads ship_weights and refuses to train on data that cannot ship unless --allow-nonship is passed.

---

Part III — The Model Zoo

7. Per-Component Models

The companion repository already ships the architectures. This chapter is the training recipe for each.

7.1 Logic — LogicTransformer

Loss: MSE on next-state, plus an auxiliary delta loss on state_{t+1} - state_t. The delta loss improves generalization because it forces the model to learn the dynamics rather than memorize absolute positions.

```python
def logic_loss(pred, target, prev, alpha=0.3):
    mse = F.mse_loss(pred, target)
    delta = F.mse_loss(pred - prev, target - prev)
    return mse + alpha * delta
```

Hyperparameters (from dc-neural-re): d_model=256, n_layers=4, n_heads=8, dropout=0.1, lr=3e-4, seq_len=32. On a Tier-A corpus of ~1M frames, this converges in ~20 epochs on a single 24 GB GPU.

When it fails: if a state dimension is uninformative (constant), the model wastes capacity. Prune state dims with std < 1e-3 before training.

7.2 Motion — MotionVAE

Loss: β-VAE with cyclic β (increase from 0 to 4 over training). The reason is that early in training the KL term dominates and collapses the latent; cyclic β prevents collapse.

```python
def cyclic_beta(epoch, max_epochs, max_beta=4.0, n_cycles=4):
    cycle = epoch / max_epochs * n_cycles
    phase = cycle - int(cycle)
    return max_beta * (1 if phase > 0.5 else phase * 2)
```

What the latent means: after training, the latent is a compressed vocabulary of motion primitives. Cluster the latent with KMeans (K≈16) and name the clusters from the corpus labels. Each cluster is an animation class (jump, fall, hit, slide, land).

7.3 Art — Diffusion over tiles

Architecture: a small UNet (base=64, image size 64x64 for individual tiles, 256x256 for tilesets). Same VideoUNet from dc-neural-re, reduced.

Conditioning: class label (tile type) + palette.

Loss: DDPM noise MSE.

Why not train from scratch on a small corpus: the art diffusion model benefits from transfer learning. Fine-tune a Stable-Diffusion-style base on the Tier-A art corpus. For a truly offline ship, distill the fine-tuned model into a smaller UNet (using the standard distillation recipe) and ship the distilled weights.

When it fails: if the corpus contains too few unique sprites, the model memorizes rather than generates. Augment with flips, crops, palette rotations.

7.4 Audio — DDSP

Architecture: a DDSP (Differentiable Digital Signal Processing) model — harmonic + noise synthesis with a small controller.

Loss: multi-scale spectral loss.

When to skip: for the first ship, skip neural audio. Generate audio from CC0 asset packs and just learn the cues (event → SFX) via a small classifier.

7.5 Level — Tile Diffusion or Graph VAE

Two options:

· Tile diffusion: treat the level as a 2D grid of tile IDs (or one-hot), run diffusion on the grid. Works well for platformers and shmups.
· Graph VAE: encode the level graph, generate new graphs, decode to tile layouts. Better for RPGs and roguelikes.

Conductor ships tile diffusion as the default and graph VAE as the fallback.

7.6 UI — Layout Transformer

A transformer that consumes the previous UI frame and state variables and emits the next UI frame's layout (element positions, text bindings). The corpus: frames of menus + their state.

For the first ship, do not train UI. Use a template: a fixed layout, populated from state. The hard problem here is the flow — and the flow is a state machine, which the logic model handles.

7.7 Content — Small LM

A GPT-2-small-scale model fine-tuned on the corpus text. For a fully offline ship, use distilgpt2 or smaller. The corpus text from Tier A is often thin; synthesize dialogue with a template-based generator and augment.

---

8. Multi-Modal and Conditional Models

Individual component models are not enough. A game is coherent — the art matches the level, the audio matches the action, the logic matches the genre. Conductor has a coherence layer that conditions each model on a shared game embedding.

8.1 The game embedding

An embedding is a vector that describes "what kind of game this is":

```
embed = [genre, art_style, palette, physics_feel, pace, difficulty]
```

Conductor learns a discrete codebook of embeddings by clustering corpus games; each cluster is a "style" (e.g., "classic 16-bit platformer", "modern minimalist", "bullet-hell shmup"). A generator picks a style, then conditions all component models on it.

8.2 Conditioning each model

Model Conditioning input
Logic genre + physics_feel (continuous, e.g. gravity, jump_impulse)
Motion style + physics_feel
Art style + palette
Level genre + pace + difficulty
Audio style + pace
UI style

Training: fine-tune each component model with a conditional input. For diffusion models, use classifier-free guidance — randomly drop the condition during training, then guide at inference.

8.3 The coherence contract

At synthesis, Conductor refuses to emit a game if the component models' outputs are inconsistent (e.g., art style incompatible with the level's tile size). The contract:

```python
def check_coherence(game: "Game") -> list[str]:
    warnings = []
    if game.level.tile_size not in (8, 16, 32):
        warnings.append(f"unusual tile size: {game.level.tile_size}")
    if len(game.art.palette) > 32:
        warnings.append("palette too large for 'retro' style")
    if game.logic.player.has_double_jump and game.level.max_gap < 4:
        warnings.append("double jump enabled but no gap needs it")
    if game.audio.cues.get("jump") is None:
        warnings.append("no jump SFX")
    return warnings
```

Warnings are advisory; a game ships even with warnings, but the CLI prints them and --strict turns them into errors.

---

9. The World Model

The DreamerLite world model from dc-neural-re is Conductor's imagination engine — it lets the pipeline simulate games without a runtime, which is how evaluation (Ch. 13) scales.

9.1 Training

On the corpus (obs_t, action_t, obs_{t+1}) tuples:

```
loss = reconstruction_mse(decoder(z), obs_t)
     + kl(prior(z | state_{t-1}, action_{t-1}) || posterior(z | state_{t-1}, action_{t-1}, obs_t))
     + reward_prediction_mse(reward_head(state_t, z_t), reward_t)
```

Why the world model matters: you can imagine a game's behavior before running it. A synthesized game's logic can be tested by rolling the world model on synthetic actions and checking for no-op states (the agent does nothing useful for N steps). This is the offline "playtest" that Chapter 13 needs.

9.2 The imagination gate

Before shipping a synthesized game:

```python
def imagination_gate(game, world_model, n_episodes=100):
    """Simulate the game with random agents and check for pathologies."""
    bad = {"no_progress": 0, "instant_death": 0, "infinite_loop": 0}
    for _ in range(n_episodes):
        states = world_model.rollout(n_steps=300, random_actions=True)
        if states.max_progress() < 5:
            bad["no_progress"] += 1
        if states.first_death_step() < 5:
            bad["instant_death"] += 1
        if states.detect_loop(threshold=3):
            bad["infinite_loop"] += 1
    if any(v > n_episodes * 0.3 for v in bad.values()):
        return False, bad
    return True, bad
```

A game that fails the imagination gate is not shipped. This catches the most common failures of generated games: nothing happens, you die instantly, you are stuck.

---

Part IV — Conductor

10. Offline Training on One Machine

Conductor is designed to train on a single machine — typically a workstation with one consumer GPU (24 GB). It does not require a cluster. This is the constraint that shapes everything.

10.1 The training schedule

Tier-A corpus → trained models, one pass, in this order:

Stage Model Time (rough, 24 GB GPU) Notes
1 LogicTransformer 4–12 h Fine-tune from a dc-neural-re checkpoint if you have one
2 MotionVAE 2–6 h Small model, fast
3 Tile diffusion 12–36 h Fine-tune from a base; do not train from scratch
4 Art diffusion 24–72 h Same; distill after
5 Audio (optional) skip Use CC0
6 UI (optional) skip Use template
7 Content (optional) 1–4 h Fine-tune small LM
8 World model 8–16 h Needed for evaluation

Total: about 1 week of wall-clock on a single GPU, not accounting for experimentation.

10.2 The training loop, unified

```python
# conductor/train_all.py
from conductor import stages

def train_all(config):
    for stage in config.stages:
        print(f"=== {stage} ===")
        result = stages.run(stage, config)
        if not result.ok:
            raise SystemExit(f"stage {stage} failed: {result.reason}")
        result.save_checkpoint(config.checkpoint_dir)
```

The stages are independent. You can train stage 1 only, ship a logic-only prototype, and iterate. This is what "iterate fast" means in this space: the pipeline never blocks on any one stage.

10.3 The dataset streaming

The HDF5 lake is read via a streaming loader — not the whole dataset in memory. The loader is deterministic shuffle (seeded by epoch) so runs are reproducible:

```python
class LakeLoader:
    def __init__(self, lake_path, batch_size, split, seed=42):
        self.lake = h5py.File(lake_path, "r")
        self.index = json.loads(Path(lake_path).with_suffix(".index.json").read_text())
        self.sessions = [s for s in self.index["sessions"] if split_of(s) == split]
        self.batch_size = batch_size
        self.rng = np.random.default_rng(seed)

    def __iter__(self):
        self.rng.shuffle(self.sessions)
        for session in self.sessions:
            g = self.lake[session["source"]][session["session"]]
            states = g["states"][:]
            actions = g["actions"][:]
            n = len(states) - 1
            for start in range(0, n - self.batch_size, self.batch_size):
                yield (states[start:start + self.batch_size],
                       actions[start:start + self.batch_size],
                       states[start + 1:start + 1 + self.batch_size])
```

Never load the full dataset into memory. A 10-hour recording at 60 Hz with 12-dim state is ~25 MB; 100 such sessions is 2.5 GB; the corpus can grow to tens of GB.

10.4 Mixed precision and gradient accumulation

Offline training on a single GPU needs both:

```python
scaler = torch.cuda.amp.GradScaler()

for step, batch in enumerate(loader):
    with torch.cuda.amp.autocast(dtype=torch.bfloat16):
        loss = model_step(batch)
    loss = loss / accumulation_steps
    scaler.scale(loss).backward()
    if (step + 1) % accumulation_steps == 0:
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
```

bf16 over fp16 on modern GPUs — bf16 has the same range as fp32 and does not need loss scaling, which is one fewer failure mode.

10.5 The reproducibility contract

Every training run writes a run.json:

```json
{
  "stage": "logic",
  "git_commit": "a1b2c3d",
  "corpus_version": 1,
  "seed": 42,
  "config": {"d_model": 256, "n_layers": 4, ...},
  "started_at": "2026-01-15T10:00:00Z",
  "finished_at": "2026-01-15T14:32:11Z",
  "metrics": {"final_val_mse": 0.0021},
  "checkpoint": "checkpoints/logic.pt"
}
```

Conductor's CLI refuses to ship a checkpoint without a matching run.json. This is not bureaucracy — it is the audit trail that makes an offline system shippable.

---

11. Synthesis: turning models into a game

This is where Conductor differs from dc-neural-re. The neural models produce fields of the anatomy; the synthesis layer assembles a game.

11.1 The synthesis call

```python
from conductor.synth import synthesize

game = synthesize(
    prompt="a 2D platformer, 16-bit palette, double jump, one enemy type, "
           "three levels, mild difficulty",
    models={
        "logic": "checkpoints/logic.pt",
        "motion": "checkpoints/motion.pt",
        "art": "checkpoints/art_diffusion.pt",
        "level": "checkpoints/tile_diffusion.pt",
        "world": "checkpoints/world.pt",
    },
    seed=42,
)
game.save("output/my_game.conductor")
```

11.2 The synthesis algorithm

Seven steps, in order, each consuming the previous:

1. Parse the prompt into the game embedding (genre, style, features). This is a small classifier over the prompt; for the first ship, use regex + keyword matching — a neural parser for prompts is a distraction.
2. Generate the level topology — the level diffusion model, conditioned on genre + pace + difficulty, produces N candidate tile grids. Score each with the coherence check; pick the best.
3. Generate art — the art diffusion model, conditioned on the level's tile distribution + palette, produces tilesets and sprites. Match sprite bounding boxes to collision boxes in the level.
4. Generate the physics — the logic model, conditioned on the embedding's physics_feel, produces the player state machine (gravity, jump impulse, double-jump flag). Emit as explicit numbers, not a neural network.
5. Generate the enemy behavior — the logic model, conditioned on enemy_type, produces the enemy FSM. Emit.
6. Generate audio cues — CC0 SFX, mapped to events by a rule (jump → jump.wav, hit → hit.wav). No neural generation.
7. Assemble — build the .conductor JSON. Run the imagination gate (Ch. 9.2) and the coherence check (Ch. 8.3). If either fails, retry with a new seed (up to max_retries).

11.3 What the .conductor file looks like

```json
{
  "conductor_version": 1,
  "config": {
    "viewport": [320, 240],
    "fps": 60,
    "palette": ["#000000", "#1a1c2c", "#5d275d", "#b13e53", ...],
    "input_map": {"left": "A", "right": "D", "jump": "Space"}
  },
  "entities": [
    {
      "id": "player",
      "tag": "player",
      "sprite_ref": "sprites/player.png",
      "collider": {"type": "box", "size": [16, 24]},
      "state_machine": {
        "states": ["idle", "run", "jump", "fall", "jump_2"],
        "initial": "idle",
        "transitions": [
          {"from": "idle", "on": "press_right", "to": "run"},
          {"from": "run", "on": "press_jump", "to": "jump"},
          {"from": "jump", "on": "press_jump", "to": "jump_2",
           "guard": "double_jump_available"},
          {"from": "fall", "on": "land", "to": "idle"}
        ],
        "parameters": {"gravity": 800, "jump_impulse": 400, "max_fall": 600}
      }
    },
    {
      "id": "enemy_goblin",
      "tag": "enemy",
      "sprite_ref": "sprites/goblin.png",
      "state_machine": {
        "states": ["patrol", "chase", "attack"],
        "initial": "patrol",
        "transitions": [
          {"from": "patrol", "on": "player_in_range", "to": "chase"},
          {"from": "chase", "on": "in_attack_range", "to": "attack"},
          {"from": "attack", "on": "attack_complete", "to": "chase"}
        ]
      }
    }
  ],
  "level": {
    "tile_size": 16,
    "grid": [[...]],
    "tileset": "tiles/main.png",
    "spawn_points": {"player": [3, 20], "enemies": [[15, 20], [30, 20]]}
  },
  "audio": {
    "music": "audio/theme.ogg",
    "cues": {"jump": "audio/jump.wav", "hit": "audio/hit.wav", ...}
  },
  "ui": {
    "hud": [
      {"id": "health", "anchor": "top-left", "binding": "player.hp"}
    ]
  },
  "rules": {
    "win_condition": "reach_flag",
    "lose_condition": "player.hp <= 0"
  }
}
```

The .conductor file is the game. Everything else is a runtime.

11.4 The runtime

Conductor ships a reference runtime in Godot 4 (a .gd script that loads .conductor files). Any runtime that reads the format works. The runtime is deliberately dumb — it does not use neural networks, it runs the explicit state machines and physics.

This is the crucial architectural choice: the neural network synthesizes the game once; the runtime runs the game with zero neural inference. This is what makes the game offline and fast: 60 fps on any 10-year-old laptop, no GPU needed.

11.5 Editing a synthesized game

A user who wants to change the game edits the .conductor file:

```bash
conductor edit output/my_game.conductor set entities.player.parameters.gravity 600
conductor edit output/my_game.conductor add-transition entities.player \
    from=jump on=press_down to=fast_fall
conductor run output/my_game.conductor
```

This is why the explicit format matters. The user can read the game, edit it, and understand it. A latent game is not editable; a JSON game is.

---

12. Conductor CLI

```
conductor corpus list                          # show configured sources
conductor corpus fetch <id>                    # download a Tier-A source
conductor corpus verify                        # check licenses, tiers, splits
conductor corpus import <dir>                  # add a source
conductor capture <game> --frames N            # record a session
conductor lake build                           # rebuild the HDF5 lake
conductor lake stats                           # per-source stats

conductor train logic                          # train LogicTransformer
conductor train motion                         # train MotionVAE
conductor train art                            # train art diffusion
conductor train level                          # train tile diffusion
conductor train world                          # train world model
conductor train all                            # all stages, sequentially

conductor eval logic --checkpoint <path>       # evaluate logic model
conductor eval motion --checkpoint <path>      # evaluate motion model
conductor eval game output/my_game.conductor       # playability + imagination gate

conductor synth "prompt" --seed 42             # synthesize a game
conductor run output/my_game.conductor             # run a game (needs Godot)
conductor inspect output/my_game.conductor         # print the anatomy
conductor edit output/my_game.conductor <path> <op> # edit a field
conductor ship output/my_game.conductor            # bundle for distribution

conductor doctor                               # check environment
```

---

Part V — Judgment

13. Evaluation: playability, fun, and the human loop

The single most important chapter. A generative system without evaluation is a demo. Conductor has three evaluation tiers, each cheaper than the last-resort human tier.

13.1 Tier 1: mechanical checks (seconds)

· Syntax: the .conductor file parses; all sprite refs and audio refs exist.
· Physics: gravity is positive; jump impulse produces a jump; player can move; level is walkable from spawn to goal.
· FSM: every state has an exit; no state is unreachable; no terminal state is entered accidentally.
· Level: the goal is reachable (BFS); no enemy spawns inside the player spawn; no tile is undefined.
· Coherence: the warning list from Ch. 8.3 is empty or acceptable.

Automated, cheap, runs in < 1 second. Ships with Conductor.

13.2 Tier 2: imagination checks (minutes)

Run the world model (Ch. 9) on the synthesized game with random and scripted agents for N=100 episodes:

· Progress: the agent makes progress (> N state transitions from spawn) in > 70% of episodes.
· No instant death: the agent survives > 5 steps in > 90% of episodes.
· No infinite loop: the agent does not return to the same state 3+ times without new information.
· Reward signal: if the corpus had rewards, the synthesized game produces a reward-shaped signal the world model can predict.

This is the offline playtest. It cannot tell you if a game is fun, but it tells you if it is broken.

13.3 Tier 3: human judgment (minutes to hours)

Conductor cannot automate fun. This tier is the human:

· A human plays the game for 3 minutes. If they cannot make progress or are confused, it is not shipped.
· A human answers three questions on a 5-point scale:
  1. Is the game playable? (controls do what I expect)
  2. Is the game coherent? (art, audio, level all match)
  3. Is the game interesting? (I would play more than 3 minutes)
· Scores are logged to eval/human_<game_id>.json. The human loop informs the corpus: low scores flag specific corpus gaps (e.g., "the level is boring" → the corpus lacks variety in levels).

Why the human loop matters: the neural models converge on the corpus, not on good games. If the corpus is boring, Conductor produces boring games at scale. The human tier is the feedback channel that improves the corpus.

13.4 The evaluation scorecard

Every synthesized game has a scorecard:

```json
{
  "game_id": "output/my_game.conductor",
  "tier1_mechanical": {
    "syntax": "pass",
    "physics": "pass",
    "fsm": "pass",
    "level": "pass",
    "coherence_warnings": []
  },
  "tier2_imagination": {
    "progress_rate": 0.82,
    "survival_rate": 0.94,
    "loop_rate": 0.04,
    "world_reward_auc": 0.71
  },
  "tier3_human": {
    "playable": 4,
    "coherent": 4,
    "interesting": 3,
    "reviewer": "self",
    "notes": "Jump feels floaty; enemy is too easy to avoid"
  },
  "shipped": true
}
```

The scorecard is what makes Conductor shippable. Every shipped game has a scorecard; every shipped weight has a run.json; every corpus source has a CORPUS.yaml entry. The whole system is auditable.

---

14. Case Study — build a platformer from scratch

This is the end-to-end walkthrough for a Tier-A platformer, on a single workstation, in one week of evenings.

14.1 Day 1 — Corpus

```bash
mkdir -p corpus/my_platformer
cd corpus/my_platformer
# Clone Kenney's CC0 platformer pack and instrument your own
git clone https://github.com/kenneyNL/platformer-pack-redux
mkdir -p my_own_game
cd my_own_game
godot --path . --record-session demo --frames 60000
```

The instrumented Godot scene emits states.npy, actions.npy, level.json, and per-frame PNGs. (conductor capture provides a Godot template.)

Add a META.yaml:

```yaml
source_id: my_platformer
session: session_0
license: MIT
tier: A
ship_weights: true
n_frames: 60000
state_dim: 12
action_dim: 16
tags: [platformer, 2d, 16bit]
notes: "Levels 1-3; jump_impulse=400, gravity=800"
```

14.2 Day 2 — Lake

```bash
conductor corpus verify
conductor lake build
conductor lake stats
```

You should see my_platformer and kenney-platformer in the stats, with ship_weights: true.

14.3 Day 3 — Logic and motion

```bash
conductor train logic
conductor train motion
```

After a few hours, both checkpoints exist. Sanity check:

```bash
conductor eval logic --checkpoint checkpoints/logic.pt
# expected: one_step mse < 0.01, within_tol > 0.9
conductor eval motion --checkpoint checkpoints/motion.pt
# expected: frechet distance < 0.5
```

14.4 Day 4 — Level and art

```bash
conductor train level
conductor train art
```

The level diffusion model learns the tile grids; the art model learns tiles and sprites. Both fine-tune from base models — do not train from scratch.

14.5 Day 5 — World model

```bash
conductor train world
```

The world model is needed for tier-2 evaluation. Its quality is measured by reward AUC on the val split; anything above 0.6 is usable.

14.6 Day 6 — Synthesis

```bash
conductor synth "a 2D platformer, 16-bit palette, double jump, one enemy, \
              three levels, mild difficulty" --seed 42
```

The output is output/game.conductor. Inspect it:

```bash
conductor inspect output/game.conductor
```

Run the mechanical and imagination gates:

```bash
conductor eval game output/game.conductor
```

If it fails, --retry 5 resynthesizes with a new seed.

14.7 Day 7 — Human play

```bash
conductor run output/game.conductor          # opens Godot runtime
```

Play for three minutes. Fill in the scorecard:

```bash
conductor eval human output/game.conductor \
    --playable 4 --coherent 4 --interesting 3 \
    --notes "enemy too easy to avoid"
```

Ship if it passes:

```bash
conductor ship output/game.conductor
```

The output is a .zip containing the .conductor file, assets, the runtime, and the scorecard.

14.8 What just happened

· You trained five neural models on Tier-A data only.
· You synthesized a playable game in one command.
· You evaluated it on three tiers, one of them human.
· You shipped it with an auditable scorecard and a legal-tier record.

The whole thing ran offline. The weights are yours. The game is yours.

---

Appendix A — Repository layout

```text
conductor/
├── README.md
├── MANUAL.md                          # this document
├── CORPUS.yaml                        # corpus policy
├── conductor/
│   ├── __init__.py
│   ├── corpus.py                      # corpus management
│   ├── lake.py                        # HDF5 lake
│   ├── capture.py                     # session capture
│   ├── extract/
│   │   ├── logic.py
│   │   ├── motion.py
│   │   ├── art.py
│   │   ├── audio.py
│   │   ├── level.py
│   │   ├── ui.py
│   │   └── content.py
│   ├── train/
│   │   ├── logic.py                   # wraps dc-neural-re
│   │   ├── motion.py
│   │   ├── art.py
│   │   ├── level.py
│   │   └── world.py
│   ├── synth/
│   │   ├── synthesize.py              # main synthesis
│   │   ├── prompt_parser.py
│   │   ├── coherence.py
│   │   └── assemble.py
│   ├── eval/
│   │   ├── mechanical.py
│   │   ├── imagination.py
│   │   ├── human.py
│   │   └── scorecard.py
│   ├── format/
│   │   ├── game.py                    # the .conductor format classes
│   │   └── json_io.py
│   ├── cli.py                         # the `conductor` command
│   └── doctor.py
├── runtimes/
│   ├── godot/
│   │   ├── project.godot
│   │   └── conductor_loader.gd
│   └── love2d/
│       └── conductor_loader.lua
├── templates/
│   └── godot_instrumented/            # template for Day 1
├── tests/
│   ├── test_format.py
│   ├── test_synth.py
│   ├── test_eval.py
│   └── test_corpus.py
├── checkpoints/                       # trained weights (gitignored)
├── data/                              # lake (gitignored)
└── docs/
    ├── ARCHITECTURE.md
    ├── NEURAL_MODELS.md
    └── EVALUATION.md
```

---

Appendix B — Command reference

See conductor --help for the full CLI. The commands you will use most:

Command Purpose
conductor doctor Verify environment, GPU, Godot install
conductor corpus verify Lint every source's license/tier
conductor capture <game> --frames N Record a session
conductor lake build Rebuild HDF5 lake from corpus
conductor train all Train all stages sequentially
conductor train <stage> Train one stage
conductor eval <stage> Evaluate a checkpoint
conductor eval game <file> Mechanical + imagination gates
conductor eval human <file> ... Record human scores
conductor synth "<prompt>" --seed N Synthesize a game
conductor run <file> Launch the runtime
conductor edit <file> <path> <op> Edit a field
conductor ship <file> Bundle for distribution

---

Appendix C — Legal quick-reference

Action Any jurisdiction? Notes
Analyze a ROM you own Generally legal (personal study) Check local law
Train a model on a commercial ROM Unsettled Do not ship weights
Train a model on homebrew/CC0 Legal (permission) Ship freely
Ship a model trained on commercial ROMs Infringing Do not do this
Ship a game that resembles a commercial game Depends Character likeness, trade dress, and specific expression can infringe even if rules do not
Ship a game with CC0 assets and your own code Legal Conductor's default
Ship a game with sprites extracted from a commercial ROM Infringing Never do this

Rule: if the corpus source has ship_weights: false, Conductor refuses to ship any game whose models used that source. This is not a legal guarantee — it is a discipline that keeps you out of the worst trouble.

---

Appendix D — Reading list

· dc-neural-re (companion repository) — the neural architectures
· The LSX POP/SOL papers — minimal kernels, LIFO swap, one-resident-process
· M. O. Riedmiller et al., "Learning to Control a Low-Cost Manipulator" — for the BC + imagination loop
· D. Hafner, "Mastering Diverse Domains through World Models" (DreamerV3) — the world model
· T. Salimans & J. Ho, "Classifier-Free Diffusion Guidance" — the conditioning strategy
· D. Griffin & J. Lim, "Signal Reconstruction from Mel-Spectrogram with DDSP" — the audio model
· Z. Yang et al., "Learning to Remember for Generalization" — for the logic model's FSM extraction
· CORPUS.yaml in Conductor repo — the tier and license table

---

End of manual. Conductor is not a product; it is a discipline. The discipline is: clean corpus, explicit format, three-tier evaluation, auditable shipping. Follow it and you will produce games that are yours, offline, and playable. Skip any of the four and you will produce demos.