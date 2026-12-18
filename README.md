# Conductor

**An Offline AI Video-Game Maker** — training and synthesizing playable games from homebrew, open-source, and public-domain data.

Version 0.1 · companion to [dc-neural-re](https://github.com/example/dc-neural-re)

Conductor is the orchestration layer above the neural architectures in `dc-neural-re`. It provides:

- A legally clean corpus policy (Tier A only for shippable weights)
- Extraction pipelines for logic, motion, art, audio, level, UI, and content
- An HDF5 data lake with deterministic splits
- Per-component training recipes and multi-modal conditioning
- Explicit game synthesis into a human-readable `.conductor` format
- Three-tier evaluation (mechanical, imagination, human)
- A CLI that refuses to ship non-clean checkpoints

## Quick start

```bash
# Environment
python -m venv .venv && source .venv/bin/activate
pip install -e .

# Corpus & lake
conductor corpus verify
conductor lake build

# Train (single consumer GPU)
conductor train all

# Synthesize
conductor synth "a 2D platformer, 16-bit palette, double jump, one enemy type, three levels, mild difficulty" --seed 42

# Evaluate & ship
conductor eval game output/game.conductor
conductor ship output/game.conductor
```

## Repository layout

```text
Conductor/
├── README.md
├── MANUAL.md                 # Full system manual (this is the source of truth)
├── CORPUS.yaml               # Corpus policy & licenses
├── pyproject.toml
├── conductor/                # Python package
│   ├── corpus.py
│   ├── lake.py
│   ├── capture.py
│   ├── extract/
│   ├── train/
│   ├── synth/
│   ├── eval/
│   ├── format/
│   ├── cli.py
│   └── doctor.py
├── runtimes/
│   ├── godot/                # Reference .conductor loader
│   └── love2d/
├── templates/
│   └── godot_instrumented/   # Day-1 capture template
├── kernel-c/                 # LSX-faithful POP/SOL reference (C)
├── kernel-cpp23/             # Hardened C++23 evolution
├── docs/
│   ├── ARCHITECTURE.md
│   ├── diagrams/
│   └── LEGAL.md
├── tests/
├── tools/
├── checkpoints/              # gitignored
└── data/                     # gitignored
```

## Design principles

1. **Clean corpus only** for anything that ships. Tier B/C data may be used for personal study; the CLI refuses to ship weights trained on them.
2. **Explicit format**. Neural models synthesize fields of a JSON scene-graph + state-machine representation. The runtime is deterministic and non-neural.
3. **Three-tier evaluation**. Mechanical checks (seconds), world-model imagination (minutes), human judgment (required for ship).
4. **Auditable shipping**. Every checkpoint has a `run.json`; every game has a scorecard; every source has a `CORPUS.yaml` entry.

## Heritage

Conductor inherits the single-resident-process and LIFO swap discipline of Heinz Lycklama’s LSX (UNIX on the LSI-11), the integrated-design philosophy of the Sol-20, and the accountable “gate + record” engineering patterns advocated for safety-critical evaluation systems. The neural substrate is `dc-neural-re` (LogicTransformer, MotionVAE, GamingVQA, RIFENet, DDPM, BCPolicy, DreamerLite).

## License

MIT (code). Assets and model weights inherit the licenses of their Tier-A sources. See `CORPUS.yaml` and Appendix C of the manual.

## Citation

If you use Conductor in research, please cite the companion manual and the dc-neural-re architectures.
