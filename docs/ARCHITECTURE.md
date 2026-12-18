# Conductor Architecture

Conductor is the orchestration layer above the neural architectures shipped in
the companion repository **dc-neural-re** (LogicTransformer, MotionVAE,
GamingVQA, RIFENet, DDPM, BCPolicy, DreamerLite).

## Layers

1. **Corpus & Legal** — `CORPUS.yaml` + `conductor corpus verify`. Only Tier A
   sources may produce shippable weights.
2. **Data Lake** — single HDF5 + JSON index, deterministic session-level splits.
3. **Extraction** — per-component pipelines that turn recordings into training
   tensors and explicit graphs.
4. **Model Zoo** — training recipes that call into dc-neural-re.
5. **Synthesis** — prompt → game embedding → level / art / logic / audio →
   explicit `.conductor` JSON.
6. **Evaluation** — mechanical (seconds), imagination via world model (minutes),
   human scorecard (required for ship).
7. **Runtime** — dumb loaders (Godot / LÖVE) that execute the explicit format
   with zero neural inference at play time.

## LSX heritage (kernel-c / kernel-cpp23)

The optional POP/SOL kernels demonstrate the single-resident-process and LIFO
swap discipline of Heinz Lycklama’s LSX. They are not required to run
Conductor; they document the minimalism that motivates the “one active process
image” view of a synthesized game at inference time.

## Explicit format vs latent games

Conductor deliberately emits human-readable JSON (scene graph + FSMs +
physics numbers). A latent code that only a decoder understands is not
debuggable, not editable, and not evaluable by the mechanical checks. Neural
models synthesize *fields* of the explicit format; the runtime is deterministic.
