## Task 057: Video and image routes on NVIDIA cards, validation still open

**Date**: 2026-12-09  
**Status**: Proposed  
**Priority**: P1  

---

## Main goals

- Run each video route of the Diffusers backend on CUDA with the published packages and record the result, time
  and memory.

## Secondary goals

- A Linux NVIDIA host beside the Windows one.

---

## Context / problem

0.3.41 runs MiniMax-H3 and Wan 2.2 on NVIDIA cards. What was run on two GeForce RTX 5070 Ti with real weights:

- MiniMax-H3 from an 8-bit package written from the released snapshot with `write_package`: the two Turbo
  schedules, text and first frame, one card and two, the `default` and `low` memory modes.
- Wan 2.2 from the published 8-bit packages: TI2V-5B (50 steps, 832x480 and 1280x704), T2V-A14B and I2V-A14B
  (8-step clips at 832x480), one card and two (`docs/video-on-nvidia.md`).

Not run on a CUDA host:

- The published gated `AbstractFramework/minimax-h3-8bit`, `-4bit` and `-bf16` packages (the host had no Hugging
  Face login; their file lists and sizes match the layout the pipeline reads).
- The 4/6-bit and 16-bit widths of MiniMax-H3 with real weights, the 50-step base schedule, `memory_mode="lowest"`.
- A Linux host; cards with less than 16 GB; more than two cards (they place the blocks one device after the
  other).
- Wan 2.2: one full 40-step A14B clip end to end (the clip times are the measured per-step time of 8-step runs
  multiplied out; the expert switch and the decode were measured); the A14B models at 1280x720 as whole clips;
  `low` and `lowest` memory modes; TI2V-5B `image_to_video`; LoRA adapters; the `-bf16` packages and the official
  `Wan-AI/...-Diffusers` snapshots.
- Wan 2.2 without guidance runs its one evaluation per step on the first card while the second stays idle
  (task 058).
- Two MiniMax-H3 pipelines alive in one process.
- Image packages (`docs/images-on-nvidia.md`): the FLUX.2 [klein] 9B packages (gated; no weight has run and their
  tensor layout was not compared with the pipeline), the base (guided) FLUX.2 packages and every `-4bit` package
  (miniature models only), SeedVR2 7B (its published tensor headers match what the pipeline reads; not run) and
  SeedVR2 video restoration (ported, run on miniature models on the processor, not served by the backend).
- SeedVR2 was ported from MLX-Gen's code without a PyTorch reference: no output was compared with MLX-Gen's.
- `--strength` reaching the FLUX.2 latent route through the backend (miniature model; the route itself ran on the
  real package in-process).
- The FLUX.2 [klein] 4B package against the official 16-bit weights through `Flux2KleinPipeline`, same initial
  noise: the same composition, PSNR 26 to 28 dB; the pipeline on the unquantized 16-bit weights differs from the
  vendor's run by 27.5 to 30 dB.

---

## Constraints

- The gated MiniMax-H3 packages need a Hugging Face login on the host that checks them.
- Each A14B package is 42 GB.

---

## Research, options, and references

- `docs/video-on-nvidia.md` (what was measured)
- `tests/test_packed_weights.py`, `tests/test_minimax_h3_torch.py`, `tests/test_wan_torch.py` (the format and the
  pipelines on miniature models)

---

## Decision

**Chosen approach**: run the open items as the packages become available on a CUDA host; record the figures in
`docs/video-on-nvidia.md`.

**Why**:
- The routes are covered by miniature models on the processor; real weights on CUDA are what users run.

---

## Dependencies

- **Backlog tasks**:
  - Completed: `docs/backlog/completed/055_minimax_h3_and_wan_on_nvidia_cards.md`

---

## Implementation plan

- Read the tensor headers of the three published MiniMax-H3 packages and compare them with what the pipeline
  expects; generate one clip from each.
- Generate a clip with each Wan 2.2 model from its 8-bit package, on one card and on two.
- Time the `low` and `lowest` memory modes and the 50-step base schedule of MiniMax-H3.

---

## Success criteria

- Every row of the catalog that the Diffusers backend serves for video has a clip and a time on a CUDA host.

---

## Test plan

- The commands of `docs/video-on-nvidia.md`, with the timings each run reports in its metadata.
