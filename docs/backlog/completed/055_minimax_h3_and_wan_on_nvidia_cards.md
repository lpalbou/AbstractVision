## Task 055: MiniMax-H3 and Wan 2.2 on NVIDIA cards

**Date**: 2026-12-09  
**Status**: Completed  
**Priority**: P0  

---

## Main goals

- MiniMax-H3 (`text_to_video`, `image_to_video`, with its soundtrack) on NVIDIA cards with 16 GB, 8-bit by default,
  as fast as the cards allow.
- Wan 2.2 TI2V-5B, T2V-A14B and I2V-A14B on NVIDIA cards.

## Secondary goals

- One package per model and width for Apple silicon and NVIDIA.
- MP4 export on a host without `ffmpeg`.

---

## Context / problem

Until 0.3.40 local video ran through MLX-Gen on Apple silicon only; `text_to_video` on vendor Diffusers pipelines
was disabled. MiniMax-H3 has 59 billion parameters (a 33-billion-parameter transformer, a Qwen3-VL-32B conditioner,
two autoencoders): 116 GiB at 16 bits, far more than a 16 GB card or a pair of them holds.

---

## Constraints

- Only quantizations from a reputable source: the vendor's, or AbstractFramework's own.
- Heavy backends are imported lazily; the base install stays light.
- The public `VisionManager` contract is unchanged.

---

## Research, options, and references

- **Published 8-bit weights.** MiniMaxAI publishes 16-bit weights only. `nvidia/MiniMax-H3-FP8` and `-NVFP4` are
  TensorRT builds for datacenter cards (text-to-video only, with a 16-bit text encoder). `Comfy-Org/MiniMax-H3`
  uses ComfyUI's own formats. The AbstractFramework packages MLX-Gen reads (`AbstractFramework/minimax-h3-8bit`,
  `-4bit`, `-bf16`) are plain safetensors: packed levels with a scale and an offset per group of 64 inputs.
- **Option A: a new package format for PyTorch.** A second set of 69 GB uploads per width, and two formats to keep
  equal.
- **Option B: read the MLX-Gen package format on PyTorch.** One package serves both hosts; the reader is a few
  hundred lines; the packed weights stay packed on the card and a layer's weight is rebuilt for each call
  (5.6 ms for the largest layer on a GeForce RTX 5070 Ti).
- **Memory.** MLX-Gen's placement carries over: the conditioner read layer by layer per prompt, the AdaLN
  projections computed once per schedule, the transformer blocks streamed. On a discrete card the blocks that do
  not fit wait in page-locked host memory and are copied to the card for their call (about 8 GiB/s).
- References:
  - <https://huggingface.co/MiniMaxAI/MiniMax-H3>
  - <https://github.com/lpalbou/mlx-gen/blob/main/docs/minimax-h3-memory.md>

---

## Decision

**Chosen approach**: Option B, with pipelines of AbstractVision's own in the Diffusers backend
(`backends/minimax_h3_torch.py`, `backends/wan_torch.py`) over a shared packed-weight layer
(`backends/packed_weights.py`).

**Why**:
- One download serves Apple silicon and NVIDIA.
- The vendor Diffusers pipeline classes hold each network whole on a device, which a 16 GB card cannot do for
  MiniMax-H3.

---

## Dependencies

- **ADRs**:
  - `docs/adr/0005_curated_capability_registry_and_download_catalog.md`
- **Backlog tasks**:
  - Planned: `docs/backlog/planned/030_gpu_parity_with_mlx_gen.md`
  - Completed: `docs/backlog/completed/056_two_cards_for_one_minimax_h3_clip.md`
  - Proposed: `docs/backlog/proposed/057_video_on_nvidia_validation_still_open.md`

---

## Implementation plan

- `packed_weights.py`: read and write the package tensor format; packed linear and embedding layers; a loader
  that reads in parallel into a page-locked staging buffer; a process-wide limit on page-locked memory.
- `minimax_h3_torch.py`: the pipeline (streamed conditioner, modulation tables, resident and visiting blocks,
  lazily loaded decoders, Turbo adapters as low-rank deltas, cuDNN attention, row-chunked feed-forward).
- `minimax_h3_package.py`: write a package from the released snapshot.
- `wan_torch.py`: the three Wan 2.2 models, with the two guidance evaluations on two cards at once.
- `video_export.py`: MP4 with AAC through `ffmpeg`, `imageio-ffmpeg` or PyAV.
- Backend routes, catalog rows, CLI `--base-model`, AbstractCore plugin field, docs.

---

## Success criteria

- A MiniMax-H3 clip with its soundtrack from the 8-bit package on one 16 GB card.
- The pipeline's result equals the released Diffusers pipeline's on a miniature model.

---

## Test plan

- `python -m unittest discover -s tests -p "test_*.py" -q`
- Real clips on two GeForce RTX 5070 Ti from an 8-bit package.

---

## Report

### Summary

The Diffusers backend runs MiniMax-H3 and Wan 2.2 on NVIDIA cards from the packages MLX-Gen reads. MiniMax-H3 runs
on one 16 GB card: 138 s for a 960x544 clip of 124 frames with the model loaded, 342 s at 1344x768, against 887 to
1096 s and 2860 s on an Apple M5 Max through MLX-Gen. Task 056 puts a second card to work on the same clip.

### Validation

- Real weights on two GeForce RTX 5070 Ti from an 8-bit package written from the released snapshot: text-to-video
  and first-frame clips at 960x544 and 1344x768, through the pipeline class and through
  `abstractvision t2v --provider diffusers`.
- Miniature models on the processor: the pipeline's clip equals the released Diffusers pipeline's
  (`tests/test_minimax_h3_torch.py`); packages at 8 bits, 4/6 bits and 16 bits; adapters.
- The published gated `AbstractFramework/minimax-h3-*` packages were compared by file list and size only (task 057).
