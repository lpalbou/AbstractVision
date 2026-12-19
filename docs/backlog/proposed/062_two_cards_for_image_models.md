## Task 062: Use two cards for the image models

**Date**: 2026-12-09  
**Status**: Proposed  
**Priority**: P1  

---

## Main goals

- A second CUDA card makes image generation faster: a batch of images in close to half the time, and where the
  model allows it a single image in less time, with the same images as on one card.

## Secondary goals

- The same for SeedVR2 image restoration at large sizes.

---

## Context / problem

The Diffusers backend runs FLUX.2 [klein] 4B, Z-Image Turbo and ERNIE-Image Turbo from the AbstractFramework
8-bit packages (`backends/packaged_image_torch.py` and the pipelines built on it). With two cards the text encoder
and the autoencoder sit on the second card and the transformer on the first. That lowers the memory on each card
and shortens loading; it does not shorten an image. Measured on two GeForce RTX 5070 Ti, 1024x1024, model loaded:

| Model | One card, next image | Two cards, next image |
| --- | ---: | ---: |
| FLUX.2 [klein] 4B, 4 steps | 2.91 s | 2.82 s |
| Z-Image Turbo, 9 steps | 9.4 s | 9.5 s |
| ERNIE-Image Turbo, 8 steps | 11.5 s | 11.6 s |

Two images at once (`parallel_images`: a second copy of the transformer on the second card) was measured for
FLUX.2 [klein] 4B only and gave four images in 11.0 s against 11.4 s with one copy, so the two copies did not run
at the same time in practice; it is off by default. The unconditional pass on the second card (`split_guidance`,
for the base checkpoints) ran on a miniature model only and is off by default.

For comparison, the video pipelines of the same backend use both cards for one result: every MiniMax-H3 block runs
on both cards at once (1.74 to 1.88 times as fast per clip), and Wan 2.2 runs one guidance evaluation per card
(1.9 to 2.0 times as fast per step).

---

## Constraints

- The images must not change with the number of cards (the package routes draw their noise on the processor, so a
  seed already gives the same image on every card).
- 16 GB per card: one card alone comes within 2 GiB of its limit with each of these models at 1024x1024.
- Windows (WDDM): a CUDA stream told to wait for another stream's event is released late; dependencies between
  cards are settled on the host (`backends/minimax_h3_parallel.py`).
- These models are distilled: one evaluation per step, so there is no second guidance evaluation to hand to the
  other card (the base checkpoints have one).

---

## Research, options, and references

- **Option A: a batch on two cards.** One copy of the transformer per card (4 to 9 GiB at 8 bits) and the images
  of a batch (`--count N`, `generate_image_batch`) shared between them, each card running its own steps. The gain
  should be close to 2 for a batch; the first thing to find out is why the measured run gained 3% (whether the
  two loops ran one after the other, shared a stream, or waited on the text encoder or the decode). Two worker
  threads enqueueing two cards measured no loss for the Wan 2.2 replicas.
- **Option B: the base checkpoints' guidance on two cards**, as Wan 2.2 does: validate `split_guidance` on real
  weights and turn it on.
- **Option C: every block on both cards for one image** (task 058). At 1024x1024 a FLUX.2 sequence is about 4,600
  rows against 19,400 for MiniMax-H3 at 960x544, so the fixed costs per block weigh more; the gain has to be
  measured before it is built. It grows with the canvas (2048x2048: 16,384 image rows).
- **Option D: the stages on two cards at once.** The prompt of the next image is encoded on the second card while
  the first denoises; the decode of an image runs on the second card while the first starts the next image.
  Helps a stream of different prompts, not one image.
- **SeedVR2.** Its decode is tiled above one megapixel: the tiles can be shared between the cards as the
  MiniMax-H3 decode shares its tiles (`decode_on_devices` in `backends/minimax_h3_torch.py`).
- References:
  - `docs/images-on-nvidia.md` (measurements)
  - `docs/backlog/proposed/058_block_parallel_engine_for_other_transformers.md`
  - `docs/backlog/completed/056_two_cards_for_one_minimax_h3_clip.md`

---

## Decision

**Chosen approach**: option A first, then B; C after task 058 has a number for a second model.

**Why**:
- A batch is where a second card can give close to twice the throughput with no change to the arithmetic, and the
  mechanism exists; it needs the measurement of why it did not scale.

---

## Dependencies

- **Backlog tasks**:
  - Proposed: `docs/backlog/proposed/058_block_parallel_engine_for_other_transformers.md`
  - Proposed: `docs/backlog/proposed/057_video_on_nvidia_validation_still_open.md`

---

## Implementation plan

- Trace a batch of four FLUX.2 [klein] 4B images with `parallel_images` on: when each card computes, and what
  each waits for.
- Make the two copies run at the same time; measure a batch of 4 and of 8 for the three models; set the default
  from the result and the memory it leaves on each card.
- Validate `split_guidance` on a base checkpoint with real weights.
- Share SeedVR2's decode tiles between the cards.

---

## Success criteria

- `abstractvision t2i --count 4` with FLUX.2 [klein] 4B on two cards takes at most 60% of its time on one card,
  with the images of the one-card run.

---

## Test plan

- `python -m unittest tests.test_flux2_torch tests.test_zimage_torch tests.test_ernie_torch tests.test_seedvr2_torch`
- Batches of 4 and 8 images per model on one card and on two: seconds, images compared exactly, least free memory
  per card.
