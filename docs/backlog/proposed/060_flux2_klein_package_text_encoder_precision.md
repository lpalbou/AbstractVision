## Task 060: Text-encoder precision of the FLUX.2 [klein] 8-bit packages

**Date**: 2026-12-09  
**Status**: Proposed  
**Priority**: P1  

---

## Main goals

- A FLUX.2 [klein] 8-bit package whose images are as close to the vendor's 16-bit result as its 8-bit transformer
  allows (37.5 dB on the measured image, against 26.3 dB as published).

## Secondary goals

- The same check for the other packages whose transformer reads padded prompt positions without a mask.

---

## Context / problem

`AbstractFramework/flux.2-klein-4b-8bit` stores the transformer and the Qwen3 text encoder at 8 bits. Measured on a
GeForce RTX 5070 Ti against Diffusers' `Flux2KleinPipeline` on the official 16-bit weights
(`black-forest-labs/FLUX.2-klein-4B`), same prompt, same initial noise, 1024x1024, 4 steps:

| Weights | Prompt embeddings | Image against the vendor's |
| --- | --- | ---: |
| 16-bit, this pipeline | the vendor's | 53 dB (the transformer's velocity is equal bit for bit at all 4 steps; the rest is the autoencoder in float32) |
| 8-bit package, transformer only | the vendor's | 37.5 dB |
| 8-bit package as published | its own 8-bit text encoder | 26.3 dB |

The 8-bit text encoder is 0.4% away from the 16-bit one on the prompt's own tokens (hidden states 9, 18 and 27)
and 14 to 24% away on the positions padded up to 512 tokens. The FLUX.2 transformer reads all 512 positions
without a mask, so the error at the padded positions reaches the image: the velocity is 14% off at step 0, against
3.1% with the vendor's embeddings. Two thirds of the package's distance from the vendor (in dB) come from the text
encoder. The package is read by MLX-Gen on Apple silicon and by the Diffusers backend on NVIDIA cards, so both
hosts are affected. The images keep the composition and differ in fine detail.

The text encoder is read once per prompt and is 4.27 GB of the package's 8.57 GB at 8 bits.

---

## Constraints

- A package is published once for both hosts; a change of layout or width has to load in MLX-Gen and in
  `backends/flux2_torch.py`.
- The packages come from MLX-Gen's packaging (`mlxgen` writes them); AbstractVision reads them.
- Only AbstractFramework's own or the vendor's weights are used.

---

## Research, options, and references

- **Option A: the text encoder at 16 bits in the 8-bit package.** The package grows by about 4.3 GB (to about
  12.8 GB); the transformer stays at 8 bits. Expected: the 37.5 dB of the transformer alone.
- **Option B: the text encoder at 8 bits with its sensitive layers at 16 bits.** Needs a measurement of which
  layers move the padded positions.
- **Option C: zero or mask the padded positions.** Changes what the model was trained on (it reads the padded
  positions); not equivalent to the vendor's pipeline.
- **Option D: keep the package**, and state its distance in the docs (the state of 0.3.41,
  `docs/images-on-nvidia.md`).
- References:
  - `docs/images-on-nvidia.md` (Limits: fidelity to the 16-bit weights)
  - `src/abstractvision/backends/flux2_torch.py`
  - <https://huggingface.co/AbstractFramework/flux.2-klein-4b-8bit>

---

## Decision

**Chosen approach**: not decided. Measure option A on both hosts first (one image against the vendor's, and the
load and encode times).

**Why**:
- It is the smallest change that removes the measured cause, and the text encoder's size matters once per
  prompt only.

---

## Dependencies

- **ADRs**:
  - `docs/adr/0005_curated_capability_registry_and_download_catalog.md`
- **Backlog tasks**:
  - Proposed: `docs/backlog/proposed/057_video_on_nvidia_validation_still_open.md`

---

## Implementation plan

- Write a FLUX.2 [klein] 4B package with a 16-bit text encoder and an 8-bit transformer; compare an image with
  the vendor's on an NVIDIA card and on Apple silicon.
- Run the same comparison for the 9B package and for Z-Image Turbo, whose transformer also reads a padded prompt.
- If it holds, republish the packages (or publish them under a new name) and update the catalog sizes.

---

## Success criteria

- The published FLUX.2 [klein] 4B 8-bit package gives an image within 1 dB of the 37.5 dB its transformer reaches
  with the vendor's embeddings, on both hosts.

---

## Test plan

- The image comparison above (same prompt, seed, size, steps; PSNR against `Flux2KleinPipeline` on the official
  weights), and the hidden states of the text encoder at layers 9, 18 and 27 on real and padded positions.
- `python -m unittest tests.test_flux2_torch`
