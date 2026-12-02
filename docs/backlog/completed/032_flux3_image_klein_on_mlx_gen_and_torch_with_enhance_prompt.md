## Task 032: FLUX.3 Image Klein on MLX-Gen and PyTorch, with `enhance_prompt`

**Date**: 2026-11-30  
**Status**: Completed  
**Priority**: P1  

---

## Main goals

- Catalog Black Forest Labs' two open FLUX.3 Image Klein checkpoints, `black-forest-labs/flux-3-image-klein`
  (step-distilled flow map) and `black-forest-labs/flux-3-image-klein-base` (undistilled), for `text_to_image` and
  `image_to_image` with up to 10 images.
- Run them on Apple silicon through MLX-Gen (`mlx-gen>=0.41.1,<0.42.0`, the first release with the `flux3` family).
- Run them on PyTorch hosts through the Diffusers backend, on a pipeline that AbstractVision owns.
- Let an AbstractCore host write the full scene caption the model is trained on (`enhance_prompt`).

## Secondary goals

- One download of the official repository serves both engines.
- Every option either engine cannot apply is refused by name before weights load, never dropped.
- The licence (FLUX Kommunity License v1.0, gated) is visible in the catalog, `show-model` and the docs.

---

## Context / problem

FLUX.3 Image Klein is a 5.5 B parameter transformer with the language tower of Qwen3-VL-4B as text encoder (text
only) and the FLUX.2 autoencoder. Both checkpoints ship in one repository layout of about 20 GB (transformer
11.1 GB, text encoder 8.9 GB, autoencoder 0.34 GB); the text encoder and autoencoder files are identical in both.
The distilled checkpoint runs 16 steps (trained for 4 to 16) without classifier-free guidance or negative prompt;
the base checkpoint runs 50 steps with guidance 3.5 and a negative prompt. Sizes are multiples of 16 pixels.

The repositories have no `model_index.json` (their index is `modular_model_index.json`), so every snapshot check
that looked for `model_index.json` rejected them. Diffusers' own FLUX.3 pipeline depends on a prompt upsampler and
on parts of Diffusers newer than the install profiles' floor. The model is trained on long scene captions; a short
prompt sent as typed gives generic images.

---

## Constraints

- Keep `VisionManager`, the request dataclasses and the plugin facade stable; new behaviour is additive.
- Heavy imports stay lazy: importing `abstractvision` or the backend modules loads no torch, Diffusers or MLX.
- No change to the install profiles' dependency floors in this task (see proposed 035).
- No silent fallback: an engine that cannot apply an option refuses it (ADR 0007).
- Distilled or base is decided by the weights, never by the name a folder has.

---

## Research, options, and references

- **MLX-Gen**: mlx-gen 0.41.0 adds `Flux3Klein` (one instance for text-to-image and edits) with capability rows
  `flux3.text`, `flux3.edit` (one image) and `flux3.multi-reference` (2 to 10). Its PSNR against the Diffusers
  reference implementation (both bfloat16, same initial noise, 16 steps) is 43.7 dB at 512x512, 44.1 dB at
  1024x1024, 45.1 dB for a one-reference edit and 34.1 dB for a two-reference edit; the reference in bfloat16 against
  itself in float32 gives 38.8, 43.7, 49.8 and 33.2 dB on the same cases.
- **PyTorch, option A (vendor pipeline)**: Diffusers' FLUX.3 pipeline. Rejected: it couples generation to the
  prompt upsampler and to vendor pipeline code paths whose behaviour AbstractVision cannot pin.
- **PyTorch, option B (own pipeline over vendor network classes)**: AbstractVision writes prompt encoding,
  reference preparation, latent layout, the shifted schedule (shift 6.93), flow-map and classifier-free stepping,
  decoding and device placement; Diffusers supplies `Flux3Transformer2DModel` and `AutoencoderKLFlux2`, Transformers
  `Qwen3VLForConditionalGeneration` and the tokenizer.
- **Captions**: Black Forest Labs publishes a 9 B prompt upsampler (`black-forest-labs/flux-3-image-klein-pup`,
  Apache-2.0) with its system prompts. The text-to-image system prompt can run on any host language model.
- References: the two model cards and the FLUX Kommunity License v1.0 on Hugging Face; mlx-gen 0.41.0
  `src/mflux/models/flux3`; Diffusers 0.43.0 FLUX.3 sources.

---

## Decision

**Chosen approach**: option B for PyTorch (`abstractvision/backends/flux3_torch.py`), MLX-Gen's `Flux3Klein` on
Apple, a shared torch-free constants module (`flux3_defaults.py`), and `enhance_prompt` applied by the AbstractCore
plugin facade with the published text-to-image system prompt.

**Why**:
- The own pipeline needs only stable network classes, so its numerics are fixed by AbstractVision and testable with
  stand-ins; the runtime requirement is checked at load with an actionable message.
- One constants module keeps steps, guidance, grid, reference limits and schedule identical on both engines.
- The facade is the only place with a language model in reach, and it can write the caption before the image model
  is activated, so the two models are not resident for the same step.

---

## Dependencies

- **ADRs**:
  - `docs/adr/0004_thin_orchestrator_and_backend_owned_model_semantics.md`
  - `docs/adr/0005_curated_capability_registry_and_download_catalog.md`
  - `docs/adr/0007_explicit_fallback_and_degraded_mode_disclosure.md`
  - `docs/adr/0008_validation_and_evidence_based_change_reporting.md`
- **Backlog tasks**:
  - Planned: `docs/backlog/planned/030_gpu_parity_with_mlx_gen.md`
  - Proposed follow-ups: `docs/backlog/proposed/033_flux3_captions_on_every_path.md` to
    `docs/backlog/proposed/049_flux3_torch_route_on_its_declared_minimum_versions.md`

---

## Implementation plan

- Catalog entries for both checkpoints with an MLX-Gen row and a Diffusers row on the same repository, licence id
  and `license_name`, gated rows, task params (`multiple_of: 16`, step defaults, unsupported guidance and negative
  prompt on the distilled model, `reference_images` description).
- Snapshot recognition by content (`is_flux3_snapshot`, `is_diffusers_snapshot`) in the cache, inventory,
  playground and Diffusers discovery paths; a FLUX.3 snapshot is complete only with the seven parts of
  `Flux3Defaults.SNAPSHOT_FILES`, and each missing part is named.
- MLX-Gen model definitions, aliases, base-model inference before the FLUX.2 "klein" names, planner routing for every
  FLUX.3 edit, the two-step floor, refusal of guidance and of a negative prompt on the distilled model, the guidance
  floor of 1.0 on base, sizes on the 16-pixel grid (an edit of one picture at its own size excepted), refusal of
  `extra["scheduler"]` and of LoRA adapters.
- `Flux3TorchPipeline` and its wiring in the Diffusers backend: one object for both image kinds, dtype policy, a text
  encoder without the modules the prompt embedding never reads, model CPU offload one network at a time (memory modes
  `default` and `low` on CUDA), edit sizes checked rather than rounded, per-step cancellation, refusals before load.
- `PromptEnhancer` and the packaged profile, covering every name that identifies a FLUX.3 checkpoint; the facade's
  `t2i` / `t2i_batch` apply it after the bound backend has checked the request; every other facade method and every
  backend refuse it.
- Plugin binding: a bare repository id (any letter case) or catalog key that the catalog also lists for Diffusers
  binds to MLX-Gen only where the MLX-Gen runtime is installed and the repository is cached, else to Diffusers under
  the catalog's repository id.
- MLX-Gen pins raised to `>=0.41.0,<0.42.0`.

---

## Success criteria

- Both checkpoints run text-to-image and edits on MLX-Gen 0.41.0 and on the PyTorch pipeline.
- The PyTorch pipeline matches the vendor pipeline on the same initial noise within bfloat16 rounding.
- Every unsupported option is refused by name on both engines, before weights load except for two base-model cases
  refused when the run starts (a negative prompt at guidance 1.0 on both engines, a guidance below 1.0 on the
  Diffusers route; proposed 045).
- `enhance_prompt` produces a caption before the image backend is activated, and is refused everywhere else.

---

## Test plan

- `.venv/bin/python -m pytest tests/test_flux3_catalog.py tests/test_flux3_backend_binding.py tests/test_flux3_diffusers_backend.py tests/test_flux3_mlx_gen_backend.py tests/test_flux3_prompt_enhancement.py tests/test_flux3_torch_pipeline.py -q`
- `.venv/bin/python -m pytest tests/test_model_cache.py tests/test_mflux_backend.py tests/test_packaging_metadata.py tests/test_vision_model_capabilities.py -q`
- Real-weights comparisons on Apple silicon (below).

---

## Report

### Summary

AbstractVision 0.3.40 lists FLUX.3 Image Klein and FLUX.3 Image Klein Base, runs them through MLX-Gen 0.41.0 on Apple
silicon and through `Flux3TorchPipeline` in the Diffusers backend elsewhere, and offers `enhance_prompt` on the
AbstractCore plugin's `t2i` and `t2i_batch`. The PyTorch route needs `diffusers>=0.42.0` and `transformers>=4.57.0`,
checked at load; the install profiles' floors are unchanged.

### Validation

- Unit and contract tests (no weights), in six files: 162 passed, 352 subtests passed with the test plan's first
  command.
  - `tests/test_flux3_catalog.py`: catalog entries, licence fields, shared repository, download patterns.
  - `tests/test_flux3_backend_binding.py`: bare id binding with and without the MLX-Gen runtime; explicit prefixes.
  - `tests/test_flux3_diffusers_backend.py`: one object for both kinds, dtype policy, offload placement, refusals
    before load, per-step cancellation, snapshot recognition by content.
  - `tests/test_flux3_mlx_gen_backend.py`: model inference from ids, names and folders; defaults; guidance and LoRA
    refusals; one instance for text and edits; reference limits; pins.
  - `tests/test_flux3_prompt_enhancement.py`: the packaged system prompt (checked by SHA-256), the switch, the
    facade order (caption before activation), every refusal.
  - `tests/test_flux3_torch_pipeline.py`: schedule, token padding, reference preparation, canvas, guidance rules.
- PyTorch pipeline against the Diffusers vendor pipeline, Apple MPS, real weights, same initial noise (PSNR):
  float32 91.2 dB (512x512), 92.1 dB (1024x1024), 93.4 dB (one-reference edit), 89.3 dB (two-reference edit);
  bfloat16 51.8, 53.3, 53.9 and 44.8 dB; base checkpoint (50 steps, guidance 3.5) 53.3 dB. Not run on a CUDA device
  (proposed 036).
- MLX-Gen 0.41.0 on an Apple M5 Max with 128 GB and MLX 0.32.5, one process per run, wall time of the whole process
  including load, peak physical footprint from `/usr/bin/time -l` (GB of 10^9 bytes); a 114-word scene caption (a
  70-word edit caption for the edits), seed 101; distilled rows 16 steps, median of three runs made back to back; the
  base row a single run:

  | Run | Size | Wall time | Peak memory |
  |---|---|---|---|
  | distilled, bfloat16 package | 1024 x 1024 | 44 s | 32.6 GB |
  | distilled, bfloat16 package, `--low-ram` | 1024 x 1024 | 44 s | 12.6 GB |
  | distilled, 8-bit package | 1024 x 1024 | 43 s | 23.7 GB |
  | distilled, 8-bit package, `--low-ram` | 1024 x 1024 | 44 s | 8.1 GB |
  | distilled, 4-bit package | 1024 x 1024 | 45 s | 21.7 GB |
  | distilled, 4-bit package, `--low-ram` | 1024 x 1024 | 44 s | 8.0 GB |
  | distilled, bfloat16 package, edit with one 1024 x 768 reference | 1024 x 768 | 68 s | 32.2 GB |
  | distilled, 8-bit package, edit with one 1024 x 768 reference | 1024 x 768 | 66 s | 23.1 GB |
  | distilled, 4-bit package, edit with one 1024 x 768 reference | 1024 x 768 | 69 s | 20.4 GB |
  | distilled, official repository, bfloat16 | 1024 x 1024 | 40 s | 32.6 GB |
  | base, official repository, bfloat16, 50 steps, guidance 3.5 | 512 x 512 | 40 s | 27.6 GB |

  Denoising 2.2 to 2.8 s per step at 1024 x 1024 at every width in the table's distilled runs; in another, faster
  series, three runs of the official repository in bfloat16 took 23 s, 23 s and 29 s for the whole process (1.1 to
  1.5 s per step), and the base run, made right after them, 0.72 s per step at 512 x 512. Same-seed PSNR against
  the bfloat16 image over 8 text-to-image images: 8-bit package median 31.9 dB (lowest 21.3 dB), 4-bit package
  median 18.8 dB (lowest 16.6 dB); two different seeds of the bfloat16 model on one prompt are 11.1 to 13.0 dB apart.
  Each package against the official repository at the same width (`-q` at load for the quantized ones), and
  `--low-ram` against the same text-to-image run without it, identical pixels. Disk: official layout about 20 GB;
  weight files of the bfloat16 package 18.5 GB, the 8-bit package 9.9 GB, the 4-bit package (6-bit transformer,
  4-bit text encoder) 6.7 GB; the autoencoder is bfloat16 in all three.
