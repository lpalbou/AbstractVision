## Task 049: Run the FLUX.3 torch route on its declared minimum versions

**Date**: 2026-12-01  
**Status**: Proposed  
**Priority**: P1  

---

## Main goals

- The minimum versions the FLUX.3 torch route declares, `diffusers>=0.42.0` and `transformers>=4.57.0`, are versions
  it has been run on, or the declaration is raised to versions it has.

## Secondary goals

- The text-encoder trim is confirmed on every Transformers layout in the declared range.

---

## Context / problem

`Flux3TorchPipeline.require_runtime` accepts Diffusers 0.42.0 and Transformers 4.57.0 and later: it checks that the
classes `Flux3Transformer2DModel`, `AutoencoderKLFlux2` and `Qwen3VLForConditionalGeneration` exist, and its error
names those floors and the upgrade command. The real-weights validation against the Diffusers reference pipeline used
Diffusers 0.43.0, and the unit tests of the pipeline ran with Diffusers 0.43.0 and Transformers 5.24.1. Neither
floor has been run.

The text encoder is trimmed at load (`_drop_unread_modules`: the vision tower and the language layers past the last
hidden state the prompt embedding reads, about 1.3 GiB). The trim reads `text_encoder.model.visual` and
`text_encoder.model.language_model.layers`, a layout checked in Transformers 5.8.1 and 5.24.1 only. On another layout
the encoder is left whole: the run still works, without the memory saving. The tokenizer is read from the snapshot's
`text_encoder/` folder, also checked on those versions only.

---

## Constraints

- No real-weights runs without the owner's go-ahead (about 20 GB per checkpoint).
- The install profiles' floors are a separate decision (proposed 035).

---

## Research, options, and references

- **Option A: run the pipeline tests and one real-weights comparison** in an environment pinned to
  `diffusers==0.42.0` and `transformers==4.57.*`; check the trim's attributes there.
- **Option B: raise the declared minimums** to 0.43.0 and the lowest Transformers that was run.
- **Option C: both**: run the floors, and raise them if anything differs.

---

## Decision

Not decided.

---

## Dependencies

- **ADRs**: `docs/adr/0008_validation_and_evidence_based_change_reporting.md`
- **Backlog tasks**: Completed: `docs/backlog/completed/032_flux3_image_klein_on_mlx_gen_and_torch_with_enhance_prompt.md`;
  Proposed: `docs/backlog/proposed/035_torch_dependency_floors_for_flux3.md`,
  `docs/backlog/proposed/036_flux3_torch_route_validation_on_cuda.md`

---

## Implementation plan

- Build the pinned environment; run `tests/test_flux3_torch_pipeline.py` and `tests/test_flux3_diffusers_backend.py`;
  run one comparison against the reference pipeline on the same initial noise; record the versions with the result;
  update the floors and the docs that state them if they change.

---

## Success criteria

- The declared minimum versions are versions with a recorded run, and the trim is active on them.

---

## Test plan

- The two test files above in the pinned environment; one real-weights comparison (PSNR) at 512x512 in bfloat16.
