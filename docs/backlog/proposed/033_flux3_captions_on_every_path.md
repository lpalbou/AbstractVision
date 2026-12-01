## Task 033: Captions for FLUX.3 on every path (HTTP, edits, default, the published upsampler)

**Date**: 2026-11-30  
**Status**: Proposed  
**Priority**: P1  

---

## Main goals

- A FLUX.3 Image Klein request gets a full scene caption wherever a language model is available, not only through
  the AbstractCore plugin facade in-process.

## Secondary goals

- The caption model and the image model are never resident at the same time.
- The cost of a caption (one language-model call) is visible to the caller.

---

## Context / problem

FLUX.3 Image Klein is trained on full scene captions; a short prompt gives generic images, and the model card advises
against using the model without an upsampler. In 0.3.40, `enhance_prompt=True` on the plugin's `t2i` / `t2i_batch`
asks the AbstractCore host's text service for the caption before the image backend is activated, with the
text-to-image system prompt Black Forest Labs publishes (temperature 0, up to 3584 output tokens). Three gaps remain:

- (a) **HTTP.** AbstractCore's HTTP image endpoints build AbstractVision backends directly, with no language model
  behind a vision request. Every backend refuses `enhance_prompt`, so over HTTP the option is refused.
- (b) **Edits.** The caption of an edit has to see the source and reference images. AbstractCore's host text service
  takes text only (its `generate_text` sends no media), so `i2i` / `i2i_batch` refuse the option.
- (c) **Default and model.** Whether enhancement is on by default for FLUX.3 when a host model exists, and whether
  Black Forest Labs' own 9 B upsampler (`black-forest-labs/flux-3-image-klein-pup`, Apache-2.0, 18.8 GB in bfloat16)
  is declared as a model AbstractCore can load.

Memory: today an earlier resident image model is released only when the next backend is activated, which happens
after the caption call. With a local caption model, both could be resident during that call.

---

## Constraints

- Backends stay caption-free (ADR 0004): the caption is written by the host, above the backend.
- No silent change of the user's prompt: enhancement is explicit unless the owner decides a default, and the typed
  prompt stays recorded (`original_prompt`).
- One heavy model resident at a time on a single machine.

---

## Research, options, and references

- **Option A: caption route on AbstractCore's server.** The server calls its text model before it submits the vision
  job, then frees it (or the vision model) before the other loads. An AbstractCore change, with the sequencing of the
  two models defined there.
- **Option B: media on the host text service.** Add an images argument to `generate_text` and require a
  vision-capable host model; the facade then captions edits with the images attached, with a system prompt for
  edits.
- **Option C: default on for FLUX.3 when a host model exists.** Each image request then costs one language-model call
  of up to 3584 output tokens; a caller opts out with `enhance_prompt=False`.
- **Option D: declare the published upsampler as a loadable model.** 18.8 GB in bfloat16; it would be the caption
  writer on hosts with no other language model, and needs the release-before-load sequencing above.
- References: model card of `black-forest-labs/flux-3-image-klein`; `system_prompts.json` of
  `black-forest-labs/flux-3-image-klein-pup`; AbstractCore `capabilities/host.py`.

---

## Decision

Not decided. Each option is independent; A and B are AbstractCore changes, C and D are product choices.

---

## Dependencies

- **ADRs**: `docs/adr/0004_thin_orchestrator_and_backend_owned_model_semantics.md`,
  `docs/adr/0007_explicit_fallback_and_degraded_mode_disclosure.md`
- **Backlog tasks**: Completed: `docs/backlog/completed/032_flux3_image_klein_on_mlx_gen_and_torch_with_enhance_prompt.md`; Proposed: `docs/backlog/proposed/034_flux3_layout_boxes_as_an_input.md`

---

## Implementation plan

- Per chosen option: the AbstractCore change (A, B), the facade switch default (C), or a catalog/declaration for the
  upsampler (D).
- In every case: release a resident image model before the caption call when the caption model is local.

---

## Success criteria

- The chosen paths produce a caption before the image model loads, and refuse with `field="enhance_prompt"` where
  no caption writer exists.
- Peak memory of a captioned run on one machine stays at the larger of the two models, not their sum.

---

## Test plan

- Facade tests with a stub text service (as in `tests/test_flux3_prompt_enhancement.py`), extended to the chosen
  paths; an AbstractCore server test for option A.
