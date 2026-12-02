## Task 038: FLUX.3 Video through the Black Forest Labs API

**Date**: 2026-11-30  
**Status**: Proposed  
**Priority**: P2  

---

## Main goals

- Decide whether to offer FLUX.3 Video, which is available only through Black Forest Labs' API.

## Secondary goals

- Reuse the soundtrack request fields and result shape that MiniMax-H3 already defines.

---

## Context / problem

FLUX.3 Video (clips with a synchronized audio track, MP4) and FLUX.3 Image (full) are not part of the open release;
they are served by Black Forest Labs' API only. AbstractVision has no backend for that API.

---

## Constraints

- An API key in an environment variable; paid calls; nothing runs without explicit configuration (ADR 0006).

---

## Research, options, and references

- **Option A: a remote backend for the BFL API** on the video output, declaring the soundtrack on its route as
  MiniMax-H3 does, with the existing `soundscape` / `music` / `generate_audio` request fields and
  `GeneratedAsset.audio` in results; jobs polled and cancellable.
- **Option B: no support**; document that FLUX.3 Video is API-only.

---

## Decision

Not decided (the choice turns on cost and key handling).

---

## Dependencies

- **ADRs**: `docs/adr/0006_operator_control_configuration_precedence_and_explicit_network_use.md`
- **Backlog tasks**: Completed: `docs/backlog/completed/032_flux3_image_klein_on_mlx_gen_and_torch_with_enhance_prompt.md`

---

## Implementation plan

- Option A: backend, catalog entry with a remote row, request mapping, job polling, tests against a recorded fixture.

---

## Success criteria

- A text-to-video request returns an MP4 with its audio track and the same metadata shape as MiniMax-H3.

---

## Test plan

- Recorded-fixture tests; one paid call per release, recorded.
