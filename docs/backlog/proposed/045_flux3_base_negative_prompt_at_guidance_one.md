## Task 045: FLUX.3 base with a negative prompt at guidance 1.0, refused before the load

**Date**: 2026-12-01  
**Status**: Proposed  
**Priority**: P2  

---

## Main goals

- A FLUX.3 Image Klein Base request with a negative prompt and `guidance_scale=1.0` is refused before any weight
  loads, as the other FLUX.3 refusals are.

## Secondary goals

- The same answer, with the same `field`, on both engines.
- On the Diffusers route, a base-model `guidance_scale` below 1.0 is also refused before the load (MLX-Gen already
  refuses it in normalisation; the torch pipeline refuses it when the call starts).

---

## Context / problem

At `guidance_scale=1.0` the base checkpoint runs the conditional prediction alone, so a negative prompt has no effect.
Both engines refuse the combination, but only when the run starts, after the model has loaded:

- MLX-Gen: the backend passes the request on, and the engine refuses it after the load ("A negative prompt needs
  guidance other than 1.0").
- Diffusers backend: `Flux3TorchPipeline._resolve_guidance` refuses it at the start of the call
  (`field="negative_prompt"`), after the pipeline has loaded.

A caller learns of the mistake only after loading about 20 GB of weights. Every other FLUX.3 refusal (guidance on the
distilled model, guidance below 1.0 on base for MLX-Gen, sizes, reference count, and on the Diffusers backend an
adapter file it cannot take when the snapshot is on disk) happens before the load.

---

## Constraints

- ADR 0007: refuse by name, never drop the negative prompt silently.
- The rule lives in one place for both engines.

---

## Research, options, and references

- **Option A: one more request rule**, applied in normalisation on both engines: base model, negative prompt set,
  resolved guidance equal to 1.0 → `CapabilityNotSupportedError(field="negative_prompt")`; and, on the Diffusers
  route, the guidance floor read from the request before the load.
- **Option B: accept the late refusal** and document it (the current state).

---

## Decision

Not decided.

---

## Dependencies

- **ADRs**: `docs/adr/0007_explicit_fallback_and_degraded_mode_disclosure.md`
- **Backlog tasks**: Completed: `docs/backlog/completed/032_flux3_image_klein_on_mlx_gen_and_torch_with_enhance_prompt.md`;
  Proposed: `docs/backlog/proposed/043_own_pipeline_seam_in_the_diffusers_backend.md`

---

## Implementation plan

- Option A: add the rule to `_FamilyRequestRules` for `flux3` in `backends/mflux.py` and to
  `_refuse_what_the_own_pipeline_lacks` in the Diffusers backend; keep the pipeline's own check.

---

## Success criteria

- The request is refused in normalisation on both engines, with no weight read.

---

## Test plan

- Stand-in tests in `tests/test_flux3_mlx_gen_backend.py` and `tests/test_flux3_diffusers_backend.py` asserting the
  refusal happens before the load.
