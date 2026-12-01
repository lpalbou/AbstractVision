## Task 047: Row-based LoRA refusal for the Bonsai and FIBO text-to-image routes

**Date**: 2026-12-01  
**Status**: Proposed  
**Priority**: P2  

---

## Main goals

- Decide whether an MLX-Gen text-to-image request with LoRA adapters is refused, before anything loads, on every
  model whose engine row says the route takes none.

## Secondary goals

- One LoRA rule for text-to-image and edits, read from MLX-Gen's capability rows.

---

## Context / problem

The MLX-Gen backend refuses LoRA adapters (the request's, or the defaults configured with
`ABSTRACTVISION_MLX_GEN_LORA_PATHS`) with `field="lora_adapters"` when the text-to-image row says
`supports_lora: false` (`_refuse_lora_adapters_the_row_lacks`). It applies the check only to the families the
planner routes (`mlx_gen_routes.PLANNED_IMAGE_TO_IMAGE_FAMILIES`: FLUX.2, FLUX.3, Z-Image, Qwen-Image). MLX-Gen's
rows also say `supports_lora: false` for the Bonsai and FIBO text-to-image routes, and those families keep passing
adapters to the engine, as in 0.3.39. Extending the refusal changes what a Bonsai or FIBO request with adapters does
(an error instead of the engine's own handling).

---

## Constraints

- ADR 0007: an option the route cannot apply is refused by name, not dropped.
- A behaviour change for existing families is listed under Changed in the release notes.

---

## Research, options, and references

- **Option A: apply the row check to every MLX-Gen family with capability rows**, text-to-image and edits.
- **Option B: keep the planned families only** and document that Bonsai and FIBO pass adapters to the engine.
- Before choosing: record what mlx-gen does today with an adapter on a Bonsai and a FIBO text route (applied,
  ignored, or an error after the load).

---

## Decision

Not decided.

---

## Dependencies

- **ADRs**: `docs/adr/0007_explicit_fallback_and_degraded_mode_disclosure.md`
- **Backlog tasks**: Completed: `docs/backlog/completed/025_shared_lora_request_contract_for_mlx_gen_and_diffusers.md`,
  `docs/backlog/completed/032_flux3_image_klein_on_mlx_gen_and_torch_with_enhance_prompt.md`

---

## Implementation plan

- Option A: drop the family filter in `_refuse_lora_adapters_the_row_lacks`; update the LoRA troubleshooting entry and
  the changelog.

---

## Success criteria

- The rule the code applies matches the rows `describe_routes()` publishes for every family.

---

## Test plan

- Stand-in route rows for Bonsai and FIBO in `tests/test_mflux_backend.py`, with and without configured adapters.
