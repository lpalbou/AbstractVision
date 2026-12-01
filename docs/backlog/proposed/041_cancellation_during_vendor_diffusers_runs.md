## Task 041: Cancellation during a run on vendor Diffusers pipelines

**Date**: 2026-11-30  
**Status**: Proposed  
**Priority**: P2  

---

## Main goals

- `cancel_event` stops a Diffusers run between denoising steps on vendor pipelines, as it does on FLUX.3.

## Secondary goals

- `get_capabilities().cancellation` reports `"step"` wherever the backend honours it.

---

## Context / problem

The Diffusers backend checks `cancel_event` before a run. On FLUX.3 Image Klein (its own pipeline) it also passes the
event to the step callback, which stops the run after the current step (`cancellation == "step"`). On every vendor
pipeline the event is not passed to the step callback, so a run in progress is not stopped (`cancellation ==
"start"`); a host has to wait for the run to finish.

---

## Constraints

- A raise from a vendor pipeline's `callback_on_step_end` must leave the pipeline reusable (offload hooks, fused
  adapters, internal state such as `_interrupt`).

---

## Research, options, and references

- **Option A: pass the event to every pipeline that takes `callback_on_step_end`** and raise from the wrapper, as for
  FLUX.3; release the pipeline after a cancelled run when its state cannot be trusted.
- **Option B: set the vendor pipeline's `_interrupt` flag** where it has one, which ends its loop without an
  exception, then raise `GenerationCancelledError` after the call.
- **Option C: keep `"start"`** and document it.

---

## Decision

Not decided.

---

## Dependencies

- **Backlog tasks**: Completed: `docs/backlog/completed/032_flux3_image_klein_on_mlx_gen_and_torch_with_enhance_prompt.md`

---

## Implementation plan

- Per option, in `_pipe_call` / `_inject_progress_kwargs`; per-family checks on the vendor pipelines in the catalog.

---

## Success criteria

- A set event stops a vendor run within one step; the next request on the same backend runs normally.

---

## Test plan

- Stand-in pipeline tests for each callback style; one real run per family on MPS or CUDA.
