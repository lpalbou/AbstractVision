## Task 043: One seam for pipelines of AbstractVision's own in the Diffusers backend

**Date**: 2026-12-01  
**Status**: Proposed  
**Priority**: P2  

---

## Main goals

- Gather what differs between a vendor Diffusers pipeline and a pipeline of AbstractVision's own (today
  `Flux3TorchPipeline`) behind one declared interface, so the backend's shared code paths no longer branch on it.

## Secondary goals

- A second pipeline of our own can be added without touching the vendor paths.
- The per-request cost of resolving which pipeline class applies is paid once per configured model.

---

## Context / problem

The Diffusers backend (`src/abstractvision/backends/huggingface_diffusers.py`) runs vendor pipelines and, for FLUX.3
Image Klein, `Flux3TorchPipeline`. The difference is expressed as conditionals in the shared paths: about 40 lines
read `own_pipeline_class`, `_own_pipeline_class()` (7 call sites) or `_pipe_is_own(pipe)`. They cover request
refusals (`_refuse_what_the_own_pipeline_lacks`, `_refuse_kind_the_own_pipeline_lacks`), edit sizing
(`_check_own_pipeline_edit_size`, and a separate branch in `normalize_image_edit_request`), memory modes
(`supported_memory_modes`, read from `supports_sequential_offload`), request options (`reference_image_limit`),
cancellation granularity, the preload warm-up size, the dtype default and the float16 refusal, the weight-variant
refusal, the `model_index.json` preflight, the incomplete-snapshot report, the load call, the registration of one
object for both kinds, and the out-of-memory hint. Each new behaviour of the own pipeline adds another branch in a
shared function, and `_own_pipeline_class()` resolves the snapshot on every call: a warm edit request resolves it
three times (about 1.5 ms each).

---

## Constraints

- No change in behaviour for vendor pipelines or for FLUX.3; the tests in `tests/test_flux3_diffusers_backend.py`
  and the existing Diffusers tests pass unchanged.
- Heavy imports stay lazy (ADR 0003): resolving the class reads files only.

---

## Research, options, and references

- **Option A: a small policy object per pipeline class**, built once per configured model, that answers the questions
  the backend asks (memory modes, request options, refusals, edit size, warm-up request, dtype default, load) with
  vendor defaults for vendor pipelines. The backend calls the policy instead of branching.
- **Option B: class attributes on the own pipeline** (as `supports_sequential_offload` and `reference_image_limit`
  already are), with the backend reading them through one helper. Fewer moving parts, but the refusals and the load
  path stay as branches.
- **Option C: leave the seam as it is** until a second own pipeline exists.
- Memoising the resolved class per configured model is independent of the option chosen.

---

## Decision

Not decided.

---

## Dependencies

- **ADRs**: `docs/adr/0004_thin_orchestrator_and_backend_owned_model_semantics.md`
- **Backlog tasks**: Completed: `docs/backlog/completed/032_flux3_image_klein_on_mlx_gen_and_torch_with_enhance_prompt.md`;
  Proposed: `docs/backlog/proposed/044_flux3_names_and_defaults_in_one_place.md`

---

## Implementation plan

- Per option: introduce the policy (A) or the attribute helper (B); move each branch behind it one at a time, with the
  test suite run after each move; memoise the resolved class per configured model and snapshot.

---

## Success criteria

- No shared code path of the backend tests for the own pipeline directly; the FLUX.3 and vendor tests pass unchanged.

---

## Test plan

- `.venv/bin/python -m pytest tests/test_flux3_diffusers_backend.py tests/test_flux3_torch_pipeline.py -q` and the
  whole suite.
