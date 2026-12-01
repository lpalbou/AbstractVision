## Task 037: FLUX.3 on NVIDIA cards under about 16 GB

**Date**: 2026-11-30  
**Status**: Proposed  
**Priority**: P2  

---

## Main goals

- Decide how FLUX.3 Image Klein runs on cards that cannot hold its transformer plus activations.

## Secondary goals

- Keep the refusal explicit where no placement fits.

---

## Context / problem

With one network on the GPU at a time (model CPU offload), the peak is the transformer (11.1 GB in bfloat16) plus
activations. Cards under about 16 GB cannot run it that way. The pipeline has no sequential CPU offload: the backend
lists no `memory_mode="lowest"` for it on CUDA, refuses one on a request, and runs a process-wide `lowest` as `low`. The publisher ships FP8 and NVFP4 single-file variants under `variants/`, which
need the vendor's quantization configuration and recent GPUs; AbstractVision's download does not fetch them.

---

## Constraints

- No silent quality change: a quantized variant is a distinct, named choice.
- Download patterns stay explicit (ADR 0005, ADR 0006).

---

## Research, options, and references

- **Option A: sequential offload in the own pipeline** (stream transformer blocks to the GPU); much less GPU memory,
  slower per step.
- **Option B: the FP8 / NVFP4 variants** as catalog rows with their own download patterns and loader, limited to the
  GPUs that support them.
- **Option C: leave it** and document the floor.

---

## Decision

Not decided; depends on 036 for the measured peaks.

---

## Dependencies

- **ADRs**: `docs/adr/0005_curated_capability_registry_and_download_catalog.md`,
  `docs/adr/0006_operator_control_configuration_precedence_and_explicit_network_use.md`
- **Backlog tasks**: Completed: `docs/backlog/completed/032_flux3_image_klein_on_mlx_gen_and_torch_with_enhance_prompt.md`; Proposed: `docs/backlog/proposed/036_flux3_torch_route_validation_on_cuda.md`

---

## Implementation plan

- Per option: block streaming in `Flux3TorchPipeline` (A), or catalog rows and a loader for the variants (B).

---

## Success criteria

- A documented, measured way to run FLUX.3 on a 12 GB or 16 GB card, or a documented floor.

---

## Test plan

- Stand-in placement tests; one real-weights run per option on the target card.
