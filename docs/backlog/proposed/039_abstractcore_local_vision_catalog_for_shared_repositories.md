## Task 039: AbstractCore's local vision catalog and FLUX.3 snapshots

**Date**: 2026-11-30  
**Status**: Proposed  
**Priority**: P2  

---

## Main goals

- AbstractCore lists a cached FLUX.3 snapshot under the engine the host can run.

## Secondary goals

- One rule for recognising a torch snapshot, shared with AbstractVision.

---

## Context / problem

AbstractCore's local vision catalog recognises a cached torch snapshot by `model_index.json`; FLUX.3 has none (its
index is `modular_model_index.json`) and is recognised in AbstractVision by its `transformer/config.json`
(`Flux3Transformer2DModel`), and counted complete only when it holds the seven parts of
`Flux3Defaults.SNAPSHOT_FILES`. The catalog also lists any cached repository of an MLX download row as an MLX-Gen model
without checking that the host can run MLX-Gen. For FLUX.3, whose two engine rows share one repository, an NVIDIA host
lists the snapshot under MLX-Gen. Generation by model id is unaffected.

---

## Constraints

- The change is in AbstractCore; AbstractVision already exposes `is_diffusers_snapshot` and `is_flux3_snapshot`.

---

## Research, options, and references

- **Option A: AbstractCore calls AbstractVision's snapshot tests** and filters MLX rows by the host's runtime.
- **Option B: AbstractCore reimplements the tests.** Duplicates the rule.

---

## Decision

Not decided. Both fixes belong to one AbstractCore change.

---

## Dependencies

- **Backlog tasks**: Completed: `docs/backlog/completed/032_flux3_image_klein_on_mlx_gen_and_torch_with_enhance_prompt.md`; Proposed: `docs/backlog/proposed/040_bare_repository_id_over_abstractcore_http.md`

---

## Implementation plan

- AbstractCore: use the shared snapshot test; list MLX rows only where MLX-Gen can run.

---

## Success criteria

- On an NVIDIA host, a cached FLUX.3 snapshot is listed once, under Diffusers; on Apple silicon with MLX-Gen, under
  both engines or under MLX-Gen as AbstractCore's policy says.

---

## Test plan

- AbstractCore catalog tests with a stub FLUX.3 snapshot on each host kind.
