## Task 048: The playground recognises the `mlx-gen/` prefix of its own rows

**Date**: 2026-12-01  
**Status**: Proposed  
**Priority**: P2  

---

## Main goals

- A playground load id of the form `mlx-gen/<repo>` runs on the MLX-Gen backend wherever the playground parses it.

## Secondary goals

- The playground accepts the same prefixes as the AbstractCore plugin.

---

## Context / problem

The playground builds the load ids of its MLX-Gen model rows as `mlx-gen/<repo>`
(`src/abstractvision/playground_server.py`, for example `load_id = f"mlx-gen/{preset.repo_id}"`), and its own message
tells users to write `mlx-gen/<exact-huggingface-repo>`. Its prefix parser `_known_prefix` lists `mflux` but not
`mlx-gen` (nor `mlxgen` or `m-flux`), so `normalize_model_id_for_backend("mlx-gen/black-forest-labs/flux-3-image-klein")`
returns the Diffusers backend with the whole prefixed string as the model id. The AbstractCore plugin accepts
`mlx-gen/`, `mflux/` and the other MLX-Gen spellings. With FLUX.3, whose repository is served by both engines, the
prefix is the way to choose MLX-Gen.

---

## Constraints

- Existing `mflux/` load ids keep working.

---

## Research, options, and references

- **Option A: add the MLX-Gen spellings to `_known_prefix`** and map them to the MLX-Gen backend in
  `normalize_model_id_for_backend`.
- **Option B: share one prefix table** between the playground and the plugin (`_MLX_GEN_BACKEND_ALIASES`).

---

## Decision

Not decided.

---

## Dependencies

- **Backlog tasks**: Completed: `docs/backlog/completed/032_flux3_image_klein_on_mlx_gen_and_torch_with_enhance_prompt.md`;
  Proposed: `docs/backlog/proposed/040_bare_repository_id_over_abstractcore_http.md`

---

## Implementation plan

- Option A or B in `playground_server.py`; a test for each MLX-Gen spelling.

---

## Success criteria

- `normalize_model_id_for_backend` returns the MLX-Gen backend for `mlx-gen/`, `mlxgen/`, `m-flux/` and `mflux/` ids,
  with the repository id after the prefix.

---

## Test plan

- Playground unit tests for the prefix table and one row of each engine for FLUX.3.
