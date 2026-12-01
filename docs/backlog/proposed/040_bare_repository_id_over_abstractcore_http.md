## Task 040: A bare repository id over AbstractCore's HTTP server

**Date**: 2026-11-30  
**Status**: Proposed  
**Priority**: P2  

---

## Main goals

- A bare `black-forest-labs/flux-3-image-klein` sent to AbstractCore's HTTP server runs on the engine the host
  prefers, as it does through the in-process plugin.

## Secondary goals

- One binding rule for repository ids across the plugin and the server.

---

## Context / problem

Through the in-process plugin, a bare repository id the catalog also lists for Diffusers (in any letter case, or
for FLUX.3 the catalog key) binds to MLX-Gen where the MLX-Gen runtime is installed and the repository is cached, and
to the Diffusers backend under the catalog's repository id otherwise. AbstractCore's
HTTP server sends a bare Hugging Face id to the torch backend on every platform, so on a Mac the server needs
`mlx-gen/black-forest-labs/flux-3-image-klein`. Until MLX packages with their own repository exist (MLX-Gen's
proposed published packages for FLUX.3), the id is shared by both engines.

---

## Constraints

- The change is in AbstractCore's routing; explicit prefixes keep winning.

---

## Research, options, and references

- **Option A: the server uses the plugin's binding** for bare ids.
- **Option B: published MLX packages** (`AbstractFramework/flux-3-image-klein-8bit`, measured 9.2 GB on disk, 24.8 GB
  peak at 1024x1024, pixel-identical to `-q 8` at load) give MLX-Gen its own id, which the server already routes.
- **Option C: document the prefix** (the current state).

---

## Decision

Not decided.

---

## Dependencies

- **Backlog tasks**: Completed: `docs/backlog/completed/032_flux3_image_klein_on_mlx_gen_and_torch_with_enhance_prompt.md`; Proposed:
  `docs/backlog/proposed/039_abstractcore_local_vision_catalog_for_shared_repositories.md`

---

## Implementation plan

- Option A: AbstractCore routing change and its tests; Option B: package publication in MLX-Gen, catalog rows here.

---

## Success criteria

- On a Mac with MLX-Gen, the bare id over HTTP runs MLX-Gen; on an NVIDIA host it runs Diffusers.

---

## Test plan

- AbstractCore server routing tests with both runtimes stubbed.
