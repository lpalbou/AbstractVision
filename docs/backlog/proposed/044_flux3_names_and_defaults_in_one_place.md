## Task 044: FLUX.3 names and defaults in one place

**Date**: 2026-12-01  
**Status**: Proposed  
**Priority**: P2  

---

## Main goals

- Every FLUX.3 Image Klein name, alias and default is defined once and read from there by the catalog checks, the
  download presets, the MLX-Gen model table, the binding rule and the caption profile.

## Secondary goals

- The torch-free constants module lives where the modules that are not backends can import it.

---

## Context / problem

`Flux3Defaults` (`src/abstractvision/backends/flux3_defaults.py`) holds the two checkpoints (key, repository id,
steps, guidance), the snapshot parts, the recipe constants and the names that identify a checkpoint. Other copies
of the same facts live elsewhere:

- `backends/mflux.py` `_KNOWN_MODEL_ALIASES` lists `flux3-klein`, `flux-3-image-klein` and their `-base` forms again;
- `model_downloads.py` gives the two Diffusers presets their own key, repository id and aliases
  (`flux3-image-klein`, the repository id, `flux-3-image-klein`), without `flux3-klein`; a bare `flux3-klein` through
  the AbstractCore plugin is therefore not treated as a repository both engines serve, while MLX-Gen and the caption
  profile accept it;
- `assets/vision_model_capabilities.json` states the steps and guidance defaults again (16, 50, 3.5);
- `assets/prompt_enhancement_profiles.json` lists the two repository ids again;
- the CLI help of `--mflux-base-model` spells the two keys.

`Flux3Defaults` sits under `backends/`, yet `model_cache.py`, `model_inventory.py` and `prompt_enhancement.py`,
which are not backends, import it from there (`from .backends.flux3_defaults import Flux3Defaults`).

---

## Constraints

- Importing `abstractvision` stays free of torch, Diffusers and MLX (ADR 0003).
- The catalog JSON stays the published source of defaults (ADR 0005); code that repeats a value either reads it from
  the catalog or is checked against it by a test.

---

## Research, options, and references

- **Option A: move the module to the package root** (`abstractvision/flux3_defaults.py` or a `models/` package) and
  derive the alias tables and download preset aliases from it; keep the catalog JSON as is, with a test that its
  defaults equal the module's.
- **Option B: derive the module's defaults from the catalog** at import time; the alias tables still come from the
  module.
- **Option C: tests only**: keep the copies and add a test that they agree.

---

## Decision

Not decided.

---

## Dependencies

- **ADRs**: `docs/adr/0003_lightweight_base_package_and_explicit_runtime_extras.md`,
  `docs/adr/0005_curated_capability_registry_and_download_catalog.md`
- **Backlog tasks**: Completed: `docs/backlog/completed/032_flux3_image_klein_on_mlx_gen_and_torch_with_enhance_prompt.md`;
  Proposed: `docs/backlog/proposed/043_own_pipeline_seam_in_the_diffusers_backend.md`

---

## Implementation plan

- Move the module and update its importers (`model_cache.py`, `model_inventory.py`, `prompt_enhancement.py`,
  `backends/mflux.py`, `backends/flux3_torch.py`, `backends/huggingface_diffusers.py`); build the alias entries from
  `Flux3Defaults`; add the agreement test with the catalog.

---

## Success criteria

- One definition of each FLUX.3 name and default; every accepted name binds, resolves and gets the caption profile
  the same way.

---

## Test plan

- `tests/test_flux3_catalog.py`, `tests/test_flux3_backend_binding.py`, `tests/test_flux3_mlx_gen_backend.py`,
  `tests/test_flux3_prompt_enhancement.py`, plus a name-by-name agreement test.
