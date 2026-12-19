## Task 059: The AbstractFramework 8-bit packages as the default on NVIDIA hosts

**Date**: 2026-12-09  
**Status**: Completed  
**Priority**: P1  

---

## Main goals

- Decide what a plain model name (`flux2-klein-4b`, `z-image-turbo`, `ernie-image-turbo`) selects on a CUDA host
  once the Diffusers backend runs the AbstractFramework 8-bit packages.

## Secondary goals

- The same decision for the processor profile, where the packages run slowly.

---

## Context / problem

The Diffusers backend runs FLUX.2 [klein] 4B, Z-Image Turbo, ERNIE-Image Turbo and SeedVR2 3B from the
AbstractFramework 8-bit packages (`docs/images-on-nvidia.md`). They are reached by their package id only. What a
plain name selects on a CUDA host (`abstractvision download <name> --dry-run`):

| Name | Without `--provider` | With `--provider diffusers` |
|---|---|---|
| `flux2-klein-4b` | `leejet/FLUX.2-klein-4B-GGUF` (stable-diffusion.cpp) | `black-forest-labs/FLUX.2-klein-4B` (official, 16-bit, 23.7 GB) |
| `z-image-turbo` | `unsloth/Z-Image-Turbo-GGUF` (stable-diffusion.cpp) | `Tongyi-MAI/Z-Image-Turbo` (official, 32.9 GB) |
| `ernie-image-turbo` | `baidu/ERNIE-Image-Turbo` (official, 31.7 GB) | `baidu/ERNIE-Image-Turbo` |
| `seedvr2-3b` | `AbstractFramework/seedvr2-3b-8bit` (listed for MLX-Gen) | refused: no Diffusers row |

So the default on a CUDA host is a third party's GGUF quantization through stable-diffusion.cpp for two of the
models, where an 8-bit package of AbstractFramework's own now runs faster on the same card (FLUX.2 [klein] 4B:
2.9 s per 1024x1024 image with the model loaded).

---

## Constraints

- `tests/test_download_selection_compat.py` pins what every name selected in 0.3.36 on the `cpu` and `cuda`
  profiles; `tests/test_model_downloads.py::test_auto_scope_on_cuda_leaves_out_unloadable_fp8` expects
  stable-diffusion.cpp for FLUX.2 [klein] 4B on CUDA.
- The curation policy of the catalog is ADR 0005.

---

## Research, options, and references

- **Option A: Diffusers rows for the packages, `recommended: true`** (as the Wan 2.2 and MiniMax-H3 entries have).
  The package preference then selects `AbstractFramework/flux.2-klein-4b-8bit` and
  `AbstractFramework/z-image-turbo-8bit` for the plain names and for the official repository ids, with and without
  `--provider diffusers`, on the `cuda` and `cpu` profiles. The two pinned tests change with it.
- **Option B: rows without `recommended`**, so that `--provider diffusers --bits 8` reaches the packages by name
  and the default stays.
- **Option C: no rows** (the state of 0.3.41): the packages are reached by their ids.
- References:
  - `docs/adr/0005_curated_capability_registry_and_download_catalog.md`
  - `src/abstractvision/model_downloads.py` (`_from_packages`)

---

## Decision

**Chosen approach**: Option A on NVIDIA (CUDA) hosts only, decided by the owner on 2026-12-09: "first use our
models when published". The rows carry `"profiles": ["cuda"]`, so the processor profile keeps its selection.

**Why**:
- It matches the rule that 8 bits from AbstractFramework's own packages is the default.
- The packages run on the processor too slowly to be a default there.

---

## Dependencies

- **ADRs**:
  - `docs/adr/0005_curated_capability_registry_and_download_catalog.md`

---

## Implementation plan

- Add the rows; update the two pinned tests and the capability registry docs.
- Decide the `cpu` profile separately.
- Add `image_upscale` to the Diffusers row of SeedVR2 so that `abstractvision upscale` needs no `--provider`.

---

## Success criteria

- `abstractvision t2i "a prompt"` on a CUDA host with nothing configured names the package it will run and runs
  it from 8-bit weights of AbstractFramework's own.

---

## Test plan

- `python -m unittest tests.test_download_selection_compat tests.test_model_downloads tests.test_download_catalog`

---

## Report

### Summary

On a CUDA host `flux2-klein-4b`, `z-image-turbo` and `ernie-image-turbo` (and their official repository ids with
`download`) select the AbstractFramework 8-bit packages; `t2i` with no model runs
`AbstractFramework/flux.2-klein-4b-8bit` on the Diffusers backend; `upscale` with no provider runs
`AbstractFramework/seedvr2-3b-8bit` there. A catalog download row may list `profiles`
(`VisionModelDownloadSpec.profiles`, the filter in `find_model_preset`); `default_local_provider("cuda")` is
`diffusers`. `--bits 4` selects the `-4bit` packages of FLUX.2 [klein] 4B and Z-Image Turbo; ERNIE-Image Turbo has
no 4-bit row (task 061), and the gated 9B packages and SeedVR2 7B have none.

Left as it was: an official repository named by its id with `t2i` or with `download --provider diffusers` is that
repository; the short aliases of the GGUF presets (`klein-4b`, `zimage-turbo`) select the GGUF; Z-Image
`image_to_image` stays routed to MLX-Gen in the catalog.

### Validation

- On two GeForce RTX 5070 Ti through the command line: `download flux2-klein-4b --dry-run` selects the package;
  `t2i --model flux2-klein-4b`, `t2i` with no model, `t2i --model z-image-turbo` and `upscale --image` with no
  provider run the packages and exit 0.
- `tests/test_download_selection_compat.py` pins the new CUDA selection (`CHANGED_ON_CUDA_IN_0_3_41`,
  `TestOurPackagesFirstOnNvidia`) and the unchanged processor and Apple silicon selections;
  `tests/test_model_downloads.py` and `tests/test_cli_local_default_unit.py` pin the new CUDA default.
- 2026-12-17, before the release: on a CUDA host the image packages are shared repositories (listed for MLX-Gen
  and, on that profile, for Diffusers), so a package id binds to Diffusers there without the MLX-Gen runtime.
  `tests/test_flux3_backend_binding.py` names the host profile each test describes and pins the CUDA answer
  (`test_on_an_nvidia_host_an_image_package_is_a_shared_repository`,
  `test_an_image_package_is_a_shared_repository_on_an_nvidia_host_only`). The playground listed a package row
  under the official repository's id, which hid the official snapshot's row on a CUDA host: a Diffusers row is
  now listed under the repository it downloads (`playground_server.list_models`,
  `test_a_package_and_the_official_snapshot_are_listed_as_rows_of_their_own`). Both test files pass on this
  host with the cards visible and with `CUDA_VISIBLE_DEVICES=""`.
