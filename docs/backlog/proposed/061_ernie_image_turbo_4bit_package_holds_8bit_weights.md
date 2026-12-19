## Task 061: The ERNIE-Image Turbo 4-bit package holds the 8-bit weights

**Date**: 2026-12-09  
**Status**: Proposed  
**Priority**: P2  

---

## Main goals

- `AbstractFramework/ernie-image-turbo-4bit` holds weights at the width its name says, or the name is no longer
  offered.

## Secondary goals

- A check at packaging or catalog time that a package's stored width matches its name.

---

## Context / problem

Read on 2026-12-09 from the Hugging Face repository (file list and the header of its weight files):

- `AbstractFramework/ernie-image-turbo-4bit` and `AbstractFramework/ernie-image-turbo-8bit` are both 12.363 GB.
- All 7 large files have the same content hash in the two repositories.
- The metadata of the 4-bit repository's `transformer/0.safetensors` and `text_encoder/0.safetensors` says
  `quantization_level: 8` (`mflux_version: 0.18.5`).
- Its README is titled `ernie-image-turbo-8bit` and describes an 8-bit checkpoint.

So a user who asks for the 4-bit package (`--bits 4`, or the package id) downloads and runs the 8-bit weights: no
harm to the image, and none of the memory or disk saving the name promises. The catalog lists the package as a
4-bit download of ERNIE-Image Turbo.

---

## Constraints

- The packages are written by MLX-Gen's packaging and published under the AbstractFramework organization;
  AbstractVision's catalog names them.
- A published repository may already be in users' caches.

---

## Research, options, and references

- **Option A: republish the 4-bit repository** with weights packed at the mixed 4-bit policy MLX-Gen uses for
  the other `-4bit` packages.
- **Option B: withdraw the 4-bit entry** from the catalog until a 4-bit package exists, and say so in its README.
- **A width check.** `backends/packed_weights.TensorStore.stored_bits` reads the width a package was written at;
  the catalog tests could compare it with the `bits` of each catalog row for the packages that are not gated.
- References:
  - <https://huggingface.co/AbstractFramework/ernie-image-turbo-4bit>
  - <https://huggingface.co/AbstractFramework/ernie-image-turbo-8bit>
  - `src/abstractvision/assets/vision_model_capabilities.json`

---

## Decision

**Chosen approach**: not decided (republishing is the owner's action on Hugging Face).

**Why**:
- Both options are small; which one depends on whether a 4-bit ERNIE-Image Turbo package is wanted.

---

## Dependencies

- **ADRs**:
  - `docs/adr/0005_curated_capability_registry_and_download_catalog.md`

---

## Implementation plan

- Decide between republishing and withdrawing.
- If republished: write the package with MLX-Gen, compare an image with the 8-bit package, upload, check the
  header metadata.
- Add the width check for the packages the catalog lists.

---

## Success criteria

- The header of every weight file of `AbstractFramework/ernie-image-turbo-4bit` reports the width the catalog
  row states, or the catalog has no 4-bit row for the model.

---

## Test plan

- Read the `__metadata__` of the repository's weight files with a range request and compare with the catalog.
- `python -m unittest tests.test_download_catalog`
