## Task 042: Release order: MLX-Gen 0.41.0 before AbstractVision 0.3.40

**Date**: 2026-11-30  
**Status**: Proposed  
**Priority**: P1  

---

## Main goals

- Publish the packages in the order their pins require, so every published install resolves.

## Secondary goals

- Installer users receive AbstractVision 0.3.40 through the root release that pins it.

---

## Context / problem

AbstractVision 0.3.40 requires `mlx-gen>=0.41.0,<0.42.0` in every extra that installs MLX-Gen. An AbstractVision
release published before mlx-gen 0.41.0 is on PyPI cannot be installed with those extras. The one-line installer
installs a default AbstractVision version (`AVIS_PIN_DEFAULT` in `scripts/install.sh`, `$AvisPinDefault` in
`scripts/install.ps1`), which a test keeps equal to the package version; installer users of the AbstractFramework
distribution receive a new AbstractVision through a root release, which pins AbstractVision exactly.

---

## Constraints

- One package fully released and visible on its registry before the next.

---

## Research, options, and references

- **Order**: mlx-gen 0.41.0, then AbstractVision 0.3.40 (installer default pin at 0.3.40), then the root
  distribution that pins AbstractVision 0.3.40.

---

## Decision

Not decided (release timing is an owner choice).

---

## Dependencies

- **Backlog tasks**: Completed: `docs/backlog/completed/032_flux3_image_klein_on_mlx_gen_and_torch_with_enhance_prompt.md`

---

## Implementation plan

- Release mlx-gen 0.41.0; check PyPI; release AbstractVision 0.3.40; check PyPI; raise the root distribution's pin.

---

## Success criteria

- `pip install "abstractvision[mlx-gen]==0.3.40"` resolves on macOS; the one-line installer installs 0.3.40.

---

## Test plan

- `tests/test_install_scripts.py` (default pin equals the package version); a clean-environment install of the
  `apple` profile after each release.
