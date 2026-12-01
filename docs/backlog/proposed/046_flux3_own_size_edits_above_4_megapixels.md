## Task 046: FLUX.3 own-size edits of sources above 4 megapixels on MLX-Gen

**Date**: 2026-12-01  
**Status**: Proposed  
**Priority**: P2  

---

## Main goals

- An MLX-Gen FLUX.3 edit that asks for an off-grid size is answered before the load, whatever the size of the source
  picture.

## Secondary goals

- The same rule on both engines.

---

## Context / problem

An edit of one picture may run at that picture's own size, on or off the 16-pixel grid: the engine pads the picture
to the grid and crops the result back to it. The MLX-Gen backend lets such a size through by comparing it with the
picture's displayed size (`_refuse_sizes_off_the_grid`, `_oriented_picture_size`). For a source above 4 megapixels or
wider than 4096 pixels, the engine first downscales the picture and compares the request with the downscaled size,
so an off-grid size equal to the original size passes the backend and is refused by the engine after the load.

The Diffusers backend computes the size the pipeline keeps (`Flux3References.prepare`, which applies the same
downscale) and refuses the original off-grid size before the load. The documentation states the exception for
pictures of at most 4 megapixels and 4096 pixels a side.

---

## Constraints

- The engine's resize rule belongs to the engine; a copy in the backend must stay equal to it.

---

## Research, options, and references

- **Option A: reproduce the engine's single-reference fit in the MLX-Gen backend** (the same arithmetic as
  `Flux3References._keep_whole` in the torch pipeline, which follows Diffusers' FLUX.3 image processor), shared
  from one helper with the torch route.
- **Option B: ask MLX-Gen for the size it would run** (an engine helper, if mlx-gen exposes one).
- **Option C: keep the late refusal** for sources above 4 megapixels; it is documented.

---

## Decision

Not decided.

---

## Dependencies

- **Backlog tasks**: Completed: `docs/backlog/completed/032_flux3_image_klein_on_mlx_gen_and_torch_with_enhance_prompt.md`;
  Proposed: `docs/backlog/proposed/044_flux3_names_and_defaults_in_one_place.md`

---

## Implementation plan

- Option A: move the single-reference fit to a torch-free helper next to `Flux3Defaults`, use it in both backends,
  and test it against the torch pipeline's preparation.

---

## Success criteria

- A 5-megapixel source with an off-grid size equal to its original size is refused before the load on MLX-Gen; its
  downscaled size is accepted.

---

## Test plan

- Backend tests with synthetic pictures at 4 and 5 megapixels and at 4096 and 4112 pixels wide.
