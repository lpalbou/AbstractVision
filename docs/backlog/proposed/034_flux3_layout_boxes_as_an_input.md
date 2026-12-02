## Task 034: Layout boxes as an input for FLUX.3

**Date**: 2026-11-30  
**Status**: Proposed  
**Priority**: P2  

---

## Main goals

- Let a caller place elements on the canvas without writing the layout table by hand.

## Secondary goals

- Keep the caption the single input the model reads.

---

## Context / problem

FLUX.3 Image Klein takes layout as text in the caption: elements tagged `<id>` in the prose, followed by a JSON list
`[{"id": ..., "bbox": [top, left, bottom, right], "desc": ...}]` on a 0 to 1000 grid. It works today when the caller
writes that text. There is no typed option, so a caller has to know the format and the grid.

---

## Constraints

- The model reads text only; a boxes option is a way to write caption text, not a new conditioning input.
- Consistent with `enhance_prompt`: boxes and the caption writer must not contradict each other.

---

## Research, options, and references

- **Option A: a `boxes` option on the plugin facade**, next to the caption writer: a list of
  `{"id", "bbox", "desc"}` validated (grid 0 to 1000, `top < bottom`, `left < right`) and appended to the caption
  as the JSON table; with `enhance_prompt`, the boxes are given to the caption writer so the prose tags each id.
- **Option B: a typed request field** on `ImageGenerationRequest` serialised by every backend. Rejected direction:
  it puts caption writing into backends.
- **Option C: documentation only** (the current state).
- References: the FLUX.3 Image Klein model card (layout section).

---

## Decision

Not decided. Option A depends on the caption-writer work in 033.

---

## Dependencies

- **Backlog tasks**: Completed: `docs/backlog/completed/032_flux3_image_klein_on_mlx_gen_and_torch_with_enhance_prompt.md`; Proposed: `docs/backlog/proposed/033_flux3_captions_on_every_path.md`

---

## Implementation plan

- Validate and serialise boxes in the facade; pass them to the caption writer when `enhance_prompt` is set.

---

## Success criteria

- A request with boxes produces a caption that carries the table and the tags; invalid boxes are refused with
  `field="boxes"`.

---

## Test plan

- Facade unit tests for validation and serialisation; one real-weights image per engine at 512x512 to check placement.
