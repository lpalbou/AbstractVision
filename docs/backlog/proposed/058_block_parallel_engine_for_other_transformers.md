## Task 058: The two-card block engine for other transformers

**Date**: 2026-12-09  
**Status**: Proposed  
**Priority**: P1  

---

## Main goals

- One engine that runs every block of a transformer on two CUDA cards at once, with a short description of the
  block per model, so that a model whose step is a single evaluation gets close to twice the speed from a second
  card.

## Secondary goals

- The engine's parts that are not about MiniMax-H3 (the host scheduler, the row transfers, blocks as runs of
  bytes, visiting blocks) in a module of their own, used by every pipeline that streams blocks.

---

## Context / problem

`backends/minimax_h3_parallel.py` runs each MiniMax-H3 block on two cards at once: the cards split the attention
heads for the attention and the rows for everything else, and the result is equal bit for bit to one card's
(1.7 times as fast per step at 19,400 rows, 1.9 times at 37,900). Nothing in the method is specific to MiniMax-H3:
linear layers, norms and feed-forwards are independent per row, self-attention is independent per head, and
cross-attention to a text sequence is independent per row.

The other pipelines use a second card differently:

- Wan 2.2 with classifier-free guidance runs its two evaluations of a step on one card each. A guidance-free run
  (the 4-step Lightning adapters, guidance 1.0) has one evaluation per step and leaves the second card idle.
- Guidance-distilled image models (FLUX.2 klein, Z-Image Turbo, ERNIE Image Turbo) have one evaluation per step;
  two cards generate two images at once or hold the text encoder apart from the transformer.

---

## Constraints

- The result must stay equal to one card's.
- The gain depends on the sequence length: per block and direction, about 9 KB per row cross between the cards
  through host memory (12.7 GiB/s per card measured). At a few thousand rows (a 1024x1024 image is 4,096 rows) the
  fixed costs per block (weight rebuilds, launches) weigh more than at 20,000 rows.
- Windows (WDDM): dependencies between the cards are settled on the host.

---

## Research, options, and references

- **Option A: describe a block to the engine.** A block is a sequence of row-wise stages and attention stages; the
  engine splits rows for the first kind and heads for self-attention, and inserts the two exchanges. MiniMax-H3's
  block becomes one description; Wan's (self-attention, cross-attention to the text, feed-forward, a modulation per
  block) another.
- **Option B: one hand-written chain per model**, sharing only the scheduler, the transfers and the weight
  streaming. Less abstraction, more code per model.
- References:
  - `src/abstractvision/backends/minimax_h3_parallel.py`
  - `docs/backlog/completed/056_two_cards_for_one_minimax_h3_clip.md` (measurements behind the design)

---

## Decision

**Chosen approach**: not decided. Start with the Wan 2.2 block in a guidance-free run (the case with an idle card
today) and measure the gain at 32,760 rows before generalising.

**Why**:
- It is the model with the longest sequences after MiniMax-H3, so the case where the method pays most.

---

## Dependencies

- **Backlog tasks**:
  - Completed: `docs/backlog/completed/056_two_cards_for_one_minimax_h3_clip.md`

---

## Implementation plan

- Move the scheduler, `_send`, `_load`, `BlockLayout` and `fill_block` to a module without MiniMax-H3 names.
- Write the Wan block's chain; compare its hidden state with the one-card block's on real weights.
- Measure a guidance-free T2V-A14B step on one card and on two.
- Decide between options A and B from what the second model needed.

---

## Success criteria

- A guidance-free Wan 2.2 step on two cards takes measurably less than on one, with an equal result.

---

## Test plan

- Miniature models on the processor: the two-device hidden state against the one-device one.
- Real weights on two cards: hidden states after the blocks, and step times.
