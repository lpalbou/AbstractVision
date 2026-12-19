## Task 056: Use two cards to shorten one MiniMax-H3 clip

**Date**: 2026-12-09  
**Status**: Completed  
**Priority**: P0  

---

## Main goals

- A MiniMax-H3 clip that is measurably shorter on two CUDA cards than on one, with the same result for the same
  weights, prompt and seed.

## Secondary goals

- A video decode that uses both cards.
- Page-locked host memory that is counted as what is really locked.
- The same block streaming for a single card.

---

## Context / problem

The MiniMax-H3 pipeline (`backends/minimax_h3_torch.py`) placed consecutive transformer blocks on each card and
moved the hidden state across once per step. The model evaluates its 50 blocks one after another, so the cards took
turns. Measured with the 8-bit package, 124 frames, 8 steps, on two GeForce RTX 5070 Ti (16 GB each):

| Canvas | One card, per step | Two cards in turn, per step | One card, clip | Two cards in turn, clip |
| --- | ---: | ---: | ---: | ---: |
| 960x544 | 16.5 s | 16.0 s | 150 s | 150 s |
| 1344x768 | 40.4 s | 39.6 s | 358 s | 358 s |

The second card saved the cost of the visiting blocks (2 to 3% of a step) and nothing else.

---

## Constraints

- The clip must not change: a placement decides where a value is computed, not what is computed.
- 16 GB per card; a card within about 0.5 GiB of full slows down several times over.
- The Turbo schedules are guidance-distilled: a step is one transformer evaluation, so there is no second
  evaluation to run on the other card (the Wan 2.2 pipeline uses that for its two guidance evaluations).
- Windows (WDDM): no peer-to-peer copies between cards; a CUDA stream told to wait for an event of another stream
  is released late.

---

## Research, options, and references

One block at 19,584 rows (960x544) on one card: the q/k/v projections 49 ms, per-head norm and rotary embedding
12 ms, attention 114 ms, output projection 16 ms, feed-forward 105 ms, modulation 7 ms; 303 ms in all. At 37,910
rows (1344x768): 91, 24, 407, 30, 190 and 13 ms; 761 ms in all.

Measured on the two cards with random packed weights of the real shapes, per block:

| Variant | 19,584 rows | 37,910 rows |
| --- | ---: | ---: |
| One card | 307 ms | 775 ms |
| **Heads split, dependencies settled on the host** | **169 ms (1.81x)** | **404 ms (1.92x)** |
| Heads split, dependencies as `stream.wait_event` on the cards | 180 ms | 422 to 431 ms |
| Rows split (keys and values computed on both cards) | 189 ms | not run |
| Heads split, direct card-to-card copies | 215 to 218 ms | 494 ms |

- **Option A: split the rows of a block over the cards.** Each card computes keys and values for all rows and
  attends for its half of the queries. One exchange per block (5,376 bytes per row each way), a third of the
  q/k/v work done twice.
- **Option B: split the attention heads (chosen).** Each card computes q, k and v for half of the 56 heads over all
  rows and attends for those heads; the halves are joined for the output projection, and each card runs the
  feed-forward on half of the rows. Two exchanges per block (8,960 bytes per row each way), no repeated work.
- **Copies.** Page-locked host memory to a card: 12.7 GiB/s per card, 23 GiB/s to both at once; card to host
  9.8 GiB/s; card to card directly 6.6 to 7.1 GiB/s one way and 3.5 each when both directions run; through
  page-locked memory in 16 MiB chunks 9.2 GiB/s one way and 7.0 each both ways. A copy on a side stream does not
  slow the matrix products or the attention of the card.
- **Threads.** Two threads enqueueing the two cards are slower than one (191.5 against 179.7 ms per block), and a
  new thread's first cuDNN attention call costs 70 to 180 ms.
- **Visiting blocks.** With every block visiting both cards a block costs 184 ms against 170 ms with every block
  resident; a block fetched from the other card costs more than one fetched from page-locked memory.
- **Page-locked memory.** PyTorch rounds every page-locked request up to a power of two and keeps freed blocks
  locked: one request per tensor locked 1.25 to 1.98 times what the tensors held.
- References:
  - `docs/video-on-nvidia.md` (measured clip times and the placement)
  - `src/abstractvision/backends/minimax_h3_parallel.py`

---

## Decision

**Chosen approach**: Option B, scheduled from Python: each card's chain of blocks and every transfer is a generator
that yields the CUDA event or flag it needs next, and one loop resumes it when that has happened. A block's tensors
are one run of bytes, resident on a card or copied from page-locked host memory into a spare buffer on a stream of
its own. Page-locked memory comes from a slab allocator (`packed_weights.PageLocked`).

**Why**:
- It is the fastest measured variant and computes every row and head with the operations of the one-card block,
  so the result is equal bit for bit.
- Settling dependencies on the host avoids the late release of waiting streams under WDDM.

---

## Dependencies

- **Backlog tasks**:
  - Completed: `docs/backlog/completed/055_minimax_h3_and_wan_on_nvidia_cards.md`

---

## Implementation plan

- `minimax_h3_parallel.py`: block layout as bytes, the two-card chain, transfers, visiting blocks, placement.
- `H3Transformer`: the parallel placement beside the sequence one; `MiniMaxH3TorchPipeline(placement=...)`.
- `decode_on_devices`: the tiles of a decode on both cards.
- `PageLocked`: slabs of power-of-two size, pieces handed out as views, exact accounting.
- The one-card path through the same engine (a visiting block arrives on a side stream).

---

## Success criteria

- A 960x544 Turbo clip on two cards takes measurably less time than 150 s, and the same seed gives the same clip
  as on one card.

---

## Test plan

- `python -m unittest tests.test_minimax_h3_torch tests.test_packed_weights`
- A clip per canvas on one card and on two, with the timings of `docs/video-on-nvidia.md`.

---

## Report

### Summary

With two CUDA cards every MiniMax-H3 transformer block runs on both at once (`minimax_h3_parallel.py`), the video
decode shares its tiles between the cards, and one card runs through the same engine with visiting blocks arriving
on a side stream. 8-bit package, 124 frames, 8 steps, model loaded, same prompt, two GeForce RTX 5070 Ti:

| Canvas | One card before | One card | Two cards in turn (before) | Two cards, every block on both |
| --- | ---: | ---: | ---: | ---: |
| 960x544, clip | 150 s | 138 s | 150 s | 79 s |
| 960x544, step / video decode | 16.5 / 16.3 s | 15.1 / 16.5 s | 16.0 / 20.0 s | 8.5 / 10.3 s |
| 1344x768, clip | 358 s | 342 s | 358 s | 181 s |
| 1344x768, step / video decode | 40.4 / 30.9 s | 38.6 / 30.6 s | 39.6 / 37.4 s | 20.2 / 17.2 s |

What it took beyond the split itself:

- Dependencies between the cards are settled on the host (`event.query()`), not with `stream.wait_event`.
- A piece of rows is announced only when the pieces before it have arrived; a reused transfer buffer is cut to
  the current sequence length.
- The streams of a card are created once: PyTorch hands them out from a pool of 32 per device.
- Page-locked memory comes from `PageLocked` slabs: with one request per tensor, 16 GiB counted were 27 GiB
  locked.
- Blocks on no card wait in page-locked host memory; blocks on one card get a host copy while less than a quarter
  of the host memory is locked, and are fetched from that card otherwise.
- The decoder takes a clip's tiles in batches (eight on the card that holds it, four on the card that borrows a
  copy), each card on a thread of its own: a call costs a fixed launch time on one of the cards, a tile 154 ms on
  either. The first card keeps 7.5 GiB free between steps for the copy; a card that runs out of memory hands its
  tiles back.
- A visiting block's copy starts when the hidden rows crossing at the block boundary have arrived: copied at the
  same time, the two share the link to the card (0.3 s per step at 960x544).
- A placement is made for 2,048 rows more than the request, so another prompt or a first frame does not place the
  blocks again.

### Validation

- Real weights, same prompt and seed: the frames and the soundtrack of the two-card clip are identical to the
  one-card clip at 960x544 and at 1344x768; the hidden state after the 50 blocks and both velocities are equal bit
  for bit at steps 0 and 1 (also with unequal chunk counts and the scheduling loop held up 80 ms every 150 ms).
- Real weights, 2 steps, frames and soundtrack compared exactly with a two-card run that places the blocks one
  device after the other: two cards, one card through the engine, one card without it, `memory_mode="low"`, a
  first frame at 1344x768 (39,875 rows: 21.8 s per step against 44.4 s), and a page-locked limit of 2 GiB (34
  blocks in ordinary memory: equal result, 5 s per step slower).
- Real weights, failure paths on one pipeline: an exception inside a block in the middle of a step, then a clip;
  a cancellation after the first step, then a clip; unload. The clips equal the reference; after unload only the
  loader's staging buffer stays page-locked.
- Real weights: a larger canvas and back on one pipeline, a prompt of another length, two pipelines one after
  the other in one process.
- Not run: two pipelines alive in one process (each brings its own host copies of the blocks).
- `PageLocked.used_bytes` against `torch.cuda.host_memory_stats()` through placements, a second placement in one
  process and evaluations: equal within 64 MiB.
- `python -m unittest tests.test_minimax_h3_torch tests.test_packed_weights`: 52 tests, OK (two devices at once
  with every placement of the blocks, packages at 8 and 4/6 bits with an adapter, one device, the decode on
  several devices).
