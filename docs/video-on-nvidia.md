# Video on NVIDIA cards

AbstractVision generates video on NVIDIA cards through the Diffusers backend (`--provider diffusers`),
on two PyTorch pipelines of its own:

- **MiniMax-H3**: a 24 fps clip with a synchronized 32 kHz stereo soundtrack, from text or from a first frame.
- **Wan 2.2**: TI2V-5B (text and first frame), T2V-A14B (text) and I2V-A14B (first frame); silent clips.

Both read the packages MLX-Gen reads on Apple silicon (`AbstractFramework/minimax-h3-8bit`,
`AbstractFramework/wan2.2-...-diffusers-8bit` and their siblings), so one download serves both hosts.
This page explains how a 59-billion-parameter model is held on 16 GB cards, how two cards work on
one clip at the same time, and what was measured on one card, on two, and on Apple silicon. For the
request fields, configuration names and refusals see
[Backends](reference/backends.md#minimax-h3-a-pipeline-of-abstractvisions-own); for the first
commands see [Getting started](getting-started.md).

## Quick start

```sh
pip install "abstractvision[gpu]"   # with a CUDA build of PyTorch; the one-line installer picks it

# MiniMax-H3: the 8-bit package (gated: accept the licence on its page, then `hf auth login`)
# and the adapter of the 8-step 960x544 schedule.
abstractvision download AbstractFramework/minimax-h3-8bit --provider diffusers \
  --base-model minimax-h3-turbo-544p

abstractvision t2v --provider diffusers --model AbstractFramework/minimax-h3-8bit \
  --base-model minimax-h3-turbo-544p --seed 42 \
  --soundscape "Soft crunch of paws in dry snow, a faint wind." \
  --music "Sparse piano, slow tempo." \
  "A red fox trots through fresh powder snow in a birch forest at dawn."

# Wan 2.2 TI2V-5B, 8-bit package.
abstractvision download AbstractFramework/wan2.2-ti2v-5b-diffusers-8bit --provider diffusers
abstractvision t2v --provider diffusers --model AbstractFramework/wan2.2-ti2v-5b-diffusers-8bit \
  "a red fox walking through a snowy forest, cinematic"
```

`--model` also takes a local folder. The default device (`auto`) uses every visible card;
`--diffusers-device cuda:0` runs on one.

## Measured: MiniMax-H3

One clip of 124 frames (5.2 s at 24 fps) with its soundtrack, 8 steps, from the 8-bit package, in
`default` memory mode, with the model loaded and the prompt already encoded. The NVIDIA host has
two GeForce RTX 5070 Ti (16 GB each), an Intel Core i7-5960X, 64 GB of memory and Windows 10, with
PyTorch 2.14 (CUDA 13.0) and the package on an NVMe drive. The Apple column gives the figures
MLX-Gen publishes for the same package and schedules on an Apple M5 Max with 128 GB
([MLX-Gen, MiniMax-H3](https://github.com/lpalbou/mlx-gen/blob/main/docs/minimax-h3.md)).

| Canvas (schedule) | Apple M5 Max (MLX-Gen) | One RTX 5070 Ti | Two RTX 5070 Ti |
| --- | ---: | ---: | ---: |
| 960x544 (`minimax-h3-turbo-544p`), clip | 887 to 1096 s | 138 s | **79 s** |
| 960x544, one denoising step | | 15.1 s | **8.5 s** |
| 1344x768 (`minimax-h3-turbo`), clip | 2860 s | 342 s | **181 s** |
| 1344x768, one denoising step | 330 to 360 s | 38.6 s | **20.2 s** |

Two cards give the clip one card gives: for the same weights, prompt and seed the frames and the
soundtrack are identical, bit for bit.

### 960x544 (`minimax-h3-turbo-544p`)

| | One RTX 5070 Ti | Two RTX 5070 Ti |
| --- | ---: | ---: |
| Clip, model loaded, same prompt | 138 s | 79 s |
| First clip of a process | 208 s | 138 to 158 s |
| Denoising, 8 steps | 121 s | 68 s |
| Video decode | 16.5 s | 10.2 s |
| Blocks that stay on the cards | 7 | 15 and 5 |
| Page-locked host memory | 20.5 GiB | 17 GiB |
| Peak GPU memory | 11.6 GiB | 11.3 and 10.1 GiB |

### 1344x768 (`minimax-h3-turbo`)

| | One RTX 5070 Ti | Two RTX 5070 Ti |
| --- | ---: | ---: |
| Clip, model loaded, same prompt | 342 s | 181 s |
| First clip of a process | 404 s | 244 s |
| Denoising, 8 steps | 309 s | 162 s |
| Video decode | 30.6 s | 17.2 s |
| Blocks that stay on the cards | 1 | 14 and 0 |
| Page-locked host memory | 23.5 GiB | 18 GiB |
| Peak GPU memory | 11.1 GiB | 11.0 and 9.7 GiB |

### Clip length

MiniMax-H3 generates 5 to 15 seconds (124 to 345 frames). The same host, two cards, 960x544, 8 steps, from a
first frame (`image_to_video`), with the model loaded and the prompt already encoded; the times include
writing the MP4:

| Clip | Frames | Packed rows | One denoising step | Clip | Video decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5.2 s | 124 | 20,356 | 9.0 s | 87 s | 10.3 s |
| 10.1 s | 243 | 38,602 | 20.9 s | 193 s | 19.3 s |
| 14.4 s | 345 | 54,248 | 37.9 s | 338 s | 27.0 s |

- **A step grows faster than the clip.** Attention runs over every packed row, so a clip 2.8 times as long
  takes 4.2 times as long per step.
- **The longest clip fits the same cards.** At 14.4 s each card peaks at 9.3 to 9.9 GiB; 10 blocks stay on
  the first card and the others visit from 20 GiB of page-locked host memory.
- **The blocks are placed for the longest clip a pipeline has run.** A longer clip places them again, which
  reads them from the drive once more (about 50 s from a SATA SSD). A shorter clip runs in the placement it
  finds, at the same speed: 9.0 s per step at 5.2 s whether 19 blocks stay on the cards or 10. A process
  that makes clips of several lengths saves the second placement by starting with its longest clip, or by
  calling `MiniMaxH3TorchPipeline.load_transformer(rows)` with that clip's packed rows (the `packed_rows` of
  a clip's metadata) before the first one.

### Where the time of a first clip goes

960x544, two cards, 138 s in all (with the conditioner in the system's file cache; 158 s when it
is read from the drive):

| Phase | Seconds | Paid |
| --- | ---: | --- |
| Encode the prompt (read the conditioner through a card) | 13.4 | Per new prompt |
| Load the transformer blocks | 22.9 | Once per process |
| Compute the AdaLN tables | 14.1 | Once per schedule |
| Denoise, 8 steps | 69.0 | Per clip |
| Load the video decoder | 4.1 | Once per process |
| Decode the video | 10.7 | Per clip |
| Decode the soundtrack | 2.2 | Per clip |
| Write the MP4 | 1.5 | Per clip |

### What the figures mean for a setup

- **One 16 GB card runs every schedule.** It is 6 to 8 times as fast as the Apple figures above.
- **A second card of the same kind nearly halves a clip**: 1.74 times as fast at 960x544 and
  1.88 times at 1344x768, where attention over the longer sequence is a larger share of the work.
  A denoising step alone is 1.8 and 1.9 times as fast.
- **Keep the process alive between clips.** A loaded pipeline saves 55 to 75 s per clip; the same
  prompt with another seed also skips the encode.

The timings cover the 8-bit package and the two Turbo schedules on that Windows host, with clips of
5.2 s at both canvases and of 10.1 s and 14.4 s at 960x544. The other widths, the 50-step base schedule,
longer clips at 1344x768 and Linux hosts run the same code and were not timed.

## What you need

| | MiniMax-H3, 8-bit package |
| --- | --- |
| GPU | One CUDA card with 16 GB. A second card of the same size nearly halves the time of a clip. |
| Host memory | Measured with 64 GB. Up to three eighths of the host memory are page-locked for the blocks that wait off the cards (17 to 23.5 GiB in the runs below). |
| Disk | 69 GB for the package and 1.3 GB per Turbo adapter. An NVMe drive shortens the first clip of a process (see [Storage](#storage)). |
| Software | `torch` with CUDA, `diffusers>=0.40.0`, `transformers`, `accelerate` (the `gpu` and `diffusers` extras install them, with an `ffmpeg` for the MP4). |

The 8-bit package is the recommended one. `AbstractFramework/minimax-h3-4bit` (a 4-bit conditioner
and a 6-bit transformer) is smaller on disk and in host memory; `AbstractFramework/minimax-h3-bf16`
and the released `MiniMaxAI/MiniMax-H3` snapshot hold the 16-bit weights and need about twice the
disk and host memory of the 8-bit package.

## How MiniMax-H3 fits on a 16 GB card

The model is larger than the cards, so each part waits where it costs least and is on a card only
while it is used.

| Part | Size, 8-bit / 16-bit | Used | Where it waits |
| --- | --- | --- | --- |
| Conditioner (the 50 Qwen3-VL layers the model reads) | 24 / 48 GiB | Once per prompt | In the weight files; one layer is on a card at a time |
| AdaLN projections (one per block) | 13 / 24 GiB | Once per schedule | In the weight files; their output for the whole schedule is computed in one pass and kept |
| Transformer blocks (50) with the Turbo adapter | 20 / 39 GiB | At every step | On the cards while there is room; the others in page-locked host memory, each copied to a card for its call |
| Video decoder and audio autoencoder | 4.5 + 0.6 GiB | At the decode | On the last card, in room kept for them |

- **Nothing is read from disk during the steps.** A block that does not stay on a card is one run
  of bytes in page-locked host memory. It is copied into a spare buffer of the card on a stream of
  its own while the card computes the block before it, so the copy is not in the block's way.
- **Packed weights stay packed.** An 8-bit layer holds one byte per weight on the card; its weight
  is rebuilt for the length of each call.
- **A new prompt reads the conditioner again** (24 GiB at 8-bit, from the system's file cache when
  it is still there, else from the drive); the same prompt is served from a small cache of encoded
  prompts.
- **Page-locked memory is counted exactly.** It is taken as a few large allocations that tensors
  are views of, up to three eighths of the host memory, and given back when the pipeline unloads.

### Memory modes

| `memory_mode` | What it does |
| --- | --- |
| `default` | Blocks stay on the cards within a budget that leaves room for a step and for the decoders; the others visit from page-locked memory. Everything stays loaded between clips. |
| `low` | The transformer is freed before the decode and the decoders after it. The next clip loads them again. |
| `lowest` | As `low`, and every block is read from the weight files for each call, on one card after the other. |

## How two cards work on one clip

A transformer evaluation is 50 blocks, one after another, over one packed sequence of text, audio
and video rows. Placed on one card after the other, two cards take turns and a clip takes as long
as on one. With two CUDA cards the pipeline therefore runs **every block on both cards at once**:
each card keeps the whole sequence and owns half of its rows and half of the attention heads.

```mermaid
flowchart LR
    subgraph c0["Card 0: first half of the rows, heads 0 to 27"]
        a0["q/k/v for its heads<br/>(all rows)"] --> b0["attention of its heads"]
        b0 --> d0["join the heads,<br/>output projection,<br/>feed-forward (own rows)"]
    end
    subgraph c1["Card 1: second half of the rows, heads 28 to 55"]
        a1["q/k/v for its heads<br/>(all rows)"] --> b1["attention of its heads"]
        b1 --> d1["join the heads,<br/>output projection,<br/>feed-forward (own rows)"]
    end
    b0 -- "attention rows of card 1" --> d1
    b1 -- "attention rows of card 0" --> d0
    d0 -- "new hidden rows" --> a1
    d1 -- "new hidden rows" --> a0
    host[("Page-locked host memory:<br/>blocks that do not stay,<br/>one copy for both cards")] -.-> c0
    host -.-> c1
```

- **What crosses between the cards.** Per block and direction, the attention output of half of the
  heads for the other card's rows, then the card's new hidden rows: 8,960 bytes per packed row
  (335 MiB per block both ways at 960x544). The rows travel through page-locked host memory in
  16 MiB chunks, on streams beside the ones that compute.
- **The same numbers.** Every row and every head is computed by the operations the one-card block
  uses, on one of the cards: the hidden state after the 50 blocks is equal bit for bit, and so is
  the clip.
- **The video decode uses both cards too.** The tiles of a clip are independent and go through the
  decoder several at a time; the card without the decoder borrows a copy of it for the length of
  the decode and takes half of the tiles. If that card runs out of memory, the other one finishes
  the decode alone.
- **Selection.** Two CUDA devices select this placement (`MiniMaxH3TorchPipeline(placement="auto")`);
  `placement="sequence"` places consecutive blocks on one device after the other, which is also what
  more than two devices, the processor and `memory_mode="lowest"` run. The clip's metadata reports
  `transformer_placement` (`parallel`, `single` or `sequence`), `transformer_blocks_per_device` and
  `decode_devices`.

## Storage

The first clip of a process reads about 57 GiB once (conditioner, blocks, projections, decoders).

| Package on | Added to the first clip of a process |
| --- | ---: |
| NVMe SSD | 55 to 75 s |
| SATA SSD | about 165 s |

A new prompt reads the conditioner again (24 GiB at 8 bits): 11 s when the system's file cache
still holds it, which takes about 24 GiB of free host memory beside the pipeline, and 19 to 22 s
from the NVMe drive when it does not.

## Wan 2.2

The three Wan 2.2 models run from their `AbstractFramework/wan2.2-...-diffusers-8bit` and `-bf16`
packages or from the official `Wan-AI/Wan2.2-...-Diffusers` snapshots, with the defaults MLX-Gen
gives the same models. The UMT5 text encoder is streamed layer by layer, as the MiniMax-H3
conditioner is. Wan 2.2 runs with classifier-free guidance, so a step is two evaluations of the
transformer: with two cards, each card runs one of them at the same time.

Each card holds its own copy of the transformer while it fits; blocks that do not fit visit both
cards from one page-locked host copy, on a stream beside the one that computes, as the MiniMax-H3
blocks do. That is how the A14B models, whose experts are 14 GiB each at 8 bits, use two 16 GB
cards.

### Measured: Wan 2.2

Wan 2.2 from the 8-bit packages at each model's default canvas, frames and steps (832x480; TI2V-5B:
121 frames, 50 steps; A14B models: 81 frames, 40 steps), with guidance (two evaluations per step),
on the host described above; the A14B packages were on the NVMe drive, the TI2V-5B package on a
SATA SSD.

| Model | Cards | Seconds per step | Clip, model loaded | First clip of a process | Placement | Blocks resident per card | Page-locked host memory | Peak GPU memory per card |
| --- | --- | ---: | ---: | ---: | --- | --- | ---: | ---: |
| TI2V-5B | two | 2.36 | 149 s | 200 s | one copy per card | 30 of 30 | 4.9 GiB (the decode card's blocks, kept between clips) | 6.2 GiB steps, 7.5 GiB decode |
| TI2V-5B | one | 4.57 | 259 s | 304 s | one card | 30 of 30 | 4.9 GiB (the blocks that made room for the decode, kept between clips) | 6.2 GiB steps, 7.5 GiB decode |
| T2V-A14B | two | 20.4 | 850 s, computed from 8 measured steps | 880 s, computed from 8 measured steps | one copy per card, blocks that do not fit visit from one host copy | 14 to 15 of 40 (low-noise expert 13 to 14) | 9.0 to 9.4 GiB per expert, up to 18.4 GiB while the next expert is read ahead | 10.1 GiB steps (3.4 GiB or more free at the end of every step), 6.3 GiB decode |
| T2V-A14B | one | 40.5 | 1650 s, computed from 8 measured steps | 1670 s, computed from 8 measured steps | one card, blocks visit | 14 of 40 (low-noise expert 13) | 9.0 to 9.4 GiB per expert, up to 18.4 GiB while the next expert is read ahead | 9.7 GiB steps (3.6 GiB free at the end of every step), 5.9 GiB decode |
| I2V-A14B | two | 20.4 | 855 s, computed from 8 measured steps | 885 s, computed from 8 measured steps | as T2V-A14B | as T2V-A14B | as T2V-A14B | as T2V-A14B |
| I2V-A14B | one | 40.4 | 1655 s, computed from 8 measured steps | 1680 s, computed from 8 measured steps | one card, blocks visit | as T2V-A14B | as T2V-A14B | as T2V-A14B |

What two cards do for each model:

- **TI2V-5B**: each card holds the whole transformer (5.2 GiB at 8 bits) and runs one of the two
  evaluations of a step, so a step takes 2.36 s against 4.57 s on one card (1.9 times as fast).
- **T2V-A14B**: an expert (14.4 GiB at 8 bits) does not fit whole on a 16 GB card; each card holds 13 to 15
  of its 40 blocks and receives the others from one page-locked host copy while it computes, so the two
  evaluations of a step still run at the same time: 20.4 s per step against 40.4 s on one card (2.0 times as fast).
  Spreading the blocks over the two cards in order instead (the split placement) takes 30.6 s per step.
- **I2V-A14B**: the same as T2V-A14B, with the first frame encoded once per clip (9 s).

Further measurements, same host and packages:

- The pipeline leaves 2.5 GiB of each card free at the end of a step beside the steps' working memory;
  the A14B rows were measured with that rule (the I2V-A14B rows and the clip times with an earlier rule
  that kept 20 to 21 blocks on each card at the same step time: a block that visits instead of staying
  costs nothing measurable here).
- T2V-A14B at 1280x720, 81 frames, two cards: 72.9 s per step (measured over 2 steps), every block
  visiting from a 13.9 GiB host copy, 2.9 GiB or more free at the end of each step; the old split
  placement takes 111.6 s per step there.
- TI2V-5B at 1280x704, 121 frames, 50 steps, two cards: 6.6 s per step, 424 s for the first clip of a
  process; the decode takes 76 s in five tiles; peak 7.1 GiB per card during the steps, 8.3 GiB on the
  decode card.
- Without guidance (`guidance_scale` 1.0 and `guidance_2` 1.0 on T2V-A14B), a step is one evaluation: it
  runs on the first card in 20.4 s while the second card holds its copy and stays idle.
- The A14B expert switch: while the high-noise expert computes, the low-noise expert's visiting blocks are
  read into page-locked memory (6.6 to 7.0 GiB in 5 to 8 s); the switch itself then loads the blocks that
  stay, 10.5 to 11.4 s in the first clip of a process and 6.4 s when the files are in the system's cache.
- The decode runs in float32 and takes 30 to 35 s for TI2V-5B at 832x480 (two tiles), 16 s for an A14B
  clip at 832x480 (two tiles). The A14B autoencoder decodes 81 frames at 1280x720 in four tiles in 35 s with
  10.1 GiB reserved (measured on the decode alone).
- A new prompt costs 12 to 16 s on the NVMe drive (the UMT5 text encoder is read through a card layer by
  layer, 11 GB), 29 s from the SATA SSD when the system's file cache does not hold it.
- Every placement gives the same clip: the first frames of a T2V-A14B clip on one card, on two cards with
  one copy each, and on two cards split are identical.

## Writing a MiniMax-H3 package

`write_package` writes the released snapshot as a package at the width you choose, in the layout
MLX-Gen reads:

```python
from abstractvision.backends.minimax_h3_package import write_package

write_package("path/to/MiniMax-H3", "path/to/minimax-h3-8bit", bits=8)     # 8-bit throughout
write_package("path/to/MiniMax-H3", "path/to/minimax-h3-4bit", bits=4)     # 4-bit conditioner, 6-bit transformer
write_package("path/to/MiniMax-H3", "path/to/minimax-h3-bf16", bits=None)  # the 16-bit weights, repacked
```

The 8-bit package takes 69 GB of disk. A CUDA card, when present, does the quantization.

## Limits

- MiniMax-H3 takes a first frame; no request field carries a closing keyframe.
- The MiniMax-H3 and Wan 2.2 routes need CUDA. `--diffusers-device cpu` runs them on the processor,
  which is for tests and small canvases.
- Every MiniMax-H3 block runs on two cards at once with exactly two CUDA devices. More devices
  place the blocks on one device after the other.
- Each MiniMax-H3 pipeline keeps its own copies of the blocks in host memory: two pipelines alive in
  one process need that memory twice.
- The two cards exchange rows through host memory. On the measured host a card receives
  12.7 GiB/s from page-locked memory; a slower link between a card and the host narrows the gain.
