# Image models on NVIDIA cards

AbstractVision runs FLUX.2 [klein], Z-Image Turbo and ERNIE-Image Turbo, and restores images with
SeedVR2, on NVIDIA cards through the Diffusers backend (`--provider diffusers`), from the
AbstractFramework 8-bit packages that MLX-Gen reads on Apple silicon: one download serves both
hosts, and the weights stay packed at 8 bits on the card. This page gives the commands and what was
measured on one card and on two. For the request fields and refusals see
[Backends](reference/backends.md#flux2-klein-z-image-and-ernie-image-from-mlx-gen-packages-pipelines-of-abstractvisions-own);
for video see [Video on NVIDIA cards](video-on-nvidia.md).

## Measured

The host has two GeForce RTX 5070 Ti (16 GB each), an Intel Core i7-5960X, 64 GB of memory and
Windows 10, with PyTorch 2.14 (CUDA 13.0). "Load" is an in-process load with the files in the
system's file cache; seconds are wall clock for one call; peak GPU memory is PyTorch's allocated /
reserved maximum on each card.

In-process (the pipeline loaded once), 1024x1024, each model's default steps:

| Model (package) | Placement | Load | First image | Next image | Edit | Two images at once | Peak GPU, alloc / reserved |
|---|---|---|---|---|---|---|---|
| FLUX.2 [klein] 4B (`AbstractFramework/flux.2-klein-4b-8bit`), 4 steps | one card | 22.6 s | 6.0 s | 2.91 s | 5.6 s (one reference image, 1024x1024) | – | 11.2 / 14.5 GiB |
| | two cards | 5.0 s | 3.3 s | 2.82 s | 5.5 s | 2.76 s per image (four in 11.0 s; one copy: 11.4 s) | card 0: 4.7 / 4.9 GiB; card 1: 7.3 / 10.6 GiB (14.8 GiB with a second copy) |
| Z-Image Turbo (`AbstractFramework/z-image-turbo-8bit`), 9 steps | one card | 21.7 s | 18.5 s | 9.4 s | – | – | 10.8 / 13.6 GiB |
| | two cards | 6.7 s | 10.2 s | 9.5 s | – | not measured | card 0: 6.8 / 7.3 GiB; card 1: 8.1 / 11.4 GiB |
| ERNIE-Image Turbo (`AbstractFramework/ernie-image-turbo-8bit`), 8 steps | one card | 23.1 s | 18.6 s | 11.5 s | – | – | 12.1 / 14.4 GiB |
| | two cards | 8.3 s | 12.3 s | 11.6 s | – | not measured | card 0: 8.8 / 9.3 GiB; card 1: 7.6 / 10.9 GiB |
| SeedVR2 3B (`AbstractFramework/seedvr2-3b-8bit`), restoration of a 512x512 image | one card | 6.4 s | 8.7 s to 1024x1024 | 5.1 s to 1024x1024; 21.2 s to 2048x2048 | – | – | 10.9 / 14.8 GiB (at 2048x2048) |
| | two cards | 3.0 s | 5.4 s to 1024x1024 | 5.2 s; 20.1 s to 2048x2048 | – | – | card 0: 4.8 / 6.1 GiB; card 1: 7.5 / 11.3 GiB |

"Two cards" is the default with two visible cards: the text encoder and the autoencoder on the
second card, the transformer on the first. "Two images at once" (a second copy of the transformer on
the second card) gave no gain for FLUX.2 4B and is off by default. The first image of a process
includes encoding the prompt; the next one with the same prompt reuses it.
The SeedVR2 times are four-step restorations: its automatic mode measures the lattice residue of the
one-step output and refines when it is above its threshold, which it was on every image tried (4.3%
at 1024x1024, 12% at 2048x2048).

One-shot commands (each includes the process start and the model load; the command line's default
size is 512x512 for FLUX.2 and Z-Image and 1280x704 for ERNIE-Image, from the catalog):

| Command | Wall time |
|---|---|
| `abstractvision t2i --provider diffusers --model AbstractFramework/flux.2-klein-4b-8bit "a lighthouse on a rocky coast at dusk, oil painting"` | 36.9 s |
| the same with `--count 2` | 33.1 s |
| `abstractvision i2i --provider diffusers --model AbstractFramework/flux.2-klein-4b-8bit --image photo.png "turn the scene into a watercolor painting"` (a 1024x1024 source) | 35.4 s |
| `abstractvision t2i --provider diffusers --model AbstractFramework/z-image-turbo-8bit "..."` | 43.1 s; `--count 2` 40.7 s |
| `abstractvision t2i --provider diffusers --model AbstractFramework/ernie-image-turbo-8bit "..."` | 53.5 s; `--count 2` 57.7 s |
| `abstractvision upscale --provider diffusers --model AbstractFramework/seedvr2-3b-8bit --image photo.png` (512x512 to 1024x1024: `--resolution 2x`, `--softness 0.25`, the command's defaults) | 23.1 s |

Commands a user types:

```bash
abstractvision download AbstractFramework/flux.2-klein-4b-8bit      # 8.6 GB
abstractvision t2i --provider diffusers --model AbstractFramework/flux.2-klein-4b-8bit --width 1024 --height 1024 "a red fox in fresh snow"
abstractvision i2i --provider diffusers --model AbstractFramework/flux.2-klein-4b-8bit --image photo.png "turn the scene into a watercolor painting"
abstractvision i2i --provider diffusers --model AbstractFramework/flux.2-klein-4b-8bit --image room.png --reference-image cat.png "put the cat from the second image on the sofa"
abstractvision i2i --provider diffusers --model AbstractFramework/flux.2-klein-4b-8bit --image photo.png --strength 0.4 "a red fox in fresh snow, golden light"   # the latent route

abstractvision download AbstractFramework/z-image-turbo-8bit        # 11.0 GB
abstractvision t2i --provider diffusers --model AbstractFramework/z-image-turbo-8bit --width 1024 --height 1024 "a red fox in fresh snow"

abstractvision download AbstractFramework/ernie-image-turbo-8bit    # 12.4 GB
abstractvision t2i --provider diffusers --model AbstractFramework/ernie-image-turbo-8bit "a red fox in fresh snow"

abstractvision download AbstractFramework/seedvr2-3b-8bit           # 4.7 GB
hf download ByteDance-Seed/SeedVR2-3B pos_emb.pt                    # 0.6 MB, the vendor's text embedding
abstractvision upscale --provider diffusers --model AbstractFramework/seedvr2-3b-8bit --image photo.png
```


## What two cards do

These image models fit on one 16 GB card and run one evaluation per step, so a second card does not
shorten an image. With two cards the text encoder and the autoencoder sit on the second card and the
transformer on the first: nothing is loaded or released between images, loading is shorter, and no
card holds more than 11.4 GiB, where one card alone comes within 2 GiB of its limit.

**The decode on a second card (0.3.44).** The decode is the largest allocation of an image, in
float32, and on two cards it runs on the text encoder's card. Before every decode that card
hands back the blocks its allocator cached (the text encoder's forward and the previous decode
cache other sizes, and a second run otherwise finds the room cut into fragments no block fits:
measured with the 9B 8-bit package at 1536x2048, the first image decoded and the second ran out
with 1 GiB free at device level). A decode that still runs out is done again in tiles on the same
card (4.3 s against 2.2 s in one piece at that size), and after a second failure on another card
with room; when the autoencoder's card is short of the decode's room from the start and another
card has it, the decode goes there directly on a copy of the autoencoder. The image's metadata
says what happened: `placement.decode` is the card, `placement.decode_tiled` whether it tiled.

**Which card, per request (0.3.44).** `extra={"cuda_cards": [1, 0]}` lists CUDA indices in order
of preference; the image runs on the first that holds a transformer copy. The main card always
does; a second card does when a batch was fanned out with `extra={"parallel_images": true}`
(`generate_images`), which places a copy there when it fits beside the card's other tenants (a 4B
transformer fits beside the text encoder on a 16 GB card, a 9B does not), or when the request adds
`"cuda_cards_place": true` (0.3.45): a preferred card without a copy gets one when it has the room
(the copy, 3 GiB of activations and the 2 GiB reserve free), once, and single images then alternate
between the cards as the host orders them, by temperature for one (measured with the 4B 8-bit
package: the copy costs 1.8 s, the cards then hold 5.2 and 15.9 GiB (3.9 and 7.8 of them allocated to weights and embeddings, the rest the allocators' caches)). Without the room
nothing is placed and the image runs on the main card. A preference alone never loads or moves a
copy. The metadata's `placement` block names the card of the steps (`transformer`),
of the prompt (`text_encoder`), of the autoencoder (`vae`), of the decode, and every card with a
copy (`denoisers`); `HuggingFaceDiffusersVisionBackend.placement()` answers the same for the
loaded pipeline without loading anything.

**Not on Windows: PyTorch's expandable segments.** `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
is PyTorch's answer to allocator fragmentation on Linux; on a Windows WDDM driver (torch
2.14.1+cu130, two GeForce RTX 5070 Ti) it fails the first decode with "CUDA driver error: device
not ready" and the process with an allocator assertion afterwards. Leave the allocator at its
default there.

**LoRA adapters on the packages (0.3.44).** The FLUX.2 [klein], Z-Image and ERNIE-Image packages
take `lora_adapters` at every width, 8-bit and 4-bit included: a packed layer rebuilds its weight
for the length of a call and adds the adapter's low-rank deltas then, the dense layers a package
stores whole do the same, and nothing stored changes. Files in the Diffusers spelling are read as
they are, FLUX.2's kohya, PEFT and ai-toolkit spellings through Diffusers' own converters. An
adapter costs a read of its file when the set changes and nothing per step (measured on the 4B
8-bit package at 1024x1024: 3.4 s an image with an adapter, 3.3 without); the same set again is
no work, an empty set takes it off, and the set follows a release and a second card's copy.

## Limits

- **FLUX.2 [klein] 9B** packages are gated on Hugging Face. Since 0.3.42 the 9B and Base packages
  (`AbstractFramework/flux.2-klein-9b-8bit`, `-base-4b-8bit`, `-base-9b-8bit` and their `-4bit`
  ones) are listed for the Diffusers engine on NVIDIA cards as the 4B ones are, read by the same
  pipeline; the timings on this page are from the 4B package.
- **The publisher's FP8 transformers.** Where Black Forest Labs release an FP8 transformer beside a
  16-bit snapshot (`black-forest-labs/FLUX.2-klein-9b-fp8`, `FLUX.2-klein-9b-kv-fp8`,
  `FLUX.2-klein-base-4b-fp8`, `FLUX.2-klein-base-9b-fp8`, `FLUX.1-dev-FP8`), the Diffusers backend
  loads it: `abstractvision download black-forest-labs/FLUX.2-klein-9b-fp8` fetches the single
  FP8 file and the snapshot's text encoder, VAE, tokenizer and scheduler (never its 16-bit
  transformer, 17 GB for the 9B), and a run with that repository as the model id builds the
  snapshot's pipeline around the transformer read from the single file against the snapshot's
  transformer config, with the weights kept in FP8 storage and computed in bfloat16 (Diffusers'
  layerwise casting), so the 9B transformer costs 8.8 GB instead of 17. The model name
  (`flux2-klein-9b`) selects our own 8-bit package; the FP8 repository id selects the component. These repositories are gated and the 9B ones carry the FLUX
  Non-Commercial License. Not timed on this page yet.
- **Widths.** The timings are from the 8-bit packages. The `-4bit` packages and the base (guided)
  FLUX.2 [klein] packages run the same code and were not timed.
- **Edits.** FLUX.2 [klein] edits with an image and reference images, and with `image_strength`
  (`--strength`) from one image. Z-Image and ERNIE-Image serve `text_to_image` on this backend.
- **SeedVR2** restores images from the 3B package. Video restoration is not served on this backend,
  and the 7B package was not timed. The fixed text embedding SeedVR2 conditions on is the vendor's
  file (`pos_emb.pt` of `ByteDance-Seed/SeedVR2-3B`, 0.6 MB): fetch it once with
  `hf download ByteDance-Seed/SeedVR2-3B pos_emb.pt`.
- **SeedVR2 results were checked by eye** against a bicubic upscale, not against another
  implementation. Its one-step output did not pass the residue check on any image tried, in bfloat16
  and in float32 alike, so every restoration ran four steps.
- **Fidelity to the 16-bit weights.** Against Diffusers' `Flux2KleinPipeline` on the official 16-bit
  FLUX.2 [klein] 4B weights with the same initial noise, the pipeline reproduces the vendor's
  velocity exactly when it is given the vendor's prompt embeddings and the unquantized weights, and
  the 8-bit package's transformer gives 37.5 dB. With the package's own 8-bit text encoder the image
  is at 26.3 dB: the same composition, other fine detail. The text encoder's 8-bit weights move the
  prompt positions padded up to 512 tokens by 14 to 24% (the real tokens by 0.4%), and the
  transformer reads all 512 positions. This is a property of the package, which MLX-Gen reads too.
- **Seeds.** The package routes draw their initial noise on the processor, so a seed gives the same
  image on every card; the vendor pipelines draw it on the GPU, so one seed gives unrelated images
  on the two routes.
- **LoRA adapters** attach to the FLUX.2 [klein], Z-Image and ERNIE-Image packages since 0.3.44
  ([What two cards do](#what-two-cards-do)); SeedVR2 takes none.
- **One 16 GB card** comes within 2 GiB of its limit with FLUX.2 [klein] 4B, Z-Image Turbo and
  ERNIE-Image Turbo at 1024x1024 and with SeedVR2 at 2048x2048; `memory_mode="low"` releases the text
  encoder after each new prompt.
- **Names.** On an NVIDIA card a catalog name selects the AbstractFramework 8-bit package:
  `flux2-klein-4b` and `black-forest-labs/FLUX.2-klein-4B` select
  `AbstractFramework/flux.2-klein-4b-8bit`, `z-image-turbo` selects
  `AbstractFramework/z-image-turbo-8bit` and `ernie-image-turbo` selects
  `AbstractFramework/ernie-image-turbo-8bit`, for `download`, `t2i` and `i2i`. `t2i` with no model
  runs `AbstractFramework/flux.2-klein-4b-8bit`, and `upscale` with no provider runs
  `AbstractFramework/seedvr2-3b-8bit` on the Diffusers backend. The GGUF files stay one flag away
  (`--provider sdcpp`, or `--target gguf` for `download`), and an official repository is reached by
  its id (`t2i --model black-forest-labs/FLUX.2-klein-4B`,
  `download black-forest-labs/FLUX.2-klein-4B --allow-non-8bit`). Short aliases of the GGUF presets
  (`klein-4b`, `zimage-turbo`) keep selecting the GGUF. On a processor-only host the names select what
  they selected in 0.3.40.
- **Cards under 16 GB** were not measured. With less room than the whole model needs, the text
  encoder is read onto the card for each new prompt and released after it.
