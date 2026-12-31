# Troubleshooting

See also:
- Getting started: [docs/getting-started.md](getting-started.md)
- Backends: [docs/reference/backends.md](reference/backends.md)
- Configuration: [docs/reference/configuration.md](reference/configuration.md)
- FAQ: [docs/faq.md](faq.md)

This page covers the current user-facing failure modes that are most likely when
using local backends, the playground, and the AbstractCore integration.

## Local backend says a dependency is missing

### Symptom

- `OptionalDependencyMissingError`
- import errors mentioning `diffusers`, `torch`, `torchvision`, `stable_diffusion_cpp`, `mlxgen`, or `mflux`
- errors like `Qwen2VLVideoProcessor requires the Torchvision library...` when using `Qwen/Qwen-Image-Edit-*`

### Likely cause

The base install is intentionally lightweight. Local runtimes are not installed
unless you choose the matching extra.

### Fix

- Diffusers: `pip install "abstractvision[diffusers]"`
- If the error mentions missing `torchvision`: `pip install torchvision` (or upgrade/reinstall `abstractvision[diffusers]`)
- stable-diffusion.cpp bindings: `pip install "abstractvision[sdcpp]"`
- MLX-Gen: `pip install "abstractvision[mlx-gen]"` (or compatibility alias `abstractvision[mflux]`). MLX-Gen is validated on Apple Silicon. The extra also installs on Linux, where it is not validated yet (see [backlog 030](backlog/planned/030_gpu_parity_with_mlx_gen.md)); the `gpu` and `all-gpu` profiles do not include it, so install `abstractvision[mlx-gen]` explicitly there.

### Verify

- `abstractvision cli`
- `abstractvision catalog --provider diffusers`

## MLX-Gen refuses the installed mlx-gen or MLX version

### Symptom

- The first MLX-Gen model load raises `OptionalDependencyMissingError`: `The MLX-Gen backend needs
  mlx-gen>=0.41.1,<0.42.0; mlx-gen <version> is installed` or `The MLX-Gen backend needs mlx>=0.32.4 on
  macOS; mlx <version> is installed`.

### Likely cause

This release calls mlx-gen 0.41.x from 0.41.1 (0.41.0 is the first release with FLUX.3 Image Klein), and on macOS needs MLX
0.32.4 or later: MLX 0.31.0 to 0.32.3 can end
the process with a Metal "invalid resource" error during a MiniMax-H3 decode when the MLX cache is small.
`pip install -U abstractvision` without the extra upgrades AbstractVision and keeps the mlx-gen and MLX
already installed, so the backend checks both before it loads a model.

### Fix

- `pip install -U "abstractvision[mlx-gen]"` (or the profile you installed, such as `abstractvision[apple]`):
  it installs `mlx-gen>=0.41.1,<0.42.0` and, on macOS, `mlx>=0.32.4`.
- With the one-line installer, run the same line again.

### Verify

- `python -c "import importlib.metadata as m; print(m.version('mlx-gen'), m.version('mlx'))"`
- `abstractvision show-model AbstractFramework/flux.2-klein-4b-8bit`

## Local Diffusers cannot find the model

### Symptom

- local Diffusers generation fails before inference starts
- the error mentions a missing snapshot or cache-only/offline behavior

### Likely cause

The Diffusers backend is cache-only by default and the required model is not yet
present in the Hugging Face cache.

Another common case is an interrupted Hugging Face download: the snapshot
directory exists, but the repo still contains `.incomplete` blobs and the
package rejects that cache entry as unusable until the download is finished.

### Fix

- Pre-download the model with `abstractvision download ... --provider diffusers`
- or allow runtime downloads explicitly with `ABSTRACTVISION_DIFFUSERS_ALLOW_DOWNLOAD=1`
- if the repo already exists but is partial, rerun the same `abstractvision download ... --provider diffusers`
  command: it fetches the files that are not complete in the cache

Examples:

```bash
abstractvision download stable-diffusion --provider diffusers
abstractvision download qwen-image-edit-2511 --provider diffusers
```

### Verify

- `abstractvision catalog --provider diffusers`
- `abstractvision show-model Qwen/Qwen-Image-Edit-2511`

## FLUX.3 Image Klein download is refused

### Symptom

- `abstractvision download flux3-image-klein`, `abstractvision download AbstractFramework/flux-3-image-klein-8bit`
  (or `-4bit`, `-bf16`) or `abstractvision download black-forest-labs/flux-3-image-klein` (or `-base`) stops with a
  message naming the repository page and the FLUX Kommunity License v1.0, or an HTTP 401 or 403.

### Likely cause

Both FLUX.3 Image Klein repositories and the three AbstractFramework packages of the distilled model are gated: the
Hub serves their files only to a logged-in account that has accepted the FLUX Kommunity License v1.0 on that
repository's page. Accepting it on one page does not open the others. On Apple silicon,
`abstractvision download flux3-image-klein` and `abstractvision download black-forest-labs/flux-3-image-klein` fetch
the package `AbstractFramework/flux-3-image-klein-8bit`, so its page is the one to accept.

### Fix

- Open the page the message names while logged in and accept the licence:
  <https://huggingface.co/AbstractFramework/flux-3-image-klein-8bit> (or `-4bit`, `-bf16`) for a package,
  <https://huggingface.co/black-forest-labs/flux-3-image-klein> (or `-base`) for an official repository. Read its
  terms first: non-commercial use, with commercial use of the outputs allowed to a user or organisation under US$5M
  of gross annual revenue that filters content or reviews outputs before release and discloses AI generation where
  the law requires it (`abstractvision show-model` prints the catalog's summary).
- Authenticate the download: set `HF_TOKEN`, or pass `--token`.
- Run the same `abstractvision download ...` again; it fetches only what is missing.

### Verify

- `abstractvision download flux3-image-klein --dry-run` (or the command that failed, with `--dry-run`) prints the
  plan without an access error.
- `abstractvision show-model black-forest-labs/flux-3-image-klein` shows the download as `cached`.

## MLX-Gen says `flux3-image-klein` is ambiguous

### Symptom

- A generation on MLX-Gen with `--model flux3-image-klein` (or `model="flux3-image-klein"`) raises
  `OptionalDependencyMissingError`: `MLX-Gen model selector 'flux3-image-klein' is ambiguous because it maps to
  multiple prepared AbstractFramework packages. Use an exact model id: AbstractFramework/flux-3-image-klein-4bit,
  AbstractFramework/flux-3-image-klein-8bit, AbstractFramework/flux-3-image-klein-bf16.`

### Likely cause

On MLX-Gen the key names the AbstractFramework packages of the distilled model, and a generation does not choose
among them. The same holds for the keys of other families with several packages, such as `minimax-h3`.

### Fix

- Name the package: `AbstractFramework/flux-3-image-klein-8bit` (recommended), `AbstractFramework/flux-3-image-klein-4bit`
  (a mixed-width package: 6-bit transformer, 4-bit text encoder) or `AbstractFramework/flux-3-image-klein-bf16`, or
  their short forms `flux-3-image-klein-8bit`, `-4bit`, `-bf16`.
- To run the official repository on MLX-Gen, name it: `black-forest-labs/flux-3-image-klein`.

### Verify

- A short run completes:

```bash
abstractvision t2i --provider mlx-gen --model AbstractFramework/flux-3-image-klein-8bit --steps 2 --seed 7 "a red kite over a dune"
```

## FLUX.3 on the Diffusers backend: diffusers or transformers too old

### Symptom

- A FLUX.3 Image Klein request on the Diffusers backend raises `OptionalDependencyMissingError` when the model
  loads: `FLUX.3 needs diffusers >= 0.42.0 (installed <version>) and transformers >= 4.57.0 (installed <version>).
  Upgrade with: pip install -U 'diffusers>=0.42.0' 'transformers>=4.57.0'`.

### Likely cause

The FLUX.3 pipeline builds on the network classes `Flux3Transformer2DModel` and `AutoencoderKLFlux2` (Diffusers) and
`Qwen3VLForConditionalGeneration` (Transformers). The install profiles (`diffusers`, `gpu`, `apple`, ...) keep their
lower floors (`diffusers>=0.36.0`), so an environment installed from them may predate those classes. The check runs
before any weight is read.

### Fix

- Run the command the message gives: `pip install -U 'diffusers>=0.42.0' 'transformers>=4.57.0'`.
- On Apple silicon, the MLX-Gen backend runs the same model without them: use `--provider mlx-gen` (or the
  `mlx-gen/` prefix through the AbstractCore plugin).

### Verify

- `python -c "import diffusers, transformers; print(hasattr(diffusers, 'Flux3Transformer2DModel'), hasattr(transformers, 'Qwen3VLForConditionalGeneration'))"`
  prints `True True`.

## A FLUX.3 snapshot or local folder is not recognised

### Symptom

- `abstractvision show-model black-forest-labs/flux-3-image-klein` reports the download as `incomplete` with one gap
  per missing part, for example `no vae/*.safetensors` or `no text_encoder/tokenizer.json`; or
- loading it on the Diffusers backend fails with `Local Diffusers snapshot ... is incomplete: ... (FLUX.3 files are
  missing (...))`; or
- a local folder holding FLUX.3 weights is not listed, or does not load as FLUX.3; or
- on MLX-Gen, a local folder raises `OptionalDependencyMissingError`: `Could not infer MLX-Gen base model. Set
  vision_mflux_base_model / ABSTRACTVISION_MFLUX_BASE_MODEL.`

### Likely cause

FLUX.3 snapshots have no `model_index.json`. The Diffusers backend recognises one by its content: the folder's
`transformer/config.json` names `Flux3Transformer2DModel`, whatever the folder is called. A folder without that file
(an interrupted download, or a copy of only the single-file weights at the repository root, `model.safetensors` and
`ae.safetensors`) is not a FLUX.3 snapshot; `show-model` reports such a folder as `no model_index.json (and not a
FLUX.3 or MiniMax-H3 snapshot)`. A FLUX.3 snapshot is complete only with all seven parts: `transformer/config.json`,
`transformer/*.safetensors`, `text_encoder/config.json`, `text_encoder/*.safetensors`, `text_encoder/tokenizer.json`,
`vae/config.json` and `vae/*.safetensors`. A cached snapshot missing one is `incomplete` on both the MLX-Gen and the
Diffusers rows, a local folder missing one is not listed, and the Diffusers backend names the missing files before
any component loads. Whether the weights are the distilled or the base checkpoint is read from
that config too, never from the folder name. MLX-Gen identifies a local folder by its own name (or, inside a Hugging
Face cache, by its repository id), so a folder named otherwise needs its base model named.

### Fix

- Run `abstractvision download black-forest-labs/flux-3-image-klein --provider diffusers` (or `--provider mlx-gen`)
  again: it fetches the `transformer/`, `vae/` and `text_encoder/` folders that are missing.
- For a local folder on MLX-Gen, name the checkpoint: `--mflux-base-model flux3-image-klein` (or
  `flux3-image-klein-base`), `ABSTRACTVISION_MFLUX_BASE_MODEL`, or `vision_mflux_base_model` through the AbstractCore
  plugin.

### Verify

- `abstractvision show-model black-forest-labs/flux-3-image-klein` shows the download as `cached`.

## MiniMax-H3 on the Diffusers backend refuses to run

### Symptom

- `CapabilityNotSupportedError` with `field="device"`: `... (MiniMax-H3) on NVIDIA CUDA devices, and
  torch.cuda.is_available() is False here.`; or
- `FileNotFoundError`: `The minimax-h3-turbo-544p schedule loads the adapter ... which is not in the Hugging Face
  cache.`; or
- `ValueError`: `... is not in the Hugging Face cache, and MiniMax-H3 weights are never downloaded during
  generation.`, or `The cached MiniMax-H3 snapshot of ... is incomplete`; or
- `OptionalDependencyMissingError`: `MiniMax-H3 on PyTorch needs diffusers>=0.40.0`.

### Likely cause

On NVIDIA cards the Diffusers backend runs MiniMax-H3 on a PyTorch pipeline of AbstractVision's own. It runs on
CUDA devices, reads its weights and the Turbo adapter of a Turbo schedule from the Hugging Face cache only, and
builds on the MiniMax-H3 classes of Diffusers. Each message names the one of these that is missing.

### Fix

- No CUDA: on Apple silicon use `--provider mlx-gen`. To run on the processor anyway, set
  `--diffusers-device cpu` (`ABSTRACTVISION_DIFFUSERS_DEVICE=cpu`).
- Adapter or weights not cached: run the command the message gives, for example
  `abstractvision download AbstractFramework/minimax-h3-8bit --base-model minimax-h3-turbo-544p` (accept the
  licence on the package page first). The base schedule `minimax-h3` loads no adapter.
- Diffusers too old: `pip install -U "diffusers>=0.40.0"`.

### Verify

- `abstractvision show-model MiniMaxAI/MiniMax-H3` shows the Diffusers row of the package as `cached`, and the
  schedule's adapter as cached.
- `python -c "import torch; print(torch.cuda.is_available(), torch.cuda.device_count())"` prints `True` and the
  number of cards.

## Wan 2.2 on the Diffusers backend refuses to run

### Symptom

- `CapabilityNotSupportedError` with `field="device"`: `... (wan2.2-t2v-a14b) on NVIDIA CUDA devices, and
  torch.cuda.is_available() is False here.`; or
- `CapabilityNotSupportedError` with `field="image"`: `... runs text_to_video only, not image_to_video.` (or the
  reverse); or
- `ValueError`: `... is not in the Hugging Face cache, and Wan 2.2 (wan2.2-t2v-a14b) weights are never
  downloaded during generation.`, or `... is incomplete: no transformer_2/`; or
- `OptionalDependencyMissingError` naming `diffusers`, `transformers`, `accelerate` or `ftfy`.

### Likely cause

On NVIDIA cards the Diffusers backend runs Wan 2.2 on a PyTorch pipeline of AbstractVision's own. It runs on
CUDA devices, reads its weights from the Hugging Face cache only, and builds on the Wan 2.2 classes of
Diffusers. T2V-A14B generates from text only and I2V-A14B from a first frame only; TI2V-5B does both. Each
message names the one of these that is missing.

### Fix

- No CUDA: on Apple silicon use `--provider mlx-gen`. To run on the processor anyway, set
  `--diffusers-device cpu` (`ABSTRACTVISION_DIFFUSERS_DEVICE=cpu`).
- Wrong task: use the model the message names (`wan2.2-ti2v-5b` serves both tasks).
- Weights not cached or incomplete: run the command the message gives, for example
  `abstractvision download AbstractFramework/wan2.2-t2v-a14b-diffusers-8bit`.
- A package missing: `pip install -U "abstractvision[diffusers]"`, which installs `ftfy` and a Diffusers with
  the Wan 2.2 classes.

### Verify

- `abstractvision show-model Wan-AI/Wan2.2-T2V-A14B` shows the Diffusers row of the package as `cached`.
- `python -c "import torch; print(torch.cuda.is_available(), torch.cuda.device_count())"` prints `True` and the
  number of cards.

## Writing an MP4 needs ffmpeg

### Symptom

- a local video request ends with `ValueError`: `Writing an MP4 needs ffmpeg: install it and put it on PATH, or
  pip install imageio-ffmpeg (which carries one), or pip install av.`

### Likely cause

The Diffusers backend writes MP4 files with the `ffmpeg` on `PATH`, else with the executable the
`imageio-ffmpeg` package carries, else with PyAV. The Diffusers install extras include `imageio-ffmpeg`; an
environment assembled by hand may have none of the three.

### Fix

- `pip install imageio-ffmpeg`, or reinstall the extra (`pip install "abstractvision[diffusers]"`), or install
  ffmpeg and put it on `PATH`.

### Verify

- `python -c "from abstractvision.backends import video_export; print(video_export.available_encoder())"` prints
  `ffmpeg` or `pyav`.

## Local Diffusers `text_to_video` is experimental and currently disabled

### Symptom

- the local playground has no active local `Text→Video` model choices
- local Diffusers `t2v` raises a capability/disabled error

### Likely cause

AbstractVision intentionally quarantines the current local Diffusers
`text_to_video` groundwork because the operator validation bar is not met yet.
This does not apply to the MLX-Gen Wan path, nor to MiniMax-H3 and Wan 2.2, which
the Diffusers backend runs on pipelines of AbstractVision's own on NVIDIA cards.

### Fix

- use MLX-Gen Wan locally: `abstractvision t2v --provider mlx-gen --model AbstractFramework/wan2.2-t2v-a14b-diffusers-8bit "prompt"`; or
- on an NVIDIA card, use Wan 2.2 through Diffusers: `abstractvision t2v --provider diffusers --model AbstractFramework/wan2.2-t2v-a14b-diffusers-8bit "prompt"`; or
- use the OpenAI-compatible backend when video is served remotely; or
- follow the backlog item that tracks the local re-validation work:
  [`docs/backlog/planned/0023_local_runtime_capability_quarantine_for_glm_mflux_and_t2v.md`](backlog/planned/0023_local_runtime_capability_quarantine_for_glm_mflux_and_t2v.md)

## `GLM-Image` is temporarily disabled in the local Diffusers backend

### Symptom

- `zai-org/GLM-Image` does not appear in local runtime-backed model selectors
- direct local Diffusers calls reject it as temporarily disabled

### Likely cause

Operator testing and runtime investigation showed that current local GLM output
quality/runtime behavior is not honest enough to ship as a working local
capability.

### Fix

Use another local Diffusers image model for now, for example:
- `runwayml/stable-diffusion-v1-5`
- `Qwen/Qwen-Image-Edit-2511`
- `black-forest-labs/FLUX.2-klein-4B`

The follow-up investigation is tracked in:
- [`docs/backlog/planned/0023_local_runtime_capability_quarantine_for_glm_mflux_and_t2v.md`](backlog/planned/0023_local_runtime_capability_quarantine_for_glm_mflux_and_t2v.md)

## MLX-Gen `image_to_image` is missing or rejected

### Symptom

- `flux2-klein-4b`, `flux2-klein-9b`, `flux2-klein-base-*`, or `qwen-image-edit-*` (MLX-Gen) do not appear in the playground `Image→Image` tab; or
- local MLX-Gen `image_to_image` calls raise `CapabilityNotSupportedError`

### Likely cause

- You are on an older AbstractVision version where the Apple-local edit surface was narrower.
- The optional MLX-Gen extra is not installed (`abstractvision[mlx-gen]`).
- The q4/q8 prepared model is not present in the Hugging Face cache yet.
- You are attempting a mask or structured-control request on a route that does not advertise that capability.

### Fix

- Upgrade AbstractVision to a version that supports MLX-Gen q4/q8 presets.
- Install the backend extra: `pip install "abstractvision[mlx-gen]"`
- Download the prepared model first, for example `abstractvision download AbstractFramework/qwen-image-edit-2511-4bit --provider mlx-gen`.
- For MLX-Gen mask edits, use a validated masked-edit route such as `AbstractFramework/qwen-image-edit-2511-8bit`, FLUX.2 klein, Z-Image Turbo, `briaai/Fibo-Edit`, or `briaai/Fibo-Edit-RMBG`.
- Structured control (`--control-image` / `--control-strength`, Python `control_image=` / `control_strength=`) runs on MLX-Gen's `AbstractFramework/qwen-image-8bit` only, with the ControlNet side weights in the cache (`abstractvision download InstantX/Qwen-Image-ControlNet-Union`); every other model and backend refuses a `control_image` with `CapabilityNotSupportedError` (`field="control_image"`), and MLX-Gen also refuses a `control_strength` given alone.
- If you need a mask on another local route, use local Diffusers or `stable-diffusion.cpp` instead of expecting AbstractVision to silently fall back.
- FLUX.3 Image Klein edits with the source image and up to 9 `reference_images`; it takes no mask, `image_strength` (`--strength`), outpaint or reframe, and refuses them by name.

Notes:
- MLX-Gen edit strength is passed as `strength` and normalized to the runtime `image_strength` parameter where the model supports it.
- If you need stricter scene preservation, Diffusers often remains the more conservative baseline for `image_to_image`.

## MLX-Gen LoRA is rejected as incompatible

### Symptom

- a local MLX-Gen image or video run fails before generation with a LoRA
  compatibility error
- the message says the adapter targets a different base model than the selected
  route

### Likely cause

- the adapter model card targets a different base model family
- the selected route does not expose LoRA support (default adapters configured with
  `ABSTRACTVISION_MLX_GEN_LORA_PATHS` count as the request's)
- a Wan route requires explicit target-role assignment and none was provided
- a FLUX.3 Image Klein adapter file is not a plain LoRA (see
  [A FLUX.3 LoRA adapter is refused](#a-flux3-lora-adapter-is-refused))

### Fix

- inspect the route first with `abstractvision show-model <model-id>` or
  `abstractvision catalog --provider mlx-gen`
- confirm the route advertises `supports_lora: true`
- match the adapter to the route's base model family
- for Wan TI2V-5B, pass `--lora-target-role transformer`
- for Wan A14B, pass explicit
  `high_noise_transformer` / `low_noise_transformer` roles

### Verify

- rerun with the same model id and a compatible adapter
- confirm the generated metadata includes requested/applied LoRA details such as
  `requested_lora_adapters`, `lora_application_reports`,
  `lora_applied_file_count`, and `lora_applied_target_count`

## A FLUX.3 LoRA adapter is refused

### Symptom

- A FLUX.3 Image Klein request with `--lora` (or `lora_adapters=[...]`) raises `CapabilityNotSupportedError` with
  `field="lora_adapters"` and a message that names the adapter file.

### Likely cause

Both engines read plain LoRA files in two key layouts (Diffusers / PEFT names, and Black Forest Labs / ai-toolkit /
ComfyUI names) and refuse, with the reason in the message:

- a few-step adapter with its own output heads and schedule (it is not a plain LoRA);
- a distillation extract (use the distilled model `flux3-image-klein` instead);
- LoKr and DoRA adapters;
- the flat kohya layout (`lora_unet_*` names);
- an adapter for the target-timestep embedder, on the base model, which has none;
- a PEFT configuration in the file's metadata that sets `alpha_pattern`, `rank_pattern`, `use_rslora` or `use_dora`;
- keys that match no transformer layer (the message lists the first ones), an incomplete down/up pair, or matrices
  whose shape does not fit the layer (an adapter trained for another model).

On the Diffusers backend, a file that is not `.safetensors` and a `target_role` other than `transformer` are refused
too, and a repository id that is not in the Hugging Face cache is named as not found while downloads are off.

### Fix

- Use a plain LoRA trained for FLUX.3 Image Klein, in one of the two layouts.
- Run an adapter made for the distilled model, or one that adapts the target-timestep embedder, on
  `flux3-image-klein`.
- Re-export a flat kohya file with dotted names.
- Download a repository adapter first (`abstractvision download <repo-id>`), or allow runtime downloads.

### Verify

- Rerun with the replacement file: the result metadata lists it under `requested_lora_adapters`. A refused file
  changes no weight, so requests without it run on the model as loaded.

## Wan video runs out of memory or is slow

### Symptom

- a Wan video generation fails with a Metal out-of-memory error, or the Mac
  starts swapping heavily
- a Wan video takes far longer than expected

### Likely cause

- the request asks for a larger canvas than the model's default (for example
  `1280x704` for TI2V-5B); memory and time grow with the frame size
- `vae_tiling` was switched off, so the VAE decode holds whole frames at once
- another large model is loaded in the same machine

### Fix

- leave `width`/`height` unset to use the model's default (832x480 for every
  Wan model), or request a smaller canvas; see
  [docs/faq.md](faq.md#how-much-memory-does-wan-video-need) for measured needs
- keep the tiled VAE decode on (the default); do not pass `--no-vae-tiling` /
  `extra={"vae_tiling": False}` on a memory-constrained Mac
- lower `--steps` for quick drafts: the step count changes the time, not the
  peak memory
- unload other models before a video run

## Diffusers on CUDA is slow or runs out of memory

### Symptom

- an image generation on an NVIDIA GPU that runs many steps takes longer than
  expected, and the result metadata reports `cpu_offload: "sequential"`
- the log shows `Diffusers: sequential CPU offload on cuda ... (much less GPU
  memory; each step slower than model CPU offload)`
- a generation fails with `CUDA out of memory`

### Likely cause

- another process (for example a text model) holds part of the GPU, so the
  free memory cannot hold the pipeline's largest component and the backend
  falls back to sequential CPU offload
- `cpu_offload="model"` or `"none"` was set explicitly on a GPU that is too
  small for that placement

### Fix

- unload the other model from the GPU before generating; with enough free
  memory the backend uses model CPU offload or moves the pipeline whole
- leave `cpu_offload` at `"auto"` (the default) so the backend picks a
  placement that fits; see
  [docs/reference/backends.md](reference/backends.md#diffusers-backend-local)
  for how it decides
- use a smaller model or a quantized (GGUF) variant on small GPUs
- an out-of-memory during the generation itself is raised as
  `GpuOutOfMemoryError` with the model's size, its placement, what was free
  and what to change; model CPU offload also needs host RAM for the whole
  float16 weights plus about 3 GB (FLUX.2 klein 4B peaks near 24 GB of RAM)

## A Diffusers result is an all-black image on CUDA

### Symptom

- the generation finishes, the file is written, the image is uniformly black

### Likely cause

The model was trained in bfloat16 (Z-Image, OmniGen and others) and ran in
float16, which overflows in its layers. Cards before Ampere (compute capability
8.0, for example the Turing Quadro RTX 5000) have no native bfloat16.

### Fix

- on Ampere or newer, set `torch_dtype=bfloat16`
- on older cards, run the model in float32 (slower, more memory; OmniGen at
  1024² took about 12 minutes with sequential offload on a 16 GB Turing card)
  or use its GGUF variant through stable-diffusion.cpp

## Linux without a GPU: Diffusers reports its runtime missing

### Symptom

- `pip install "abstractvision[gpu]"` on a processor-only Linux host, then
  "Diffusers runtime missing" although `diffusers` is installed, or
  `operator torchvision::nms does not exist` when importing

### Likely cause

`torch` was installed from PyTorch's CPU index and `torchvision` from PyPI
(the CUDA build): the two do not match.

### Fix

Install both from the same index before the package:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install "abstractvision[gpu]"
```

The processor path then runs in float32 (the default on cpu) and the profile
reports `cpu`; hiding the card with an empty or `-1` `CUDA_VISIBLE_DEVICES`
gives the same result on a GPU host.

## stable-diffusion.cpp (`sd-cli`) fails with a `GLIBC` version error on Linux

### Symptom

- a GGUF generation fails with `version 'GLIBC_2.43' not found` (or similar)
  right after `sd-cli` was auto-installed

### Likely cause

Since release master-1044 (2026-11-03) stable-diffusion.cpp's Linux builds are
made on Ubuntu 26.04 and need glibc 2.43; Ubuntu 24.04 has 2.39.

### Fix

The auto-install now picks the newest release whose Linux build the host's
glibc can run (master-1043 on Ubuntu 24.04) and skips ROCm builds. A host that
auto-installed a newer build before this fix keeps it: delete
`~/.abstractvision/bin` and let the next GGUF call install again. `sd-cli`
reloads the model on every call (the Diffusers path keeps it resident).

## `mps` was requested but is unavailable

### Symptom

- local Diffusers startup fails with an error mentioning `mps`

### Likely cause

PyTorch does not report Apple Metal / MPS as available in the current
environment.

### Checks

```bash
python - <<'PY'
import torch
print(torch.backends.mps.is_available())
PY
```

### Fix

- use a PyTorch build with MPS support on Apple Silicon;
- or switch the backend device to `cpu`.

### Verify

- rerun the check above;
- then retry with `--diffusers-device mps` or `--diffusers-device cpu`

## Playground panel is disabled

### Symptom

- Image → Image or Text → Video controls stay disabled in the playground

### Likely cause

The currently selected model does not advertise the required task in the
packaged capability registry, or the backend cannot really execute that task.

### Fix

Choose a model that advertises the task:

- image edits: a model with `image_to_image`
- local MLX-Gen text-to-video: `AbstractFramework/wan2.2-t2v-a14b-diffusers-8bit` or `Wan-AI/Wan2.2-TI2V-5B-Diffusers`
- remote text-to-video: an OpenAI-compatible backend configured with a video endpoint

### Verify

- open `GET /v1/vision/models`
- inspect the selected model’s `tasks` and `task_specs`

## `enhance_prompt` is refused

### Symptom

- A request with `enhance_prompt=True` raises `CapabilityNotSupportedError` with `field="enhance_prompt"`.

### Likely cause

The caption is written by the AbstractCore host's language model, in-process, through the plugin's `t2i` and
`t2i_batch`. The message says which condition applies:

- the model has no caption profile (only names that identify a FLUX.3 Image Klein checkpoint have one);
- the call is not `t2i` or `t2i_batch`: every other facade method (`i2i`, `i2i_batch`, the video, upscale and
  multi-view methods) refuses a true `enhance_prompt`. The caption of an edit has to see the images, and the host text
  service takes text only;
- the owner has no host text service, or the host returned an empty caption (or only a reasoning block) or the
  prompt unchanged;
- the request reached a backend directly (the CLI, the playground, `VisionManager`, or an HTTP server that builds
  AbstractVision backends itself): backends have no caption writer.

### Fix

- Call `llm.vision.t2i(..., enhance_prompt=True)` on an AbstractCore instance created with a text model, with
  `black-forest-labs/flux-3-image-klein` or `-base`.
- Everywhere else, write the full scene caption yourself and send it without `enhance_prompt` (see
  [Getting started](getting-started.md#captions)).

## AbstractCore tool expected an artifact ref

### Symptom

- `vision_text_to_image`, `vision_image_to_image`, or `vision_text_to_video`
  reports that an artifact ref was expected

### Likely cause

`make_vision_tools(...)` expects `VisionManager.store` to be set so outputs can
be returned as artifact references instead of raw bytes.

### Fix

Create the manager with a store, for example `LocalAssetStore()` or a runtime
adapter.

### Verify

- rerun the tool call and confirm the result contains `"$artifact"`

## MiniMax-H3 on the Diffusers backend crashes in a convolution on Apple silicon

### Symptom

On a Mac with Apple silicon, a MiniMax-H3 run on the Diffusers backend (`--provider diffusers`)
stops during the audio decode with one of:

- `RuntimeError: illegal immediate parameter (range error)`
- `bad err=15 in Xbyak::Error`, then
  `RuntimeError: The associated promise has been destructed prior to the associated state becoming ready.`

### Likely cause

torch 2.16.0's bundled oneDNN generates invalid code for long grouped 1-D convolutions on ARM
processors. The audio autoencoder's anti-aliasing filters run exactly such convolutions on the
processor, so the decode crashes inside torch on AbstractVision 0.3.45 and earlier. Later
releases run the audio decode with oneDNN off on ARM processors, where torch's native path
computes the same convolutions correctly.

### Fix

Upgrade AbstractVision. On 0.3.45 and earlier, install torch 2.15.0 instead:

```bash
pip install "torch==2.15.0"
```

On Apple silicon, MLX-Gen (`abstractvision[apple]`) is the recommended engine for MiniMax-H3 and
does not use torch for it.

### Verify

This command shows whether the installed torch carries the defect (it prints a shape on a sound
torch and raises the range error on an affected one):

```bash
python -c "import torch, torch.nn.functional as F; print(F.conv1d(torch.randn(2,8,82811), torch.randn(8,1,12), stride=2, groups=8).shape)"
```

On a current AbstractVision, a MiniMax-H3 run completes even where that command raises.
