# AbstractVision

[![PyPI version](https://img.shields.io/pypi/v/abstractvision.svg)](https://pypi.org/project/abstractvision/)
[![CI](https://github.com/lpalbou/AbstractVision/actions/workflows/ci.yml/badge.svg)](https://github.com/lpalbou/AbstractVision/actions/workflows/ci.yml)
[![Tested Python](https://img.shields.io/badge/dynamic/yaml?url=https%3A%2F%2Fraw.githubusercontent.com%2Flpalbou%2FAbstractVision%2Fmain%2F.github%2Fworkflows%2Fci.yml&query=%24.jobs%5B%22test-base%22%5D.strategy.matrix%5B%22python-version%22%5D&label=tested%20python&color=blue)](https://github.com/lpalbou/AbstractVision/actions/workflows/ci.yml)
[![license](https://img.shields.io/github/license/lpalbou/AbstractVision)](https://github.com/lpalbou/AbstractVision/blob/main/LICENSE)
[![GitHub stars](https://img.shields.io/github/stars/lpalbou/AbstractVision?style=social)](https://github.com/lpalbou/AbstractVision/stargazers)

Model-agnostic generative vision API (images, optional video) for Python and the Abstract* ecosystem.

## What you get

- A small orchestration API: [`VisionManager`](src/abstractvision/vision_manager.py)
- Packaged capability registries for model families and adapter defaults:
  [`VisionModelCapabilitiesRegistry`](src/abstractvision/model_capabilities.py)
  backed by [`vision_model_capabilities.json`](src/abstractvision/assets/vision_model_capabilities.json),
  plus [`VisionAdapterCapabilitiesRegistry`](src/abstractvision/adapter_capabilities.py)
  backed by [`vision_adapter_capabilities.json`](src/abstractvision/assets/vision_adapter_capabilities.json)
- Shared model and adapter metadata that drives local catalog surfacing and backend request normalization across the CLI, playground, and AbstractCore paths
- Optional artifact-ref outputs (small JSON refs): [`LocalAssetStore`](src/abstractvision/artifacts.py) and [`RuntimeArtifactStoreAdapter`](src/abstractvision/artifacts.py)
- Built-in backends (execution engines): [`src/abstractvision/backends/`](src/abstractvision/backends/)
  - OpenAI-compatible HTTP: [`openai_compatible.py`](src/abstractvision/backends/openai_compatible.py)
  - Local Diffusers: [`huggingface_diffusers.py`](src/abstractvision/backends/huggingface_diffusers.py)
  - Local stable-diffusion.cpp / GGUF: [`stable_diffusion_cpp.py`](src/abstractvision/backends/stable_diffusion_cpp.py)
  - Local MLX-Gen backend for curated AbstractFramework MLX presets and Wan video: [`mflux.py`](src/abstractvision/backends/mflux.py)
- CLI for manual testing (`abstractvision cli`, legacy alias: `abstractvision repl`): [`abstractvision`](src/abstractvision/cli.py)
- Self-contained local Playground UI/API: [`playground/vision_playground.html`](playground/vision_playground.html) (docs: [`playground/README.md`](playground/README.md))

## How it fits together (diagram)

```mermaid
flowchart LR
  Caller[Python / CLI / AbstractCore] --> VM[VisionManager]
  VM --> BE[VisionBackend]
  BE --> VM
  VM -->|optional| Store[MediaStore]
  Store --> Ref[Artifact ref dict]
  VM -->|no store| Asset["GeneratedAsset (bytes + mime)"]
```

## Status (current backend support)

- Development status: **Alpha** (0.x). The public API is stable-by-design, but breaking changes may still happen and will be called out in `CHANGELOG.md`.
- What's new in 0.3.41: local video on NVIDIA cards. The Diffusers backend runs MiniMax-H3 (video with a synchronized stereo soundtrack) and Wan 2.2 on PyTorch pipelines of AbstractVision's own, from the packages MLX-Gen reads on Apple silicon. One 16 GB card runs MiniMax-H3: a 960x544 clip of 124 frames with its soundtrack takes 138 s on a GeForce RTX 5070 Ti with the model loaded (887 to 1096 s on an Apple M5 Max through MLX-Gen). Two cards work on the same clip at once, every transformer block on both, and give the identical clip in 79 s (181 s at 1344x768, against 342 s on one card). Wan 2.2 runs one of the two guidance evaluations of a step on each card (T2V-A14B and I2V-A14B: 20.4 s per step on two cards, 40.4 s on one). The same backend runs FLUX.2 [klein] 4B (2.9 s per 1024x1024 image with the model loaded), Z-Image Turbo and ERNIE-Image Turbo and restores images with SeedVR2, from the AbstractFramework 8-bit packages, which a plain model name (`flux2-klein-4b`, `z-image-turbo`, `ernie-image-turbo`) selects on an NVIDIA host. See [Video on NVIDIA cards](docs/video-on-nvidia.md), [Image models on NVIDIA cards](docs/images-on-nvidia.md) and [CHANGELOG.md](CHANGELOG.md#0341---2026-12-17).
- Checked on Linux without a GPU, Linux with an NVIDIA card and Apple silicon; the measured generation times per model are in [docs/benchmark.md](docs/benchmark.md).
- Built-in backends implement images (`text_to_image`, `image_to_image`) plus backend-dependent video (`text_to_video`, `image_to_video`).
- Local MLX-Gen supports `text_to_image` for curated FLUX.2, FLUX.3 Image Klein, Qwen Image, Z-Image, ERNIE Image Turbo, FIBO, and Bonsai ternary and binary models; supports `image_to_image` for FLUX.2 klein/base, FLUX.3 Image Klein, base Qwen Image, Z-Image, Qwen Image Edit, ERNIE Image Turbo, FIBO, and FIBO Edit models; supports Wan 2.2 TI2V plus task-specific Wan 2.2 A14B packages for local `text_to_video` and first-frame `image_to_video`, and `video_to_video` on Wan 2.2 T2V-A14B and Wan 2.1 VACE 1.3B; supports SeedVR2 video restoration (`video_upscale`, see [docs/api.md](docs/api.md#video-restoration-video_upscale)); and supports MiniMax-H3, video with a synchronized stereo soundtrack (`text_to_video` and first-frame `image_to_video`, with `soundscape` / `music`), from the gated `AbstractFramework/minimax-h3-*` packages. See [docs/api.md](docs/api.md#video-with-sound-minimax-h3).
- Local MLX-Gen `0.40.3+` exposes route-aware masked edit on validated Qwen 2511 edit routes, FLUX.2 klein and Z-Image Turbo through `mask`. It runs structured control (`control_image`) on `AbstractFramework/qwen-image-8bit` only, with the ControlNet side weights in the cache; any other model raises `CapabilityNotSupportedError` (`field="control_image"`).
- FLUX.3 Image Klein (`black-forest-labs/flux-3-image-klein`, `black-forest-labs/flux-3-image-klein-base`) also runs outside Apple silicon: the Diffusers backend runs it on a PyTorch pipeline of AbstractVision's own, which needs `diffusers>=0.42.0` and `transformers>=4.57.0` (see [FLUX.3 Image Klein](#flux3-image-klein)).
- MiniMax-H3 also runs on NVIDIA cards (CUDA): the Diffusers backend runs it on a PyTorch pipeline of AbstractVision's own (`--provider diffusers`), from the same gated `AbstractFramework/minimax-h3-8bit`, `-4bit` and `-bf16` packages or the `MiniMaxAI/MiniMax-H3` repository, with the same schedules (`base_model`), soundtrack options and `memory_mode` values. It needs `diffusers>=0.40.0` (see [MiniMax-H3 on the Diffusers backend](docs/reference/backends.md#minimax-h3-a-pipeline-of-abstractvisions-own); placement and measured speed: [Video on NVIDIA cards](docs/video-on-nvidia.md)).
- Wan 2.2 also runs on NVIDIA cards (CUDA): the Diffusers backend runs TI2V-5B (`text_to_video` and `image_to_video`), T2V-A14B (`text_to_video`) and I2V-A14B (`image_to_video`) on a PyTorch pipeline of AbstractVision's own (`--provider diffusers`), from the same `AbstractFramework/wan2.2-...-diffusers-8bit` and `-bf16` packages or the official `Wan-AI` Diffusers repositories, with the same per-model defaults as MLX-Gen. The clips are silent MP4 files. It needs `diffusers>=0.35.0` (see [Wan 2.2 on the Diffusers backend](docs/reference/backends.md#wan-22-a-pipeline-of-abstractvisions-own)).
- Local MLX-Gen exposes a shared `lora_adapters` contract across `text_to_image`, `image_to_image`, `text_to_video`, and `image_to_video`. Route-level LoRA truth stays backend-owned and is surfaced through provider catalogs as `supports_lora`, `lora_status`, `lora_target_roles`, and `lora_validation_profile`.
- Local Diffusers `text_to_video` remains experimental and is temporarily disabled from the normal local runtime surfaces pending [`docs/backlog/planned/0023_local_runtime_capability_quarantine_for_glm_mflux_and_t2v.md`](docs/backlog/planned/0023_local_runtime_capability_quarantine_for_glm_mflux_and_t2v.md).
- Remote `text_to_video` / `image_to_video` are also supported through the OpenAI-compatible backend **when** endpoints are configured.
- `multi_view_image` is part of the public API (`VisionManager.generate_angles`) but no built-in backend implements it yet.

Details: [`docs/reference/backends.md`](docs/reference/backends.md).

## Installation

One line, no admin rights, no Python needed beforehand:

```bash
# macOS / Linux
curl -LsSf https://abstractframework.ai/vision/install.sh | sh
```

```powershell
# Windows
powershell -ExecutionPolicy ByPass -c "irm https://abstractframework.ai/vision/install.ps1 | iex"
```

It installs AbstractVision alone as a uv tool (the `abstractvision` command, Python 3.12
through uv) and picks the profile for the machine: `apple` (Apple Silicon, macOS 14+: MLX-Gen
and Diffusers), `gpu` (NVIDIA or ROCm: Diffusers on PyTorch) or `light` (the CLI and the
OpenAI-compatible backend; no local generation). On Linux without a GPU,
`curl -LsSf https://abstractframework.ai/vision/install.sh | sh -s -- --profile gpu` generates
locally on the processor. Prebuilt wheels only: on Apple Silicon `stable-diffusion-cpp-python` is
left out (PyPI has only its source build); GGUF models run through stable-diffusion.cpp's
`sd-cli`, which AbstractVision downloads itself at the first GGUF generation. Run the line again
to upgrade. Profiles, options and what is left out:
[One-line install](docs/getting-started.md#one-line-install).

Or with pip, in your own environment:

```bash
pip install abstractvision            # light: no dependency
pip install "abstractvision[apple]"   # Apple Silicon
pip install "abstractvision[gpu]"     # NVIDIA / Linux
```

The MLX-Gen extras (`mlx-gen`, `mflux`, `apple`, `all`, `all-apple`) install `mlx-gen>=0.41.1,<0.42.0` and,
on macOS, `mlx>=0.32.4`. Upgrade with the extra (`pip install -U "abstractvision[apple]"`): an upgrade without it
keeps the installed mlx-gen and MLX, and the MLX-Gen backend then refuses them at the first model load
([Troubleshooting](docs/troubleshooting.md#mlx-gen-refuses-the-installed-mlx-gen-or-mlx-version)).

The base install is lightweight. It includes the shared API, capability
registry, artifact helpers, CLI, AbstractCore plugin entry point, and the
stdlib OpenAI-compatible HTTP backend. Local inference runtimes are explicit
extras.

Optional extras:

| Extra | Use |
|---|---|
| `abstractvision[openai]` | Official OpenAI provider intent marker; no SDK dependency today. |
| `abstractvision[openai-compatible]` | Generic local/remote OpenAI-shaped endpoint intent marker; stdlib-only today. |
| `abstractvision[models]` | Curated Hugging Face download helpers for cache-backed local quantized vision model presets. |
| `abstractvision[diffusers]` | Install Torch/Diffusers and related packages for local Diffusers generation. |
| `abstractvision[huggingface]` | Compatibility alias for callers that still request the historical Diffusers extra. |
| `abstractvision[sdcpp]` | Install `stable-diffusion-cpp-python` for the pip binding fallback. |
| `abstractvision[mlx-gen]` | Install the optional MLX-Gen image/video runtime, validated on Apple Silicon. The extra also installs on Linux, where it is not validated yet (see [backlog 030](docs/backlog/planned/030_gpu_parity_with_mlx_gen.md)). |
| `abstractvision[mflux]` | Compatibility alias for the MLX-Gen runtime. |
| `abstractvision[local]` | Convenience for the Diffusers + `sdcpp` local runtime stack. Add `abstractvision[mlx-gen]` or use `abstractvision[all]` / `abstractvision[all-apple]` when you also want MLX-Gen. |
| `abstractvision[all]` | All runtime backend dependencies, without contributor tooling. |
| `abstractvision[apple]` / `abstractvision[all-apple]` | Native macOS Python profile: Diffusers/Torch MPS, stable-diffusion.cpp bindings, and MLX-Gen. |
| `abstractvision[gpu]` | NVIDIA/Linux local profile: Diffusers/Torch, no MLX. Install a CUDA/ROCm-enabled PyTorch wheel when needed. |
| `abstractvision[all-gpu]` | Full NVIDIA local profile: Diffusers/Torch and stable-diffusion.cpp bindings (not on Windows, where PyPI has only its source build), no MLX. Add `abstractvision[mlx-gen]` explicitly if you want to try MLX-Gen on Linux. |
| `abstractvision[abstractcore]` | Compatibility marker only; AbstractCore is still supplied by the host application. |

`stable-diffusion-cpp-python` is currently constrained below `0.4.6` because
that release's source distribution is missing vendored CMake files required by
native Linux builds.

Contributor-only extras:

| Extra | Use |
|---|---|
| `abstractvision[diffusers-dev]` / `abstractvision[huggingface-dev]` | Looser dependency pins for newer/unreleased Diffusers pipelines; install Diffusers `main` separately if needed. |
| `abstractvision[test]` | Local test dependencies. |
| `abstractvision[docs]` | Documentation build tooling. |
| `abstractvision[dev]` | Full contributor workflow: tests, docs, build, lint, formatting, and pre-commit. Do not use this as an application runtime profile. |

Note (CUDA): on Windows, `pip install "abstractvision[diffusers]"` installs PyPI's CPU-only PyTorch build; for an NVIDIA GPU, install a CUDA-enabled PyTorch build first (see <https://pytorch.org/get-started/locally/>; the one-line installer picks it for the driver). On Linux, PyPI's PyTorch is the CUDA 13 build (NVIDIA driver 580 or newer, compute capability 7.5 or newer). Verify `torch.cuda.is_available()` is `True`.

AbstractCore is not installed by AbstractVision. When an AbstractCore application
has AbstractVision installed in the same environment, AbstractCore can discover
the plugin entry point and use the integration modules lazily.

If you hit “missing pipeline class” errors for newer model families, see [`docs/getting-started.md`](docs/getting-started.md). In that case you may need Diffusers from source (`main`):

```bash
pip install -U "abstractvision[diffusers-dev]"
pip install -U "git+https://github.com/huggingface/diffusers@main"
```

For local development from a repo checkout:

```bash
pip install -e ".[dev]"
```

## Usage

Start here:
- Getting started: [`docs/getting-started.md`](docs/getting-started.md)
- FAQ: [`docs/faq.md`](docs/faq.md)
- Troubleshooting: [`docs/troubleshooting.md`](docs/troubleshooting.md)
- API reference: [`docs/api.md`](docs/api.md)
- Architecture: [`docs/architecture.md`](docs/architecture.md)
- Capability registry + catalog policy: [`docs/reference/capabilities-registry.md`](docs/reference/capabilities-registry.md), [`docs/adr/README.md`](docs/adr/README.md)
- Docs index: [`docs/README.md`](docs/README.md)

### First Apple-local MLX model

For Apple-first local MLX-Gen image generation, prefer the AbstractFramework
MLX-Gen q4 presets first. They are published in the
[AbstractFramework/mlx-gen Hugging Face collection](https://huggingface.co/collections/AbstractFramework/mlx-gen/)
and are the default recommendation for local memory efficiency. q8 variants are
also listed as separate model repos and should be selected explicitly when quality is more important
than memory footprint. Qwen and ERNIE q4 prepared folders can mix q4 and q8
components, but they remain the default prepared choice.

The downloader stores curated presets in the Hugging Face cache and imports
older `~/models/<preset>` trees into it on first use. Generation stays
cache-only unless you explicitly enable runtime downloads. `catalog` and
`show-model` give each download's access (whether its repository is gated),
its cache state as a local look sees it (with its size on disk) and the memory
modes this machine can run; for MLX-Gen packages with published measurements,
`show-model` adds the peak memory of each mode. `download` plans from the
Hugging Face listings before it writes anything, for every repository it
fetches from (the package, a GGUF bundle's text encoder and VAE, the adapter of
a `--base-model` schedule): how many files are already complete in the cache,
how many are to fetch and their size, and whether they fit on the cache disk
(a partial file's bytes count as already there). It then fetches only the files
to fetch, from the commit the listing named; after an interruption the same
command fetches the rest. `--dry-run` prints the plan without downloading. See
[Downloads](docs/reference/configuration.md#downloads).

```bash
pip install "abstractvision[models,mlx-gen]"
abstractvision model-presets
abstractvision catalog --provider mlx-gen
abstractvision show-model AbstractFramework/qwen-image-edit-2511-8bit
abstractvision show-model AbstractFramework/wan2.2-ti2v-5b-diffusers-8bit
abstractvision adapters --provider mlx-gen --model AbstractFramework/qwen-image-edit-2509-8bit --task image_to_image
# Tip: `--provider mlx-gen` implies `--target mlx` (you usually set one or the other).
# Use `catalog` to browse available downloadable models, then `show-model` for the exact route
# contract, defaults, tasks, and LoRA support truth of one selected model.
# Use `adapters` to inspect locally cached overlays for one model/task route.
abstractvision download AbstractFramework/flux.2-klein-4b-4bit --provider mlx-gen
abstractvision download AbstractFramework/qwen-image-2512-4bit --provider mlx-gen
abstractvision download AbstractFramework/qwen-image-edit-2511-4bit --provider mlx-gen
abstractvision download AbstractFramework/z-image-turbo-4bit --provider mlx-gen
abstractvision download AbstractFramework/ernie-image-turbo-8bit --provider mlx-gen
abstractvision download briaai/FIBO --provider mlx-gen
abstractvision download briaai/Fibo-lite --provider mlx-gen
abstractvision download briaai/Fibo-Edit --provider mlx-gen
abstractvision download prism-ml/bonsai-image-ternary-4B-mlx-2bit --provider mlx-gen
abstractvision download Wan-AI/Wan2.2-TI2V-5B-Diffusers --provider mlx-gen
abstractvision download AbstractFramework/wan2.2-ti2v-5b-diffusers-8bit --provider mlx-gen
abstractvision download AbstractFramework/wan2.2-t2v-a14b-diffusers-8bit --provider mlx-gen
abstractvision download AbstractFramework/wan2.2-i2v-a14b-diffusers-8bit --provider mlx-gen
abstractvision download AbstractFramework/seedvr2-3b-8bit --provider mlx-gen
# MiniMax-H3 (video with sound): gated, accept the licence on the package page first.
# The model id fetches the recommended 8-bit package; --base-model also caches the Turbo adapter.
# `--allow-non-8bit` fetches the MiniMaxAI/MiniMax-H3 source repository itself instead.
abstractvision show-model MiniMaxAI/MiniMax-H3
abstractvision download MiniMaxAI/MiniMax-H3 --base-model minimax-h3-turbo-544p --dry-run
abstractvision download MiniMaxAI/MiniMax-H3 --base-model minimax-h3-turbo-544p
# On an NVIDIA card the same commands fetch the same packages for the Diffusers backend, which runs them:
abstractvision t2v --provider diffusers --model AbstractFramework/minimax-h3-8bit --base-model minimax-h3-turbo-544p "A red fox trots through fresh snow at dawn." --soundscape "Paws in dry snow, faint wind." --music "Sparse piano."
abstractvision t2i --provider mlx-gen --model AbstractFramework/flux.2-klein-4b-4bit "a product photo of a matte black espresso machine" --steps 4 --guidance-scale 1.0
abstractvision t2i --provider mlx-gen --model AbstractFramework/flux.2-klein-4b-8bit "a product photo of a matte black espresso machine" --steps 4 --guidance-scale 1.0
abstractvision i2i --provider mlx-gen --model AbstractFramework/qwen-image-edit-2511-4bit --image ./input.png "replace the background with a clean white studio setup" --steps 20 --guidance-scale 2.5 --strength 0.75
abstractvision i2i --provider mlx-gen --model AbstractFramework/qwen-image-edit-2511-4bit --image ./input.png --reference-image ./style.png "apply the style reference while preserving the subject" --progress
abstractvision t2i --provider mlx-gen --model briaai/FIBO "a studio product photo of a white ceramic mug with the AbstractFramework logo" --steps 50 --guidance-scale 4.0
abstractvision t2i --provider mlx-gen --model prism-ml/bonsai-image-ternary-4B-mlx-2bit "a bonsai tree in a quiet ceramic studio" --steps 4 --guidance-scale 1.0
abstractvision i2i --provider mlx-gen --model briaai/Fibo-Edit --image ./input.png "remove the background and keep the object edges clean" --steps 20 --guidance-scale 4.0
abstractvision upscale --provider mlx-gen --model AbstractFramework/seedvr2-3b-8bit --image ./input.png --resolution 2x --softness 0.25 --open
abstractvision t2v --provider mlx-gen --model AbstractFramework/wan2.2-t2v-a14b-diffusers-8bit "a red fox walking through a snowy forest, cinematic" --width 480 --height 240 --frames 41 --fps 10 --steps 20 --guidance-scale 4.0 --guidance-2 3.0
abstractvision i2v --provider mlx-gen --model AbstractFramework/wan2.2-i2v-a14b-diffusers-8bit --image ./first-frame.png "slow camera push-in" --width 480 --height 240 --frames 41 --fps 10 --steps 20 --guidance-scale 3.5 --guidance-2 3.5
# On an NVIDIA card the Diffusers backend runs the same Wan 2.2 packages:
abstractvision download AbstractFramework/wan2.2-t2v-a14b-diffusers-8bit
abstractvision download AbstractFramework/wan2.2-i2v-a14b-diffusers-8bit
abstractvision t2v --provider diffusers --model AbstractFramework/wan2.2-t2v-a14b-diffusers-8bit "a red fox walking through a snowy forest, cinematic" --guidance-scale 4.0 --guidance-2 3.0
abstractvision i2v --provider diffusers --model AbstractFramework/wan2.2-i2v-a14b-diffusers-8bit --image ./first-frame.png "slow camera push-in"
```

For a complete local MLX-Gen gallery with copy-paste commands and bundled
generated outputs, see [MLX-Gen local examples](docs/mlx-gen-local-examples.md).

Select q4 or q8 by using the exact published model id, for example
`AbstractFramework/flux.2-klein-4b-4bit` or
`AbstractFramework/flux.2-klein-4b-8bit`. Quantization is metadata of the
published model folder, not a generation-time override. An id that names a
precision (`-8bit`, `-4bit`, `-bf16`) runs exactly that package: when it is
not cached it is refused (or downloaded where downloads are allowed), never
replaced by another cached package of the same model.

The shipped MLX-Gen backend currently supports curated q4/q8 prepared folders
for `flux2-klein-4b`, `flux2-klein-9b`, `flux2-klein-base-4b`,
`flux2-klein-base-9b`, `qwen-image`, `qwen-image-edit`, `z-image`, and
`z-image-turbo` families, plus the q4/q8 `ernie-image-turbo` prepared folders.
MLX-Gen `0.40.3+` also runs official runtime snapshots such as `briaai/FIBO`,
`briaai/Fibo-lite`, `briaai/Fibo-Edit`, `briaai/Fibo-Edit-RMBG`, and
`Wan-AI/Wan2.2-TI2V-5B-Diffusers`, the prepared TI2V package
`AbstractFramework/wan2.2-ti2v-5b-diffusers-8bit`, and prepared Wan 2.2 A14B video packages
such as `AbstractFramework/wan2.2-t2v-a14b-diffusers-8bit` and
`AbstractFramework/wan2.2-i2v-a14b-diffusers-8bit`. It also supports SeedVR2
single-image upscaling through the official `ByteDance-Seed/SeedVR2-3B` and
`ByteDance-Seed/SeedVR2-7B` bases plus the canonical
`AbstractFramework/seedvr2-{3b,7b}-{8bit,4bit}` prepared packages. Use
`AbstractFramework/seedvr2-3b-8bit` by default, `AbstractFramework/seedvr2-7b-8bit`
when memory allows, and q4 variants only when memory is tight. The default
upscale request uses `--resolution 2x` and `--softness 0.25`; pass an integer
`--resolution` for a target shortest edge. `--scale` remains accepted as a
friendly scale-factor alias when `--resolution` is omitted. `--quantize` is only
needed for official/source weights. MLX-Gen `0.40.4+` runs the two official
Bonsai checkpoints, `prism-ml/bonsai-image-ternary-4B-mlx-2bit` (ternary 2-bit)
and `prism-ml/bonsai-image-binary-4B-mlx-1bit` (binary 1-bit): pre-packed
checkpoints, not q4/q8 prepared folders; use the exact repo id and keep guidance
at 1.0. MLX-Gen `0.41.0+` runs FLUX.3 Image Klein from the gated AbstractFramework
packages of the distilled model (`AbstractFramework/flux-3-image-klein-8bit`,
`-4bit`, `-bf16`) or from the official 16-bit repositories (see
[FLUX.3 Image Klein](#flux3-image-klein)). `image_to_image` is implemented for FLUX.2
klein/base, FLUX.3 Image Klein, base Qwen Image and Z-Image (latent, at strength 0.4 unless set;
Z-Image Turbo also takes a mask), Qwen Image Edit, ERNIE Image Turbo, FIBO, and
FIBO Edit models; Python
`image_strength=` selects FLUX.2's latent route.
FLUX.2 klein and Qwen Image Edit outpaint and reframe with `outpaint_padding=` /
`reframe_padding=` (see [docs/api.md](docs/api.md#outpaint-and-reframe)).
FLUX.2 and Qwen Image Edit 2509/2511 can accept additional references with
`--reference-image` (or Python `reference_images=[...]`) for
multi-reference edits. FIBO Edit snapshots support mask inputs where the runtime
supports them, and `AbstractFramework/qwen-image-edit-2511-8bit` and FLUX.2
klein support route-aware masked edits. Edit inputs fail closed when the selected route
does not advertise the matching runtime capability, and a structured control
image (`--control-image`, Python `control_image=`) runs on
`AbstractFramework/qwen-image-8bit` only. Edit strength is passed as
`strength` and normalized to MLX-Gen's `image_strength` parameter where the
runtime supports it. For video,
prefer the prepared TI2V-5B or task-specific Wan 2.2 A14B packages when memory
allows. TI2V-5B should be run at `832x480` / `480x832` or above in practice;
the bundled proof page validates the route at `832x480` with `flow_shift=3.0`.
Wan A14B dimensions must be multiples of 16 and can still be smoke-tested at
`480x240`. Wan A14B uses two guidance stages: `guidance_scale` is the primary/high-noise guidance,
and `guidance_2` (`--guidance-2`) is the second-stage/low-noise guidance.
Registry defaults are `4.0` + `3.0` for T2V and `3.5` + `3.5` for I2V; omit
`guidance_2` for single-stage video models.

### FLUX.3 Image Klein

Black Forest Labs' FLUX.3 Image Klein generates images from text and edits with
up to 10 images, from the two official repositories:

| Model id | Default steps | Guidance | Negative prompt |
|---|---|---|---|
| `black-forest-labs/flux-3-image-klein` (distilled) | 16 | none: leave `--guidance-scale` unset | not taken |
| `black-forest-labs/flux-3-image-klein-base` | 50 | 3.5 | taken |

Both repositories are gated under the FLUX Kommunity License v1.0: accept it on
the model page while logged in to Hugging Face before downloading. The licence
allows non-commercial use; a user or organisation under US$5M of annual revenue
may also use the outputs commercially, with content filtering or review before
release and AI disclosure where the law requires it. `abstractvision show-model`
prints the full summary.

On Apple silicon MLX-Gen runs it (`mlx-gen>=0.41.1`); on other hosts the
Diffusers backend runs it on a PyTorch pipeline of AbstractVision's own, which
needs `diffusers>=0.42.0` and `transformers>=4.57.0`.

On Apple silicon, MLX-Gen runs the distilled model from AbstractFramework
packages, gated under the same licence (accept it on each package page):

| Package | Weights |
|---|---|
| `AbstractFramework/flux-3-image-klein-8bit` (recommended) | 8-bit transformer and text encoder, bfloat16 autoencoder |
| `AbstractFramework/flux-3-image-klein-4bit` | a mixed-width package, not a uniform 4-bit one: 6-bit transformer, 4-bit text encoder, bfloat16 autoencoder |
| `AbstractFramework/flux-3-image-klein-bf16` | bfloat16 throughout |

`abstractvision download flux3-image-klein` fetches the 8-bit package on Apple
silicon; add `--bits 4` or `--bits 16`, or name the package id, to fetch
another. Run a package by its id: on MLX-Gen the key `flux3-image-klein` names
several packages and is refused as ambiguous. The official repository
(about 20 GB) is the source the Diffusers backend runs; MLX-Gen reads it too
(`download black-forest-labs/flux-3-image-klein --provider mlx-gen`), and runs
the base model from its official repository.

```bash
abstractvision show-model black-forest-labs/flux-3-image-klein
abstractvision download flux3-image-klein
abstractvision t2i --provider mlx-gen --model AbstractFramework/flux-3-image-klein-8bit --seed 7 "$(cat caption.txt)" --open
abstractvision i2i --provider mlx-gen --model AbstractFramework/flux-3-image-klein-8bit --image ./photo.png --reference-image ./style.png "$(cat edit_caption.txt)" --open
# Other hosts: the Diffusers backend, from the official repository
abstractvision download black-forest-labs/flux-3-image-klein --provider diffusers
abstractvision t2i --provider diffusers --model black-forest-labs/flux-3-image-klein --seed 7 "$(cat caption.txt)" --open
```

The model is trained on full scene captions, so a short prompt gives generic
images. Write the medium and style, the scene, the lighting and the camera, then
each subject with its colours, materials and position, for example:

```text
Full-color outdoor photograph of a small red wooden fishing boat moored at a stone quay in the early morning, soft
overcast light, eye-level view from the quay. In the foreground, coiled ropes and a blue plastic crate sit on the wet
stones. The boat has a white cabin with a round window and a faded number painted on its bow. In the background, a row
of pale houses with grey slate roofs lines the harbour under a pale grey sky.
```

Through the AbstractCore plugin, `t2i(..., enhance_prompt=True)` has the host's
language model write that caption from a short prompt.

Both engines take plain LoRA adapters through the shared `--lora` /
`lora_adapters` options, in Diffusers / PEFT or Black Forest Labs / ai-toolkit /
ComfyUI key layouts; few-step adapters with their own output heads,
distillation extracts, LoKr and DoRA are refused with the reason:

```bash
abstractvision t2i --provider mlx-gen --model AbstractFramework/flux-3-image-klein-8bit --lora ./adapters/watercolor.safetensors --lora-scale 0.8 --seed 7 "$(cat caption.txt)" --open
```

The full guide, with adapters and measured times and memory:
[FLUX.3 Image Klein](docs/getting-started.md#41-flux3-image-klein).

### Wan video sizes and memory

Each Wan video model has its own default generation size, chosen for speed and
memory. Every request can override `width`, `height`, `num_frames`, `fps` and
`steps` (CLI `--width/--height/--frames/--fps/--steps`, Python keyword
arguments, or the AbstractCore/Gateway video options):

| Model | Default size | Frames @ fps | Steps | Peak memory at the default (measured) |
|---|---|---|---|---|
| Wan 2.2 TI2V-5B (`AbstractFramework/wan2.2-ti2v-5b-diffusers-8bit`) | 832x480 | 121 @ 24 (5 s) | 50 | 16.6 GiB |
| Wan 2.2 T2V-A14B (`AbstractFramework/wan2.2-t2v-a14b-diffusers-8bit`) | 832x480 | 81 @ 16 (5 s) | 40 | 38.3 GiB |
| Wan 2.2 I2V-A14B (`AbstractFramework/wan2.2-i2v-a14b-diffusers-8bit`) | 832x480 | 81 @ 16 (5 s) | 40 | 38.4 GiB |

The MLX-Gen backend decodes Wan video in overlapping spatial tiles, which keeps
the VAE decode below the denoising peak; pass `extra={"vae_tiling": False}`
(CLI `--no-vae-tiling`) to decode whole frames at once. Figures are MLX
allocator peaks measured with AbstractVision/mlx-gen 0.38 on Apple silicon;
see [docs/faq.md](docs/faq.md#how-much-memory-does-wan-video-need) for other
sizes.

On NVIDIA cards the Diffusers backend gives the same Wan models the same default size, frame count,
frame rate and steps. It has no `vae_tiling` option and refuses it.

Every generation request also takes `memory_mode` (CLI `--memory-mode`,
process default `ABSTRACTVISION_MEMORY_MODE`): `"low"` runs MLX-Gen in its
low-RAM mode, Diffusers on CUDA with model CPU offload and stable-diffusion.cpp
with CPU offload of its parameters; `"lowest"` runs MLX-Gen with block
streaming (MiniMax-H3) and Diffusers on CUDA with sequential CPU offload.
MiniMax-H3 and Wan 2.2 on the Diffusers backend take the three modes of their own pipelines. A mode
the provider cannot honour is refused. See
[docs/api.md](docs/api.md#memory-modes-memory_mode).

### Shared LoRA adapters

AbstractVision exposes one shared LoRA adapter request shape across Python,
CLI, and the AbstractCore plugin:

- Python: `lora_adapters=[LoRAAdapterSpec(...)]`
- CLI: repeated `--lora`, `--lora-scale`, `--lora-weight-name`,
  `--lora-subfolder`, `--lora-adapter-name`, and `--lora-target-role`
- Zero adapters means a base-model run; repeated flags let you stack one or more adapters in order
- Provider catalogs: `supports_lora`, `lora_status`, `lora_target_roles`,
  `lora_validation_profile`

Example CLI commands:

```bash
abstractvision t2i \
  --provider mlx-gen \
  --model AbstractFramework/qwen-image-2512-8bit \
  --lora prithivMLmods/Qwen-Image-2512-Pixel-Art-LoRA:Qwen-Image-2512-Master-Pixel-Art-LoRA.safetensors \
  --lora-scale 1.0 \
  --steps 20 \
  --guidance-scale 5.0 \
  --progress \
  "Pixel art astronaut floating above Earth"

abstractvision t2v \
  --provider mlx-gen \
  --model AbstractFramework/wan2.2-ti2v-5b-diffusers-8bit \
  --lora AlekseyCalvin/HSToric_Color_Wan2.2_5B_LoRA_BySilverAgePoets:HSToric_color_Wan22_5b_LoRA.safetensors \
  --lora-scale 0.8 \
  --lora-target-role transformer \
  --width 832 \
  --height 480 \
  --frames 17 \
  --fps 16 \
  --steps 20 \
  --flow-shift 3.0 \
  --progress \
  "HST style HD film, early 1900s, autochrome, analog cinema. A horse-drawn carriage crossing a snowy town square at dusk, pedestrians in wool coats, historical street lamps glowing, gentle cinematic motion."

abstractvision i2i \
  --provider mlx-gen \
  --model AbstractFramework/qwen-image-edit-2509-8bit \
  --image ./input.png \
  --lora lightx2v/Qwen-Image-Lightning:Qwen-Image-Edit-2509/Qwen-Image-Edit-2509-Lightning-8steps-V1.0-bf16.safetensors \
  --lora dx8152/Qwen-Edit-2509-Multiple-angles:镜头转换.safetensors \
  --lora-scale 1.0 \
  --lora-scale 0.9 \
  --steps 8 \
  --guidance-scale 1.0 \
  --progress \
  "Use the source starfighter as the same object. Re-render it from behind and slightly above, banking left over the snowy canyon, keeping the same vehicle identity and environment."
```

Wan LoRA routes may require explicit target roles. TI2V-5B uses one role,
`transformer`. A14B routes use two roles,
`high_noise_transformer` and `low_noise_transformer`. AbstractVision passes the
roles through unchanged instead of guessing.

Quantization guidance for Lightning LoRAs:

- The upstream LightX2V Qwen Lightning docs warn against pairing a BF16-trained
  Lightning LoRA with the raw unscaled FP8 Qwen base
  (`qwen_image_fp8_e4m3fn.safetensors`); that mix can produce grid artifacts.
  Use the fp8-trained Lightning LoRA variant on that raw FP8 base, or use a
  scaled FP8/BF16-compatible base with the BF16-trained Lightning LoRA instead.
  See:
  <https://github.com/ModelTC/LightX2V-Qwen-Image-Lightning#-using-lightning-loras-with-fp8-models>
- AbstractVision does not currently surface that raw unscaled Qwen FP8 base as
  a first-class local route. For local LoRA-heavy Qwen and Wan runs through the
  MLX-Gen backend, prefer the curated `...-8bit` prepared model routes when
  memory allows. q4 routes remain available for tighter memory budgets.

Diffusers still accepts legacy `extra["loras"]`, `extra["loras_json"]`,
`extra["lora"]`, and `extra["lora_json"]` payloads for compatibility, but new
callers should use the typed shared contract.

Inspect one exact route before long LoRA runs:

```bash
abstractvision show-model AbstractFramework/wan2.2-ti2v-5b-diffusers-8bit
abstractvision adapters --provider mlx-gen --model AbstractFramework/wan2.2-ti2v-5b-diffusers-8bit --task text_to_video --json
```

### Batch generation

AbstractVision also exposes a public batch surface above the exact single-run
requests:

- Python: `generate_image_batch(...)`, `edit_image_batch(...)`,
  `generate_video_batch(...)`, `image_to_video_batch(...)`
- CLI: `--count` plus optional explicit `--seeds`

Examples:

```bash
abstractvision t2i \
  --provider mlx-gen \
  --model AbstractFramework/qwen-image-2512-8bit \
  --count 2 \
  --seeds 2512,2513 \
  --lora prithivMLmods/Qwen-Image-2512-Pixel-Art-LoRA:Qwen-Image-2512-Master-Pixel-Art-LoRA.safetensors \
  --lora-scale 1.0 \
  --width 768 \
  --height 768 \
  --steps 20 \
  --guidance-scale 5.0 \
  --progress \
  "Pixel art isometric research outpost on an icy exoplanet at blue hour, tiny service drones, crisp tiles, retro RPG palette"

abstractvision t2v \
  --provider mlx-gen \
  --model AbstractFramework/wan2.2-ti2v-5b-diffusers-8bit \
  --count 2 \
  --seeds 6201,6202 \
  --width 832 \
  --height 480 \
  --frames 9 \
  --fps 8 \
  --steps 4 \
  --guidance-scale 4.0 \
  --flow-shift 3.0 \
  --progress \
  "A paper lantern drifting across a quiet snowy street, slow stable camera, soft evening light"
```

SeedVR2 model selection:

| Model id | Use when |
| --- | --- |
| `AbstractFramework/seedvr2-3b-8bit` | Default upscaler: lowest-friction q8 package. |
| `AbstractFramework/seedvr2-7b-8bit` | Higher-quality 7B upscaling when memory allows. |
| `AbstractFramework/seedvr2-3b-4bit` | Lower-memory 3B package. |
| `AbstractFramework/seedvr2-7b-4bit` | Lower-memory 7B package. |
| `ByteDance-Seed/SeedVR2-3B` / `ByteDance-Seed/SeedVR2-7B` | Official source weights; pass `--quantize 8` or `--quantize 4` when runtime quantization is needed. |

If you already have a prepared MLX-Gen folder, pass the folder directly as the
model. AbstractVision infers the SeedVR2 base from names such as
`seedvr2-7b-8bit`:

```bash
abstractvision upscale \
  --provider mlx-gen \
  --model /path/to/seedvr2-7b-8bit \
  --image ./input.png \
  --resolution 2x \
  --softness 0.25 \
  --open
```

One-shot `t2i`, `i2i`, `t2v`, and `i2v` commands store results in the local
asset store and print an artifact ref followed by the local content path. Use
`--open` when you want the generated output opened after storage, or
`--store-dir <dir>` to choose the asset store directory.
Image dimensions are provider/model-specific. `width`/`height` are optional
request overrides; when omitted, AbstractVision lets the selected backend use
its own default or `auto` behavior. Do not treat `512x512` as a universal
default: some older/local models accept it, while newer OpenAI-compatible image
models may only accept larger provider-declared sizes such as `1024x1024`,
`1024x1536`, `1536x1024`, or `auto`. If you pass `--width`/`--height`, the
backend may reject unsupported combinations.
MLX-Gen video and upscale commands report denoise-step progress on stderr by
default; video progress also includes frame context. Pass `--no-progress` when
you need quiet output. MLX-Gen image generation/edit commands are quiet by
default and accept `--progress` for step progress.

Stable Diffusion does not currently have a curated MLX-Gen q4/q8 preset in
AbstractVision, so full Diffusers downloads remain explicit.

Install the Diffusers runtime extra, download a Diffusers snapshot, then select
the Diffusers backend explicitly:

```bash
pip install "abstractvision[models,diffusers]"
abstractvision catalog --provider diffusers
# Tip: `--provider diffusers` implies `--target diffusers` (you usually set one or the other).
abstractvision download stable-diffusion --provider diffusers
abstractvision download sd1.4 --provider diffusers
abstractvision download sd1.5-inpaint --provider diffusers
abstractvision download sdxl-base --provider diffusers
abstractvision download sdxl-inpaint --provider diffusers
abstractvision download sd3-medium --provider diffusers
abstractvision download sd3.5-large --provider diffusers
abstractvision download ernie-image --provider diffusers
abstractvision download qwen-image-edit-2511 --provider diffusers
abstractvision download flux2-dev --provider diffusers
export ABSTRACTVISION_BACKEND=diffusers
export ABSTRACTVISION_MODEL_ID=runwayml/stable-diffusion-v1-5
export ABSTRACTVISION_DIFFUSERS_DEVICE=auto
abstractvision cli
```

Notes:
- `abstractvision download qwen-image-edit-2511 --provider diffusers` downloads the curated official 16-bit Diffusers snapshot.
- `GLM-Image` remains in the packaged registry, but local Diffusers `GLM-Image` is temporarily disabled pending the follow-up tracked in [`docs/backlog/planned/0023_local_runtime_capability_quarantine_for_glm_mflux_and_t2v.md`](docs/backlog/planned/0023_local_runtime_capability_quarantine_for_glm_mflux_and_t2v.md).
- `CogVideoX-2b` downloads are still available for experimentation, but local `text_to_video` is currently marked experimental and disabled from the normal product surfaces.

For a fresh cache, you can also permit the interactive CLI to download missing files:

```bash
ABSTRACTVISION_DIFFUSERS_ALLOW_DOWNLOAD=1 abstractvision cli
```

More recommendations by VRAM: [`docs/getting-started.md`](docs/getting-started.md).

### Capability-driven model selection

```python
from abstractvision import VisionModelCapabilitiesRegistry

reg = VisionModelCapabilitiesRegistry()
assert reg.supports("runwayml/stable-diffusion-v1-5", "text_to_image")
assert reg.supports("Qwen/Qwen-Image-Edit-2511", "image_to_image")

print(reg.list_tasks())
print(reg.models_for_task("text_to_image"))
print(reg.models_for_task("image_to_image"))
```

### Backend wiring + generation (artifact outputs)

The base install is import-light and does not install Torch/Diffusers. Heavy
local backend modules are imported lazily (see [`src/abstractvision/backends/__init__.py`](src/abstractvision/backends/__init__.py)).
Install `abstractvision[diffusers]` for local Diffusers, or
`abstractvision[sdcpp]` for the optional stable-diffusion.cpp python binding
fallback.

```python
from abstractvision import LocalAssetStore, VisionManager, VisionModelCapabilitiesRegistry, is_artifact_ref
from abstractvision.backends import OpenAICompatibleBackendConfig, OpenAICompatibleVisionBackend

reg = VisionModelCapabilitiesRegistry()

backend = OpenAICompatibleVisionBackend(
    config=OpenAICompatibleBackendConfig(
        base_url="http://localhost:1234/v1",
        api_key="YOUR_KEY",      # optional for local servers
        model_id="REMOTE_MODEL", # optional (server-dependent)
    )
)

vm = VisionManager(
    backend=backend,
    store=LocalAssetStore(),         # enables artifact-ref outputs
    model_id="Qwen/Qwen-Image-Edit-2511",  # optional: capability gating
    registry=reg,                   # optional: reuse loaded registry
)

out = vm.generate_image("a cinematic photo of a red fox in snow")
assert is_artifact_ref(out)
print(out)  # {"$artifact": "...", "content_type": "...", ...}

png_bytes = vm.store.load_bytes(out["$artifact"])  # type: ignore[union-attr]
```

When installed next to AbstractCore, AbstractVision is also discovered as a
`llm.vision` capability plugin. The plugin defaults to the official OpenAI
image endpoint (`https://api.openai.com/v1`) and reads `OPENAI_API_KEY`.
Set `OPENAI_BASE_URL` when you need a local or remote compatible `/v1` server,
and use the same `OPENAI_API_KEY` bearer token if that endpoint requires auth.
Set `ABSTRACTVISION_BACKEND=openai-compatible` when you want to force
compatible-endpoint semantics. Set `ABSTRACTVISION_MODEL_ID`,
`OPENAI_IMAGE_MODEL_ID`, or `OPENAI_IMAGE_MODEL` when you need an explicit
image model (static default OpenAI model: `gpt-image-1`). AbstractVision does
not query provider `/models` catalogs to discover or select image models
automatically, but you can inspect them explicitly with
`abstractvision provider-models`, `VisionManager.list_provider_models(...)`,
or the AbstractCore plugin method `llm.vision.list_provider_models(...)`.
After inspection, set the model env var explicitly for newer provider models
when available to your account. Set `ABSTRACTVISION_BACKEND=mlx-gen`,
`ABSTRACTVISION_BACKEND=diffusers`, or `ABSTRACTVISION_BACKEND=sdcpp` when you
want AbstractCore to launch local AbstractVision generation directly. For
MLX-Gen, set `ABSTRACTVISION_MFLUX_MODEL=AbstractFramework/flux.2-klein-4b-4bit`
or use routed model ids such as
`mlx-gen/AbstractFramework/flux.2-klein-4b-4bit`. Legacy `mflux` provider values
remain accepted as compatibility aliases.

### Interactive testing (CLI)

```bash
abstractvision models
abstractvision provider-models --openai --task text_to_image
abstractvision provider-models --base-url http://localhost:1234/v1 --task text_to_image
abstractvision tasks
abstractvision show-model runwayml/stable-diffusion-v1-5

abstractvision cli
```

Inside the interactive CLI:

```text
/t2i "a watercolor painting of a lighthouse" --width 512 --height 512 --steps 10 --open
/i2i --image ./input.png "make it watercolor" --steps 20 --guidance-scale 6.5 --open
```

For a newer but still relatively small local model, try `black-forest-labs/FLUX.2-klein-4B` after installing Diffusers
from source (see [`docs/getting-started.md`](docs/getting-started.md)):

```text
/backend diffusers black-forest-labs/FLUX.2-klein-4B mps float16
/t2i "a product photo of a matte black espresso machine" --steps 4 --guidance-scale 1.0 --open
```

Local Diffusers `text_to_video` on vendor pipelines remains experimental and is
temporarily disabled from the normal bundled local surfaces. Wan 2.2 and
MiniMax-H3 run on pipelines of AbstractVision's own: through MLX-Gen on Apple
Silicon and through `--provider diffusers` on NVIDIA cards, for
`text_to_video` and `image_to_video`. Use the OpenAI-compatible backend for
remote video endpoints.

For local MLX-Gen generation (Apple-first validation):

```text
/backend mlx-gen AbstractFramework/flux.2-klein-4b-4bit
/t2i "a product photo of a matte black espresso machine" --steps 4 --guidance-scale 1.0 --open
/backend mlx-gen prism-ml/bonsai-image-ternary-4B-mlx-2bit
/t2i "a bonsai tree in a quiet ceramic studio" --steps 4 --guidance-scale 1.0 --open
/backend mlx-gen AbstractFramework/qwen-image-edit-2511-4bit
/i2i --image ./input.png "replace the background with a clean white studio setup" --steps 20 --guidance-scale 2.5 --strength 0.75 --open
/backend mlx-gen AbstractFramework/wan2.2-t2v-a14b-diffusers-8bit
/t2v "a red fox walking through a snowy forest, cinematic" --width 432 --height 240 --frames 41 --fps 10 --steps 20 --guidance-scale 4.0 --guidance-2 3.0 --open
/backend mlx-gen AbstractFramework/wan2.2-i2v-a14b-diffusers-8bit
/i2v --image ./first-frame.png "slow camera push-in" --width 432 --height 240 --frames 41 --fps 10 --steps 20 --guidance-scale 3.5 --guidance-2 3.5 --open
```

`/t2v` and `/i2v` show MLX-Gen denoise-step video progress by default; add
`--no-progress` to suppress progress output in scripts.

OpenAI-compatible server example:

```text
/backend openai http://localhost:1234/v1
/t2i "a watercolor painting of a lighthouse" --width 512 --height 512 --steps 10 --open
```

The CLI/REPL can also be configured via `ABSTRACTVISION_*` env vars; see [`docs/reference/configuration.md`](docs/reference/configuration.md).

### Local web playground

The playground is owned by AbstractVision and runs without AbstractCore. It is
a local/dev testing surface; use AbstractCore/Gateway for production routing,
authentication, and browser-origin policy.

```bash
abstractvision playground --port 8091
```

Open `http://127.0.0.1:8091/vision_playground.html`. The page and the API are served by the same process.

Current behavior:
- The UI is split into task tabs (`Text→Image`, `Image→Image`, `Text→Video`, and a placeholder `Image→Video` tab for later work).
- Each active task tab has its own model selector and unload button. Switching models in a tab unloads the current active backend first to free memory before loading the replacement.
- The Image→Image tab is enabled only for models that both advertise `image_to_image` in the packaged capability registry and remain enabled by the selected backend.
- MLX-Gen FLUX.2 klein/base, Qwen Image Edit, ERNIE Image Turbo, FIBO, and FIBO Edit models are surfaced for `Image→Image` edits when cached.
- The Text→Video tab is experimental in the playground UI. Use shell/REPL or AbstractCore for the most complete MLX-Gen Wan video controls.
- Model-specific request normalization happens at the API/backend layer, not just in the page.
- Local video export writes the generated frames into an MP4 with the `ffmpeg` on `PATH`, else with the one the `imageio-ffmpeg` package carries (installed with the Diffusers extras), else with PyAV.
- Response logs intentionally show only a shortened `b64_json` preview instead of the full base64 image payload.

One-shot commands pick this machine's local engine and FLUX.2 [klein] 4B when you give no provider, model or base
URL: MLX-Gen with the 8-bit package `AbstractFramework/flux.2-klein-4b-8bit` on Apple silicon, stable-diffusion.cpp
with the Q8_0 (8-bit) GGUF of `black-forest-labs/FLUX.2-klein-4B` on an NVIDIA card, Diffusers with that model's
16-bit pipeline (run in float32 on the processor) on a processor-only host. The command prints its choice and the
`abstractvision download` command that fetches it. A configured
`--base-url` (or `$OPENAI_BASE_URL`) selects the OpenAI-compatible HTTP backend instead, and `--provider` always wins:

```bash
abstractvision t2i --base-url http://localhost:1234/v1 "a studio photo of an espresso machine"
abstractvision i2i --base-url http://localhost:1234/v1 --image ./input.png "make it watercolor"
abstractvision t2i --provider diffusers --model qwen-image "a studio photo of an espresso machine"
```

#### Local GGUF via stable-diffusion.cpp

If you want to run GGUF diffusion models locally, use the stable-diffusion.cpp backend (`sdcpp`). Start with a
single-file Stable Diffusion model when possible; Qwen Image and FLUX GGUF component sets are heavier.

Recommended:
- `abstractvision` auto-installs `sd-cli` into `~/.abstractvision/bin` on first use (set `ABSTRACTVISION_SDCPP_AUTO_INSTALL=0` to disable).
- If you prefer python bindings: install `abstractvision[sdcpp]` (uses `stable-diffusion-cpp-python`).

Alternative (external executable): install `sd-cli` from <https://github.com/leejet/stable-diffusion.cpp/releases>.

In the REPL:

```text
/backend sdcpp /path/to/sd-v1-5.gguf /path/to/sd-cli
/t2i "a watercolor painting of a lighthouse" --width 512 --height 512 --steps 10 --open
```

Curated FLUX/Qwen GGUF bundle example:

```bash
abstractvision download flux2-klein-base-4b --provider sdcpp
abstractvision download qwen-image-edit-2511-gguf --provider sdcpp
```

```text
/backend sdcpp flux2-klein-base-4b /path/to/sd-cli
/t2i "a product photo of a matte black espresso machine" --steps 4 --guidance-scale 1.0 --sampling-method euler --diffusion-fa --offload-to-cpu --open
```

The package resolves the required VAE and text-encoder companions from the cache automatically for curated `sdcpp`
model keys. Manual component wiring remains available for advanced cases.

Extra flags are forwarded via `request.extra`. In CLI mode they are forwarded to `sd-cli`; in python bindings mode, keys are mapped to python binding kwargs when supported and unsupported keys are ignored.

### AbstractCore tool integration (artifact refs)

If you’re using AbstractCore tool calling, AbstractVision can expose vision tasks as tools:

```python
from abstractvision.integrations.abstractcore import make_vision_tools

tools = make_vision_tools(vision_manager=vm, model_id="Qwen/Qwen-Image-Edit-2511")
```

Install `abstractcore` in the host application environment when you use these helpers; it is not pulled in by AbstractVision.

## AbstractFramework ecosystem

AbstractVision is part of the **AbstractFramework** ecosystem and is designed to compose with:

- **AbstractFramework** (project hub): <https://github.com/lpalbou/AbstractFramework>
- **AbstractCore** (orchestration + tool calling): <https://github.com/lpalbou/abstractcore>
- **AbstractRuntime** (runtime services, including artifact storage): <https://github.com/lpalbou/abstractruntime>

In practice:
- AbstractVision standardizes *generative vision outputs* (image/video) behind `VisionManager`.
- AbstractCore can discover and use AbstractVision via the capability plugin (`src/abstractvision/integrations/abstractcore_plugin.py`) or you can expose vision tasks as tools (`src/abstractvision/integrations/abstractcore.py`).
- Artifact refs returned by AbstractVision are designed to travel across processes; `RuntimeArtifactStoreAdapter` bridges to an AbstractRuntime-style artifact store (`src/abstractvision/artifacts.py`).

## Project

- Release notes: [`CHANGELOG.md`](CHANGELOG.md)
- Contributing: [`CONTRIBUTING.md`](CONTRIBUTING.md)
- Security: [`SECURITY.md`](SECURITY.md)
- Acknowledgments: [`ACKNOWLEDGMENTS.md`](ACKNOWLEDGMENTS.md)
- Agent docs: [`llms.txt`](llms.txt) and [`llms-full.txt`](llms-full.txt)

## Requirements

- Python >= 3.9

## License

MIT License - see LICENSE file for details.

## Author

Laurent-Philippe Albou

## Contact

contact@abstractcore.ai
