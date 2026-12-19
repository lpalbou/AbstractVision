# AbstractVision documentation

This folder contains the user-facing documentation for `abstractvision`.

## Start here (new users)

1) [Project overview + quickstart](../README.md)  
2) [Getting started](getting-started.md) ([one-line install](getting-started.md#one-line-install); shell and interactive `t2i`/`i2i`; then Diffusers, MLX-Gen, [FLUX.3 Image Klein](getting-started.md#41-flux3-image-klein), GGUF, OpenAI-compatible HTTP, Playground)
3) [Architecture](architecture.md) (how the pieces fit together)

## Quick reference

- [FAQ](faq.md)
- [Platform check (measured speed on Linux processor, Linux NVIDIA, Apple silicon)](benchmark.md)
- [Video on NVIDIA cards](video-on-nvidia.md) (MiniMax-H3 and Wan 2.2 on CUDA: how the models fit on 16 GB cards, how two cards work on one clip, memory modes, measured speed on one card, two cards and Apple silicon)
- [Image models on NVIDIA cards](images-on-nvidia.md) (FLUX.2 [klein], Z-Image Turbo, ERNIE-Image Turbo and SeedVR2 from the AbstractFramework 8-bit packages on CUDA: commands and measured speed on one card and two)
- [Troubleshooting](troubleshooting.md)
- [API reference](api.md)
- [Architecture decisions](adr/README.md)
- [Backends](reference/backends.md)
- [MLX-Gen local examples](mlx-gen-local-examples.md) (current LoRA route proofs, progress logs, and generated assets)
- [Configuration (CLI/REPL env vars + flags)](reference/configuration.md)
- [Capability registries (models + adapters)](reference/capabilities-registry.md)
- [Artifacts (artifact refs + stores)](reference/artifacts.md)
- [AbstractCore integration (capability plugin + tools, `enhance_prompt`)](reference/abstractcore-integration.md)
- Agent-oriented docs: [`../llms.txt`](../llms.txt) and [`../llms-full.txt`](../llms-full.txt)

## AbstractFramework ecosystem

AbstractVision is part of the **AbstractFramework** ecosystem and is designed to compose with:

- **AbstractFramework** (project hub): <https://github.com/lpalbou/AbstractFramework>
- **AbstractCore** (orchestration + tool calling): <https://github.com/lpalbou/abstractcore>
- **AbstractRuntime** (runtime services, including artifact storage): <https://github.com/lpalbou/abstractruntime>

## Current implementation status (as shipped)

Public API surface: [`VisionManager`](../src/abstractvision/vision_manager.py) exposes:
- `generate_image` (`text_to_image`), `edit_image` (`image_to_image`)
- `generate_image_batch`, `edit_image_batch` (repeatable orchestration with explicit seed planning)
- `generate_video` (`text_to_video`), `image_to_video` (`image_to_video`) (backend-dependent)
- `generate_video_batch`, `image_to_video_batch` (repeatable orchestration with explicit seed planning)
- `generate_angles` (`multi_view_image`) (API exists; no built-in backend implements it yet)

Built-in backends implement:
- **Images**: Diffusers, stable-diffusion.cpp, MLX-Gen, OpenAI-compatible HTTP ([`../src/abstractvision/backends/`](../src/abstractvision/backends/))
- **Current local policy**: FLUX.3 Image Klein runs through MLX-Gen on Apple Silicon (the distilled model from the `AbstractFramework/flux-3-image-klein-8bit`, `-4bit` and `-bf16` packages, or either model from its official repository) and through a PyTorch pipeline of AbstractVision's own in the Diffusers backend elsewhere, with plain LoRA adapters on both. MLX-Gen supports curated q4/q8 image presets, Qwen/FIBO/FLUX.2 klein/Z-Image Turbo masked edits, a structured control image on `AbstractFramework/qwen-image-8bit` only, official FIBO image snapshots, SeedVR2 image upscaling and video restoration, shared LoRA adapters, and Wan 2.2 TI2V/A14B video (with `video_to_video` on T2V-A14B and Wan 2.1 VACE 1.3B). MLX-Gen is validated on Apple Silicon; the explicit `mlx-gen` extra also installs on Linux, where it is not validated yet (see [backlog 030](backlog/planned/030_gpu_parity_with_mlx_gen.md)), and the NVIDIA/Linux `gpu` / `all-gpu` profiles do not include it. Local Diffusers `text_to_video` is experimental and temporarily disabled from normal local surfaces.
- **Video**:
  - Wan 2.2 local `text_to_video` and first-frame `image_to_video` through MLX-Gen on Apple Silicon and, on NVIDIA cards, through a PyTorch pipeline of AbstractVision's own in the Diffusers backend ([backends](reference/backends.md#wan-22-a-pipeline-of-abstractvisions-own))
  - MiniMax-H3 (video with a synchronized stereo soundtrack) through MLX-Gen on Apple Silicon and, on NVIDIA cards, through a PyTorch pipeline of AbstractVision's own in the Diffusers backend ([backends](reference/backends.md#minimax-h3-a-pipeline-of-abstractvisions-own))
  - OpenAI-compatible HTTP for optional `text_to_video` / `image_to_video` when endpoints are configured ([`openai_compatible.py`](../src/abstractvision/backends/openai_compatible.py))

If you’re looking for “what can model X do?” or “which adapter defaults/compatibilities are packaged?”, the packaged registries are the source of truth:
[`../src/abstractvision/assets/vision_model_capabilities.json`](../src/abstractvision/assets/vision_model_capabilities.json) (loaded by `VisionModelCapabilitiesRegistry` in [`../src/abstractvision/model_capabilities.py`](../src/abstractvision/model_capabilities.py)) and
[`../src/abstractvision/assets/vision_adapter_capabilities.json`](../src/abstractvision/assets/vision_adapter_capabilities.json) (loaded by `VisionAdapterCapabilitiesRegistry` in [`../src/abstractvision/adapter_capabilities.py`](../src/abstractvision/adapter_capabilities.py)).
Exact runtime route truth still comes from the selected backend.
The curation and cross-platform support policy for those registries is governed by
[ADR 0005](adr/0005_curated_capability_registry_and_download_catalog.md).

## Internal engineering notes

[`docs/adr/`](adr/) contains durable engineering policy.

[`docs/backlog/`](backlog/) is an internal log (planned work + completion reports). It is not the normative user documentation surface.

## Project

- Release notes: [`CHANGELOG.md`](../CHANGELOG.md)
- Contributing: [`CONTRIBUTING.md`](../CONTRIBUTING.md)
- Security: [`SECURITY.md`](../SECURITY.md)
- License: [`LICENSE`](../LICENSE)
- Acknowledgments: [`ACKNOWLEDGMENTS.md`](../ACKNOWLEDGMENTS.md)
