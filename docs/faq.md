# FAQ

See also:
- Getting started: [docs/getting-started.md](getting-started.md)
- API reference: [docs/api.md](api.md)
- Architecture: [docs/architecture.md](architecture.md)
- Backends: [docs/reference/backends.md](reference/backends.md)
- Configuration: [docs/reference/configuration.md](reference/configuration.md)

## What is AbstractVision?

AbstractVision is a small, model-agnostic API for **generative vision outputs** (images, optional video) with:
- a small orchestrator ([`VisionManager`](../src/abstractvision/vision_manager.py))
- pluggable execution engines (“backends”) in [`../src/abstractvision/backends/`](../src/abstractvision/backends/)
- packaged capability registries ([`vision_model_capabilities.json`](../src/abstractvision/assets/vision_model_capabilities.json), [`vision_adapter_capabilities.json`](../src/abstractvision/assets/vision_adapter_capabilities.json))
- optional artifact-ref outputs via stores ([`../src/abstractvision/artifacts.py`](../src/abstractvision/artifacts.py))

## How does AbstractVision fit into AbstractFramework?

AbstractVision is part of the **AbstractFramework** ecosystem:

- **AbstractFramework** (project hub): <https://github.com/lpalbou/AbstractFramework>
- **AbstractCore** (orchestration + tool calling): <https://github.com/lpalbou/abstractcore>
- **AbstractRuntime** (runtime services, including artifact storage): <https://github.com/lpalbou/abstractruntime>

Where AbstractVision fits:
- It standardizes *generative vision outputs* behind `VisionManager` (library mode).
- AbstractCore can discover and use AbstractVision via the capability plugin (see [`../src/abstractvision/integrations/abstractcore_plugin.py`](../src/abstractvision/integrations/abstractcore_plugin.py) and the entry point in [`../pyproject.toml`](../pyproject.toml)).
- Artifact refs are designed to cross process boundaries; `RuntimeArtifactStoreAdapter` bridges to an AbstractRuntime-style artifact store (see [`../src/abstractvision/artifacts.py`](../src/abstractvision/artifacts.py)).

## What does AbstractVision support today?

- Built-in backends implement **images**: `text_to_image` and `image_to_image`.
- Local MLX-Gen supports curated q4/q8 image presets, Qwen/FIBO/FLUX.2 klein/Z-Image Turbo masked edits, a structured control image on `AbstractFramework/qwen-image-8bit` only, official FIBO image snapshots, SeedVR2 image upscaling and video restoration, shared LoRA adapters, and Wan 2.2 TI2V plus task-specific Wan 2.2 A14B `text_to_video` / first-frame `image_to_video`, with `video_to_video` on Wan 2.2 T2V-A14B and Wan 2.1 VACE 1.3B. MLX-Gen is validated on Apple Silicon. The explicit `mlx-gen` extra also installs on Linux, where it is not validated yet (see [backlog 030](backlog/planned/030_gpu_parity_with_mlx_gen.md)); the NVIDIA/Linux `gpu` and `all-gpu` profiles do not include it.
- FLUX.3 Image Klein (distilled and base) runs text-to-image and edits with up to 10 images through MLX-Gen on Apple Silicon and through the Diffusers backend (a PyTorch pipeline of AbstractVision's own) elsewhere; see [Getting started](getting-started.md#41-flux3-image-klein).
- Local Diffusers `text_to_video` remains experimental and is temporarily disabled from the normal local runtime surfaces.
- OpenAI-compatible HTTP can also provide `text_to_video` / `image_to_video` **when** video endpoints are configured.
- `multi_view_image` exists in the public API (`VisionManager.generate_angles`) but no built-in backend implements it yet (they raise `CapabilityNotSupportedError`).

Details: [docs/reference/backends.md](reference/backends.md).

## Which backend should I use?

- **OpenAI-compatible HTTP** ([`../src/abstractvision/backends/openai_compatible.py`](../src/abstractvision/backends/openai_compatible.py)): call a server that exposes OpenAI-shaped image endpoints (and optional video endpoints).
- **Diffusers (local)** ([`../src/abstractvision/backends/huggingface_diffusers.py`](../src/abstractvision/backends/huggingface_diffusers.py)): run Diffusers pipelines locally (heavy deps). Local `text_to_video` groundwork exists but is currently quarantined from the normal local surfaces.
- **MLX-Gen (local, Apple-first)** ([`../src/abstractvision/backends/mflux.py`](../src/abstractvision/backends/mflux.py)): run MLX-optimized image models, validated Qwen structured-control and masked-edit routes, FIBO snapshots, shared LoRA adapters, SeedVR2 upscaling, and Wan 2.2 video locally.
- **stable-diffusion.cpp (local GGUF)** ([`../src/abstractvision/backends/stable_diffusion_cpp.py`](../src/abstractvision/backends/stable_diffusion_cpp.py)): run GGUF diffusion models via `sd-cli` or `stable-diffusion-cpp-python`.

## What model should I start with (local)?

If you’re running locally via the Diffusers backend and want a reliable starting point, we recommend:

- **Default / ≤16GB VRAM (cross-platform)**: `runwayml/stable-diffusion-v1-5`

Quickstart:

```bash
abstractvision download stable-diffusion --provider diffusers
export ABSTRACTVISION_BACKEND=diffusers
export ABSTRACTVISION_MODEL_ID=runwayml/stable-diffusion-v1-5
export ABSTRACTVISION_DIFFUSERS_DEVICE=auto
abstractvision cli
```

More model recommendations (by VRAM tier) are in [docs/getting-started.md](getting-started.md).

After that works, `black-forest-labs/FLUX.2-klein-4B` is the recommended next local test for a newer non-gated model
(it currently requires Diffusers from source).

## Do the one-shot CLI commands run locally?

Yes. `abstractvision t2i` / `abstractvision i2i` / `abstractvision t2v` run on this machine's local engine by default (MLX-Gen on Apple silicon, stable-diffusion.cpp on an NVIDIA card, Diffusers on a processor-only host) with FLUX.2 [klein] 4B as the default model (the 8-bit MLX-Gen package, the Q8_0 GGUF on stable-diffusion.cpp, the 16-bit Diffusers pipeline run in float32 on a processor); give `--base-url` for the OpenAI-compatible HTTP backend or `--provider` for another local engine.

For interactive local generation, use `abstractvision cli` (legacy alias: `abstractvision repl`) with `/backend diffusers ...`, `/backend mlx-gen ...`, or `/backend sdcpp ...`.

Current local video note:
- local Diffusers `t2v` on vendor pipelines is currently experimental and disabled from the normal bundled local surfaces; on NVIDIA cards the Diffusers backend runs Wan 2.2 and MiniMax-H3 `t2v` / `i2v` on pipelines of AbstractVision's own (`--provider diffusers`);
- local MLX-Gen `t2v` / `i2v` is available through task-specific Wan A14B packages such as `AbstractFramework/wan2.2-t2v-a14b-diffusers-8bit` and `AbstractFramework/wan2.2-i2v-a14b-diffusers-8bit`;
- MLX-Gen denoise-step video progress is shown by default in the shell and interactive CLI and is available to Python/Core callers through `on_progress(event)`;
- remote `text_to_video` / `image_to_video` still depend on the OpenAI-compatible backend being configured with video endpoints.

## Where do generated outputs go?

It depends on whether you configured a store:

- **CLI/REPL**: stores outputs in a local store by default (`LocalAssetStore`), under `~/.abstractvision/assets` unless `ABSTRACTVISION_STORE_DIR` is set ([`../src/abstractvision/artifacts.py`](../src/abstractvision/artifacts.py), [`../src/abstractvision/cli.py`](../src/abstractvision/cli.py)).
- **Python**:
  - if `VisionManager.store` is set, methods return an artifact ref dict (stored via `store.store_bytes(...)`)
  - otherwise they return a `GeneratedAsset` containing bytes ([`../src/abstractvision/types.py`](../src/abstractvision/types.py))

## What is an “artifact ref”?

An artifact ref is a small JSON dict that points to a stored blob. Minimal shape:

```json
{"$artifact":"<id>"}
```

Helpers: `is_artifact_ref()` / `make_media_ref()` in [`../src/abstractvision/artifacts.py`](../src/abstractvision/artifacts.py).

## How do I allow or block Diffusers downloads?

- REPL: cache-only is the default. Pre-download models separately, or set `ABSTRACTVISION_DIFFUSERS_ALLOW_DOWNLOAD=1` when you intentionally want runtime downloads ([`../src/abstractvision/cli.py`](../src/abstractvision/cli.py)).
- Python: `HuggingFaceDiffusersBackendConfig` defaults to `allow_download=False`; set `allow_download=True` only when you want runtime downloads ([`../src/abstractvision/backends/huggingface_diffusers.py`](../src/abstractvision/backends/huggingface_diffusers.py)).

## Why do I get “missing pipeline class” errors (e.g. `GlmImagePipeline`)?

Some newer pipelines may only exist on Diffusers GitHub `main`. Install:

- `pip install -U "abstractvision[diffusers-dev]"` (compatible dependency versions)
- `pip install -U "git+https://github.com/huggingface/diffusers@main"` (Diffusers `main`)

See: [docs/getting-started.md](getting-started.md).

## macOS (MPS): why do I get black images / dtype errors?

The Diffusers backend includes MPS-specific mitigations (e.g. VAE upcast and optional fp32 retry) in [`../src/abstractvision/backends/huggingface_diffusers.py`](../src/abstractvision/backends/huggingface_diffusers.py).

Common fixes:
- set `ABSTRACTVISION_DIFFUSERS_TORCH_DTYPE=float32` (more stable, higher memory)
- disable retry if memory is tight: `ABSTRACTVISION_DIFFUSERS_AUTO_RETRY_FP32=0`
- consider using the stable-diffusion.cpp backend for GGUF diffusion models ([docs/getting-started.md](getting-started.md))

## Windows/Linux (CUDA): why is `torch.cuda.is_available()` false?

On Windows/Linux, `pip install torch` (and packages that depend on `torch`) may install a CPU-only PyTorch build by default.

If you have an NVIDIA GPU and want CUDA acceleration:

1) Install a CUDA-enabled PyTorch wheel using the official selector: <https://pytorch.org/get-started/locally/>  
2) Verify:

```bash
python -c "import torch; print('cuda', torch.cuda.is_available())"
```

## How do I pass advanced flags / parameters?

AbstractVision exposes an `extra` dict on requests ([`../src/abstractvision/types.py`](../src/abstractvision/types.py)), and the REPL forwards unknown `--flags` into `request.extra` ([`../src/abstractvision/cli.py`](../src/abstractvision/cli.py)).

Examples:
- Shared LoRA contract: use `lora_adapters=[LoRAAdapterSpec(...)]` in Python, or repeated `--lora` / `--lora-scale` / `--lora-target-role` in the CLI.
- Diffusers backend: still accepts compatibility keys like `loras_json` and `rapid_aio_repo` (used by older Qwen Image Edit flows; see [docs/getting-started.md](getting-started.md) and [`../src/abstractvision/backends/huggingface_diffusers.py`](../src/abstractvision/backends/huggingface_diffusers.py)).
- stable-diffusion.cpp backend:
  - CLI mode forwards flags to `sd-cli`
  - python-binding mode maps supported keys to binding kwargs and ignores unsupported keys ([`../src/abstractvision/backends/stable_diffusion_cpp.py`](../src/abstractvision/backends/stable_diffusion_cpp.py))

## How do I change the size of a Wan video?

Each Wan model has a default size in the MLX-Gen backend
(`WAN_VIDEO_DEFAULT_CANVASES` in [`../src/abstractvision/backends/mflux.py`](../src/abstractvision/backends/mflux.py)):
832x480 for TI2V-5B (121 frames at 24 fps, 50 steps) and for both A14B models
(81 frames at 16 fps, 40 steps). Override any of them per request:

- CLI: `abstractvision t2v ... --width 1280 --height 704 --frames 121 --fps 24 --steps 30`
- Python: `vm.generate_video(prompt, width=1280, height=704, num_frames=121, fps=24, steps=30)`
- AbstractCore / Gateway: pass the same fields (`width`, `height`, `num_frames`,
  `fps`, `steps`) in the video request or its `output={...}` options.

TI2V-5B accepts multiples of 32 from 832x480 (or 480x832) upward; the A14B
models accept multiples of 16. Frame counts follow Wan's `4n+1` rule (for
example 81 or 121). At 832x480 and below, TI2V-5B uses `flow_shift=3.0` unless
you set `flow_shift` yourself.

## How much memory does Wan video need?

The figures below are MLX allocator peaks of a full AbstractVision generation
(text encoding, denoising and VAE decode), measured with AbstractVision/mlx-gen
0.38 on an Apple M5 Max. The denoising peak does not depend on the step count.
AbstractVision keeps the text encoder and VAE in memory, so these are this
engine's figures, not the models' own minimums.

| Model | Size (width x height x frames) | Peak, tiled decode (default) | Peak, untiled decode |
|---|---|---|---|
| TI2V-5B | 832x480x121 (default) | 16.3 GiB (image-to-video 16.6 GiB) | 23.4 GiB |
| TI2V-5B | 1280x704x121 | 25.4 GiB | 51.2 GiB |
| T2V-A14B | 832x480x81 (default) | 38.3 GiB | 47.4 GiB |
| T2V-A14B | 640x352x81 | 35.1 GiB | 41.8 GiB |
| T2V-A14B | 1280x720x81 | 53.5 GiB | 71.6 GiB |
| I2V-A14B | 832x480x81 (default) | 38.4 GiB | not measured |
| I2V-A14B | 1280x720x81 | not measured | 71.7 GiB |

The MLX-Gen backend decodes Wan video in overlapping spatial tiles (on by
default), so the peak is set by denoising rather than by the VAE decode. Pass
`extra={"vae_tiling": False}` (CLI `--no-vae-tiling`) to decode whole frames at
once; at small sizes that decodes somewhat faster, and it raises the peak to the
"untiled" figures.

To lower the peak further, pass `memory_mode="low"` (CLI `--memory-mode low`):
MLX-Gen low-RAM mode clears the MLX cache after every step and transformer block
and holds it at 1 GB, and releases the denoisers (and on A14B the inactive
expert) before the decode, at some cost in speed; the model is loaded again on
the next request. The figures above were measured without it. See [Memory modes](api.md#memory-modes-memory_mode).

Time grows with the canvas and the step count: on the same Mac a default
TI2V-5B clip (832x480, 121 frames, 50 steps) took about 25 minutes end to end.
Lower `steps` for quick drafts: it changes the time, not the peak memory.

## How do I run FLUX.3 Image Klein, and on which machines?

Both checkpoints, `black-forest-labs/flux-3-image-klein` (distilled, 16 steps, no guidance, no negative prompt) and
`black-forest-labs/flux-3-image-klein-base` (50 steps, guidance 3.5, negative prompt), are gated under the FLUX
Kommunity License v1.0: accept it on the model page first. One download of the official repository (about 20 GB)
serves both engines.

- On Apple Silicon, MLX-Gen runs it (`mlx-gen>=0.41.1`), the distilled model also from gated AbstractFramework
  packages: `abstractvision download flux3-image-klein` fetches `AbstractFramework/flux-3-image-klein-8bit`, and
  `--bits 4` or `--bits 16` fetch `AbstractFramework/flux-3-image-klein-4bit` (a mixed-width package: 6-bit
  transformer, 4-bit text encoder) or `AbstractFramework/flux-3-image-klein-bf16`. Run a package by its id.
  MLX-Gen 0.41.0 measured on an Apple M5 Max (128 GB), whole process at 1024 x 1024 and 16 steps, median of three
  runs: 44 s and 32.6 GB peak with the bfloat16 package, 43 s and 23.7 GB with the 8-bit package, 45 s and 21.7 GB
  with the 4-bit package; with MLX-Gen's low-RAM mode (AbstractVision's `memory_mode="low"`) 12.6 GB, 8.1 GB and
  8.0 GB. See [the measurements](getting-started.md#apple-silicon-mlx-gen) for edits, the official repository and
  the base model. `steps=8` takes about half the time of the default 16 and stays close to it in MLX-Gen's blind
  scoring; an edit of a picture FLUX.3 generated needs another seed than the one that made it.
- On other hosts, the Diffusers backend runs it on a PyTorch pipeline of AbstractVision's own, which needs
  `diffusers>=0.42.0` and `transformers>=4.57.0`. FLUX.3 is validated on Apple (MLX-Gen, and the torch route on MPS)
  against the reference pipeline; the torch route has not been run on a CUDA device. With model CPU offload one
  network is on the GPU at a time, so the largest one (the transformer, 11.1 GB in bfloat16) plus activations sets
  the GPU peak.

Both engines take plain LoRA adapters (`--lora`, `lora_adapters=[...]`) on text-to-image and edits; see
[LoRA adapters](getting-started.md#lora-adapters) for the files they read and refuse.

Write a full scene caption rather than a few keywords, or let the AbstractCore plugin write it with
`enhance_prompt=True`. Details: [Getting started](getting-started.md#41-flux3-image-klein).

## How do I know whether a model route supports LoRA?

Use provider/model discovery:

- `abstractvision catalog --provider mlx-gen` to browse downloadable models
- `abstractvision show-model <model-id>` for the exact runtime route contract
- `abstractvision adapters --provider mlx-gen --model <model-id> --task <task>` for locally cached overlays that match one route
- `VisionManager.list_provider_models(...)`
- `VisionManager.list_provider_adapters(...)`
- `llm.vision.list_provider_models(...)` through the AbstractCore plugin

MLX-Gen route rows surface:

- `supports_lora`
- `lora_status`
- `lora_target_roles`
- `lora_validation_profile`

Wan TI2V-5B uses one target role, `transformer`. Wan A14B routes require
explicit `high_noise_transformer` / `low_noise_transformer` assignment.

On the Diffusers backend, FLUX.3 Image Klein takes adapters on its transformer
on every route; the catalog's LoRA columns describe MLX-Gen rows only.

## What do the capability registries mean (and what do they not mean)?

The model registry answers “what a model *claims* to support” (task keys/params) and can be used for **optional gating**:

- `VisionModelCapabilitiesRegistry.supports(...)` / `.require_support(...)` ([`../src/abstractvision/model_capabilities.py`](../src/abstractvision/model_capabilities.py))
- `VisionManager(model_id=...)` uses it to fail fast before calling a backend ([`../src/abstractvision/vision_manager.py`](../src/abstractvision/vision_manager.py))

The adapter registry answers “what package-owned adapter defaults and compatibility hints are curated for one adapter family?”:

- `VisionAdapterCapabilitiesRegistry.match_profile(...)` ([`../src/abstractvision/adapter_capabilities.py`](../src/abstractvision/adapter_capabilities.py))
- `abstractvision adapters --provider mlx-gen --model <model-id> --task <task> --json` to inspect recommended parameters, docs links, and compatibility notes for locally cached overlays

Neither registry guarantees that one exact configured backend route can execute the request. Runtime route support is a separate backend-owned constraint ([docs/reference/backends.md](reference/backends.md)).

## I only need the HTTP backend. Do I have to install Torch/Diffusers?

No. The base install is lightweight and includes the stdlib OpenAI-compatible HTTP backend without Torch/Diffusers (see [`../pyproject.toml`](../pyproject.toml)). Heavy local backend modules are still imported lazily ([`../src/abstractvision/backends/__init__.py`](../src/abstractvision/backends/__init__.py)).

Install `abstractvision[diffusers]` only when you want local Diffusers generation. Use `abstractvision[sdcpp]` or an external `sd-cli` only when you need stable-diffusion.cpp.

## How do I integrate with AbstractCore?

Two options (details in [docs/reference/abstractcore-integration.md](reference/abstractcore-integration.md)):

- **Capability plugin**: [`../src/abstractvision/integrations/abstractcore_plugin.py`](../src/abstractvision/integrations/abstractcore_plugin.py) supports Diffusers, stable-diffusion.cpp, and OpenAI-compatible backends through env/config.
- **Tool helpers**: `make_vision_tools(...)` in [`../src/abstractvision/integrations/abstractcore.py`](../src/abstractvision/integrations/abstractcore.py) requires `VisionManager.store` for artifact-ref outputs.

AbstractCore is the host package; AbstractVision does not install it as a dependency.

## How do I run tests?

From the repo root:

```bash
python -m unittest discover -s tests -p "test_*.py" -q
```
