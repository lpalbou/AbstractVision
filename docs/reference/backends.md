# Backends (execution engines)

AbstractVision executes tasks via a `VisionBackend` adapter ([`../../src/abstractvision/backends/base_backend.py`](../../src/abstractvision/backends/base_backend.py)).
`VisionManager` is intentionally thin and delegates to the configured backend ([`../../src/abstractvision/vision_manager.py`](../../src/abstractvision/vision_manager.py)).

See also:
- Getting started (interactive CLI examples): [docs/getting-started.md](../getting-started.md)
- Configuration (env vars / CLI flags): [docs/reference/configuration.md](configuration.md)

## Support matrix (built-in backends)

| Backend | Implementation | Tasks implemented | Notes |
|---|---|---|---|
| OpenAI-compatible HTTP | [`openai_compatible.py`](../../src/abstractvision/backends/openai_compatible.py) | `text_to_image`, `image_to_image` (+ optional `text_to_video`, `image_to_video`) | Stdlib-only (`urllib`). Video is **opt-in** via configured paths. |
| Diffusers (local) | [`huggingface_diffusers.py`](../../src/abstractvision/backends/huggingface_diffusers.py) | `text_to_image`, `image_to_image`; `text_to_video`, `image_to_video` for MiniMax-H3 and Wan 2.2 | Requires `abstractvision[diffusers]`. Supports cache-only/offline mode. Runs FLUX.3 Image Klein on a pipeline of AbstractVision's own (needs `diffusers>=0.42.0`, `transformers>=4.57.0`), and MiniMax-H3 (video with a soundtrack) and Wan 2.2 (silent video) on NVIDIA cards on two others (MiniMax-H3 needs `diffusers>=0.40.0`, Wan 2.2 `diffusers>=0.35.0`). Local `text_to_video` on vendor pipelines exists as groundwork but is currently experimental and disabled from the normal local surfaces. |
| MLX-Gen (local, Apple-first) | [`mflux.py`](../../src/abstractvision/backends/mflux.py) | `text_to_image`, `image_to_image`, `text_to_video`, `image_to_video`, `video_to_video` | Requires `abstractvision[mlx-gen]` (or compatibility extra `abstractvision[mflux]`, or `abstractvision[all-apple]`). The current AbstractVision release is validated on Apple Silicon first; the install extra also exposes Linux support when upstream `mlx-gen` / `mlx` markers are available. Uses downloaded AbstractFramework MLX-Gen packages (q4/q8 image presets, the FLUX.3 Image Klein `-8bit`, `-4bit` and `-bf16` packages) plus official FIBO/FLUX.3/Wan runtime snapshots from the Hugging Face cache; `ABSTRACTVISION_MODEL_DIR` is legacy migration input only. |
| stable-diffusion.cpp (local GGUF/checkpoints) | [`stable_diffusion_cpp.py`](../../src/abstractvision/backends/stable_diffusion_cpp.py) | `text_to_image`, `image_to_image` | Uses external `sd-cli` if present, else `abstractvision[sdcpp]` python bindings. Start with single-file Stable Diffusion models; curated Qwen/FLUX GGUF presets now auto-resolve required VAE + LLM companions from the cache. |

Notes:
- `multi_view_image` (`VisionManager.generate_angles`) is part of the public API, but **no built-in backend implements it yet** (all raise `CapabilityNotSupportedError` today).
- Backends may also expose best-effort `get_capabilities()`, `preload()`, `unload()`, `generate_image_with_progress(...)`, `edit_image_with_progress(...)`, and video progress hooks via the shared `VisionBackend` contract.
- `has_loaded_model()` is part of that contract: whether this process holds the backend's model weights now. A backend that loads a model in process answers it (MLX-Gen, Diffusers and stable-diffusion.cpp's Python binding do); the default, `False`, is the answer of one that holds nothing here (a remote, `sd-cli`). The AbstractCore plugin lists, pins and unloads loads by this answer, so a backend that keeps the default is never listed or reported as resident.
- A backend injected into the AbstractCore plugin (`vision_backend_instance`, or what `vision_backend_factory`, called once, returns) that lacks `has_loaded_model`, `preload`, `unload`, `supported_memory_modes`, `list_provider_models` or `list_provider_adapters` is refused when the capability is built, with a `TypeError` naming the missing methods and saying to inherit `abstractvision.backends.base_backend.VisionBackend`, which provides them.
- Backends may also implement `normalize_image_generation_request(...)`, `normalize_image_edit_request(...)`, `normalize_video_generation_request(...)`, and `normalize_image_to_video_request(...)`. `VisionManager`, the CLI/REPL, the playground API, and the AbstractCore plugin all route through those hooks so model-specific defaults and constraints are applied consistently instead of being hard-coded in one surface.

## OpenAI-compatible HTTP backend

**When to use**
- You already run a service that exposes OpenAI-shaped endpoints (local or remote).
- You want to keep inference out-of-process.

**Core config**
- `base_url` (required): points to a `/v1`-style root, e.g. `http://localhost:1234/v1`
- `api_key` (optional): sent as `Authorization: Bearer ...`
- `model_id` (optional): forwarded as `model` in requests
- `models_path` (default `/models`): provider catalog path for explicit model listing

Request shape:
- Unknown/local endpoints receive local extension fields when provided, including `steps`, `seed`, `guidance_scale`, `negative_prompt`, `width`, and `height`.
- The OpenAI API (a base URL whose host is `api.openai.com` or one of its subdomains, such as `eu.api.openai.com`; `looks_like_openai_api`) and known OpenAI image models use the narrower OpenAI request shape; GPT image models do not receive unsupported local-only fields such as `steps`, `seed`, or `guidance_scale`.

Memory modes, `quantize` and sound:
- The backend asks `GET {base_url}/vision/models` what the remote takes. AbstractCore's server answers it (the server side of these fields is AbstractCore's; see its vision endpoint documentation): an entry that lists `memory_modes` advertises `memory_mode`, `quantize` and, when `supports_audio` is true, the fields in its `audio_fields` (`soundscape`, `music`, `generate_audio`, `audio_shift`). The entry is the one whose `routed_model` is the model the request sends (`extra["model"]`, else the configured `model_id`), which such a remote receives as given (`provider/model`, as the server routes it, prefixes such as `openai/` included; `<provider>/default` names a task's default), or, with no `model_id`, `defaults[<task>]`, the model the remote runs for a request that names none; its `id` alone does not select it.
- For such a remote, `get_capabilities().memory_modes` lists its modes for the model, and the fields are sent at the top level of the request (form fields on multipart routes): `memory_mode` when the request or `$ABSTRACTVISION_MEMORY_MODE` names one, the others when set, whether the request set them as fields or in `extra`. A request that carries `extra` (keys other than `model`), or names its model with an `openai/` or `openai-compatible/` prefix, asks the remote whether it serves `GET /vision/models` until it answers (a definite answer, HTTP 404, 405 or 501 included, is kept for the backend's life; a failed question is asked again after 30 seconds): to a server that does, the request's other `extra` keys go nested, as an `extra` object in JSON bodies and an `extra_json` form field on multipart routes (AbstractCore's bodies refuse unknown top-level keys), and the model as named; to any other remote, and while the answer is unknown, the keys go at the top level of the body (form fields on multipart routes), as before, and the model without the prefix. A model named without such a prefix is sent as given to every remote.
- The remote's HTTP 422 with the error code `capability_not_supported`, and a remote job that fails with `error_code` `capability_not_supported`, are raised as `CapabilityNotSupportedError` with the remote's message, and its `field` and `supported` (`error_field`, `error_supported` on a job) when it carries them.
- A video response's `audio` object (`present`, `sample_rate`, `channels`, `codec`, and `wav` = `{"b64_json"}` or `{"url"}` when the soundtrack is not muxed into the MP4) fills `GeneratedAsset.audio` (`GeneratedAudioTrack`, with the WAV bytes in `data` when unmuxed); `metadata["memory_mode"]` holds the remote's `memory_mode_used` (from the response, or for a job from its result, else from the job), and is absent when the remote does not report it.
- A request with `cancel_event` runs as a remote job (`POST {base_url}/vision/jobs/...`, polled); setting the event sends `POST {base_url}/vision/jobs/{id}/cancel` and raises `GenerationCancelledError`, and a poll that ends any other way (a network error, an interrupt) sends the same cancel before the error propagates. AbstractCore's server runs one job at a time and refuses a job while another generation runs (where a request without `cancel_event` waits); the backend raises that refusal as a `RuntimeError` saying another generation is running on the server.
- Without that route (a plain OpenAI image endpoint, and always for the OpenAI API), only `default` is listed, a request that sets any of these fields (or `extra["memory_mode"]`) is refused with `CapabilityNotSupportedError` before anything is sent, and none of them is ever sent as a field; other `extra` keys, `quantize` or the soundtrack names included, reach it as before.
- `list_provider_models()` and a request that sets one of the fields or a `cancel_event` (or runs under `$ABSTRACTVISION_MEMORY_MODE`) ask, as does a request that carries `extra` or a prefixed model while the remote's kind is unknown; the answer is reused for 30 seconds, and `get_capabilities()` and `supported_memory_modes()` read the last one without a request. A request that sets none of them and carries no `extra` makes no discovery request. An answer (the catalog, or a 200 without one, or an HTTP 4xx or 501) is kept; a discovery request that fails (timeout, connection error, another HTTP 5xx) is not: the previous answer stays in use, and without one a request that names a memory mode other than `default`, `quantize` or a soundtrack field is refused with the reason, and a request with a `cancel_event` raises the `RuntimeError` a failed request raises (whether the remote runs jobs is unknown, and the request is not run uncancellable); the next such request asks again. A request with `cancel_event` to the OpenAI API, to a remote whose discovery route answers HTTP 404, 405 or 501, or to a vision-route remote for a model it does not list runs as a plain request, the event checked only before sending. A request that arrives while that question is in flight waits for its answer. On such a remote, `list_provider_models()` lists that catalog itself, each entry with its `memory_modes`, `supports_audio` and `audio_fields` (see Provider model catalogs below).

Provider model catalogs:
- `OpenAICompatibleVisionBackend.list_provider_models(...)` on a remote that serves the vision routes (AbstractCore's server) lists `GET {base_url}/vision/models`: one entry per model, named by the `routed_model` a request sends, with its `memory_modes` and audio support (that server's `GET /models` lists text models). On any other remote it queries `GET /models` (the configured `models_path`) as before; a remote that answers it with HTTP 404, 405 or 501 has no model catalog, and the backend raises `CapabilityNotSupportedError` saying so.
- `VisionManager.list_provider_models(...)` delegates to the configured backend.
- The AbstractCore plugin exposes the same catalog through `llm.vision.list_provider_models(...)`.
- CLI examples: `abstractvision provider-models --openai --task text_to_image` and `abstractvision provider-models --base-url http://localhost:1234/v1 --task text_to_image`.
- Listing is explicit; AbstractVision does not use provider catalogs to silently select a model.

Code pointers:
- Config: `OpenAICompatibleBackendConfig` ([`../../src/abstractvision/backends/openai_compatible.py`](../../src/abstractvision/backends/openai_compatible.py))
- Backend: `OpenAICompatibleVisionBackend` ([`../../src/abstractvision/backends/openai_compatible.py`](../../src/abstractvision/backends/openai_compatible.py))

**Video endpoints (optional)**
`OpenAICompatibleVisionBackend` only enables:
- `text_to_video` if `text_to_video_path` is set
- `image_to_video` if `image_to_video_path` is set

## Diffusers backend (local)

**When to use**
- You want local inference for Diffusers pipelines.
- Start with `runwayml/stable-diffusion-v1-5` for the lowest-risk local test.
- Move to `black-forest-labs/FLUX.2-klein-4B` after that if you want a newer non-gated model and can install Diffusers `main`.

Install:
- `pip install "abstractvision[diffusers]"`
- For newer/unreleased pipeline classes: `pip install "abstractvision[diffusers-dev]"` plus Diffusers from source.

Model downloads (curated):
- See what's downloadable for Diffusers:
  - `abstractvision catalog --provider diffusers` (add `--all-targets` to compare engines)
  - Tip: `--provider diffusers` implies `--target diffusers` (you usually set one or the other).
- Download a curated Diffusers snapshot into the Hugging Face cache (legacy `~/models` trees auto-migrate when encountered):
  - `abstractvision download stable-diffusion --provider diffusers`
  - `abstractvision download sd1.4 --provider diffusers`
  - `abstractvision download sd1.5-inpaint --provider diffusers`
  - `abstractvision download instruct-pix2pix --provider diffusers`
  - `abstractvision download sdxl-base --provider diffusers`
  - `abstractvision download sdxl-refiner --provider diffusers`
  - `abstractvision download sdxl-inpaint --provider diffusers`
  - `abstractvision download sdxl-turbo --provider diffusers`
  - `abstractvision download sd-turbo --provider diffusers`
  - `abstractvision download sd3-medium --provider diffusers`
  - `abstractvision download sd3.5-medium --provider diffusers`
  - `abstractvision download sd3.5-large --provider diffusers`
  - `abstractvision download sd3.5-large-turbo --provider diffusers`
  - `abstractvision download ernie-image --provider diffusers`
  - `abstractvision download qwen-image --provider diffusers`
  - `abstractvision download qwen-image-edit-2511 --provider diffusers`
  - `abstractvision download flux2-dev --provider diffusers`
  - `abstractvision download flux2-klein-4b --provider diffusers`
  - `abstractvision download black-forest-labs/flux-3-image-klein --provider diffusers` (gated; see [FLUX.3 Image Klein](#flux3-image-klein-a-pipeline-of-abstractvisions-own))
  - `abstractvision download AbstractFramework/minimax-h3-8bit --provider diffusers` (gated; see [MiniMax-H3](#minimax-h3-a-pipeline-of-abstractvisions-own))
  - `abstractvision download AbstractFramework/wan2.2-ti2v-5b-diffusers-8bit --provider diffusers`, and the `wan2.2-t2v-a14b` and `wan2.2-i2v-a14b` packages likewise (see [Wan 2.2](#wan-22-a-pipeline-of-abstractvisions-own))
  - `abstractvision download z-image-turbo --provider diffusers`

One-shot generation (uses the cached snapshot when present):
- `abstractvision t2i --provider diffusers --model qwen-image "a studio photo of a ceramic teapot"`

Code pointers:
- Config: `HuggingFaceDiffusersBackendConfig` ([`../../src/abstractvision/backends/huggingface_diffusers.py`](../../src/abstractvision/backends/huggingface_diffusers.py))
- Backend: `HuggingFaceDiffusersVisionBackend` ([`../../src/abstractvision/backends/huggingface_diffusers.py`](../../src/abstractvision/backends/huggingface_diffusers.py))

**Offline / cache-only mode**
The Python backend and interactive CLI are cache-only by default (`allow_download=False`). Pre-download model weights separately,
or set `allow_download=True` / `ABSTRACTVISION_DIFFUSERS_ALLOW_DOWNLOAD=1` when runtime downloads are desired (see
config/env in [docs/reference/configuration.md](configuration.md)).

Config fields:
- `model_id`, `device`, `torch_dtype`
- `allow_download`, `auto_retry_fp32`
- `cache_dir`, `revision`, `variant`
- `use_safetensors`, `low_cpu_mem_usage`
- `cpu_offload` (CUDA only): `"auto"` (default) picks the fastest placement that fits the GPU's free memory minus a working reserve (the larger of 1.5 GiB and 10% of the card): the whole pipeline on the GPU when it fits, else Diffusers' model CPU offload when the largest component fits, else Diffusers' sequential CPU offload. `"model"` always uses model CPU offload, `"sequential"` always uses sequential CPU offload, `"none"` never offloads
- `base_model` (MiniMax-H3 only): the schedule its weights run with, `minimax-h3` (default), `minimax-h3-turbo` or `minimax-h3-turbo-544p`; no other model reads it

Runtime behavior notes:
- The Diffusers backend now reads packaged registry task metadata for known models when it normalizes requests.
- A local `model_id` is identified by its own folder or file name (a GGUF file by its file name), or, inside a Hugging Face cache, by the repository id followed by the path below the snapshot for a file or subfolder in it (`org/name`, `org/name/model.gguf`), never by a parent directory or the snapshot revision; a repository id, or a relative text that is not on disk, is its own name. That name sets the bfloat16 default of Qwen-Image-Edit `image_to_image` and inpainting on MPS, and the fallback chat template of a pipeline whose snapshot ships none (Qwen, FLUX.2, Z-Image, ERNIE-Image, GLM-Image). A Qwen-Image-Edit folder whose own name does not say so runs in the automatic dtype unless `torch_dtype="bfloat16"` is set.
- Local Diffusers `GLM-Image` is temporarily disabled for both `text_to_image` and `image_to_image` pending the follow-up in [`../backlog/planned/0023_local_runtime_capability_quarantine_for_glm_mflux_and_t2v.md`](../backlog/planned/0023_local_runtime_capability_quarantine_for_glm_mflux_and_t2v.md).
- Local Diffusers `text_to_video` on vendor pipelines is currently experimental and disabled from the normal local surfaces. MiniMax-H3 and Wan 2.2 run on pipelines of AbstractVision's own and are not affected (see [MiniMax-H3](#minimax-h3-a-pipeline-of-abstractvisions-own) and [Wan 2.2](#wan-22-a-pipeline-of-abstractvisions-own)). Wan 2.1 and the other vendor video models stay disabled.
- Local video export writes the MP4 with the `ffmpeg` executable on `PATH`, else with the one the `imageio-ffmpeg` package carries (installed with the Diffusers extras), else with PyAV. With none of the three, the error names what to install.
- On CUDA, a pipeline larger than the GPU's free memory runs with model CPU offload instead of failing with CUDA out of memory. Model CPU offload moves one whole component (text encoder, transformer, VAE) to the GPU at a time, so it needs the largest component plus activations. For example, FLUX.2 [klein] 4B in float16 (14.9 GiB of weights, largest component about 7.5 GiB) generates 768x768 in about 17 s at 4 steps on a free 16 GB card, with a peak near 8 GiB.
- When the free memory cannot hold even the largest component, for example because another model is loaded on the same GPU, the pipeline runs with sequential CPU offload: weights stream to the GPU one submodule at a time. It uses much less GPU memory, and each step is slower because it reads the weights from system memory again. For example, FLUX.2 [klein] 4B at 768x768 and 4 steps on a 16 GB card with 6.5 GiB held by another model peaks near 1.4 GiB and takes 10.9-15.6 s (13.4-18.5 s with model CPU offload), but about 2.3 s per step against 1.5 s, so models that run many steps are slower with it. The backend logs a warning that says so; unload the other model to get model CPU offload back.
- `cpu_offload="sequential"` on a pipeline that does not support sequential offload logs a warning and uses model CPU offload.
- The result metadata reports the execution device (for example `cuda:0`) and `cpu_offload: "model"` or `cpu_offload: "sequential"` when the pipeline is offloaded.
- This backend is where model-specific defaults and constraints such as packaged step counts, guidance defaults, dimension constraints, and unsupported-parameter dropping are enforced for all callers.
- The request-level `memory_mode` maps onto `cpu_offload` on CUDA: `"low"` needs at least model CPU offload and `"lowest"` sequential CPU offload. The request only raises the placement: the higher of the configured `cpu_offload` (or what `"auto"` picks) and the request's level runs, and a loaded pipeline with less offload is loaded again. On CPU and MPS only `"default"` is accepted; other modes raise `CapabilityNotSupportedError`. `supported_memory_modes()` and `get_capabilities()` answer from an explicit `device` directly; with `device="auto"` they answer `"default"` on macOS (no CUDA) without importing torch, and elsewhere ask torch, importing it once.
- A repository the catalog marks `explicit_download` (the MiniMax-H3 packages and source) is never fetched by generation, even with `allow_download=True`: it loads from the cache only. The Wan 2.2 repositories are read from the cache only as well. A model that is not in the cache and may not be downloaded is refused before anything loads; a cached model's own load error is raised as it is.

### FLUX.3 Image Klein (a pipeline of AbstractVision's own)

`black-forest-labs/flux-3-image-klein` and `black-forest-labs/flux-3-image-klein-base` run on
`Flux3TorchPipeline` ([`../../src/abstractvision/backends/flux3_torch.py`](../../src/abstractvision/backends/flux3_torch.py)),
not on a Diffusers pipeline class. Prompt encoding, reference preparation, latent layout, the schedule, flow-map
stepping (distilled) and classifier-free stepping (base), decoding and device placement are AbstractVision code;
Diffusers supplies the network classes `Flux3Transformer2DModel` and `AutoencoderKLFlux2`, and Transformers
`Qwen3VLForConditionalGeneration` and the tokenizer. Nothing else of either library runs. One loaded object serves
`text_to_image` and `image_to_image`.

- **Runtime requirement.** `diffusers>=0.42.0` and `transformers>=4.57.0`, checked when the model loads. The install
  profiles keep their floors (`diffusers>=0.36.0`), so an older install raises `OptionalDependencyMissingError`:
  `FLUX.3 needs diffusers >= 0.42.0 (installed <version>) and transformers >= 4.57.0 (installed <version>). Upgrade
  with: pip install -U 'diffusers>=0.42.0' 'transformers>=4.57.0'`.
- **Dtypes.** The transformer and text encoder run in bfloat16 on an accelerator and float32 on the processor;
  `torch_dtype="float32"` is accepted and any other value (float16 included) is refused with
  `CapabilityNotSupportedError(field="torch_dtype")` before the weights load. The autoencoder always runs in float32,
  the precision it is published in. The float32 retry the backend applies to vendor pipelines does not apply.
- **Text encoder.** The Qwen3-VL-4B text encoder is loaded with only what the prompt embedding reads: the language
  layers up to one past the last hidden state it reads (33 of 36) and no vision tower, about 1.3 GiB less resident
  than the whole model. The files on disk are unchanged.
- **Placement.** Without offload the three networks sit on the device. Under model CPU offload (`cpu_offload="model"`,
  `memory_mode="low"`, or `"auto"` when the pipeline does not fit) one network is on the GPU at a time: the text
  encoder while the prompt is encoded, the autoencoder while references are encoded and while the image is decoded,
  and the transformer for the denoising loop; the others wait on the CPU. Sequential CPU offload is not available:
  on CUDA the backend lists the memory modes `default` and `low` for FLUX.3, a request for `memory_mode="lowest"` is
  refused before anything loads (`field="memory_mode"`), a process-wide `ABSTRACTVISION_MEMORY_MODE=lowest` runs as
  `low`, and a configured `cpu_offload="sequential"` runs model CPU offload with a warning. A CUDA out-of-memory
  raises `GpuOutOfMemoryError` suggesting a smaller width/height and, without offload, `memory_mode='low'`.
- **Sizes.** Text-to-image rounds `width`/`height` up to a multiple of 16. An edit runs at the size asked for when
  both sides are multiples of 16, or at the source's own size when `image` is the only image (it sits on a padded
  canvas that is cropped back to it after decoding); any other edit size is refused before anything loads, with the
  off-grid side as `field` (`"width"` or `"height"`).
- **Guidance.** On the base model `guidance_scale` defaults to 3.5 and takes 1.0 or more; a lower value is refused
  (`field="guidance_scale"`) when the run starts.
- **Weight variants.** The pipeline loads the snapshot's component folders; a configured `variant`
  (`HuggingFaceDiffusersBackendConfig(variant=...)`, `ABSTRACTVISION_DIFFUSERS_VARIANT`) is refused with
  `field="variant"`.
- **Preload.** A preload warms the pipeline with a 256 x 256 text-to-image run.
- **Seeds.** The initial noise is drawn on the CPU, so a seed gives the same noise on CUDA, MPS and the processor.
- **References.** `image_to_image` takes `image` plus up to 9 `reference_images` (10 images in all;
  `supported_request_options("image_to_image")` lists `reference_images`). One image is kept whole (downscaled only
  above 4 megapixels or 4096 pixels a side), padded to the 16-pixel grid, and the result is cropped back to its size;
  several are each fitted under 1 megapixel and centre-cropped to the grid, and the canvas follows the first.
  `extra["width"]`/`["height"]` set another size.
- **Cancellation.** `cancel_event` is checked after every step and stops the run there
  (`get_capabilities().cancellation == "step"`); vendor pipelines check it before a run only.
- **LoRA adapters.** `lora_adapters` (and the CLI's `--lora` flags) apply plain LoRA files to the transformer,
  merged into its weights by `Flux3TorchLora`
  ([`../../src/abstractvision/backends/flux3_torch_lora.py`](../../src/abstractvision/backends/flux3_torch_lora.py));
  PEFT is not used. A source is a `.safetensors` file, a folder or a repository id (its top-level
  `pytorch_lora_weights.safetensors`, else its only `.safetensors` file; with several, name one with `weight_name`,
  `subfolder` or `repo:file.safetensors`), read from the Hugging Face cache unless downloads are allowed. Two key
  layouts are read, Diffusers / PEFT names (`transformer.mode_blocks.image.0.attn.to_q.lora_A.weight`) and Black
  Forest Labs / ai-toolkit / ComfyUI names (`diffusion_model.content_mode_blocks.image.0.q_proj.lora_A.weight`, or
  `lora_down` / `lora_up` with an optional `.alpha`). Each layer changes by `scale * (alpha / rank) * up @ down`:
  alpha from the file's per-layer `.alpha` tensors when it has any, else `lora_alpha` from the PEFT configuration
  in its metadata, else a factor of 1. Several adapters stack, each with its own scale. When the snapshot is on disk,
  every file is checked against the layers recorded for its checkpoint
  ([`../../src/abstractvision/assets/flux3_transformer_layers.json`](../../src/abstractvision/assets/flux3_transformer_layers.json))
  before the pipeline loads; otherwise before any weight changes. Refused with `field="lora_adapters"` and the
  reason: a few-step adapter with its own output heads and schedule, a distillation extract, LoKr and DoRA, the
  flat kohya layout (`lora_unet_*`), an adapter for the target-timestep embedder on the base model, PEFT metadata
  that sets `alpha_pattern`, `rank_pattern`, `use_rslora` or `use_dora`, a file that is not `.safetensors`, keys
  that match no layer, an incomplete pair, a shape that does not fit, F64 tensors, and a `target_role` other than
  `transformer`. The same set again does no work; a different set, a different scale, or a request without
  adapters first restores every layer the previous set changed, reading those weights again from the snapshot's
  transformer files. MLX-Gen applies the same rules
  (see [Getting started](../getting-started.md#lora-adapters)).
- **What it refuses**, before any weights load, with `CapabilityNotSupportedError` naming the field: the Rapid-AIO
  transformer swap, a mask (masked edits), more than 9 `reference_images`, and what the catalog marks
  unsupported (a negative prompt on the distilled model, a `guidance_scale` other than 1.0 on it). On the base model,
  the pipeline refuses a negative prompt with `guidance_scale=1.0` when the run starts (`field="negative_prompt"`):
  a scale of 1.0 runs no unconditional pass, so the negative prompt would have no effect.
- **Snapshots.** A folder is a FLUX.3 snapshot when its `transformer/config.json` names `Flux3Transformer2DModel`,
  whatever the folder is called (a mirror, a local copy); such a snapshot has no `model_index.json`, and the cache
  checks, the local model listing and the load path recognise it by that file. It is complete, and loads, only when
  it holds all seven parts: `transformer/config.json`, `transformer/*.safetensors`, `text_encoder/config.json`,
  `text_encoder/*.safetensors`, `text_encoder/tokenizer.json`, `vae/config.json` and `vae/*.safetensors`. A cached
  snapshot that lacks one shows as `incomplete` in `show-model` and `catalog` with one gap per missing part (for
  example `no vae/*.safetensors`), a local folder that lacks one is not listed, and loading one fails before any
  component loads with `Local Diffusers snapshot ... is incomplete: ... (FLUX.3 files are missing (...))`. An id
  that is not yet a folder is recognised by its name.
- **Validation.** Validated on Apple silicon (MPS) against the Diffusers reference pipeline with the real weights and
  the same initial noise. PSNR in float32: 91.2 dB at 512x512, 92.1 dB at 1024x1024, 93.4 dB for a one-reference edit,
  89.3 dB for a two-reference edit; in bfloat16: 51.8, 53.3, 53.9 and 44.8 dB, and 53.3 dB for the base checkpoint
  (50 steps, guidance 3.5). It has not been run on a CUDA device.

### MiniMax-H3 (a pipeline of AbstractVision's own)

MiniMax-H3 (`MiniMaxAI/MiniMax-H3`), a video with a synchronized stereo soundtrack, also runs on NVIDIA cards:
the Diffusers backend runs it on `MiniMaxH3TorchPipeline`
([`../../src/abstractvision/backends/minimax_h3_torch.py`](../../src/abstractvision/backends/minimax_h3_torch.py)),
not on a Diffusers pipeline class. Diffusers supplies the transformer, the two autoencoders and the scheduler,
Transformers the Qwen3-VL conditioner. One loaded object serves `text_to_video` and `image_to_video` (the
request's `image` is the first frame).

- **What it reads.** The same repositories as MLX-Gen on Apple silicon: the `AbstractFramework/minimax-h3-8bit`
  (recommended), `-4bit` and `-bf16` packages, or the released `MiniMaxAI/MiniMax-H3` snapshot. A package runs at
  the width it is stored at; a request `quantize` is refused. A folder is recognised by its content (its
  `transformer/config.json` names `MiniMaxH3Transformer3DModel`), whatever its name; an id with no folder yet by
  its name. A folder is complete with `transformer/`, `text_encoder/`, `vae/` and `audio_vae/` (each a
  `config.json` and its weights) and `tokenizer/tokenizer.json`; an incomplete one is named with what it lacks.
  The weights are never downloaded during generation: a repository that is not cached is refused with the
  `abstractvision download` command that fetches it. A name that stands for the model and not for one
  repository (`minimax-h3`, a schedule name) runs the one catalog repository the cache holds, and is refused
  when it holds several or none.
- **Runtime requirement.** `diffusers>=0.40.0` (its MiniMax-H3 classes), checked when the pipeline is built; an
  older install raises `OptionalDependencyMissingError`.
- **Devices.** `device="auto"` (the CLI default) and `"cuda"` use every visible CUDA device; `"cuda:N"` uses that
  card. With two cards every transformer block runs on both at once and the video decode shares its tiles between
  them: the clip is the one-card clip, bit for bit, in a little more than half the time (see
  [Video on NVIDIA cards](../video-on-nvidia.md#how-two-cards-work-on-one-clip)). More than two cards hold
  consecutive blocks one device after the other. Without CUDA the route refuses (`field="device"`) instead of running on the
  processor; `device="cpu"` (`ABSTRACTVISION_DIFFUSERS_DEVICE=cpu`, `--diffusers-device cpu`) runs it there.
  `torch_dtype` may be `bfloat16` or `float32`; `variant` is refused.
- **Schedule.** `base_model` picks it, with the names MLX-Gen uses: `minimax-h3` (the default, 50 steps),
  `minimax-h3-turbo` (8 steps, 1344x768) or `minimax-h3-turbo-544p` (8 steps, 960x544). It comes from
  `HuggingFaceDiffusersBackendConfig(base_model=...)`, the CLI `--base-model` (`--mflux-base-model`),
  `ABSTRACTVISION_MFLUX_BASE_MODEL`, or `vision_mflux_base_model` through the AbstractCore plugin; a model id that
  is itself a schedule name selects it when `base_model` is unset. A Turbo schedule loads its lightx2v adapter
  from the Hugging Face cache; when it is absent the request fails with the command that fetches it
  (`abstractvision download <package> --base-model <schedule>`) and nothing is downloaded.
- **Requests.** `prompt` (required), `soundscape`, `music`, `generate_audio` (default true), `width` and `height`
  together, `num_frames`, `steps`, `flow_shift` (the video shift), `audio_shift`, `seed`, `memory_mode`,
  `cancel_event` and `lora_adapters`. Values left unset keep the schedule's defaults. Refused by name with
  `CapabilityNotSupportedError`: `negative_prompt`, a `guidance_scale` other than 1.0, `guidance_2`, an `fps`
  other than 24, `quantize`, an `extra` key the route does not read (it reads the progress callbacks), and a
  canvas, frame count or step count the pipeline does not run. `normalize_video_generation_request` and
  `normalize_image_to_video_request` check a request and never rewrite it. No request field carries a closing
  keyframe, so only the first frame is used.
- **Adapters.** `lora_adapters` apply to the transformer (another `target_role` is refused). The adapter list is
  fixed when the pipeline is built, so another list or scale builds it again. A Turbo schedule keeps its own
  adapter beside the request's; a request that lists that same file replaces it, at the request's scale.
- **Memory modes.** `default`, `low` and `lowest`, the modes of the pipeline, listed whatever the device. The
  mode is fixed when the pipeline is built: another mode releases the loaded pipeline and builds a new one. A
  run in `low` or `lowest` frees the transformer and the decoders, and the backend then holds no pipeline
  (`has_loaded_model()` is false). `preload()` builds the pipeline and opens the weight files without
  generating a clip.
- **Progress and cancellation.** `on_progress` receives `start`, one `denoise` event per step, `decode`,
  `generated` and `complete`; step callbacks receive the denoising steps. A set `cancel_event` stops the run at
  the next step with `GenerationCancelledError`.
- **Result.** An H.264 MP4 at 24 fps with the stereo soundtrack as AAC (`GeneratedAsset.audio`, `muxed` true),
  or without an audio stream for `generate_audio=False`. The metadata holds what the pipeline reports about the
  run (schedule, canvas, frames, steps, shifts, devices, stored widths, adapters, timings) with the export's
  `encoder`, `video_codec`, `audio_muxed` and `audio_codec`, `source: "diffusers"`, `model_id`, and, under the
  names the MLX-Gen backend uses, `model`, `base_model` and `num_frames`.
- **Placement and speed.** [Video on NVIDIA cards](../video-on-nvidia.md) describes where each part of the model
  waits, what the memory modes cost, and the measured clip times on one card, two cards and Apple silicon.

### Wan 2.2 (a pipeline of AbstractVision's own)

Wan 2.2 also runs on NVIDIA cards: the Diffusers backend runs its three models on `WanTorchPipeline`
([`../../src/abstractvision/backends/wan_torch.py`](../../src/abstractvision/backends/wan_torch.py)), not on a
Diffusers pipeline class. Diffusers supplies the transformer, the autoencoder and the scheduler, Transformers
the UMT5 text encoder. The clips are silent.

- **Models and tasks.** `wan2.2-ti2v-5b` serves `text_to_video` and `image_to_video` from one loaded object.
  `wan2.2-t2v-a14b` serves `text_to_video` only and `wan2.2-i2v-a14b` serves `image_to_video` only: the other
  task is refused by name (`CapabilityNotSupportedError`, `field="image"`), with the models that serve it. An
  image task is refused as well. `video_to_video` stays a task of MLX-Gen. Wan 2.1 and the other vendor video
  models stay disabled on this backend.
- **What it reads.** The same repositories as MLX-Gen on Apple silicon: for each model the
  `AbstractFramework/wan2.2-...-diffusers-8bit` (recommended) and `-bf16` packages, or the official
  `Wan-AI/Wan2.2-...-Diffusers` snapshot. A package runs at the width it is stored at; a request `quantize` is
  refused. The official A14B repositories store both transformers in float32: on a 16 GB card the 8-bit package
  is the practical one. A folder is recognised by its `model_index.json`, whatever its name; an id with no
  folder yet by its name. A folder is complete with its index and the `transformer/` (and, for the A14B models,
  `transformer_2/`), `text_encoder/`, `tokenizer/`, `vae/` and `scheduler/` folders; an incomplete one is named
  with what it lacks. The weights are never downloaded during generation, also with `allow_download=True`: a
  repository that is not cached is refused with the `abstractvision download` command that fetches it. A name
  that stands for the model and not for one repository (`wan2.2-t2v-a14b`, `Wan-AI/Wan2.2-T2V-A14B`) runs the
  one catalog repository the cache holds, and is refused when it holds several or none; the one-shot commands
  resolve such a name to the recommended 8-bit package first, as `download` does.
- **Runtime requirement.** `diffusers>=0.35.0` (its Wan 2.2 classes), `transformers`, `accelerate` and `ftfy`
  (installed with the Diffusers extras), checked when the pipeline is built; a missing one raises
  `OptionalDependencyMissingError`.
- **Devices.** `device="auto"` (the CLI default) and `"cuda"` let the pipeline place the model on the visible
  CUDA devices; `"cuda:N"` uses that card. Without CUDA the route refuses (`field="device"`) instead of running
  on the processor; `device="cpu"` (`ABSTRACTVISION_DIFFUSERS_DEVICE=cpu`, `--diffusers-device cpu`) runs it
  there. `torch_dtype` may be `bfloat16` or `float32`; `variant` is refused.
- **Requests.** `prompt` (required, also with a first frame), `negative_prompt`, `width`, `height`,
  `num_frames`, `fps`, `steps`, `guidance_scale`, `guidance_2` (the low-noise expert's guidance on the A14B
  models), `flow_shift`, `seed`, `memory_mode`, `cancel_event` and `lora_adapters`. Refused by name with
  `CapabilityNotSupportedError`: `soundscape`, `music`, `audio_shift`, `generate_audio=True` (a silent clip is
  what the model generates, so `generate_audio=False` is accepted), `quantize`, `guidance_2` on TI2V-5B, an
  `extra` key the route does not read (it reads the progress callbacks, `memory_mode` and `flow_shift`;
  `max_sequence_length` and `vae_tiling` are refused), and a canvas off the model's grid (multiples of 32 for
  TI2V-5B, of 16 for the A14B models), a frame count that is not `4n+1`, or a step count or frame rate below 1.
- **Defaults.** What a request leaves unset takes the values the MLX-Gen backend gives the same model
  (`WAN_VIDEO_DEFAULT_CANVASES`): 832x480; 121 frames at 24 fps and 50 steps for TI2V-5B, 81 frames at 16 fps
  and 40 steps for the A14B models; the model's guidance (`guidance_2` 3.0 for T2V-A14B and 3.5 for I2V-A14B);
  a flow shift of 3.0 for TI2V-5B at 832x480 or below. TI2V-5B is not run below 832x480 (or 480x832), as on
  MLX-Gen. A request without a `negative_prompt` runs with an empty one. `normalize_video_generation_request`
  and `normalize_image_to_video_request` return the request with these values filled in.
- **First frame.** An `image_to_video` picture keeps its aspect ratio: it is fitted inside the canvas and
  centred on black, as on MLX-Gen, and one that already has the canvas's size passes through. The metadata
  records it under `conditioning_image`.
- **Adapters.** On TI2V-5B `lora_adapters` apply to its one transformer (`target_role` unset or
  `transformer`). On the A14B models each adapter names the expert it targets with
  `target_role="high_noise_transformer"` or `"low_noise_transformer"`; one without a role is refused. The
  adapter list is fixed when the pipeline is built, so another list or scale builds it again.
- **Memory modes.** `default`, `low` and `lowest`, the modes of the pipeline, listed whatever the device. The
  mode is fixed when the pipeline is built: another mode releases the loaded pipeline and builds a new one. In
  `default` the transformer stays on the cards between clips (TI2V-5B); the A14B models take both experts off
  the cards before the decode and load the high-noise expert again for the next clip, while the pipeline stays
  built. A run in `low` or `lowest` frees the transformers, and the backend then holds no pipeline
  (`has_loaded_model()` is false); `lowest` keeps no block on a card and reads the blocks from the weight files
  for each call. `preload()` builds the pipeline without generating a clip.
- **Decode.** The autoencoder decodes in float32 on the card with the most room, after the transformer has made
  room there (its blocks wait in page-locked host memory and are back on the card for the next clip). A canvas
  that does not fit whole is decoded in the fewest overlapping tiles that fit, blended over 64 pixels; the
  metadata reports the card, the tiles and the blocks that made room under `decode`. `vae_tiling` is not a
  request option on this route.
- **Progress and cancellation.** `on_progress` receives `start`, one `denoise` event per step, `decode`,
  `generated` and `complete`; step callbacks receive the denoising steps. A set `cancel_event` stops the run at
  the next step with `GenerationCancelledError`.
- **Result.** An H.264 MP4 without an audio stream, at the request's frame rate. The metadata holds what the
  pipeline reports about the run (canvas, frames, steps, guidance, flow shift, experts, devices, stored widths,
  adapters, timings) with the export's `encoder` and `video_codec`, `source: "diffusers"`, `model_id`, and,
  under the names the MLX-Gen backend uses, `task`, `model`, `base_model` (the model's key), `num_frames`,
  `guidance_2`, `quantization_bits` and `conditioning_image`.
- **Placement.** With two cards each card holds a copy of the transformer and computes one of the two
  evaluations of a guided step, at the same time. A copy keeps the blocks its card has room for; the others
  wait in one page-locked host copy that both cards read, and each is copied to its card on a stream of its own
  while the block before it computes. Without guidance a step is one evaluation, on the first card. With one card
  the two evaluations run one after the other. The A14B models hold one expert at a time; the low-noise
  expert's visiting blocks are read into host memory while the high-noise expert computes. The metadata reports,
  per expert, the placement, the blocks resident and visiting per card, the host copy's size and its load time.
  [Video on NVIDIA cards](../video-on-nvidia.md#wan-22) has the measured times.

### FLUX.2 [klein], Z-Image and ERNIE-Image from MLX-Gen packages (pipelines of AbstractVision's own)

The AbstractFramework MLX-Gen image packages that Apple silicon runs through MLX-Gen also run on NVIDIA
cards through this backend, from the same files: `AbstractFramework/flux.2-klein-4b-8bit`,
`AbstractFramework/z-image-turbo-8bit` and `AbstractFramework/ernie-image-turbo-8bit` (and the other
packages of the same families, see "Not validated"). Each runs on a pipeline of AbstractVision's own
(`flux2_torch.py`, `zimage_torch.py`, `ernie_torch.py`, on `packaged_image_torch.py`). The linear
layers stay packed as stored (2 to 8 bits, `packed_weights.PackedLinear`) and are rebuilt for the
length of each call. Diffusers supplies the network classes and the scheduler, Transformers the text
encoders (Qwen3 for FLUX.2 and Z-Image, Ministral for ERNIE-Image). Prompt encoding, the schedule, the
loop and decoding follow the Diffusers pipelines of the same models (`Flux2KleinPipeline`,
`ZImagePipeline`, `ZImageImg2ImgPipeline`, `ErnieImagePipeline`); on random miniature models in
float32 they give the same pixels as those pipelines within one 8-bit level.

- **What runs it.** The model is named by its package id (`--model AbstractFramework/flux.2-klein-4b-8bit`)
  or a folder. A folder is recognised by its content (its transformer index names the model's layers),
  whatever its name; a package id with no folder yet by its name. On an NVIDIA host the catalog names of
  FLUX.2 [klein] 4B, Z-Image Turbo and ERNIE-Image Turbo (`flux2-klein-4b`, `z-image-turbo`,
  `ernie-image-turbo`) select their AbstractFramework 8-bit packages, and the one-shot commands' local
  default is this backend with `AbstractFramework/flux.2-klein-4b-8bit`; on other hosts the names keep
  their selection. The official Diffusers repositories (`black-forest-labs/FLUX.2-klein-4B`,
  `Tongyi-MAI/Z-Image-Turbo`, `baidu/ERNIE-Image-Turbo`), named by their ids, keep the vendor
  pipelines. A package carries no
  configuration: the dimensions are those of the released models (FLUX.2 [klein] 4B or 9B, told apart
  by the stored text projection; the distilled or base checkpoint by the package name).
- **FLUX.2 [klein].** `text_to_image`; `image_to_image` with `image` and up to 9 `reference_images`:
  the images condition the generation (as in `Flux2KleinPipeline`); the canvas follows the first
  image; each image is fitted within 1024x1024 pixels and cropped to the 16-pixel grid. With
  `image_strength` in (0, 1] and one image, the latent route runs instead: the image is noised to the
  schedule's last `image_strength` part and denoised, as on MLX-Gen (the command line's `--strength`).
  With the package loaded, a 1024x1024 latent edit at strength 0.4 or 0.7 takes 1.9 s. The distilled packages run 4
  steps and refuse a `negative_prompt` and a `guidance_scale` other than 1.0. Masks, outpainting and
  reframing are refused by name.
- **Z-Image.** `text_to_image`. Turbo runs 9 steps and refuses a `negative_prompt` and a
  `guidance_scale` other than 0 or 1.0. The catalog routes Z-Image's `image_to_image` to MLX-Gen, so
  this backend does not serve it.
- **ERNIE-Image.** `text_to_image`, 8 steps without classifier-free guidance; a `guidance_scale` above
  1.0 runs it, with the negative prompt as the unconditional text. Sizes are multiples of 16. The
  prompt enhancer of the official repository is not part of the package and does not run.
  `image_to_image` is not served.
- **Placement.** `device="auto"` (the command line's default) and `"cuda"` use the visible cards: with
  two, the text encoder and the autoencoder sit on the second and the transformer on the first, so
  nothing moves between images and the decode never lands on the transformer's card. With one card
  (`"cuda:N"`, `--diffusers-device cuda:0`, or one visible) everything sits on it when it fits with
  2 GiB to spare; else, and with `memory_mode="low"`, the text encoder is read onto the card for each
  new prompt and released after it. Encoded prompts are kept (the last eight). Tensors move between
  cards through host memory.
- **Batches.** `--count N` (`VisionManager.generate_image_batch`) hands the batch to the backend
  (`generate_images`), which runs the images one after another on the loaded pipeline.
- **Checkpoint.** Whether a package is the distilled or the base checkpoint is read from its README
  (`base_model:`, which MLX-Gen writes), else from a known package name in its path; a folder with
  neither is refused with the known names. Before any weight loads, the tensors of every component
  are checked against the model: a missing tensor, another shape or a tensor nothing reads is
  refused.
- **Guidance and seeds.** Z-Image's `guidance_scale` follows MLX-Gen's convention
  (`negative + g * (positive - negative)`, none at 1.0 or below), so a request gives the same
  strength on both hosts. The initial noise is drawn on the processor: a seed gives the same image
  on every card.
- **Other options.** `lora_adapters` are refused (`field="lora_adapters"`); `torch_dtype` is
  `bfloat16` (the default on a card) or `float32`; `memory_mode` is `default` or `low`. Progress
  callbacks receive every step, and a set `cancel_event` stops the run at the next step.

### SeedVR2 from MLX-Gen packages (a pipeline of AbstractVision's own)

`AbstractFramework/seedvr2-3b-8bit` runs `image_upscale` on NVIDIA cards through this backend
(`seedvr2_torch.py`, `seedvr2_torch_nets.py`: the transformer and the 3-D autoencoder written on
PyTorch after MLX-Gen's, with MLX-Gen's module names, so the package loads with no key mapping).

- **Command.** `abstractvision upscale --provider diffusers --model AbstractFramework/seedvr2-3b-8bit
  --image photo.png`. `upscale` defaults to the MLX-Gen provider, so `--provider diffusers` is needed on
  an NVIDIA host. `--resolution` takes a short edge in pixels or a scale (`2x`, the command's default),
  `--softness` 0 to 1 (the command's default 0.25), `--seed`; `--scale` is read as `--resolution
  <scale>x`; `--quantize` is refused (the package runs at the width it is stored at).
- **Defaults.** As on MLX-Gen: one step on a uniform schedule, four when the one-step output shows the
  8-pixel lattice residue; wavelet color correction against the source; the source reflect-padded to
  the 16-pixel grid; the decode tiled above one megapixel.
- **Text embedding.** SeedVR2 conditions on a fixed text embedding (58 x 5120 values) that the
  packages do not hold. The pipeline reads it from a `pos_emb.safetensors` or `pos_emb.pt` in the
  package folder, else from the file named by `ABSTRACTVISION_SEEDVR2_POS_EMB`, else from the vendor's
  file in the Hugging Face cache: `pos_emb.pt` (0.6 MB, a PyTorch pickle read with
  `torch.load(..., weights_only=True)`) of the official `ByteDance-Seed/SeedVR2-3B` repository. Nothing
  is fetched during restoration unless the backend may download (`allow_download`,
  `--diffusers-allow-download`); when the file is nowhere, the request is refused with the command
  that fetches it: `hf download ByteDance-Seed/SeedVR2-3B pos_emb.pt`.
- **Placement.** As for the image models: with two cards the autoencoder sits on the second.

## MLX-Gen backend (local Apple-first)

**When to use**
- You want local quantized MLX generation through the optional MLX-Gen runtime. This release is validated on Apple Silicon first, and the install extra also exposes the upstream Linux/CUDA path when `mlx[cuda13]` markers apply.
- You want the AbstractFramework-published q4/q8 prepared folders from the [AbstractFramework/mlx-gen Hugging Face collection](https://huggingface.co/collections/AbstractFramework/mlx-gen/).
- You want the official MLX-Gen `0.40.3+` FIBO snapshots (`briaai/FIBO`, `briaai/Fibo-lite`, `briaai/Fibo-Edit`, `briaai/Fibo-Edit-RMBG`).
- You want FLUX.3 Image Klein, which needs `mlx-gen>=0.41.1` (the `mlx-gen` extra installs `mlx-gen>=0.41.1,<0.42.0`): the distilled model from the AbstractFramework packages `AbstractFramework/flux-3-image-klein-8bit` (recommended), `-4bit` (a mixed-width package: 6-bit transformer, 4-bit text encoder) and `-bf16`, or either checkpoint from the official repositories (`black-forest-labs/flux-3-image-klein`, `black-forest-labs/flux-3-image-klein-base`).
- You want the official Prism ML Bonsai checkpoints, ternary 2-bit (`prism-ml/bonsai-image-ternary-4B-mlx-2bit`) or binary 1-bit (`prism-ml/bonsai-image-binary-4B-mlx-1bit`), for very small local `text_to_image`.
- You want SeedVR2 single-image upscaling through canonical `AbstractFramework/seedvr2-{3b,7b}-{8bit,4bit}` packages or the official `ByteDance-Seed/SeedVR2-*` bases.
- You want local Wan 2.2 video generation through MLX-Gen `0.40.3+`, including the prepared TI2V package and the task-specific A14B `text_to_video` / first-frame `image_to_video` packages.

Install:
- `pip install "abstractvision[mlx-gen]"` (or `pip install "abstractvision[all-apple]"`)
- `pip install "abstractvision[mflux]"` remains a compatibility alias for older install instructions.

Model presets:
- See what's downloadable for your machine/engine:
  - `abstractvision catalog --provider mlx-gen` (add `--all` for full fallback list)
  - Tip: `--provider mlx-gen` implies `--target mlx` (you usually set one or the other).
- Download an exact published model repo into the Hugging Face cache (legacy `~/models` trees auto-migrate when encountered):
  - `abstractvision download AbstractFramework/flux.2-klein-4b-4bit --provider mlx-gen`
  - `abstractvision download AbstractFramework/flux.2-klein-4b-8bit --provider mlx-gen`
  - `abstractvision download AbstractFramework/qwen-image-2512-4bit --provider mlx-gen`
  - `abstractvision download AbstractFramework/qwen-image-edit-2511-4bit --provider mlx-gen`
  - `abstractvision download AbstractFramework/z-image-4bit --provider mlx-gen`
  - `abstractvision download AbstractFramework/z-image-turbo-4bit --provider mlx-gen`
  - `abstractvision download AbstractFramework/ernie-image-turbo-4bit --provider mlx-gen`
  - `abstractvision download AbstractFramework/ernie-image-turbo-8bit --provider mlx-gen`
  - `abstractvision download briaai/FIBO --provider mlx-gen`
  - `abstractvision download briaai/Fibo-lite --provider mlx-gen`
  - `abstractvision download briaai/Fibo-Edit --provider mlx-gen`
  - `abstractvision download briaai/Fibo-Edit-RMBG --provider mlx-gen`
  - `abstractvision download prism-ml/bonsai-image-ternary-4B-mlx-2bit --provider mlx-gen`
  - `abstractvision download AbstractFramework/flux-3-image-klein-8bit --provider mlx-gen` (gated: accept the FLUX Kommunity License v1.0 on the package page first; `abstractvision download flux3-image-klein` picks this package, `--bits 4` or `--bits 16` another)
  - `abstractvision download Wan-AI/Wan2.2-TI2V-5B-Diffusers --provider mlx-gen`
  - `abstractvision download AbstractFramework/wan2.2-t2v-a14b-diffusers-8bit --provider mlx-gen`
  - `abstractvision download AbstractFramework/wan2.2-i2v-a14b-diffusers-8bit --provider mlx-gen`
  - `abstractvision download AbstractFramework/seedvr2-3b-8bit --provider mlx-gen`
  - `abstractvision download AbstractFramework/seedvr2-7b-8bit --provider mlx-gen`
- q4 repos are the default recommendation for most generation/edit models. Use the exact
  matching `AbstractFramework/...-8bit` model id when quality is paramount. Qwen
  and ERNIE q4 prepared folders can mix q4 and q8 components, but remain the
  default prepared choice.
- `abstractvision t2i`, `abstractvision i2i`, and Python callers select q4/q8
  by exact model id. Quantization is metadata of the published folder, not a
  generation-time parameter.
- A model id that names a precision (`-8bit`, `-4bit` or `-bf16`, as in `AbstractFramework/minimax-h3-bf16`,
  `minimax-h3-bf16` or `wan2.2-ti2v-5b-diffusers-bf16`) names exactly that package. Its own cached snapshot runs;
  when it is not cached, the request is refused as not available in the Hugging Face cache, with the download
  command, or the package is downloaded when the backend allows downloads (never a repository the catalog marks
  `explicit_download`, such as the MiniMax-H3 packages). Another cached package of the same model, or its cached
  source repository, never runs in its place.
- A source repository id (`black-forest-labs/FLUX.2-klein-4B`, `Tongyi-MAI/Z-Image`, `Qwen/Qwen-Image-2512`,
  `baidu/ERNIE-Image-Turbo`, ...) whose own snapshot is in the Hugging Face cache is that model: it runs the
  released 16-bit weights, unquantized, as `mlxgen generate --model <id>` does, even when one of its
  prepared packages is cached too. The snapshot counts when it can load as the model: `model_index.json` and
  readable `transformer/*.safetensors`, no partial download. It is a source, not a prepared package, as id or
  as folder: `get_capabilities().quantize_bits` lists the engine's load-time widths and a request may set
  `quantize`. The AbstractCore plugin passes such an id to the backend unchanged. A source runs at several
  times a prepared package's memory (the 16-bit weights against q8 or q4). When the source is not cached (or
  lacks those files), an id that maps to several prepared packages is refused as ambiguous, naming them: use
  the exact package id.
- `abstractvision upscale` defaults to `--provider mlx-gen --model AbstractFramework/seedvr2-3b-8bit --resolution 2x --softness 0.25`.
  Use `--resolution <pixels>` for a target short edge,
  `AbstractFramework/seedvr2-7b-8bit` when memory allows, and q4 SeedVR2
  packages only when memory is tight. `--scale 2x` remains accepted when
  `--resolution` is omitted. `--quantize` is reserved for official/source-weight runs.
- SeedVR2 model chooser:
  - `AbstractFramework/seedvr2-3b-8bit`: default q8 package.
  - `AbstractFramework/seedvr2-7b-8bit`: higher-quality 7B package when memory allows.
  - `AbstractFramework/seedvr2-3b-4bit` / `AbstractFramework/seedvr2-7b-4bit`: lower-memory packages.
  - `ByteDance-Seed/SeedVR2-3B` / `ByteDance-Seed/SeedVR2-7B`: official source weights; pass `--quantize 8` or `--quantize 4` if runtime quantization is needed.
- Prepared local folders work as model values. For example:
  `abstractvision upscale --provider mlx-gen --model /path/to/seedvr2-7b-8bit --image ./input.png --resolution 2x --softness 0.25 --open`.
- Bonsai ternary and Bonsai binary are pre-packed low-bit MLX artifacts, not q4/q8 prepared folders. Use the exact repo id; guidance is fixed at 1.0 and negative prompts are ignored.
- FLUX.3 Image Klein runs as the MLX-Gen models `flux3-image-klein` and `flux3-image-klein-base` (`Flux3Klein`; one instance serves text-to-image and edits), the distilled model from its AbstractFramework packages (`AbstractFramework/flux-3-image-klein-8bit`, the recommended one; `-4bit`, a mixed-width package, not a uniform 4-bit one: 6-bit transformer, 4-bit text encoder, bfloat16 autoencoder; `-bf16`) or either model from its official 16-bit repository. A package loads as stored and refuses load-time `quantize`; on an official repository load-time `quantize` applies (`quantize=4` is a 6-bit transformer with a 4-bit text encoder, the widths of the 4-bit package; the 8-bit weights are closer to bfloat16). On MLX-Gen the key `flux3-image-klein` names several packages and is refused as ambiguous: name a package id, or the repository id for the official snapshot. The distilled model runs 16 steps and refuses a `guidance_scale` other than 1.0 and a negative prompt (`field="negative_prompt"`); the base model runs 50 steps with guidance 3.5 (sent to the engine when the request sets none), takes a negative prompt, and refuses a `guidance_scale` below 1.0. `width` and `height` must be multiples of 16, except for an edit of one image at that image's own displayed size; any other size is refused with the off-grid side as `field`. `extra["scheduler"]` is refused (`field="scheduler"`): the engine samples with its own schedule. `list_provider_models()` publishes these as constraints (`guidance_scale` `{"min": 1.0}` on the base model, `width`/`height` `{"multiple_of": 16}`). Edits run the `flux3.edit` row with one image and `flux3.multi-reference` with 2 to 10; without `extra["width"]`/`["height"]` the result has the size of a single source image, or the first image's canvas. LoRA adapters (the request's, or the configured defaults) reach `Flux3Klein` as `lora_paths` and `lora_scales` on all three rows, as for the other families, and a different adapter set or scale loads the model again. MLX-Gen checks the files when it loads the model, with the same rules as the Diffusers backend's pipeline (see [Getting started](../getting-started.md#lora-adapters)). The other refusals come before anything loads; a negative prompt with guidance 1.0 on the base model is refused by the engine when the run starts. Measured times and memory: [Getting started](../getting-started.md#41-flux3-image-klein).
- Current shipped backend coverage includes `text_to_image` for FLUX.2 klein/base, FLUX.3 Image Klein, Qwen Image, Z-Image, Z-Image Turbo, ERNIE Image Turbo, FIBO, Fibo-lite, Bonsai ternary, and Bonsai binary. `image_to_image` edits are implemented for FLUX.2 klein/base, FLUX.3 Image Klein (up to 10 images), base Qwen Image and Z-Image (latent image-to-image; Z-Image Turbo also masked), Qwen Image Edit, ERNIE Image Turbo, FIBO, Fibo-lite, Fibo-Edit, and Fibo-Edit-RMBG; `image_strength` selects FLUX.2's latent route (see [docs/api.md](../api.md#mlx-gen-image-routes)); FIBO Edit snapshots support masks where the runtime supports them, and FLUX.2 klein runs masked edits with `Flux2KleinInpaint`. `image_upscale` is implemented for SeedVR2.

One-shot shell commands:

```bash
abstractvision t2i --provider mlx-gen --model AbstractFramework/qwen-image-2512-4bit "a studio product photo of a white ceramic mug with the AbstractFramework logo" --steps 20 --guidance-scale 1.0 --open
abstractvision i2i --provider mlx-gen --model AbstractFramework/qwen-image-edit-2511-4bit --image ./input.png "replace the background with a clean white studio setup" --steps 20 --guidance-scale 2.5 --strength 0.75 --open
abstractvision t2i --provider mlx-gen --model briaai/FIBO "a studio product photo of a white ceramic mug with the AbstractFramework logo" --steps 50 --guidance-scale 4.0 --open
abstractvision t2i --provider mlx-gen --model prism-ml/bonsai-image-ternary-4B-mlx-2bit "a bonsai tree in a quiet ceramic studio" --steps 4 --guidance-scale 1.0 --open
abstractvision i2i --provider mlx-gen --model briaai/Fibo-Edit --image ./input.png "remove the background and keep the object edges clean" --steps 20 --guidance-scale 4.0 --open
abstractvision upscale --provider mlx-gen --model AbstractFramework/seedvr2-3b-8bit --image ./input.png --resolution 2x --softness 0.25 --open
abstractvision upscale --provider mlx-gen --model /path/to/seedvr2-7b-8bit --image ./input.png --resolution 2x --softness 0.25 --open
abstractvision t2v --provider mlx-gen --model AbstractFramework/wan2.2-t2v-a14b-diffusers-8bit "a red fox walking through a snowy forest, cinematic" --width 432 --height 240 --frames 41 --fps 10 --steps 20 --guidance-scale 4.0 --guidance-2 3.0 --open
abstractvision i2v --provider mlx-gen --model AbstractFramework/wan2.2-i2v-a14b-diffusers-8bit --image ./first-frame.png "slow camera push-in" --width 432 --height 240 --frames 41 --fps 10 --steps 20 --guidance-scale 3.5 --guidance-2 3.5 --open
```

MLX-Gen image, edit, and Wan video progress is surfaced as normalized progress
events. Shell image commands accept `--progress`; shell video commands and the
interactive CLI render denoise-step progress with frame context by default.
Python and AbstractCore callers can pass `on_progress(event)` to receive the
same events. Image events carry denoise-step `progress`; video events also carry
`frame`, `total_frames`, and `frame_progress`.

MLX-Gen LoRA support uses the shared AbstractVision `lora_adapters`
contract across Python, CLI, and AbstractCore. Catalog rows surface backend
truth for each exact route through:

- `supports_lora`
- `lora_status`
- `lora_target_roles`
- `lora_validation_profile`

Wan LoRA callers must respect route-specific target roles. TI2V-5B uses
`transformer`. A14B routes require explicit
`high_noise_transformer` / `low_noise_transformer` assignment.

Quantization guidance:

- The upstream LightX2V Qwen Lightning docs warn against mixing a BF16-trained
  Lightning LoRA with the raw unscaled FP8 Qwen base
  (`qwen_image_fp8_e4m3fn.safetensors`); that pairing can produce grid
  artifacts. Use the fp8-trained Lightning LoRA variant on that raw FP8 base,
  or use a scaled FP8/BF16-compatible base with the BF16-trained Lightning
  LoRA instead. Reference:
  <https://github.com/ModelTC/LightX2V-Qwen-Image-Lightning#-using-lightning-loras-with-fp8-models>
- AbstractVision's normal local MLX-Gen routes are curated q4/q8 prepared
  folders rather than that raw upstream FP8 base. For local LoRA-heavy Qwen and
  Wan runs, prefer the curated `...-8bit` routes when memory allows; q4 remains
  the lighter fallback.

Use `abstractvision show-model <model-id>` for one route's defaults and
`abstractvision adapters --provider mlx-gen --model <model-id> --task <task>`
for the locally cached overlay inventory on that route.

Interactive CLI/REPL commands:

```text
/backend mlx-gen AbstractFramework/qwen-image-2512-4bit
/t2i "a studio product photo of a white ceramic mug with the AbstractFramework logo" --steps 20 --guidance-scale 1.0 --open
/backend mlx-gen AbstractFramework/qwen-image-edit-2511-4bit
/i2i --image ./input.png "replace the background with a clean white studio setup" --steps 20 --guidance-scale 2.5 --strength 0.75 --open
/backend mlx-gen briaai/FIBO
/t2i "a studio product photo of a white ceramic mug with the AbstractFramework logo" --steps 50 --guidance-scale 4.0 --open
/backend mlx-gen prism-ml/bonsai-image-ternary-4B-mlx-2bit
/t2i "a bonsai tree in a quiet ceramic studio" --steps 4 --guidance-scale 1.0 --open
/backend mlx-gen AbstractFramework/wan2.2-t2v-a14b-diffusers-8bit
/t2v "a red fox walking through a snowy forest, cinematic" --width 432 --height 240 --frames 41 --fps 10 --steps 20 --guidance-scale 4.0 --guidance-2 3.0 --open
/backend mlx-gen AbstractFramework/wan2.2-i2v-a14b-diffusers-8bit
/i2v --image ./first-frame.png "slow camera push-in" --width 432 --height 240 --frames 41 --fps 10 --steps 20 --guidance-scale 3.5 --guidance-2 3.5 --open
```

Config/env:
- `ABSTRACTVISION_PROVIDER=mlx-gen` (alias: `ABSTRACTVISION_BACKEND=mlx-gen`)
- `ABSTRACTVISION_MFLUX_MODEL=AbstractFramework/flux.2-klein-4b-4bit` (or routed ids like `mlx-gen/AbstractFramework/flux.2-klein-4b-4bit`)
- Optional: `ABSTRACTVISION_MFLUX_BASE_MODEL`, `ABSTRACTVISION_MFLUX_ALLOW_DOWNLOAD`, `ABSTRACTVISION_MODEL_DIR` (legacy migration root only)
- Legacy `mflux` provider values and routed ids remain accepted as compatibility aliases.

Non-curated MLX-Gen models:
- If you have an MLX-Gen-compatible Hugging Face repo id that is not in `model-presets`, you can still use it:
  - Pre-download it with `abstractvision download org/name` (HF cache) or `hf download org/name`
  - Set `ABSTRACTVISION_MFLUX_MODEL` to that repo id or local path (the base model is inferred from a local folder's own name or card, or, inside a Hugging Face cache, its repo id, never from a parent directory; otherwise set `ABSTRACTVISION_MFLUX_BASE_MODEL=qwen-image`).

Runtime behavior notes:
- MLX-Gen request normalization is backend-level, so model constraints such as fixed guidance for turbo/distilled families, minimum step counts, and unsupported negative prompts are handled the same way through the CLI/REPL, playground API, and AbstractCore.
- Local MLX-Gen `image_to_image` is supported for FLUX.2 klein/base, FLUX.3 Image Klein, base Qwen Image, Z-Image, Qwen Image Edit, ERNIE Image Turbo, FIBO, and FIBO Edit models. Route-aware masked edit is available on `AbstractFramework/qwen-image-edit-2511-8bit`, FLUX.2 klein, Z-Image Turbo, `briaai/Fibo-Edit`, and `briaai/Fibo-Edit-RMBG`; unsupported routes fail closed instead of silently dropping the mask.
- Local MLX-Gen runs structured control on `AbstractFramework/qwen-image-8bit` only (`QwenImageControlNet`, see [docs/api.md](../api.md#control-image-control_image)); on any other model a typed `control_image` (CLI `--control-image`) is refused with `CapabilityNotSupportedError` (`field="control_image"`), as on every other built-in backend, and is never reinterpreted as an image edit.
- Edit strength is passed as `strength` and normalized to MLX-Gen's `image_strength` parameter where the runtime supports it.
- Local MLX-Gen video is implemented for `Wan-AI/Wan2.2-TI2V-5B-Diffusers`, `AbstractFramework/wan2.2-ti2v-5b-diffusers-8bit`, and the task-specific Wan A14B packages `AbstractFramework/wan2.2-t2v-a14b-diffusers-8bit` / `AbstractFramework/wan2.2-i2v-a14b-diffusers-8bit`. TI2V-5B should be run at `832x480` / `480x832` or above in practice. Wan A14B dimensions must be multiples of 16 and can still be smoke-tested at `480x240`.
- Local MLX-Gen also serves MiniMax-H3 (`MiniMaxAI/MiniMax-H3`; packages `AbstractFramework/minimax-h3-8bit`, `-bf16`, `-4bit`): a video with a synchronized stereo soundtrack, `text_to_video` and first-frame `image_to_video`. Set `base_model` to `minimax-h3-turbo-544p`, `minimax-h3-turbo` or `minimax-h3` to pick the schedule. Requests take `soundscape`, `music`, `generate_audio`, `flow_shift` (the video shift) and `audio_shift`; MLX-Gen's capability row and its own MiniMax-H3 planning code (aspect window, prompt composition, adapter check) decide what is accepted, and every value is checked before any weights load, with an error that names the field. Results are the MP4 with its AAC track plus `GeneratedAsset.audio` and `GeneratedAsset.audio_summary()`; a track MLX-Gen could not mux is kept as a WAV (a second artifact when a store is set). `preload()` loads the model without a warm-up run, as for Wan. The weights are never downloaded during generation (gated; territorial licence). See [Video with sound](../api.md#video-with-sound-minimax-h3). `abstractvision download MiniMaxAI/MiniMax-H3 --base-model minimax-h3-turbo-544p` fetches the recommended package and the Turbo adapter. On NVIDIA cards the Diffusers backend runs the same repositories: see [MiniMax-H3 (a pipeline of AbstractVision's own)](#minimax-h3-a-pipeline-of-abstractvisions-own).
- Every MLX-Gen request takes `cancel_event` (stopped between steps, `GenerationCancelledError`; what stays loaded per family is listed under [Host integration](../api.md#host-integration)) and load-time `quantize` (validated against the route; refused on prepared packages); `describe_routes()` returns MLX-Gen's capability rows as JSON; progress callback errors are logged and never stop a run. The backend holds one model instance: a request with another model, adapter set, `quantize` or block streaming releases the loaded one (and clears the MLX cache) before the new one loads. Result metadata names models and adapters by repo id or file name, never by local path. Diffusers (except FLUX.3 and MiniMax-H3, which stop between steps) and stable-diffusion.cpp check `cancel_event` before a run and refuse `quantize` and, except Diffusers on MiniMax-H3, the soundtrack options; the OpenAI-compatible backend sends them to a remote that advertises them, and cancels the remote job when `cancel_event` is set (see its section above). See [Host integration](../api.md#host-integration).
- Task-specific Wan A14B uses two guidance controls. `guidance_scale` controls the primary/high-noise stage and `guidance_2` controls the second-stage/low-noise stage. `guidance_2` is a typed video request field, CLI/REPL flag `--guidance-2`, and registry parameter default; it is not passed through `extra`.
- Wan requests can pass `max_sequence_length` through Python `extra={...}` or CLI/REPL `--max-sequence-length`.
- Each Wan model has its own default size (`WAN_VIDEO_DEFAULT_CANVASES`): 832x480 for TI2V-5B (121 frames at 24 fps, 50 steps) and for the A14B models (81 frames at 16 fps, 40 steps). Explicit `width`, `height`, `num_frames`, `fps` and `steps` always win. The Wan VAE decode runs in overlapping spatial tiles by default; `extra={"vae_tiling": False}` / CLI `--no-vae-tiling` decodes whole frames. Measured memory per size: [FAQ](../faq.md#how-much-memory-does-wan-video-need).
- Generation does not silently download model files. Missing-cache errors tell you which `abstractvision download ... --provider mlx-gen` or `mlxgen` preparation step is needed.
- `memory_mode="low"` (CLI `--memory-mode low`) runs a request in MLX-Gen low-RAM mode as the route's `mlxgen` command does with `--low-ram`, with the 1 GB MLX cache set before the model loads: on image and edit routes mlx-gen's `MemorySaver` tiles the VAE decode and frees the text encoders before the denoising loop and the transformer after it; on Wan routes the MLX cache is cleared after every step and transformer block and the denoisers are released before the decode (and, on A14B, the inactive expert); on MiniMax-H3 the transformer is freed before the decode; on SeedVR2 upscaling the cache limit is the whole change. Image, edit, Wan and MiniMax-H3 instances are dropped when a `low` run ends and loaded again by the next request, a batch item included (MiniMax-H3 after `lowest` too), so every item of a batch peaks as one `low` run; SeedVR2 keeps its instance. The 1 GB limit is never raised above a limit already in force, and `default` runs leave the limit to MLX-Gen. `memory_mode="lowest"` adds transformer block streaming (`--stream-blocks`) and is accepted only for models whose routes stream transformer blocks; it is accepted for MiniMax-H3 and refused on every other current catalog model. See [Memory modes](../api.md#memory-modes-memory_mode).

Code pointers:
- Config: `MLXGenBackendConfig` / compatibility alias `MFluxBackendConfig` ([`../../src/abstractvision/backends/mflux.py`](../../src/abstractvision/backends/mflux.py))
- Backend: `MLXGenVisionBackend` / compatibility alias `MFluxVisionBackend` ([`../../src/abstractvision/backends/mflux.py`](../../src/abstractvision/backends/mflux.py))

## stable-diffusion.cpp backend (local GGUF/checkpoints)

**When to use**
- You want to run single-file Stable Diffusion checkpoints/GGUF or component-based GGUF diffusion models locally.

Runtime modes (auto-selected):
- **CLI mode** via `sd-cli` (stable-diffusion.cpp executable) when available in `PATH`
- **Python mode** via `stable-diffusion-cpp-python` when `sd-cli` is not available

Notes:
- If you care about **GPU acceleration** (macOS **Metal**, NVIDIA **CUDA**, etc.), prefer **CLI mode** via `sd-cli`.
- Python bindings run whatever backend the installed wheel was built with. On macOS, that often means **CPU-only**, so FLUX/Qwen-class models can be extremely slow.
- Operators who want to hide GGUF presets (and reject GGUF execution) on macOS can set `ABSTRACTVISION_DISABLE_GGUF_ON_MACOS=1`.
- `memory_mode="low"` keeps the model parameters in system RAM and moves them to the compute device when needed: `--offload-to-cpu` for `sd-cli` (an operator's own flag stays) and `offload_params_to_cpu` for the Python binding, which reloads the model when the loaded one was not offloaded. On a CPU-only build the parameters are in RAM already. `"lowest"` is refused.
- The optional python binding is constrained below `0.4.6` because that sdist
  currently misses vendored CMake files needed by native Linux builds.
- Interactive CLI selection supports both `/backend sdcpp <model_key|model.gguf|model.safetensors> [sd_cli_path]` and
  `/backend sdcpp <diffusion_model.gguf> <vae.safetensors> <llm.gguf> [sd_cli_path]`.
- One-shot CLI, playground, and the AbstractCore plugin can also accept curated `sdcpp` model keys such as
  `flux2-klein-base-4b` or `qwen-image` after `abstractvision download ... --provider sdcpp`.
- Python code and AbstractCore plugin configuration can also pass component paths such as `clip_l`, `clip_g`, `t5xxl`, `llm_vision`, plus `extra_args` and `cwd`. Local image generation is not killed by a default timeout.

Code pointers:
- Config: `StableDiffusionCppBackendConfig` ([`../../src/abstractvision/backends/stable_diffusion_cpp.py`](../../src/abstractvision/backends/stable_diffusion_cpp.py))
- Backend: `StableDiffusionCppVisionBackend` ([`../../src/abstractvision/backends/stable_diffusion_cpp.py`](../../src/abstractvision/backends/stable_diffusion_cpp.py))
