# AbstractCore integration

AbstractVision offers two integration surfaces for AbstractCore:

1) **Capability plugin** (so `abstractcore` can discover a vision backend)
2) **Tool helpers** (so you can expose vision tasks as tools with artifact-ref outputs)

Code pointers:
- Plugin: [`../../src/abstractvision/integrations/abstractcore_plugin.py`](../../src/abstractvision/integrations/abstractcore_plugin.py)
- Tools: [`../../src/abstractvision/integrations/abstractcore.py`](../../src/abstractvision/integrations/abstractcore.py)
- Entry point registration: [`../../pyproject.toml`](../../pyproject.toml) (`[project.entry-points."abstractcore.capabilities_plugins"]`)

See also:
- Artifacts: [docs/reference/artifacts.md](artifacts.md)
- Backends: [docs/reference/backends.md](backends.md)

## 1) Capability plugin (AbstractCore → VisionCapability)

The plugin registers these backend ids:

- `abstractvision:openai` (default backend id) and `abstractvision:openai-compatible` (legacy compatibility backend id) are registered by [`../../src/abstractvision/integrations/abstractcore_plugin.py`](../../src/abstractvision/integrations/abstractcore_plugin.py). The implementation also supports local backends.

Current behavior:
- Default `abstractvision:openai`: OpenAI HTTP (`https://api.openai.com/v1`). Set `OPENAI_API_KEY`.
- Endpoint profiles: `provider="endpoint:<id>"` on `t2i` / `i2i` (and the batch, video and upscale methods) sends the request to that profile's OpenAI-compatible endpoint with its base URL and API key, for example `llm.vision.t2i("a red cube", provider="endpoint:relay", model="gpt-image-2")`. The profile comes from the resolver a host attached to the Core provider (`resolve_provider_endpoint_profile`, which AbstractRuntime sets for AbstractGateway runs), else the ambient resolver in `abstractcore.providers.endpoint_context`, else AbstractCore's `provider_profiles`. Only `openai` and `openai-compatible` profiles are accepted; an `openai-compatible` profile without a key never borrows `OPENAI_API_KEY`.
- OpenAI model ids are configured, not discovered dynamically. Providers may expose an OpenAI-compatible `GET /models` catalog; AbstractVision exposes it through `abstractvision provider-models`, `VisionManager.list_provider_models(...)`, and the plugin method `llm.vision.list_provider_models(...)`, but the plugin does not call it automatically or use it to select a model. The static plugin default is `gpt-image-1`; set `OPENAI_IMAGE_MODEL_ID`, `OPENAI_IMAGE_MODEL`, `ABSTRACTVISION_MODEL_ID`, or `vision_model_id` for newer provider models.
- Compatible HTTP: set `OPENAI_BASE_URL` to a local/remote compatible `/v1` server. Set `ABSTRACTVISION_BACKEND=openai-compatible` when you want to force compatible-endpoint semantics.
- Legacy `abstractvision:openai-compatible`: keeps compatible-endpoint defaults when that backend id is selected directly.
- Local Diffusers: install `abstractvision[diffusers]`, then set `ABSTRACTVISION_BACKEND=diffusers` with `runwayml/stable-diffusion-v1-5` or another supported Diffusers model (FLUX.3 Image Klein also needs `diffusers>=0.42.0` and `transformers>=4.57.0`; see [FLUX.3 Image Klein](#flux3-image-klein-which-engine-runs-a-repository-id)). It is cache-only/offline unless `ABSTRACTVISION_DIFFUSERS_ALLOW_DOWNLOAD=1` is set. Local `text_to_video` groundwork exists but is currently experimental and disabled from the normal local plugin surfaces.
- Local MLX-Gen (Apple-first): install `abstractvision[mlx-gen]` (or `abstractvision[all-apple]`), then set `ABSTRACTVISION_BACKEND=mlx-gen`. The current AbstractVision release is validated on Apple Silicon first; the install extra also exposes Linux support when upstream `mlx-gen` / `mlx` markers are available. Download exact model repos such as `abstractvision download AbstractFramework/flux.2-klein-4b-4bit --provider mlx-gen`, `abstractvision download AbstractFramework/ernie-image-turbo-8bit --provider mlx-gen`, `abstractvision download briaai/FIBO --provider mlx-gen`, `abstractvision download prism-ml/bonsai-image-ternary-4B-mlx-2bit --provider mlx-gen`, `abstractvision download black-forest-labs/flux-3-image-klein --provider mlx-gen` (gated), `abstractvision download AbstractFramework/seedvr2-3b-8bit --provider mlx-gen`, `abstractvision download AbstractFramework/seedvr2-7b-8bit --provider mlx-gen`, `abstractvision download Wan-AI/Wan2.2-TI2V-5B-Diffusers --provider mlx-gen`, `abstractvision download AbstractFramework/wan2.2-t2v-a14b-diffusers-8bit --provider mlx-gen`, or `abstractvision download AbstractFramework/wan2.2-i2v-a14b-diffusers-8bit --provider mlx-gen` (stored in the Hugging Face cache; `ABSTRACTVISION_MODEL_DIR` is only a legacy import root). Use routed exact model ids such as `mlx-gen/AbstractFramework/flux.2-klein-4b-4bit`, `mlx-gen/prism-ml/bonsai-image-ternary-4B-mlx-2bit`, `mlx-gen/black-forest-labs/flux-3-image-klein`, `mlx-gen/AbstractFramework/seedvr2-3b-8bit`, `mlx-gen/AbstractFramework/seedvr2-7b-8bit`, `mlx-gen/AbstractFramework/wan2.2-t2v-a14b-diffusers-8bit`, or `mlx-gen/AbstractFramework/wan2.2-i2v-a14b-diffusers-8bit`. q4 repos are the memory-efficient default recommendation for most generation/edit models; SeedVR2 defaults to canonical q8 packages and offers q4 packages for tighter memory. Bonsai ternary is already pre-packed at 2-bit and is selected by its exact repo id. Legacy `mflux` provider values remain accepted as aliases.
- stable-diffusion.cpp: set `ABSTRACTVISION_BACKEND=sdcpp` and configure either a model path or a curated model key such as `flux2-klein-base-4b`. Use an external `sd-cli`, or install `abstractvision[sdcpp]` for the python binding fallback.
- The plugin reads AbstractCore owner config keys when present, then falls back to `ABSTRACTVISION_*` env vars.
- Gateway/Core should pass process-level config or `owner.config` and report readiness; they should not mutate AbstractVision environment variables per request.

Key config keys (owner.config):
- `vision_backend_instance` / `vision_backend_factory` (advanced injection hooks; bypass env-driven backend creation)
- `vision_backend` (`openai`, `openai-compatible`, `diffusers`, `mlx-gen`, or `sdcpp`; default `openai`; `mflux` is accepted as a compatibility alias)
- `vision_model_id` (Diffusers/OpenAI-compatible model id; default `gpt-image-1` only for the official OpenAI profile and `runwayml/stable-diffusion-v1-5` for Diffusers)
- `vision_device` / `vision_torch_dtype` / `vision_allow_download` / `vision_auto_retry_fp32` (Diffusers)
- `vision_base_url` / `vision_api_key` (OpenAI or compatible HTTP)
- `vision_mflux_model` / `vision_mflux_base_model` / `vision_mflux_allow_download` (MLX-Gen; env/config names keep MFLUX compatibility)
- `vision_mlx_gen_lora_paths` / `vision_mflux_lora_paths`, `vision_mlx_gen_lora_scales` / `vision_mflux_lora_scales`, and `vision_mlx_gen_lora_target_roles` / `vision_mflux_lora_target_roles` for backend-default MLX-Gen LoRA adapters
- `vision_model_dir` (legacy preset import root used by MLX-Gen compatibility/migration helpers; new downloads land in the Hugging Face cache)
- `vision_sdcpp_model` / `vision_sdcpp_diffusion_model` / `vision_sdcpp_bin` (stable-diffusion.cpp; `vision_sdcpp_model` may be a curated model key such as `flux2-klein-base-4b`)
- `vision_sdcpp_vae` / `vision_sdcpp_llm` / `vision_sdcpp_llm_vision` / `vision_sdcpp_clip_l` / `vision_sdcpp_clip_g` / `vision_sdcpp_t5xxl` / `vision_sdcpp_extra_args` (stable-diffusion.cpp component mode)
- `vision_timeout_s` (optional; applies to OpenAI-compatible catalog/control behavior, not image/video generation deadlines)
- `vision_models_path` (optional provider catalog path; default `/models`)
- Optional video endpoint keys:
  - `vision_text_to_video_path`
  - `vision_image_to_video_path`
  - `vision_image_to_video_mode`

Env-only aliases:
- `ABSTRACTVISION_DIFFUSERS_MODEL_ID` is accepted for the Diffusers plugin backend before falling back to `ABSTRACTVISION_MODEL_ID`.
- `OPENAI_BASE_URL` is accepted by the OpenAI-shaped HTTP backend.
- Compatible OpenAI-shaped endpoints can use `OPENAI_API_KEY` when they require bearer auth.
- `OPENAI_IMAGE_MODEL_ID` and `OPENAI_IMAGE_MODEL` are accepted when `vision_model_id` / `ABSTRACTVISION_MODEL_ID` are unset.
- `ABSTRACTVISION_SDCPP_CLIP_L`, `ABSTRACTVISION_SDCPP_CLIP_G`, and `ABSTRACTVISION_SDCPP_T5XXL` are accepted for stable-diffusion.cpp component mode.

Examples:

```bash
# Local Diffusers. Pre-download weights first, or explicitly allow runtime downloads.
export ABSTRACTVISION_BACKEND=diffusers
export ABSTRACTVISION_MODEL_ID=runwayml/stable-diffusion-v1-5
export ABSTRACTVISION_DIFFUSERS_DEVICE=auto
```

```python
from abstractcore import create_llm

llm = create_llm("openai", model="gpt-4o-mini")
png_bytes = llm.vision.t2i("a red square", width=512, height=512, steps=20)
```

Per-call routing can select the same backend/model ids used by the
`abstractvision` shell commands. For MLX-Gen, pass the exact published model
repo id: a prepared package carries its own width. `quantize=<bits>` quantizes a
source model at load, on the routes that accept it (`get_capabilities().quantize_bits`),
and is refused on prepared packages and on the other local backends.

```python
from pathlib import Path

from abstractcore import create_llm

llm = create_llm("openai", model="gpt-4o-mini")

png_bytes = llm.vision.t2i(
    "a studio product photo of a white ceramic mug with the AbstractFramework logo",
    provider="mlx-gen",
    model="AbstractFramework/qwen-image-2512-4bit",
    steps=20,
    guidance_scale=1.0,
    on_progress=lambda event: print(f"{event.phase}: step {event.step}/{event.total_steps}"),
)

edited_png = llm.vision.i2i(
    "replace the background with a clean white studio setup",
    image="./input.png",
    provider="mlx-gen",
    model="AbstractFramework/qwen-image-edit-2511-4bit",
    steps=20,
    guidance_scale=2.5,
    strength=0.75,
    on_progress=lambda event: print(f"{event.phase}: step {event.step}/{event.total_steps}"),
)

multi_ref_png = llm.vision.i2i(
    "compose the subject using the second image as style and layout reference",
    image="./subject.png",
    provider="mlx-gen",
    model="AbstractFramework/qwen-image-edit-2511-4bit",
    reference_images=[Path("./style-reference.png").read_bytes()],
    steps=20,
    guidance_scale=2.5,
)

def on_video_progress(event):
    print(
        f"{event.phase}: step {event.step}/{event.total_steps}, "
        f"frame {event.frame}/{event.total_frames}"
    )

mp4_bytes = llm.vision.t2v(
    "a red fox walking through a snowy forest, cinematic",
    provider="mlx-gen",
    model="AbstractFramework/wan2.2-t2v-a14b-diffusers-8bit",
    width=432,
    height=240,
    num_frames=41,
    fps=10,
    steps=20,
    guidance_scale=4.0,
    guidance_2=3.0,
    max_sequence_length=256,
    on_progress=on_video_progress,
)

edited_mp4 = llm.vision.v2v(
    "the same street at night",
    "./source-clip.mp4",
    provider="mlx-gen",
    model="AbstractFramework/wan2.2-t2v-a14b-diffusers-8bit",
    video_strength=0.6,
    width=480,
    height=240,
    num_frames=17,
)

restored_mp4 = llm.vision.upscale_video(
    "./source-clip.mp4",
    provider="mlx-gen",
    model="AbstractFramework/seedvr2-3b-8bit",
    start_seconds=1.0,
    max_frames=17,
    seed=42,
)

first_frame_mp4 = llm.vision.i2v(
    "./first-frame.png",
    prompt="slow camera push-in",
    provider="mlx-gen",
    model="AbstractFramework/wan2.2-i2v-a14b-diffusers-8bit",
    width=432,
    height=240,
    num_frames=41,
    fps=10,
    steps=20,
    guidance_scale=3.5,
    guidance_2=3.5,
    max_sequence_length=256,
    on_progress=on_video_progress,
)
```

`llm.vision.i2i(...)` accepts `image` as bytes, a local file path, or an
artifact ref dict when an `artifact_store` is supplied. Without an artifact
store the plugin returns bytes; with `artifact_store=...` it returns the stored
artifact ref, matching the runtime/gateway artifact path.
Typed per-call keyword arguments such as `control_image`, `control_strength`,
`lora_adapters`, `guidance_2`, `reference_images` (each item bytes, a file path
or an artifact ref, resolved to bytes) and `on_progress` survive the plugin
boundary. Unknown per-call keyword arguments such as `max_sequence_length` are
preserved in the AbstractVision request `extra` dict for local backends.
`llm.vision.t2i(...)`, `llm.vision.i2i(...)`, `llm.vision.t2v(...)`, and
`llm.vision.i2v(...)` forward `on_progress` to MLX-Gen. Image/edit events
include diffusion-step progress; Wan video events use diffusion-step
`progress` and also include frame counters and `frame_progress`.

For task-specific Wan A14B video models, `guidance_2` is a typed request
parameter for the second-stage/low-noise guidance path. Pass it directly to
`t2v(...)` / `i2v(...)`; do not wrap it in `extra`.

`control_image=<bytes>` and `control_strength=<float>` reach the request as
typed fields: MLX-Gen applies them on `AbstractFramework/qwen-image-8bit`
(its Qwen ControlNet route) and refuses a `control_image` on any other model
(`field="control_image"`) and a `control_strength` given alone; the other
built-in backends refuse a `control_image`. `i2i` refuses both keywords.

The same applies to LoRA adapters. Prefer the shared typed contract:

```python
from abstractvision import LoRAAdapterSpec

png = llm.vision.t2i(
    "Pixel art astronaut floating above Earth",
    provider="mlx-gen",
    model="AbstractFramework/qwen-image-2512-8bit",
    lora_adapters=[
        LoRAAdapterSpec(
            source="prithivMLmods/Qwen-Image-2512-Pixel-Art-LoRA:Qwen-Image-2512-Master-Pixel-Art-LoRA.safetensors",
            scale=1.0,
        )
    ],
)
```

Wan LoRA calls may also need `target_role` in each adapter spec. TI2V-5B uses
`transformer`. A14B routes require explicit
`high_noise_transformer` / `low_noise_transformer` roles.

To lower a run's memory peak, pass `memory_mode` (`"default"`, `"low"` or
`"lowest"`) to `t2i`, `i2i`, `upscale_image`, `t2v`, `i2v` or their `_batch`
variants; without it, `$ABSTRACTVISION_MEMORY_MODE` applies, else `"default"`
(a backend that cannot honour the environment value runs the nearest less
aggressive mode it lists, `lowest` → `low` → `default`, and logs it once per
process; a value passed on the call is refused instead).
MLX-Gen runs `"low"` in its low-RAM mode, Diffusers on CUDA runs `"low"` /
`"lowest"` with model / sequential CPU offload, and stable-diffusion.cpp runs
`"low"` with CPU offload of its parameters (see
[Memory modes](../api.md#memory-modes-memory_mode)). A mode the selected
backend cannot honour, passed on the call, raises `CapabilityNotSupportedError` before any model
loads: `"lowest"`, for example, is accepted for MiniMax-H3 and refused on every
other current MLX-Gen catalog model.

```python
mp4 = llm.vision.t2v(
    "A red fox trots through fresh snow",
    provider="mlx-gen",
    model="AbstractFramework/wan2.2-t2v-a14b-diffusers-8bit",
    memory_mode="low",
)
```

AbstractCore's HTTP vision routes take `memory_mode` and `quantize` as request
fields (JSON bodies and forms; the video routes take the soundtrack fields too).
The server builds AbstractVision backends and calls them directly, and every
backend reads and checks the value itself, so the same refusal applies there.

On MLX-Gen, a `"low"` run frees parts of the model and drops the instance (a
MiniMax-H3 `"lowest"` run drops it too), so the plugin no longer lists the model
as loaded, a resident one included, whether the run succeeded or failed; the
next request loads the model again, unpinned. The same
holds after every Wan TI2V-5B run, which releases its denoiser before the decode.

A batch, through `llm.vision.t2i_batch(...)` and the other `_batch` methods or
through the AbstractCore server's HTTP batch routes, is a series of requests:
with `"low"` each item loads the model again.

The current AbstractCore server's residency records are its own and independent
of what this plugin lists as loaded.

The facade forwards every typed field of the request a method builds, under the
same name: `control_image` / `control_strength` on `t2i` (applied by MLX-Gen on
`AbstractFramework/qwen-image-8bit`), `image_strength`, `reference_images`,
`outpaint_padding`, `outpaint_fill`, `outpaint_fill_color` and `reframe_padding`
on `i2i` (MLX-Gen's latent, multi-reference, outpaint and reframe edits; the
other backends refuse them by name), `soundscape`, `music`,
`generate_audio`, `audio_shift` on `t2v` / `i2v`, and `quantize`, `memory_mode`
and `cancel_event` on all of them. Two kinds of keyword are refused with
`CapabilityNotSupportedError`: `guidance_2` on `t2i` / `i2i`, `control_image` and
`control_strength` on `i2i`, and the soundtrack
and edit options (`soundscape`, `music`, `generate_audio`, `audio_shift`;
`image_strength`, `reference_images`, the outpaint and reframe fields) on a call
whose request has none, unless the value is unset (None, an empty list, a blank
string). Image inputs (`image`, `mask`, `control_image`, `reference_images`
items) take bytes-like values, file paths (any path-like) and artifact refs;
`v2v`'s and `upscale_video`'s `video` keeps a file path as a path. `strength=` is not the typed
field: it stays `extra["strength"]`, as in 0.3.37. Every other unknown keyword remains a backend-specific `extra`
parameter:
`t2v(..., vae_tiling=False)` reaches Wan as `extra["vae_tiling"]`, and
`t2i(..., fps=24)` lands in `extra` too.

With an `artifact_store`, a MiniMax-H3 clip whose soundtrack MLX-Gen could not
mux into the MP4 comes back with its WAV stored as a second artifact: the
returned ref carries `audio` (the `GeneratedAsset.audio_summary()` shape:
`present`, `sample_rate`, `channels`, `codec`, `muxed`, `duration_seconds`, and
`wav`, the WAV's artifact ref, when `muxed` is false), and the stored metadata
records the same object. Without a store the facade returns the MP4 bytes only
and logs a warning when the soundtrack is not in them.

`load_resident_model(...)` / `load_model(...)` preload the backend, with the
request's `memory_mode` and `quantize` when it carries them (checked as a
generation request's are, before anything loads), so that requests with those
values reuse the model; on MLX-Gen a video model (Wan, MiniMax-H3) is loaded
without a warm-up run. The payload's `task` also goes to a backend whose `preload`
takes a `task` (MLX-Gen) as the task the host is about to run: on a model that has
it, MLX-Gen loads the class a request of that task uses (`image_to_image` on
FLUX.2 klein warms `Flux2KleinEdit` instead of `Flux2Klein`); other backends, and
a payload without `task`, load as before. `task` takes `"video_upscale"` (also
`"video-upscale"`, `"upscale_video"`) for a SeedVR2 video restoration. The
payload's `warm_up` (default true) goes the same way to a `preload` that takes it:
`false` builds the model without its warm-up; the record's `warmed` says whether
the preload warmed it (`null` from a backend that does not say). When the preload
fails, the backend drops what it loaded and the plugin does not list it; a
preload refused for its values, or one that fails after reusing the model
already held, leaves that model held (and listed).

Discovery, and where each part is visible:

- Every MLX-Gen entry of `llm.vision.list_provider_models(...)`, which the
  AbstractCore HTTP model listing also returns, carries
  `parameter_constraints["memory_mode"]` = `{"enum": [...]}`; `enum` holds the
  modes that model can honour.
- `llm.vision.available_providers()["details"][<provider>]["memory_modes"]`
  lists what the backend a request for that provider runs on reports with its
  configured model and device (`supported_memory_modes()`; for an
  OpenAI-compatible remote, the modes of its last discovery answer, else
  `default`), without loading a model or sending a request. Diffusers with
  `device="auto"` lists `default` on macOS (no CUDA) without importing torch,
  and elsewhere asks torch, importing it once. AbstractCore's HTTP server
  reads it for `GET /v1/vision/providers/` and for the `memory_modes` of the
  entries of `GET /v1/vision/models`.
- `llm.vision.memory_peaks(model)` returns MLX-Gen's measured memory peaks for
  one catalog package as JSON rows `{task, memory_mode, width, height, frames,
  steps, peak_bytes, machine_total_ram_bytes}`, with `task` in AbstractVision's
  form (`text_to_video`) and `memory_mode` one of its modes. The rows are
  already kept to that package's stored width, so a host relays them as they
  are. They are per package, not per schedule: a run names its canvas, frames
  and steps but not the schedule it ran with, and mlx-gen publishes the same
  runs on every MiniMax-H3 schedule. The list is empty when the model is not a prepared
  MLX-Gen package of the catalog or when mlx-gen is not installed or publishes
  nothing, and the call builds no model and reads no weights.
- With an `artifact_store`, the stored artifact's metadata records `memory_mode`
  (and `low_ram` / `stream_blocks` on MLX-Gen); without one the plugin returns
  bytes only.

```bash
# OpenAI API.
export OPENAI_API_KEY=...
export OPENAI_IMAGE_MODEL=gpt-image-1
```

```bash
# Local OpenAI-compatible HTTP server, for example AbstractCore Server.
export ABSTRACTVISION_BACKEND=openai-compatible
export OPENAI_BASE_URL=http://localhost:8000/v1
# No model id: each request runs the server's default for its task. To name one, use the id the
# server routes, its `routed_model` in GET /v1/vision/models (for example mlx-gen/<repo>).
```

### FLUX.3 Image Klein: which engine runs a repository id

`black-forest-labs/flux-3-image-klein` and `black-forest-labs/flux-3-image-klein-base` are each listed for two
engines on the same repository (see [Backends](backends.md)). A per-call `model` decides the engine this way:

- `model="mlx-gen/black-forest-labs/flux-3-image-klein"` (or `provider="mlx-gen"`) always runs MLX-Gen, and
  `model="diffusers/black-forest-labs/flux-3-image-klein"` (also `huggingface/`, `hf/`, or `provider="diffusers"`)
  always runs the Diffusers backend's FLUX.3 pipeline.
- A bare name with no provider, whether the repository id in any letter case or the catalog key
  (`flux3-image-klein`, `flux3-image-klein-base`), binds to MLX-Gen when the MLX-Gen runtime is installed (macOS or
  Linux, with mlx-gen and MLX installed) and the repository is in the Hugging Face cache. Otherwise (the runtime
  missing, the weights not cached, or Windows) it binds to the Diffusers backend under the repository id as the
  catalog spells it (`black-forest-labs/flux-3-image-klein`). The same rule applies to every repository the catalog
  lists for both engines (also `Wan-AI/Wan2.2-TI2V-5B-Diffusers`); a repository only MLX-Gen serves (an
  `AbstractFramework/...` package) binds to MLX-Gen.
- The distilled model's AbstractFramework packages (`AbstractFramework/flux-3-image-klein-8bit`, the recommended
  one; `-4bit`, a mixed-width package; `-bf16`) bind to MLX-Gen. With the runtime installed and one of them cached,
  the key `flux3-image-klein` binds to MLX-Gen too, where it names several packages and is refused as ambiguous:
  pass the package id.

AbstractCore's HTTP server routes a bare Hugging Face id to the Diffusers backend; on a Mac, send
`mlx-gen/black-forest-labs/flux-3-image-klein` there to run MLX-Gen.

### Prompt enhancement (`enhance_prompt`)

FLUX.3 Image Klein is trained on full scene captions: medium and style, scene, lighting, camera, then each subject
with its colours, materials and position. A short prompt sent as typed gives generic images. `enhance_prompt=True`
on `t2i` or `t2i_batch` has the AbstractCore host's own language model write that caption first:

```python
png = llm.vision.t2i(
    "a fishing boat at a stone quay in the early morning",
    model="mlx-gen/black-forest-labs/flux-3-image-klein",
    enhance_prompt=True,
    seed=7,
)
```

What it does:

- The caption writer is the `vision_host_text_service` object in the owner's config (anything with a
  `generate_text` method) when there is one, else the text service the AbstractCore host exposes to capability
  plugins (`capability_host_context.text`), which answers with the model `llm` was created with.
- The system prompt is the text-to-image prompt Black Forest Labs publishes with its prompt upsampler
  (`black-forest-labs/flux-3-image-klein-pup`, Apache-2.0), packaged in
  [`assets/prompt_enhancement_profiles.json`](../../src/abstractvision/assets/prompt_enhancement_profiles.json) with
  its decoding settings: temperature 0, up to 3584 output tokens, no thinking. The caller's prompt is the user
  message.
- The bound backend checks the request first (as it checks every request, without loading anything), so a request
  it refuses, such as a `guidance_scale` on the distilled model, raises that error and costs no text call.
- The caption is written before the image backend is activated, so the language model's call ends before the image
  model loads. The image is generated from the caption; with `t2i_batch`, one caption serves every image.
- A `<think>...</think>` block the host model leaves in its answer is removed from the caption.
- When the result is stored as an artifact (`artifact_store=...`), its tags record the typed prompt as
  `original_prompt` and `enhance_prompt: "true"`.
- The switch is read from the keyword or from `extra["enhance_prompt"]` (the keyword wins). It takes a boolean or the
  words `true`/`false`, `1`/`0`, `yes`/`no`, `on`/`off`; anything else is refused.

Where it is refused, always with `CapabilityNotSupportedError(field="enhance_prompt", supported=(False,))` and
before the image model loads:

- a model without a caption profile. The profile covers every name that identifies a FLUX.3 Image Klein
  checkpoint: the repository ids `black-forest-labs/flux-3-image-klein` and `-base`, the keys and aliases
  (`flux3-image-klein`, `flux3-klein`, `flux-3-image-klein` and their `-base` forms), a mirror or package whose name
  contains one of them (such as `unsloth/flux-3-image-klein` or an `-8bit` / `-4bit` package), a local folder so
  named, and a Hugging Face cache path of such a repository;
- an owner with no host text service;
- a host that returns an empty caption (an answer that is only a reasoning block counts as empty), or the prompt
  unchanged (a host with no language model behind the call);
- every facade method other than `t2i` and `t2i_batch`: `i2i`, `i2i_batch`, `t2v`, `t2v_batch`, `i2v`, `i2v_batch`,
  `v2v`, `upscale_image` / `image_upscale`, `upscale_video` and `multi_view_image` / `generate_angles` refuse a true
  value and drop a false one, so no backend receives the switch. The caption of an edit has to see the source and
  reference images, and the host text service takes text only: write the edit caption in full;
- every path that does not go through the plugin facade in-process: a backend has no caption writer, so the CLI, the
  playground, `VisionManager`, and an HTTP server that builds AbstractVision backends itself (AbstractCore's server
  among them) refuse a request that carries `enhance_prompt` as true instead of ignoring it.

### Provider Catalog Discovery

Core/Gateway hosts can inspect provider-advertised model catalogs through the same capability
object used for generation:

```python
models = llm.vision.list_provider_models(task="text_to_image")
for model in models:
    print(model["id"])
```

The return value is a JSON-safe list of dictionaries serialized from `ProviderModelInfo`. Raw
provider metadata is retained in a bounded `raw` field for diagnostics. This method is explicit
inspection only: it does not mutate the configured backend or select a generation model.

Backends that do not implement provider catalog listing, and an OpenAI-compatible remote without a
`GET /models` route, raise `CapabilityNotSupportedError` saying so instead of returning a misleading
empty catalog; a backend without a catalog is skipped when another backend answers. When multiple
backends are enabled, the plugin probes their catalogs concurrently so discovery waits for the slowest backend instead of the sum of
serial scans. Local Diffusers and stable-diffusion.cpp model discovery
remain separate local-backend concerns, while MLX-Gen and Diffusers provider listings reflect
cache-backed snapshots rather than a separate `~/models` download tree.

The same capability object also exposes installed adapter discovery for routes
that support LoRAs:

```python
adapters = llm.vision.list_provider_adapters(
    provider="mlx-gen",
    model="AbstractFramework/wan2.2-ti2v-5b-diffusers-8bit",
    task="text_to_video",
)
for adapter in adapters:
    print(adapter["id"], adapter.get("suggested_target_roles"))
```

Adapter truth stays backend-owned. The plugin serializes
`ProviderAdapterInfo` into JSON-safe dictionaries, but it does not invent
compatibility metadata on its own.

### Batch generation through Core

The plugin exposes explicit batch helpers in addition to the singular task
methods:

- `llm.vision.t2i_batch(...)`
- `llm.vision.i2i_batch(...)`
- `llm.vision.t2v_batch(...)`
- `llm.vision.i2v_batch(...)`

These methods use the same typed request contract as the singular calls:
stacked `lora_adapters=[...]`, explicit `seeds=[...]`, optional base `seed`
expansion, and typed video controls such as `guidance_2` / `flow_shift`.

```python
from abstractvision import LoRAAdapterSpec

videos = llm.vision.t2v_batch(
    "A compact silver spaceship lifts off from an icy canyon at dawn.",
    provider="mlx-gen",
    model="AbstractFramework/wan2.2-ti2v-5b-diffusers-8bit",
    count=2,
    seeds=[6251, 6252],
    flow_shift=3.0,
    lora_adapters=[
        LoRAAdapterSpec(
            source="AlekseyCalvin/HSToric_Color_Wan2.2_5B_LoRA_BySilverAgePoets:HSToric_color_Wan22_5b_LoRA.safetensors",
            scale=0.9,
            target_role="transformer",
        )
    ],
)
```

### Local Model Residency Control

Core/Gateway hosts can also control in-process local model residency through the same capability
object:

```python
llm.vision.load_resident_model(
    {"task": "text_to_image", "provider": "mlx-gen", "model": "AbstractFramework/flux.2-klein-4b-4bit"}
)
llm.vision.load_resident_model(
    {"task": "text_to_video", "provider": "mlx-gen", "model": "AbstractFramework/wan2.2-t2v-a14b-diffusers-8bit"}
)

loaded = llm.vision.list_loaded_models()
resident = llm.vision.list_resident_models()

llm.vision.unload_resident_model(
    {"provider": "mlx-gen", "model": "AbstractFramework/flux.2-klein-4b-4bit"}
)
```

Notes:

- this surface is local-only and process-local;
- it controls only AbstractVision-managed in-process backends (`diffusers`, `mlx-gen`, `sdcpp`);
- OpenAI/OpenAI-compatible HTTP backends are intentionally rejected here, even on `localhost`,
  because the plugin cannot honestly control another process's loaded-state.

`list_loaded_models()` reports both explicitly preloaded resident models and transient currently
loaded local models from recent generation requests. `list_resident_models()`
returns the explicit pinned subset. Both ask each backend, when called, whether it holds its model
(`VisionBackend.has_loaded_model()`): a model a run, a failed preload or an unload released is not
listed, and its next load starts unpinned.

Each loaded-model entry includes stable routing metadata such as `load_id`, `backend_kind`,
`resident`, and a `tasks` list of observed task aliases using that loaded backend.

A request's model is listed when its backend holds it after the run, whatever the run's outcome (a
failed or cancelled first request included), and `unload_resident_model()` calls the backend's
`unload()` whenever it resolves one, listed or not, then reports from the listing.

`load_resident_model()` returns the same entry plus `loaded_new`: `true` when that call loaded the
model, `false` when it was already in memory. AbstractCore and AbstractRuntime use it to report the
load as `loaded` or `already_loaded`. When the backend holds no model after the preload (`sd-cli`,
or a backend that keeps the default `has_loaded_model()`), it returns `state: "not_loaded"`,
`resident: false`, `loaded_new: false` and `reason: "this backend holds no model in this process"`,
and nothing is listed or pinned.

For deterministic unload behavior, prefer:

- `load_id`, or
- both `provider`/`backend` and `model`.

Broad unload filters that match multiple loaded models are rejected as ambiguous.

## Shared request normalization

`llm.vision` calls go through `VisionManager`, which applies backend normalization hooks before
execution. That means model-specific constraints are shared with the CLI/REPL and playground API
instead of being reimplemented in the plugin layer.

Current examples:
- Distilled MLX-Gen/FLUX-family models can clamp guidance or minimum steps in the backend.
- Diffusers-backed image requests pick up registry-driven defaults such as recommended step counts,
  guidance defaults, and dimension constraints.
- Unsupported parameters, such as negative prompts on constrained model families, are dropped in
  the backend rather than surfacing as per-surface validation bugs.

## 2) Tool helpers (`make_vision_tools`)

`make_vision_tools(...)` builds AbstractCore `@tool` callables for:
- adapter discovery for the selected model
- text→image
- batch text→image
- image→image
- batch image→image
- image upscaling
- multi-view image
- text→video
- batch text→video
- image→video
- batch image→video

The helper surface now stays aligned with the main AbstractCore capability
plugin surface:

- `lora_adapters=[...]` is accepted on text→image, image→image, text→video,
  and image→video tool calls.
- batch tools accept `count` plus optional explicit `seeds=[...]`.
- image-edit tools accept `reference_images=[...]`, where each item can be an
  artifact ref dict or a `{"b64": "..."}` payload.
- `vision_list_adapters(task=...)` returns the currently discovered compatible
  adapter inventory for the selected model.
- A parameter the tool call leaves unset takes the catalog's `default` (or
  `const`) for the model and task; one the catalog lists without a default stays
  unset, so the backend applies the engine's own default (MiniMax-H3: the
  schedule's 8 steps on the Turbo entries, 50 on the base model). A tool's
  built-in step count applies only to a model whose catalog entry does not list
  `steps`.
- Generated videos with a soundtrack that is not in the MP4 return its WAV as a
  second artifact, under the ref's `audio["wav"]` (see the plugin section).
- `make_vision_tools(..., memory_mode="low")` applies one memory mode to every
  generation call of the tools. It is not a tool parameter, so the model cannot
  choose it; a value that is not a memory mode raises `ValueError` when the tools
  are made, and the backend checks it against the modes it supports at each call. Without it each call follows `$ABSTRACTVISION_MEMORY_MODE`.

Important:
- Tool outputs are designed to be **artifact refs**, so `VisionManager.store` must be set ([`../../src/abstractvision/integrations/abstractcore.py`](../../src/abstractvision/integrations/abstractcore.py)).
- This module requires AbstractCore to be installed by the host application. AbstractVision does not install AbstractCore as a dependency.

Tip (framework mode):
- If your runtime provides an artifact store (e.g. AbstractRuntime), use `RuntimeArtifactStoreAdapter` so tool outputs can be stored and referenced across processes (see [docs/reference/artifacts.md](artifacts.md)).
