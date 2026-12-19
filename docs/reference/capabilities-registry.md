# Capability registries (`vision_model_capabilities.json`, `vision_adapter_capabilities.json`)

AbstractVision keeps two packaged capability assets:

- Asset: [`../../src/abstractvision/assets/vision_model_capabilities.json`](../../src/abstractvision/assets/vision_model_capabilities.json)
- Loader + validator: `VisionModelCapabilitiesRegistry` / `validate_capabilities_json()` in [`../../src/abstractvision/model_capabilities.py`](../../src/abstractvision/model_capabilities.py)
- Asset: [`../../src/abstractvision/assets/vision_adapter_capabilities.json`](../../src/abstractvision/assets/vision_adapter_capabilities.json)
- Loader + validator: `VisionAdapterCapabilitiesRegistry` / `validate_adapter_capabilities_json()` in [`../../src/abstractvision/adapter_capabilities.py`](../../src/abstractvision/adapter_capabilities.py)

See also:
- CLI/REPL inspection commands: [docs/reference/configuration.md](configuration.md)
- Backends (execution reality): [docs/reference/backends.md](backends.md)
- ADR policy: [docs/adr/0005_curated_capability_registry_and_download_catalog.md](../adr/0005_curated_capability_registry_and_download_catalog.md)

## Policy boundary

The packaged assets are not just descriptive metadata. In this repo they feed:

- model discovery;
- adapter discovery hints and default parameter recommendations;
- task and parameter introspection;
- curated download surfacing;
- backend request normalization.

Under [ADR 0005](../adr/0005_curated_capability_registry_and_download_catalog.md), this inventory is:

- global rather than host-specific;
- organized around parent model families with engine-specific download variants;
- official-upstream-first, with clearly labeled community ports only when they are the best
  runtime-native choice for a target engine;
- explicit about download-only or backend-not-supported states.

Important boundary:

- `vision_model_capabilities.json` is the curated package view of model-family tasks, downloadable variants, and model-level defaults.
- `vision_adapter_capabilities.json` is the curated package view of adapter families, compatible base-model aliases, and adapter default/recommended parameters.
- Backend/runtime route truth still stays backend-owned. For example, MLX-Gen decides whether one exact local route currently supports `mask` or LoRA target roles at runtime (it runs `control_image` only on the Qwen-Image route whose row has a ControlNet).

## What the registry is used for

- **Discovery**: list known task keys and model ids.
- **Optional safety gating**:
  - `VisionManager(model_id=..., registry=...)` will fail fast if the model doesn’t support a task ([`../../src/abstractvision/vision_manager.py`](../../src/abstractvision/vision_manager.py)).
  - The CLI/REPL can enforce gating via `--capabilities-model-id` (CLI) or `/cap-model` (REPL).
- **Task-aware UI/catalog metadata**:
  - `image_to_image` in a model’s `tasks` map is the explicit “this model supports edits” signal.
  - The playground API surfaces that structured metadata as `task_specs` so local tooling can enable edit-only flows without re-encoding model rules elsewhere.
- **Request normalization hints**:
  - additive parameter metadata such as `default`, `const`, `min`, `multiple_of`, `supported`, and `auto_derived_from_input` can be consumed by backends to keep model-specific defaults and constraints in one packaged source of truth.
- **Adapter-aware request normalization hints**:
  - adapter profiles carry package-owned defaults such as recommended `steps`, `guidance_scale`, documentation links, and quantization notes.
  - the packaged profiles cover the LightX2V Qwen-Image and Wan Lightning adapters and `dx8152/Flux2-Klein-9B-Consistency` (its V2 file: an image-to-image LoRA for FLUX.2 klein 9B edits, validated by MLX-Gen on the 8-bit package's `flux2.edit` route); `abstractvision adapters --provider mlx-gen --model AbstractFramework/flux.2-klein-9b-8bit --task image_to_image` lists it once it is in the Hugging Face cache (`--json` adds its notes and link); [MLX-Gen local examples](../mlx-gen-local-examples.md#flux2-klein-9b-edit-with-the-consistency-lora) shows an edit with it.

Important:
- The registry describes **model capability intent**.
- Your configured backend still needs to implement the task at runtime (see backend support matrix in [docs/reference/backends.md](backends.md)).

## Override paths

Both registries can be redirected to local JSON files without changing Python code:

- `ABSTRACTVISION_MODEL_CAPABILITIES_PATH`
- `ABSTRACTVISION_ADAPTER_CAPABILITIES_PATH`

You can also pass `asset_path=...` directly when constructing either registry.
That keeps the code/package boundary stable while letting operators update
curated model/adapter metadata independently.

Practical workflow:

1. Copy the packaged JSON you want to override.
2. Edit the local copy.
3. Point the matching env var at that file.
4. Verify the effective metadata with:
   - `abstractvision show-model <model-id>`
   - `abstractvision adapters --provider mlx-gen --model <model-id> --task <task> --json`

## Curation rules

When editing the registry:

- keep one parent entry per real model family;
- keep host-specific or engine-specific artifacts in `downloads`, not as duplicated top-level
  model entries;
- prefer official upstream repos;
- use community repos only for runtime-native artifacts such as GGUF or MLX ports when no
  official equivalent exists;
- do not promote adapter-only or component-only repos as standalone curated models unless the
  runtime can orchestrate them as first-class flows;
- mark non-runnable local entries explicitly when the backend is not shipped yet.

## Minimal Python usage

```python
from abstractvision import VisionModelCapabilitiesRegistry
from abstractvision.adapter_capabilities import VisionAdapterCapabilitiesRegistry

reg = VisionModelCapabilitiesRegistry()
print(reg.schema_version())
print(reg.list_tasks())

assert reg.supports("runwayml/stable-diffusion-v1-5", "text_to_image")
print(reg.models_for_task("text_to_image"))

adapter_reg = VisionAdapterCapabilitiesRegistry()
profile = adapter_reg.match_profile(
    repo_id="lightx2v/Qwen-Image-2512-Lightning",
    relative_path="Qwen-Image-2512-Lightning-4steps-V1.0-bf16.safetensors",
)
print(profile.to_profile_dict()["recommended_parameters"])
```

## JSON shape (high level)

The validator enforces a “soft schema”:

- Top-level keys:
  - `schema_version`
  - `tasks` (keyed by task name; includes human descriptions)
  - `models` (keyed by model id)
- Each model entry includes:
  - `provider` (string)
  - `license` (string; informational)
  - optional `license_name` (the licence's display name, used where access requires accepting it)
  - optional `downloads` (list of downloadable artifacts; informational metadata used by `abstractvision show-model`)
  - `tasks` (map of task name → task spec)
- Each task spec includes:
  - `inputs`, `outputs` (lists of strings)
  - `params` (object where each param has `required: bool`, plus additive fields)
  - optional `requires` for dependencies like `base_model_id`; `backend` and `min_runtime_version` name the
    engine a task needs, and `alternatives` lists other engines that serve it, each with its own `backend` and
    optional `min_runtime_version` (MiniMax-H3 and Wan 2.2: MLX-Gen, or the Diffusers backend)
- A download row may list `profiles` (for example `["cuda"]`): a model name then selects the row only on
  those host profiles (`local_model_profile()`), and its repository id named exactly selects it on any host.
  The AbstractFramework image packages that the Diffusers backend runs on NVIDIA cards are listed this way,
  so `flux2-klein-4b`, `z-image-turbo` and `ernie-image-turbo` select the 8-bit packages on an NVIDIA host
  and keep their selection elsewhere.

Examples of additive `params` metadata used in this repo:
- `default`: backend fills a missing value
- `const`: backend forces a model-specific fixed value
- `min`: backend clamps the value upward
- `multiple_of`: backend rounds dimensions to a required multiple
- `supported: false`: backend drops an unsupported optional parameter, or refuses it where a value would change the result (FLUX.3 Image Klein refuses a negative prompt and a guidance scale other than 1.0 on the distilled model)
- `auto_derived_from_input: true`: image-edit backends can infer a missing size from the input image

### Downloads (optional)

Some models include a `downloads` list to document what AbstractVision considers “downloadable” for common engines:

- `key`: the canonical short name used in `model-presets` / `download` (e.g. `qwen-image`, `flux2-klein-4b`)
- `engine`: `mlx-gen`, `diffusers`, `stable-diffusion.cpp`, ...
- `target`: `mlx`, `diffusers`, `gguf`, ...
- `bits`: typically `8` (quantized) or `16` (full snapshot)
- `repo_id`: Hugging Face repo id to download
- optional `source`, `notes`
- optional `recommended: true`: the package `download <name>` selects when several packages of one target
  remain and no `--bits` is given; at most one per model and target (a test checks it). It marks
  MiniMax-H3's and SeedVR2's 8-bit packages, FIBO's 4-bit package and Qwen-Image-2512's 4-bit MLX-Gen
  package, GGUF and Diffusers pipeline, and `catalog` shows it with `*` in `bits`
- optional `gated: true`: the Hugging Face repository is gated; downloading it needs its licence
  accepted on the repository page (the model's optional `license_name` names it in messages)
- optional `explicit_download: true`: generation (MLX-Gen and Diffusers) never downloads this repository, even with
  `allow_download` (`ABSTRACTVISION_MFLUX_ALLOW_DOWNLOAD=1`, `ABSTRACTVISION_DIFFUSERS_ALLOW_DOWNLOAD=1`); it is fetched only by an explicit
  `abstractvision download`, and the refusal names that command. Today the four MiniMax-H3 repositories
  carry it. `gated` says only whether the Hub asks for the licence to be accepted.

Download sizes are not stored: `download` and `download --dry-run` read them from the Hub listing.

### Example: one repository for two engines (FLUX.3 Image Klein)

`black-forest-labs/flux-3-image-klein` (distilled) and `black-forest-labs/flux-3-image-klein-base` are two entries
whose `downloads` each list two rows on the same official repository: an `engine: "mlx-gen"`, `target: "mlx"` row
and an `engine: "diffusers"`, `target: "diffusers"` row, both `bits: 16`, `source: "official"` and `gated: true`. A
single download of the repository serves both engines; `--provider mlx-gen` or `--provider diffusers` picks the row.
The distilled entry also lists three AbstractFramework MLX-Gen packages before them, as MiniMax-H3 does: rows with
`engine: "mlx-gen"`, `source: "abstractframework-mlx-gen"`, `gated: true` and `bits` 8
(`AbstractFramework/flux-3-image-klein-8bit`, `recommended: true`), 16 (`-bf16`) and 4 (`-4bit`, whose `notes` say
it is a mixed-width package: 6-bit transformer, 4-bit text encoder). With no provider named, the host's target order
picks the engine, and on Apple silicon the recommended package. The Diffusers row fetches the `transformer/`, `vae/` and
`text_encoder/` folders with `modular_model_index.json` and the licence and card files, not the single-file weights
at the repository root, `variants/` or the prompt upsampler repository.

### Example: the same packages for two engines (MiniMax-H3)

`MiniMaxAI/MiniMax-H3` lists four repositories twice: the three AbstractFramework packages
(`AbstractFramework/minimax-h3-8bit`, `recommended: true`; `-bf16`; `-4bit`) and the official repository, once as
`engine: "mlx-gen"`, `target: "mlx"` rows and once as `engine: "diffusers"`, `target: "diffusers"` rows with the
same `bits`, `gated`, `explicit_download` and `source`. MLX-Gen runs them on Apple silicon; on NVIDIA cards the
Diffusers backend runs them on a PyTorch pipeline of AbstractVision's own. One download of a repository serves
both engines. With no provider named, the host's target order picks the rows: on a host without the `mlx` target
the model id selects the recommended 8-bit package as a Diffusers row, `--bits` another, and
`--allow-non-8bit` the source repository, as on Apple silicon. The Diffusers rows fetch the component folders
(`transformer/`, `text_encoder/`, `vae/`, `audio_vae/`, `tokenizer/`, `processor/`, the two scheduler folders),
the two index files and the licence files. The two tasks carry `requires` with `backend: "mlx-gen"` and an
`alternatives` entry for `diffusers`, each with the runtime version it needs.

The three Wan 2.2 entries follow the same pattern: each lists its `AbstractFramework/wan2.2-...-diffusers-8bit`
and `-bf16` packages and its official `Wan-AI/Wan2.2-...-Diffusers` repository for both engines, and its
`text_to_video` / `image_to_video` tasks carry the `diffusers` alternative (`video_to_video` does not: only
MLX-Gen serves it). They differ from MiniMax-H3 in one point: the Diffusers rows mark the 8-bit package
`recommended: true`, and the MLX-Gen rows recommend none. So on a host without the `mlx` target the key or the
model id selects the 8-bit package and `--bits 16` the BF16 one, while on Apple silicon the same names are
refused with the list of packages to name. The notes of the official A14B rows say that those repositories store both
transformers in float32 and that the 8-bit package is the practical row on a 16 GB card. The Diffusers rows fetch `model_index.json`, the component folders (`transformer/`, `transformer_2/`, `text_encoder/`, `tokenizer/`, `vae/`, `scheduler/`) and the licence and README files, and the listing reports a component the index names and the cache lacks.

Licence fields: `license: "flux-kommunity-license"` and `license_name: "FLUX Kommunity License v1.0"`. The `notes`
summarise the terms the catalog relies on: gated on Hugging Face (accept the licence on the repository page while
logged in); non-commercial use only, except that a user or organisation under US$5M of gross annual revenue
(affiliates included) may use the outputs commercially, and must then filter content or review outputs before
release, and disclose that they were made with AI where the law requires it (licence sections 1.e, 2.a, 2.b, 2.e).
The notes also say that the model expects a full scene caption.

Task params: both tasks take `width` and `height` as `multiple_of: 16` (text-to-image default 1024), `steps` with
`min: 2` (default 16 distilled, 50 base) and, on the distilled entry, `guidance_scale` and `negative_prompt` with
`supported: false`; the base entry defaults `guidance_scale` to 3.5. `image_to_image` describes `reference_images`
(up to 9 after `image`, 10 images in all) and the default size of an edit. For FLUX.3, `multiple_of` is enforced
rather than rounded wherever the engine would not run the size: MLX-Gen refuses an off-grid size, and both engines
refuse an off-grid edit size unless it is the size of a single source image; only Diffusers text-to-image rounds up.

This metadata is descriptive, but in this repo it is maintained to align with the curated
download surfaces exposed by `abstractvision catalog`, `abstractvision model-presets`, and
`abstractvision download`.

In this repo, we keep `downloads` entries aligned with the curated preset table (`model_downloads._PRESETS`) so `abstractvision show-model` and the docs can reliably describe what the CLI can download.
That alignment is intentionally user-facing: if a variant is curated for download, it should have
clear provenance, a realistic runtime target, and a documented readiness story.
