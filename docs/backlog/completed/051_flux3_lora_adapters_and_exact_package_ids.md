## Task 051: FLUX.3 LoRA adapters on both routes, and exact package ids by precision

**Date**: 2026-12-01  
**Status**: Completed  
**Priority**: P1  

---

## Main goals

- Plain LoRA adapters on FLUX.3 Image Klein, distilled and base, for `text_to_image` and `image_to_image`, on the
  MLX-Gen backend and on the Diffusers backend's own pipeline, with the shared `lora_adapters` contract.
- One rule set for both engines: the same key layouts, the same alpha arithmetic, the same refusals.

## Secondary goals

- A model id that names a precision (`-8bit`, `-4bit`, `-bf16`) resolves to exactly that package on MLX-Gen.
- No PEFT on the FLUX.3 torch route; the original weights come back without a second copy held in memory.

---

## Context / problem

0.3.40 as first built refused LoRA adapters on FLUX.3 on both engines: mlx-gen's FLUX.3 rows took none, and
`Flux3TorchPipeline` had no adapter path (the vendor path, `_apply_loras`, relies on Diffusers' `load_lora_weights`,
which a pipeline of AbstractVision's own does not have). mlx-gen 0.41.0 adds FLUX.3 adapters and reports them on its
`flux3.text`, `flux3.edit` and `flux3.multi-reference` rows.

Separately, an MLX-Gen model id ending in `-bf16` without the `AbstractFramework/` owner (`minimax-h3-bf16`,
`wan2.2-ti2v-5b-diffusers-bf16`, `wan2.2-t2v-a14b-diffusers-bf16`) was not treated as exact: with the 8-bit package
cached and the 16-bit one absent, the backend ran the 8-bit snapshot and reported 16 bits.

---

## Constraints

- ADR 0004: model semantics are backend-owned; the MLX-Gen backend follows the engine's rows.
- ADR 0007: a file the model cannot take is refused by name with the reason, never dropped or half-applied.
- No vendor pipeline code on the torch route; heavy imports stay inside methods.

---

## Research, options, and references

- **MLX-Gen route**: the backend already gates adapters on the selected row (`_refuse_lora_adapters_the_row_lacks`)
  for the planned families, FLUX.3 included; with rows that take adapters, the request's adapters (or the configured
  defaults) reach `Flux3Klein(lora_paths=..., lora_scales=...)` as for FLUX.2 and Qwen. A different set or scale
  builds a new instance.
- **Torch route, merge in place** (chosen): read each file's safetensors header directly, map its keys to the
  transformer's linear layers, check every file whole before any weight changes, add `scale * factor * up @ down` to
  each weight, and restore by reading the touched tensors again from the snapshot's transformer files.
- **Torch route, PEFT wrappers**: rejected; it adds a runtime layer per step and a dependency the pipeline does not
  otherwise need.
- **Rules shared with mlx-gen**: `tests/resources/flux3_lora_keys/flux3_lora_cases.txt` is byte-identical in both
  repositories; its `rules` list fixes prefixes, alpha sources, PEFT metadata handling, matrix types and refusals,
  and its cases are built and checked on both sides.
- **Exact ids**: `_EXACT_VARIANT_TOKENS` in `backends/mflux.py` adds `bf16` and `16bit` to the tokens that make a
  selector exact (`_selection_requires_exact_preset`, `_ambiguous_mlx_gen_selector_choices`); the AbstractCore
  plugin keeps such a selector intact (`_canonical_mflux_model_id`).

---

## Decision

**Chosen approach**: MLX-Gen follows its rows; the torch route merges plain LoRA files with
`abstractvision.backends.flux3_torch_lora` and restores from the snapshot; both follow the shared rules file. A
precision in a model id is exact.

**Why**:
- One user-visible contract on both engines, checked by the same cases.
- Restoring from the snapshot keeps no second copy of the touched weights in memory.

---

## Dependencies

- **ADRs**: `docs/adr/0004_thin_orchestrator_and_backend_owned_model_semantics.md`,
  `docs/adr/0007_explicit_fallback_and_degraded_mode_disclosure.md`,
  `docs/adr/0008_validation_and_evidence_based_change_reporting.md`
- **Backlog tasks**: Completed: `docs/backlog/completed/025_shared_lora_request_contract_for_mlx_gen_and_diffusers.md`,
  `docs/backlog/completed/032_flux3_image_klein_on_mlx_gen_and_torch_with_enhance_prompt.md`; Proposed:
  `docs/backlog/proposed/052_vendor_diffusers_lora_deltas_survive_a_change_of_set.md`,
  `docs/backlog/proposed/053_capability_asset_override_variables_are_never_read.md`,
  `docs/backlog/proposed/054_flux3_torch_scale_change_without_a_snapshot_read.md`

---

## Implementation plan

- MLX-Gen: no backend change beyond the rows; tests with stand-in rows that take adapters and rows that take none.
- Torch: `Flux3LoraHeader`, `Flux3LoraNames`, `Flux3LoraPlan`, `Flux3TorchLora`, `Flux3LoraSources`; the recorded
  linear layers of both checkpoints in `src/abstractvision/assets/flux3_transformer_layers.json`, so a file is
  checked before the pipeline loads when the snapshot is on disk; the Diffusers backend's own-pipeline branch resolves
  and checks the files before `_get_or_load_pipeline` and applies them after.
- Exact ids: the shared token tuple and the plugin's selector rule.
- Docs and changelog: FLUX.3 adapters in Getting started, Backends, API, Troubleshooting, FAQ, README and llms files;
  Changed 8 in 0.3.40.

---

## Success criteria

- An adapter request on either engine runs where the rows (MLX-Gen) or the rules (torch) allow it and is refused by
  name, before any weight changes, where they do not.
- The same set twice does no work; no adapters after a set restores the snapshot's exact bytes.
- `minimax-h3-bf16` with only the 8-bit package cached is refused as not available.

---

## Test plan

- `python -m unittest discover -s tests -p "test_*.py" -q`
- Focused: `tests/test_flux3_torch_lora.py`, `tests/test_flux3_diffusers_backend.py`,
  `tests/test_flux3_mlx_gen_backend.py`, `tests/test_mlx_gen_exact_variant_ids.py`,
  `tests/test_flux3_backend_binding.py`, `tests/test_mlx_gen_source_ids.py`.

---

## Report

### Summary

AbstractVision 0.3.40 runs plain LoRA adapters on FLUX.3 Image Klein on both engines. MLX-Gen receives them through
`Flux3Klein` on rows that take them; the Diffusers backend merges them into the transformer of `Flux3TorchPipeline`
with its own code and restores the touched layers from the snapshot when the set changes or goes. Both engines read
Diffusers / PEFT and Black Forest Labs / ai-toolkit / ComfyUI key layouts and refuse few-step adapters with their own
output heads, distillation extracts, LoKr / DoRA, the flat kohya layout, a target-timestep-embedder adapter on the
base model, and PEFT metadata with `alpha_pattern`, `rank_pattern`, rsLoRA or DoRA. MLX-Gen model ids ending in
`-bf16` are exact.

### Validation

- The six focused files, unit and contract tests without weights: 136 passed, 1 skipped, 280 subtests passed. The
  skip compares the recorded layer tree with the Diffusers class and needs a Diffusers that has
  `Flux3Transformer2DModel`.
  - `tests/test_flux3_torch_lora.py`: the recorded layer tree and the configuration that selects it; Diffusers and
    Black Forest Labs names of every linear layer; key lists of five published adapters
    (`tests/resources/flux3_lora_keys/*.keys.txt`: an ai-toolkit outpaint adapter, a Diffusers relight adapter and a
    kohya-style adapter read on both checkpoints, a few-step adapter and a distillation extract refused); every case
    of the shared rules file; stacking with per-adapter scales; restore to the snapshot's bytes from one file and from
    shards; a restore stopped partway finished by the next request; no weight change on any refusal; merge on the
    device the layer sits on under offload; adapter sources (file, folder, cached repository, missing).
  - `tests/test_flux3_diffusers_backend.py`: adapters and scales reach the own pipeline; another component's role,
    a missing file and a file the checkpoint cannot take are refused before the load; the transformer swap refused.
  - `tests/test_flux3_mlx_gen_backend.py`: adapters reach `Flux3Klein` on every route of both checkpoints, with the
    sibling families' constructor arguments; a new set builds a new instance; configured adapters; rows that take
    none refuse before anything loads.
  - `tests/test_mlx_gen_exact_variant_ids.py`: `-bf16` ids refused when not cached and run as themselves when cached;
    `-8bit` ids and source ids unchanged; the plugin keeps the precision. Against the source at commit 5fa12d4, the
    not-cached case resolved `minimax-h3-bf16` and the Wan `-bf16` ids to the cached 8-bit snapshot with 16 bits.
- Real-weights validation of FLUX.3 adapters is recorded separately.
