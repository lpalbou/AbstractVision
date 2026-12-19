## Backlog (how we work)

This folder is the **single source of truth** for planned, proposed, completed, and deprecated
engineering work in AbstractVision.

Note:
- `docs/backlog/` is an internal engineering log (design notes + completion reports).
- For current, user-facing docs and install/usage instructions, prefer `docs/README.md` and `README.md`.

### Principles

- **Backlog items are self-contained**: each task includes the outcome of research, key constraints, design choices, and the reasons for those choices (with references).
- **No test-driven special casing**: implementation must be general-purpose logic, not tailored to tests.
- **Keep the public contract stable**: preserve the integrator-facing API (`VisionManager.generate_image/edit_image/generate_angles/generate_video/image_to_video/...`).
- **Artifact-first outputs**: generated images/videos must be representable as small JSON objects (refs), not inlined bytes, to support tool calling + workflows + third-party integrations.
- **Lightweight base install, explicit local runtimes**: the default install supports shared contracts, the capability registry, artifact refs, the OpenAI-compatible HTTP backend, CLI glue, and AbstractCore plugin discovery without installing local inference runtimes. Local Diffusers is explicit through `abstractvision[diffusers]`; stable-diffusion.cpp python bindings are explicit through `abstractvision[sdcpp]`; `abstractvision[local]` installs that Diffusers + `sdcpp` stack; MLX-Gen stays explicit through `abstractvision[mlx-gen]` or the aggregate `all` / `all-apple` profiles. Importing `abstractvision` should not eagerly import heavy runtime stacks unless needed (avoid model loads/weight downloads at import time; defer heavy backend imports until backend construction or first use).
- **Prefer permissive licensing**: only adopt MIT/Apache/BSD-compatible components. If none exist, document feasibility and create a backlog item.

Note: older completed backlog items may describe either a “default Diffusers install” phase or earlier “heavy deps behind extras” plans.
Treat `pyproject.toml` and the latest planned/completed packaging task as the source of truth.

---

## Folder layout

- `docs/backlog/planned/`: work to do next
- `docs/backlog/proposed/`: plausible follow-ups or experiments that should stay out of the
  committed plan
- `docs/backlog/completed/`: finished tasks with a completion report
- `docs/backlog/deprecated/`: superseded, rejected, or intentionally closed items kept for history

### Current inventory

- Planned: 7 items
- Proposed: 27 items
- Completed: 30 items
- Deprecated: 2 items

### Current planned items

- `docs/backlog/planned/020_adapter_aware_model_graph_and_catalog.md`
- `docs/backlog/planned/0022_local_diffusers_image_to_video_backend.md`
- `docs/backlog/planned/0023_local_runtime_capability_quarantine_for_glm_mflux_and_t2v.md`
- `docs/backlog/planned/029_loaded_model_records_follow_backend_truth.md`
- `docs/backlog/planned/030_gpu_parity_with_mlx_gen.md`
- `docs/backlog/planned/0025_cloud_image_models_and_aliases_in_the_model_registry.md`
- `docs/backlog/planned/063_finish_and_publish_the_0_3_41_release.md`

### Current proposed items

- `docs/backlog/proposed/031_t2i_default_provider_is_remote_while_download_default_is_local_8bit.md`
- `docs/backlog/proposed/033_flux3_captions_on_every_path.md`
- `docs/backlog/proposed/034_flux3_layout_boxes_as_an_input.md`
- `docs/backlog/proposed/035_torch_dependency_floors_for_flux3.md`
- `docs/backlog/proposed/036_flux3_torch_route_validation_on_cuda.md`
- `docs/backlog/proposed/037_flux3_on_nvidia_cards_under_16_gb.md`
- `docs/backlog/proposed/038_flux3_video_through_the_bfl_api.md`
- `docs/backlog/proposed/039_abstractcore_local_vision_catalog_for_shared_repositories.md`
- `docs/backlog/proposed/040_bare_repository_id_over_abstractcore_http.md`
- `docs/backlog/proposed/041_cancellation_during_vendor_diffusers_runs.md`
- `docs/backlog/proposed/042_release_order_mlx_gen_before_abstractvision.md`
- `docs/backlog/proposed/043_own_pipeline_seam_in_the_diffusers_backend.md`
- `docs/backlog/proposed/044_flux3_names_and_defaults_in_one_place.md`
- `docs/backlog/proposed/045_flux3_base_negative_prompt_at_guidance_one.md`
- `docs/backlog/proposed/046_flux3_own_size_edits_above_4_megapixels.md`
- `docs/backlog/proposed/047_row_based_lora_refusal_for_bonsai_and_fibo_text.md`
- `docs/backlog/proposed/048_playground_mlx_gen_prefix.md`
- `docs/backlog/proposed/049_flux3_torch_route_on_its_declared_minimum_versions.md`
- `docs/backlog/proposed/050_package_agent_skill.md`
- `docs/backlog/proposed/052_vendor_diffusers_lora_deltas_survive_a_change_of_set.md`
- `docs/backlog/proposed/053_capability_asset_override_variables_are_never_read.md`
- `docs/backlog/proposed/054_flux3_torch_scale_change_without_a_snapshot_read.md`
- `docs/backlog/proposed/057_video_on_nvidia_validation_still_open.md`
- `docs/backlog/proposed/058_block_parallel_engine_for_other_transformers.md`
- `docs/backlog/proposed/060_flux2_klein_package_text_encoder_precision.md`
- `docs/backlog/proposed/061_ernie_image_turbo_4bit_package_holds_8bit_weights.md`
- `docs/backlog/proposed/062_two_cards_for_image_models.md`

### Latest completed item

- `docs/backlog/completed/059_abstractframework_packages_as_the_default_on_nvidia.md`

---

## Naming convention

Create new tasks as:

- `docs/backlog/planned/{NNN}_{short_description}.md`

Rules:
- **NNN**: zero-padded integer (e.g. `017`)
- **short_description**: snake_case, concise

Note: older tasks may use legacy names; do not rename unless a dedicated cleanup task exists.

---

## Task template (required sections)

Every backlog item must include:

- **Title**
- **Date**
- **Status**: Proposed / Planned / Completed / Deprecated
- **Priority**: P0/P1/P2
- **Main goal(s)** and **secondary goal(s)**
- **Context / problem statement**
- **Constraints**
- **Research & references** (links + key findings)
- **Decision** (what we choose + why)
- **Dependencies** (ADRs and other tasks)
- **Implementation plan** (small steps, minimal surface area)
- **Success criteria**
- **Test plan**
- **Report** (for completed tasks only)

See `docs/backlog/template.md`.

---

## Work process (development cycle)

0. **Think, design, and plan** with long-term consequences in mind; prefer the cleanest, simplest, most efficient approach.
1. **Write the task** in `docs/backlog/planned/{NNN}_{short_description}.md` for committed work, or
   `docs/backlog/proposed/{NNN}_{short_description}.md` for speculative follow-ups worth preserving.
2. **Implement** the task.
3. **Test** and fix issues.
4. **Only when all tests pass**, move the task to `docs/backlog/completed/` and add the completion report at the end.
5. For releases, ensure hygiene:
   - update `CHANGELOG.md`
   - bump `abstractvision.__version__` in `src/abstractvision/__init__.py`
