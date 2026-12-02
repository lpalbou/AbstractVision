## Task 035: Torch dependency floors for FLUX.3 in the install profiles

**Date**: 2026-11-30  
**Status**: Proposed  
**Priority**: P2  

---

## Main goals

- Decide whether installing a torch profile is enough to run FLUX.3 Image Klein on the Diffusers backend.

## Secondary goals

- Keep every other Diffusers family working on the version the profile installs.

---

## Context / problem

The install profiles that bring Diffusers (`diffusers`, `huggingface`, `local`, `apple`, `gpu`, `all`, `all-apple`,
`all-gpu`) require `diffusers>=0.36.0` and `transformers>=4.0,<6.0.0`. FLUX.3 needs `diffusers>=0.42.0` and
`transformers>=4.57.0` (the classes `Flux3Transformer2DModel`, `AutoencoderKLFlux2`, `Qwen3VLForConditionalGeneration`).
In 0.3.40 the pipeline checks them when the model loads and raises `OptionalDependencyMissingError` naming the
installed versions and `pip install -U 'diffusers>=0.42.0' 'transformers>=4.57.0'`. A fresh `gpu` install resolves
the newest versions anyway; an existing environment upgraded without the extra keeps older ones.

---

## Constraints

- ADR 0003: explicit runtime extras; the base install stays light.
- A floor raise applies to every Diffusers family on upgrade.

---

## Research, options, and references

- **Option A: raise the floors** to `diffusers>=0.42.0` and `transformers>=4.57.0` in every torch profile. FLUX.3
  works straight after installing or upgrading the profile; every other family moves to the newer Diffusers on
  upgrade, which needs the vendor pipelines (Stable Diffusion, SDXL, SD3, Qwen-Image, FLUX.2, Z-Image, ERNIE) checked
  on it.
- **Option B: keep the load-time check** (0.3.40). No change for other families; FLUX.3 users run one upgrade command
  the error gives them.
- **Option C: a dedicated `flux3` extra** with the higher floors, leaving the profiles as they are.

---

## Decision

Not decided.

---

## Dependencies

- **ADRs**: `docs/adr/0003_lightweight_base_package_and_explicit_runtime_extras.md`
- **Backlog tasks**: Completed: `docs/backlog/completed/032_flux3_image_klein_on_mlx_gen_and_torch_with_enhance_prompt.md`

---

## Implementation plan

- A or C: change `pyproject.toml` extras, the install scripts' profile mapping if needed, the install-profile pin
  tests, and the docs that state the floors.

---

## Success criteria

- With the chosen option, a user following the documented install runs FLUX.3 on the Diffusers backend without a
  second command, or gets the documented one.

---

## Test plan

- `tests/test_packaging_metadata.py` for the declared floors; a fresh-environment install of the `gpu` profile.
