## Task 053: The capability asset override variables are never read

**Date**: 2026-12-01  
**Status**: Proposed  
**Priority**: P2  

---

## Main goals

- `ABSTRACTVISION_MODEL_CAPABILITIES_PATH` and `ABSTRACTVISION_ADAPTER_CAPABILITIES_PATH` either redirect the two
  registries, as the docs say, or are removed from the docs.

## Secondary goals

- Every catalog reader (the registries, the download presets, the MLX-Gen backend's cached registry) sees the same
  catalog when one is redirected.

---

## Context / problem

`docs/reference/configuration.md` ("Capability asset overrides") and `docs/reference/capabilities-registry.md`
("Override paths") document both variables as replacing the packaged `vision_model_capabilities.json` and
`vision_adapter_capabilities.json`. `VisionModelCapabilitiesRegistry.__init__` and
`VisionAdapterCapabilitiesRegistry.__init__` set `self._asset_path = asset_path or self.DEFAULT_ASSET_PATH` and pass
it to `load_json_asset(..., asset_path=self._asset_path, env_var=...)`, which reads the variable only when
`asset_path` is empty. It never is, so the variables are never read: with both set to a path that does not exist,
the two registries still load the packaged files. Tests that need another catalog patch `DEFAULT_ASSET_PATH`
(`tests/_flux3_package_catalog.py`); `tests/test_flux3_backend_binding.py` sets the model variable, which has no
effect.

---

## Constraints

- ADR 0006: operator configuration is explicit and documented as it behaves.
- Cached readers (`model_downloads._all_presets`, `mflux._mflux_capability_registry`) read the catalog once.

---

## Research, options, and references

- **Option A: honour the variables**: pass `asset_path` through unchanged and let `load_json_asset` fall back to the
  variable, then the default; document that cached readers see the value at first use.
- **Option B: drop the variables** from the code and the two docs pages; keep `asset_path=` on the constructors.

---

## Decision

Not decided.

---

## Dependencies

- **ADRs**: `docs/adr/0005_curated_capability_registry_and_download_catalog.md`,
  `docs/adr/0006_operator_control_configuration_precedence_and_explicit_network_use.md`
- **Backlog tasks**: Completed: `docs/backlog/completed/028_mlx_gen_qwen_control_and_adapter_registry_sync.md`

---

## Implementation plan

- Option A: change the two constructors; add a test that sets each variable to a temporary catalog; clear the
  cached readers in that test.
- Option B: remove the constants and the `env_var` arguments; update both docs pages and the changelog.

---

## Success criteria

- Setting either variable has the effect the docs describe, or the docs no longer describe it.

---

## Test plan

- A test per variable with a temporary JSON file holding one extra model or adapter profile.
