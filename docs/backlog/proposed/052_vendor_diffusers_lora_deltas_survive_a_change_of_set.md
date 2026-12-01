## Task 052: Vendor Diffusers LoRA deltas survive a change of adapter set

**Date**: 2026-12-01  
**Status**: Proposed  
**Priority**: P1  

---

## Main goals

- On a vendor Diffusers pipeline, a request runs with exactly the adapters it names: none left from an earlier
  request, none applied twice.

## Secondary goals

- Failures while removing or applying adapters are reported, not swallowed.

---

## Context / problem

`HuggingFaceDiffusersVisionBackend._apply_loras` (vendor pipelines only; FLUX.3 runs its own path) applies a new
adapter set as: `unfuse_lora()`, `unload_lora_weights()`, then for each adapter `load_lora_weights(...)`,
`set_adapters(...)`, `fuse_lora()`, and `unload_lora_weights()` again. The last call replaces each PEFT LoRA wrapper
by its base layer without unmerging (`diffusers.utils.peft_utils.recurse_remove_peft_layers`), so the fused delta
stays in the base weights, and the pipeline keeps no LoRA layer. On the next change of set, `unfuse_lora()` finds no
`BaseTunerLayer` to unmerge and does nothing. So:

- set A, then set B: the weights hold A + B;
- set A, then no adapters: the weights still hold A, while the result metadata reports no adapter;
- set A, then no adapters, then A again: the weights hold A twice.

The same set twice in a row is not affected: `_fused_lora_signature` matches and nothing is applied. Every step is
wrapped in `try/except Exception: pass`, so a failed unfuse or fuse is silent.

---

## Constraints

- ADR 0007: what runs is what the result reports.
- Keep the cost of a repeated set at zero; avoid reloading the whole pipeline when a cheaper exact restore exists.

---

## Research, options, and references

- **Option A: keep the PEFT layers** (no `unload_lora_weights()` after `fuse_lora()`), so `unfuse_lora()` and
  `unload_lora_weights()` remove the delta on the next change. Costs the LoRA layers' memory while a set is active.
- **Option B: no fuse**: `set_adapters` with the scales and run unfused; a change of set is `unload_lora_weights()`.
  Slower steps with adapters active.
- **Option C: restore from the snapshot** as `Flux3TorchLora` does for FLUX.3: record the touched modules, read their
  weights again from the snapshot on a change of set.
- **Option D: reload the pipeline** when the set changes. Simple and exact; slow for large models.
- References: `src/abstractvision/backends/huggingface_diffusers.py` (`_apply_loras`), Diffusers
  `loaders/peft.py` (`unfuse_lora`) and `utils/peft_utils.py` (`recurse_remove_peft_layers`).

---

## Decision

Not decided.

---

## Dependencies

- **ADRs**: `docs/adr/0007_explicit_fallback_and_degraded_mode_disclosure.md`
- **Backlog tasks**: Completed: `docs/backlog/completed/025_shared_lora_request_contract_for_mlx_gen_and_diffusers.md`,
  `docs/backlog/completed/051_flux3_lora_adapters_and_exact_package_ids.md`

---

## Implementation plan

- Confirm the behaviour on a small vendor pipeline (A, then B; A, then none; A, none, A) by comparing transformer
  weights with the snapshot's.
- Apply the chosen option; stop swallowing exceptions in the remove and apply steps.

---

## Success criteria

- After A then none, the transformer weights equal the snapshot's; after A then B, they equal the snapshot's plus B.

---

## Test plan

- A unit test with a tiny vendor pipeline and two synthetic adapter files, checking weights after each sequence above.
