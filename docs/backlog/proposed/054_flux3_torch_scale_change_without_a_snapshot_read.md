## Task 054: A scale-only change on the FLUX.3 torch route without a snapshot read

**Date**: 2026-12-01  
**Status**: Proposed  
**Priority**: P2  

---

## Main goals

- Changing only the scale of the merged adapters on the Diffusers backend's FLUX.3 pipeline does not read the
  touched weights again from disk.

## Secondary goals

- Keep the restore exact (the snapshot's bytes) whenever the adapter set itself changes or goes.

---

## Context / problem

`Flux3TorchLora.apply` keys the merged set on each file's path, modification time, size and scale. Any difference,
a scale alone included, runs `restore()`, which reads every weight the previous set touched again from the snapshot's
transformer files, then merges the new set. A caller sweeping one adapter's scale pays a disk read of every touched
layer per value; how much depends on the adapter (how many layers it touches) and on the disk. On MLX-Gen a scale
change builds a new `Flux3Klein` instance, a larger cost of the same kind.

---

## Constraints

- No second copy of the touched weights held in memory by default (the reason restore reads the snapshot).
- Restore stays exact: rounding from adding and subtracting deltas in bfloat16 must not accumulate.

---

## Research, options, and references

- **Option A: merge the difference**: for the same files, add `(new_scale - old_scale) * factor * up @ down`.
  No disk read; rounding accumulates in bfloat16 over many changes, so a full restore would still be needed from
  time to time (for example on a set change).
- **Option B: keep a copy of the touched weights** on the CPU while a set is merged, opt-in. Exact and fast; costs
  memory proportional to the touched layers.
- **Option C: keep as is** and document the cost.

---

## Decision

Not decided.

---

## Dependencies

- **ADRs**: `docs/adr/0008_validation_and_evidence_based_change_reporting.md`
- **Backlog tasks**: Completed: `docs/backlog/completed/051_flux3_lora_adapters_and_exact_package_ids.md`

---

## Implementation plan

- Measure a scale sweep with a published adapter at bfloat16 (time per change, bytes read) before choosing.
- Option A: compare the weights after N scale changes with a fresh merge; bound the drift.

---

## Success criteria

- A scale-only change reads nothing from the snapshot, and the weights match a fresh merge within the chosen bound.

---

## Test plan

- `tests/test_flux3_torch_lora.py`: a scale-only change with the snapshot files made unreadable succeeds and matches a
  fresh merge.
