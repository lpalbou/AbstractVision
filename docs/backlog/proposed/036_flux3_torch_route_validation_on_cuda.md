## Task 036: Validate the FLUX.3 torch route on a CUDA device

**Date**: 2026-11-30  
**Status**: Proposed  
**Priority**: P1  

---

## Main goals

- Run the FLUX.3 PyTorch pipeline on an NVIDIA card with the real weights and record agreement, time and memory.

## Secondary goals

- Confirm the placement decision under model CPU offload on CUDA.

---

## Context / problem

The pipeline was validated on Apple MPS with the real weights against the Diffusers vendor pipeline, same initial
noise (PSNR): float32 91.2 dB (512x512), 92.1 dB (1024x1024), 93.4 dB (one-reference edit), 89.3 dB (two-reference
edit); bfloat16 51.8, 53.3, 53.9 and 44.8 dB; base checkpoint 53.3 dB. It has not run on a CUDA device. Placement
under model offload (one network on the GPU at a time, `torch.cuda.empty_cache()` between stages), bfloat16 on CUDA,
and the backend's automatic offload decision for this pipeline are covered by stand-ins only. Sequential offload is
not available for this pipeline: on CUDA the backend lists `default` and `low` only, a requested
`memory_mode="lowest"` is refused before anything loads, and a process-wide `lowest` runs as `low`. The text encoder
is loaded without its vision tower and with 33 of its 36 language layers (about 1.3 GiB less resident); its effect
on the CUDA peaks is not measured.

---

## Constraints

- Same initial noise as the vendor pipeline (the pipeline draws noise on the CPU).
- Record GPU peak, host peak and wall time per run (ADR 0008).

---

## Research, options, and references

- **Option A: a cloud or lab NVIDIA card with at least 24 GB**: the whole pipeline resident in bfloat16, then model
  CPU offload forced, at 512x512 and 1024x1024, both checkpoints, one- and two-reference edits.
- **Option B: a 16 GB card**: model CPU offload only (see 037).

---

## Decision

Not decided (needs hardware time).

---

## Dependencies

- **ADRs**: `docs/adr/0008_validation_and_evidence_based_change_reporting.md`
- **Backlog tasks**: Completed: `docs/backlog/completed/032_flux3_image_klein_on_mlx_gen_and_torch_with_enhance_prompt.md`; Planned: `docs/backlog/planned/030_gpu_parity_with_mlx_gen.md`;
  Proposed: `docs/backlog/proposed/037_flux3_on_nvidia_cards_under_16_gb.md`

---

## Implementation plan

- Run the vendor and own pipelines on the same noise; compare PSNR; record times and peaks; fix any placement or dtype
  defect found.

---

## Success criteria

- PSNR on CUDA in the range measured on MPS for the same dtype; documented memory per placement.

---

## Test plan

- The real-weights comparison script used on MPS, pointed at `cuda`; the existing unit tests unchanged.
