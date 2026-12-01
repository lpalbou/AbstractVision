## Task 050: An agent skill for AbstractVision

**Date**: 2026-12-01  
**Status**: Proposed  
**Priority**: P2  

---

## Main goals

- Ship a package agent skill (`skills/abstractvision/SKILL.md`) that lets an AI agent install, choose a backend and
  model, generate and edit images and videos, and read the errors, as an expert user of the package would.

## Secondary goals

- `README.md` invites agents to register the skill; `docs/README.md` and `llms.txt` link to it.

---

## Context / problem

AbstractVision has two surfaces an agent can operate: the `abstractvision` CLI (`t2i`, `i2i`, `download`,
`show-model`, `catalog`, ...) and the Python API (`VisionManager`, the backend classes and their configs, and the
AbstractCore plugin facade). Correct use takes several decisions an agent gets wrong from the README alone: which
backend runs a model on the current host, which download row and quantization fit the memory, gated licences, the
per-model refusals (`CapabilityNotSupportedError` with a `field`), memory modes, and the prefixes that pick an engine
for a repository both engines serve (FLUX.3 Image Klein). No skill exists.

---

## Constraints

- Every fact in the skill is also in the docs; every snippet is run at the safest tier available (no paid calls, no
  real-weights runs without the owner's go-ahead).
- The skill changes in the same change as the CLI, API or docs it describes.

---

## Research, options, and references

- **Option A: one skill** covering the CLI and the Python API, with a capability map (tasks, backends, what each
  refuses), a model-selection workflow, verified recipes, and the error contract.
- **Option B: two skills**, CLI and Python, sharing references.
- References: the coredoc agent-skill guidance; `docs/getting-started.md`, `docs/api.md`, `docs/troubleshooting.md`,
  `llms.txt`.

---

## Decision

Not decided.

---

## Dependencies

- **Backlog tasks**: Completed: `docs/backlog/completed/010_readme_and_examples_for_model_selection.md`

---

## Implementation plan

- Draft `skills/abstractvision/SKILL.md` from the docs; verify each recipe; add the README section and the links;
  regenerate `llms-full.txt`.

---

## Success criteria

- An agent with only the skill runs a text-to-image request on the right backend for its host, and reads a refusal
  without retrying the same request.

---

## Test plan

- Run every CLI recipe with `--help` or `--dry-run` where it would download; run the Python recipes against stub
  backends.
