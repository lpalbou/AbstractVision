## Task 063: Finish and publish the 0.3.41 release

**Date**: 2026-12-17  
**Status**: Completed  
**Completed**: 2026-12-19  
**Priority**: P0  

---

## Main goals

- Publish AbstractVision 0.3.41 (video and image models on NVIDIA cards, on Windows and Linux, on one card or
  two) to PyPI from `main`, with its tag, GitHub release and documentation site.

## Secondary goals

- Leave a record of what was checked before the release and of what was not.

---

## Context / problem

The release was prepared and then paused by the owner on 2026-12-17, before anything was committed. Nothing of
0.3.41 is on GitHub or on PyPI: `origin/main` and the latest PyPI version are 0.3.40 (commit `951c96a`, checked
with `git fetch` and `https://pypi.org/pypi/abstractvision/json` that day; there was nothing to pull).

Where the work is:

- The release worktree, branch `release/0.3.41`, HEAD `951c96a`. Everything is
  uncommitted. The version (`src/abstractvision/__init__.py`), the changelog section and the installer pins
  (`scripts/install.sh`, `scripts/install.ps1`) already say 0.3.41.
- Staged: the release as it stood on 2026-12-09 (83 files).
- Not staged, all part of the release:
  - `src/abstractvision/model_downloads.py`, `src/abstractvision/integrations/abstractcore_plugin.py`: a
    download row limited to some host profiles does not exist on a host of another profile (written
    2026-12-09, after the last full test run of that day).
  - `src/abstractvision/playground_server.py`: a Diffusers row is listed under the repository it downloads.
  - `tests/test_flux3_backend_binding.py`, `tests/test_playground_server.py`: see task 059's validation notes.
  - `CHANGELOG.md` (dated 2026-12-17, playground entry, clip lengths), `docs/video-on-nvidia.md` (section
    "Clip length"), `playground/README.md`, `llms-full.txt` (regenerated), `docs/backlog/` (this item, 059).

What was done on 2026-12-17:

- MiniMax-H3 was run end to end on this worktree's code, on two GeForce RTX 5070 Ti under Windows 10, from a
  first frame, eight clips of 5.2 s, 10.1 s and 14.4 s at 960x544 and one at 544x736 (figures in
  `docs/video-on-nvidia.md`, "Clip length"). The runs went through a local test harness outside the
  repository, which is not part of the release.
- Six tests failed on this host with its cards visible and passed with `CUDA_VISIBLE_DEVICES=""`
  (five in `tests/test_flux3_backend_binding.py`, one in `tests/test_playground_server.py`). Five described
  hosts without NVIDIA cards and now name their host profile; one showed a defect in the playground's model
  list, which is fixed (task 059, validation notes). Both files now pass both ways, apart from the five
  errors 0.3.40 has on Windows ("Could not determine home directory").
- The documentation pass (coredoc) on the release's pages, and `llms-full.txt` regenerated with
  `scripts/generate_llms_full.py`.

---

## Constraints

- The release procedure is the `abstract-release` skill (`references/release-process.md`): release branch, pull
  request, CI green, `gh pr merge <N> --merge` run alone, then the tag `v0.3.41` on `main`; `release.yml`
  publishes on the tag push (the `pypi` environment has no branch restriction).
- CI runs on Linux without a GPU. A branch whose CI would be red is not pushed.
- The root `abstractframework` package is released by the owner only. Until it pins 0.3.41, the one-line
  installer keeps installing the version the framework pins.
- The local test harness stays out of the repository.

---

## Research, options, and references

- **Linux check before the push.** Docker Desktop reproduces the CI jobs (`python:3.9-slim` and
  `python:3.13-slim` for the base job, `python:3.12-slim` for the Diffusers job; recipe in the workspace
  notes on Windows test baselines). It was started on 2026-12-17 and not used. Option A: run the jobs there
  first. Option B: let the pull request's CI be the judge. A is the procedure's rule ("never red by design").
- **Wan 2.2 proof.** The A14B 8-bit packages were on a drive that is no longer in the machine; TI2V-5B 8-bit is
  in the default Hugging Face cache. Wan 2.2 was last run end to end on 2026-12-09 and its code has not
  changed since (no file of the worktree is newer than 2026-12-09 11:30 except those listed above).
- References:
  - `.github/workflows/ci.yml`, `.github/workflows/release.yml`
  - `docs/backlog/completed/055_minimax_h3_and_wan_on_nvidia_cards.md`,
    `056_two_cards_for_one_minimax_h3_clip.md`, `059_abstractframework_packages_as_the_default_on_nvidia.md`
  - `docs/backlog/proposed/057_video_on_nvidia_validation_still_open.md`

---

## Decision

**Chosen approach**: finish the checks below in order, then release through a pull request and a tag.

**Why**:
- The six failures of 2026-12-17 were visible only on an NVIDIA host, which CI does not have: the local
  suite on this host is part of the gate for this release, beside the Linux jobs.

---

## Dependencies

- **ADRs**:
  - `docs/adr/0005_curated_capability_registry_and_download_catalog.md`
- **Backlog tasks**:
  - Completed: `docs/backlog/completed/055_minimax_h3_and_wan_on_nvidia_cards.md`
  - Completed: `docs/backlog/completed/056_two_cards_for_one_minimax_h3_clip.md`
  - Completed: `docs/backlog/completed/059_abstractframework_packages_as_the_default_on_nvidia.md`
  - Proposed: `docs/backlog/proposed/057_video_on_nvidia_validation_still_open.md`

---

## Implementation plan

1. Full suite on this host, cards visible: `PYTHONPATH=src python -m unittest discover -s tests -p "test_*.py"`
   in the local PyTorch/CUDA environment. Compare the failing test names with the 0.3.40 baseline run on the
   same host (515 names): no new name. A run was started on 2026-12-17 (see "Progress" below).
2. Read the independent review of the changes to files that existed in 0.3.40 (see "Progress" below); fix what
   it confirms and re-run the tests concerned.
3. Linux: the base job on Python 3.9 and 3.13 and the Diffusers job, in containers, on a copy of the worktree.
4. Packaging and docs: `python -m build`, `twine check dist/*`, the base wheel smoke of `ci.yml` in a clean
   environment, `mkdocs build -q`.
5. Stage the release files (not `dist/`, not scratch output), commit, push `release/0.3.41`, open the pull
   request with the commands and results of steps 1 to 4 in its body.
6. Merge on green, tag `v0.3.41` on `main`, follow `release.yml`, confirm 0.3.41 on the PyPI index
   (`pypi_visibility_gate.py --wait 900 abstractvision==0.3.41`).
7. Move this item to `completed/` with its report; update the counts in `docs/backlog/README.md`.
8. Tell the owner what the one-line installer delivers: 0.3.41 reaches it with the next framework release.

---

## Success criteria

- `pip index versions abstractvision` lists 0.3.41 and the release run is green for the tagged commit.
- The full suite on the NVIDIA host shows no failing test name that 0.3.40 does not have there.
- The local test harness is in no commit.

---

## Test plan

- `python -m unittest discover -s tests -p "test_*.py" -q` (this host, cards visible, and Linux 3.9 / 3.13)
- `python -m unittest tests.test_flux3_backend_binding tests.test_playground_server` with the cards visible and
  with `CUDA_VISIBLE_DEVICES=""`
- The Diffusers job's test list of `.github/workflows/ci.yml` on Linux with `.[diffusers]` and `av`

---

## Progress

- 2026-12-17: steps 1 and 2 were started and the work was paused before their results were read.
- 2026-12-19, step 1: the full suite on this host (1615 tests) fails exactly the tests 0.3.40 fails here
  (476 names, none new).
- 2026-12-19, step 2, the review's confirmed findings and what was done:
  - `VisionManager.generate_image_batch` raised `TypeError` when a progress key was passed as `None` on the
    batch path: it now moves the progress keys to `extra` as `generate_image` does
    (`tests/test_manager_capability_checks.py`, `..._takes_a_progress_argument_as_generate_image_does`).
  - The Diffusers backend advertised MiniMax-H3 and Wan 2.2 video, and listed cached MLX-Gen image packages
    (SeedVR2 as a text-to-image model), on hosts where its pipelines refuse to run (Apple silicon, processor-only
    hosts). `_own_pipelines_run_here` (device `cpu`, else the `cuda` host profile) now gates
    `_supported_task_names`, `_supports_backend_task` and the discovery of cached folders, whose tasks come
    from the folder's content (`_discovered_model_tasks`, `_PACKAGE_FAMILY_TASKS`: SeedVR2 restores images).
    Tests: `test_wan_diffusers_backend.py::...video_tasks_are_advertised_only_where_the_pipeline_runs`,
    `test_huggingface_diffusers_backend.py::...a_discovered_folder_is_listed_for_what_its_content_runs_here`.
  - In the AbstractCore plugin, an uncached `minimax-h3` (or a Wan name) on a Mac bound to the Diffusers backend,
    which refuses it there, instead of MLX-Gen, which names the download. `_shared_repository_for_diffusers`
    now counts a video repository (an entry whose tasks are all video) as shared on the `cuda` host profile
    only; the catalog rows are unchanged (a processor-only host still selects the Diffusers 8-bit packages for
    download, as the Dec 9 design and its tests say). `tests/test_flux3_backend_binding.py` names the host
    profile of every binding (an NVIDIA host unless said otherwise) and pins both kinds.
  - README's link to the changelog section carries the section's date.
  - Tried and undone: `"profiles": ["cuda"]` on the ten new Diffusers video rows of the catalog. It restores
    the 0.3.40 selection on non-NVIDIA hosts but contradicts about fifteen staged tests of the Dec 9 design
    (`test_wan_catalog`, `test_minimax_h3_catalog`, `test_download_catalog`), so the design was kept.
- 2026-12-19, step 3, before the fixes above: the Linux base jobs (Python 3.9: 1481 tests OK; 3.13: 1481 OK, after
  one test of 0.3.40 behaviour was updated) and the Diffusers job (482 tests OK) passed in containers. They run
  again after the fixes.
- 2026-12-19, step 4: `python -m build` and `twine check` pass; the wheel installs in a clean Python 3.9 and imports
  without torch, diffusers, transformers or PIL; `mkdocs build` passes. The `dev` extra gained `imageio-ffmpeg`
  and `ftfy`, as the other torch extras have.
- 2026-12-19, after the fixes, on the final tree: Windows full suite 1618 tests, failing exactly the 476 names
  0.3.40 fails here; the affected modules with the cards visible and hidden
  (`CUDA_VISIBLE_DEVICES=-1`) likewise; Linux containers: base job Python 3.9 and 3.13, 1482 tests each, OK;
  Diffusers job 484 tests, OK.

---

## Report

### Summary

AbstractVision 0.3.41 is published: pull request #7 (`release/0.3.41`, commit `f7b91c7`) merged into `main` as
`5f0fdc8`, tag `v0.3.41` on that commit, release run 50474587303 green through every job (base tests on Python 3.9 to
3.13, Diffusers backend tests, docs, build, publish to PyPI, verify, GitHub release, docs deployment). The wheel and
the sdist are on PyPI and attached to https://github.com/lpalbou/AbstractVision/releases/tag/v0.3.41.

The root `abstractframework` package still pins 0.3.40: a user of the one-line installer receives 0.3.41 with the
next framework release, which is the operator's.

### Validation

- Every check of the pull request passed (8 jobs); the guard `gh pr checks 7 | awk -F'\t' '{print $2}' | sort -u`
  printed `pass` alone before the merge.
- `pypi_visibility_gate.py abstractvision==0.3.41`: visible.
- Before the push, on the final tree: the Linux jobs in containers (1482, 1482 and 484 tests, OK) and the Windows
  full suite on two GeForce RTX 5070 Ti (1618 tests, failing exactly the 476 tests 0.3.40 fails there, none new);
  see "Progress".
- Nothing from the local test harness and no generated image or video is in the repository.
