# Getting Started

This guide helps you generate your first image using AbstractVision with the built-in backends:

- **OpenAI-compatible HTTP**: call a local/remote server that exposes OpenAI-shaped image endpoints
- **Diffusers (local Python)**: Stable Diffusion / Qwen Image / FLUX 2 / other supported Diffusers pipelines
- **MLX-Gen (local, Apple-first)**: q4/q8 AbstractFramework MLX-optimized image generation via the optional MLX-Gen runtime, official FIBO image models, canonical SeedVR2 image upscaling packages, shared LoRA adapters, and Wan 2.2 TI2V/A14B video routes. AbstractVision validates MLX-Gen on Apple Silicon; the `mlx-gen` extra also installs on Linux, where it is not validated yet (see [backlog 030](backlog/planned/030_gpu_parity_with_mlx_gen.md)).
- **stable-diffusion.cpp (local GGUF)**: GGUF diffusion models via `sd-cli` (recommended for GPU backends like **Metal**/**CUDA**) or via pip-installable python bindings (often **CPU-only** fallback)
- **Playground (web, optional)**: self-contained AbstractVision UI/API for local model loading and jobs (`/v1/vision/*`)

See also:
- Docs index: [docs/README.md](README.md)
- FAQ: [docs/faq.md](faq.md)
- Troubleshooting: [docs/troubleshooting.md](troubleshooting.md)
- API reference: [docs/api.md](api.md)
- Architecture: [docs/architecture.md](architecture.md)
- Backends: [docs/reference/backends.md](reference/backends.md)
- Configuration (CLI/REPL env vars): [docs/reference/configuration.md](reference/configuration.md)
- Capability registries: [docs/reference/capabilities-registry.md](reference/capabilities-registry.md)
- Artifacts: [docs/reference/artifacts.md](reference/artifacts.md)
- AbstractCore integration: [docs/reference/abstractcore-integration.md](reference/abstractcore-integration.md)

---

## One-line install

One line, no admin rights, no Python needed beforehand. It installs AbstractVision alone (the
`abstractvision` command; no gateway, no services) as a uv tool: an isolated, user-scoped
environment with Python 3.12 managed by [uv](https://docs.astral.sh/uv), which it installs into
`~/.local/bin` when missing.

```bash
# macOS / Linux
curl -LsSf https://abstractframework.ai/vision/install.sh | sh
curl -LsSf https://abstractframework.ai/vision/install.sh | sh -s -- --profile gpu   # with options
```

```powershell
# Windows 10/11 (PowerShell 5.1 or 7)
powershell -ExecutionPolicy ByPass -c "irm https://abstractframework.ai/vision/install.ps1 | iex"
& ([scriptblock]::Create((irm https://abstractframework.ai/vision/install.ps1))) -Profile gpu   # with options
```

Without the installer, in an environment of your own:

```bash
pip install abstractvision            # light
pip install "abstractvision[apple]"   # Apple Silicon
pip install "abstractvision[gpu]"     # NVIDIA / Linux
```

The installer runs `uv tool install --python 3.12 "abstractvision[<profile>]==<version>"`, where
the version is the release the script ships with. Every step prints its command; `--print`
(`-Print` on Windows) shows the plan and changes nothing. After an `apple` or `gpu` install
(not `light`, which has no PyTorch), it checks which device PyTorch runs on (`torch` and
`torchvision` import, then CUDA or MPS) and says so.
AbstractFramework's own installer (`https://abstractframework.ai/install.sh`) already includes
AbstractVision: where it is installed, its gateway tool owns the `abstractvision` command and this
installer stops with a sentence, changing nothing (upgrade the framework instead).

| Profile | Picked when | Installs | Local generation |
|---|---|---|---|
| `apple` | Apple Silicon, macOS 14 or later | `abstractvision[apple]`: MLX-Gen, Diffusers on PyTorch | Apple GPU (MLX, MPS) |
| `gpu` | Linux with NVIDIA (`nvidia-smi -L`) or ROCm (`rocminfo`); Windows with `nvidia-smi` | `abstractvision[gpu]`: Diffusers on PyTorch | CUDA when the card works, else the processor |
| `light` | anything else | `abstractvision`, no dependency at all: the CLI, the catalog, the OpenAI-compatible backend | none (OpenAI or any `/v1/images` server) |

PyTorch for the `gpu` profile: on Linux, PyPI's PyTorch is the CUDA 13 build (NVIDIA driver 580
or newer, compute capability 7.5 or newer). On Windows, the installer adds `--torch-backend cu130`
(driver 580+ and compute capability 7.5+) or `cu126` (driver 525+), so torch and torchvision come
from the same PyTorch index; otherwise PyPI's CPU build. An AMD GPU (ROCm) gets PyPI's CUDA build,
which runs on the processor; the device check says so. Windows on ARM gets `light` only: PyTorch
publishes no Windows ARM64 wheels.

### Linux without a GPU

- `light` (what `auto` picks) has no local generation: it talks to OpenAI-compatible image
  servers only.
- `--profile gpu` is the way to generate locally on the processor (Diffusers on PyTorch). It
  installs PyPI's PyTorch, the CUDA build, which runs on the processor: the environment is about
  5.5 GB (measured on Ubuntu 24.04 x86_64).
- For a smaller footprint, install PyTorch's CPU build afterwards (the installer's summary prints
  this line with its version):

  ```bash
  uv tool install --python 3.12 --torch-backend cpu --reinstall "abstractvision[gpu]==<version>"
  ```

  It takes torch and torchvision from PyTorch's CPU index and removes the NVIDIA libraries: the
  environment drops to about 1.1 GB. Both must come from the same index: a CPU torch next to the
  CUDA torchvision breaks torchvision (its operators no longer load). Measured with uv 0.13.7: uv's
  receipt does not record `--torch-backend`, and uv keeps an installed torch that still satisfies,
  so a re-run of the installer, an upgrade through it (0.3.33 to 0.3.34) and `uv tool upgrade`
  kept the CPU build. A reinstall re-resolves torch from PyPI and brings the CUDA build back:
  `uv tool upgrade --reinstall abstractvision` did, and so does
  `uv tool install --python 3.12 --reinstall "abstractvision[gpu]==<version>"` (the way to get it
  back on purpose). After an upgrade, check the summary's `PyTorch:` line: when it names a CUDA
  build again, run the `--torch-backend cpu` line again.

### Options

| macOS / Linux | Windows | Environment | Meaning |
|---|---|---|---|
| `--profile auto\|light\|apple\|gpu` | `-Profile auto\|light\|gpu` | `AVIS_PROFILE` | install profile (default `auto`: the first that fits) |
| `--pin VERSION\|latest` | `-Pin VERSION\|latest` | `AVIS_PIN` | the AbstractVision version (default: the release the script ships with; `latest` = the newest on PyPI) |
| `--from PATH` | `-From PATH` | `AVIS_FROM` | install from a checkout, sdist or wheel (testing) |
| `--no-modify-path` | `-NoModifyPath` | | do not run `uv tool update-shell` |
| `--print`, `--dry-run`, `-n` | `-Print`, `-DryRun` | | show the plan and the commands; change nothing |
| `-v`, `--verbose` | `-Verbose` | | show the full output of every command |
| `-h`, `--help` | `Get-Help .\install.ps1` | | the help |

### Upgrade and removal

Run the same line again: it says `AbstractVision <old> found: upgrading to <new>` (or `already up
to date`, after checking that the command starts and reinstalling it when it does not). The
previous profile is kept (read from uv's receipt) unless `--profile` says otherwise; `--pin`
goes back to an older release. When the command folder is not on `PATH`, `uv tool update-shell`
adds it to your shell profile once. Remove with `uv tool uninstall abstractvision`.

### What is left out

The installer uses prebuilt wheels only, so it never starts a C compiler (a fresh Mac never sees
the Xcode tools dialog). Checked against PyPI for Python 3.12:

- `apple`: `stable-diffusion-cpp-python`, the Python binding of stable-diffusion.cpp, is left out
  (an overrides file plus `--no-build-package`): PyPI has only its source build, for every
  version. Every other package has a macOS 14 arm64 wheel. To add the binding with a C compiler
  and CMake: `uv pip install --python "$(uv tool dir)/abstractvision/bin/python" "stable-diffusion-cpp-python>=0.4.2,<0.4.6"`.
- `gpu`: nothing (every package has a Linux x86_64/aarch64 and a Windows x64 wheel).
- `light`: nothing (no dependency).
- GGUF models: the installer does not install stable-diffusion.cpp's `sd-cli`. The
  stable-diffusion.cpp backend prefers it and downloads it itself into `~/.abstractvision/bin` at
  the first GGUF generation (the macOS arm64 build on Apple Silicon; on Linux a Vulkan build when
  NVIDIA is present; a CUDA build on Windows); `ABSTRACTVISION_SDCPP_AUTO_INSTALL=0` turns that off.

---

## 0) Install

From PyPI:

```bash
pip install abstractvision
```

AbstractVision’s base install is lightweight. It includes the shared API, packaged capability registries, artifact helpers, CLI, AbstractCore plugin entry point, and stdlib OpenAI-compatible HTTP backend. Local inference runtimes are explicit extras: install `abstractvision[diffusers]` for Torch/Diffusers, `abstractvision[sdcpp]` for the stable-diffusion.cpp python binding fallback, `abstractvision[mlx-gen]` for MLX-Gen, or `abstractvision[all-apple]` for the full native macOS stack. `abstractvision[mflux]` remains available as a compatibility alias for older install instructions.

If you see “missing pipeline class” errors for newer model families, install the `diffusers-dev` extra (or compatibility alias `huggingface-dev`) to get compatible dependencies, then install Diffusers from source (`main`).

For that newer-pipeline workflow from a **repo checkout**, install the `diffusers-dev` extra (compatible deps; does not include Diffusers `main`):

```bash
pip install -e ".[diffusers-dev]"
```

If you're installing **AbstractVision from PyPI**, you can install the extra directly:

```bash
pip install -U "abstractvision[diffusers-dev]"
```

Or install Diffusers from source directly:

```bash
pip install -U "git+https://github.com/huggingface/diffusers@main"
```

Sanity check:

```bash
python -c "import diffusers; print(diffusers.__version__)"
python -c "import diffusers; print('GlmImagePipeline', hasattr(diffusers, 'GlmImagePipeline')); print('Flux2KleinPipeline', hasattr(diffusers, 'Flux2KleinPipeline'))"
```

Offline alternative (if you already have a local Diffusers checkout):

```bash
pip install -U -e /path/to/diffusers
```

Or, from a repo checkout (run in the repo root):

```bash
pip install -e .
```

For contributor tooling from a repo checkout, use:

```bash
pip install -e ".[dev]"
```

For local Diffusers generation, install `abstractvision[diffusers]` before selecting the `diffusers` backend. Use `diffusers-dev` only when you need newer Diffusers-compatible dependency pins, and use `sdcpp` only when you want the optional stable-diffusion.cpp python binding fallback.

Optional extras:

| Extra | Use |
|---|---|
| `openai` | Empty official OpenAI provider intent marker; the HTTP backend is stdlib-only today. |
| `openai-compatible` | Empty local/remote OpenAI-shaped endpoint intent marker; the HTTP backend is stdlib-only today. |
| `diffusers` | Installs Torch/Diffusers and related packages for local Diffusers generation. |
| `sdcpp` | Installs `stable-diffusion-cpp-python` for the stable-diffusion.cpp pip binding fallback. |
| `mlx-gen` | Installs the optional MLX-Gen runtime, validated on Apple Silicon. The extra also installs on Linux, where it is not validated yet (see [backlog 030](backlog/planned/030_gpu_parity_with_mlx_gen.md)). |
| `mflux` | Compatibility alias for the MLX-Gen runtime. |
| `apple` | Native macOS profile: Diffusers/Torch MPS, stable-diffusion.cpp bindings, and MLX-Gen. |
| `gpu` | NVIDIA/Linux profile: Diffusers/Torch, no MLX. |
| `huggingface` | Compatibility alias for the historical Diffusers backend dependency set. |
| `local` | Convenience extra for the Diffusers + `sdcpp` local runtime stack. Add `mlx-gen` separately, or use `all` / `all-apple`, when you also want MLX-Gen. |
| `all` | All runtime backend dependencies, without contributor tooling. |
| `all-apple` | Aggregate native macOS profile: Diffusers/Torch MPS, stable-diffusion.cpp, and MLX-Gen. |
| `all-gpu` | Aggregate NVIDIA profile: Diffusers/Torch + stable-diffusion.cpp bindings (left out on Windows: PyPI has only its source build, which needs MSVC), no MLX. |
| `abstractcore` | Empty compatibility marker; install AbstractCore in the host application environment. |

Contributor-only extras:

| Extra | Use |
|---|---|
| `diffusers-dev` / `huggingface-dev` | Looser dependency pins for newer/unreleased Diffusers pipelines. Install Diffusers `main` separately when a pipeline is not in the latest release. |
| `test` | Local test dependencies. |
| `docs` | Documentation build tooling. |
| `dev` | Full contributor workflow: tests, docs, packaging, formatting, release checks, and pre-commit. Do not use this as an application runtime profile. |

Optional (recommended): pre-download heavyweight model sets (so first-run doesn’t do surprise multi‑GB downloads):

```bash
python scripts/download_model_sets.py --list
python scripts/download_model_sets.py --plan --set sd15_diffusers
python scripts/download_model_sets.py --plan --set flux2_klein_4b_gguf
python scripts/download_model_sets.py --set sd15_diffusers
```

### 0.1 Hardware quickstart (macOS Metal vs NVIDIA CUDA vs CPU)

AbstractVision can run “locally” via three main routes:

- **Diffusers backend**: uses Torch device selection (`cuda` / `mps` / `cpu`).
- **MLX-Gen backend (`mlx-gen`)**: Apple-first MLX generation through the optional MLX-Gen runtime. q4 AbstractFramework model repos are the default recommendation; q8 variants are separate exact model ids for quality-focused runs.
- **stable-diffusion.cpp backend (`sdcpp`)**: runs GGUF diffusion models using:
  - `sd-cli` (**recommended** when you want GPU backends like **Metal** or **CUDA**)
  - or `stable-diffusion-cpp-python` (convenient, but often **CPU-only**, especially on macOS)

#### macOS (Apple Silicon, Metal)

- **Diffusers**: start with Stable Diffusion 1.5, then move up:
  - `/backend diffusers runwayml/stable-diffusion-v1-5 mps float16`
  - `/backend diffusers black-forest-labs/FLUX.2-klein-4B mps float16` (requires Diffusers `main` today)
- **GGUF (`sdcpp`)**: install `sd-cli` from stable-diffusion.cpp releases and use **CLI mode** for Metal speed:
  - Download: <https://github.com/leejet/stable-diffusion.cpp/releases>
  - Pick the Darwin arm64 zip (example asset name: `sd-…-bin-Darwin-macOS-…-arm64.zip`)
  - If macOS blocks execution, clear quarantine: `xattr -dr com.apple.quarantine /path/to/sd-cli`
  - In the REPL, pass the full path as the last arg to `/backend sdcpp …` (see section **6)**).

If you see `Using CPU backend` in logs, you’re on CPU (it will work, but can be extremely slow for large models).

#### NVIDIA (CUDA)

- Install a CUDA-enabled PyTorch wheel first (see <https://pytorch.org/get-started/locally/>).
- Use Diffusers with `cuda` + `float16`:
  - `/backend diffusers runwayml/stable-diffusion-v1-5 cuda float16`
- For GGUF (`sdcpp`) on NVIDIA, use an `sd-cli` build compiled with CUDA (stable-diffusion.cpp releases provide multiple assets depending on tag).

#### CPU-only

- Expect slow inference. Prefer smaller models and lower resolutions/steps.
- `sdcpp` via python bindings is the simplest “no external binary” option, but it will use whatever backend the wheel was compiled with (often CPU).

---

## Recommended default models (VRAM guide)

If you run **locally** (Diffusers backend) and want a reliable starting point, here are practical model picks from the packaged capability registry (`src/abstractvision/assets/vision_model_capabilities.json`).

Notes:
- VRAM needs vary with resolution, dtype, and pipeline implementation. Treat this as a starting point.
- Some models are **gated** on Hugging Face and require accepting terms + setting `HF_TOKEN`.
- If you want a non-gated modern image model, try `black-forest-labs/FLUX.2-klein-4B` (but it currently requires installing Diffusers from source; see the FLUX section below).

| GPU VRAM | Recommended model id | Why | Install / quickstart |
|---:|---|---|---|
| ≤ 16 GB | `runwayml/stable-diffusion-v1-5` | Small, stable, and widely compatible (Windows/Linux CUDA, macOS MPS) | `pip install "abstractvision[diffusers]"` then run the REPL using the snippet below |
| 24-32 GB | `black-forest-labs/FLUX.2-klein-4B` | Newer non-gated model, much smaller than FLUX.2-dev | Install Diffusers `main`, then use the FLUX.2 klein section below |
| 32 GB | `stabilityai/stable-diffusion-3.5-large-turbo` | High-quality still images with low step counts (gated) | Accept model terms on HF, set `HF_TOKEN`, then use the SD3.5 section below |
| 64 GB | `Qwen/Qwen-Image-2512` | Strong prompt following and text rendering (large model) | Same as Diffusers setup; if pipeline import fails, use Diffusers `main` (see install section above) |
| 128 GB | `black-forest-labs/FLUX.2-dev` | Very high quality (very large; non-commercial license; gated) | Accept model terms on HF, set `HF_TOKEN`, then use the FLUX section below |

macOS Metal (Apple Silicon) quick picks:

- If you want **local quantized FLUX.2** on Metal: start with `AbstractFramework/flux.2-klein-4b-4bit`, then use `AbstractFramework/flux.2-klein-4b-8bit` when quality is more important than memory.
- If you want a fast local FLUX.2 for iteration: `AbstractFramework/flux.2-klein-4b-4bit` through MLX-Gen is usually the most practical Apple Silicon starting point.
- If you want **FLUX.3 Image Klein**: `AbstractFramework/flux-3-image-klein-8bit` through MLX-Gen, which `abstractvision download flux3-image-klein` fetches (gated; see section **4.1) FLUX.3 Image Klein**).
- If you want strong prompt following + text rendering: use exact MLX-Gen ids such as `AbstractFramework/qwen-image-2512-4bit` or `AbstractFramework/ernie-image-turbo-4bit`, select the matching `-8bit` repo when quality is more important than memory, or use `Qwen/Qwen-Image-2512` / `baidu/ERNIE-Image-Turbo` through Diffusers on `mps` when you want the full Diffusers path.

Recommended default (local, cross-platform) — Stable Diffusion 1.5:

```bash
pip install "abstractvision[diffusers]"
abstractvision download stable-diffusion --provider diffusers
export ABSTRACTVISION_BACKEND=diffusers
export ABSTRACTVISION_MODEL_ID=runwayml/stable-diffusion-v1-5
export ABSTRACTVISION_DIFFUSERS_DEVICE=auto
abstractvision cli
```

Then type a prompt (plain text runs `/t2i`), or use `/t2i "..." --open`.

Jump to detailed recipes:
- Stable Diffusion 1.5: section **1) First local image (Diffusers)**
- FLUX.2-klein-4B: section **2) Next small model (FLUX.2-klein-4B)**
- OpenAI-compatible HTTP: section **2.1) OpenAI-compatible HTTP**
- Apple Silicon MLX-Gen: section **2.2) Apple Silicon MLX-Gen (q4 first)**
- Qwen Image: section **3) Qwen Image (Diffusers)**
- FLUX 2 details: section **4) FLUX 2 (Diffusers)**
- FLUX.3 Image Klein (MLX-Gen on Apple silicon, Diffusers elsewhere): section **4.1) FLUX.3 Image Klein**
- SD3.5: section **5) Stable Diffusion 3.5 (Diffusers, gated)**

---

## 1) First local image (Diffusers)

The REPL is cache-only by default, so it will not download model weights. Download the model separately first:

```bash
abstractvision download stable-diffusion --provider diffusers
```

```bash
# Required for this local Diffusers recipe.
export ABSTRACTVISION_BACKEND=diffusers
export ABSTRACTVISION_MODEL_ID=runwayml/stable-diffusion-v1-5
export ABSTRACTVISION_DIFFUSERS_DEVICE=auto
# auto prefers cuda, then mps, then cpu. You can also set cuda/mps/cpu explicitly.
# Optional: override dtype (auto defaults to float16 on MPS for broad compatibility).
# - `float16` is usually the best speed/compatibility tradeoff on Apple Silicon
# - `bfloat16` can work for some models, but can trigger dtype-mismatch errors in some pipelines
# - `float32` is the most stable, but can require much more memory
# export ABSTRACTVISION_DIFFUSERS_TORCH_DTYPE=bfloat16
# export ABSTRACTVISION_DIFFUSERS_TORCH_DTYPE=float16
# export ABSTRACTVISION_DIFFUSERS_TORCH_DTYPE=float32
```

Quick sanity check (device):

```bash
python -c "import torch; print('mps', torch.backends.mps.is_available(), 'cuda', torch.cuda.is_available())"
```

If you have an NVIDIA GPU but `cuda` is `False`, you likely installed a CPU-only PyTorch build. Follow the PyTorch install guide to install a CUDA-enabled wheel, then re-run the sanity check: <https://pytorch.org/get-started/locally/>.

Start the interactive CLI (`abstractvision repl` remains an alias):

```bash
abstractvision cli
```

With `ABSTRACTVISION_BACKEND=diffusers` and `ABSTRACTVISION_MODEL_ID` set above, the REPL uses `runwayml/stable-diffusion-v1-5`:

```text
/set guidance_scale 7
/set seed 42
/t2i "a cinematic photo of a red fox in snow" --width 512 --height 512 --steps 10 --open
```

Change settings by changing `/set …` values, or pass flags per request:

```text
/t2i "a watercolor painting of a lighthouse" --width 512 --height 512 --steps 20 --seed 123 --guidance-scale 6.5 --open
```

---

## 2) Next small model (FLUX.2-klein-4B)

After Stable Diffusion 1.5 works, `black-forest-labs/FLUX.2-klein-4B` is the next recommended local test. It is
non-gated and much smaller than FLUX.2-dev, but it currently needs Diffusers from source because released Diffusers
may not include `Flux2KleinPipeline`.

```bash
pip install -U "abstractvision[diffusers-dev]"
pip install -U "git+https://github.com/huggingface/diffusers@main"
```

Quick REPL test:

```text
/backend diffusers black-forest-labs/FLUX.2-klein-4B mps float16
/t2i "a product photo of a matte black espresso machine" --width 1024 --height 1024 --steps 4 --guidance-scale 1.0 --open
```

Use `cuda float16` on NVIDIA, or `auto` if you want AbstractVision/Torch to pick the device.

---

## 2.1) OpenAI-compatible HTTP

Use this path if you already have a server that exposes OpenAI-shaped image endpoints (e.g. a local model server).

For unknown or local OpenAI-compatible servers, AbstractVision forwards local extension fields such as `steps`, `seed`, `guidance_scale`, `width`, and `height`. For the real OpenAI API and known GPT image models, it suppresses unsupported local-only fields and sends the narrower OpenAI request shape.

List provider-advertised models explicitly:

```bash
abstractvision provider-models --openai --task text_to_image
abstractvision provider-models --base-url http://localhost:1234/v1 --task text_to_image
```

One-shot (stores output via `LocalAssetStore` and prints an artifact ref + file path):

```bash
abstractvision t2i --base-url http://localhost:1234/v1 "a watercolor painting of a lighthouse" --width 512 --height 512 --steps 10 --open
```

Interactive CLI/REPL:

```bash
abstractvision cli
```

```text
/backend openai http://localhost:1234/v1
/t2i "a watercolor painting of a lighthouse" --width 512 --height 512 --steps 10 --open
```

If your server also supports video endpoints, configure them via `ABSTRACTVISION_TEXT_TO_VIDEO_PATH` / `ABSTRACTVISION_IMAGE_TO_VIDEO_PATH` (see [docs/reference/configuration.md](reference/configuration.md)).

---

## 2.2) MLX-Gen local (q4 first)

Use this path when you want local MLX-optimized image/video models without
running a separate server. AbstractVision validates MLX-Gen on Apple Silicon.
The `abstractvision[mlx-gen]` extra also installs on Linux, where it is not
validated yet (see [backlog 030](backlog/planned/030_gpu_parity_with_mlx_gen.md)); the `gpu` and `all-gpu` profiles do not
include it. AbstractVision uses the
`mlx-gen` Python API in-process and expects prepared model folders to exist in
the Hugging Face cache. It does not silently download weights during
generation.

```bash
pip install "abstractvision[models,mlx-gen]"
abstractvision catalog --provider mlx-gen
abstractvision download AbstractFramework/flux.2-klein-4b-4bit --provider mlx-gen
abstractvision download AbstractFramework/qwen-image-2512-4bit --provider mlx-gen
abstractvision download AbstractFramework/qwen-image-edit-2511-4bit --provider mlx-gen
abstractvision download AbstractFramework/ernie-image-turbo-4bit --provider mlx-gen
abstractvision download AbstractFramework/ernie-image-turbo-8bit --provider mlx-gen
abstractvision download briaai/FIBO --provider mlx-gen
abstractvision download briaai/Fibo-lite --provider mlx-gen
abstractvision download briaai/Fibo-Edit --provider mlx-gen
abstractvision download prism-ml/bonsai-image-ternary-4B-mlx-2bit --provider mlx-gen
# FLUX.3 Image Klein: gated, accept the FLUX Kommunity License v1.0 on the package page first.
abstractvision download AbstractFramework/flux-3-image-klein-8bit --provider mlx-gen
abstractvision download Wan-AI/Wan2.2-TI2V-5B-Diffusers --provider mlx-gen
abstractvision download AbstractFramework/wan2.2-t2v-a14b-diffusers-8bit --provider mlx-gen
abstractvision download AbstractFramework/wan2.2-i2v-a14b-diffusers-8bit --provider mlx-gen
abstractvision download AbstractFramework/seedvr2-3b-8bit --provider mlx-gen
```

The default prepared choices are q4 repos from the
[AbstractFramework/mlx-gen Hugging Face collection](https://huggingface.co/collections/AbstractFramework/mlx-gen/).
Select q8 variants by passing the exact `AbstractFramework/...-8bit` model id
when quality is paramount and memory permits it. Quantization is part of the
published model folder, not a generation-time parameter.
Qwen and ERNIE q4 folders can mix q4 and q8 components, but remain the default
prepared choice.
Bonsai is different: `prism-ml/bonsai-image-ternary-4B-mlx-2bit` (ternary 2-bit)
and `prism-ml/bonsai-image-binary-4B-mlx-1bit` (binary 1-bit) are pre-packed MLX
checkpoints consumed directly by MLX-Gen. Use the exact repo id, keep guidance
at 1.0, and do not use them for image-to-image.
FLUX.3 Image Klein runs from the AbstractFramework packages of the distilled model
(`-8bit` recommended, `-4bit` a mixed-width package, `-bf16`) or from the official
16-bit repositories, quantized at load with `--quantize 8`; see section
**4.1) FLUX.3 Image Klein**.
SeedVR2 uses the official `ByteDance-Seed/SeedVR2-3B` and
`ByteDance-Seed/SeedVR2-7B` bases plus canonical prepared packages:
`AbstractFramework/seedvr2-3b-8bit` is the default upscaler,
`AbstractFramework/seedvr2-7b-8bit` is the larger q8 variant, and q4 variants
are available for tighter memory. The default upscale request uses
`--resolution 2x` and `--softness 0.25`; pass `--resolution <pixels>` for a
target short edge. `--scale 2x` remains accepted when `--resolution` is omitted.
Runtime `--quantize` is only needed for official/source weights.

One-shot shell commands store the output in the local asset store and print the
artifact ref followed by the local content path. Add `--open` to open the output
after generation, or `--store-dir <dir>` to select the store directory.

Text-to-image from the shell:

```bash
abstractvision t2i --provider mlx-gen --model AbstractFramework/qwen-image-2512-4bit "a studio product photo of a white ceramic mug with the AbstractFramework logo" --steps 20 --guidance-scale 1.0 --open
abstractvision t2i --provider mlx-gen --model prism-ml/bonsai-image-ternary-4B-mlx-2bit "a bonsai tree in a quiet ceramic studio" --steps 4 --guidance-scale 1.0 --open
```

Image-to-image/edit from the shell:

```bash
abstractvision i2i --provider mlx-gen --model AbstractFramework/qwen-image-edit-2511-4bit --image ./input.png "replace the background with a clean white studio setup" --steps 20 --guidance-scale 2.5 --strength 0.75 --open
abstractvision i2i --provider mlx-gen --model briaai/Fibo-Edit --image ./input.png "remove the background and keep the object edges clean" --steps 20 --guidance-scale 4.0 --open
```

Masked edit from the shell:

```bash
abstractvision i2i --provider mlx-gen --model AbstractFramework/qwen-image-edit-2511-8bit --image ./input.png --mask ./mask.png "replace only the masked region with a brushed steel panel" --steps 20 --guidance-scale 4.0 --open
```

Image upscaling from the shell:

```bash
abstractvision upscale --provider mlx-gen --model AbstractFramework/seedvr2-3b-8bit --image ./input.png --resolution 2x --softness 0.25 --open
```

Text-to-video and first-frame image-to-video from the shell:

```bash
abstractvision t2v --provider mlx-gen --model AbstractFramework/wan2.2-t2v-a14b-diffusers-8bit "a red fox walking through a snowy forest, cinematic" --width 480 --height 240 --frames 41 --fps 10 --steps 20 --guidance-scale 4.0 --guidance-2 3.0 --open
abstractvision i2v --provider mlx-gen --model AbstractFramework/wan2.2-i2v-a14b-diffusers-8bit --image ./first-frame.png "slow camera push-in" --width 480 --height 240 --frames 41 --fps 10 --steps 20 --guidance-scale 3.5 --guidance-2 3.5 --open
```

Wan 2.2 A14B uses 16px width/height multiples; `480x240` is valid for low-cost
local checks, while larger native sizes are more appropriate for quality review.
Leave out `--width/--height/--frames/--fps/--steps` to use each model's default
(832x480 for every Wan model; 121 frames at 24 fps for TI2V-5B, 81 frames at
16 fps for A14B). The measured memory per size is in
[docs/faq.md](faq.md#how-much-memory-does-wan-video-need).
`--control-image` on `t2i` runs on MLX-Gen's `AbstractFramework/qwen-image-8bit`
only; every other model and backend refuses it. For masked edits, use the validated Qwen edit route
`AbstractFramework/qwen-image-edit-2511-8bit` (or FIBO Edit, FLUX.2 klein, Z-Image Turbo) and pass
`--mask`.

Shared LoRA adapters:

```bash
abstractvision t2i \
  --provider mlx-gen \
  --model AbstractFramework/qwen-image-2512-8bit \
  --lora prithivMLmods/Qwen-Image-2512-Pixel-Art-LoRA:Qwen-Image-2512-Master-Pixel-Art-LoRA.safetensors \
  --lora-scale 1.0 \
  --steps 20 \
  --guidance-scale 5.0 \
  --progress \
  "Pixel art astronaut floating above Earth"

abstractvision i2i \
  --provider mlx-gen \
  --model AbstractFramework/qwen-image-edit-2511-8bit \
  --image ./input.png \
  --lora fal/Qwen-Image-Edit-2511-Multiple-Angles-LoRA:qwen-image-edit-2511-multiple-angles-lora.safetensors \
  --lora-scale 0.9 \
  --steps 6 \
  --guidance-scale 4.0 \
  --progress \
  "Use the source subject as the same object. <sks> back view low-angle shot wide shot."

abstractvision t2v \
  --provider mlx-gen \
  --model AbstractFramework/wan2.2-ti2v-5b-diffusers-8bit \
  --lora AlekseyCalvin/HSToric_Color_Wan2.2_5B_LoRA_BySilverAgePoets:HSToric_color_Wan22_5b_LoRA.safetensors \
  --lora-scale 0.8 \
  --lora-target-role transformer \
  --width 832 \
  --height 480 \
  --frames 17 \
  --fps 16 \
  --steps 20 \
  --flow-shift 3.0 \
  --progress \
  "HST style HD film, early 1900s, autochrome, analog cinema. A horse-drawn carriage crossing a snowy town square at dusk, pedestrians in wool coats, historical street lamps glowing, gentle cinematic motion."
```

Use provider/model discovery to check the route before a long LoRA run.
Use `abstractvision catalog --provider mlx-gen` to browse downloadable models,
then `abstractvision show-model <model-id>` for the exact runtime route
contract. Use `abstractvision adapters --provider mlx-gen --model <model-id> --task <task>`
to list locally cached overlays for one route. MLX-Gen route rows surface
`supports_lora`, `lora_status`, `lora_target_roles`, and
`lora_validation_profile`.

Batch generation:

```bash
abstractvision t2i \
  --provider mlx-gen \
  --model AbstractFramework/qwen-image-2512-8bit \
  --count 2 \
  --seeds 2512,2513 \
  --lora prithivMLmods/Qwen-Image-2512-Pixel-Art-LoRA:Qwen-Image-2512-Master-Pixel-Art-LoRA.safetensors \
  --lora-scale 1.0 \
  --width 768 \
  --height 768 \
  --steps 20 \
  --guidance-scale 5.0 \
  --progress \
  "Pixel art isometric research outpost on an icy exoplanet at blue hour, tiny service drones, crisp tiles, retro RPG palette"
```

Video examples (5s MP4):

<div class="af_media_carousel" aria-label="AbstractVision text-to-video examples">
  <button class="af_media_carousel__btn af_media_carousel__btn--prev" type="button" aria-label="Previous video">‹</button>
  <div class="af_media_carousel__track" tabindex="0">
    <figure class="af_media_carousel__item">
      <video class="af_media_carousel__video" controls muted playsinline loop preload="metadata">
        <source src="../assets/videos/video-river.mp4" type="video/mp4" />
      </video>
      <figcaption class="af_media_carousel__caption"><strong>River</strong> — smooth, clean motion (5s)</figcaption>
    </figure>
    <figure class="af_media_carousel__item">
      <video class="af_media_carousel__video" controls muted playsinline loop preload="metadata">
        <source src="../assets/videos/video-space.mp4" type="video/mp4" />
      </video>
      <figcaption class="af_media_carousel__caption"><strong>Space</strong> — cinematic scene (5s)</figcaption>
    </figure>
    <figure class="af_media_carousel__item">
      <video class="af_media_carousel__video" controls muted playsinline loop preload="metadata">
        <source src="../assets/videos/t2v-example.mp4" type="video/mp4" />
      </video>
      <figcaption class="af_media_carousel__caption"><strong>T2V example</strong> — prior sample (5s)</figcaption>
    </figure>
  </div>
  <button class="af_media_carousel__btn af_media_carousel__btn--next" type="button" aria-label="Next video">›</button>
</div>

MLX-Gen image generation/edit commands accept `--progress` for step progress.
MLX-Gen upscale and video commands print denoise-step progress by default;
video events also include frame context while the video is running. Use
`--no-progress` for quiet video or upscaling scripts. A complete local example
gallery with commands and bundled outputs is available in
[MLX-Gen local examples](mlx-gen-local-examples.md).

Interactive CLI/REPL (`abstractvision cli`; `abstractvision repl` remains an
alias) uses the same backend and request normalization:

```text
/backend mlx-gen AbstractFramework/flux.2-klein-4b-4bit
/t2i "a product photo of a matte black espresso machine" --steps 4 --guidance-scale 1.0 --open

/backend mlx-gen AbstractFramework/qwen-image-edit-2511-4bit
/i2i --image ./input.png "make it watercolor" --steps 20 --guidance-scale 2.5 --open

/backend mlx-gen briaai/FIBO
/t2i "a studio product photo of a white ceramic mug with the AbstractFramework logo" --steps 50 --guidance-scale 4.0 --open

/backend mlx-gen prism-ml/bonsai-image-ternary-4B-mlx-2bit
/t2i "a bonsai tree in a quiet ceramic studio" --steps 4 --guidance-scale 1.0 --open

/backend mlx-gen AbstractFramework/wan2.2-t2v-a14b-diffusers-8bit
/t2v "a red fox walking through a snowy forest, cinematic" --width 432 --height 240 --frames 41 --fps 10 --steps 20 --guidance-scale 4.0 --guidance-2 3.0 --open
/backend mlx-gen AbstractFramework/wan2.2-i2v-a14b-diffusers-8bit
/i2v --image ./first-frame.png "slow camera push-in" --width 432 --height 240 --frames 41 --fps 10 --steps 20 --guidance-scale 3.5 --guidance-2 3.5 --open
```

Interactive `/t2v` and `/i2v` use the same default progress display; add
`--no-progress` to suppress it.

Legacy `mflux` provider names and routed ids still work as aliases, but new
configuration should use `mlx-gen`.

---

## 3) Qwen Image (Diffusers)

Qwen Image models in the registry:

- `Qwen/Qwen-Image` (older)
- `Qwen/Qwen-Image-2512` (newer)

Use the same Diffusers flow:

```text
/backend diffusers Qwen/Qwen-Image-2512 mps float16
/t2i "a poster with the word 'ABSTRACT' rendered perfectly in bold typography" --width 512 --height 512 --steps 10 --guidance-scale 2.5 --open
```

Notes:
- Qwen Image models are **large**.
- For best results, prefer the model card’s recommended sizes (e.g. 1328x1328 for 1:1). For quick tests, 512x512 is fine.
- On Apple Silicon (MPS), start with fp16 (default; best compatibility):
  - `ABSTRACTVISION_DIFFUSERS_TORCH_DTYPE=float16` (or in the REPL: `/backend diffusers Qwen/Qwen-Image-2512 mps float16`)
- If you get NaNs/black images, try fp32 (this can require **very** large peak memory during load):
  - `ABSTRACTVISION_DIFFUSERS_TORCH_DTYPE=float32` (or in the REPL: `/backend diffusers Qwen/Qwen-Image-2512 mps float32`)
- On Apple Silicon (MPS), AbstractVision upcasts the VAE to fp32 when using fp16 to avoid common “black image” issues.
- Automatic fp32 retry on all-black output is enabled by default on MPS (can increase peak memory):
  - disable with `ABSTRACTVISION_DIFFUSERS_AUTO_RETRY_FP32=0`
- In AbstractVision, `--guidance-scale` is mapped to Qwen’s `true_cfg_scale` when using Qwen pipelines (CFG). If you set `--guidance-scale` but don’t provide a `negative_prompt`, AbstractVision passes a placeholder negative prompt (`" "`) so CFG is actually enabled.

Tip: keep `guidance_scale` relatively low for some modern DiT models.

---

## 3.1) LoRA + Rapid-AIO (Diffusers)

AbstractVision can apply LoRA adapters (Diffusers adapter system) and optionally swap in a distilled “Rapid-AIO”
transformer for faster Qwen Image Edit inference.

These features follow the Diffusers download setting. The REPL is cache-only by default, so pre-download adapters or
Rapid-AIO weights separately before using repo ids here. If you intentionally want runtime downloads, set:

```bash
export ABSTRACTVISION_DIFFUSERS_ALLOW_DOWNLOAD=1
```

Tip: Qwen Image Edit pipelines often default to a ~1MP output resolution when `width`/`height` are omitted. AbstractVision
defaults to the input image size for image-to-image edits to avoid unexpected memory spikes. To request a specific output
resolution, pass `--width`/`--height` flags in the REPL (forwarded via `request.extra`) or set them in the playground
Extra JSON field.

LoRA example (REPL; prefer the shared adapter flags):

```text
/backend diffusers Qwen/Qwen-Image-Edit-2511 mps bfloat16
/i2i --image ./input.png "make it watercolor" --steps 8 --guidance-scale 1 --lora lightx2v/Qwen-Image-Edit-2511-Lightning --lora-scale 1.0 --open
```

Rapid-AIO example (distilled transformer override; Qwen Image Edit):

```text
/backend diffusers Qwen/Qwen-Image-Edit-2511 mps bfloat16
/i2i --image ./input.png "make it watercolor" --steps 4 --guidance-scale 1 --rapid_aio_repo linoyts/Qwen-Image-Edit-Rapid-AIO --open
```

---

## 4) FLUX 2 (Diffusers)

FLUX 2 models in the registry:

- `black-forest-labs/FLUX.2-klein-4B` (Apache-2.0, not gated)
- `black-forest-labs/FLUX.2-klein-9B` (non-commercial license, gated on Hugging Face)
- `black-forest-labs/FLUX.2-dev` (non-commercial license, gated on Hugging Face)

Sanity check:

```bash
python -c "import diffusers; print(diffusers.__version__)"
```

Notes:
- `FLUX.2-dev` uses Diffusers `Flux2Pipeline` and works on released Diffusers (0.36+).
- `FLUX.2-klein-4B` and `FLUX.2-klein-9B` use `Flux2KleinPipeline`, which is not available in the released Diffusers (0.36.0). It currently
  requires installing Diffusers from source (with the `diffusers-dev` extra for compatible dependency pins):
  - `pip install -U "abstractvision[diffusers-dev]"`
  - `pip install -U "git+https://github.com/huggingface/diffusers@main"`

Recommended first FLUX example (`FLUX.2-klein-4B`, not gated):

```text
/backend diffusers black-forest-labs/FLUX.2-klein-4B mps float16
/t2i "a product photo of a matte black espresso machine" --width 1024 --height 1024 --steps 4 --guidance-scale 1.0 --seed 0 --open
```

Example (`FLUX.2-klein-9B`, gated; requires Diffusers `main` and HF access):

```text
/backend diffusers black-forest-labs/FLUX.2-klein-9B mps float16
/t2i "a minimalist product photo of a matte black espresso machine, studio lighting" --width 1024 --height 1024 --steps 4 --guidance-scale 1.0 --seed 0 --open
```

Example (`FLUX.2-dev`, gated; you must pre-download it into your HF cache first):

```text
/backend diffusers black-forest-labs/FLUX.2-dev mps
/t2i "a minimalist product photo of a matte black espresso machine, studio lighting" --width 1024 --height 1024 --steps 4 --guidance-scale 1.0 --seed 0 --open
```

If you use gated models (like `FLUX.2-dev`), you typically must accept the model’s terms on Hugging Face and set `HF_TOKEN` in your environment.

---

## 4.1) FLUX.3 Image Klein

Black Forest Labs' FLUX.3 Image Klein generates images from text and edits with 1 to 10 images. Two checkpoints are
in the catalog:

| Model id | Default steps | Guidance | Negative prompt |
|---|---|---|---|
| `black-forest-labs/flux-3-image-klein` (step-distilled) | 16 | none: leave it unset (1.0 is accepted and means none) | not taken |
| `black-forest-labs/flux-3-image-klein-base` (undistilled) | 50 | 3.5 (at least 1.0; 1.0 runs without classifier-free guidance) | taken (with a guidance above 1.0) |

Both have a 5.5 B parameter transformer, the language tower of Qwen3-VL-4B as text encoder and the FLUX.2
autoencoder. Sizes are multiples of 16 pixels, 1024x1024 by default.

### Access and licence

Both repositories are gated under the FLUX Kommunity License v1.0. Accept the licence on the model page while logged
in to Hugging Face, then download with your Hugging Face token (`HF_TOKEN`, or `abstractvision download --token`). The licence allows
non-commercial use; a user or organisation under US$5M of gross annual revenue (affiliates included) may also use the
outputs commercially, and must then filter content or review outputs before release, and disclose that they were
made with AI where the law requires it. `abstractvision show-model black-forest-labs/flux-3-image-klein` prints the
catalog's summary with the licence sections it cites. The text encoder is Apache-2.0.

### Download

On Apple silicon, MLX-Gen runs the distilled model from AbstractFramework packages made from the official repository.
They are gated under the same licence: accept it on each package page while logged in.

| Package | Weights |
|---|---|
| `AbstractFramework/flux-3-image-klein-8bit` (recommended) | 8-bit transformer and text encoder, bfloat16 autoencoder |
| `AbstractFramework/flux-3-image-klein-4bit` | a mixed-width package, not a uniform 4-bit one: 6-bit transformer, 4-bit text encoder, bfloat16 autoencoder |
| `AbstractFramework/flux-3-image-klein-bf16` | bfloat16 throughout |

On Apple silicon, `abstractvision download flux3-image-klein` (or the repository id
`black-forest-labs/flux-3-image-klein`) fetches the 8-bit package. `--bits 4` and `--bits 16` fetch the other two,
as does the package id:

```bash
abstractvision show-model black-forest-labs/flux-3-image-klein
abstractvision download flux3-image-klein --dry-run
abstractvision download flux3-image-klein
abstractvision download flux3-image-klein --bits 4
abstractvision download AbstractFramework/flux-3-image-klein-bf16
```

The official repositories are the source the Diffusers backend runs, and MLX-Gen reads them too. Each has an MLX-Gen
row and a Diffusers row on the same repository, so one download serves both engines (about 20 GB per checkpoint:
transformer 11.1 GB, text encoder 8.9 GB, autoencoder 0.34 GB). The base model has no packages: it runs from its
official repository on both engines.

```bash
abstractvision download black-forest-labs/flux-3-image-klein --provider mlx-gen
abstractvision download black-forest-labs/flux-3-image-klein-base --provider mlx-gen
abstractvision download black-forest-labs/flux-3-image-klein --provider diffusers
```

`--provider diffusers` fetches the source for the Diffusers backend. Either provider fetches the transformer,
autoencoder and text-encoder folders; the single-file weights at the repository root, the quantized copies under
`variants/` and the prompt upsampler repository are not downloaded.

### Apple silicon (MLX-Gen)

MLX-Gen runs FLUX.3 from `mlx-gen>=0.41.1` (installed by `abstractvision[mlx-gen]` and `abstractvision[apple]`). Name
a package by its id: on MLX-Gen the key `flux3-image-klein` names several packages and is refused as ambiguous. Write
the caption to a file and pass it as the prompt:

```bash
abstractvision t2i --provider mlx-gen --model AbstractFramework/flux-3-image-klein-8bit --seed 7 "$(cat caption.txt)" --open
abstractvision t2i --provider mlx-gen --model AbstractFramework/flux-3-image-klein-8bit --memory-mode low --seed 7 "$(cat caption.txt)" --open
abstractvision t2i --provider mlx-gen --model AbstractFramework/flux-3-image-klein-4bit --seed 7 "$(cat caption.txt)" --open
abstractvision t2i --provider mlx-gen --model black-forest-labs/flux-3-image-klein --quantize 8 --seed 7 "$(cat caption.txt)" --open
abstractvision t2i --provider mlx-gen --model black-forest-labs/flux-3-image-klein-base --quantize 8 --steps 30 --guidance-scale 4 --negative-prompt "blurry, low contrast, washed out colors" --width 512 --height 512 --seed 7 "$(cat caption.txt)" --open
```

Edits take the source image and up to 9 reference images (`--reference-image`, repeated):

```bash
abstractvision i2i --provider mlx-gen --model AbstractFramework/flux-3-image-klein-8bit --image ./photo.png "$(cat edit_caption.txt)" --open
abstractvision i2i --provider mlx-gen --model AbstractFramework/flux-3-image-klein-8bit --image ./first.png --reference-image ./second.png "$(cat combine_caption.txt)" --open
```

- A package loads its weights as stored and refuses `--quantize`. On the official repository, `--quantize 8`
  quantizes the 16-bit weights at load; `get_capabilities().quantize_bits` lists the widths the engine accepts.
  `--quantize 4` is a 6-bit transformer with a 4-bit text encoder, the widths of the 4-bit package; the 8-bit
  weights are closer to bfloat16 (see the measurements below).
- `--memory-mode low` runs MLX-Gen's low-RAM mode: the text encoder is released before the denoising loop and the
  transformer before decoding. On text-to-image it gives the pixels of the default mode.
- An edit with one image keeps it whole (downscaled only above 4 megapixels or 4096 pixels a side), padded to the
  16-pixel grid, and the result is cropped back to its size, so the edit comes back at the size of the input. With
  several images, each is fitted under 1 megapixel and centre-cropped to the grid, and the canvas follows the first
  one. In Python, `extra={"width": ..., "height": ...}` sets another size: sides that are multiples of 16, or, for
  an edit of one image of at most 4 megapixels and 4096 pixels a side, that image's own size. Any other size is
  refused with the side that is off the grid as `field`.
- On the base model, `--guidance-scale` takes 1.0 or more (1.0 runs without classifier-free guidance; a lower value
  is refused before anything loads). The distilled model refuses `--negative-prompt` before anything loads.
- The distilled model runs 16 steps by default and is trained for 4 to 16. `--steps 8` takes about half the time:
  scored blind against 16 steps by MLX-Gen on 14 prompts at four seeds, it stays close on every dimension, with its
  largest gap on exact counts of objects. `--steps 4` is a draft setting. Peak memory is the same at every step count
  (see [FLUX.3 Image Klein Comparison](https://github.com/lpalbou/mlx-gen/blob/main/docs/flux3-comparison.md#by-step-count)).
- Give an edit another seed than the picture it edits when FLUX.3 generated that picture: with the same seed and
  size the edit starts from the same noise and comes back almost unchanged. A request without `--seed` draws a
  random one, which satisfies the rule.

Measured by MLX-Gen 0.41.0 (`mlxgen generate`, the engine this backend runs in-process) on an Apple M5 Max with 128 GB
and MLX 0.32.5, one process per run; the time is the whole process, model load included, and the memory is the peak
physical footprint of the process as `/usr/bin/time -l` reports it, in GB of 10^9 bytes. Every row runs a 114-word
scene caption, or a 70-word edit caption for the edits, at seed 101. The distilled rows run 16 steps and are the
median of three runs made back to back; the base row is a single run of a faster series (see below). The same request
repeated differs by up to 1.1 GB of peak memory. The MLX-Gen options map to AbstractVision's as `-q` to `--quantize`
and `--low-ram` to `--memory-mode low`; a package runs by its id, without `--quantize`.

| Run | Size | Wall time | Peak memory |
|---|---|---|---|
| distilled, bfloat16 package | 1024 x 1024 | 44 s | 32.6 GB |
| distilled, bfloat16 package, `--low-ram` | 1024 x 1024 | 44 s | 12.6 GB |
| distilled, 8-bit package | 1024 x 1024 | 43 s | 23.7 GB |
| distilled, 8-bit package, `--low-ram` | 1024 x 1024 | 44 s | 8.1 GB |
| distilled, 4-bit package | 1024 x 1024 | 45 s | 21.7 GB |
| distilled, 4-bit package, `--low-ram` | 1024 x 1024 | 44 s | 8.0 GB |
| distilled, bfloat16 package, edit with one 1024 x 768 reference | 1024 x 768 | 68 s | 32.2 GB |
| distilled, 8-bit package, edit with one 1024 x 768 reference | 1024 x 768 | 66 s | 23.1 GB |
| distilled, 4-bit package, edit with one 1024 x 768 reference | 1024 x 768 | 69 s | 20.4 GB |
| distilled, official repository, bfloat16 | 1024 x 1024 | 40 s | 32.6 GB |
| base, official repository, bfloat16, 50 steps, guidance 3.5 | 512 x 512 | 40 s | 27.6 GB |

In the table's distilled runs, a denoising step at 1024 x 1024 took 2.2 to 2.8 s at every width (bfloat16, 8-bit and
4-bit), and about 4 s for the edit with a 1024 x 768 reference. Speed varied from one series of runs to another: in
another series, three runs of the official repository in bfloat16 took 23 s, 23 s and 29 s for the whole process (1.1
to 1.5 s per step), and the base run of the table, made right after them, took 0.72 s per step, its two passes
included. No package was timed in that series, and what made it faster was not measured. The weight files are 18.5 GB for the bfloat16 package, 9.9 GB for the 8-bit package and 6.7 GB for
the 4-bit package (6-bit transformer, 4-bit text encoder); the autoencoder is bfloat16 in all three.

For the same prompt and seed, the 8-bit package's image is at a median PSNR of 31.9 dB from the bfloat16 image over
8 text-to-image images (lowest 21.3 dB), and the 4-bit package's at 18.8 dB (lowest 16.6 dB): with a 4-bit text
encoder the same seed can give another composition. For scale, two different seeds of the bfloat16 model on one
prompt are 11.1 to 13.0 dB apart. Each package gives the image of the official repository at the same width, pixel
for pixel (`--quantize` at load for the two quantized packages). `--memory-mode low` gives the pixels of the default
mode on text-to-image; on an edit it encodes the reference in tiles, so the result can differ slightly. MLX-Gen's
[FLUX.3 Image Klein Quantization](https://github.com/lpalbou/mlx-gen/blob/main/docs/flux3-quantization.md) page
has the detail: what each package stores, the error of each width and a blind rating.

### Other hosts (Diffusers backend)

The Diffusers backend runs FLUX.3 on a pipeline that is AbstractVision's own: prompt encoding, reference preparation,
latent layout, schedule, flow-map and classifier-free stepping, decoding and device placement are AbstractVision
code, and Diffusers and Transformers supply only the network classes (`Flux3Transformer2DModel`,
`AutoencoderKLFlux2`, `Qwen3VLForConditionalGeneration`) and the tokenizer. It needs `diffusers>=0.42.0` and
`transformers>=4.57.0`, which the install profiles do not require; the backend checks them when the model loads and
names the upgrade:

```bash
pip install -U 'diffusers>=0.42.0' 'transformers>=4.57.0'
abstractvision download black-forest-labs/flux-3-image-klein --provider diffusers
abstractvision t2i --provider diffusers --model black-forest-labs/flux-3-image-klein --seed 7 "$(cat caption.txt)" --open
abstractvision i2i --provider diffusers --model black-forest-labs/flux-3-image-klein --image ./photo.png "$(cat edit_caption.txt)" --open
```

- The transformer and text encoder run in bfloat16 on an accelerator and in float32 on the processor;
  `--diffusers-torch-dtype float32` is accepted and float16 is refused. The autoencoder always runs in float32.
- The text encoder holds only what the prompt embedding reads: 33 of the 36 language layers and no vision tower,
  about 1.3 GiB less resident than the whole Qwen3-VL-4B model. The download is the same.
- On CUDA, the memory modes are `default` and `low`. Model CPU offload (`--memory-mode low`, or the automatic
  placement when the whole model does not fit) keeps one network on the GPU at a time, so the peak is the largest
  network (the transformer, 11.1 GB in bfloat16) plus activations. FLUX.3 has no sequential CPU offload, so it lists
  no `lowest`: `--memory-mode lowest` is refused before anything loads, and `ABSTRACTVISION_MEMORY_MODE=lowest`, set
  for the whole process, runs FLUX.3 as `low`. Out of GPU memory, the error suggests a smaller size and
  `memory_mode='low'`.
- Text-to-image sizes are rounded up to a multiple of 16. An edit runs at the size asked for when both sides are
  multiples of 16, or at the source image's own size when it is the only image and at most 4 megapixels and 4096
  pixels a side (the result is cropped back to it); any other size is refused with `field="width"` or
  `field="height"` before anything loads.
- On the base model, `guidance_scale` takes 1.0 or more; a lower value is refused with `field="guidance_scale"`.
- The pipeline loads the snapshot's component folders: a configured weight `variant` is refused with
  `field="variant"`. A preload warms it with one 256 x 256 image.
- The initial noise is drawn on the processor, so a seed gives the same noise on every device.
- The pipeline was validated on Apple silicon (MPS) against the Diffusers reference pipeline with the real weights
  and the same initial noise. PSNR in float32: 91.2 dB at 512 x 512, 92.1 dB at 1024 x 1024, 93.4 dB for a
  one-reference edit, 89.3 dB for a two-reference edit; in bfloat16: 51.8, 53.3, 53.9 and 44.8 dB, and 53.3 dB for
  the base checkpoint (50 steps, guidance 3.5). It has not been run on a CUDA device.

### Captions

The model is trained on full scene captions, and a short prompt sent as typed gives generic images. Lead with the
medium and style, then the scene, the lighting and the camera, then each subject with its colours, materials and
position:

```text
Full-color outdoor photograph of a small red wooden fishing boat moored at a stone quay in the early morning, soft
overcast light, eye-level view from the quay. In the foreground, coiled ropes and a blue plastic crate sit on the wet
stones. The boat has a white cabin with a round window and a faded number painted on its bow. In the background, a row
of pale houses with grey slate roofs lines the harbour under a pale grey sky.
```

- In an edit caption, the images are named `<ref_image_0>`, `<ref_image_1>`, ... in order (the source image first).
- Layout is text in the caption: tag elements with `<id>` in the prose and follow the prose with a JSON list
  `[{"id": ..., "bbox": [top, left, bottom, right], "desc": ...}]` on a 0 to 1000 grid. There is no separate layout
  option.
- Through the AbstractCore plugin, `t2i(..., enhance_prompt=True)` has the host's language model write the caption
  from a short prompt, with the system prompt Black Forest Labs publishes for the purpose (see
  [AbstractCore integration](reference/abstractcore-integration.md#prompt-enhancement-enhance_prompt)). The CLI and
  the backends encode exactly the text they are given.

### LoRA adapters

Both engines apply plain LoRA adapters to the FLUX.3 transformer, on the distilled and the base model, for
text-to-image and for edits. They take the shared adapter options: repeated `--lora` (a local `.safetensors` file, a
Hugging Face repository id, or `repo:file.safetensors`) with `--lora-scale` in the same order, or
`lora_adapters=[LoRAAdapterSpec(...)]` in Python. Several adapters stack, each with its own scale.

```bash
abstractvision t2i --provider mlx-gen --model AbstractFramework/flux-3-image-klein-8bit --lora ./adapters/watercolor.safetensors --lora-scale 0.8 --seed 7 "$(cat caption.txt)" --open
abstractvision i2i --provider diffusers --model black-forest-labs/flux-3-image-klein --image ./photo.png --lora ./adapters/watercolor.safetensors --lora-scale 0.8 --lora ./adapters/ink-outline.safetensors --lora-scale 0.5 "$(cat edit_caption.txt)" --open
```

- **Key layouts.** Two layouts are read: Diffusers / PEFT names, such as
  `transformer.mode_blocks.image.0.attn.to_q.lora_A.weight`, and Black Forest Labs / ai-toolkit / ComfyUI names, such
  as `diffusion_model.content_mode_blocks.image.0.q_proj.lora_A.weight`, or `lora_down.weight` / `lora_up.weight`
  with an optional per-layer `.alpha`. At most one wrapper prefix (`base_model.model.model.`, `base_model.model.`,
  `lora_unet.`, `lora_transformer.`) and then one component prefix (`transformer.`, `diffusion_model.`) are removed.
  Every key must match one layer of the transformer, with a down and an up matrix of the layer's shape, in F16, BF16
  or F32.
- **Scale and alpha.** Each layer's weight changes by `scale * (alpha / rank) * up @ down`, where `scale` is the
  request's (`--lora-scale`, 1.0 by default) and `rank` is the rank of the layer's matrices. A file with per-layer
  `.alpha` tensors takes each layer's alpha from its own tensor (a layer without one uses a factor of 1) and reads
  nothing else. A file without them takes `lora_alpha` from the PEFT configuration Diffusers saves in its metadata
  (`lora_adapter_metadata`), with one rank for every layer; without `lora_alpha` the factor is 1.
- **Refused files.** A file the model cannot take as a plain LoRA is refused with
  `CapabilityNotSupportedError(field="lora_adapters")` and a message that names the file and the reason: a few-step
  adapter that brings its own output heads and schedule; a distillation extract (use the distilled model
  `flux3-image-klein` instead); LoKr and DoRA adapters; the flat kohya layout (`lora_unet_*` names: re-export with
  dotted names); an adapter for the target-timestep embedder on the base model, which has none (run it on
  `flux3-image-klein`); a PEFT configuration that sets `alpha_pattern`, `rank_pattern`, `use_rslora` or `use_dora`;
  keys that match no layer, an incomplete pair, a shape that does not fit, and F64 tensors. A refused file changes no
  weight.
- **On MLX-Gen**, the adapters go to the engine with the model, which checks them when it loads; a different adapter
  set, or a different scale, loads the model again.
- **On the Diffusers backend**, AbstractVision merges the adapters into the transformer weights with its own code
  (PEFT is not used) and reads `.safetensors` files only. When the snapshot is on disk, every file is checked before
  the pipeline loads; otherwise it is checked before any weight changes. An adapter given by repository id is read
  from the Hugging Face cache unless downloads are allowed (`ABSTRACTVISION_DIFFUSERS_ALLOW_DOWNLOAD=1`). A
  `--lora-target-role` other than `transformer` is refused. The same adapter set again does no work. A different
  set, a different scale, or a request without adapters first puts back the original weights of every layer the
  previous set changed, read again from the snapshot's transformer files, so the cost of a change grows with the
  number of layers the adapters touch.

### What FLUX.3 does not take

Each of these is refused by name before any weights load, on both engines: a guidance scale other than 1.0 or a
negative prompt on the distilled model, more than 10 images, a mask, `image_strength` (`--strength`), outpaint and
reframe. MLX-Gen also refuses, before anything loads, a width or height that is not a multiple of 16
(except an edit of one image at that image's own size), a guidance scale below 1.0 on the base model, and
`extra["scheduler"]`. The Diffusers backend rounds a text-to-image size up to a multiple of 16, refuses an edit size
off the grid that is not the source's own, and refuses a base-model guidance below 1.0 when the run starts. On the
base model, a negative prompt with guidance 1.0 has no effect (no unconditional pass runs) and is refused when the
run starts, on both engines. FLUX.3 Video and the full FLUX.3 Image model are not
part of the open release, and nothing in FLUX.3 Image Klein produces audio.

---

## 5) Stable Diffusion 3.5 (Diffusers, gated)

SD3.5 models (all gated on Hugging Face):

- `stabilityai/stable-diffusion-3.5-large-turbo`
- `stabilityai/stable-diffusion-3.5-large`
- `stabilityai/stable-diffusion-3.5-medium`

1) Accept the model terms on Hugging Face (in your browser).  
2) Export a token:

```bash
export HF_TOKEN=...   # your Hugging Face access token
```

Then in the REPL:

```text
/backend diffusers stabilityai/stable-diffusion-3.5-large-turbo mps
/t2i "a modern product photo of a watch, studio lighting" --width 1024 --height 1024 --steps 6 --guidance-scale 4 --seed 42 --open
```

Turbo models are usually best with low step counts (e.g. ~4–8).

---

## 6) GGUF diffusion models (stable-diffusion.cpp)

If you downloaded a GGUF diffusion model (like Qwen Image GGUF or FLUX.2 GGUF), Diffusers cannot load it. Use the stable-diffusion.cpp backend instead (either via pip-installed python bindings or `sd-cli`).

### 6.1 Install stable-diffusion.cpp runtime

The base `pip install abstractvision` path does not install local inference runtimes. Use one of these explicit stable-diffusion.cpp runtime choices:

```bash
pip install "abstractvision[sdcpp]"
```

This pip binding path is convenient, but it may require a native build or run **CPU-only** depending on how the wheel was built.

Alternative (external executable):

- Download `sd-cli` from: <https://github.com/leejet/stable-diffusion.cpp/releases>
- Ensure `sd-cli` is in your `PATH` (or pass a full path as the last arg to `/backend sdcpp …`).

On macOS (Apple Silicon), **`sd-cli` is the recommended path** to get **Metal** acceleration. If you see `Using CPU backend`,
install `sd-cli` and re-run in CLI mode.

### 6.2 Single-file Stable Diffusion model

This is the lowest-friction `sdcpp` shape: one model file plus an optional `sd-cli` path. Use it for Stable Diffusion
1.x/2.x/SDXL checkpoints or GGUF conversions that stable-diffusion.cpp can load as `--model`.

```bash
abstractvision cli
```

```text
/backend sdcpp /path/to/sd-v1-5.gguf /path/to/sd-cli
/t2i "a watercolor painting of a lighthouse" --width 512 --height 512 --steps 10 --open
```

If `sd-cli` is already in your `PATH`, you can omit the final `/path/to/sd-cli` argument. If it is not available,
AbstractVision falls back to `stable-diffusion-cpp-python` when that package is installed, for example through `pip install "abstractvision[sdcpp]"`.

### 6.3 Curated `sdcpp` bundles

For Qwen Image and FLUX GGUF, external users should not have to manually locate a VAE or text encoder.
Download the curated bundle once, then use the model key everywhere:

```bash
abstractvision download qwen-image --provider sdcpp
abstractvision download flux2-klein-base-4b --provider sdcpp
```

AbstractVision resolves the required side artifacts from the Hugging Face cache automatically:

- CLI one-shot: `abstractvision t2i --provider sdcpp --model flux2-klein-base-4b "..."`
- REPL: `/backend sdcpp flux2-klein-base-4b /path/to/sd-cli`
- Playground / AbstractCore plugin: set the model key and let the package resolve the cached bundle

If a required companion file is missing, the package now fails early with a precise `download ... --provider sdcpp`
hint instead of starting generation and then failing deep in the runtime.

### 6.4 Run Qwen Image with `sdcpp`

```bash
abstractvision cli
```

Then:

```text
/backend sdcpp qwen-image /path/to/sd-cli
/set width 1024
/set height 1024
/t2i "a cinematic photo of a red fox in snow" --sampling-method euler --offload-to-cpu --diffusion-fa --flow-shift 3 --open
```

Any extra `--flag` you pass (like `--sampling-method euler`) is forwarded to the backend as `extra`.
- CLI mode: forwarded to `sd-cli`
- Python bindings mode: keys are mapped to python binding kwargs when supported; unsupported keys are ignored (see [`../src/abstractvision/backends/stable_diffusion_cpp.py`](../src/abstractvision/backends/stable_diffusion_cpp.py))
- Diffusers backend: only forwards kwargs that the pipeline `__call__` accepts; unknown keys are ignored (see [`../src/abstractvision/backends/huggingface_diffusers.py`](../src/abstractvision/backends/huggingface_diffusers.py))

### 6.5 FLUX.2-klein-4B / FLUX.2-klein-base-4B (GGUF) example

The curated `sdcpp` presets now download the main GGUF plus the required companion artifacts and let you refer to the
model by key afterward.

Example:

```text
/backend sdcpp flux2-klein-base-4b /path/to/sd-cli
/t2i "a product photo of a matte black espresso machine" --steps 4 --guidance-scale 1.0 --sampling-method euler --diffusion-fa --offload-to-cpu --open
```

Advanced/manual mode is still supported if you want to wire explicit component paths yourself:

```text
/backend sdcpp /path/to/flux-2-klein-base-4b-Q8_0.gguf /path/to/vae/diffusion_pytorch_model.safetensors /path/to/Qwen3-4B-Q4_K_M.gguf /path/to/sd-cli
```

FLUX.2-dev and Qwen Image GGUF are still heavier follow-ups, but the single-file Stable Diffusion path or the curated
klein bundle above should be the first local test on a fresh machine.

---

## 7) Web UI testing (optional): Playground

This repo includes a self-contained web UI and local API server. It is owned by
AbstractVision and does not require AbstractCore. Treat it as a local/dev
testing surface; use AbstractCore/Gateway for production routing,
authentication, and browser-origin policy.

### 7.1 Start the playground

```bash
abstractvision playground --port 8091
```

Open:

- `http://127.0.0.1:8091/vision_playground.html`

In the UI:
- The API Base URL defaults to the same process that serves the page
- Each task tab has its own model selector and unload button
- Switching models in a tab unloads the previously active backend first to free memory before the replacement model is loaded
- Generate (T2I), upload an input image (I2I), or inspect video-capable backend status. The Playground is still a dev surface; prefer the shell/REPL or AbstractCore for MLX-Gen Wan video smoke tests.

For the endpoint list, see `playground/README.md`.

### 7.2 Local text→video status

The packaged local Diffusers `text_to_video` groundwork on vendor pipelines remains
experimental and is currently disabled from the normal local surfaces. The practical
local Apple Silicon video path is MLX-Gen Wan 2.2, preferably the task-specific A14B
packages when memory allows. On NVIDIA cards the Diffusers backend runs the same Wan 2.2
packages, and MiniMax-H3, on PyTorch pipelines of AbstractVision's own.

Current policy:
- use `abstractvision t2v --provider mlx-gen --model AbstractFramework/wan2.2-t2v-a14b-diffusers-8bit` and `abstractvision i2v --provider mlx-gen --model AbstractFramework/wan2.2-i2v-a14b-diffusers-8bit` for local Apple Silicon Wan A14B video;
- on an NVIDIA card, use the same commands with `--provider diffusers` (see [Wan 2.2 on the Diffusers backend](reference/backends.md#wan-22-a-pipeline-of-abstractvisions-own) and, for MiniMax-H3, memory and measured speed, [Video on NVIDIA cards](video-on-nvidia.md));
- use the OpenAI-compatible backend when video is served remotely; and
- keep Diffusers local video behind the experimental follow-up in [`docs/backlog/planned/0023_local_runtime_capability_quarantine_for_glm_mflux_and_t2v.md`](backlog/planned/0023_local_runtime_capability_quarantine_for_glm_mflux_and_t2v.md).
