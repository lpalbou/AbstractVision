"""`abstractvision download <name>` without flags selects the package 0.3.36 selected, on every host profile.

The table is data: every catalog model id, package repo id, preset key and alias for which 0.3.36 (`eea267d`), run
with no `--provider`, `--target`, `--bits` or `--allow-non-8bit`, selected one package, per host profile, recorded by
running 0.3.36's download selection with the fetch replaced by a recorder. Names for which 0.3.36 fetched a whole
repository unfiltered are not in it: those with several packages in the chosen target and none recommended
(`tencent/HunyuanVideo-1.5` and the like) stop and list them, and on Apple silicon `Qwen/Qwen-Image-2512`,
`briaai/FIBO`, `ByteDance-Seed/SeedVR2-3B` and `-7B` select their recommended package. Where several packages of one
target remain, the catalog marks the one 0.3.36 selected `recommended`.

One change since, on the cuda profile only (0.3.41, the owner's decision "first use our models when published"):
FLUX.2 [klein] 4B and Z-Image Turbo select the AbstractFramework 8-bit package the Diffusers backend runs on
NVIDIA cards, where 0.3.36 selected the GGUF (`CHANGED_ON_CUDA_IN_0_3_41`). The GGUF stays reachable with
`--target gguf` or `--provider sdcpp`, the official repository with its id and `--allow-non-8bit`.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from abstractvision import model_downloads as md  # noqa: E402

# host profile -> {name: the repository 0.3.36 selected}
SELECTED_BY_0_3_36 = {
    "apple-silicon": {
        "AbstractFramework/ernie-image-turbo-4bit": "AbstractFramework/ernie-image-turbo-4bit",
        "AbstractFramework/ernie-image-turbo-8bit": "AbstractFramework/ernie-image-turbo-8bit",
        "AbstractFramework/fibo-4bit": "AbstractFramework/fibo-4bit",
        "AbstractFramework/fibo-8bit": "AbstractFramework/fibo-8bit",
        "AbstractFramework/flux.2-klein-4b-4bit": "AbstractFramework/flux.2-klein-4b-4bit",
        "AbstractFramework/flux.2-klein-4b-8bit": "AbstractFramework/flux.2-klein-4b-8bit",
        "AbstractFramework/flux.2-klein-9b-4bit": "AbstractFramework/flux.2-klein-9b-4bit",
        "AbstractFramework/flux.2-klein-9b-8bit": "AbstractFramework/flux.2-klein-9b-8bit",
        "AbstractFramework/flux.2-klein-base-4b-4bit": "AbstractFramework/flux.2-klein-base-4b-4bit",
        "AbstractFramework/flux.2-klein-base-4b-8bit": "AbstractFramework/flux.2-klein-base-4b-8bit",
        "AbstractFramework/flux.2-klein-base-9b-4bit": "AbstractFramework/flux.2-klein-base-9b-4bit",
        "AbstractFramework/flux.2-klein-base-9b-8bit": "AbstractFramework/flux.2-klein-base-9b-8bit",
        "AbstractFramework/qwen-image-2512-4bit": "AbstractFramework/qwen-image-2512-4bit",
        "AbstractFramework/qwen-image-2512-8bit": "AbstractFramework/qwen-image-2512-8bit",
        "AbstractFramework/qwen-image-4bit": "AbstractFramework/qwen-image-4bit",
        "AbstractFramework/qwen-image-8bit": "AbstractFramework/qwen-image-8bit",
        "AbstractFramework/qwen-image-edit-2509-4bit": "AbstractFramework/qwen-image-edit-2509-4bit",
        "AbstractFramework/qwen-image-edit-2509-8bit": "AbstractFramework/qwen-image-edit-2509-8bit",
        "AbstractFramework/qwen-image-edit-2511-4bit": "AbstractFramework/qwen-image-edit-2511-4bit",
        "AbstractFramework/qwen-image-edit-2511-8bit": "AbstractFramework/qwen-image-edit-2511-8bit",
        "AbstractFramework/qwen-image-edit-4bit": "AbstractFramework/qwen-image-edit-4bit",
        "AbstractFramework/qwen-image-edit-8bit": "AbstractFramework/qwen-image-edit-8bit",
        "AbstractFramework/seedvr2-3b-4bit": "AbstractFramework/seedvr2-3b-4bit",
        "AbstractFramework/seedvr2-3b-8bit": "AbstractFramework/seedvr2-3b-8bit",
        "AbstractFramework/seedvr2-7b-4bit": "AbstractFramework/seedvr2-7b-4bit",
        "AbstractFramework/seedvr2-7b-8bit": "AbstractFramework/seedvr2-7b-8bit",
        "AbstractFramework/wan2.2-i2v-a14b-diffusers-8bit": "AbstractFramework/wan2.2-i2v-a14b-diffusers-8bit",
        "AbstractFramework/wan2.2-i2v-a14b-diffusers-bf16": "AbstractFramework/wan2.2-i2v-a14b-diffusers-bf16",
        "AbstractFramework/wan2.2-t2v-a14b-diffusers-8bit": "AbstractFramework/wan2.2-t2v-a14b-diffusers-8bit",
        "AbstractFramework/wan2.2-t2v-a14b-diffusers-bf16": "AbstractFramework/wan2.2-t2v-a14b-diffusers-bf16",
        "AbstractFramework/wan2.2-ti2v-5b-diffusers-8bit": "AbstractFramework/wan2.2-ti2v-5b-diffusers-8bit",
        "AbstractFramework/wan2.2-ti2v-5b-diffusers-bf16": "AbstractFramework/wan2.2-ti2v-5b-diffusers-bf16",
        "AbstractFramework/z-image-4bit": "AbstractFramework/z-image-4bit",
        "AbstractFramework/z-image-8bit": "AbstractFramework/z-image-8bit",
        "AbstractFramework/z-image-turbo-4bit": "AbstractFramework/z-image-turbo-4bit",
        "AbstractFramework/z-image-turbo-8bit": "AbstractFramework/z-image-turbo-8bit",
        "FLUX.1-dev-FP8": "black-forest-labs/FLUX.1-dev-FP8",
        "FLUX.2-dev": "city96/FLUX.2-dev-gguf",
        "FLUX.2-dev-gguf": "city96/FLUX.2-dev-gguf",
        "FLUX.2-klein-9b-kv-fp8": "black-forest-labs/FLUX.2-klein-9b-kv-fp8",
        "FLUX.2-klein-base-4b-fp8": "black-forest-labs/FLUX.2-klein-base-4b-fp8",
        "FLUX.2-klein-base-9b-fp8": "black-forest-labs/FLUX.2-klein-base-9b-fp8",
        "Green-Sky/SD-Turbo-GGUF": "Green-Sky/SD-Turbo-GGUF",
        "HiDream-ai/HiDream-O1-Image": "HiDream-ai/HiDream-O1-Image",
        "OlegSkutte/sdxl-turbo-GGUF": "OlegSkutte/sdxl-turbo-GGUF",
        "Qwen-Image-2512-GGUF": "unsloth/Qwen-Image-2512-GGUF",
        "Qwen-Image-Edit-2509-GGUF": "unsloth/Qwen-Image-Edit-2509-GGUF",
        "Qwen-Image-Edit-GGUF": "unsloth/Qwen-Image-Edit-GGUF",
        "Qwen-Image-GGUF": "unsloth/Qwen-Image-GGUF",
        "SD-Turbo-GGUF": "Green-Sky/SD-Turbo-GGUF",
        "SeedVR2-3B": "AbstractFramework/seedvr2-3b-8bit",
        "SeedVR2-7B": "AbstractFramework/seedvr2-7b-8bit",
        "Z-Image-GGUF": "unsloth/Z-Image-GGUF",
        "black-forest-labs/FLUX.1-dev-FP8": "black-forest-labs/FLUX.1-dev-FP8",
        "black-forest-labs/FLUX.2-dev": "city96/FLUX.2-dev-gguf",
        "black-forest-labs/FLUX.2-klein-4b-fp8": "black-forest-labs/FLUX.2-klein-4b-fp8",
        "black-forest-labs/FLUX.2-klein-9b-fp8": "black-forest-labs/FLUX.2-klein-9b-fp8",
        "black-forest-labs/FLUX.2-klein-9b-kv-fp8": "black-forest-labs/FLUX.2-klein-9b-kv-fp8",
        "black-forest-labs/FLUX.2-klein-base-4b-fp8": "black-forest-labs/FLUX.2-klein-base-4b-fp8",
        "black-forest-labs/FLUX.2-klein-base-9b-fp8": "black-forest-labs/FLUX.2-klein-base-9b-fp8",
        "bonsai-image-ternary": "prism-ml/bonsai-image-ternary-4B-mlx-2bit",
        "bonsai-image-ternary-4B-mlx-2bit": "prism-ml/bonsai-image-ternary-4B-mlx-2bit",
        "city96/FLUX.2-dev-gguf": "city96/FLUX.2-dev-gguf",
        "ernie-image-turbo-4bit": "AbstractFramework/ernie-image-turbo-4bit",
        "ernie-image-turbo-8bit": "AbstractFramework/ernie-image-turbo-8bit",
        "fibo-4bit": "AbstractFramework/fibo-4bit",
        "fibo-8bit": "AbstractFramework/fibo-8bit",
        "flux-klein-4b": "AbstractFramework/flux.2-klein-4b-4bit",
        "flux-klein-9b": "AbstractFramework/flux.2-klein-9b-4bit",
        "flux-klein-base-4b": "AbstractFramework/flux.2-klein-base-4b-4bit",
        "flux-klein-base-9b": "AbstractFramework/flux.2-klein-base-9b-4bit",
        "flux.2-dev": "city96/FLUX.2-dev-gguf",
        "flux2-dev": "city96/FLUX.2-dev-gguf",
        "flux4b": "AbstractFramework/flux.2-klein-4b-4bit",
        "flux9b": "AbstractFramework/flux.2-klein-9b-4bit",
        "fluxbase4b": "AbstractFramework/flux.2-klein-base-4b-4bit",
        "fluxbase9b": "AbstractFramework/flux.2-klein-base-9b-4bit",
        "hidream-o1-image": "HiDream-ai/HiDream-O1-Image",
        "hunyuanimage-3.0": "tencent/HunyuanImage-3.0",
        "hunyuanimage-3.0-instruct": "tencent/HunyuanImage-3.0-Instruct",
        "hunyuanimage-3.0-instruct-distil": "tencent/HunyuanImage-3.0-Instruct-Distil",
        "klein-4b": "AbstractFramework/flux.2-klein-4b-4bit",
        "klein-9b": "AbstractFramework/flux.2-klein-9b-4bit",
        "klein-base-4b": "AbstractFramework/flux.2-klein-base-4b-4bit",
        "klein-base-9b": "AbstractFramework/flux.2-klein-base-9b-4bit",
        "klein4b": "AbstractFramework/flux.2-klein-4b-4bit",
        "klein9b": "AbstractFramework/flux.2-klein-9b-4bit",
        "kleinbase4b": "AbstractFramework/flux.2-klein-base-4b-4bit",
        "kleinbase9b": "AbstractFramework/flux.2-klein-base-9b-4bit",
        "leejet/FLUX.2-klein-4B-GGUF": "leejet/FLUX.2-klein-4B-GGUF",
        "leejet/FLUX.2-klein-9B-GGUF": "leejet/FLUX.2-klein-9B-GGUF",
        "leejet/FLUX.2-klein-base-4B-GGUF": "leejet/FLUX.2-klein-base-4B-GGUF",
        "leejet/FLUX.2-klein-base-9B-GGUF": "leejet/FLUX.2-klein-base-9B-GGUF",
        "prism-ml/bonsai-image-ternary-4B-mlx-2bit": "prism-ml/bonsai-image-ternary-4B-mlx-2bit",
        "qwen-image-2512-4bit": "AbstractFramework/qwen-image-2512-4bit",
        "qwen-image-4bit": "AbstractFramework/qwen-image-4bit",
        "qwen-image-base": "AbstractFramework/qwen-image-4bit",
        "qwen-image-edit-2511-gguf": "unsloth/Qwen-Image-Edit-2511-GGUF",
        "qwen-image-edit-2511-gguf-q8_0": "unsloth/Qwen-Image-Edit-2511-GGUF",
        "qwen-image-edit-base": "AbstractFramework/qwen-image-edit-4bit",
        "qwen-image-edit-legacy": "AbstractFramework/qwen-image-edit-4bit",
        "qwen-image-legacy": "AbstractFramework/qwen-image-4bit",
        "sd-turbo": "Green-Sky/SD-Turbo-GGUF",
        "sdxl-turbo": "OlegSkutte/sdxl-turbo-GGUF",
        "sdxl-turbo-GGUF": "OlegSkutte/sdxl-turbo-GGUF",
        "seedvr2": "AbstractFramework/seedvr2-3b-8bit",
        "seedvr2-3b": "AbstractFramework/seedvr2-3b-8bit",
        "seedvr2-3b-4bit": "AbstractFramework/seedvr2-3b-4bit",
        "seedvr2-3b-8bit": "AbstractFramework/seedvr2-3b-8bit",
        "seedvr2-7b": "AbstractFramework/seedvr2-7b-8bit",
        "seedvr2-7b-4bit": "AbstractFramework/seedvr2-7b-4bit",
        "seedvr2-7b-8bit": "AbstractFramework/seedvr2-7b-8bit",
        "stabilityai/sd-turbo": "Green-Sky/SD-Turbo-GGUF",
        "stabilityai/sdxl-turbo": "OlegSkutte/sdxl-turbo-GGUF",
        "tencent/HunyuanImage-3.0": "tencent/HunyuanImage-3.0",
        "tencent/HunyuanImage-3.0-Instruct": "tencent/HunyuanImage-3.0-Instruct",
        "tencent/HunyuanImage-3.0-Instruct-Distil": "tencent/HunyuanImage-3.0-Instruct-Distil",
        "tongyi-z-image": "AbstractFramework/z-image-4bit",
        "tongyi-z-image-turbo": "AbstractFramework/z-image-turbo-4bit",
        "unsloth/Qwen-Image-2512-GGUF": "unsloth/Qwen-Image-2512-GGUF",
        "unsloth/Qwen-Image-Edit-2509-GGUF": "unsloth/Qwen-Image-Edit-2509-GGUF",
        "unsloth/Qwen-Image-Edit-2511-GGUF": "unsloth/Qwen-Image-Edit-2511-GGUF",
        "unsloth/Qwen-Image-Edit-GGUF": "unsloth/Qwen-Image-Edit-GGUF",
        "unsloth/Qwen-Image-GGUF": "unsloth/Qwen-Image-GGUF",
        "unsloth/Z-Image-GGUF": "unsloth/Z-Image-GGUF",
        "unsloth/Z-Image-Turbo-GGUF": "unsloth/Z-Image-Turbo-GGUF",
        "wan2.2-i2v-a14b-diffusers-8bit": "AbstractFramework/wan2.2-i2v-a14b-diffusers-8bit",
        "wan2.2-i2v-a14b-diffusers-bf16": "AbstractFramework/wan2.2-i2v-a14b-diffusers-bf16",
        "wan2.2-t2v-a14b-diffusers-8bit": "AbstractFramework/wan2.2-t2v-a14b-diffusers-8bit",
        "wan2.2-t2v-a14b-diffusers-bf16": "AbstractFramework/wan2.2-t2v-a14b-diffusers-bf16",
        "wan2.2-ti2v-5b-diffusers-8bit": "AbstractFramework/wan2.2-ti2v-5b-diffusers-8bit",
        "wan2.2-ti2v-5b-diffusers-bf16": "AbstractFramework/wan2.2-ti2v-5b-diffusers-bf16",
        "zimage": "AbstractFramework/z-image-4bit",
        "zimage-turbo": "AbstractFramework/z-image-turbo-4bit",
    },
    "cpu": {
        "AbstractFramework/ernie-image-turbo-4bit": "AbstractFramework/ernie-image-turbo-4bit",
        "AbstractFramework/ernie-image-turbo-8bit": "AbstractFramework/ernie-image-turbo-8bit",
        "AbstractFramework/fibo-4bit": "AbstractFramework/fibo-4bit",
        "AbstractFramework/fibo-8bit": "AbstractFramework/fibo-8bit",
        "AbstractFramework/flux.2-klein-4b-4bit": "AbstractFramework/flux.2-klein-4b-4bit",
        "AbstractFramework/flux.2-klein-4b-8bit": "AbstractFramework/flux.2-klein-4b-8bit",
        "AbstractFramework/flux.2-klein-9b-4bit": "AbstractFramework/flux.2-klein-9b-4bit",
        "AbstractFramework/flux.2-klein-9b-8bit": "AbstractFramework/flux.2-klein-9b-8bit",
        "AbstractFramework/flux.2-klein-base-4b-4bit": "AbstractFramework/flux.2-klein-base-4b-4bit",
        "AbstractFramework/flux.2-klein-base-4b-8bit": "AbstractFramework/flux.2-klein-base-4b-8bit",
        "AbstractFramework/flux.2-klein-base-9b-4bit": "AbstractFramework/flux.2-klein-base-9b-4bit",
        "AbstractFramework/flux.2-klein-base-9b-8bit": "AbstractFramework/flux.2-klein-base-9b-8bit",
        "AbstractFramework/qwen-image-2512-4bit": "AbstractFramework/qwen-image-2512-4bit",
        "AbstractFramework/qwen-image-2512-8bit": "AbstractFramework/qwen-image-2512-8bit",
        "AbstractFramework/qwen-image-4bit": "AbstractFramework/qwen-image-4bit",
        "AbstractFramework/qwen-image-8bit": "AbstractFramework/qwen-image-8bit",
        "AbstractFramework/qwen-image-edit-2509-4bit": "AbstractFramework/qwen-image-edit-2509-4bit",
        "AbstractFramework/qwen-image-edit-2509-8bit": "AbstractFramework/qwen-image-edit-2509-8bit",
        "AbstractFramework/qwen-image-edit-2511-4bit": "AbstractFramework/qwen-image-edit-2511-4bit",
        "AbstractFramework/qwen-image-edit-2511-8bit": "AbstractFramework/qwen-image-edit-2511-8bit",
        "AbstractFramework/qwen-image-edit-4bit": "AbstractFramework/qwen-image-edit-4bit",
        "AbstractFramework/qwen-image-edit-8bit": "AbstractFramework/qwen-image-edit-8bit",
        "AbstractFramework/seedvr2-3b-4bit": "AbstractFramework/seedvr2-3b-4bit",
        "AbstractFramework/seedvr2-3b-8bit": "AbstractFramework/seedvr2-3b-8bit",
        "AbstractFramework/seedvr2-7b-4bit": "AbstractFramework/seedvr2-7b-4bit",
        "AbstractFramework/seedvr2-7b-8bit": "AbstractFramework/seedvr2-7b-8bit",
        "AbstractFramework/wan2.2-i2v-a14b-diffusers-8bit": "AbstractFramework/wan2.2-i2v-a14b-diffusers-8bit",
        "AbstractFramework/wan2.2-t2v-a14b-diffusers-8bit": "AbstractFramework/wan2.2-t2v-a14b-diffusers-8bit",
        "AbstractFramework/wan2.2-ti2v-5b-diffusers-8bit": "AbstractFramework/wan2.2-ti2v-5b-diffusers-8bit",
        "AbstractFramework/z-image-4bit": "AbstractFramework/z-image-4bit",
        "AbstractFramework/z-image-8bit": "AbstractFramework/z-image-8bit",
        "AbstractFramework/z-image-turbo-4bit": "AbstractFramework/z-image-turbo-4bit",
        "AbstractFramework/z-image-turbo-8bit": "AbstractFramework/z-image-turbo-8bit",
        "ByteDance-Seed/SeedVR2-3B": "AbstractFramework/seedvr2-3b-8bit",
        "ByteDance-Seed/SeedVR2-7B": "AbstractFramework/seedvr2-7b-8bit",
        "FLUX.1-dev-FP8": "black-forest-labs/FLUX.1-dev-FP8",
        "FLUX.2-dev": "city96/FLUX.2-dev-gguf",
        "FLUX.2-dev-gguf": "city96/FLUX.2-dev-gguf",
        "FLUX.2-klein-9b-kv-fp8": "black-forest-labs/FLUX.2-klein-9b-kv-fp8",
        "FLUX.2-klein-base-4B": "leejet/FLUX.2-klein-base-4B-GGUF",
        "FLUX.2-klein-base-4b-fp8": "black-forest-labs/FLUX.2-klein-base-4b-fp8",
        "FLUX.2-klein-base-9B": "leejet/FLUX.2-klein-base-9B-GGUF",
        "FLUX.2-klein-base-9b-fp8": "black-forest-labs/FLUX.2-klein-base-9b-fp8",
        "Green-Sky/SD-Turbo-GGUF": "Green-Sky/SD-Turbo-GGUF",
        "HiDream-ai/HiDream-O1-Image": "HiDream-ai/HiDream-O1-Image",
        "OlegSkutte/sdxl-turbo-GGUF": "OlegSkutte/sdxl-turbo-GGUF",
        "Qwen-Image-2512": "unsloth/Qwen-Image-2512-GGUF",
        "Qwen-Image-2512-GGUF": "unsloth/Qwen-Image-2512-GGUF",
        "Qwen-Image-Edit-2509-GGUF": "unsloth/Qwen-Image-Edit-2509-GGUF",
        "Qwen-Image-Edit-GGUF": "unsloth/Qwen-Image-Edit-GGUF",
        "Qwen-Image-GGUF": "unsloth/Qwen-Image-GGUF",
        "Qwen/Qwen-Image": "unsloth/Qwen-Image-GGUF",
        "Qwen/Qwen-Image-2512": "unsloth/Qwen-Image-2512-GGUF",
        "Qwen/Qwen-Image-Edit": "unsloth/Qwen-Image-Edit-GGUF",
        "Qwen/Qwen-Image-Edit-2509": "unsloth/Qwen-Image-Edit-2509-GGUF",
        "Qwen/Qwen-Image-Edit-2511": "unsloth/Qwen-Image-Edit-2511-GGUF",
        "SD-Turbo-GGUF": "Green-Sky/SD-Turbo-GGUF",
        "SeedVR2-3B": "AbstractFramework/seedvr2-3b-8bit",
        "SeedVR2-7B": "AbstractFramework/seedvr2-7b-8bit",
        "Tongyi-MAI/Z-Image": "unsloth/Z-Image-GGUF",
        "Tongyi-MAI/Z-Image-Turbo": "unsloth/Z-Image-Turbo-GGUF",
        "Z-Image-GGUF": "unsloth/Z-Image-GGUF",
        "black-forest-labs/FLUX.1-dev-FP8": "black-forest-labs/FLUX.1-dev-FP8",
        "black-forest-labs/FLUX.2-dev": "city96/FLUX.2-dev-gguf",
        "black-forest-labs/FLUX.2-klein-4B": "leejet/FLUX.2-klein-4B-GGUF",
        "black-forest-labs/FLUX.2-klein-4b-fp8": "black-forest-labs/FLUX.2-klein-4b-fp8",
        "black-forest-labs/FLUX.2-klein-9B": "leejet/FLUX.2-klein-9B-GGUF",
        "black-forest-labs/FLUX.2-klein-9b-fp8": "black-forest-labs/FLUX.2-klein-9b-fp8",
        "black-forest-labs/FLUX.2-klein-9b-kv-fp8": "black-forest-labs/FLUX.2-klein-9b-kv-fp8",
        "black-forest-labs/FLUX.2-klein-base-4B": "leejet/FLUX.2-klein-base-4B-GGUF",
        "black-forest-labs/FLUX.2-klein-base-4b-fp8": "black-forest-labs/FLUX.2-klein-base-4b-fp8",
        "black-forest-labs/FLUX.2-klein-base-9B": "leejet/FLUX.2-klein-base-9B-GGUF",
        "black-forest-labs/FLUX.2-klein-base-9b-fp8": "black-forest-labs/FLUX.2-klein-base-9b-fp8",
        "bonsai-image-ternary": "prism-ml/bonsai-image-ternary-4B-mlx-2bit",
        "bonsai-image-ternary-4B-mlx-2bit": "prism-ml/bonsai-image-ternary-4B-mlx-2bit",
        "briaai/FIBO": "AbstractFramework/fibo-4bit",
        "city96/FLUX.2-dev-gguf": "city96/FLUX.2-dev-gguf",
        "ernie-image-turbo-4bit": "AbstractFramework/ernie-image-turbo-4bit",
        "ernie-image-turbo-8bit": "AbstractFramework/ernie-image-turbo-8bit",
        "fibo": "AbstractFramework/fibo-4bit",
        "fibo-4bit": "AbstractFramework/fibo-4bit",
        "fibo-8bit": "AbstractFramework/fibo-8bit",
        "flux-klein-4b": "leejet/FLUX.2-klein-4B-GGUF",
        "flux-klein-9b": "leejet/FLUX.2-klein-9B-GGUF",
        "flux-klein-base-4b": "leejet/FLUX.2-klein-base-4B-GGUF",
        "flux-klein-base-9b": "leejet/FLUX.2-klein-base-9B-GGUF",
        "flux.2-dev": "city96/FLUX.2-dev-gguf",
        "flux2-dev": "city96/FLUX.2-dev-gguf",
        "flux2-klein-4b": "leejet/FLUX.2-klein-4B-GGUF",
        "flux2-klein-9b": "leejet/FLUX.2-klein-9B-GGUF",
        "flux2-klein-base-4b": "leejet/FLUX.2-klein-base-4B-GGUF",
        "flux2-klein-base-9b": "leejet/FLUX.2-klein-base-9B-GGUF",
        "flux4b": "leejet/FLUX.2-klein-4B-GGUF",
        "flux9b": "leejet/FLUX.2-klein-9B-GGUF",
        "fluxbase4b": "leejet/FLUX.2-klein-base-4B-GGUF",
        "fluxbase9b": "leejet/FLUX.2-klein-base-9B-GGUF",
        "hidream-o1-image": "HiDream-ai/HiDream-O1-Image",
        "hunyuanimage-3.0": "tencent/HunyuanImage-3.0",
        "hunyuanimage-3.0-instruct": "tencent/HunyuanImage-3.0-Instruct",
        "hunyuanimage-3.0-instruct-distil": "tencent/HunyuanImage-3.0-Instruct-Distil",
        "klein-4b": "leejet/FLUX.2-klein-4B-GGUF",
        "klein-9b": "leejet/FLUX.2-klein-9B-GGUF",
        "klein-base-4b": "leejet/FLUX.2-klein-base-4B-GGUF",
        "klein-base-9b": "leejet/FLUX.2-klein-base-9B-GGUF",
        "klein4b": "leejet/FLUX.2-klein-4B-GGUF",
        "klein9b": "leejet/FLUX.2-klein-9B-GGUF",
        "kleinbase4b": "leejet/FLUX.2-klein-base-4B-GGUF",
        "kleinbase9b": "leejet/FLUX.2-klein-base-9B-GGUF",
        "leejet/FLUX.2-klein-4B-GGUF": "leejet/FLUX.2-klein-4B-GGUF",
        "leejet/FLUX.2-klein-9B-GGUF": "leejet/FLUX.2-klein-9B-GGUF",
        "leejet/FLUX.2-klein-base-4B-GGUF": "leejet/FLUX.2-klein-base-4B-GGUF",
        "leejet/FLUX.2-klein-base-9B-GGUF": "leejet/FLUX.2-klein-base-9B-GGUF",
        "prism-ml/bonsai-image-ternary-4B-mlx-2bit": "prism-ml/bonsai-image-ternary-4B-mlx-2bit",
        "qwen-image": "unsloth/Qwen-Image-2512-GGUF",
        "qwen-image-2512": "unsloth/Qwen-Image-2512-GGUF",
        "qwen-image-2512-4bit": "AbstractFramework/qwen-image-2512-4bit",
        "qwen-image-4bit": "AbstractFramework/qwen-image-2512-4bit",
        "qwen-image-base": "AbstractFramework/qwen-image-4bit",
        "qwen-image-edit": "unsloth/Qwen-Image-Edit-GGUF",
        "qwen-image-edit-2509": "unsloth/Qwen-Image-Edit-2509-GGUF",
        "qwen-image-edit-2511": "unsloth/Qwen-Image-Edit-2511-GGUF",
        "qwen-image-edit-2511-gguf": "unsloth/Qwen-Image-Edit-2511-GGUF",
        "qwen-image-edit-2511-gguf-q8_0": "unsloth/Qwen-Image-Edit-2511-GGUF",
        "qwen-image-edit-base": "AbstractFramework/qwen-image-edit-4bit",
        "qwen-image-edit-legacy": "AbstractFramework/qwen-image-edit-4bit",
        "sd-turbo": "Green-Sky/SD-Turbo-GGUF",
        "sdxl-turbo": "OlegSkutte/sdxl-turbo-GGUF",
        "sdxl-turbo-GGUF": "OlegSkutte/sdxl-turbo-GGUF",
        "seedvr2": "AbstractFramework/seedvr2-3b-8bit",
        "seedvr2-3b": "AbstractFramework/seedvr2-3b-8bit",
        "seedvr2-3b-4bit": "AbstractFramework/seedvr2-3b-4bit",
        "seedvr2-3b-8bit": "AbstractFramework/seedvr2-3b-8bit",
        "seedvr2-7b": "AbstractFramework/seedvr2-7b-8bit",
        "seedvr2-7b-4bit": "AbstractFramework/seedvr2-7b-4bit",
        "seedvr2-7b-8bit": "AbstractFramework/seedvr2-7b-8bit",
        "stabilityai/sd-turbo": "Green-Sky/SD-Turbo-GGUF",
        "stabilityai/sdxl-turbo": "OlegSkutte/sdxl-turbo-GGUF",
        "tencent/HunyuanImage-3.0": "tencent/HunyuanImage-3.0",
        "tencent/HunyuanImage-3.0-Instruct": "tencent/HunyuanImage-3.0-Instruct",
        "tencent/HunyuanImage-3.0-Instruct-Distil": "tencent/HunyuanImage-3.0-Instruct-Distil",
        "tongyi-z-image": "AbstractFramework/z-image-4bit",
        "tongyi-z-image-turbo": "unsloth/Z-Image-Turbo-GGUF",
        "unsloth/Qwen-Image-2512-GGUF": "unsloth/Qwen-Image-2512-GGUF",
        "unsloth/Qwen-Image-Edit-2509-GGUF": "unsloth/Qwen-Image-Edit-2509-GGUF",
        "unsloth/Qwen-Image-Edit-2511-GGUF": "unsloth/Qwen-Image-Edit-2511-GGUF",
        "unsloth/Qwen-Image-Edit-GGUF": "unsloth/Qwen-Image-Edit-GGUF",
        "unsloth/Qwen-Image-GGUF": "unsloth/Qwen-Image-GGUF",
        "unsloth/Z-Image-GGUF": "unsloth/Z-Image-GGUF",
        "unsloth/Z-Image-Turbo-GGUF": "unsloth/Z-Image-Turbo-GGUF",
        "wan2.2-i2v-a14b-diffusers-8bit": "AbstractFramework/wan2.2-i2v-a14b-diffusers-8bit",
        "wan2.2-t2v-a14b-diffusers-8bit": "AbstractFramework/wan2.2-t2v-a14b-diffusers-8bit",
        "wan2.2-ti2v-5b-diffusers-8bit": "AbstractFramework/wan2.2-ti2v-5b-diffusers-8bit",
        "z-image": "unsloth/Z-Image-GGUF",
        "z-image-turbo": "unsloth/Z-Image-Turbo-GGUF",
        "zimage": "AbstractFramework/z-image-4bit",
        "zimage-turbo": "unsloth/Z-Image-Turbo-GGUF",
    },
    "cuda": {
        "AbstractFramework/ernie-image-turbo-4bit": "AbstractFramework/ernie-image-turbo-4bit",
        "AbstractFramework/ernie-image-turbo-8bit": "AbstractFramework/ernie-image-turbo-8bit",
        "AbstractFramework/fibo-4bit": "AbstractFramework/fibo-4bit",
        "AbstractFramework/fibo-8bit": "AbstractFramework/fibo-8bit",
        "AbstractFramework/flux.2-klein-4b-4bit": "AbstractFramework/flux.2-klein-4b-4bit",
        "AbstractFramework/flux.2-klein-4b-8bit": "AbstractFramework/flux.2-klein-4b-8bit",
        "AbstractFramework/flux.2-klein-9b-4bit": "AbstractFramework/flux.2-klein-9b-4bit",
        "AbstractFramework/flux.2-klein-9b-8bit": "AbstractFramework/flux.2-klein-9b-8bit",
        "AbstractFramework/flux.2-klein-base-4b-4bit": "AbstractFramework/flux.2-klein-base-4b-4bit",
        "AbstractFramework/flux.2-klein-base-4b-8bit": "AbstractFramework/flux.2-klein-base-4b-8bit",
        "AbstractFramework/flux.2-klein-base-9b-4bit": "AbstractFramework/flux.2-klein-base-9b-4bit",
        "AbstractFramework/flux.2-klein-base-9b-8bit": "AbstractFramework/flux.2-klein-base-9b-8bit",
        "AbstractFramework/qwen-image-2512-4bit": "AbstractFramework/qwen-image-2512-4bit",
        "AbstractFramework/qwen-image-2512-8bit": "AbstractFramework/qwen-image-2512-8bit",
        "AbstractFramework/qwen-image-4bit": "AbstractFramework/qwen-image-4bit",
        "AbstractFramework/qwen-image-8bit": "AbstractFramework/qwen-image-8bit",
        "AbstractFramework/qwen-image-edit-2509-4bit": "AbstractFramework/qwen-image-edit-2509-4bit",
        "AbstractFramework/qwen-image-edit-2509-8bit": "AbstractFramework/qwen-image-edit-2509-8bit",
        "AbstractFramework/qwen-image-edit-2511-4bit": "AbstractFramework/qwen-image-edit-2511-4bit",
        "AbstractFramework/qwen-image-edit-2511-8bit": "AbstractFramework/qwen-image-edit-2511-8bit",
        "AbstractFramework/qwen-image-edit-4bit": "AbstractFramework/qwen-image-edit-4bit",
        "AbstractFramework/qwen-image-edit-8bit": "AbstractFramework/qwen-image-edit-8bit",
        "AbstractFramework/seedvr2-3b-4bit": "AbstractFramework/seedvr2-3b-4bit",
        "AbstractFramework/seedvr2-3b-8bit": "AbstractFramework/seedvr2-3b-8bit",
        "AbstractFramework/seedvr2-7b-4bit": "AbstractFramework/seedvr2-7b-4bit",
        "AbstractFramework/seedvr2-7b-8bit": "AbstractFramework/seedvr2-7b-8bit",
        "AbstractFramework/wan2.2-i2v-a14b-diffusers-8bit": "AbstractFramework/wan2.2-i2v-a14b-diffusers-8bit",
        "AbstractFramework/wan2.2-t2v-a14b-diffusers-8bit": "AbstractFramework/wan2.2-t2v-a14b-diffusers-8bit",
        "AbstractFramework/wan2.2-ti2v-5b-diffusers-8bit": "AbstractFramework/wan2.2-ti2v-5b-diffusers-8bit",
        "AbstractFramework/z-image-4bit": "AbstractFramework/z-image-4bit",
        "AbstractFramework/z-image-8bit": "AbstractFramework/z-image-8bit",
        "AbstractFramework/z-image-turbo-4bit": "AbstractFramework/z-image-turbo-4bit",
        "AbstractFramework/z-image-turbo-8bit": "AbstractFramework/z-image-turbo-8bit",
        "ByteDance-Seed/SeedVR2-3B": "AbstractFramework/seedvr2-3b-8bit",
        "ByteDance-Seed/SeedVR2-7B": "AbstractFramework/seedvr2-7b-8bit",
        "FLUX.1-dev-FP8": "black-forest-labs/FLUX.1-dev-FP8",
        "FLUX.2-dev": "city96/FLUX.2-dev-gguf",
        "FLUX.2-dev-gguf": "city96/FLUX.2-dev-gguf",
        "FLUX.2-klein-9b-kv-fp8": "black-forest-labs/FLUX.2-klein-9b-kv-fp8",
        "FLUX.2-klein-base-4B": "AbstractFramework/flux.2-klein-base-4b-8bit",  # 0.3.42; 0.3.36: the GGUF
        "FLUX.2-klein-base-4b-fp8": "black-forest-labs/FLUX.2-klein-base-4b-fp8",
        "FLUX.2-klein-base-9B": "AbstractFramework/flux.2-klein-base-9b-8bit",  # 0.3.42; 0.3.36: the GGUF
        "FLUX.2-klein-base-9b-fp8": "black-forest-labs/FLUX.2-klein-base-9b-fp8",
        "Green-Sky/SD-Turbo-GGUF": "Green-Sky/SD-Turbo-GGUF",
        "HiDream-ai/HiDream-O1-Image": "HiDream-ai/HiDream-O1-Image",
        "OlegSkutte/sdxl-turbo-GGUF": "OlegSkutte/sdxl-turbo-GGUF",
        "Qwen-Image-2512": "unsloth/Qwen-Image-2512-GGUF",
        "Qwen-Image-2512-GGUF": "unsloth/Qwen-Image-2512-GGUF",
        "Qwen-Image-Edit-2509-GGUF": "unsloth/Qwen-Image-Edit-2509-GGUF",
        "Qwen-Image-Edit-GGUF": "unsloth/Qwen-Image-Edit-GGUF",
        "Qwen-Image-GGUF": "unsloth/Qwen-Image-GGUF",
        "Qwen/Qwen-Image": "unsloth/Qwen-Image-GGUF",
        "Qwen/Qwen-Image-2512": "unsloth/Qwen-Image-2512-GGUF",
        "Qwen/Qwen-Image-Edit": "unsloth/Qwen-Image-Edit-GGUF",
        "Qwen/Qwen-Image-Edit-2509": "unsloth/Qwen-Image-Edit-2509-GGUF",
        "Qwen/Qwen-Image-Edit-2511": "unsloth/Qwen-Image-Edit-2511-GGUF",
        "SD-Turbo-GGUF": "Green-Sky/SD-Turbo-GGUF",
        "SeedVR2-3B": "AbstractFramework/seedvr2-3b-8bit",
        "SeedVR2-7B": "AbstractFramework/seedvr2-7b-8bit",
        "Tongyi-MAI/Z-Image": "unsloth/Z-Image-GGUF",
        "Tongyi-MAI/Z-Image-Turbo": "AbstractFramework/z-image-turbo-8bit",  # 0.3.41; 0.3.36: the GGUF
        "Z-Image-GGUF": "unsloth/Z-Image-GGUF",
        "black-forest-labs/FLUX.1-dev-FP8": "black-forest-labs/FLUX.1-dev-FP8",
        "black-forest-labs/FLUX.2-dev": "city96/FLUX.2-dev-gguf",
        "black-forest-labs/FLUX.2-klein-4B": "AbstractFramework/flux.2-klein-4b-8bit",  # 0.3.41; 0.3.36: the GGUF
        "black-forest-labs/FLUX.2-klein-4b-fp8": "black-forest-labs/FLUX.2-klein-4b-fp8",
        "black-forest-labs/FLUX.2-klein-9B": "AbstractFramework/flux.2-klein-9b-8bit",  # 0.3.42; 0.3.36: the GGUF
        "black-forest-labs/FLUX.2-klein-9b-fp8": "black-forest-labs/FLUX.2-klein-9b-fp8",
        "black-forest-labs/FLUX.2-klein-9b-kv-fp8": "black-forest-labs/FLUX.2-klein-9b-kv-fp8",
        "black-forest-labs/FLUX.2-klein-base-4B": "AbstractFramework/flux.2-klein-base-4b-8bit",  # 0.3.42; 0.3.36: the GGUF
        "black-forest-labs/FLUX.2-klein-base-4b-fp8": "black-forest-labs/FLUX.2-klein-base-4b-fp8",
        "black-forest-labs/FLUX.2-klein-base-9B": "AbstractFramework/flux.2-klein-base-9b-8bit",  # 0.3.42; 0.3.36: the GGUF
        "black-forest-labs/FLUX.2-klein-base-9b-fp8": "black-forest-labs/FLUX.2-klein-base-9b-fp8",
        "bonsai-image-ternary": "prism-ml/bonsai-image-ternary-4B-mlx-2bit",
        "bonsai-image-ternary-4B-mlx-2bit": "prism-ml/bonsai-image-ternary-4B-mlx-2bit",
        "briaai/FIBO": "AbstractFramework/fibo-4bit",
        "city96/FLUX.2-dev-gguf": "city96/FLUX.2-dev-gguf",
        "ernie-image-turbo-4bit": "AbstractFramework/ernie-image-turbo-4bit",
        "ernie-image-turbo-8bit": "AbstractFramework/ernie-image-turbo-8bit",
        "fibo": "AbstractFramework/fibo-4bit",
        "fibo-4bit": "AbstractFramework/fibo-4bit",
        "fibo-8bit": "AbstractFramework/fibo-8bit",
        "flux-klein-4b": "leejet/FLUX.2-klein-4B-GGUF",
        "flux-klein-9b": "leejet/FLUX.2-klein-9B-GGUF",
        "flux-klein-base-4b": "leejet/FLUX.2-klein-base-4B-GGUF",
        "flux-klein-base-9b": "leejet/FLUX.2-klein-base-9B-GGUF",
        "flux.2-dev": "city96/FLUX.2-dev-gguf",
        "flux2-dev": "city96/FLUX.2-dev-gguf",
        "flux2-klein-4b": "AbstractFramework/flux.2-klein-4b-8bit",  # 0.3.41; 0.3.36: the GGUF
        "flux2-klein-9b": "AbstractFramework/flux.2-klein-9b-8bit",  # 0.3.42; 0.3.36: the GGUF
        "flux2-klein-base-4b": "AbstractFramework/flux.2-klein-base-4b-8bit",  # 0.3.42; 0.3.36: the GGUF
        "flux2-klein-base-9b": "AbstractFramework/flux.2-klein-base-9b-8bit",  # 0.3.42; 0.3.36: the GGUF
        "flux4b": "leejet/FLUX.2-klein-4B-GGUF",
        "flux9b": "leejet/FLUX.2-klein-9B-GGUF",
        "fluxbase4b": "leejet/FLUX.2-klein-base-4B-GGUF",
        "fluxbase9b": "leejet/FLUX.2-klein-base-9B-GGUF",
        "hidream-o1-image": "HiDream-ai/HiDream-O1-Image",
        "hunyuanimage-3.0": "tencent/HunyuanImage-3.0",
        "hunyuanimage-3.0-instruct": "tencent/HunyuanImage-3.0-Instruct",
        "hunyuanimage-3.0-instruct-distil": "tencent/HunyuanImage-3.0-Instruct-Distil",
        "klein-4b": "leejet/FLUX.2-klein-4B-GGUF",
        "klein-9b": "leejet/FLUX.2-klein-9B-GGUF",
        "klein-base-4b": "leejet/FLUX.2-klein-base-4B-GGUF",
        "klein-base-9b": "leejet/FLUX.2-klein-base-9B-GGUF",
        "klein4b": "leejet/FLUX.2-klein-4B-GGUF",
        "klein9b": "leejet/FLUX.2-klein-9B-GGUF",
        "kleinbase4b": "leejet/FLUX.2-klein-base-4B-GGUF",
        "kleinbase9b": "leejet/FLUX.2-klein-base-9B-GGUF",
        "leejet/FLUX.2-klein-4B-GGUF": "leejet/FLUX.2-klein-4B-GGUF",
        "leejet/FLUX.2-klein-9B-GGUF": "leejet/FLUX.2-klein-9B-GGUF",
        "leejet/FLUX.2-klein-base-4B-GGUF": "leejet/FLUX.2-klein-base-4B-GGUF",
        "leejet/FLUX.2-klein-base-9B-GGUF": "leejet/FLUX.2-klein-base-9B-GGUF",
        "prism-ml/bonsai-image-ternary-4B-mlx-2bit": "prism-ml/bonsai-image-ternary-4B-mlx-2bit",
        "qwen-image": "unsloth/Qwen-Image-2512-GGUF",
        "qwen-image-2512": "unsloth/Qwen-Image-2512-GGUF",
        "qwen-image-2512-4bit": "AbstractFramework/qwen-image-2512-4bit",
        "qwen-image-4bit": "AbstractFramework/qwen-image-2512-4bit",
        "qwen-image-base": "AbstractFramework/qwen-image-4bit",
        "qwen-image-edit": "unsloth/Qwen-Image-Edit-GGUF",
        "qwen-image-edit-2509": "unsloth/Qwen-Image-Edit-2509-GGUF",
        "qwen-image-edit-2511": "unsloth/Qwen-Image-Edit-2511-GGUF",
        "qwen-image-edit-2511-gguf": "unsloth/Qwen-Image-Edit-2511-GGUF",
        "qwen-image-edit-2511-gguf-q8_0": "unsloth/Qwen-Image-Edit-2511-GGUF",
        "qwen-image-edit-base": "AbstractFramework/qwen-image-edit-4bit",
        "qwen-image-edit-legacy": "AbstractFramework/qwen-image-edit-4bit",
        "sd-turbo": "Green-Sky/SD-Turbo-GGUF",
        "sdxl-turbo": "OlegSkutte/sdxl-turbo-GGUF",
        "sdxl-turbo-GGUF": "OlegSkutte/sdxl-turbo-GGUF",
        "seedvr2": "AbstractFramework/seedvr2-3b-8bit",
        "seedvr2-3b": "AbstractFramework/seedvr2-3b-8bit",
        "seedvr2-3b-4bit": "AbstractFramework/seedvr2-3b-4bit",
        "seedvr2-3b-8bit": "AbstractFramework/seedvr2-3b-8bit",
        "seedvr2-7b": "AbstractFramework/seedvr2-7b-8bit",
        "seedvr2-7b-4bit": "AbstractFramework/seedvr2-7b-4bit",
        "seedvr2-7b-8bit": "AbstractFramework/seedvr2-7b-8bit",
        "stabilityai/sd-turbo": "Green-Sky/SD-Turbo-GGUF",
        "stabilityai/sdxl-turbo": "OlegSkutte/sdxl-turbo-GGUF",
        "tencent/HunyuanImage-3.0": "tencent/HunyuanImage-3.0",
        "tencent/HunyuanImage-3.0-Instruct": "tencent/HunyuanImage-3.0-Instruct",
        "tencent/HunyuanImage-3.0-Instruct-Distil": "tencent/HunyuanImage-3.0-Instruct-Distil",
        "tongyi-z-image": "AbstractFramework/z-image-4bit",
        "tongyi-z-image-turbo": "unsloth/Z-Image-Turbo-GGUF",
        "unsloth/Qwen-Image-2512-GGUF": "unsloth/Qwen-Image-2512-GGUF",
        "unsloth/Qwen-Image-Edit-2509-GGUF": "unsloth/Qwen-Image-Edit-2509-GGUF",
        "unsloth/Qwen-Image-Edit-2511-GGUF": "unsloth/Qwen-Image-Edit-2511-GGUF",
        "unsloth/Qwen-Image-Edit-GGUF": "unsloth/Qwen-Image-Edit-GGUF",
        "unsloth/Qwen-Image-GGUF": "unsloth/Qwen-Image-GGUF",
        "unsloth/Z-Image-GGUF": "unsloth/Z-Image-GGUF",
        "unsloth/Z-Image-Turbo-GGUF": "unsloth/Z-Image-Turbo-GGUF",
        "wan2.2-i2v-a14b-diffusers-8bit": "AbstractFramework/wan2.2-i2v-a14b-diffusers-8bit",
        "wan2.2-t2v-a14b-diffusers-8bit": "AbstractFramework/wan2.2-t2v-a14b-diffusers-8bit",
        "wan2.2-ti2v-5b-diffusers-8bit": "AbstractFramework/wan2.2-ti2v-5b-diffusers-8bit",
        "z-image": "unsloth/Z-Image-GGUF",
        "z-image-turbo": "AbstractFramework/z-image-turbo-8bit",  # 0.3.41; 0.3.36: the GGUF
        "zimage": "AbstractFramework/z-image-4bit",
        "zimage-turbo": "unsloth/Z-Image-Turbo-GGUF",
    },
}


CHANGED_ON_CUDA_IN_0_3_41 = {
    "flux2-klein-4b": ("leejet/FLUX.2-klein-4B-GGUF", "AbstractFramework/flux.2-klein-4b-8bit"),
    "black-forest-labs/FLUX.2-klein-4B": ("leejet/FLUX.2-klein-4B-GGUF", "AbstractFramework/flux.2-klein-4b-8bit"),
    "z-image-turbo": ("unsloth/Z-Image-Turbo-GGUF", "AbstractFramework/z-image-turbo-8bit"),
    "Tongyi-MAI/Z-Image-Turbo": ("unsloth/Z-Image-Turbo-GGUF", "AbstractFramework/z-image-turbo-8bit"),
}


# 0.3.42: the 9B and Base packages are listed for the Diffusers backend on NVIDIA cards as the 4B was in
# 0.3.41 (flux2_torch reads every size), so their names select our 8-bit packages there.
CHANGED_ON_CUDA_IN_0_3_42 = {
    name: ("leejet/FLUX.2-klein-" + size + "-GGUF", "AbstractFramework/flux.2-klein-" + size.lower() + "-8bit")
    for name, size in (
        ("flux2-klein-9b", "9B"), ("black-forest-labs/FLUX.2-klein-9B", "9B"),
        ("flux2-klein-base-4b", "base-4B"), ("black-forest-labs/FLUX.2-klein-base-4B", "base-4B"),
        ("FLUX.2-klein-base-4B", "base-4B"),
        ("flux2-klein-base-9b", "base-9B"), ("black-forest-labs/FLUX.2-klein-base-9B", "base-9B"),
        ("FLUX.2-klein-base-9B", "base-9B"),
    )
}


class TestSelectionWithoutFlagsMatches036(unittest.TestCase):
    def test_every_name_selects_the_package_0_3_36_selected(self):
        for profile, table in SELECTED_BY_0_3_36.items():
            with patch.object(md, "local_model_profile", return_value=profile):
                for name, repo_id in table.items():
                    with self.subTest(profile=profile, name=name):
                        self.assertEqual(md.select_download_preset(name).repo_id, repo_id)


class TestBitsSelectsThatWidth(unittest.TestCase):
    """`--bits N` selects a package of width N, or stops saying none has that width and listing the widths."""

    FLAG_SETS = (
        {},
        {"engine": "mlx-gen"},
        {"target": "mlx"},
        {"allow_non_8bit": True},
        {"engine": "diffusers"},
        {"target": "gguf"},
    )

    def test_every_name_flag_set_and_host_selects_the_width_asked_or_says_none_has_it(self):
        names = set()
        for preset in md._all_presets():
            names |= {preset.key, preset.repo_id, *preset.aliases}
            if preset.upstream_repo_id:
                names.add(preset.upstream_repo_id)
        for profile in ("apple-silicon", "cuda", "cpu"):
            with patch.object(md, "local_model_profile", return_value=profile):
                for name in sorted(names):
                    for flags in self.FLAG_SETS:
                        for bits in (4, 8, 16):
                            try:
                                preset = md.select_download_preset(name, bits=bits, **flags)
                            except ValueError as refusal:
                                message = str(refusal)
                                with self.subTest(profile=profile, name=name, flags=flags, bits=bits):
                                    # A package of another width named exactly, several of this width with
                                    # none recommended, or none of this width (listed with their widths).
                                    self.assertTrue(
                                        f"No {bits}-bit" in message
                                        or "-bit package; drop --bits" in message
                                        or "the catalog recommends none of them" in message,
                                        message,
                                    )
                                    if f"No {bits}-bit" in message:
                                        self.assertIn("-bit)", message)
                                continue
                            if int(preset.quantization_bits or 0) != bits:
                                with self.subTest(profile=profile, name=name, flags=flags, bits=bits):
                                    self.fail(f"{preset.repo_id} is {preset.quantization_bits}-bit")

    def test_the_reviewed_rows(self):
        rows = (
            ("apple-silicon", "MiniMaxAI/MiniMax-H3", {"engine": "mlx-gen", "bits": 4}, "AbstractFramework/minimax-h3-4bit"),
            ("cuda", "MiniMaxAI/MiniMax-H3", {"engine": "mlx-gen", "bits": 4}, "AbstractFramework/minimax-h3-4bit"),
            ("apple-silicon", "MiniMaxAI/MiniMax-H3", {"engine": "mlx-gen", "bits": 16}, "MiniMaxAI/MiniMax-H3"),
            ("apple-silicon", "briaai/FIBO", {"target": "mlx", "bits": 4}, "AbstractFramework/fibo-4bit"),
            ("apple-silicon", "briaai/FIBO", {"allow_non_8bit": True, "bits": 8}, "AbstractFramework/fibo-8bit"),
            ("apple-silicon", "ByteDance-Seed/SeedVR2-3B", {"engine": "mlx-gen", "bits": 8}, "AbstractFramework/seedvr2-3b-8bit"),
            ("apple-silicon", "Tongyi-MAI/Z-Image", {"bits": 16}, "Tongyi-MAI/Z-Image"),
            ("cuda", "Tongyi-MAI/Z-Image", {"bits": 16}, "Tongyi-MAI/Z-Image"),
            ("apple-silicon", "MiniMaxAI/MiniMax-H3", {"bits": 16}, "AbstractFramework/minimax-h3-bf16"),
        )
        for profile, name, kwargs, repo_id in rows:
            with self.subTest(profile=profile, name=name, kwargs=kwargs), patch.object(
                md, "local_model_profile", return_value=profile
            ):
                self.assertEqual(md.select_download_preset(name, **kwargs).repo_id, repo_id)
        for profile in ("apple-silicon", "cuda", "cpu"):
            with self.subTest(profile=profile), patch.object(md, "local_model_profile", return_value=profile):
                with self.assertRaisesRegex(ValueError, r"No 4-bit package for 'briaai/Fibo-Edit'.*\(16-bit\)"):
                    md.select_download_preset("briaai/Fibo-Edit", bits=4)


class TestRecommendedPackages(unittest.TestCase):
    def test_no_model_recommends_two_packages_for_one_target(self):
        from abstractvision.model_capabilities import VisionModelCapabilitiesRegistry

        reg = VisionModelCapabilitiesRegistry()
        for model_id in reg.list_models():
            recommended = {}
            for dl in reg.get(model_id).downloads:
                if dl.recommended:
                    recommended.setdefault(dl.target, []).append(dl.repo_id)
            for target, repos in recommended.items():
                with self.subTest(model=model_id, target=target):
                    self.assertEqual(len(repos), 1, repos)


if __name__ == "__main__":
    unittest.main()


class TestOurPackagesFirstOnNvidia(unittest.TestCase):
    """0.3.41: on an NVIDIA host a plain name selects the AbstractFramework 8-bit package of the models whose
    package route ran on real weights; the processor keeps 0.3.36's selection; the old choices stay reachable."""

    NAMES = {
        "flux2-klein-4b": "AbstractFramework/flux.2-klein-4b-8bit",
        "black-forest-labs/FLUX.2-klein-4B": "AbstractFramework/flux.2-klein-4b-8bit",
        "z-image-turbo": "AbstractFramework/z-image-turbo-8bit",
        "Tongyi-MAI/Z-Image-Turbo": "AbstractFramework/z-image-turbo-8bit",
        "ernie-image-turbo": "AbstractFramework/ernie-image-turbo-8bit",
        "baidu/ERNIE-Image-Turbo": "AbstractFramework/ernie-image-turbo-8bit",
    }

    def test_cuda_selects_the_packages_with_and_without_the_diffusers_engine(self):
        with patch.object(md, "local_model_profile", return_value="cuda"):
            for name, repo_id in self.NAMES.items():
                for flags in ({}, {"engine": "diffusers"}):
                    # With the Diffusers engine named, a source repository named exactly is that
                    # repository (the rule of every package model, MiniMax-H3 and Wan 2.2 included).
                    expected = name if flags and "/" in name else repo_id
                    with self.subTest(name=name, flags=flags):
                        chosen = md.select_download_preset(name, **flags)
                        self.assertEqual((chosen.repo_id, chosen.engine), (expected, "diffusers"))

    def test_cpu_keeps_what_it_selected(self):
        with patch.object(md, "local_model_profile", return_value="cpu"):
            for name in self.NAMES:
                with self.subTest(name=name):
                    self.assertFalse(md.select_download_preset(name).repo_id.startswith("AbstractFramework/"))

    def test_the_old_choices_stay_reachable_on_cuda(self):
        with patch.object(md, "local_model_profile", return_value="cuda"):
            self.assertEqual(
                md.select_download_preset("flux2-klein-4b", target="gguf").repo_id, "leejet/FLUX.2-klein-4B-GGUF"
            )
            self.assertEqual(
                md.select_download_preset("z-image-turbo", engine="stable-diffusion.cpp").repo_id,
                "unsloth/Z-Image-Turbo-GGUF",
            )
            for official in ("black-forest-labs/FLUX.2-klein-4B", "Tongyi-MAI/Z-Image-Turbo", "baidu/ERNIE-Image-Turbo"):
                with self.subTest(official=official):
                    self.assertEqual(md.select_download_preset(official, allow_non_8bit=True).repo_id, official)
            self.assertEqual(
                md.select_download_preset("flux2-klein-4b", bits=4).repo_id, "AbstractFramework/flux.2-klein-4b-4bit"
            )

    def test_the_cuda_rows_are_no_candidates_elsewhere_but_their_ids_are(self):
        with patch.object(md, "local_model_profile", return_value="cpu"):
            self.assertEqual(
                md.select_download_preset("AbstractFramework/flux.2-klein-4b-8bit", engine="diffusers").repo_id,
                "AbstractFramework/flux.2-klein-4b-8bit",
            )
