"""MLX-Gen image packages the Diffusers backend runs on PyTorch: which model a folder holds.

Torch-free: the cache checks and the backend's routing read it without importing torch. A package
is told by the keys its transformer index lists (MLX-Gen names), never by its folder's name.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

INDEX_NAME = "model.safetensors.index.json"

# What every image package holds to load, as glob patterns relative to its folder.
COMMON_FILES: tuple[str, ...] = (
    f"transformer/{INDEX_NAME}",
    "transformer/*.safetensors",
    f"text_encoder/{INDEX_NAME}",
    "text_encoder/*.safetensors",
    f"vae/{INDEX_NAME}",
    "vae/*.safetensors",
    "tokenizer/tokenizer.json",
)

# Transformer keys only one family stores.
MARKERS: dict[str, tuple[str, ...]] = {
    "flux2": (
        "single_transformer_blocks.0.attn.to_qkv_mlp_proj.weight",
        "double_stream_modulation_img.linear.weight",
    ),
    "zimage": (
        "cap_embedder.1.weight",
        "all_x_embedder.2-1.weight",
        "context_refiner.0.attention.to_q.weight",
    ),
    "ernie": ("text_proj.weight", "time_embedding.linear_1.weight", "x_embedder.proj.weight"),
    "seedvr2": ("vid_in.proj.weight", "txt_in.weight", "emb_in.proj_in.weight"),
}
# SeedVR2 has no text encoder or tokenizer (fixed text embeddings).
FAMILY_FILES: dict[str, tuple[str, ...]] = {
    "seedvr2": (
        f"transformer/{INDEX_NAME}",
        "transformer/*.safetensors",
        f"vae/{INDEX_NAME}",
        "vae/*.safetensors",
    ),
}

# Repository ids of the published packages, per family.
NAMES: dict[str, re.Pattern] = {
    "zimage": re.compile(r"z-image(?P<turbo>-turbo)?-(?P<bits>4bit|8bit)", re.IGNORECASE),
    "ernie": re.compile(r"ernie-image(?P<turbo>-turbo)?-(?P<bits>4bit|8bit)", re.IGNORECASE),
}


def transformer_keys(folder: Path | str) -> dict | None:
    try:
        payload = json.loads(
            (Path(folder).expanduser() / "transformer" / INDEX_NAME).read_text(encoding="utf-8")
        )
    except Exception:
        return None
    weight_map = payload.get("weight_map") if isinstance(payload, dict) else None
    return weight_map if isinstance(weight_map, dict) else None


def package_family(folder: Path | str) -> str | None:
    """ "flux2", "zimage" or "ernie" for a package folder of that family, else None."""
    keys = transformer_keys(folder)
    if not keys:
        return None
    for family, markers in MARKERS.items():
        if all(marker in keys for marker in markers):
            return family
    return None


def missing_files(folder: Path | str) -> list[str]:
    folder = Path(folder).expanduser()
    patterns = FAMILY_FILES.get(package_family(folder) or "", COMMON_FILES)
    return [pattern for pattern in patterns if not any(folder.glob(pattern))]


def declared_source(folder: Path | str) -> str | None:
    """The source repository a package's README declares (`base_model:` in its front matter), as
    MLX-Gen writes it, or None."""
    try:
        text = (Path(folder).expanduser() / "README.md").read_text(
            encoding="utf-8", errors="replace"
        )
    except OSError:
        return None
    match = re.search(r"^base_model:\s*(\S+)\s*$", text[:4000], re.MULTILINE)
    return match.group(1).strip("'\"") if match else None


class UnknownCheckpointError(ValueError):
    """A package folder that says neither in its README nor by its name which checkpoint it holds."""


def name_family(text: str) -> str | None:
    """The family a repository id or folder name names, for a package not on disk yet."""
    from .flux2_package import name_match

    match = name_match(text)
    if match is not None and match.group("bits").lower() != "bf16":
        return "flux2"
    for family, pattern in NAMES.items():
        if pattern.search(str(text or "")):
            return family
    return None
