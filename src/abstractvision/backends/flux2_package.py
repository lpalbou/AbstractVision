"""FLUX.2 [klein] MLX-Gen packages: what a folder is, without torch.

An MLX-Gen package of FLUX.2 [klein] (`AbstractFramework/flux.2-klein-4b-8bit`, `-9b-8bit`,
`-base-4b-8bit`, ... and the `-4bit` ones) holds `transformer/`, `text_encoder/` and `vae/` as
`N.safetensors` shards with a `model.safetensors.index.json`, and `tokenizer/`. It carries no
`config.json` and no `model_index.json`: MLX-Gen keeps the dimensions in its code, and so does
`flux2_torch`. A folder is told by its content (the transformer index names FLUX.2's layers), the
size by the width of the text projection it stores, and the distilled or base checkpoint by its
name (the weights of the two have the same shapes).

Torch-free, so the cache checks and the backend's routing read it without importing torch.
"""

from __future__ import annotations

import json
import re
import struct
from dataclasses import dataclass
from pathlib import Path

INDEX_NAME = "model.safetensors.index.json"

# What a package must hold to load, as glob patterns relative to its folder.
PACKAGE_FILES: tuple[str, ...] = (
    f"transformer/{INDEX_NAME}",
    "transformer/*.safetensors",
    f"text_encoder/{INDEX_NAME}",
    "text_encoder/*.safetensors",
    f"vae/{INDEX_NAME}",
    "vae/*.safetensors",
    "tokenizer/tokenizer.json",
)

# Keys only a FLUX.2 transformer stores (MLX-Gen names).
_MARKERS = (
    "single_transformer_blocks.0.attn.to_qkv_mlp_proj.weight",
    "double_stream_modulation_img.linear.weight",
)


@dataclass(frozen=True)
class Flux2Size:
    key: str  # "4b" or "9b"
    joint_attention_dim: int
    num_layers: int
    num_single_layers: int
    num_attention_heads: int
    text_hidden_size: int
    text_intermediate_size: int
    text_tied_embeddings: bool
    attention_head_dim: int = 128
    axes_dims_rope: tuple[int, ...] = (32, 32, 32, 32)
    text_heads: int = 32
    text_kv_heads: int = 8
    text_head_dim: int = 128
    vocab_size: int = 151936


SIZES: dict[str, Flux2Size] = {
    "4b": Flux2Size("4b", 7680, 5, 20, 24, 2560, 9728, True),
    "9b": Flux2Size("9b", 12288, 8, 24, 32, 4096, 12288, False),
}


@dataclass(frozen=True)
class Flux2Checkpoint:
    distilled: bool
    steps: int
    guidance: float | None  # None: guidance-distilled, no classifier-free guidance


KLEIN = Flux2Checkpoint(distilled=True, steps=4, guidance=None)
KLEIN_BASE = Flux2Checkpoint(distilled=False, steps=50, guidance=4.0)

# Repository ids of the published packages (and the names a cache folder carries).
_PACKAGE_NAME = re.compile(
    r"flux\.?2-klein-(?P<base>base-)?(?P<size>4b|9b)-(?P<bits>4bit|8bit|bf16)", re.IGNORECASE
)


def name_match(text: str) -> re.Match | None:
    return _PACKAGE_NAME.search(str(text or "").replace("models--AbstractFramework--", ""))


def _weight_map(folder: Path, component: str) -> dict | None:
    try:
        payload = json.loads((folder / component / INDEX_NAME).read_text(encoding="utf-8"))
    except Exception:
        return None
    weight_map = payload.get("weight_map") if isinstance(payload, dict) else None
    return weight_map if isinstance(weight_map, dict) else None


def is_flux2_package(folder: Path | str) -> bool:
    """Whether a folder is a FLUX.2 [klein] MLX-Gen package, by its transformer index."""
    weight_map = _weight_map(Path(folder).expanduser(), "transformer")
    return weight_map is not None and all(key in weight_map for key in _MARKERS)


def missing_files(folder: Path | str) -> list[str]:
    """The patterns of `PACKAGE_FILES` a package folder holds no file for; empty when complete."""
    folder = Path(folder).expanduser()
    return [pattern for pattern in PACKAGE_FILES if not any(folder.glob(pattern))]


def _stored_shape(folder: Path, component: str, key: str) -> list[int] | None:
    weight_map = _weight_map(folder, component)
    if not weight_map or key not in weight_map:
        return None
    path = folder / component / str(weight_map[key])
    try:
        with open(path, "rb") as handle:
            (size,) = struct.unpack("<Q", handle.read(8))
            header = json.loads(handle.read(size))
    except Exception:
        return None
    entry = header.get(key)
    return list(entry["shape"]) if isinstance(entry, dict) else None


def package_size(folder: Path | str) -> Flux2Size:
    """The model size a package holds, by the inputs of its text projection (`context_embedder`)."""
    folder = Path(folder).expanduser()
    scales = _stored_shape(folder, "transformer", "context_embedder.scales")
    if scales is not None:
        inputs = int(scales[-1]) * 64
    else:  # a package that stores the projection unpacked
        weight = _stored_shape(folder, "transformer", "context_embedder.weight")
        if weight is None:
            raise ValueError(f"{folder} holds no FLUX.2 text projection (context_embedder)")
        inputs = int(weight[-1])
    for size in SIZES.values():
        if size.joint_attention_dim == inputs:
            return size
    raise ValueError(f"{folder}: a FLUX.2 text projection with {inputs} inputs is no known size")


KNOWN_PACKAGES = (
    "AbstractFramework/flux.2-klein-{4b,9b}-{8bit,4bit}",
    "AbstractFramework/flux.2-klein-base-{4b,9b}-{8bit,4bit}",
)


def checkpoint_for(name: str) -> Flux2Checkpoint:
    """Distilled ([klein]) or base ([klein] base). A folder answers by the source its README
    declares (`base_model: black-forest-labs/FLUX.2-klein-base-4B`), else by a package name in its
    path; a repository id by its name. The two checkpoints have the same tensors, so a folder that
    says neither is refused rather than guessed."""
    from .image_packages import UnknownCheckpointError, declared_source

    folder = Path(str(name)).expanduser()
    source = declared_source(folder) if folder.is_dir() else None
    if source and re.search(r"flux\.?2-klein", source, re.IGNORECASE):
        return KLEIN_BASE if re.search(r"klein-base", source, re.IGNORECASE) else KLEIN
    match = name_match(str(name))
    if match is not None:
        return KLEIN_BASE if match.group("base") else KLEIN
    raise UnknownCheckpointError(
        f"{name}: cannot tell FLUX.2 [klein] from [klein] base: the folder's README declares no "
        f"FLUX.2 [klein] source (base_model:) and its name is no known package "
        f"({', '.join(KNOWN_PACKAGES)})."
    )
