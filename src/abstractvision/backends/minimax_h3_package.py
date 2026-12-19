"""Write a MiniMax-H3 package from the released weights.

The package layout is MLX-Gen's (`mlxgen prepare`), so one package runs on Apple silicon through
MLX-Gen and on CUDA through `minimax_h3_torch`:

- `transformer/`: the Diffusers keys; every linear with a multiple of 64 inputs is packed, except
  the float32 input and output heads and timestep embedding, and the final modulation (`norm_out`);
- `text_encoder/`: `language_model.*` for the token embeddings and the 50 decoder layers the model
  conditions on (packed), `visual.*` for the vision tower (as released, its patch kernel flattened);
- `vae/`: the video autoencoder in bfloat16, 3-D kernels as `(out, kT, kH, kW, in)`;
- `audio_vae/`: the audio autoencoder in float32, weight-norm pairs folded, kernels as `(out, k, in)`.

Two policies have measurements behind them (MLX-Gen, `docs/quantization.md`): 8 is 8-bit
throughout, 4 is a 4-bit conditioner with a 6-bit transformer. `None` repacks the 16-bit weights.
"""

from __future__ import annotations

import shutil
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .minimax_h3_torch import GIB, H3Codecs, H3Weights

QUANTIZATION_BITS = (4, 8)
TRANSFORMER_MIN_BITS = 6
TRANSFORMER_FP32_PREFIXES = (
    "proj_in.",
    "audio_proj_in.",
    "time_embedder.",
    "proj_out.",
    "audio_proj_out.",
)
TRANSFORMER_UNPACKED_PREFIXES = ("norm_out.",)
COPIED_FILES = (
    "LICENSE",
    "model_index.json",
    "modular_model_index.json",
    "scheduler/scheduler_config.json",
    "audio_scheduler/scheduler_config.json",
    "vae/config.json",
    "audio_vae/config.json",
    "transformer/config.json",
    "text_encoder/config.json",
)
COPIED_FOLDERS = ("tokenizer", "processor")
NOTICE = """MiniMax-H3 weights, repackaged by AbstractVision.

Source: https://huggingface.co/MiniMaxAI/MiniMax-H3 (MiniMax H3 Community License Agreement, see LICENSE).
Changes: {changes}
The MiniMax H3 Community License Agreement applies to these weights and to what they generate.
"""


def component_bits(component: str, bits: int | None) -> int | None:
    if bits is None:
        return None
    return bits if component == "text_encoder" else max(bits, TRANSFORMER_MIN_BITS)


def write_package(
    source: str | Path,
    target: str | Path,
    bits: int | None = 8,
    *,
    device: Any = None,
    log: Callable[[str], None] | None = None,
) -> Path:
    """Write the package of `source` (the released snapshot) into `target`. Returns `target`."""
    import torch

    if bits is not None and bits not in QUANTIZATION_BITS:
        raise ValueError(
            f"MiniMax-H3 has two quantization policies, 8 and 4 (a 4-bit conditioner with a "
            f"{TRANSFORMER_MIN_BITS}-bit transformer); {bits} is not one of them."
        )
    say = log or (lambda message: None)
    source, target = Path(source), Path(target)
    weights = H3Weights(source)
    if any(weights.is_package(name) for name in H3Weights.COMPONENTS):
        raise ValueError(
            f"{str(source)!r} is already a package; write packages from the released weights."
        )
    if not (source / "LICENSE").is_file():
        raise FileNotFoundError(
            f"{str(source)!r} has no LICENSE file, and a MiniMax-H3 package must carry the MiniMax H3 "
            "Community License Agreement."
        )
    if device is None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    target.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    for name, writer in (
        ("transformer", _write_transformer),
        ("text_encoder", _write_text_encoder),
        ("vae", _write_video_autoencoder),
        ("audio_vae", _write_audio_autoencoder),
    ):
        mark = time.perf_counter()
        written = writer(weights, target / name, bits, device)
        say(f"{name}: {written / GIB:.1f} GiB written in {time.perf_counter() - mark:.0f}s")
    for relative in COPIED_FILES:
        if (source / relative).is_file():
            (target / relative).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / relative, target / relative)
    for folder in COPIED_FOLDERS:
        if (source / folder).is_dir():
            if (target / folder).exists():
                shutil.rmtree(target / folder)
            shutil.copytree(source / folder, target / folder)
    if bits is None:
        changes = "the first 50 conditioner layers only; the video autoencoder stored in bfloat16."
    else:
        changes = (
            f"conditioner (first 50 layers) quantized to {component_bits('text_encoder', bits)} bits, "
            f"transformer to {component_bits('transformer', bits)} bits; the video autoencoder stored in bfloat16."
        )
    (target / "NOTICE").write_text(NOTICE.format(changes=changes), encoding="utf-8")
    weights.close()
    say(f"package written to {target} in {time.perf_counter() - started:.0f}s")
    return target


def _folder_bytes(folder: Path) -> int:
    return sum(file.stat().st_size for file in folder.glob("*.safetensors"))


def _packable(key: str, shape: tuple[int, ...]) -> bool:
    from .packed_weights import GROUP_SIZE

    return key.endswith(".weight") and len(shape) == 2 and shape[1] % GROUP_SIZE == 0


def _write_transformer(weights: H3Weights, folder: Path, bits: int | None, device: Any) -> int:
    from .packed_weights import PackageWriter

    store = weights.store("transformer")
    width = component_bits("transformer", bits)
    writer = PackageWriter(folder, width)
    for key in store.keys():
        tensor = store.get(key)
        unpacked = key.startswith(TRANSFORMER_FP32_PREFIXES + TRANSFORMER_UNPACKED_PREFIXES)
        if width is not None and not unpacked and _packable(key, tuple(tensor.shape)):
            writer.add_packed(key[: -len(".weight")], tensor.to(device), width)
        else:
            writer.add(key, tensor)
    writer.close()
    return _folder_bytes(folder)


def _write_text_encoder(weights: H3Weights, folder: Path, bits: int | None, device: Any) -> int:
    from .packed_weights import PackageWriter

    store = weights.store("text_encoder")
    width = component_bits("text_encoder", bits)
    writer = PackageWriter(folder, width)
    for key in store.keys():
        if not H3Weights.text_encoder_key_is_needed(key):
            continue
        name = key[len("model.") :]
        tensor = store.get(key)
        if name == "visual.patch_embed.proj.weight":
            tensor = tensor.reshape(tensor.shape[0], -1)  # the Conv3d kernel as a linear weight
        if (
            width is not None
            and name.startswith("language_model.")
            and _packable(name, tuple(tensor.shape))
        ):
            writer.add_packed(name[: -len(".weight")], tensor.to(device), width)
        else:
            writer.add(name, tensor)
    writer.close()
    return _folder_bytes(folder)


def _write_video_autoencoder(
    weights: H3Weights, folder: Path, bits: int | None, device: Any
) -> int:
    import torch

    from .packed_weights import PackageWriter

    store = weights.store("vae")
    writer = PackageWriter(folder, None)
    for key in store.keys():
        tensor = store.get(key)
        if tensor.is_floating_point():
            tensor = tensor.to(torch.bfloat16)  # the precision the autoencoder runs at
        writer.add(key, H3Codecs.video_to_package(tensor))
    writer.close()
    return _folder_bytes(folder)


def _write_audio_autoencoder(
    weights: H3Weights, folder: Path, bits: int | None, device: Any
) -> int:
    import torch

    from .packed_weights import PackageWriter

    store = weights.store("audio_vae")
    state = {key: store.get(key) for key in store.keys()}
    writer = PackageWriter(folder, None)
    for key, tensor in H3Codecs.audio_to_package(state).items():
        writer.add(key, tensor.to(torch.float32) if tensor.is_floating_point() else tensor)
    writer.close()
    return _folder_bytes(folder)
