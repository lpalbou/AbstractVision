"""Wan 2.2 on PyTorch: text-to-video and image-to-video from the three released models.

TI2V-5B (one transformer, text and first-frame image), T2V-A14B and I2V-A14B (a high-noise and a
low-noise expert each), from the official Diffusers snapshots or from MLX-Gen packages
(`AbstractFramework/wan2.2-*-diffusers-8bit` and `-bf16`; see `packed_weights`). The arithmetic is
the Diffusers pipelines': their transformer, autoencoder and scheduler modules run here, and the
steps of `WanPipeline.__call__` / `WanImageToVideoPipeline.__call__` are followed one by one.
What this module adds is where the weights wait and which device computes what:

- the UMT5 encoder is read block by block for the length of one encode, and never held;
- classifier-free guidance evaluates the transformer twice per step. With two devices each holds
  a copy of the transformer and the two evaluations run at the same time, one per device; a
  copy keeps the blocks its device has room for, and the others visit it from one page-locked
  host copy that both devices read (`split`, the blocks spread over the devices in order, is
  used when the visitors cannot be page-locked);
- a visiting block is copied to its device on a stream of its own, into buffers kept for
  visitors, while the block before it computes;
- only one expert is on the devices at a time. While the high-noise expert computes, the
  low-noise expert's visiting blocks are read into host memory, so the switch only loads the
  blocks that stay; before the decode both experts leave the devices;
- the decode takes the device with the most room once the transformer has made room there, and
  decodes in tiles only when the canvas does not fit whole.

A package holds no configuration for its transformers and its autoencoder: the architecture comes
from the presets below (the official configurations), sized by the shapes of the stored tensors.

Heavy imports happen inside functions, so importing this module costs nothing.
"""

from __future__ import annotations

import gc
import json
import math
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..errors import CapabilityNotSupportedError, OptionalDependencyMissingError

DIFFUSERS_FLOOR = "0.35.0"  # the first release whose Wan pipelines take `expand_timesteps`
GIB = 1024**3
MAX_SEQUENCE_LENGTH = 512
FEED_FORWARD_ROWS = 8192
# MLX-Gen's default negative prompt for the Wan family (the one of the Wan repository).
DEFAULT_NEGATIVE_PROMPT = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，"
    "最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，"
    "画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，"
    "杂乱的背景，三条腿，背景人很多，倒着走"
)

# The official transformer configurations (`transformer/config.json` of the Wan-AI repositories).
_TRANSFORMER_COMMON = {
    "patch_size": (1, 2, 2),
    "attention_head_dim": 128,
    "text_dim": 4096,
    "freq_dim": 256,
    "cross_attn_norm": True,
    "qk_norm": "rms_norm_across_heads",
    "eps": 1e-6,
    "image_dim": None,
    "added_kv_proj_dim": None,
    "rope_max_seq_len": 1024,
    "pos_embed_seq_len": None,
}
_TRANSFORMER_5B = {
    **_TRANSFORMER_COMMON,
    "num_attention_heads": 24,
    "in_channels": 48,
    "out_channels": 48,
    "ffn_dim": 14336,
    "num_layers": 30,
}
_TRANSFORMER_A14B = {
    **_TRANSFORMER_COMMON,
    "num_attention_heads": 40,
    "in_channels": 16,
    "out_channels": 16,
    "ffn_dim": 13824,
    "num_layers": 40,
}

# The official autoencoder configurations (`vae/config.json`): the Wan 2.2 autoencoder of
# TI2V-5B and the Wan 2.1 autoencoder the A14B models keep.
WAN_AUTOENCODERS: dict[str, dict[str, Any]] = {
    "wan2.2": {
        "base_dim": 160,
        "decoder_base_dim": 256,
        "z_dim": 48,
        "dim_mult": [1, 2, 4, 4],
        "num_res_blocks": 2,
        "attn_scales": [],
        "temperal_downsample": [False, True, True],
        "dropout": 0.0,
        "is_residual": True,
        "in_channels": 12,
        "out_channels": 12,
        "patch_size": 2,
        "scale_factor_temporal": 4,
        "scale_factor_spatial": 16,
        "latents_mean": [
            -0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557, -0.1382, 0.0542,
            0.2813, 0.0891, 0.157, -0.0098, 0.0375, -0.1825, -0.2246, -0.1207, -0.0698, 0.5109,
            0.2665, -0.2108, -0.2158, 0.2502, -0.2055, -0.0322, 0.1109, 0.1567, -0.0729, 0.0899,
            -0.2799, -0.123, -0.0313, -0.1649, 0.0117, 0.0723, -0.2839, -0.2083, -0.052, 0.3748,
            0.0152, 0.1957, 0.1433, -0.2944, 0.3573, -0.0548, -0.1681, -0.0667,
        ],
        "latents_std": [
            0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.499, 0.4818, 0.5013, 0.8158, 1.0344, 0.5894,
            1.0901, 0.6885, 0.6165, 0.8454, 0.4978, 0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146,
            0.8986, 0.5659, 0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093, 0.5709,
            0.6065, 0.6415, 0.4944, 0.5726, 1.2042, 0.5458, 1.6887, 0.3971, 1.06, 0.3943, 0.5537,
            0.5444, 0.4089, 0.7468, 0.7744,
        ],
    },
    "wan2.1": {
        "base_dim": 96,
        "decoder_base_dim": None,
        "z_dim": 16,
        "dim_mult": [1, 2, 4, 4],
        "num_res_blocks": 2,
        "attn_scales": [],
        "temperal_downsample": [False, True, True],
        "dropout": 0.0,
        "is_residual": False,
        "in_channels": 3,
        "out_channels": 3,
        "patch_size": None,
        "scale_factor_temporal": 4,
        "scale_factor_spatial": 8,
        "latents_mean": [
            -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508, 0.4134, -0.0715,
            0.5517, -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
        ],
        "latents_std": [
            2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743, 3.2687, 2.1526, 2.8652,
            1.5579, 1.6382, 1.1253, 2.8251, 1.916,
        ],
    },
}  # fmt: skip


@dataclass(frozen=True)
class WanKind:
    """One released model: what it takes, its architecture, and MLX-Gen's defaults for it."""

    key: str
    repo_id: str
    image: str  # "never", "optional" or "required": whether a request carries a first frame
    expand_timesteps: bool  # TI2V-5B: one timestep per token, 0 on the keyframe's tokens
    boundary_ratio: float | None  # two experts, switched at this share of the training timesteps
    autoencoder: str  # a key of WAN_AUTOENCODERS
    transformer: dict[str, Any]
    width: int
    height: int
    num_frames: int
    steps: int
    fps: int
    guidance_scale: float
    guidance_scale_2: float | None
    flow_shift: float

    @property
    def has_two_experts(self) -> bool:
        return self.boundary_ratio is not None


# Steps, guidance, flow shift, canvas, frames and frame rate are the entries of MLX-Gen's
# `mflux.models.common.config.model_config`.
WAN_KINDS: dict[str, WanKind] = {
    kind.key: kind
    for kind in (
        WanKind(
            "wan2.2-ti2v-5b",
            repo_id="Wan-AI/Wan2.2-TI2V-5B-Diffusers",
            image="optional",
            expand_timesteps=True,
            boundary_ratio=None,
            autoencoder="wan2.2",
            transformer=_TRANSFORMER_5B,
            width=1280,
            height=704,
            num_frames=81,
            steps=50,
            fps=24,
            guidance_scale=5.0,
            guidance_scale_2=None,
            flow_shift=5.0,
        ),
        WanKind(
            "wan2.2-t2v-a14b",
            repo_id="Wan-AI/Wan2.2-T2V-A14B-Diffusers",
            image="never",
            expand_timesteps=False,
            boundary_ratio=0.875,
            autoencoder="wan2.1",
            transformer=_TRANSFORMER_A14B,
            width=1280,
            height=720,
            num_frames=81,
            steps=40,
            fps=16,
            guidance_scale=4.0,
            guidance_scale_2=3.0,
            flow_shift=3.0,
        ),
        WanKind(
            "wan2.2-i2v-a14b",
            repo_id="Wan-AI/Wan2.2-I2V-A14B-Diffusers",
            image="required",
            expand_timesteps=False,
            boundary_ratio=0.9,
            autoencoder="wan2.1",
            transformer={**_TRANSFORMER_A14B, "in_channels": 36},
            width=1280,
            height=720,
            num_frames=81,
            steps=40,
            fps=16,
            guidance_scale=3.5,
            guidance_scale_2=3.5,
            flow_shift=3.0,
        ),
    )
}

# Names that mean one of the three models before a folder exists.
WAN_MODEL_NAMES: dict[str, str] = {}
for _kind in WAN_KINDS.values():
    _package = f"{_kind.key}-diffusers"
    for _name in (
        _kind.key,
        _kind.repo_id,
        *(f"{_package}-{suffix}" for suffix in ("8bit", "bf16")),
        *(f"AbstractFramework/{_package}-{suffix}" for suffix in ("8bit", "bf16")),
    ):
        WAN_MODEL_NAMES[_name.lower()] = _kind.key

PIPELINE_CLASSES = ("WanPipeline", "WanImageToVideoPipeline")
EXPERT_ROLES = {
    "transformer": "transformer",
    "high_noise": "transformer",
    "high_noise_transformer": "transformer",
    "transformer_2": "transformer_2",
    "low_noise": "transformer_2",
    "low_noise_transformer": "transformer_2",
}


def wan_kind_of(folder: str | Path) -> WanKind | None:
    """Which of the three models a folder holds, by its `model_index.json`; None for anything else."""
    try:
        index = json.loads((Path(folder) / "model_index.json").read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(index, dict) or index.get("_class_name") not in PIPELINE_CLASSES:
        return None
    if index.get("expand_timesteps"):
        return WAN_KINDS["wan2.2-ti2v-5b"]
    if index.get("boundary_ratio") is None:
        return None  # Wan 2.1 and its variants: one transformer, no per-token timesteps
    if index["_class_name"] == "WanImageToVideoPipeline":
        return WAN_KINDS["wan2.2-i2v-a14b"]
    return WAN_KINDS["wan2.2-t2v-a14b"]


@dataclass(frozen=True)
class WanAdapter:
    """A LoRA file on a transformer. `expert` says which one of a two-expert model it trains:
    `high_noise` or `low_noise` (MLX-Gen's `high_noise_transformer` / `low_noise_transformer` and
    the component names `transformer` / `transformer_2` mean the same)."""

    path: str
    scale: float = 1.0
    expert: str | None = None


@dataclass(frozen=True)
class WanPlan:
    task: str
    width: int
    height: int
    num_frames: int
    num_latent_frames: int
    latent_height: int
    latent_width: int
    tokens: int
    steps: int
    guidance_scale: float
    guidance_scale_2: float | None
    flow_shift: float
    fps: float

    @property
    def duration_seconds(self) -> float:
        return self.num_frames / self.fps


@dataclass
class WanOutput:
    frames: list[Any]  # PIL.Image.Image, RGB
    fps: float
    metadata: dict[str, Any] = field(default_factory=dict)


def _require_torch_stack() -> None:
    try:
        import torch  # noqa: F401
    except Exception as exc:  # pragma: no cover - environment dependent
        raise OptionalDependencyMissingError(
            "Wan 2.2 on PyTorch needs torch. Install the Diffusers runtime: "
            'pip install "abstractvision[diffusers]"'
        ) from exc
    try:
        import inspect

        import accelerate  # noqa: F401
        from diffusers import (  # noqa: F401
            AutoencoderKLWan,
            UniPCMultistepScheduler,
            WanImageToVideoPipeline,
            WanPipeline,
            WanTransformer3DModel,
        )
        from transformers import UMT5EncoderModel  # noqa: F401

        if "expand_timesteps" not in inspect.signature(WanPipeline.__init__).parameters:
            raise ImportError("the installed Wan pipelines predate Wan 2.2")
    except Exception as exc:
        raise OptionalDependencyMissingError(
            f"Wan 2.2 on PyTorch needs diffusers>={DIFFUSERS_FLOOR} (its Wan transformer, "
            "autoencoder, pipelines and UniPC scheduler), transformers with UMT5 and accelerate. "
            "Upgrade them and retry."
        ) from exc
    from diffusers.pipelines.wan import pipeline_wan

    if not hasattr(pipeline_wan, "ftfy"):
        raise OptionalDependencyMissingError(
            "Wan prompts are cleaned with ftfy, as the reference pipeline cleans them, and ftfy is "
            "not installed: pip install ftfy"
        )


# --------------------------------------------------------------------------- package layout


def transformer_package_key(path: str) -> str:
    """The key an MLX-Gen package gives a tensor of the Diffusers transformer.

    The names are the same except in the feed-forward, whose two linears are `net.0` and `net.1`
    there (`net.0.proj` and `net.2` in Diffusers).
    """
    return path.replace(".ffn.net.0.proj.", ".ffn.net.0.").replace(".ffn.net.2.", ".ffn.net.1.")


def _channels_first(tensor: Any, permutation: Sequence[int]) -> Any:
    """A channel-last kernel in the PyTorch layout, as a tensor of its own with plain strides.

    `permute(...).contiguous()` is not enough: a 1x1x1 kernel permuted this way already counts
    as contiguous, keeps the strides of the channel-last layout, and a convolution then takes
    it for a channel-last weight and picks another algorithm than for the released weights.
    """
    import torch

    return tensor.permute(*permutation).clone(memory_format=torch.contiguous_format)


def transformer_from_package(path: str, tensor: Any) -> Any:
    """A package stores the patch kernel channel-last: `(out, kT, kH, kW, in)`."""
    if path == "patch_embedding.weight" and tensor.ndim == 5:
        return _channels_first(tensor, (0, 4, 1, 2, 3))
    return tensor


def autoencoder_package_layout(model: Any) -> dict[str, tuple[str, tuple[int, ...] | None]]:
    """For every tensor of an `AutoencoderKLWan`: its key in an MLX-Gen package and the permutation
    that brings the stored tensor to the PyTorch layout (None when they agree).

    MLX-Gen wraps each 3-D convolution in a module that owns a `conv3d`, names the normalization
    gains `weight`, calls the convolution of a resampler `resample_conv`, and keeps every kernel
    channel-last. This is the reverse of its `WanWeightMapping.get_vae_mapping`, for both the
    Wan 2.2 and the Wan 2.1 autoencoder.
    """
    import torch

    from .packed_weights import tensor_slots

    layout: dict[str, tuple[str, tuple[int, ...] | None]] = {}
    for path, owner, name in tensor_slots(model):
        module_path = path[: -len(name) - 1]
        if isinstance(owner, torch.nn.Conv3d):
            layout[path] = (
                f"{module_path}.conv3d.{name}",
                (0, 4, 1, 2, 3) if name == "weight" else None,
            )
        elif isinstance(owner, torch.nn.Conv2d):
            module_path = module_path.replace(".resample.1", ".resample_conv")
            layout[path] = (f"{module_path}.{name}", (0, 3, 1, 2) if name == "weight" else None)
        elif name == "gamma":
            layout[path] = (f"{module_path}.weight", None)
        else:
            raise ValueError(
                f"the Wan autoencoder holds {path!r} ({type(owner).__name__}), which the package "
                "layout does not describe. The installed Diffusers builds another autoencoder."
            )
    return layout


def _numel(shape: Sequence[int]) -> int:
    count = 1
    for side in shape:
        count *= int(side)
    return count


def _transformer_config_from_package(store: Any, preset: dict[str, Any]) -> dict[str, Any]:
    """The preset, sized by the stored tensors (a miniature of the same architecture loads too)."""
    from .packed_weights import GROUP_SIZE

    def inputs(path: str) -> int:
        if store.is_packed(path):
            return store.shape(f"{path}.scales")[-1] * GROUP_SIZE
        return store.shape(f"{path}.weight")[-1]

    try:
        inner, *patch, in_channels = store.shape("patch_embedding.weight")
        head_dim, rope_length = preset["attention_head_dim"], preset["rope_max_seq_len"]
        if "rope.freqs_cos" in store:
            rope_length, head_dim = store.shape("rope.freqs_cos")
        blocks = {int(key.split(".")[1]) for key in store.keys() if key.startswith("blocks.")}
        config = {
            **preset,
            "patch_size": tuple(patch),
            "in_channels": in_channels,
            "out_channels": store.shape("proj_out.bias")[0] // _numel(patch),
            "num_attention_heads": inner // head_dim,
            "attention_head_dim": head_dim,
            "ffn_dim": store.shape("blocks.0.ffn.net.0.bias")[0],
            "num_layers": len(blocks),
            "text_dim": inputs("condition_embedder.text_embedder.linear_1"),
            "freq_dim": inputs("condition_embedder.time_embedder.linear_1"),
            "rope_max_seq_len": rope_length,
            "cross_attn_norm": "blocks.0.norm2.weight" in store,
        }
    except KeyError as exc:
        raise ValueError(
            f"the transformer package has no {exc.args[0]!r}: it is not a Wan transformer in "
            "MLX-Gen's layout"
        ) from exc
    if inner % head_dim or blocks != set(range(len(blocks))):
        raise ValueError(
            f"the transformer package is {inner} wide with {sorted(blocks)[-1] + 1} block indices, "
            f"which {head_dim}-wide attention heads and consecutive blocks do not explain"
        )
    return config


def _autoencoder_config_from_package(store: Any, preset: dict[str, Any]) -> dict[str, Any]:
    try:
        base_dim, *_, in_channels = store.shape("encoder.conv_in.conv3d.weight")
        z_dim = store.shape("post_quant_conv.conv3d.weight")[0]
        decoder_dim = store.shape("decoder.conv_out.conv3d.weight")[-1]
    except KeyError as exc:
        raise ValueError(
            f"the autoencoder package has no {exc.args[0]!r}: it is not a Wan autoencoder in "
            "MLX-Gen's layout"
        ) from exc
    if z_dim != len(preset["latents_mean"]) or in_channels != preset["in_channels"]:
        raise ValueError(
            f"the autoencoder package has {z_dim} latent channels and {in_channels} input "
            f"channels; this model's autoencoder has {len(preset['latents_mean'])} and "
            f"{preset['in_channels']}"
        )
    config = {**preset, "base_dim": base_dim, "z_dim": z_dim}
    if preset["decoder_base_dim"] is not None:
        config["decoder_base_dim"] = decoder_dim
    return config


class WanWeights:
    """Where a Wan 2.2 folder keeps each component, as a package or as the official snapshot."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        index_path = self.root / "model_index.json"
        if not index_path.is_file():
            raise FileNotFoundError(
                f"{str(self.root)!r} has no model_index.json: it is not a Wan 2.2 folder. "
                "Download a package or the source repository first."
            )
        kind = wan_kind_of(self.root)
        if kind is None:
            raise ValueError(
                f"{str(self.root)!r} is not one of the Wan 2.2 models this runtime runs "
                f"({', '.join(WAN_KINDS)}): its model_index.json names neither per-token timesteps "
                "nor two experts."
            )
        self.kind = kind
        self.index = json.loads(index_path.read_text(encoding="utf-8"))
        self.boundary_ratio = self.index.get("boundary_ratio")
        self.experts = (
            ("transformer", "transformer_2") if kind.has_two_experts else ("transformer",)
        )
        components = (*self.experts, "text_encoder", "tokenizer", "vae", "scheduler")
        missing = [name for name in components if not (self.root / name).is_dir()]
        if missing:
            raise FileNotFoundError(
                f"{str(self.root)!r} is not a complete {kind.key} folder: no {', '.join(missing)} "
                "inside. Download a package or the source repository first."
            )
        self._stores: dict[str, Any] = {}
        self._configs: dict[str, dict[str, Any]] = {}

    def store(self, component: str) -> Any:
        from .packed_weights import TensorStore

        if component not in self._stores:
            self._stores[component] = TensorStore.open(self.root / component)
        return self._stores[component]

    def is_package(self, component: str) -> bool:
        return bool(self.store(component).is_package)

    def stored_bits(self, component: str) -> int | None:
        store = self.store(component)
        return store.stored_bits if store.is_package else None

    def _config_file(self, component: str) -> dict[str, Any] | None:
        path = self.root / component / "config.json"
        if not path.is_file():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        return {key: value for key, value in data.items() if not key.startswith("_")}

    def transformer_config(self, name: str) -> dict[str, Any]:
        if name not in self._configs:
            config = self._config_file(name)
            if config is None:
                config = _transformer_config_from_package(self.store(name), self.kind.transformer)
            expected = self.kind.transformer
            latent = config["out_channels"]
            wanted = 2 * latent + 4 if self.kind.image == "required" else latent
            if config["in_channels"] != wanted or config.get("image_dim") is not None:
                raise ValueError(
                    f"{name} of {str(self.root)!r} takes {config['in_channels']} channels and "
                    f"gives {latent}, which is not a {self.kind.key} transformer (the official one "
                    f"takes {expected['in_channels']} and gives {expected['out_channels']})."
                )
            self._configs[name] = config
        return self._configs[name]

    def autoencoder_config(self) -> dict[str, Any]:
        if "vae" not in self._configs:
            config = self._config_file("vae")
            if config is None:
                config = _autoencoder_config_from_package(
                    self.store("vae"), WAN_AUTOENCODERS[self.kind.autoencoder]
                )
            self._configs["vae"] = config
        return self._configs["vae"]

    def scheduler_config(self) -> dict[str, Any]:
        path = self.root / "scheduler" / "scheduler_config.json"
        return json.loads(path.read_text(encoding="utf-8"))

    def close(self) -> None:
        for store in self._stores.values():
            store.close()
        self._stores.clear()


# --------------------------------------------------------------------------- text encoder


def clean_prompt(text: str) -> str:
    """The reference pipeline's prompt cleaning (ftfy, HTML entities, whitespace)."""
    from diffusers.pipelines.wan import pipeline_wan

    if not hasattr(pipeline_wan, "ftfy"):
        raise OptionalDependencyMissingError(
            "Wan prompts are cleaned with ftfy, as the reference pipeline cleans them, and ftfy is "
            "not installed: pip install ftfy"
        )
    return pipeline_wan.prompt_clean(text)


class WanTextEncoder:
    """The UMT5 encoder, read from the weight files for the length of one encode."""

    KEPT_PROMPTS = 8

    def __init__(self, weights: WanWeights, dtype: Any, log: Callable[[str], None] | None = None):
        self.weights = weights
        self.dtype = dtype
        self.log = log or (lambda message: None)
        self._cache: OrderedDict[str, Any] = OrderedDict()
        self._tokenizer = None
        self.last_encode_seconds = 0.0
        self.last_encode_bytes = 0

    @property
    def tokenizer(self) -> Any:
        if self._tokenizer is None:
            from transformers import AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(str(self.weights.root / "tokenizer"))
        return self._tokenizer

    def encode(self, texts: Sequence[str], device: Any) -> list[Any]:
        """One `(1, 512, width)` tensor per text, on the CPU: the reference's `_get_t5_prompt_embeds`.

        Texts are tokenized to 512 positions with their mask, the encoder's output is cut at each
        text's length and padded back with zeros. Texts not seen recently share one pass over the
        weight files.
        """
        import torch

        cleaned = [clean_prompt(text) for text in texts]
        fresh = list(dict.fromkeys(text for text in cleaned if text not in self._cache))
        self.last_encode_seconds, self.last_encode_bytes = 0.0, 0
        if fresh:
            inputs = self.tokenizer(
                fresh,
                padding="max_length",
                max_length=MAX_SEQUENCE_LENGTH,
                truncation=True,
                add_special_tokens=True,
                return_attention_mask=True,
                return_tensors="pt",
            )
            lengths = inputs.attention_mask.gt(0).sum(dim=1).long()
            started = time.perf_counter()
            hidden = self._run(inputs.input_ids, inputs.attention_mask, device)
            self.last_encode_seconds = time.perf_counter() - started
            hidden = hidden.to(dtype=self.dtype, device="cpu")
            for text, states, length in zip(fresh, hidden, lengths):
                kept = states[:length]
                padding = kept.new_zeros(MAX_SEQUENCE_LENGTH - kept.size(0), kept.size(1))
                self._cache[text] = torch.cat([kept, padding]).unsqueeze(0)
        embeds = []
        for text in cleaned:
            self._cache.move_to_end(text)
            embeds.append(self._cache[text])
        while len(self._cache) > max(self.KEPT_PROMPTS, len(cleaned)):
            self._cache.popitem(last=False)
        return embeds

    def _run(self, input_ids: Any, attention_mask: Any, device: Any) -> Any:
        import torch
        from accelerate import init_empty_weights
        from transformers import UMT5Config, UMT5EncoderModel

        from . import packed_weights as pw

        store = self.weights.store("text_encoder")
        store.require_unchanged()
        dtype = self.dtype
        config = UMT5Config.from_pretrained(str(self.weights.root / "text_encoder"))
        with init_empty_weights():
            model = UMT5EncoderModel(config).eval()
        encoder = model.encoder
        moved = 0

        # Token embeddings stay on the CPU as views of the weight file: an encode reads a few rows.
        table_key = next(
            (key for key in ("shared.weight", "encoder.embed_tokens.weight") if key in store), None
        )
        if table_key is None:
            raise KeyError("the text encoder weights hold no token embeddings (shared.weight)")
        table = encoder.embed_tokens
        encoder.embed_tokens = pw.HostEmbedding(table.num_embeddings, table.embedding_dim)
        encoder.embed_tokens.output_dtype = dtype
        pw.load_tensors(
            encoder.embed_tokens, store, "", "cpu", key_of=lambda path: table_key, mapped=True
        )
        moved += pw.load_tensors(
            encoder.final_layer_norm, store, "encoder.final_layer_norm.", device, dtype=dtype
        )

        def loader(index: int) -> Callable[..., None]:
            def pre(module: Any, args: Any, kwargs: Any) -> None:
                nonlocal moved
                moved += pw.load_tensors(
                    module, store, f"encoder.block.{index}.", device, dtype=dtype
                )

            return pre

        def unloader(module: Any, args: Any, kwargs: Any, output: Any) -> None:
            pw.release_tensors(module)

        handles = []
        for index, block in enumerate(encoder.block):
            handles.append(block.register_forward_pre_hook(loader(index), with_kwargs=True))
            handles.append(block.register_forward_hook(unloader, with_kwargs=True))
        try:
            with torch.no_grad():
                hidden = model(input_ids.to(device), attention_mask.to(device)).last_hidden_state
        finally:
            for handle in handles:
                handle.remove()
        hidden = hidden.detach()
        self.last_encode_bytes = moved
        del model, encoder
        gc.collect()
        if torch.device(device).type == "cuda":
            torch.cuda.empty_cache()
        return hidden


# --------------------------------------------------------------------------- adapters

# The module names of the original Wan checkpoint and of MLX-Gen, as `wan_lora_mapping` lists them.
_ADAPTER_LAYERS = {
    "self_attn.q": "attn1.to_q",
    "self_attn.k": "attn1.to_k",
    "self_attn.v": "attn1.to_v",
    "self_attn.o": "attn1.to_out.0",
    "cross_attn.q": "attn2.to_q",
    "cross_attn.k": "attn2.to_k",
    "cross_attn.v": "attn2.to_v",
    "cross_attn.o": "attn2.to_out.0",
    "cross_attn.k_img": "attn2.add_k_proj",
    "cross_attn.v_img": "attn2.add_v_proj",
    "ffn.0": "ffn.net.0.proj",
    "ffn.2": "ffn.net.2",
    "ffn.net.0": "ffn.net.0.proj",
    "ffn.net.1": "ffn.net.2",
}
_ADAPTER_MUSUBI_LAYERS = {
    name.replace(".", "_"): target
    for name, target in _ADAPTER_LAYERS.items()
    if ".net." not in name
}
_ADAPTER_PREFIXES = ("transformer.", "diffusion_model.")
_ADAPTER_SLOTS = (
    (".lora_A.weight", "down"),
    (".lora_down.weight", "down"),
    (".lora_B.weight", "up"),
    (".lora_up.weight", "up"),
    (".alpha", "alpha"),
)


def adapter_module_path(name: str) -> str:
    """The Diffusers module an adapter's module name trains.

    Three layouts name the same twelve linears of a block: Diffusers and MLX-Gen
    (`blocks.3.attn1.to_q`, with or without a `transformer.` prefix), the original checkpoint
    (`diffusion_model.blocks.3.self_attn.q`) and musubi-tuner (`lora_unet_blocks_3_self_attn_q`).
    """
    for prefix in _ADAPTER_PREFIXES:
        if name.startswith(prefix):
            name = name[len(prefix) :]
            break
    musubi = re.fullmatch(r"lora_unet_blocks_(\d+)_(\w+)", name)
    if musubi:
        leaf = _ADAPTER_MUSUBI_LAYERS.get(musubi.group(2))
        return f"blocks.{musubi.group(1)}.{leaf}" if leaf else name
    dotted = re.fullmatch(r"blocks\.(\d+)\.(.+)", name)
    if dotted:
        return f"blocks.{dotted.group(1)}.{_ADAPTER_LAYERS.get(dotted.group(2), dotted.group(2))}"
    return name


def read_adapter(
    adapter: WanAdapter, targets: set[str], dtype: Any
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The low-rank deltas of one file, keyed by the module they train, and a report of the match."""
    import torch

    from .packed_weights import LowRankDelta, TensorFile

    file = TensorFile(adapter.path)
    pairs: dict[str, dict[str, str]] = {}
    for key in file.entries:
        normal = key.replace(".default.", ".")
        for suffix, slot in _ADAPTER_SLOTS:
            if normal.endswith(suffix):
                path = adapter_module_path(normal[: -len(suffix)])
                pairs.setdefault(path, {})[slot] = key
                break
        else:
            pairs.setdefault(normal, {})
    file_alpha = file.metadata.get("alpha")
    deltas: dict[str, Any] = {}
    unmatched = []
    for path, slots in sorted(pairs.items()):
        if "down" not in slots or "up" not in slots or path not in targets:
            unmatched.append(path)
            continue
        down = file.tensor(slots["down"]).to(torch.float32)
        up = file.tensor(slots["up"]).to(torch.float32)
        rank = down.shape[0]
        if "alpha" in slots:
            alpha = float(file.tensor(slots["alpha"]).to(torch.float32).reshape(-1)[0])
        elif file_alpha is not None:
            alpha = float(file_alpha)
        else:
            alpha = float(rank)  # a file that states none runs at alpha == rank
        deltas[path] = LowRankDelta(
            down.to(dtype).clone(), up.to(dtype).clone(), adapter.scale * alpha / rank
        )
    file.close()
    report = {
        "path": adapter.path,
        "scale": adapter.scale,
        "matched_modules": len(deltas),
        "unmatched_modules": len(unmatched),
        "first_unmatched": unmatched[:3],
    }
    if not deltas:
        raise ValueError(
            f"{adapter.path!r} trains no Wan transformer module this runtime knows "
            f"(first names: {unmatched[:3]})."
        )
    return deltas, report


# --------------------------------------------------------------------------- transformer


def place_blocks(
    sizes: Sequence[int], budgets: Sequence[int] | None, device_count: int, visitors: int = 1
) -> tuple[list[int], list[bool]]:
    """Which device each block belongs to, and whether it stays there.

    Consecutive blocks share a device, so the sequence crosses each device boundary once per
    evaluation and every device takes an even share of the work. A block stays while its
    device's budget lasts; when not all of a device's blocks stay, room is kept for the
    `visitors` that are on it at once (the one computing, and the next one arriving while it
    computes). (The rule of `H3Transformer._place_blocks`.)
    """
    count = len(sizes)
    owner: list[int] = []
    share = [0] * device_count
    target = sum(sizes) / device_count
    position = 0
    for index in range(count):
        while position < device_count - 1 and share[position] >= target:
            position += 1
        owner.append(position)
        share[position] += sizes[index]
    if budgets is None:
        return owner, [True] * count
    remaining = [int(budget) for budget in budgets]
    for position in range(device_count):
        owned = [sizes[index] for index in range(count) if owner[index] == position]
        if owned and sum(owned) > remaining[position]:
            remaining[position] -= max(owned) * min(visitors, len(owned))
    resident = []
    for index in range(count):
        fits = remaining[owner[index]] >= sizes[index]
        resident.append(fits)
        if fits:
            remaining[owner[index]] -= sizes[index]
    return owner, resident


def choose_placement(
    whole_bytes: int,
    budgets: Sequence[int] | None,
    device_count: int,
    least_bytes: int | None = None,
) -> tuple[str, list[int]]:
    """How one transformer uses the devices, and which of them (positions in the device list).

    `replicas`: each of two devices holds a copy and the two evaluations of a guided step run
    at the same time, one per device. A copy holds the blocks its device has room for; with
    `least_bytes` (what a copy needs at the least: the parts that are not blocks and room for
    the blocks that visit), the others visit it from one host copy both devices read, else a
    copy is whole. `split`: the blocks are spread over all devices in order, and the second
    evaluation enters a device when the first has left it. `single`: there is one device.
    """
    if device_count == 1:
        return "single", [0]
    least = whole_bytes if least_bytes is None else min(whole_bytes, least_bytes)
    if budgets is None:
        return "replicas", [0, 1]
    whole = [position for position in range(device_count) if budgets[position] >= whole_bytes]
    if len(whole) >= 2:
        return "replicas", whole[:2]
    roomy = sorted(
        (position for position in range(device_count) if budgets[position] >= least),
        key=lambda position: -budgets[position],
    )
    if len(roomy) >= 2:
        return "replicas", sorted(roomy[:2])
    if least_bytes is not None:
        # Short of room for even that, a copy per device still needs no more than a split
        # transformer, whose devices each hold visitors of two evaluations: the two roomiest.
        return "replicas", sorted(sorted(range(device_count), key=lambda p: -budgets[p])[:2])
    return "split", list(range(device_count))


def _block_with_timestep_runs(
    block: Any,
    hidden_states: Any,
    encoder_hidden_states: Any,
    temb: Any,
    rotary_emb: Any,
    counts: Any,
) -> Any:
    """`WanTransformerBlock.forward` for timesteps that are constant over runs of tokens.

    The reference gives TI2V-5B one modulation row per token (`temb` of shape
    `(batch, tokens, 6, width)`, in float32: 8 GiB at 1280x704 and 121 frames, on top of a 4 GiB
    projection). The tokens of a clip hold at most two timesteps, the keyframe's and the rest's,
    so `temb` is `(batch, runs, 6, width)` here and a row is repeated over its run where the
    reference reads it; every element goes through the same operations in the same order.
    """

    def per_token(part: Any) -> Any:
        return part.squeeze(2).repeat_interleave(counts, dim=1)

    shift_msa, scale_msa, gate_msa, c_shift_msa, c_scale_msa, c_gate_msa = (
        block.scale_shift_table.unsqueeze(0) + temb.float()
    ).chunk(6, dim=2)

    norm_hidden_states = (
        block.norm1(hidden_states.float()) * (1 + per_token(scale_msa)) + per_token(shift_msa)
    ).type_as(hidden_states)
    attn_output = block.attn1(norm_hidden_states, None, None, rotary_emb)
    hidden_states = (hidden_states.float() + attn_output * per_token(gate_msa)).type_as(
        hidden_states
    )

    norm_hidden_states = block.norm2(hidden_states.float()).type_as(hidden_states)
    attn_output = block.attn2(norm_hidden_states, encoder_hidden_states, None, None)
    hidden_states = hidden_states + attn_output

    norm_hidden_states = (
        block.norm3(hidden_states.float()) * (1 + per_token(c_scale_msa)) + per_token(c_shift_msa)
    ).type_as(hidden_states)
    ff_output = block.ffn(norm_hidden_states)
    return (hidden_states.float() + ff_output.float() * per_token(c_gate_msa)).type_as(
        hidden_states
    )


def _row_chunked_feed_forward(feed_forward: Any) -> Any:
    """The same feed-forward, a few thousand rows at a time.

    Each row is computed independently, so the result is the same up to the rounding of a matrix
    product; the widened activation (14,336 channels in TI2V-5B) then costs memory for one chunk
    instead of the whole sequence, and the two weights are rebuilt once per call. The layers
    keep their names (`net.0.proj`, `net.2`) and the activation is the reference module's own.
    """
    import torch
    from torch.nn import functional as F

    from .packed_weights import PackedLinear

    net = feed_forward.net
    linear = (torch.nn.Linear, PackedLinear)
    if (
        len(net) != 3
        or not isinstance(getattr(net[0], "proj", None), linear)
        or not callable(getattr(net[0], "gelu", None))
        or not isinstance(net[1], torch.nn.Dropout)
        or not isinstance(net[2], linear)
    ):
        raise RuntimeError(
            "the Wan feed-forward is not `GELU projection, dropout, linear` any more: the installed "
            "Diffusers builds another block than this runtime runs"
        )

    class RowChunkedFeedForward(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = net

        @staticmethod
        def _weight(layer: Any, dtype: Any) -> tuple[Any, Any]:
            if isinstance(layer, PackedLinear):
                bias = None if layer.bias is None else layer.bias.to(dtype)
                return layer.dense_weight(dtype), bias
            return layer.weight, layer.bias

        def forward(self, hidden_states: Any) -> Any:
            rows = hidden_states.shape[1]
            if rows <= FEED_FORWARD_ROWS:
                return feed_forward(hidden_states)
            dtype = hidden_states.dtype
            widen_weight, widen_bias = self._weight(self.net[0].proj, dtype)
            narrow_weight, narrow_bias = self._weight(self.net[2], dtype)
            out = hidden_states.new_empty((*hidden_states.shape[:-1], narrow_weight.shape[0]))
            for start in range(0, rows, FEED_FORWARD_ROWS):
                piece = hidden_states[:, start : start + FEED_FORWARD_ROWS]
                piece = self.net[0].gelu(F.linear(piece, widen_weight, widen_bias))
                out[:, start : start + FEED_FORWARD_ROWS] = F.linear(
                    piece, narrow_weight, narrow_bias
                )
            return out

    return RowChunkedFeedForward()


@dataclass(eq=False)
class _Spare:
    """Device buffers one visiting block at a time is copied into (see `WanTransformer._spare`)."""

    shapes: list[Any]
    tensors: list[Any]
    busy: bool = False
    free: Any = None  # the event after the computation that last read them


class HostBlocks:
    """The blocks of one expert that visit a device, held once in host memory for every copy.

    Each block is the tensors of its module tree by path, as they are computed with (a plain
    linear's adapter already merged in). They are page-locked while the process is within its
    limit (`PageLocked`), else views of the weight files. Both copies of a transformer that
    runs one guidance evaluation per device read the same host tensors.
    """

    def __init__(self, expert: str):
        self.expert = expert
        self.blocks: dict[int, dict[str, Any]] = {}
        self.locked_bytes = 0
        self._guard = threading.Lock()

    def __contains__(self, index: int) -> bool:
        return index in self.blocks

    def get(self, index: int) -> dict[str, Any] | None:
        return self.blocks.get(index)

    def put(self, index: int, tensors: dict[str, Any]) -> bool:
        """Keep block `index`; False (and nothing kept) when another copy put it first."""
        from .packed_weights import PageLocked

        with self._guard:
            if index in self.blocks:
                return False
            self.blocks[index] = tensors
            self.locked_bytes += sum(
                tensor.numel() * tensor.element_size()
                for tensor in tensors.values()
                if PageLocked.owns(tensor)
            )
            return True

    @property
    def nbytes(self) -> int:
        return sum(
            tensor.numel() * tensor.element_size()
            for tensors in self.blocks.values()
            for tensor in tensors.values()
        )

    def where(self) -> str:
        if not self.blocks:
            return "none"
        pinned = self.locked_bytes
        return "pinned" if pinned >= self.nbytes else ("mapped" if not pinned else "pinned+mapped")

    def clear(self) -> None:
        from .packed_weights import PageLocked

        with self._guard:
            for tensors in self.blocks.values():
                for tensor in tensors.values():
                    PageLocked.free(tensor)  # a view of a weight file is not a piece: ignored
            self.blocks.clear()
            self.locked_bytes = 0


def _placeholder(owner: Any, name: str, tensor: Any) -> Any:
    """What a slot holds while its block is away: nothing for a packed module, else an empty
    tensor of the same shape (the shapes of plain modules are kept for the next load)."""
    import torch

    if getattr(owner, "TENSOR_NAMES", None) is not None:
        return None
    return torch.empty(tensor.shape, dtype=tensor.dtype, device="meta")


_COPY_STREAMS: dict[Any, Any] = {}
_COPY_STREAMS_GUARD = threading.Lock()


def _copy_streams(devices: Sequence[Any]) -> dict[Any, Any]:
    """One copy stream per CUDA device for the process, made at its first use."""
    import torch

    with _COPY_STREAMS_GUARD:
        for device in devices:
            device = torch.device(device)
            if device not in _COPY_STREAMS:
                _COPY_STREAMS[device] = torch.cuda.Stream(device=device)
        return {torch.device(device): _COPY_STREAMS[torch.device(device)] for device in devices}


class _DeviceTurns:
    """Holds one device's lock at a time for an evaluation that walks the devices in order.

    Two evaluations of a transformer whose blocks are spread over the devices then overlap: the
    second enters a device when the first has left it. Without locks it does nothing.
    """

    def __init__(self, locks: Sequence[Any] | None, slots: Sequence[int]):
        self.locks = locks
        self.slots = slots
        self.held: Any = None

    def take(self, position: int) -> None:
        if self.locks is None:
            return
        lock = self.locks[self.slots[position]]
        if lock is self.held:
            return
        self.release()
        lock.acquire()
        self.held = lock

    def release(self) -> None:
        if self.held is not None:
            self.held.release()
            self.held = None


class WanTransformer:
    """One Wan transformer: the Diffusers model, its blocks placed on devices within a byte budget."""

    def __init__(
        self,
        weights: WanWeights,
        name: str,
        dtype: Any,
        *,
        log: Callable[[str], None] | None = None,
    ):
        from accelerate import init_empty_weights
        from diffusers import WanTransformer3DModel

        from . import packed_weights as pw

        self.pw = pw
        self.weights = weights
        self.name = name
        self.dtype = dtype
        self.log = log or (lambda message: None)
        self.store = weights.store(name)
        self.packaged = bool(self.store.is_package)
        self.config = weights.transformer_config(name)
        with init_empty_weights():
            model = WanTransformer3DModel.from_config(self.config)
        self.model = model.eval()
        self._fp32_names = set(WanTransformer3DModel._keep_in_fp32_modules or ())
        self._pack_linears()
        self._check_keys()
        for block in model.blocks:
            block.ffn = _row_chunked_feed_forward(block.ffn)

        self._deltas: dict[str, list[Any]] = {}
        self.devices: list[Any] = []
        self.slots: list[int] = []
        self.host = "pinned"
        self.block_position: list[int] = []
        self.resident: list[bool] = []
        # Per visiting block: (owner, name, host tensor, what the slot holds while it is away).
        self._host_tensors: dict[int, list[tuple[Any, str, Any, Any]]] = {}
        self.host_blocks: HostBlocks | None = None
        self._own_host = False
        self._streams: dict[Any, Any] = {}  # per CUDA device: the stream visiting blocks arrive on
        self.on_cuda = False
        self.spare_buffers = True  # visitors arrive in buffers allocated once per device
        self.visitors = 1
        self._spares: dict[Any, list[_Spare]] = {}
        self._spare_guard = threading.Lock()
        self._evicted: set[int] = set()
        self.loaded = False

        self._weight_bytes = [
            self._held_bytes(f"blocks.{index}.") for index in range(len(model.blocks))
        ]
        self.entry_bytes = sum(self._held_bytes(prefix) for prefix in self.ENTRY_PARTS)
        self.exit_bytes = self._held_bytes("proj_out.")
        self.set_deltas({})

    # ------------------------------------------------------------------ loading

    # What every evaluation reads first, on the first device; `proj_out` sits with the last block.
    ENTRY_PARTS = ("patch_embedding.", "condition_embedder.", "scale_shift_table")
    # The rotary tables: a package stores them, the Diffusers model builds its own.
    COMPUTED_KEYS = ("rope.freqs_cos", "rope.freqs_sin")

    def _key(self, path: str) -> str:
        return transformer_package_key(path) if self.packaged else path

    def _dtype_of(self, path: str) -> Any:
        import torch

        # The reference keeps these modules in float32 whatever dtype the model is loaded at.
        return torch.float32 if self._fp32_names.intersection(path.split(".")) else self.dtype

    def _pack_linears(self) -> None:
        """Replace every linear the store holds packed by its packed module (`pack_linears`, with
        the package's own names for the feed-forward).

        Only linears are asked for: a package's `ffn.net.0` is the linear inside the module
        Diffusers has at that path. A packed tensor no linear reads is found by `_check_keys`.
        """
        import torch

        pw = self.pw
        for path, module in list(self.model.named_modules()):
            if not isinstance(module, torch.nn.Linear):
                continue
            key = self._key(f"{path}.weight")[: -len(".weight")]
            if not self.store.is_packed(key):
                continue
            if path.startswith("condition_embedder.time_embedder."):
                raise CapabilityNotSupportedError(
                    f"the package stores {key!r} packed; the reference reads the dtype of the "
                    "timestep embedder from its weights, so this runtime needs it unpacked (as "
                    "the 8-bit packages keep it).",
                    field="model",
                )
            packed = pw.PackedLinear(
                module.in_features,
                module.out_features,
                self.store.bits_of(key),
                bias=module.bias is not None,
            )
            pw.replace_module(self.model, path, packed)

    def _check_keys(self) -> None:
        """Every tensor the model reads is in the weights, and the weights hold nothing else."""
        expected = {self._key(path) for path, _, _ in self.pw.tensor_slots(self.model)}
        held = set(self.store.keys()) - set(self.COMPUTED_KEYS)
        missing, extra = sorted(expected - held), sorted(held - expected)
        if missing or extra:
            raise ValueError(
                f"{self.name} of {str(self.weights.root)!r} does not hold the Wan transformer "
                f"this runtime builds: {len(missing)} tensors are missing (first: {missing[:3]}) "
                f"and {len(extra)} are not read (first: {extra[:3]})."
            )

    def _held_bytes(self, prefix: str) -> int:
        """What the tensors under a path prefix cost in memory once loaded: packed tensors as
        stored, the others at the dtype they run at."""
        import torch

        store = self.store
        total = 0
        for path, owner, _ in self.pw.tensor_slots(self.model):
            if not path.startswith(prefix):
                continue
            key = self._key(path)
            floating = store.dtype_name(key) in ("F16", "BF16", "F32", "F64")
            if isinstance(owner, self.pw.PackedLinear) or not floating:
                total += store.nbytes([key])
            else:
                element = torch.empty((), dtype=self._dtype_of(path)).element_size()
                total += _numel(store.shape(key)) * element
        return total

    def set_deltas(self, deltas: dict[str, list[Any]]) -> None:
        """The adapters this transformer runs with, as low-rank deltas by the module they train."""
        if self.loaded:
            raise RuntimeError("adapters are set before the transformer is loaded")
        self._deltas = deltas
        self.block_bytes = [
            size + self._delta_bytes(f"blocks.{index}.")
            for index, size in enumerate(self._weight_bytes)
        ]
        self.whole_bytes = sum(self.block_bytes) + self.entry_bytes + self.exit_bytes

    def _delta_bytes(self, prefix: str) -> int:
        return sum(
            (delta.down.numel() + delta.up.numel()) * delta.down.element_size()
            for path, deltas in self._deltas.items()
            if path.startswith(prefix)
            for delta in deltas
        )

    def adapter_targets(self) -> set[str]:
        import torch

        return {
            path
            for path, module in self.model.named_modules()
            if isinstance(module, (self.pw.PackedLinear, torch.nn.Linear))
        }

    def _load(
        self,
        module: Any,
        prefix: str,
        device: Any,
        *,
        skip: Callable[[str], bool] | None = None,
        mapped: bool = False,
        pin: bool = False,
    ) -> int:
        return self.pw.load_tensors(
            module,
            self.store,
            "",
            device,
            dtype=lambda path: self._dtype_of(prefix + path),
            transform=(lambda path, tensor: transformer_from_package(prefix + path, tensor))
            if self.packaged
            else None,
            key_of=lambda path: self._key(prefix + path),
            skip=skip,
            mapped=mapped,
            pin=pin,
        )

    def layout(
        self, device_count: int, budgets: Sequence[int] | None, *, on_cuda: bool
    ) -> tuple[list[int], list[bool]]:
        """Where `load` puts each block for these budgets: its device, and whether it stays."""
        if budgets is not None:
            # The parts that are not blocks take their room first.
            budgets = [int(budget) for budget in budgets]
            budgets[0] -= self.entry_bytes
            budgets[-1] -= self.exit_bytes
        # On a device at once: the visiting block that computes and the next one arriving, for
        # each of the two evaluations that may share a device of a split transformer.
        visitors = (2 if device_count == 1 else 4) if on_cuda else 1
        return place_blocks(self.block_bytes, budgets, device_count, visitors=visitors)

    def load(
        self,
        devices: Sequence[Any],
        budgets: Sequence[int] | None = None,
        *,
        host: str = "pinned",
        slots: Sequence[int] | None = None,
        host_blocks: HostBlocks | None = None,
        streams: dict[Any, Any] | None = None,
    ) -> None:
        """Bring the transformer onto `devices`: the small parts every evaluation uses, then the
        blocks, each on its device while the budget of that device lasts.

        `slots` are the positions of `devices` in the pipeline's device list (the lock each one
        takes its turn with). `host` is where a block that does not stay waits: `pinned`
        (page-locked memory) or `mapped` (the weight files). `host_blocks` is the host copy of
        the visiting blocks, shared with another copy of the same expert (and blocks found
        there are not read from the files again); without it the transformer keeps its own.
        """
        import torch

        if self.loaded:
            self.release()
        self.store.require_unchanged()
        started = time.perf_counter()
        self.devices = [torch.device(device) for device in devices]
        self.slots = list(slots) if slots is not None else list(range(len(self.devices)))
        self.host = host
        self.on_cuda = all(device.type == "cuda" for device in self.devices)
        self._own_host = host_blocks is None
        self.host_blocks = HostBlocks(self.name) if host_blocks is None else host_blocks
        # A visiting block is copied on a stream of its own while the block before it computes.
        # The copy streams are the pipeline's (`streams`), made once per device: PyTorch hands
        # streams out from a pool of 32 per device in turn, so a stream made per load would in
        # time be one another copy (of this process) also queues on.
        if self.on_cuda:
            if streams is None:
                streams = _copy_streams(self.devices)
            self._streams = {device: streams[device] for device in set(self.devices)}
        else:
            self._streams = {}
        self.block_position, self.resident = self.layout(
            len(self.devices), budgets, on_cuda=self.on_cuda
        )
        self.visitors = (2 if len(self.devices) == 1 else 4) if self.on_cuda else 1
        model, entry = self.model, self.devices[0]
        exit_ = self.devices[self.block_position[-1]]
        self._load(model.patch_embedding, "patch_embedding.", entry)
        self._load(model.condition_embedder, "condition_embedder.", entry)
        self._attach_deltas(model.condition_embedder, "condition_embedder.", entry)
        self._load(model, "", entry, skip=lambda path: path != "scale_shift_table")
        self._load(model.proj_out, "proj_out.", exit_)
        self._attach_deltas(model.proj_out, "proj_out.", exit_)
        self.pw.move_computed_buffers(model.rope, entry)
        for index in range(len(model.blocks)):
            self._load_block(index, resident=self.resident[index])
        self.loaded = True
        self._log_placement(time.perf_counter() - started)

    def _log_placement(self, seconds: float) -> None:
        visiting = len(self.resident) - sum(self.resident)
        self.log(
            f"{self.name}: {sum(self.resident)} blocks on "
            f"{', '.join(str(device) for device in self.devices)}"
            + (
                f", {visiting} visiting from {self.host_blocks.where()} host memory "
                f"({self.host_blocks.nbytes / GIB:.1f} GiB held for every copy)"
                if visiting
                else ""
            )
            + f" ({seconds:.1f}s)"
        )

    @staticmethod
    def _slot_tensor(owner: Any, name: str) -> Any:
        return owner._parameters[name] if name in owner._parameters else owner._buffers[name]

    def _load_block(self, index: int, *, resident: bool) -> None:
        """Give block `index` its tensors: on its device when it stays, else in the host copy
        (read once for every copy of the expert) with empty slots until it visits."""
        import torch

        pw = self.pw
        block = self.model.blocks[index]
        prefix = f"blocks.{index}."
        device = self.devices[self.block_position[index]]
        held = self.host_blocks.get(index)
        if resident:
            if held is None:
                self._load(block, prefix, device)
                self._attach_deltas(block, prefix, device)
            else:
                # The host copy is already as it computes (a plain linear's adapter merged in).
                for path, owner, name in list(pw.tensor_slots(block)):
                    pw.assign_tensor(owner, name, held[path].to(device, non_blocking=True))
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                self._attach_deltas(block, prefix, device, merge=False)
            self._host_tensors.pop(index, None)
            return
        if held is None:
            self._load(
                block,
                prefix,
                "cpu",
                mapped=self.host == "mapped",
                pin=self.host == "pinned" and self.on_cuda,
            )
            self._attach_deltas(block, prefix, device)
            tensors = {
                path: self._slot_tensor(owner, name) for path, owner, name in pw.tensor_slots(block)
            }
            if not self.host_blocks.put(index, tensors):  # another copy read it first
                for tensor in tensors.values():
                    pw.PageLocked.free(tensor)
            held = self.host_blocks.get(index)
        else:
            self._attach_deltas(block, prefix, device, merge=False)
        entries = []
        for path, owner, name in list(pw.tensor_slots(block)):
            placeholder = _placeholder(owner, name, held[path])
            pw.assign_tensor(owner, name, placeholder)
            entries.append((owner, name, held[path], placeholder))
        self._host_tensors[index] = entries

    def preload_host(self, indices: Sequence[int], host_blocks: HostBlocks, *, pin: bool) -> int:
        """Read blocks `indices` into `host_blocks` (page-locked with `pin`) without placing
        anything on a device: what the copies of this expert will find there when they load.
        Returns the bytes read."""
        pw = self.pw
        read = 0
        for index in indices:
            if index in host_blocks:
                continue
            block = self.model.blocks[index]
            prefix = f"blocks.{index}."
            self._load(block, prefix, "cpu", pin=pin)
            self._attach_deltas(block, prefix, None, packed=False)
            tensors = {
                path: self._slot_tensor(owner, name) for path, owner, name in pw.tensor_slots(block)
            }
            if not host_blocks.put(index, tensors):
                for tensor in tensors.values():
                    pw.PageLocked.free(tensor)
            read += sum(tensor.numel() * tensor.element_size() for tensor in tensors.values())
            for path, owner, name in list(pw.tensor_slots(block)):
                pw.assign_tensor(owner, name, _placeholder(owner, name, tensors[path]))
        return read

    def _attach_deltas(
        self, module: Any, prefix: str, device: Any, *, merge: bool = True, packed: bool = True
    ) -> None:
        """Give the linears under `module` their adapters; `device` is where they compute.

        A packed linear keeps its factors beside it, on that device (`packed`); a plain one takes
        them into its weight, where the weight is (`merge`: not when the weight already holds
        them, as a host copy does)."""
        import torch

        from .packed_weights import LowRankDelta, PackedLinear, PageLocked

        if not self._deltas:
            return
        for path, child in module.named_modules():
            deltas = self._deltas.get(f"{prefix}{path}" if path else prefix.rstrip("."))
            if not deltas:
                continue
            if isinstance(child, PackedLinear):
                if packed:
                    # The factors wait on the device the layer computes on, also when it visits.
                    child.deltas = [
                        LowRankDelta(d.down.to(device), d.up.to(device), d.scale) for d in deltas
                    ]
            elif isinstance(child, torch.nn.Linear) and merge:
                # A plain layer takes the adapter into its weight once, where the weight is. The
                # sum is a new tensor: the weight may be a read-only view of its file.
                old = child.weight.data
                weight = old.to(torch.float32, copy=True)
                for delta in deltas:
                    weight.addmm_(delta.up.to(weight), delta.down.to(weight), alpha=delta.scale)
                weight = weight.to(old.dtype)
                if PageLocked.free(old):  # its piece of page-locked memory takes the sum instead
                    weight = PageLocked.hold(weight)
                child.weight.data = weight

    def _release(self, module: Any) -> None:
        """Drop the tensors under `module`, and the adapter factors its packed linears hold."""
        self.pw.release_tensors(module)
        for child in module.modules():
            if isinstance(child, self.pw.PackedLinear):
                child.deltas = []

    def _spare(self, device: Any, entries: list[tuple[Any, str, Any, Any]]) -> _Spare | None:
        """A free spare buffer of `device` shaped like `entries`, or None to allocate the copies.

        Each CUDA device keeps buffers for its visitors (as many as `layout` kept room for),
        allocated once and filled again for every visit: blocks arriving into fresh allocations
        made the caching allocator return and ask the driver for memory on both devices at once,
        which held both back. A buffer is free again once the computation that read it is done.
        """
        import torch

        shapes = [(tensor.shape, tensor.dtype) for _, _, tensor, _ in entries]
        with self._spare_guard:
            spares = self._spares.setdefault(device, [])
            while True:
                for spare in spares:
                    if not spare.busy and spare.shapes == shapes:
                        if spare.free is None or spare.free.query():
                            spare.busy = True
                            return spare
                if len(spares) < self.visitors:
                    spare = _Spare(
                        shapes,
                        [torch.empty(shape, dtype=dtype, device=device) for shape, dtype in shapes],
                    )
                    spare.busy = True
                    spares.append(spare)
                    return spare
                if all(spare.busy or spare.shapes != shapes for spare in spares):
                    return None  # every buffer is taken: allocate this visit's copies
                self._spare_guard.release()
                try:
                    time.sleep(0.0005)  # a buffer the device is still reading
                finally:
                    self._spare_guard.acquire()

    def _fetch(self, index: int) -> tuple[list[Any], Any, _Spare | None]:
        """Start copying visiting block `index` to its device: on the device's copy stream, so
        that the copy runs while the device computes. Returns the copies, the event that marks
        their end (None when the copy is done at return) and the spare buffer they are in."""
        import torch

        device = self.devices[self.block_position[index]]
        entries = self._host_tensors[index]
        stream = self._streams.get(device)
        if stream is None:
            return [tensor.to(device) for _, _, tensor, _ in entries], None, None
        with torch.cuda.stream(stream):
            # A buffer is allocated on the copy stream: memory of the compute stream may still
            # be read by work queued there, which a copy on another stream would overwrite.
            spare = self._spare(device, entries) if self.spare_buffers else None
            if spare is None:
                copies = [tensor.to(device, non_blocking=True) for _, _, tensor, _ in entries]
            else:
                copies = spare.tensors
                for target, (_, _, tensor, _) in zip(copies, entries):
                    target.copy_(tensor, non_blocking=True)
            done = torch.cuda.Event()
            done.record(stream)
        return copies, done, spare

    def _arrive(self, index: int, fetched: tuple[list[Any], Any, _Spare | None]) -> None:
        """Put the copies of block `index` in its slots, once they have arrived."""
        import torch

        copies, done, spare = fetched
        if done is not None:
            device = self.devices[self.block_position[index]]
            compute = torch.cuda.current_stream(device)
            # Settled on the host: a stream told to wait for another stream's event is released
            # late under Windows (WDDM). The copy began while the block before computed, so it
            # is usually over by the time this block is enqueued.
            while not done.query():
                time.sleep(0.0002)
            if spare is None:
                for tensor in copies:
                    # Memory of the copy stream, used on the compute stream: it is not handed
                    # out again before the computation that reads it is done.
                    tensor.record_stream(compute)
        for (owner, name, _, _), tensor in zip(self._host_tensors[index], copies):
            self.pw.assign_tensor(owner, name, tensor)

    def _leave(self, index: int, spare: _Spare | None = None) -> None:
        import torch

        for owner, name, _, placeholder in self._host_tensors[index]:
            self.pw.assign_tensor(owner, name, placeholder)
        if spare is not None:
            device = self.devices[self.block_position[index]]
            free = torch.cuda.Event()
            free.record(torch.cuda.current_stream(device))
            with self._spare_guard:
                spare.free = free
                spare.busy = False

    def _send_away(self, index: int) -> None:
        """Turn resident block `index` into a visiting one: into the host copy (from the device,
        page-locked, while the process is within its limit; else from the files), off the device."""
        import torch

        from .packed_weights import PageLocked

        pw = self.pw
        block = self.model.blocks[index]
        if index not in self.host_blocks and self.host == "pinned" and self.on_cuda:
            tensors = {
                path: self._slot_tensor(owner, name) for path, owner, name in pw.tensor_slots(block)
            }
            held: dict[str, Any] | None = {}
            for path, tensor in tensors.items():
                piece = PageLocked.allocate(tensor.numel() * tensor.element_size())
                if piece is None:  # no room: the block is read from its files instead
                    # The copies already started write into their pieces: done before they go.
                    torch.cuda.synchronize(self.devices[self.block_position[index]])
                    for copy in held.values():
                        PageLocked.free(copy)
                    held = None
                    break
                copy = piece.view(tensor.dtype).reshape(tensor.shape)
                copy.copy_(tensor.detach(), non_blocking=True)
                held[path] = copy
            if held is not None:
                torch.cuda.synchronize(self.devices[self.block_position[index]])
                # `HostBlocks.clear` gives the pieces back.
                self.host_blocks.put(index, held)
        self._release(block)
        self._load_block(index, resident=False)

    def make_room(self, device: Any, needed_bytes: int) -> int:
        """Turn resident blocks of `device` into visiting ones, last first, until `needed_bytes`
        are free on it. Returns how many changed; `restore` brings them back."""
        import torch

        device = torch.device(device)
        if device.type != "cuda" or not self.loaded:
            return 0
        sent = 0
        for index in reversed(range(len(self.resident))):
            torch.cuda.empty_cache()
            if torch.cuda.mem_get_info(device)[0] >= needed_bytes:
                break
            if self.resident[index] and self.devices[self.block_position[index]] == device:
                self._send_away(index)
                self.resident[index] = False
                self._evicted.add(index)
                sent += 1
        torch.cuda.empty_cache()
        return sent

    def restore(self) -> None:
        """Bring back the blocks `make_room` sent away (from the host copy when it holds them)."""
        for index in sorted(self._evicted):
            self.resident[index] = True
            self._load_block(index, resident=True)
        self._evicted = set()

    def release(self) -> None:
        import torch

        if self.on_cuda:
            # Nothing queued (a copy from the host copy, a block reading a spare buffer) may
            # still use what is released below, also when an evaluation failed half-way.
            for device in set(self.devices):
                torch.cuda.synchronize(device)
        for index in list(self._host_tensors):
            self._leave(index)
        self._release(self.model)
        self._host_tensors.clear()
        if self.host_blocks is not None and self._own_host:
            self.host_blocks.clear()
        self.host_blocks = None
        self._streams = {}
        self._spares = {}
        self._evicted = set()
        self.loaded = False
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------ forward

    def forward(
        self,
        hidden_states: Any,
        timestep: Any,
        encoder_hidden_states: Any,
        locks: Sequence[Any] | None = None,
    ) -> Any:
        """One evaluation: `WanTransformer3DModel.forward`, each block run where it is placed.

        `timestep` is `(batch,)`, or `(batch, tokens)` for TI2V-5B. The per-token form is
        reduced to its runs of equal timesteps (one for text-to-video, two with a keyframe)
        before anything is computed from it. With `locks`, the evaluation holds the lock of the
        device it is computing on.
        """
        import torch

        if not self.loaded:
            raise RuntimeError(f"{self.name} is not on a device; load it first")
        model, devices = self.model, self.devices
        # Visiting blocks in order; each one's copy starts when the one before it arrives.
        visiting = [index for index, stays in enumerate(self.resident) if not stays]
        following = dict(zip(visiting, visiting[1:]))
        fetched: dict[int, Any] = {}
        if visiting:
            fetched[visiting[0]] = self._fetch(visiting[0])
        turns = _DeviceTurns(locks, self.slots)
        try:
            turns.take(0)
            entry = devices[0]
            hidden_states = hidden_states.to(entry)
            batch_size, _, num_frames, height, width = hidden_states.shape
            p_t, p_h, p_w = model.config.patch_size
            if batch_size != 1:
                raise ValueError("a Wan evaluation here takes one clip at a time")

            rotary_emb = model.rope(hidden_states)
            hidden_states = model.patch_embedding(hidden_states)
            hidden_states = hidden_states.flatten(2).transpose(1, 2).contiguous()

            timestep = timestep.to(entry)
            counts = None
            if timestep.ndim == 2:
                timestep, counts = torch.unique_consecutive(timestep[0], return_counts=True)
                if timestep.numel() == 1:
                    counts = None  # one timestep for every token: the reference's `(batch,)` form
            temb, timestep_proj, encoder_hidden_states, _ = model.condition_embedder(
                timestep,
                encoder_hidden_states.to(entry),
                None,
                timestep_seq_len=None if counts is None else int(counts.numel()),
            )
            timestep_proj = timestep_proj.unflatten(-1, (6, -1))

            aux = {0: (encoder_hidden_states, timestep_proj, rotary_emb, counts)}
            position = 0
            for index, block in enumerate(model.blocks):
                target = self.block_position[index]
                if target != position:
                    turns.take(target)
                    hidden_states = hidden_states.to(devices[target])
                    position = target
                if position not in aux:
                    device = devices[position]
                    aux[position] = (
                        encoder_hidden_states.to(device),
                        timestep_proj.to(device),
                        tuple(part.to(device) for part in rotary_emb),
                        None if counts is None else counts.to(device),
                    )
                context, modulation, rotary, runs = aux[position]
                away = not self.resident[index]
                if away:
                    arriving = fetched.pop(index, None) or self._fetch(index)
                    self._arrive(index, arriving)
                try:
                    if runs is None:
                        hidden_states = block(hidden_states, context, modulation, rotary)
                    else:
                        hidden_states = _block_with_timestep_runs(
                            block, hidden_states, context, modulation, rotary, runs
                        )
                finally:
                    if away:
                        self._leave(index, arriving[2])
                if away:
                    # The next visitor's copy starts once this block is queued on the device, and
                    # runs while it computes.
                    after = following.get(index)
                    if after is not None and after not in fetched:
                        fetched[after] = self._fetch(after)

            # Output norm, projection and unpatchify, as the reference writes them.
            if counts is None:
                shift, scale = (model.scale_shift_table.to(temb.device) + temb.unsqueeze(1)).chunk(
                    2, dim=1
                )
            else:
                shift, scale = (
                    model.scale_shift_table.unsqueeze(0).to(temb.device) + temb.unsqueeze(2)
                ).chunk(2, dim=2)
                shift = shift.squeeze(2).repeat_interleave(counts, dim=1)
                scale = scale.squeeze(2).repeat_interleave(counts, dim=1)
            shift = shift.to(hidden_states.device)
            scale = scale.to(hidden_states.device)
            hidden_states = (model.norm_out(hidden_states.float()) * (1 + scale) + shift).type_as(
                hidden_states
            )
            hidden_states = model.proj_out(hidden_states)
            hidden_states = hidden_states.reshape(
                batch_size, num_frames // p_t, height // p_h, width // p_w, p_t, p_h, p_w, -1
            )
            hidden_states = hidden_states.permute(0, 7, 1, 4, 2, 5, 3, 6)
            return hidden_states.flatten(6, 7).flatten(4, 5).flatten(2, 3)
        finally:
            turns.release()
            # Copies started for blocks this evaluation did not reach (it failed): their spare
            # buffers are free once the copies are done.
            for _, done, spare in fetched.values():
                if spare is not None:
                    with self._spare_guard:
                        spare.free = done
                        spare.busy = False


# --------------------------------------------------------------------------- autoencoder


def decode_tiles(
    latent_height: int, latent_width: int, ratio: int, max_tile_pixels: float, overlap: int = 64
) -> tuple[int, int, int, int] | None:
    """The tiles of the autoencoder's tiled decode that fit in `max_tile_pixels` each and decode
    the least area in all: `(tile_height, tile_width, stride_height, stride_width)` in pixels,
    as `AutoencoderKLWan.enable_tiling` takes them, or None when the whole canvas fits.

    Neighbouring tiles overlap by `overlap` pixels, over which they are blended (the
    autoencoder's own default: 256-pixel tiles every 192 pixels, which decodes 1.8 times the
    canvas; a few large tiles decode 1.1 to 1.3 times it). When not even the smallest tile fits,
    the smallest is returned.
    """
    margin = max(1, overlap // ratio)
    best: tuple[float, int, tuple[int, int, int, int] | None] | None = None
    smallest: tuple[int, tuple[int, int, int, int] | None] | None = None
    for rows in range(1, latent_height + 1):
        stride_h = -(-latent_height // rows)
        if rows > 1 and -(-latent_height // stride_h) != rows:
            continue  # the same tiles as fewer rows
        tile_h = min(latent_height, stride_h + (margin if rows > 1 else 0))
        for columns in range(1, latent_width + 1):
            stride_w = -(-latent_width // columns)
            if columns > 1 and -(-latent_width // stride_w) != columns:
                continue
            tile_w = min(latent_width, stride_w + (margin if columns > 1 else 0))
            pixels = tile_h * tile_w * ratio * ratio
            spec = (
                None
                if rows == columns == 1
                else (tile_h * ratio, tile_w * ratio, stride_h * ratio, stride_w * ratio)
            )
            if smallest is None or pixels < smallest[0]:
                smallest = (pixels, spec)
            if pixels > max_tile_pixels:
                continue
            area = rows * columns * pixels
            key = (area, rows * columns)
            if best is None or key < (best[0], best[1]):
                best = (area, rows * columns, spec)
    if best is not None:
        return best[2]
    return smallest[1] if smallest is not None else None


class WanAutoencoder:
    """The video autoencoder, read at its use, from the official layout or from a package."""

    ENCODER_PARTS = ("encoder.", "quant_conv.")
    DECODER_PARTS = ("decoder.", "post_quant_conv.")

    def __init__(self, weights: WanWeights, dtype: Any):
        self.weights = weights
        self.dtype = dtype
        self.model: Any = None
        self.device: Any = None
        self._parts: set[str] = set()
        self._layout: dict[str, tuple[str, tuple[int, ...] | None]] | None = None

    def skeleton(self) -> Any:
        """The model without weights; its configuration is what the pipelines read from it."""
        if self.model is None:
            from accelerate import init_empty_weights
            from diffusers import AutoencoderKLWan

            with init_empty_weights():
                model = AutoencoderKLWan.from_config(self.weights.autoencoder_config())
            self.model = model.eval()
            self._check_keys()
        return self.model

    def _package_layout(self) -> dict[str, tuple[str, tuple[int, ...] | None]]:
        if self._layout is None:
            self._layout = autoencoder_package_layout(self.skeleton())
        return self._layout

    def _key(self, path: str) -> str:
        if self.weights.is_package("vae"):
            return self._package_layout()[path][0]
        return path

    def _from_package(self, path: str, tensor: Any) -> Any:
        permutation = self._package_layout()[path][1]
        return _channels_first(tensor, permutation) if permutation else tensor

    def _check_keys(self) -> None:
        from .packed_weights import tensor_slots

        store = self.weights.store("vae")
        expected = {self._key(path) for path, _, _ in tensor_slots(self.model)}
        held = set(store.keys())
        missing, extra = sorted(expected - held), sorted(held - expected)
        if missing or extra:
            raise ValueError(
                f"vae of {str(self.weights.root)!r} does not hold the "
                f"{self.weights.kind.autoencoder} autoencoder this runtime builds: {len(missing)} "
                f"tensors are missing (first: {missing[:3]}) and {len(extra)} are not read "
                f"(first: {extra[:3]})."
            )

    def geometry(self) -> dict[str, int]:
        config = self.skeleton().config
        return {
            "spatial_ratio": int(config.scale_factor_spatial),
            "temporal_ratio": int(config.scale_factor_temporal),
            "latent_channels": int(config.z_dim),
        }

    def part_bytes(self, part: str) -> int:
        """What `part` (`encoder` or `decoder`) costs in memory at the dtype it runs at."""
        import torch

        from .packed_weights import tensor_slots

        store = self.weights.store("vae")
        prefixes = self.ENCODER_PARTS if part == "encoder" else self.DECODER_PARTS
        element = torch.empty((), dtype=self.dtype).element_size()
        return sum(
            _numel(store.shape(self._key(path))) * element
            for path, _, _ in tensor_slots(self.skeleton())
            if path.startswith(prefixes)
        )

    def load(self, parts: Sequence[str], device: Any) -> Any:
        """The autoencoder with `parts` (`encoder` and/or `decoder`) in memory on `device`."""
        import torch

        from . import packed_weights as pw

        model = self.skeleton()
        device = torch.device(device)
        if self.device is not None and self.device != device:
            self.release()
        wanted = set(parts) - self._parts
        if wanted:
            store = self.weights.store("vae")
            store.require_unchanged()
            packaged = store.is_package
            prefixes = tuple(
                prefix
                for part in wanted
                for prefix in (self.ENCODER_PARTS if part == "encoder" else self.DECODER_PARTS)
            )
            pw.load_tensors(
                model,
                store,
                "",
                device,
                dtype=self.dtype,
                transform=self._from_package if packaged else None,
                key_of=self._key,
                skip=lambda path: not path.startswith(prefixes),
            )
            pw.move_computed_buffers(model, device)
            self._parts |= wanted
            self.device = device
        return model

    def release(self) -> None:
        import torch

        from . import packed_weights as pw

        if self.model is not None and self._parts:
            pw.release_tensors(self.model)
        self._parts = set()
        self.device = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# --------------------------------------------------------------------------- pipeline


@dataclass
class _Placement:
    """The transformer that is on the devices now, and how."""

    expert: str
    mode: str  # "replicas", "split" or "single"
    transformers: list[WanTransformer]
    tokens: int
    host_blocks: HostBlocks | None = None


class WanTorchPipeline:
    """A prompt, and a first frame where the model takes one, to a clip."""

    MEMORY_MODES = ("default", "low", "lowest")
    # What an evaluation needs on a device beside the weights it finds there: the activations
    # (per token and channel of the transformer's width) and the allocator's slack. On top of it
    # `STEP_FREE_BYTES` stay free at the end of every step: a card within about half a GiB of
    # full makes Windows move allocations to shared memory, and everything slows down several
    # times. With the working room alone, T2V-A14B on two 16 GB cards ended its steps with 1.0
    # to 1.4 GiB free; with 22 bytes per token and channel, 2.3 GiB at 832x480 and 81 frames
    # (32,760 tokens) and 1.2 GiB at 1280x720 (75,600 tokens), hence 27.
    WORKING_BYTES_FIXED = int(1.5 * GIB)
    WORKING_BYTES_PER_TOKEN_CHANNEL = 27
    STEP_FREE_BYTES = int(2.5 * GIB)
    # What the autoencoder's encoder needs beside its weights, per pixel of the keyframe.
    AUTOENCODER_BYTES_PER_PIXEL = 12_000
    # What a float32 decode reserves on its device per pixel of the canvas (or of a tile),
    # beside the weights and the decoded clip; half of it in bfloat16. Measured on an RTX 5070 Ti
    # (the allocator's reserve, which is what the device sees): 33.5 KB for the Wan 2.2
    # autoencoder at 832x480 (16.3 KB in bfloat16 at 1280x704), 32 KB for the Wan 2.1 one.
    DECODE_BYTES_PER_PIXEL = {"wan2.2": 34_000, "wan2.1": 33_000}
    # Room left free on a device: within about half a GiB of full, Windows moves allocations to
    # shared memory and everything slows down several times.
    KEEP_FREE_BYTES = 2 * GIB

    @staticmethod
    def handles(source: Any) -> bool:
        """A folder is Wan 2.2 by what it holds, whatever its name; an id with no folder yet by its name."""
        text = str(source or "").strip()
        if not text:
            return False
        folder = Path(text).expanduser()
        if folder.is_dir():
            return wan_kind_of(folder) is not None
        return text.lower() in WAN_MODEL_NAMES

    @staticmethod
    def require_runtime() -> None:
        _require_torch_stack()

    def __init__(
        self,
        root: str | Path,
        *,
        devices: Sequence[Any] | None = None,
        adapters: Sequence[WanAdapter] | None = None,
        memory_mode: str = "default",
        dtype: Any = None,
        autoencoder_dtype: Any = None,
        device_budget_bytes: Sequence[int] | None = None,
        log: Callable[[str], None] | None = None,
    ):
        """`device_budget_bytes` replaces the measurement of free memory: the bytes of
        transformer weights each device may hold (one figure per device)."""
        _require_torch_stack()
        import torch

        if memory_mode not in self.MEMORY_MODES:
            raise ValueError(f"memory_mode must be one of {self.MEMORY_MODES}, got {memory_mode!r}")
        self.memory_mode = memory_mode
        self.log = log or (lambda message: None)
        self.weights = WanWeights(root)
        self.kind = self.weights.kind
        self.boundary_ratio = self.weights.boundary_ratio
        if devices is None:
            count = torch.cuda.device_count() if torch.cuda.is_available() else 0
            devices = [f"cuda:{index}" for index in range(count)] or ["cpu"]
        self.devices = [torch.device(device) for device in devices]
        if not self.devices:
            raise ValueError("Wan needs at least one device")
        self.on_cuda = all(device.type == "cuda" for device in self.devices)
        if self.on_cuda:
            torch.cuda.init()  # the memory counters of a device exist once CUDA is initialized
        if device_budget_bytes is not None and len(device_budget_bytes) != len(self.devices):
            raise ValueError(
                f"device_budget_bytes needs one figure per device: got {len(device_budget_bytes)} "
                f"for {len(self.devices)} devices"
            )
        self.device_budget_bytes = (
            None if device_budget_bytes is None else [int(value) for value in device_budget_bytes]
        )
        self.dtype = dtype or (torch.bfloat16 if self.on_cuda else torch.float32)
        # The reference decodes in float32 (the model card loads the autoencoder that way).
        self.autoencoder_dtype = autoencoder_dtype or torch.float32
        self.adapters = self._assign_adapters(list(adapters or []))
        self.text_encoder = WanTextEncoder(self.weights, self.dtype, self.log)
        self.autoencoder = WanAutoencoder(self.weights, self.autoencoder_dtype)
        self.concurrent_guidance = True  # run the two evaluations of a guided step on two threads
        # Two devices that cannot hold a whole copy each still hold one each, with the blocks
        # that do not fit visiting from one host copy (None: on CUDA with page-locked visitors).
        self.stream_replicas: bool | None = None
        # Read the next expert's visiting blocks into host memory while the first one computes.
        self.preload_next_expert = True
        self._hosts: dict[str, HostBlocks] = {}  # host copies read ahead, by expert
        self._preloading: tuple[str, Any] | None = None
        self.peaks: dict[str, int] = {}
        self._transformers: dict[tuple[str, int], WanTransformer] = {}
        self._deltas: dict[str, dict[str, list[Any]]] = {}
        self._adapter_reports: dict[str, list[dict[str, Any]]] = {}
        self._placement: _Placement | None = None
        self._locks = [threading.Lock() for _ in self.devices]
        self._pool: Any = None
        geometry = self.autoencoder.geometry()
        config = self.weights.transformer_config("transformer")
        self.patch_size = tuple(config["patch_size"])
        self.latent_channels = geometry["latent_channels"]
        self.spatial_ratio = geometry["spatial_ratio"]
        self.temporal_ratio = geometry["temporal_ratio"]
        self.transformer_width = int(config["num_attention_heads"]) * int(
            config["attention_head_dim"]
        )
        # A canvas survives the autoencoder's compression and is a whole number of patches wide.
        self.grid = self.spatial_ratio * self.patch_size[2]

    def _assign_adapters(self, adapters: list[WanAdapter]) -> dict[str, list[WanAdapter]]:
        assigned: dict[str, list[WanAdapter]] = {name: [] for name in self.weights.experts}
        for adapter in adapters:
            if adapter.expert is None:
                if self.kind.has_two_experts:
                    raise ValueError(
                        f"{self.kind.key} has a high-noise and a low-noise transformer: say which "
                        f"one {adapter.path!r} trains (expert='high_noise' or 'low_noise')."
                    )
                name = "transformer"
            else:
                name = EXPERT_ROLES.get(str(adapter.expert).lower(), "")
                if name not in assigned or (
                    not self.kind.has_two_experts and adapter.expert != "transformer"
                ):
                    valid = (
                        "'high_noise' and 'low_noise'"
                        if self.kind.has_two_experts
                        else "'transformer' (or none)"
                    )
                    raise ValueError(
                        f"{adapter.path!r} names the expert {adapter.expert!r}; {self.kind.key} "
                        f"takes {valid}."
                    )
            assigned[name].append(adapter)
        return assigned

    # ------------------------------------------------------------------ planning

    def plan(
        self,
        width: int | None = None,
        height: int | None = None,
        num_frames: int | None = None,
        steps: int | None = None,
        guidance_scale: float | None = None,
        guidance_scale_2: float | None = None,
        flow_shift: float | None = None,
        fps: float | None = None,
        image: Any = None,
    ) -> WanPlan:
        """The request, with the model's defaults where it is silent, refused where the model
        cannot run it."""
        kind = self.kind
        if image is not None and kind.image == "never":
            raise CapabilityNotSupportedError(
                f"{kind.key} generates from text alone; it takes no first frame. Use "
                "wan2.2-ti2v-5b or wan2.2-i2v-a14b for image-to-video.",
                field="image",
            )
        if image is None and kind.image == "required":
            raise CapabilityNotSupportedError(
                f"{kind.key} animates a first frame; it needs an image. Use wan2.2-ti2v-5b or "
                "wan2.2-t2v-a14b for text-to-video.",
                field="image",
            )
        grid = self.grid
        if (width is None) != (height is None):
            raise ValueError("width and height must be given together, or neither of them.")
        if width is None:
            width, height = kind.width, kind.height
            if image is not None:
                # The model card's rule: the default area at the keyframe's aspect ratio.
                area, aspect = kind.width * kind.height, image.height / image.width
                height = max(grid, round(math.sqrt(area * aspect)) // grid * grid)
                width = max(grid, round(math.sqrt(area / aspect)) // grid * grid)
        width, height = int(width), int(height)
        for name, value in (("width", width), ("height", height)):
            if value <= 0 or value % grid:
                raise CapabilityNotSupportedError(
                    f"{kind.key} {name} must be a positive multiple of {grid}, got {value}.",
                    field=name,
                )
        frames = int(num_frames if num_frames is not None else kind.num_frames)
        if frames < 1 or frames % self.temporal_ratio != 1:
            raise CapabilityNotSupportedError(
                f"{kind.key} generates {self.temporal_ratio}n+1 frames (1, 5, ..., 81, ...), got "
                f"{frames}.",
                field="num_frames",
            )
        steps = int(steps if steps is not None else kind.steps)
        if steps < 1:
            raise CapabilityNotSupportedError("steps must be at least 1.", field="steps")
        guidance = float(guidance_scale if guidance_scale is not None else kind.guidance_scale)
        if guidance_scale_2 is not None and not kind.has_two_experts:
            raise CapabilityNotSupportedError(
                f"{kind.key} has one transformer; guidance_scale_2 is the low-noise expert's "
                "guidance on the A14B models.",
                field="guidance_scale_2",
            )
        if kind.has_two_experts and guidance_scale_2 is None:
            # A request that sets one guidance sets both, as the reference pipeline does; a
            # request that sets none takes the model's two defaults.
            guidance_scale_2 = guidance if guidance_scale is not None else kind.guidance_scale_2
        shift = float(flow_shift if flow_shift is not None else kind.flow_shift)
        if shift <= 0:
            raise CapabilityNotSupportedError("flow_shift must be positive.", field="flow_shift")
        rate = float(fps if fps is not None else kind.fps)
        if rate <= 0:
            raise CapabilityNotSupportedError("fps must be positive.", field="fps")
        latent_frames = (frames - 1) // self.temporal_ratio + 1
        latent_height, latent_width = height // self.spatial_ratio, width // self.spatial_ratio
        patch_t, patch_h, patch_w = self.patch_size
        return WanPlan(
            task="image_to_video" if image is not None else "text_to_video",
            width=width,
            height=height,
            num_frames=frames,
            num_latent_frames=latent_frames,
            latent_height=latent_height,
            latent_width=latent_width,
            tokens=(latent_frames // patch_t)
            * (latent_height // patch_h)
            * (latent_width // patch_w),
            steps=steps,
            guidance_scale=guidance,
            guidance_scale_2=None if guidance_scale_2 is None else float(guidance_scale_2),
            flow_shift=shift,
            fps=rate,
        )

    # ------------------------------------------------------------------ loading

    def _budgets(self, tokens: int) -> list[int] | None:
        """The bytes of transformer weights each device may hold for a request of `tokens`."""
        import torch

        if self.memory_mode == "lowest":
            return [0] * len(self.devices)
        if self.device_budget_bytes is not None:
            return list(self.device_budget_bytes)
        if not self.on_cuda:
            return None
        working = self.WORKING_BYTES_FIXED + self.STEP_FREE_BYTES + (
            self.WORKING_BYTES_PER_TOKEN_CHANNEL * self.transformer_width * tokens
        )
        budgets = []
        for device in self.devices:
            torch.cuda.empty_cache()
            budgets.append(max(0, torch.cuda.mem_get_info(device)[0] - working))
        return budgets

    def _transformer(self, expert: str, replica: int) -> WanTransformer:
        """The structure of one copy of an expert (without weights until it is loaded)."""
        key = (expert, replica)
        if key not in self._transformers:
            transformer = WanTransformer(self.weights, expert, self.dtype, log=self.log)
            if expert not in self._deltas:
                deltas: dict[str, list[Any]] = {}
                reports = []
                for adapter in self.adapters[expert]:
                    read, report = read_adapter(adapter, transformer.adapter_targets(), self.dtype)
                    for path, delta in read.items():
                        deltas.setdefault(path, []).append(delta)
                    reports.append({**report, "expert": expert})
                    if report["unmatched_modules"]:
                        self.log(
                            f"{adapter.path}: {report['unmatched_modules']} entries train nothing "
                            f"this runtime applies (first: {report['first_unmatched']})"
                        )
                self._deltas[expert], self._adapter_reports[expert] = deltas, reports
            transformer.set_deltas(self._deltas[expert])
            self._transformers[key] = transformer
        return self._transformers[key]

    def load_expert(self, expert: str, tokens: int) -> _Placement:
        """Put `expert` on the devices for a request of `tokens` (the other one leaves them)."""
        current = self._placement
        if current is not None and current.expert == expert and tokens <= current.tokens:
            for transformer in current.transformers:
                transformer.restore()
            return current
        self.release_transformers(keep=expert)
        budgets = self._budgets(tokens)
        host = "mapped" if self.memory_mode == "lowest" else "pinned"
        first = self._transformer(expert, 0)
        streaming = self.stream_replicas
        if streaming is None:
            streaming = self.on_cuda and host == "pinned"
        least = None
        if streaming:
            # A copy holds at the least the parts that are not blocks and its visitors.
            visitors = 2 if self.on_cuda else 1
            least = first.entry_bytes + first.exit_bytes + visitors * max(first.block_bytes)
        mode, positions = choose_placement(first.whole_bytes, budgets, len(self.devices), least)
        host_blocks = self._take_host(expert)
        if mode == "replicas":
            transformers = [self._transformer(expert, replica) for replica in range(2)]
            own = [None if budgets is None else [budgets[position]] for position in positions]
            # The blocks that visit either copy are read once, into the host copy; then each
            # device reads the blocks it keeps (from the host copy when it holds them), both
            # devices at the same time.
            visiting = sorted(
                {
                    index
                    for replica in range(2)
                    for index, stays in enumerate(
                        transformers[replica].layout(1, own[replica], on_cuda=self.on_cuda)[1]
                    )
                    if not stays
                }
                - set(host_blocks.blocks)
            )
            if visiting and host == "pinned":
                transformers[0].preload_host(visiting, host_blocks, pin=self.on_cuda)

            def load(replica: int) -> None:
                position = positions[replica]
                transformers[replica].load(
                    [self.devices[position]],
                    own[replica],
                    host=host,
                    slots=[position],
                    host_blocks=host_blocks,
                )

            try:
                if self.on_cuda:
                    from concurrent.futures import ThreadPoolExecutor

                    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="wan-load") as pool:
                        futures = [pool.submit(load, replica) for replica in range(2)]
                    for future in futures:
                        future.result()
                else:
                    for replica in range(2):
                        load(replica)
            except BaseException:
                for transformer in transformers:
                    transformer.release()
                host_blocks.clear()
                raise
        else:
            transformers = [first]
            first.load(self.devices, budgets, host=host, host_blocks=host_blocks)
        self._placement = _Placement(expert, mode, transformers, tokens, host_blocks)
        return self._placement

    def _take_host(self, expert: str) -> HostBlocks:
        """The host copy of `expert`'s visiting blocks: the one read ahead, else an empty one."""
        from .packed_weights import PageLocked

        if self._preloading is not None and self._preloading[0] == expert:
            self._finish_preload()
        host = self._hosts.pop(expert, None) or HostBlocks(expert)
        # A block read ahead beyond the page-lock limit is a view of its files; the expert that
        # computed until now has given its page-locked memory back, so it is read again into it.
        views = [
            index
            for index, tensors in host.blocks.items()
            if self.on_cuda and not all(PageLocked.owns(t) for t in tensors.values())
        ]
        for index in views:
            with host._guard:
                tensors = host.blocks.pop(index)
                for tensor in tensors.values():
                    if PageLocked.free(tensor):
                        host.locked_bytes -= tensor.numel() * tensor.element_size()
        return host

    def _start_preload(self, expert: str, placement: _Placement) -> None:
        """Read `expert`'s blocks that will visit (those that visit the expert on the devices
        now: the two experts have one architecture) into host memory, on a thread of its own,
        while the devices compute."""
        if (
            not self.preload_next_expert
            or self._preloading is not None
            or expert in self._hosts
            or self.memory_mode == "lowest"
        ):
            return
        indices = sorted(
            {
                index
                for transformer in placement.transformers
                for index, stays in enumerate(transformer.resident)
                if not stays
            }
        )
        if not indices:
            return
        structure = self._transformer(expert, 0)
        if structure.loaded:
            return
        host = HostBlocks(expert)
        self._hosts[expert] = host

        def read() -> float:
            started = time.perf_counter()
            done = structure.preload_host(indices, host, pin=self.on_cuda)
            seconds = time.perf_counter() - started
            self.log(
                f"{expert}: {len(indices)} visiting blocks read ahead into {host.where()} host "
                f"memory ({done / GIB:.1f} GiB, {seconds:.1f}s)"
            )
            return seconds

        from concurrent.futures import ThreadPoolExecutor

        pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="wan-preload")
        self._preloading = (expert, pool.submit(read), pool)

    def _finish_preload(self) -> None:
        """Wait for the read-ahead; a failed one leaves nothing behind (the load reads anew)."""
        if self._preloading is None:
            return
        expert, future, pool = self._preloading
        self._preloading = None
        try:
            future.result()
        except Exception as exc:  # the expert is then read when it is loaded
            self.log(f"{expert}: reading ahead failed ({exc!r}); it is read at its load")
            host = self._hosts.pop(expert, None)
            if host is not None:
                host.clear()
            self._transformer(expert, 0).release()
        finally:
            pool.shutdown(wait=True)

    def release_transformers(self, keep: str | None = None) -> None:
        """Take every transformer off the devices and drop the host copies (but the one read
        ahead for `keep`)."""
        if self._placement is not None:
            for transformer in self._placement.transformers:
                transformer.release()
            if self._placement.host_blocks is not None:
                self._placement.host_blocks.clear()
            self._placement = None
        if self._preloading is not None and self._preloading[0] != keep:
            self._finish_preload()
        for expert in list(self._hosts):
            if expert != keep:
                self._hosts.pop(expert).clear()
        from .packed_weights import PageLocked

        PageLocked.trim()  # slabs nothing uses any more are unlocked

    # ------------------------------------------------------------------ evaluation

    def _evaluate(
        self, placement: _Placement, latent_input: Any, timestep: Any, conditions: Sequence[Any]
    ) -> list[Any]:
        """The transformer's prediction for each of `conditions` (the prompt, then the negative
        prompt when guidance is on), on the first device."""
        import torch

        entry = self.devices[0]
        transformers = placement.transformers
        if len(conditions) == 1 or len(self.devices) == 1 or not self.concurrent_guidance:
            return [
                transformers[0].forward(latent_input, timestep, condition).to(entry)
                for condition in conditions
            ]

        def run(transformer: WanTransformer, condition: Any, locks: Any) -> Any:
            with torch.no_grad():  # the gradient mode belongs to a thread
                return transformer.forward(latent_input, timestep, condition, locks)

        if self._pool is None:
            from concurrent.futures import ThreadPoolExecutor

            self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="wan-guidance")
        if placement.mode == "replicas":
            # One copy per device: the two evaluations never meet.
            jobs = [(transformers[index], conditions[index], None) for index in range(2)]
        else:
            # One copy over the devices: each evaluation holds the device it is computing on.
            jobs = [(transformers[0], condition, self._locks) for condition in conditions]
        futures = [self._pool.submit(run, *job) for job in jobs]
        predictions, failure = [], None
        for future in futures:  # both have ended before a failure of one is raised
            try:
                predictions.append(future.result().to(entry))
            except BaseException as exc:
                failure = failure or exc
        if failure is not None:
            raise failure
        return predictions

    # ------------------------------------------------------------------ generation

    def generate(
        self,
        prompt: str,
        *,
        negative_prompt: str | None = None,
        image: Any = None,
        width: int | None = None,
        height: int | None = None,
        num_frames: int | None = None,
        steps: int | None = None,
        guidance_scale: float | None = None,
        guidance_scale_2: float | None = None,
        flow_shift: float | None = None,
        fps: float | None = None,
        seed: int | None = None,
        progress: Callable[[str, int, int], None] | None = None,
        cancelled: Callable[[], bool] | None = None,
    ) -> WanOutput:
        import torch
        from diffusers import UniPCMultistepScheduler, WanImageToVideoPipeline, WanPipeline

        from .minimax_h3_torch import attention_kernels

        started = time.perf_counter()
        timings: dict[str, float] = {}
        notify = progress or (lambda phase, step, total: None)
        stop = cancelled or (lambda: False)
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Wan needs a prompt.")
        if image is not None and not hasattr(image, "convert"):
            raise ValueError("Wan takes its first frame as a PIL image.")
        keyframe = None if image is None else image.convert("RGB")
        plan = self.plan(
            width,
            height,
            num_frames,
            steps,
            guidance_scale,
            guidance_scale_2,
            flow_shift,
            fps,
            image=keyframe,
        )
        kind = self.kind
        guided = plan.guidance_scale > 1.0  # the reference's `do_classifier_free_guidance`
        if negative_prompt is None:
            negative_prompt = DEFAULT_NEGATIVE_PROMPT
        if seed is None:
            seed = int(torch.randint(0, 2**31 - 1, (1,)).item())
        notify("start", 0, plan.steps)
        self._reset_peaks()
        entry = self.devices[0]

        # 1. Conditioning: the prompt, and the negative prompt when guidance is on.
        mark = time.perf_counter()
        texts = [prompt, negative_prompt] if guided else [prompt]
        conditions = [
            embeds.to(entry, self.dtype)
            for embeds in self.text_encoder.encode(texts, self._roomiest_device())
        ]
        timings["encode_prompt"] = time.perf_counter() - mark
        self._record_peaks("encode_prompt")

        # 2. The schedule, and a reference pipeline that holds what its own helpers read: the
        #    autoencoder (for its geometry, and to encode a keyframe) and the scheduler.
        scheduler = UniPCMultistepScheduler.from_config(
            self.weights.scheduler_config(), flow_shift=plan.flow_shift
        )
        reference_class = WanPipeline if keyframe is None else WanImageToVideoPipeline
        reference = reference_class(
            tokenizer=None,
            text_encoder=None,
            vae=self.autoencoder.skeleton(),
            scheduler=scheduler,
            boundary_ratio=self.boundary_ratio,
            expand_timesteps=kind.expand_timesteps,
        )
        scheduler.set_timesteps(plan.steps, device=entry)
        timesteps = scheduler.timesteps

        # 3. Noise from one CPU generator and, with a keyframe, its conditioning latents.
        generator = torch.Generator().manual_seed(int(seed))
        condition = first_frame_mask = None
        if keyframe is None:
            latents = reference.prepare_latents(
                1,
                int(self.weights.transformer_config("transformer")["in_channels"]),
                plan.height,
                plan.width,
                plan.num_frames,
                torch.float32,
                entry,
                generator,
                None,
            )
            mask = torch.ones(latents.shape, dtype=torch.float32, device=entry)
            # The text-to-video pipeline fixes the scheduler's first index; the other finds it.
            scheduler.set_begin_index(0)
        else:
            mark = time.perf_counter()
            pixels = plan.width * plan.height
            device = self._codec_device(
                self.autoencoder.part_bytes("encoder") + self.AUTOENCODER_BYTES_PER_PIXEL * pixels
            )
            self.autoencoder.load(("encoder",), device)
            frame = reference.video_processor.preprocess(
                keyframe, height=plan.height, width=plan.width
            ).to(entry, dtype=torch.float32)
            with torch.no_grad():
                prepared = reference.prepare_latents(
                    frame,
                    1,
                    self.latent_channels,
                    plan.height,
                    plan.width,
                    plan.num_frames,
                    torch.float32,
                    entry,
                    generator,
                    None,
                    None,
                )
            if kind.expand_timesteps:
                latents, condition, first_frame_mask = prepared
            else:
                latents, condition = prepared
            self.autoencoder.release()
            timings["encode_keyframe"] = time.perf_counter() - mark
            self._record_peaks("encode_keyframe")
        boundary_timestep = None
        if self.boundary_ratio is not None:
            boundary_timestep = self.boundary_ratio * scheduler.config.num_train_timesteps

        # 4. Denoising: `WanPipeline.__call__` step by step, the expert of each step on the devices.
        step_seconds: list[float] = []
        load_seconds: list[float] = []
        least_free: dict[str, int] = {}  # per device: the least memory free at the end of a step
        used: dict[str, dict[str, Any]] = {}
        with torch.no_grad(), attention_kernels(entry):
            for index, t in enumerate(timesteps):
                if stop():
                    raise RuntimeError("Wan generation was cancelled.")
                if boundary_timestep is None or t >= boundary_timestep:
                    expert, scale = "transformer", plan.guidance_scale
                else:
                    expert, scale = "transformer_2", plan.guidance_scale_2
                mark = time.perf_counter()
                placement = self.load_expert(expert, plan.tokens)
                load_seconds.append(time.perf_counter() - mark)
                if expert not in used:
                    used[expert] = self._describe(placement)
                    used[expert]["load_seconds"] = round(load_seconds[-1], 3)
                    if expert == "transformer" and boundary_timestep is not None:
                        if any(later < boundary_timestep for later in timesteps[index:]):
                            self._start_preload("transformer_2", placement)
                used[expert]["steps"] += 1

                mark = time.perf_counter()
                if kind.expand_timesteps:
                    if first_frame_mask is None:
                        latent_input = latents.to(self.dtype)
                        temp_ts = (mask[0][0][:, ::2, ::2] * t).flatten()
                    else:
                        # The keyframe's latents stand in the first latent frame, at timestep 0.
                        kept = 1 - first_frame_mask
                        latent_input = kept * condition + first_frame_mask * latents
                        latent_input = latent_input.to(self.dtype)
                        temp_ts = (first_frame_mask[0][0][:, ::2, ::2] * t).flatten()
                    timestep = temp_ts.unsqueeze(0).expand(latents.shape[0], -1)
                else:
                    latent_input = (
                        latents if condition is None else torch.cat([latents, condition], dim=1)
                    )
                    latent_input = latent_input.to(self.dtype)
                    timestep = t.expand(latents.shape[0])

                predictions = self._evaluate(placement, latent_input, timestep, conditions)
                noise_pred = predictions[0]
                if guided:
                    noise_uncond = predictions[1]
                    noise_pred = noise_uncond + scale * (noise_pred - noise_uncond)
                latents = scheduler.step(noise_pred, t, latents, return_dict=False)[0]
                del predictions, noise_pred, latent_input
                if self.on_cuda:
                    for device in self.devices:
                        torch.cuda.synchronize(device)
                        free = int(torch.cuda.mem_get_info(device)[0])
                        key = str(device)
                        least_free[key] = min(least_free.get(key, free), free)
                step_seconds.append(time.perf_counter() - mark)
                notify("denoise", index + 1, plan.steps)
        if first_frame_mask is not None:
            latents = (1 - first_frame_mask) * condition + first_frame_mask * latents
        timings["load_transformer"] = sum(load_seconds)
        timings["denoise"] = sum(step_seconds)
        self._record_peaks("denoise")
        adapter_reports = [
            report for name in used for report in self._adapter_reports.get(name, [])
        ]

        # 5. Decode, on the device with the most room once the transformer has made room there.
        #    A model with two experts lets the low-noise one go: the next clip starts with the
        #    other. The canvas is decoded in tiles only when it does not fit whole.
        notify("decode", plan.steps, plan.steps)
        # `transformer_released` says the memory mode let the whole pipeline go (the backend then
        # drops it); a model with two experts only takes them off the devices.
        released = self.memory_mode != "default"
        if released or kind.has_two_experts:
            self.release_transformers()
        mark = time.perf_counter()
        device, tiles, sent = self._decode_room(plan)
        vae = self.autoencoder.load(("decoder",), device)
        if tiles is None:
            vae.disable_tiling()
        else:
            vae.enable_tiling(*tiles)
        room_seconds = time.perf_counter() - mark
        with torch.no_grad():
            latents = latents.to(device, dtype=self.autoencoder_dtype)
            latents_mean = (
                torch.tensor(vae.config.latents_mean)
                .view(1, vae.config.z_dim, 1, 1, 1)
                .to(latents.device, latents.dtype)
            )
            latents_std = 1.0 / torch.tensor(vae.config.latents_std).view(
                1, vae.config.z_dim, 1, 1, 1
            ).to(latents.device, latents.dtype)
            latents = latents / latents_std + latents_mean
            try:
                video = vae.decode(latents, return_dict=False)[0]
            finally:
                vae.disable_tiling()
            frames = reference.video_processor.postprocess_video(video, output_type="pil")[0]
        del video, latents
        self.autoencoder.release()
        timings["decode"] = time.perf_counter() - mark
        self._record_peaks("decode")
        notify("generated", plan.steps, plan.steps)

        metadata: dict[str, Any] = {
            "task": plan.task,
            "model": kind.key,
            "prompt": prompt,
            "negative_prompt": negative_prompt if guided else None,
            "seed": int(seed),
            "width": plan.width,
            "height": plan.height,
            "frames": plan.num_frames,
            "fps": plan.fps,
            "duration_seconds": round(plan.duration_seconds, 4),
            "steps": plan.steps,
            "guidance_scale": plan.guidance_scale,
            "guidance_scale_2": plan.guidance_scale_2,
            "guidance": guided,
            "flow_shift": plan.flow_shift,
            "boundary_timestep": boundary_timestep,
            "tokens": plan.tokens,
            "memory_mode": self.memory_mode,
            "devices": [str(device) for device in self.devices],
            "dtype": str(self.dtype).replace("torch.", ""),
            "autoencoder_dtype": str(self.autoencoder_dtype).replace("torch.", ""),
            "weights_bits": {name: self.weights.stored_bits(name) for name in self.weights.experts},
            "experts": list(used.values()),
            "transformer_released": released,
            "experts_off_devices_for_decode": self._placement is None,
            "decode": {
                "device": str(device),
                "tiles": None if tiles is None else list(tiles),
                "blocks_sent_away": sent,
                "room_seconds": round(room_seconds, 3),
            },
            "text_encoder": "read block by block for the encode, never held",
            "text_encoder_seconds": round(self.text_encoder.last_encode_seconds, 3),
            "text_encoder_bytes": int(self.text_encoder.last_encode_bytes),
            "adapters": adapter_reports,
            "timings_seconds": {name: round(value, 3) for name, value in timings.items()},
            "step_seconds": [round(value, 3) for value in step_seconds],
            "total_seconds": round(time.perf_counter() - started, 3),
            "peak_bytes": dict(self.peaks),
            "least_free_bytes_after_step": least_free,
        }
        return WanOutput(frames=frames, fps=plan.fps, metadata=metadata)

    # ------------------------------------------------------------------ helpers

    def _describe(self, placement: _Placement) -> dict[str, Any]:
        """What a step's transformer looks like on the devices, for the metadata."""
        transformers = placement.transformers
        guided_on_two = len(self.devices) > 1 and self.concurrent_guidance
        if placement.mode == "replicas":
            guidance = "two evaluations at the same time, one copy per device"
            if any(not all(t.resident) for t in transformers):
                guidance += ", blocks that do not fit visiting from one host copy"
        elif placement.mode == "split":
            guidance = "two evaluations overlapped, each device computing one at a time"
        else:
            guidance = "two evaluations one after the other"
        return {
            "expert": placement.expert,
            "placement": placement.mode,
            "devices": [[str(device) for device in t.devices] for t in transformers],
            "blocks": len(transformers[0].resident),
            "blocks_resident": [int(sum(t.resident)) for t in transformers],
            "blocks_visiting": [len(t.resident) - int(sum(t.resident)) for t in transformers],
            "visiting_from": transformers[0].host,
            "host_bytes": 0 if placement.host_blocks is None else placement.host_blocks.nbytes,
            "weights_bytes": int(transformers[0].whole_bytes),
            "guidance_evaluations": guidance if guided_on_two else "one after the other",
            "steps": 0,
        }

    def _roomiest_device(self) -> Any:
        import torch

        if not self.on_cuda:
            return self.devices[0]
        torch.cuda.empty_cache()
        return max(self.devices, key=lambda device: torch.cuda.mem_get_info(device)[0])

    def _codec_device(self, needed_bytes: int) -> Any:
        import torch

        device = self._roomiest_device()
        if not self.on_cuda or self._placement is None:
            return device
        if torch.cuda.mem_get_info(device)[0] < needed_bytes:
            # The last device's blocks go first; the next evaluation brings them back.
            device = self.devices[-1]
            sent = sum(
                transformer.make_room(device, needed_bytes)
                for transformer in self._placement.transformers
                if device in transformer.devices
            )
            if sent:
                self.log(
                    f"{sent} transformer blocks left {device} to make room for the autoencoder"
                )
        return device

    def _decode_bytes(self, plan: WanPlan) -> tuple[int, int]:
        """What a decode of `plan` needs on its device: the bytes that do not depend on tiling
        (weights, the decoded clip and its copies, the room kept free) and the bytes per pixel
        of a tile."""
        import torch

        element = torch.empty((), dtype=self.autoencoder_dtype).element_size()
        per_pixel = self.DECODE_BYTES_PER_PIXEL[self.kind.autoencoder] * element // 4
        clip = 3 * plan.num_frames * plan.width * plan.height * element
        # The decoded clip is held twice at the end (the frames or tiles, and their concatenation).
        fixed = self.autoencoder.part_bytes("decoder") + 2 * clip + self.KEEP_FREE_BYTES
        return fixed, per_pixel

    def _decode_room(self, plan: WanPlan) -> tuple[Any, tuple[int, int, int, int] | None, int]:
        """The device to decode on, the tiles to decode in (None: the whole canvas) and how many
        transformer blocks were sent away from it to make room (`load_expert` brings them back)."""
        import torch

        fixed, per_pixel = self._decode_bytes(plan)
        pixels = plan.width * plan.height
        whole = fixed + per_pixel * pixels
        device = self._roomiest_device()
        if not self.on_cuda:
            return device, None, 0
        free = torch.cuda.mem_get_info(device)[0]
        sent = 0
        if free < whole and self._placement is not None:
            # The device whose blocks can leave makes room: blocks wait in host memory and
            # visit, and are back on the device for the next clip.
            candidates = sorted(
                self.devices,
                key=lambda d: -(
                    torch.cuda.mem_get_info(d)[0]
                    + sum(
                        size
                        for t in self._placement.transformers
                        for index, size in enumerate(t.block_bytes)
                        if t.loaded and t.resident[index] and t.devices[t.block_position[index]] == d
                    )
                ),
            )
            device = candidates[0]
            sent = sum(
                transformer.make_room(device, whole)
                for transformer in self._placement.transformers
                if device in transformer.devices
            )
            if sent:
                self.log(f"{sent} transformer blocks left {device} to make room for the decode")
            free = torch.cuda.mem_get_info(device)[0]
        if free >= whole:
            return device, None, sent
        tiles = decode_tiles(
            plan.latent_height,
            plan.latent_width,
            self.spatial_ratio,
            max(0, free - fixed) / per_pixel,
        )
        if tiles is not None:
            self.log(
                f"decoding {plan.width}x{plan.height} in tiles of {tiles[1]}x{tiles[0]} on "
                f"{device} ({free / GIB:.1f} GiB free; the whole canvas needs {whole / GIB:.1f})"
            )
        return device, tiles, sent

    def _reset_peaks(self) -> None:
        import torch

        self.peaks = {}
        if self.on_cuda:
            for device in self.devices:
                torch.cuda.reset_peak_memory_stats(device)

    def _record_peaks(self, phase: str) -> None:
        import torch

        if self.on_cuda:
            for device in self.devices:
                self.peaks[f"{phase}:{device}"] = int(torch.cuda.max_memory_allocated(device))
                torch.cuda.reset_peak_memory_stats(device)

    def unload(self) -> None:
        self.release_transformers()
        self._transformers.clear()
        self.autoencoder.release()
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None
        self.weights.close()
