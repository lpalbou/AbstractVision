"""Miniature Wan 2.2 snapshots with random weights, in the layout of the official repositories.

Each of the three model kinds gets the released architecture at a small width (a 3- or 4-block
transformer, the Wan 2.2 or Wan 2.1 autoencoder, a 2-layer UMT5 encoder, a word-level tokenizer
with T5's special tokens), so the code paths of the real models run in seconds on a CPU.

`write_package` turns a snapshot into an MLX-Gen package. Its key and layout mapping is written
here from MLX-Gen's `wan_weight_mapping.py`, one entry per tensor, so that the reverse mapping in
`wan_torch` is checked against an implementation it does not share code with.
"""

from __future__ import annotations

import json
import shutil
import types
from pathlib import Path

WORDS = (
    "a red fox trots through fresh snow in birch forest at dawn the camera holds still wind "
    "soft light slow pan over water waves on rocky shore blurry static low quality bright "
    "overexposed worst jpeg ugly . ,"
).split()

# The official `latents_mean` / `latents_std` of the two autoencoders: a package carries no
# autoencoder configuration, so a runtime reads them from its presets.
WAN22_LATENTS_MEAN = [
    -0.2289, -0.0052, -0.1323, -0.2339, -0.2799, 0.0174, 0.1838, 0.1557, -0.1382, 0.0542, 0.2813,
    0.0891, 0.157, -0.0098, 0.0375, -0.1825, -0.2246, -0.1207, -0.0698, 0.5109, 0.2665, -0.2108,
    -0.2158, 0.2502, -0.2055, -0.0322, 0.1109, 0.1567, -0.0729, 0.0899, -0.2799, -0.123, -0.0313,
    -0.1649, 0.0117, 0.0723, -0.2839, -0.2083, -0.052, 0.3748, 0.0152, 0.1957, 0.1433, -0.2944,
    0.3573, -0.0548, -0.1681, -0.0667,
]  # fmt: skip
WAN22_LATENTS_STD = [
    0.4765, 1.0364, 0.4514, 1.1677, 0.5313, 0.499, 0.4818, 0.5013, 0.8158, 1.0344, 0.5894, 1.0901,
    0.6885, 0.6165, 0.8454, 0.4978, 0.5759, 0.3523, 0.7135, 0.6804, 0.5833, 1.4146, 0.8986, 0.5659,
    0.7069, 0.5338, 0.4889, 0.4917, 0.4069, 0.4999, 0.6866, 0.4093, 0.5709, 0.6065, 0.6415, 0.4944,
    0.5726, 1.2042, 0.5458, 1.6887, 0.3971, 1.06, 0.3943, 0.5537, 0.5444, 0.4089, 0.7468, 0.7744,
]  # fmt: skip
WAN21_LATENTS_MEAN = [
    -0.7571, -0.7089, -0.9113, 0.1075, -0.1745, 0.9653, -0.1517, 1.5508, 0.4134, -0.0715, 0.5517,
    -0.3632, -0.1922, -0.9497, 0.2503, -0.2921,
]  # fmt: skip
WAN21_LATENTS_STD = [
    2.8184, 1.4541, 2.3275, 2.6558, 1.2196, 1.7708, 2.6052, 2.0743, 3.2687, 2.1526, 2.8652, 1.5579,
    1.6382, 1.1253, 2.8251, 1.916,
]  # fmt: skip

# Gains on three weights of a random transformer, so that a clip depends on its prompt and on its
# keyframe by tens of 8-bit levels and not only on its noise: the cross-attention output, the
# output projection, and the mask and keyframe channels of the patch embedding.
TEXT_GAIN = 6.0
OUTPUT_GAIN = 6.0
CONDITION_GAIN = 4.0
TRANSFORMER_BASE = {
    "patch_size": (1, 2, 2),
    "num_attention_heads": 2,
    "attention_head_dim": 32,
    "text_dim": 64,
    "freq_dim": 64,
    "ffn_dim": 128,
    "cross_attn_norm": True,
    "qk_norm": "rms_norm_across_heads",
    "eps": 1e-6,
    "image_dim": None,
    "added_kv_proj_dim": None,
    "rope_max_seq_len": 1024,
    "pos_embed_seq_len": None,
}
AUTOENCODER_22 = {
    "base_dim": 16,
    "decoder_base_dim": 16,
    "z_dim": 48,
    "dim_mult": [1, 2, 4, 4],
    "num_res_blocks": 2,
    "attn_scales": [],
    "temperal_downsample": [False, True, True],
    "dropout": 0.0,
    "latents_mean": WAN22_LATENTS_MEAN,
    "latents_std": WAN22_LATENTS_STD,
    "is_residual": True,
    "in_channels": 12,
    "out_channels": 12,
    "patch_size": 2,
    "scale_factor_temporal": 4,
    "scale_factor_spatial": 16,
}
AUTOENCODER_21 = {
    "base_dim": 16,
    "z_dim": 16,
    "dim_mult": [1, 2, 4, 4],
    "num_res_blocks": 2,
    "attn_scales": [],
    "temperal_downsample": [False, True, True],
    "dropout": 0.0,
    "latents_mean": WAN21_LATENTS_MEAN,
    "latents_std": WAN21_LATENTS_STD,
}

# kind -> (pipeline class, model_index fields, transformer shape, experts, autoencoder, flow shift)
KINDS = {
    "ti2v-5b": {
        "pipeline": "WanPipeline",
        "index": {"boundary_ratio": None, "expand_timesteps": True},
        "transformer": {"in_channels": 48, "out_channels": 48, "num_layers": 3},
        "experts": ("transformer",),
        "autoencoder": AUTOENCODER_22,
        "flow_shift": 5.0,
    },
    "t2v-a14b": {
        "pipeline": "WanPipeline",
        "index": {"boundary_ratio": 0.875},
        "transformer": {"in_channels": 16, "out_channels": 16, "num_layers": 4},
        "experts": ("transformer", "transformer_2"),
        "autoencoder": AUTOENCODER_21,
        "flow_shift": 3.0,
    },
    "i2v-a14b": {
        "pipeline": "WanImageToVideoPipeline",
        "index": {"boundary_ratio": 0.9, "image_encoder": [None, None]},
        "transformer": {"in_channels": 36, "out_channels": 16, "num_layers": 4},
        "experts": ("transformer", "transformer_2"),
        "autoencoder": AUTOENCODER_21,
        "flow_shift": 3.0,
    },
}


def ensure_prompt_cleaning() -> bool:
    """Make the vendor's `prompt_clean` callable where `ftfy` is not installed.

    The vendor pipelines call `ftfy.fix_text` and bind the name only when the package is present.
    Without it they cannot run at all, so the tests bind a stand-in that returns its text: the
    test prompts are plain ASCII, which `ftfy` leaves as they are. Returns whether the stand-in
    is in use.
    """
    from diffusers.pipelines.wan import pipeline_wan, pipeline_wan_i2v

    if hasattr(pipeline_wan, "ftfy") and hasattr(pipeline_wan_i2v, "ftfy"):
        return isinstance(pipeline_wan.ftfy, types.SimpleNamespace)
    stand_in = types.SimpleNamespace(fix_text=lambda text: text)
    pipeline_wan.ftfy = stand_in
    pipeline_wan_i2v.ftfy = stand_in
    return True


def build_tokenizer(folder: Path):
    """A word-level tokenizer that behaves like T5's: `<pad>` is 0, `</s>` is 1 and ends every text."""
    from tokenizers import Tokenizer, models, pre_tokenizers, processors
    from transformers import PreTrainedTokenizerFast

    names = dict.fromkeys(("<pad>", "</s>", "<unk>", *WORDS))
    vocabulary = {word: index for index, word in enumerate(names)}
    tokenizer = Tokenizer(models.WordLevel(vocabulary, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.post_processor = processors.TemplateProcessing(
        single="$A </s>", special_tokens=[("</s>", vocabulary["</s>"])]
    )
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, pad_token="<pad>", eos_token="</s>", unk_token="<unk>"
    )
    fast.save_pretrained(str(folder))
    return fast


def transformer_config(kind: str) -> dict:
    return {**TRANSFORMER_BASE, **KINDS[kind]["transformer"]}


def build_snapshot(root: Path, kind: str, seed: int = 0) -> Path:
    """Write the miniature snapshot of `kind` into `root` and return it."""
    import torch
    from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanTransformer3DModel
    from transformers import UMT5Config, UMT5EncoderModel

    spec = KINDS[kind]
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    tokenizer = build_tokenizer(root / "tokenizer")

    encoder = UMT5EncoderModel(
        UMT5Config(
            vocab_size=len(tokenizer),
            d_model=TRANSFORMER_BASE["text_dim"],
            d_kv=16,
            d_ff=128,
            num_layers=2,
            num_heads=4,
            relative_attention_num_buckets=32,
            relative_attention_max_distance=128,
            feed_forward_proj="gated-gelu",
            dense_act_fn="gelu_new",
            pad_token_id=0,
            eos_token_id=1,
        )
    ).eval()
    with torch.no_grad():
        for parameter in encoder.parameters():
            if parameter.ndim >= 2:
                parameter.normal_(0.0, 0.15)
    encoder.save_pretrained(str(root / "text_encoder"))

    latent_channels = spec["transformer"]["out_channels"]
    for name in spec["experts"]:
        transformer = WanTransformer3DModel(**transformer_config(kind)).eval()
        with torch.no_grad():
            for key, parameter in transformer.named_parameters():
                if parameter.ndim >= 2:
                    parameter.normal_(0.0, 0.08)
                elif key.endswith("bias"):
                    parameter.normal_(0.0, 0.02)
                if key.endswith(".attn2.to_out.0.weight"):
                    parameter.mul_(TEXT_GAIN)
                if key == "proj_out.weight":
                    parameter.mul_(OUTPUT_GAIN)
                if key == "patch_embedding.weight" and parameter.shape[1] > latent_channels:
                    parameter[:, latent_channels:].mul_(CONDITION_GAIN)
        transformer.save_pretrained(str(root / name))

    AutoencoderKLWan(**spec["autoencoder"]).eval().save_pretrained(str(root / "vae"))
    UniPCMultistepScheduler(
        prediction_type="flow_prediction", use_flow_sigmas=True, flow_shift=spec["flow_shift"]
    ).save_pretrained(str(root / "scheduler"))
    index = {
        "_class_name": spec["pipeline"],
        "_diffusers_version": "0.35.0.dev0",
        **spec["index"],
        "scheduler": ["diffusers", "UniPCMultistepScheduler"],
        "text_encoder": ["transformers", "UMT5EncoderModel"],
        "tokenizer": ["transformers", "PreTrainedTokenizerFast"],
        "transformer": ["diffusers", "WanTransformer3DModel"],
        "transformer_2": ["diffusers", "WanTransformer3DModel"]
        if len(spec["experts"]) == 2
        else [None, None],
        "vae": ["diffusers", "AutoencoderKLWan"],
    }
    (root / "model_index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    return root


def load_reference_pipeline(root: Path, image_to_video: bool = False, dtype=None):
    """The vendor pipeline on the snapshot, whole and in memory.

    In float32, or at `dtype` with a float32 autoencoder (how the Wan model cards load it).
    """
    import torch
    from diffusers import AutoencoderKLWan, WanImageToVideoPipeline, WanPipeline

    ensure_prompt_cleaning()
    cls = WanImageToVideoPipeline if image_to_video else WanPipeline
    vae = AutoencoderKLWan.from_pretrained(str(Path(root) / "vae"), torch_dtype=torch.float32)
    pipeline = cls.from_pretrained(str(root), vae=vae, torch_dtype=dtype or torch.float32)
    pipeline.set_progress_bar_config(disable=True)
    return pipeline


# --------------------------------------------------------------------------- packages


def transformer_package_tensors(state: dict, num_layers: int) -> dict:
    """The transformer's tensors under MLX-Gen's names (`WanWeightMapping.get_transformer_mapping`).

    The feed-forward layers are `ffn.net.0` and `ffn.net.1` there, and the patch kernel is
    channel-last.
    """
    names = [
        ("scale_shift_table", "scale_shift_table"),
        ("patch_embedding.bias", "patch_embedding.bias"),
        ("proj_out.weight", "proj_out.weight"),
        ("proj_out.bias", "proj_out.bias"),
    ]
    for part in (
        "time_embedder.linear_1",
        "time_embedder.linear_2",
        "time_proj",
        "text_embedder.linear_1",
        "text_embedder.linear_2",
    ):
        for leaf in ("weight", "bias"):
            names.append((f"condition_embedder.{part}.{leaf}",) * 2)
    for layer in range(num_layers):
        prefix = f"blocks.{layer}"
        names.append((f"{prefix}.scale_shift_table",) * 2)
        for attention in ("attn1", "attn2"):
            for leaf in ("to_q", "to_k", "to_v", "to_out.0"):
                names.append((f"{prefix}.{attention}.{leaf}.weight",) * 2)
                names.append((f"{prefix}.{attention}.{leaf}.bias",) * 2)
            names.append((f"{prefix}.{attention}.norm_q.weight",) * 2)
            names.append((f"{prefix}.{attention}.norm_k.weight",) * 2)
        names.append((f"{prefix}.norm2.weight",) * 2)
        names.append((f"{prefix}.norm2.bias",) * 2)
        names.append((f"{prefix}.ffn.net.0.weight", f"{prefix}.ffn.net.0.proj.weight"))
        names.append((f"{prefix}.ffn.net.0.bias", f"{prefix}.ffn.net.0.proj.bias"))
        names.append((f"{prefix}.ffn.net.1.weight", f"{prefix}.ffn.net.2.weight"))
        names.append((f"{prefix}.ffn.net.1.bias", f"{prefix}.ffn.net.2.bias"))
    out = {"patch_embedding.weight": state["patch_embedding.weight"].permute(0, 2, 3, 4, 1)}
    for target, source in names:
        out[target] = state[source]
    missing = set(state) - {source for _, source in names} - {"patch_embedding.weight"}
    if missing:
        raise KeyError(f"the transformer mapping leaves out {sorted(missing)[:4]}")
    return out


def _conv3d(prefix: str, target: str | None = None) -> list:
    target = target or prefix
    return [
        (f"{target}.conv3d.weight", f"{prefix}.weight", (0, 2, 3, 4, 1)),
        (f"{target}.conv3d.bias", f"{prefix}.bias", None),
    ]


def _conv2d(prefix: str, target: str) -> list:
    return [
        (f"{target}.weight", f"{prefix}.weight", (0, 2, 3, 1)),
        (f"{target}.bias", f"{prefix}.bias", None),
    ]


def _attention(prefix: str) -> list:
    return [
        (f"{prefix}.norm.weight", f"{prefix}.norm.gamma", None),
        *_conv2d(f"{prefix}.to_qkv", f"{prefix}.to_qkv"),
        *_conv2d(f"{prefix}.proj", f"{prefix}.proj"),
    ]


def _residual(prefix: str, shortcut: bool) -> list:
    entries = [
        (f"{prefix}.norm1.weight", f"{prefix}.norm1.gamma", None),
        (f"{prefix}.norm2.weight", f"{prefix}.norm2.gamma", None),
        *_conv3d(f"{prefix}.conv1"),
        *_conv3d(f"{prefix}.conv2"),
    ]
    if shortcut:
        entries += _conv3d(f"{prefix}.conv_shortcut")
    return entries


def _autoencoder_ends() -> list:
    entries = [*_conv3d("quant_conv"), *_conv3d("post_quant_conv")]
    for side in ("encoder", "decoder"):
        entries += _conv3d(f"{side}.conv_in") + _conv3d(f"{side}.conv_out")
        entries.append((f"{side}.norm_out.weight", f"{side}.norm_out.gamma", None))
        entries += _attention(f"{side}.mid_block.attentions.0")
        for resnet in range(2):
            entries += _residual(f"{side}.mid_block.resnets.{resnet}", shortcut=False)
    return entries


def wan22_autoencoder_mapping() -> list:
    """`(package key, Diffusers key, permutation)` for the Wan 2.2 autoencoder (`get_wan22_ti2v_vae_mapping`)."""
    entries = _autoencoder_ends()
    for block in range(4):
        for resnet in range(2):
            prefix = f"encoder.down_blocks.{block}.resnets.{resnet}"
            entries += _residual(prefix, shortcut=resnet == 0 and block in (1, 2))
        if block != 3:
            prefix = f"encoder.down_blocks.{block}.downsampler"
            if block in (1, 2):
                entries += _conv3d(f"{prefix}.time_conv")
            entries += _conv2d(f"{prefix}.resample.1", f"{prefix}.resample_conv")
        for resnet in range(3):
            prefix = f"decoder.up_blocks.{block}.resnets.{resnet}"
            entries += _residual(prefix, shortcut=resnet == 0 and block in (2, 3))
        if block != 3:
            prefix = f"decoder.up_blocks.{block}.upsampler"
            if block in (0, 1):
                entries += _conv3d(f"{prefix}.time_conv")
            entries += _conv2d(f"{prefix}.resample.1", f"{prefix}.resample_conv")
    return entries


def wan21_autoencoder_mapping(state: dict) -> list:
    """The same for the Wan 2.1 autoencoder (`get_wan21_vae_mapping`); a shortcut where the source has one."""

    def residual(prefix: str) -> list:
        return _residual(prefix, shortcut=f"{prefix}.conv_shortcut.weight" in state)

    def resample(prefix: str) -> list:
        entries = _conv2d(f"{prefix}.resample.1", f"{prefix}.resample_conv")
        if f"{prefix}.time_conv.weight" in state:
            entries += _conv3d(f"{prefix}.time_conv")
        return entries

    entries = _autoencoder_ends()
    layer = 0
    for block in range(4):
        for _ in range(2):
            entries += residual(f"encoder.down_blocks.{layer}")
            layer += 1
        if block != 3:
            entries += resample(f"encoder.down_blocks.{layer}")
            layer += 1
    for block in range(4):
        for resnet in range(3):
            entries += residual(f"decoder.up_blocks.{block}.resnets.{resnet}")
        if block != 3:
            entries += resample(f"decoder.up_blocks.{block}.upsamplers.0")
    return entries


def autoencoder_package_tensors(state: dict, variant: str) -> dict:
    mapping = (
        wan22_autoencoder_mapping() if variant == "wan2.2" else wan21_autoencoder_mapping(state)
    )
    out = {}
    for target, source, permutation in mapping:
        tensor = state[source]
        out[target] = tensor.permute(*permutation) if permutation else tensor
    missing = set(state) - {source for _, source, _ in mapping}
    if missing or len(out) != len(state):
        raise KeyError(f"the autoencoder mapping leaves out {sorted(missing)[:4]}")
    return out


def published_unpacked(path: str) -> bool:
    """The layers the published 8-bit packages (written by mflux 0.18.9) leave unpacked."""
    return path == "proj_out" or path.startswith("condition_embedder.")


def attention_unpacked(path: str) -> bool:
    """A wider keep-set, as later MLX-Gen versions use: the attention projections stay unpacked too."""
    return published_unpacked(path) or ".attn1." in path or ".attn2." in path


def write_package(
    snapshot: Path,
    target: Path,
    bits: int | None,
    *,
    unpacked=published_unpacked,
    dtype=None,
) -> Path:
    """Write the MLX-Gen package of a snapshot: no component configuration for the transformers and
    the autoencoder, packed linears at `bits`, the autoencoder in MLX-Gen's names and layout.

    `dtype` is the stored dtype of the unpacked tensors (the snapshot's own by default; the
    published packages store bfloat16).
    """
    import torch
    from diffusers import AutoencoderKLWan, WanTransformer3DModel
    from safetensors.torch import load_file

    from abstractvision.backends.packed_weights import GROUP_SIZE, PackageWriter

    snapshot, target = Path(snapshot), Path(target)
    index = json.loads((snapshot / "model_index.json").read_text(encoding="utf-8"))
    target.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(snapshot / "model_index.json", target / "model_index.json")
    (target / "scheduler").mkdir(exist_ok=True)
    shutil.copyfile(
        snapshot / "scheduler" / "scheduler_config.json",
        target / "scheduler" / "scheduler_config.json",
    )
    for folder in ("tokenizer", "text_encoder"):
        if (target / folder).exists():
            shutil.rmtree(target / folder)
        shutil.copytree(snapshot / folder, target / folder)

    def stored(tensor):
        return tensor.to(dtype) if dtype is not None and tensor.is_floating_point() else tensor

    experts = ["transformer"] + (["transformer_2"] if index["transformer_2"][0] else [])
    for name in experts:
        model = WanTransformer3DModel.from_pretrained(str(snapshot / name))
        tensors = transformer_package_tensors(model.state_dict(), len(model.blocks))
        writer = PackageWriter(target / name, bits)
        for buffer in ("freqs_cos", "freqs_sin"):
            writer.add(f"rope.{buffer}", getattr(model.rope, buffer).to(torch.float32))
        for key, tensor in tensors.items():
            path = key[: -len(".weight")]
            packable = (
                key.endswith(".weight") and tensor.ndim == 2 and tensor.shape[1] % GROUP_SIZE == 0
            )
            if bits is not None and packable and not unpacked(path):
                writer.add_packed(path, stored(tensor), bits)
            else:
                writer.add(key, stored(tensor))
        writer.close()

    variant = "wan2.2" if index.get("expand_timesteps") else "wan2.1"
    state = load_file(str(next((snapshot / "vae").glob("*.safetensors"))))
    assert set(state) == set(AutoencoderKLWan.from_pretrained(str(snapshot / "vae")).state_dict())
    writer = PackageWriter(target / "vae", None)
    for key, tensor in autoencoder_package_tensors(state, variant).items():
        writer.add(key, stored(tensor))
    writer.close()
    return target
