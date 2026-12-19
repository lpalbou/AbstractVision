"""A miniature Z-Image with random weights: a Diffusers snapshot and its MLX-Gen package.

The package's key mapping is written here from MLX-Gen's `z_image_weight_mapping.py` (timestep MLP
as `linear1`/`linear2`, the final modulation at index 0, the autoencoder's wrapped convolutions and
norms), so the reverse mapping in `zimage_torch` is checked against code it does not share.
"""

from __future__ import annotations

import json
from pathlib import Path

try:
    from tests._flux2_tiny import SPECIAL, WORDS, write_tokenizer
except ImportError:  # run from the tests folder
    from _flux2_tiny import SPECIAL, WORDS, write_tokenizer

TEXT_HIDDEN = 64
TEXT_LAYERS = 4
TRANSFORMER = {
    "all_f_patch_size": (1,),
    "all_patch_size": (2,),
    "axes_dims": (8, 12, 12),
    "axes_lens": (64, 32, 32),
    "cap_feat_dim": TEXT_HIDDEN,
    "dim": 64,
    "in_channels": 16,
    "n_heads": 2,
    "n_kv_heads": 2,
    "n_layers": 1,
    "n_refiner_layers": 1,
    "norm_eps": 1e-05,
    "qk_norm": True,
    "rope_theta": 256.0,
    "t_scale": 1000.0,
}
VAE = {
    "act_fn": "silu",
    "block_out_channels": (64, 64, 64, 64),
    "down_block_types": ("DownEncoderBlock2D",) * 4,
    "force_upcast": True,
    "in_channels": 3,
    "latent_channels": 16,
    "latents_mean": None,
    "latents_std": None,
    "layers_per_block": 1,
    "mid_block_add_attention": True,
    "norm_num_groups": 32,
    "out_channels": 3,
    "sample_size": 128,
    "scaling_factor": 0.3611,
    "shift_factor": 0.1159,
    "up_block_types": ("UpDecoderBlock2D",) * 4,
    "use_post_quant_conv": False,
    "use_quant_conv": False,
}
TEXT_ENCODER = {
    "layers": TEXT_LAYERS,
    "hidden_size": TEXT_HIDDEN,
    "intermediate_size": 128,
    "heads": 2,
    "kv_heads": 1,
    "head_dim": 32,
    "vocab_size": len(SPECIAL) + len(WORDS),
}


def write_snapshot(root: Path, seed: int = 0) -> Path:
    import torch
    from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler, ZImageTransformer2DModel
    from transformers import Qwen3Config, Qwen3Model

    from abstractvision.backends.zimage_torch import SCHEDULER_CONFIG

    torch.manual_seed(seed)
    root = Path(root)
    transformer = ZImageTransformer2DModel(**TRANSFORMER)
    with torch.no_grad():
        # The released model starts its pad tokens and final layer at zero; random values here
        # make an image depend on its prompt and noise.
        for parameter in transformer.parameters():
            if parameter.abs().sum() == 0:
                parameter.normal_(0.0, 0.05)
        transformer.all_final_layer["2-1"].linear.weight.mul_(4.0)
    transformer.save_pretrained(str(root / "transformer"))
    AutoencoderKL(**VAE).save_pretrained(str(root / "vae"))
    config = Qwen3Config(
        vocab_size=TEXT_ENCODER["vocab_size"],
        hidden_size=TEXT_HIDDEN,
        intermediate_size=128,
        num_hidden_layers=TEXT_LAYERS,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        max_position_embeddings=1024,
        rms_norm_eps=1e-6,
        rope_theta=1000000,
        tie_word_embeddings=True,
    )
    Qwen3Model(config).save_pretrained(str(root / "text_encoder"))
    write_tokenizer(root / "tokenizer")
    FlowMatchEulerDiscreteScheduler.from_config(SCHEDULER_CONFIG).save_pretrained(
        str(root / "scheduler")
    )
    (root / "model_index.json").write_text(
        json.dumps(
            {
                "_class_name": "ZImagePipeline",
                "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
                "text_encoder": ["transformers", "Qwen3Model"],
                "tokenizer": ["transformers", "PreTrainedTokenizerFast"],
                "transformer": ["diffusers", "ZImageTransformer2DModel"],
                "vae": ["diffusers", "AutoencoderKL"],
            }
        ),
        encoding="utf-8",
    )
    return root


# MLX-Gen's z_image_weight_mapping, from the Diffusers key to the package key.
def _transformer_key(key: str) -> str:
    if key.startswith("t_embedder.mlp.0."):
        return "t_embedder.linear1." + key[len("t_embedder.mlp.0.") :]
    if key.startswith("t_embedder.mlp.2."):
        return "t_embedder.linear2." + key[len("t_embedder.mlp.2.") :]
    if key.startswith("all_final_layer.2-1.adaLN_modulation.1."):
        return "all_final_layer.2-1.adaLN_modulation.0." + key.rsplit(".", 1)[1]
    return key


_VAE_TARGETS = {
    "encoder.conv_in": "encoder.conv_in.conv2d",
    "encoder.conv_out": "encoder.conv_out.conv2d",
    "decoder.conv_in": "decoder.conv_in.conv",
    "decoder.conv_out": "decoder.conv_out.conv",
    "encoder.conv_norm_out": "encoder.conv_norm_out.norm",
    "decoder.conv_norm_out": "decoder.conv_norm_out.norm",
}


def _vae_key(key: str) -> str:
    module, name = key.rsplit(".", 1)
    return f"{_VAE_TARGETS.get(module, module)}.{name}"


def _linear_paths(model) -> set:
    import torch

    return {
        name
        for name, module in model.named_modules()
        if isinstance(module, (torch.nn.Linear, torch.nn.Embedding))
    }


def write_package(snapshot: Path, target: Path, bits: int | None) -> Path:
    import shutil

    from diffusers import AutoencoderKL, ZImageTransformer2DModel
    from safetensors.torch import load_file
    from transformers import Qwen3Model

    from abstractvision.backends import packed_weights as pw

    snapshot, target = Path(snapshot), Path(target)

    def tensors(component):
        out = {}
        for path in sorted((snapshot / component).glob("*.safetensors")):
            out.update(load_file(str(path)))
        return out

    linears = {
        "transformer": _linear_paths(ZImageTransformer2DModel(**TRANSFORMER)),
        "vae": {p for p in _linear_paths(AutoencoderKL(**VAE)) if ".attentions." in p},
        "text_encoder": _linear_paths(Qwen3Model.from_pretrained(str(snapshot / "text_encoder"))),
    }
    mapping = {"transformer": _transformer_key, "vae": _vae_key, "text_encoder": lambda k: k}
    for component in ("transformer", "text_encoder", "vae"):
        writer = pw.PackageWriter(target / component, bits)
        for key, tensor in tensors(component).items():
            name = mapping[component](key)
            module = key.rsplit(".", 1)[0]
            if (
                bits is not None
                and key.endswith(".weight")
                and module in linears[component]
                and tensor.shape[-1] % 64 == 0
            ):
                writer.add_packed(name[: -len(".weight")], tensor, bits)
            elif component == "vae" and tensor.ndim == 4:
                writer.add(name, tensor.permute(0, 2, 3, 1).contiguous())
            else:
                writer.add(name, tensor)
        writer.close()
    # The front matter MLX-Gen writes: the source the package was made from.
    (target / "README.md").write_text(
        "---\nbase_model: Tongyi-MAI/Z-Image-Turbo\n---\n", encoding="utf-8"
    )
    shutil.copytree(snapshot / "tokenizer", target / "tokenizer")
    return target
