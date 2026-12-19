"""A miniature ERNIE-Image with random weights: a Diffusers snapshot and its MLX-Gen package.

The package's key mapping is written here from MLX-Gen's ERNIE mapping (the shared modulation as
`adaLN_modulation.linear`, the autoencoder's attention output without `.0`, convolution kernels
channel-last, the text encoder without the `language_model.` prefix of `Mistral3Model`).
"""

from __future__ import annotations

import json
from pathlib import Path

try:
    from tests._flux2_tiny import SPECIAL, VAE, WORDS, write_tokenizer
except ImportError:  # run from the tests folder
    from _flux2_tiny import SPECIAL, VAE, WORDS, write_tokenizer

TRANSFORMER = {
    "eps": 1e-06,
    "ffn_hidden_size": 128,
    "hidden_size": 64,
    "in_channels": 128,
    "num_attention_heads": 2,
    "num_layers": 2,
    "out_channels": 128,
    "patch_size": 1,
    "qk_layernorm": True,
    "rope_axes_dim": (8, 12, 12),
    "rope_theta": 256,
    "text_in_dim": 128,
}
TEXT_CONFIG = {
    "head_dim": 64,
    "hidden_act": "silu",
    "hidden_size": 128,
    "intermediate_size": 192,
    "max_position_embeddings": 4096,
    "num_attention_heads": 2,
    "num_hidden_layers": 3,
    "num_key_value_heads": 1,
    "rms_norm_eps": 1e-05,
    "rope_parameters": {
        "beta_fast": 32.0,
        "beta_slow": 1.0,
        "factor": 16.0,
        "mscale": 1.0,
        "mscale_all_dim": 1.0,
        "original_max_position_embeddings": 256,
        "rope_theta": 1000000.0,
        "rope_type": "yarn",
        "type": "yarn",
    },
    "sliding_window": None,
    "tie_word_embeddings": True,
    "vocab_size": len(SPECIAL) + len(WORDS),
    "bos_token_id": 2,
    "eos_token_id": 3,
}


def write_snapshot(root: Path, seed: int = 0) -> Path:
    import torch
    from diffusers import (
        AutoencoderKLFlux2,
        ErnieImageTransformer2DModel,
        FlowMatchEulerDiscreteScheduler,
    )
    from transformers import MistralConfig, MistralModel

    from abstractvision.backends.ernie_torch import SCHEDULER_CONFIG

    torch.manual_seed(seed)
    root = Path(root)
    transformer = ErnieImageTransformer2DModel(**TRANSFORMER)
    with torch.no_grad():
        for parameter in transformer.parameters():
            if parameter.abs().sum() == 0:  # the released model starts some layers at zero
                parameter.normal_(0.0, 0.05)
        transformer.final_linear.weight.mul_(8.0)
    transformer.save_pretrained(str(root / "transformer"))
    vae = AutoencoderKLFlux2(**VAE)
    with torch.no_grad():
        vae.bn.running_mean.normal_(0.0, 0.2)
        vae.bn.running_var.uniform_(0.5, 1.5)
    vae.save_pretrained(str(root / "vae"))
    MistralModel(MistralConfig(**TEXT_CONFIG)).save_pretrained(str(root / "text_encoder"))
    write_tokenizer(root / "tokenizer")
    FlowMatchEulerDiscreteScheduler.from_config(SCHEDULER_CONFIG).save_pretrained(
        str(root / "scheduler")
    )
    (root / "model_index.json").write_text(
        json.dumps(
            {
                "_class_name": "ErnieImagePipeline",
                "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
                "text_encoder": ["transformers", "MistralModel"],
                "tokenizer": ["transformers", "PreTrainedTokenizerFast"],
                "transformer": ["diffusers", "ErnieImageTransformer2DModel"],
                "vae": ["diffusers", "AutoencoderKLFlux2"],
            }
        ),
        encoding="utf-8",
    )
    return root


def _transformer_key(key: str) -> str:
    if key.startswith("adaLN_modulation.1."):
        return "adaLN_modulation.linear." + key.rsplit(".", 1)[1]
    return key


def _vae_key(key: str) -> str:
    return key.replace(".attentions.0.to_out.0.", ".attentions.0.to_out.")


def write_package(snapshot: Path, target: Path, bits: int | None) -> Path:
    import shutil

    import torch
    from diffusers import AutoencoderKLFlux2, ErnieImageTransformer2DModel
    from safetensors.torch import load_file
    from transformers import MistralConfig, MistralModel

    from abstractvision.backends import packed_weights as pw

    snapshot, target = Path(snapshot), Path(target)

    def linear_paths(model):
        return {
            n
            for n, m in model.named_modules()
            if isinstance(m, (torch.nn.Linear, torch.nn.Embedding))
        }

    linears = {
        "transformer": linear_paths(ErnieImageTransformer2DModel(**TRANSFORMER)),
        "vae": {p for p in linear_paths(AutoencoderKLFlux2(**VAE)) if ".attentions." in p},
        "text_encoder": linear_paths(MistralModel(MistralConfig(**TEXT_CONFIG))),
    }
    mapping = {"transformer": _transformer_key, "vae": _vae_key, "text_encoder": lambda k: k}
    for component in ("transformer", "text_encoder", "vae"):
        tensors = {}
        for path in sorted((snapshot / component).glob("*.safetensors")):
            tensors.update(load_file(str(path)))
        writer = pw.PackageWriter(target / component, bits)
        for key, tensor in tensors.items():
            if key.endswith("num_batches_tracked"):
                continue
            name = mapping[component](key)
            module = key.rsplit(".", 1)[0]
            if (
                bits is not None
                and key.endswith(".weight")
                and module in linears[component]
                and tensor.shape[-1] % 64 == 0
            ):
                writer.add_packed(name[: -len(".weight")], tensor, bits)
            elif tensor.ndim == 4:
                writer.add(name, tensor.permute(0, 2, 3, 1).contiguous())  # MLX: (out, kh, kw, in)
            else:
                writer.add(name, tensor)
        writer.close()
    # The front matter MLX-Gen writes: the source the package was made from.
    (target / "README.md").write_text(
        "---\nbase_model: baidu/ERNIE-Image-Turbo\n---\n", encoding="utf-8"
    )
    shutil.copytree(snapshot / "tokenizer", target / "tokenizer")
    return target
