"""A miniature FLUX.2 [klein] with random weights: a Diffusers snapshot and its MLX-Gen package.

The snapshot has the released layout (`Flux2Transformer2DModel`, `AutoencoderKLFlux2`, a Qwen3
causal LM with more layers than the prompt embedding reads, a word-level tokenizer with a chat
template), at a width the processor runs in seconds. `write_package` turns it into an MLX-Gen
package with the key mapping written here from MLX-Gen's `flux2_weight_mapping.py`, so the reverse
mapping in `flux2_torch` is checked against code it does not share.
"""

from __future__ import annotations

import json
from pathlib import Path

WORDS = (
    "a red fox sitting in fresh snow at sunrise detailed fur photograph turn the scene into "
    "watercolor painting blue sky over green hills"
).split()
SPECIAL = ["<pad>", "<unk>", "<|im_start|>", "<|im_end|>", "user", "assistant"]
CHAT_TEMPLATE = (
    "{% for message in messages %}<|im_start|> {{ message['role'] }} {{ message['content'] }} "
    "<|im_end|> {% endfor %}{% if add_generation_prompt %}<|im_start|> assistant {% endif %}"
)

TEXT_HIDDEN = 64
TEXT_LAYERS = 30  # more than the 28 the prompt embedding needs
TRANSFORMER = {
    "attention_head_dim": 32,
    "axes_dims_rope": (8, 8, 8, 8),
    "eps": 1e-6,
    "guidance_embeds": False,
    "in_channels": 128,
    "joint_attention_dim": 3 * TEXT_HIDDEN,
    "mlp_ratio": 3.0,
    "num_attention_heads": 2,
    "num_layers": 1,
    "num_single_layers": 1,
    "out_channels": None,
    "patch_size": 1,
    "rope_theta": 2000,
    "timestep_guidance_channels": 256,
}
VAE = {
    "act_fn": "silu",
    "batch_norm_eps": 1e-4,
    "batch_norm_momentum": 0.1,
    "block_out_channels": (64, 64, 64, 64),
    "down_block_types": ("DownEncoderBlock2D",) * 4,
    "in_channels": 3,
    "latent_channels": 32,
    "layers_per_block": 1,
    "mid_block_add_attention": True,
    "norm_num_groups": 32,
    "out_channels": 3,
    "patch_size": (2, 2),
    "sample_size": 128,
    "up_block_types": ("UpDecoderBlock2D",) * 4,
    "use_post_quant_conv": True,
    "use_quant_conv": True,
}


def tiny_size():
    from abstractvision.backends.flux2_package import Flux2Size

    return Flux2Size(
        key="tiny",
        joint_attention_dim=3 * TEXT_HIDDEN,
        num_layers=1,
        num_single_layers=1,
        num_attention_heads=2,
        text_hidden_size=TEXT_HIDDEN,
        text_intermediate_size=128,
        text_tied_embeddings=True,
        attention_head_dim=32,
        axes_dims_rope=(8, 8, 8, 8),
        text_heads=2,
        text_kv_heads=1,
        text_head_dim=32,
        vocab_size=len(SPECIAL) + len(WORDS),
    )


def write_tokenizer(folder: Path) -> None:
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {token: index for index, token in enumerate(SPECIAL + WORDS)}
    backend = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="<pad>", unk_token="<unk>", eos_token="<|im_end|>"
    )
    tokenizer.chat_template = CHAT_TEMPLATE
    tokenizer.save_pretrained(str(folder))


def write_snapshot(root: Path, seed: int = 0) -> Path:
    """A Diffusers snapshot of the miniature model (float32 weights)."""
    import torch
    from diffusers import (
        AutoencoderKLFlux2,
        FlowMatchEulerDiscreteScheduler,
        Flux2Transformer2DModel,
    )
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from abstractvision.backends.flux2_torch import SCHEDULER_CONFIG

    torch.manual_seed(seed)
    root = Path(root)
    transformer = Flux2Transformer2DModel(**TRANSFORMER)
    with torch.no_grad():
        # Larger output and text weights, so that an image depends on its prompt by many levels.
        transformer.proj_out.weight.mul_(8.0)
        transformer.context_embedder.weight.mul_(16.0)
    transformer.save_pretrained(str(root / "transformer"))
    vae = AutoencoderKLFlux2(**VAE)
    with torch.no_grad():
        vae.bn.running_mean.normal_(0.0, 0.2)
        vae.bn.running_var.uniform_(0.5, 1.5)
    vae.save_pretrained(str(root / "vae"))
    size = tiny_size()
    config = Qwen3Config(
        vocab_size=size.vocab_size,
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
    Qwen3ForCausalLM(config).save_pretrained(str(root / "text_encoder"))
    write_tokenizer(root / "tokenizer")
    FlowMatchEulerDiscreteScheduler.from_config(SCHEDULER_CONFIG).save_pretrained(
        str(root / "scheduler")
    )
    (root / "model_index.json").write_text(
        json.dumps(
            {
                "_class_name": "Flux2KleinPipeline",
                "is_distilled": True,
                "scheduler": ["diffusers", "FlowMatchEulerDiscreteScheduler"],
                "text_encoder": ["transformers", "Qwen3ForCausalLM"],
                "tokenizer": ["transformers", "PreTrainedTokenizerFast"],
                "transformer": ["diffusers", "Flux2Transformer2DModel"],
                "vae": ["diffusers", "AutoencoderKLFlux2"],
            }
        ),
        encoding="utf-8",
    )
    return root


# MLX-Gen's Flux2WeightMapping, from the Diffusers key to the package key (one rule per pattern).
def _transformer_key(key: str) -> str:
    if key.startswith("time_guidance_embed.timestep_embedder."):
        return "time_guidance_embed." + key[len("time_guidance_embed.timestep_embedder.") :]
    if key.startswith("transformer_blocks.") and ".attn.to_out.0." in key:
        return key.replace(".attn.to_out.0.", ".attn.to_out.")
    return key


def _vae_key(key: str) -> str:
    return key.replace(".attentions.0.to_out.0.", ".attentions.0.to_out.")


def write_package(snapshot: Path, target: Path, bits: int | None) -> Path:
    """The MLX-Gen package of a snapshot: linear layers packed at `bits` (None: stored whole)."""
    import shutil

    from safetensors.torch import load_file

    from abstractvision.backends import packed_weights as pw

    snapshot, target = Path(snapshot), Path(target)

    def tensors(component):
        out = {}
        for path in sorted((snapshot / component).glob("*.safetensors")):
            out.update(load_file(str(path)))
        return out

    def packable(key, tensor, linear_names):
        return (
            bits is not None
            and key.endswith(".weight")
            and tensor.ndim == 2
            and tensor.shape[1] % 64 == 0
            and linear_names(key)
        )

    writer = pw.PackageWriter(target / "transformer", bits)
    for key, tensor in tensors("transformer").items():
        name = _transformer_key(key)
        if packable(key, tensor, lambda k: True):
            writer.add_packed(name[: -len(".weight")], tensor, bits)
        else:
            writer.add(name, tensor)
    writer.close()

    writer = pw.PackageWriter(target / "text_encoder", bits)
    for key, tensor in tensors("text_encoder").items():
        if key.startswith("lm_head."):
            continue
        name = key[len("model.") :]
        if packable(key, tensor, lambda k: True):
            writer.add_packed(name[: -len(".weight")], tensor, bits)
        else:
            writer.add(name, tensor)
    writer.close()

    writer = pw.PackageWriter(target / "vae", bits)
    for key, tensor in tensors("vae").items():
        if key.endswith("num_batches_tracked"):
            continue
        name = _vae_key(key)
        if packable(key, tensor, lambda k: ".attentions." in k):
            writer.add_packed(name[: -len(".weight")], tensor, bits)
        elif tensor.ndim == 4:
            writer.add(name, tensor.permute(0, 2, 3, 1).contiguous())  # MLX: (out, kh, kw, in)
        else:
            writer.add(name, tensor)
    writer.close()
    # The front matter MLX-Gen writes: the source the package was made from.
    (target / "README.md").write_text(
        "---\nbase_model: black-forest-labs/FLUX.2-klein-4B\n---\n", encoding="utf-8"
    )
    shutil.copytree(snapshot / "tokenizer", target / "tokenizer")
    return target
