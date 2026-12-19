"""A miniature MiniMax-H3 snapshot with random weights, in the layout of the released repository.

Every component has the released architecture at a small width, so the code paths of the real
model run in seconds on a CPU: 52 conditioner layers (two more than the model reads), a vision
tower, a 4-block transformer, both autoencoders, a tokenizer and an image processor.
"""

from __future__ import annotations

import json
from pathlib import Path

WORDS = (
    "a red fox trots through fresh snow in birch forest at dawn the camera holds still wind "
    "soft crunch of paws sparse piano no music natural sound only starting from pictured it turns "
    "integrated_multimodal_description overall_soundscape non_diegetic_music Picture Shot 1 2 "
    ": . , < > [ ]"
).split()
SPECIAL_TOKENS = (
    "<|endoftext|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|image_pad|>",
    "<|video_pad|>",
)

TRANSFORMER_CONFIG = {
    "num_attention_heads": 4,
    "attention_head_dim": 32,
    "hidden_size": 64,
    "num_layers": 4,
    "num_refiner_layers": 1,
    "ffn_dim": 128,
    "in_channels": 24,
    "audio_in_channels": 32,
    "patch_size": (1, 2, 2),
    "text_dim": 64,
    "freq_dim": 32,
    "time_embed_hidden_dim": 64,
    "time_embed_dim": 64,
    "rope_freq_dim": 4,
}
VIDEO_AUTOENCODER_CONFIG = {
    "block_out_channels": (8, 16, 16, 32, 32, 32),
    "layers_per_block": 1,
    "norm_num_groups": 4,
    "decoder_num_layers": 2,
    "decoder_num_attention_heads": 2,
    "decoder_attention_head_dim": 16,
    "decoder_num_register_tokens": 2,
    "latents_mean": tuple(0.01 * index for index in range(24)),
    "latents_std": tuple(1.0 + 0.01 * index for index in range(24)),
}
AUDIO_AUTOENCODER_CONFIG = {
    "encoder_dim": 4,
    "latent_dim": 32,
    "latent_channels": 32,
    "num_attention_heads": 2,
    "decoder_dim": 256,
    "latents_mean": [0.01 * index for index in range(32)],
    "latents_std": [1.0 + 0.01 * index for index in range(32)],
}


def build_tokenizer(folder: Path):
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocabulary = {word: index for index, word in enumerate(dict.fromkeys(("<unk>", *WORDS)))}
    tokenizer = Tokenizer(models.WordLevel(vocabulary, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token="<unk>",
        pad_token="<|endoftext|>",
        additional_special_tokens=list(SPECIAL_TOKENS[1:]),
    )
    fast.save_pretrained(str(folder))
    return fast


def text_encoder_config(tokenizer):
    from transformers import Qwen3VLConfig

    token = tokenizer.convert_tokens_to_ids
    return Qwen3VLConfig(
        text_config={
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 52,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "vocab_size": len(tokenizer),
            "max_position_embeddings": 4096,
            "rope_scaling": {
                "mrope_interleaved": True,
                "mrope_section": [2, 3, 3],
                "rope_type": "default",
            },
        },
        vision_config={
            "depth": 3,
            "hidden_size": 32,
            "num_heads": 4,
            "intermediate_size": 64,
            "out_hidden_size": 64,
            "patch_size": 16,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "num_position_embeddings": 64,
            "deepstack_visual_indexes": [0, 1],
        },
        image_token_id=token("<|image_pad|>"),
        video_token_id=token("<|video_pad|>"),
        vision_start_token_id=token("<|vision_start|>"),
        vision_end_token_id=token("<|vision_end|>"),
    )


def build_snapshot(root: Path, seed: int = 0) -> Path:
    """Write the miniature snapshot into `root` and return it."""
    import torch
    from diffusers import (
        AutoencoderKLMiniMaxH3,
        AutoencoderKLMiniMaxH3Audio,
        MiniMaxH3Scheduler,
        MiniMaxH3Transformer3DModel,
    )
    from transformers import Qwen2VLImageProcessorFast, Qwen3VLForConditionalGeneration

    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    tokenizer = build_tokenizer(root / "tokenizer")

    processor = Qwen2VLImageProcessorFast(
        size={"shortest_edge": 32 * 32, "longest_edge": 64 * 64},
        patch_size=16,
        temporal_patch_size=2,
        merge_size=2,
        image_mean=[0.5, 0.5, 0.5],
        image_std=[0.5, 0.5, 0.5],
    )
    processor.save_pretrained(str(root / "processor"))

    conditioner = Qwen3VLForConditionalGeneration(text_encoder_config(tokenizer)).eval()
    with torch.no_grad():
        for parameter in conditioner.parameters():
            if parameter.ndim >= 2:
                # Wide enough that 50 layers neither vanish nor saturate.
                parameter.normal_(0.0, 0.08)
    conditioner.save_pretrained(str(root / "text_encoder"))

    transformer = MiniMaxH3Transformer3DModel(**TRANSFORMER_CONFIG).eval()
    with torch.no_grad():
        for name, parameter in transformer.named_parameters():
            if parameter.ndim >= 2:
                parameter.normal_(0.0, 0.05)
            elif name.endswith("bias"):
                parameter.normal_(0.0, 0.02)
    transformer.save_pretrained(str(root / "transformer"))

    AutoencoderKLMiniMaxH3(**VIDEO_AUTOENCODER_CONFIG).eval().save_pretrained(str(root / "vae"))
    AutoencoderKLMiniMaxH3Audio(**AUDIO_AUTOENCODER_CONFIG).eval().save_pretrained(
        str(root / "audio_vae")
    )
    MiniMaxH3Scheduler(shift=12.0).save_pretrained(str(root / "scheduler"))
    MiniMaxH3Scheduler(shift=3.0).save_pretrained(str(root / "audio_scheduler"))
    (root / "LICENSE").write_text("Test weights: random numbers.\n", encoding="utf-8")
    (root / "model_index.json").write_text(
        json.dumps({"_class_name": "MiniMaxH3ModularPipeline"}), encoding="utf-8"
    )
    return root


def load_reference_components(root: Path, dtype=None) -> dict:
    """The snapshot's components as the released pipeline loads them, whole and in memory."""
    import torch
    from diffusers import (
        AutoencoderKLMiniMaxH3,
        AutoencoderKLMiniMaxH3Audio,
        MiniMaxH3Scheduler,
        MiniMaxH3Transformer3DModel,
    )
    from transformers import AutoImageProcessor, AutoTokenizer, Qwen3VLForConditionalGeneration

    root = Path(root)
    dtype = dtype or torch.float32
    return {
        "tokenizer": AutoTokenizer.from_pretrained(str(root / "tokenizer")),
        "image_processor": AutoImageProcessor.from_pretrained(str(root / "processor")),
        "text_encoder": Qwen3VLForConditionalGeneration.from_pretrained(
            str(root / "text_encoder"), torch_dtype=dtype
        ).eval(),
        "transformer": MiniMaxH3Transformer3DModel.from_pretrained(
            str(root / "transformer"), torch_dtype=dtype
        ).eval(),
        "vae": AutoencoderKLMiniMaxH3.from_pretrained(str(root / "vae"), torch_dtype=dtype).eval(),
        "audio_vae": AutoencoderKLMiniMaxH3Audio.from_pretrained(str(root / "audio_vae")).eval(),
        "scheduler": MiniMaxH3Scheduler.from_pretrained(str(root / "scheduler")),
        "audio_scheduler": MiniMaxH3Scheduler.from_pretrained(str(root / "audio_scheduler")),
    }
