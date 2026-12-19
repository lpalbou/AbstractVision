"""Z-Image (Turbo) from MLX-Gen packages on PyTorch (NVIDIA cards).

`AbstractFramework/z-image-turbo-8bit` (and `-4bit`, and the base `z-image-*` packages) run here from
the files MLX-Gen runs on Apple silicon: the linear layers stay packed and are rebuilt for each
call (`packed_weights`). Diffusers supplies `ZImageTransformer2DModel`, `AutoencoderKL` and the
flow-matching scheduler, Transformers the Qwen3 text encoder and tokenizer. Prompt encoding, the
schedule, the loop and decoding are here and follow Diffusers' `ZImagePipeline` (Apache-2.0,
Copyright 2025 Alibaba Z-Image Team and The HuggingFace Team); placement and the prompt cache are
`packaged_image_torch`'s.

Turbo is guidance-distilled: 9 steps, no classifier-free guidance, no negative prompt. The base
model runs 50 steps with classifier-free guidance.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from ..errors import CapabilityNotSupportedError
from . import image_packages as ip
from .packaged_image_torch import (
    Denoiser,
    PackagedImagePipeline,
    PackageFolder,
    build_qwen3_text_encoder,
    channels_first,
    check_layout,
    pack_modules,
    text_store_bytes,
    to_device,
)

TRANSFORMER_CONFIG = {
    "all_f_patch_size": (1,),
    "all_patch_size": (2,),
    "axes_dims": (32, 48, 48),
    "axes_lens": (1536, 512, 512),
    "cap_feat_dim": 2560,
    "dim": 3840,
    "in_channels": 16,
    "n_heads": 30,
    "n_kv_heads": 30,
    "n_layers": 30,
    "n_refiner_layers": 2,
    "norm_eps": 1e-05,
    "qk_norm": True,
    "rope_theta": 256.0,
    "t_scale": 1000.0,
}
VAE_CONFIG = {
    "act_fn": "silu",
    "block_out_channels": (128, 256, 512, 512),
    "down_block_types": ("DownEncoderBlock2D",) * 4,
    "force_upcast": True,
    "in_channels": 3,
    "latent_channels": 16,
    "latents_mean": None,
    "latents_std": None,
    "layers_per_block": 2,
    "mid_block_add_attention": True,
    "norm_num_groups": 32,
    "out_channels": 3,
    "sample_size": 1024,
    "scaling_factor": 0.3611,
    "shift_factor": 0.1159,
    "up_block_types": ("UpDecoderBlock2D",) * 4,
    "use_post_quant_conv": False,
    "use_quant_conv": False,
}
SCHEDULER_CONFIG = {"num_train_timesteps": 1000, "use_dynamic_shifting": False, "shift": 3.0}
TEXT_ENCODER = {"layers": 36, "hidden_size": 2560, "intermediate_size": 9728}
MAX_SEQUENCE_LENGTH = 512
TOKEN_PIXELS = 16
DEFAULT_SIDE = 1024
DEFAULT_STRENGTH = 0.4  # the catalog's image_strength default (as on MLX-Gen)


def _lanczos() -> Any:
    from PIL import Image

    return getattr(Image, "Resampling", Image).LANCZOS


@dataclass(frozen=True)
class ZImageCheckpoint:
    turbo: bool
    steps: int
    guidance: float  # 0: no classifier-free guidance


TURBO = ZImageCheckpoint(turbo=True, steps=9, guidance=0.0)
BASE = ZImageCheckpoint(turbo=False, steps=50, guidance=4.0)


@dataclass
class ZImageOutput:
    images: list[Any]


def checkpoint_for(name: str) -> ZImageCheckpoint:
    """Turbo or base. A folder answers by the source its README declares (`base_model:`), else by
    a package name in its path; the two have the same tensors, so a folder that says neither is
    refused rather than guessed."""
    folder = Path(str(name)).expanduser()
    source = ip.declared_source(folder) if folder.is_dir() else None
    if source and "z-image" in source.lower():
        return TURBO if "turbo" in source.lower() else BASE
    match = ip.NAMES["zimage"].search(str(name))
    if match is not None:
        return TURBO if match.group("turbo") else BASE
    raise ip.UnknownCheckpointError(
        f"{name}: cannot tell Z-Image Turbo from the base model: the folder's README declares no "
        "Z-Image source (base_model:) and its name is no known package (AbstractFramework/z-image-turbo-{8bit,4bit}, AbstractFramework/z-image-{8bit,4bit})."
    )


def transformer_key(path: str) -> str:
    """The package key of a Diffusers transformer tensor path (MLX-Gen's z_image_weight_mapping)."""
    path = path.replace("t_embedder.mlp.0.", "t_embedder.linear1.")
    path = path.replace("t_embedder.mlp.2.", "t_embedder.linear2.")
    return path.replace(".adaLN_modulation.1.", ".adaLN_modulation.0.")


_VAE_RENAMES = (
    ("encoder.conv_in.", "encoder.conv_in.conv2d."),
    ("encoder.conv_out.", "encoder.conv_out.conv2d."),
    ("decoder.conv_in.", "decoder.conv_in.conv."),
    ("decoder.conv_out.", "decoder.conv_out.conv."),
    ("encoder.conv_norm_out.", "encoder.conv_norm_out.norm."),
    ("decoder.conv_norm_out.", "decoder.conv_norm_out.norm."),
)


def vae_key(path: str) -> str:
    for old, new in _VAE_RENAMES:
        if path.startswith(old):
            return new + path[len(old) :]
    return path


class ZImagePackage(PackageFolder):
    FILES = ip.COMMON_FILES
    LABEL = "Z-Image"

    def __init__(self, root: Path):
        super().__init__(root)
        self.checkpoint = checkpoint_for(str(self.root))


class ZImageTorchPipeline(PackagedImagePipeline):
    LABEL = "Z-Image"
    edit_request_options = frozenset({"image_strength"})  # latent image-to-image
    PACKAGE = ZImagePackage
    TRANSFORMER_CONFIG = TRANSFORMER_CONFIG
    VAE_CONFIG = VAE_CONFIG
    TEXT_ENCODER = TEXT_ENCODER
    RUNTIME_CLASSES = (
        ("diffusers", "ZImageTransformer2DModel"),
        ("diffusers", "AutoencoderKL"),
        ("diffusers", "FlowMatchEulerDiscreteScheduler"),
        ("transformers", "Qwen3Model"),
    )
    RUNTIME_HINT = "pip install -U 'diffusers>=0.36' transformers"

    def __init__(self, package: ZImagePackage, *, dtype: Any = None):
        super().__init__(package, dtype=dtype)
        self.checkpoint = package.checkpoint

    @staticmethod
    def handles(source: Any) -> bool:
        text = str(source or "").strip()
        if not text:
            return False
        folder = Path(text).expanduser()
        if folder.is_dir():
            return ip.package_family(folder) == "zimage"
        return ip.name_family(text) == "zimage"

    # ------------------------------------------------------------------ sizes and networks

    def text_bytes(self) -> int:
        return text_store_bytes(self.package.store("text_encoder"), self.TEXT_ENCODER["layers"])

    def denoiser_bytes(self) -> int:
        return self.package.store("transformer").nbytes() + self.package.store("vae").nbytes() * 2

    def activation_bytes(self) -> int:
        from .packaged_image_torch import GIB

        return 3 * GIB

    def _build_transformer(self, device: Any) -> Any:
        from accelerate import init_empty_weights
        from diffusers import ZImageTransformer2DModel

        from . import packed_weights as pw

        with init_empty_weights():
            model = ZImageTransformer2DModel(**self.TRANSFORMER_CONFIG)
        store = self.package.store("transformer")
        pack_modules(model, store, transformer_key)
        check_layout(model, store, transformer_key, label="Z-Image transformer")
        pw.load_tensors(model, store, "", device, dtype=self.compute_dtype, key_of=transformer_key)
        pw.move_computed_buffers(model, device)
        return model.eval()

    def _build_vae(self, device: Any) -> Any:
        import torch
        from accelerate import init_empty_weights
        from diffusers import AutoencoderKL

        from . import packed_weights as pw

        with init_empty_weights():
            model = AutoencoderKL(**self.VAE_CONFIG)
        store = self.package.store("vae")
        pack_modules(model, store, vae_key)
        check_layout(model, store, vae_key, label="Z-Image autoencoder", channel_last=True)
        pw.load_tensors(
            model, store, "", device, dtype=torch.float32, key_of=vae_key, transform=channels_first
        )
        model.to(device)
        return model.eval()

    def _build_text_encoder(self, device: Any) -> Any:
        text = self.TEXT_ENCODER
        return build_qwen3_text_encoder(
            self.package.store("text_encoder"),
            device,
            self.compute_dtype,
            layers=text["layers"],
            hidden_size=text["hidden_size"],
            intermediate_size=text["intermediate_size"],
            heads=text.get("heads", 32),
            kv_heads=text.get("kv_heads", 8),
            head_dim=text.get("head_dim", 128),
            vocab_size=text.get("vocab_size", 151936),
        )

    # ------------------------------------------------------------------ prompt

    def _encode_text(self, encoder: Any, prompt: str) -> Any:
        import torch

        text = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        inputs = self.tokenizer(
            [text],
            padding="max_length",
            max_length=MAX_SEQUENCE_LENGTH,
            truncation=True,
            return_tensors="pt",
        )
        device = self.text_device
        mask = inputs.attention_mask.to(device).bool()
        # PyTorch's own attention kernel order for the text encoder: the cuDNN-first order of the
        # transformer gives padded (masked) rows other values than Diffusers' run, and FLUX.2 reads
        # every one of the 512 positions.
        with torch.inference_mode():
            hidden = encoder(
                input_ids=inputs.input_ids.to(device),
                attention_mask=mask,
                output_hidden_states=True,
            ).hidden_states[-2]
            # The prompt's own tokens only: the transformer pads captions itself.
            return hidden[0][mask[0]].to(self.compute_dtype).contiguous()

    # ------------------------------------------------------------------ generation

    def _resolve_guidance(self, guidance: float | None, negative_prompt: str | None) -> float:
        if self.checkpoint.turbo:
            if negative_prompt:
                raise CapabilityNotSupportedError(
                    "Z-Image Turbo is guidance-distilled and takes no negative prompt",
                    field="negative_prompt",
                    supported=(),
                )
            if guidance is not None and float(guidance) not in (0.0, 1.0):
                raise CapabilityNotSupportedError(
                    "Z-Image Turbo is guidance-distilled and takes no guidance scale "
                    "(leave it unset, or 0)",
                    field="guidance_scale",
                    supported=(),
                )
            return 0.0
        return self.checkpoint.guidance if guidance is None else float(guidance)

    def _generate(
        self,
        d: Denoiser,
        *,
        prompt: str,
        negative_prompt: str | None = None,
        image: Any = None,
        width: int | None = None,
        height: int | None = None,
        num_inference_steps: int | None = None,
        guidance_scale: float | None = None,
        generator: Any = None,
        latents: Any = None,
        callback_on_step_end: Callable[..., Any] | None = None,
        image_strength: float | None = None,
    ) -> ZImageOutput:
        import time

        import torch

        source = self._source_image(image)
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Z-Image needs a prompt")
        steps = self.checkpoint.steps if num_inference_steps is None else int(num_inference_steps)
        if steps < 1:
            raise ValueError(f"Z-Image needs at least one step, got {steps}")
        guidance = self._resolve_guidance(guidance_scale, negative_prompt)
        if source is not None:
            width = width or source.width
            height = height or source.height
        width = int(width or DEFAULT_SIDE)
        height = int(height or DEFAULT_SIDE)
        rows, cols = 2 * (height // TOKEN_PIXELS), 2 * (width // TOKEN_PIXELS)
        strength = None
        if source is not None:
            strength = DEFAULT_STRENGTH if image_strength is None else float(image_strength)
            if not 0.0 < strength <= 1.0:
                raise CapabilityNotSupportedError(
                    f"image_strength is in (0, 1], got {image_strength!r}", field="image_strength"
                )
            source = source.resize((cols * 8, rows * 8), _lanczos())
        if rows < 2 or cols < 2:
            raise ValueError(f"Z-Image needs at least {TOKEN_PIXELS} pixels per side")
        device = d.device
        timings: dict[str, Any] = {}
        start = time.perf_counter()
        with d.lock, torch.inference_mode():
            embeds = self.encoded_on(prompt, device)
            negative = self.encoded_on(negative_prompt or "", device) if guidance > 1.0 else None
            timings["encode_s"] = time.perf_counter() - start
            noise = self.initial_noise((1, 16, rows, cols), generator, latents).to(device)
            mark = time.perf_counter()
            start_latents = self._encode_image(d, source) if source is not None else None
            noise = self._denoise(
                d,
                noise,
                embeds,
                negative,
                steps,
                guidance,
                callback_on_step_end,
                start=start_latents,
                strength=strength,
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            timings["denoise_s"] = time.perf_counter() - mark
            mark = time.perf_counter()
            self.settle_before_decode(d)
            result = self._decode(d, noise)
            timings["decode_s"] = time.perf_counter() - mark
        timings["total_s"] = time.perf_counter() - start
        timings["device"] = str(device)
        self.timings.update(timings)
        return ZImageOutput(images=[result])

    @staticmethod
    def _scheduler(device: Any, steps: int, image_seq_len: int) -> Any:
        import torch
        from diffusers import FlowMatchEulerDiscreteScheduler

        scheduler = FlowMatchEulerDiscreteScheduler.from_config(SCHEDULER_CONFIG)
        # Diffusers' `calculate_shift`; with a static shift the scheduler does not read it.
        slope = (1.15 - 0.5) / (4096 - 256)
        mu = image_seq_len * slope + (0.5 - slope * 256)
        sigmas = torch.linspace(1.0, 1 / steps, steps).tolist()
        scheduler.set_timesteps(sigmas=sigmas, device=device, mu=mu)
        scheduler.set_begin_index(0)
        return scheduler

    def _denoise(
        self,
        d: Denoiser,
        latents: Any,
        embeds: Any,
        negative: Any,
        steps: int,
        guidance: float,
        callback: Callable[..., Any] | None,
        *,
        start: Any = None,
        strength: float | None = None,
    ) -> Any:
        scheduler = self._scheduler(
            d.device, steps, (latents.shape[2] // 2) * (latents.shape[3] // 2)
        )
        timesteps = scheduler.timesteps
        if start is not None:
            # Latent image-to-image (Diffusers' ZImageImg2ImgPipeline): the schedule's last
            # `strength` part, from the source noised to its first time.
            first = int(max(steps - min(steps * strength, steps), 0))
            timesteps = timesteps[first:]
            if len(timesteps) < 1:
                raise CapabilityNotSupportedError(
                    f"image_strength {strength} leaves no step of {steps}; raise it or the steps",
                    field="image_strength",
                )
            scheduler.set_begin_index(first)
            latents = scheduler.scale_noise(start, timesteps[:1], latents)
        dtype = self.compute_dtype
        with self._attention(d.device):
            for index, t in enumerate(timesteps):
                timestep = (1000 - t.expand(1)) / 1000
                x = latents.to(dtype).unsqueeze(2)
                if negative is not None:
                    outputs = d.transformer(
                        [x[0], x[0]], timestep.repeat(2), [embeds, negative], return_dict=False
                    )[0]
                    positive, unconditional = outputs[0].float(), outputs[1].float()
                    # MLX-Gen's convention (`neg + g * (pos - neg)`), so that a guidance scale
                    # means the same on both hosts; Diffusers' ZImagePipeline adds one (its
                    # `pos + g * (pos - neg)` is MLX-Gen's g + 1).
                    prediction = unconditional + guidance * (positive - unconditional)
                else:
                    prediction = d.transformer([x[0]], timestep, [embeds], return_dict=False)[0][0]
                    prediction = prediction.float()
                velocity = -prediction.squeeze(1).unsqueeze(0)
                latents = scheduler.step(velocity, t, latents, return_dict=False)[0]
                if callback is not None:
                    callback(self, index, t, {})
        return latents

    @staticmethod
    def _source_image(image: Any) -> Any:
        if image is None:
            return None
        images = list(image) if isinstance(image, (list, tuple)) else [image]
        if len(images) != 1:
            raise CapabilityNotSupportedError(
                f"Z-Image edits one image (latent image-to-image), got {len(images)}",
                field="reference_images",
            )
        from PIL import ImageOps

        return ImageOps.exif_transpose(images[0]).convert("RGB")

    def _encode_image(self, d: Denoiser, image: Any) -> Any:
        import numpy as np
        import torch

        pixels = np.asarray(image, dtype=np.float32) / 127.5 - 1.0
        pixels = torch.from_numpy(pixels).permute(2, 0, 1)[None].to(d.vae_device, torch.float32)
        latents = d.vae.encode(pixels).latent_dist.mode()
        config = self.VAE_CONFIG
        return to_device((latents - config["shift_factor"]) * config["scaling_factor"], d.device)

    def _decode(self, d: Denoiser, latents: Any) -> Any:
        import torch
        from PIL import Image

        config = self.VAE_CONFIG
        latents = to_device(latents, d.vae_device).to(torch.float32)
        latents = latents / config["scaling_factor"] + config["shift_factor"]
        pixels = d.vae.decode(latents, return_dict=False)[0]
        pixels = ((pixels.float() / 2 + 0.5).clamp(0, 1) * 255).round().to(torch.uint8)
        return Image.fromarray(pixels[0].permute(1, 2, 0).cpu().numpy())
