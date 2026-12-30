"""FLUX.2 [klein] from MLX-Gen packages on PyTorch (NVIDIA cards).

The AbstractFramework packages that MLX-Gen runs on Apple silicon (`AbstractFramework/flux.2-klein-
4b-8bit`, `-9b-8bit`, the `-base-` checkpoints and the `-4bit` ones) run here from the same files:
the linear layers stay packed (`packed_weights.PackedLinear`, 2 to 8 bits) and are rebuilt for the
length of each call, the rest is read as stored. Diffusers supplies the network classes
(`Flux2Transformer2DModel`, `AutoencoderKLFlux2`, the flow-matching scheduler), Transformers the
Qwen3 text encoder and the tokenizer. Prompt encoding, latent layout, reference conditioning, the
schedule, the loop, decoding and device placement are here; they follow Diffusers'
`Flux2KleinPipeline` (Apache-2.0, Copyright 2025 Black Forest Labs and The HuggingFace Team).

Placement. The text encoder runs once per prompt, the transformer once per step. With two or more
visible cards (`device="cuda"`), the text encoder sits on the second card and the transformer and
autoencoder on the first, so nothing moves between prompts; with one card everything sits on it
when it fits with room to work, else the text encoder is read onto the card for an encode and
dropped after it (its files stay in the system cache, and encoded prompts are kept).

Torch and the libraries are imported inside methods: importing this module costs nothing.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from ..errors import CapabilityNotSupportedError
from . import flux2_package as fp
from .packaged_image_torch import (
    GIB,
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
from .packaged_lora import convert_flux2_lora_state_dict

TRANSFORMER_CONFIG = {
    "attention_head_dim": 128,
    "axes_dims_rope": (32, 32, 32, 32),
    "eps": 1e-6,
    "guidance_embeds": False,
    "in_channels": 128,
    "mlp_ratio": 3.0,
    "out_channels": None,
    "patch_size": 1,
    "rope_theta": 2000,
    "timestep_guidance_channels": 256,
}
VAE_CONFIG = {
    "act_fn": "silu",
    "batch_norm_eps": 1e-4,
    "batch_norm_momentum": 0.1,
    "block_out_channels": (128, 256, 512, 512),
    "down_block_types": ("DownEncoderBlock2D",) * 4,
    "in_channels": 3,
    "latent_channels": 32,
    "layers_per_block": 2,
    "mid_block_add_attention": True,
    "norm_num_groups": 32,
    "out_channels": 3,
    "patch_size": (2, 2),
    "sample_size": 1024,
    "up_block_types": ("UpDecoderBlock2D",) * 4,
    "use_post_quant_conv": True,
    "use_quant_conv": True,
}
SCHEDULER_CONFIG = {
    "base_image_seq_len": 256,
    "base_shift": 0.5,
    "invert_sigmas": False,
    "max_image_seq_len": 4096,
    "max_shift": 1.15,
    "num_train_timesteps": 1000,
    "shift": 3.0,
    "shift_terminal": None,
    "stochastic_sampling": False,
    "time_shift_type": "exponential",
    "use_beta_sigmas": False,
    "use_dynamic_shifting": True,
    "use_exponential_sigmas": False,
    "use_karras_sigmas": False,
}
TEXT_LAYERS = (9, 18, 27)  # the Qwen3 hidden states the transformer reads, stacked
MAX_SEQUENCE_LENGTH = 512
TOKEN_PIXELS = 16  # 8x autoencoder, 2x2 patches
DEFAULT_SIDE = 1024
REFERENCE_MAX_PIXELS = 1024 * 1024
REFERENCE_MIN_SIDE = 64
REFERENCE_MAX_ASPECT = 8
MAX_REFERENCES = 10


@dataclass
class Flux2Output:
    images: list[Any]  # PIL.Image.Image


def compute_empirical_mu(image_seq_len: int, num_steps: int) -> float:
    """The schedule shift for a canvas and a step count (Diffusers `compute_empirical_mu`)."""
    a1, b1 = 8.73809524e-05, 1.89833333
    a2, b2 = 0.00016927, 0.45666666
    if image_seq_len > 4300:
        return float(a2 * image_seq_len + b2)
    m_200 = a2 * image_seq_len + b2
    m_10 = a1 * image_seq_len + b1
    a = (m_200 - m_10) / 190.0
    b = m_200 - 200.0 * a
    return float(a * num_steps + b)


def transformer_key(path: str) -> str:
    """The package key of a Diffusers transformer tensor path (MLX-Gen's `Flux2WeightMapping`)."""
    path = path.replace("time_guidance_embed.timestep_embedder.", "time_guidance_embed.")
    return path.replace(".attn.to_out.0.", ".attn.to_out.")


def vae_key(path: str) -> str:
    return path.replace(".to_out.0.", ".to_out.")


class Flux2Package(PackageFolder):
    """A FLUX.2 [klein] package: its size from the stored text projection, its checkpoint from its
    name."""

    FILES = fp.PACKAGE_FILES
    LABEL = "FLUX.2 [klein]"

    def __init__(self, root: Path):
        super().__init__(root)
        self.size = fp.package_size(self.root)
        self.checkpoint = fp.checkpoint_for(str(self.root))


class Flux2TorchPipeline(PackagedImagePipeline):

    # Adapter files in the kohya, PEFT and ai-toolkit spellings are read through Diffusers'
    # own converters; the Diffusers spelling passes through (`packaged_lora`).
    LORA_CONVERTER = staticmethod(convert_flux2_lora_state_dict)
    reference_image_limit = MAX_REFERENCES
    edit_request_options = frozenset({"image_strength"})  # the latent image-to-image route
    VAE_CONFIG = VAE_CONFIG  # the same autoencoder for every size
    LABEL = "FLUX.2 [klein]"
    PACKAGE = Flux2Package
    RUNTIME_CLASSES = (
        ("diffusers", "Flux2Transformer2DModel"),
        ("diffusers", "AutoencoderKLFlux2"),
        ("diffusers", "FlowMatchEulerDiscreteScheduler"),
        ("transformers", "Qwen3Model"),
    )
    RUNTIME_HINT = "pip install -U 'diffusers>=0.37' transformers"

    def __init__(self, package: Flux2Package, *, dtype: Any = None):
        super().__init__(package, dtype=dtype)
        self.size = package.size
        self.checkpoint = package.checkpoint

    @staticmethod
    def handles(source: Any) -> bool:
        text = str(source or "").strip()
        if not text:
            return False
        folder = Path(text).expanduser()
        if folder.is_dir():
            return fp.is_flux2_package(folder)
        match = fp.name_match(text)
        return match is not None and match.group("bits").lower() != "bf16"

    # ------------------------------------------------------------------ sizes

    def text_bytes(self) -> int:
        return text_store_bytes(self.package.store("text_encoder"), max(TEXT_LAYERS) + 1)

    def denoiser_bytes(self) -> int:
        # The transformer as stored, the autoencoder in float32.
        return self.package.store("transformer").nbytes() + self.package.store("vae").nbytes() * 2

    def activation_bytes(self) -> int:
        # What a 1024x1024 image needs beyond the weights (measured: about 3 GiB for 4B).
        return 3 * GIB if self.size.key == "4b" else 4 * GIB

    def _build_transformer(self, device: Any) -> Any:
        from accelerate import init_empty_weights
        from diffusers import Flux2Transformer2DModel

        from . import packed_weights as pw

        size = self.size
        config = dict(
            TRANSFORMER_CONFIG,
            num_layers=size.num_layers,
            num_single_layers=size.num_single_layers,
            num_attention_heads=size.num_attention_heads,
            joint_attention_dim=size.joint_attention_dim,
            attention_head_dim=size.attention_head_dim,
            axes_dims_rope=tuple(size.axes_dims_rope),
        )
        with init_empty_weights():
            model = Flux2Transformer2DModel(**config)
        store = self.package.store("transformer")
        pack_modules(model, store, transformer_key)
        check_layout(model, store, transformer_key, label="FLUX.2 [klein] transformer")
        pw.load_tensors(model, store, "", device, dtype=self.compute_dtype, key_of=transformer_key)
        pw.move_computed_buffers(model, device)
        return model.eval()

    def _build_vae(self, device: Any) -> Any:
        import torch
        from accelerate import init_empty_weights
        from diffusers import AutoencoderKLFlux2

        from . import packed_weights as pw

        with init_empty_weights():
            model = AutoencoderKLFlux2(**self.VAE_CONFIG)
        store = self.package.store("vae")
        pack_modules(model, store, vae_key)
        check_layout(
            model,
            store,
            vae_key,
            label="FLUX.2 [klein] autoencoder",
            channel_last=True,
            skip=lambda path: path.endswith("num_batches_tracked"),
            unread_ok=lambda key: key.endswith("num_batches_tracked"),  # a training counter
        )

        pw.load_tensors(
            model,
            store,
            "",
            device,
            dtype=torch.float32,
            key_of=vae_key,
            transform=channels_first,
            skip=lambda path: path.endswith("num_batches_tracked"),
        )
        # The packed attention layers of the mid blocks rebuild their weights in the input's dtype.
        model.to(device)
        return model.eval()

    def _build_text_encoder(self, device: Any) -> Any:
        size = self.size
        return build_qwen3_text_encoder(
            self.package.store("text_encoder"),
            device,
            self.compute_dtype,
            # hidden_states[k] for k < keep: the last one read is still before the final norm.
            layers=max(TEXT_LAYERS) + 1,
            hidden_size=size.text_hidden_size,
            intermediate_size=size.text_intermediate_size,
            heads=size.text_heads,
            kv_heads=size.text_kv_heads,
            head_dim=size.text_head_dim,
            vocab_size=size.vocab_size,
            tied=size.text_tied_embeddings,
        )

    # ------------------------------------------------------------------ prompt

    def encode_prompt(self, prompt: str, device: Any = None) -> tuple[Any, Any]:
        """(embeds, text ids) on `device` (the main device by default); encoded prompts are kept,
        on the device of the text encoder."""
        import torch

        device = device or self.main_device
        embeds = self.encoded_on(prompt, device)
        length = embeds.shape[1]
        text_ids = torch.cartesian_prod(
            torch.arange(1), torch.arange(1), torch.arange(1), torch.arange(length)
        )[None].to(device)
        return embeds, text_ids

    def _encode_text(self, encoder: Any, prompt: str) -> Any:
        import torch

        text = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=MAX_SEQUENCE_LENGTH,
        )
        device = self.text_device
        # PyTorch's own attention kernel order for the text encoder: the cuDNN-first order of the
        # transformer gives padded (masked) rows other values than Diffusers' run, and FLUX.2 reads
        # every one of the 512 positions.
        with torch.inference_mode():
            output = encoder(
                input_ids=inputs["input_ids"].to(device),
                attention_mask=inputs["attention_mask"].to(device),
                output_hidden_states=True,
                use_cache=False,
            )
            stacked = torch.stack([output.hidden_states[k] for k in TEXT_LAYERS], dim=1)
            batch, layers, length, hidden = stacked.shape
            embeds = stacked.permute(0, 2, 1, 3).reshape(batch, length, layers * hidden)
            return embeds.to(self.compute_dtype).contiguous()

    # ------------------------------------------------------------------ references

    @staticmethod
    def prepare_reference(image: Any) -> Any:
        """A reference image as the model reads it: within 1024x1024 pixels, sides on the grid."""
        from PIL import Image, ImageOps

        image = ImageOps.exif_transpose(image).convert("RGB")
        width, height = image.size
        if width < REFERENCE_MIN_SIDE or height < REFERENCE_MIN_SIDE:
            raise ValueError(
                f"A FLUX.2 reference image needs at least {REFERENCE_MIN_SIDE} pixels per side, "
                f"got {width}x{height}"
            )
        if max(width / height, height / width) > REFERENCE_MAX_ASPECT:
            raise ValueError(
                f"A FLUX.2 reference image's aspect ratio is at most {REFERENCE_MAX_ASPECT}:1, "
                f"got {width}x{height}"
            )
        if width * height > REFERENCE_MAX_PIXELS:
            scale = math.sqrt(REFERENCE_MAX_PIXELS / (width * height))
            image = image.resize(
                (int(width * scale), int(height * scale)), Image.Resampling.LANCZOS
            )
            width, height = image.size
        target_w = width // TOKEN_PIXELS * TOKEN_PIXELS
        target_h = height // TOKEN_PIXELS * TOKEN_PIXELS
        # Diffusers' "crop" resize: scale to cover the target, then crop the centre.
        ratio = max(target_w / width, target_h / height)
        resized_w, resized_h = round(width * ratio), round(height * ratio)
        if (resized_w, resized_h) != (width, height):
            image = image.resize((resized_w, resized_h), Image.Resampling.LANCZOS)
        left, top = (resized_w - target_w) // 2, (resized_h - target_h) // 2
        return image.crop((left, top, left + target_w, top + target_h))

    def _encode_references(self, d: Denoiser, images: Sequence[Any]) -> tuple[Any, Any]:
        import numpy as np
        import torch

        mean, std = self._latent_statistics(d)
        tokens, ids = [], []
        for index, image in enumerate(images):
            pixels = np.asarray(image, dtype=np.float32) / 127.5 - 1.0
            pixels = torch.from_numpy(pixels).permute(2, 0, 1)[None].to(d.vae_device, torch.float32)
            latents = d.vae.encode(pixels).latent_dist.mode()
            latents = (self._patchify(latents) - mean) / std
            _, channels, rows, cols = latents.shape
            tokens.append(latents.reshape(1, channels, rows * cols).permute(0, 2, 1))
            t = torch.tensor([10 + 10 * index])
            ids.append(
                torch.cartesian_prod(t, torch.arange(rows), torch.arange(cols), torch.arange(1))
            )
        return (
            to_device(torch.cat(tokens, dim=1).to(self.compute_dtype), d.device),
            torch.cat(ids, dim=0)[None].to(d.device),
        )

    # ------------------------------------------------------------------ generation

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
    ) -> Flux2Output:
        import time

        import torch

        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("FLUX.2 needs a prompt")
        steps = self.checkpoint.steps if num_inference_steps is None else int(num_inference_steps)
        if steps < 1:
            raise ValueError(f"FLUX.2 needs at least one step, got {steps}")
        guidance = self._resolve_guidance(guidance_scale, negative_prompt)
        references = (
            [] if image is None else list(image) if isinstance(image, (list, tuple)) else [image]
        )
        source = None
        if image_strength is not None:
            # The latent route (MLX-Gen's `image_strength`): the image is noised and denoised,
            # with no reference conditioning.
            strength = float(image_strength)
            if not 0.0 < strength <= 1.0 or len(references) != 1:
                raise CapabilityNotSupportedError(
                    "image_strength is in (0, 1] and takes one image (no reference_images), got "
                    f"{image_strength!r} with {len(references)} images",
                    field="image_strength",
                )
            from PIL import ImageOps

            source = ImageOps.exif_transpose(references[0]).convert("RGB")
            width = width or source.width
            height = height or source.height
            references = []
        prepared = [self.prepare_reference(each) for each in references]
        if prepared:
            width = width or prepared[0].width
            height = height or prepared[0].height
        width = int(width or DEFAULT_SIDE)
        height = int(height or DEFAULT_SIDE)
        rows, cols = height // TOKEN_PIXELS, width // TOKEN_PIXELS
        if rows < 1 or cols < 1:
            raise ValueError(f"FLUX.2 needs at least {TOKEN_PIXELS} pixels per side")
        device = d.device
        timings = {}
        start = time.perf_counter()
        with d.lock, torch.inference_mode():
            embeds, text_ids = self.encode_prompt(prompt, device)
            negative = (
                self.encode_prompt(negative_prompt or "", device) if guidance is not None else None
            )
            timings["encode_s"] = time.perf_counter() - start
            noise = self.initial_noise((1, 128, rows, cols), generator, latents)
            tokens = noise.reshape(1, 128, rows * cols).permute(0, 2, 1)
            tokens = tokens.to(device, self.compute_dtype)
            first = 0
            if source is not None:
                # MLX-Gen's init_time_step: the last `strength` part of the schedule.
                first = steps - min(steps, max(1, int(steps * float(image_strength))))
                clean = self._encode_source(d, source, rows, cols)
                sigma = float(self._scheduler(device, steps, rows * cols).sigmas[first])
                tokens = ((1 - sigma) * clean.float() + sigma * tokens.float()).to(
                    self.compute_dtype
                )
            image_ids = torch.cartesian_prod(
                torch.arange(1), torch.arange(rows), torch.arange(cols), torch.arange(1)
            )[None].to(device)
            cond_tokens = cond_ids = None
            mark = time.perf_counter()
            if prepared:
                cond_tokens, cond_ids = self._encode_references(d, prepared)
            timings["references_s"] = time.perf_counter() - mark
            mark = time.perf_counter()
            tokens = self._denoise(
                d,
                tokens,
                image_ids,
                (embeds, text_ids),
                negative,
                cond_tokens,
                cond_ids,
                steps,
                guidance,
                callback_on_step_end,
                first=first,
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            timings["denoise_s"] = time.perf_counter() - mark
            mark = time.perf_counter()
            self.settle_before_decode(d)
            result = self._decode(d, tokens, rows, cols)
            timings["decode_s"] = time.perf_counter() - mark
        timings["total_s"] = time.perf_counter() - start
        timings["device"] = str(device)
        self.timings.update(timings)
        return Flux2Output(images=[result])

    def _resolve_guidance(
        self, guidance: float | None, negative_prompt: str | None
    ) -> float | None:
        if self.checkpoint.distilled:
            if negative_prompt:
                raise CapabilityNotSupportedError(
                    "FLUX.2 [klein] is guidance-distilled and takes no negative prompt; "
                    "use a [klein] base package",
                    field="negative_prompt",
                    supported=(),
                )
            if guidance is not None and float(guidance) != 1.0:
                raise CapabilityNotSupportedError(
                    "FLUX.2 [klein] is guidance-distilled and takes no guidance scale "
                    "(leave it unset, or 1.0)",
                    field="guidance_scale",
                    supported=(),
                )
            return None
        scale = self.checkpoint.guidance if guidance is None else float(guidance)
        return scale if scale > 1.0 else None

    @staticmethod
    def _scheduler(device: Any, steps: int, image_seq_len: int) -> Any:
        import numpy as np
        from diffusers import FlowMatchEulerDiscreteScheduler

        scheduler = FlowMatchEulerDiscreteScheduler.from_config(SCHEDULER_CONFIG)
        sigmas = np.linspace(1.0, 1 / steps, steps)
        scheduler.set_timesteps(
            sigmas=sigmas,
            device=device,
            mu=compute_empirical_mu(image_seq_len=image_seq_len, num_steps=steps),
        )
        scheduler.set_begin_index(0)
        return scheduler

    def _denoise(
        self,
        d: Denoiser,
        tokens: Any,
        image_ids: Any,
        text: tuple[Any, Any],
        negative: tuple[Any, Any] | None,
        cond_tokens: Any,
        cond_ids: Any,
        steps: int,
        guidance: float | None,
        callback: Callable[..., Any] | None,
        first: int = 0,
    ) -> Any:
        import torch

        scheduler = self._scheduler(d.device, steps, tokens.shape[1])
        timesteps = scheduler.timesteps[first:]
        if first:
            scheduler.set_begin_index(first)
        count = tokens.shape[1]
        ids = image_ids if cond_ids is None else torch.cat([image_ids, cond_ids], dim=1)
        partner = self.guidance_partner(d) if negative is not None else None
        try:
            if partner is not None:
                far = partner.device
                far_negative = (to_device(negative[0], far), to_device(negative[1], far))
                far_ids = to_device(ids, far)
            with self._attention(d.device):
                for index, t in enumerate(timesteps):
                    timestep = (t.expand(tokens.shape[0]).to(tokens.dtype)) / 1000
                    model_input = (
                        tokens if cond_tokens is None else torch.cat([tokens, cond_tokens], 1)
                    )
                    pending = None
                    if partner is not None:

                        def unconditional_far(x=model_input, step=timestep) -> Any:
                            with torch.inference_mode(), self._attention(far):
                                out = partner.transformer(
                                    hidden_states=to_device(x, far),
                                    timestep=to_device(step, far),
                                    guidance=None,
                                    encoder_hidden_states=far_negative[0],
                                    txt_ids=far_negative[1],
                                    img_ids=far_ids,
                                    return_dict=False,
                                )[0][:, :count]
                                return to_device(out, d.device)

                        pending = self.beside(unconditional_far)
                    velocity = d.transformer(
                        hidden_states=model_input,
                        timestep=timestep,
                        guidance=None,
                        encoder_hidden_states=text[0],
                        txt_ids=text[1],
                        img_ids=ids,
                        return_dict=False,
                    )[0][:, :count]
                    if negative is not None:
                        if pending is not None:
                            unconditional = pending()
                        else:
                            unconditional = d.transformer(
                                hidden_states=model_input,
                                timestep=timestep,
                                guidance=None,
                                encoder_hidden_states=negative[0],
                                txt_ids=negative[1],
                                img_ids=ids,
                                return_dict=False,
                            )[0][:, :count]
                        velocity = unconditional + guidance * (velocity - unconditional)
                    tokens = scheduler.step(velocity, t, tokens, return_dict=False)[0]
                    if callback is not None:
                        callback(self, index, t, {})
        finally:
            if partner is not None:
                partner.lock.release()
        self.timings["guidance_split"] = partner is not None
        return tokens

    def _encode_source(self, d: Denoiser, image: Any, rows: int, cols: int) -> Any:
        """The latent tokens of `image` fitted to the canvas (scaled to cover it, centre-cropped)."""
        import numpy as np
        import torch
        from PIL import Image

        width, height = cols * TOKEN_PIXELS, rows * TOKEN_PIXELS
        ratio = max(width / image.width, height / image.height)
        size = (max(width, round(image.width * ratio)), max(height, round(image.height * ratio)))
        if size != image.size:
            image = image.resize(size, getattr(Image, "Resampling", Image).LANCZOS)
        left, top = (image.width - width) // 2, (image.height - height) // 2
        image = image.crop((left, top, left + width, top + height))
        mean, std = self._latent_statistics(d)
        pixels = np.asarray(image, dtype=np.float32) / 127.5 - 1.0
        pixels = torch.from_numpy(pixels).permute(2, 0, 1)[None].to(d.vae_device, torch.float32)
        latents = (self._patchify(d.vae.encode(pixels).latent_dist.mode()) - mean) / std
        tokens = latents.reshape(1, 128, rows * cols).permute(0, 2, 1)
        return to_device(tokens, d.device)

    def _decode(self, d: Denoiser, tokens: Any, rows: int, cols: int) -> Any:
        import torch
        from PIL import Image

        mean, std = self._latent_statistics(d)
        latents = to_device(tokens, d.vae_device).to(torch.float32).permute(0, 2, 1)
        latents = latents.reshape(1, 128, rows, cols) * std + mean
        latents = self._unpatchify(latents)
        pixels = self.decode_latents(
            d, latents, height=rows * TOKEN_PIXELS, width=cols * TOKEN_PIXELS
        )
        pixels = ((pixels.float().clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8)
        return Image.fromarray(pixels[0].permute(1, 2, 0).cpu().numpy())

    def _latent_statistics(self, d: Denoiser) -> tuple[Any, Any]:
        import torch

        mean = d.vae.bn.running_mean.view(1, -1, 1, 1).to(d.vae_device, torch.float32)
        var = d.vae.bn.running_var.view(1, -1, 1, 1).to(d.vae_device, torch.float32)
        return mean, torch.sqrt(var + self.VAE_CONFIG["batch_norm_eps"])

    @staticmethod
    def _patchify(latents: Any) -> Any:
        b, c, h, w = latents.shape
        latents = latents.view(b, c, h // 2, 2, w // 2, 2).permute(0, 1, 3, 5, 2, 4)
        return latents.reshape(b, c * 4, h // 2, w // 2)

    @staticmethod
    def _unpatchify(latents: Any) -> Any:
        b, c, h, w = latents.shape
        latents = latents.reshape(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3)
        return latents.reshape(b, c // 4, h * 2, w * 2)
