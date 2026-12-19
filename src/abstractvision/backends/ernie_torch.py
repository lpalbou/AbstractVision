"""ERNIE-Image (Turbo) from MLX-Gen packages on PyTorch (NVIDIA cards).

`AbstractFramework/ernie-image-turbo-8bit` runs here from the files MLX-Gen runs on Apple silicon:
the linear layers stay packed and are rebuilt for each call (`packed_weights`). Diffusers supplies
`ErnieImageTransformer2DModel`, `AutoencoderKLFlux2` and the flow-matching scheduler, Transformers
the Ministral text encoder (`MistralModel`, the language half of the released `Mistral3Model`) and
the tokenizer. Prompt encoding, the schedule, the loop and decoding are here and follow Diffusers'
`ErnieImagePipeline` (Apache-2.0, Copyright 2025 Baidu ERNIE-Image Team and The HuggingFace Team),
without the prompt-enhancer model, which the packages do not carry.

Turbo runs 8 steps without classifier-free guidance (MLX-Gen's defaults); a guidance scale above
1.0 runs it, with the negative prompt as the unconditional text.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from ..errors import CapabilityNotSupportedError
from . import image_packages as ip
from .flux2_torch import VAE_CONFIG as FLUX2_VAE_CONFIG
from .flux2_torch import vae_key
from .packaged_image_torch import (
    GIB,
    Denoiser,
    PackagedImagePipeline,
    PackageFolder,
    channels_first,
    check_layout,
    pack_modules,
    text_store_bytes,
    to_device,
)

TRANSFORMER_CONFIG = {
    "eps": 1e-06,
    "ffn_hidden_size": 12288,
    "hidden_size": 4096,
    "in_channels": 128,
    "num_attention_heads": 32,
    "num_layers": 36,
    "out_channels": 128,
    "patch_size": 1,
    "qk_layernorm": True,
    "rope_axes_dim": (32, 48, 48),
    "rope_theta": 256,
    "text_in_dim": 3072,
}
TEXT_CONFIG = {
    "head_dim": 128,
    "hidden_act": "silu",
    "hidden_size": 3072,
    "intermediate_size": 9216,
    "max_position_embeddings": 262144,
    "num_attention_heads": 32,
    "num_hidden_layers": 26,
    "num_key_value_heads": 8,
    "rms_norm_eps": 1e-05,
    "rope_parameters": {
        "beta_fast": 32.0,
        "beta_slow": 1.0,
        "factor": 16.0,
        "llama_4_scaling_beta": 0.1,
        "mscale": 1.0,
        "mscale_all_dim": 1.0,
        "original_max_position_embeddings": 16384,
        "rope_theta": 1000000.0,
        "rope_type": "yarn",
        "type": "yarn",
    },
    "sliding_window": None,
    "tie_word_embeddings": True,
    "vocab_size": 131072,
    "bos_token_id": 1,
    "eos_token_id": 2,
}
SCHEDULER_CONFIG = {
    "base_image_seq_len": 256,
    "base_shift": 0.5,
    "invert_sigmas": False,
    "max_image_seq_len": 4096,
    "max_shift": 1.15,
    "num_train_timesteps": 1000,
    "shift": 4.0,
    "shift_terminal": None,
    "stochastic_sampling": False,
    "time_shift_type": "exponential",
    "use_beta_sigmas": False,
    "use_dynamic_shifting": False,
    "use_exponential_sigmas": False,
    "use_karras_sigmas": False,
}
LATENT_BN_EPS = 1e-5  # what Diffusers' pipeline decodes with (the hub config says 1e-4)
TOKEN_PIXELS = 16
DEFAULT_SIDE = 1024


@dataclass(frozen=True)
class ErnieCheckpoint:
    turbo: bool
    steps: int
    guidance: float  # 1.0: no classifier-free guidance


TURBO = ErnieCheckpoint(turbo=True, steps=8, guidance=1.0)
BASE = ErnieCheckpoint(turbo=False, steps=50, guidance=4.0)


@dataclass
class ErnieOutput:
    images: list[Any]


def checkpoint_for(name: str) -> ErnieCheckpoint:
    """Turbo or base. A folder answers by the source its README declares (`base_model:`), else by
    a package name in its path; the two have the same tensors, so a folder that says neither is
    refused rather than guessed."""
    folder = Path(str(name)).expanduser()
    source = ip.declared_source(folder) if folder.is_dir() else None
    if source and "ernie-image" in source.lower():
        return TURBO if "turbo" in source.lower() else BASE
    match = ip.NAMES["ernie"].search(str(name))
    if match is not None:
        return TURBO if match.group("turbo") else BASE
    raise ip.UnknownCheckpointError(
        f"{name}: cannot tell ERNIE-Image Turbo from the base model: the folder's README declares no "
        "ERNIE-Image source (base_model:) and its name is no known package (AbstractFramework/ernie-image-turbo-{8bit,4bit})."
    )


def transformer_key(path: str) -> str:
    """The package key of a Diffusers transformer tensor path (MLX-Gen's ERNIE mapping)."""
    if path.startswith("adaLN_modulation.1."):
        return "adaLN_modulation.linear." + path[len("adaLN_modulation.1.") :]
    return path


class ErniePackage(PackageFolder):
    FILES = ip.COMMON_FILES
    LABEL = "ERNIE-Image"

    def __init__(self, root: Path):
        super().__init__(root)
        self.checkpoint = checkpoint_for(str(self.root))


class ErnieTorchPipeline(PackagedImagePipeline):
    LABEL = "ERNIE-Image"
    PACKAGE = ErniePackage
    TRANSFORMER_CONFIG = TRANSFORMER_CONFIG
    VAE_CONFIG = FLUX2_VAE_CONFIG
    TEXT_CONFIG = TEXT_CONFIG
    RUNTIME_CLASSES = (
        ("diffusers", "ErnieImageTransformer2DModel"),
        ("diffusers", "AutoencoderKLFlux2"),
        ("diffusers", "FlowMatchEulerDiscreteScheduler"),
        ("transformers", "MistralModel"),
    )
    RUNTIME_HINT = "pip install -U 'diffusers>=0.38' 'transformers>=5'"

    def __init__(self, package: ErniePackage, *, dtype: Any = None):
        super().__init__(package, dtype=dtype)
        self.checkpoint = package.checkpoint

    @staticmethod
    def handles(source: Any) -> bool:
        text = str(source or "").strip()
        if not text:
            return False
        folder = Path(text).expanduser()
        if folder.is_dir():
            return ip.package_family(folder) == "ernie"
        return ip.name_family(text) == "ernie"

    # ------------------------------------------------------------------ sizes and networks

    def text_bytes(self) -> int:
        return text_store_bytes(
            self.package.store("text_encoder"), self.TEXT_CONFIG["num_hidden_layers"]
        )

    def denoiser_bytes(self) -> int:
        return self.package.store("transformer").nbytes() + self.package.store("vae").nbytes() * 2

    def activation_bytes(self) -> int:
        return 3 * GIB

    def _build_transformer(self, device: Any) -> Any:
        from accelerate import init_empty_weights
        from diffusers import ErnieImageTransformer2DModel

        from . import packed_weights as pw

        with init_empty_weights():
            model = ErnieImageTransformer2DModel(**self.TRANSFORMER_CONFIG)
        store = self.package.store("transformer")
        pack_modules(model, store, transformer_key)
        check_layout(
            model, store, transformer_key, label="ERNIE-Image transformer", channel_last=True
        )
        pw.load_tensors(
            model,
            store,
            "",
            device,
            dtype=self.compute_dtype,
            key_of=transformer_key,
            transform=channels_first,  # the patch embedding is a 1x1 convolution
        )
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
            label="ERNIE-Image autoencoder",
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
        model.to(device)
        return model.eval()

    def _build_text_encoder(self, device: Any) -> Any:
        from accelerate import init_empty_weights
        from transformers import MistralConfig, MistralModel

        from . import packed_weights as pw

        config = MistralConfig(**self.TEXT_CONFIG)
        config._attn_implementation = "sdpa"
        with init_empty_weights():
            model = MistralModel(config)
        store = self.package.store("text_encoder")
        pack_modules(model, store, lambda path: path)
        check_layout(
            model,
            store,
            label="ERNIE-Image text encoder",
            unread_ok=lambda key: key == "rotary_emb.inv_freq",
        )
        pw.load_tensors(model, store, "", device, dtype=self.compute_dtype)
        pw.move_computed_buffers(model, device)
        for module in model.modules():
            if isinstance(module, pw.PackedEmbedding):
                module.output_dtype = self.compute_dtype
        return model.eval()

    # ------------------------------------------------------------------ prompt

    def _encode_text(self, encoder: Any, prompt: str) -> Any:
        import torch

        ids = self.tokenizer(prompt, add_special_tokens=True, truncation=True, padding=False)[
            "input_ids"
        ]
        if not ids:
            ids = [self.tokenizer.bos_token_id if self.tokenizer.bos_token_id is not None else 0]
        device = self.text_device
        # PyTorch's own attention kernel order for the text encoder: the cuDNN-first order of the
        # transformer gives padded (masked) rows other values than Diffusers' run, and FLUX.2 reads
        # every one of the 512 positions.
        with torch.inference_mode():
            hidden = encoder(
                input_ids=torch.tensor([ids], device=device), output_hidden_states=True
            ).hidden_states[-2][0]
            return hidden.to(self.compute_dtype).contiguous()

    # ------------------------------------------------------------------ generation

    def _resolve_guidance(self, guidance: float | None, negative_prompt: str | None) -> float:
        scale = self.checkpoint.guidance if guidance is None else float(guidance)
        if scale <= 1.0 and negative_prompt:
            raise CapabilityNotSupportedError(
                "A negative prompt needs a guidance_scale above 1.0 on ERNIE-Image "
                "(1.0 runs without classifier-free guidance)",
                field="negative_prompt",
                supported=(),
            )
        return scale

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
    ) -> ErnieOutput:
        import time

        import torch

        if image_strength is not None:
            raise CapabilityNotSupportedError(
                "The latent image-to-image route (image_strength) is not available for "
                "ERNIE-Image on this backend; edits condition on the image instead",
                field="image_strength",
                supported=(),
            )

        if image is not None:
            raise CapabilityNotSupportedError(
                "ERNIE-Image edits are not available on this backend yet; use text_to_image",
                field="image",
                supported=(),
            )
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("ERNIE-Image needs a prompt")
        steps = self.checkpoint.steps if num_inference_steps is None else int(num_inference_steps)
        if steps < 1:
            raise ValueError(f"ERNIE-Image needs at least one step, got {steps}")
        guidance = self._resolve_guidance(guidance_scale, negative_prompt)
        width = int(width or DEFAULT_SIDE)
        height = int(height or DEFAULT_SIDE)
        if width % TOKEN_PIXELS or height % TOKEN_PIXELS:
            raise CapabilityNotSupportedError(
                f"ERNIE-Image sizes are multiples of {TOKEN_PIXELS} pixels, got {width}x{height}",
                field="width" if width % TOKEN_PIXELS else "height",
            )
        rows, cols = height // TOKEN_PIXELS, width // TOKEN_PIXELS
        device = d.device
        timings: dict[str, Any] = {}
        start = time.perf_counter()
        with d.lock, torch.inference_mode():
            texts = [self.encoded_on(prompt, device)]
            if guidance > 1.0:
                texts = [self.encoded_on(negative_prompt or "", device), texts[0]]
            text_bth, text_lens = self._pad_text(texts, device)
            timings["encode_s"] = time.perf_counter() - start
            noise = self.initial_noise((1, 128, rows, cols), generator, latents).to(device)
            mark = time.perf_counter()
            noise = self._denoise(
                d, noise, text_bth, text_lens, steps, guidance, callback_on_step_end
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
        return ErnieOutput(images=[result])

    def _pad_text(self, texts: list[Any], device: Any) -> tuple[Any, Any]:
        import torch

        lens = torch.tensor([t.shape[0] for t in texts], device=device, dtype=torch.long)
        out = torch.zeros(
            (
                len(texts),
                int(max(t.shape[0] for t in texts)),
                self.TRANSFORMER_CONFIG["text_in_dim"],
            ),
            device=device,
            dtype=self.compute_dtype,
        )
        for index, text in enumerate(texts):
            out[index, : text.shape[0]] = text.to(device, self.compute_dtype)
        return out, lens

    def _denoise(
        self,
        d: Denoiser,
        latents: Any,
        text_bth: Any,
        text_lens: Any,
        steps: int,
        guidance: float,
        callback: Callable[..., Any] | None,
    ) -> Any:
        import torch
        from diffusers import FlowMatchEulerDiscreteScheduler

        scheduler = FlowMatchEulerDiscreteScheduler.from_config(SCHEDULER_CONFIG)
        sigmas = torch.linspace(1.0, 0.0, steps + 1)
        scheduler.set_timesteps(sigmas=sigmas[:-1], device=d.device)
        dtype = self.compute_dtype
        batch = text_bth.shape[0]
        with self._attention(d.device):
            for index, t in enumerate(scheduler.timesteps):
                model_input = latents.to(dtype)
                if batch > 1:
                    model_input = torch.cat([model_input] * batch, dim=0)
                t_batch = torch.full((batch,), t.item(), device=d.device, dtype=dtype)
                prediction = d.transformer(
                    hidden_states=model_input,
                    timestep=t_batch,
                    text_bth=text_bth,
                    text_lens=text_lens,
                    return_dict=False,
                )[0]
                if batch > 1:
                    unconditional, conditional = prediction.float().chunk(2, dim=0)
                    prediction = unconditional + guidance * (conditional - unconditional)
                latents = scheduler.step(prediction.float(), t, latents, return_dict=False)[0]
                if callback is not None:
                    callback(self, index, t, {})
        return latents

    def _decode(self, d: Denoiser, latents: Any) -> Any:
        import torch
        from PIL import Image

        device = d.vae_device
        mean = d.vae.bn.running_mean.view(1, -1, 1, 1).to(device, torch.float32)
        std = torch.sqrt(
            d.vae.bn.running_var.view(1, -1, 1, 1).to(device, torch.float32) + LATENT_BN_EPS
        )
        latents = to_device(latents, device).to(torch.float32) * std + mean
        b, c, h, w = latents.shape
        latents = latents.reshape(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3)
        latents = latents.reshape(b, c // 4, h * 2, w * 2)
        pixels = d.vae.decode(latents, return_dict=False)[0]
        pixels = ((pixels.float() / 2 + 0.5).clamp(0, 1) * 255).round().to(torch.uint8)
        return Image.fromarray(pixels[0].permute(1, 2, 0).cpu().numpy())
