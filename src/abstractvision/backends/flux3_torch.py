"""FLUX.3 Image Klein on PyTorch.

The pipeline is assembled here: prompt encoding, latent layout, the shifted schedule, flow-map and
classifier-free stepping, decoding and device placement. The reference-sizing rules follow the
Diffusers FLUX.3 image processor (see `Flux3References`). Diffusers provides the transformer and
autoencoder modules, Transformers the Qwen3-VL text encoder and its tokenizer; nothing else of
either library runs here. Heavy imports happen inside methods, so importing this module costs
nothing.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from ..errors import CapabilityNotSupportedError, OptionalDependencyMissingError
from ..model_cache import is_flux3_snapshot
from .flux3_defaults import Flux3Defaults
from .flux3_torch_lora import Flux3LoraAdapter, Flux3TorchLora, Flux3TransformerLayers

Box = tuple[int, int, int, int]


@dataclass(frozen=True)
class Flux3PreparedReference:
    image: Any  # PIL.Image.Image in RGB, sides on the 16-pixel grid
    crop_box: Box | None  # where the original sits inside a padded canvas


@dataclass(frozen=True)
class Flux3Output:
    images: list[Any]  # PIL.Image.Image


class Flux3References:
    # The sizing rules follow src/diffusers/modular_pipelines/flux3/image_processor.py in Diffusers
    # (Apache-2.0; Copyright 2026 Black Forest Labs and The HuggingFace Team).

    @staticmethod
    def prepare(images: Sequence[Any]) -> list[Flux3PreparedReference]:
        limit = Flux3Defaults.MAX_REFERENCES
        if not 1 <= len(images) <= limit:
            raise ValueError(f"FLUX.3 takes 1 to {limit} reference images, got {len(images)}")
        if len(images) == 1:
            return [Flux3References._keep_whole(Flux3References._upright(images[0]))]
        return [Flux3References._fit_and_crop(Flux3References._upright(image)) for image in images]

    @staticmethod
    def resolve_canvas(
        prepared: Sequence[Flux3PreparedReference], width: int | None, height: int | None
    ) -> tuple[int, int, Box | None]:
        if not prepared:
            return (
                Flux3Defaults.DEFAULT_SIDE if width is None else int(width),
                Flux3Defaults.DEFAULT_SIDE if height is None else int(height),
                None,
            )
        first = prepared[0]
        box = first.crop_box
        # The first reference's canvas, cropped back to the reference after decoding, unless the
        # caller asked for another size. Asking for the reference's own size keeps the crop.
        if box is not None and (
            (width is None and height is None)
            or (width, height) == (box[2] - box[0], box[3] - box[1])
        ):
            return first.image.width, first.image.height, box
        return (
            first.image.width if width is None else int(width),
            first.image.height if height is None else int(height),
            None,
        )

    @staticmethod
    def canvas_side(side: int) -> int:
        step = Flux3Defaults.TOKEN_PIXELS
        return min(
            Flux3Defaults.REFERENCE_MAX_SIDE,
            max(Flux3Defaults.REFERENCE_MIN_SIDE, -(-side // step) * step),
        )

    @staticmethod
    def _upright(image: Any) -> Any:
        from PIL import ImageOps

        return ImageOps.exif_transpose(image).convert("RGB")

    @staticmethod
    def _keep_whole(image: Any) -> Flux3PreparedReference:
        import numpy as np
        from PIL import Image

        max_pixels = Flux3Defaults.SINGLE_REFERENCE_MAX_PIXELS
        image_width, image_height = image.size
        scale = min(
            1.0,
            math.sqrt(max_pixels / (image_width * image_height)),
            Flux3Defaults.REFERENCE_MAX_SIDE / max(image.size),
        )
        while True:
            height, width = (max(1, round(side * scale)) for side in (image_height, image_width))
            canvas_height = Flux3References.canvas_side(height)
            canvas_width = Flux3References.canvas_side(width)
            if canvas_height * canvas_width <= max_pixels:
                break
            scale *= 0.995
        if (width, height) != image.size:
            image = image.resize((width, height), Flux3References._lanczos(Image))
        left, top = (canvas_width - width) // 2, (canvas_height - height) // 2
        box = (left, top, left + width, top + height)
        if (width, height) == (canvas_width, canvas_height):
            return Flux3PreparedReference(image=image, crop_box=box)
        padding = ((top, canvas_height - box[3]), (left, canvas_width - box[2]), (0, 0))
        # Reflection leaves out the edge pixel; an image thinner than one token is mirrored instead.
        mode = "reflect" if min(image.size) > Flux3Defaults.TOKEN_PIXELS else "symmetric"
        padded = Image.fromarray(np.pad(np.asarray(image), padding, mode=mode))
        return Flux3PreparedReference(image=padded, crop_box=box)

    @staticmethod
    def _fit_and_crop(image: Any) -> Flux3PreparedReference:
        from PIL import Image

        max_pixels = Flux3Defaults.MULTI_REFERENCE_MAX_PIXELS
        image_width, image_height = image.size
        if image_width * image_height > max_pixels:
            scale = math.sqrt(max_pixels / (image_width * image_height))
            size = (int(image_width * scale), int(image_height * scale))
            image = image.resize(size, Flux3References._lanczos(Image))
            image_width, image_height = image.size
        step = Flux3Defaults.TOKEN_PIXELS
        width, height = image_width - image_width % step, image_height - image_height % step
        if width < step or height < step:
            raise ValueError(
                f"A FLUX.3 reference needs at least {step} pixels per side, "
                f"got {image_width}x{image_height}"
            )
        left, top = (image_width - width) // 2, (image_height - height) // 2
        cropped = image.crop((left, top, left + width, top + height))
        return Flux3PreparedReference(image=cropped, crop_box=None)

    @staticmethod
    def _lanczos(image_module: Any) -> Any:
        return getattr(image_module, "Resampling", image_module).LANCZOS


class Flux3TorchPipeline:
    reference_image_limit = Flux3Defaults.MAX_REFERENCES
    # Offload moves one whole network at a time (`enable_model_cpu_offload`); there is no
    # layer-by-layer sequential offload.
    supports_sequential_offload = False

    _DIFFUSERS_FLOOR = "0.42.0"
    _TRANSFORMERS_FLOOR = "4.57.0"
    _RUNTIME_CLASSES: tuple[tuple[str, str], ...] = (
        ("diffusers", "Flux3Transformer2DModel"),
        ("diffusers", "AutoencoderKLFlux2"),
        ("transformers", "Qwen3VLForConditionalGeneration"),
    )

    def __init__(
        self,
        *,
        tokenizer: Any,
        text_encoder: Any,
        transformer: Any,
        vae: Any,
        transformer_weights: Path | None = None,
    ):
        self.tokenizer = tokenizer
        self.text_encoder = text_encoder
        self.transformer = transformer
        self.vae = vae
        # The snapshot's transformer folder: merged adapters are taken off by reading it again.
        self._lora = Flux3TorchLora(transformer, transformer_weights)
        # Distilled or base is a property of the weights, never of the name they were found under.
        self.flow_map = bool(getattr(transformer.config, "flow_map", False))
        self._execution_device = next(transformer.parameters()).device
        self._offload = False

    @staticmethod
    def handles(source: Any) -> bool:
        # A folder is a FLUX.3 snapshot by what it holds, whatever its name; only an id not yet
        # resolved to a folder is recognised by name.
        text = str(source or "").strip()
        if not text:
            return False
        folder = Path(text).expanduser()
        if folder.is_dir():
            return is_flux3_snapshot(folder)
        return Flux3Defaults.checkpoint_for(text) is not None

    @staticmethod
    def require_runtime() -> None:
        if all(
            Flux3TorchPipeline._has_class(module, name)
            for module, name in Flux3TorchPipeline._RUNTIME_CLASSES
        ):
            return
        diffusers_floor = Flux3TorchPipeline._DIFFUSERS_FLOOR
        transformers_floor = Flux3TorchPipeline._TRANSFORMERS_FLOOR
        diffusers_installed = Flux3TorchPipeline._installed_version("diffusers")
        transformers_installed = Flux3TorchPipeline._installed_version("transformers")
        raise OptionalDependencyMissingError(
            f"FLUX.3 needs diffusers >= {diffusers_floor} (installed {diffusers_installed}) and "
            f"transformers >= {transformers_floor} (installed {transformers_installed}). "
            f"Upgrade with: pip install -U 'diffusers>={diffusers_floor}' "
            f"'transformers>={transformers_floor}'"
        )

    @staticmethod
    def sigmas(steps: int) -> list[float]:
        if steps < 1:
            raise ValueError(f"FLUX.3 needs at least one step, got {steps}")
        shift = Flux3Defaults.SHIFT
        linear = [1.0 - index * (1.0 - 1.0 / steps) / max(steps - 1, 1) for index in range(steps)]
        return [shift * sigma / (1.0 + (shift - 1.0) * sigma) for sigma in linear] + [0.0]

    @staticmethod
    def padded_token_count(real_tokens: int) -> int:
        multiple = Flux3Defaults.PAD_MULTIPLE
        return min(-(-real_tokens // multiple) * multiple, Flux3Defaults.MAX_TOKENS)

    @staticmethod
    def require_grid(height: int, width: int) -> None:
        step = Flux3Defaults.TOKEN_PIXELS
        if height % step or width % step or height < step or width < step:
            raise ValueError(f"FLUX.3 sizes are multiples of {step} pixels, got {width}x{height}")

    @classmethod
    def from_pretrained(
        cls,
        source: Any,
        *,
        torch_dtype: Any = None,
        local_files_only: bool = True,
        cache_dir: Any = None,
        revision: str | None = None,
    ) -> Flux3TorchPipeline:
        cls.require_runtime()
        import torch

        dtype = cls._model_dtype(torch, torch_dtype)
        from diffusers import AutoencoderKLFlux2, Flux3Transformer2DModel
        from transformers import AutoTokenizer, Qwen3VLForConditionalGeneration

        source = str(source)
        hub = {
            "local_files_only": bool(local_files_only),
            "cache_dir": cache_dir,
            "revision": revision,
        }
        return cls(
            tokenizer=cls._load_tokenizer(AutoTokenizer, source, hub),
            text_encoder=cls._drop_unread_modules(
                Qwen3VLForConditionalGeneration.from_pretrained(
                    source, subfolder="text_encoder", dtype=dtype, **hub
                )
            ).eval(),
            transformer=Flux3Transformer2DModel.from_pretrained(
                source, subfolder="transformer", torch_dtype=dtype, **hub
            ).eval(),
            # The autoencoder is published in float32 and loses detail below it.
            vae=AutoencoderKLFlux2.from_pretrained(
                source, subfolder="vae", torch_dtype=torch.float32, **hub
            ).eval(),
            transformer_weights=Flux3TorchLora.transformer_folder(
                source, cache_dir=cache_dir, revision=revision
            ),
        )

    @property
    def adapters(self) -> tuple[Flux3LoraAdapter, ...]:
        return self._lora.merged

    def apply_adapters(self, adapters: Sequence[Flux3LoraAdapter]) -> None:
        # The set given replaces the merged one; the same set again does nothing, an empty one
        # restores the snapshot's weights.
        self._lora.apply(adapters)

    @staticmethod
    def check_adapters(adapters: Sequence[Flux3LoraAdapter], *, snapshot: Path | None) -> None:
        # Before any weight loads: each file against the recorded layers of the checkpoint the
        # snapshot's transformer configuration names. A snapshot not on disk yet, or of a
        # checkpoint not recorded, is checked when the adapters are merged.
        if not adapters or snapshot is None:
            return
        layers = Flux3TransformerLayers.recorded(Path(snapshot) / "transformer")
        if layers is not None:
            Flux3TorchLora.check(adapters, layers)

    @property
    def components(self) -> dict:
        return {"text_encoder": self.text_encoder, "transformer": self.transformer, "vae": self.vae}

    @property
    def dtype(self) -> Any:
        return self._transformer_dtype()

    @property
    def device(self) -> Any:
        # Under offload the idle weights wait on the CPU; `_execution_device` is where work runs.
        if self._offload:
            import torch

            return torch.device("cpu")
        return self._execution_device

    def to(self, device: Any = None, dtype: Any = None) -> Flux3TorchPipeline:
        import torch

        if isinstance(device, torch.dtype):
            device, dtype = None, device
        if dtype is not None:
            dtype = self._model_dtype(torch, dtype)
            # The autoencoder stays in float32.
            for module in (self.text_encoder, self.transformer):
                if next(module.parameters()).dtype != dtype:
                    module.to(dtype=dtype)
        if device is not None:
            self._offload = False
            self._execution_device = torch.device(device)
            for module in self.components.values():
                module.to(self._execution_device)
        return self

    def enable_model_cpu_offload(self, device: str | None = None) -> None:
        import torch

        if device is None:
            device = self._execution_device if self._execution_device.type != "cpu" else "cuda"
        for module in self.components.values():
            module.to("cpu")
        self._execution_device = torch.device(device)
        self._offload = True

    def __call__(
        self,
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
    ) -> Flux3Output:
        import torch

        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("FLUX.3 needs a prompt")
        checkpoint = Flux3Defaults.KLEIN if self.flow_map else Flux3Defaults.KLEIN_BASE
        steps = checkpoint.steps if num_inference_steps is None else int(num_inference_steps)
        sigmas = self.sigmas(steps)
        guidance = self._resolve_guidance(guidance_scale, negative_prompt)
        references = self._reference_list(image)
        prepared = Flux3References.prepare(references) if references else []
        width, height, crop_box = Flux3References.resolve_canvas(prepared, width, height)
        self.require_grid(height, width)
        tokens = self._initial_tokens(height, width, generator, latents)

        with torch.inference_mode():
            with self._placed(self.text_encoder):
                prompt_embeds = self.encode_prompt(prompt)
                negative = (
                    self.encode_prompt(negative_prompt or "") if guidance is not None else None
                )
            cond: tuple[Any, Any] = (None, None)
            if prepared:
                with self._placed(self.vae):
                    cond = self._encode_references(prepared)
            with self._placed(self.transformer):
                tokens = self._denoise(
                    tokens=tokens,
                    image_ids=self._image_ids(
                        height // Flux3Defaults.TOKEN_PIXELS, width // Flux3Defaults.TOKEN_PIXELS, 0
                    ),
                    prompt=prompt_embeds,
                    negative=negative,
                    cond=cond,
                    sigmas=sigmas,
                    guidance=guidance,
                    callback=callback_on_step_end,
                )
            with self._placed(self.vae):
                result = self._decode(tokens, height, width)
        if crop_box is not None:
            result = result.crop(crop_box)
        return Flux3Output(images=[result])

    def encode_prompt(self, prompt: str) -> tuple[Any, Any]:
        import torch

        device = self._execution_device
        text = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )
        real_tokens = len(
            self.tokenizer(text, truncation=True, max_length=Flux3Defaults.MAX_TOKENS)["input_ids"]
        )
        encoded = self.tokenizer(
            text,
            padding="max_length",
            padding_side="right",
            truncation=True,
            max_length=self.padded_token_count(real_tokens),
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded["attention_mask"].to(device)
        # The transformer reads the padded rows too, so their positions are part of the recipe:
        # padding sits at position 1.
        position_ids = torch.arange(input_ids.shape[1], device=device)[None, :]
        position_ids = position_ids.masked_fill(attention_mask == 0, 1)
        hidden_states = self.text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            output_hidden_states=True,
            use_cache=False,
        ).hidden_states
        stacked = torch.stack([hidden_states[layer] for layer in Flux3Defaults.TEXT_LAYERS], dim=1)
        batch, layers, length, hidden = stacked.shape
        embeds = stacked.permute(0, 2, 1, 3).reshape(batch, length, layers * hidden)
        text_ids = torch.zeros(length, 4, dtype=torch.float32, device=device)
        text_ids[:, 3] = torch.arange(length, device=device)
        return embeds.to(self._transformer_dtype()), text_ids

    @staticmethod
    def guided_velocity(conditional: Any, unconditional: Any, guidance: float) -> Any:
        # Classifier-free guidance in float32; the caller casts the step result back.
        unconditional = unconditional.float()
        return unconditional + guidance * (conditional.float() - unconditional)

    @staticmethod
    def _has_class(module_name: str, class_name: str) -> bool:
        import importlib

        try:
            return getattr(importlib.import_module(module_name), class_name, None) is not None
        except Exception:
            return False

    @staticmethod
    def _installed_version(distribution: str) -> str:
        from importlib import metadata

        try:
            return metadata.version(distribution)
        except metadata.PackageNotFoundError:
            return "none"

    @staticmethod
    def _model_dtype(torch: Any, dtype: Any) -> Any:
        if dtype is None:
            return torch.bfloat16
        if isinstance(dtype, str):
            dtype = getattr(torch, dtype.strip().lower().replace("torch.", ""), dtype)
        if dtype in (torch.bfloat16, torch.float32):
            return dtype
        raise CapabilityNotSupportedError(
            f"FLUX.3 runs in bfloat16 or float32, not {dtype}",
            field="torch_dtype",
            supported=("bfloat16", "float32"),
        )

    @staticmethod
    def _load_tokenizer(auto_tokenizer: Any, source: str, hub: dict) -> Any:
        # From a folder, the tokenizer is read from `text_encoder/` itself, so Transformers checks it
        # against that folder's Qwen3-VL config rather than the snapshot's root config.json.
        folder = Path(source).expanduser()
        if folder.is_dir():
            return auto_tokenizer.from_pretrained(str(folder / "text_encoder"), **hub)
        return auto_tokenizer.from_pretrained(source, subfolder="text_encoder", **hub)

    @staticmethod
    def _drop_unread_modules(text_encoder: Any) -> Any:
        # The prompt embedding reads hidden_states[k] for k in TEXT_LAYERS and passes no image, so
        # the vision tower and the decoder layers past the last read state never contribute. The
        # last hidden state Transformers returns is the final-normed one, so one layer past the last
        # read state stays. An encoder without the expected structure is left whole.
        import torch

        model = getattr(text_encoder, "model", None)
        vision = getattr(model, "visual", None)
        layers = getattr(getattr(model, "language_model", None), "layers", None)
        keep = max(Flux3Defaults.TEXT_LAYERS) + 1
        if (
            not isinstance(vision, torch.nn.Module)
            or not isinstance(layers, torch.nn.ModuleList)
            or len(layers) <= keep
        ):
            return text_encoder
        del model.visual
        del layers[keep:]
        return text_encoder

    @staticmethod
    def _reference_list(image: Any) -> list[Any]:
        if image is None:
            return []
        if isinstance(image, (list, tuple)):
            return list(image)
        return [image]

    def _resolve_guidance(
        self, guidance: float | None, negative_prompt: str | None
    ) -> float | None:
        if self.flow_map:
            if negative_prompt:
                raise CapabilityNotSupportedError(
                    "The distilled FLUX.3 model takes no negative prompt; use the base model",
                    field="negative_prompt",
                    supported=(),
                )
            if guidance is not None and float(guidance) != 1.0:
                raise CapabilityNotSupportedError(
                    "The distilled FLUX.3 model has no guidance scale; use the base model",
                    field="guidance_scale",
                    supported=(),
                )
            return None
        scale = Flux3Defaults.KLEIN_BASE.guidance if guidance is None else float(guidance)
        if scale < 1.0:
            raise CapabilityNotSupportedError(
                f"The base FLUX.3 model needs guidance_scale of at least 1.0 (1.0 runs without "
                f"classifier-free guidance), got {guidance!r}",
                field="guidance_scale",
            )
        if scale != 1.0:
            return scale
        # A scale of 1.0 is the conditional prediction alone: no unconditional pass runs.
        if negative_prompt:
            raise CapabilityNotSupportedError(
                "A negative prompt has no effect at guidance_scale 1.0 on the base FLUX.3 model; "
                "raise guidance_scale or leave the negative prompt out",
                field="negative_prompt",
                supported=(),
            )
        return None

    def _initial_tokens(self, height: int, width: int, generator: Any, latents: Any) -> Any:
        import torch

        rows, cols = height // Flux3Defaults.TOKEN_PIXELS, width // Flux3Defaults.TOKEN_PIXELS
        shape = (1, Flux3Defaults.LATENT_CHANNELS, rows, cols)
        if latents is not None:
            noise = torch.as_tensor(latents).to(device="cpu", dtype=torch.float32)
            if tuple(noise.shape) != shape:
                raise ValueError(
                    f"FLUX.3 latents for {width}x{height} have the shape {shape}, "
                    f"got {tuple(noise.shape)}"
                )
        else:
            noise = torch.randn(
                shape, generator=self._cpu_generator(generator), dtype=torch.float32
            )
        tokens = noise.flatten(2).transpose(1, 2)
        return tokens.to(self._execution_device, self._transformer_dtype())

    @staticmethod
    def _cpu_generator(generator: Any) -> Any:
        # Noise is drawn on the CPU, so a seed gives the same image on every device.
        if generator is None or generator.device.type == "cpu":
            return generator
        import torch

        return torch.Generator().manual_seed(generator.initial_seed())

    def _image_ids(self, rows: int, cols: int, layer: int) -> Any:
        import torch

        row, col = torch.meshgrid(torch.arange(rows), torch.arange(cols), indexing="ij")
        ids = torch.zeros(rows * cols, 4, dtype=torch.float32)
        ids[:, 1] = row.reshape(-1) * Flux3Defaults.IMAGE_ROPE_SCALE
        ids[:, 2] = col.reshape(-1) * Flux3Defaults.IMAGE_ROPE_SCALE
        ids[:, 3] = layer
        return ids.to(self._execution_device)

    def _encode_references(self, prepared: Sequence[Flux3PreparedReference]) -> tuple[Any, Any]:
        import numpy as np
        import torch

        mean, std = self._latent_statistics()
        tokens, ids = [], []
        for index, reference in enumerate(prepared):
            pixels = np.asarray(reference.image, dtype=np.float32) / 127.5 - 1.0
            pixels = torch.from_numpy(pixels).permute(2, 0, 1)[None]
            pixels = pixels.to(self._execution_device, self.vae.dtype)
            latents = self._patchify(self.vae.encode(pixels).latent_dist.mode())
            latents = (latents - mean) / std
            tokens.append(latents.flatten(2).transpose(1, 2))
            # References share the image grid origin and are told apart on the layer axis: -1, -2, ...
            ids.append(self._image_ids(latents.shape[-2], latents.shape[-1], -(1 + index)))
        return torch.cat(tokens, dim=1).to(self._transformer_dtype()), torch.cat(ids, dim=0)

    def _denoise(
        self,
        *,
        tokens: Any,
        image_ids: Any,
        prompt: tuple[Any, Any],
        negative: tuple[Any, Any] | None,
        cond: tuple[Any, Any],
        sigmas: Sequence[float],
        guidance: float | None,
        callback: Callable[..., Any] | None,
    ) -> Any:
        dtype = tokens.dtype
        for index in range(len(sigmas) - 1):
            sigma, sigma_next = sigmas[index], sigmas[index + 1]
            velocity = self._velocity(tokens, image_ids, prompt, cond, sigma, sigma_next)
            if negative is not None:
                unconditional = self._velocity(tokens, image_ids, negative, cond, sigma, sigma_next)
                velocity = self.guided_velocity(velocity, unconditional, guidance)
            tokens = (tokens.float() + (sigma_next - sigma) * velocity.float()).to(dtype)
            if callback is not None:
                # An exception raised here (a cancellation) stops the run.
                callback(self, index, sigma * 1000.0, {})
        return tokens

    def _velocity(
        self,
        tokens: Any,
        image_ids: Any,
        text: tuple[Any, Any],
        cond: tuple[Any, Any],
        sigma: float,
        sigma_next: float,
    ) -> Any:
        import torch

        timestep = torch.full(
            (tokens.shape[0],), sigma, device=self._execution_device, dtype=tokens.dtype
        )
        # A flow map is told where the step lands; the base model is not.
        target = torch.full_like(timestep, sigma_next) if self.flow_map else None
        return self.transformer(
            hidden_states=tokens,
            encoder_hidden_states=text[0],
            timestep=timestep,
            target_timestep=target,
            img_ids=image_ids,
            txt_ids=text[1],
            image_cond_hidden_states=cond[0],
            image_cond_ids=cond[1],
            return_dict=False,
        )[0]

    def _decode(self, tokens: Any, height: int, width: int) -> Any:
        import torch
        from PIL import Image

        rows, cols = height // Flux3Defaults.TOKEN_PIXELS, width // Flux3Defaults.TOKEN_PIXELS
        mean, std = self._latent_statistics()
        latents = tokens.to(self._execution_device, self.vae.dtype).transpose(1, 2)
        latents = latents.reshape(1, Flux3Defaults.LATENT_CHANNELS, rows, cols)
        latents = self._unpatchify(latents * std + mean)
        pixels = self.vae.decode(latents, return_dict=False)[0]
        pixels = ((pixels.float().clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8)
        return Image.fromarray(pixels[0].permute(1, 2, 0).cpu().numpy())

    def _latent_statistics(self) -> tuple[Any, Any]:
        import torch

        device, dtype = self._execution_device, self.vae.dtype
        mean = self.vae.bn.running_mean.view(1, -1, 1, 1).to(device, dtype)
        variance = self.vae.bn.running_var.view(1, -1, 1, 1).to(device, dtype)
        return mean, torch.sqrt(variance + self.vae.config.batch_norm_eps)

    @staticmethod
    def _patchify(latents: Any) -> Any:
        batch, channels, height, width = latents.shape
        latents = latents.view(batch, channels, height // 2, 2, width // 2, 2)
        latents = latents.permute(0, 1, 3, 5, 2, 4)
        return latents.reshape(batch, channels * 4, height // 2, width // 2)

    @staticmethod
    def _unpatchify(latents: Any) -> Any:
        batch, channels, height, width = latents.shape
        latents = latents.reshape(batch, channels // 4, 2, 2, height, width)
        latents = latents.permute(0, 1, 4, 2, 5, 3)
        return latents.reshape(batch, channels // 4, height * 2, width * 2)

    def _transformer_dtype(self) -> Any:
        return next(self.transformer.parameters()).dtype

    @contextmanager
    def _placed(self, module: Any) -> Iterator[None]:
        # Resident: everything already sits on the device. Offload: one network on it at a time.
        if not self._offload:
            yield
            return
        import torch

        module.to(self._execution_device)
        try:
            yield
        finally:
            module.to("cpu")
            if self._execution_device.type == "cuda":
                torch.cuda.empty_cache()
