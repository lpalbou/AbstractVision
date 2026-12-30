"""LoRA adapters on the packed image pipelines (`packaged_image_torch`): attached, never merged.

A packed linear layer rebuilds its weight for the length of a call and adds its low-rank deltas
then (`packed_weights.PackedLinear.dense_weight`), so an adapter is attached to a layer as
`scale * factor * up @ down` and taken off by forgetting it: no stored weight changes, an 8-bit
and a 4-bit package take an adapter alike, and another set between two images costs a read of
the file. The keys are read in the Diffusers format (`transformer.<module>.lora_A.weight` and
`.lora_B.weight`, an optional `.alpha`); a pipeline names a converter for the other spellings of
its model (`LORA_CONVERTER`), FLUX.2's being Diffusers' own (ai-toolkit, kohya, PEFT).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from ..errors import CapabilityNotSupportedError

Converter = Callable[[dict[str, Any]], dict[str, Any]]

PREFIX = "transformer."
DOWN, UP, ALPHA = ".lora_A.weight", ".lora_B.weight", ".alpha"


@dataclass(frozen=True)
class PackageLoraLayer:
    module: str  # the transformer's module name (the Diffusers name)
    down: Any  # (rank, inputs)
    up: Any  # (outputs, rank)
    factor: float  # alpha / rank, 1 when the file says nothing


def convert_flux2_lora_state_dict(state_dict: dict[str, Any]) -> dict[str, Any]:
    """A FLUX.2 adapter's tensors under the Diffusers keys, from the spellings Diffusers reads:
    kohya (`lora_down`/`lora_up` with the alpha folded in), PEFT (`base_model.model.`) and
    ai-toolkit (`diffusion_model.` with `double_blocks`/`single_blocks`); the Diffusers spelling
    passes through. LoKr and DoRA files are not low-rank adapters and are refused."""
    keys = list(state_dict)
    if any(".lokr_" in key for key in keys):
        raise CapabilityNotSupportedError(
            "This file is a LoKr adapter (Kronecker factors), which the packed pipelines do not "
            "take; a LoRA file does.",
            field="lora_adapters",
        )
    if any("dora_scale" in key for key in keys):
        raise CapabilityNotSupportedError(
            "This file is a DoRA adapter, which the packed pipelines do not take; a LoRA file does.",
            field="lora_adapters",
        )
    if any(".lora_down.weight" in key for key in keys):
        from diffusers.loaders.lora_conversion_utils import _convert_kohya_flux2_lora_to_diffusers

        return _convert_kohya_flux2_lora_to_diffusers(dict(state_dict))
    if any(key.startswith("base_model.model.") for key in keys):
        state_dict = {
            key.replace("base_model.model.", "diffusion_model."): value
            for key, value in state_dict.items()
        }
        keys = list(state_dict)
    if any(key.startswith("diffusion_model.") for key in keys):
        from diffusers.loaders.lora_conversion_utils import (
            _convert_non_diffusers_flux2_lora_to_diffusers,
        )

        return _convert_non_diffusers_flux2_lora_to_diffusers(dict(state_dict))
    return dict(state_dict)


class PackageLora:
    """The adapters attached to a pipeline's transformer copies, and how they got there."""

    def __init__(self, convert: Converter | None = None):
        self._convert = convert
        self._attached: tuple[Any, ...] = ()
        self._key: tuple = ()
        self._layers: list[tuple[float, list[PackageLoraLayer]]] = []  # per adapter: scale, layers

    @property
    def attached(self) -> tuple[Any, ...]:
        return self._attached

    # ------------------------------------------------------------------ files

    @staticmethod
    def check_file(path: Path) -> None:
        """Refuse what is not a LoRA file before any weight is read: the safetensors header must
        parse and hold low-rank pairs (`lora_A`/`lora_B`, `lora_down`/`lora_up`)."""
        import struct

        path = Path(path)
        try:
            with open(path, "rb") as handle:
                (size,) = struct.unpack("<Q", handle.read(8))
                header = json.loads(handle.read(size).decode("utf-8"))
        except (OSError, ValueError, struct.error, UnicodeDecodeError) as exc:
            raise CapabilityNotSupportedError(
                f"{path.name} is not a readable .safetensors file.", field="lora_adapters"
            ) from exc
        keys = [key for key in header if key != "__metadata__"]
        if any(".lokr_" in key for key in keys) or any("dora_scale" in key for key in keys):
            kind = "LoKr" if any(".lokr_" in key for key in keys) else "DoRA"
            raise CapabilityNotSupportedError(
                f"{path.name} is a {kind} adapter, which the packed pipelines do not take; a LoRA "
                "file does.",
                field="lora_adapters",
            )
        if not any(
            marker in key for key in keys for marker in ("lora_A", "lora_B", "lora_down", "lora_up")
        ):
            raise CapabilityNotSupportedError(
                f"{path.name} holds no LoRA layers (no lora_A/lora_B or lora_down/lora_up tensors).",
                field="lora_adapters",
            )

    def read(self, path: Path) -> tuple[dict[str, Any], dict[str, str]]:
        """The file's tensors under the Diffusers keys, on the CPU, and its metadata."""
        from safetensors import safe_open

        path = Path(path)
        self.check_file(path)
        tensors: dict[str, Any] = {}
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            metadata = dict(handle.metadata() or {})
            for key in handle.keys():
                tensors[key] = handle.get_tensor(key)
        if self._convert is not None:
            tensors = self._convert(tensors)
        return tensors, metadata

    # ------------------------------------------------------------------ plans

    @staticmethod
    def _alpha_from_metadata(metadata: Mapping[str, str]) -> float | None:
        # Diffusers writes the PEFT config of the adapter it saved (`lora_adapter_metadata`, a
        # JSON object with `transformer.lora_alpha`); ai-toolkit and kohya write
        # `ss_network_alpha`. A number is the alpha of every layer that has none of its own.
        for key in ("lora_alpha", "transformer.lora_alpha", "ss_network_alpha"):
            raw = metadata.get(key)
            if raw is None:
                continue
            try:
                return float(raw)
            except (TypeError, ValueError):
                continue
        for key in ("lora_adapter_metadata", "transformer_lora_adapter_metadata"):
            raw = metadata.get(key)
            if raw is None:
                continue
            try:
                config = json.loads(raw)
                for name in ("transformer.lora_alpha", "lora_alpha"):
                    if config.get(name) is not None:
                        return float(config[name])
            except (TypeError, ValueError, AttributeError):
                continue
        return None

    def plan(
        self, tensors: Mapping[str, Any], metadata: Mapping[str, str], modules: Mapping[str, Any]
    ) -> list[PackageLoraLayer]:
        """The layers an adapter attaches to `modules` (the transformer's packed linears by
        name), each checked for its widths; keys outside the transformer are left alone."""
        import torch

        alpha_default = self._alpha_from_metadata(metadata)
        layers: list[PackageLoraLayer] = []
        unknown: list[str] = []
        for key, down in tensors.items():
            if not key.startswith(PREFIX) or not key.endswith(DOWN):
                continue
            module = key[len(PREFIX) : -len(DOWN)]
            up = tensors.get(f"{PREFIX}{module}{UP}")
            if up is None:
                raise CapabilityNotSupportedError(
                    f"{module} has a lora_A tensor without its lora_B.", field="lora_adapters"
                )
            target = modules.get(module)
            if target is None:
                unknown.append(module)
                continue
            down = down.to(torch.float32)
            up = up.to(torch.float32)
            if down.ndim != 2 or up.ndim != 2 or down.shape[0] != up.shape[1]:
                raise CapabilityNotSupportedError(
                    f"{module}: the adapter's tensors are not a low-rank pair "
                    f"({tuple(down.shape)} and {tuple(up.shape)}).",
                    field="lora_adapters",
                )
            if down.shape[1] != target.in_features or up.shape[0] != target.out_features:
                raise CapabilityNotSupportedError(
                    f"{module}: this adapter is for a model with other widths "
                    f"({up.shape[0]}x{down.shape[1]} where the layer is "
                    f"{target.out_features}x{target.in_features}).",
                    field="lora_adapters",
                )
            rank = int(down.shape[0])
            alpha = tensors.get(f"{PREFIX}{module}{ALPHA}")
            if alpha is not None:
                factor = float(alpha.reshape(-1)[0]) / rank
            elif alpha_default is not None:
                factor = alpha_default / rank
            else:
                factor = 1.0
            layers.append(PackageLoraLayer(module=module, down=down, up=up, factor=factor))
        if not layers:
            shown = ", ".join(unknown[:4]) or "none of the transformer's layers"
            raise CapabilityNotSupportedError(
                f"This adapter touches no layer of this model ({shown}): it was made for another "
                "model.",
                field="lora_adapters",
            )
        return layers

    # ------------------------------------------------------------------ attach

    @staticmethod
    def _key_of(adapters: Sequence[Any]) -> tuple:
        # A file rewritten in place is a new adapter.
        key = []
        for adapter in adapters:
            path = Path(adapter.path).expanduser().resolve()
            try:
                stat = os.stat(path)
                identity: tuple = (stat.st_mtime_ns, stat.st_size)
            except OSError:
                identity = ()
            key.append((str(path), identity, float(adapter.scale)))
        return tuple(key)

    @staticmethod
    def _packed_linears(transformer: Any) -> dict[str, Any]:
        """The layers an adapter can attach to: the packed linears and the dense ones a package
        stores whole (`packed_weights.DeltaLinear`), by name."""
        from . import packed_weights as pw

        return {
            name: module
            for name, module in transformer.named_modules()
            if isinstance(module, (pw.PackedLinear, pw.DeltaLinear))
        }

    def apply(self, adapters: Sequence[Any], transformers: Sequence[Any]) -> None:
        """Attach exactly `adapters` (each with `path` and `scale`) to every transformer: the
        same set again does nothing, another set replaces the deltas, an empty one clears them.
        Every file is read and checked against the first transformer before any delta changes."""
        adapters = tuple(adapters)
        key = self._key_of(adapters)
        if adapters and key == self._key:
            return
        if not adapters:
            self.clear(transformers)
            return
        transformers = list(transformers)
        modules = self._packed_linears(transformers[0]) if transformers else {}
        planned: list[tuple[float, list[PackageLoraLayer]]] = []
        for adapter in adapters:
            tensors, metadata = self.read(adapter.path)
            planned.append((float(adapter.scale), self.plan(tensors, metadata, modules)))
        self.clear(transformers)
        self._layers = planned
        for transformer in transformers:
            self.attach_to(transformer)
        self._attached, self._key = adapters, key

    def attach_to(self, transformer: Any) -> None:
        """The attached set on one more transformer copy (a second card's)."""
        from . import packed_weights as pw

        if not self._layers:
            return
        modules = self._packed_linears(transformer)
        for scale, layers in self._layers:
            for layer in layers:
                module = modules.get(layer.module)
                if module is None:
                    continue
                anchor = module.weight if isinstance(module, pw.DeltaLinear) else module.scales
                if anchor is None or anchor.device.type == "meta":
                    continue  # a streamed layer outside its call: nothing to attach to yet
                device, dtype = anchor.device, anchor.dtype
                module.deltas.append(
                    pw.LowRankDelta(
                        layer.down.to(device, dtype), layer.up.to(device, dtype), scale * layer.factor
                    )
                )

    def clear(self, transformers: Sequence[Any]) -> None:
        for transformer in transformers:
            for module in self._packed_linears(transformer).values():
                module.deltas.clear()
        self._layers = []
        self._attached, self._key = (), ()
