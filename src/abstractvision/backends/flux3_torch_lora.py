# Plain LoRA adapters merged into the FLUX.3 transformer of `Flux3TorchPipeline`. Adapter files are
# read with safetensors, their names brought to the transformer's own module names, every file checked
# whole before any weight changes, and the merged weights restored by reading the snapshot's own
# tensors again. Heavy imports happen inside methods, so importing this module costs nothing.

from __future__ import annotations

import json
import math
import os
import re
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NoReturn

from ..capability_assets import load_json_asset
from ..errors import CapabilityNotSupportedError
from ..model_cache import looks_like_hf_repo_id
from ..types import LoRAAdapterSpec


@dataclass(frozen=True)
class Flux3LoraAdapter:
    path: Path
    scale: float = 1.0


@dataclass(frozen=True)
class Flux3LoraTarget:
    module: str  # the transformer's module name (the Diffusers name)
    shape: tuple[int, ...]  # the weight's (out, in)
    swap_halves: bool = False


@dataclass(frozen=True)
class Flux3LoraLayer:
    module: str
    down_key: str
    up_key: str
    rank: int
    factor: float  # the layer's change is scale * factor * up @ down
    swap_halves: bool


@dataclass(frozen=True)
class Flux3LoraHeader:
    name: str
    shapes: dict[str, tuple[int, ...]]
    dtypes: dict[str, str]
    metadata: dict[str, str]
    alphas: dict[str, float]  # the per-layer alpha tensors that hold one number of an alpha type

    _NUMBERS = {
        "F32": "<f",
        "F16": "<e",
        "I64": "<q",
        "I32": "<i",
        "I16": "<h",
        "I8": "<b",
        "U64": "<Q",
        "U32": "<I",
        "U16": "<H",
        "U8": "<B",
    }
    _ITEM_BYTES = {
        "BOOL": 1,
        "U8": 1,
        "I8": 1,
        "F8_E5M2": 1,
        "F8_E4M3": 1,
        "F8_E8M0": 1,
        "U16": 2,
        "I16": 2,
        "F16": 2,
        "BF16": 2,
        "U32": 4,
        "I32": 4,
        "F32": 4,
        "U64": 8,
        "I64": 8,
        "F64": 8,
        "C64": 8,
    }

    @staticmethod
    def read(path: Path) -> Flux3LoraHeader:
        # The safetensors header is read directly: no tensor library is needed to check a file.
        path = Path(path)
        try:
            with open(path, "rb") as handle:
                (size,) = struct.unpack("<Q", handle.read(8))
                data_size = os.fstat(handle.fileno()).st_size - 8 - size
                if data_size < 0:
                    raise ValueError("the header length exceeds the file")
                entries = json.loads(handle.read(size).decode("utf-8"))
                metadata = entries.pop("__metadata__", None)
                metadata = {} if metadata is None else metadata
                if not isinstance(metadata, dict) or not all(
                    isinstance(value, str) for value in metadata.values()
                ):
                    raise ValueError("the metadata is not an object of strings")
                Flux3LoraHeader._require_covered(entries, data_size)
                shapes = {key: tuple(entry["shape"]) for key, entry in entries.items()}
                dtypes = {key: entry["dtype"] for key, entry in entries.items()}
                alphas = {}
                for key, entry in entries.items():
                    if key.endswith(".alpha") and math.prod(shapes[key]) == 1:
                        begin, end = entry["data_offsets"]
                        handle.seek(8 + size + begin)
                        value = Flux3LoraHeader._number(dtypes[key], handle.read(end - begin))
                        if value is not None:
                            alphas[key] = value
        except (OSError, ValueError, KeyError, TypeError, AttributeError, struct.error) as exc:
            raise CapabilityNotSupportedError(
                f"{path.name} is not a readable .safetensors file.", field="lora_adapters"
            ) from exc
        return Flux3LoraHeader(
            name=path.name,
            shapes=shapes,
            dtypes=dtypes,
            metadata=metadata,
            alphas=alphas,
        )

    @staticmethod
    def _require_covered(entries: dict[str, Any], data_size: int) -> None:
        # The tensors must tile the data section exactly, each over the bytes its shape takes, as
        # the safetensors reader requires before it gives any tensor.
        spans = []
        for key, entry in entries.items():
            shape, offsets, dtype = entry["shape"], entry["data_offsets"], entry["dtype"]
            if not (
                isinstance(dtype, str)
                and isinstance(shape, list)
                and isinstance(offsets, list)
                and len(offsets) == 2
            ):
                raise ValueError(f"{key} has no type, shape or offsets")
            if not all(type(side) is int and side >= 0 for side in (*shape, *offsets)):
                raise ValueError(f"{key} has a shape or offsets that are not counts")
            begin, end = offsets
            item = Flux3LoraHeader._ITEM_BYTES.get(dtype)
            if end < begin or (item is not None and math.prod(shape) * item != end - begin):
                raise ValueError(f"{key} has a shape that disagrees with its bytes")
            spans.append((begin, end))
        covered = 0
        for begin, end in sorted(spans):
            if begin != covered:
                raise ValueError("the tensors overlap or leave a gap")
            covered = end
        if covered != data_size:
            raise ValueError("the tensors do not cover the data section")

    @staticmethod
    def _number(dtype: str, raw: bytes) -> float | None:
        if dtype == "BF16" and len(raw) == 2:
            return struct.unpack("<f", b"\0\0" + raw)[0]
        layout = Flux3LoraHeader._NUMBERS.get(dtype)
        if layout is None or struct.calcsize(layout) != len(raw):
            return None
        return float(struct.unpack(layout, raw)[0])


class Flux3TransformerLayers:
    # The linear layers of each published FLUX.3 transformer, recorded from the Diffusers class, so a
    # file is checked against them before any weight loads.
    ASSET = "assets/flux3_transformer_layers.json"
    # The configuration fields the linear layers depend on.
    ARCHITECTURE = (
        "in_channels",
        "cond_in_channels",
        "num_layers",
        "num_single_layers",
        "attention_head_dim",
        "num_attention_heads",
        "joint_attention_dim",
        "timestep_channels",
        "mlp_ratio",
        "flow_map",
    )

    @staticmethod
    def of(transformer: Any) -> dict[str, tuple[int, ...]]:
        import torch

        return {
            name: tuple(module.weight.shape)
            for name, module in transformer.named_modules()
            if isinstance(module, torch.nn.Linear)
        }

    @staticmethod
    def architecture(config: Mapping[str, Any]) -> dict[str, Any]:
        # A configuration without flow_map is a base checkpoint, as the Diffusers class reads it.
        return {
            key: config.get(key, False if key == "flow_map" else None)
            for key in Flux3TransformerLayers.ARCHITECTURE
        }

    @staticmethod
    def recorded(transformer_folder: Path | None) -> dict[str, tuple[int, ...]] | None:
        # The layers of the checkpoint whose configuration the folder holds; None when it holds
        # none, or one that was not recorded.
        if transformer_folder is None:
            return None
        try:
            config = json.loads(
                (Path(transformer_folder) / "config.json").read_text(encoding="utf-8")
            )
        except (OSError, ValueError):
            return None
        if not isinstance(config, dict):
            return None
        wanted = Flux3TransformerLayers.architecture(config)
        record = load_json_asset(
            package="abstractvision",
            default_asset_path=Flux3TransformerLayers.ASSET,
            label="FLUX.3 transformer layers",
        )
        for checkpoint in record["checkpoints"]:
            if checkpoint["config"] == wanted:
                return {name: tuple(shape) for name, shape in checkpoint["layers"].items()}
        return None


class Flux3LoraNames:
    # At most one wrapper prefix is removed, then at most one component prefix.
    WRAPPER_PREFIXES = (
        "base_model.model.model.",
        "base_model.model.",
        "lora_unet.",
        "lora_transformer.",
    )
    COMPONENT_PREFIXES = ("transformer.", "diffusion_model.")
    TARGET_TIME_PREFIXES = ("target_timestep_embedder.", "ref_time_in.")
    # Black Forest Labs stores this layer's output rows as [shift; scale], Diffusers as [scale; shift].
    SWAPPED_MODULE = "norm_out.linear"

    _GLOBALS = {
        "context_embedder": "txt_in",
        "timestep_embedder.linear_1": "time_in.in_layer",
        "timestep_embedder.linear_2": "time_in.out_layer",
        "target_timestep_embedder.linear_1": "ref_time_in.in_layer",
        "target_timestep_embedder.linear_2": "ref_time_in.out_layer",
        "proj_out": "final_layer.image.linear",
        "norm_out.linear": "final_layer.image.adaLN_modulation.1",
    }
    _BLOCK_GROUPS = (
        ("mode_blocks.", "content_mode_blocks."),
        ("txt_mode_blocks.", "txt_mode_blocks."),
        ("single_transformer_blocks.", "single_blocks."),
    )
    _BLOCK_PARTS = (
        ("attn.to_q", "q_proj"),
        ("attn.to_k", "k_proj"),
        ("attn.to_v", "v_proj"),
        ("attn.to_out.0", "attn_out"),
        ("ff.linear_in", "mlp_in"),
        ("ff.linear_out", "mlp_out"),
    )
    _EMBEDDER = re.compile(r"^x_embedders\.(\w+)$")
    _MODULATION = re.compile(r"^(early|single)_stream_modulations\.(\w+)\.linear$")

    @staticmethod
    def bfl_name(module: str) -> str | None:
        if module in Flux3LoraNames._GLOBALS:
            return Flux3LoraNames._GLOBALS[module]
        embedder = Flux3LoraNames._EMBEDDER.match(module)
        if embedder:
            return f"emb_in.{embedder.group(1)}"
        modulation = Flux3LoraNames._MODULATION.match(module)
        if modulation:
            return f"{modulation.group(1)}_stream_modulations.{modulation.group(2)}.lin"
        for diffusers_group, bfl_group in Flux3LoraNames._BLOCK_GROUPS:
            if not module.startswith(diffusers_group):
                continue
            rest = module[len(diffusers_group) :]
            for diffusers_part, bfl_part in Flux3LoraNames._BLOCK_PARTS:
                if rest.endswith("." + diffusers_part):
                    return f"{bfl_group}{rest[: -len(diffusers_part)]}{bfl_part}"
        return None

    @staticmethod
    def targets(layers: Mapping[str, Sequence[int]]) -> dict[str, Flux3LoraTarget]:
        table: dict[str, Flux3LoraTarget] = {}
        for name, shape in layers.items():
            bfl = Flux3LoraNames.bfl_name(name)
            if bfl is None:
                raise RuntimeError(
                    f"The FLUX.3 transformer has a linear layer {name} with no adapter name"
                )
            shape = tuple(shape)
            table[name] = Flux3LoraTarget(module=name, shape=shape)
            table[bfl] = Flux3LoraTarget(
                module=name, shape=shape, swap_halves=name == Flux3LoraNames.SWAPPED_MODULE
            )
        return table

    @staticmethod
    def strip_prefix(key: str) -> str:
        for prefixes in (Flux3LoraNames.WRAPPER_PREFIXES, Flux3LoraNames.COMPONENT_PREFIXES):
            for prefix in prefixes:
                if key.startswith(prefix):
                    key = key[len(prefix) :]
                    break
        return key


class Flux3LoraPlan:
    LAYOUTS = (
        "Diffusers/PEFT names (transformer.mode_blocks.image.0.attn.to_q.lora_A.weight)",
        "Black Forest Labs / ai-toolkit / ComfyUI names "
        "(diffusion_model.content_mode_blocks.image.0.q_proj.lora_A.weight, or lora_down/lora_up "
        "with an optional .alpha)",
    )

    _MATRIX = re.compile(
        r"^(?P<module>.+)\.(?:(?P<peft>lora_A|lora_B)(?:\.[^.]+)?|(?P<kohya>lora_down|lora_up))\.weight$"
    )
    _ALPHA = re.compile(r"^(?P<module>.+)\.alpha$")
    _ROLES = {"lora_A": "down", "lora_down": "down", "lora_B": "up", "lora_up": "up"}
    _MATRIX_TYPES = ("F16", "BF16", "F32")
    _PEFT_COMPONENT = "transformer."

    @staticmethod
    def build(header: Flux3LoraHeader, targets: dict[str, Flux3LoraTarget]) -> list[Flux3LoraLayer]:
        name = header.name
        if not header.shapes:
            Flux3LoraPlan._refuse(f"{name} holds no tensors.")
        wide = sorted(key for key, dtype in header.dtypes.items() if dtype == "F64")
        if wide:
            Flux3LoraPlan._refuse(
                f"{name} holds F64 tensors ({wide[0]}): adapter matrices are F16, BF16 or F32."
            )
        Flux3LoraPlan._refuse_by_kind(header, targets)

        slots: dict[tuple[str, str], tuple[str, Flux3LoraTarget]] = {}
        unmatched: list[str] = []
        for key in sorted(header.shapes):
            parsed = Flux3LoraPlan._slot(key)
            if parsed is None or parsed[0] not in targets:
                unmatched.append(key)
                continue
            alias, role = parsed
            target = targets[alias]
            slot = (target.module, role)
            if slot in slots:
                Flux3LoraPlan._refuse(
                    f"{name} gives the same layer {target.module} twice: {slots[slot][0]} and {key}."
                )
            slots[slot] = (key, target)
        if unmatched:
            shown = ", ".join(unmatched[:5])
            more = f" (and {len(unmatched) - 5} more)" if len(unmatched) > 5 else ""
            Flux3LoraPlan._refuse(
                f"{name} is not a FLUX.3 LoRA this pipeline reads. Unmatched keys: {shown}{more}. "
                f"Two layouts are read: {Flux3LoraPlan.LAYOUTS[0]}; and {Flux3LoraPlan.LAYOUTS[1]}."
            )

        # Per-layer alpha tensors, when the file has any, are its only source of alpha.
        per_layer_alpha = any(role == "alpha" for _, role in slots)
        peft = {} if per_layer_alpha else Flux3LoraPlan._peft_config(header)
        layers = []
        for module in sorted({module for module, _ in slots}):
            down = slots.get((module, "down"))
            up = slots.get((module, "up"))
            if down is None or up is None:
                present = (down or up or slots[(module, "alpha")])[0]
                Flux3LoraPlan._refuse(
                    f"{name} has an incomplete pair: {present} has no matching "
                    f"{'up' if down is not None else 'down'} matrix for the layer {module}."
                )
            layers.append(
                Flux3LoraPlan._layer(header, module, down, up, slots.get((module, "alpha")), peft)
            )
        ranks = sorted({layer.rank for layer in layers})
        if peft.get("lora_alpha") is not None and len(ranks) > 1:
            Flux3LoraPlan._refuse(
                f"{name} declares one lora_alpha in its PEFT metadata for layers of ranks {ranks}."
            )
        return layers

    @staticmethod
    def _layer(
        header: Flux3LoraHeader,
        module: str,
        down: tuple[str, Flux3LoraTarget],
        up: tuple[str, Flux3LoraTarget],
        alpha: tuple[str, Flux3LoraTarget] | None,
        peft: dict[str, Any],
    ) -> Flux3LoraLayer:
        (down_key, target), (up_key, up_target) = down, up
        down_shape, up_shape = header.shapes[down_key], header.shapes[up_key]
        out_features, in_features = target.shape
        rank = down_shape[0] if len(down_shape) == 2 else 0
        if rank < 1:
            Flux3LoraPlan._refuse(
                f"{header.name} does not fit this FLUX.3 transformer: {down_key} has the shape "
                f"{list(down_shape)}, the layer {module} takes [rank, {in_features}] with a rank "
                "of at least 1."
            )
        expected = {down_key: (rank, in_features), up_key: (out_features, rank)}
        for key, shape in ((down_key, down_shape), (up_key, up_shape)):
            if tuple(shape) != expected[key]:
                Flux3LoraPlan._refuse(
                    f"{header.name} does not fit this FLUX.3 transformer: {key} has the shape "
                    f"{list(shape)}, the layer {module} takes {list(expected[key])}."
                )
            if header.dtypes[key] not in Flux3LoraPlan._MATRIX_TYPES:
                Flux3LoraPlan._refuse(
                    f"{header.name}: {key} is of type {header.dtypes[key]}; adapter matrices are "
                    "F16, BF16 or F32."
                )
        if alpha is not None:
            value = header.alphas.get(alpha[0])
            if value is None or not math.isfinite(value) or value <= 0:
                Flux3LoraPlan._refuse(
                    f"{header.name}: the per-layer alpha {alpha[0]} must hold one finite positive "
                    "number of type F16, BF16, F32 or an integer type."
                )
            factor = value / rank
        else:
            declared = peft.get("r")
            if declared is not None and declared != rank:
                Flux3LoraPlan._refuse(
                    f"{header.name} declares the rank r={declared!r} in its PEFT metadata, but "
                    f"{down_key} has rank {rank}."
                )
            lora_alpha = peft.get("lora_alpha")
            factor = 1.0 if lora_alpha is None else lora_alpha / rank
        return Flux3LoraLayer(
            module=module,
            down_key=down_key,
            up_key=up_key,
            rank=rank,
            factor=factor,
            swap_halves=up_target.swap_halves,
        )

    @staticmethod
    def _slot(key: str) -> tuple[str, str] | None:
        stripped = Flux3LoraNames.strip_prefix(key)
        alpha = Flux3LoraPlan._ALPHA.match(stripped)
        if alpha:
            return alpha.group("module"), "alpha"
        matrix = Flux3LoraPlan._MATRIX.match(stripped)
        if not matrix:
            return None
        role = Flux3LoraPlan._ROLES[matrix.group("peft") or matrix.group("kohya")]
        return matrix.group("module"), role

    @staticmethod
    def _refuse_by_kind(header: Flux3LoraHeader, targets: dict[str, Flux3LoraTarget]) -> None:
        name = header.name
        stripped = {key: Flux3LoraNames.strip_prefix(key) for key in header.shapes}
        if any(
            short.startswith("pdd.")
            or short.endswith(".heads")
            or (
                short in ("proj_out.weight", "final_layer.image.linear.weight")
                and len(header.shapes[key]) == 3
            )
            for key, short in stripped.items()
        ):
            Flux3LoraPlan._refuse(
                f"{name} is a few-step adapter with its own output heads and schedule, not a plain LoRA."
            )
        if any(
            short.endswith((".diff", ".diff_b", ".set_weight")) or short.startswith("delta.")
            for short in stripped.values()
        ):
            Flux3LoraPlan._refuse(
                f"{name} is a distillation extract: use the distilled model flux3-image-klein."
            )
        if any(
            part in key
            for key in header.shapes
            for part in ("lokr_", "dora_scale", "lora_magnitude_vector")
        ):
            Flux3LoraPlan._refuse(f"{name}: LoKr / DoRA adapters are not supported.")
        if any(short.startswith("lora_unet_") for short in stripped.values()):
            Flux3LoraPlan._refuse(
                f"{name} uses flat lora_unet_* names: re-export with dotted names."
            )
        has_target_time = any(
            target.module.startswith(Flux3LoraNames.TARGET_TIME_PREFIXES[0])
            for target in targets.values()
        )
        if not has_target_time and any(
            parsed is not None and parsed[0].startswith(Flux3LoraNames.TARGET_TIME_PREFIXES)
            for parsed in (Flux3LoraPlan._slot(key) for key in header.shapes)
        ):
            Flux3LoraPlan._refuse(
                f"{name} adapts the target-timestep embedder, which the base model does not have: "
                "run it on flux3-image-klein."
            )

    @staticmethod
    def _peft_config(header: Flux3LoraHeader) -> dict[str, Any]:
        # The PEFT configuration Diffusers saves: the transformer's own (prefixed) when the file has
        # one, else the bare one; never a mix of the two.
        raw = header.metadata.get("lora_adapter_metadata")
        if not raw:
            return {}
        try:
            packed = json.loads(raw)
        except ValueError:
            packed = None
        if not isinstance(packed, dict):
            Flux3LoraPlan._refuse(f"{header.name} has unreadable lora_adapter_metadata.")
        component = Flux3LoraPlan._PEFT_COMPONENT
        config = {
            key[len(component) :]: value
            for key, value in packed.items()
            if key.startswith(component)
        } or {key: value for key, value in packed.items() if "." not in key}

        for key in ("alpha_pattern", "rank_pattern"):
            if config.get(key):
                Flux3LoraPlan._unsupported_peft(header, key)
        for key in ("use_rslora", "use_dora"):
            if config.get(key) is not None and config[key] is not False:
                Flux3LoraPlan._unsupported_peft(header, key)
        numbers: dict[str, float] = {}
        for key in ("r", "lora_alpha"):
            value = config.get(key)
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                Flux3LoraPlan._refuse(
                    f"{header.name} declares {key} = {value!r} in its PEFT metadata, which is not a number."
                )
            try:
                numbers[key] = float(value)
            except OverflowError:
                numbers[key] = math.inf
        lora_alpha = numbers.get("lora_alpha")
        if lora_alpha is not None and (not math.isfinite(lora_alpha) or lora_alpha <= 0):
            Flux3LoraPlan._refuse(
                f"{header.name} has a lora_alpha that is not a finite positive number: "
                f"{config['lora_alpha']!r}."
            )
        if not math.isfinite(numbers.get("r", 0.0)):
            Flux3LoraPlan._refuse(
                f"{header.name} declares r = {config['r']!r} in its PEFT metadata, which is not a "
                "finite number."
            )
        return {"r": config.get("r"), "lora_alpha": lora_alpha}

    @staticmethod
    def _unsupported_peft(header: Flux3LoraHeader, key: str) -> NoReturn:
        Flux3LoraPlan._refuse(
            f"{header.name} sets {key} in its PEFT metadata, which is not supported."
        )

    @staticmethod
    def _refuse(message: str) -> NoReturn:
        raise CapabilityNotSupportedError(message, field="lora_adapters")


class Flux3TorchLora:
    INDEX_FILE = "diffusion_pytorch_model.safetensors.index.json"

    def __init__(self, transformer: Any, weights_folder: Path | None):
        self._transformer = transformer
        self._weights_folder = None if weights_folder is None else Path(weights_folder)
        self._merged: tuple[Flux3LoraAdapter, ...] = ()
        self._merged_key: tuple = ()
        self._touched: set[str] = set()
        self._weight_files: dict[str, Path] | None = None

    @property
    def merged(self) -> tuple[Flux3LoraAdapter, ...]:
        return self._merged

    @staticmethod
    def check(
        adapters: Sequence[Flux3LoraAdapter], layers: Mapping[str, Sequence[int]]
    ) -> list[tuple[Flux3LoraAdapter, list[Flux3LoraLayer]]]:
        targets = Flux3LoraNames.targets(layers)
        return [
            (adapter, Flux3LoraPlan.build(Flux3LoraHeader.read(adapter.path), targets))
            for adapter in adapters
        ]

    def apply(self, adapters: Sequence[Flux3LoraAdapter]) -> None:
        adapters = tuple(adapters)
        key = self._key(adapters)
        # What the weights hold decides: clean only when no touched weight is left to restore.
        if (adapters and key == self._merged_key) or not (adapters or self._touched):
            return
        plans: list[tuple[Flux3LoraAdapter, list[Flux3LoraLayer]]] = []
        if adapters:
            # Every file is checked, and the weights it touches found in the snapshot, before any
            # weight changes.
            plans = self.check(adapters, Flux3TransformerLayers.of(self._transformer))
            self._require_restorable({layer.module for _, layers in plans for layer in layers})
        self.restore()
        try:
            for adapter, layers in plans:
                self._merge(adapter, layers)
        except BaseException:
            self.restore()
            raise
        self._merged, self._merged_key = adapters, key

    def restore(self) -> None:
        # Forgotten first: a restore that stops halfway leaves its layers touched, and the next
        # request restores them.
        self._merged, self._merged_key = (), ()
        if self._touched:
            import torch
            from safetensors import safe_open

            files = self._weight_index()
            modules = dict(self._transformer.named_modules())
            by_file: dict[Path, list[str]] = {}
            for module in sorted(self._touched):
                by_file.setdefault(files[f"{module}.weight"], []).append(module)
            with torch.no_grad():
                for path, names in by_file.items():
                    with safe_open(str(path), framework="pt", device="cpu") as handle:
                        for module in names:
                            modules[module].weight.copy_(handle.get_tensor(f"{module}.weight"))
                            self._touched.discard(module)

    @staticmethod
    def transformer_folder(
        source: str, *, cache_dir: Any = None, revision: str | None = None
    ) -> Path | None:
        folder = Path(str(source)).expanduser()
        if folder.is_dir():
            return folder / "transformer"
        try:
            from huggingface_hub import try_to_load_from_cache

            found = try_to_load_from_cache(
                str(source), "transformer/config.json", cache_dir=cache_dir, revision=revision
            )
        except Exception:
            return None
        return Path(found).parent if isinstance(found, str) else None

    @staticmethod
    def _key(adapters: tuple[Flux3LoraAdapter, ...]) -> tuple:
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

    def _merge(self, adapter: Flux3LoraAdapter, layers: list[Flux3LoraLayer]) -> None:
        import torch
        from safetensors import safe_open

        modules = dict(self._transformer.named_modules())
        with torch.no_grad(), safe_open(str(adapter.path), framework="pt", device="cpu") as handle:
            for layer in layers:
                # On the device the layer is on now: the accelerator, or the CPU under offload.
                weight = modules[layer.module].weight
                down = handle.get_tensor(layer.down_key).to(weight.device, torch.float32)
                up = handle.get_tensor(layer.up_key).to(weight.device, torch.float32)
                if layer.swap_halves:
                    up = torch.cat(up.chunk(2, dim=0)[::-1])
                delta = (float(adapter.scale) * layer.factor) * (up @ down)
                self._touched.add(layer.module)
                weight.add_(delta.to(weight.dtype))

    def _require_restorable(self, modules: set[str]) -> None:
        files = self._weight_index()
        missing = sorted(module for module in modules if f"{module}.weight" not in files)
        if missing:
            raise CapabilityNotSupportedError(
                f"The snapshot's transformer weights do not hold {', '.join(missing[:5])}, so an adapter "
                "on these layers could not be taken off again.",
                field="lora_adapters",
            )

    def _weight_index(self) -> dict[str, Path]:
        if self._weight_files is not None:
            return self._weight_files
        folder = self._weights_folder
        if folder is None or not folder.is_dir():
            raise CapabilityNotSupportedError(
                "FLUX.3 adapters need the snapshot's transformer folder, to take them off again; "
                "this pipeline was built without one.",
                field="lora_adapters",
            )
        index = folder / Flux3TorchLora.INDEX_FILE
        if index.is_file():
            weight_map = json.loads(index.read_text(encoding="utf-8")).get("weight_map") or {}
            files = {str(name): folder / str(file) for name, file in weight_map.items()}
        else:
            from safetensors import safe_open

            files = {}
            for path in sorted(folder.glob("*.safetensors")):
                with safe_open(str(path), framework="pt", device="cpu") as handle:
                    files.update(dict.fromkeys(handle.keys(), path))
        self._weight_files = files
        return files


class Flux3LoraSources:
    # Without a file named, a repository or folder gives its top-level pytorch_lora_weights.safetensors,
    # else its one .safetensors file, as Diffusers' load_lora_weights does.
    DEFAULT_FILE = "pytorch_lora_weights.safetensors"

    @staticmethod
    def resolve(spec: LoRAAdapterSpec, *, local_files_only: bool, cache_dir: Any = None) -> Path:
        source = str(spec.source or "").strip()
        if source.startswith("hf:"):
            source = source[3:].strip()
        if not source:
            raise ValueError("A LoRA adapter needs a source.")
        named = "/".join(
            part.strip() for part in (spec.subfolder, spec.weight_name) if str(part or "").strip()
        )
        local = Path(source).expanduser()
        if local.is_file():
            return Flux3LoraSources._safetensors(local)
        if local.is_dir():
            if named:
                return Flux3LoraSources._safetensors(local / named)
            files = [path.relative_to(local).as_posix() for path in local.rglob("*.safetensors")]
            return Flux3LoraSources._safetensors(local / Flux3LoraSources._pick(source, files))
        repo_id = source
        if ":" in source:
            left, right = source.split(":", 1)
            if looks_like_hf_repo_id(left.strip()) and right.strip():
                repo_id, named = left.strip(), right.strip()
        if not looks_like_hf_repo_id(repo_id):
            raise ValueError(
                f"The LoRA adapter {source} was not found: it is not a file, a folder or a repository id."
            )
        try:
            if not named:
                named = Flux3LoraSources._pick(
                    repo_id, Flux3LoraSources._repo_files(repo_id, local_files_only, cache_dir)
                )
            from huggingface_hub import hf_hub_download

            path = hf_hub_download(
                repo_id, named, cache_dir=cache_dir, local_files_only=local_files_only
            )
        except (CapabilityNotSupportedError, ValueError):
            raise
        except Exception as exc:
            where = "in the local cache" if local_files_only else "in the cache or on the Hub"
            raise ValueError(
                f"The LoRA adapter {repo_id}{':' + named if named else ''} was not found {where}."
            ) from exc
        return Flux3LoraSources._safetensors(Path(path))

    @staticmethod
    def _pick(source: str, files: Sequence[str]) -> str:
        files = sorted(str(file) for file in files if str(file).endswith(".safetensors"))
        top = [file for file in files if "/" not in file]
        if Flux3LoraSources.DEFAULT_FILE in top:
            return Flux3LoraSources.DEFAULT_FILE
        for candidates in (top, files):
            if len(candidates) == 1:
                return candidates[0]
        if not files:
            raise ValueError(f"The LoRA adapter {source} holds no .safetensors file.")
        shown = "\n  - ".join(f"{source}:{file}" for file in files[:10])
        raise ValueError(
            f"The LoRA adapter {source} holds several .safetensors files; name one:\n  - {shown}"
        )

    @staticmethod
    def _repo_files(repo_id: str, local_files_only: bool, cache_dir: Any) -> list[str]:
        if local_files_only:
            from huggingface_hub import snapshot_download

            folder = Path(
                snapshot_download(
                    repo_id,
                    cache_dir=cache_dir,
                    local_files_only=True,
                    allow_patterns=["*.safetensors"],
                )
            )
            return [path.relative_to(folder).as_posix() for path in folder.rglob("*.safetensors")]
        from huggingface_hub import HfApi

        return list(HfApi().list_repo_files(repo_id))

    @staticmethod
    def _safetensors(path: Path) -> Path:
        if not path.is_file():
            raise ValueError(f"The LoRA adapter file {path} does not exist.")
        if path.suffix != ".safetensors":
            raise CapabilityNotSupportedError(
                f"FLUX.3 reads LoRA adapters from .safetensors files, got {path.name}.",
                field="lora_adapters",
            )
        return path
