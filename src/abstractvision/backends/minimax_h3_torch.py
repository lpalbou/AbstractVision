"""MiniMax-H3 on PyTorch: a video clip with a synchronized stereo soundtrack.

Text-to-video and keyframe-to-video (first frame, last frame or both), from the released 16-bit
weights or from an MLX-Gen package (`AbstractFramework/minimax-h3-8bit` and the like; see
`packed_weights`). The arithmetic is the Diffusers reference's: its transformer, autoencoder and
scheduler modules and its layout helpers run here, Transformers provides the Qwen3-VL conditioner.
What this module adds is where the 59 billion parameters wait between uses:

- the conditioner is read layer by layer for the length of one encode, and never held;
- each block's AdaLN projection (13 of the transformer's 33 billion parameters) takes the timestep
  alone, so its output for a whole schedule is computed once, straight from the weight files;
- the 50 transformer blocks are spread over the CUDA devices; the ones that do not fit wait in
  page-locked memory (or in the weight files) and visit a device for the length of their call;
- the decoders are read at their first use, and blocks make room for them when needed.

Heavy imports happen inside functions, so importing this module costs nothing.
"""

from __future__ import annotations

import gc
import hashlib
import json
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..errors import CapabilityNotSupportedError, OptionalDependencyMissingError

MINIMAX_H3_REPO_ID = "MiniMaxAI/MiniMax-H3"
TURBO_ADAPTER_REPO_ID = "lightx2v/Minimax-h3-Turbo"
PROMPT_FIELDS = ("integrated_multimodal_description", "overall_soundscape", "non_diegetic_music")
TEXT_ENCODER_LAYERS = 50  # MiniMax-H3 conditions on `hidden_states[50]` of Qwen3-VL
DIFFUSERS_FLOOR = "0.40.0"
GIB = 1024**3


@dataclass(frozen=True)
class H3Schedule:
    """One way of running the same weights: steps, shifts, canvas and the adapter that goes with them."""

    key: str
    steps: int
    video_shift: float
    audio_shift: float
    width: int
    height: int
    canvas_short_edge: int = 768
    canvas_max_pixels: int = 768 * 1344
    adapter_file: str | None = None  # in `TURBO_ADAPTER_REPO_ID`

    @property
    def is_turbo(self) -> bool:
        return self.adapter_file is not None


# The entries, canvases and shifts are MLX-Gen's (`mflux.models.common.config.model_config`).
H3_SCHEDULES: dict[str, H3Schedule] = {
    schedule.key: schedule
    for schedule in (
        H3Schedule(
            "minimax-h3", steps=50, video_shift=12.0, audio_shift=3.0, width=1344, height=768
        ),
        H3Schedule(
            "minimax-h3-turbo",
            steps=8,
            video_shift=6.0,
            audio_shift=3.0,
            width=1344,
            height=768,
            adapter_file="minimax_h3_fl2v_turbo_8step_v1.0_768p_bf16.safetensors",
        ),
        H3Schedule(
            "minimax-h3-turbo-544p",
            steps=8,
            video_shift=12.0,
            audio_shift=3.0,
            width=960,
            height=544,
            canvas_short_edge=544,
            canvas_max_pixels=544 * 960,
            adapter_file="minimax_h3_fl2v_turbo_8step_v1.0_bf16.safetensors",
        ),
    )
}


# Names that mean MiniMax-H3 before a folder exists. MiniMax-H3-Image is another model.
H3_MODEL_NAMES = frozenset(
    {
        "minimaxai/minimax-h3",
        "abstractframework/minimax-h3-8bit",
        "abstractframework/minimax-h3-4bit",
        "abstractframework/minimax-h3-bf16",
        "minimax-h3",
        "minimax-h3-8bit",
        "minimax-h3-4bit",
        "minimax-h3-bf16",
        *H3_SCHEDULES,
    }
)
TRANSFORMER_CLASS = "MiniMaxH3Transformer3DModel"
# The released image processor (`processor/preprocessor_config.json`), for a package without one.
IMAGE_PROCESSOR_DEFAULTS = {
    "size": {"shortest_edge": 65536, "longest_edge": 16777216},
    "patch_size": 16,
    "temporal_patch_size": 2,
    "merge_size": 2,
    "image_mean": [0.5, 0.5, 0.5],
    "image_std": [0.5, 0.5, 0.5],
}


def is_h3_folder(folder: str | Path) -> bool:
    """Whether a folder holds MiniMax-H3, by its content: its transformer configuration names the class."""
    try:
        payload = json.loads(
            (Path(folder) / "transformer" / "config.json").read_text(encoding="utf-8")
        )
    except Exception:
        return False
    return isinstance(payload, dict) and payload.get("_class_name") == TRANSFORMER_CLASS


def turbo_adapter_path(schedule: str, cache_dir: str | Path | None = None) -> Path | None:
    """The Turbo adapter a schedule loads, where the Hugging Face cache (`cache_dir`, or the
    default one) holds it; None when the schedule loads none. Raises when it loads one that is
    not downloaded: generation never downloads."""
    entry = H3_SCHEDULES[schedule]
    if entry.adapter_file is None:
        return None
    try:
        from huggingface_hub import try_to_load_from_cache

        found = try_to_load_from_cache(
            TURBO_ADAPTER_REPO_ID,
            entry.adapter_file,
            cache_dir=str(cache_dir) if cache_dir else None,
        )
    except Exception:
        found = None
    if isinstance(found, str) and Path(found).is_file():
        return Path(found)
    raise FileNotFoundError(
        f"The {schedule} schedule loads the adapter {entry.adapter_file} of {TURBO_ADAPTER_REPO_ID}, "
        "which is not in the Hugging Face cache. Download it with the model: pass "
        f"--base-model {schedule} to `abstractvision download`."
    )


def prompt_sections_present(prompt: str) -> tuple[str, ...]:
    """The section labels a prompt already carries; a label counts only where it opens a line."""
    lines = [line.lstrip() for line in prompt.strip().splitlines()]
    return tuple(
        name for name in PROMPT_FIELDS if any(line.startswith(f"{name}:") for line in lines)
    )


def compose_prompt(prompt: str, soundscape: str | None = None, music: str | None = None) -> str:
    """The structured prompt MiniMax-H3 was trained on: labelled sections separated by blank lines.

    A prompt that already carries the labels is passed through unchanged; a plain description
    becomes the `integrated_multimodal_description`.
    """
    text = prompt.strip()
    present = prompt_sections_present(text)
    for name, value, option in (
        (PROMPT_FIELDS[1], soundscape, "soundscape"),
        (PROMPT_FIELDS[2], music, "music"),
    ):
        if value and value.strip() and name in present:
            raise ValueError(
                f"The prompt already carries a `{name}:` section, so `{option}` would add a second one. "
                f"Drop `{option}`, or remove that section from the prompt."
            )
    sections = [text] if present else [f"{PROMPT_FIELDS[0]}: {text}"]
    if soundscape and soundscape.strip():
        sections.append(f"{PROMPT_FIELDS[1]}: {soundscape.strip()}")
    if music and music.strip():
        sections.append(f"{PROMPT_FIELDS[2]}: {music.strip()}")
    return "\n\n".join(sections)


@dataclass(frozen=True)
class H3Plan:
    width: int
    height: int
    num_frames: int
    requested_frames: int
    num_latent_frames: int
    latent_height: int
    latent_width: int
    num_audio_latents: int
    steps: int
    video_shift: float
    audio_shift: float
    fps: float

    @property
    def duration_seconds(self) -> float:
        return self.num_frames / self.fps


@dataclass
class H3Output:
    frames: list[Any]  # PIL.Image.Image, RGB
    fps: float
    audio: Any | None  # numpy float32 `(2, samples)`, or None when no soundtrack was asked for
    sample_rate: int
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class H3Adapter:
    path: str
    scale: float = 1.0


class H3Weights:
    """Where a MiniMax-H3 folder keeps each component, as a package or as the released snapshot."""

    COMPONENTS = ("transformer", "text_encoder", "vae", "audio_vae")

    def __init__(self, root: str | Path):
        self.root = Path(root)
        missing = [name for name in self.COMPONENTS if not (self.root / name).is_dir()]
        if missing:
            raise FileNotFoundError(
                f"{str(self.root)!r} is not a MiniMax-H3 folder: no {', '.join(missing)} inside. "
                "Download a package or the source repository first."
            )
        self._stores: dict[str, Any] = {}

    def config(self, component: str) -> dict[str, Any]:
        path = self.root / component / "config.json"
        if not path.is_file():
            raise FileNotFoundError(f"{str(path)!r} is missing")
        data = json.loads(path.read_text(encoding="utf-8"))
        return {key: value for key, value in data.items() if not key.startswith("_")}

    def store(self, component: str) -> Any:
        from .packed_weights import TensorStore

        if component not in self._stores:
            folder = self.root / component
            names = None
            if component == "text_encoder":
                names = self._text_encoder_files(folder)
            self._stores[component] = TensorStore.open(folder, names)
        return self._stores[component]

    @staticmethod
    def _text_encoder_files(folder: Path) -> list[str] | None:
        # Of a source snapshot, only the shards that hold the embeddings, the vision tower and the
        # decoder layers below 50; the rest of Qwen3-VL-32B is never read and may be absent.
        index = folder / "model.safetensors.index.json"
        if not index.is_file():
            return None
        weight_map = json.loads(index.read_text(encoding="utf-8")).get("weight_map") or {}
        if not any(key.startswith("model.") for key in weight_map):
            return None  # a package: every shard is read
        needed = {
            file for key, file in weight_map.items() if H3Weights.text_encoder_key_is_needed(key)
        }
        return sorted(needed) or None

    @staticmethod
    def text_encoder_key_is_needed(key: str) -> bool:
        if key.startswith("model.visual."):
            return True
        prefix = "model.language_model."
        if not key.startswith(prefix):
            return False
        rest = key[len(prefix) :]
        if rest == "embed_tokens.weight":
            return True
        return rest.startswith("layers.") and int(rest.split(".")[1]) < TEXT_ENCODER_LAYERS

    def is_package(self, component: str) -> bool:
        return bool(self.store(component).is_package)

    def stored_bits(self, component: str) -> int | None:
        store = self.store(component)
        return store.stored_bits if store.is_package else None

    def close(self) -> None:
        for store in self._stores.values():
            store.close()
        self._stores.clear()


def _require_torch_stack() -> Any:
    try:
        import torch  # noqa: F401
    except Exception as exc:  # pragma: no cover - environment dependent
        raise OptionalDependencyMissingError(
            "MiniMax-H3 on PyTorch needs torch. Install the Diffusers runtime: "
            'pip install "abstractvision[diffusers]"'
        ) from exc
    try:
        import diffusers
        from diffusers import MiniMaxH3Transformer3DModel  # noqa: F401
    except Exception as exc:
        raise OptionalDependencyMissingError(
            f"MiniMax-H3 on PyTorch needs diffusers>={DIFFUSERS_FLOOR} (its MiniMax-H3 transformer, "
            "autoencoders and scheduler). Upgrade diffusers and retry."
        ) from exc
    return diffusers


class _ModulationTable:
    """Stands where a block's AdaLN projection was: returns the block's tables for the current step."""

    def __init__(self) -> None:
        self.tables: tuple[Any, ...] | None = None

    def __call__(self, temb: Any) -> tuple[Any, ...]:
        if self.tables is None:
            raise RuntimeError("no modulation tables are set for this step")
        return self.tables


class H3Conditioner:
    """The Qwen3-VL conditioner, read from the weight files for the length of one encode."""

    def __init__(self, weights: H3Weights, device: Any, dtype: Any):
        self.weights = weights
        self.device = device
        self.dtype = dtype
        self._cache: OrderedDict[str, tuple[Any, Any]] = OrderedDict()
        self.kept_prompts = 4
        self._tokenizer = None
        self._image_processor = None
        self.last_encode_seconds = 0.0
        self.last_encode_bytes = 0

    # ------------------------------------------------------------------ tokenizer and image processor

    @property
    def tokenizer(self) -> Any:
        if self._tokenizer is None:
            from transformers import AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(str(self.weights.root / "tokenizer"))
        return self._tokenizer

    @property
    def image_processor(self) -> Any:
        if self._image_processor is None:
            from transformers import AutoImageProcessor

            for folder in ("processor", "text_encoder"):
                if (self.weights.root / folder / "preprocessor_config.json").is_file():
                    self._image_processor = AutoImageProcessor.from_pretrained(
                        str(self.weights.root / folder)
                    )
                    break
            else:
                # A package written by MLX-Gen carries no processor folder.
                from transformers import Qwen2VLImageProcessor

                self._image_processor = Qwen2VLImageProcessor(**IMAGE_PROCESSOR_DEFAULTS)
        return self._image_processor

    # ------------------------------------------------------------------ encode

    def encode(self, prompt: str, keyframes: Sequence[Any] = ()) -> tuple[Any, Any]:
        """`hidden_states[50]` of the presentation and MiniMax-H3's modality tag of every row.

        The presentation is a `<Picture i>: ` label and a vision block per keyframe, then the prompt
        as written (no chat template, no special tokens), as in the reference pipeline.
        """
        import torch

        digest = hashlib.sha1(prompt.encode("utf-8"))
        for frame in keyframes:
            digest.update(str(frame.size).encode())
            digest.update(frame.tobytes())
        key = digest.hexdigest()
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]

        tokenizer = self.tokenizer
        token_ids: list[int] = []
        tags: list[int] = []
        vision_inputs: dict[str, Any] = {}
        text_tag, video_tag = 1, 0
        if keyframes:
            processor = self.image_processor
            vision = processor(images=list(keyframes), return_tensors="pt")
            grid = vision["image_grid_thw"]
            vision_inputs = {"pixel_values": vision["pixel_values"], "image_grid_thw": grid}
            merge = int(processor.merge_size) ** 2
            start, pad, end = (
                tokenizer.convert_tokens_to_ids(token)
                for token in ("<|vision_start|>", "<|image_pad|>", "<|vision_end|>")
            )
            for index in range(len(keyframes)):
                label = tokenizer(f"<Picture {index + 1}>: ", add_special_tokens=False)["input_ids"]
                block = [start] + [pad] * (int(grid[index].prod()) // merge) + [end]
                token_ids += label + block
                tags += [text_tag] * len(label) + [video_tag] * len(block)
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        if not prompt_ids:
            raise ValueError("MiniMax-H3 needs a non-empty prompt.")
        token_ids += prompt_ids
        tags += [text_tag] * len(prompt_ids)

        started = time.perf_counter()
        embeds = self._run(token_ids, vision_inputs)
        self.last_encode_seconds = time.perf_counter() - started
        result = (embeds, torch.tensor(tags, dtype=torch.long))
        self._cache[key] = result
        while len(self._cache) > self.kept_prompts:
            self._cache.popitem(last=False)
        return result

    def _skeleton(self) -> Any:
        from accelerate import init_empty_weights
        from transformers import Qwen3VLConfig, Qwen3VLModel

        raw = self.weights.config("text_encoder")
        raw = {
            k: v
            for k, v in raw.items()
            if k not in ("architectures", "model_type", "transformers_version")
        }
        config = Qwen3VLConfig(**raw)
        # The stack ends at the layer MiniMax-H3 reads: nothing after it is computed or loaded.
        config.text_config.num_hidden_layers = TEXT_ENCODER_LAYERS
        with init_empty_weights():
            model = Qwen3VLModel(config)
        return model.eval()

    def _key_of(self, packaged: bool) -> Callable[[str], str]:
        return (lambda path: path) if packaged else (lambda path: f"model.{path}")

    def _run(self, token_ids: list[int], vision_inputs: dict[str, Any]) -> Any:
        import torch

        from . import packed_weights as pw

        store = self.weights.store("text_encoder")
        store.require_unchanged()
        packaged = store.is_package
        key_of = self._key_of(packaged)
        device, dtype = self.device, self.dtype
        model = self._skeleton()
        pw.pack_linears(model, store, prefix="" if packaged else "model.")
        text = model.language_model
        moved = 0

        # Token embeddings stay on the CPU as views of the weight file: an encode reads a few rows.
        if not isinstance(text.embed_tokens, pw.PackedEmbedding):
            table = text.embed_tokens
            text.embed_tokens = pw.HostEmbedding(table.num_embeddings, table.embedding_dim)
        text.embed_tokens.output_dtype = dtype
        moved += pw.load_tensors(
            text.embed_tokens,
            store,
            "",
            "cpu",
            key_of=lambda p: key_of(f"language_model.embed_tokens.{p}"),
            mapped=True,
        )
        # The final norm is applied to a state nobody reads; any weight will do.
        text.norm.weight = torch.nn.Parameter(
            torch.ones(text.norm.weight.shape, dtype=dtype, device=device), requires_grad=False
        )
        pw.move_computed_buffers(model, device)

        if vision_inputs:
            moved += pw.load_tensors(
                model.visual,
                store,
                "",
                device,
                dtype=dtype,
                key_of=lambda p: key_of(f"visual.{p}"),
                transform=self._vision_transform if packaged else None,
            )

        captured: dict[str, Any] = {}

        def loader(index: int) -> Callable[..., None]:
            def pre(module: Any, args: Any, kwargs: Any) -> None:
                nonlocal moved
                moved += pw.load_tensors(
                    module,
                    store,
                    "",
                    device,
                    dtype=dtype,
                    key_of=lambda p: key_of(f"language_model.layers.{index}.{p}"),
                )

            return pre

        def unloader(index: int) -> Callable[..., None]:
            def post(module: Any, args: Any, kwargs: Any, output: Any) -> None:
                if index == TEXT_ENCODER_LAYERS - 1:
                    captured["hidden"] = output[0] if isinstance(output, (tuple, list)) else output
                pw.release_tensors(module)

            return post

        handles = []
        for index, layer in enumerate(text.layers):
            handles.append(layer.register_forward_pre_hook(loader(index), with_kwargs=True))
            handles.append(layer.register_forward_hook(unloader(index), with_kwargs=True))

        input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)
        kwargs: dict[str, Any] = {}
        if vision_inputs:
            image_token = int(model.config.image_token_id)
            kwargs["mm_token_type_ids"] = (input_ids == image_token).to(torch.long)
            kwargs["pixel_values"] = vision_inputs["pixel_values"].to(device, dtype)
            kwargs["image_grid_thw"] = vision_inputs["image_grid_thw"].to(device)
        else:
            kwargs["mm_token_type_ids"] = torch.zeros_like(input_ids)
        try:
            with torch.no_grad():
                model(
                    input_ids=input_ids,
                    attention_mask=torch.ones_like(input_ids),
                    use_cache=False,
                    **kwargs,
                )
        finally:
            for handle in handles:
                handle.remove()
        embeds = captured["hidden"].to(dtype).detach()
        self.last_encode_bytes = moved
        del model, text
        gc.collect()
        if torch.device(device).type == "cuda":
            torch.cuda.empty_cache()
        return embeds

    @staticmethod
    def _vision_transform(path: str, tensor: Any) -> Any:
        # A package stores the `Conv3d(3, hidden, (2, 16, 16))` patch kernel as a linear weight.
        if path == "patch_embed.proj.weight" and tensor.ndim == 2:
            return tensor.reshape(tensor.shape[0], 3, 2, 16, 16)
        return tensor


class H3Transformer:
    """The MiniMax-H3 transformer without its AdaLN projections, its blocks spread over devices."""

    TABLE_PARTS = 6
    MODALITIES = 3
    KEPT_SCHEDULES = 2

    def __init__(
        self,
        weights: H3Weights,
        devices: Sequence[Any],
        dtype: Any,
        *,
        adapters: Sequence[H3Adapter] = (),
        block_budget_bytes: Sequence[int] | None = None,
        host: str = "pinned",
        parallel: bool = False,
        table_cache: str | Path | None = None,
        log: Callable[[str], None] | None = None,
    ):
        import torch
        from accelerate import init_empty_weights
        from diffusers import MiniMaxH3Transformer3DModel

        from . import packed_weights as pw

        self.pw = pw
        self.weights = weights
        self.table_cache = Path(table_cache) if table_cache else None
        self.devices = [torch.device(device) for device in devices]
        self.dtype = dtype
        self.host = host
        self.log = log or (lambda message: None)
        self.store = weights.store("transformer")
        self.config = weights.config("transformer")
        with init_empty_weights():
            model = MiniMaxH3Transformer3DModel(**self.config)
        self.model = model.eval()
        self.hidden_size = int(self.config.get("hidden_size", 5376))
        self.patch_size = tuple(self.config.get("patch_size", (1, 2, 2)))
        self.in_channels = int(self.config.get("in_channels", 24))
        self.audio_in_channels = int(self.config.get("audio_in_channels", 32))

        # The projections are never part of the model: their output comes from the tables.
        self.projections: list[Any] = []
        self.tables: list[_ModulationTable] = []
        for block in model.transformer_blocks:
            self.projections.append(block.adaln_proj)
            table = _ModulationTable()
            self.tables.append(table)
            block.adaln_proj = _TableModule(table)
        pw.pack_linears(model, self.store)
        for block in (*model.transformer_blocks, *model.token_refiner.refiner_blocks):
            block.ff = _RowChunkedFeedForward(block.ff)

        self.adapters = list(adapters)
        self.adapter_reports: list[dict[str, Any]] = []
        self._deltas: dict[str, list[Any]] = {}
        self._schedules: OrderedDict[bytes, Any] = OrderedDict()
        self._refined: OrderedDict[int, Any] = OrderedDict()
        self._host_tensors: dict[int, list[tuple[Any, str, Any]]] = {}

        self.entry_device = self.devices[0]
        self.exit_device = self.devices[-1]
        self.parallel: Any = None  # the blocks on two devices at once (minimax_h3_parallel)
        self._load_fixed()
        self._read_adapters()
        if parallel:
            self._place_parallel(block_budget_bytes)
        else:
            self._place_blocks(block_budget_bytes)

    # ------------------------------------------------------------------ loading

    FP32_MODULES = ("proj_in", "audio_proj_in", "time_embedder", "proj_out", "audio_proj_out")

    def _dtype_of(self, path: str) -> Any:
        import torch

        return torch.float32 if path.split(".")[0] in self.FP32_MODULES else self.dtype

    def _load_fixed(self) -> None:
        """The small parts every step uses: input and output heads, timestep embedding, final norm."""
        pw, model = self.pw, self.model
        entry, exit_ = self.entry_device, self.exit_device
        for name in ("proj_in", "audio_proj_in", "time_embedder"):
            pw.load_tensors(
                getattr(model, name),
                self.store,
                f"{name}.",
                entry,
                dtype=lambda p, n=name: self._dtype_of(n),
            )
        pw.move_computed_buffers(model.rope, entry)
        for name in ("norm_out", "proj_out", "audio_proj_out"):
            pw.load_tensors(
                getattr(model, name),
                self.store,
                f"{name}.",
                exit_,
                dtype=lambda p, n=name: self._dtype_of(n),
            )

    def _block_bytes(self, index: int) -> int:
        prefix = f"transformer_blocks.{index}."
        return self.store.nbytes(
            key for key in self.store.keys() if key.startswith(prefix) and ".adaln_proj." not in key
        )

    def _place_blocks(self, budgets: Sequence[int] | None) -> None:
        """Blocks stay on a device while its budget lasts, in order; the rest visit one for a call."""
        blocks = self.model.transformer_blocks
        count = len(blocks)
        sizes = [
            self._block_bytes(index) + self._delta_bytes(f"transformer_blocks.{index}.")
            for index in range(count)
        ]
        if budgets is None:
            budgets = [10**18] * len(self.devices)
        # Consecutive blocks share a device, so the sequence crosses each device boundary once per
        # step, and every device takes an even share of the work.
        owner: list[int] = []
        share = [0] * len(self.devices)
        target = sum(sizes) / len(self.devices)
        position = 0
        for index in range(count):
            while position < len(self.devices) - 1 and share[position] >= target:
                position += 1
            owner.append(position)
            share[position] += sizes[index]
        remaining = [int(budget) for budget in budgets]
        for position in range(len(self.devices)):
            owned = [sizes[index] for index in range(count) if owner[index] == position]
            if owned and sum(owned) > remaining[position]:
                # Not all of them stay: the one that visits needs its room too.
                remaining[position] -= max(owned)
        self.block_device: list[Any] = []
        self.resident: list[bool] = []
        for index in range(count):
            position = owner[index]
            self.block_device.append(self.devices[position])
            fits = remaining[position] >= sizes[index]
            self.resident.append(fits)
            if fits:
                remaining[position] -= sizes[index]
        started = time.perf_counter()
        for index in range(count):
            self._load_block(index, resident=self.resident[index])
            if index % 8 == 7:
                self._forget_files()  # read once: the file cache is for the conditioner
        streamed = count - sum(self.resident)
        self.log(
            f"transformer: {count - streamed} blocks on {', '.join(str(d) for d in self.devices)}"
            + (
                f", {streamed} waiting in {self.host} memory"
                + (
                    f" ({self.pw.PageLocked.used_bytes / GIB:.1f} GiB page-locked)"
                    if self.host == "pinned"
                    else ""
                )
                if streamed
                else ""
            )
            + f" ({time.perf_counter() - started:.1f}s)"
        )

    def _place_parallel(self, budgets: Sequence[int] | None) -> None:
        """The blocks as runs of bytes (`minimax_h3_parallel`): on two devices each runs half of
        the rows and half of the heads of every block; on one, a block that does not stay arrives
        on a side stream while the block before it runs."""
        from . import minimax_h3_parallel as parallel

        blocks = self.model.transformer_blocks
        layouts = [
            parallel.block_layout(
                block, self.store, f"transformer_blocks.{index}.", self._deltas, self.dtype
            )
            for index, block in enumerate(blocks)
        ]
        attention = blocks[0].attn
        self.parallel = parallel.ParallelBlocks(
            self.devices,
            layouts,
            self.store,
            hidden_size=self.hidden_size,
            heads=int(attention.heads),
            head_dim=int(attention.head_dim),
            norm_eps=float(blocks[0].norm1.eps),
            head_norm_eps=float(attention.norm_q.eps),
            feed_forward_rows=FEED_FORWARD_ROWS,
            log=self.log,
        )
        self.exit_device = self.devices[-1]
        self.parallel.place(budgets if budgets is not None else [10**18] * len(self.devices))
        self.block_device = [self.devices[0]] * len(blocks)
        self._note_parallel_residents()

    def _note_parallel_residents(self) -> None:
        both = self.parallel.resident_on_both()
        self.resident = [index < both for index in range(len(self.model.transformer_blocks))]

    def _forget_files(self) -> None:
        """The blocks are on the devices or in page-locked memory and the tables are computed:
        nothing reads the transformer's files again, so the system's cache can keep the
        conditioner's instead. Not when a block still waits as a view of its file."""
        for tensors in self._host_tensors.values():
            if any(not self.pw.PageLocked.owns(tensor) for _, _, tensor in tensors):
                return
        self.store.forget_cached()

    def _block_skip(self, path: str) -> bool:
        return path.startswith("adaln_proj")

    def _load_block(self, index: int, *, resident: bool) -> None:
        pw = self.pw
        block = self.model.transformer_blocks[index]
        prefix = f"transformer_blocks.{index}."
        device = self.block_device[index]
        if resident:
            pw.load_tensors(
                block, self.store, prefix, device, dtype=self.dtype, skip=self._block_skip
            )
            self._host_tensors.pop(index, None)
        else:
            pw.load_tensors(
                block,
                self.store,
                prefix,
                "cpu",
                dtype=self.dtype,
                skip=self._block_skip,
                mapped=self.host == "mapped",
                pin=self.host == "pinned" and device.type == "cuda",
            )
            self._host_tensors[index] = [
                (
                    owner,
                    name,
                    owner._parameters[name] if name in owner._parameters else owner._buffers[name],
                )
                for path, owner, name in pw.tensor_slots(block)
                if not self._block_skip(path)
            ]
        self._attach_deltas(block, prefix, device)

    def _visit(self, index: int) -> None:
        device = self.block_device[index]
        for owner, name, tensor in self._host_tensors[index]:
            self.pw.assign_tensor(owner, name, tensor.to(device, non_blocking=True))

    def _leave(self, index: int) -> None:
        for owner, name, tensor in self._host_tensors[index]:
            self.pw.assign_tensor(owner, name, tensor)

    def make_room(self, device: Any, needed_bytes: int) -> int:
        """Turn resident blocks of `device` into visiting ones until `needed_bytes` are free.

        They stay visitors: the room was needed by something that stays (an autoencoder). Returns
        how many changed.
        """
        import torch

        device = torch.device(device)
        if device.type != "cuda":
            return 0
        if self.parallel is not None:
            changed = self.parallel.make_room(device, needed_bytes)
            self._note_parallel_residents()
            return changed
        changed = 0
        for index in reversed(range(len(self.resident))):
            torch.cuda.empty_cache()
            if torch.cuda.mem_get_info(device)[0] >= needed_bytes:
                break
            if self.resident[index] and self.block_device[index] == device:
                self.pw.release_tensors(self.model.transformer_blocks[index])
                self.resident[index] = False
                self._load_block(index, resident=False)
                changed += 1
        torch.cuda.empty_cache()
        return changed

    # ------------------------------------------------------------------ adapters

    ADAPTER_PREFIXES = ("", "transformer.", "diffusion_model.")

    def _read_adapters(self) -> None:
        """Read every adapter file into low-rank deltas keyed by the module path they train."""
        import torch

        from .packed_weights import LowRankDelta, TensorFile

        for adapter in self.adapters:
            file = TensorFile(adapter.path)
            keys = set(file.entries)
            if any(".attn.qkv_proj.lora_" in key and ".default.weight" in key for key in keys):
                raise CapabilityNotSupportedError(
                    "This MiniMax-H3 adapter keeps the raw checkpoint's per-head interleaved fused QKV "
                    "(DiffSynth-Studio layout). That order is not supported; re-export the adapter with "
                    "Diffusers module names.",
                    field="lora_adapters",
                )
            pairs: dict[str, dict[str, str]] = {}
            for key in keys:
                normal = key.replace(".default.", ".")
                for prefix in self.ADAPTER_PREFIXES:
                    if prefix and normal.startswith(prefix):
                        normal = normal[len(prefix) :]
                        break
                for suffix, slot in (
                    (".lora_A.weight", "down"),
                    (".lora_down.weight", "down"),
                    (".lora_B.weight", "up"),
                    (".lora_up.weight", "up"),
                    (".alpha", "alpha"),
                ):
                    if normal.endswith(suffix):
                        pairs.setdefault(normal[: -len(suffix)], {})[slot] = key
                        break
            file_alpha = file.metadata.get("alpha")
            matched, unmatched = 0, []
            known = self._adapter_targets()
            for path, slots in sorted(pairs.items()):
                if "down" not in slots or "up" not in slots or path not in known:
                    unmatched.append(path)
                    continue
                down = file.tensor(slots["down"]).to(torch.float32)
                up = file.tensor(slots["up"]).to(torch.float32)
                rank = down.shape[0]
                if "alpha" in slots:
                    alpha = float(file.tensor(slots["alpha"]).to(torch.float32).reshape(-1)[0])
                elif file_alpha is not None:
                    alpha = float(file_alpha)
                else:
                    alpha = float(rank)  # a file that states none runs at alpha == rank
                scale = adapter.scale * alpha / rank
                self._deltas.setdefault(path, []).append(
                    LowRankDelta(down.to(self.dtype).clone(), up.to(self.dtype).clone(), scale)
                )
                matched += 1
            file.close()
            self.adapter_reports.append(
                {
                    "path": adapter.path,
                    "scale": adapter.scale,
                    "matched_modules": matched,
                    "unmatched_modules": len(unmatched),
                    "first_unmatched": unmatched[:3],
                }
            )
            if matched == 0:
                raise ValueError(
                    f"{adapter.path!r} trains no MiniMax-H3 transformer module this runtime knows "
                    f"(first names: {unmatched[:3]})."
                )

    def _adapter_targets(self) -> set[str]:
        import torch

        from .packed_weights import PackedLinear

        targets = {
            path
            for path, module in self.model.named_modules()
            if isinstance(module, (PackedLinear, torch.nn.Linear))
        }
        targets |= {
            f"transformer_blocks.{index}.adaln_proj.linear"
            for index in range(len(self.projections))
        }
        return targets

    def _delta_bytes(self, prefix: str) -> int:
        return sum(
            (delta.down.numel() + delta.up.numel()) * delta.down.element_size()
            for path, deltas in self._deltas.items()
            if path.startswith(prefix) and ".adaln_proj." not in path
            for delta in deltas
        )

    def _attach_deltas(self, module: Any, prefix: str, device: Any) -> None:
        import torch

        from .packed_weights import LowRankDelta, PackedLinear

        for path, child in module.named_modules():
            deltas = self._deltas.get(f"{prefix}{path}")
            if not deltas:
                continue
            placed = [LowRankDelta(d.down.to(device), d.up.to(device), d.scale) for d in deltas]
            if isinstance(child, PackedLinear):
                child.deltas = placed
            elif isinstance(child, torch.nn.Linear):
                # A plain layer takes the adapter into its weight once.
                # A copy: a float32 weight may still be a read-only view of its file.
                weight = child.weight.data.to(torch.float32, copy=True)
                for delta in placed:
                    weight.addmm_(delta.up.to(weight), delta.down.to(weight), alpha=delta.scale)
                child.weight.data = weight.to(child.weight.dtype)

    @property
    def trains_projections(self) -> bool:
        return any(".adaln_proj." in path for path in self._deltas)

    # ------------------------------------------------------------------ per-schedule tables

    def timestep_embedding(self, timesteps: Any) -> Any:
        import torch

        model = self.model
        with torch.no_grad():
            projected = model.time_proj(timesteps.to(self.entry_device))
            return model.time_embedder(projected.to(torch.float32))

    def tables_for(self, step_timesteps: Sequence[Any]) -> Any:
        """The modulation of a whole schedule: per block, one CPU tensor holding every step's rows;
        the row range of each step; and the timestep embeddings.

        Kept for the schedules used last, and in `table_cache` (a folder) when one is given: a
        schedule seen before then costs a 0.2 GiB read instead of a pass over 13 to 24 GiB.
        """
        import numpy as np

        key = b"".join(
            len(values).to_bytes(4, "little") + values.tobytes()
            for values in (np.asarray(t.detach().cpu(), dtype=np.float32) for t in step_timesteps)
        )
        cached = self._schedules.pop(key, None)
        if cached is None:
            cached = self._read_cached_tables(key)
            if cached is None:
                cached = self._compute_tables(step_timesteps)
                self._write_cached_tables(key, cached)
            while len(self._schedules) >= self.KEPT_SCHEDULES:
                self._schedules.popitem(last=False)
        self._schedules[key] = cached
        return cached

    KEPT_TABLE_FILES = 6

    def _table_file(self, key: bytes) -> Path | None:
        """Where a schedule's tables are kept on disk: named by everything their values depend on."""
        if self.table_cache is None:
            return None
        digest = hashlib.sha1(key)
        digest.update(str(self.dtype).encode())
        paths = sorted({file.path for file in self.store.files}) + sorted(
            Path(adapter.path) for adapter in self.adapters
        )
        for path in paths:
            status = path.stat()
            digest.update(f"{path.name}:{status.st_size}:{status.st_mtime_ns};".encode())
        for adapter in self.adapters:
            digest.update(f"{adapter.scale!r};".encode())
        return self.table_cache / f"minimax-h3-tables-{digest.hexdigest()}.safetensors"

    def _read_cached_tables(self, key: bytes) -> Any:
        file = self._table_file(key)
        if file is None or not file.is_file():
            return None
        try:
            from safetensors import safe_open

            # Copies, so that the file is not held (Windows keeps a mapped file from being replaced).
            with safe_open(str(file), framework="pt") as handle:
                ranges = [tuple(pair) for pair in json.loads(handle.metadata()["ranges"])]
                per_block = [
                    handle.get_tensor(f"block.{index}").clone()
                    for index in range(len(self.projections))
                ]
                temb = handle.get_tensor("temb").clone()
        except Exception as error:  # an unreadable file is computed again and replaced
            self.log(f"modulation tables: {file.name} could not be read ({error}); computing them")
            return None
        self.log(f"modulation tables: read from {file.name}")
        return per_block, ranges, temb.to(self.entry_device)

    def _write_cached_tables(self, key: bytes, tables: Any) -> None:
        file = self._table_file(key)
        if file is None:
            return
        from safetensors.torch import save_file

        per_block, ranges, temb = tables
        state = {f"block.{index}": rows for index, rows in enumerate(per_block)}
        state["temb"] = temb.to("cpu")
        try:
            file.parent.mkdir(parents=True, exist_ok=True)
            partial = file.with_suffix(".partial")
            save_file(state, str(partial), metadata={"ranges": json.dumps(ranges)})
            partial.replace(file)
            kept = sorted(
                file.parent.glob("minimax-h3-tables-*.safetensors"), key=lambda f: f.stat().st_mtime
            )
            for old in kept[: -self.KEPT_TABLE_FILES]:
                old.unlink(missing_ok=True)
        except OSError as error:  # the cache is a convenience: the clip does not depend on it
            self.log(f"modulation tables: not kept on disk ({error})")

    def _compute_tables(self, step_timesteps: Sequence[Any]) -> Any:
        import torch
        from torch.nn import functional as F

        from .packed_weights import dequantize_weight, packed_bits

        pw, store = self.pw, self.store
        store.require_unchanged()
        started = time.perf_counter()
        # A group of projections takes about 3 GiB for a moment: the device with the most room.
        device = self.entry_device
        if device.type == "cuda":
            torch.cuda.empty_cache()
            device = max(
                (each for each in self.devices if each.type == "cuda"),
                key=lambda each: torch.cuda.mem_get_info(each)[0],
            )
        counts = [int(t.numel()) for t in step_timesteps]
        temb = self.timestep_embedding(
            torch.cat([t.reshape(-1) for t in step_timesteps])
        )  # (sum T, time_embed_dim)
        activated = F.silu(temb).to(device, self.dtype)
        per_block = []
        read = 0
        names = ("weight", "scales", "biases", "bias")
        count = len(self.projections)
        for first in range(0, count, pw.READ_THREADS):
            # A few projections are read at a time, on as many threads.
            group = list(range(first, min(first + pw.READ_THREADS, count)))
            keys = [
                f"transformer_blocks.{index}.adaln_proj.linear.{name}"
                for index in group
                for name in names
                if f"transformer_blocks.{index}.adaln_proj.linear.{name}" in store
            ]
            tensors = dict(zip(keys, pw.read_tensors(store, keys, device)))
            for index in group:
                path = f"transformer_blocks.{index}.adaln_proj.linear"
                bias = tensors[f"{path}.bias"].to(device, self.dtype)
                if store.is_packed(path):
                    packed = tensors[f"{path}.weight"].to(device)
                    scales = tensors[f"{path}.scales"].to(device)
                    biases = tensors[f"{path}.biases"].to(device)
                    bits = packed_bits(
                        packed.shape[-1], scales.shape[-1] * pw.GROUP_SIZE, words=False
                    )
                    weight = dequantize_weight(packed, scales, biases, bits, self.dtype)
                    read += packed.numel() + 2 * scales.numel() * scales.element_size()
                    del packed, scales, biases
                else:
                    weight = tensors[f"{path}.weight"].to(device, self.dtype)
                    read += weight.numel() * weight.element_size()
                for delta in self._deltas.get(path, ()):
                    weight.addmm_(delta.up.to(weight), delta.down.to(weight), alpha=delta.scale)
                rows = F.linear(activated, weight, bias).view(
                    -1, self.TABLE_PARTS * self.hidden_size
                )
                per_block.append(rows.to("cpu"))
                del weight, rows, bias
            del tensors
        ranges, start = [], 0
        for count in counts:
            ranges.append((start, start + count * self.MODALITIES))
            start += count * self.MODALITIES
        if device.type == "cuda":
            torch.cuda.empty_cache()
        self.log(
            f"modulation tables: {read / GIB:.1f} GiB of projections read in {time.perf_counter() - started:.1f}s"
        )
        self._forget_files()
        return per_block, ranges, temb.detach()

    # ------------------------------------------------------------------ forward

    def refine_text(self, prompt_embeds: Any) -> Any:
        """The text rows as the blocks read them. They do not depend on the step, so they are computed once."""
        import torch

        pw, model = self.pw, self.model
        key = id(prompt_embeds)
        if key in self._refined:
            return self._refined[key][1]
        device = self.entry_device
        parts = (
            ("context_embedder", model.context_embedder),
            ("token_refiner", model.token_refiner),
        )
        with torch.no_grad():
            for name, module in parts:
                pw.load_tensors(module, self.store, f"{name}.", device, dtype=self.dtype)
                self._attach_deltas(module, f"{name}.", device)
            embedder = model.context_embedder
            embedder_dtype = getattr(embedder, "compute_dtype", None) or embedder.weight.dtype
            text = model.token_refiner(embedder(prompt_embeds.to(device, embedder_dtype)))
            for _, module in parts:
                pw.release_tensors(module)
        if device.type == "cuda":
            torch.cuda.empty_cache()
        self._refined[key] = (prompt_embeds, text)  # keeps the key's object alive
        while len(self._refined) > 2:
            self._refined.popitem(last=False)
        return text

    def forward(
        self,
        video_rows: Any,
        audio_rows: Any,
        text_rows: Any,
        timestep_indices: Any,
        layout: dict[str, Any],
        step: int,
        tables: Any,
    ) -> tuple[Any, Any]:
        """One evaluation: the video and audio velocities of the packed sequence."""
        import torch

        model = self.model
        per_block, ranges, temb_all = tables
        entry, exit_ = self.entry_device, self.exit_device
        position_ids = layout["position_ids"].to(entry)
        token_tags = layout["token_tags"].to(entry)
        video_indices = layout["video_indices"].to(entry)
        audio_indices = layout["audio_indices"].to(entry)
        text_indices = layout["text_indices"].to(entry)
        timestep_indices = timestep_indices.to(entry)
        sequence_length = position_ids.shape[0]
        begin, end = ranges[step]

        with torch.no_grad(), attention_kernels(entry):
            rotary = model.rope(position_ids)
            video_embeds = model.proj_in(video_rows.to(entry, torch.float32))
            audio_embeds = model.audio_proj_in(audio_rows.to(entry, torch.float32))
            hidden = text_rows.new_zeros((text_rows.shape[0], sequence_length, text_rows.shape[-1]))
            hidden = hidden.index_copy(1, text_indices, text_rows)
            hidden = hidden.index_copy(1, video_indices, video_embeds.to(text_rows.dtype))
            hidden = hidden.index_copy(1, audio_indices, audio_embeds.to(text_rows.dtype))
            del video_embeds, audio_embeds
            adaln_indices = timestep_indices * self.MODALITIES + token_tags

            aux: dict[Any, tuple[Any, Any]] = {entry: (adaln_indices, rotary)}
            if self.parallel is not None:
                step_tables = torch.stack([rows[begin:end] for rows in per_block])
                hidden = self.parallel.run(hidden, step_tables, adaln_indices, rotary)
            for index, block in enumerate(
                model.transformer_blocks if self.parallel is None else ()
            ):
                device = self.block_device[index]
                if hidden.device != device:
                    hidden = hidden.to(device)
                if device not in aux:
                    aux[device] = (adaln_indices.to(device), tuple(r.to(device) for r in rotary))
                indices, rope = aux[device]
                rows = per_block[index][begin:end].to(device, non_blocking=True)
                self.tables[index].tables = rows.chunk(self.TABLE_PARTS, dim=-1)
                streamed = not self.resident[index]
                if streamed:
                    self._visit(index)
                try:
                    hidden = block(hidden, None, indices, rope)
                finally:
                    self.tables[index].tables = None
                    if streamed:
                        self._leave(index)

            if hidden.device != exit_:
                hidden = hidden.to(exit_)
            temb = temb_all[begin // self.MODALITIES : end // self.MODALITIES].to(exit_)
            hidden = model.norm_out(hidden, temb, timestep_indices.to(exit_)).to(torch.float32)
            video = model.proj_out(hidden).index_select(1, video_indices.to(exit_))
            audio = model.audio_proj_out(hidden).index_select(1, audio_indices.to(exit_))
        return video, audio

    def release(self) -> None:
        import torch

        if self.parallel is not None:
            self.parallel.release()
            self.parallel = None
        self.pw.release_tensors(self.model)
        self._host_tensors.clear()
        self.pw.PageLocked.trim()
        self._schedules.clear()
        self._refined.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def attention_kernels(device: Any) -> Any:
    """Prefer cuDNN's attention on CUDA: at MiniMax-H3's sequence lengths it runs about 2.4 times as
    fast as PyTorch's memory-efficient kernel (which the Windows builds pick first) in less memory,
    with the same error against a float64 reference."""
    import contextlib

    import torch

    if torch.device(device).type != "cuda":
        return contextlib.nullcontext()
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        order = [
            SDPBackend.CUDNN_ATTENTION,
            SDPBackend.FLASH_ATTENTION,
            SDPBackend.EFFICIENT_ATTENTION,
            SDPBackend.MATH,
        ]
        return sdpa_kernel(order, set_priority=True)
    except (ImportError, TypeError):  # a PyTorch without kernel priorities keeps its own order
        return contextlib.nullcontext()


def exact_float32_convolutions(device: Any) -> Any:
    """Exact convolutions for the audio autoencoder, on the devices that need telling.

    cuDNN runs float32 convolutions in TF32 unless told otherwise, and the decoder's seven
    alias-free upsampling stages amplify that rounding: measured on the released weights, the
    decode is 1e-3 away from the float32 result with TF32 and 2.5e-6 without, for 35 ms more.
    On an ARM processor, oneDNN's JIT in torch 2.16.0 miscompiles the autoencoder's long
    depthwise 1-D convolutions ("illegal immediate parameter (range error)"), so oneDNN is off
    there and the convolutions run on the native path they ran on through torch 2.15.
    """
    import contextlib
    import platform

    import torch

    kind = torch.device(device).type
    if kind == "cuda":
        return torch.backends.cudnn.flags(enabled=True, allow_tf32=False)
    if kind == "cpu" and platform.machine().lower() in ("arm64", "aarch64"):
        return torch.backends.mkldnn.flags(enabled=False)
    return contextlib.nullcontext()


# Tiles per call of the decoder. A tile costs 154 ms of card time at any batch size and about
# 0.25 GiB of the card while it is in a batch; a call costs one of the two measured cards a fixed
# 40 ms to launch and the other nothing. The device that holds the decoder for good takes eight
# tiles per call; a device that borrows a copy for the decode has less room and takes four.
DECODE_TILE_BATCH = 8
HELPER_TILE_BATCH = 4
DECODE_BYTES_PER_TILE = int(0.25 * GIB)


def decode_on_devices(
    vae: Any,
    helpers: Sequence[Any],
    latents: Any,
    tile_batch: int | None = None,
    helper_batch: int | None = None,
    log: Callable[[str], None] | None = None,
) -> Any:
    """`vae.decode(latents)` with the tiles of a clip decoded several at a time, on several devices.

    The autoencoder decodes a clip of 17 frames as overlapping 256-pixel tiles, one tile per call
    of its decoder. The tiles of a clip have one shape and are independent, so they go through the
    decoder in batches, and `helpers` (copies of the decoder on other devices) take a share of
    each clip, each on a thread of its own: a call of the decoder returns when the device has
    finished the call before it, so one thread would let a device stand idle. A helper's output
    moves to `vae`'s device once per clip, from the calling thread. A helper that fails (out of
    memory) is dropped and its tiles are decoded by `vae`. The clips are cut and blended by `vae`
    itself; each tile is computed by the decoder's own operations.
    """
    import torch

    if not getattr(vae, "use_tiling", False) or latents.shape[0] != 1:
        return vae.decode(latents, return_dict=False)[0]
    own_batch = int(tile_batch or DECODE_TILE_BATCH)
    lent_batch = int(helper_batch or HELPER_TILE_BATCH)
    active = list(helpers)
    main = next(vae.post_quant_conv.parameters()).device
    ratio = vae.spatial_compression_ratio
    pool = None
    if active:
        from concurrent.futures import ThreadPoolExecutor

        pool = ThreadPoolExecutor(len(active), thread_name_prefix="abstractvision-decode")

    def run(model: Any, tiles: Any, batch: int) -> Any:
        parts = [
            model.decoder(model.post_quant_conv(tiles[start : start + batch]))
            for start in range(0, tiles.shape[0], batch)
        ]
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)

    def lend(model: Any, tiles: Any) -> Any:
        device = next(model.post_quant_conv.parameters()).device
        with torch.no_grad():  # a thread starts with gradients enabled
            return run(model, tiles.to(device), lent_batch)

    def decode_clip(z: Any) -> Any:
        # The tiles, laid out as `AutoencoderKLMiniMaxH3._decode_clip` lays them out.
        tops, heights, vertical = vae._split_tiles(
            z.shape[-2] * ratio, vae.tile_sample_min_height, vae.tile_sample_min_overlap_height
        )
        lefts, widths, horizontal = vae._split_tiles(
            z.shape[-1] * ratio, vae.tile_sample_min_width, vae.tile_sample_min_overlap_width
        )
        tiles = torch.cat(
            [
                z[
                    ...,
                    top // ratio : top // ratio + height // ratio,
                    left // ratio : left // ratio + width // ratio,
                ]
                for top, height in zip(tops, heights)
                for left, width in zip(lefts, widths)
            ],
            dim=0,
        )
        count = tiles.shape[0]
        share = -(-count // (1 + len(active)))
        bounds = [(start, min(count, start + share)) for start in range(0, count, share)]
        lent = [
            (pool.submit(lend, model, tiles[start:stop]), start, stop)
            for model, (start, stop) in zip(active, bounds[1:])
        ]
        outputs = [run(vae, tiles[bounds[0][0] : bounds[0][1]], own_batch)]
        for future, start, stop in lent:
            try:
                outputs.append(future.result().to(main))
            except torch.OutOfMemoryError:
                # The device that borrowed a decoder has no room for it after all: this device
                # decodes the rest alone.
                active.clear()
                if log is not None:
                    log(
                        "video decode: a second device ran out of memory; the decode goes on on one"
                    )
                outputs.append(run(vae, tiles[start:stop], own_batch))
        decoded = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)
        columns = len(lefts)
        rows = [
            [
                decoded[row * columns + column : row * columns + column + 1]
                for column in range(columns)
            ]
            for row in range(len(tops))
        ]
        return vae._stitch_tiles(rows, vertical, horizontal)

    vae._decode_clip = decode_clip
    try:
        return vae.decode(latents, return_dict=False)[0]
    finally:
        del vae._decode_clip
        if pool is not None:
            pool.shutdown(wait=True)


FEED_FORWARD_ROWS = 8192


def _RowChunkedFeedForward(feed_forward: Any) -> Any:
    """The same feed-forward, a few thousand rows at a time.

    Each row is computed independently, so the result is the same up to the rounding of a matrix
    product; the widened activation (28,672 channels) then costs memory for one chunk instead of
    the whole packed sequence, and the two weights are rebuilt once per call. The layers keep
    their names (`net.0.proj`, `net.2`).
    """
    import torch
    from torch.nn import functional as F

    from .packed_weights import PackedLinear

    class RowChunkedFeedForward(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = feed_forward.net

        @staticmethod
        def _weight(layer: Any, dtype: Any) -> tuple[Any, Any]:
            if isinstance(layer, PackedLinear):
                return layer.dense_weight(dtype), None if layer.bias is None else layer.bias.to(
                    dtype
                )
            return layer.weight, layer.bias

        def forward(self, hidden_states: Any) -> Any:
            rows = hidden_states.shape[1]
            widen, narrow = self.net[0].proj, self.net[2]
            if rows <= FEED_FORWARD_ROWS or len(self.net) != 3:
                return feed_forward(hidden_states)
            dtype = hidden_states.dtype
            widen_weight, widen_bias = self._weight(widen, dtype)
            narrow_weight, narrow_bias = self._weight(narrow, dtype)
            out = hidden_states.new_empty((*hidden_states.shape[:-1], narrow_weight.shape[0]))
            for start in range(0, rows, FEED_FORWARD_ROWS):
                piece = F.linear(
                    hidden_states[:, start : start + FEED_FORWARD_ROWS], widen_weight, widen_bias
                )
                value, gate = piece.chunk(2, dim=-1)
                out[:, start : start + FEED_FORWARD_ROWS] = F.linear(
                    value * F.silu(gate), narrow_weight, narrow_bias
                )
            return out

    return RowChunkedFeedForward()


def _TableModule(table: _ModulationTable) -> Any:
    import torch

    class TableModule(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.table = table

        def forward(self, temb: Any) -> tuple[Any, ...]:
            return self.table(temb)

    return TableModule()


class H3Codecs:
    """The video and audio autoencoders, read at their first use, and their package layout."""

    VIDEO_ENCODER_PARTS = ("encoder", "quant_conv")
    VIDEO_DECODER_PARTS = ("decoder", "post_quant_conv")
    AUDIO_TRANSPOSED_PREFIX = "decoder.ups."

    def __init__(self, weights: H3Weights, dtype: Any):
        self.weights = weights
        self.dtype = dtype
        self.video: Any = None
        self.audio: Any = None
        self._video_parts: set[str] = set()
        self.video_device: Any = None
        self.audio_device: Any = None

    # ------------------------------------------------------------------ package layout

    @staticmethod
    def video_to_package(tensor: Any) -> Any:
        """torch `(out, in, kT, kH, kW)` kernels as the package's `(out, kT, kH, kW, in)`."""
        return tensor.permute(0, 2, 3, 4, 1) if tensor.ndim == 5 else tensor

    @staticmethod
    def video_from_package(path: str, tensor: Any) -> Any:
        # In the released memory layout, so that a convolution picks the algorithm it picks for
        # the released weights (`contiguous()` would keep channel-last strides on a 1x1x1 kernel).
        if tensor.ndim != 5:
            return tensor
        import torch

        return tensor.permute(0, 4, 1, 2, 3).clone(memory_format=torch.contiguous_format)

    @classmethod
    def audio_kernel_to_package(cls, key: str, tensor: Any) -> Any:
        """torch `Conv1d (out, in, k)` and `ConvTranspose1d (in, out, k)` kernels as `(out, k, in)`."""
        if tensor.ndim != 3 or not key.endswith(".weight") or "filter" in key:
            return tensor
        return (
            tensor.permute(1, 2, 0)
            if key.startswith(cls.AUDIO_TRANSPOSED_PREFIX)
            else tensor.permute(0, 2, 1)
        )

    @classmethod
    def audio_kernel_from_package(cls, key: str, tensor: Any) -> Any:
        if tensor.ndim != 3 or not key.endswith(".weight") or "filter" in key:
            return tensor
        return (
            tensor.permute(2, 0, 1)
            if key.startswith(cls.AUDIO_TRANSPOSED_PREFIX)
            else tensor.permute(0, 2, 1)
        )

    @classmethod
    def audio_to_package(cls, state: dict[str, Any]) -> dict[str, Any]:
        """Fold `weight_g` / `weight_v` pairs into plain kernels and move the kernels to the package layout."""
        import torch

        out: dict[str, Any] = {}
        for key, value in state.items():
            if key.endswith(".weight_g"):
                continue
            if key.endswith(".weight_v"):
                base = key[: -len(".weight_v")]
                direction = value.to(torch.float32)
                norm = (
                    direction.pow(2).sum(dim=tuple(range(1, direction.ndim)), keepdim=True).sqrt()
                )
                value = (state[f"{base}.weight_g"].to(torch.float32) * direction / norm).to(
                    value.dtype
                )
                key = f"{base}.weight"
            out[key] = cls.audio_kernel_to_package(key, value)
        return out

    @classmethod
    def audio_from_package(cls, path: str, store: Any) -> Any:
        """The tensor a module of the audio autoencoder expects at `path`, from a package."""
        import torch

        for suffix in (".weight_g", ".weight_v"):
            if path.endswith(suffix):
                key = f"{path[: -len(suffix)]}.weight"
                weight = cls.audio_kernel_from_package(key, store.get(key))
                if suffix == ".weight_v":
                    return weight
                # A folded kernel is its own direction; its magnitude is the norm the fold divided by.
                direction = weight.to(torch.float32)
                return (
                    direction.pow(2).sum(dim=tuple(range(1, direction.ndim)), keepdim=True).sqrt()
                )
        return cls.audio_kernel_from_package(path, store.get(path))

    # ------------------------------------------------------------------ loading

    def _video_skeleton(self) -> Any:
        from accelerate import init_empty_weights
        from diffusers import AutoencoderKLMiniMaxH3

        with init_empty_weights():
            model = AutoencoderKLMiniMaxH3(**self.weights.config("vae"))
        return model.eval()

    def video_geometry(self) -> dict[str, Any]:
        if self.video is None:
            self.video = self._video_skeleton()
        vae = self.video
        return {
            "spatial_ratio": int(vae.spatial_compression_ratio),
            "latent_channels": int(vae.config.latent_channels),
            "frames_per_chunk": int(vae.config.clip_length),
            "latents_per_chunk": int(vae.tokens_chunk_size),
        }

    def video_part_bytes(self, part: str) -> int:
        """What `part` (`encoder` or `decoder`) costs in memory at the dtype it runs at."""
        import torch

        store = self.weights.store("vae")
        prefixes = self.VIDEO_ENCODER_PARTS if part == "encoder" else self.VIDEO_DECODER_PARTS
        element = torch.empty((), dtype=self.dtype).element_size()
        total = 0
        for key in store.keys():
            if key.startswith(prefixes):
                count = 1
                for side in store.shape(key):
                    count *= side
                total += count * element
        return total

    def load_video(self, parts: Sequence[str], device: Any) -> Any:
        """The video autoencoder with `parts` (`encoder` and/or `decoder`) in memory on `device`."""
        import torch

        from . import packed_weights as pw

        if self.video is None:
            self.video = self._video_skeleton()
        device = torch.device(device)
        if self.video_device is not None and self.video_device != device:
            self.release_video()
        wanted = set(parts) - self._video_parts
        if wanted:
            store = self.weights.store("vae")
            store.require_unchanged()
            prefixes = tuple(
                name
                for part in wanted
                for name in (
                    self.VIDEO_ENCODER_PARTS if part == "encoder" else self.VIDEO_DECODER_PARTS
                )
            )
            pw.load_tensors(
                self.video,
                store,
                "",
                device,
                dtype=self.dtype,
                transform=self.video_from_package if store.is_package else None,
                skip=lambda path: not path.startswith(prefixes),
            )
            pw.move_computed_buffers(self.video, device)
            self._video_parts |= wanted
            self.video_device = device
            store.forget_cached()  # read once; the room in the system's cache is for the conditioner
        return self.video

    def helper_decoder(self, device: Any) -> Any:
        """A second video decoder on `device`, its tensors copied from the loaded one.

        The tiles of a decode are independent work, so a device that has room for the decoder for
        the length of a decode takes a share of them (`decode_on_devices`)."""
        from . import packed_weights as pw

        helper = self._video_skeleton()
        slots = {path: (owner, name) for path, owner, name in pw.tensor_slots(helper)}
        for path, owner, name in pw.tensor_slots(self.video):
            if not path.startswith(self.VIDEO_DECODER_PARTS):
                continue
            held = owner._parameters[name] if name in owner._parameters else owner._buffers[name]
            target, target_name = slots[path]
            pw.assign_tensor(target, target_name, held.detach().to(device, non_blocking=True))
        pw.move_computed_buffers(helper, device)
        return helper

    def release_video(self, parts: Sequence[str] | None = None) -> None:
        """Drop `parts` of the video autoencoder (`encoder`, `decoder`), or all of it."""
        import torch

        from . import packed_weights as pw

        dropped = self._video_parts if parts is None else self._video_parts & set(parts)
        if self.video is not None:
            for part in dropped:
                names = self.VIDEO_ENCODER_PARTS if part == "encoder" else self.VIDEO_DECODER_PARTS
                for name in names:
                    pw.release_tensors(getattr(self.video, name))
        self._video_parts = self._video_parts - dropped
        if not self._video_parts:
            self.video_device = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def load_audio(self, device: Any) -> Any:
        import torch
        from accelerate import init_empty_weights
        from diffusers import AutoencoderKLMiniMaxH3Audio

        from . import packed_weights as pw

        device = torch.device(device)
        if self.audio is not None and self.audio_device == device:
            return self.audio
        store = self.weights.store("audio_vae")
        store.require_unchanged()
        with init_empty_weights():
            model = AutoencoderKLMiniMaxH3Audio(**self.weights.config("audio_vae"))
        # The reference decodes audio in float32; bfloat16 leaves audible noise.
        if store.is_package:
            for path, owner, name in pw.tensor_slots(model):
                pw.assign_tensor(
                    owner, name, self.audio_from_package(path, store).to(device, torch.float32)
                )
        else:
            pw.load_tensors(model, store, "", device, dtype=torch.float32)
        pw.move_computed_buffers(model, device)
        self.audio = model.eval()
        self.audio_device = device
        return self.audio

    def release(self) -> None:
        import torch

        self.release_video()
        self.audio = None
        self.audio_device = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


class MiniMaxH3TorchPipeline:
    """Text or keyframes to a 24 fps clip with a 32 kHz stereo soundtrack."""

    MEMORY_MODES = ("default", "low", "lowest")
    # What a step needs on a device beside its blocks. Measured on two 16 GB cards with the 8-bit
    # layout: 2.35 GiB at 19,584 packed rows (960x544, 124 frames) and 4.29 GiB at 37,910 rows
    # (1344x768), a line of 114 KB per row; the fixed part adds room for the allocator's slack.
    # Filling a card to the brim costs more than it saves: with 0.2 GiB to spare the first step
    # took twice its time (Windows moves allocations in and out of dedicated memory), while a
    # block that visits instead of staying adds about 1% to a step.
    WORKING_BYTES_FIXED = int(2.5 * GIB)
    WORKING_BYTES_PER_ROW = 116_000
    # Beside the autoencoders' weights on the last device: at 1344x768 a step there peaked 0.3 GiB
    # from the limit without it.
    CODEC_SLACK_BYTES = int(1.0 * GIB)
    # With every block on both devices, a device works on half of the rows and half of the heads
    # and holds two copies of the hidden state.
    PARALLEL_WORKING_BYTES_FIXED = int(3.3 * GIB)
    PARALLEL_WORKING_BYTES_PER_ROW = 116_000
    PLACEMENTS = ("auto", "parallel", "sequence")
    # Rows a placement is made for beyond the request's: another prompt or a first frame adds a
    # few hundred rows, and placing the blocks again costs half a minute.
    PLACEMENT_SPARE_ROWS = 2048
    PIXEL_MEAN = (0.485, 0.456, 0.406)
    PIXEL_STD = (0.229, 0.224, 0.225)
    KEYFRAME_NOISE_LEVEL = 0.999  # a visual anchor is held just short of clean
    KEYFRAME_ENCODE_SEED = 42
    TEXT_TAG, VIDEO_TAG, AUDIO_TAG = 1, 0, 2
    AUDIO_CHANNELS = 2

    @staticmethod
    def handles(source: Any) -> bool:
        """A folder is MiniMax-H3 by what it holds, whatever its name; an id with no folder yet by its name."""
        text = str(source or "").strip()
        if not text:
            return False
        folder = Path(text).expanduser()
        if folder.is_dir():
            return is_h3_folder(folder)
        return text.lower() in H3_MODEL_NAMES

    @staticmethod
    def require_runtime() -> None:
        _require_torch_stack()

    def __init__(
        self,
        root: str | Path,
        *,
        schedule: str = "minimax-h3",
        devices: Sequence[Any] | None = None,
        adapters: Sequence[H3Adapter] | None = None,
        memory_mode: str = "default",
        placement: str = "auto",
        dtype: Any = None,
        table_cache: str | Path | None = None,
        log: Callable[[str], None] | None = None,
    ):
        _require_torch_stack()
        import torch

        if schedule not in H3_SCHEDULES:
            raise ValueError(
                f"unknown MiniMax-H3 schedule {schedule!r}; expected one of {sorted(H3_SCHEDULES)}"
            )
        if memory_mode not in self.MEMORY_MODES:
            raise ValueError(f"memory_mode must be one of {self.MEMORY_MODES}, got {memory_mode!r}")
        if placement not in self.PLACEMENTS:
            raise ValueError(f"placement must be one of {self.PLACEMENTS}, got {placement!r}")
        self.schedule = H3_SCHEDULES[schedule]
        self.memory_mode = memory_mode
        self.placement = placement
        self.table_cache = table_cache
        self.log = log or (lambda message: None)
        self.weights = H3Weights(root)
        if devices is None:
            count = torch.cuda.device_count() if torch.cuda.is_available() else 0
            devices = [f"cuda:{index}" for index in range(count)] or ["cpu"]
        self.devices = [torch.device(device) for device in devices]
        self.on_cuda = all(device.type == "cuda" for device in self.devices)
        if self.on_cuda:
            torch.cuda.init()  # the memory counters of a device exist once CUDA is initialized
        self.dtype = dtype or (torch.bfloat16 if self.on_cuda else torch.float32)
        self.adapters = list(adapters or [])
        self.conditioner = H3Conditioner(self.weights, self.devices[0], self.dtype)
        self.codecs = H3Codecs(self.weights, self.dtype)
        self.transformer: H3Transformer | None = None
        self._planned_rows = 0
        self.peaks: dict[str, int] = {}
        config = self.weights.config("transformer")
        self.patch_size = tuple(config.get("patch_size", (1, 2, 2)))
        self.latent_channels = int(config.get("in_channels", 24))
        self.audio_latent_channels = int(config.get("audio_in_channels", 32))

    # ------------------------------------------------------------------ planning

    def plan(
        self,
        width: int | None = None,
        height: int | None = None,
        num_frames: int | None = None,
        steps: int | None = None,
        video_shift: float | None = None,
        audio_shift: float | None = None,
        keyframe: Any = None,
    ) -> H3Plan:
        from diffusers.modular_pipelines.minimax_h3.modular_pipeline import (
            MINIMAX_H3_FPS,
            align_num_frames,
            audio_latent_num_frames,
            resolve_canvas_size,
            video_latent_num_frames,
        )

        schedule = self.schedule
        geometry = self.codecs.video_geometry()
        # A canvas survives the autoencoder's compression and is a whole number of patches wide.
        multiple = geometry["spatial_ratio"] * self.patch_size[2]
        if (width is None) != (height is None):
            raise ValueError("width and height must be given together, or neither of them.")
        if width is None:
            if keyframe is not None:
                height, width = resolve_canvas_size(
                    keyframe.width,
                    keyframe.height,
                    multiple,
                    schedule.canvas_short_edge,
                    schedule.canvas_max_pixels,
                )
            else:
                width, height = schedule.width, schedule.height
        width, height = int(width), int(height)
        if width % multiple or height % multiple or width <= 0 or height <= 0:
            raise CapabilityNotSupportedError(
                f"MiniMax-H3 width and height must be positive multiples of {multiple}, got {width}x{height}.",
                field="width",
            )
        if not 0.25 <= width / height <= 4.0:
            raise CapabilityNotSupportedError(
                f"MiniMax-H3 aspect ratio must lie within 1:4 and 4:1, got {width}x{height}.",
                field="width",
            )
        requested = 124 if num_frames is None else int(num_frames)
        if requested < 1:
            raise CapabilityNotSupportedError("num_frames must be positive.", field="num_frames")
        aligned = align_num_frames(
            requested, geometry["frames_per_chunk"], geometry["latents_per_chunk"]
        )
        duration = aligned / MINIMAX_H3_FPS
        if not 5.0 <= duration <= 15.0:
            raise CapabilityNotSupportedError(
                f"MiniMax-H3 generates 5 to 15 seconds at {MINIMAX_H3_FPS:g} fps, so num_frames (rounded up to "
                f"the next 17n+5) must lie in [124, 345], got {requested} (rounded to {aligned}).",
                field="num_frames",
            )
        steps = schedule.steps if steps is None else int(steps)
        if steps < 1:
            raise CapabilityNotSupportedError("steps must be at least 1.", field="steps")
        return H3Plan(
            width=width,
            height=height,
            num_frames=aligned,
            requested_frames=requested,
            num_latent_frames=video_latent_num_frames(
                aligned, geometry["frames_per_chunk"], geometry["latents_per_chunk"]
            ),
            latent_height=height // geometry["spatial_ratio"],
            latent_width=width // geometry["spatial_ratio"],
            num_audio_latents=audio_latent_num_frames(aligned),
            steps=steps,
            video_shift=float(video_shift if video_shift is not None else schedule.video_shift),
            audio_shift=float(audio_shift if audio_shift is not None else schedule.audio_shift),
            fps=float(MINIMAX_H3_FPS),
        )

    # ------------------------------------------------------------------ loading

    def load_transformer(self, rows: int, helper_bytes: int = 0) -> H3Transformer:
        """Place the blocks for a request of `rows` packed rows (and again when a longer one comes).

        `helper_bytes` is what a device needs free between steps to decode a share of the video
        (`_helper_decode_bytes`): the devices that do not hold the decoder keep that much."""
        import torch

        if self.transformer is not None and rows <= self._planned_rows:
            return self.transformer
        if self.transformer is not None:
            self.transformer.release()
            self.transformer = None
        rows += self.PLACEMENT_SPARE_ROWS
        budgets = None
        host = "pinned"
        parallel = self.keeps_blocks_as_bytes()
        if self.on_cuda:
            if self.runs_blocks_in_parallel():
                working = (
                    self.PARALLEL_WORKING_BYTES_FIXED + self.PARALLEL_WORKING_BYTES_PER_ROW * rows
                )
            else:
                working = self.WORKING_BYTES_FIXED + self.WORKING_BYTES_PER_ROW * rows
            budgets = []
            for position, device in enumerate(self.devices):
                torch.cuda.empty_cache()
                room = working
                if position < len(self.devices) - 1 and self.runs_blocks_in_parallel():
                    room = max(working, helper_bytes)
                budgets.append(max(0, torch.cuda.mem_get_info(device)[0] - room))
            if self.memory_mode == "default":
                # The autoencoders stay loaded between clips, on the last device: their room is
                # kept from the start, so no block has to leave and come back around a decode.
                # A decode works in less memory than a step, so the step's working room covers it.
                budgets[-1] = max(0, budgets[-1] - self._codec_bytes() - self.CODEC_SLACK_BYTES)
        if self.memory_mode == "lowest":
            budgets = [0] * len(self.devices)
            host = "mapped"
        self.transformer = H3Transformer(
            self.weights,
            self.devices,
            self.dtype,
            adapters=self.adapters,
            block_budget_bytes=budgets,
            host=host,
            parallel=parallel,
            table_cache=self.table_cache,
            log=self.log,
        )
        self._planned_rows = rows
        return self.transformer

    def runs_blocks_in_parallel(self) -> bool:
        """Whether each block runs on two devices at once: two CUDA devices, and weights that wait
        in memory (`lowest` reads every block from its file for each call)."""
        able = self.on_cuda and len(self.devices) == 2 and self.memory_mode != "lowest"
        if self.placement == "parallel" and not able:
            raise ValueError(
                "placement='parallel' runs each block on two CUDA devices at once; it needs exactly "
                "two of them and a memory mode other than 'lowest'"
            )
        return able and self.placement != "sequence"

    def keeps_blocks_as_bytes(self) -> bool:
        """Whether the blocks are held as runs of bytes that reach a device on a side stream: the
        parallel placement, and one CUDA device with weights that wait in memory."""
        if self.runs_blocks_in_parallel():
            return True
        return (
            self.on_cuda
            and len(self.devices) == 1
            and self.memory_mode != "lowest"
            and self.placement != "sequence"
        )

    def _codec_bytes(self) -> int:
        """What the video decoder and the audio autoencoder hold while they are loaded."""
        if self.codecs.video_device is not None and self.codecs.audio_device is not None:
            return 0  # already loaded: the free memory the budgets start from no longer counts them
        audio = self.weights.store("audio_vae")
        return self.codecs.video_part_bytes("decoder") + audio.nbytes()

    # ------------------------------------------------------------------ generation

    def generate(
        self,
        prompt: str,
        *,
        soundscape: str | None = None,
        music: str | None = None,
        image: Any = None,
        last_image: Any = None,
        width: int | None = None,
        height: int | None = None,
        num_frames: int | None = None,
        steps: int | None = None,
        video_shift: float | None = None,
        audio_shift: float | None = None,
        seed: int | None = None,
        generate_audio: bool = True,
        progress: Callable[[str, int, int], None] | None = None,
        cancelled: Callable[[], bool] | None = None,
    ) -> H3Output:
        import numpy as np
        import torch
        from diffusers import MiniMaxH3Scheduler
        from diffusers.modular_pipelines.minimax_h3.before_denoise import (
            MiniMaxH3PrepareLayoutStep,
            MiniMaxH3SetTimestepsStep,
            patchify_video_latents,
        )
        from diffusers.utils.torch_utils import randn_tensor

        started = time.perf_counter()
        timings: dict[str, float] = {}
        notify = progress or (lambda phase, step, total: None)
        stop = cancelled or (lambda: False)
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("MiniMax-H3 needs a prompt (the integrated_multimodal_description).")
        full_prompt = compose_prompt(prompt, soundscape, music)
        given = [
            (anchor, frame)
            for anchor, frame in (("first", image), ("last", last_image))
            if frame is not None
        ]
        anchors = tuple(anchor for anchor, _ in given)
        sources = [frame.convert("RGB") for _, frame in given]
        plan = self.plan(
            width,
            height,
            num_frames,
            steps,
            video_shift,
            audio_shift,
            keyframe=sources[0] if sources else None,
        )
        keyframes = [
            self._fit_keyframe(frame, plan.width, plan.height, stretch=index == 0)
            for index, frame in enumerate(sources)
        ]
        task = "image_to_video" if keyframes else "text_to_video"
        if seed is None:
            seed = int(torch.randint(0, 2**31 - 1, (1,)).item())
        notify("start", 0, plan.steps)
        self._reset_peaks()

        # 1. Conditioning.
        mark = time.perf_counter()
        prompt_embeds, text_tags = self.conditioner.encode(full_prompt, keyframes)
        timings["encode_prompt"] = time.perf_counter() - mark

        # 2. The packed layout, [text | keyframe conditions | audio | video], and its rotary grid.
        entry = self.devices[0]
        patch = self.patch_size
        (
            position_ids,
            token_tags,
            video_indices,
            audio_indices,
            text_indices,
            num_condition_video_rows,
            num_condition_audio_rows,
        ) = MiniMaxH3PrepareLayoutStep.build_packed_sequence(
            text_tags,
            plan.num_latent_frames,
            plan.latent_height,
            plan.latent_width,
            plan.num_audio_latents,
            patch,
            self.AUDIO_CHANNELS,
            self.AUDIO_TAG,
            self.VIDEO_TAG,
            anchors,
        )
        layout = {
            "position_ids": position_ids.to(entry),
            "token_tags": token_tags.to(entry),
            "video_indices": video_indices.to(entry),
            "audio_indices": audio_indices.to(entry),
            "text_indices": text_indices.to(entry),
        }
        rows = int(position_ids.shape[0])

        # 3. Keyframe conditioning latents.
        condition_latents = []
        if keyframes:
            mark = time.perf_counter()
            device = self._codec_device(self.codecs.video_part_bytes("encoder") + int(2.0 * GIB))
            vae = self.codecs.load_video(("encoder",), device)
            for frame in keyframes:
                pixels = (
                    torch.from_numpy(np.array(frame)).to(device).permute(2, 0, 1)[None, :, None]
                )
                condition_latents.append(self._encode_condition(vae, pixels))
            self.codecs.release_video(("encoder",))  # 0.3 GiB, read again for the next keyframe
            timings["encode_keyframes"] = time.perf_counter() - mark

        # 4. Schedules and noise. The draw order is the reference's: conditions, video, audio.
        generator = torch.Generator().manual_seed(int(seed))
        video_scheduler = MiniMaxH3Scheduler(shift=plan.video_shift)
        audio_scheduler = MiniMaxH3Scheduler(shift=plan.audio_shift)
        # The scheduler's grid has one point more than the transformer is evaluated at.
        video_scheduler.set_timesteps(plan.steps + 1)
        audio_scheduler.set_timesteps(plan.steps + 1)
        timesteps, audio_timesteps = video_scheduler.timesteps, audio_scheduler.timesteps

        condition_rows = []
        for condition in condition_latents:
            noise = randn_tensor(condition.shape, generator=generator, dtype=torch.float32)
            noised = video_scheduler.scale_noise(
                condition, torch.tensor(self.KEYFRAME_NOISE_LEVEL), noise
            )
            condition_rows.append(patchify_video_latents(noised, patch))
        latents = randn_tensor(
            (
                1,
                self.latent_channels,
                plan.num_latent_frames,
                plan.latent_height,
                plan.latent_width,
            ),
            generator=generator,
            dtype=torch.float32,
        )
        video_rows = patchify_video_latents(latents, patch)
        if condition_rows:
            video_rows = torch.cat([*condition_rows, video_rows])
        audio_rows = randn_tensor(
            (plan.num_audio_latents * self.AUDIO_CHANNELS, self.audio_latent_channels),
            generator=generator,
            dtype=torch.float32,
        )
        del latents

        row_plan = [
            MiniMaxH3SetTimestepsStep.build_row_timesteps(
                video_indices,
                audio_indices,
                num_condition_video_rows,
                num_condition_audio_rows,
                int(text_indices.numel()),
                float(timestep),
                float(audio_timestep),
                max(float(timestep), self.KEYFRAME_NOISE_LEVEL),
                1.0,
            )
            for timestep, audio_timestep in zip(timesteps, audio_timesteps)
        ]

        # 5. The transformer: blocks placed for this sequence length, tables for this schedule.
        mark = time.perf_counter()
        transformer = self.load_transformer(
            rows, helper_bytes=self._helper_decode_bytes(self._decode_tiles(plan))
        )
        timings["load_transformer"] = time.perf_counter() - mark
        mark = time.perf_counter()
        tables = transformer.tables_for([unique for unique, _ in row_plan])
        text_rows = transformer.refine_text(prompt_embeds)
        timings["modulation_tables"] = time.perf_counter() - mark

        video_rows = video_rows.to(entry)
        audio_rows = audio_rows.to(entry)
        step_seconds = []
        for step, (timestep, audio_timestep) in enumerate(zip(timesteps, audio_timesteps)):
            if stop():
                raise RuntimeError("MiniMax-H3 generation was cancelled.")
            mark = time.perf_counter()
            video_pred, audio_pred = transformer.forward(
                video_rows[None],
                audio_rows[None],
                text_rows,
                row_plan[step][1],
                layout,
                step,
                tables,
            )
            video_rows[num_condition_video_rows:] = video_scheduler.step(
                video_pred[0, num_condition_video_rows:].float().to(entry),
                timestep,
                video_rows[num_condition_video_rows:],
                return_dict=False,
            )[0]
            audio_rows[num_condition_audio_rows:] = audio_scheduler.step(
                audio_pred[0, num_condition_audio_rows:].float().to(entry),
                audio_timestep,
                audio_rows[num_condition_audio_rows:],
                return_dict=False,
            )[0]
            del video_pred, audio_pred
            if self.on_cuda:
                for device in self.devices:
                    torch.cuda.synchronize(device)
            step_seconds.append(time.perf_counter() - mark)
            notify("denoise", step + 1, plan.steps)
        timings["denoise"] = sum(step_seconds)
        self._record_peaks("denoise")
        resident = int(sum(transformer.resident))
        streamed = len(transformer.resident) - resident
        placement = "sequence"
        per_device = [
            sum(
                1
                for index, device in enumerate(transformer.block_device)
                if device == each and transformer.resident[index]
            )
            for each in self.devices
        ]
        if transformer.parallel is not None:
            placement = "parallel" if len(transformer.devices) == 2 else "single"
            per_device = list(transformer.parallel.fit)
        adapter_reports = list(transformer.adapter_reports)

        # 6. Decode. The decoders take the device with the most room; blocks leave it if they must.
        notify("decode", plan.steps, plan.steps)
        released = self.memory_mode != "default"
        if released:
            transformer.release()
            self.transformer = None
            self._planned_rows = 0
        del transformer
        frames = self._decode_video(video_rows[num_condition_video_rows:], plan, timings)
        self._record_peaks("decode_video")
        audio = None
        sample_rate = 32000
        if generate_audio:
            mark = time.perf_counter()
            audio, sample_rate = self._decode_audio(audio_rows[num_condition_audio_rows:], plan)
            timings["decode_audio"] = time.perf_counter() - mark
            self._record_peaks("decode_audio")
        if released:
            self.codecs.release()
        notify("generated", plan.steps, plan.steps)

        metadata: dict[str, Any] = {
            "task": task,
            "schedule": self.schedule.key,
            "prompt": full_prompt,
            "seed": int(seed),
            "width": plan.width,
            "height": plan.height,
            "frames": plan.num_frames,
            "requested_frames": plan.requested_frames,
            "fps": plan.fps,
            "duration_seconds": round(plan.duration_seconds, 4),
            "steps": plan.steps,
            "video_shift": plan.video_shift,
            "audio_shift": plan.audio_shift,
            "packed_rows": rows,
            "text_tokens": int(text_indices.numel()),
            "generate_audio": bool(generate_audio),
            "audio_sample_rate": sample_rate,
            "memory_mode": self.memory_mode,
            "devices": [str(device) for device in self.devices],
            "weights_bits": {
                name: self.weights.stored_bits(name) for name in ("transformer", "text_encoder")
            },
            "transformer_placement": placement,
            "transformer_blocks_per_device": per_device,
            "transformer_blocks_resident": resident,
            "transformer_blocks_streamed": streamed,
            "transformer_released": released,
            "decode_devices": int(getattr(self, "_decode_devices", 1)),
            "modulation_tables": True,
            "adapters": adapter_reports,
            "timings_seconds": {name: round(value, 3) for name, value in timings.items()},
            "step_seconds": [round(value, 3) for value in step_seconds],
            "total_seconds": round(time.perf_counter() - started, 3),
            "peak_bytes": dict(self.peaks),
        }
        return H3Output(
            frames=frames, fps=plan.fps, audio=audio, sample_rate=sample_rate, metadata=metadata
        )

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _fit_keyframe(frame: Any, width: int, height: int, *, stretch: bool) -> Any:
        """The first keyframe is stretched onto the canvas, a following one cover-cropped, as in the reference."""
        from PIL import Image

        if frame.size == (width, height):
            return frame
        if stretch:
            return frame.resize((width, height), Image.Resampling.LANCZOS)
        scale = max(width / frame.size[0], height / frame.size[1])
        size = (max(width, round(frame.size[0] * scale)), max(height, round(frame.size[1] * scale)))
        left, top = max(0, (size[0] - width) // 2), max(0, (size[1] - height) // 2)
        return frame.resize(size, Image.Resampling.LANCZOS).crop(
            (left, top, left + width, top + height)
        )

    def _encode_condition(self, vae: Any, pixels: Any) -> Any:
        """Normalized conditioning latents of one keyframe, by the reference's recipe."""
        import torch
        from diffusers.modular_pipelines.minimax_h3.encoders import encode_vae_condition

        dtype = self.dtype

        class Typed:
            # The reference feeds float32 pixels; the autoencoder here may hold bfloat16 weights.
            config = vae.config

            @staticmethod
            def encode(x: Any, return_dict: bool = True) -> Any:
                return vae.encode(x.to(dtype), return_dict=return_dict)

        with torch.no_grad():
            return encode_vae_condition(
                Typed, pixels, self.PIXEL_MEAN, self.PIXEL_STD, self.KEYFRAME_ENCODE_SEED
            )

    def _codec_device(self, needed_bytes: int) -> Any:
        import torch

        if not self.on_cuda:
            return self.devices[0]
        # The last device is where room was kept for the autoencoders.
        device = self.devices[-1]
        loaded = {self.codecs.video_device, self.codecs.audio_device} - {None}
        if loaded:
            device = next(iter(loaded))
        torch.cuda.empty_cache()
        if self.transformer is not None and torch.cuda.mem_get_info(device)[0] < needed_bytes:
            changed = self.transformer.make_room(device, needed_bytes)
            if changed:
                self.log(
                    f"{changed} transformer blocks of {device} now visit, to make room for an autoencoder"
                )
        return device

    def _decode_video(self, rows: Any, plan: H3Plan, timings: dict[str, float]) -> list[Any]:
        import torch
        from PIL import Image

        mark = time.perf_counter()
        loaded = "decoder" in self.codecs._video_parts
        weights = 0 if loaded else self.codecs.video_part_bytes("decoder")
        device = self._codec_device(weights + int(3.0 * GIB))
        timings["make_room_for_decoder"] = time.perf_counter() - mark
        mark = time.perf_counter()
        vae = self.codecs.load_video(("decoder",), device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        timings["load_decoder"] = time.perf_counter() - mark
        mark = time.perf_counter()
        channels = self.latent_channels
        patch_t, patch_h, patch_w = self.patch_size
        # The inverse of the patchify: rows are frame-major, then row-major.
        latents = rows.reshape(
            -1,
            plan.num_latent_frames // patch_t,
            plan.latent_height // patch_h,
            plan.latent_width // patch_w,
            channels,
            patch_t,
            patch_h,
            patch_w,
        )
        latents = latents.permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(
            -1, channels, plan.num_latent_frames, plan.latent_height, plan.latent_width
        )
        mean = torch.tensor(vae.config.latents_mean, device=device).view(1, -1, 1, 1, 1)
        std = torch.tensor(vae.config.latents_std, device=device).view(1, -1, 1, 1, 1)
        latents = latents.to(device, torch.float32) * std + mean
        tiles = self._decode_tiles(plan)
        helpers = self._helper_decoders(device, tiles)
        self._decode_devices = 1 + len(helpers)

        def clear() -> None:
            helpers.clear()
            gc.collect()
            for each in self.devices:
                if each.type == "cuda":
                    torch.cuda.empty_cache()

        typed = latents.to(self.dtype)
        try:
            with torch.no_grad():
                try:
                    video = decode_on_devices(vae, helpers, typed, log=self.log)
                except torch.OutOfMemoryError:
                    # One tile at a time on one device is the autoencoder's own memory profile.
                    clear()
                    self._decode_devices = 1
                    self.log("video decode: out of memory; decoding one tile at a time")
                    video = decode_on_devices(vae, [], typed, tile_batch=1)
        finally:
            clear()
        pixel_mean = torch.tensor(self.PIXEL_MEAN, device=device).view(1, -1, 1, 1, 1)
        pixel_std = torch.tensor(self.PIXEL_STD, device=device).view(1, -1, 1, 1, 1)
        video = (video.float() * pixel_std + pixel_mean).clamp(0, 1)
        frames = (video[0].permute(1, 2, 3, 0) * 255.0).round().to(torch.uint8).cpu().numpy()
        del video, latents
        timings["decode_video"] = time.perf_counter() - mark
        return [Image.fromarray(frame) for frame in frames]

    # What a device keeps free beside the decoder's weights and its batch of tiles.
    HELPER_DECODE_SLACK_BYTES = int(2.0 * GIB)

    def _decode_tiles(self, plan: H3Plan) -> int:
        """How many tiles the video autoencoder cuts a clip of this canvas into."""
        self.codecs.video_geometry()
        vae = self.codecs.video
        if not getattr(vae, "use_tiling", False):
            return 1
        rows = vae._split_tiles(
            plan.height, vae.tile_sample_min_height, vae.tile_sample_min_overlap_height
        )[0]
        columns = vae._split_tiles(
            plan.width, vae.tile_sample_min_width, vae.tile_sample_min_overlap_width
        )[0]
        return len(rows) * len(columns)

    def _helper_decode_bytes(self, tiles: int) -> int:
        """What a device needs free to decode its share of the tiles with a decoder of its own."""
        if not self.on_cuda or len(self.devices) < 2:
            return 0
        share = min(-(-tiles // len(self.devices)), HELPER_TILE_BATCH)
        return (
            self.codecs.video_part_bytes("decoder")
            + share * DECODE_BYTES_PER_TILE
            + self.HELPER_DECODE_SLACK_BYTES
        )

    def _helper_decoders(self, device: Any, tiles: int) -> list[Any]:
        """Copies of the loaded video decoder on the other CUDA devices that have room for one for
        the length of a decode. Between steps a device's working room is free, and so are the
        buffers the parallel placement keeps for a step."""
        import torch

        if not self.on_cuda or len(self.devices) < 2:
            return []
        if self.transformer is not None and self.transformer.parallel is not None:
            self.transformer.parallel.suspend()
        needed = self._helper_decode_bytes(tiles)
        helpers = []
        for other in self.devices:
            if other == device:
                continue
            torch.cuda.empty_cache()
            if torch.cuda.mem_get_info(other)[0] < needed:
                continue
            try:
                helpers.append(self.codecs.helper_decoder(other))
                torch.cuda.synchronize(other)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
        return helpers

    def _decode_audio(self, rows: Any, plan: H3Plan) -> tuple[Any, int]:
        import torch

        weights = 0 if self.codecs.audio is not None else self.weights.store("audio_vae").nbytes()
        device = self._codec_device(weights + int(1.5 * GIB))
        vae = self.codecs.load_audio(device)
        latents = rows.reshape(self.AUDIO_CHANNELS, plan.num_audio_latents, rows.shape[-1]).permute(
            0, 2, 1
        )
        mean = torch.tensor(vae.config.latents_mean, device=device).view(1, -1, 1)
        std = torch.tensor(vae.config.latents_std, device=device).view(1, -1, 1)
        latents = latents.to(device, torch.float32) * std + mean
        with torch.no_grad(), exact_float32_convolutions(device):
            audio = vae.decode(latents, return_dict=False)[0]
        sample_rate = int(vae.config.sampling_rate)
        waveform = audio.float().permute(1, 0, 2)[0].cpu().numpy()  # (2, samples)
        samples = int(round(plan.duration_seconds * sample_rate))
        return waveform[:, :samples], sample_rate

    def _reset_peaks(self) -> None:
        import torch

        self.peaks = {}
        if self.on_cuda:
            for device in self.devices:
                torch.cuda.reset_peak_memory_stats(device)

    def _record_peaks(self, phase: str) -> None:
        import torch

        if self.on_cuda:
            for device in self.devices:
                self.peaks[f"{phase}:{device}"] = int(torch.cuda.max_memory_allocated(device))
                torch.cuda.reset_peak_memory_stats(device)

    def unload(self) -> None:
        if self.transformer is not None:
            self.transformer.release()
            self.transformer = None
        self._planned_rows = 0
        self.codecs.release()
        self.weights.close()
