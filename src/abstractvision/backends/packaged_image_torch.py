"""What the image pipelines on MLX-Gen packages share (FLUX.2 [klein], Z-Image, ...).

An image model of an MLX-Gen package is a text encoder that runs once per prompt, and a transformer
and an autoencoder that run for every image (a "denoiser"). This module places them on the cards,
keeps encoded prompts, and runs one image at a time per denoiser:

- with two or more visible cards (`device="cuda"`), the text encoder sits on another card than the
  first denoiser, so nothing moves between prompts;
- with one card, everything sits on it when it fits with room to work; else the text encoder is
  read onto the card for an encode and dropped after it (encoded prompts are kept);
- `generate_many` adds a second denoiser on another card when it fits there, and the two make one
  image each at the same time.

A model module subclasses `PackagedImagePipeline` with its networks, its prompt encoding and its
loop. Torch is imported inside methods: importing this module costs nothing.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..errors import CapabilityNotSupportedError, OptionalDependencyMissingError

GIB = 1 << 30
WORK_RESERVE = 2 * GIB  # free memory left on a card for activations and the cuDNN workspace
KEPT_PROMPTS = 8


class PackageFolder:
    """The folders of one package: tensor stores, opened when first read."""

    FILES: tuple[str, ...] = ()
    LABEL = "package"

    def __init__(self, root: Path):
        from . import packed_weights as pw

        self.root = Path(root)
        missing = [pattern for pattern in self.FILES if not any(self.root.glob(pattern))]
        if missing:
            raise FileNotFoundError(
                f"The {self.LABEL} package {self.root} is incomplete: no {', '.join(missing)}"
            )
        self._stores: dict[str, Any] = {}
        self._pw = pw

    def store(self, component: str) -> Any:
        if component not in self._stores:
            self._stores[component] = self._pw.TensorStore.open(self.root / component)
        return self._stores[component]

    def close(self) -> None:
        for store in self._stores.values():
            store.close()
        self._stores.clear()


class Denoiser:
    """One transformer and autoencoder on one device; one image at a time."""

    def __init__(self, device: Any, transformer: Any, vae: Any, vae_device: Any = None):
        self.device = device
        self.transformer = transformer
        self.vae = vae
        self.vae_device = device if vae_device is None else vae_device
        self.lock = threading.Lock()


def pack_modules(root: Any, store: Any, key_of: Any) -> list[str]:
    """Replace every `nn.Linear` / `nn.Embedding` the store holds packed by its packed module.

    `key_of` maps a tensor path of `root` to its key in the store; a module maps like its weight.
    """
    from torch import nn

    from . import packed_weights as pw

    replaced = []
    for path, module in list(root.named_modules()):
        if not path or not isinstance(module, (nn.Linear, nn.Embedding)):
            continue
        key = key_of(f"{path}.weight")[: -len(".weight")]
        if not store.is_packed(key):
            continue
        bits = store.bits_of(key)
        if bits not in pw.PACKED_BITS:
            raise ValueError(f"{key} is stored at {bits} bits, which this loader does not read")
        if isinstance(module, nn.Linear):
            packed = pw.PackedLinear(
                module.in_features, module.out_features, bits, bias=module.bias is not None
            )
        else:
            packed = pw.PackedEmbedding(module.num_embeddings, module.embedding_dim, bits)
        pw.replace_module(root, path, packed)
        replaced.append(path)
    return replaced


def to_device(tensor: Any, device: Any) -> Any:
    """`tensor` on `device`. Between two cards the copy goes through the host: the card-to-card
    copy makes one card's stream wait for the other's event, which this machine's Windows driver
    must not be asked to do."""
    import torch

    device = torch.device(device)
    source = tensor.device
    if source.type == "cuda" and device.type == "cuda" and source.index != device.index:
        tensor = tensor.cpu()
    return tensor.to(device)


def check_layout(
    model: Any,
    store: Any,
    key_of: Any = None,
    *,
    label: str,
    channel_last: bool = False,
    skip: Any = None,
    unread_ok: Any = None,
) -> None:
    """Refuse a package whose tensors are not the ones `model` reads, before anything loads.

    Every tensor the (packed) model reads must be stored with its shape (a packed layer by its
    per-group scales; a 4-D kernel channel-last when `channel_last`), and every stored tensor must
    be read, or allowed by `unread_ok(key)`. A package of another size or layout then fails here,
    naming what differs, instead of running wrong.
    """
    from . import packed_weights as pw

    key_of = key_of or (lambda path: path)
    stored = set(store.keys())
    read: set = set()
    problems: list = []
    for path, module in model.named_modules():
        if isinstance(module, (pw.PackedLinear, pw.PackedEmbedding)):
            key = key_of(f"{path}.weight")[: -len(".weight")]
            if isinstance(module, pw.PackedLinear):
                rows, inputs = module.out_features, module.in_features
            else:
                rows, inputs = module.num_embeddings, module.embedding_dim
            names = ["weight", "scales", "biases"]
            if isinstance(module, pw.PackedLinear) and module.has_bias:
                names.append("bias")
            for name in names:
                if f"{key}.{name}" not in stored:
                    problems.append(f"missing {key}.{name}")
            if f"{key}.scales" in stored and tuple(store.shape(f"{key}.scales")) != (
                rows,
                inputs // pw.GROUP_SIZE,
            ):
                problems.append(f"{key} is stored for another shape than ({rows}, {inputs})")
            read.update(f"{key}.{name}" for name in names)
    for path, owner, name in pw.tensor_slots(model):
        if isinstance(owner, (pw.PackedLinear, pw.PackedEmbedding)) or (skip and skip(path)):
            continue
        key = key_of(path)
        if key not in stored:
            problems.append(f"missing {key}")
            continue
        read.add(key)
        value = owner._parameters[name] if name in owner._parameters else owner._buffers[name]
        want = tuple(value.shape)
        have = tuple(store.shape(key))
        if channel_last and len(have) == 4:
            have = (have[0], have[3], have[1], have[2])
        if channel_last and len(have) == 5:
            have = (have[0], have[4], have[1], have[2], have[3])
        if have != want:
            problems.append(f"{key} is {have}, the model reads {want}")
    unread = sorted(k for k in stored - read if not (unread_ok and unread_ok(k)))
    if problems or unread:
        detail = problems[:4] + [f"unread {k}" for k in unread[:4]]
        raise ValueError(
            f"The {label} package's tensors are not the layout this pipeline reads "
            f"({len(problems)} mismatches, {len(unread)} unread tensors): {'; '.join(detail)}"
        )


def channels_first(path: str, tensor: Any) -> Any:
    """MLX keeps 2-D convolution kernels as (out, kh, kw, in); PyTorch as (out, in, kh, kw)."""
    return tensor.permute(0, 3, 1, 2).contiguous() if tensor.ndim == 4 else tensor


def build_qwen3_text_encoder(
    store: Any,
    device: Any,
    dtype: Any,
    *,
    layers: int,
    hidden_size: int,
    intermediate_size: int,
    heads: int = 32,
    kv_heads: int = 8,
    head_dim: int = 128,
    vocab_size: int = 151936,
    tied: bool = True,
) -> Any:
    """A Qwen3 decoder (`Qwen3Model`, no language-model head) with its first `layers` layers, from a
    package's `text_encoder` store (MLX-Gen keys: no `model.` prefix), on `device`."""
    from accelerate import init_empty_weights
    from transformers import Qwen3Config, Qwen3Model

    from . import packed_weights as pw

    config = Qwen3Config(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=layers,
        num_attention_heads=heads,
        num_key_value_heads=kv_heads,
        head_dim=head_dim,
        hidden_act="silu",
        max_position_embeddings=40960,
        rms_norm_eps=1e-6,
        rope_theta=1000000,
        attention_bias=False,
        tie_word_embeddings=tied,
        use_cache=False,
    )
    config._attn_implementation = "sdpa"
    with init_empty_weights():
        model = Qwen3Model(config)
    pack_modules(model, store, lambda path: path)

    def beyond(key: str) -> bool:
        # The layers past the last hidden state read, and the rotary table (computed here).
        parts = key.split(".")
        return key == "rotary_emb.inv_freq" or (
            parts[0] == "layers" and parts[1].isdigit() and int(parts[1]) >= layers
        )

    check_layout(model, store, label="Qwen3 text encoder", unread_ok=beyond)
    pw.load_tensors(model, store, "", device, dtype=dtype)
    pw.move_computed_buffers(model, device)
    for module in model.modules():
        if isinstance(module, pw.PackedEmbedding):
            module.output_dtype = dtype
    return model.eval()


def text_store_bytes(store: Any, layers: int) -> int:
    """Bytes of a Qwen3 text encoder's first `layers` layers, embeddings and final norm."""
    total = 0
    for key in store.keys():
        if key.startswith("layers."):
            if int(key.split(".")[1]) >= layers:
                continue
        elif not (key.startswith("embed_tokens.") or key.startswith("norm.")):
            continue
        total += store.nbytes((key,))
    return total


class PackagedImagePipeline:
    supports_sequential_offload = False
    reference_image_limit = 1
    LABEL = "model"
    PACKAGE: type[PackageFolder] = PackageFolder
    RUNTIME_CLASSES: tuple[tuple[str, str], ...] = ()
    RUNTIME_HINT = "pip install -U diffusers transformers"

    def __init__(self, package: Any, *, dtype: Any = None):
        import torch

        self.package = package
        self.compute_dtype = dtype or torch.bfloat16
        self.tokenizer = self._load_tokenizer(package.root)
        self.denoisers: list[Denoiser] = []
        self.text_encoder: Any = None
        self.text_device: Any = None
        self.text_resident = True
        self._offload = False
        self._requested_device: Any = None
        self._execution_device = torch.device("cpu")
        self._prompts: OrderedDict[tuple, Any] = OrderedDict()
        self._placed_prompts: OrderedDict[tuple, Any] = OrderedDict()
        self._guard = threading.Lock()
        self._text_lock = threading.Lock()
        self.timings: dict[str, Any] = {}

    # ------------------------------------------------------------------ for a model to provide

    def text_bytes(self) -> int:
        raise NotImplementedError

    def denoiser_bytes(self) -> int:
        raise NotImplementedError

    def activation_bytes(self) -> int:
        return 3 * GIB

    def vae_bytes(self) -> int:
        """The autoencoder's weights as placed (float32: twice what is stored at 16 bits)."""
        return self.package.store("vae").nbytes() * 2

    def decode_bytes(self) -> int:
        """Working room of a 1024x1024 decode (measured: about 3 GiB for the FLUX.2 autoencoder in
        float32, 4 GiB for SeedVR2's at 2048x2048)."""
        return 3 * GIB

    def _build_transformer(self, device: Any) -> Any:
        raise NotImplementedError

    def _build_vae(self, device: Any) -> Any:
        raise NotImplementedError

    def _build_text_encoder(self, device: Any) -> Any:
        raise NotImplementedError

    def _encode_text(self, encoder: Any, prompt: str) -> Any:
        """The prompt's embeddings, computed by `encoder` on `self.text_device`."""
        raise NotImplementedError

    def _generate(self, d: Denoiser, **kwargs: Any) -> Any:
        raise NotImplementedError

    # ------------------------------------------------------------------ construction

    @classmethod
    def require_runtime(cls) -> None:
        import importlib

        missing = []
        for module_name, class_name in cls.RUNTIME_CLASSES:
            try:
                ok = getattr(importlib.import_module(module_name), class_name, None) is not None
            except Exception:
                ok = False
            if not ok:
                missing.append(f"{module_name}.{class_name}")
        if missing:
            raise OptionalDependencyMissingError(
                f"{cls.LABEL} packages need classes this install lacks ({', '.join(missing)}). "
                f"Upgrade with: {cls.RUNTIME_HINT}"
            )

    @classmethod
    def from_pretrained(
        cls,
        source: Any,
        *,
        torch_dtype: Any = None,
        local_files_only: bool = True,
        cache_dir: Any = None,
        revision: str | None = None,
    ) -> Any:
        cls.require_runtime()
        import torch

        folder = Path(str(source)).expanduser()
        if not folder.is_dir():
            from huggingface_hub import snapshot_download

            folder = Path(
                snapshot_download(
                    str(source),
                    cache_dir=cache_dir,
                    revision=revision,
                    local_files_only=bool(local_files_only),
                )
            )
        return cls(cls.PACKAGE(folder), dtype=cls._model_dtype(torch, torch_dtype))

    @classmethod
    def _model_dtype(cls, torch: Any, dtype: Any) -> Any:
        if dtype is None:
            return torch.bfloat16
        if isinstance(dtype, str):
            dtype = getattr(torch, dtype.strip().lower().replace("torch.", ""), dtype)
        if dtype in (torch.bfloat16, torch.float32):
            return dtype
        raise CapabilityNotSupportedError(
            f"{cls.LABEL} runs in bfloat16 or float32, not {dtype}",
            field="torch_dtype",
            supported=("bfloat16", "float32"),
        )

    @staticmethod
    def _load_tokenizer(root: Path) -> Any:
        from transformers import AutoTokenizer

        return AutoTokenizer.from_pretrained(str(root / "tokenizer"))

    # ------------------------------------------------------------------ backend contract

    @property
    def transformer(self) -> Any:
        return self.denoisers[0].transformer if self.denoisers else None

    @property
    def vae(self) -> Any:
        return self.denoisers[0].vae if self.denoisers else None

    @property
    def main_device(self) -> Any:
        return self.denoisers[0].device if self.denoisers else None

    @property
    def components(self) -> dict:
        return {
            name: module
            for name, module in (
                ("text_encoder", self.text_encoder),
                ("transformer", self.transformer),
                ("vae", self.vae),
            )
            if module is not None
        }

    @property
    def dtype(self) -> Any:
        return self.compute_dtype

    @property
    def device(self) -> Any:
        return self._execution_device

    @property
    def adapters(self) -> tuple:
        return ()

    def apply_adapters(self, adapters: Sequence[Any]) -> None:
        self.check_adapters(adapters, snapshot=None)

    @classmethod
    def check_adapters(cls, adapters: Sequence[Any], *, snapshot: Path | None) -> None:
        if adapters:
            raise CapabilityNotSupportedError(
                f"LoRA adapters are not supported yet for {cls.LABEL} packages on this backend",
                field="lora_adapters",
                supported=(),
            )

    def to(self, device: Any = None, dtype: Any = None) -> Any:
        import torch

        if isinstance(device, torch.dtype):
            device, dtype = None, device
        if dtype is not None:
            dtype = self._model_dtype(torch, dtype)
            if dtype != self.compute_dtype and self.denoisers:
                self.release()
            self.compute_dtype = dtype
        if device is not None:
            self.place(device)
        return self

    def enable_model_cpu_offload(self, device: Any = None) -> None:
        # The text encoder is the network that waits: read onto the card for an encode, dropped
        # after it. The transformer and autoencoder stay (they run every step and every image).
        self.place(device or "cuda", text_resident=False)
        self._offload = True

    # ------------------------------------------------------------------ placement

    @staticmethod
    def _free(device: Any) -> int:
        import torch

        return int(torch.cuda.mem_get_info(device.index)[0])

    def plan(self, device: Any) -> tuple[Any, Any, bool]:
        """(text device, main device, text resident) for a device request."""
        import torch

        device = torch.device(device)
        if device.type != "cuda":
            return device, device, True
        if device.index is None and torch.cuda.device_count() == 1:
            device = torch.device("cuda", 0)
        main_bytes = self.denoiser_bytes()
        text_bytes = self.text_bytes()
        cards = (
            [device]
            if device.index is not None
            else [torch.device("cuda", index) for index in range(torch.cuda.device_count())]
        )
        main = cards[0]
        if len(cards) > 1:
            other = max(cards[1:], key=self._free)
            beside = text_bytes + (
                self.vae_bytes() + self.decode_bytes() if self.vae_beside_text else 0
            )
            if self._free(other) - WORK_RESERVE >= beside:
                return other, main, True
        if self._free(main) - WORK_RESERVE - self.activation_bytes() >= main_bytes + text_bytes:
            return main, main, True
        return main, main, False

    def place(self, device: Any, *, text_resident: bool | None = None) -> None:
        import time

        import torch

        with self._guard:
            text_device, main_device, resident = self.plan(device)
            if text_resident is not None:
                resident = resident and text_resident
            if self.denoisers and (text_device, main_device, resident) == (
                self.text_device,
                self.main_device,
                self.text_resident,
            ):
                return
            self._release_locked()
            start = time.perf_counter()
            self.text_device, self.text_resident = text_device, resident
            self._requested_device = torch.device(device)
            self._execution_device = main_device
            # With the text encoder on another card, the autoencoder joins it there: its decode,
            # the largest activation of an image, then never lands on the transformer's card.
            vae_device = text_device if self.vae_beside_text and resident else main_device
            self.denoisers = [self._build_denoiser(main_device, vae_device)]
            if resident:
                self.text_encoder = self._build_text_encoder(text_device)
            if main_device.type == "cuda":
                torch.cuda.synchronize(main_device)
            self.timings["load_s"] = time.perf_counter() - start

    def _build_denoiser(self, device: Any, vae_device: Any = None) -> Denoiser:
        vae_device = device if vae_device is None else vae_device
        return Denoiser(
            device, self._build_transformer(device), self._build_vae(vae_device), vae_device
        )

    def add_denoiser(self) -> bool:
        """A second transformer and autoencoder on another visible card, for two images at once.

        Only with `device="cuda"` (every visible card) and when that card keeps its working room
        after the copy. Returns whether there are now two.
        """
        import torch

        if len(self.denoisers) > 1:
            return True
        requested = self._requested_device
        if (
            not self.denoisers
            or requested is None
            or requested.type != "cuda"
            or requested.index is not None
            or torch.cuda.device_count() < 2
        ):
            return False
        main = self.main_device
        others = [
            torch.device("cuda", index)
            for index in range(torch.cuda.device_count())
            if index != main.index
        ]
        # The card that holds the text encoder first: the encoder serves both from there.
        others.sort(key=lambda card: (card != self.text_device, -self._free(card)))
        target = others[0]
        # What the card's allocator keeps cached from earlier decodes is room too.
        with torch.cuda.device(target):
            torch.cuda.empty_cache()
        if self._free(target) - WORK_RESERVE - self.activation_bytes() < self.denoiser_bytes():
            return False
        with self._guard:
            self.denoisers.append(self._build_denoiser(target))
        return True

    def drop_extra_denoisers(self) -> None:
        from . import packed_weights as pw

        with self._guard:
            for denoiser in self.denoisers[1:]:
                pw.release_tensors(denoiser.transformer)
                pw.release_tensors(denoiser.vae)
            del self.denoisers[1:]
        self._empty_cache()

    def release(self) -> None:
        # An image in progress holds its denoiser's lock: the weights are released after it, never
        # under a forward.
        with self._guard:
            held = [d.lock for d in self.denoisers]
            for lock in held:
                lock.acquire()
            try:
                self._release_locked()
            finally:
                for lock in held:
                    lock.release()

    def _release_locked(self) -> None:
        import gc

        from . import packed_weights as pw

        for denoiser in self.denoisers:
            pw.release_tensors(denoiser.transformer)
            pw.release_tensors(denoiser.vae)
        if self.text_encoder is not None:
            pw.release_tensors(self.text_encoder)
        self.denoisers = []
        self.text_encoder = None
        self._prompts.clear()
        self._placed_prompts.clear()
        gc.collect()
        self._empty_cache()
        pw.PageLocked.trim()  # unlock the page-locked slabs nothing uses any more

    @staticmethod
    def _empty_cache() -> None:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def unload(self) -> None:
        self.release()
        self.package.close()

    # ------------------------------------------------------------------ prompts

    def encoded(self, prompt: str) -> Any:
        """The prompt's embeddings on the text encoder's device; the last few are kept."""
        key = (prompt, str(self.compute_dtype))
        with self._text_lock:
            cached = self._prompts.get(key)
            if cached is not None:
                self._prompts.move_to_end(key)
                return cached
            encoder = self.text_encoder
            transient = encoder is None
            if transient:
                encoder = self._build_text_encoder(self.text_device)
            try:
                embeds = self._encode_text(encoder, prompt)
            finally:
                if transient:
                    from . import packed_weights as pw

                    pw.release_tensors(encoder)
                    del encoder
                    self._empty_cache()
            self._prompts[key] = embeds
            while len(self._prompts) > KEPT_PROMPTS:
                self._prompts.popitem(last=False)
            return embeds

    def encoded_on(self, prompt: str, device: Any) -> Any:
        """The prompt's embeddings on `device` (kept there too, beside the text encoder's copy)."""
        import torch

        device = torch.device(device)
        embeds = self.encoded(prompt)
        if embeds.device == device:
            return embeds
        key = (prompt, str(self.compute_dtype), str(device))
        with self._text_lock:
            cached = self._placed_prompts.get(key)
            if cached is None:
                cached = to_device(embeds, device)
                self._placed_prompts[key] = cached
                while len(self._placed_prompts) > KEPT_PROMPTS * 2:
                    self._placed_prompts.popitem(last=False)
            return cached

    # ------------------------------------------------------------------ generation

    # Classifier-free guidance with the unconditional pass on a second card: off by default, as
    # two images at once is (`parallel_images`); not measured on a base checkpoint yet.
    split_guidance = False
    vae_beside_text = True  # two cards: the autoencoder on the text encoder's card

    def guidance_partner(self, d: Denoiser) -> Denoiser | None:
        """The denoiser that runs the unconditional pass beside `d`, on another card, or None.

        Added when a second card has room for one (`add_denoiser`); taken only when no other
        image is using it, else the guidance runs on `d` after the conditional pass."""
        if not self.split_guidance or d is not self.denoisers[0]:
            return None
        if len(self.denoisers) < 2 and not self.add_denoiser():
            return None
        partner = self.denoisers[1]
        return partner if partner.lock.acquire(blocking=False) else None

    @staticmethod
    def settle_before_decode(d: Denoiser) -> None:
        """When the autoencoder shares the transformer's card, hand back the blocks the loop
        cached: the decode allocates other sizes, and both caches at once crowd the card."""
        import torch

        if d.vae_device == d.device and d.device.type == "cuda":
            with torch.cuda.device(d.device):
                torch.cuda.empty_cache()

    @staticmethod
    def beside(function: Any) -> Any:
        """Run `function()` on a thread now; the returned callable waits for its result."""
        box: dict[str, Any] = {}

        def run() -> None:
            try:
                box["value"] = function()
            except BaseException as error:  # noqa: BLE001 - raised in the caller
                box["error"] = error

        thread = threading.Thread(target=run, daemon=True)
        thread.start()

        def result() -> Any:
            thread.join()
            if "error" in box:
                raise box["error"]
            return box["value"]

        return result

    def _ensure_placed(self) -> None:
        if not self.denoisers:
            # After a release, the device the caller asked for (every card for "cuda"), not the
            # one card the first denoiser happened to run on.
            if self._requested_device is not None:
                self.place(self._requested_device)
            else:
                self.place(
                    self._execution_device if self._execution_device.type != "cpu" else "cuda"
                )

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
        callback_on_step_end: Any = None,
        image_strength: float | None = None,
    ) -> Any:
        # The parameters are spelled out: the backend reads them to pass progress callbacks.
        self._ensure_placed()
        kwargs = {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "image": image,
            "width": width,
            "height": height,
            "num_inference_steps": num_inference_steps,
            "guidance_scale": guidance_scale,
            "generator": generator,
            "latents": latents,
            "callback_on_step_end": callback_on_step_end,
        }
        if image_strength is not None:
            kwargs["image_strength"] = image_strength
        return self._generate(self.denoisers[0], **kwargs)

    # Two images at once (a copy of the denoiser on a second card) is off by default: measured on
    # two RTX 5070 Ti with FLUX.2 [klein] 4B 8-bit at 1024x1024, a batch of four took 11.0 s with
    # two copies against 11.4 s with one (the two threads share one Python interpreter, which
    # launches every kernel of both), and the second card peaked at 14.8 GiB.
    parallel_images = False

    def generate_many(self, calls: Sequence[dict], *, parallel: bool | None = None) -> list[Any]:
        """Several images, in order: one at a time on each denoiser, with a second denoiser added
        on another card when one fits (`parallel`)."""
        import queue

        self._ensure_placed()
        calls = list(calls)
        if parallel is None:
            parallel = self.parallel_images
        if parallel and len(calls) > 1:
            self.add_denoiser()
        if len(self.denoisers) < 2 or len(calls) < 2:
            return [self._generate(self.denoisers[0], **call) for call in calls]
        results: list[Any] = [None] * len(calls)
        work: queue.Queue = queue.Queue()
        for index, call in enumerate(calls):
            work.put((index, call))
        errors: list[BaseException] = []

        def worker(d: Denoiser) -> None:
            while not errors:
                try:
                    index, call = work.get_nowait()
                except queue.Empty:
                    return
                try:
                    results[index] = self._generate(d, **call)
                except BaseException as error:  # noqa: BLE001 - raised below, in the caller
                    errors.append(error)

        threads = [threading.Thread(target=worker, args=(d,), daemon=True) for d in self.denoisers]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        if errors:
            raise errors[0]
        return results

    @staticmethod
    def initial_noise(shape: tuple[int, ...], generator: Any, latents: Any) -> Any:
        """Float32 noise drawn on the CPU (a seed gives the same image on every card), or the
        caller's latents, checked against `shape`."""
        import torch

        if latents is not None:
            noise = torch.as_tensor(latents).to("cpu", torch.float32)
            if tuple(noise.shape) != tuple(shape):
                raise ValueError(f"latents have the shape {tuple(shape)}, got {tuple(noise.shape)}")
            return noise
        if generator is not None and generator.device.type != "cpu":
            generator = torch.Generator().manual_seed(generator.initial_seed())
        return torch.randn(shape, generator=generator, dtype=torch.float32)

    @staticmethod
    def _attention(device: Any) -> Any:
        from .minimax_h3_torch import attention_kernels

        return attention_kernels(device)
