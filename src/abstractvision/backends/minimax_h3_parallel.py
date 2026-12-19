"""The MiniMax-H3 transformer blocks on two devices at once.

One evaluation of the transformer is 50 blocks, one after another, over one packed sequence. Run on
one device after the other, two cards only take turns. Here every block runs on both: each device
keeps the whole hidden state and owns half of the rows and half of the attention heads.

  on device c, for one block
    A   its half of the q/k/v weights, then norm + q/k/v of its own rows
    B1  norm + q/k/v of the other device's rows; attention of its heads for the other device's
        rows, sent to that device
    B2  attention of its heads for its own rows
    C   its own rows: both halves of the heads joined, output projection, feed-forward; the new rows
        are written into its next hidden state and sent to the other device chunk by chunk

Per block and direction, 8,960 bytes per packed row cross between the devices (attention rows of
half of the heads, then hidden rows), through page-locked host memory in chunks: a download on a
stream of the source device, each chunk's upload on a stream of the destination device. The copies
run beside the matrix products and the attention, which stay on the devices' default streams.

Nothing waits on a device. A CUDA stream told to wait for an event of another stream is released
late under Windows (WDDM): the dependencies are therefore settled on the host. Each device's chain
of blocks and every transfer is a generator that yields what it needs next, a CUDA event or a flag
another generator sets, and one loop resumes a generator when that has happened; an event's state
asked from Python is exact. A piece of work is enqueued only when its inputs are on the device.

A block's tensors are one run of bytes. It stays on a device while there is room; otherwise it is
copied into one of two spare buffers of the device, on that buffer's own stream, while the device
computes the block before it: from page-locked host memory (one copy serves both devices) or from
the other device when the block stays there.

The arithmetic of a block is `MiniMaxH3TransformerBlock`'s with the pipeline's packed layers: every
row and every head is computed by the operations the one-device block uses, on one of the devices,
and the hidden state after the blocks is equal bit for bit.

One device runs through the same code with the whole of every block on it: what it gains is the way
a block that does not stay arrives, beside the computation instead of in its way.
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Callable, Sequence
from typing import Any

import torch
from torch.nn import functional as F

from . import packed_weights as pw

GIB = 1024**3
SPARE_BUFFERS = 2  # blocks a device can hold beside its resident ones: the one it runs, the next
STAGE_CHUNK_BYTES = 16 << 20
ALIGNMENT = 64
LINEARS = (
    ("to_q", "attn.to_q"),
    ("to_k", "attn.to_k"),
    ("to_v", "attn.to_v"),
    ("to_out", "attn.to_out.0"),
    ("ff_in", "ff.net.0.proj"),
    ("ff_out", "ff.net.2"),
)
NORMS = (
    ("norm1", "norm1"),
    ("norm2", "norm2"),
    ("norm_q", "attn.norm_q"),
    ("norm_k", "attn.norm_k"),
)
KINDS = ("attention", "hidden")


# --------------------------------------------------------------------------- a block's bytes


class _Linear:
    """Where the tensors of one linear layer sit in a block's bytes."""

    __slots__ = ("packed", "bits", "weight", "scales", "biases", "bias", "deltas")

    def __init__(self) -> None:
        self.packed = False
        self.bits = 0
        self.weight = ""
        self.scales = ""
        self.biases = ""
        self.bias = ""
        self.deltas: list[tuple[str, str, float]] = []


class BlockLayout:
    """The tensors of one transformer block as one run of bytes."""

    def __init__(self) -> None:
        self.entries: dict[str, tuple[int, int, torch.dtype, tuple[int, ...]]] = {}
        self.sources: dict[str, Any] = {}  # a key of the store, or a function returning the tensor
        self.linears: dict[str, _Linear] = {}
        self.nbytes = 0

    def add(self, name: str, dtype: torch.dtype, shape: Sequence[int], source: Any) -> str:
        shape = tuple(int(size) for size in shape)
        count = 1
        for size in shape:
            count *= size
        nbytes = count * torch.empty((), dtype=dtype).element_size()
        self.entries[name] = (self.nbytes, nbytes, dtype, shape)
        self.sources[name] = source
        self.nbytes += -(-nbytes // ALIGNMENT) * ALIGNMENT
        return name

    def views(self, blob: torch.Tensor) -> dict[str, torch.Tensor]:
        return {
            name: blob[offset : offset + nbytes].view(dtype).view(shape)
            for name, (offset, nbytes, dtype, shape) in self.entries.items()
        }


def block_layout(
    block: Any,
    store: pw.TensorStore,
    prefix: str,
    deltas: dict[str, list[pw.LowRankDelta]],
    dtype: torch.dtype,
) -> BlockLayout:
    """The layout of one block: its six linear layers (packed or plain, with their adapters) and
    its four norms. A plain layer takes its adapters into its weight, as the one-device block does."""
    layout = BlockLayout()
    for name, path in LINEARS:
        module = block.get_submodule(path)
        key = f"{prefix}{path}"
        found = deltas.get(key) or []
        linear = _Linear()
        if isinstance(module, pw.PackedLinear):
            linear.packed = True
            linear.bits = module.bits
            for part in ("weight", "scales", "biases"):
                stored_dtype, shape = store.layout(f"{key}.{part}")
                setattr(
                    linear,
                    part,
                    layout.add(f"{name}.{part}", stored_dtype, shape, f"{key}.{part}"),
                )
            for position, delta in enumerate(found):
                down = layout.add(
                    f"{name}.down{position}",
                    delta.down.dtype,
                    delta.down.shape,
                    lambda d=delta: d.down,
                )
                up = layout.add(
                    f"{name}.up{position}", delta.up.dtype, delta.up.shape, lambda d=delta: d.up
                )
                linear.deltas.append((down, up, float(delta.scale)))
        else:
            stored_dtype, shape = store.layout(f"{key}.weight")
            if found or stored_dtype != dtype:

                def merged(key: str = key, found: list[Any] = found) -> torch.Tensor:
                    weight = store.read(f"{key}.weight")
                    if found:
                        weight = weight.to(torch.float32)
                        for delta in found:
                            weight.addmm_(
                                delta.up.to(weight), delta.down.to(weight), alpha=delta.scale
                            )
                    return weight.to(dtype)

                source: Any = merged
            else:
                source = f"{key}.weight"
            linear.weight = layout.add(f"{name}.weight", dtype, shape, source)
        if getattr(module, "bias", None) is not None or getattr(module, "has_bias", False):
            stored_dtype, shape = store.layout(f"{key}.bias")
            linear.bias = layout.add(f"{name}.bias", stored_dtype, shape, f"{key}.bias")
        layout.linears[name] = linear
    for name, path in NORMS:
        stored_dtype, shape = store.layout(f"{prefix}{path}.weight")
        layout.add(name, stored_dtype, shape, f"{prefix}{path}.weight")
    return layout


def fill_block(layout: BlockLayout, store: pw.TensorStore, blob: torch.Tensor) -> None:
    """Read a block's tensors into `blob`, a CPU byte tensor: the stored ones on several threads."""
    whole = memoryview(blob.numpy())
    stored = []
    for name, (offset, nbytes, _, _) in layout.entries.items():
        source = layout.sources[name]
        if not nbytes:
            continue
        if isinstance(source, str):
            stored.append((source, offset, nbytes))
        else:
            tensor = source().contiguous()
            blob[offset : offset + nbytes].copy_(tensor.reshape(-1).view(torch.uint8))

    def one(job: tuple[str, int, int]) -> None:
        key, offset, nbytes = job
        store.fill(key, whole[offset : offset + nbytes])

    if len(stored) > 1 and pw.READ_THREADS > 1:
        list(pw._reader_pool().map(one, stored))
    else:
        for job in stored:
            one(job)


# --------------------------------------------------------------------------- the block's pieces


def dense(
    views: dict[str, torch.Tensor],
    linear: _Linear,
    dtype: torch.dtype,
    rows: slice | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """The weight (and bias) of a layer as `PackedLinear.dense_weight` rebuilds it; `rows` keeps
    some of its outputs."""
    if linear.packed:
        packed, scales, biases = (
            views[linear.weight],
            views[linear.scales],
            views[linear.biases],
        )
        if rows is not None:
            packed, scales, biases = packed[rows], scales[rows], biases[rows]
        weight = pw.dequantize_weight(packed, scales, biases, linear.bits, dtype)
        for down, up, scale in linear.deltas:
            raised = views[up] if rows is None else views[up][rows]
            weight.addmm_(raised.to(weight), views[down].to(weight), alpha=scale)
    else:
        weight = views[linear.weight] if rows is None else views[linear.weight][rows]
        weight = weight.to(dtype)
    bias = None
    if linear.bias:
        bias = (views[linear.bias] if rows is None else views[linear.bias][rows]).to(dtype)
    return weight, bias


def chunks_of(rows: int, limit: int) -> list[tuple[int, int]]:
    """`rows` in equal runs of at most `limit`."""
    count = max(1, -(-rows // max(1, limit)))
    size = -(-rows // count)
    return [(start, min(rows, start + size)) for start in range(0, rows, size)]


class _Flag:
    __slots__ = ("done",)

    def __init__(self) -> None:
        self.done = False


def _ready(need: Any) -> bool:
    if need is None:
        return True
    if isinstance(need, _Flag):
        return need.done
    return bool(need.query())  # a CUDA event; asking also hands pending commands to the driver


class _Card:
    """One device: its streams, its resident blocks and its spare block buffers."""

    def __init__(self, device: torch.device):
        self.device = device
        self.cuda = device.type == "cuda"
        self.blobs: dict[int, torch.Tensor] = {}
        self.views: dict[int, dict[str, torch.Tensor]] = {}
        self.spares: list[torch.Tensor] = []
        self.spare_views: dict[tuple[int, int], dict[str, torch.Tensor]] = {}
        self.compute: Any = None
        self.spare_streams: list[Any] = []
        self.sending: dict[str, Any] = {}
        self.receiving: dict[str, Any] = {}
        self.serving: Any = None
        if self.cuda:
            self.compute = torch.cuda.default_stream(device)
            self.sending = {kind: torch.cuda.Stream(device) for kind in KINDS}
            self.receiving = {kind: torch.cuda.Stream(device) for kind in KINDS}
            self.serving = torch.cuda.Stream(device)
            # PyTorch hands out the streams of a device from a pool of 32 and starts again at the
            # first: the streams of a card are taken once, not once per clip.
            self.spare_streams = [torch.cuda.Stream(device) for _ in range(SPARE_BUFFERS)]
        else:
            self.spare_streams = [None] * SPARE_BUFFERS

    def make_spares(self, nbytes: int) -> None:
        self.spares = [
            torch.empty(nbytes, dtype=torch.uint8, device=self.device) for _ in range(SPARE_BUFFERS)
        ]
        self.spare_views = {}

    def on(self, stream: Any) -> Any:
        return torch.cuda.stream(stream) if self.cuda else contextlib.nullcontext()

    def event(self, stream: Any) -> Any:
        """What has been enqueued on `stream` so far, as something to ask `query()` of."""
        if not self.cuda:
            return None
        event = torch.cuda.Event()
        event.record(stream)
        stream.query()  # hand the batch of commands to the driver now
        return event

    def streams(self) -> list[Any]:
        if not self.cuda:
            return []
        return [
            self.compute,
            *self.spare_streams,
            *self.sending.values(),
            *self.receiving.values(),
            self.serving,
        ]

    def synchronize(self) -> None:
        for stream in self.streams():
            stream.synchronize()


class ParallelBlocks:
    """The transformer's blocks on two devices, every block running on both at once.

    With one device it runs the whole of every block there; what it adds to the one-device path of
    the pipeline is the way a block that does not stay arrives: copied into a spare buffer on its
    own stream while the device computes the block before it, instead of in the block's way.
    """

    # Whether a block that stays on one device only is fetched from it by the other device even
    # when page-locked host memory has room for it.
    prefer_peer = False
    # Page-locked host memory serves a device faster than the other device does (12.7 against
    # 6.6 GiB/s, measured), which is worth about 1% of a step: blocks that stay on one device get
    # a host copy while the process has less than this fraction of the host memory locked.
    HOST_COPY_FRACTION = 0.25

    def __init__(
        self,
        devices: Sequence[Any],
        layouts: Sequence[BlockLayout],
        store: pw.TensorStore,
        *,
        hidden_size: int,
        heads: int,
        head_dim: int,
        norm_eps: float,
        head_norm_eps: float,
        feed_forward_rows: int,
        prefer_peer: bool | None = None,
        log: Callable[[str], None] | None = None,
    ):
        if len(devices) not in (1, 2):
            raise ValueError("blocks run on one device, or in parallel on exactly two")
        self.devices = [torch.device(device) for device in devices]
        self.cards = [_Card(device) for device in self.devices]
        self.layouts = list(layouts)
        self.store = store
        self.count = len(self.layouts)
        self.hidden_size = hidden_size
        self.heads = heads
        self.head_dim = head_dim
        self.norm_eps = norm_eps
        self.head_norm_eps = head_norm_eps
        self.dtype: torch.dtype | None = None
        self.feed_forward_rows = feed_forward_rows
        if prefer_peer is not None:
            self.prefer_peer = prefer_peer
        self.log = log or (lambda message: None)
        self.block_bytes = max(layout.nbytes for layout in self.layouts)
        first = heads // 2 * head_dim
        self.columns = [slice(0, first), slice(first, heads * head_dim)]
        self.widths = [first, heads * head_dim - first]
        self.host: dict[int, torch.Tensor] = {}
        self.host_locked: set[int] = set()
        self.fit = [0] * len(self.devices)
        self._pins: dict[Any, torch.Tensor | None] = {}
        self._rows = 0
        self._hidden: list[list[torch.Tensor]] = []
        self._sent: list[torch.Tensor] = []
        self._received: list[torch.Tensor] = []
        self._tasks: list[list[Any]] = []

    # ------------------------------------------------------------------ placement

    def place(self, budgets: Sequence[int]) -> None:
        """Read every block once and put it where it waits: on a device while the device's budget
        lasts (the first blocks, so that both devices hold the same ones where they can), and in
        host memory when a device has to be given it for a call."""
        started = time.perf_counter()
        size = self.block_bytes
        for card in self.cards:
            card.make_spares(size)
        self.fit = [
            max(0, min(self.count, (int(budget) - SPARE_BUFFERS * size) // size))
            for budget in budgets
        ]
        cuda = all(card.cuda for card in self.cards)
        staging: torch.Tensor | None = None
        # Where each block waits when it is not on every device. A block on no device needs host
        # memory: page-locked while the limit allows, else ordinary (a copy from it holds the
        # device's queue up, so those come last). A block on one device takes page-locked memory
        # while little is locked, and is fetched from that device otherwise.
        on_none = [index for index in range(self.count) if index >= max(self.fit)]
        on_one = [index for index in range(self.count) if min(self.fit) <= index < max(self.fit)]
        waiting: dict[int, torch.Tensor] = {}
        if cuda:
            for position, index in enumerate(on_none):
                piece = pw.PageLocked.allocate(size, expect=len(on_none) - position)
                if piece is None:
                    break
                waiting[index] = piece
                self.host_locked.add(index)
            if not self.prefer_peer:
                target = int(pw.physical_memory_bytes() * self.HOST_COPY_FRACTION)
                for position, index in enumerate(on_one):
                    piece = pw.PageLocked.allocate(
                        size, expect=len(on_one) - position, within=target
                    )
                    if piece is None:
                        break
                    waiting[index] = piece
                    self.host_locked.add(index)
        for index in on_none if cuda else on_none + ([] if self.prefer_peer else on_one):
            if index not in waiting:
                waiting[index] = torch.empty(size, dtype=torch.uint8)
        for index in range(self.count):
            on = [index < fit for fit in self.fit]
            blob = waiting.get(index)
            needs_host = blob is not None
            if blob is None:
                if staging is None:
                    staging = pw.PageLocked.allocate(size, expect=1) if cuda else None
                    if staging is None:
                        staging = torch.empty(size, dtype=torch.uint8)
                blob = staging
            fill_block(self.layouts[index], self.store, blob)
            for position, card in enumerate(self.cards):
                if on[position]:
                    kept = torch.empty(size, dtype=torch.uint8, device=card.device)
                    kept.copy_(blob, non_blocking=True)
                    card.blobs[index] = kept
                    card.views[index] = self.layouts[index].views(kept)
            if needs_host:
                self.host[index] = blob
            for card in self.cards:
                card.synchronize()  # the staging bytes are on the devices before they are replaced
            if index % 8 == 7:
                # Read once: the system's file cache is better spent on the conditioner, which is
                # read again for every new prompt.
                self.store.forget_cached()
        pw.PageLocked.free(staging)
        del staging, blob
        pw.PageLocked.trim()
        self.order = [
            [index for index in range(self.count) if index not in card.blobs] for card in self.cards
        ]
        self.rank = [{index: rank for rank, index in enumerate(order)} for order in self.order]
        unlocked = len(self.host) - len(self.host_locked)
        staying = ", ".join(
            f"{fit} stay on {device}" for fit, device in zip(self.fit, self.devices)
        )
        self.log(
            (
                "transformer: every block on both devices at once; "
                if len(self.cards) == 2
                else "transformer: "
            )
            + f"{staying}, {len(self.host)} wait in host "
            f"memory ({pw.PageLocked.used_bytes / GIB:.1f} GiB page-locked in all"
            + (f", {unlocked} blocks not page-locked" if unlocked else "")
            + f") ({time.perf_counter() - started:.1f}s)"
        )

    def resident_on_both(self) -> int:
        return min(self.fit)

    def make_room(self, device: Any, needed_bytes: int) -> int:
        """Give up resident blocks of `device`, last first, until `needed_bytes` are free there.
        A block the device gives up waits in host memory or on the other device from then on."""
        device = torch.device(device)
        position = self.devices.index(device)
        card = self.cards[position]
        elsewhere = self.cards[1 - position].blobs if len(self.cards) == 2 else {}
        if not card.cuda:
            return 0
        changed = 0
        for index in reversed(sorted(card.blobs)):
            torch.cuda.empty_cache()
            if torch.cuda.mem_get_info(device)[0] >= needed_bytes:
                break
            if index not in self.host and (index not in elsewhere or not self.prefer_peer):
                blob = pw.PageLocked.allocate(self.block_bytes)
                locked = blob is not None
                if blob is None:
                    blob = torch.empty(self.block_bytes, dtype=torch.uint8)
                blob.copy_(card.blobs[index])
                self.host[index] = blob
                if locked:
                    self.host_locked.add(index)
            del card.blobs[index], card.views[index]
            changed += 1
        if changed:
            self.fit[position] = len(card.blobs)
            self.order[position] = [index for index in range(self.count) if index not in card.blobs]
            self.rank[position] = {index: rank for rank, index in enumerate(self.order[position])}
        torch.cuda.empty_cache()
        return changed

    def suspend(self) -> None:
        """Give back what only a step needs (the hidden states and the spare block buffers); the
        next evaluation takes them again."""
        for card in self.cards:
            card.synchronize()
            card.spares = []
            card.spare_views = {}
        self._hidden, self._sent, self._received = [], [], []
        self._rows = 0
        for card in self.cards:
            if card.cuda:
                torch.cuda.empty_cache()

    def release(self) -> None:
        for card in self.cards:
            card.synchronize()
            card.blobs.clear()
            card.views.clear()
            card.spares = []
            card.spare_views = {}
        for held in (*self.host.values(), *self._pins.values()):
            pw.PageLocked.free(held)
        held = None  # a name that still refers to a piece keeps its slab locked through `trim`
        self.host.clear()
        self.host_locked.clear()
        self._pins.clear()
        self._tasks = []
        pw.PageLocked.trim()
        self._hidden, self._sent, self._received = [], [], []
        self._rows = 0

    # ------------------------------------------------------------------ buffers of a request

    def _prepare(self, rows: int, batch: int, dtype: torch.dtype) -> None:
        if batch != 1:
            raise ValueError("blocks run in parallel for one sequence at a time")
        if rows == self._rows and dtype == self.dtype:
            return
        self.dtype = dtype
        self._hidden, self._sent, self._received = [], [], []
        middle = rows // 2
        self.rows = [slice(0, middle), slice(middle, rows)]
        self.owned = [middle, rows - middle]
        for position, card in enumerate(self.cards):
            self._hidden.append(
                [
                    torch.empty((1, rows, self.hidden_size), dtype=self.dtype, device=card.device)
                    for _ in range(2)
                ]
            )
            # what this device's heads give the other device's rows, and what it is given for its own
            self._sent.append(
                torch.empty(
                    (1, self.owned[1 - position], self.widths[position]),
                    dtype=self.dtype,
                    device=card.device,
                )
            )
            self._received.append(
                torch.empty(
                    (1, self.owned[position], self.widths[1 - position]),
                    dtype=self.dtype,
                    device=card.device,
                )
            )
        self._rows = rows

    def _pin(self, key: Any, nbytes: int) -> torch.Tensor | None:
        """A page-locked buffer for one kind of transfer, or None when the limit is reached."""
        held = self._pins.get(key)
        if key in self._pins and (held is None or held.numel() >= nbytes):
            return held
        pw.PageLocked.free(held)
        self._pins[key] = pw.PageLocked.allocate(nbytes)
        return self._pins[key]

    # ------------------------------------------------------------------ transfers and weights

    def _spawn(self, generator: Any) -> None:
        try:
            self._tasks.append([generator, next(generator)])
        except StopIteration:
            pass

    def _send(
        self,
        source: int,
        kind: str,
        sent: torch.Tensor,
        received: torch.Tensor,
        after: Any,
        flag: _Flag | None,
        key: Any,
        previous: _Flag | None = None,
    ) -> Any:
        """A generator: `sent` (on device `source`) into `received` (on the other device), once
        `after` has happened; sets `flag` when the bytes are there, and those of the piece before
        it (`previous`) as well: pieces of different sizes do not arrive in the order they left."""
        here, there = self.cards[source], self.cards[1 - source]
        if not (here.cuda and there.cuda):
            received.copy_(sent)
            if previous is not None and not previous.done:
                yield previous
            if flag is not None:
                flag.done = True
            return
        out_stream, in_stream = here.sending[kind], there.receiving[kind]
        source_bytes = sent.reshape(-1).view(torch.uint8)
        target_bytes = received.reshape(-1).view(torch.uint8)
        count = source_bytes.numel()
        pin = self._pin(key, count)
        yield after
        if pin is None:  # no page-locked memory left: one copy from device to device
            with there.on(in_stream), here.on(out_stream):
                target_bytes.copy_(source_bytes, non_blocking=True)
            arrived = there.event(in_stream)
        else:
            downloads = []
            with here.on(out_stream):
                for offset in range(0, count, STAGE_CHUNK_BYTES):
                    # The buffer may be longer than these rows: it is kept from a longer sequence.
                    stop = min(count, offset + STAGE_CHUNK_BYTES)
                    pin[offset:stop].copy_(source_bytes[offset:stop], non_blocking=True)
                    event = torch.cuda.Event()
                    event.record(out_stream)
                    downloads.append(event)
                out_stream.query()
            arrived = None
            for event, offset in zip(downloads, range(0, count, STAGE_CHUNK_BYTES)):
                yield event
                stop = min(count, offset + STAGE_CHUNK_BYTES)
                with there.on(in_stream):
                    target_bytes[offset:stop].copy_(pin[offset:stop], non_blocking=True)
                    arrived = there.event(in_stream)
        yield arrived
        if previous is not None and not previous.done:
            yield previous
        if flag is not None:
            flag.done = True

    def _load(self, position: int, rank: int, after: Any, gate: _Flag | None = None) -> Any:
        """A generator: the visiting block of `rank` into its spare buffer of device `position`,
        once `after` (the buffer's last user being done) has happened and `gate` is set.

        The buffer comes free at a block boundary, which is when the last hidden rows of the block
        cross between the devices and the other device waits for them. A copy of 0.4 GiB started
        then shares the bus with those rows; `gate` (their arrival on this device) holds it back
        until they are through. It still ends long before its block is reached."""
        card = self.cards[position]
        other = self.cards[1 - position] if len(self.cards) == 2 else card
        index = self.order[position][rank]
        slot = rank % len(card.spares)
        if after is not None:
            yield after
        if gate is not None and not gate.done:
            yield gate
        spare = card.spares[slot]
        stream = card.spare_streams[slot]
        waiting = self.host.get(index)
        with card.on(stream):
            if waiting is not None:
                spare.copy_(waiting, non_blocking=True)
            else:
                with other.on(other.serving):
                    spare.copy_(other.blobs[index], non_blocking=True)
            done = card.event(stream)
        yield done
        self._loaded[position][index].done = True

    def _spare_views(self, position: int, index: int) -> dict[str, torch.Tensor]:
        card = self.cards[position]
        slot = self.rank[position][index] % len(card.spares)
        layout = self.layouts[index]
        key = (slot, id(layout))
        if key not in card.spare_views:
            card.spare_views[key] = layout.views(card.spares[slot])
        return card.spare_views[key]

    # ------------------------------------------------------------------ one device's chain of blocks

    def _norm(self, hidden: Any, weight: Any, scale: Any, shift: Any, indices: Any) -> Any:
        normed = F.rms_norm(hidden, (self.hidden_size,), weight.to(hidden.dtype), self.norm_eps)
        return normed * (1.0 + scale.index_select(0, indices)) + shift.index_select(0, indices)

    def _heads(self, projected: Any, weight: Any, cos: Any, sin: Any) -> Any:
        from diffusers.models.transformers.transformer_minimax_h3 import _apply_rotary_emb

        heads = projected.unflatten(-1, (-1, self.head_dim))
        heads = F.rms_norm(heads, (self.head_dim,), weight.to(heads.dtype), self.head_norm_eps)
        return _apply_rotary_emb(heads, cos, sin)

    def _attend(self, query: Any, key: Any, value: Any) -> Any:
        value = value.unflatten(-1, (-1, self.head_dim))
        out = F.scaled_dot_product_attention(
            query.permute(0, 2, 1, 3), key.permute(0, 2, 1, 3), value.permute(0, 2, 1, 3)
        )
        return out.permute(0, 2, 1, 3).flatten(2, 3).type_as(query)

    def _chain(self, position: int) -> Any:
        card = self.cards[position]
        own, peer = self.rows[position], self.rows[1 - position]
        indices, cos, sin = self._indices[position], self._cos[position], self._sin[position]
        columns = self.columns[position]
        first = position == 0
        spares = len(card.spares)
        dtype = self.dtype
        for index in range(self.count):
            # ---- A: what needs nothing from the other device
            views = card.views.get(index)
            if views is None:
                if not self._loaded[position][index].done:
                    yield self._loaded[position][index]
                views = self._spare_views(position, index)
            layout = self.layouts[index]
            lin = layout.linears
            shift1, scale1, gate1, shift2, scale2, gate2 = self._tables[position][index].chunk(
                6, dim=-1
            )
            source = self._hidden[position][index % 2]
            (wq, bq), (wk, bk), (wv, bv) = (
                dense(views, lin[name], dtype, columns) for name in ("to_q", "to_k", "to_v")
            )
            normed = self._norm(source[:, own], views["norm1"], scale1, shift1, indices[own])
            q_own = F.linear(normed, wq, bq)
            k_own = F.linear(normed, wk, bk)
            v_own = F.linear(normed, wv, bv)
            del normed
            q_own = self._heads(q_own, views["norm_q"], cos[own], sin[own])
            k_own = self._heads(k_own, views["norm_k"], cos[own], sin[own])
            if card.cuda:
                card.compute.query()
            if index and not self._hidden_arrived[position][index - 1].done:
                yield self._hidden_arrived[position][index - 1]
            # ---- B1: the other device's rows, and this device's heads for them
            normed = self._norm(source[:, peer], views["norm1"], scale1, shift1, indices[peer])
            q_peer = F.linear(normed, wq, bq)
            k_peer = F.linear(normed, wk, bk)
            v_peer = F.linear(normed, wv, bv)
            del normed, wq, wk, wv
            k_peer = self._heads(k_peer, views["norm_k"], cos[peer], sin[peer])
            key = torch.cat((k_own, k_peer) if first else (k_peer, k_own), dim=1)
            value = torch.cat((v_own, v_peer) if first else (v_peer, v_own), dim=1)
            del k_own, k_peer, v_own, v_peer
            q_peer = self._heads(q_peer, views["norm_q"], cos[peer], sin[peer])
            sent = self._sent[position]
            sent.copy_(self._attend(q_peer, key, value))
            del q_peer
            self._spawn(
                self._send(
                    position,
                    "attention",
                    sent,
                    self._received[1 - position],
                    card.event(card.compute),
                    self._attention_arrived[1 - position][index],
                    ("attention", position),
                )
            )
            # ---- B2: this device's heads for its own rows
            attended = self._attend(q_own, key, value)
            del q_own, key, value
            w_out, b_out = dense(views, lin["to_out"], dtype)
            if card.cuda:
                card.compute.query()
            if not self._attention_arrived[position][index].done:
                yield self._attention_arrived[position][index]
            # ---- C: the device's own rows through the output projection and the feed-forward
            received = self._received[position]
            attended = torch.cat((attended, received) if first else (received, attended), dim=-1)
            own_indices = indices[own]
            middle = source[:, own] + gate1.index_select(0, own_indices) * F.linear(
                attended, w_out, b_out
            )
            del attended, w_out, b_out
            normed = self._norm(middle, views["norm2"], scale2, shift2, own_indices)
            w_in, b_in = dense(views, lin["ff_in"], dtype)
            w_narrow, b_narrow = dense(views, lin["ff_out"], dtype)
            target = self._hidden[position][(index + 1) % 2][:, own]
            remote = self._hidden[1 - position][(index + 1) % 2][:, own]
            gate = gate2.index_select(0, own_indices)
            pieces = chunks_of(self.owned[position], self.feed_forward_rows)
            landed = [_Flag() for _ in pieces[:-1]]
            landed.append(self._hidden_arrived[1 - position][index])
            for piece, (start, stop) in enumerate(pieces):
                widened = F.linear(normed[:, start:stop], w_in, b_in)
                value_half, gate_half = widened.chunk(2, dim=-1)
                target[:, start:stop] = middle[:, start:stop] + gate[start:stop] * F.linear(
                    value_half * F.silu(gate_half), w_narrow, b_narrow
                )
                del widened, value_half, gate_half
                self._spawn(
                    self._send(
                        position,
                        "hidden",
                        target[:, start:stop],
                        remote[:, start:stop],
                        card.event(card.compute),
                        landed[piece],
                        ("hidden", position, index % 2, piece),
                        landed[piece - 1] if piece else None,
                    )
                )
            del normed, middle, w_in, w_narrow, gate
            if index not in card.views:
                following = self.rank[position][index] + spares
                if following < len(self.order[position]):
                    # The rows of this block that the other device sends are the last thing this
                    # device waits for at the boundary (none after the last block).
                    gate = self._hidden_arrived[position][index] if index < self.count - 1 else None
                    self._spawn(self._load(position, following, card.event(card.compute), gate))
        yield card.event(card.compute)

    def _chain_alone(self, hidden: Any) -> Any:
        """Every block on the one device: the operations of the pipeline's block, in its order."""
        card = self.cards[0]
        indices, cos, sin = self._indices[0], self._cos[0], self._sin[0]
        spares = len(card.spares)
        dtype = hidden.dtype
        for index in range(self.count):
            views = card.views.get(index)
            if views is None:
                if not self._loaded[0][index].done:
                    yield self._loaded[0][index]
                views = self._spare_views(0, index)
            lin = self.layouts[index].linears
            shift1, scale1, gate1, shift2, scale2, gate2 = self._tables[0][index].chunk(6, dim=-1)
            normed = self._norm(hidden, views["norm1"], scale1, shift1, indices)
            query = F.linear(normed, *dense(views, lin["to_q"], dtype))
            key = F.linear(normed, *dense(views, lin["to_k"], dtype))
            value = F.linear(normed, *dense(views, lin["to_v"], dtype))
            del normed
            query = self._heads(query, views["norm_q"], cos, sin)
            key = self._heads(key, views["norm_k"], cos, sin)
            attended = self._attend(query, key, value)
            del query, key, value
            hidden = hidden + gate1.index_select(0, indices) * F.linear(
                attended, *dense(views, lin["to_out"], dtype)
            )
            del attended
            normed = self._norm(hidden, views["norm2"], scale2, shift2, indices)
            w_in, b_in = dense(views, lin["ff_in"], dtype)
            w_narrow, b_narrow = dense(views, lin["ff_out"], dtype)
            widened_rows = torch.empty_like(hidden)
            # The pipeline's feed-forward: runs of `feed_forward_rows` rows.
            for start in range(0, hidden.shape[1], self.feed_forward_rows):
                stop = start + self.feed_forward_rows
                widened = F.linear(normed[:, start:stop], w_in, b_in)
                value_half, gate_half = widened.chunk(2, dim=-1)
                widened_rows[:, start:stop] = F.linear(
                    value_half * F.silu(gate_half), w_narrow, b_narrow
                )
                del widened, value_half, gate_half
            hidden = hidden + gate2.index_select(0, indices) * widened_rows
            del normed, widened_rows, w_in, w_narrow
            if index not in card.views:
                following = self.rank[0][index] + spares
                if following < len(self.order[0]):
                    self._spawn(self._load(0, following, card.event(card.compute)))
        self._alone = hidden
        yield card.event(card.compute)

    # ------------------------------------------------------------------ one evaluation

    def run(self, hidden: Any, tables: Any, indices: Any, rotary: tuple[Any, Any]) -> Any:
        """The hidden state after every block. `hidden` is `(1, rows, hidden)`; `tables` holds the
        modulation rows of this step for every block, `(blocks, rows of the table, 6 * hidden)`.
        The result is on the second device."""
        cards = self.cards
        alone = len(cards) == 1
        if not alone:
            self._prepare(hidden.shape[1], hidden.shape[0], hidden.dtype)
        for card in cards:
            if not card.spares:
                card.make_spares(self.block_bytes)
        self._tables = [tables.to(card.device) for card in cards]
        self._indices = [indices.to(card.device) for card in cards]
        self._cos = [rotary[0].to(card.device) for card in cards]
        self._sin = [rotary[1].to(card.device) for card in cards]
        if alone:
            hidden = hidden.to(cards[0].device)
        else:
            for position, card in enumerate(cards):
                self._hidden[position][0].copy_(hidden)
        for card in cards:
            card.synchronize()
        blocks = range(self.count)
        self._attention_arrived = [[_Flag() for _ in blocks] for _ in cards]
        self._hidden_arrived = [[_Flag() for _ in blocks] for _ in cards]
        self._loaded = [{index: _Flag() for index in order} for order in self.order]
        self._tasks = []
        try:
            for position, card in enumerate(cards):
                for rank in range(min(len(card.spares), len(self.order[position]))):
                    self._spawn(self._load(position, rank, None))
            if alone:
                self._spawn(self._chain_alone(hidden))
            else:
                for position in range(len(cards)):
                    self._spawn(self._chain(position))
            while self._tasks:
                progressed = False
                for task in list(self._tasks):
                    if _ready(task[1]):
                        try:
                            task[1] = task[0].send(None)
                        except StopIteration:
                            self._tasks.remove(task)
                        progressed = True
                if not progressed:
                    time.sleep(0)
        finally:
            # Also after an error: nothing may still be copying when the buffers are used again.
            self._tasks = []
            for card in cards:
                card.synchronize()
            self._tables = self._indices = self._cos = self._sin = []
        if alone:
            result, self._alone = self._alone, None
            return result
        return self._hidden[1][self.count % 2]
