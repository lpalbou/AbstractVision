"""MLX-Gen model packages on PyTorch.

An MLX-Gen package (`mlxgen prepare`, the `AbstractFramework/*-8bit` and `*-4bit` repositories)
stores each component as `N.safetensors` shards plus `model.safetensors.index.json`. A quantized
linear layer `path` is three tensors beside its bias:

- `path.weight`: the level of every weight, `bits` wide, as one little-endian bit stream per output
  row, stored as uint32 words (`inputs * bits / 32` columns);
- `path.scales` and `path.biases`: one pair per group of 64 inputs, so that
  `weight = level * scale + bias`.

This module reads those tensors into PyTorch modules that keep the levels as stored and rebuild the
weight for the length of a call, and writes the same layout from PyTorch weights. One package then
serves Apple silicon (MLX-Gen) and CUDA (this module).

Torch is imported at module level: import this module lazily, from the code that needs it.
"""

from __future__ import annotations

import json
import mmap
import os
import struct
import sys
import threading
import warnings
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

GROUP_SIZE = 64  # MLX's affine group size; every MLX-Gen package is written with it
PACKED_BITS = (2, 3, 4, 5, 6, 8)
REGRIDDED_BITS = 8  # the width whose levels are chosen again on the grid that is stored
SHARD_BYTES = 2 << 30
READ_BYTES = 64 << 20
READ_THREADS = min(8, os.cpu_count() or 4)
READ_BATCH_BYTES = 512 << 20  # what a load holds in host memory before it places it
STAGING_BYTES = 3 << 29  # 1.5 GiB of page-locked memory that loads to a CUDA device pass through
INDEX_NAME = "model.safetensors.index.json"

_SAFETENSORS_DTYPES = {
    "F64": torch.float64,
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "I64": torch.int64,
    "I32": torch.int32,
    "I16": torch.int16,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}
_FLOAT_DTYPES = (torch.float64, torch.float32, torch.float16, torch.bfloat16)


def physical_memory_bytes() -> int:
    """The machine's physical memory, or 0 when it cannot be told."""
    try:
        if sys.platform == "win32":
            import ctypes

            class Status(ctypes.Structure):
                _fields_ = [
                    ("length", ctypes.c_ulong),
                    ("load", ctypes.c_ulong),
                    ("total_physical", ctypes.c_ulonglong),
                    ("available_physical", ctypes.c_ulonglong),
                    ("total_page_file", ctypes.c_ulonglong),
                    ("available_page_file", ctypes.c_ulonglong),
                    ("total_virtual", ctypes.c_ulonglong),
                    ("available_virtual", ctypes.c_ulonglong),
                    ("available_extended_virtual", ctypes.c_ulonglong),
                ]

            status = Status()
            status.length = ctypes.sizeof(Status)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
            return int(status.total_physical)
        return int(os.sysconf("SC_PHYS_PAGES")) * int(os.sysconf("SC_PAGE_SIZE"))
    except (AttributeError, OSError, ValueError):
        return 0


def forget_cached(path: str | Path) -> bool:
    """Tell the system that a file will not be read again soon, so that its cached pages can go.

    A model larger than the machine's memory cannot stay in the system's file cache whole, and the
    cache keeps what was read last: weights that are read once (they then live on a device) would
    push out the ones that are read again for every prompt. Returns whether the system was told.
    """
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            kernel = ctypes.windll.kernel32
            kernel.CreateFileW.restype = wintypes.HANDLE
            kernel.CreateFileW.argtypes = [
                wintypes.LPCWSTR,
                wintypes.DWORD,
                wintypes.DWORD,
                wintypes.LPVOID,
                wintypes.DWORD,
                wintypes.DWORD,
                wintypes.HANDLE,
            ]
            # Opening a file without buffering makes Windows drop what it holds of it in the cache.
            handle = kernel.CreateFileW(str(path), 0x80000000, 7, None, 3, 0x20000000, None)
            if handle in (None, wintypes.HANDLE(-1).value):
                return False
            kernel.CloseHandle(handle)
            return True
        descriptor = os.open(str(path), os.O_RDONLY)
        try:
            os.posix_fadvise(descriptor, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(descriptor)
        return True
    except (AttributeError, OSError):
        return False


class _Slab:
    """One page-locked allocation, handed out in pieces."""

    __slots__ = ("buffer", "size", "free")

    def __init__(self, size: int):
        self.buffer = torch.empty(size, dtype=torch.uint8, pin_memory=True)
        self.size = size
        self.free: list[tuple[int, int]] = [(0, size)]


class PageLocked:
    """The page-locked host memory of this process: a few large slabs, handed out in pieces.

    Page-locked memory moves to a device several times faster than ordinary memory, but the system
    grants only so much of it, and a process that asks for more loses CUDA for good (measured on a
    64 GB Windows machine: the request failed near 30 GiB, and no CUDA call worked after it).
    PyTorch rounds every page-locked request up to a power of two and keeps what is freed locked,
    so one request per tensor locks up to twice what the tensors hold, for good. Here the memory
    is requested as slabs whose size is a power of two, and tensors are views of pieces of them:
    what is locked is what `used_bytes` says, and a freed piece is used again.

    Three eighths of the machine's memory are locked at most; a tensor that does not fit stays in
    ordinary memory or in its weight file.
    """

    limit_bytes: int | None = None  # None: three eighths of the physical memory
    SLAB_BYTES = 1 << 32
    ALIGNMENT = 4096
    used_bytes = 0  # what is locked: the slabs
    held_bytes = 0  # what has been handed out of them
    unavailable = False
    _slabs: list[_Slab] = []
    _pieces: dict[int, tuple[_Slab, int, int]] = {}
    _counted = 0  # locked outside the slabs, counted with `take`
    _guard = threading.Lock()

    @classmethod
    def limit(cls) -> int:
        if cls.limit_bytes is not None:
            return cls.limit_bytes
        return physical_memory_bytes() // 8 * 3

    @classmethod
    def allocate(
        cls, count: int, *, expect: int = 8, within: int | None = None
    ) -> torch.Tensor | None:
        """`count` page-locked bytes (a uint8 tensor), or None when the limit does not allow them.

        `expect` is how many pieces of this size the caller is about to ask for, this one
        included: a new slab is sized for them. `within` is a lower limit for this request alone
        (what the process may have locked once it is served).
        """
        if count <= 0 or cls.unavailable:
            return None
        size = -(-count // cls.ALIGNMENT) * cls.ALIGNMENT
        with cls._guard:
            piece = cls._carve(size)
            if piece is None:
                limit = cls.limit() if within is None else min(cls.limit(), within)
                room = limit - cls.used_bytes
                need = 1 << (size - 1).bit_length()
                if need > room:
                    return None
                # Room for the pieces that are expected: large pieces share large slabs, and a
                # few small ones do not lock a large slab for themselves.
                wanted = 1 << (size * max(1, expect) - 1).bit_length()
                slab_size = max(need, min(cls.SLAB_BYTES, 1 << (room.bit_length() - 1), wanted))
                try:
                    slab = _Slab(slab_size)
                except RuntimeError:  # the system refused: nothing more is asked of it
                    cls.unavailable = True
                    return None
                cls._slabs.append(slab)
                cls.used_bytes += slab_size
                piece = cls._carve(size)
            slab, offset = piece
            out = slab.buffer[offset : offset + count]
            cls._pieces[out.data_ptr()] = (slab, offset, size)
            cls.held_bytes += size
            return out

    @classmethod
    def _carve(cls, size: int) -> tuple[_Slab, int] | None:
        for slab in cls._slabs:
            for index, (offset, length) in enumerate(slab.free):
                if length >= size:
                    if length == size:
                        del slab.free[index]
                    else:
                        slab.free[index] = (offset + size, length - size)
                    return slab, offset
        return None

    @classmethod
    def owns(cls, tensor: torch.Tensor) -> bool:
        return tensor.device.type == "cpu" and tensor.data_ptr() in cls._pieces

    @classmethod
    def free(cls, tensor: torch.Tensor | None) -> bool:
        """Give a piece back (the tensor `allocate` returned, or a view that starts where it does)."""
        if tensor is None or tensor.device.type != "cpu":
            return False
        with cls._guard:
            piece = cls._pieces.pop(tensor.data_ptr(), None)
            if piece is None:
                return False
            slab, offset, size = piece
            cls.held_bytes -= size
            regions = sorted([*slab.free, (offset, size)])
            merged: list[tuple[int, int]] = []
            for start, length in regions:
                if merged and merged[-1][0] + merged[-1][1] == start:
                    merged[-1] = (merged[-1][0], merged[-1][1] + length)
                else:
                    merged.append((start, length))
            slab.free = merged
            return True

    @classmethod
    def hold(cls, tensor: torch.Tensor) -> torch.Tensor:
        """A page-locked copy of a CPU tensor, or the tensor itself when there is no room."""
        count = tensor.numel() * tensor.element_size()
        piece = cls.allocate(count)
        if piece is None:
            return tensor
        out = piece.view(tensor.dtype).reshape(tensor.shape)
        out.copy_(tensor)
        return out

    @classmethod
    def trim(cls) -> None:
        """Unlock the slabs nothing uses any more."""
        with cls._guard:
            kept = [slab for slab in cls._slabs if slab.free != [(0, slab.size)]]
            dropped = len(cls._slabs) - len(kept)
            cls.used_bytes -= sum(slab.size for slab in cls._slabs if slab.free == [(0, slab.size)])
            cls._slabs = kept
        if dropped:
            # PyTorch keeps freed page-locked memory locked until told otherwise, and a block a
            # copy may still read from is not freed at all: the devices finish first.
            if torch.cuda.is_available():
                for index in range(torch.cuda.device_count()):
                    torch.cuda.synchronize(index)
            import gc

            gc.collect()
            empty = getattr(torch._C, "_host_emptyCache", None)
            if empty is not None:
                empty()

    # Memory another module locks by itself (`torch.empty(..., pin_memory=True)`) is counted as
    # what PyTorch locks for it: the next power of two.
    @classmethod
    def take(cls, count: int) -> bool:
        rounded = 1 << (max(1, count) - 1).bit_length()
        with cls._guard:
            if cls.used_bytes + rounded > cls.limit():
                return False
            cls.used_bytes += rounded
            cls._counted += rounded
            return True

    @classmethod
    def give(cls, count: int) -> None:
        rounded = 1 << (max(1, count) - 1).bit_length()
        with cls._guard:
            rounded = min(rounded, cls._counted)
            cls._counted -= rounded
            cls.used_bytes -= rounded


# --------------------------------------------------------------------------- levels <-> weights


def quantize_weight(
    weight: torch.Tensor, bits: int, *, grid_dtype: torch.dtype | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize a `(rows, inputs)` weight as `mx.quantize` does: `(packed, scales, biases)`.

    `packed` is uint8, `(rows, inputs * bits / 8)`: the bytes of the uint32 words a package stores.
    `scales` and `biases` are `(rows, inputs / 64)` in `grid_dtype` (the weight's own by default).
    At 8 bits the levels are chosen on the grid as it is stored, which is what MLX-Gen writes.
    """
    if bits not in PACKED_BITS:
        raise ValueError(f"bits must be one of {PACKED_BITS}, got {bits}")
    if weight.ndim != 2 or weight.shape[1] % GROUP_SIZE:
        raise ValueError(
            f"a packed weight is 2-D with a multiple of {GROUP_SIZE} inputs, got {tuple(weight.shape)}"
        )
    grid_dtype = grid_dtype or (weight.dtype if weight.dtype in _FLOAT_DTYPES else torch.float32)
    rows, inputs = weight.shape
    levels = (1 << bits) - 1
    groups = weight.to(torch.float32).reshape(rows, inputs // GROUP_SIZE, GROUP_SIZE)
    high = groups.amax(dim=-1, keepdim=True)
    low = groups.amin(dim=-1, keepdim=True)
    # The grid starts at whichever end is further from zero, and its step is adjusted so that this
    # end is a whole number of steps from zero: a group that crosses zero then holds zero exactly.
    from_low = low.abs() > high.abs()
    scales = ((high - low) / levels).clamp_min(1e-7)
    scales = torch.where(from_low, scales, -scales)
    edge = torch.where(from_low, low, high)
    first = torch.round(edge / scales)
    scales = torch.where(first != 0, edge / first, scales)
    biases = torch.where(first == 0, torch.zeros_like(edge), edge)
    stored_scales = scales.to(grid_dtype)
    stored_biases = biases.to(grid_dtype)
    if bits == REGRIDDED_BITS and grid_dtype != torch.float32:
        # With 256 levels the rounding of the grid to 16 bits is as large as one step.
        scales = stored_scales.to(torch.float32)
        biases = stored_biases.to(torch.float32)
    step = torch.where(scales == 0, torch.ones_like(scales), scales)
    indices = torch.round((groups - biases) / step).clamp_(0, levels).to(torch.uint8)
    packed = pack_levels(indices.reshape(rows, inputs), bits)
    return packed, stored_scales.squeeze(-1), stored_biases.squeeze(-1)


def pack_levels(indices: torch.Tensor, bits: int) -> torch.Tensor:
    """`(rows, inputs)` uint8 levels to the `(rows, inputs * bits / 8)` bytes of the bit stream."""
    if bits == 8:
        return indices.contiguous()
    rows, inputs = indices.shape
    if bits == 4:
        pairs = indices.reshape(rows, inputs // 2, 2)
        return (pairs[..., 0] | (pairs[..., 1] << 4)).contiguous()
    # Any width: every level contributes its bits, least significant first, to one stream per row.
    out = torch.empty((rows, inputs * bits // 8), dtype=torch.uint8, device=indices.device)
    shifts = torch.arange(bits, device=indices.device, dtype=torch.uint8)
    weights = 1 << torch.arange(8, device=indices.device, dtype=torch.int32)
    chunk = max(1, (64 << 20) // (inputs * bits))
    for start in range(0, rows, chunk):
        block = indices[start : start + chunk]
        stream = ((block.unsqueeze(-1) >> shifts) & 1).reshape(block.shape[0], -1, 8)
        out[start : start + chunk] = (stream.to(torch.int32) * weights).sum(dim=-1).to(torch.uint8)
    return out


def unpack_levels(packed: torch.Tensor, bits: int) -> torch.Tensor:
    """The `(rows, inputs)` uint8 levels of `(rows, inputs * bits / 8)` packed bytes."""
    if bits == 8:
        return packed
    rows = packed.shape[0]
    if bits == 4:
        return torch.stack((packed & 15, packed >> 4), dim=-1).reshape(rows, -1)
    if bits == 6:
        b = packed.reshape(rows, -1, 3)
        b0, b1, b2 = b[..., 0], b[..., 1], b[..., 2]
        return torch.stack(
            (b0 & 63, (b0 >> 6) | ((b1 & 15) << 2), (b1 >> 4) | ((b2 & 3) << 4), b2 >> 2), dim=-1
        ).reshape(rows, -1)
    if bits == 2:
        return torch.stack(
            (packed & 3, (packed >> 2) & 3, (packed >> 4) & 3, packed >> 6), dim=-1
        ).reshape(rows, -1)
    shifts = torch.arange(8, device=packed.device, dtype=torch.uint8)
    stream = ((packed.unsqueeze(-1) >> shifts) & 1).reshape(rows, -1, bits)
    weights = 1 << torch.arange(bits, device=packed.device, dtype=torch.int32)
    return (stream.to(torch.int32) * weights).sum(dim=-1).to(torch.uint8)


def dequantize_weight(
    packed: torch.Tensor,
    scales: torch.Tensor,
    biases: torch.Tensor,
    bits: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """The `(rows, inputs)` weight of a packed layer, in `dtype`.

    The arithmetic runs in float32 and is rounded to `dtype` once: in bfloat16 the product and the
    sum would each round to 8 bits, an error as large as the quantization step at 8 bits.
    """
    rows = packed.shape[0]
    levels = unpack_levels(packed, bits).reshape(rows, -1, GROUP_SIZE)
    weight = levels.to(torch.float32)
    weight *= scales.to(torch.float32).unsqueeze(-1)
    weight += biases.to(torch.float32).unsqueeze(-1)
    return weight.reshape(rows, -1).to(dtype)


def packed_bits(packed_columns: int, inputs: int, *, words: bool) -> int:
    """The width a stored weight was packed at, from its column count (uint32 words or bytes)."""
    per_column = 32 if words else 8
    if inputs <= 0 or (packed_columns * per_column) % inputs:
        raise ValueError(f"{packed_columns} packed columns do not hold {inputs} inputs")
    return packed_columns * per_column // inputs


# --------------------------------------------------------------------------- modules


class LowRankDelta:
    """One adapter on one linear layer: `weight += scale * up @ down`."""

    __slots__ = ("down", "up", "scale")

    def __init__(self, down: torch.Tensor, up: torch.Tensor, scale: float):
        self.down = down  # (rank, inputs)
        self.up = up  # (outputs, rank)
        self.scale = float(scale)


class PackedLinear(nn.Module):
    """A linear layer whose weight stays packed, and is rebuilt for the length of a call.

    The tensors may be absent (`None`): a streamed layer is given them for a call and gives them
    back. `deltas` are low-rank adapters added to the rebuilt weight.
    """

    def __init__(self, in_features: int, out_features: int, bits: int, bias: bool = True):
        super().__init__()
        if in_features % GROUP_SIZE:
            raise ValueError(
                f"a packed linear needs a multiple of {GROUP_SIZE} inputs, got {in_features}"
            )
        self.in_features = in_features
        self.out_features = out_features
        self.bits = bits
        self.has_bias = bias
        self.register_buffer("weight", None, persistent=False)  # uint8, packed
        self.register_buffer("scales", None, persistent=False)
        self.register_buffer("biases", None, persistent=False)
        self.register_buffer("bias", None, persistent=False)
        self.deltas: list[LowRankDelta] = []

    TENSOR_NAMES = ("weight", "scales", "biases", "bias")

    def extra_repr(self) -> str:
        return f"in_features={self.in_features}, out_features={self.out_features}, bits={self.bits}"

    @property
    def compute_dtype(self) -> torch.dtype:
        if self.scales is None:
            raise RuntimeError(
                "this packed linear holds no tensors (a streamed layer outside its call)"
            )
        return self.scales.dtype

    def dense_weight(self, dtype: torch.dtype | None = None) -> torch.Tensor:
        dtype = dtype or self.compute_dtype
        weight = dequantize_weight(self.weight, self.scales, self.biases, self.bits, dtype)
        for delta in self.deltas:
            weight.addmm_(delta.up.to(weight), delta.down.to(weight), alpha=delta.scale)
        return weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weight = self.dense_weight(x.dtype)
        bias = None if self.bias is None else self.bias.to(x.dtype)
        return F.linear(x, weight, bias)


class DeltaLinear(nn.Linear):
    """A dense linear layer that adds low-rank adapters to its result.

    A package stores its small layers whole (and a 16-bit package every layer); `pack_modules`
    gives those this class in place, so an adapter attaches to them as to a packed layer
    (`deltas`, the same `LowRankDelta`): the output gains `scale * (x @ down.T) @ up.T`, and the
    stored weight never changes.
    """

    deltas: list[LowRankDelta]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.linear(x, self.weight, self.bias)
        for delta in self.__dict__.get("deltas") or ():
            down = delta.down.to(x.dtype)
            up = delta.up.to(x.dtype)
            out = out + F.linear(F.linear(x, down), up) * delta.scale
        return out


class PackedEmbedding(nn.Module):
    """An embedding table kept packed (on any device); only the rows a call reads are rebuilt."""

    def __init__(self, num_embeddings: int, embedding_dim: int, bits: int):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.bits = bits
        self.register_buffer("weight", None, persistent=False)
        self.register_buffer("scales", None, persistent=False)
        self.register_buffer("biases", None, persistent=False)
        self.output_dtype: torch.dtype | None = None

    TENSOR_NAMES = ("weight", "scales", "biases")

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        ids = input_ids.reshape(-1).to(self.weight.device)
        dtype = self.output_dtype or self.scales.dtype
        rows = dequantize_weight(
            self.weight[ids], self.scales[ids], self.biases[ids], self.bits, dtype
        )
        return rows.reshape(*input_ids.shape, self.embedding_dim).to(input_ids.device)


class HostEmbedding(nn.Module):
    """An embedding table left where its weights are (a view of the weight file); a call reads its rows."""

    def __init__(self, num_embeddings: int, embedding_dim: int):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.register_buffer("weight", None, persistent=False)
        self.output_dtype: torch.dtype | None = None

    TENSOR_NAMES = ("weight",)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        rows = self.weight[input_ids.reshape(-1).to(self.weight.device)]
        rows = rows.to(input_ids.device, self.output_dtype or rows.dtype)
        return rows.reshape(*input_ids.shape, self.embedding_dim)


# --------------------------------------------------------------------------- tensor files


class TensorFile:
    """One safetensors file, memory-mapped: tensors are views of the file until they are moved."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        with open(self.path, "rb") as handle:
            (header_bytes,) = struct.unpack("<Q", handle.read(8))
            header = json.loads(handle.read(header_bytes))
        self.metadata: dict[str, str] = header.pop("__metadata__", None) or {}
        self.entries: dict[str, dict[str, Any]] = header
        self._data_start = 8 + header_bytes
        self._map: mmap.mmap | None = None
        status = self.path.stat()
        self.signature = (status.st_size, status.st_mtime_ns)

    def _buffer(self) -> mmap.mmap:
        if self._map is None:
            with open(self.path, "rb") as handle:
                self._map = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
        return self._map

    def close(self) -> None:
        if self._map is not None:
            try:
                self._map.close()
            except BufferError:  # a tensor still views the file; the map goes when it does
                pass
            self._map = None

    def require_unchanged(self) -> None:
        # A tensor that has not been read yet takes whatever its file holds when it is read.
        try:
            status = self.path.stat()
            current = (status.st_size, status.st_mtime_ns)
        except OSError:
            current = None
        if current != self.signature:
            raise RuntimeError(
                f"{str(self.path)!r} changed on disk after the model was loaded, and weights it has "
                "not read yet would come from the new file. Load the model again."
            )

    def nbytes(self, key: str) -> int:
        begin, end = self.entries[key]["data_offsets"]
        return end - begin

    def shape(self, key: str) -> tuple[int, ...]:
        return tuple(self.entries[key]["shape"])

    def dtype_name(self, key: str) -> str:
        return str(self.entries[key]["dtype"])

    def _layout(self, key: str) -> tuple[torch.dtype, tuple[int, ...], int, int]:
        """How a stored tensor comes back: uint32 (packed levels) as its bytes, the rest as stored."""
        entry = self.entries[key]
        begin, end = entry["data_offsets"]
        shape = tuple(entry["shape"])
        name = entry["dtype"]
        if name == "U32":
            return torch.uint8, (*shape[:-1], shape[-1] * 4), begin, end
        if name in _SAFETENSORS_DTYPES:
            return _SAFETENSORS_DTYPES[name], shape, begin, end
        raise ValueError(f"{self.path.name}: {key!r} has unsupported dtype {name}")

    def tensor(self, key: str) -> torch.Tensor:
        """A read-only view of the stored tensor, read when it is touched."""
        dtype, shape, begin, end = self._layout(key)
        if end == begin:
            return torch.empty(shape, dtype=dtype)
        count = (end - begin) // torch.empty((), dtype=dtype).element_size()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # the map is read-only by design
            flat = torch.frombuffer(
                self._buffer(), dtype=dtype, count=count, offset=self._data_start + begin
            )
        return flat.reshape(shape)

    def read(self, key: str, *, pin: bool = False) -> torch.Tensor:
        """The stored tensor as a copy of its own, in page-locked memory when `pin` is set.

        One sequential read into the tensor's memory: measured on a SATA SSD it brings a file in
        a quarter faster than copying out of the memory map, and half faster once the file is in
        the system cache. Each call opens the file for itself, so calls may run on several threads.
        """
        dtype, shape, begin, end = self._layout(key)
        piece = PageLocked.allocate(end - begin) if pin else None
        if piece is not None:
            return self.read_into(key, piece)
        out = torch.empty(shape, dtype=dtype)
        if end > begin:
            self.fill(key, memoryview(out.reshape(-1).view(torch.uint8).numpy()))
        return out

    def read_into(self, key: str, target: torch.Tensor) -> torch.Tensor:
        """The stored tensor read into `target`, a CPU byte tensor of exactly its size."""
        dtype, shape, begin, end = self._layout(key)
        if end > begin:
            self.fill(key, memoryview(target.numpy()))
        return target.view(dtype).reshape(shape)

    def fill(self, key: str, target: memoryview) -> None:
        """Read the bytes of a stored tensor into `target`, which has exactly their size."""
        _, _, begin, end = self._layout(key)
        with open(self.path, "rb", buffering=0) as handle:
            handle.seek(self._data_start + begin)
            done, total = 0, end - begin
            while done < total:
                count = handle.readinto(target[done : min(total, done + READ_BYTES)])
                if not count:
                    raise EOFError(f"{self.path.name} ends inside {key!r}")
                done += count


class TensorStore:
    """The tensors of one component folder, whichever files hold them."""

    def __init__(self, files: Iterable[str | Path]):
        self.files = [TensorFile(path) for path in files]
        if not self.files:
            raise FileNotFoundError("a tensor store needs at least one safetensors file")
        self._where: dict[str, TensorFile] = {}
        for file in self.files:
            for key in file.entries:
                self._where[key] = file

    @staticmethod
    def open(folder: str | Path, names: Iterable[str] | None = None) -> TensorStore:
        folder = Path(folder)
        if names is not None:
            paths = [folder / name for name in names]
        else:
            paths = sorted(folder.glob("*.safetensors"), key=_shard_order)
        if not paths:
            raise FileNotFoundError(f"no safetensors files in {str(folder)!r}")
        return TensorStore(paths)

    def close(self) -> None:
        for file in self.files:
            file.close()

    @property
    def metadata(self) -> dict[str, str]:
        return self.files[0].metadata

    @property
    def is_package(self) -> bool:
        """An MLX-Gen package (tensors stored as the model holds them) rather than a source snapshot."""
        return "quantization_level" in self.metadata or "mflux_version" in self.metadata

    @property
    def stored_bits(self) -> int | None:
        level = self.metadata.get("quantization_level")
        return None if level in (None, "", "None", "null") else int(level)

    def __contains__(self, key: str) -> bool:
        return key in self._where

    def keys(self) -> Iterator[str]:
        return iter(self._where)

    def get(self, key: str) -> torch.Tensor:
        return self._where[key].tensor(key)

    def read(self, key: str, *, pin: bool = False) -> torch.Tensor:
        return self._where[key].read(key, pin=pin)

    def read_into(self, key: str, target: torch.Tensor) -> torch.Tensor:
        return self._where[key].read_into(key, target)

    def file_of(self, key: str) -> TensorFile:
        return self._where[key]

    def layout(self, key: str) -> tuple[torch.dtype, tuple[int, ...]]:
        """The dtype and shape a stored tensor is read as (packed levels as their bytes)."""
        dtype, shape, _, _ = self._where[key]._layout(key)
        return dtype, shape

    def fill(self, key: str, target: memoryview) -> None:
        """Read the bytes of a stored tensor into `target`, which has exactly their size."""
        self._where[key].fill(key, target)

    def forget_cached(self) -> None:
        """Let the system drop these files from its cache (see `forget_cached`)."""
        for file in self.files:
            forget_cached(file.path)

    def shape(self, key: str) -> tuple[int, ...]:
        return self._where[key].shape(key)

    def dtype_name(self, key: str) -> str:
        return self._where[key].dtype_name(key)

    def nbytes(self, keys: Iterable[str] | None = None) -> int:
        return sum(self._where[key].nbytes(key) for key in (self._where if keys is None else keys))

    def is_packed(self, path: str) -> bool:
        return f"{path}.scales" in self._where

    def bits_of(self, path: str) -> int:
        inputs = self.shape(f"{path}.scales")[-1] * GROUP_SIZE
        return packed_bits(self.shape(f"{path}.weight")[-1], inputs, words=True)

    def require_unchanged(self) -> None:
        for file in self.files:
            file.require_unchanged()


def _shard_order(path: Path) -> tuple[int, int | str]:
    return (0, int(path.stem)) if path.stem.isdigit() else (1, path.name)


class PackageWriter:
    """Writes one component as an MLX-Gen package folder: `N.safetensors` shards and their index."""

    def __init__(
        self,
        folder: str | Path,
        bits: int | None,
        *,
        shard_bytes: int = SHARD_BYTES,
        version: str = "",
    ):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.metadata = {
            "quantization_level": str(bits),
            "mflux_version": version or "abstractvision",
        }
        self.shard_bytes = shard_bytes
        self._shard: dict[str, torch.Tensor] = {}
        self._shard_size = 0
        self._weight_map: dict[str, str] = {}
        self._count = 0

    def add(self, key: str, tensor: torch.Tensor) -> None:
        tensor = tensor.detach().to("cpu").contiguous()
        size = tensor.numel() * tensor.element_size()
        if self._shard and self._shard_size + size > self.shard_bytes:
            self._flush()
        self._shard[key] = tensor
        self._shard_size += size

    def add_packed(
        self, path: str, weight: torch.Tensor, bits: int, bias: torch.Tensor | None = None
    ) -> None:
        """Quantize `weight` and add the layer's tensors in the order MLX-Gen writes them."""
        packed, scales, biases = quantize_weight(weight, bits)
        self.add(f"{path}.weight", packed.to("cpu").contiguous().view(torch.uint32))
        self.add(f"{path}.scales", scales)
        self.add(f"{path}.biases", biases)
        if bias is not None:
            self.add(f"{path}.bias", bias)

    def _flush(self) -> None:
        from safetensors.torch import save_file

        name = f"{self._count}.safetensors"
        save_file(self._shard, str(self.folder / name), metadata=self.metadata)
        for key in self._shard:
            self._weight_map[key] = name
        self._shard, self._shard_size = {}, 0
        self._count += 1

    def close(self) -> None:
        if self._shard:
            self._flush()
        index = {"metadata": self.metadata, "weight_map": self._weight_map}
        (self.folder / INDEX_NAME).write_text(json.dumps(index, indent=2), encoding="utf-8")


# --------------------------------------------------------------------------- building modules


def replace_module(root: nn.Module, path: str, module: nn.Module) -> None:
    parent_path, _, leaf = path.rpartition(".")
    parent = root.get_submodule(parent_path) if parent_path else root
    if leaf.isdigit() and isinstance(parent, (nn.ModuleList, nn.Sequential)):
        parent[int(leaf)] = module
    else:
        setattr(parent, leaf, module)


def pack_linears(root: nn.Module, store: TensorStore, prefix: str = "") -> list[str]:
    """Replace every `nn.Linear` / `nn.Embedding` the store holds packed by its packed module.

    `root` is a structure without weights (built under `accelerate.init_empty_weights`); `prefix` is
    prepended to a module path to form its key in the store. Returns the replaced module paths.
    """
    replaced = []
    for path, module in list(root.named_modules()):
        key = f"{prefix}{path}"
        if not path or not store.is_packed(key):
            continue
        bits = store.bits_of(key)
        if isinstance(module, nn.Linear):
            packed: nn.Module = PackedLinear(
                module.in_features, module.out_features, bits, bias=module.bias is not None
            )
        elif isinstance(module, nn.Embedding):
            packed = PackedEmbedding(module.num_embeddings, module.embedding_dim, bits)
        else:
            raise ValueError(
                f"the package stores {key!r} packed, and the model has a {type(module).__name__} there. "
                "The package was written for a different model layout."
            )
        replace_module(root, path, packed)
        replaced.append(path)
    return replaced


def tensor_slots(module: nn.Module) -> Iterator[tuple[str, nn.Module, str]]:
    """Every tensor a module tree holds: `(path, owner, name)`, parameters and saved buffers alike."""
    for module_path, owner in module.named_modules():
        names = getattr(owner, "TENSOR_NAMES", None)
        if names is None:
            names = [name for name, value in owner._parameters.items() if value is not None]
            names += [
                name
                for name, value in owner._buffers.items()
                if value is not None and name not in owner._non_persistent_buffers_set
            ]
        elif not getattr(owner, "has_bias", True):
            names = [name for name in names if name != "bias"]
        for name in names:
            yield (f"{module_path}.{name}" if module_path else name), owner, name


def assign_tensor(owner: nn.Module, name: str, tensor: torch.Tensor | None) -> None:
    if name in owner._parameters:
        owner._parameters[name] = (
            None if tensor is None else nn.Parameter(tensor, requires_grad=False)
        )
    else:
        owner._buffers[name] = tensor


def load_tensors(
    module: nn.Module,
    store: TensorStore,
    prefix: str,
    device: torch.device | str,
    *,
    dtype: Callable[[str], torch.dtype | None] | torch.dtype | None = None,
    transform: Callable[[str, torch.Tensor], torch.Tensor] | None = None,
    skip: Callable[[str], bool] | None = None,
    key_of: Callable[[str], str] | None = None,
    mapped: bool = False,
    pin: bool = False,
) -> int:
    """Give `module` its tensors from `store`, on `device`. Returns the bytes it now holds.

    A tensor's key is `prefix + path` (or `key_of(path)`). Floating tensors of plain modules are cast
    to `dtype` (one dtype, or a function of the path that may return None to keep the stored one);
    the tensors of packed modules stay as stored. On the CPU, `mapped` leaves the tensors as views of
    the weight files (read when touched) and `pin` reads them into page-locked memory while the
    process is within its limit (`PageLocked`), and leaves them as views of the files beyond it.
    """
    on_cpu = torch.device(device).type == "cpu"
    held = 0
    batch: list[tuple[str, nn.Module, str, str, Any]] = []
    batch_bytes = 0

    def finish(entries: list[tuple[str, nn.Module, str, str, Any]]) -> int:
        """Read the tensors of `entries` together, then place them one by one."""
        nonlocal held
        # Beyond the page-lock limit a tensor stays a view of its file: the system keeps it in
        # memory while there is room and can drop it, where a private copy could only be swapped.
        views = on_cpu and (mapped or pin)
        tensors = None
        if not on_cpu:
            tensors = _upload_together(store, [key for _, _, _, key, _ in entries], device)
        if tensors is None:
            plans = [
                (key, piece if piece is not None else (None if views else False))
                for _, _, _, key, piece in entries
            ]
            tensors = _read_together(store, plans)
        for (path, owner, name, _, piece), tensor in zip(entries, tensors):
            packed = isinstance(owner, (PackedLinear, PackedEmbedding))
            if not on_cpu:
                tensor = tensor.to(device)  # already there when it came through the staging buffer
            if transform is not None and not packed:
                tensor = transform(path, tensor)
            if not packed and tensor.dtype in _FLOAT_DTYPES:
                target = dtype(path) if callable(dtype) else dtype
                if target is not None and target != tensor.dtype:
                    tensor = tensor.to(target)
            if piece is not None and not PageLocked.owns(tensor):
                PageLocked.free(piece)  # a cast or a transform made a copy
                tensor = PageLocked.hold(tensor)
            assign_tensor(owner, name, tensor)
            held += tensor.numel() * tensor.element_size()
        return held

    for path, owner, name in tensor_slots(module):
        if skip is not None and skip(path):
            continue
        key = key_of(path) if key_of is not None else f"{prefix}{path}"
        if key not in store:
            raise KeyError(
                f"{key!r} is not in the weights; they were written for a different model layout"
            )
        size = store.nbytes((key,))
        piece = PageLocked.allocate(size) if (pin and on_cpu and not mapped) else None
        batch.append((path, owner, name, key, piece))
        batch_bytes += size
        if batch_bytes >= READ_BATCH_BYTES:
            finish(batch)
            batch, batch_bytes = [], 0
    if batch:
        finish(batch)
    return held


_readers: Any = None


def read_tensors(
    store: TensorStore, keys: Iterable[str], device: torch.device | str = "cpu"
) -> list[torch.Tensor]:
    """The stored tensors `keys` on `device`, read together."""
    keys = list(keys)
    if torch.device(device).type != "cpu":
        staged = _upload_together(store, keys, device)
        if staged is not None:
            return staged
    return [tensor.to(device) for tensor in _read_together(store, [(key, False) for key in keys])]


class _Staging:
    """One page-locked buffer shared by the loads to CUDA devices, one load at a time."""

    buffer: torch.Tensor | None = None
    unavailable = False
    guard = threading.Lock()


def _reader_pool() -> Any:
    global _readers
    if _readers is None:
        from concurrent.futures import ThreadPoolExecutor

        _readers = ThreadPoolExecutor(READ_THREADS, thread_name_prefix="abstractvision-read")
    return _readers


def _upload_together(
    store: TensorStore, keys: list[str], device: torch.device | str
) -> list[torch.Tensor] | None:
    """The stored tensors `keys` on a CUDA device, or None when the staging buffer cannot serve.

    The files are read on several threads straight into page-locked memory that is allocated once,
    and copied to the device from there. A load through fresh ordinary memory paid for the pages
    of every tensor and for a slower copy: 25 s for the 25 GiB of a conditioner encode from the
    system cache, against 3.4 GB/s through the memory map and more through this buffer.
    """
    layouts = [store.file_of(key)._layout(key) for key in keys]
    sizes = [end - begin for _, _, begin, end in layouts]
    offsets, total = [], 0
    for size in sizes:
        offsets.append(total)
        total += -(-size // 64) * 64  # every tensor starts on a 64-byte boundary
    if total > STAGING_BYTES or _Staging.unavailable or not _Staging.guard.acquire(blocking=False):
        return None
    try:
        if _Staging.buffer is None:
            _Staging.buffer = PageLocked.allocate(STAGING_BYTES)
            if _Staging.buffer is None:
                _Staging.unavailable = True
                return None
        buffer = _Staging.buffer
        whole = memoryview(buffer.numpy())

        def fill(index: int) -> None:
            if sizes[index]:
                store.file_of(keys[index]).fill(
                    keys[index], whole[offsets[index] : offsets[index] + sizes[index]]
                )

        if len(keys) > 1 and READ_THREADS > 1:
            list(_reader_pool().map(fill, range(len(keys))))
        else:
            for index in range(len(keys)):
                fill(index)
        out = []
        for (dtype, shape, _, _), offset, size in zip(layouts, offsets, sizes):
            if not size:
                out.append(torch.empty(shape, dtype=dtype, device=device))
                continue
            staged = buffer[offset : offset + size].view(dtype).reshape(shape)
            out.append(staged.to(device, non_blocking=True))
        torch.cuda.synchronize(device)  # the copies are done before the buffer is filled again
        return out
    finally:
        _Staging.guard.release()


def _read_together(store: TensorStore, plans: list[tuple[str, Any]]) -> list[torch.Tensor]:
    """The tensors of `plans` (`key`, then None for a view of the file, False for a copy in ordinary
    memory, or the page-locked bytes to read it into), the copies read on `READ_THREADS` threads:
    an NVMe drive delivered 2.9 GB/s to four threads and 1.25 GB/s to one, and the system cache
    also hands out more to several."""

    def one(plan: tuple[str, Any]) -> torch.Tensor:
        key, target = plan
        if target is None:
            return store.get(key)
        if target is False:
            return store.read(key)
        return store.read_into(key, target)

    copies = sum(1 for _, target in plans if target is not None)
    if copies < 2 or READ_THREADS < 2:
        return [one(plan) for plan in plans]
    return list(_reader_pool().map(one, plans))


def release_tensors(module: nn.Module) -> None:
    """Drop the tensors of a module tree, keeping the shapes of the plain ones for the next load."""
    for _, owner, name in tensor_slots(module):
        held = (
            owner._parameters.get(name) if name in owner._parameters else owner._buffers.get(name)
        )
        if held is not None and not held.is_meta and held.device.type == "cpu":
            PageLocked.free(held.data if isinstance(held, nn.Parameter) else held)
        if getattr(owner, "TENSOR_NAMES", None) is not None:
            assign_tensor(owner, name, None)
            continue
        value = owner._parameters[name] if name in owner._parameters else owner._buffers[name]
        assign_tensor(owner, name, torch.empty(value.shape, dtype=value.dtype, device="meta"))


def move_tensors(module: nn.Module, device: torch.device | str) -> None:
    """Move the tensors a module tree holds (skipping the ones it does not hold right now)."""
    for _, owner, name in tensor_slots(module):
        value = (
            owner._parameters.get(name) if name in owner._parameters else owner._buffers.get(name)
        )
        if value is not None and not value.is_meta:
            assign_tensor(owner, name, value.detach().to(device))


def move_computed_buffers(module: nn.Module, device: torch.device | str) -> None:
    """Move the buffers a module tree computes for itself (the ones no weight file holds)."""
    for owner in module.modules():
        for name in owner._non_persistent_buffers_set:
            value = owner._buffers.get(name)
            if (
                value is not None
                and not value.is_meta
                and getattr(owner, "TENSOR_NAMES", None) is None
            ):
                owner._buffers[name] = value.to(device)


def module_device(module: nn.Module) -> torch.device | None:
    for _, owner, name in tensor_slots(module):
        tensor = (
            owner._parameters.get(name) if name in owner._parameters else owner._buffers.get(name)
        )
        if tensor is not None and not tensor.is_meta:
            return tensor.device
    return None
