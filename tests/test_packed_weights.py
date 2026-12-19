"""MLX-Gen package tensors on PyTorch: levels, grids, files and the modules that hold them packed."""

from __future__ import annotations

import gc
import json
import struct
import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ImportError:  # the base CI job has no torch
    torch = None

HAS_TORCH = torch is not None


def _mlx_reference_quantize(weight, bits):
    """`mx.quantize` followed by MLX-Gen's choice of the 8-bit levels, written out independently
    of the code under test: a loop over groups in float32 numpy."""
    import numpy as np

    rows, inputs = weight.shape
    levels = (1 << bits) - 1
    out_levels = np.zeros((rows, inputs), dtype=np.uint8)
    scales = np.zeros((rows, inputs // 64), dtype=np.float32)
    biases = np.zeros((rows, inputs // 64), dtype=np.float32)
    values = weight.to(torch.float32).numpy()
    for row in range(rows):
        for group in range(inputs // 64):
            block = values[row, group * 64 : (group + 1) * 64]
            high, low = block.max(), block.min()
            from_low = abs(low) > abs(high)
            scale = max((high - low) / np.float32(levels), np.float32(1e-7))
            scale = scale if from_low else -scale
            edge = low if from_low else high
            first = np.round(edge / scale)
            if first != 0:
                scale = edge / first
            bias = np.float32(0.0) if first == 0 else edge
            stored_scale = torch.tensor(scale).to(weight.dtype).to(torch.float32).item()
            stored_bias = torch.tensor(bias).to(weight.dtype).to(torch.float32).item()
            if bits == 8:
                scale, bias = np.float32(stored_scale), np.float32(stored_bias)
            step = scale if scale != 0 else np.float32(1.0)
            out_levels[row, group * 64 : (group + 1) * 64] = np.clip(
                np.round((block - bias) / step), 0, levels
            )
            scales[row, group], biases[row, group] = stored_scale, stored_bias
    return out_levels, scales, biases


@unittest.skipUnless(HAS_TORCH, "needs torch")
class TestLevels(unittest.TestCase):
    def setUp(self):
        from abstractvision.backends import packed_weights

        self.pw = packed_weights
        torch.manual_seed(0)

    def test_packing_is_a_little_endian_bit_stream(self):
        # Level i occupies bits [i * width, (i + 1) * width) of its row, least significant first.
        pw = self.pw
        for bits in pw.PACKED_BITS:
            levels = torch.randint(0, 1 << bits, (3, 128), dtype=torch.uint8)
            packed = pw.pack_levels(levels, bits)
            self.assertEqual(tuple(packed.shape), (3, 128 * bits // 8))
            for row in range(3):
                stream = int.from_bytes(bytes(packed[row].tolist()), "little")
                expected = [(stream >> (index * bits)) & ((1 << bits) - 1) for index in range(128)]
                self.assertEqual(expected, levels[row].tolist(), f"bits={bits}")
            self.assertTrue(torch.equal(pw.unpack_levels(packed, bits), levels), f"bits={bits}")

    def test_quantize_matches_the_mlx_rule_group_by_group(self):
        pw = self.pw
        for bits in (8, 6, 4):
            weight = (torch.randn(5, 192) * 0.03).to(torch.bfloat16)
            weight[0, :64] = 0.0  # a flat group
            weight[1, 64:128] = weight[1, 64:128].abs()  # a group that does not cross zero
            packed, scales, biases = pw.quantize_weight(weight, bits)
            levels, ref_scales, ref_biases = _mlx_reference_quantize(weight, bits)
            self.assertEqual(scales.dtype, torch.bfloat16)
            self.assertTrue(
                torch.equal(scales.float(), torch.from_numpy(ref_scales)), f"bits={bits}"
            )
            self.assertTrue(
                torch.equal(biases.float(), torch.from_numpy(ref_biases)), f"bits={bits}"
            )
            self.assertTrue(
                torch.equal(pw.unpack_levels(packed, bits), torch.from_numpy(levels)),
                f"bits={bits}",
            )

    def test_dequantized_weight_is_level_times_scale_plus_bias(self):
        pw = self.pw
        weight = (torch.randn(4, 128) * 0.02).to(torch.bfloat16)
        packed, scales, biases = pw.quantize_weight(weight, 8)
        dense = pw.dequantize_weight(packed, scales, biases, 8, torch.float32)
        levels = pw.unpack_levels(packed, 8).reshape(4, 2, 64).float()
        expected = (levels * scales.float().unsqueeze(-1) + biases.float().unsqueeze(-1)).reshape(
            4, 128
        )
        self.assertTrue(torch.equal(dense, expected))
        relative = ((dense - weight.float()).norm() / weight.float().norm()).item()
        self.assertLess(relative, 0.01)  # 8 bits over a group of 64: well under a percent

    def test_error_grows_as_the_width_shrinks(self):
        pw = self.pw
        weight = (torch.randn(16, 256) * 0.02).to(torch.bfloat16)
        errors = []
        for bits in (8, 6, 4, 2):
            dense = pw.dequantize_weight(*pw.quantize_weight(weight, bits), bits, torch.float32)
            errors.append(((dense - weight.float()).norm() / weight.float().norm()).item())
        self.assertEqual(errors, sorted(errors))

    def test_a_weight_that_cannot_be_packed_is_refused(self):
        pw = self.pw
        with self.assertRaises(ValueError):
            pw.quantize_weight(torch.zeros(4, 96), 8)  # 96 inputs: not a multiple of 64
        with self.assertRaises(ValueError):
            pw.quantize_weight(torch.zeros(4, 128), 7)

    def test_packed_bits_reads_the_width_from_the_stored_shape(self):
        pw = self.pw
        self.assertEqual(pw.packed_bits(768, 3072, words=True), 8)  # uint32 words
        self.assertEqual(pw.packed_bits(576, 3072, words=True), 6)
        self.assertEqual(pw.packed_bits(384, 3072, words=True), 4)
        self.assertEqual(pw.packed_bits(3072, 3072, words=False), 8)  # bytes


@unittest.skipUnless(HAS_TORCH, "needs torch")
class TestPackedModules(unittest.TestCase):
    def setUp(self):
        from abstractvision.backends import packed_weights

        self.pw = packed_weights
        torch.manual_seed(1)

    def _packed_linear(self, weight, bits, bias=None):
        pw = self.pw
        layer = pw.PackedLinear(weight.shape[1], weight.shape[0], bits, bias=bias is not None)
        layer.weight, layer.scales, layer.biases = pw.quantize_weight(weight, bits)
        layer.bias = bias
        return layer

    def test_packed_linear_computes_with_the_rebuilt_weight(self):
        weight = torch.randn(32, 128) * 0.05
        bias = torch.randn(32) * 0.1
        layer = self._packed_linear(weight, 8, bias)
        x = torch.randn(2, 5, 128)
        expected = torch.nn.functional.linear(x, layer.dense_weight(torch.float32), bias)
        self.assertTrue(torch.equal(layer(x), expected))
        self.assertLess(
            (layer(x) - torch.nn.functional.linear(x, weight, bias)).abs().max().item(), 0.02
        )

    def test_a_low_rank_delta_is_added_to_the_rebuilt_weight(self):
        pw = self.pw
        weight = torch.randn(32, 128) * 0.05
        layer = self._packed_linear(weight, 8)
        down, up = torch.randn(4, 128) * 0.1, torch.randn(32, 4) * 0.1
        base = layer.dense_weight(torch.float32)
        layer.deltas = [pw.LowRankDelta(down, up, 0.5)]
        self.assertTrue(
            torch.allclose(layer.dense_weight(torch.float32), base + 0.5 * up @ down, atol=1e-6)
        )
        x = torch.randn(3, 128)
        self.assertTrue(
            torch.allclose(
                layer(x), torch.nn.functional.linear(x, base + 0.5 * up @ down), atol=1e-5
            )
        )

    def test_packed_embedding_rebuilds_only_the_rows_it_reads(self):
        pw = self.pw
        table = torch.randn(50, 64) * 0.05
        embedding = pw.PackedEmbedding(50, 64, 8)
        embedding.weight, embedding.scales, embedding.biases = pw.quantize_weight(table, 8)
        ids = torch.tensor([[3, 7, 7], [0, 49, 1]])
        out = embedding(ids)
        self.assertEqual(tuple(out.shape), (2, 3, 64))
        dense = pw.dequantize_weight(
            embedding.weight, embedding.scales, embedding.biases, 8, torch.float32
        )
        self.assertTrue(torch.equal(out, dense[ids]))

    def test_a_streamed_layer_outside_its_call_says_so(self):
        layer = self.pw.PackedLinear(64, 8, 8)
        with self.assertRaises(RuntimeError):
            _ = layer.compute_dtype


@unittest.skipUnless(HAS_TORCH, "needs torch")
class TestPageLocked(unittest.TestCase):
    """The bookkeeping of the page-locked allocator, on slabs of ordinary memory (locking needs a
    CUDA build; what is tested here is what is handed out, counted and given back)."""

    MIB = 1 << 20

    def setUp(self):
        from abstractvision.backends import packed_weights as pw

        self.pw = pw
        locked = pw.PageLocked
        self._saved = {
            name: getattr(locked, name)
            for name in (
                "limit_bytes",
                "SLAB_BYTES",
                "used_bytes",
                "held_bytes",
                "unavailable",
                "_slabs",
                "_pieces",
                "_counted",
            )
        }
        self._slab = pw._Slab

        class Slab:
            def __init__(self, size):
                self.buffer = torch.empty(size, dtype=torch.uint8)
                self.size = size
                self.free = [(0, size)]

        pw._Slab = Slab
        locked.limit_bytes = 64 * self.MIB
        locked.SLAB_BYTES = 16 * self.MIB
        locked.used_bytes = locked.held_bytes = locked._counted = 0
        locked.unavailable = False
        locked._slabs, locked._pieces = [], {}

    def tearDown(self):
        self.pw._Slab = self._slab
        for name, value in self._saved.items():
            setattr(self.pw.PageLocked, name, value)

    def test_pieces_share_slabs_and_what_is_locked_is_the_slabs(self):
        locked = self.pw.PageLocked
        pieces = [locked.allocate(3 * self.MIB) for _ in range(5)]
        self.assertTrue(all(piece is not None and piece.numel() == 3 * self.MIB for piece in pieces))
        self.assertEqual(locked.used_bytes, 16 * self.MIB)  # one slab holds the five
        self.assertEqual(locked.held_bytes, 15 * self.MIB)
        self.assertTrue(all(locked.owns(piece) for piece in pieces))
        pieces[0].fill_(7)
        pieces[1].fill_(9)
        self.assertEqual(int(pieces[0].sum()), 7 * 3 * self.MIB)  # pieces do not overlap

    def test_a_freed_piece_is_used_again_and_empty_slabs_are_given_back(self):
        locked = self.pw.PageLocked
        first = locked.allocate(8 * self.MIB)
        second = locked.allocate(8 * self.MIB)
        self.assertEqual(locked.used_bytes, 16 * self.MIB)
        where = first.data_ptr()
        self.assertTrue(locked.free(first))
        self.assertFalse(locked.free(first))  # already given back
        again = locked.allocate(8 * self.MIB)
        self.assertEqual(again.data_ptr(), where)
        self.assertEqual(locked.used_bytes, 16 * self.MIB)
        locked.free(again)
        locked.free(second)
        del first, second, again
        locked.trim()
        self.assertEqual((locked.used_bytes, locked.held_bytes, len(locked._slabs)), (0, 0, 0))

    def test_the_limit_refuses_and_a_request_may_set_a_lower_one(self):
        locked = self.pw.PageLocked
        kept = [locked.allocate(16 * self.MIB) for _ in range(4)]
        self.assertTrue(all(piece is not None for piece in kept))
        self.assertEqual(locked.used_bytes, 64 * self.MIB)
        self.assertIsNone(locked.allocate(self.MIB))  # the limit is reached
        locked.free(kept.pop())
        locked.trim()
        self.assertIsNone(locked.allocate(self.MIB, within=40 * self.MIB))
        self.assertIsNotNone(locked.allocate(self.MIB, within=64 * self.MIB))

    def test_a_slab_is_sized_for_the_pieces_expected(self):
        locked = self.pw.PageLocked
        locked.allocate(self.MIB, expect=1)
        self.assertEqual(locked.used_bytes, self.MIB)
        locked.allocate(self.MIB, expect=3)  # the first slab is full: a slab for three, a power of two
        self.assertEqual(locked.used_bytes, 5 * self.MIB)
        locked.allocate(3 * self.MIB, expect=100)
        self.assertEqual(locked.used_bytes, 5 * self.MIB)  # it fits in the room the second slab has left
        locked.allocate(3 * self.MIB, expect=100)
        self.assertEqual(locked.used_bytes, 21 * self.MIB)  # a new slab, never more than a slab's size

    def test_memory_locked_elsewhere_is_counted_as_the_power_of_two_it_costs(self):
        locked = self.pw.PageLocked
        self.assertTrue(locked.take(3 * self.MIB))
        self.assertEqual(locked.used_bytes, 4 * self.MIB)
        self.assertFalse(locked.take(64 * self.MIB))
        locked.give(3 * self.MIB)
        self.assertEqual(locked.used_bytes, 0)


@unittest.skipUnless(HAS_TORCH, "needs torch")
class TestFiles(unittest.TestCase):
    def setUp(self):
        from abstractvision.backends import packed_weights

        self.pw = packed_weights
        torch.manual_seed(2)
        folder = tempfile.TemporaryDirectory()
        self.folder = Path(folder.name)
        # Registered first, so it runs last: Windows keeps a memory-mapped file until every store
        # that maps it is closed and the tensors that view it are gone.
        self.addCleanup(folder.cleanup)
        self.addCleanup(gc.collect)

    def _write(self, bits=8, shard_bytes=None):
        pw = self.pw
        writer = pw.PackageWriter(
            self.folder, bits, **({"shard_bytes": shard_bytes} if shard_bytes else {})
        )
        self.weight = (torch.randn(16, 128) * 0.04).to(torch.bfloat16)
        self.bias = torch.randn(16).to(torch.bfloat16)
        self.norm = torch.randn(128).to(torch.bfloat16)
        writer.add_packed("block.proj", self.weight, bits, self.bias)
        writer.add("block.norm.weight", self.norm)
        writer.add("head.weight", torch.randn(4, 96))  # 96 inputs: stays as it is
        writer.close()

    def test_a_written_package_has_the_mlx_gen_layout(self):
        self._write()
        index = json.loads((self.folder / "model.safetensors.index.json").read_text())
        self.assertEqual(index["metadata"]["quantization_level"], "8")
        self.assertEqual(
            set(index["weight_map"]),
            {
                "block.proj.weight",
                "block.proj.scales",
                "block.proj.biases",
                "block.proj.bias",
                "block.norm.weight",
                "head.weight",
            },
        )
        with open(self.folder / "0.safetensors", "rb") as handle:
            (size,) = struct.unpack("<Q", handle.read(8))
            header = json.loads(handle.read(size))
        # Levels are uint32 words, `inputs * bits / 32` per row; the grid has one pair per 64 inputs.
        self.assertEqual(header["block.proj.weight"]["dtype"], "U32")
        self.assertEqual(header["block.proj.weight"]["shape"], [16, 32])
        self.assertEqual(
            header["block.proj.scales"],
            {**header["block.proj.scales"], "dtype": "BF16", "shape": [16, 2]},
        )
        self.assertEqual(header["__metadata__"]["quantization_level"], "8")

    def test_a_store_reads_what_was_written(self):
        pw = self.pw
        self._write(bits=6)
        store = pw.TensorStore.open(self.folder)
        self.addCleanup(store.close)
        self.assertTrue(store.is_package)
        self.assertEqual(store.stored_bits, 6)
        self.assertTrue(store.is_packed("block.proj"))
        self.assertFalse(store.is_packed("head"))
        self.assertEqual(store.bits_of("block.proj"), 6)
        packed, scales, biases = pw.quantize_weight(self.weight, 6)
        self.assertTrue(
            torch.equal(store.get("block.proj.weight"), packed)
        )  # the bytes of the words
        self.assertTrue(torch.equal(store.get("block.proj.scales"), scales))
        self.assertTrue(torch.equal(store.get("block.norm.weight"), self.norm))
        self.assertEqual(store.dtype_name("block.proj.weight"), "U32")

    def test_shards_split_at_the_size_limit_and_are_read_in_order(self):
        pw = self.pw
        self._write(shard_bytes=1024)
        self.assertGreater(len(list(self.folder.glob("*.safetensors"))), 1)
        store = pw.TensorStore.open(self.folder)
        self.addCleanup(store.close)
        self.assertTrue(torch.equal(store.get("block.norm.weight"), self.norm))
        self.assertEqual(
            [file.path.name for file in store.files][:2], ["0.safetensors", "1.safetensors"]
        )

    def test_modules_take_their_tensors_from_a_store_and_give_them_back(self):
        pw = self.pw
        self._write()
        store = pw.TensorStore.open(self.folder)
        self.addCleanup(store.close)

        class Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = torch.nn.Linear(128, 16)
                self.norm = torch.nn.LayerNorm(128, bias=False)

        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.block = Block()
                self.head = torch.nn.Linear(96, 4, bias=False)

        model = Model()
        self.assertEqual(pw.pack_linears(model, store), ["block.proj"])
        self.assertIsInstance(model.block.proj, pw.PackedLinear)
        self.assertIsInstance(model.head, torch.nn.Linear)  # not packed in the store: left alone
        held = pw.load_tensors(model, store, "", "cpu")
        self.assertEqual(held, store.nbytes())
        x = torch.randn(2, 128, dtype=torch.bfloat16)
        expected = torch.nn.functional.linear(
            x,
            pw.dequantize_weight(*pw.quantize_weight(self.weight, 8), 8, torch.bfloat16),
            self.bias,
        )
        self.assertTrue(torch.equal(model.block.proj(x), expected))
        pw.release_tensors(model)
        self.assertIsNone(model.block.proj.weight)
        self.assertTrue(model.head.weight.is_meta)  # the shape stays for the next load
        self.assertIsNone(pw.module_device(model))
        pw.load_tensors(model, store, "", "cpu")
        self.assertTrue(torch.equal(model.block.proj(x), expected))

    def test_a_missing_tensor_names_itself(self):
        pw = self.pw
        self._write()
        store = pw.TensorStore.open(self.folder)
        self.addCleanup(store.close)
        with self.assertRaises(KeyError) as caught:
            pw.load_tensors(torch.nn.Linear(8, 8), store, "absent.", "cpu")
        self.assertIn("absent.weight", str(caught.exception))

    def test_a_file_replaced_after_loading_is_refused(self):
        pw = self.pw
        self._write()
        store = pw.TensorStore.open(self.folder)
        store.require_unchanged()
        store.close()
        with open(self.folder / "0.safetensors", "ab") as handle:
            handle.write(b"\0")
        with self.assertRaises(RuntimeError):
            store.require_unchanged()


if __name__ == "__main__":
    unittest.main()
