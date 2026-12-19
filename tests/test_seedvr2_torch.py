"""SeedVR2 on PyTorch from MLX-Gen packages: component invariants and a miniature package.

There is no PyTorch reference of SeedVR2 here: the tests check the invariants of the port (window
partition, rotary embeddings, causal convolutions and slicing, the autoencoder's shapes, the grouped
window attention against MLX-Gen's one-window-at-a-time loop) and run a random-weight package end to
end at 16 and 8 bits, on the CPU.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

try:
    import numpy as np
    import torch
    from PIL import Image
except ImportError:  # the processor-only CI job has no torch
    raise unittest.SkipTest("SeedVR2 on PyTorch needs torch, numpy and Pillow") from None

from abstractvision.backends import seedvr2_torch as sv
from abstractvision.backends import seedvr2_torch_nets as nets

try:
    from tests import _seedvr2_tiny as tiny
except ImportError:  # run from the tests folder
    import _seedvr2_tiny as tiny


def _image(size=(32, 32), seed=0) -> Image.Image:
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0 : size[1], 0 : size[0]]
    base = np.stack([x * 255 / size[0], y * 255 / size[1], (x + y) * 127 / sum(size)], axis=-1)
    noise = rng.normal(0, 12, base.shape)
    return Image.fromarray(np.clip(base + noise, 0, 255).astype("uint8"))


class WindowTests(unittest.TestCase):
    def test_partition_is_a_permutation_and_round_trips(self):
        for size in ((1, 24, 24), (5, 30, 50), (13, 45, 80), (1, 1, 1), (3, 7, 61)):
            for shift in (False, True):
                order, shapes = nets.window_partition(size, (4, 3, 3), shift)
                total = size[0] * size[1] * size[2]
                self.assertEqual(sorted(order.tolist()), list(range(total)))
                self.assertEqual(sum(t * h * w for t, h, w in shapes), total)
                tokens = torch.randn(total, 3)
                restored = torch.empty_like(tokens)
                restored[order] = tokens[order]
                self.assertTrue(torch.equal(restored, tokens))
                self.assertTrue(torch.equal(tokens[order][torch.argsort(order)], tokens))

    def test_windows_by_hand(self):
        # 24 x 24 tokens: scaled to 60 x 60, three windows of 20 per side: 20 + 4.
        windows = nets.make_windows((1, 24, 24), (4, 3, 3), shift=False)
        sizes = [(s[1].stop - s[1].start, s[2].stop - s[2].start) for s in windows]
        self.assertEqual(sizes, [(20, 20), (4, 20), (20, 4), (4, 4)])
        # Shifted by half a window: 10 + 14 per side.
        windows = nets.make_windows((1, 24, 24), (4, 3, 3), shift=True)
        sizes = [(s[1].stop - s[1].start, s[2].stop - s[2].start) for s in windows]
        self.assertEqual(sizes, [(10, 10), (14, 10), (10, 14), (14, 14)])
        # The 45 x 80 grid the window sizes are scaled from: 15 x 27 windows, time in 4 parts.
        windows = nets.make_windows((13, 45, 80), (4, 3, 3), shift=False)
        self.assertEqual(len(windows), 3 * 3 * 4)
        first = windows[0]
        self.assertEqual((first[0].stop, first[1].stop, first[2].stop), (4, 15, 27))
        # One window when the grid is smaller than one.
        self.assertEqual(len(nets.make_windows((1, 4, 4), (4, 3, 3), shift=True)), 1)


class RotaryTests(unittest.TestCase):
    def test_shapes_and_positions(self):
        freqs = nets.build_freqs("lang", 42)
        self.assertEqual(tuple(freqs.shape), (21,))
        angles = nets.video_window_angles((2, 3, 4), freqs, video_freqs_for="lang", txt_len=58)
        self.assertEqual(tuple(angles.shape), (24, 126))
        # Token 0: time 58 (after the text), height 0, width 0; pairs interleaved.
        expected_t = (58 * freqs).repeat_interleave(2)
        self.assertTrue(torch.allclose(angles[0, :42], expected_t))
        self.assertTrue(torch.equal(angles[0, 42:], torch.zeros(84)))
        # Token (t=1, h=2, w=3) is the last one.
        self.assertTrue(torch.allclose(angles[-1, 42:84], (2 * freqs).repeat_interleave(2)))
        self.assertTrue(torch.allclose(angles[-1, 84:], (3 * freqs).repeat_interleave(2)))
        text = nets.text_angles(58, freqs, "lang")
        self.assertEqual(tuple(text.shape), (58, 126))
        self.assertTrue(torch.equal(text[:, :42], text[:, 42:84]))
        pixel = nets.video_window_angles(
            (1, 5, 5), nets.build_freqs("pixel", 21), video_freqs_for="pixel", txt_len=None
        )
        self.assertEqual(tuple(pixel.shape), (25, 60))
        self.assertTrue(
            torch.allclose(
                pixel[0, 20:40], (-1 * nets.build_freqs("pixel", 21)).repeat_interleave(2)
            )
        )

    def test_rotation_keeps_norms_tail_and_relative_positions(self):
        freqs = nets.build_freqs("lang", 42)
        angles = nets.video_window_angles((1, 6, 6), freqs, video_freqs_for="lang", txt_len=None)
        x = torch.randn(36, 2, 128)
        y = nets.apply_rotary(x, angles.cos(), angles.sin())
        self.assertTrue(torch.equal(y[..., 126:], x[..., 126:]))
        pairs_x = x[..., :126].reshape(36, 2, 63, 2).norm(dim=-1)
        pairs_y = y[..., :126].reshape(36, 2, 63, 2).norm(dim=-1)
        self.assertTrue(torch.allclose(pairs_x, pairs_y, atol=1e-5))
        # The same q and k at grid offsets (0,1)->(1,2) and (2,3)->(3,4): equal scores.
        q, k = torch.randn(128), torch.randn(128)
        rows = torch.stack([q, k, q, k])[:, None]
        at = angles[[0 * 6 + 1, 1 * 6 + 2, 2 * 6 + 3, 3 * 6 + 4]]
        r = nets.apply_rotary(rows, at.cos(), at.sin())[:, 0]
        self.assertAlmostEqual(float(r[0] @ r[1]), float(r[2] @ r[3]), places=3)


class CausalConvTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)

    def _conv(self, **kwargs):
        conv = nets.CausalConv3d(4, 6, **kwargs)
        with torch.no_grad():
            conv.weight.normal_()
            conv.bias.normal_()
        return conv

    def test_first_frame_repeated_in_front(self):
        conv = self._conv(kernel_size=3, stride=1, padding=1)
        x = torch.randn(1, 4, 5, 8, 8)
        out = conv(x)
        self.assertEqual(tuple(out.shape), (1, 6, 5, 8, 8))
        padded = torch.cat((x[:, :, :1], x[:, :, :1], x), dim=2)
        self.assertTrue(
            torch.allclose(
                out,
                torch.nn.functional.conv3d(padded, conv.weight, conv.bias, 1, (0, 1, 1)),
                atol=1e-5,
            )
        )
        # Causal: a later frame changes nothing before it.
        changed = x.clone()
        changed[:, :, 3] += 1.0
        self.assertTrue(torch.allclose(conv(changed)[:, :, :3], out[:, :, :3], atol=1e-6))
        self.assertFalse(torch.allclose(conv(changed)[:, :, 3], out[:, :, 3]))

    def test_single_frame_shortcut_equals_the_padded_convolution(self):
        for kwargs in (
            {"kernel_size": 3, "stride": 1, "padding": 1},
            {"kernel_size": (3, 3, 3), "stride": (2, 2, 2), "padding": (1, 0, 0)},
        ):
            conv = self._conv(**kwargs)
            x = torch.randn(1, 4, 1, 9, 9)
            fast = conv(x, nets.MemoryState.DISABLED)
            full = conv(x, nets.MemoryState.INITIALIZING)  # the general path
            self.assertEqual(fast.shape, full.shape)
            self.assertTrue(torch.allclose(fast, full, atol=1e-5))

    def test_temporal_stride_and_slicing_with_memory(self):
        for kwargs in (
            {"kernel_size": 3, "stride": 1, "padding": 1},
            {"kernel_size": (3, 3, 3), "stride": (2, 1, 1), "padding": (1, 1, 1)},
        ):
            conv = self._conv(**kwargs)
            x = torch.randn(1, 4, 9, 6, 6)
            whole = conv(x, nets.MemoryState.DISABLED)
            parts = [
                conv(x[:, :, :5], nets.MemoryState.INITIALIZING),
                conv(x[:, :, 5:9], nets.MemoryState.ACTIVE),
            ]
            self.assertTrue(torch.allclose(torch.cat(parts, dim=2), whole, atol=1e-5))
        self.assertEqual(whole.shape[2], 5)  # stride 2 in time: 1 + (9 - 1) / 2

    def test_downsample_pads_right_and_bottom(self):
        down = nets.Downsample3D(32, spatial_only=True)
        with torch.no_grad():
            down.conv.weight.normal_()
        self.assertEqual(tuple(down(torch.randn(1, 32, 1, 16, 16)).shape), (1, 32, 1, 8, 8))


class AutoencoderTests(unittest.TestCase):
    def test_encode_decode_shapes(self):
        _, vae = tiny.build_networks("3b")
        with torch.inference_mode():
            image = torch.rand(1, 3, 1, 32, 48) * 2 - 1
            latent = vae.encode(image)
            self.assertEqual(tuple(latent.shape), (1, 16, 1, 4, 6))
            self.assertEqual(tuple(vae.decode(latent).shape), (1, 3, 1, 32, 48))
            clip = torch.rand(1, 3, 9, 16, 16) * 2 - 1  # sliced: 5 frames, then 4
            latent = vae.encode(clip)
            self.assertEqual(tuple(latent.shape), (1, 16, 3, 2, 2))
            self.assertEqual(tuple(vae.decode(latent).shape), (1, 3, 9, 16, 16))
            for module in vae.modules():
                if isinstance(module, nets.CausalConv3d):
                    self.assertIsNone(module.memory)

    def test_conv_layout_on_load(self):
        mlx = torch.arange(2 * 3 * 3 * 3 * 4.0).reshape(2, 3, 3, 3, 4)  # (out, kT, kH, kW, in)
        torch_layout = nets.conv_weight_to_torch("x.weight", mlx)
        self.assertEqual(tuple(torch_layout.shape), (2, 4, 3, 3, 3))
        self.assertEqual(float(torch_layout[1, 2, 0, 1, 2]), float(mlx[1, 0, 1, 2, 2]))


def _reference_attention(attn: nets.MMAttention, vid, txt, shape, need_text=True):
    """MLX-Gen's MMAttention, one window at a time (`_window_joint_attention` /
    `_window_video_attention_only` / `_global_text_attention`), batch 1."""
    heads, dim = attn.heads, attn.head_dim
    L, Lt = vid.shape[1], txt.shape[1]
    qkv = attn.proj_qkv_vid(vid[0]).reshape(L, 3, heads, dim)
    qkv_t = attn._txt("proj_qkv")(txt[0]).reshape(Lt, 3, heads, dim)
    q, k, v = attn.norm_q_vid(qkv[:, 0]), attn.norm_k_vid(qkv[:, 1]), qkv[:, 2]
    qt, kt, vt = attn._txt("norm_q")(qkv_t[:, 0]), attn._txt("norm_k")(qkv_t[:, 1]), qkv_t[:, 2]
    order, shapes = nets.window_partition(shape, attn.window, attn.shift)
    freqs = attn.rope.freqs.detach().float()
    if attn.rope_on_text:
        text = nets.text_angles(Lt, freqs, attn.rope.text_freqs_for)
        qt_r, kt_r = (
            nets.apply_rotary(qt, text.cos(), text.sin()),
            nets.apply_rotary(kt, text.cos(), text.sin()),
        )
    else:
        qt_r, kt_r = qt, kt
    vid_parts, txt_parts, offset = [], [], 0
    for window_shape in shapes:
        n = window_shape[0] * window_shape[1] * window_shape[2]
        idx = order[offset : offset + n]
        angles = nets.video_window_angles(
            window_shape, freqs, video_freqs_for=attn.rope.freqs_for,
            txt_len=Lt if attn.rope_on_text else None, text_freqs_for=attn.rope.text_freqs_for,
        )  # fmt: skip
        qw = nets.apply_rotary(q[idx], angles.cos(), angles.sin())
        kw = nets.apply_rotary(k[idx], angles.cos(), angles.sin())
        out = nets.attention(
            torch.cat((qw, qt_r))[None],
            torch.cat((kw, kt_r))[None],
            torch.cat((v[idx], vt))[None],
            attn.scale,
        )[0]
        vid_parts.append(out[:n])
        txt_parts.append(out[n:])
        offset += n
    windowed = torch.cat(vid_parts)
    vid_out = torch.empty_like(windowed)
    vid_out[order] = windowed
    vid_out = attn.proj_out_vid(vid_out.reshape(L, -1))
    if attn.text_attention_mode == "window_pool":
        txt_out = torch.stack(txt_parts).mean(dim=0)
    else:
        txt_out = nets.attention(
            qt[None], torch.cat((k, kt))[None], torch.cat((v, vt))[None], attn.scale
        )[0]
    return vid_out, attn._txt("proj_out")(txt_out.reshape(Lt, -1))


class TransformerTests(unittest.TestCase):
    def test_grouped_windows_match_one_window_at_a_time(self):
        for style in ("3b", "7b"):
            transformer, _ = tiny.build_networks(style)
            config = transformer.config
            for block in transformer.blocks:
                attn = block.attn
                shape = (2, 24, 24)  # several windows of two sizes, shifted every other block
                torch.manual_seed(1)
                vid = torch.randn(1, shape[0] * shape[1] * shape[2], config.vid_dim)
                txt = torch.randn(1, 7, config.vid_dim)
                plan = nets.plan_windows(
                    shape, config.window, attn.shift, attn.rope,
                    rope_on_text=config.rope_on_text, txt_len=7, device=torch.device("cpu"),
                )  # fmt: skip
                self.assertGreater(plan.windows, 1)
                with torch.inference_mode():
                    got_vid, got_txt = attn(vid, txt, plan)
                    want_vid, want_txt = _reference_attention(attn, vid, txt, shape)
                self.assertTrue(torch.allclose(got_vid[0], want_vid, atol=1e-4), style)
                self.assertTrue(torch.allclose(got_txt[0], want_txt, atol=1e-4), style)

    def test_forward_shape(self):
        transformer, _ = tiny.build_networks("3b")
        with torch.inference_mode():
            out = transformer(
                torch.randn(1, 33, 3, 8, 12), torch.randn(1, 5, 64), torch.tensor([1000.0])
            )
        self.assertEqual(tuple(out.shape), (1, 16, 3, 8, 12))

    def test_euler_schedule(self):
        self.assertEqual(sv.euler_timesteps(1), [1000.0, 0.0])
        self.assertEqual(sv.euler_timesteps(4), [1000.0, 750.0, 500.0, 250.0, 0.0])
        latents, prediction = torch.full((2,), 3.0), torch.full((2,), 1.0)
        self.assertTrue(
            torch.equal(sv.euler_step(prediction, latents, 1000.0, 0.0), torch.full((2,), 2.0))
        )
        # t=1000 -> s=500: x0 = 2, noise = 3, half way.
        self.assertTrue(
            torch.allclose(sv.euler_step(prediction, latents, 1000.0, 500.0), torch.full((2,), 2.5))
        )


class PreprocessTests(unittest.TestCase):
    def test_resolution_and_padding(self):
        self.assertEqual(sv.parse_resolution(None, default=384), 384)
        self.assertEqual(sv.parse_resolution("2x", default=384), sv.Scale(2.0))
        self.assertEqual(sv.parse_resolution("512", default=384), 512)
        with self.assertRaises(ValueError):
            sv.parse_resolution("big", default=384)
        pixels, h, w = sv.preprocess_image(_image((30, 20)), 40, 0.0)
        self.assertEqual((h, w), (40, 60))
        self.assertEqual(tuple(pixels.shape), (1, 3, 48, 64))
        self.assertLessEqual(float(pixels.abs().max()), 1.0)
        self.assertEqual(sv.resolved_video_frame_size((50, 30), sv.Scale(1)), (16, 48))

    def test_video_chunk_plan(self):
        self.assertEqual(sv.video_chunking(30, None, None), (33, 0))
        self.assertEqual(sv.video_chunking(100, None, None), (49, 16))
        with self.assertRaises(ValueError):
            sv.video_chunking(100, 21, 8)  # under MLX-Gen's 29-frame floor
        plan = sv.plan_video_chunks(100, 49, 16)
        outputs = 0
        for chunk in plan:
            self.assertEqual(chunk.input_start_frame + chunk.trim_leading_context_frames, outputs)
            self.assertEqual(chunk.target_input_frame_count, 49)
            outputs += chunk.output_frame_count
        self.assertEqual(outputs, 100)
        self.assertEqual([c.output_frame_count for c in plan], [32, 32, 32, 4])
        self.assertEqual(sv.padded_video_frame_count(6), 9)
        self.assertEqual(sv.latent_video_frame_count(9), 3)

    def test_wavelet_keeps_the_style_colours(self):
        rng = np.random.default_rng(0)
        style = np.clip(rng.normal(0.3, 0.1, (1, 3, 64, 64)), -1, 1).astype(np.float32)
        content = np.clip(style - 0.4 + rng.normal(0, 0.05, style.shape), -1, 1).astype(np.float32)
        out = sv.color_correct(content, style, "wavelet")
        self.assertLess(abs(float(out.mean() - style.mean())), 0.02)
        self.assertEqual(out.shape, content.shape)
        self.assertTrue(np.array_equal(sv.color_correct(content, style, "off"), content))
        self.assertEqual(sv.color_correct(content, style, "lab").shape, content.shape)


class PackageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._dir = tempfile.TemporaryDirectory()
        root = Path(cls._dir.name)
        networks = tiny.build_networks("3b")
        cls.networks = networks
        cls.fp16 = tiny.write_package(root / "fp16", None, networks=networks)
        cls.q8 = tiny.write_package(root / "q8", 8, networks=networks)
        cls.style7 = tiny.write_package(root / "s7", 8, style="7b")

    @classmethod
    def tearDownClass(cls):
        cls._dir.cleanup()

    def _pipe(self, folder):
        pipe = sv.SeedVR2TorchPipeline.from_pretrained(str(folder)).to("cpu")
        self.addCleanup(pipe.unload)
        return pipe

    def test_the_diffusers_backend_upscales_from_the_package(self):
        import io

        from abstractvision.backends import huggingface_diffusers as hd
        from abstractvision.types import ImageUpscaleRequest

        backend = hd.HuggingFaceDiffusersVisionBackend(
            config=hd.HuggingFaceDiffusersBackendConfig(model_id=str(self.q8), device="cpu")
        )
        self.addCleanup(backend.unload)
        self.assertEqual(backend.get_capabilities().supported_tasks, ["image_upscale"])
        buffer = io.BytesIO()
        _image().save(buffer, format="PNG")
        asset = backend.upscale_image(
            ImageUpscaleRequest(image=buffer.getvalue(), resolution="2x", seed=1)
        )
        self.assertEqual(Image.open(io.BytesIO(asset.data)).size, (64, 64))
        self.assertEqual(asset.metadata["task"], "image_upscale")

    def test_load_reads_the_package_layout(self):
        from abstractvision.backends import packed_weights as pw

        pipe = self._pipe(self.q8)
        self.assertEqual(pipe.compute_dtype, torch.float32)
        self.assertEqual(pipe.transformer_config, tiny.configs("3b")[0])
        packed = [m for m in pipe.transformer.modules() if isinstance(m, pw.PackedLinear)]
        self.assertTrue(packed and all(m.bits == 8 for m in packed))
        self.assertIsInstance(
            pipe.transformer.vid_in.proj, torch.nn.Linear
        )  # 132 inputs: not packed
        self.assertEqual(pipe.transformer.blocks[0].attn.rope.freqs.dtype, torch.float32)
        # The loaded 16-bit transformer computes what the written one does.
        ref, _ = self.networks
        inputs = (torch.randn(1, 33, 1, 8, 8), torch.randn(1, 6, 64), torch.tensor([1000.0]))
        with torch.inference_mode():
            want = ref(*inputs)
            got16 = self._pipe(self.fp16).transformer(*inputs)
            got8 = pipe.transformer(*inputs)
        self.assertLess(float((got16 - want).abs().max()), 2e-2)  # float16 storage
        relative = float((got8 - got16).norm() / got16.norm())
        self.assertLess(relative, 0.02)

    def test_upscale_size_determinism_and_8bit_closeness(self):
        source = _image((32, 32))
        pipe16, pipe8 = self._pipe(self.fp16), self._pipe(self.q8)
        a = pipe8.upscale_image(source, resolution="2x", seed=7)
        self.assertEqual(a.size, (64, 64))
        self.assertEqual(pipe8.timings["steps"], 1)
        self.assertEqual(pipe8.timings["steps_mode"], "auto")
        b = pipe8.upscale_image(source, resolution="2x", seed=7)
        c = pipe8.upscale_image(source, resolution="2x", seed=8)
        self.assertTrue(np.array_equal(np.asarray(a), np.asarray(b)))
        self.assertFalse(np.array_equal(np.asarray(a), np.asarray(c)))
        full = pipe16.upscale_image(source, resolution="2x", seed=7)
        difference = np.abs(np.asarray(a, dtype=np.float32) - np.asarray(full, dtype=np.float32))
        self.assertLess(float(difference.mean()), 2.0)  # out of 255
        # A short edge that is not a multiple of 16: padded for the networks, cropped back.
        self.assertEqual(
            pipe8.upscale_image(_image((30, 20)), resolution=40, seed=1, steps=2).size, (60, 40)
        )
        self.assertEqual(pipe8.timings["steps"], 2)
        # MLX-Gen's default size: a 384 short edge.
        self.assertEqual(
            pipe8.upscale_image(_image((24, 16)), seed=1, color_correction="off").size, (576, 384)
        )

    def test_bfloat16_runs_as_on_cuda(self):
        # The CUDA dtype, on the CPU: every op takes bfloat16 inputs with float32 where it should.
        pipe = sv.SeedVR2TorchPipeline.from_pretrained(str(self.q8), torch_dtype="bfloat16").to(
            "cpu"
        )
        self.addCleanup(pipe.unload)
        self.assertEqual(pipe.compute_dtype, torch.bfloat16)
        source = _image((32, 32))
        low = np.asarray(pipe.upscale_image(source, resolution="2x", seed=7), dtype=np.float32)
        full = np.asarray(
            self._pipe(self.q8).upscale_image(source, resolution="2x", seed=7), dtype=np.float32
        )
        self.assertLess(float(np.abs(low - full).mean()), 4.0)

    def test_7b_style_package(self):
        pipe = self._pipe(self.style7)
        self.assertEqual(pipe.transformer_config.text_attention_mode, "global_text")
        out = pipe.upscale_image(_image((16, 16)), resolution=32, seed=3)
        self.assertEqual(out.size, (32, 32))

    def test_video(self):
        pipe = self._pipe(self.q8)
        frames = [_image((20, 16), seed=i) for i in range(6)]
        out = pipe.restore_video(frames, seed=2)
        self.assertEqual(len(out), 6)
        self.assertEqual(out[0].size, (16, 16))  # 1x, center-cropped to a multiple of 16
        frames = [_image((16, 16), seed=i) for i in range(40)]
        seen = []
        out = pipe.restore_video(
            frames, seed=2, chunk_size=29, chunk_overlap=8, on_frames=seen.append
        )
        self.assertEqual(len(out), 40)
        self.assertEqual(pipe.timings["chunks"], 2)
        self.assertEqual([len(part) for part in seen], [20, 20])

    def test_missing_text_embedding_is_explained(self):
        folder = Path(self._dir.name) / "no_text"
        tiny.write_package(folder, 8)
        (folder / "pos_emb.safetensors").unlink()
        pipe = self._pipe(folder)
        # Only the package folder is searched (not an installed MLX-Gen or the environment).
        only_package = mock.patch.object(
            sv,
            "text_embedding_candidates",
            lambda root: [Path(root) / name for name in sv.TEXT_EMBEDDING_FILES],
        )
        no_vendor = mock.patch.object(sv, "vendor_text_embedding", lambda *args: None)
        with only_package, no_vendor, self.assertRaises(FileNotFoundError) as caught:
            pipe.upscale_image(_image(), resolution=32, seed=0)
        self.assertIn("hf download ByteDance-Seed/SeedVR2-3B pos_emb.pt", str(caught.exception))
        embedding = torch.randn(58, 64)
        pipe = sv.SeedVR2TorchPipeline.from_pretrained(str(folder), text_embedding=embedding).to(
            "cpu"
        )
        self.addCleanup(pipe.unload)
        self.assertEqual(pipe.upscale_image(_image(), resolution=32, seed=0).size, (32, 32))

    def test_the_vendor_embedding_is_fetched_only_when_downloads_are_allowed(self):
        calls = []

        def fake_download(repo, name, local_files_only=False):
            calls.append((repo, name, local_files_only))
            if local_files_only:
                raise FileNotFoundError(name)
            return "C:/cache/pos_emb.pt"

        with mock.patch("huggingface_hub.hf_hub_download", fake_download):
            self.assertIsNone(sv.vendor_text_embedding())
            self.assertEqual(calls, [("ByteDance-Seed/SeedVR2-3B", "pos_emb.pt", True)])
            self.assertEqual(sv.vendor_text_embedding(True), Path("C:/cache/pos_emb.pt"))
            self.assertEqual(calls[-1], ("ByteDance-Seed/SeedVR2-3B", "pos_emb.pt", False))


if __name__ == "__main__":
    unittest.main()
