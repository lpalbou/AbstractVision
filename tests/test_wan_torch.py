"""Wan 2.2 on PyTorch, on miniature snapshots (real architecture, random weights, CPU).

The reference is the vendor Diffusers pipeline run on the same snapshot: whole clips must come
out the same for the three model kinds, with and without guidance, with and without a keyframe.
The rest checks what this runtime adds: packages, where the transformer waits and which device
computes what, adapters, and the request rules.
"""

from __future__ import annotations

import gc
import json
import shutil
import tempfile
import unittest
from pathlib import Path

try:
    import numpy as np
    import torch
    from PIL import Image
except ImportError:  # the base CI job has none of them
    np = torch = Image = None

from abstractvision.backends import wan_torch as wan
from abstractvision.errors import CapabilityNotSupportedError

try:
    from tests import _wan_tiny as tiny
except ImportError:  # run as a script from the tests folder
    import _wan_tiny as tiny


def _has_runtime() -> bool:
    if torch is None:
        return False
    try:
        import accelerate  # noqa: F401
        from diffusers import WanImageToVideoPipeline, WanPipeline  # noqa: F401
        from transformers import UMT5EncoderModel  # noqa: F401
    except Exception:
        return False
    return True


HAS_RUNTIME = _has_runtime()
PROMPT = "a red fox trots through fresh snow in birch forest at dawn"
NEGATIVE = "blurry static low quality"
CLIPS = {
    "ti2v-5b": {"height": 64, "width": 96, "num_frames": 9, "steps": 4},
    "t2v-a14b": {"height": 48, "width": 64, "num_frames": 9, "steps": 4},
    "i2v-a14b": {"height": 48, "width": 64, "num_frames": 9, "steps": 4},
}
# (kind, with a keyframe): the four routes of the three models.
ROUTES = (("ti2v-5b", False), ("ti2v-5b", True), ("t2v-a14b", False), ("i2v-a14b", True))


def _frames(output) -> np.ndarray:
    return np.stack([np.asarray(frame) for frame in output.frames]).astype(np.int16)


def _delta(a, b) -> int:
    return int(np.abs(a - b).max())


class TestNames(unittest.TestCase):
    def test_defaults_are_the_mlx_gen_entries(self):
        expected = {
            "wan2.2-ti2v-5b": (1280, 704, 81, 50, 24, 5.0, None, 5.0, None),
            "wan2.2-t2v-a14b": (1280, 720, 81, 40, 16, 4.0, 3.0, 3.0, 0.875),
            "wan2.2-i2v-a14b": (1280, 720, 81, 40, 16, 3.5, 3.5, 3.0, 0.9),
        }
        self.assertEqual(sorted(wan.WAN_KINDS), sorted(expected))
        for key, values in expected.items():
            kind = wan.WAN_KINDS[key]
            self.assertEqual(
                (
                    kind.width,
                    kind.height,
                    kind.num_frames,
                    kind.steps,
                    kind.fps,
                    kind.guidance_scale,
                    kind.guidance_scale_2,
                    kind.flow_shift,
                    kind.boundary_ratio,
                ),
                values,
                key,
            )
        self.assertEqual(
            [wan.WAN_KINDS[key].image for key in expected], ["optional", "never", "required"]
        )

    def test_presets_are_the_official_configurations(self):
        five, text, image = (
            wan.WAN_KINDS[key].transformer
            for key in ("wan2.2-ti2v-5b", "wan2.2-t2v-a14b", "wan2.2-i2v-a14b")
        )
        self.assertEqual(
            [
                (c["num_layers"], c["num_attention_heads"], c["ffn_dim"], c["in_channels"])
                for c in (five, text, image)
            ],
            [(30, 24, 14336, 48), (40, 40, 13824, 16), (40, 40, 13824, 36)],
        )
        self.assertEqual((image["out_channels"], five["out_channels"]), (16, 48))
        new, old = wan.WAN_AUTOENCODERS["wan2.2"], wan.WAN_AUTOENCODERS["wan2.1"]
        self.assertEqual((new["z_dim"], new["base_dim"], new["decoder_base_dim"]), (48, 160, 256))
        self.assertEqual((old["z_dim"], old["base_dim"], old["decoder_base_dim"]), (16, 96, None))
        self.assertEqual((len(new["latents_std"]), len(old["latents_mean"])), (48, 16))
        self.assertEqual(new["latents_mean"], tiny.WAN22_LATENTS_MEAN)
        self.assertEqual(old["latents_std"], tiny.WAN21_LATENTS_STD)

    def test_a_name_means_wan_only_exactly(self):
        handles = wan.WanTorchPipeline.handles
        for name in (
            "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
            "AbstractFramework/wan2.2-i2v-a14b-diffusers-8bit",
            "abstractframework/wan2.2-t2v-a14b-diffusers-bf16",
            "wan2.2-ti2v-5b",
        ):
            self.assertTrue(handles(name), name)
        for name in ("Wan-AI/Wan2.1-T2V-14B-Diffusers", "someone/wan2.2-ti2v-5b", "", None):
            self.assertFalse(handles(name), name)

    def test_a_folder_is_recognised_by_its_model_index(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.assertFalse(wan.WanTorchPipeline.handles(root))
            for index, key in (
                ({"_class_name": "WanPipeline", "expand_timesteps": True}, "wan2.2-ti2v-5b"),
                ({"_class_name": "WanPipeline", "boundary_ratio": 0.875}, "wan2.2-t2v-a14b"),
                (
                    {"_class_name": "WanImageToVideoPipeline", "boundary_ratio": 0.9},
                    "wan2.2-i2v-a14b",
                ),
                # Wan 2.1: one transformer, one timestep per clip. Another runtime's model.
                ({"_class_name": "WanPipeline", "boundary_ratio": None}, None),
                ({"_class_name": "MiniMaxH3ModularPipeline", "expand_timesteps": True}, None),
            ):
                (root / "model_index.json").write_text(json.dumps(index), encoding="utf-8")
                kind = wan.wan_kind_of(root)
                self.assertEqual(kind.key if kind else None, key, index)
                self.assertEqual(wan.WanTorchPipeline.handles(root), key is not None)

    def test_a_folder_without_its_components_is_refused_by_name(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with self.assertRaises(FileNotFoundError):
                wan.WanWeights(root)
            (root / "model_index.json").write_text(
                json.dumps({"_class_name": "WanPipeline", "boundary_ratio": 0.875}),
                encoding="utf-8",
            )
            (root / "transformer").mkdir()
            with self.assertRaises(FileNotFoundError) as caught:
                wan.WanWeights(root)
            self.assertIn("transformer_2", str(caught.exception))
            self.assertIn("text_encoder", str(caught.exception))
            (root / "model_index.json").write_text(
                json.dumps({"_class_name": "WanPipeline"}), encoding="utf-8"
            )
            with self.assertRaises(ValueError):
                wan.WanWeights(root)

    def test_package_keys_differ_in_the_feed_forward_only(self):
        key = wan.transformer_package_key
        self.assertEqual(key("blocks.7.ffn.net.0.proj.weight"), "blocks.7.ffn.net.0.weight")
        self.assertEqual(key("blocks.7.ffn.net.2.bias"), "blocks.7.ffn.net.1.bias")
        self.assertEqual(key("blocks.7.ffn.net.2.scales"), "blocks.7.ffn.net.1.scales")
        for same in (
            "blocks.7.attn2.to_out.0.weight",
            "condition_embedder.time_proj.bias",
            "patch_embedding.weight",
            "scale_shift_table",
        ):
            self.assertEqual(key(same), same)

    def test_adapter_names_of_three_layouts_mean_the_same_modules(self):
        path = wan.adapter_module_path
        for name, module in (
            ("blocks.3.attn1.to_q", "blocks.3.attn1.to_q"),
            ("transformer.blocks.3.attn2.to_out.0", "blocks.3.attn2.to_out.0"),
            ("blocks.3.ffn.net.0.proj", "blocks.3.ffn.net.0.proj"),
            ("blocks.3.ffn.net.2", "blocks.3.ffn.net.2"),
            # MLX-Gen's own names for the two feed-forward linears.
            ("blocks.3.ffn.net.0", "blocks.3.ffn.net.0.proj"),
            ("blocks.3.ffn.net.1", "blocks.3.ffn.net.2"),
            ("diffusion_model.blocks.12.self_attn.o", "blocks.12.attn1.to_out.0"),
            ("diffusion_model.blocks.12.cross_attn.k", "blocks.12.attn2.to_k"),
            ("blocks.12.cross_attn.v_img", "blocks.12.attn2.add_v_proj"),
            ("diffusion_model.blocks.12.ffn.0", "blocks.12.ffn.net.0.proj"),
            ("diffusion_model.blocks.12.ffn.2", "blocks.12.ffn.net.2"),
            ("lora_unet_blocks_39_self_attn_q", "blocks.39.attn1.to_q"),
            ("lora_unet_blocks_39_cross_attn_k_img", "blocks.39.attn2.add_k_proj"),
            ("lora_unet_blocks_39_ffn_0", "blocks.39.ffn.net.0.proj"),
            ("lora_unet_blocks_39_ffn_2", "blocks.39.ffn.net.2"),
        ):
            self.assertEqual(path(name), module, name)
        # A name no layout explains is left as it is, and then matches no module.
        self.assertEqual(path("diffusion_model.head.head"), "head.head")
        self.assertEqual(path("lora_unet_blocks_1_norm3"), "lora_unet_blocks_1_norm3")

    def test_blocks_stay_while_a_budget_lasts_and_room_is_kept_for_a_visitor(self):
        place = wan.place_blocks
        self.assertEqual(place([10] * 4, None, 1), ([0] * 4, [True] * 4))
        self.assertEqual(place([10] * 4, None, 2), ([0, 0, 1, 1], [True] * 4))
        self.assertEqual(place([10] * 4, [40], 1)[1], [True] * 4)
        # Not all four stay: room for the one that visits comes off the budget first.
        self.assertEqual(place([10] * 4, [30], 1)[1], [True, True, False, False])
        self.assertEqual(place([10] * 4, [10], 1)[1], [False] * 4)
        self.assertEqual(place([10] * 4, [20, 5], 2), ([0, 0, 1, 1], [True, True, False, False]))
        self.assertEqual(place([10] * 3, None, 2)[0], [0, 0, 1])

    def test_a_transformer_is_copied_when_it_fits_twice_and_split_when_it_does_not(self):
        choose = wan.choose_placement
        self.assertEqual(choose(100, [500], 1), ("single", [0]))
        self.assertEqual(choose(100, None, 2), ("replicas", [0, 1]))
        self.assertEqual(choose(100, [100, 250], 2), ("replicas", [0, 1]))
        self.assertEqual(choose(100, [99, 250], 2), ("split", [0, 1]))
        self.assertEqual(choose(100, [60, 60], 2), ("split", [0, 1]))
        self.assertEqual(choose(100, [20, 150, 150], 3), ("replicas", [1, 2]))
        # With blocks visiting from a host copy, a copy needs `least` bytes, not the whole.
        self.assertEqual(choose(100, [99, 250], 2, 30), ("replicas", [0, 1]))
        self.assertEqual(choose(100, [60, 60], 2, 30), ("replicas", [0, 1]))
        # Short of even that room, a copy per device still needs no more than a split.
        self.assertEqual(choose(100, [60, 20], 2, 30), ("replicas", [0, 1]))
        self.assertEqual(choose(100, [10, 40, 20], 3, 50), ("replicas", [1, 2]))
        self.assertEqual(choose(100, [60, 40, 70], 3, 50), ("replicas", [0, 2]))
        self.assertEqual(choose(100, [60, 150, 150], 3, 50), ("replicas", [1, 2]))

    def test_room_is_kept_for_every_visitor_on_a_device_at_once(self):
        place = wan.place_blocks
        self.assertEqual(place([10] * 4, [30], 1, visitors=2)[1], [True, False, False, False])
        self.assertEqual(place([10] * 4, [40], 1, visitors=2)[1], [True] * 4)
        # Never more room than the device's blocks: two blocks, both visiting, need two.
        self.assertEqual(place([10] * 2, [15], 1, visitors=4)[1], [False, False])

    def test_a_decode_is_tiled_only_when_the_canvas_does_not_fit(self):
        tiles = wan.decode_tiles
        self.assertIsNone(tiles(44, 80, 16, 1280 * 704))
        # Two columns of 640 pixels and the 64-pixel overlap they are blended over.
        self.assertEqual(tiles(44, 80, 16, 704 * 704), (704, 704, 704, 640))
        for budget in (300_000, 150_000, 60_000):
            spec = tiles(44, 80, 16, budget)
            tile_h, tile_w, stride_h, stride_w = spec
            self.assertLessEqual(tile_h * tile_w, budget)
            self.assertIn(tile_h - stride_h, (0, 64))
            self.assertIn(tile_w - stride_w, (0, 64))
            self.assertTrue(all(side % 16 == 0 for side in spec))
        # Not even the smallest tile fits: the smallest is the answer.
        self.assertEqual(tiles(20, 20, 8, 1), (72, 72, 8, 8))


@unittest.skipUnless(
    HAS_RUNTIME, "needs torch, Diffusers with Wan 2.2, Transformers and accelerate"
)
class TestOnTinySnapshots(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stand_in_cleaning = tiny.ensure_prompt_cleaning()
        cls._folder = tempfile.mkdtemp(prefix="abstractvision-wan-")
        cls.roots = {
            kind: tiny.build_snapshot(Path(cls._folder) / kind, kind) for kind in tiny.KINDS
        }
        cls.keyframe = cls._picture()
        cls.pipelines = {
            kind: wan.WanTorchPipeline(root, devices=["cpu"]) for kind, root in cls.roots.items()
        }
        cls.base = {
            route: _frames(cls._generate(cls.pipelines[route[0]], route)) for route in ROUTES
        }
        cls._references = {}
        cls._packages = {}

    @classmethod
    def tearDownClass(cls):
        for pipeline in cls.pipelines.values():
            pipeline.unload()
        cls.pipelines = cls.base = cls._references = None
        gc.collect()
        shutil.rmtree(cls._folder, ignore_errors=True)

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _picture():
        """A 120x80 keyframe with structure: two gradients, a bright block and some noise."""
        rows, columns = np.mgrid[0:80, 0:120]
        picture = np.stack([columns * 2, rows * 3, 255 - columns * 2], axis=-1).astype(np.float64)
        picture[10:40, 15:50] = (250, 240, 30)
        picture += np.random.default_rng(0).normal(0.0, 12.0, picture.shape)
        return Image.fromarray(picture.clip(0, 255).astype(np.uint8))

    @classmethod
    def _generate(cls, pipeline, route, **overrides):
        kind, keyframed = route
        request = {
            "negative_prompt": NEGATIVE,
            "guidance_scale": 4.0,
            "seed": 3,
            **CLIPS[kind],
            **overrides,
        }
        if keyframed:
            request.setdefault("image", cls.keyframe)
        return pipeline.generate(request.pop("prompt", PROMPT), **request)

    def _open(self, root, **options):
        options.setdefault("devices", ["cpu"])
        pipeline = wan.WanTorchPipeline(root, **options)
        self.addCleanup(pipeline.unload)
        return pipeline

    def _vendor(self, route, *, transformers=None, pipeline=None, **overrides):
        """The clip of the vendor pipeline for a route, as the 8-bit pixels it writes."""
        kind, keyframed = route
        if route not in self._references:
            self._references[route] = tiny.load_reference_pipeline(self.roots[kind], keyframed)
        pipeline = pipeline or self._references[route]
        kept = {name: getattr(pipeline, name) for name in (transformers or {})}
        for name, module in (transformers or {}).items():
            setattr(pipeline, name, module)
        clip = dict(CLIPS[kind])
        request = {
            "prompt": PROMPT,
            "negative_prompt": NEGATIVE,
            "guidance_scale": 4.0,
            "num_inference_steps": clip.pop("steps"),
            "generator": torch.Generator().manual_seed(overrides.pop("seed", 3)),
            "output_type": "np",
            **clip,
            **overrides,
        }
        if keyframed:
            request["image"] = self.keyframe
        try:
            video = pipeline(**request).frames[0]
        finally:
            for name, module in kept.items():
                setattr(pipeline, name, module)
        return np.round(video * 255.0).astype(np.int16)

    def _package(self, kind, bits, **options):
        key = (kind, bits, tuple(sorted((name, str(value)) for name, value in options.items())))
        if key not in self._packages:
            target = Path(self._folder) / f"package-{len(self._packages)}"
            self._packages[key] = tiny.write_package(self.roots[kind], target, bits, **options)
        return self._packages[key]

    # ------------------------------------------------------------------ against the vendor pipelines

    def test_clips_match_the_vendor_pipelines(self):
        for route in ROUTES:
            for guidance in (4.0, 1.0):
                with self.subTest(route=route, guidance=guidance):
                    mine = self._generate(self.pipelines[route[0]], route, guidance_scale=guidance)
                    vendor = self._vendor(route, guidance_scale=guidance)
                    self.assertEqual(_frames(mine).shape, vendor.shape)
                    # Frames are compared as the 8-bit pixels both pipelines write.
                    self.assertLessEqual(_delta(_frames(mine), vendor), 1)
                    meta = mine.metadata
                    self.assertEqual(
                        meta["task"], "image_to_video" if route[1] else "text_to_video"
                    )
                    self.assertEqual(meta["guidance"], guidance > 1.0)
                    self.assertEqual((meta["frames"], meta["steps"]), (9, 4))
                    self.assertEqual(len(mine.frames), 9)
                    self.assertEqual(mine.frames[0].size, (meta["width"], meta["height"]))
                    experts = [(e["expert"], e["steps"]) for e in meta["experts"]]
                    if route[0] == "ti2v-5b":
                        self.assertEqual(experts, [("transformer", 4)])
                    else:  # the schedule crosses the boundary: both experts run
                        self.assertEqual(experts, [("transformer", 2), ("transformer_2", 2)])

    def test_a_bfloat16_run_is_the_vendor_s_bfloat16_run(self):
        # The dtype of a CUDA run, on the CPU: bfloat16 weights and activations, with the modules
        # the vendor keeps in float32 (timestep embedder, modulation tables, norms) in float32
        # and a float32 autoencoder.
        for route in ROUTES:
            with self.subTest(route=route):
                reference = tiny.load_reference_pipeline(
                    self.roots[route[0]], route[1], dtype=torch.bfloat16
                )
                self.assertEqual(reference.transformer.dtype, torch.bfloat16)
                self.assertEqual(reference.transformer.scale_shift_table.dtype, torch.float32)
                vendor = self._vendor(route, pipeline=reference)
                for devices in (["cpu"], ["cpu", "cpu"]):
                    pipeline = self._open(
                        self.roots[route[0]], devices=devices, dtype=torch.bfloat16
                    )
                    mine = self._generate(pipeline, route)
                    self.assertLessEqual(_delta(_frames(mine), vendor), 1)
                    self.assertEqual(
                        (mine.metadata["dtype"], mine.metadata["autoencoder_dtype"]),
                        ("bfloat16", "float32"),
                    )
                model = pipeline._transformer("transformer", 0).model
                kept = (
                    model.scale_shift_table,
                    model.blocks[0].scale_shift_table,
                    model.blocks[0].norm2.weight,
                    model.condition_embedder.time_embedder.linear_1.weight,
                )
                self.assertEqual({tensor.dtype for tensor in kept}, {torch.float32})
                self.assertEqual(model.blocks[0].attn1.to_q.weight.dtype, torch.bfloat16)
                self.assertEqual(model.condition_embedder.time_proj.weight.dtype, torch.bfloat16)
                # Rounding to 16 bits is visible, so the comparison tells the two dtypes apart.
                self.assertGreater(_delta(vendor, self.base[route]), 2)

    def test_each_expert_runs_at_its_own_guidance(self):
        for route in (("t2v-a14b", False), ("i2v-a14b", True)):
            with self.subTest(route=route):
                mine = self._generate(
                    self.pipelines[route[0]], route, guidance_scale=4.0, guidance_scale_2=2.0
                )
                vendor = self._vendor(route, guidance_scale=4.0, guidance_scale_2=2.0)
                self.assertLessEqual(_delta(_frames(mine), vendor), 1)
                self.assertGreater(_delta(_frames(mine), self.base[route]), 3)
                self.assertEqual(mine.metadata["guidance_scale_2"], 2.0)

    def test_the_flow_shift_of_a_request_is_the_scheduler_s(self):
        from diffusers import UniPCMultistepScheduler

        route = ("ti2v-5b", False)
        mine = self._generate(self.pipelines["ti2v-5b"], route, flow_shift=2.0)
        reference = tiny.load_reference_pipeline(self.roots["ti2v-5b"])
        reference.scheduler = UniPCMultistepScheduler.from_config(
            reference.scheduler.config, flow_shift=2.0
        )
        vendor = self._vendor(route, pipeline=reference)
        self.assertLessEqual(_delta(_frames(mine), vendor), 1)
        self.assertGreater(_delta(_frames(mine), self.base[route]), 5)

    def test_the_comparison_is_sensitive_to_what_differs(self):
        for route in ROUTES:
            with self.subTest(route=route):
                pipeline, base = self.pipelines[route[0]], self.base[route]
                other_seed = self._generate(pipeline, route, seed=4)
                self.assertGreater(_delta(base, _frames(other_seed)), 50)
                other_prompt = self._generate(pipeline, route, prompt="slow pan over water")
                self.assertGreater(_delta(base, _frames(other_prompt)), 5)
                other_negative = self._generate(pipeline, route, negative_prompt="bright")
                self.assertGreater(_delta(base, _frames(other_negative)), 2)
                unguided = self._generate(pipeline, route, guidance_scale=1.0)
                self.assertGreater(_delta(base, _frames(unguided)), 5)
                again = self._generate(pipeline, route)
                self.assertTrue(np.array_equal(base, _frames(again)))
        other_frame = self.keyframe.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        for route, least in ((("ti2v-5b", True), 50), (("i2v-a14b", True), 10)):
            flipped = self._generate(self.pipelines[route[0]], route, image=other_frame)
            self.assertGreater(_delta(self.base[route], _frames(flipped)), least)

    def test_the_streamed_text_encoder_gives_the_vendor_embeddings(self):
        reference = tiny.load_reference_pipeline(self.roots["ti2v-5b"])
        encoder = wan.WanTextEncoder(self.pipelines["ti2v-5b"].weights, torch.float32)
        with torch.no_grad():
            expected = [
                reference._get_t5_prompt_embeds(prompt=text, max_sequence_length=512)
                for text in (PROMPT, NEGATIVE)
            ]
        both = encoder.encode([PROMPT, NEGATIVE], "cpu")
        self.assertGreater(encoder.last_encode_bytes, 0)
        for mine, theirs in zip(both, expected):
            self.assertEqual(tuple(mine.shape), (1, 512, 64))
            self.assertLess(float((mine - theirs).abs().max()), 1e-5)
            self.assertGreater(float(theirs.std()), 0.01)  # a state worth comparing
        # Rows after the text's own tokens are zeros, as the vendor pads them.
        length = len(reference.tokenizer(PROMPT)["input_ids"])
        self.assertEqual(float(both[0][0, length:].abs().max()), 0.0)
        self.assertGreater(float(both[0][0, length - 1].abs().max()), 0.0)
        # A text seen before costs no pass over the weights; one text alone gives the same rows.
        again = encoder.encode([NEGATIVE], "cpu")
        self.assertEqual(encoder.last_encode_bytes, 0)
        self.assertTrue(torch.equal(again[0], both[1]))
        alone = wan.WanTextEncoder(self.pipelines["ti2v-5b"].weights, torch.float32)
        self.assertLess(float((alone.encode([PROMPT], "cpu")[0] - both[0]).abs().max()), 1e-5)

    # ------------------------------------------------------------------ where the transformer waits

    def test_every_placement_gives_the_same_clip(self):
        probe = wan.WanTransformer(self.pipelines["ti2v-5b"].weights, "transformer", torch.float32)
        whole, block = probe.whole_bytes, probe.block_bytes[0]
        fixed = probe.entry_bytes + probe.exit_bytes
        cases = (
            # devices, budgets, placement, resident blocks per copy
            ("one device", ["cpu"], None, "single", [3]),
            ("a copy per device", ["cpu", "cpu"], [whole, whole], "replicas", [3, 3]),
            ("split in order", ["cpu", "cpu"], [whole - 1, whole - 1], "split", [3]),
            ("split, a block visits", ["cpu", "cpu"], [fixed + block, whole], "split", [1]),
            ("all blocks visit", ["cpu"], [0], "single", [0]),
            ("one visits", ["cpu"], [fixed + 2 * block], "single", [1]),
        )
        for route in (("ti2v-5b", False), ("ti2v-5b", True)):
            for label, devices, budgets, placement, resident in cases:
                with self.subTest(route=route, case=label):
                    pipeline = self._open(
                        self.roots["ti2v-5b"], devices=devices, device_budget_bytes=budgets
                    )
                    out = self._generate(pipeline, route)
                    (expert,) = out.metadata["experts"]
                    self.assertEqual(expert["placement"], placement)
                    self.assertEqual(expert["blocks_resident"], resident)
                    self.assertEqual(expert["blocks_visiting"], [3 - count for count in resident])
                    self.assertEqual(len(expert["devices"]), 2 if placement == "replicas" else 1)
                    self.assertTrue(np.array_equal(_frames(out), self.base[route]), label)

    def test_two_copies_that_do_not_fit_share_one_host_copy_of_their_visitors(self):
        probe = wan.WanTransformer(self.pipelines["ti2v-5b"].weights, "transformer", torch.float32)
        fixed, block = probe.entry_bytes + probe.exit_bytes, probe.block_bytes[0]
        route = ("ti2v-5b", True)
        # Each device keeps one block (and room for the one that visits): blocks 1 and 2 visit
        # both, from one host copy.
        pipeline = self._open(
            self.roots["ti2v-5b"],
            devices=["cpu", "cpu"],
            device_budget_bytes=[fixed + 2 * block] * 2,
        )
        pipeline.stream_replicas = True
        out = self._generate(pipeline, route)
        self.assertTrue(np.array_equal(_frames(out), self.base[route]))
        (expert,) = out.metadata["experts"]
        self.assertEqual(expert["placement"], "replicas")
        self.assertEqual(expert["blocks_resident"], [1, 1])
        host = pipeline._placement.host_blocks
        self.assertEqual(sorted(host.blocks), [1, 2])
        self.assertEqual(expert["host_bytes"], host.nbytes)
        first, second = pipeline._placement.transformers
        shared = {id(t) for _, _, t, _ in second._host_tensors[2]}
        self.assertEqual(shared, {id(t) for _, _, t, _ in first._host_tensors[2]})
        self.assertEqual(shared, {id(t) for t in host.blocks[2].values()})
        # Between calls the slots of a visiting block hold nothing of it.
        self.assertTrue(all(p.is_meta for p in first.model.blocks[1].parameters()))
        # Not streaming, the same budgets split the transformer.
        pipeline.stream_replicas = False
        pipeline.release_transformers()
        out = self._generate(pipeline, route)
        self.assertEqual(out.metadata["experts"][0]["placement"], "split")
        self.assertTrue(np.array_equal(_frames(out), self.base[route]))

    def test_a_failed_evaluation_gives_its_spare_buffers_back(self):
        probe = wan.WanTransformer(self.pipelines["ti2v-5b"].weights, "transformer", torch.float32)
        fixed, block = probe.entry_bytes + probe.exit_bytes, probe.block_bytes[0]
        route = ("ti2v-5b", False)
        # Block 0 stays, blocks 1 and 2 visit; the copy of block 1 starts with the evaluation.
        pipeline = self._open(self.roots["ti2v-5b"], device_budget_bytes=[fixed + 2 * block])
        self._generate(pipeline, route)
        transformer = pipeline._placement.transformers[0]
        self.assertEqual(transformer.resident, [True, False, False])
        # On a CPU no copy lands in a spare buffer; each fetched copy is given a stand-in one.
        spares, fetch = [], transformer._fetch

        def fetched_into_a_spare(index):
            copies, done, _ = fetch(index)
            spares.append(wan._Spare([], [], busy=True))
            return copies, done, spares[-1]

        failing = transformer.model.blocks[0]

        def fail(*args, **kwargs):
            raise RuntimeError("a block failed")

        transformer._fetch = fetched_into_a_spare
        failing.forward = fail
        try:
            with self.assertRaisesRegex(RuntimeError, "a block failed"):
                self._generate(pipeline, route)
        finally:
            del failing.forward
            del transformer._fetch
        # The evaluation failed before block 1 arrived: its buffer is free again.
        self.assertTrue(spares)
        self.assertFalse(any(spare.busy for spare in spares))
        again = self._generate(pipeline, route)
        self.assertTrue(np.array_equal(_frames(again), self.base[route]))

    def test_the_next_expert_s_visitors_are_read_while_the_first_computes(self):
        kind = "t2v-a14b"
        route = (kind, False)
        probe = wan.WanTransformer(self.pipelines[kind].weights, "transformer", torch.float32)
        fixed, block = probe.entry_bytes + probe.exit_bytes, probe.block_bytes[0]
        messages = []
        pipeline = self._open(
            self.roots[kind],
            devices=["cpu", "cpu"],
            device_budget_bytes=[fixed + 2 * block] * 2,
            log=messages.append,
        )
        pipeline.stream_replicas = True
        loads, reads = [], []
        original_load, original_read = wan.WanTransformer.load, wan.WanTransformer.preload_host

        def recorded_load(transformer, *args, **kwargs):
            loads.append((transformer.name, sorted(kwargs["host_blocks"].blocks)))
            return original_load(transformer, *args, **kwargs)

        def recorded_read(transformer, indices, *args, **kwargs):
            import threading

            reads.append((transformer.name, list(indices), threading.current_thread().name))
            return original_read(transformer, indices, *args, **kwargs)

        wan.WanTransformer.load = recorded_load
        wan.WanTransformer.preload_host = recorded_read
        try:
            out = self._generate(pipeline, route)
        finally:
            wan.WanTransformer.load = original_load
            wan.WanTransformer.preload_host = original_read
        self.assertTrue(np.array_equal(_frames(out), self.base[route]))
        self.assertTrue(any("read ahead" in message for message in messages), messages)
        # Each expert's visitors (blocks 1 to 3: each device keeps one) are read once, before
        # its two copies load: the high-noise expert's at its load, the low-noise expert's on a
        # thread of its own while the high-noise expert computes.
        self.assertEqual(
            [(name, indices) for name, indices, _ in reads],
            [("transformer", [1, 2, 3]), ("transformer_2", [1, 2, 3])],
        )
        self.assertTrue(reads[1][2].startswith("wan-preload"))
        self.assertEqual(
            loads, [("transformer", [1, 2, 3])] * 2 + [("transformer_2", [1, 2, 3])] * 2
        )
        self.assertEqual(pipeline._hosts, {})
        again = self._generate(pipeline, route)
        self.assertTrue(np.array_equal(_frames(again), self.base[route]))

    def test_guidance_on_two_devices_runs_on_two_threads_or_on_one(self):
        route = ("ti2v-5b", True)
        for budgets in (None, [1, 1]):
            pipeline = self._open(
                self.roots["ti2v-5b"], devices=["cpu", "cpu"], device_budget_bytes=budgets
            )
            names = set()
            forward = wan.WanTransformer.forward

            def recorded(transformer, *args, _forward=forward, _names=names, **kwargs):
                import threading

                _names.add(threading.current_thread().name)
                return _forward(transformer, *args, **kwargs)

            wan.WanTransformer.forward = recorded
            try:
                threaded = self._generate(pipeline, route)
                self.assertEqual(len(names), 2, names)
                self.assertTrue(all(name.startswith("wan-guidance") for name in names))
                names.clear()
                # Without guidance there is one evaluation, on the calling thread.
                self._generate(pipeline, route, guidance_scale=1.0)
                self.assertEqual(names, {"MainThread"})
                pipeline.concurrent_guidance = False
                names.clear()
                sequential = self._generate(pipeline, route)
                self.assertEqual(names, {"MainThread"})
            finally:
                wan.WanTransformer.forward = forward
            self.assertTrue(np.array_equal(_frames(threaded), self.base[route]))
            self.assertTrue(np.array_equal(_frames(sequential), self.base[route]))

    def test_an_evaluation_holds_the_device_it_computes_on(self):
        # Two evaluations of a split transformer overlap, and never compute on one device at once.
        pipeline = self._open(
            self.roots["t2v-a14b"], devices=["cpu", "cpu"], device_budget_bytes=[1, 1]
        )
        busy, overlaps, seen = {}, [], set()
        block_type = type(pipeline._transformer("transformer", 0).model.blocks[0])
        call = block_type.forward

        def guarded(block, *args, **kwargs):
            import threading

            position = self._position_of[id(block)]
            seen.add((threading.current_thread().name, position))
            if busy.get(position):
                overlaps.append(position)
            busy[position] = True
            try:
                return call(block, *args, **kwargs)
            finally:
                busy[position] = False

        transformer = pipeline._transformer("transformer", 0)
        pipeline.load_expert("transformer", 1)
        self._position_of = {
            id(block): transformer.block_position[index]
            for index, block in enumerate(transformer.model.blocks)
        }
        self.assertEqual(transformer.block_position, [0, 0, 1, 1])
        block_type.forward = guarded
        try:
            latents = torch.randn(1, 16, 3, 6, 8)
            embeds = [torch.randn(1, 512, 64), torch.randn(1, 512, 64)]
            placement = pipeline._placement
            with torch.no_grad():
                pipeline._evaluate(placement, latents, torch.tensor([500]), embeds)
        finally:
            block_type.forward = call
        self.assertEqual(overlaps, [])
        self.assertEqual(len({name for name, _ in seen}), 2)
        self.assertEqual({position for _, position in seen}, {0, 1})

    def test_experts_swap_at_the_boundary_in_every_placement(self):
        for kind, keyframed in (("t2v-a14b", False), ("i2v-a14b", True)):
            route = (kind, keyframed)
            probe = wan.WanTransformer(self.pipelines[kind].weights, "transformer", torch.float32)
            whole = probe.whole_bytes
            fixed, block = probe.entry_bytes + probe.exit_bytes, probe.block_bytes[0]
            for label, devices, budgets, placement, resident in (
                ("a copy per device", ["cpu", "cpu"], None, "replicas", [4, 4]),
                ("split in order", ["cpu", "cpu"], [whole - 1, whole - 1], "split", [4]),
                ("split, blocks visit", ["cpu", "cpu"], [fixed + block, block], "split", [0]),
                ("blocks visit", ["cpu"], [fixed + 3 * block], "single", [2]),
            ):
                with self.subTest(route=route, case=label):
                    pipeline = self._open(
                        self.roots[kind], devices=devices, device_budget_bytes=budgets
                    )
                    out = self._generate(pipeline, route)
                    self.assertTrue(np.array_equal(_frames(out), self.base[route]), label)
                    high, low = out.metadata["experts"]
                    self.assertEqual(
                        (high["expert"], low["expert"]), ("transformer", "transformer_2")
                    )
                    for expert in (high, low):
                        self.assertEqual(expert["placement"], placement)
                        self.assertEqual(expert["blocks_resident"], resident)
                    # The low-noise expert leaves before the decode: the next clip starts with
                    # the other one, and the decode has the room.
                    self.assertIsNone(pipeline._placement)
                    self.assertFalse(out.metadata["transformer_released"])
                    self.assertTrue(out.metadata["experts_off_devices_for_decode"])
                    for transformer in pipeline._transformers.values():
                        self.assertFalse(transformer.loaded)
                    self.assertEqual(pipeline._hosts, {})
                    # The next clip starts with the other expert again.
                    again = self._generate(pipeline, route)
                    self.assertTrue(np.array_equal(_frames(again), self.base[route]))

    def test_memory_modes_give_the_same_clip_and_say_what_they_freed(self):
        for route in (("ti2v-5b", True), ("t2v-a14b", False)):
            for mode, devices in (("low", ["cpu"]), ("lowest", ["cpu"]), ("lowest", ["cpu"] * 2)):
                with self.subTest(route=route, mode=mode, devices=len(devices)):
                    pipeline = self._open(self.roots[route[0]], devices=devices, memory_mode=mode)
                    out = self._generate(pipeline, route)
                    self.assertTrue(np.array_equal(_frames(out), self.base[route]))
                    self.assertTrue(out.metadata["transformer_released"])
                    self.assertIsNone(pipeline._placement)
                    for expert in out.metadata["experts"]:
                        resident = sum(expert["blocks_resident"])
                        if mode == "lowest":
                            self.assertEqual(resident, 0)
                            self.assertEqual(expert["visiting_from"], "mapped")
                        else:
                            self.assertEqual(resident, expert["blocks"])
        kept = self._generate(self.pipelines["ti2v-5b"], ("ti2v-5b", False))
        self.assertFalse(kept.metadata["transformer_released"])
        self.assertIsNotNone(self.pipelines["ti2v-5b"]._placement)
        with self.assertRaises(ValueError):
            wan.WanTorchPipeline(self.roots["ti2v-5b"], devices=["cpu"], memory_mode="tiny")
        with self.assertRaises(ValueError):
            wan.WanTorchPipeline(self.roots["ti2v-5b"], devices=["cpu"], device_budget_bytes=[1, 1])

    def test_blocks_sent_away_for_the_autoencoder_come_back(self):
        route = ("ti2v-5b", True)
        pipeline = self._open(self.roots["ti2v-5b"], devices=["cpu", "cpu"])
        self._generate(pipeline, route)
        transformer = pipeline._placement.transformers[1]
        # On a CPU there is no room to make; what `make_room` does to a block is done by hand.
        self.assertEqual(transformer.make_room("cpu", 1 << 40), 0)
        for index in (1, 2):
            transformer._send_away(index)
            transformer.resident[index] = False
            transformer._evicted.add(index)
        # Blocks sent away wait in the host copy, and an evaluation takes them from there.
        self.assertEqual(sorted(pipeline._placement.host_blocks.blocks), [1, 2])
        latents, embeds = torch.randn(1, 48, 3, 4, 6), torch.randn(1, 512, 64)
        with torch.no_grad():
            visited = transformer.forward(latents, torch.tensor([500]), embeds)
            whole = pipeline._placement.transformers[0].forward(latents, torch.tensor([500]), embeds)
        self.assertTrue(torch.equal(visited, whole))
        again = self._generate(pipeline, route)
        self.assertTrue(np.array_equal(_frames(again), self.base[route]))
        self.assertEqual((transformer.resident, transformer._evicted), ([True] * 3, set()))
        self.assertEqual(again.metadata["experts"][0]["blocks_resident"], [3, 3])

    def test_feed_forward_in_row_chunks_gives_the_same_clip(self):
        previous = wan.FEED_FORWARD_ROWS
        wan.FEED_FORWARD_ROWS = 5
        try:
            for route in (("ti2v-5b", True), ("t2v-a14b", False)):
                chunked = self._generate(self._open(self.roots[route[0]]), route)
                self.assertLessEqual(_delta(_frames(chunked), self.base[route]), 1)
            packed = self._generate(self._open(self._package("ti2v-5b", 8)), ("ti2v-5b", False))
        finally:
            wan.FEED_FORWARD_ROWS = previous
        whole = self._generate(self._open(self._package("ti2v-5b", 8)), ("ti2v-5b", False))
        self.assertLessEqual(_delta(_frames(packed), _frames(whole)), 1)

    def test_the_autoencoder_is_loaded_for_its_use_and_released(self):
        pipeline = self._open(self.roots["i2v-a14b"])
        self._generate(pipeline, ("i2v-a14b", True))
        self.assertEqual(pipeline.autoencoder._parts, set())
        self.assertTrue(all(p.is_meta for p in pipeline.autoencoder.model.parameters()))
        self.assertGreater(pipeline.autoencoder.part_bytes("decoder"), 0)
        self.assertGreater(pipeline.autoencoder.part_bytes("encoder"), 0)

    # ------------------------------------------------------------------ packages

    def test_packages_written_from_the_snapshots_run(self):
        from abstractvision.backends import packed_weights as pw

        for route in ROUTES:
            kind = route[0]
            # The same tensors give the same clip; 8-bit weights a clip a few levels away.
            for bits, tolerance in ((None, 0), (8, 4)):
                with self.subTest(route=route, bits=bits):
                    target = self._package(kind, bits)
                    self.assertTrue(wan.WanTorchPipeline.handles(target))
                    self.assertFalse((target / "transformer" / "config.json").exists())
                    self.assertFalse((target / "vae" / "config.json").exists())
                    pipeline = self._open(target)
                    out = self._generate(pipeline, route)
                    experts = pipeline.weights.experts
                    self.assertEqual(out.metadata["weights_bits"], dict.fromkeys(experts, bits))
                    self.assertEqual(out.metadata["model"], f"wan2.2-{kind}")
                    self.assertLessEqual(_delta(_frames(out), self.base[route]), tolerance)
                    if bits is None:
                        continue
                    self.assertGreater(_delta(_frames(out), self.base[route]), 0)
                    for name in experts:
                        store = pw.TensorStore.open(target / name)
                        self.addCleanup(store.close)
                        packed = {
                            key[: -len(".scales")]
                            for key in store.keys()
                            if key.endswith(".scales")
                        }
                        # Every linear of a block, under MLX-Gen's names; the rest as released.
                        layers = pipeline.weights.transformer_config(name)["num_layers"]
                        self.assertEqual(len(packed), 10 * layers)
                        self.assertIn("blocks.0.attn1.to_q", packed)
                        self.assertIn("blocks.0.ffn.net.0", packed)
                        self.assertIn("blocks.0.ffn.net.1", packed)
                        self.assertFalse(any(".proj" in key or ".net.2" in key for key in packed))
                        self.assertFalse(
                            [key for key in packed if not key.startswith("blocks.")], packed
                        )
                        self.assertEqual(store.dtype_name("blocks.0.attn1.to_q.weight"), "U32")
                        self.assertEqual(len(store.shape("patch_embedding.weight")), 5)
                        self.assertEqual(store.shape("patch_embedding.weight")[1:4], (1, 2, 2))
                        self.assertIn("rope.freqs_cos", store)

    def test_a_package_follows_what_its_files_hold(self):
        route = ("ti2v-5b", False)
        # Unpacked tensors stored in bfloat16, as the published packages store them.
        stored = self._package("ti2v-5b", 8, dtype=torch.bfloat16)
        out = self._generate(self._open(stored), route)
        self.assertLessEqual(_delta(_frames(out), self.base[route]), 6)
        # A wider set of layers left unpacked: the loader packs what the file packs.
        wider = self._package("ti2v-5b", 8, unpacked=tiny.attention_unpacked)
        pipeline = self._open(wider)
        out = self._generate(pipeline, route)
        self.assertLessEqual(_delta(_frames(out), self.base[route]), 6)
        from abstractvision.backends.packed_weights import PackedLinear

        model = pipeline._transformer("transformer", 0).model
        self.assertIsInstance(model.blocks[0].ffn.net[2], PackedLinear)
        self.assertIsInstance(model.blocks[0].ffn.net[0].proj, PackedLinear)
        self.assertNotIsInstance(model.blocks[0].attn1.to_q, PackedLinear)
        self.assertNotIsInstance(model.proj_out, PackedLinear)
        # The architecture came from the tensors: a miniature of the official preset.
        config = pipeline.weights.transformer_config("transformer")
        self.assertEqual(
            {name: config[name] for name in ("num_layers", "ffn_dim", "in_channels", "text_dim")},
            {"num_layers": 3, "ffn_dim": 128, "in_channels": 48, "text_dim": 64},
        )
        self.assertEqual((config["num_attention_heads"], config["attention_head_dim"]), (2, 32))

    def test_the_autoencoder_of_a_package_has_exactly_the_snapshot_s_tensors(self):
        from diffusers import AutoencoderKLWan

        for kind, variant in (("ti2v-5b", "wan2.2"), ("i2v-a14b", "wan2.1")):
            with self.subTest(variant=variant):
                expected = AutoencoderKLWan.from_pretrained(str(self.roots[kind] / "vae"))
                weights = wan.WanWeights(self._package(kind, None))
                self.addCleanup(weights.close)
                self.assertTrue(weights.is_package("vae"))
                self.assertEqual(weights.kind.autoencoder, variant)
                autoencoder = wan.WanAutoencoder(weights, torch.float32)
                model = autoencoder.load(("encoder", "decoder"), "cpu")
                state, reference = model.state_dict(), expected.state_dict()
                self.assertEqual(sorted(state), sorted(reference))
                for key, tensor in reference.items():
                    self.assertEqual(tuple(state[key].shape), tuple(tensor.shape), key)
                    self.assertTrue(torch.equal(state[key], tensor), key)
                    # A kernel brought back from channel-last is laid out like the released one
                    # (a 1x1x1 kernel that kept its strides would read as channel-last).
                    self.assertEqual(state[key].stride(), tensor.stride(), key)
                self.assertEqual(
                    dict(model.config), {**dict(model.config), **self._config_of(expected)}
                )
                # The package's layout is its own: other names, channel-last kernels.
                store = weights.store("vae")
                self.assertIn("encoder.conv_in.conv3d.weight", store)
                self.assertNotIn("encoder.conv_in.weight", store)
                self.assertEqual(
                    store.shape("encoder.conv_in.conv3d.weight")[-1],
                    reference["encoder.conv_in.weight"].shape[1],
                )
                self.assertTrue(any(".resample_conv." in key for key in store.keys()))
                self.assertFalse(any(key.endswith(".gamma") for key in store.keys()))

    @staticmethod
    def _config_of(model):
        return {
            name: value
            for name, value in dict(model.config).items()
            if not name.startswith("_") and name not in ("latents_mean", "latents_std")
        }

    def test_a_packed_timestep_embedder_is_refused_by_name(self):
        # The vendor module reads its dtype from the embedder's weights; the published 8-bit
        # packages leave the condition embedder unpacked.
        target = self._package("ti2v-5b", 8, unpacked=lambda path: path == "proj_out")
        pipeline = self._open(target)
        with self.assertRaises(CapabilityNotSupportedError) as caught:
            self._generate(pipeline, ("ti2v-5b", False))
        self.assertIn("condition_embedder.time_embedder.linear_1", str(caught.exception))
        self.assertEqual(caught.exception.field, "model")

    def test_a_package_that_is_not_this_model_is_refused_by_name(self):
        from safetensors.torch import load_file, save_file

        source = self._package("ti2v-5b", None)
        for label, component, change in (
            ("a tensor is missing", "transformer", lambda s: s.pop("blocks.1.attn2.to_k.bias")),
            (
                "an image projection",
                "transformer",
                lambda s: s.update({"blocks.0.attn2.add_k_proj.weight": torch.zeros(64, 64)}),
            ),
            ("a tensor is missing", "vae", lambda s: s.pop("decoder.norm_out.weight")),
            ("another autoencoder", "vae", lambda s: s.update({"extra.weight": torch.zeros(2)})),
        ):
            with self.subTest(label=label, component=component):
                target = Path(self._folder) / f"broken-{component}-{label.replace(' ', '-')}"
                shutil.copytree(source, target)
                file = target / component / "0.safetensors"
                state = load_file(str(file))
                change(state)
                save_file(state, str(file), metadata={"quantization_level": "None"})
                with self.assertRaises(ValueError) as caught:
                    pipeline = wan.WanTorchPipeline(target, devices=["cpu"])
                    self.addCleanup(pipeline.unload)
                    self._generate(pipeline, ("ti2v-5b", False))
                message = str(caught.exception)
                self.assertIn(component, message)
                self.assertTrue("missing" in message and "not read" in message, message)

    # ------------------------------------------------------------------ adapters

    LAYERS = {
        "attn1.to_q": ("self_attn.q", "self_attn_q"),
        "attn2.to_v": ("cross_attn.v", "cross_attn_v"),
        "ffn.net.0.proj": ("ffn.0", "ffn_0"),
        "ffn.net.2": ("ffn.2", "ffn_2"),
    }

    def _write_adapter(self, kind, name, layout, alpha=None, rank=4, seed=5):
        """A LoRA on four layers of blocks 0 and 2, and the factors by Diffusers module path."""
        from diffusers import WanTransformer3DModel
        from safetensors.torch import save_file

        generator = torch.Generator().manual_seed(seed)
        reference = WanTransformer3DModel.from_pretrained(str(self.roots[kind] / "transformer"))
        state, factors = {}, {}
        for block in (0, 2):
            for leaf, (original, musubi) in self.LAYERS.items():
                path = f"blocks.{block}.{leaf}"
                layer = reference.get_submodule(path)
                down = torch.randn(rank, layer.in_features, generator=generator) * 0.3
                up = torch.randn(layer.out_features, rank, generator=generator) * 0.3
                if layout == "diffusers":
                    state[f"transformer.{path}.lora_A.default.weight"] = down
                    state[f"transformer.{path}.lora_B.default.weight"] = up
                elif layout == "original":
                    base = f"diffusion_model.blocks.{block}.{original}"
                    state[f"{base}.lora_down.weight"] = down
                    state[f"{base}.lora_up.weight"] = up
                    state[f"{base}.alpha"] = torch.tensor(float(alpha))
                else:
                    base = f"lora_unet_blocks_{block}_{musubi}"
                    state[f"{base}.lora_down.weight"] = down
                    state[f"{base}.lora_up.weight"] = up
                    state[f"{base}.alpha"] = torch.tensor(float(alpha))
                factors[path] = (up, down)
        file = Path(self._folder) / name
        metadata = {"alpha": str(alpha)} if (alpha is not None and layout == "diffusers") else None
        save_file(state, str(file), metadata=metadata)
        return file, factors

    def _merged(self, kind, name, factors, factor):
        from diffusers import WanTransformer3DModel

        model = WanTransformer3DModel.from_pretrained(str(self.roots[kind] / name)).eval()
        with torch.no_grad():
            for path, (up, down) in factors.items():
                model.get_submodule(path).weight += factor * up @ down
        return model

    def test_an_adapter_gives_the_clip_of_merged_weights(self):
        route = ("ti2v-5b", False)
        for layout, alpha, scale in (
            ("diffusers", 2, 1.0),
            ("diffusers", None, 0.5),
            ("original", 1, 1.0),
            ("musubi", 8, 0.75),
        ):
            with self.subTest(layout=layout, alpha=alpha):
                file, factors = self._write_adapter(
                    "ti2v-5b", f"adapter-{layout}-{alpha}.safetensors", layout, alpha
                )
                factor = scale * (alpha if alpha is not None else 4) / 4
                pipeline = self._open(
                    self.roots["ti2v-5b"], adapters=[wan.WanAdapter(str(file), scale)]
                )
                mine = self._generate(pipeline, route)
                report = mine.metadata["adapters"][0]
                self.assertEqual((report["matched_modules"], report["unmatched_modules"]), (8, 0))
                self.assertEqual(report["expert"], "transformer")
                vendor = self._vendor(
                    route,
                    transformers={
                        "transformer": self._merged("ti2v-5b", "transformer", factors, factor)
                    },
                )
                self.assertLessEqual(_delta(_frames(mine), vendor), 1)
                self.assertGreater(_delta(_frames(mine), self.base[route]), 10)

    def test_each_expert_takes_its_own_adapter(self):
        route = ("t2v-a14b", False)
        high, high_factors = self._write_adapter("t2v-a14b", "high.safetensors", "original", 4)
        low, low_factors = self._write_adapter(
            "t2v-a14b", "low.safetensors", "diffusers", None, seed=9
        )
        merged = {
            "transformer": self._merged("t2v-a14b", "transformer", high_factors, 1.0),
            "transformer_2": self._merged("t2v-a14b", "transformer_2", low_factors, 0.5),
        }
        vendor = self._vendor(route, transformers=merged)
        for devices in (["cpu"], ["cpu", "cpu"]):
            with self.subTest(devices=len(devices)):
                pipeline = self._open(
                    self.roots["t2v-a14b"],
                    devices=devices,
                    adapters=[
                        wan.WanAdapter(str(high), expert="high_noise"),
                        wan.WanAdapter(str(low), 0.5, expert="low_noise_transformer"),
                    ],
                )
                mine = self._generate(pipeline, route)
                self.assertLessEqual(_delta(_frames(mine), vendor), 1)
                self.assertEqual(
                    [(r["expert"], r["matched_modules"]) for r in mine.metadata["adapters"]],
                    [("transformer", 8), ("transformer_2", 8)],
                )
        only_low = self._vendor(route, transformers={"transformer_2": merged["transformer_2"]})
        self.assertGreater(_delta(vendor, only_low), 3)
        self.assertGreater(_delta(only_low, self.base[route]), 3)

    def test_an_adapter_on_packed_layers_matches_the_plain_layers(self):
        route = ("ti2v-5b", True)
        file, _ = self._write_adapter("ti2v-5b", "adapter-packed.safetensors", "diffusers", 2)
        adapters = [wan.WanAdapter(str(file))]
        plain = self._generate(self._open(self.roots["ti2v-5b"], adapters=adapters), route)
        packed = self._open(self._package("ti2v-5b", 8), adapters=adapters)
        out = self._generate(packed, route)
        self.assertLessEqual(_delta(_frames(out), _frames(plain)), 6)
        self.assertEqual(out.metadata["adapters"][0]["matched_modules"], 8)
        self.assertGreater(_delta(_frames(plain), self.base[route]), 10)
        # A layer that visits a device takes its adapter with it.
        visiting = self._open(
            self._package("ti2v-5b", 8), adapters=adapters, device_budget_bytes=[0]
        )
        self.assertTrue(np.array_equal(_frames(self._generate(visiting, route)), _frames(out)))
        visiting_plain = self._open(self.roots["ti2v-5b"], adapters=adapters, memory_mode="lowest")
        self.assertTrue(
            np.array_equal(_frames(self._generate(visiting_plain, route)), _frames(plain))
        )
        # A transformer that leaves the devices leaves no adapter factors behind on them.
        from abstractvision.backends.packed_weights import PackedLinear

        model = packed._transformer("transformer", 0).model
        layers = [module for module in model.modules() if isinstance(module, PackedLinear)]
        self.assertEqual(sum(bool(layer.deltas) for layer in layers), 8)
        packed.release_transformers()
        self.assertEqual(sum(bool(layer.deltas) for layer in layers), 0)
        self.assertTrue(np.array_equal(_frames(self._generate(packed, route)), _frames(out)))

    def test_adapters_that_cannot_be_honoured_are_refused(self):
        from safetensors.torch import save_file

        file, _ = self._write_adapter("ti2v-5b", "adapter-roles.safetensors", "diffusers", 2)
        with self.assertRaises(ValueError) as caught:
            wan.WanTorchPipeline(
                self.roots["t2v-a14b"], devices=["cpu"], adapters=[wan.WanAdapter(str(file))]
            )
        self.assertIn("high_noise", str(caught.exception))
        for kind, expert in (("t2v-a14b", "middle"), ("ti2v-5b", "low_noise")):
            with self.assertRaises(ValueError):
                wan.WanTorchPipeline(
                    self.roots[kind],
                    devices=["cpu"],
                    adapters=[wan.WanAdapter(str(file), expert=expert)],
                )
        unknown = Path(self._folder) / "adapter-unknown.safetensors"
        save_file(
            {
                "diffusion_model.head.head.lora_A.weight": torch.zeros(2, 64),
                "diffusion_model.head.head.lora_B.weight": torch.zeros(4, 2),
            },
            str(unknown),
        )
        pipeline = self._open(self.roots["ti2v-5b"], adapters=[wan.WanAdapter(str(unknown))])
        with self.assertRaises(ValueError) as caught:
            self._generate(pipeline, ("ti2v-5b", False))
        self.assertIn("head.head", str(caught.exception))

    # ------------------------------------------------------------------ requests

    def test_requests_the_model_cannot_run_are_refused_by_field(self):
        five, text, image = (self.pipelines[kind] for kind in tiny.KINDS)
        frame = self.keyframe
        for pipeline, kwargs, refused in (
            (five, {"width": 100, "height": 64}, "width"),
            (five, {"width": 96, "height": 48}, "height"),  # the 5B grid is 32 pixels
            (text, {"width": 96, "height": 40}, "height"),  # the A14B grid is 16
            (five, {"num_frames": 10}, "num_frames"),
            (five, {"num_frames": 0}, "num_frames"),
            (five, {"steps": 0}, "steps"),
            (five, {"guidance_scale_2": 3.0}, "guidance_scale_2"),
            (five, {"flow_shift": 0.0}, "flow_shift"),
            (five, {"fps": 0}, "fps"),
            (text, {"image": frame}, "image"),
            (image, {}, "image"),
        ):
            with (
                self.subTest(kwargs=sorted(kwargs)),
                self.assertRaises(CapabilityNotSupportedError) as caught,
            ):
                pipeline.plan(**kwargs)
            self.assertEqual(caught.exception.field, refused)
        self.assertEqual(text.plan(width=96, height=48).height, 48)
        with self.assertRaises(ValueError):
            five.plan(width=96)
        with self.assertRaises(ValueError):
            five.generate("   ", seed=1, **CLIPS["ti2v-5b"])
        with self.assertRaises(CapabilityNotSupportedError) as caught:
            text.generate(PROMPT, image=frame, seed=1, **CLIPS["t2v-a14b"])
        self.assertEqual(caught.exception.field, "image")

    def test_a_request_takes_the_model_s_defaults_where_it_is_silent(self):
        five, text, image = (self.pipelines[kind] for kind in tiny.KINDS)
        plan = five.plan()
        self.assertEqual(
            (plan.width, plan.height, plan.num_frames, plan.steps), (1280, 704, 81, 50)
        )
        self.assertEqual((plan.guidance_scale, plan.guidance_scale_2), (5.0, None))
        self.assertEqual((plan.flow_shift, plan.fps, plan.task), (5.0, 24.0, "text_to_video"))
        # 21 latent frames of 44x80 latents, in 2x2 patches.
        self.assertEqual((plan.num_latent_frames, plan.tokens), (21, 21 * 22 * 40))
        plan = text.plan()
        self.assertEqual((plan.width, plan.height, plan.steps, plan.fps), (1280, 720, 40, 16.0))
        self.assertEqual((plan.guidance_scale, plan.guidance_scale_2), (4.0, 3.0))
        self.assertEqual(plan.tokens, 21 * 45 * 80)
        # One guidance given sets both experts, as in the vendor pipeline; two set each.
        self.assertEqual(text.plan(guidance_scale=6.0).guidance_scale_2, 6.0)
        self.assertEqual(text.plan(guidance_scale=6.0, guidance_scale_2=2.0).guidance_scale_2, 2.0)
        plan = image.plan(image=self.keyframe)
        self.assertEqual((plan.guidance_scale, plan.guidance_scale_2), (3.5, 3.5))
        self.assertEqual(plan.task, "image_to_video")

    def test_a_keyframe_sets_the_canvas_by_its_aspect_ratio(self):
        five, image = self.pipelines["ti2v-5b"], self.pipelines["i2v-a14b"]
        # 120x80 is 3:2. At the A14B area (1280x720) that is 1176x784, already on the grid of 16
        # in height and rounded down to it in width; at the 5B area (1280x704) it is 1163x775,
        # rounded down to the grid of 32.
        plan = image.plan(image=self.keyframe)
        self.assertEqual((plan.width, plan.height), (1168, 784))
        plan = five.plan(image=self.keyframe)
        self.assertEqual((plan.width, plan.height), (1152, 768))
        self.assertEqual((five.plan().width, five.plan().height), (1280, 704))
        fixed = five.plan(width=96, height=64, image=self.keyframe)
        self.assertEqual((fixed.width, fixed.height), (96, 64))

    def test_cancellation_stops_before_the_next_step(self):
        steps = []
        with self.assertRaises(RuntimeError):
            self._generate(
                self.pipelines["t2v-a14b"],
                ("t2v-a14b", False),
                progress=lambda phase, step, total: steps.append((phase, step)),
                cancelled=lambda: len([s for s in steps if s[0] == "denoise"]) >= 2,
            )
        self.assertEqual([step for phase, step in steps if phase == "denoise"], [1, 2])
        # The pipeline runs again after a cancelled clip.
        again = self._generate(self.pipelines["t2v-a14b"], ("t2v-a14b", False))
        self.assertTrue(np.array_equal(_frames(again), self.base[("t2v-a14b", False)]))

    def test_progress_reports_every_step_then_the_decode(self):
        seen = []
        out = self._generate(
            self.pipelines["ti2v-5b"],
            ("ti2v-5b", True),
            progress=lambda phase, step, total: seen.append((phase, step, total)),
        )
        self.assertEqual(seen[0], ("start", 0, 4))
        self.assertEqual(
            [entry for entry in seen if entry[0] == "denoise"],
            [("denoise", n, 4) for n in (1, 2, 3, 4)],
        )
        self.assertEqual([entry[0] for entry in seen[-2:]], ["decode", "generated"])
        meta = out.metadata
        self.assertEqual(len(meta["step_seconds"]), 4)
        self.assertEqual(
            sorted(meta["timings_seconds"]),
            ["decode", "denoise", "encode_keyframe", "encode_prompt", "load_transformer"],
        )
        self.assertEqual((meta["seed"], meta["devices"], meta["dtype"]), (3, ["cpu"], "float32"))
        self.assertEqual(meta["peak_bytes"], {})  # the CUDA counters; nothing to report on a CPU
        self.assertEqual(meta["negative_prompt"], NEGATIVE)
        self.assertEqual((out.fps, meta["duration_seconds"]), (24.0, 0.375))

    def test_prompt_cleaning_without_ftfy_is_refused_by_name(self):
        from diffusers.pipelines.wan import pipeline_wan

        from abstractvision.errors import OptionalDependencyMissingError

        self.assertEqual(wan.clean_prompt("  a  red\n fox &amp; snow "), "a red fox & snow")
        kept = pipeline_wan.ftfy
        del pipeline_wan.ftfy  # the state of an environment without the package
        try:
            for call in (
                wan.WanTorchPipeline.require_runtime,
                lambda: wan.clean_prompt("a fox"),
                lambda: wan.WanTorchPipeline(self.roots["ti2v-5b"], devices=["cpu"]),
            ):
                with self.assertRaises(OptionalDependencyMissingError) as caught:
                    call()
                self.assertIn("ftfy", str(caught.exception))
        finally:
            pipeline_wan.ftfy = kept
        wan.WanTorchPipeline.require_runtime()

    def test_the_default_negative_prompt_is_mlx_gen_s(self):
        out = self.pipelines["ti2v-5b"].generate(PROMPT, seed=3, **CLIPS["ti2v-5b"])
        self.assertEqual(out.metadata["negative_prompt"], wan.DEFAULT_NEGATIVE_PROMPT)
        self.assertTrue(wan.DEFAULT_NEGATIVE_PROMPT.startswith("色调艳丽"))
        self.assertEqual(out.metadata["guidance_scale"], 5.0)
        unguided = self.pipelines["ti2v-5b"].generate(
            PROMPT, seed=3, guidance_scale=1.0, **CLIPS["ti2v-5b"]
        )
        self.assertIsNone(unguided.metadata["negative_prompt"])


if __name__ == "__main__":
    unittest.main()
