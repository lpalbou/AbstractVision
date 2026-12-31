"""MiniMax-H3 on PyTorch, on a miniature snapshot (real architecture, random weights, CPU).

The reference is the released Diffusers pipeline run on the same snapshot: the streamed
conditioner must give its `hidden_states[50]`, and whole clips must come out the same. The rest
checks what this runtime adds: packages, block placement, adapters and the request rules.
"""

from __future__ import annotations

import gc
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

from abstractvision.backends import minimax_h3_torch as h3
from abstractvision.errors import CapabilityNotSupportedError

try:
    from tests import _minimax_h3_tiny as tiny
except ImportError:  # run as a script from the tests folder
    import _minimax_h3_tiny as tiny


def _has_runtime() -> bool:
    if torch is None:
        return False
    try:
        from diffusers import MiniMaxH3Blocks, MiniMaxH3Transformer3DModel  # noqa: F401
        from transformers import Qwen3VLForConditionalGeneration  # noqa: F401
    except Exception:
        return False
    return True


HAS_RUNTIME = _has_runtime()
PROMPT = "a red fox trots through fresh snow in birch forest at dawn"
CLIP = {"height": 64, "width": 96, "num_frames": 124, "steps": 4}


def _frames(output) -> np.ndarray:
    return np.stack([np.asarray(frame) for frame in output.frames]).astype(np.int16)


@unittest.skipUnless(torch is not None, "needs torch")
class TestExactConvolutions(unittest.TestCase):
    """exact_float32_convolutions: cuDNN without TF32 on CUDA, oneDNN off on an ARM processor
    (torch 2.16.0's oneDNN JIT miscompiles the audio autoencoder's long depthwise convolutions
    there), and no change on any other processor."""

    def test_an_arm_processor_runs_the_audio_autoencoder_without_onednn(self):
        from unittest.mock import patch

        with patch("platform.machine", return_value="arm64"):
            context = h3.exact_float32_convolutions("cpu")
        before = torch.backends.mkldnn.enabled
        with context:
            self.assertFalse(torch.backends.mkldnn.enabled)
        self.assertEqual(torch.backends.mkldnn.enabled, before)

    def test_an_x86_processor_is_left_as_it_is(self):
        import contextlib
        from unittest.mock import patch

        for machine in ("x86_64", "AMD64"):
            with patch("platform.machine", return_value=machine):
                self.assertIsInstance(h3.exact_float32_convolutions("cpu"), contextlib.nullcontext)


class TestPrompt(unittest.TestCase):
    def test_a_plain_description_becomes_the_first_section(self):
        self.assertEqual(h3.compose_prompt(" a fox "), "integrated_multimodal_description: a fox")

    def test_soundscape_and_music_are_their_own_sections(self):
        self.assertEqual(
            h3.compose_prompt("a fox", "wind", "piano"),
            "integrated_multimodal_description: a fox\n\noverall_soundscape: wind\n\nnon_diegetic_music: piano",
        )

    def test_a_structured_prompt_passes_through(self):
        structured = "integrated_multimodal_description: a fox\n\noverall_soundscape: wind"
        self.assertEqual(h3.compose_prompt(structured), structured)
        self.assertEqual(
            h3.compose_prompt(structured, music="piano"),
            structured + "\n\nnon_diegetic_music: piano",
        )

    def test_a_section_given_twice_is_refused(self):
        structured = "integrated_multimodal_description: a fox\noverall_soundscape: wind"
        with self.assertRaises(ValueError) as caught:
            h3.compose_prompt(structured, soundscape="rain")
        self.assertIn("overall_soundscape", str(caught.exception))

    def test_a_label_inside_a_sentence_is_prose(self):
        prose = "the caption reads overall_soundscape: none"
        self.assertEqual(h3.prompt_sections_present(prose), ())


class TestNames(unittest.TestCase):
    def test_schedules_are_the_three_mlx_gen_entries(self):
        self.assertEqual(
            sorted(h3.H3_SCHEDULES), ["minimax-h3", "minimax-h3-turbo", "minimax-h3-turbo-544p"]
        )
        base, turbo, turbo_544 = (
            h3.H3_SCHEDULES[key]
            for key in ("minimax-h3", "minimax-h3-turbo", "minimax-h3-turbo-544p")
        )
        self.assertEqual(
            (base.steps, base.video_shift, base.audio_shift, base.width, base.height),
            (50, 12.0, 3.0, 1344, 768),
        )
        self.assertIsNone(base.adapter_file)
        self.assertEqual(
            (turbo.steps, turbo.video_shift, turbo.width, turbo.height), (8, 6.0, 1344, 768)
        )
        self.assertEqual(
            (turbo_544.steps, turbo_544.video_shift, turbo_544.width, turbo_544.height),
            (8, 12.0, 960, 544),
        )
        self.assertEqual(
            (turbo_544.canvas_short_edge, turbo_544.canvas_max_pixels), (544, 544 * 960)
        )
        self.assertTrue(turbo.is_turbo and turbo_544.is_turbo and not base.is_turbo)

    def test_a_name_means_minimax_h3_only_exactly(self):
        handles = h3.MiniMaxH3TorchPipeline.handles
        for name in (
            "MiniMaxAI/MiniMax-H3",
            "AbstractFramework/minimax-h3-8bit",
            "minimax-h3-turbo-544p",
        ):
            self.assertTrue(handles(name), name)
        for name in ("MiniMaxAI/MiniMax-H3-Image", "someone/minimax-h3-8bit", "", None):
            self.assertFalse(handles(name), name)

    def test_a_folder_is_recognised_by_its_transformer_configuration(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            self.assertFalse(h3.MiniMaxH3TorchPipeline.handles(root))
            (root / "transformer").mkdir()
            (root / "transformer" / "config.json").write_text(
                '{"_class_name": "WanTransformer3DModel"}'
            )
            self.assertFalse(h3.is_h3_folder(root))
            (root / "transformer" / "config.json").write_text(
                '{"_class_name": "MiniMaxH3Transformer3DModel"}'
            )
            self.assertTrue(h3.MiniMaxH3TorchPipeline.handles(root))

    def test_a_folder_without_its_components_is_refused_by_name(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "transformer").mkdir()
            with self.assertRaises(FileNotFoundError) as caught:
                h3.H3Weights(folder)
            self.assertIn("text_encoder", str(caught.exception))

    def test_text_encoder_keys_above_layer_50_are_not_needed(self):
        needed = h3.H3Weights.text_encoder_key_is_needed
        self.assertTrue(needed("model.language_model.embed_tokens.weight"))
        self.assertTrue(needed("model.language_model.layers.49.mlp.up_proj.weight"))
        self.assertFalse(needed("model.language_model.layers.50.mlp.up_proj.weight"))
        self.assertTrue(needed("model.visual.blocks.0.attn.qkv.weight"))
        self.assertFalse(needed("model.language_model.norm.weight"))
        self.assertFalse(needed("lm_head.weight"))


class _NoRoom:
    """A borrowed video decoder on a device that has no memory left for it."""

    def __init__(self, model):
        self.post_quant_conv = model.post_quant_conv

    def decoder(self, tiles):
        raise torch.OutOfMemoryError("made up for the test")


@unittest.skipUnless(
    HAS_RUNTIME, "needs torch, Diffusers with MiniMax-H3 and Transformers with Qwen3-VL"
)
class TestOnTinySnapshot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._folder = tempfile.mkdtemp(prefix="abstractvision-h3-")
        cls.root = tiny.build_snapshot(Path(cls._folder) / "snapshot")
        cls.reference = tiny.load_reference_components(cls.root)
        cls.pipeline = h3.MiniMaxH3TorchPipeline(cls.root, devices=["cpu"])
        cls.base = cls.pipeline.generate(PROMPT, seed=7, **CLIP)
        rng = np.random.default_rng(0)
        cls.first = Image.fromarray(rng.integers(0, 255, (80, 120, 3), dtype=np.uint8))
        cls.last = Image.fromarray(rng.integers(0, 255, (100, 100, 3), dtype=np.uint8))

    @classmethod
    def tearDownClass(cls):
        cls.pipeline.unload()
        cls.reference = cls.pipeline = cls.base = None
        gc.collect()
        shutil.rmtree(cls._folder, ignore_errors=True)

    # ------------------------------------------------------------------ against the released pipeline

    def _released_pipeline(self):
        from diffusers import MiniMaxH3Blocks
        from transformers import Qwen3VLProcessor, Qwen3VLVideoProcessor

        reference = self.reference
        processor = Qwen3VLProcessor(
            image_processor=reference["image_processor"],
            tokenizer=reference["tokenizer"],
            video_processor=Qwen3VLVideoProcessor(
                patch_size=16, temporal_patch_size=2, merge_size=2
            ),
        )
        pipeline = MiniMaxH3Blocks().init_pipeline()
        pipeline.update_components(
            text_encoder=reference["text_encoder"],
            tokenizer=reference["tokenizer"],
            processor=processor,
            vae=reference["vae"],
            audio_vae=reference["audio_vae"],
            transformer=reference["transformer"],
            scheduler=reference["scheduler"],
            audio_scheduler=reference["audio_scheduler"],
        )

        # The reference runs its audio decode in the same exact-convolutions context as the
        # pipeline under test: torch 2.16.0's oneDNN crashes these convolutions on an ARM processor.
        def run(**kwargs):
            with h3.exact_float32_convolutions("cpu"):
                return pipeline(**kwargs)

        return run

    def _assert_same_clip(self, mine, released, places=6):
        video = np.asarray(released.values["videos"])
        video = video[0] if video.ndim == 5 else video
        # Frames are compared as the 8-bit pixels both pipelines write.
        self.assertEqual(_frames(mine).shape, video.shape)
        self.assertLessEqual(int(np.abs(_frames(mine) - np.round(video * 255.0)).max()), 1)
        audio = released.values["audio"][0].cpu().numpy()
        self.assertLess(
            float(np.abs(mine.audio - audio[:, : mine.audio.shape[1]]).max()), 10**-places
        )

    def test_streamed_conditioner_gives_the_released_hidden_state(self):
        from diffusers.modular_pipelines.minimax_h3.encoders import get_qwen3vl_prompt_embeds

        tokenizer = self.reference["tokenizer"]
        ids = tokenizer(PROMPT, add_special_tokens=False)["input_ids"]

        class Processor:
            @staticmethod
            def create_mm_token_type_ids(batch):
                pad = tokenizer.convert_tokens_to_ids("<|image_pad|>")
                return [[1 if token == pad else 0 for token in row] for row in batch]

        with torch.no_grad():
            expected = get_qwen3vl_prompt_embeds(
                self.reference["text_encoder"],
                Processor,
                ids,
                {},
                50,
                torch.device("cpu"),
                torch.float32,
            )
        conditioner = h3.H3Conditioner(self.pipeline.weights, torch.device("cpu"), torch.float32)
        embeds, tags = conditioner.encode(PROMPT)
        self.assertTrue(torch.equal(embeds, expected))
        self.assertEqual(tags.tolist(), [1] * len(ids))
        self.assertGreater(float(expected.std()), 0.1)  # a state worth comparing

        # With a keyframe: a label, a vision block tagged as video rows, then the prompt.
        vision = self.reference["image_processor"](images=[self.first], return_tensors="pt")
        grid = vision["image_grid_thw"]
        count = int(grid[0].prod()) // 4
        label = tokenizer("<Picture 1>: ", add_special_tokens=False)["input_ids"]
        block = (
            [tokenizer.convert_tokens_to_ids("<|vision_start|>")]
            + [tokenizer.convert_tokens_to_ids("<|image_pad|>")] * count
            + [tokenizer.convert_tokens_to_ids("<|vision_end|>")]
        )
        with torch.no_grad():
            expected = get_qwen3vl_prompt_embeds(
                self.reference["text_encoder"],
                Processor,
                label + block + ids,
                {"pixel_values": vision["pixel_values"], "image_grid_thw": grid},
                50,
                torch.device("cpu"),
                torch.float32,
            )
        embeds, tags = conditioner.encode(PROMPT, [self.first])
        self.assertTrue(torch.equal(embeds, expected))
        self.assertEqual(tags.tolist(), [1] * len(label) + [0] * len(block) + [1] * len(ids))

    def test_text_to_video_matches_the_released_pipeline(self):
        mine = self.pipeline.generate(
            PROMPT, soundscape="soft crunch of paws", music="sparse piano", seed=3, **CLIP
        )
        released = self._released_pipeline()(
            prompt=h3.compose_prompt(PROMPT, "soft crunch of paws", "sparse piano"),
            num_inference_steps=CLIP["steps"] + 1,  # the scheduler's grid has one point more
            generator=torch.Generator().manual_seed(3),
            output_type="np",
            height=64,
            width=96,
            num_frames=124,
        )
        self._assert_same_clip(mine, released)
        self.assertEqual(mine.metadata["task"], "text_to_video")
        self.assertEqual((mine.metadata["frames"], mine.fps, mine.sample_rate), (124, 24.0, 32000))
        self.assertEqual(mine.audio.shape, (2, round(124 / 24 * 32000)))

    def test_keyframes_match_the_released_pipeline(self):
        for label, kwargs in (
            ("first", {"image": self.first}),
            ("last", {"last_image": self.last}),
            ("both", {"image": self.first, "last_image": self.last}),
        ):
            with self.subTest(label):
                mine = self.pipeline.generate(PROMPT, seed=11, **CLIP, **kwargs)
                released = self._released_pipeline()(
                    prompt=h3.compose_prompt(PROMPT),
                    num_inference_steps=CLIP["steps"] + 1,
                    generator=torch.Generator().manual_seed(11),
                    output_type="np",
                    height=64,
                    width=96,
                    num_frames=124,
                    **kwargs,
                )
                self._assert_same_clip(mine, released)
                self.assertEqual(mine.metadata["task"], "image_to_video")

    def test_a_keyframe_sets_the_canvas_by_the_schedule(self):
        # 120x80 is 3:2; the 544p schedule maps it onto a 544-pixel short edge: 816 wide, which the
        # 32-pixel grid rounds to 832.
        pipeline = h3.MiniMaxH3TorchPipeline(
            self.root, schedule="minimax-h3-turbo-544p", devices=["cpu"]
        )
        plan = pipeline.plan(keyframe=self.first)
        self.assertEqual((plan.width, plan.height, plan.steps), (832, 544, 8))
        self.assertEqual(self.pipeline.plan(keyframe=self.first).height, 768)
        self.assertEqual((pipeline.plan().width, pipeline.plan().height), (960, 544))

    def test_the_comparison_is_sensitive_to_what_differs(self):
        other_seed = self.pipeline.generate(PROMPT, seed=8, **CLIP)
        self.assertGreater(int(np.abs(_frames(self.base) - _frames(other_seed)).max()), 50)
        other_shift = self.pipeline.generate(PROMPT, seed=7, video_shift=3.0, **CLIP)
        self.assertGreater(int(np.abs(_frames(self.base) - _frames(other_shift)).max()), 2)
        other_prompt = self.pipeline.generate("the camera holds still wind", seed=7, **CLIP)
        self.assertGreater(float(np.abs(self.base.audio - other_prompt.audio).max()), 1e-6)
        again = self.pipeline.generate(PROMPT, seed=7, **CLIP)
        self.assertTrue(np.array_equal(_frames(self.base), _frames(again)))
        self.assertTrue(np.array_equal(self.base.audio, again.audio))

    # ------------------------------------------------------------------ what this runtime adds

    def test_no_soundtrack_when_none_is_asked_for(self):
        silent = self.pipeline.generate(PROMPT, seed=7, generate_audio=False, **CLIP)
        self.assertIsNone(silent.audio)
        self.assertTrue(np.array_equal(_frames(silent), _frames(self.base)))
        self.assertFalse(silent.metadata["generate_audio"])

    def test_blocks_that_visit_give_the_clip_of_blocks_that_stay(self):
        weights = self.pipeline.weights
        for host in ("mapped",) + (("pinned",) if torch.cuda.is_available() else ()):
            with self.subTest(host):
                pipeline = h3.MiniMaxH3TorchPipeline(self.root, devices=["cpu"])
                pipeline.transformer = h3.H3Transformer(
                    weights, ["cpu"], torch.float32, block_budget_bytes=[0], host=host
                )
                pipeline._planned_rows = 10**9
                out = pipeline.generate(PROMPT, seed=7, **CLIP)
                self.assertEqual(out.metadata["transformer_blocks_resident"], 0)
                self.assertEqual(out.metadata["transformer_blocks_streamed"], 4)
                self.assertTrue(np.array_equal(_frames(out), _frames(self.base)))
                self.assertTrue(np.array_equal(out.audio, self.base.audio))

    def test_a_budget_keeps_room_for_the_block_that_visits(self):
        weights = self.pipeline.weights
        probe = h3.H3Transformer(weights, ["cpu"], torch.float32)
        size = probe._block_bytes(0)
        for budget, resident in ((4 * size, 4), (3 * size, 2), (size, 0)):
            placed = h3.H3Transformer(
                weights, ["cpu"], torch.float32, block_budget_bytes=[budget], host="mapped"
            )
            self.assertEqual(sum(placed.resident), resident, f"budget of {budget // size} blocks")

    def test_two_devices_share_the_blocks_evenly(self):
        placed = h3.H3Transformer(self.pipeline.weights, ["cpu", "cpu"], torch.float32)
        self.assertEqual(len(placed.block_device), 4)
        self.assertEqual(placed.resident, [True] * 4)

    # ------------------------------------------------------------------ every block on two devices

    def _on_two_devices(self, root, budgets, adapters=()):
        """A pipeline whose transformer runs every block on two devices at once (here both the
        processor: the arithmetic and the bookkeeping are the ones two cards run)."""
        pipeline = h3.MiniMaxH3TorchPipeline(root, devices=["cpu"], adapters=list(adapters))
        pipeline.transformer = h3.H3Transformer(
            pipeline.weights,
            ["cpu", "cpu"],
            torch.float32,
            adapters=list(adapters),
            parallel=True,
            block_budget_bytes=budgets,
        )
        pipeline._planned_rows = 10**9
        self.addCleanup(pipeline.unload)
        return pipeline

    def _assert_close_clip(self, out, base):
        self.assertLessEqual(int(np.abs(_frames(out) - _frames(base)).max()), 1)
        self.assertLess(float(np.abs(out.audio - base.audio).max()), 1e-5)

    def test_blocks_on_two_devices_at_once_give_the_clip_of_one_device(self):
        size = self._on_two_devices(self.root, None).transformer.parallel.block_bytes
        longer = dict(CLIP, num_frames=CLIP["num_frames"] + 17)
        base_longer = self.pipeline.generate(PROMPT, seed=8, **longer)
        from abstractvision.backends.minimax_h3_parallel import ParallelBlocks

        for name, budgets, fit, waiting, peer in (
            ("every block stays on both", None, [4, 4], 0, False),
            ("no block stays", [0, 0], [0, 0], 4, False),
            ("blocks of one device wait in host memory too", [4 * size, 0], [2, 0], 4, False),
            ("blocks of one device are fetched by the other", [4 * size, 0], [2, 0], 2, True),
            ("uneven devices", [5 * size, 3 * size], [3, 1], 1, True),
        ):
            with self.subTest(name):
                ParallelBlocks.prefer_peer = peer
                try:
                    pipeline = self._on_two_devices(self.root, budgets)
                finally:
                    ParallelBlocks.prefer_peer = False
                out = pipeline.generate(PROMPT, seed=7, **CLIP)
                engine = pipeline.transformer.parallel
                self.assertEqual(engine.fit, fit)
                self.assertEqual(len(engine.host), waiting)
                self.assertEqual(out.metadata["transformer_placement"], "parallel")
                self.assertEqual(out.metadata["transformer_blocks_per_device"], fit)
                self.assertEqual(out.metadata["transformer_blocks_resident"], min(fit))
                self._assert_close_clip(out, self.base)
                # Another sequence length on the same transformer, then the first one again.
                self._assert_close_clip(pipeline.generate(PROMPT, seed=8, **longer), base_longer)
                self._assert_close_clip(pipeline.generate(PROMPT, seed=7, **CLIP), self.base)
        self.assertEqual(self.base.metadata["transformer_placement"], "sequence")

    def test_blocks_as_bytes_on_one_device_give_the_same_clip(self):
        size = self._on_two_devices(self.root, None).transformer.parallel.block_bytes
        for name, budget, fit in (("every block stays", None, 4), ("one stays", 3 * size, 1)):
            with self.subTest(name):
                pipeline = h3.MiniMaxH3TorchPipeline(self.root, devices=["cpu"])
                pipeline.transformer = h3.H3Transformer(
                    pipeline.weights,
                    ["cpu"],
                    torch.float32,
                    parallel=True,
                    block_budget_bytes=None if budget is None else [budget],
                )
                pipeline._planned_rows = 10**9
                self.addCleanup(pipeline.unload)
                out = pipeline.generate(PROMPT, seed=7, **CLIP)
                self.assertEqual(out.metadata["transformer_placement"], "single")
                self.assertEqual(out.metadata["transformer_blocks_per_device"], [fit])
                self.assertEqual(out.metadata["transformer_blocks_streamed"], 4 - fit)
                self.assertTrue(np.array_equal(_frames(out), _frames(self.base)))
                self.assertTrue(np.array_equal(out.audio, self.base.audio))

    def test_packages_and_adapters_run_on_two_devices_at_once(self):
        from abstractvision.backends import minimax_h3_package as package

        file, _ = self._write_adapter("adapter-two-devices.safetensors", "diffusers", 2)
        adapters = [h3.H3Adapter(str(file))]
        roots = [self.root]
        for bits in (8, 4):
            target = Path(self._folder) / f"package-two-devices-{bits}"
            package.write_package(self.root, target, bits, device="cpu")
            roots.append(target)
        for root in roots:  # plain layers take the adapter into their weight, packed ones keep it
            with self.subTest(root=Path(root).name):
                sequence = h3.MiniMaxH3TorchPipeline(root, devices=["cpu"], adapters=adapters)
                self.addCleanup(sequence.unload)
                one = sequence.generate(PROMPT, seed=3, **CLIP)
                two = self._on_two_devices(root, [0, 0], adapters).generate(PROMPT, seed=3, **CLIP)
                self._assert_close_clip(two, one)
                self.assertEqual(two.metadata["adapters"][0]["matched_modules"], 3)

    def test_a_placement_is_refused_where_it_cannot_run(self):
        with self.assertRaises(ValueError):
            h3.MiniMaxH3TorchPipeline(self.root, devices=["cpu"], placement="diagonal")
        self.assertFalse(self.pipeline.runs_blocks_in_parallel())
        pipeline = h3.MiniMaxH3TorchPipeline(self.root, devices=["cpu"], placement="parallel")
        self.addCleanup(pipeline.unload)
        with self.assertRaises(ValueError):
            pipeline.generate(PROMPT, seed=7, **CLIP)

    def test_a_decode_on_several_devices_is_the_decode_of_one(self):
        vae = self.pipeline.codecs.load_video(("decoder",), "cpu")
        ratio = vae.spatial_compression_ratio
        released = (
            vae.tile_sample_min_height,
            vae.tile_sample_min_width,
            vae.tile_sample_min_overlap_height,
            vae.tile_sample_min_overlap_width,
        )
        vae.enable_tiling(4 * ratio, 4 * ratio, ratio, ratio)  # several tiles on a small canvas
        try:
            generator = torch.Generator().manual_seed(0)
            channels = self.pipeline.codecs.video_geometry()["latent_channels"]
            for frames in (3, 9, 13):
                with self.subTest(latent_frames=frames):
                    latents = torch.randn(1, channels, frames, 7, 10, generator=generator)
                    with torch.no_grad():
                        one = vae.decode(latents, return_dict=False)[0]
                        helpers = [self.pipeline.codecs.helper_decoder("cpu") for _ in range(2)]
                        for helping, batch in (([], 1), ([], 4), (helpers, 2), (helpers[:1], 8)):
                            several = h3.decode_on_devices(vae, helping, latents, tile_batch=batch)
                            # A batch of tiles and one tile differ by the rounding of a product.
                            self.assertEqual(one.shape, several.shape)
                            self.assertLess(float((one - several).abs().max()), 1e-5)
                        # A device that runs out of memory hands its tiles back.
                        said: list[str] = []
                        recovered = h3.decode_on_devices(
                            vae, [_NoRoom(helpers[0])], latents, log=said.append
                        )
                        self.assertLess(float((one - recovered).abs().max()), 1e-5)
                        self.assertEqual(len(said), 1)
                    self.assertEqual(self.pipeline.codecs.video_device, torch.device("cpu"))
        finally:
            vae.enable_tiling(*released)

    def test_feed_forward_in_row_chunks_gives_the_same_clip(self):
        previous = h3.FEED_FORWARD_ROWS
        h3.FEED_FORWARD_ROWS = 100
        try:
            chunked = h3.MiniMaxH3TorchPipeline(self.root, devices=["cpu"]).generate(
                PROMPT, seed=7, **CLIP
            )
        finally:
            h3.FEED_FORWARD_ROWS = previous
        self.assertLessEqual(int(np.abs(_frames(chunked) - _frames(self.base)).max()), 1)
        self.assertLess(float(np.abs(chunked.audio - self.base.audio).max()), 1e-5)

    def test_memory_modes_give_the_same_clip_and_say_what_they_freed(self):
        for mode, released in (("low", True), ("lowest", True)):
            with self.subTest(mode):
                pipeline = h3.MiniMaxH3TorchPipeline(self.root, devices=["cpu"], memory_mode=mode)
                out = pipeline.generate(PROMPT, seed=7, **CLIP)
                self.assertTrue(np.array_equal(_frames(out), _frames(self.base)))
                self.assertEqual(out.metadata["transformer_released"], released)
                self.assertIsNone(pipeline.transformer)
        with self.assertRaises(ValueError):
            h3.MiniMaxH3TorchPipeline(self.root, devices=["cpu"], memory_mode="tiny")

    def test_requests_the_model_cannot_run_are_refused_by_field(self):
        plan = self.pipeline.plan
        for kwargs, field in (
            ({"width": 100, "height": 64}, "width"),
            ({"width": 64, "height": 320}, "width"),  # 1:5
            ({"num_frames": 346}, "num_frames"),  # rounds up to 362: over 15 seconds
            ({"num_frames": 50}, "num_frames"),  # rounds up to 56: under 5 seconds
            ({"steps": -1}, "steps"),
        ):
            with self.subTest(kwargs), self.assertRaises(CapabilityNotSupportedError) as caught:
                plan(**kwargs)
            self.assertEqual(caught.exception.field, field)
        with self.assertRaises(ValueError):
            plan(width=96)
        self.assertEqual(plan(num_frames=125).num_frames, 141)  # the next 17n+5
        self.assertEqual(plan(num_frames=125).requested_frames, 125)
        with self.assertRaises(ValueError):
            self.pipeline.generate("   ", seed=1, **CLIP)

    def test_cancellation_stops_before_the_next_step(self):
        steps = []

        def progress(phase, step, total):
            steps.append((phase, step))

        with self.assertRaises(RuntimeError):
            self.pipeline.generate(
                PROMPT,
                seed=7,
                progress=progress,
                cancelled=lambda: len([s for s in steps if s[0] == "denoise"]) >= 2,
                **CLIP,
            )
        self.assertEqual([step for phase, step in steps if phase == "denoise"], [1, 2])

    def test_progress_reports_every_step_then_the_decode(self):
        seen = []
        self.pipeline.generate(
            PROMPT,
            seed=7,
            progress=lambda phase, step, total: seen.append((phase, step, total)),
            **CLIP,
        )
        self.assertEqual(seen[0], ("start", 0, 4))
        self.assertEqual(
            [entry for entry in seen if entry[0] == "denoise"],
            [("denoise", n, 4) for n in (1, 2, 3, 4)],
        )
        self.assertEqual([entry[0] for entry in seen[-2:]], ["decode", "generated"])

    def test_modulation_tables_kept_on_disk_give_the_same_clip(self):
        folder = Path(self._folder) / "tables"
        said: list[str] = []
        first = h3.MiniMaxH3TorchPipeline(
            self.root, devices=["cpu"], table_cache=folder, log=said.append
        )
        self.assertTrue(
            np.array_equal(_frames(first.generate(PROMPT, seed=7, **CLIP)), _frames(self.base))
        )
        files = list(folder.glob("minimax-h3-tables-*.safetensors"))
        self.assertEqual(len(files), 1)
        self.assertFalse(any("read from" in line for line in said))

        said.clear()
        second = h3.MiniMaxH3TorchPipeline(
            self.root, devices=["cpu"], table_cache=folder, log=said.append
        )
        out = second.generate(PROMPT, seed=7, **CLIP)
        self.assertTrue(any("read from" in line for line in said))
        self.assertTrue(np.array_equal(_frames(out), _frames(self.base)))
        self.assertTrue(np.array_equal(out.audio, self.base.audio))

        # Another schedule is another file; a file that cannot be read is computed again.
        second.generate(PROMPT, seed=7, **{**CLIP, "steps": 3})
        self.assertEqual(len(list(folder.glob("minimax-h3-tables-*.safetensors"))), 2)
        files[0].write_bytes(b"not a tensor file")
        said.clear()
        third = h3.MiniMaxH3TorchPipeline(
            self.root, devices=["cpu"], table_cache=folder, log=said.append
        )
        self.assertTrue(
            np.array_equal(_frames(third.generate(PROMPT, seed=7, **CLIP)), _frames(self.base))
        )
        self.assertTrue(any("could not be read" in line for line in said))

    # ------------------------------------------------------------------ packages

    def test_packages_written_from_the_snapshot_run(self):
        from abstractvision.backends import minimax_h3_package as package
        from abstractvision.backends import packed_weights as pw

        base_first = self.pipeline.generate(PROMPT, image=self.first, seed=11, **CLIP)
        for bits, transformer_bits, conditioner_bits, tolerance in (
            (None, None, None, 1e-6),
            (8, 8, 8, 1e-5),
            (4, 6, 4, 1e-4),
        ):
            with self.subTest(bits=bits):
                target = Path(self._folder) / f"package-{bits}"
                package.write_package(self.root, target, bits, device="cpu")
                for name in (
                    "LICENSE",
                    "NOTICE",
                    "tokenizer/tokenizer.json",
                    "transformer/config.json",
                    "vae/model.safetensors.index.json",
                ):
                    self.assertTrue((target / name).is_file(), name)
                packaged = h3.MiniMaxH3TorchPipeline(target, devices=["cpu"])
                self.addCleanup(packaged.unload)
                self.assertTrue(h3.MiniMaxH3TorchPipeline.handles(target))
                out = packaged.generate(PROMPT, seed=7, **CLIP)
                self.assertEqual(
                    out.metadata["weights_bits"],
                    {"transformer": transformer_bits, "text_encoder": conditioner_bits},
                )
                self.assertLessEqual(int(np.abs(_frames(out) - _frames(self.base)).max()), 2)
                self.assertLess(float(np.abs(out.audio - self.base.audio).max()), tolerance)
                keyframed = packaged.generate(PROMPT, image=self.first, seed=11, **CLIP)
                self.assertLess(float(np.abs(keyframed.audio - base_first.audio).max()), tolerance)

                store = pw.TensorStore.open(target / "transformer")
                self.addCleanup(store.close)
                packed = {key[: -len(".scales")] for key in store.keys() if key.endswith(".scales")}
                if bits is None:
                    self.assertEqual(packed, set())
                else:
                    self.assertIn("transformer_blocks.0.adaln_proj.linear", packed)
                    self.assertIn("token_refiner.refiner_blocks.0.ff.net.0.proj", packed)
                    # The float32 heads and the final modulation stay as released.
                    self.assertFalse(
                        packed
                        & {
                            "proj_out",
                            "audio_proj_out",
                            "norm_out.linear",
                            "time_embedder.linear_2",
                        }
                    )
                text = pw.TensorStore.open(target / "text_encoder")
                self.addCleanup(text.close)
                keys = set(text.keys())
                self.assertIn("language_model.layers.49.mlp.up_proj.weight", keys)
                self.assertNotIn("language_model.layers.50.mlp.up_proj.weight", keys)
                self.assertEqual(
                    len(text.shape("visual.patch_embed.proj.weight")), 2
                )  # the kernel, flattened
                video = pw.TensorStore.open(target / "vae")
                self.addCleanup(video.close)
                self.assertEqual(video.dtype_name("decoder.proj_in.weight"), "BF16")

    def test_a_package_is_not_packaged_again(self):
        from abstractvision.backends import minimax_h3_package as package

        target = Path(self._folder) / "package-once"
        package.write_package(self.root, target, 8, device="cpu")
        with self.assertRaises(ValueError):
            package.write_package(target, Path(self._folder) / "package-twice", 8, device="cpu")
        with self.assertRaises(ValueError):
            package.write_package(self.root, Path(self._folder) / "package-5", 5, device="cpu")

    # ------------------------------------------------------------------ adapters

    def _write_adapter(self, name, layout="diffusers", alpha=None, rank=4):
        from safetensors.torch import save_file

        generator = torch.Generator().manual_seed(5)
        state, merged = {}, {}
        reference = self.reference["transformer"]
        for path in (
            "transformer_blocks.1.attn.to_q",
            "transformer_blocks.2.ff.net.0.proj",
            "token_refiner.refiner_blocks.0.ff.net.2",
        ):
            layer = reference.get_submodule(path)
            down = torch.randn(rank, layer.in_features, generator=generator) * 0.2
            up = torch.randn(layer.out_features, rank, generator=generator) * 0.2
            if layout == "diffusers":
                state[f"{path}.lora_A.default.weight"] = down
                state[f"{path}.lora_B.default.weight"] = up
            else:
                state[f"diffusion_model.{path}.lora_down.weight"] = down
                state[f"diffusion_model.{path}.lora_up.weight"] = up
                state[f"diffusion_model.{path}.alpha"] = torch.tensor(float(alpha))
            merged[path] = (up, down)
        file = Path(self._folder) / name
        metadata = {"alpha": str(alpha)} if (alpha is not None and layout == "diffusers") else None
        save_file(state, str(file), metadata=metadata)
        return file, merged

    def test_an_adapter_gives_the_clip_of_merged_weights(self):
        import copy

        for layout, alpha, scale in (
            ("diffusers", 2, 1.0),
            ("diffusers", None, 0.5),
            ("kohya", 1, 1.0),
        ):
            with self.subTest(layout=layout, alpha=alpha):
                file, merged = self._write_adapter(
                    f"adapter-{layout}-{alpha}.safetensors", layout, alpha
                )
                factor = scale * (alpha if alpha is not None else 4) / 4
                reference = dict(self.reference)
                reference["transformer"] = copy.deepcopy(self.reference["transformer"])
                with torch.no_grad():
                    for path, (up, down) in merged.items():
                        reference["transformer"].get_submodule(path).weight += factor * up @ down
                pipeline = h3.MiniMaxH3TorchPipeline(
                    self.root, devices=["cpu"], adapters=[h3.H3Adapter(str(file), scale)]
                )
                mine = pipeline.generate(PROMPT, seed=3, **CLIP)
                report = mine.metadata["adapters"][0]
                self.assertEqual((report["matched_modules"], report["unmatched_modules"]), (3, 0))
                previous, self.reference = self.reference, reference
                try:
                    released = self._released_pipeline()(
                        prompt=h3.compose_prompt(PROMPT),
                        num_inference_steps=CLIP["steps"] + 1,
                        generator=torch.Generator().manual_seed(3),
                        output_type="np",
                        height=64,
                        width=96,
                        num_frames=124,
                    )
                finally:
                    self.reference = previous
                self._assert_same_clip(mine, released, places=5)
                self.assertGreater(
                    float(
                        np.abs(
                            mine.audio - self.pipeline.generate(PROMPT, seed=3, **CLIP).audio
                        ).max()
                    ),
                    1e-6,
                )

    def test_an_adapter_on_a_packed_layer_matches_the_plain_layer(self):
        from abstractvision.backends import minimax_h3_package as package

        file, _ = self._write_adapter("adapter-packed.safetensors", "diffusers", 2)
        target = Path(self._folder) / "package-adapter"
        package.write_package(self.root, target, 8, device="cpu")
        adapters = [h3.H3Adapter(str(file))]
        plain = h3.MiniMaxH3TorchPipeline(self.root, devices=["cpu"], adapters=adapters).generate(
            PROMPT, seed=3, **CLIP
        )
        packed_pipeline = h3.MiniMaxH3TorchPipeline(target, devices=["cpu"], adapters=adapters)
        self.addCleanup(packed_pipeline.unload)
        packed = packed_pipeline.generate(PROMPT, seed=3, **CLIP)
        self.assertLess(float(np.abs(plain.audio - packed.audio).max()), 1e-4)
        self.assertEqual(packed.metadata["adapters"][0]["matched_modules"], 3)

    def test_an_adapter_that_trains_nothing_known_is_refused(self):
        from safetensors.torch import save_file

        file = Path(self._folder) / "adapter-unknown.safetensors"
        save_file(
            {
                "blocks.9.attn.lora_A.weight": torch.zeros(2, 4),
                "blocks.9.attn.lora_B.weight": torch.zeros(4, 2),
            },
            str(file),
        )
        with self.assertRaises(ValueError):
            h3.H3Transformer(
                self.pipeline.weights, ["cpu"], torch.float32, adapters=[h3.H3Adapter(str(file))]
            )

    def test_a_turbo_schedule_without_its_adapter_names_the_download(self):
        import os
        from unittest import mock

        with (
            tempfile.TemporaryDirectory() as empty,
            mock.patch.dict(os.environ, {"HF_HUB_CACHE": empty, "HF_HOME": empty}),
        ):
            with mock.patch("huggingface_hub.try_to_load_from_cache", return_value=None):
                with self.assertRaises(FileNotFoundError) as caught:
                    h3.turbo_adapter_path("minimax-h3-turbo-544p")
        self.assertIn("minimax_h3_fl2v_turbo_8step_v1.0_bf16.safetensors", str(caught.exception))
        self.assertIn("abstractvision download", str(caught.exception))
        self.assertIsNone(h3.turbo_adapter_path("minimax-h3"))


if __name__ == "__main__":
    unittest.main()
