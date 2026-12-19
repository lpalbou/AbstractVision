"""Wan 2.2 on the Diffusers backend: text-to-video and image-to-video run on the PyTorch pipeline
of our own (`WanTorchPipeline`) in place of a vendor pipeline.

The real pipeline runs here, on the CPU, on miniature random-weight snapshots of the three models
(`_wan_tiny`), and every MP4 is read back with PyAV. Nothing is downloaded and no CUDA device is
used. Skipped where torch, a diffusers with Wan 2.2, PyAV or an MP4 encoder is missing.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "tests"))

from abstractvision.backends import video_export  # noqa: E402
from abstractvision.errors import (  # noqa: E402
    CapabilityNotSupportedError,
    GenerationCancelledError,
)
from abstractvision.types import (  # noqa: E402
    ImageGenerationRequest,
    ImageToVideoRequest,
    LoRAAdapterSpec,
    VideoGenerationRequest,
)

TI2V, T2V, I2V = "ti2v-5b", "t2v-a14b", "i2v-a14b"
KEYS = {TI2V: "wan2.2-ti2v-5b", T2V: "wan2.2-t2v-a14b", I2V: "wan2.2-i2v-a14b"}
OFFICIAL = {
    TI2V: "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
    T2V: "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
    I2V: "Wan-AI/Wan2.2-I2V-A14B-Diffusers",
}
PACKAGE_8BIT = {kind: f"AbstractFramework/{key}-diffusers-8bit" for kind, key in KEYS.items()}
PACKAGE_BF16 = {kind: f"AbstractFramework/{key}-diffusers-bf16" for kind, key in KEYS.items()}
# Small canvases on each model's grid (32 pixels for TI2V-5B, 16 for the A14B models), 9 frames.
CANVAS = {TI2V: (96, 64), T2V: (64, 48), I2V: (64, 48)}
FRAMES = 9
PROMPT = "a red fox trots through fresh snow"


def _missing_runtime() -> str | None:
    """Why the real pipeline cannot run here, or None when it can."""
    for module in (
        "torch",
        "diffusers",
        "transformers",
        "tokenizers",
        "accelerate",
        "PIL",
        "numpy",
    ):
        if importlib.util.find_spec(module) is None:
            return f"{module} is not installed"
    if importlib.util.find_spec("av") is None:
        return "PyAV is not installed (the tests read the MP4 back with it)"
    try:
        import inspect

        from diffusers import (  # noqa: F401
            AutoencoderKLWan,
            UniPCMultistepScheduler,
            WanImageToVideoPipeline,
            WanPipeline,
            WanTransformer3DModel,
        )
        from transformers import UMT5EncoderModel  # noqa: F401

        if "expand_timesteps" not in inspect.signature(WanPipeline.__init__).parameters:
            return "this diffusers predates Wan 2.2"
    except Exception as error:
        return f"this diffusers / transformers has no Wan 2.2 ({error})"
    if video_export.available_encoder() is None:
        return "no MP4 encoder (ffmpeg, imageio-ffmpeg or PyAV)"
    return None


def _png(width: int, height: int, mode: str = "RGB") -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    color = (200, 120, 40) if mode == "RGB" else (200, 120, 40, 128)
    Image.new(mode, (width, height), color).save(buffer, format="PNG")
    return buffer.getvalue()


class WanDiffusersBackendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        reason = _missing_runtime()
        if reason:
            raise unittest.SkipTest(reason)
        import _wan_tiny as tiny

        from abstractvision.backends import huggingface_diffusers as hd
        from abstractvision.backends import mflux

        cls.hd, cls.mflux, cls.tiny = hd, mflux, tiny
        # Where `ftfy` is not installed the vendor prompt cleaning gets a stand-in.
        tiny.ensure_prompt_cleaning()
        cls._tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls._tmp.cleanup)
        cls.root = Path(cls._tmp.name)
        cls.snapshots = {
            kind: tiny.build_snapshot(cls.root / kind, kind) for kind in (TI2V, T2V, I2V)
        }
        cls.adapter = cls._write_adapter(cls.root / "adapter.safetensors")

    @classmethod
    def _write_adapter(cls, path: Path) -> Path:
        """A rank-2 LoRA on one attention projection of the miniature transformers, PEFT names."""
        import torch
        from safetensors import safe_open
        from safetensors.torch import save_file

        module = "blocks.0.attn1.to_q"
        weights = next((cls.snapshots[T2V] / "transformer").glob("*.safetensors"))
        with safe_open(str(weights), framework="pt") as handle:
            out_features, in_features = handle.get_slice(f"{module}.weight").get_shape()
        generator = torch.Generator().manual_seed(7)
        save_file(
            {
                f"transformer.{module}.lora_A.weight": torch.randn(
                    2, in_features, generator=generator
                ),
                f"transformer.{module}.lora_B.weight": torch.randn(
                    out_features, 2, generator=generator
                ),
            },
            str(path),
        )
        return path

    def setUp(self):
        # TI2V-5B is not run below 832x480 through AbstractVision; the miniature model is.
        self._ti2v_minimum(64, 64)

    def _ti2v_minimum(self, width: int, height: int) -> None:
        for name, value in (
            ("WAN_TI2V_PRACTICAL_MIN_WIDTH", width),
            ("WAN_TI2V_PRACTICAL_MIN_HEIGHT", height),
        ):
            patcher = mock.patch.object(self.mflux, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def _backend(self, kind=TI2V, model=None, *, device="cpu", **config):
        backend = self.hd.HuggingFaceDiffusersVisionBackend(
            config=self.hd.HuggingFaceDiffusersBackendConfig(
                model_id=str(model if model is not None else self.snapshots[kind]),
                device=device,
                **config,
            )
        )
        self.addCleanup(backend.unload)
        return backend

    def _catalog_backend(self, model, cached=None, partial=None, **config):
        """A backend configured with a repository id or a name. `cached` maps a repository to the
        snapshot folder the cache holds for it, `partial` to an incomplete one; no cache of this
        machine is read."""
        backend = self._backend(model=model, **config)

        def lookup(found):
            return lambda model_id=None: found.get(
                str(model_id if model_id is not None else backend._cfg.model_id)
            )

        backend._resolve_snapshot_dir = lookup(dict(cached or {}))
        backend._resolve_any_snapshot_dir = lookup(dict(partial or {}))
        return backend

    @staticmethod
    def _clip(kind=TI2V, **fields):
        width, height = CANVAS[kind]
        values = {"width": width, "height": height, "num_frames": FRAMES, "steps": 2, "seed": 1}
        values.update(fields)
        return values

    def _request(self, kind=TI2V, **fields):
        return VideoGenerationRequest(prompt=PROMPT, **self._clip(kind, **fields))

    def _image_request(self, kind=TI2V, image=None, **fields):
        return ImageToVideoRequest(
            image=image if image is not None else _png(120, 80),
            prompt="it turns",
            **self._clip(kind, **fields),
        )

    # Recognition and capabilities

    def test_a_folder_is_recognised_by_its_index_and_a_catalog_name_by_its_name(self):
        for kind, key in KEYS.items():
            backend = self._backend(kind)
            self.assertEqual(backend._wan_kind().key, key)
            self.assertFalse(backend._runs_minimax_h3())
            self.assertIsNone(backend._own_pipeline_class())
        unresolved = self._catalog_backend(PACKAGE_8BIT[T2V])
        for kind, key in KEYS.items():
            names = (key, OFFICIAL[kind], PACKAGE_8BIT[kind], PACKAGE_BF16[kind].split("/")[1])
            for name in names:
                self.assertEqual(unresolved._wan_kind(name).key, key, name)
        # The catalog entry of an A14B model is not the id of its Diffusers repository.
        self.assertEqual(unresolved._wan_kind("Wan-AI/Wan2.2-T2V-A14B").key, KEYS[T2V])
        for name in (
            "Wan-AI/Wan2.1-VACE-1.3B-diffusers",
            "MiniMaxAI/MiniMax-H3",
            "runwayml/stable-diffusion-v1-5",
            "wan2.2",
        ):
            self.assertIsNone(unresolved._wan_kind(name), name)
        # A mirror the catalog does not list is recognised by its cached snapshot.
        mirror = self._catalog_backend("mirror/wan", cached={"mirror/wan": self.snapshots[I2V]})
        self.assertEqual(mirror._wan_kind().key, KEYS[I2V])
        self.assertIsNone(self._catalog_backend("mirror/other")._wan_kind())

    def test_each_model_lists_the_tasks_it_serves_the_modes_and_no_soundtrack(self):
        tasks = {
            TI2V: ["image_to_video", "text_to_video"],
            T2V: ["text_to_video"],
            I2V: ["image_to_video"],
        }
        for kind, expected in tasks.items():
            with self.subTest(kind=kind):
                backend = self._backend(kind)
                capabilities = backend.get_capabilities()
                self.assertEqual(capabilities.supported_tasks, expected)
                self.assertEqual(tuple(capabilities.memory_modes), ("default", "low", "lowest"))
                self.assertEqual(capabilities.cancellation, "step")
                self.assertIs(capabilities.generates_audio, False)
                self.assertIsNone(capabilities.quantize_bits)
                for task in ("text_to_video", "image_to_video"):
                    self.assertEqual(backend.supported_request_options(task), {"generate_audio"})
                self.assertEqual(backend.supported_request_options("text_to_image"), frozenset())
                self.assertFalse(backend.has_loaded_model())

    def test_an_image_task_is_refused_before_any_vendor_pipeline_loads(self):
        for kind, tasks in ((TI2V, "text_to_video and image_to_video"), (I2V, "image_to_video")):
            backend = self._backend(kind)
            with mock.patch.object(
                self.hd,
                "_lazy_import_diffusers",
                side_effect=AssertionError("a vendor pipeline loaded"),
            ):
                with self.assertRaisesRegex(CapabilityNotSupportedError, f"for {tasks} only"):
                    backend.generate_image(ImageGenerationRequest(prompt="a fox"))
            self.assertFalse(backend.has_loaded_model())

    def test_the_other_task_of_a_one_task_model_is_refused_by_name(self):
        text_only, image_only = self._backend(T2V), self._backend(I2V)
        with self.assertRaises(CapabilityNotSupportedError) as raised:
            text_only.image_to_video(self._image_request(T2V))
        self.assertEqual(raised.exception.field, "image")
        self.assertIn("runs text_to_video only, not image_to_video", str(raised.exception))
        with self.assertRaises(CapabilityNotSupportedError) as raised:
            image_only.generate_video(self._request(I2V))
        self.assertEqual(raised.exception.field, "image")
        self.assertIn("runs image_to_video only, not text_to_video", str(raised.exception))
        self.assertIn("wan2.2-ti2v-5b or wan2.2-t2v-a14b", str(raised.exception))
        # The normalization a manager runs refuses it the same way.
        with self.assertRaises(CapabilityNotSupportedError):
            image_only.normalize_video_generation_request(self._request(I2V))
        with self.assertRaises(CapabilityNotSupportedError):
            text_only.normalize_image_to_video_request(self._image_request(T2V))
        self.assertFalse(text_only.has_loaded_model() or image_only.has_loaded_model())

    # Generation

    def test_text_to_video_returns_a_silent_mp4(self):
        backend = self._backend(TI2V)
        asset = backend.generate_video(self._request(TI2V, steps=3, seed=11))

        self.assertEqual((asset.media_type, asset.mime_type), ("video", "video/mp4"))
        self.assertIsNone(asset.audio)
        probe = video_export.probe_mp4(asset.data)
        self.assertEqual((probe["width"], probe["height"], probe["frames"]), (96, 64, FRAMES))
        self.assertEqual(
            (probe["fps"], probe["video_codec"], probe["audio_streams"]), (24.0, "h264", 0)
        )

        meta = asset.metadata
        snapshot = self.snapshots[TI2V]
        self.assertEqual((meta["source"], meta["model_id"]), ("diffusers", str(snapshot)))
        # As on the MLX-Gen backend: `model` is what ran, `base_model` the model's key.
        self.assertEqual((meta["model"], meta["base_model"]), (snapshot.name, "wan2.2-ti2v-5b"))
        self.assertEqual((meta["task"], meta["seed"], meta["steps"]), ("text_to_video", 11, 3))
        self.assertEqual((meta["width"], meta["height"], meta["num_frames"]), (96, 64, FRAMES))
        self.assertEqual((meta["fps"], meta["guidance_scale"]), (24.0, 5.0))
        # TI2V-5B at 832x480 or below runs at the 480p flow shift, as on the MLX-Gen backend.
        self.assertEqual(meta["flow_shift"], 3.0)
        self.assertNotIn("guidance_2", meta)
        # A request without a negative prompt runs with an empty one, as on the MLX-Gen backend.
        self.assertEqual(meta["negative_prompt"], "")
        self.assertEqual((meta["memory_mode"], meta["devices"]), ("default", ["cpu"]))
        self.assertIsNone(meta["quantization_bits"])
        self.assertIn(meta["encoder"], ("ffmpeg", "pyav"))
        self.assertEqual((meta["video_codec"], meta["audio_muxed"]), ("h264", False))
        # What the pipeline reports about the run is all there.
        for key in (
            "frames",
            "duration_seconds",
            "tokens",
            "dtype",
            "weights_bits",
            "experts",
            "transformer_released",
            "adapters",
            "timings_seconds",
            "step_seconds",
            "total_seconds",
            "peak_bytes",
        ):
            self.assertIn(key, meta)
        self.assertNotIn("requested_lora_adapters", meta)
        json.dumps(meta)  # a host stores it as JSON

    def test_a_two_expert_model_runs_each_expert_at_its_guidance(self):
        backend = self._backend(T2V)
        asset = backend.generate_video(
            self._request(T2V, steps=4, negative_prompt="blurry static low quality")
        )
        meta = asset.metadata
        probe = video_export.probe_mp4(asset.data)
        self.assertEqual((probe["width"], probe["height"], probe["frames"]), (64, 48, FRAMES))
        self.assertEqual(probe["fps"], 16.0)
        self.assertEqual((meta["base_model"], meta["fps"]), ("wan2.2-t2v-a14b", 16.0))
        # The model's guidance for the high-noise expert, and its own default for the low-noise one.
        self.assertEqual((meta["guidance_scale"], meta["guidance_2"]), (4.0, 3.0))
        self.assertEqual(meta["flow_shift"], 3.0)
        self.assertEqual(meta["negative_prompt"], "blurry static low quality")
        self.assertEqual(
            [(expert["expert"], expert["steps"]) for expert in meta["experts"]],
            [("transformer", 2), ("transformer_2", 2)],
        )
        asset = backend.generate_video(
            self._request(T2V, guidance_scale=2.5, guidance_2=1.5, flow_shift=5.0, fps=20)
        )
        meta = asset.metadata
        self.assertEqual((meta["guidance_scale"], meta["guidance_2"]), (2.5, 1.5))
        self.assertEqual((meta["flow_shift"], meta["fps"]), (5.0, 20.0))
        self.assertEqual(video_export.probe_mp4(asset.data)["fps"], 20.0)

    def test_image_to_video_letterboxes_the_first_frame_onto_the_canvas(self):
        pipeline_class = self.hd.WanTorchPipeline
        real = pipeline_class.generate
        for kind in (TI2V, I2V):
            generated = {}

            def spy(pipe, prompt, generated=generated, **kwargs):
                generated.update(kwargs)
                return real(pipe, prompt, **kwargs)

            backend = self._backend(kind)
            width, height = CANVAS[kind]
            with self.subTest(kind=kind), mock.patch.object(pipeline_class, "generate", spy):
                asset = backend.image_to_video(self._image_request(kind, image=_png(100, 100)))
                # The square picture is fitted inside the canvas and centred on black.
                self.assertEqual(generated["image"].size, (width, height))
                self.assertEqual(generated["image"].mode, "RGB")
                self.assertEqual(generated["image"].getpixel((0, 0)), (0, 0, 0))
                self.assertEqual(
                    generated["image"].getpixel((width // 2, height // 2)), (200, 120, 40)
                )
                self.assertEqual((generated["width"], generated["height"]), (width, height))
                conditioning = asset.metadata["conditioning_image"]
                self.assertEqual(conditioning["mode"], "letterbox")
                self.assertEqual(
                    (conditioning["source_width"], conditioning["source_height"]), (100, 100)
                )
                self.assertEqual(
                    (conditioning["fit_width"], conditioning["fit_height"]), (height,) * 2
                )
                self.assertEqual(
                    conditioning["pad_left"] + conditioning["pad_right"], width - height
                )
                self.assertEqual(asset.metadata["task"], "image_to_video")
                probe = video_export.probe_mp4(asset.data)
                self.assertEqual(
                    (probe["width"], probe["height"], probe["frames"], probe["audio_streams"]),
                    (width, height, FRAMES, 0),
                )
        # The A14B image-to-video model runs both experts at its own guidance.
        self.assertEqual(
            (asset.metadata["guidance_scale"], asset.metadata["guidance_2"]), (3.5, 3.5)
        )
        # A picture of the canvas's size passes through; transparency is flattened onto black.
        asset = self._backend(TI2V).image_to_video(
            self._image_request(TI2V, image=_png(96, 64, "RGBA"))
        )
        self.assertEqual(asset.metadata["conditioning_image"]["mode"], "passthrough")

    def test_image_to_video_needs_a_prompt_and_an_image_it_can_read(self):
        backend = self._backend(I2V)
        with self.assertRaisesRegex(ValueError, "needs a prompt, also with a first frame"):
            backend.image_to_video(ImageToVideoRequest(image=_png(64, 48), **self._clip(I2V)))
        with self.assertRaisesRegex(ValueError, "image could not be decoded as a picture"):
            backend.image_to_video(self._image_request(I2V, image=b"not an image"))
        self.assertFalse(backend.has_loaded_model())

    def test_the_pipeline_is_kept_between_requests_and_released_by_unload(self):
        backend = self._backend(TI2V)
        self.assertFalse(backend.has_loaded_model())
        backend.generate_video(self._request())
        pipe = backend._pipelines["t2v"]
        self.assertTrue(backend.has_loaded_model())
        self.assertIs(backend._pipelines["i2v"], pipe)
        self.assertTrue(pipe._transformers)

        backend.image_to_video(self._image_request())
        self.assertIs(backend._pipelines["t2v"], pipe)

        backend.unload()
        self.assertFalse(backend.has_loaded_model())
        self.assertEqual(backend._pipelines, {})
        self.assertIsNone(backend._own_video_key)
        # The pipeline's own unload ran: no transformer, and its weight files are closed.
        self.assertEqual(pipe._transformers, {})
        self.assertEqual(pipe.weights._stores, {})
        backend.generate_video(self._request())
        self.assertIsNot(backend._pipelines["t2v"], pipe)

    def test_a_package_made_from_a_snapshot_runs_at_its_stored_width(self):
        package = self.tiny.write_package(self.snapshots[T2V], self.root / "package-8bit", 8)
        backend = self._backend(model=package)
        self.assertEqual(backend._wan_kind().key, KEYS[T2V])
        asset = backend.generate_video(self._request(T2V))

        meta = asset.metadata
        self.assertEqual(meta["weights_bits"], {"transformer": 8, "transformer_2": 8})
        self.assertEqual((meta["quantization_bits"], meta["model"]), (8, "package-8bit"))
        self.assertEqual(video_export.probe_mp4(asset.data)["frames"], FRAMES)

    # Defaults

    def test_a_silent_request_takes_the_defaults_of_the_mlx_gen_backend(self):
        from abstractvision.model_capabilities import VisionModelCapabilitiesRegistry

        registry = VisionModelCapabilitiesRegistry()
        # fps, frames, steps, guidance, low-noise guidance.
        expected = {
            TI2V: (24, 121, 50, 5.0, None),
            T2V: (16, 81, 40, 4.0, 3.0),
            I2V: (16, 81, 40, 3.5, 3.5),
        }
        self._ti2v_minimum(832, 480)
        for kind, (fps, frames, steps, guidance, guidance_2) in expected.items():
            backend = self._backend(kind)
            if kind == I2V:
                request = ImageToVideoRequest(image=_png(64, 48), prompt=PROMPT)
                normalized = backend.normalize_image_to_video_request(request)
                task = "image_to_video"
            else:
                request = VideoGenerationRequest(prompt=PROMPT)
                normalized = backend.normalize_video_generation_request(request)
                task = "text_to_video"
            with self.subTest(kind=kind):
                self.assertEqual((normalized.width, normalized.height), (832, 480))
                self.assertEqual(
                    (normalized.fps, normalized.num_frames, normalized.steps), (fps, frames, steps)
                )
                self.assertEqual(
                    (normalized.guidance_scale, normalized.guidance_2), (guidance, guidance_2)
                )
                self.assertEqual(normalized.flow_shift, 3.0)
                canvas = self.mflux.WAN_VIDEO_DEFAULT_CANVASES[KEYS[kind]]
                self.assertEqual(
                    (canvas.width, canvas.height, canvas.fps, canvas.frames, canvas.steps),
                    (832, 480, fps, frames, steps),
                )
                # The catalog states the same defaults for the model.
                params = registry.get(OFFICIAL[kind]).tasks[task].params
                for name in ("width", "height", "fps", "num_frames", "steps", "guidance_scale"):
                    self.assertEqual(params[name]["default"], getattr(normalized, name), name)
                self.assertEqual(params["flow_shift"]["default"], normalized.flow_shift)
                if guidance_2 is not None:
                    self.assertEqual(params["guidance_2"]["default"], guidance_2)
                # A normalized request is accepted again, unchanged.
                again = type(backend).normalize_video_generation_request
                if kind == I2V:
                    again = type(backend).normalize_image_to_video_request
                self.assertEqual(again(backend, normalized), normalized)
        # Above 832x480, TI2V-5B keeps the pipeline's 720p flow shift; a given value stands.
        backend = self._backend(TI2V)
        large = backend.normalize_video_generation_request(
            VideoGenerationRequest(prompt=PROMPT, width=1280, height=704, steps=20, fps=12)
        )
        self.assertEqual((large.flow_shift, large.steps, large.fps), (5.0, 20, 12))
        self.assertEqual(large.num_frames, 121)
        given = backend.normalize_video_generation_request(
            VideoGenerationRequest(prompt=PROMPT, extra={"flow_shift": 4.0})
        )
        self.assertEqual(given.flow_shift, 4.0)
        self.assertFalse(backend.has_loaded_model())

    def test_ti2v_5b_is_not_run_below_its_practical_canvas(self):
        self._ti2v_minimum(832, 480)
        backend = self._backend(TI2V)
        for width, height in ((96, 64), (640, 480), (832, 448)):
            with self.subTest(size=(width, height)):
                with self.assertRaises(CapabilityNotSupportedError) as raised:
                    backend.generate_video(self._request(width=width, height=height))
                self.assertEqual(raised.exception.field, "width")
                self.assertIn("832x480", str(raised.exception))
        for width, height in ((832, 480), (480, 832)):
            backend.normalize_video_generation_request(
                VideoGenerationRequest(prompt=PROMPT, width=width, height=height)
            )
        # The A14B models have no such floor.
        self._backend(T2V).normalize_video_generation_request(self._request(T2V))
        self.assertFalse(backend.has_loaded_model())

    # Refusals

    def test_what_the_model_does_not_take_is_refused_by_name_before_anything_loads(self):
        backend = self._backend(TI2V)
        adapter = str(self.adapter)
        cases = (
            ("soundscape", {"soundscape": "wind"}),
            ("music", {"music": "sparse piano"}),
            ("audio_shift", {"audio_shift": 3.0}),
            ("generate_audio", {"generate_audio": True}),
            ("music", {"extra": {"music": "sparse piano"}}),
            ("quantize", {"quantize": 8}),
            ("max_sequence_length", {"extra": {"max_sequence_length": 256}}),
            ("vae_tiling", {"extra": {"vae_tiling": False}}),
            ("extra", {"extra": {"vae_tiling": False, "max_sequence_length": 256}}),
            ("guidance_2", {"guidance_2": 3.0}),
            (
                "lora_adapters",
                {"lora_adapters": [LoRAAdapterSpec(source=adapter, target_role="text_encoder")]},
            ),
            (
                "lora_adapters",
                {
                    "lora_adapters": [
                        LoRAAdapterSpec(source=adapter, target_role="low_noise_transformer")
                    ]
                },
            ),
        )
        for field, fields in cases:
            with self.subTest(field=field, fields=sorted(fields)):
                with self.assertRaises(CapabilityNotSupportedError) as raised:
                    backend.generate_video(self._request(**fields))
                self.assertEqual(raised.exception.field, field)
                # The normalization a manager runs refuses it too.
                with self.assertRaises(CapabilityNotSupportedError) as raised:
                    backend.normalize_video_generation_request(self._request(**fields))
                self.assertEqual(raised.exception.field, field)
                self.assertFalse(backend.has_loaded_model())
        with self.assertRaises(CapabilityNotSupportedError) as raised:
            backend.generate_video(self._request(generate_audio=True))
        self.assertEqual(raised.exception.supported, (False,))
        # A two-expert model needs the expert an adapter trains.
        two_experts = self._backend(T2V)
        for role in (None, "transformer_3"):
            with self.assertRaises(CapabilityNotSupportedError) as raised:
                two_experts.generate_video(
                    self._request(
                        T2V, lora_adapters=[LoRAAdapterSpec(source=adapter, target_role=role)]
                    )
                )
            self.assertEqual(raised.exception.field, "lora_adapters")
            self.assertEqual(
                raised.exception.supported, ("high_noise_transformer", "low_noise_transformer")
            )
        self.assertFalse(two_experts.has_loaded_model())

    def test_a_request_for_a_silent_clip_is_what_the_model_generates(self):
        backend = self._backend(TI2V)
        asset = backend.generate_video(self._request(generate_audio=False))
        self.assertEqual(video_export.probe_mp4(asset.data)["audio_streams"], 0)
        asset = backend.generate_video(self._request(extra={"generate_audio": False}))
        self.assertIsNone(asset.audio)

    def test_a_value_of_the_wrong_kind_is_a_value_error(self):
        backend = self._backend(TI2V)
        cases = (
            ("needs a prompt", {"prompt": "  "}),
            ("steps must be a whole number", {"steps": 2.5}),
            ("num_frames must be a number", {"num_frames": "9"}),
            ("guidance_scale must be a number", {"guidance_scale": "high"}),
            ("generate_audio must be true or false", {"generate_audio": "no"}),
            ("negative_prompt must be a string", {"negative_prompt": 3}),
        )
        for message, fields in cases:
            with self.subTest(message=message):
                values = self._clip(**fields)
                prompt = values.pop("prompt", PROMPT)
                with self.assertRaisesRegex(ValueError, message):
                    backend.generate_video(VideoGenerationRequest(prompt=prompt, **values))
                self.assertFalse(backend.has_loaded_model())

    def test_the_pipeline_refuses_a_canvas_a_frame_count_or_a_rate_it_does_not_run(self):
        backend = self._backend(TI2V)
        cases = (
            ("width", {"width": 100}),
            ("height", {"height": 72}),
            ("num_frames", {"num_frames": 10}),
            ("num_frames", {"num_frames": 0}),
            ("steps", {"steps": 0}),
            ("fps", {"fps": 0}),
            ("flow_shift", {"flow_shift": 0.0}),
        )
        for field, fields in cases:
            with self.subTest(fields=fields):
                with self.assertRaises(CapabilityNotSupportedError) as raised:
                    backend.generate_video(self._request(**fields))
                self.assertEqual(raised.exception.field, field)
        # The pipeline object exists by then; it has read no transformer.
        self.assertEqual(backend._pipelines["t2v"]._transformers, {})

    def test_a_weight_variant_and_float16_are_refused(self):
        for config, field in (
            ({"variant": "fp16"}, "variant"),
            ({"torch_dtype": "float16"}, "torch_dtype"),
        ):
            backend = self._backend(TI2V, **config)
            with self.subTest(field=field):
                with self.assertRaises(CapabilityNotSupportedError) as raised:
                    backend.generate_video(self._request())
                self.assertEqual(raised.exception.field, field)
                self.assertFalse(backend.has_loaded_model())

    # Devices

    def test_without_cuda_the_route_refuses_unless_the_cpu_is_configured(self):
        import torch

        with mock.patch.object(torch.cuda, "is_available", return_value=False):
            for device in ("auto", "cuda"):
                backend = self._backend(T2V, device=device)
                with self.subTest(device=device):
                    with self.assertRaises(CapabilityNotSupportedError) as raised:
                        backend.generate_video(self._request(T2V))
                    self.assertEqual(raised.exception.field, "device")
                    self.assertIn("wan2.2-t2v-a14b", str(raised.exception))
                    self.assertIn("device='cpu'", str(raised.exception))
                    self.assertFalse(backend.has_loaded_model())

    def test_video_tasks_are_advertised_only_where_the_pipeline_runs(self):
        """With device `auto` the model is offered on NVIDIA hosts only (a listing never offers what
        a request refuses); a device named `cpu` offers it on any host."""
        from abstractvision import model_downloads as md

        for profile, device, expected in (
            ("cpu", "auto", []),
            ("apple-silicon", "auto", []),
            ("apple-silicon", "cuda", []),
            ("cuda", "auto", ["image_to_video", "text_to_video"]),
            ("cpu", "cpu", ["image_to_video", "text_to_video"]),
        ):
            with self.subTest(profile=profile, device=device):
                with mock.patch.object(md, "local_model_profile", return_value=profile):
                    backend = self._backend(TI2V, device=device)
                    self.assertEqual(backend.get_capabilities().supported_tasks, expected)
                    self.assertEqual(
                        backend._supports_backend_task("text_to_video"), bool(expected)
                    )

    def test_with_cuda_the_pipeline_takes_every_visible_card_or_the_one_named(self):
        import torch

        # Only the device choice is read here: no pipeline is built on a CUDA device.
        label = KEYS[TI2V]
        with mock.patch.object(torch.cuda, "is_available", return_value=True):
            for device in ("auto", "cuda"):
                devices = self._backend(device=device)._own_video_devices(torch, label)
                self.assertIsNone(devices, device)
            self.assertEqual(
                self._backend(device="cuda:1")._own_video_devices(torch, label), ["cuda:1"]
            )
            self.assertEqual(self._backend(device="cpu")._own_video_devices(torch, label), ["cpu"])
            with self.assertRaises(CapabilityNotSupportedError) as raised:
                self._backend(device="mps")._own_video_devices(torch, label)
            self.assertEqual(raised.exception.field, "device")

    # Where the weights come from

    def test_a_repository_that_is_not_cached_names_its_download_and_is_never_fetched(self):
        backend = self._catalog_backend(
            PACKAGE_BF16[T2V], cached={PACKAGE_8BIT[T2V]: self.snapshots[T2V]}, allow_download=True
        )
        with mock.patch(
            "huggingface_hub.snapshot_download", side_effect=AssertionError("a download started")
        ):
            with self.assertRaises(ValueError) as raised:
                backend.generate_video(self._request(T2V))
        message = str(raised.exception)
        self.assertIn(
            "Wan 2.2 (wan2.2-t2v-a14b) weights are never downloaded during generation", message
        )
        self.assertIn(f"`abstractvision download {PACKAGE_BF16[T2V]}", message)
        # Another cached repository of the model is named, not run in its place.
        self.assertIn(f"The cache holds {PACKAGE_8BIT[T2V]}", message)
        self.assertFalse(backend.has_loaded_model())

    def test_an_incomplete_snapshot_names_what_it_lacks(self):
        partial = self.root / "partial"
        (partial / "transformer").mkdir(parents=True, exist_ok=True)
        (partial / "model_index.json").write_text(
            (self.snapshots[T2V] / "model_index.json").read_text(encoding="utf-8"), encoding="utf-8"
        )
        backend = self._catalog_backend(PACKAGE_8BIT[T2V], partial={PACKAGE_8BIT[T2V]: partial})
        with self.assertRaises(ValueError) as raised:
            backend.generate_video(self._request(T2V))
        message = str(raised.exception)
        self.assertIn("is incomplete", message)
        for name in ("transformer_2/", "text_encoder/", "tokenizer/", "vae/", "scheduler/"):
            self.assertIn(name, message)
        self.assertNotIn("(transformer/", message)
        # The same folder given as a path is checked the same way.
        with self.assertRaisesRegex(ValueError, "is incomplete: no transformer_2/"):
            self._backend(model=partial).generate_video(self._request(T2V))

    def test_a_name_of_the_model_runs_the_one_repository_the_cache_holds(self):
        snapshot = self.snapshots[T2V]
        for name in (KEYS[T2V], "Wan-AI/Wan2.2-T2V-A14B"):
            with self.subTest(name=name):
                one = self._catalog_backend(name, cached={PACKAGE_BF16[T2V]: snapshot})
                self.assertEqual(one._wan_root(one._wan_kind()), snapshot)
                several = self._catalog_backend(
                    name, cached={PACKAGE_BF16[T2V]: snapshot, OFFICIAL[T2V]: snapshot}
                )
                with self.assertRaisesRegex(ValueError, "holds several of its repositories"):
                    several._wan_root(several._wan_kind())
                none = self._catalog_backend(name)
                with self.assertRaisesRegex(ValueError, "holds none of its repositories") as raised:
                    none._wan_root(none._wan_kind())
                # The command names the recommended package.
                self.assertIn(f"abstractvision download {PACKAGE_8BIT[T2V]}", str(raised.exception))
        # A repository, or a package named without its owner, is that one and no other.
        for name, repository in (
            (OFFICIAL[T2V], OFFICIAL[T2V]),
            (PACKAGE_BF16[T2V].split("/")[1], PACKAGE_BF16[T2V]),
        ):
            exact = self._catalog_backend(name, cached={PACKAGE_8BIT[T2V]: snapshot})
            with self.assertRaisesRegex(
                ValueError, f"'{repository}' is not in the Hugging Face cache"
            ):
                exact._wan_root(exact._wan_kind())
            found = self._catalog_backend(name, cached={repository: snapshot})
            self.assertEqual(found._wan_root(found._wan_kind()), snapshot)

    # Memory modes

    def test_each_memory_mode_runs_and_another_mode_builds_the_pipeline_again(self):
        backend = self._backend(T2V)
        self.assertEqual(
            backend.supported_memory_modes("text_to_video"), ("default", "low", "lowest")
        )
        asset = backend.generate_video(self._request(T2V, memory_mode="default"))
        self.assertEqual(asset.metadata["memory_mode"], "default")
        self.assertFalse(asset.metadata["transformer_released"])
        default_pipe = backend._pipelines["t2v"]
        self.assertTrue(backend.has_loaded_model())

        # `extra` names a mode as the field does.
        for fields in ({"memory_mode": "low"}, {"extra": {"memory_mode": "lowest"}}):
            mode = fields.get("memory_mode") or fields["extra"]["memory_mode"]
            with self.subTest(mode=mode):
                asset = backend.generate_video(self._request(T2V, **fields))
                self.assertEqual(asset.metadata["memory_mode"], mode)
                self.assertTrue(asset.metadata["transformer_released"])
                self.assertEqual(video_export.probe_mp4(asset.data)["frames"], FRAMES)
                # The run released the model, so no pipeline is held afterwards.
                self.assertFalse(backend.has_loaded_model())
                self.assertEqual(backend._pipelines, {})
        # The pipeline another mode replaced was released, not left behind.
        self.assertEqual(default_pipe.weights._stores, {})
        self.assertEqual(default_pipe._transformers, {})

        backend.generate_video(self._request(T2V))
        self.assertTrue(backend.has_loaded_model())
        self.assertIsNot(backend._pipelines["t2v"], default_pipe)
        with self.assertRaisesRegex(ValueError, "memory_mode must be one of"):
            backend.generate_video(self._request(T2V, memory_mode="ultra"))

    def test_preload_builds_the_pipeline_without_generating(self):
        for kind in (TI2V, I2V):
            backend = self._backend(kind)
            with (
                self.subTest(kind=kind),
                mock.patch.object(
                    self.hd.WanTorchPipeline,
                    "generate",
                    side_effect=AssertionError("a clip was generated"),
                ),
            ):
                backend.preload(memory_mode="low")
                pipe = backend._pipelines["i2v"]
                self.assertTrue(backend.has_loaded_model())
                self.assertEqual((pipe.memory_mode, pipe._transformers), ("low", {}))
                self.assertFalse(backend._is_pipeline_warm("i2v", pipe))
                with self.assertRaises(CapabilityNotSupportedError) as raised:
                    backend.preload(quantize=8)
                self.assertEqual(raised.exception.field, "quantize")

    # Adapters

    def test_request_adapters_reach_their_expert_and_a_changed_list_rebuilds_the_pipeline(self):
        adapter = str(self.adapter)
        backend = self._backend(T2V)
        specs = [
            LoRAAdapterSpec(source=adapter, scale=0.5, target_role="high_noise_transformer"),
            LoRAAdapterSpec(source=adapter, scale=0.25, target_role="low_noise_transformer"),
        ]
        asset = backend.generate_video(self._request(T2V, lora_adapters=specs))
        meta = asset.metadata
        self.assertEqual(
            [(Path(r["path"]), r["scale"], r["matched_modules"]) for r in meta["adapters"]],
            [(self.adapter, 0.5, 1), (self.adapter, 0.25, 1)],
        )
        self.assertEqual(
            meta["requested_lora_adapters"],
            [
                {"source": adapter, "scale": 0.5, "target_role": "high_noise_transformer"},
                {"source": adapter, "scale": 0.25, "target_role": "low_noise_transformer"},
            ],
        )
        self.assertEqual(meta["applied_lora_adapters"], meta["requested_lora_adapters"])
        self.assertTrue(meta["lora_signature"])
        with_adapters = backend._pipelines["t2v"]
        self.assertEqual(
            {name: [a.scale for a in found] for name, found in with_adapters.adapters.items()},
            {"transformer": [0.5], "transformer_2": [0.25]},
        )
        # The same list runs on the loaded pipeline; another list, or none, is another pipeline.
        backend.generate_video(self._request(T2V, lora_adapters=specs))
        self.assertIs(backend._pipelines["t2v"], with_adapters)
        backend.generate_video(self._request(T2V, lora_adapters=specs[:1]))
        self.assertIsNot(backend._pipelines["t2v"], with_adapters)
        plain = backend.generate_video(self._request(T2V))
        self.assertEqual(plain.metadata["adapters"], [])
        self.assertNotIn("requested_lora_adapters", plain.metadata)

        # The one-transformer model takes an adapter without a role, or on `transformer`.
        single = self._backend(TI2V)
        for role in (None, "transformer"):
            asset = single.generate_video(
                self._request(lora_adapters=[LoRAAdapterSpec(source=adapter, target_role=role)])
            )
            self.assertEqual(asset.metadata["adapters"][0]["matched_modules"], 1)

    def test_an_adapter_that_is_missing_is_named_before_the_pipeline_is_built(self):
        backend = self._backend(TI2V)
        missing = LoRAAdapterSpec(source=str(self.root / "no-such-adapter.safetensors"))
        with self.assertRaisesRegex(ValueError, "was not found"):
            backend.generate_video(self._request(lora_adapters=[missing]))
        self.assertFalse(backend.has_loaded_model())

    # Progress and cancellation

    def test_progress_reaches_the_step_callback_and_the_event_callbacks(self):
        backend = self._backend(TI2V)
        steps, events = [], []

        def failing(event):
            raise RuntimeError("a host callback failed")

        with self.assertLogs(self.hd.logger, level="ERROR") as logs:
            asset = backend.generate_video_with_progress(
                self._request(
                    steps=3,
                    extra={
                        "on_progress": lambda event: events.append(event),
                        "progress_event_callback": failing,
                    },
                ),
                progress_callback=lambda step, total: steps.append((step, total)),
            )

        self.assertEqual(video_export.probe_mp4(asset.data)["frames"], FRAMES)
        self.assertEqual(steps, [(1, 3), (2, 3), (3, 3)])
        self.assertEqual(
            [(event.phase, event.step, event.total_steps) for event in events],
            [
                ("start", 0, 3),
                ("denoise", 1, 3),
                ("denoise", 2, 3),
                ("denoise", 3, 3),
                ("decode", 3, 3),
                ("generated", 3, 3),
                ("complete", 3, 3),
            ],
        )
        self.assertTrue(all(event.task == "text_to_video" for event in events))
        # A callback that raises is reported once and does not stop the run.
        self.assertEqual(len(logs.records), 1)

    def test_a_cancel_event_set_during_a_run_stops_it_at_the_next_step(self):
        backend = self._backend(TI2V)
        cancel = threading.Event()
        seen = []

        def on_step(step, total):
            seen.append(step)
            if step == 2:
                cancel.set()

        with self.assertRaises(GenerationCancelledError):
            backend.generate_video_with_progress(
                self._request(steps=6, cancel_event=cancel), progress_callback=on_step
            )
        self.assertEqual(seen, [1, 2])
        # The loaded pipeline serves the next request.
        pipe = backend._pipelines["t2v"]
        asset = backend.generate_video(self._request())
        self.assertIs(backend._pipelines["t2v"], pipe)
        self.assertEqual(video_export.probe_mp4(asset.data)["frames"], FRAMES)

    def test_a_cancel_event_already_set_stops_before_anything_loads(self):
        backend = self._backend(TI2V)
        cancel = threading.Event()
        cancel.set()
        with self.assertRaises(GenerationCancelledError):
            backend.generate_video(self._request(cancel_event=cancel))
        self.assertFalse(backend.has_loaded_model())

    def test_an_error_of_the_pipeline_is_not_reported_as_a_cancellation(self):
        backend = self._backend(TI2V)
        with mock.patch.object(
            self.hd.WanTorchPipeline, "generate", side_effect=RuntimeError("a decoder failed")
        ):
            with self.assertRaisesRegex(RuntimeError, "a decoder failed"):
                backend.generate_video(self._request(cancel_event=threading.Event()))

    # The manager, the command line and the REPL

    def test_a_manager_reaches_both_tasks_and_gets_the_defaults_filled_in(self):
        from abstractvision.vision_manager import VisionManager

        manager = VisionManager(backend=self._backend(TI2V))
        asset = manager.generate_video(PROMPT, **self._clip())
        self.assertEqual(video_export.probe_mp4(asset.data)["frames"], FRAMES)
        asset = manager.image_to_video(_png(120, 80), prompt="it turns", **self._clip(steps=None))
        # The manager's normalization filled the model's steps in; the canvas given stands.
        self.assertEqual((asset.metadata["steps"], asset.metadata["width"]), (50, 96))
        with self.assertRaises(CapabilityNotSupportedError) as raised:
            manager.generate_video(PROMPT, soundscape="wind", **self._clip())
        self.assertEqual(raised.exception.field, "soundscape")

    def test_the_one_shot_commands_reach_text_to_video_and_image_to_video(self):
        from abstractvision import cli

        store = self.root / "store"
        picture = self.root / "first-frame.png"
        picture.write_bytes(_png(120, 80))
        common = [
            "--provider",
            "diffusers",
            "--diffusers-device",
            "cpu",
            "--width",
            "64",
            "--height",
            "48",
            "--num-frames",
            str(FRAMES),
            "--steps",
            "2",
            "--seed",
            "4",
            "--no-progress",
            "--store-dir",
            str(store),
        ]
        runs = (
            (["t2v", PROMPT, "--model", str(self.snapshots[T2V]), "--guidance-2", "2.0"], 1),
            (["i2v", "it turns", "--image", str(picture), "--model", str(self.snapshots[I2V])], 2),
            # A silent clip is what the model generates, so --no-audio is accepted.
            (["t2v", PROMPT, "--model", str(self.snapshots[T2V]), "--no-audio"], 3),
        )
        for argv, count in runs:
            with self.subTest(command=argv[0], count=count):
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    self.assertEqual(cli.main([*argv, *common]), 0)
                produced = sorted(store.rglob("*.mp4"))
                self.assertEqual(len(produced), count)
                newest = max(produced, key=lambda path: path.stat().st_mtime_ns)
                probe = video_export.probe_mp4(newest.read_bytes())
                self.assertEqual(
                    (probe["width"], probe["height"], probe["frames"], probe["audio_streams"]),
                    (64, 48, FRAMES, 0),
                )
        # What the model does not take stops the command by name.
        refused = ["t2v", PROMPT, "--model", str(self.snapshots[T2V]), "--soundscape", "wind"]
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(CapabilityNotSupportedError) as raised:
                cli.main([*refused, *common])
        self.assertEqual(raised.exception.field, "soundscape")
        tiled = ["t2v", PROMPT, "--model", str(self.snapshots[T2V]), "--no-vae-tiling"]
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(CapabilityNotSupportedError) as raised:
                cli.main([*tiled, *common])
        self.assertEqual(raised.exception.field, "vae_tiling")

    def test_the_repl_reaches_text_to_video_and_image_to_video(self):
        from abstractvision import cli

        store = self.root / "repl-store"
        picture = self.root / "repl-first-frame.png"
        picture.write_bytes(_png(120, 80))
        size = f"--width 96 --height 64 --num-frames {FRAMES} --steps 2 --seed 4"
        commands = iter(
            [
                f"/store {store.as_posix()}",
                f"/backend diffusers {self.snapshots[TI2V].as_posix()} cpu",
                f"/t2v {PROMPT} {size} --flow-shift 4.0 --no-progress",
                f"/i2v --image {picture.as_posix()} it turns {size} --no-progress",
                "/exit",
            ]
        )
        out = io.StringIO()
        with (
            mock.patch.object(cli, "ensure_hf_repo_snapshot"),
            mock.patch("builtins.input", side_effect=lambda _prompt: next(commands)),
            contextlib.redirect_stdout(out),
        ):
            self.assertEqual(cli.main(["cli"]), 0)
        produced = sorted(store.rglob("*.mp4"))
        self.assertEqual(len(produced), 2, out.getvalue())
        for path in produced:
            probe = video_export.probe_mp4(path.read_bytes())
            self.assertEqual((probe["width"], probe["height"], probe["frames"]), (96, 64, FRAMES))


if __name__ == "__main__":
    unittest.main()
