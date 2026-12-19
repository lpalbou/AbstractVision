"""MiniMax-H3 on the Diffusers backend: text-to-video and image-to-video run on the PyTorch pipeline
of our own (`MiniMaxH3TorchPipeline`) in place of a vendor pipeline.

The real pipeline runs here, on the CPU, on a miniature random-weight snapshot with the released
architecture (`_minimax_h3_tiny`), and every MP4 is read back with PyAV. Nothing is downloaded and
no CUDA device is used. Skipped where torch, a diffusers with MiniMax-H3, PyAV or an MP4 encoder
is missing.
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
from types import SimpleNamespace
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

PACKAGE_8BIT = "AbstractFramework/minimax-h3-8bit"
PACKAGE_4BIT = "AbstractFramework/minimax-h3-4bit"
SOURCE = "MiniMaxAI/MiniMax-H3"
TURBO_REPO = "lightx2v/Minimax-h3-Turbo"
# The smallest clip the model generates: 124 frames (5 seconds at 24 fps), here on a 96x64 canvas.
WIDTH, HEIGHT, FRAMES = 96, 64, 124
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
        from diffusers import (  # noqa: F401
            AutoencoderKLMiniMaxH3,
            AutoencoderKLMiniMaxH3Audio,
            MiniMaxH3Scheduler,
            MiniMaxH3Transformer3DModel,
        )
        from transformers import Qwen3VLConfig  # noqa: F401
    except Exception as error:
        return f"this diffusers / transformers has no MiniMax-H3 ({error})"
    if video_export.available_encoder() is None:
        return "no MP4 encoder (ffmpeg, imageio-ffmpeg or PyAV)"
    return None


def _png(width: int, height: int) -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (width, height), (200, 120, 40)).save(buffer, format="PNG")
    return buffer.getvalue()


def _hub_cache_file(cache: Path, repo_id: str, filename: str) -> Path:
    """Where `hf_hub_download` puts one file of a repository in a Hugging Face cache."""
    repo = Path(cache) / ("models--" + repo_id.replace("/", "--"))
    (repo / "refs").mkdir(parents=True, exist_ok=True)
    (repo / "refs" / "main").write_text("c0ffee", encoding="utf-8")
    path = repo / "snapshots" / "c0ffee" / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


class MiniMaxH3DiffusersBackendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        reason = _missing_runtime()
        if reason:
            raise unittest.SkipTest(reason)
        import _minimax_h3_tiny as tiny

        from abstractvision.backends import huggingface_diffusers as hd

        cls.hd = hd
        cls._tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls._tmp.cleanup)
        cls.root = Path(cls._tmp.name)
        cls.snapshot = tiny.build_snapshot(cls.root / "snapshot")
        cls.adapter = cls._write_adapter(cls.root / "adapter.safetensors")
        # A Hugging Face cache that holds nothing: no Turbo adapter is found unless a test puts one.
        cls.empty_cache = cls.root / "empty-hub-cache"
        cls.empty_cache.mkdir()

    @classmethod
    def _write_adapter(cls, path: Path) -> Path:
        """A rank-2 LoRA on one attention projection of the miniature transformer, PEFT names."""
        import torch
        from safetensors import safe_open
        from safetensors.torch import save_file

        module = "transformer_blocks.0.attn.to_q"
        weights = next((cls.snapshot / "transformer").glob("*.safetensors"))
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
        # The Turbo adapter is looked up in huggingface_hub's cache: an empty one here.
        self._use_hub_cache(self.empty_cache)

    def _use_hub_cache(self, cache: Path) -> None:
        patcher = mock.patch("huggingface_hub.constants.HF_HUB_CACHE", str(cache))
        patcher.start()
        self.addCleanup(patcher.stop)

    def _backend(self, model=None, *, device="cpu", **config):
        backend = self.hd.HuggingFaceDiffusersVisionBackend(
            config=self.hd.HuggingFaceDiffusersBackendConfig(
                model_id=str(model if model is not None else self.snapshot), device=device, **config
            )
        )
        self.addCleanup(backend.unload)
        return backend

    def _catalog_backend(self, model, cached=None, partial=None, **config):
        """A backend configured with a repository id or a name. `cached` maps a repository to the
        snapshot folder the cache holds for it, `partial` to an incomplete one; no cache of this
        machine is read."""
        backend = self._backend(model, **config)

        def lookup(found):
            return lambda model_id=None: found.get(
                str(model_id if model_id is not None else backend._cfg.model_id)
            )

        backend._resolve_snapshot_dir = lookup(dict(cached or {}))
        backend._resolve_any_snapshot_dir = lookup(dict(partial or {}))
        return backend

    @staticmethod
    def _request(**fields):
        values = {
            "prompt": PROMPT,
            "width": WIDTH,
            "height": HEIGHT,
            "num_frames": FRAMES,
            "steps": 2,
            "seed": 1,
        }
        values.update(fields)
        return VideoGenerationRequest(**values)

    @staticmethod
    def _silent(**fields):
        # Without the soundtrack decode, which is most of a miniature run.
        return MiniMaxH3DiffusersBackendTests._request(generate_audio=False, **fields)

    # Recognition and capabilities

    def test_a_folder_is_recognised_by_its_content_and_a_catalog_name_by_its_name(self):
        backend = self._backend()
        self.assertTrue(backend._runs_minimax_h3())
        self.assertIsNone(backend._own_pipeline_class())
        unresolved = self._catalog_backend(PACKAGE_8BIT)
        for name in (PACKAGE_8BIT, PACKAGE_4BIT, SOURCE, "minimax-h3", "minimax-h3-turbo-544p"):
            self.assertTrue(unresolved._runs_minimax_h3(name), name)
        for name in ("black-forest-labs/flux-3-image-klein", "runwayml/stable-diffusion-v1-5"):
            self.assertFalse(unresolved._runs_minimax_h3(name), name)
        # A mirror the catalog does not list is recognised by its cached snapshot.
        mirror = self._catalog_backend("mirror/h3", cached={"mirror/h3": self.snapshot})
        self.assertTrue(mirror._runs_minimax_h3())
        self.assertFalse(self._catalog_backend("mirror/other")._runs_minimax_h3())

    def test_capabilities_list_the_two_video_tasks_the_modes_and_the_soundtrack(self):
        backend = self._backend()
        capabilities = backend.get_capabilities()
        self.assertEqual(capabilities.supported_tasks, ["image_to_video", "text_to_video"])
        self.assertEqual(tuple(capabilities.memory_modes), ("default", "low", "lowest"))
        self.assertEqual(capabilities.cancellation, "step")
        self.assertTrue(capabilities.generates_audio)
        self.assertIsNone(capabilities.quantize_bits)
        options = {"soundscape", "music", "generate_audio", "audio_shift"}
        for task in ("text_to_video", "image_to_video"):
            self.assertEqual(backend.supported_request_options(task), options)
        self.assertEqual(backend.supported_request_options("text_to_image"), frozenset())
        self.assertFalse(backend.has_loaded_model())

    def test_an_image_task_is_refused_before_any_vendor_pipeline_loads(self):
        backend = self._backend()
        with mock.patch.object(
            self.hd,
            "_lazy_import_diffusers",
            side_effect=AssertionError("a vendor pipeline loaded"),
        ):
            with self.assertRaisesRegex(
                CapabilityNotSupportedError, "text_to_video and image_to_video only"
            ):
                backend.generate_image(ImageGenerationRequest(prompt="a fox"))
        self.assertFalse(backend.has_loaded_model())

    # Generation

    def test_text_to_video_returns_an_mp4_with_a_stereo_aac_track(self):
        backend = self._backend()
        asset = backend.generate_video(
            self._request(soundscape="wind", music="sparse piano", steps=3, seed=11)
        )

        self.assertEqual((asset.media_type, asset.mime_type), ("video", "video/mp4"))
        probe = video_export.probe_mp4(asset.data)
        self.assertEqual(
            (probe["width"], probe["height"], probe["frames"]), (WIDTH, HEIGHT, FRAMES)
        )
        self.assertEqual(probe["fps"], 24.0)
        self.assertEqual(probe["video_codec"], "h264")
        self.assertEqual(probe["audio_streams"], 1)
        self.assertEqual(
            (probe["audio_codec"], probe["audio_channels"], probe["audio_sample_rate"]),
            ("aac", 2, 32000),
        )
        track = asset.audio
        self.assertTrue(track.muxed)
        self.assertEqual((track.codec, track.channels, track.sample_rate), ("aac", 2, 32000))
        self.assertAlmostEqual(track.duration_seconds, FRAMES / 24, places=2)
        self.assertIsNone(track.data)

        meta = asset.metadata
        self.assertEqual((meta["source"], meta["model_id"]), ("diffusers", str(self.snapshot)))
        self.assertEqual(meta["model"], self.snapshot.name)
        self.assertEqual((meta["task"], meta["base_model"]), ("text_to_video", "minimax-h3"))
        self.assertEqual((meta["seed"], meta["steps"]), (11, 3))
        self.assertEqual(
            (meta["width"], meta["height"], meta["num_frames"]), (WIDTH, HEIGHT, FRAMES)
        )
        self.assertEqual((meta["fps"], meta["requested_frames"]), (24.0, FRAMES))
        # The schedule's own shifts, since the request names none.
        self.assertEqual((meta["video_shift"], meta["audio_shift"]), (12.0, 3.0))
        self.assertEqual(
            meta["prompt"],
            f"integrated_multimodal_description: {PROMPT}\n\noverall_soundscape: wind\n\n"
            "non_diegetic_music: sparse piano",
        )
        self.assertEqual((meta["memory_mode"], meta["devices"]), ("default", ["cpu"]))
        self.assertEqual(meta["dtype"], "torch.float32")
        # The export: what wrote the file, and that the soundtrack is in it.
        self.assertIn(meta["encoder"], ("ffmpeg", "pyav"))
        self.assertEqual((meta["video_codec"], meta["audio_codec"]), ("h264", "aac"))
        self.assertTrue(meta["audio_muxed"])
        self.assertEqual((meta["audio_channels"], meta["audio_sample_rate"]), (2, 32000))
        # What the pipeline reports about the run is all there.
        for key in (
            "schedule",
            "frames",
            "duration_seconds",
            "packed_rows",
            "text_tokens",
            "generate_audio",
            "weights_bits",
            "transformer_blocks_resident",
            "transformer_blocks_streamed",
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

    def test_image_to_video_starts_from_the_request_image(self):
        backend = self._backend()
        generated = {}
        pipeline_class = self.hd.MiniMaxH3TorchPipeline
        real = pipeline_class.generate

        def spy(pipe, prompt, **kwargs):
            generated.update(kwargs)
            return real(pipe, prompt, **kwargs)

        with mock.patch.object(pipeline_class, "generate", spy):
            asset = backend.image_to_video(
                ImageToVideoRequest(
                    image=_png(48, 32),
                    prompt="it turns",
                    width=WIDTH,
                    height=HEIGHT,
                    num_frames=FRAMES,
                    steps=2,
                    seed=5,
                )
            )

        self.assertEqual(generated["image"].size, (48, 32))
        self.assertEqual(generated["image"].mode, "RGB")
        # No request field carries a closing keyframe, so none is passed.
        self.assertNotIn("last_image", generated)
        probe = video_export.probe_mp4(asset.data)
        self.assertEqual(
            (probe["width"], probe["height"], probe["frames"]), (WIDTH, HEIGHT, FRAMES)
        )
        self.assertEqual(probe["audio_streams"], 1)
        self.assertEqual(asset.metadata["task"], "image_to_video")
        self.assertTrue(asset.audio.muxed)

    def test_image_to_video_needs_a_prompt_and_an_image_it_can_read(self):
        backend = self._backend()
        with self.assertRaisesRegex(ValueError, "needs a prompt"):
            backend.image_to_video(ImageToVideoRequest(image=_png(48, 32)))
        with self.assertRaisesRegex(ValueError, "not an image this backend can read"):
            backend.image_to_video(ImageToVideoRequest(image=b"not an image", prompt="it turns"))
        self.assertFalse(backend.has_loaded_model())

    def test_generate_audio_false_gives_a_silent_file_and_the_shifts_reach_the_pipeline(self):
        backend = self._backend()
        asset = backend.generate_video(self._silent(flow_shift=5.0, audio_shift=2.0))

        probe = video_export.probe_mp4(asset.data)
        self.assertEqual(probe["audio_streams"], 0)
        self.assertEqual(
            (probe["width"], probe["height"], probe["frames"]), (WIDTH, HEIGHT, FRAMES)
        )
        self.assertIsNone(asset.audio)
        meta = asset.metadata
        self.assertFalse(meta["audio_muxed"])
        self.assertFalse(meta["generate_audio"])
        self.assertIsNone(meta["audio_codec"])
        self.assertEqual((meta["video_shift"], meta["audio_shift"]), (5.0, 2.0))

    def test_the_pipeline_is_kept_between_requests_and_released_by_unload(self):
        backend = self._backend()
        self.assertFalse(backend.has_loaded_model())
        backend.generate_video(self._silent())
        pipe = backend._pipelines["t2v"]
        self.assertTrue(backend.has_loaded_model())
        self.assertIs(backend._pipelines["i2v"], pipe)
        self.assertIsNotNone(pipe.transformer)

        backend.image_to_video(
            ImageToVideoRequest(
                image=_png(WIDTH, HEIGHT),
                prompt="it turns",
                width=WIDTH,
                height=HEIGHT,
                num_frames=FRAMES,
                steps=2,
                generate_audio=False,
            )
        )
        self.assertIs(backend._pipelines["t2v"], pipe)

        backend.unload()
        self.assertFalse(backend.has_loaded_model())
        self.assertEqual(backend._pipelines, {})
        self.assertIsNone(backend._own_video_key)
        # The pipeline's own unload ran: no transformer, and its weight files are closed.
        self.assertIsNone(pipe.transformer)
        self.assertEqual(pipe.weights._stores, {})
        # A request after an unload loads again.
        backend.generate_video(self._silent())
        self.assertIsNot(backend._pipelines["t2v"], pipe)

    def test_a_package_made_from_the_snapshot_runs_at_its_stored_width(self):
        from abstractvision.backends.minimax_h3_package import write_package

        package = write_package(self.snapshot, self.root / "package-8bit", bits=8, device="cpu")
        backend = self._backend(package)
        self.assertTrue(backend._runs_minimax_h3())
        asset = backend.generate_video(self._silent())

        self.assertEqual(asset.metadata["weights_bits"], {"transformer": 8, "text_encoder": 8})
        self.assertEqual(asset.metadata["model"], "package-8bit")
        self.assertEqual(video_export.probe_mp4(asset.data)["frames"], FRAMES)

    # Refusals

    def test_what_the_model_does_not_take_is_refused_by_name_before_anything_loads(self):
        backend = self._backend()
        cases = (
            ("negative_prompt", {"negative_prompt": "blurry"}),
            ("guidance_scale", {"guidance_scale": 3.5}),
            ("guidance_2", {"guidance_2": 3.0}),
            ("fps", {"fps": 30}),
            ("quantize", {"quantize": 8}),
            ("vae_tiling", {"extra": {"vae_tiling": False}}),
            ("extra", {"extra": {"vae_tiling": False, "max_sequence_length": 256}}),
            ("rapid_aio_repo", {"extra": {"rapid_aio_repo": "owner/repo"}}),
            ("flow_shift", {"flow_shift": 0.0}),
            ("audio_shift", {"audio_shift": -1.0}),
            # Zero is refused here: it would otherwise read as "unset" and run the default.
            ("steps", {"steps": 0}),
            ("num_frames", {"num_frames": 0}),
            (
                "lora_adapters",
                {
                    "lora_adapters": [
                        LoRAAdapterSpec(source=str(self.adapter), target_role="text_encoder")
                    ]
                },
            ),
        )
        for field, fields in cases:
            with self.subTest(field=field):
                with self.assertRaises(CapabilityNotSupportedError) as raised:
                    backend.generate_video(self._request(**fields))
                self.assertEqual(raised.exception.field, field)
                self.assertFalse(backend.has_loaded_model())
        with self.assertRaises(CapabilityNotSupportedError) as raised:
            backend.generate_video(self._request(fps=30))
        self.assertEqual(raised.exception.supported, (24,))
        with self.assertRaises(CapabilityNotSupportedError) as raised:
            backend.image_to_video(
                ImageToVideoRequest(image=_png(48, 32), prompt="it turns", negative_prompt="blurry")
            )
        self.assertEqual(raised.exception.field, "negative_prompt")

    def test_the_normalization_a_manager_runs_checks_and_never_rewrites(self):
        backend = self._backend()
        # A vendor video model would have its negative prompt dropped and its fps replaced here.
        with self.assertRaises(CapabilityNotSupportedError) as raised:
            backend.normalize_video_generation_request(self._request(negative_prompt="blurry"))
        self.assertEqual(raised.exception.field, "negative_prompt")
        with self.assertRaises(CapabilityNotSupportedError) as raised:
            backend.normalize_image_to_video_request(
                ImageToVideoRequest(image=_png(48, 32), prompt="it turns", fps=8)
            )
        self.assertEqual(raised.exception.field, "fps")
        accepted = VideoGenerationRequest(
            prompt=PROMPT,
            fps=24,
            guidance_scale=1.0,
            extra={"on_progress": print, "soundscape": "wind", "memory_mode": "low"},
        )
        self.assertIs(backend.normalize_video_generation_request(accepted), accepted)
        self.assertFalse(backend.has_loaded_model())

    def test_a_value_of_the_wrong_kind_or_a_contradiction_is_a_value_error(self):
        backend = self._backend()
        cases = (
            ("needs a prompt", {"prompt": "  "}),
            ("width and height must be given together", {"height": None}),
            ("steps must be a whole number", {"steps": 2.5}),
            ("num_frames must be a number", {"num_frames": "124"}),
            ("generate_audio must be true or false", {"generate_audio": "no"}),
            ("soundscape must be a string", {"soundscape": 3}),
            (
                "already carries a `overall_soundscape:` section",
                {"prompt": f"{PROMPT}\noverall_soundscape: wind", "soundscape": "rain"},
            ),
        )
        for message, fields in cases:
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    backend.generate_video(self._request(**fields))
                self.assertFalse(backend.has_loaded_model())

    def test_the_pipeline_refuses_a_canvas_a_frame_count_or_a_step_count_it_does_not_run(self):
        backend = self._backend()
        cases = (
            ("width", {"width": 100}),
            ("width", {"width": 32, "height": 256}),
            ("num_frames", {"num_frames": 48}),
            ("num_frames", {"num_frames": 400}),
            ("steps", {"steps": -1}),
        )
        for field, fields in cases:
            with self.subTest(fields=fields):
                with self.assertRaises(CapabilityNotSupportedError) as raised:
                    backend.generate_video(self._request(**fields))
                self.assertEqual(raised.exception.field, field)
        # The pipeline object exists by then; it has read no transformer.
        self.assertIsNone(backend._pipelines["t2v"].transformer)

    def test_a_weight_variant_and_float16_are_refused(self):
        for config, field in (
            ({"variant": "fp16"}, "variant"),
            ({"torch_dtype": "float16"}, "torch_dtype"),
        ):
            backend = self._backend(**config)
            with self.subTest(field=field):
                with self.assertRaises(CapabilityNotSupportedError) as raised:
                    backend.generate_video(self._silent())
                self.assertEqual(raised.exception.field, field)
                self.assertFalse(backend.has_loaded_model())

    # Devices

    def test_without_cuda_the_route_refuses_unless_the_cpu_is_configured(self):
        import torch

        with mock.patch.object(torch.cuda, "is_available", return_value=False):
            for device in ("auto", "cuda"):
                backend = self._backend(device=device)
                with self.subTest(device=device):
                    with self.assertRaises(CapabilityNotSupportedError) as raised:
                        backend.generate_video(self._silent())
                    self.assertEqual(raised.exception.field, "device")
                    self.assertIn("device='cpu'", str(raised.exception))
                    self.assertFalse(backend.has_loaded_model())
            self.assertEqual(
                self._backend(device="cpu")._own_video_devices(torch, "MiniMax-H3"), ["cpu"]
            )
            with self.assertRaisesRegex(ValueError, "torch.cuda.is_available\\(\\) is False"):
                self._backend(device="cuda:1")._own_video_devices(torch, "MiniMax-H3")

    def test_with_cuda_the_pipeline_takes_every_visible_card_or_the_one_named(self):
        import torch

        # Only the device choice is read here: no pipeline is built on a CUDA device.
        with mock.patch.object(torch.cuda, "is_available", return_value=True):
            for device in ("auto", "cuda", "gpu"):
                self.assertIsNone(
                    self._backend(device=device)._own_video_devices(torch, "MiniMax-H3"), device
                )
            self.assertEqual(
                self._backend(device="cuda:1")._own_video_devices(torch, "MiniMax-H3"), ["cuda:1"]
            )
            self.assertEqual(
                self._backend(device="cpu")._own_video_devices(torch, "MiniMax-H3"), ["cpu"]
            )
            with self.assertRaises(CapabilityNotSupportedError) as raised:
                self._backend(device="mps")._own_video_devices(torch, "MiniMax-H3")
            self.assertEqual(raised.exception.field, "device")

    # Schedules

    def test_the_schedule_is_base_model_else_a_schedule_named_as_the_model_else_the_base_one(self):
        self.assertEqual(self._backend()._minimax_h3_schedule(), "minimax-h3")
        self.assertEqual(
            self._backend(base_model="MiniMax-H3-Turbo")._minimax_h3_schedule(), "minimax-h3-turbo"
        )
        named = self._catalog_backend("minimax-h3-turbo-544p")
        self.assertTrue(named._runs_minimax_h3())
        self.assertEqual(named._minimax_h3_schedule(), "minimax-h3-turbo-544p")
        both = self._catalog_backend("minimax-h3-turbo-544p", base_model="minimax-h3")
        self.assertEqual(both._minimax_h3_schedule(), "minimax-h3")
        with self.assertRaisesRegex(
            ValueError, "not a MiniMax-H3 schedule. Choose one of: minimax-h3"
        ):
            self._backend(base_model="flux2-klein-4b").generate_video(self._silent())

    def test_a_turbo_schedule_without_its_adapter_names_the_download_and_fetches_nothing(self):
        backend = self._backend(base_model="minimax-h3-turbo-544p", allow_download=True)
        with mock.patch(
            "huggingface_hub.hf_hub_download", side_effect=AssertionError("a download was started")
        ):
            with self.assertRaises(FileNotFoundError) as raised:
                backend.generate_video(self._silent())
        message = str(raised.exception)
        self.assertIn("minimax_h3_fl2v_turbo_8step_v1.0_bf16.safetensors", message)
        self.assertIn(TURBO_REPO, message)
        self.assertIn("abstractvision download", message)
        self.assertIn("--base-model minimax-h3-turbo-544p", message)
        self.assertFalse(backend.has_loaded_model())
        self.assertEqual(list(self.empty_cache.iterdir()), [])

    def test_a_turbo_schedule_runs_with_its_adapter_and_its_own_steps(self):
        from abstractvision.backends.minimax_h3_torch import H3_SCHEDULES

        schedule = H3_SCHEDULES["minimax-h3-turbo"]
        cache = self.root / "hub-cache-with-turbo"
        cached = _hub_cache_file(cache, TURBO_REPO, schedule.adapter_file)
        cached.write_bytes(self.adapter.read_bytes())
        self._use_hub_cache(cache)

        backend = self._backend(base_model="minimax-h3-turbo")
        asset = backend.generate_video(self._silent(steps=None))

        meta = asset.metadata
        self.assertEqual(
            (meta["base_model"], meta["schedule"]), ("minimax-h3-turbo", "minimax-h3-turbo")
        )
        self.assertEqual(meta["steps"], schedule.steps)
        self.assertEqual(meta["video_shift"], schedule.video_shift)
        self.assertEqual(len(meta["adapters"]), 1)
        self.assertEqual(Path(meta["adapters"][0]["path"]), cached)
        self.assertEqual(
            (meta["adapters"][0]["scale"], meta["adapters"][0]["matched_modules"]), (1.0, 1)
        )
        # The schedule's adapter is not one the request asked for.
        self.assertNotIn("requested_lora_adapters", meta)

        # A request's adapter is added after the schedule's.
        both = backend.generate_video(
            self._silent(lora_adapters=[LoRAAdapterSpec(source=str(self.adapter), scale=0.25)])
        )
        self.assertEqual(
            [(Path(report["path"]), report["scale"]) for report in both.metadata["adapters"]],
            [(cached, 1.0), (self.adapter, 0.25)],
        )
        # A request that lists the schedule's own file decides its scale; it is not loaded twice.
        listed = backend.generate_video(
            self._silent(lora_adapters=[LoRAAdapterSpec(source=str(cached), scale=0.5)])
        )
        self.assertEqual(
            [(Path(report["path"]), report["scale"]) for report in listed.metadata["adapters"]],
            [(cached, 0.5)],
        )

    # Where the weights come from

    def test_a_repository_that_is_not_cached_names_its_download_and_is_never_fetched(self):
        backend = self._catalog_backend(
            PACKAGE_4BIT, cached={PACKAGE_8BIT: self.snapshot}, allow_download=True
        )
        with self.assertRaises(ValueError) as raised:
            backend.generate_video(self._silent())
        message = str(raised.exception)
        self.assertIn("never downloaded during generation", message)
        self.assertIn(f"`abstractvision download {PACKAGE_4BIT}", message)
        # Another cached repository is named, not run in its place.
        self.assertIn(f"The cache holds {PACKAGE_8BIT}", message)
        self.assertFalse(backend.has_loaded_model())

        turbo = self._catalog_backend(PACKAGE_8BIT, base_model="minimax-h3-turbo-544p")
        with self.assertRaisesRegex(ValueError, "--base-model minimax-h3-turbo-544p"):
            turbo.generate_video(self._silent())

    def test_an_incomplete_snapshot_names_what_it_lacks(self):
        partial = self.root / "partial"
        (partial / "transformer").mkdir(parents=True, exist_ok=True)
        (partial / "transformer" / "config.json").write_text(
            (self.snapshot / "transformer" / "config.json").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        backend = self._catalog_backend(PACKAGE_8BIT, partial={PACKAGE_8BIT: partial})
        with self.assertRaises(ValueError) as raised:
            backend.generate_video(self._silent())
        message = str(raised.exception)
        self.assertIn("is incomplete", message)
        self.assertIn("transformer/*.safetensors", message)
        self.assertIn("tokenizer/tokenizer.json", message)
        self.assertNotIn("transformer/config.json", message)
        # The same folder given as a path is checked the same way.
        with self.assertRaisesRegex(ValueError, "is incomplete: no transformer/\\*.safetensors"):
            self._backend(partial).generate_video(self._silent())

    def test_a_name_of_the_model_runs_the_one_repository_the_cache_holds(self):
        for name in ("minimax-h3", "minimax-h3-turbo-544p"):
            with self.subTest(name=name):
                one = self._catalog_backend(name, cached={PACKAGE_4BIT: self.snapshot})
                self.assertEqual(one._minimax_h3_root(), self.snapshot)
                several = self._catalog_backend(
                    name, cached={PACKAGE_4BIT: self.snapshot, SOURCE: self.snapshot}
                )
                with self.assertRaisesRegex(ValueError, "holds several of its repositories"):
                    several._minimax_h3_root()
                with self.assertRaisesRegex(ValueError, "holds none of its repositories") as raised:
                    self._catalog_backend(name)._minimax_h3_root()
                self.assertIn(f"abstractvision download {PACKAGE_8BIT}", str(raised.exception))
        # A package named without its owner is that package and no other.
        exact = self._catalog_backend("minimax-h3-4bit", cached={PACKAGE_8BIT: self.snapshot})
        with self.assertRaisesRegex(
            ValueError, f"'{PACKAGE_4BIT}' is not in the Hugging Face cache"
        ):
            exact._minimax_h3_root()
        self.assertEqual(
            self._catalog_backend(
                "minimax-h3-4bit", cached={PACKAGE_4BIT: self.snapshot}
            )._minimax_h3_root(),
            self.snapshot,
        )

    # Memory modes

    def test_each_memory_mode_runs_and_another_mode_builds_the_pipeline_again(self):
        backend = self._backend()
        self.assertEqual(
            backend.supported_memory_modes("text_to_video"), ("default", "low", "lowest")
        )
        asset = backend.generate_video(self._silent(memory_mode="default"))
        self.assertEqual(asset.metadata["memory_mode"], "default")
        self.assertFalse(asset.metadata["transformer_released"])
        default_pipe = backend._pipelines["t2v"]
        self.assertTrue(backend.has_loaded_model())

        # `extra` names a mode as the field does.
        for fields in ({"memory_mode": "low"}, {"extra": {"memory_mode": "lowest"}}):
            mode = fields.get("memory_mode") or fields["extra"]["memory_mode"]
            with self.subTest(mode=mode):
                asset = backend.generate_video(self._silent(**fields))
                self.assertEqual(asset.metadata["memory_mode"], mode)
                self.assertTrue(asset.metadata["transformer_released"])
                self.assertEqual(video_export.probe_mp4(asset.data)["frames"], FRAMES)
                # The run released the model, so no pipeline is held afterwards.
                self.assertFalse(backend.has_loaded_model())
                self.assertEqual(backend._pipelines, {})
        # The pipeline another mode replaced was released, not left behind.
        self.assertEqual(default_pipe.weights._stores, {})
        self.assertIsNone(default_pipe.transformer)

        backend.generate_video(self._silent())
        self.assertTrue(backend.has_loaded_model())
        self.assertIsNot(backend._pipelines["t2v"], default_pipe)
        with self.assertRaisesRegex(ValueError, "memory_mode must be one of"):
            backend.generate_video(self._silent(memory_mode="ultra"))

    def test_preload_builds_the_pipeline_without_generating(self):
        backend = self._backend()
        with mock.patch.object(
            self.hd.MiniMaxH3TorchPipeline,
            "generate",
            side_effect=AssertionError("a clip was generated"),
        ):
            backend.preload(memory_mode="low")
        pipe = backend._pipelines["t2v"]
        self.assertTrue(backend.has_loaded_model())
        self.assertEqual(pipe.memory_mode, "low")
        self.assertIsNone(pipe.transformer)
        self.assertFalse(backend._is_pipeline_warm("t2v", pipe))
        with self.assertRaises(CapabilityNotSupportedError) as raised:
            backend.preload(quantize=8)
        self.assertEqual(raised.exception.field, "quantize")

    # Adapters

    def test_request_adapters_reach_the_pipeline_and_a_changed_list_rebuilds_it(self):
        backend = self._backend()
        spec = LoRAAdapterSpec(source=str(self.adapter), scale=0.5)
        asset = backend.generate_video(self._silent(lora_adapters=[spec]))

        meta = asset.metadata
        self.assertEqual(len(meta["adapters"]), 1)
        report = meta["adapters"][0]
        self.assertEqual(Path(report["path"]), self.adapter)
        self.assertEqual(
            (report["scale"], report["matched_modules"], report["unmatched_modules"]), (0.5, 1, 0)
        )
        self.assertEqual(
            meta["requested_lora_adapters"], [{"source": str(self.adapter), "scale": 0.5}]
        )
        self.assertEqual(meta["applied_lora_adapters"], meta["requested_lora_adapters"])
        self.assertTrue(meta["lora_signature"])
        with_adapter = backend._pipelines["t2v"]

        # The same list runs on the loaded pipeline; the legacy `extra` key names the same list.
        backend.generate_video(
            self._silent(extra={"loras": [{"source": str(self.adapter), "scale": 0.5}]})
        )
        self.assertIs(backend._pipelines["t2v"], with_adapter)
        # Another scale, or no adapter, is another pipeline.
        backend.generate_video(
            self._silent(lora_adapters=[LoRAAdapterSpec(source=str(self.adapter))])
        )
        rescaled = backend._pipelines["t2v"]
        self.assertIsNot(rescaled, with_adapter)
        plain = backend.generate_video(self._silent())
        self.assertIsNot(backend._pipelines["t2v"], rescaled)
        self.assertEqual(plain.metadata["adapters"], [])
        self.assertNotIn("requested_lora_adapters", plain.metadata)

    def test_an_adapter_that_is_missing_or_trains_nothing_is_named(self):
        backend = self._backend()
        missing = LoRAAdapterSpec(source=str(self.root / "no-such-adapter.safetensors"))
        with self.assertRaisesRegex(ValueError, "was not found"):
            backend.generate_video(self._silent(lora_adapters=[missing]))
        self.assertFalse(backend.has_loaded_model())

        import torch
        from safetensors.torch import save_file

        other = self.root / "other-model.safetensors"
        save_file(
            {
                "transformer.single_blocks.0.attn.to_q.lora_A.weight": torch.zeros(2, 8),
                "transformer.single_blocks.0.attn.to_q.lora_B.weight": torch.zeros(8, 2),
            },
            str(other),
        )
        with self.assertRaisesRegex(ValueError, "trains no MiniMax-H3 transformer module"):
            backend.generate_video(self._silent(lora_adapters=[LoRAAdapterSpec(source=str(other))]))

    # Progress and cancellation

    def test_progress_reaches_the_step_callback_and_the_event_callbacks(self):
        backend = self._backend()
        steps, events = [], []

        def failing(event):
            raise RuntimeError("a host callback failed")

        with self.assertLogs(self.hd.logger, level="ERROR") as logs:
            asset = backend.generate_video_with_progress(
                self._silent(
                    steps=3,
                    extra={
                        "on_progress": lambda event: events.append(event),
                        "progress_event_callback": failing,
                        "_step_progress_callback": lambda step, total: steps.append(
                            ("extra", step, total)
                        ),
                    },
                ),
                progress_callback=lambda step, total: steps.append(("api", step, total)),
            )

        self.assertEqual(video_export.probe_mp4(asset.data)["frames"], FRAMES)
        self.assertEqual(
            [entry for entry in steps if entry[0] == "api"], [("api", n, 3) for n in (1, 2, 3)]
        )
        self.assertEqual(
            [entry for entry in steps if entry[0] == "extra"], [("extra", n, 3) for n in (1, 2, 3)]
        )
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
        self.assertEqual(events[2].progress, 2 / 3)
        # A callback that raises is reported once and does not stop the run.
        self.assertEqual(len(logs.records), 1)

    def test_a_cancel_event_set_during_a_run_stops_it_at_the_next_step(self):
        backend = self._backend()
        cancel = threading.Event()
        seen = []

        def on_step(step, total):
            seen.append(step)
            if step == 2:
                cancel.set()

        with self.assertRaises(GenerationCancelledError):
            backend.generate_video_with_progress(
                self._silent(steps=6, cancel_event=cancel), progress_callback=on_step
            )
        self.assertEqual(seen, [1, 2])
        # The loaded pipeline serves the next request.
        pipe = backend._pipelines["t2v"]
        asset = backend.generate_video(self._silent())
        self.assertIs(backend._pipelines["t2v"], pipe)
        self.assertEqual(video_export.probe_mp4(asset.data)["frames"], FRAMES)

    def test_a_cancel_event_already_set_stops_before_anything_loads(self):
        backend = self._backend()
        cancel = threading.Event()
        cancel.set()
        with self.assertRaises(GenerationCancelledError):
            backend.generate_video(self._silent(cancel_event=cancel))
        self.assertFalse(backend.has_loaded_model())

    def test_an_error_of_the_pipeline_is_not_reported_as_a_cancellation(self):
        backend = self._backend()
        with mock.patch.object(
            self.hd.MiniMaxH3TorchPipeline, "generate", side_effect=RuntimeError("a decoder failed")
        ):
            with self.assertRaisesRegex(RuntimeError, "a decoder failed"):
                backend.generate_video(self._silent(cancel_event=threading.Event()))

    # The manager and the command line

    def test_a_manager_and_the_cli_reach_the_route(self):
        from abstractvision import cli
        from abstractvision.vision_manager import VisionManager

        manager = VisionManager(backend=self._backend())
        asset = manager.generate_video(
            PROMPT, width=WIDTH, height=HEIGHT, num_frames=FRAMES, steps=2, generate_audio=False
        )
        self.assertEqual(video_export.probe_mp4(asset.data)["audio_streams"], 0)
        with self.assertRaises(CapabilityNotSupportedError) as raised:
            manager.generate_video(PROMPT, negative_prompt="blurry")
        self.assertEqual(raised.exception.field, "negative_prompt")

        store = self.root / "store"
        argv = [
            "t2v",
            PROMPT,
            "--provider",
            "diffusers",
            "--diffusers-device",
            "cpu",
            "--model",
            str(self.snapshot),
            "--base-model",
            "minimax-h3",
            "--width",
            str(WIDTH),
            "--height",
            str(HEIGHT),
            "--num-frames",
            str(FRAMES),
            "--steps",
            "2",
            "--seed",
            "4",
            "--soundscape",
            "wind",
            "--music",
            "no music",
            "--no-progress",
            "--store-dir",
            str(store),
        ]
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(cli.main(argv), 0)
        produced = sorted(store.rglob("*.mp4"))
        self.assertEqual(len(produced), 1)
        probe = video_export.probe_mp4(produced[0].read_bytes())
        self.assertEqual(
            (probe["frames"], probe["audio_streams"], probe["audio_channels"]), (FRAMES, 1, 2)
        )

        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main([*argv, "--no-audio"]), 0)
        newest = max(store.rglob("*.mp4"), key=lambda path: path.stat().st_mtime_ns)
        self.assertEqual(video_export.probe_mp4(newest.read_bytes())["audio_streams"], 0)

        # A Turbo schedule whose adapter is not cached stops with the command that fetches it.
        turbo = [
            *argv[: argv.index("--base-model")],
            "--base-model",
            "minimax-h3-turbo-544p",
            *argv[argv.index("--width") :],
        ]
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(FileNotFoundError, "--base-model minimax-h3-turbo-544p"):
                cli.main(turbo)

    def test_the_one_shot_command_and_the_repl_reach_image_to_video(self):
        from abstractvision import cli

        store = self.root / "i2v-store"
        picture = self.root / "first-frame.png"
        picture.write_bytes(_png(WIDTH, HEIGHT))
        size = f"--width {WIDTH} --height {HEIGHT} --num-frames {FRAMES} --steps 2 --seed 4"
        argv = [
            "i2v",
            "it turns",
            "--image",
            str(picture),
            "--provider",
            "diffusers",
            "--diffusers-device",
            "cpu",
            "--model",
            str(self.snapshot),
            "--base-model",
            "minimax-h3",
            *size.split(),
            "--no-audio",
            "--no-progress",
            "--store-dir",
            str(store),
        ]
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(cli.main(argv), 0)
        produced = sorted(store.rglob("*.mp4"))
        self.assertEqual(len(produced), 1)
        probe = video_export.probe_mp4(produced[0].read_bytes())
        self.assertEqual((probe["frames"], probe["audio_streams"]), (FRAMES, 0))

        repl_store = self.root / "i2v-repl-store"
        commands = iter(
            [
                f"/store {repl_store.as_posix()}",
                f"/backend diffusers {self.snapshot.as_posix()} cpu minimax-h3",
                # The soundtrack flags are typed fields; `--no-audio` is the last word.
                f"/i2v --image {picture.as_posix()} it turns {size} --no-progress --no-audio",
                f"/i2v --image {picture.as_posix()} it turns {size} --soundscape wind --no-progress",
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
        produced = sorted(repl_store.rglob("*.mp4"), key=lambda path: path.stat().st_mtime_ns)
        self.assertEqual(len(produced), 2, out.getvalue())
        streams = [video_export.probe_mp4(path.read_bytes())["audio_streams"] for path in produced]
        self.assertEqual(streams, [0, 1])


class DiffusersSilentVideoExportTests(unittest.TestCase):
    """A vendor video pipeline's frames become an MP4 through `video_export`: with ffmpeg on PATH,
    else with the binary `imageio-ffmpeg` carries, else with PyAV."""

    @classmethod
    def setUpClass(cls):
        for module in ("PIL", "numpy", "av"):
            if importlib.util.find_spec(module) is None:
                raise unittest.SkipTest(f"{module} is not installed")
        if video_export.available_encoder() is None:
            raise unittest.SkipTest("no MP4 encoder (ffmpeg, imageio-ffmpeg or PyAV)")
        from abstractvision.backends import huggingface_diffusers as hd

        cls.hd = hd

    def _backend_with_frames(self, count=9, size=(64, 48)):
        from PIL import Image

        frames = [Image.new("RGB", size, (index * 20, 60, 120)) for index in range(count)]

        class _Pipe:
            dtype = "float32"
            device = "cpu"

            def __call__(self, **kwargs):
                return SimpleNamespace(frames=[frames])

        hd = self.hd
        backend = hd.HuggingFaceDiffusersVisionBackend(
            config=hd.HuggingFaceDiffusersBackendConfig(model_id="vendor/video-model", device="cpu")
        )
        for patcher in (
            mock.patch.object(type(backend), "_resolve_snapshot_dir", return_value=None),
            mock.patch.object(type(backend), "_resolve_any_snapshot_dir", return_value=None),
            mock.patch.object(type(backend), "_supports_backend_task", return_value=True),
            mock.patch.object(type(backend), "_get_or_load_pipeline", return_value=_Pipe()),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        return backend

    def test_a_silent_clip_is_exported_without_ffmpeg_on_path(self):
        backend = self._backend_with_frames()
        request = VideoGenerationRequest(prompt="a fox", fps=8)
        with mock.patch.object(video_export.shutil, "which", return_value=None):
            if video_export.available_encoder() is None:
                self.skipTest("no encoder besides an ffmpeg on PATH")
            asset = backend.generate_video(request)
        self.assertEqual((asset.media_type, asset.mime_type), ("video", "video/mp4"))
        self.assertIsNone(asset.audio)
        probe = video_export.probe_mp4(asset.data)
        self.assertEqual((probe["width"], probe["height"], probe["frames"]), (64, 48, 9))
        self.assertEqual((probe["fps"], probe["audio_streams"]), (8.0, 0))
        meta = asset.metadata
        self.assertEqual((meta["source"], meta["fps"], meta["frame_count"]), ("diffusers", 8, 9))
        self.assertIn(meta["encoder"], ("ffmpeg", "pyav"))
        self.assertEqual(meta["video_codec"], probe["video_codec"])

    def test_without_any_encoder_the_error_names_what_to_install(self):
        backend = self._backend_with_frames()
        with (
            mock.patch.object(video_export, "find_ffmpeg", return_value=None),
            mock.patch.object(video_export, "_has_pyav", return_value=False),
        ):
            with self.assertRaisesRegex(ValueError, "imageio-ffmpeg"):
                backend.generate_video(VideoGenerationRequest(prompt="a fox"))


if __name__ == "__main__":
    unittest.main()
