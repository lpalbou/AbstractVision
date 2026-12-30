"""FLUX.3 Image Klein on the Diffusers backend: AbstractVision's own torch pipeline in place of a
vendor pipeline.

No torch, Diffusers, Pillow or weights are needed: torch is a stand-in with dtype sentinels, the
pipeline class is a fake with the duck type the backend drives (it reads distilled or base from the
snapshot's transformer config and applies the real pipeline's guidance rules), snapshots are
temporary folders holding config files only, and images are tagged stand-ins.
"""

from __future__ import annotations

import gc
import io
import json
import os
import tempfile
import threading
import unittest
import weakref
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

try:
    import numpy as np
    from PIL import Image
except ImportError:
    np = None
    Image = None

from abstractvision import playground_server
from abstractvision.backends import huggingface_diffusers as hd
from abstractvision.backends.flux3_torch import Flux3References, Flux3TorchPipeline
from abstractvision.errors import CapabilityNotSupportedError, GenerationCancelledError
from abstractvision.types import ImageEditRequest, ImageGenerationRequest, LoRAAdapterSpec

HAS_IMAGING = np is not None and Image is not None

DISTILLED = "black-forest-labs/flux-3-image-klein"
BASE = "black-forest-labs/flux-3-image-klein-base"
MIRROR = "unsloth/flux-3-image-klein"  # not in the catalog


def _flux3_transformer_config(*, flow_map=True):
    return {"_class_name": "Flux3Transformer2DModel", "flow_map": flow_map}


def _flux3_snapshot_files(*, flow_map=True):
    # Every file Flux3Defaults.SNAPSHOT_FILES asks for, weights as one-byte stand-ins.
    return {
        "transformer/config.json": _flux3_transformer_config(flow_map=flow_map),
        "transformer/diffusion_pytorch_model.safetensors": b"\0",
        "vae/config.json": {"_class_name": "AutoencoderKLFlux2"},
        "vae/diffusion_pytorch_model.safetensors": b"\0",
        "text_encoder/config.json": {"architectures": ["Qwen3VLForConditionalGeneration"]},
        "text_encoder/model.safetensors": b"\0",
        "text_encoder/tokenizer.json": {},
    }


def _write_files(folder, files):
    for name, content in files.items():
        path = Path(folder) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            path.write_bytes(content)
        else:
            path.write_text(
                content if isinstance(content, str) else json.dumps(content), encoding="utf-8"
            )
    return Path(folder)


# The distilled checkpoint's modular index, trimmed to the parts a cache check could read.
MODULAR_INDEX = {
    "_blocks_class_name": "Flux3DistilledAutoBlocks",
    "_class_name": "Flux3DistilledModularPipeline",
    "_diffusers_version": "0.41.0.dev0",
    "text_encoder": [
        "transformers",
        "Qwen3VLForConditionalGeneration",
        {"pretrained_model_name_or_path": DISTILLED, "revision": None, "subfolder": "text_encoder"},
    ],
    "transformer": [
        "diffusers",
        "Flux3Transformer2DModel",
        {"pretrained_model_name_or_path": DISTILLED, "revision": None, "subfolder": "transformer"},
    ],
    "vae": [
        "diffusers",
        "AutoencoderKLFlux2",
        {"pretrained_model_name_or_path": DISTILLED, "revision": None, "subfolder": "vae"},
    ],
}


class _Dtype:
    def __init__(self, name):
        self.name = name

    def __repr__(self):
        return f"torch.{self.name}"


class _Generator:
    def __init__(self, device="cpu"):
        self.device = device
        self.seed = None

    def manual_seed(self, seed):
        self.seed = seed
        return self


def _fake_torch(*, cuda=False, mps=False):
    return SimpleNamespace(
        float16=_Dtype("float16"),
        bfloat16=_Dtype("bfloat16"),
        float32=_Dtype("float32"),
        Generator=_Generator,
        cuda=SimpleNamespace(is_available=lambda: cuda),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps)),
    )


class _Image:
    """A tagged stand-in for a PIL image: enough for the backend's PNG and all-black checks."""

    def __init__(self, tag, black=False):
        self.tag = tag
        self.black = black

    def save(self, buf, format=None):
        buf.write(f"{format}:{self.tag}".encode())

    def convert(self, mode):
        return self

    def getextrema(self):
        return ((0, 0 if self.black else 255),) * 3


def _fake_pipeline_class(torch, *, black=False):
    class FakeFlux3Pipeline:
        reference_image_limit = Flux3TorchPipeline.reference_image_limit
        supports_sequential_offload = Flux3TorchPipeline.supports_sequential_offload
        loads = []
        runtime_checks = []

        def __init__(self, dtype):
            self.dtype = dtype
            self.components = {"text_encoder": object(), "transformer": object(), "vae": object()}
            self.moves = []
            self.offloaded_on = None
            self.calls = []
            self.adapter_calls = []

        @staticmethod
        def handles(model_id):
            return Flux3TorchPipeline.handles(model_id)

        @staticmethod
        def require_runtime():
            FakeFlux3Pipeline.runtime_checks.append(True)

        @classmethod
        def from_pretrained(
            cls, source, *, torch_dtype=None, local_files_only=True, cache_dir=None, revision=None
        ):
            cls.loads.append(
                {
                    "source": source,
                    "torch_dtype": torch_dtype,
                    "local_files_only": local_files_only,
                    "cache_dir": cache_dir,
                    "revision": revision,
                }
            )
            assert torch_dtype is not torch.float16, "float16 reached the pipeline"
            pipe = cls(torch_dtype)
            # Distilled or base is read from the checkpoint, as the real pipeline does.
            config = json.loads((Path(source) / "transformer" / "config.json").read_text())
            pipe.flow_map = bool(config.get("flow_map", False))
            return pipe

        def to(self, device=None, dtype=None):
            self.moves.append((device, dtype))
            if dtype is not None:
                self.dtype = dtype
            return self

        def enable_model_cpu_offload(self, device=None):
            self.offloaded_on = device

        def apply_adapters(self, adapters):
            self.adapter_calls.append([(str(adapter.path), adapter.scale) for adapter in adapters])

        check_adapters = staticmethod(Flux3TorchPipeline.check_adapters)

        def __call__(
            self,
            *,
            prompt,
            negative_prompt=None,
            image=None,
            width=None,
            height=None,
            num_inference_steps=None,
            guidance_scale=None,
            generator=None,
            latents=None,
            callback_on_step_end=None,
        ):
            Flux3TorchPipeline._resolve_guidance(self, guidance_scale, negative_prompt)
            self.calls.append(
                {
                    key: value
                    for key, value in {
                        "prompt": prompt,
                        "negative_prompt": negative_prompt,
                        "image": image,
                        "width": width,
                        "height": height,
                        "num_inference_steps": num_inference_steps,
                        "guidance_scale": guidance_scale,
                        "generator": generator,
                    }.items()
                    if value is not None
                }
            )
            for index in range(int(num_inference_steps or 2)):
                if callback_on_step_end is not None:
                    callback_on_step_end(self, index, 1000.0, {})
            return SimpleNamespace(images=[_Image("out", black=black)])

    return FakeFlux3Pipeline


class _VendorLoaderUsed(AssertionError):
    pass


class _VendorLoader:
    @staticmethod
    def from_pretrained(*args, **kwargs):
        raise _VendorLoaderUsed("a vendor pipeline loader ran for FLUX.3")


class Flux3DiffusersBackendTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.snapshot = Path(self.tmp.name) / "snapshot"
        self.snapshot.mkdir()

    def _backend(
        self,
        model_id=DISTILLED,
        *,
        flux3=True,
        device="cpu",
        cuda=False,
        mps=False,
        black=False,
        **cfg,
    ):
        # The resolved snapshot decides: a complete FLUX.3 snapshot, or nothing FLUX.3 holds.
        if flux3:
            _write_files(self.snapshot, _flux3_snapshot_files(flow_map=model_id != BASE))
        torch = _fake_torch(cuda=cuda, mps=mps)
        pipeline_class = _fake_pipeline_class(torch, black=black)
        for patcher in (
            mock.patch.object(hd, "Flux3TorchPipeline", pipeline_class),
            mock.patch.object(hd, "_lazy_import_torch", return_value=torch),
            mock.patch.object(
                hd,
                "_lazy_import_diffusers",
                return_value=(_VendorLoader, _VendorLoader, _VendorLoader, _VendorLoader, "0"),
            ),
            mock.patch.object(hd, "_maybe_patch_transformers_clip_position_ids"),
            mock.patch.object(
                hd.HuggingFaceDiffusersVisionBackend,
                "_resolve_snapshot_dir",
                return_value=self.snapshot,
            ),
            # No cache of this machine is read.
            mock.patch.object(
                hd.HuggingFaceDiffusersVisionBackend, "_resolve_any_snapshot_dir", return_value=None
            ),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        backend = hd.HuggingFaceDiffusersVisionBackend(
            config=hd.HuggingFaceDiffusersBackendConfig(model_id=model_id, device=device, **cfg)
        )
        backend._pil_from_bytes = lambda data: _Image(bytes(data).decode())
        return backend, pipeline_class, torch

    # Load path

    def test_flux3_loads_its_own_pipeline_once_and_serves_both_image_kinds(self):
        backend, pipeline_class, torch = self._backend()

        t2i = backend._get_or_load_pipeline("t2i", memory_mode="default")
        i2i = backend._get_or_load_pipeline("i2i", memory_mode="default")

        self.assertIs(t2i, i2i)
        self.assertIs(backend._pipelines["t2i"], backend._pipelines["i2i"])
        self.assertEqual(len(pipeline_class.loads), 1)
        self.assertEqual(pipeline_class.runtime_checks, [True])
        load = pipeline_class.loads[0]
        self.assertEqual(load["source"], str(self.snapshot))
        self.assertTrue(load["local_files_only"])
        self.assertIs(load["torch_dtype"], torch.float32)  # the CPU runs float32
        self.assertTrue(hd._pipe_is_own(t2i))
        self.assertEqual(t2i.moves, [("cpu", torch.float32)])

    def test_flux3_defaults_to_bfloat16_on_accelerators_and_never_receives_float16(self):
        for device, flags in (("cuda", {"cuda": True}), ("mps", {"mps": True})):
            with self.subTest(device=device):
                backend, pipeline_class, torch = self._backend(device=device, **flags)
                pipe = backend._get_or_load_pipeline("t2i", memory_mode="default")
                self.assertIs(pipeline_class.loads[0]["torch_dtype"], torch.bfloat16)
                self.assertIs(pipe.dtype, torch.bfloat16)
                self.assertNotIn(torch.float16, [dtype for _device, dtype in pipe.moves])

    def test_a_configured_float16_is_refused_before_the_pipeline_loads(self):
        backend, pipeline_class, _torch = self._backend(
            device="cuda", cuda=True, torch_dtype="float16"
        )
        with self.assertRaises(CapabilityNotSupportedError) as raised:
            backend.generate_image(ImageGenerationRequest(prompt="a fox"))
        self.assertEqual(raised.exception.field, "torch_dtype")
        self.assertEqual(raised.exception.supported, ("bfloat16", "float32"))
        self.assertEqual(pipeline_class.loads, [])
        self.assertEqual(backend._pipelines, {})

    def test_cpu_offload_runs_through_components_and_model_cpu_offload(self):
        backend, _pipeline_class, torch = self._backend(
            device="cuda", cuda=True, cpu_offload="model"
        )
        pipe = backend._get_or_load_pipeline("i2i", memory_mode="default")
        self.assertEqual(pipe.offloaded_on, "cuda")
        self.assertEqual(pipe.moves, [(None, torch.bfloat16)])
        self.assertEqual(hd._pipe_cpu_offload_mode(pipe), "model")

    def test_on_cuda_lowest_is_not_listed_and_is_refused_before_anything_loads(self):
        backend, pipeline_class, _torch = self._backend(device="cuda", cuda=True)
        self.assertEqual(backend.supported_memory_modes("text_to_image"), ("default", "low"))
        self.assertEqual(tuple(backend.get_capabilities().memory_modes), ("default", "low"))
        for run, request in (
            (backend.generate_image, ImageGenerationRequest(prompt="a fox", memory_mode="lowest")),
            (
                backend.edit_image,
                ImageEditRequest(prompt="a fox", image=b"source", memory_mode="lowest"),
            ),
        ):
            with self.subTest(request=type(request).__name__):
                with self.assertRaises(CapabilityNotSupportedError) as raised:
                    run(request)
                self.assertEqual(raised.exception.field, "memory_mode")
        self.assertEqual(pipeline_class.loads, [])
        self.assertEqual(backend._pipelines, {})

    def test_a_process_wide_lowest_runs_as_low(self):
        backend, pipeline_class, _torch = self._backend(device="cuda", cuda=True)
        with mock.patch.dict(os.environ, {"ABSTRACTVISION_MEMORY_MODE": "lowest"}):
            _request, mode = backend.resolve_memory_request(
                ImageGenerationRequest(prompt="a fox"), task="text_to_image"
            )
        self.assertEqual(mode, "low")
        pipe = backend._get_or_load_pipeline("t2i", memory_mode=mode)
        self.assertEqual(pipe.offloaded_on, "cuda")
        self.assertEqual(hd._pipe_cpu_offload_mode(pipe), "model")

    def test_a_vendor_model_on_cuda_keeps_lowest(self):
        backend, _pipeline_class, _torch = self._backend(
            model_id="stabilityai/sd-turbo", flux3=False, device="cuda", cuda=True
        )
        self.assertEqual(backend.supported_memory_modes(), ("default", "low", "lowest"))

    def test_the_inventory_lists_memory_modes_per_repository(self):
        from abstractvision import model_inventory as mi

        mi._diffusers_memory_modes.cache_clear()
        self.addCleanup(mi._diffusers_memory_modes.cache_clear)
        find_spec = mi.importlib.util.find_spec
        env = {"ABSTRACTVISION_DIFFUSERS_DEVICE": "cuda", "HF_HUB_CACHE": self.tmp.name}
        with (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.object(
                mi.importlib.util,
                "find_spec",
                side_effect=lambda name, *a: object() if name in {"diffusers", "torch"} else find_spec(name, *a),
            ),
            mock.patch.object(
                hd.HuggingFaceDiffusersVisionBackend, "_framework_candidate_roots", return_value=[]
            ),
        ):
            self.assertEqual(mi._engine_memory_modes("diffusers", DISTILLED), ("default", "low"))
            self.assertEqual(
                mi._engine_memory_modes("diffusers", "stabilityai/sd-turbo"),
                ("default", "low", "lowest"),
            )

    def test_out_of_memory_advice_names_only_what_the_own_pipeline_offers(self):
        backend, _pipeline_class, _torch = self._backend(device="cuda", cuda=True)
        whole = SimpleNamespace(_abstractvision_own_pipeline=True)
        offloaded = SimpleNamespace(
            _abstractvision_own_pipeline=True,
            _abstractvision_cpu_offload=True,
            _abstractvision_cpu_offload_mode="model",
        )
        for pipe, suggests_low in ((whole, True), (offloaded, False)):
            with self.subTest(offload=hd._pipe_cpu_offload_mode(pipe)):
                message = str(
                    backend._gpu_out_of_memory_error(
                        pipe, {"width": 1024, "height": 1024}, RuntimeError("out of memory")
                    )
                )
                self.assertIn("at 1024x1024", message)
                self.assertIn("a smaller width/height", message)
                self.assertEqual("memory_mode='low'" in message, suggests_low)
                self.assertNotIn("sequential", message)
                self.assertNotIn("GGUF", message)

    def test_a_configured_variant_is_refused_before_the_pipeline_loads(self):
        backend, pipeline_class, _torch = self._backend(variant="fp16")
        with self.assertRaises(CapabilityNotSupportedError) as raised:
            backend.generate_image(ImageGenerationRequest(prompt="a fox"))
        self.assertEqual(raised.exception.field, "variant")
        self.assertEqual(pipeline_class.loads, [])

    def test_preload_warms_at_a_small_square(self):
        backend, _pipeline_class, _torch = self._backend()
        backend.preload()
        call = backend._pipelines["t2i"].calls[-1]
        self.assertEqual((call["width"], call["height"]), (256, 256))
        self.assertEqual(call["num_inference_steps"], 2)

    def test_an_incomplete_snapshot_is_named_before_any_component_loads(self):
        backend, pipeline_class, _torch = self._backend()
        (self.snapshot / "vae" / "diffusion_pytorch_model.safetensors").unlink()
        (self.snapshot / "text_encoder" / "tokenizer.json").unlink()
        with self.assertRaisesRegex(
            ValueError, r"incomplete.*FLUX\.3 files are missing \(text_encoder/tokenizer\.json, vae/\*\.safetensors\)"
        ):
            backend.generate_image(ImageGenerationRequest(prompt="a fox"))
        self.assertEqual(pipeline_class.loads, [])

    def test_a_higher_offload_floor_releases_the_loaded_object_before_loading_it_again(self):
        backend, pipeline_class, _torch = self._backend(device="cuda", cuda=True)
        first = backend._get_or_load_pipeline("t2i", memory_mode="default")
        first_ref = weakref.ref(first)
        del first
        alive_while_reloading = []
        load = pipeline_class.from_pretrained

        def reload(source, **kwargs):
            gc.collect()
            alive_while_reloading.append(first_ref() is not None)
            return load(source, **kwargs)

        with mock.patch.object(pipeline_class, "from_pretrained", reload):
            second = backend._get_or_load_pipeline("i2i", memory_mode="low")
        # The kind it was loaded for held it too: two copies never sit in memory together.
        self.assertEqual(alive_while_reloading, [False])
        self.assertIs(backend._pipelines["t2i"], second)
        self.assertIs(backend._pipelines["i2i"], second)
        self.assertEqual(second.offloaded_on, "cuda")
        self.assertEqual(len(pipeline_class.loads), 2)

    def test_unload_releases_the_pipeline_both_kinds_held(self):
        backend, _pipeline_class, _torch = self._backend()
        pipe_ref = weakref.ref(backend._get_or_load_pipeline("t2i", memory_mode="default"))
        self.assertTrue(backend.has_loaded_model())
        backend.unload()
        gc.collect()
        self.assertFalse(backend.has_loaded_model())
        self.assertIsNone(pipe_ref())

    def test_masked_edits_are_refused_naming_the_mask_before_any_load(self):
        backend, pipeline_class, _torch = self._backend()
        with self.assertRaises(CapabilityNotSupportedError) as raised:
            backend.edit_image(ImageEditRequest(prompt="a red door", image=b"source", mask=b"mask"))
        self.assertEqual(raised.exception.field, "mask")
        self.assertEqual(pipeline_class.loads, [])

    def test_vendor_models_keep_the_vendor_load_path(self):
        for model_id in ("stabilityai/sd-turbo", "black-forest-labs/FLUX.2-klein-4B"):
            with self.subTest(model_id=model_id):
                backend, pipeline_class, _torch = self._backend(model_id=model_id, flux3=False)
                self.assertIsNone(backend._own_pipeline_class())
                self.assertEqual(backend.get_capabilities().cancellation, "start")
                self.assertEqual(backend.supported_request_options("image_to_image"), frozenset())
                with self.assertRaises(_VendorLoaderUsed):
                    backend._get_or_load_pipeline("t2i", memory_mode="default")
                self.assertEqual(pipeline_class.loads, [])

    # Call path

    def test_text_to_image_reaches_the_pipeline_with_seed_steps_and_progress(self):
        backend, pipeline_class, _torch = self._backend()
        progress = []
        asset = backend.generate_image_with_progress(
            ImageGenerationRequest(
                prompt="a lighthouse at dusk", seed=7, steps=3, width=512, height=768
            ),
            progress_callback=lambda step, total: progress.append((step, total)),
        )
        call = backend._pipelines["t2i"].calls[0]
        self.assertEqual(call["prompt"], "a lighthouse at dusk")
        self.assertEqual(
            (call["width"], call["height"], call["num_inference_steps"]), (512, 768, 3)
        )
        self.assertNotIn("guidance_scale", call)
        self.assertEqual((call["generator"].device, call["generator"].seed), ("cpu", 7))
        self.assertEqual(progress, [(1, 3), (2, 3), (3, 3)])
        self.assertEqual(asset.data, b"PNG:out")
        self.assertEqual(asset.metadata["source"], "diffusers")

    def test_an_edit_passes_the_source_then_the_references_and_no_size_of_its_own(self):
        backend, _pipeline_class, _torch = self._backend()
        self.assertIn("reference_images", backend.supported_request_options("image_to_image"))
        self.assertNotIn("reference_images", backend.supported_request_options("text_to_image"))
        refs_dir = Path(self.tmp.name)
        (refs_dir / "ref-file.png").write_bytes(b"ref-file")

        backend.edit_image(
            ImageEditRequest(
                prompt="the cat from the second image on the sofa",
                image=b"source",
                reference_images=[b"ref-bytes", str(refs_dir / "ref-file.png")],
                seed=3,
            )
        )
        call = backend._pipelines["i2i"].calls[0]
        self.assertEqual(
            [image.tag for image in call["image"]], ["source", "ref-bytes", "ref-file"]
        )
        self.assertNotIn("width", call)
        self.assertNotIn("height", call)
        self.assertEqual(call["generator"].seed, 3)

    def test_an_edit_forwards_a_requested_size(self):
        backend, _pipeline_class, _torch = self._backend()
        backend.edit_image(
            ImageEditRequest(prompt="wider", image=b"source", extra={"width": 640, "height": 480})
        )
        call = backend._pipelines["i2i"].calls[0]
        self.assertEqual((call["width"], call["height"]), (640, 480))
        self.assertEqual([image.tag for image in call["image"]], ["source"])

    @unittest.skipUnless(HAS_IMAGING, "needs Pillow and numpy")
    def test_an_edit_size_reaches_the_pipeline_unrounded_and_follows_its_rules(self):
        source = Image.new("RGB", (1000, 750), (120, 90, 60))
        buf = io.BytesIO()
        source.save(buf, format="PNG")

        def edit(extra):
            backend, pipeline_class, _torch = self._backend()
            del backend._pil_from_bytes  # the source is decoded for real
            request = ImageEditRequest(prompt="the same street at dusk", image=buf.getvalue(), extra=extra)
            return backend, pipeline_class, request

        def plan(extra):
            backend, _pipeline_class, request = edit(extra)
            backend.edit_image(request)
            call = backend._pipelines["i2i"].calls[0]
            return Flux3References.resolve_canvas(
                Flux3References.prepare([source]), call.get("width"), call.get("height")
            )

        # No size, or the source's own: the padded canvas, cropped back to the source.
        for extra in ({}, {"width": 1000, "height": 750}):
            with self.subTest(extra=extra):
                width, height, box = plan(extra)
                self.assertEqual((width, height), (1008, 752))
                self.assertEqual((box[2] - box[0], box[3] - box[1]), (1000, 750))
        self.assertEqual(plan({"width": 1024, "height": 768}), (1024, 768, None))

        for extra, field in (
            ({"width": 1001}, "width"),
            ({"width": 1000}, "width"),
            ({"width": 1001, "height": 750}, "width"),
            ({"width": 1008, "height": 751}, "height"),
        ):
            with self.subTest(extra=extra):
                backend, pipeline_class, request = edit(extra)
                with self.assertRaises(CapabilityNotSupportedError) as raised:
                    backend.edit_image(request)
                self.assertEqual(raised.exception.field, field)
                self.assertEqual(pipeline_class.loads, [])

    def test_text_to_image_keeps_the_catalog_size_rule(self):
        backend, _pipeline_class, _torch = self._backend()
        backend.generate_image(ImageGenerationRequest(prompt="a fox", width=1000, height=520, steps=2))
        call = backend._pipelines["t2i"].calls[0]
        self.assertEqual((call["width"], call["height"]), (1008, 528))

    def test_more_reference_images_than_the_pipeline_conditions_on_are_refused_before_loading(self):
        backend, pipeline_class, _torch = self._backend()
        with self.assertRaisesRegex(
            CapabilityNotSupportedError, "up to 9 reference_images"
        ) as raised:
            backend.edit_image(
                ImageEditRequest(prompt="a collage", image=b"source", reference_images=[b"r"] * 10)
            )
        self.assertEqual(raised.exception.field, "reference_images")
        self.assertEqual(pipeline_class.loads, [])

    def test_guidance_and_negative_prompt_on_the_distilled_model_are_refused_not_dropped(self):
        backend, pipeline_class, _torch = self._backend()
        cases = (
            (ImageGenerationRequest(prompt="a fox", guidance_scale=3.5), "guidance_scale"),
            (ImageGenerationRequest(prompt="a fox", negative_prompt="blurry"), "negative_prompt"),
        )
        for request, field in cases:
            with self.subTest(field=field):
                with self.assertRaises(CapabilityNotSupportedError) as raised:
                    backend.generate_image(request)
                self.assertEqual(raised.exception.field, field)
        with self.assertRaises(CapabilityNotSupportedError) as raised:
            backend.edit_image(
                ImageEditRequest(prompt="a fox", image=b"source", guidance_scale=2.0)
            )
        self.assertEqual(raised.exception.field, "guidance_scale")
        self.assertEqual(pipeline_class.loads, [])

        # 1.0 is no guidance, which the distilled model runs.
        backend.generate_image(ImageGenerationRequest(prompt="a fox", guidance_scale=1.0, steps=2))
        self.assertEqual(backend._pipelines["t2i"].calls[0]["guidance_scale"], 1.0)

    def test_the_base_model_takes_guidance_and_a_negative_prompt(self):
        backend, _pipeline_class, _torch = self._backend(model_id=BASE)
        backend.generate_image(
            ImageGenerationRequest(
                prompt="a fox", negative_prompt="blurry", guidance_scale=4.0, steps=2
            )
        )
        call = backend._pipelines["t2i"].calls[0]
        self.assertEqual((call["guidance_scale"], call["negative_prompt"]), (4.0, "blurry"))

    def test_adapters_and_their_scales_reach_the_own_pipeline(self):
        backend, _pipeline_class, _torch = self._backend()
        folder = Path(self.tmp.name) / "adapters"
        folder.mkdir()
        style, relight = (
            folder / "style.safetensors",
            folder / "relight" / "pytorch_lora_weights.safetensors",
        )
        relight.parent.mkdir()
        for path in (style, relight):
            path.write_bytes(b"\0")
        adapters = (
            LoRAAdapterSpec(source=str(style), scale=0.75),
            LoRAAdapterSpec(source=str(relight.parent)),
        )
        asset = backend.generate_image(
            ImageGenerationRequest(prompt="a fox", lora_adapters=adapters)
        )
        pipe = backend._pipelines["t2i"]
        self.assertEqual(pipe.adapter_calls, [[(str(style), 0.75), (str(relight), 1.0)]])
        self.assertEqual(
            [spec["source"] for spec in asset.metadata["applied_lora_adapters"]],
            [str(style), str(relight.parent)],
        )
        self.assertTrue(asset.metadata["lora_signature"])
        # An edit runs on the same object; without adapters it asks for none, which restores.
        backend.edit_image(
            ImageEditRequest(
                prompt="a fox",
                image=b"source",
                extra={"loras": [{"source": str(style), "scale": 2}]},
            )
        )
        backend.generate_image(ImageGenerationRequest(prompt="a fox"))
        self.assertEqual(pipe.adapter_calls[1:], [[(str(style), 2.0)], []])

    def test_an_adapter_for_another_component_is_refused_before_loading(self):
        backend, pipeline_class, _torch = self._backend()
        with self.assertRaises(CapabilityNotSupportedError) as raised:
            backend.generate_image(
                ImageGenerationRequest(
                    prompt="a fox",
                    lora_adapters=(
                        LoRAAdapterSpec(source="org/style-lora", target_role="text_encoder"),
                    ),
                )
            )
        self.assertEqual(raised.exception.field, "lora_adapters")
        self.assertEqual(pipeline_class.loads, [])

    def test_an_adapter_file_that_is_missing_is_named_before_the_load(self):
        backend, pipeline_class, _torch = self._backend()
        missing = str(Path(self.tmp.name) / "missing.safetensors")
        with self.assertRaisesRegex(ValueError, "missing.safetensors"):
            backend.generate_image(
                ImageGenerationRequest(
                    prompt="a fox", lora_adapters=(LoRAAdapterSpec(source=missing),)
                )
            )
        self.assertEqual(pipeline_class.loads, [])

    @staticmethod
    def _adapter_file(path, shapes):
        # A safetensors file of float32 zeros, written without a tensor library.
        header, offset = {}, 0
        for key, shape in shapes.items():
            size = 4 * shape[0] * shape[1]
            header[key] = {
                "dtype": "F32",
                "shape": list(shape),
                "data_offsets": [offset, offset + size],
            }
            offset += size
        raw = json.dumps(header).encode("utf-8")
        path.write_bytes(len(raw).to_bytes(8, "little") + raw + bytes(offset))
        return path

    def test_an_adapter_the_checkpoint_cannot_take_is_refused_before_the_load(self):
        layers = json.loads(
            (
                Path(hd.__file__).parent.parent / "assets" / "flux3_transformer_layers.json"
            ).read_text()
        )["checkpoints"]
        q = "diffusion_model.single_blocks.0.q_proj"
        good = {f"{q}.lora_A.weight": (2, 3072), f"{q}.lora_B.weight": (3072, 2)}
        target_time = "diffusion_model.ref_time_in.in_layer"
        cases = [
            (
                DISTILLED,
                {**good, "diffusion_model.not_a_layer.lora_A.weight": (2, 3072)},
                "Unmatched keys",
            ),
            (DISTILLED, {**good, f"{q}.lora_B.weight": (3072, 3)}, "does not fit"),
            (DISTILLED, {f"{q}.lora_A.weight": (2, 3072)}, "incomplete pair"),
            (
                BASE,
                {
                    **good,
                    f"{target_time}.lora_A.weight": (2, 256),
                    f"{target_time}.lora_B.weight": (3072, 2),
                },
                "base model does not have",
            ),
        ]
        for model_id, shapes, words in cases:
            with self.subTest(words=words):
                backend, pipeline_class, _torch = self._backend(model_id)
                architecture = next(
                    record["config"]
                    for record in layers
                    if record["config"]["flow_map"] == (model_id != BASE)
                )
                _write_files(
                    self.snapshot,
                    {
                        "transformer/config.json": {
                            "_class_name": "Flux3Transformer2DModel",
                            **architecture,
                        }
                    },
                )
                path = self._adapter_file(Path(self.tmp.name) / "style.safetensors", shapes)
                with self.assertRaisesRegex(CapabilityNotSupportedError, words):
                    backend.edit_image(
                        ImageEditRequest(
                            prompt="a fox",
                            image=b"source",
                            lora_adapters=(LoRAAdapterSpec(source=str(path)),),
                        )
                    )
                self.assertEqual(pipeline_class.loads, [])
        # The same file, read whole by the check, reaches the pipeline when it fits.
        path = self._adapter_file(Path(self.tmp.name) / "style.safetensors", good)
        backend.generate_image(
            ImageGenerationRequest(
                prompt="a fox", lora_adapters=(LoRAAdapterSpec(source=str(path)),)
            )
        )
        self.assertEqual(backend._pipelines["t2i"].adapter_calls, [[(str(path), 1.0)]])

    def test_the_transformer_swap_is_refused(self):
        backend, pipeline_class, _torch = self._backend()
        with self.assertRaises(CapabilityNotSupportedError) as raised:
            backend.edit_image(
                ImageEditRequest(prompt="a fox", image=b"source", extra={"rapid_aio": True})
            )
        self.assertEqual(raised.exception.field, "rapid_aio")
        self.assertEqual(pipeline_class.loads, [])

    def test_an_all_black_result_is_reported_without_the_vendor_float32_retry(self):
        backend, _pipeline_class, torch = self._backend(device="mps", mps=True, black=True)
        with self.assertRaisesRegex(ValueError, "all-black"):
            backend.generate_image(ImageGenerationRequest(prompt="a night sky", steps=2))
        pipe = backend._pipelines["t2i"]
        self.assertEqual(pipe.moves, [("mps", torch.bfloat16)])
        self.assertEqual(len(pipe.calls), 1)

    # Cancellation

    def test_a_set_cancel_event_stops_a_run_between_steps(self):
        backend, _pipeline_class, _torch = self._backend()
        self.assertEqual(backend.get_capabilities().cancellation, "step")
        cancel = threading.Event()
        progress = []

        def on_progress(step, total):
            progress.append(step)
            if step == 2:
                cancel.set()

        with self.assertRaises(GenerationCancelledError):
            backend.generate_image_with_progress(
                ImageGenerationRequest(prompt="a fox", steps=5, cancel_event=cancel),
                progress_callback=on_progress,
            )
        self.assertEqual(progress, [1, 2])

        cancel.clear()
        edits = []

        def on_edit_progress(step, total):
            edits.append(step)
            cancel.set()

        with self.assertRaises(GenerationCancelledError):
            backend.edit_image_with_progress(
                ImageEditRequest(prompt="a fox", image=b"source", steps=5, cancel_event=cancel),
                progress_callback=on_edit_progress,
            )
        self.assertEqual(edits, [1])

    def test_an_image_request_reports_its_phases_and_steps_to_the_event_callbacks(self):
        # Before 0.3.43 an image request's event callbacks (`on_progress` in extra) heard nothing
        # on this backend: a host saw the model load, then the finished image. They now hear what
        # the video pipelines report: start, a denoise event per step, decode after the last.
        backend, _pipeline_class, _torch = self._backend()
        events, steps = [], []
        backend.generate_image(ImageGenerationRequest(
            prompt="a fox", steps=3,
            extra={"on_progress": events.append, "_step_progress_callback": lambda step, total: steps.append((step, total))},
        ))
        self.assertEqual([(e.phase, e.step, e.total_steps) for e in events],
                         [("start", 0, 3), ("denoise", 1, 3), ("denoise", 2, 3), ("denoise", 3, 3), ("decode", 3, 3)])
        self.assertEqual({e.task for e in events}, {"text_to_image"})
        self.assertEqual(steps, [(1, 3), (2, 3), (3, 3)])

        events.clear()
        heard = []
        backend.edit_image_with_progress(
            ImageEditRequest(prompt="a fox", image=b"source", steps=2, extra={"on_progress": events.append}),
            progress_callback=lambda step, total: heard.append(step),
        )
        self.assertEqual([(e.phase, e.step) for e in events],
                         [("start", 0), ("denoise", 1), ("denoise", 2), ("decode", 2)])
        self.assertEqual({e.task for e in events}, {"image_to_image"})
        self.assertEqual(heard, [1, 2])

    def test_a_cancel_event_without_a_progress_callback_still_stops_the_run(self):
        backend, _pipeline_class, _torch = self._backend()

        class SetAfterChecks:
            # Clear for the check before the run and the first step, set from the second step on.
            def __init__(self):
                self.checks = 0

            def is_set(self):
                self.checks += 1
                return self.checks > 2

        cancel = SetAfterChecks()
        with self.assertRaises(GenerationCancelledError):
            backend.generate_image(
                ImageGenerationRequest(prompt="a fox", steps=5, cancel_event=cancel)
            )
        self.assertEqual(cancel.checks, 3)

    def test_an_error_of_the_progress_callback_does_not_stop_the_run(self):
        backend, _pipeline_class, _torch = self._backend()

        def failing(step, total):
            raise RuntimeError("progress display failed")

        asset = backend.generate_image_with_progress(
            ImageGenerationRequest(prompt="a fox", steps=3, cancel_event=threading.Event()),
            progress_callback=failing,
        )
        self.assertEqual(asset.data, b"PNG:out")

    # Refusals the pipeline makes reach the caller typed

    def test_a_mirror_outside_the_catalog_refuses_by_its_checkpoint(self):
        backend, _pipeline_class, _torch = self._backend(model_id=MIRROR)
        self.assertIsNotNone(backend._own_pipeline_class())
        for request, field in (
            (
                ImageGenerationRequest(prompt="a fox", negative_prompt="blurry", steps=2),
                "negative_prompt",
            ),
            (ImageGenerationRequest(prompt="a fox", guidance_scale=3.5, steps=2), "guidance_scale"),
        ):
            with self.subTest(field=field):
                with self.assertRaises(CapabilityNotSupportedError) as raised:
                    backend.generate_image(request)
                self.assertEqual(raised.exception.field, field)

    def test_a_negative_prompt_at_guidance_one_on_the_base_model_is_refused(self):
        backend, _pipeline_class, _torch = self._backend(model_id=BASE)
        with self.assertRaises(CapabilityNotSupportedError) as raised:
            backend.generate_image(
                ImageGenerationRequest(
                    prompt="a fox", negative_prompt="blurry", guidance_scale=1.0, steps=2
                )
            )
        self.assertEqual(raised.exception.field, "negative_prompt")


class DiffusersSnapshotMarkerTests(unittest.TestCase):
    """What the Diffusers backend and the playground find in a cache or a models folder, by content:
    a classic snapshot (model_index.json), a FLUX.3 snapshot (modular_model_index.json and its three
    component folders), a modular snapshot of another model, and a folder with neither index."""

    KINDS = {
        "classic": {
            "model_index.json": {"_class_name": "StableDiffusionPipeline"},
            "unet/config.json": {},
            "unet/diffusion_pytorch_model.safetensors": b"\0",
        },
        "flux3": {"modular_model_index.json": MODULAR_INDEX, **_flux3_snapshot_files()},
        "other-modular": {
            "modular_model_index.json": {"_class_name": "QwenImageModularPipeline"},
            "transformer/config.json": {"_class_name": "QwenImageTransformer2DModel"},
            "transformer/diffusion_pytorch_model.safetensors": b"\0",
        },
        "no-index": {
            "transformer/config.json": {"_class_name": "QwenImageTransformer2DModel"},
            "transformer/diffusion_pytorch_model.safetensors": b"\0",
        },
    }
    LOADABLE = {"classic", "flux3"}

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cache = Path(self.tmp.name) / "hub"
        # Only the temporary cache is searched.
        env = mock.patch.dict(os.environ, {"HF_HUB_CACHE": str(self.cache)}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        roots = mock.patch.object(
            hd.HuggingFaceDiffusersVisionBackend, "_framework_candidate_roots", return_value=[]
        )
        roots.start()
        self.addCleanup(roots.stop)

    def _snapshot(self, repo_id, kind):
        snap = self.cache / f"models--{repo_id.replace('/', '--')}" / "snapshots" / "c0ffee"
        return _write_files(snap, self.KINDS[kind])

    def _backend(self, model_id):
        return hd.HuggingFaceDiffusersVisionBackend(
            config=hd.HuggingFaceDiffusersBackendConfig(
                model_id=model_id, cache_dir=str(self.cache)
            )
        )

    def test_each_kind_of_cached_snapshot_is_found_only_when_loadable(self):
        for kind in self.KINDS:
            repo_id = f"fixture-org/{kind}"
            snap = self._snapshot(repo_id, kind)
            loadable = kind in self.LOADABLE
            with self.subTest(kind=kind):
                backend = self._backend(repo_id)
                self.assertEqual(backend._resolve_snapshot_dir(repo_id), snap if loadable else None)
                self.assertEqual(backend._is_hf_model_cached(repo_id), loadable)
                required, weights = playground_server._preset_cache_requirements(
                    target="diffusers", engine="diffusers"
                )
                self.assertEqual(
                    bool(
                        playground_server._cached_hf_model_sources(
                            repo_id,
                            cache_dir=str(self.cache),
                            required_files=required,
                            require_weight_files=weights,
                        )
                    ),
                    loadable,
                )
        discovered = self._backend("fixture-org/classic")._discover_cached_hf_diffusers_models()
        self.assertEqual(discovered, ["fixture-org/classic", "fixture-org/flux3"])

    def test_only_a_flux3_snapshot_loads_through_the_own_pipeline(self):
        for kind in self.KINDS:
            repo_id = f"fixture-org/flux-3-image-klein-{kind}"
            self._snapshot(repo_id, kind)
            with self.subTest(kind=kind):
                # Every repository is named like FLUX.3; what its snapshot holds decides.
                own = self._backend(repo_id)._own_pipeline_class()
                self.assertIs(own, Flux3TorchPipeline if kind == "flux3" else None)

    def test_a_cached_mirror_and_a_local_folder_of_any_name_load_through_the_own_pipeline(self):
        self._snapshot(MIRROR, "flux3")
        self.assertIs(self._backend(MIRROR)._own_pipeline_class(), Flux3TorchPipeline)
        folder = _write_files(
            Path(self.tmp.name) / "models" / "my image model", self.KINDS["flux3"]
        )
        self.assertIs(self._backend(str(folder))._own_pipeline_class(), Flux3TorchPipeline)
        classic = _write_files(
            Path(self.tmp.name) / "models" / "flux-3-image-klein", self.KINDS["classic"]
        )
        self.assertIsNone(self._backend(str(classic))._own_pipeline_class())

    def test_an_id_not_resolved_to_a_folder_yet_is_recognised_by_name(self):
        self.assertIs(self._backend(DISTILLED)._own_pipeline_class(), Flux3TorchPipeline)
        self.assertIsNone(self._backend("fixture-org/not-cached-model")._own_pipeline_class())

    def test_a_local_models_folder_lists_the_loadable_folders_once(self):
        models = Path(self.tmp.name) / "models"
        for kind, files in self.KINDS.items():
            _write_files(models / f"fixture-org__{kind}", files)
        # A FLUX.3 folder that also carries a model_index.json is listed once.
        _write_files(models / "fixture-org__flux3", {"model_index.json": {}})
        with mock.patch.dict(os.environ, {"ABSTRACTVISION_MODELS_DIR": str(models)}):
            discovered = self._backend("fixture-org/classic")._discover_local_diffusers_models()
        self.assertEqual(discovered, ["fixture-org/classic", "fixture-org/flux3"])

    def test_the_preflight_leaves_a_flux3_snapshot_alone(self):
        repo_id = "fixture-org/flux3"
        self._snapshot(repo_id, "flux3")
        backend = self._backend(repo_id)
        with mock.patch.object(
            hd, "_lazy_import_diffusers", side_effect=AssertionError("diffusers was imported")
        ):
            self.assertIsNone(backend._preflight_check_model_index(repo_id))


if __name__ == "__main__":
    unittest.main()
