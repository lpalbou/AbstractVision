"""FLUX.3 Image Klein on the MLX-Gen backend, with a stand-in engine class, stand-in capability
rows and a stand-in planner shaped as mlx-gen publishes them for the family (flux3.text,
flux3.edit, flux3.multi-reference, each taking LoRA adapters; a test can set the rows to take none).
Nothing here needs mlx-gen, MLX or weights."""

from __future__ import annotations

import contextlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from _mlx_gen_route_fixtures import ADAPTER, EVENTS, SOURCE, MemorySaver, png, snapshot, stand_in
from _mlx_gen_versions import setUpModule, tearDownModule  # noqa: F401

KLEIN = "black-forest-labs/flux-3-image-klein"
KLEIN_BASE = "black-forest-labs/flux-3-image-klein-base"

Flux3Klein = stand_in("Flux3Klein")


class _TaskInferenceError(Exception):
    pass


class _ModelConfig:
    @staticmethod
    def from_name(model_name, base_model=None):
        return f"config:{model_name}"


class _Engine:
    # Whether mlx-gen's FLUX.3 rows take LoRA adapters (reset to True before each test).
    supports_lora = True


def _rows(model):
    # The rows mlx-gen publishes for a FLUX.3 checkpoint: the base one takes a negative prompt.
    base = "base" in str(model).lower()
    common = {"handler_id": "flux3.generate", "dimension_multiple": 16, "supports_lora": _Engine.supports_lora}
    common.update(
        supports_negative_prompt=base,
        supports_guidance=base,
        lora_status="supported" if _Engine.supports_lora else "unsupported",
    )
    return SimpleNamespace(
        family="flux3",
        capabilities=(
            SimpleNamespace(
                id="flux3.text",
                public_task="text-to-image",
                mode="text-only",
                min_images=0,
                max_images=0,
                default_for_task=True,
                **common,
            ),
            SimpleNamespace(
                id="flux3.edit",
                public_task="image-to-image",
                mode="edit-reference",
                min_images=1,
                max_images=1,
                default_for_task=True,
                **common,
            ),
            SimpleNamespace(
                id="flux3.multi-reference",
                public_task="image-to-image",
                mode="multi-reference",
                min_images=2,
                max_images=10,
                default_for_task=True,
                **common,
            ),
        ),
    )


PLANS = []


def _get_model_capabilities(model, base_model=None):
    if "flux-3-image-klein" not in str(model).lower():
        raise _TaskInferenceError(f"not a FLUX.3 model: {model}")
    return _rows(model)


def _resolve_generation_plan(model, task, image_count, **flags):
    PLANS.append({"model": model, "task": task, "image_count": image_count, **flags})
    if task == "image-to-image" and image_count == 1:
        return SimpleNamespace(capability_id="flux3.edit", supports_lora=_Engine.supports_lora)
    if task == "image-to-image" and 2 <= image_count <= 10:
        return SimpleNamespace(capability_id="flux3.multi-reference", supports_lora=_Engine.supports_lora)
    raise _TaskInferenceError(f"no {task} route for {image_count} images")


class Flux3Case(unittest.TestCase):
    def setUp(self):
        EVENTS.clear()
        PLANS.clear()
        Flux3Klein.fail_with = None
        _Engine.supports_lora = True
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.cache = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.tmp_root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        stack.enter_context(patch.dict("os.environ", {"HF_HUB_CACHE": str(self.cache)}, clear=True))
        stack.enter_context(patch.object(tempfile, "tempdir", str(self.tmp_root)))
        mflux = "abstractvision.backends.mflux"
        engine = (_ModelConfig, FileNotFoundError, None, None, None, None)
        stack.enter_context(patch(f"{mflux}._lazy_import_mflux", return_value=engine))
        stack.enter_context(patch(f"{mflux}._lazy_import_mflux_flux3", return_value=Flux3Klein))
        stack.enter_context(
            patch(
                f"{mflux}._lazy_import_mlx_gen_task_inference",
                return_value=(_get_model_capabilities, _resolve_generation_plan),
            )
        )
        stack.enter_context(
            patch(
                "abstractvision.backends.mlx_gen_routes._lazy_import_task_inference_error",
                return_value=_TaskInferenceError,
            )
        )
        stack.enter_context(
            patch(f"{mflux}._lazy_import_mlx_gen_memory_saver", return_value=MemorySaver)
        )
        stack.enter_context(patch(f"{mflux}._set_mlx_cache_limit", return_value=None))
        stack.enter_context(patch(f"{mflux}._apply_mlx_gen_default_cache_limit"))

    def folder(self, name):
        path = self.cache / "local" / name
        (path / "transformer").mkdir(parents=True, exist_ok=True)
        (path / "transformer" / "0.safetensors").write_bytes(b"x")
        return path

    def backend(self, model):
        from abstractvision.backends.mflux import MFluxBackendConfig, MFluxVisionBackend

        return MFluxVisionBackend(config=MFluxBackendConfig(model=str(model)))

    def distilled(self):
        return self.backend(self.folder("flux-3-image-klein"))

    def base(self):
        return self.backend(self.folder("flux-3-image-klein-base"))

    def inits(self):
        return [event for event in EVENTS if event[0] == "init"]

    def calls(self):
        return [event[2] for event in EVENTS if event[0] == "call"]

    def assert_refused(self, run, field):
        from abstractvision.errors import CapabilityNotSupportedError

        with self.assertRaises(CapabilityNotSupportedError) as caught:
            run()
        self.assertEqual(caught.exception.field, field)
        self.assertEqual(self.inits(), [])
        return caught.exception


class TestFlux3Identity(Flux3Case):
    def test_flux3_ids_names_and_folders_infer_their_own_checkpoint(self):
        from abstractvision.backends.mflux import _infer_base_model

        cache_path = "/Users/someone/.cache/huggingface/hub/models--{}/snapshots/0a1b2c"
        for value, expected in (
            (KLEIN, "flux3-image-klein"),
            (KLEIN_BASE, "flux3-image-klein-base"),
            ("unsloth/flux-3-image-klein", "flux3-image-klein"),
            ("unsloth/flux-3-image-klein-base", "flux3-image-klein-base"),
            ("AbstractFramework/flux-3-image-klein-8bit", "flux3-image-klein"),
            ("AbstractFramework/flux-3-image-klein-base-4bit", "flux3-image-klein-base"),
            (cache_path.format("black-forest-labs--flux-3-image-klein"), "flux3-image-klein"),
            (
                cache_path.format("black-forest-labs--flux-3-image-klein-base"),
                "flux3-image-klein-base",
            ),
            ("flux3-image-klein", "flux3-image-klein"),
            ("flux3-klein", "flux3-image-klein"),
            ("flux3-klein-base", "flux3-image-klein-base"),
            ("flux-3-image-klein-base", "flux3-image-klein-base"),
            ("/Users/someone/models/flux-3-image-klein-8bit", "flux3-image-klein"),
            ("/Users/someone/models/my_flux3_klein_base_finetune", "flux3-image-klein-base"),
            # A FLUX.3 name never reaches the "klein" names of FLUX.2.
            ("someone/flux-3-image-klein-4b", "flux3-image-klein"),
            ("someone/flux-3-image-klein-base-9b", "flux3-image-klein-base"),
        ):
            with self.subTest(value=value):
                self.assertEqual(_infer_base_model(value), expected)

    def test_flux2_klein_and_bonsai_ids_infer_what_they_inferred_before(self):
        from abstractvision.backends.mflux import _infer_base_model

        for value, expected in (
            ("black-forest-labs/FLUX.2-klein-4B", "flux2-klein-4b"),
            ("black-forest-labs/FLUX.2-klein-9B", "flux2-klein-9b"),
            ("black-forest-labs/FLUX.2-klein-base-4B", "flux2-klein-base-4b"),
            ("AbstractFramework/flux.2-klein-base-9b-8bit", "flux2-klein-base-9b"),
            ("AbstractFramework/flux.2-klein-4b-4bit", "flux2-klein-4b"),
            ("klein-9b", "flux2-klein-9b"),
            ("/Users/someone/models/my-klein-4b-finetune", "flux2-klein-4b"),
            ("someone/flux2-klein-base-9b-mirror", "flux2-klein-base-9b"),
            ("prism-ml/bonsai-image-binary-4B-mlx-1bit", "bonsai-image-binary"),
            ("prism-ml/bonsai-image-ternary-4B-mlx-2bit", "bonsai-image-ternary"),
            ("someone/my-bonsai-finetune", None),
        ):
            with self.subTest(value=value):
                self.assertEqual(_infer_base_model(value), expected)

    def test_a_configured_flux3_model_resolves_to_its_checkpoint(self):
        repos = {
            KLEIN: "flux3-image-klein",
            KLEIN_BASE: "flux3-image-klein-base",
            "unsloth/flux-3-image-klein": "flux3-image-klein",
        }
        for repo_id in repos:
            snap = snapshot(self.cache, repo_id)
            (snap / "modular_model_index.json").write_text("{}", encoding="utf-8")
        folder = self.folder("flux-3-image-klein-8bit")
        cases = {
            **repos,
            str(folder): "flux3-image-klein",
            "AbstractFramework/flux.2-klein-9b-8bit": "flux2-klein-9b",
        }
        snapshot(self.cache, "AbstractFramework/flux.2-klein-9b-8bit")
        for model, expected in cases.items():
            with self.subTest(model=model):
                _path, base_model = self.backend(model)._resolve_model()
                self.assertEqual(base_model, expected)


class TestFlux3Packages(Flux3Case):
    PACKAGES = {
        "AbstractFramework/flux-3-image-klein-8bit": 8,
        "AbstractFramework/flux-3-image-klein-4bit": 4,
        "AbstractFramework/flux-3-image-klein-bf16": 16,
    }

    def setUp(self):
        super().setUp()
        for module in ("abstractvision.model_cache", "abstractvision.backends.mflux"):
            patcher = patch(f"{module}.framework_hf_cache_roots", return_value=[])
            patcher.start()
            self.addCleanup(patcher.stop)

    def assert_refused_after(self, run, field):
        from abstractvision.errors import CapabilityNotSupportedError

        with self.assertRaises(CapabilityNotSupportedError) as caught:
            run()
        self.assertEqual(caught.exception.field, field)
        return caught.exception

    def test_each_package_resolves_by_id_and_tail_to_its_snapshot_as_a_prepared_package(self):
        snapshots = {repo_id: snapshot(self.cache, repo_id) for repo_id in self.PACKAGES}
        for repo_id, bits in self.PACKAGES.items():
            for model in (repo_id, repo_id.rsplit("/", 1)[-1]):
                with self.subTest(model=model):
                    resolution = self.backend(model)._resolve()
                    self.assertEqual(
                        (
                            resolution.model_path,
                            resolution.base_model,
                            resolution.stored_bits,
                            resolution.prepared,
                        ),
                        (str(snapshots[repo_id]), "flux3-image-klein", bits, True),
                    )

    def test_a_package_runs_its_stored_weights_without_a_load_time_quantize(self):
        from abstractvision.types import ImageGenerationRequest

        package = "AbstractFramework/flux-3-image-klein-4bit"
        snap = snapshot(self.cache, package)
        backend = self.backend(package)
        asset = backend.generate_image(ImageGenerationRequest(prompt="a red kite over a dune", seed=7))
        (init,) = self.inits()
        self.assertEqual(init[1], "Flux3Klein")
        self.assertEqual(init[2]["model_path"], str(snap))
        self.assertIsNone(init[2].get("quantize"))
        self.assertEqual(asset.metadata["quantization_bits"], 4)
        refusal = self.assert_refused_after(
            lambda: backend.generate_image(
                ImageGenerationRequest(prompt="a red kite over a dune", seed=7, quantize=8)
            ),
            "quantize",
        )
        self.assertIn("prepared MLX-Gen package", str(refusal))

    def test_a_package_that_is_not_cached_names_its_download(self):
        from abstractvision.errors import OptionalDependencyMissingError

        for repo_id in self.PACKAGES:
            with self.subTest(repo_id=repo_id):
                with self.assertRaisesRegex(
                    OptionalDependencyMissingError, f"abstractvision download {repo_id}"
                ):
                    self.backend(repo_id)._resolve()

    def test_the_key_asks_for_a_package_by_id(self):
        from abstractvision.errors import OptionalDependencyMissingError

        for repo_id in self.PACKAGES:
            snapshot(self.cache, repo_id)
        with self.assertRaises(OptionalDependencyMissingError) as refusal:
            self.backend("flux3-image-klein")._resolve()
        self.assertEqual(
            str(refusal.exception),
            "MLX-Gen model selector 'flux3-image-klein' is ambiguous because it maps to multiple "
            "prepared AbstractFramework packages. Use an exact model id: "
            "AbstractFramework/flux-3-image-klein-4bit, AbstractFramework/flux-3-image-klein-8bit, "
            "AbstractFramework/flux-3-image-klein-bf16.",
        )


class TestFlux3ModelTable(unittest.TestCase):
    def test_both_checkpoints_read_their_numbers_from_flux3_defaults(self):
        from abstractvision.backends.flux3_defaults import Flux3Defaults
        from abstractvision.backends.mflux import (
            _MFLUX_BASE_MODEL_FALLBACK_TASKS,
            _MFLUX_BASE_MODEL_REGISTRY_IDS,
            _MFLUX_MODELS,
            _MFLUX_RUNTIME_ALLOWED_TASKS,
        )

        for checkpoint, config_method in (
            (Flux3Defaults.KLEIN, "flux3_image_klein"),
            (Flux3Defaults.KLEIN_BASE, "flux3_image_klein_base"),
        ):
            with self.subTest(key=checkpoint.key):
                model_def = _MFLUX_MODELS[checkpoint.key]
                self.assertEqual(model_def.family, "flux3")
                self.assertEqual(model_def.config_method, config_method)
                self.assertEqual(model_def.default_steps, checkpoint.steps)
                self.assertEqual(model_def.default_guidance, checkpoint.guidance)
                self.assertEqual(_MFLUX_BASE_MODEL_REGISTRY_IDS[checkpoint.key], checkpoint.repo_id)
                self.assertEqual(
                    _MFLUX_BASE_MODEL_FALLBACK_TASKS[checkpoint.key],
                    ("image_to_image", "text_to_image"),
                )
                self.assertEqual(
                    _MFLUX_RUNTIME_ALLOWED_TASKS[checkpoint.key],
                    ("image_to_image", "text_to_image"),
                )
        self.assertEqual(
            (
                _MFLUX_MODELS["flux3-image-klein"].default_steps,
                _MFLUX_MODELS["flux3-image-klein-base"].default_steps,
            ),
            (16, 50),
        )
        distilled, base = (
            _MFLUX_MODELS["flux3-image-klein"],
            _MFLUX_MODELS["flux3-image-klein-base"],
        )
        self.assertEqual(
            (distilled.supports_negative_prompt, distilled.supports_guidance_override),
            (False, False),
        )
        self.assertEqual(
            (base.supports_negative_prompt, base.supports_guidance_override), (True, True)
        )

    def test_published_parameters_say_what_each_checkpoint_takes(self):
        from abstractvision.backends.mflux import _MFLUX_MODELS, _mflux_parameter_metadata

        distilled = _mflux_parameter_metadata(_MFLUX_MODELS["flux3-image-klein"])
        self.assertEqual(distilled["parameter_defaults"]["steps"], 16)
        self.assertNotIn("guidance_scale", distilled["parameter_defaults"])
        self.assertEqual(distilled["parameter_constraints"]["steps"], {"min": 2})
        self.assertEqual(distilled["parameter_constraints"]["guidance_scale"], {"supported": False})
        self.assertEqual(
            distilled["parameter_constraints"]["negative_prompt"], {"supported": False}
        )
        self.assertEqual(
            distilled["parameter_constraints"]["memory_mode"], {"enum": ["default", "low"]}
        )

        base = _mflux_parameter_metadata(_MFLUX_MODELS["flux3-image-klein-base"])
        self.assertEqual(base["parameter_defaults"]["steps"], 50)
        self.assertEqual(base["parameter_defaults"]["guidance_scale"], 3.5)
        self.assertEqual(base["parameter_constraints"]["steps"], {"min": 2})
        self.assertEqual(base["parameter_constraints"]["guidance_scale"], {"min": 1.0})
        self.assertNotIn("negative_prompt", base["parameter_constraints"])
        self.assertNotIn("width", base["parameter_constraints"])

    def test_published_sizes_follow_the_rows_grid(self):
        from abstractvision.backends.mflux import _MFLUX_MODELS, _mflux_parameter_metadata

        rows = {"text_to_image": [{"id": "flux3.text", "default_for_task": True, "dimension_multiple": 16}]}
        published = _mflux_parameter_metadata(
            _MFLUX_MODELS["flux3-image-klein"], route_capabilities=rows
        )
        self.assertEqual(published["parameter_constraints"]["width"], {"multiple_of": 16})
        self.assertEqual(published["parameter_constraints"]["height"], {"multiple_of": 16})

    def test_the_routes_run_both_edit_rows_on_the_one_instance(self):
        from abstractvision.backends import mlx_gen_routes

        self.assertIn("flux3", mlx_gen_routes.PLANNED_IMAGE_TO_IMAGE_FAMILIES)
        for capability_id in ("flux3.edit", "flux3.multi-reference"):
            route = mlx_gen_routes.IMAGE_ROUTES[capability_id]
            self.assertEqual(
                (route.variant, route.call, route.keeps_request_guidance), ("default", "edit", True)
            )

    def test_pins(self):
        from abstractvision.backends import mflux, wan_vae_tiling

        self.assertEqual(
            (mflux.MLX_GEN_VERSION_FLOOR, mflux.MLX_GEN_VERSION_CEILING), ("0.41.0", "0.42.0")
        )
        self.assertIn("``mlx-gen>=0.41.0,<0.42.0``", wan_vae_tiling.__doc__)


class TestFlux3TextToImage(Flux3Case):
    def test_distilled_runs_its_steps_and_sends_no_guidance(self):
        from abstractvision.types import ImageGenerationRequest

        asset = self.distilled().generate_image(
            ImageGenerationRequest(prompt="a red kite over a dune", seed=7)
        )
        (init,) = self.inits()
        self.assertEqual(init[1], "Flux3Klein")
        self.assertEqual(init[2]["model_config"], "config:black-forest-labs/flux-3-image-klein")
        self.assertNotIn("lora_paths", init[2])
        (kwargs,) = self.calls()
        self.assertEqual(
            kwargs,
            {
                "seed": 7,
                "prompt": "a red kite over a dune",
                "num_inference_steps": 16,
                "height": 1024,
                "width": 1024,
            },
        )
        self.assertEqual(asset.metadata["base_model"], "flux3-image-klein")

    def test_distilled_takes_guidance_unset_or_one_and_refuses_any_other(self):
        from abstractvision.types import ImageGenerationRequest

        backend = self.distilled()
        error = self.assert_refused(
            lambda: backend.generate_image(
                ImageGenerationRequest(prompt="a kite", guidance_scale=4.0)
            ),
            "guidance_scale",
        )
        self.assertEqual(error.supported, ())
        backend.generate_image(ImageGenerationRequest(prompt="a kite", guidance_scale=1.0, steps=1))
        (kwargs,) = self.calls()
        self.assertNotIn("guidance", kwargs)
        # The scheduler's floor.
        self.assertEqual(kwargs["num_inference_steps"], 2)

    def test_base_sends_the_requested_guidance_or_its_default_and_its_negative_prompt(self):
        from abstractvision.types import ImageGenerationRequest

        backend = self.base()
        backend.generate_image(
            ImageGenerationRequest(prompt="a kite", negative_prompt="blur", width=512, height=768)
        )
        backend.generate_image(ImageGenerationRequest(prompt="a kite", guidance_scale=2.0))
        backend.generate_image(ImageGenerationRequest(prompt="a kite", guidance_scale=1.0))
        first, second, third = self.calls()
        self.assertEqual(first["num_inference_steps"], 50)
        self.assertEqual(first["guidance"], 3.5)
        self.assertEqual(first["negative_prompt"], "blur")
        self.assertEqual((first["width"], first["height"]), (512, 768))
        self.assertEqual(second["guidance"], 2.0)
        self.assertEqual(third["guidance"], 1.0)
        self.assertEqual(
            self.inits()[0][2]["model_config"], "config:black-forest-labs/flux-3-image-klein-base"
        )

    def test_a_warm_up_runs_a_small_square_on_the_rows_grid(self):
        backend = self.distilled()
        self.assertEqual(backend._warmup_canvas("text_to_image"), (256, 256))
        self.assertEqual(backend._warmup_canvas("image_to_image"), (256, 256))


class TestFlux3Adapters(Flux3Case):
    """mlx-gen's rows decide: adapters reach the Flux3Klein constructor as lora_paths and lora_scales,
    exactly as for the other families, where the rows take them, and are refused where they take none."""

    def runs(self, adapters):
        from abstractvision.types import ImageEditRequest, ImageGenerationRequest

        return (
            ("text_to_image", lambda b: b.generate_image(ImageGenerationRequest(prompt="a kite", lora_adapters=adapters))),
            (
                "image_to_image",
                lambda b: b.edit_image(ImageEditRequest(prompt="a kite", image=SOURCE, lora_adapters=adapters)),
            ),
            (
                "multi_reference",
                lambda b: b.edit_image(
                    ImageEditRequest(
                        prompt="a kite", image=SOURCE, reference_images=[png(32, 32)], lora_adapters=adapters
                    )
                ),
            ),
        )

    def test_adapters_reach_the_constructor_on_every_route_of_both_checkpoints(self):
        from abstractvision.types import LoRAAdapterSpec

        second = "/Users/someone/adapters/outpaint.safetensors"
        adapters = (LoRAAdapterSpec(source=ADAPTER, scale=0.8), LoRAAdapterSpec(source=second))
        for name, run in self.runs(adapters):
            for checkpoint, backend in (("distilled", self.distilled()), ("base", self.base())):
                with self.subTest(task=name, checkpoint=checkpoint):
                    EVENTS.clear()
                    run(backend)
                    (init,) = self.inits()
                    self.assertEqual(init[1], "Flux3Klein")
                    self.assertEqual(
                        set(init[2]), {"model_config", "model_path", "lora_paths", "lora_scales"}
                    )
                    self.assertEqual((init[2]["lora_paths"], init[2]["lora_scales"]), ([ADAPTER, second], [0.8, 1.0]))
                    self.assertEqual(len(self.calls()), 1)

    def test_the_constructor_arguments_match_the_sibling_families(self):
        from abstractvision.types import LoRAAdapterSpec

        # A target role is a Wan option: it is dropped here as for FLUX.2, Qwen and the others.
        adapters = (LoRAAdapterSpec(source=ADAPTER, scale=0.5, target_role="transformer"),)
        backend = self.distilled()
        expected = backend._mlx_gen_lora_init_kwargs(adapters)
        expected.pop("lora_target_roles")
        dict(self.runs(adapters))["text_to_image"](backend)
        (init,) = self.inits()
        self.assertEqual({key: init[2][key] for key in expected}, expected)
        self.assertNotIn("lora_target_roles", init[2])

    def test_a_new_adapter_set_builds_a_new_instance_and_the_same_set_keeps_it(self):
        from abstractvision.types import ImageGenerationRequest, LoRAAdapterSpec

        backend = self.base()
        first = (LoRAAdapterSpec(source=ADAPTER, scale=0.8),)
        backend.generate_image(ImageGenerationRequest(prompt="a kite", lora_adapters=first))
        backend.generate_image(ImageGenerationRequest(prompt="a kite", lora_adapters=first))
        backend.generate_image(
            ImageGenerationRequest(prompt="a kite", lora_adapters=(LoRAAdapterSpec(source=ADAPTER, scale=0.4),))
        )
        backend.generate_image(ImageGenerationRequest(prompt="a kite"))
        self.assertEqual(
            [(init[2].get("lora_paths"), init[2].get("lora_scales")) for init in self.inits()],
            [([ADAPTER], [0.8]), ([ADAPTER], [0.4]), (None, None)],
        )

    def test_configured_adapters_reach_the_constructor(self):
        from abstractvision.backends.mflux import MFluxBackendConfig, MFluxVisionBackend
        from abstractvision.types import ImageGenerationRequest

        backend = MFluxVisionBackend(
            config=MFluxBackendConfig(
                model=str(self.folder("flux-3-image-klein")), lora_paths=(ADAPTER,), lora_scales=(0.6,)
            )
        )
        backend.generate_image(ImageGenerationRequest(prompt="a kite"))
        (init,) = self.inits()
        self.assertEqual((init[2]["lora_paths"], init[2]["lora_scales"]), ([ADAPTER], [0.6]))

    def test_rows_that_take_no_adapters_refuse_them_before_anything_loads(self):
        from abstractvision.types import LoRAAdapterSpec

        _Engine.supports_lora = False
        for name, run in self.runs((LoRAAdapterSpec(source=ADAPTER),)):
            for backend in (self.distilled(), self.base()):
                with self.subTest(task=name):
                    error = self.assert_refused(lambda run=run, backend=backend: run(backend), "lora_adapters")
                    self.assertRegex(str(error), r"^MLX-Gen's flux3\.[a-z-]+ route takes no LoRA adapters for ")
                    self.assertEqual(error.supported, ())
                    self.assertFalse(backend.has_loaded_model())

    def test_requests_without_adapters_run_where_the_rows_take_none(self):
        from abstractvision.types import ImageGenerationRequest

        _Engine.supports_lora = False
        self.distilled().generate_image(ImageGenerationRequest(prompt="a kite"))
        (init,) = self.inits()
        self.assertNotIn("lora_paths", init[2])


class TestFlux3Edits(Flux3Case):
    def test_one_instance_serves_text_to_image_and_edits(self):
        from abstractvision.types import ImageEditRequest, ImageGenerationRequest

        backend = self.distilled()
        backend.generate_image(ImageGenerationRequest(prompt="a kite"))
        backend.edit_image(
            ImageEditRequest(prompt="make it blue", image=SOURCE, guidance_scale=1.0)
        )
        self.assertEqual([init[1] for init in self.inits()], ["Flux3Klein"])
        _text, edit = self.calls()
        self.assertEqual(len(edit["image_paths"]), 1)
        # No size: the engine follows the picture's canvas and crops back to it.
        self.assertNotIn("width", edit)
        self.assertNotIn("height", edit)
        self.assertNotIn("guidance", edit)
        self.assertEqual(edit["num_inference_steps"], 16)
        self.assertEqual(PLANS[-1]["image_count"], 1)

    def test_an_edit_passes_the_size_only_when_the_request_sets_one(self):
        from abstractvision.types import ImageEditRequest

        self.base().edit_image(
            ImageEditRequest(
                prompt="make it blue",
                image=SOURCE,
                guidance_scale=4.5,
                negative_prompt="blur",
                extra={"width": 512, "height": 384},
            )
        )
        (kwargs,) = self.calls()
        self.assertEqual((kwargs["width"], kwargs["height"]), (512, 384))
        self.assertEqual(kwargs["guidance"], 4.5)
        self.assertEqual(kwargs["negative_prompt"], "blur")
        self.assertEqual(kwargs["num_inference_steps"], 50)

    def test_several_references_run_the_multi_reference_row(self):
        from abstractvision.types import ImageEditRequest

        references = [png(32, 32, (index * 20, 0, 0)) for index in range(3)]
        asset = self.distilled().edit_image(
            ImageEditRequest(
                prompt="the three in one room", image=SOURCE, reference_images=references
            )
        )
        (kwargs,) = self.calls()
        self.assertEqual(len(kwargs["image_paths"]), 4)
        self.assertEqual(PLANS[-1]["image_count"], 4)
        self.assertEqual(asset.metadata["edit_mode"], "multi_reference")
        self.assertEqual(asset.metadata["reference_image_count"], 4)

    def test_more_than_ten_pictures_are_refused(self):
        from abstractvision.types import ImageEditRequest

        references = [png(16, 16)] * 10
        backend = self.distilled()
        self.assert_refused(
            lambda: backend.edit_image(
                ImageEditRequest(prompt="x", image=SOURCE, reference_images=references)
            ),
            "reference_images",
        )

    def test_options_no_row_applies_are_refused_by_name(self):
        from abstractvision.types import ImageEditRequest

        backend = self.distilled()
        self.assertIn("reference_images", backend.supported_request_options("image_to_image"))
        for name, value in (
            ("mask", png(64, 48)),
            ("image_strength", 0.5),
            ("outpaint_padding", "0,64,0,64"),
        ):
            with self.subTest(option=name):
                request = ImageEditRequest(prompt="x", image=SOURCE, **{name: value})
                self.assert_refused(lambda request=request: backend.edit_image(request), name)

    def test_distilled_edit_refuses_guidance(self):
        from abstractvision.types import ImageEditRequest

        backend = self.distilled()
        self.assert_refused(
            lambda: backend.edit_image(
                ImageEditRequest(prompt="x", image=SOURCE, guidance_scale=3.0)
            ),
            "guidance_scale",
        )


class TestFlux3RefusalsBeforeTheLoad(Flux3Case):
    """What Flux3Klein would refuse after building the model is refused while the request is normalized."""

    def test_distilled_refuses_a_negative_prompt_by_name(self):
        from abstractvision.types import ImageEditRequest, ImageGenerationRequest

        backend = self.distilled()
        for run in (
            lambda: backend.generate_image(ImageGenerationRequest(prompt="a kite", negative_prompt="blur")),
            lambda: backend.edit_image(
                ImageEditRequest(prompt="x", image=SOURCE, negative_prompt="blur")
            ),
        ):
            error = self.assert_refused(run, "negative_prompt")
            self.assertEqual(error.supported, ())

    def test_sizes_off_the_rows_grid_are_refused_by_name(self):
        from abstractvision.types import ImageEditRequest, ImageGenerationRequest

        backend = self.distilled()
        for request, field in (
            (ImageGenerationRequest(prompt="a kite", width=1000, height=512), "width"),
            (ImageGenerationRequest(prompt="a kite", width=512, height=520), "height"),
            (ImageGenerationRequest(prompt="a kite", width=0, height=512), "width"),
        ):
            with self.subTest(width=request.width, height=request.height):
                self.assert_refused(lambda request=request: backend.generate_image(request), field)
        for extra, field in (({"width": 1000}, "width"), ({"width": 512, "height": 500}, "height")):
            with self.subTest(edit=extra):
                request = ImageEditRequest(prompt="x", image=SOURCE, extra=extra)
                self.assert_refused(lambda request=request: backend.edit_image(request), field)
        # Several pictures: the canvas is not cropped back to the first one, so its size is no exception.
        request = ImageEditRequest(
            prompt="x", image=png(100, 75), reference_images=[SOURCE], extra={"width": 100, "height": 75}
        )
        self.assert_refused(lambda: backend.edit_image(request), "width")

    def test_an_edit_at_its_one_pictures_own_size_reaches_the_engine(self):
        from abstractvision.types import ImageEditRequest

        self.distilled().edit_image(
            ImageEditRequest(prompt="x", image=png(100, 75), extra={"width": 100, "height": 75})
        )
        (kwargs,) = self.calls()
        self.assertEqual((kwargs["width"], kwargs["height"]), (100, 75))

    def test_an_edit_at_its_pictures_displayed_size_counts_its_exif_orientation(self):
        from io import BytesIO

        from PIL import Image

        from abstractvision.types import ImageEditRequest

        exif = Image.Exif()
        exif[0x0112] = 6  # stored 100x75, displayed turned a quarter: 75x100
        buf = BytesIO()
        Image.new("RGB", (100, 75)).save(buf, format="JPEG", exif=exif.tobytes())
        backend = self.distilled()
        stored = ImageEditRequest(prompt="x", image=buf.getvalue(), extra={"width": 100, "height": 75})
        self.assert_refused(lambda: backend.edit_image(stored), "width")
        backend.edit_image(
            ImageEditRequest(prompt="x", image=buf.getvalue(), extra={"width": 75, "height": 100})
        )
        (kwargs,) = self.calls()
        self.assertEqual((kwargs["width"], kwargs["height"]), (75, 100))

    def test_a_scheduler_is_refused_because_the_class_takes_none(self):
        from abstractvision.types import ImageEditRequest, ImageGenerationRequest

        for backend in (self.distilled(), self.base()):
            for run in (
                lambda b=backend: b.generate_image(
                    ImageGenerationRequest(prompt="a kite", extra={"scheduler": "linear"})
                ),
                lambda b=backend: b.edit_image(
                    ImageEditRequest(prompt="x", image=SOURCE, extra={"scheduler": "linear"})
                ),
            ):
                error = self.assert_refused(run, "scheduler")
                self.assertEqual(error.supported, ())

    def test_base_refuses_guidance_below_one(self):
        from abstractvision.types import ImageEditRequest, ImageGenerationRequest

        backend = self.base()
        for run in (
            lambda: backend.generate_image(ImageGenerationRequest(prompt="a kite", guidance_scale=0.5)),
            lambda: backend.edit_image(
                ImageEditRequest(prompt="x", image=SOURCE, guidance_scale=0.0)
            ),
        ):
            self.assert_refused(run, "guidance_scale")
        backend.edit_image(ImageEditRequest(prompt="x", image=SOURCE, guidance_scale=1.0))
        (kwargs,) = self.calls()
        self.assertEqual(kwargs["guidance"], 1.0)


if __name__ == "__main__":
    unittest.main()
