"""FLUX.3 Image Klein in the catalog: the two entries and their parameters, the download presets of the two
engines on one official repository and of the distilled checkpoint's AbstractFramework MLX-Gen packages, the
snapshot marker of a modular pipeline, and the CLI catalog views.

No network and no weights: the Hub listing is the repository's real file names, served by a stand-in."""

from __future__ import annotations

import contextlib
import fnmatch
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from abstractvision import model_downloads as md  # noqa: E402

KLEIN = "black-forest-labs/flux-3-image-klein"
KLEIN_BASE = "black-forest-labs/flux-3-image-klein-base"
LICENSE_ID = "flux-kommunity-license"
LICENSE_NAME = "FLUX Kommunity License v1.0"
PACKAGE_8BIT = "AbstractFramework/flux-3-image-klein-8bit"
PACKAGE_4BIT = "AbstractFramework/flux-3-image-klein-4bit"
PACKAGE_BF16 = "AbstractFramework/flux-3-image-klein-bf16"
# The distilled checkpoint's packages and their stored widths; the base checkpoint lists none.
PACKAGES = {PACKAGE_8BIT: 8, PACKAGE_4BIT: 4, PACKAGE_BF16: 16}

# black-forest-labs/flux-3-image-klein as the Hub lists it: BFL's single-file layout at the root and in variants/,
# the Diffusers component folders beside it.
KLEIN_HUB_FILES = (
    ".gitattributes",
    "LICENSE.md",
    "NOTICE.md",
    "README.md",
    "ae.safetensors",
    "assets/1_figurine.png",
    "assets/2_coffee.png",
    "assets/balloons.png",
    "config.json",
    "launch-gallery.jpg",
    "manifest.json",
    "model.safetensors",
    "modular_model_index.json",
    "teaser.jpg",
    "text_encoder/LICENSE",
    "text_encoder/README.md",
    "text_encoder/chat_template.json",
    "text_encoder/config.json",
    "text_encoder/generation_config.json",
    "text_encoder/merges.txt",
    "text_encoder/model-00001-of-00002.safetensors",
    "text_encoder/model-00002-of-00002.safetensors",
    "text_encoder/model.safetensors.index.json",
    "text_encoder/preprocessor_config.json",
    "text_encoder/tokenizer.json",
    "text_encoder/tokenizer_config.json",
    "text_encoder/video_preprocessor_config.json",
    "text_encoder/vocab.json",
    "transformer/config.json",
    "transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
    "transformer/diffusion_pytorch_model-00002-of-00002.safetensors",
    "transformer/diffusion_pytorch_model.safetensors.index.json",
    "vae/config.json",
    "vae/diffusion_pytorch_model.safetensors",
    "variants/fp8r/config.json",
    "variants/fp8r/hf_quant_config.json",
    "variants/fp8r/manifest.json",
    "variants/fp8r/model.safetensors",
    "variants/nvfp4/config.json",
    "variants/nvfp4/hf_quant_config.json",
    "variants/nvfp4/manifest.json",
    "variants/nvfp4/model.safetensors",
)
# What the torch pipeline reads: the three component folders, the modular index and the licence files.
TORCH_FILES = sorted(
    [
        "LICENSE.md",
        "NOTICE.md",
        "README.md",
        "modular_model_index.json",
        *[
            name
            for name in KLEIN_HUB_FILES
            if name.split("/", 1)[0] in {"text_encoder", "transformer", "vae"}
        ],
    ]
)
NEVER_FETCHED = (
    "model.safetensors",
    "ae.safetensors",
    "variants/fp8r/model.safetensors",
    "variants/nvfp4/model.safetensors",
)

try:
    import huggingface_hub  # noqa: F401

    _HUB = True
except ImportError:
    _HUB = False


def _selected(files, patterns):
    # huggingface_hub selects files with fnmatch, where `*` also crosses `/`.
    return sorted(name for name in files if any(fnmatch.fnmatch(name, str(p)) for p in patterns))


def _profile(name):
    return patch("abstractvision.model_downloads.local_model_profile", return_value=name)


def _preset(repo_id, engine):
    target = {"mlx-gen": "mlx", "diffusers": "diffusers"}[engine]
    preset = md.catalog_download_preset(repo_id, target=target, engine=engine)
    assert preset is not None, (repo_id, engine)
    return preset


class TestFlux3CatalogEntries(unittest.TestCase):
    def test_the_shipped_catalog_passes_the_validator(self):
        from abstractvision.model_capabilities import (
            VisionModelCapabilitiesRegistry,
            validate_capabilities_json,
        )

        path = (
            REPO_ROOT
            / "src"
            / "abstractvision"
            / VisionModelCapabilitiesRegistry.DEFAULT_ASSET_PATH
        )
        validate_capabilities_json(json.loads(path.read_text(encoding="utf-8")))

    def test_both_checkpoints_carry_the_kommunity_licence_and_gated_rows_on_the_official_repository(
        self,
    ):
        from abstractvision import VisionModelCapabilitiesRegistry

        reg = VisionModelCapabilitiesRegistry()
        for model_id, key, packages in (
            (KLEIN, "flux3-image-klein", PACKAGES),
            (KLEIN_BASE, "flux3-image-klein-base", {}),
        ):
            with self.subTest(model_id=model_id):
                spec = reg.get(model_id)
                self.assertEqual(spec.provider, "huggingface")
                self.assertEqual(spec.license, LICENSE_ID)
                self.assertEqual(spec.license_name, LICENSE_NAME)
                self.assertIn("US$5M", spec.notes)
                self.assertIn("filter content or review outputs", spec.notes)
                rows = sorted(
                    (d.engine, d.target, d.bits, d.repo_id, d.key, d.source, d.gated)
                    for d in spec.downloads
                )
                self.assertEqual(
                    rows,
                    sorted(
                        [
                            ("diffusers", "diffusers", 16, model_id, key, "official", True),
                            ("mlx-gen", "mlx", 16, model_id, key, "official", True),
                            *(
                                ("mlx-gen", "mlx", bits, repo_id, key, "abstractframework-mlx-gen", True)
                                for repo_id, bits in packages.items()
                            ),
                        ]
                    ),
                )
                self.assertEqual(sorted(spec.tasks), ["image_to_image", "text_to_image"])
                self.assertTrue(all(task.requires is None for task in spec.tasks.values()))
                # The download key resolves to its own checkpoint, never to the other one.
                self.assertEqual(reg.get(key).model_id, model_id)

    def test_the_distilled_packages_recommend_the_8bit_one_and_name_what_the_4bit_one_holds(self):
        from abstractvision import VisionModelCapabilitiesRegistry

        spec = VisionModelCapabilitiesRegistry().get(KLEIN)
        rows = {d.repo_id: d for d in spec.downloads if d.source == "abstractframework-mlx-gen"}
        self.assertEqual(sorted(rows), sorted(PACKAGES))
        for repo_id, row in rows.items():
            with self.subTest(repo_id=repo_id):
                self.assertEqual(bool(row.recommended), repo_id == PACKAGE_8BIT)
                self.assertFalse(row.explicit_download)
                widths = "bfloat16 throughout" if repo_id == PACKAGE_BF16 else "bfloat16 autoencoder"
                self.assertIn(widths, row.notes)
        self.assertIn("not a uniform 4-bit", rows[PACKAGE_4BIT].notes)
        self.assertIn("6-bit transformer, 4-bit text encoder", rows[PACKAGE_4BIT].notes)
        # The entry says which package `download` picks and how to name another.
        for name in ("abstractvision download flux3-image-klein", *PACKAGES):
            self.assertIn(name, spec.notes)

    def test_distilled_takes_no_guidance_and_no_negative_prompt(self):
        from abstractvision import VisionModelCapabilitiesRegistry

        spec = VisionModelCapabilitiesRegistry().get(KLEIN)
        for task_name, task in spec.tasks.items():
            with self.subTest(task=task_name):
                params = task.params
                self.assertEqual(params["steps"], {"required": False, "default": 16, "min": 2})
                self.assertEqual(params["guidance_scale"], {"required": False, "supported": False})
                self.assertEqual(params["negative_prompt"], {"required": False, "supported": False})

    def test_base_takes_guidance_three_and_a_half_and_a_negative_prompt(self):
        from abstractvision import VisionModelCapabilitiesRegistry

        spec = VisionModelCapabilitiesRegistry().get(KLEIN_BASE)
        for task_name, task in spec.tasks.items():
            with self.subTest(task=task_name):
                params = task.params
                self.assertEqual(params["steps"], {"required": False, "default": 50, "min": 2})
                self.assertEqual(params["guidance_scale"], {"required": False, "default": 3.5})
                self.assertEqual(params["negative_prompt"], {"required": False})

    def test_canvas_and_reference_parameters(self):
        from abstractvision import VisionModelCapabilitiesRegistry

        reg = VisionModelCapabilitiesRegistry()
        for model_id in (KLEIN, KLEIN_BASE):
            with self.subTest(model_id=model_id):
                spec = reg.get(model_id)
                t2i = spec.tasks["text_to_image"]
                self.assertEqual((t2i.inputs, t2i.outputs), (["text"], ["image"]))
                for side in ("width", "height"):
                    self.assertEqual(
                        t2i.params[side], {"required": False, "default": 1024, "multiple_of": 16}
                    )
                i2i = spec.tasks["image_to_image"]
                self.assertEqual((sorted(i2i.inputs), i2i.outputs), (["image", "text"], ["image"]))
                self.assertTrue(i2i.params["image"]["required"])
                self.assertIn(
                    "up to 9, 10 images in all", i2i.params["reference_images"]["description"]
                )
                for side in ("width", "height"):
                    # Unset, the canvas follows the first image.
                    self.assertNotIn("default", i2i.params[side])
                    self.assertEqual(i2i.params[side]["multiple_of"], 16)
                for absent in (
                    "mask",
                    "image_strength",
                    "outpaint_padding",
                    "outpaint_fill",
                    "outpaint_fill_color",
                    "reframe_padding",
                ):
                    self.assertNotIn(absent, i2i.params)

    def test_catalog_states_the_defaults_of_the_torch_and_mlx_gen_routes(self):
        try:
            from abstractvision.backends.flux3_defaults import Flux3Defaults
        except ImportError:
            self.skipTest("abstractvision.backends.flux3_defaults is not available")
        from abstractvision import VisionModelCapabilitiesRegistry

        reg = VisionModelCapabilitiesRegistry()
        for checkpoint in (Flux3Defaults.KLEIN, Flux3Defaults.KLEIN_BASE):
            with self.subTest(key=checkpoint.key):
                spec = reg.get(checkpoint.repo_id)
                self.assertEqual({d.key for d in spec.downloads}, {checkpoint.key})
                for task in spec.tasks.values():
                    self.assertEqual(task.params["steps"]["default"], checkpoint.steps)
                    guidance = task.params["guidance_scale"]
                    if checkpoint.guidance is None:
                        self.assertIs(guidance.get("supported"), False)
                    else:
                        self.assertEqual(guidance.get("default"), checkpoint.guidance)


class TestFlux3DownloadPresets(unittest.TestCase):
    def test_each_repository_has_one_preset_per_engine(self):
        for repo_id in (KLEIN, KLEIN_BASE):
            with self.subTest(repo_id=repo_id):
                presets = [p for p in md._all_presets() if p.repo_id == repo_id]
                self.assertEqual(
                    sorted((p.engine, p.target) for p in presets),
                    [("diffusers", "diffusers"), ("mlx-gen", "mlx")],
                )
                for preset in presets:
                    self.assertTrue(preset.gated)
                    self.assertEqual(preset.license_name, LICENSE_NAME)
                    self.assertEqual(preset.quantization_bits, 16)

    def test_each_package_has_one_mlx_gen_preset_made_from_the_distilled_checkpoint(self):
        for repo_id, bits in PACKAGES.items():
            with self.subTest(repo_id=repo_id):
                (preset,) = [p for p in md._all_presets() if p.repo_id == repo_id]
                self.assertEqual(
                    (preset.key, preset.engine, preset.target, preset.quantization_bits, preset.source),
                    ("flux3-image-klein", "mlx-gen", "mlx", bits, "abstractframework-mlx-gen"),
                )
                self.assertEqual(preset.upstream_repo_id, KLEIN)
                self.assertEqual((preset.gated, preset.license_name), (True, LICENSE_NAME))
                self.assertEqual(preset.recommended, repo_id == PACKAGE_8BIT)
                self.assertFalse(preset.explicit_download)
                self.assertEqual(preset.allow_patterns, md._COMMON_MLX_PATTERNS)
                self.assertEqual(preset.to_dict()["aliases"], [repo_id, repo_id.rsplit("/", 1)[-1]])

    def test_torch_preset_fetches_the_component_folders_and_never_the_single_file_weights(self):
        preset = _preset(KLEIN, "diffusers")
        self.assertEqual(
            preset.allow_patterns,
            (
                "modular_model_index.json",
                "transformer/*",
                "vae/*",
                "text_encoder/*",
                "LICENSE*",
                "NOTICE*",
                "*.md",
            ),
        )
        self.assertEqual(_preset(KLEIN_BASE, "diffusers").allow_patterns, preset.allow_patterns)
        allow, ignore = md.preset_download_patterns(preset)
        self.assertIsNone(ignore)
        selected = _selected(KLEIN_HUB_FILES, allow)
        self.assertEqual(selected, TORCH_FILES)
        for name in NEVER_FETCHED:
            self.assertNotIn(name, selected)
        # No classic model_index.json is selected, so the Diffusers trim that reads one never runs.
        self.assertNotIn("model_index.json", selected)

    def test_mlx_gen_preset_fetches_no_single_file_weights(self):
        preset = _preset(KLEIN, "mlx-gen")
        self.assertEqual(preset.allow_patterns, md._COMMON_MLX_PATTERNS)
        selected = _selected(KLEIN_HUB_FILES, preset.allow_patterns)
        for name in NEVER_FETCHED:
            self.assertNotIn(name, selected)
        for name in TORCH_FILES:
            self.assertIn(name, selected)

    @unittest.skipUnless(_HUB, "huggingface_hub is not installed")
    def test_torch_download_plan_lists_only_the_component_files(self):
        siblings = [
            SimpleNamespace(rfilename=name, size=1000 + i, blob_id=f"blob{i:04d}", lfs=None)
            for i, name in enumerate(KLEIN_HUB_FILES)
        ]

        class _Api:
            def model_info(self, repo_id, **_kwargs):
                return SimpleNamespace(sha="c0ffee", siblings=siblings, gated="auto")

        with tempfile.TemporaryDirectory() as cache, tempfile.TemporaryDirectory() as legacy:
            env = {"HF_HUB_CACHE": cache, "ABSTRACTVISION_MODEL_DIR": legacy}
            with patch.dict("os.environ", env, clear=True), patch("huggingface_hub.HfApi", _Api):
                with patch.object(md, "_hub_json", side_effect=AssertionError("no index is read")):
                    plan = md.plan_model_preset_download(_preset(KLEIN, "diffusers"))
        self.assertEqual([part.role for part in plan.parts], ["package"])
        package = plan.parts[0].plan
        self.assertEqual(sorted(f.name for f in package.files), TORCH_FILES)
        self.assertTrue(package.gated)
        self.assertEqual(package.license_name, LICENSE_NAME)


class TestFlux3PresetSelection(unittest.TestCase):
    """Both engine rows sit on one repository: the host decides which one a bare name selects. On Apple
    Silicon the distilled checkpoint's names select its packages, as MiniMax-H3's do: the key and the bare
    repository name the recommended 8-bit one, `--bits` another, and the source needs `--allow-non-8bit`
    (or the MLX-Gen provider)."""

    NAMES = {
        KLEIN: (KLEIN, "flux3-image-klein", "flux-3-image-klein"),
        KLEIN_BASE: (KLEIN_BASE, "flux3-image-klein-base", "flux-3-image-klein-base"),
    }
    FLAGS = ({}, {"allow_non_8bit": True}, {"bits": 16}, {"bits": 4})
    # On Apple Silicon: the repository each name and flag set selects on the MLX-Gen engine (None: refused).
    APPLE = {
        KLEIN: {
            "{}": PACKAGE_8BIT,
            "{'allow_non_8bit': True}": PACKAGE_8BIT,
            "{'bits': 16}": PACKAGE_BF16,
            "{'bits': 4}": PACKAGE_4BIT,
        },
        KLEIN_BASE: {
            "{}": KLEIN_BASE,
            "{'allow_non_8bit': True}": KLEIN_BASE,
            "{'bits': 16}": KLEIN_BASE,
            "{'bits': 4}": None,
        },
    }

    def test_apple_silicon_selects_mlx_gen_and_cuda_and_cpu_select_diffusers(self):
        for profile, engine in (
            ("apple-silicon", "mlx-gen"),
            ("cuda", "diffusers"),
            ("cpu", "diffusers"),
        ):
            for repo_id, names in self.NAMES.items():
                for name in names:
                    for flags in self.FLAGS:
                        if profile == "apple-silicon":
                            expected = self.APPLE[repo_id][str(flags)]
                            if name == KLEIN and flags.get("allow_non_8bit"):
                                expected = KLEIN  # the source id, asked for as it is
                        else:
                            expected = None if flags.get("bits") == 4 else repo_id
                        with (
                            self.subTest(profile=profile, name=name, flags=flags),
                            _profile(profile),
                        ):
                            if expected is None:
                                with self.assertRaises(ValueError):
                                    md.select_download_preset(name, **flags)
                                continue
                            preset = md.select_download_preset(name, **flags)
                            self.assertEqual((preset.repo_id, preset.engine), (expected, engine))
                    with self.subTest(profile=profile, name=name, rule="find"), _profile(profile):
                        self.assertEqual(md.find_model_preset(name).engine, engine)

    def test_a_named_engine_selects_its_own_row_on_every_host(self):
        for profile in ("apple-silicon", "cuda", "cpu"):
            for repo_id, names in self.NAMES.items():
                for name in names:
                    for engine, target in (("diffusers", "diffusers"), ("mlx-gen", "mlx")):
                        expected = repo_id
                        if engine == "mlx-gen" and repo_id == KLEIN and name != KLEIN:
                            # The key and the bare name select the recommended package.
                            expected = PACKAGE_8BIT
                        with (
                            self.subTest(profile=profile, name=name, engine=engine),
                            _profile(profile),
                        ):
                            preset = md.select_download_preset(name, engine=engine)
                            self.assertEqual(
                                (preset.repo_id, preset.engine, preset.target),
                                (expected, engine, target),
                            )

    def test_a_package_id_or_its_tail_selects_that_package_on_every_host(self):
        for profile in ("apple-silicon", "cuda", "cpu"):
            for repo_id in PACKAGES:
                for name in (repo_id, repo_id.rsplit("/", 1)[-1], repo_id.lower()):
                    with self.subTest(profile=profile, name=name), _profile(profile):
                        preset = md.select_download_preset(name)
                        self.assertEqual((preset.repo_id, preset.engine), (repo_id, "mlx-gen"))
                        preset = md.select_download_preset(name, engine="mlx-gen")
                        self.assertEqual(preset.repo_id, repo_id)

    def test_download_command_names_the_engine_only_where_the_host_would_pick_the_other(self):
        # On Apple Silicon a bare download of the distilled source fetches the 8-bit package, so the
        # command for the source itself carries --allow-non-8bit.
        expected = {
            ("apple-silicon", None): ("", " --allow-non-8bit"),
            ("apple-silicon", "mlx-gen"): ("", " --allow-non-8bit"),
            ("apple-silicon", "diffusers"): (" --provider diffusers",) * 2,
            ("cuda", None): ("",) * 2,
            ("cuda", "diffusers"): ("",) * 2,
            ("cuda", "mlx-gen"): (" --provider mlx-gen",) * 2,
        }
        for (profile, engine), (base_flags, distilled_flags) in expected.items():
            for repo_id, flags in ((KLEIN_BASE, base_flags), (KLEIN, distilled_flags)):
                with (
                    self.subTest(profile=profile, engine=engine, repo_id=repo_id),
                    _profile(profile),
                ):
                    self.assertEqual(
                        md.download_command(repo_id, engine=engine),
                        f"abstractvision download {repo_id}{flags}",
                    )
            for repo_id in PACKAGES:
                if engine == "diffusers":
                    continue
                with self.subTest(profile=profile, engine=engine, repo_id=repo_id), _profile(profile):
                    self.assertEqual(
                        md.download_command(repo_id, engine=engine), f"abstractvision download {repo_id}"
                    )


class TestFlux3SnapshotMarker(unittest.TestCase):
    FLUX3_TRANSFORMER = json.dumps({"_class_name": "Flux3Transformer2DModel", "flow_map": True})
    # Every file Flux3Defaults.SNAPSHOT_FILES asks for.
    COMPLETE = {
        "transformer/config.json": FLUX3_TRANSFORMER,
        "transformer/diffusion_pytorch_model.safetensors": b"weights",
        "text_encoder/config.json": "{}",
        "text_encoder/model.safetensors": b"weights",
        "text_encoder/tokenizer.json": "{}",
        "vae/config.json": "{}",
        "vae/diffusion_pytorch_model.safetensors": b"weights",
    }

    def _snapshot(self, cache, files):
        from abstractvision.model_cache import import_directory_to_hf_cache

        with tempfile.TemporaryDirectory() as src:
            for name, content in files.items():
                path = Path(src) / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content.encode() if isinstance(content, str) else content)
            return import_directory_to_hf_cache(
                Path(src), repo_id=KLEIN, cache_dir=cache, cleanup_source=False
            )

    def test_a_diffusers_preset_requires_a_snapshot_the_diffusers_backend_loads(self):
        from abstractvision.model_cache import is_diffusers_snapshot

        self.assertEqual(
            md.snapshot_requirements_for_preset(_preset(KLEIN, "diffusers")),
            ((is_diffusers_snapshot,), True),
        )

    def test_a_flux3_snapshot_with_only_its_modular_index_is_cached_without_a_gap(self):
        from abstractvision.model_cache import resolve_hf_repo_snapshot
        from abstractvision.model_inventory import local_cache_state

        files = {"modular_model_index.json": "{}", **self.COMPLETE}
        preset = _preset(KLEIN, "diffusers")
        required, weights = md.snapshot_requirements_for_preset(preset)
        with (
            tempfile.TemporaryDirectory() as cache,
            patch.dict("os.environ", {"HF_HUB_CACHE": cache}, clear=True),
        ):
            snapshot = self._snapshot(cache, files)
            self.assertEqual(
                resolve_hf_repo_snapshot(
                    KLEIN, cache_dir=cache, required_files=required, require_weight_files=weights
                ),
                snapshot,
            )
            state = local_cache_state(preset, extra_roots=())
        self.assertEqual((state.state, state.gaps), ("cached", ()))

    def test_a_flux3_snapshot_missing_a_part_is_incomplete_and_names_each_part(self):
        from abstractvision.model_cache import resolve_hf_repo_snapshot
        from abstractvision.model_inventory import local_cache_state

        def without(*prefixes):
            return {name: content for name, content in self.COMPLETE.items() if not name.startswith(prefixes)}

        text_encoder = ("no text_encoder/config.json", "no text_encoder/*.safetensors", "no text_encoder/tokenizer.json")
        vae = ("no vae/config.json", "no vae/*.safetensors")
        cases = {
            "transformer only": (without("text_encoder/", "vae/"), text_encoder + vae),
            "no vae": (without("vae/"), vae),
            "no text_encoder": (without("text_encoder/"), text_encoder),
            "config without transformer weights": (
                without("transformer/diffusion_pytorch_model.safetensors"),
                ("no transformer/*.safetensors",),
            ),
            "no tokenizer.json": (without("text_encoder/tokenizer.json"), ("no text_encoder/tokenizer.json",)),
        }
        for label, (files, gaps) in cases.items():
            for engine in ("diffusers", "mlx-gen"):
                preset = _preset(KLEIN, engine)
                required, weights = md.snapshot_requirements_for_preset(preset)
                with (
                    self.subTest(case=label, engine=engine),
                    tempfile.TemporaryDirectory() as cache,
                    patch.dict("os.environ", {"HF_HUB_CACHE": cache}, clear=True),
                ):
                    self._snapshot(cache, files)
                    state = local_cache_state(preset, extra_roots=())
                    self.assertEqual((state.state, state.gaps), ("incomplete", gaps))
                    if engine == "diffusers":
                        self.assertIsNone(
                            resolve_hf_repo_snapshot(
                                KLEIN, cache_dir=cache, required_files=required, require_weight_files=weights
                            )
                        )

    def test_a_modular_snapshot_of_another_model_is_not_usable_and_says_why(self):
        from abstractvision.model_cache import resolve_hf_repo_snapshot
        from abstractvision.model_inventory import local_cache_state

        files = {
            "modular_model_index.json": "{}",
            "transformer/config.json": json.dumps({"_class_name": "QwenImageTransformer2DModel"}),
            "transformer/diffusion_pytorch_model.safetensors": b"weights",
        }
        preset = _preset(KLEIN, "diffusers")
        required, weights = md.snapshot_requirements_for_preset(preset)
        with (
            tempfile.TemporaryDirectory() as cache,
            patch.dict("os.environ", {"HF_HUB_CACHE": cache}, clear=True),
        ):
            self._snapshot(cache, files)
            self.assertIsNone(
                resolve_hf_repo_snapshot(
                    KLEIN, cache_dir=cache, required_files=required, require_weight_files=weights
                )
            )
            state = local_cache_state(preset, extra_roots=())
        self.assertEqual(state.state, "incomplete")
        self.assertIn("no model_index.json (and not a FLUX.3 or MiniMax-H3 snapshot)", state.gaps)


class TestFlux3CliCatalog(unittest.TestCase):
    _ABSENT = {
        "cache": "absent",
        "cache_bytes": None,
        "cache_gaps": [],
        "snapshot_dir": None,
        "memory_modes": ["default"],
    }

    def _run(self, argv, *, route_specs=None):
        from abstractvision.cli import main

        buf = io.StringIO()
        with (
            _profile("apple-silicon"),
            patch("abstractvision.cli.preset_status", return_value=dict(self._ABSENT)),
        ):
            with patch(
                "abstractvision.cli._mlx_gen_runtime_task_specs", return_value=route_specs or {}
            ):
                with contextlib.redirect_stdout(buf):
                    rc = main(argv)
        self.assertEqual(rc, 0)
        return buf.getvalue()

    def test_catalog_json_lists_both_models_and_each_package_with_licence_and_gated_rows(self):
        payload = json.loads(self._run(["catalog", "--all-targets", "--all", "--json"]))
        by_id = {entry["model_id"]: entry for entry in payload}
        # Each package is an entry of its own, with the licence of the checkpoint it is made from.
        expected = {
            KLEIN: [("diffusers", KLEIN), ("mlx-gen", KLEIN)],
            KLEIN_BASE: [("diffusers", KLEIN_BASE), ("mlx-gen", KLEIN_BASE)],
            **{repo_id: [("mlx-gen", repo_id)] for repo_id in PACKAGES},
        }
        for model_id, downloads in expected.items():
            with self.subTest(model_id=model_id):
                entry = by_id[model_id]
                self.assertEqual(
                    (entry["license"], entry["license_name"]), (LICENSE_ID, LICENSE_NAME)
                )
                self.assertEqual(sorted(entry["tasks"]), ["image_to_image", "text_to_image"])
                rows = sorted(
                    (d["engine"], d["repo_id"], d["gated"], d["license_name"])
                    for d in entry["downloads"]
                )
                self.assertEqual(
                    rows, [(engine, repo_id, True, LICENSE_NAME) for engine, repo_id in downloads]
                )

    def test_catalog_table_shows_both_rows_gated_and_mlx_gen_route_facts_on_the_mlx_gen_row_only(
        self,
    ):
        specs = {KLEIN: {"text_to_image": {"supports_lora": False, "lora_status": "unsupported"}}}
        out = self._run(["catalog", "--all-targets", "--all"], route_specs=specs)
        rows = [line.split() for line in out.splitlines() if line.split()[:1] == [KLEIN]]
        self.assertEqual(sorted(row[2] for row in rows), ["diffusers", "mlx-gen"])
        for row in rows:
            self.assertEqual(row[4], "gated")
            self.assertEqual("unsupported" in row, row[2] == "mlx-gen")

    def test_catalog_table_lists_the_quantized_packages_by_default_and_marks_the_recommended_one(self):
        # As for MiniMax-H3: the 16-bit package and the source's MLX-Gen row appear with --all.
        listed = {}
        for argv in (["catalog", "--all-targets"], ["catalog", "--all-targets", "--all"]):
            out = self._run(argv)
            listed[len(argv)] = {
                (row[0], row[2], row[3], row[4])
                for row in (line.split() for line in out.splitlines())
                if row[:1] and row[0] in (KLEIN, *PACKAGES)
            }
        self.assertEqual(
            listed[2],
            {
                (PACKAGE_8BIT, "mlx-gen", "8*", "gated"),
                (PACKAGE_4BIT, "mlx-gen", "4", "gated"),
                (KLEIN, "diffusers", "16", "gated"),
            },
        )
        self.assertEqual(
            listed[3] - listed[2],
            {(PACKAGE_BF16, "mlx-gen", "16", "gated"), (KLEIN, "mlx-gen", "16", "gated")},
        )

    def test_show_model_names_the_licence_and_where_to_accept_it(self):
        out = self._run(["show-model", KLEIN])
        self.assertIn(f"license: {LICENSE_ID} ({LICENSE_NAME})", out)
        self.assertEqual(
            out.count(
                f"access: gated (accept the {LICENSE_NAME} at https://huggingface.co/{KLEIN} while logged in)"
            ),
            2,
        )
        for repo_id in PACKAGES:
            access = f"accept the {LICENSE_NAME} at https://huggingface.co/{repo_id} while logged in"
            self.assertIn(f"access: gated ({access})", out)


if __name__ == "__main__":
    unittest.main()
