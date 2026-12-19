"""MiniMax-H3 in the catalog for the Diffusers backend: its rows beside the MLX-Gen ones on the same
repositories, the tasks either backend serves, the download presets, their selection on each host,
the Turbo adapter of a schedule, the snapshot marker and the CLI wiring.

No network, no weights and no torch: the Hub listing is the repositories' real file names, served
by a stand-in, and the snapshots are folders of config files."""

from __future__ import annotations

import contextlib
import copy
import fnmatch
import importlib.util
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
from abstractvision.backends import minimax_h3_torch as h3  # noqa: E402

SOURCE = "MiniMaxAI/MiniMax-H3"
PACKAGE_8BIT = "AbstractFramework/minimax-h3-8bit"
PACKAGE_4BIT = "AbstractFramework/minimax-h3-4bit"
PACKAGE_BF16 = "AbstractFramework/minimax-h3-bf16"
PACKAGES = {PACKAGE_8BIT: 8, PACKAGE_BF16: 16, PACKAGE_4BIT: 4}
LICENSE_NAME = "MiniMax H3 Community License"
TURBO_REPO = "lightx2v/Minimax-h3-Turbo"
TURBO_544P_FILE = "minimax_h3_fl2v_turbo_8step_v1.0_bf16.safetensors"

# AbstractFramework/minimax-h3-8bit as the Hub lists it.
PACKAGE_HUB_FILES = (
    ".gitattributes",
    "LICENSE",
    "NOTICE",
    "README.md",
    "audio_scheduler/scheduler_config.json",
    "audio_vae/0.safetensors",
    "audio_vae/config.json",
    "audio_vae/model.safetensors.index.json",
    "model_index.json",
    "modular_model_index.json",
    "scheduler/scheduler_config.json",
    "text_encoder/0.safetensors",
    "text_encoder/1.safetensors",
    "text_encoder/config.json",
    "text_encoder/model.safetensors.index.json",
    "tokenizer/merges.txt",
    "tokenizer/tokenizer.json",
    "tokenizer/tokenizer_config.json",
    "tokenizer/vocab.json",
    "transformer/0.safetensors",
    "transformer/1.safetensors",
    "transformer/config.json",
    "transformer/model.safetensors.index.json",
    "vae/0.safetensors",
    "vae/config.json",
    "vae/model.safetensors.index.json",
)
# MiniMaxAI/MiniMax-H3: the same component folders, a processor, and what no engine reads.
SOURCE_HUB_FILES = (
    ".gitattributes",
    "LICENSE",
    "README.md",
    "assets/t2va.mp4",
    "audio_scheduler/scheduler_config.json",
    "audio_vae/config.json",
    "audio_vae/diffusion_pytorch_model.safetensors",
    "docs/QA-about-License.md",
    "model_index.json",
    "modular_model_index.json",
    "processor/preprocessor_config.json",
    "processor/tokenizer.json",
    "scheduler/scheduler_config.json",
    "scripts/readme/reproducible-768p-t2va-request.sh",
    "text_encoder/config.json",
    "text_encoder/model-00001-of-00014.safetensors",
    "text_encoder/model.safetensors.index.json",
    "tokenizer/tokenizer.json",
    "transformer/config.json",
    "transformer/diffusion_pytorch_model-00001-of-00014.safetensors",
    "transformer/diffusion_pytorch_model.safetensors.index.json",
    "vae/config.json",
    "vae/diffusion_pytorch_model-00001-of-00003.safetensors",
)
NEVER_FETCHED = (
    ".gitattributes",
    "assets/t2va.mp4",
    "scripts/readme/reproducible-768p-t2va-request.sh",
)
# The modular index of the released repository: a component is `[library, class, {...}]`, which
# the Diffusers download trim (written for `[library, class]`) reads as no component at all.
MODULAR_INDEX = {
    "_class_name": "MiniMaxH3ModularPipeline",
    "transformer": ["diffusers", "MiniMaxH3Transformer3DModel", {"subfolder": "transformer"}],
    "vae": ["diffusers", "AutoencoderKLMiniMaxH3", {"subfolder": "vae"}],
}

try:
    import huggingface_hub  # noqa: F401

    _HUB = True
except ImportError:
    _HUB = False

_TORCH_STACK = all(importlib.util.find_spec(name) is not None for name in ("torch", "diffusers"))


def _selected(files, patterns):
    # huggingface_hub selects files with fnmatch, where `*` also crosses `/`.
    return sorted(name for name in files if any(fnmatch.fnmatch(name, str(p)) for p in patterns))


def _profile(name):
    return patch("abstractvision.model_downloads.local_model_profile", return_value=name)


def _preset(repo_id, engine="diffusers"):
    target = {"mlx-gen": "mlx", "diffusers": "diffusers"}[engine]
    preset = md.catalog_download_preset(repo_id, target=target, engine=engine)
    assert preset is not None, (repo_id, engine)
    return preset


def _registry():
    from abstractvision.model_capabilities import VisionModelCapabilitiesRegistry

    return VisionModelCapabilitiesRegistry()


class TestMiniMaxH3CatalogEntries(unittest.TestCase):
    def test_each_repository_has_a_diffusers_row_beside_its_mlx_gen_row(self):
        spec = _registry().get(SOURCE)
        rows = {engine: {} for engine in ("mlx-gen", "diffusers")}
        for download in spec.downloads:
            rows[download.engine][download.repo_id] = download
        self.assertEqual(
            list(rows["diffusers"]), [PACKAGE_8BIT, PACKAGE_BF16, PACKAGE_4BIT, SOURCE]
        )
        self.assertEqual(set(rows["mlx-gen"]), set(rows["diffusers"]))
        for repo_id, torch_row in rows["diffusers"].items():
            mlx_row = rows["mlx-gen"][repo_id]
            with self.subTest(repo_id=repo_id):
                self.assertEqual((torch_row.target, torch_row.key), ("diffusers", "minimax-h3"))
                # The same repository: the same width, access, source and recommendation.
                for field in ("bits", "gated", "explicit_download", "recommended", "source"):
                    self.assertEqual(getattr(torch_row, field), getattr(mlx_row, field), field)
                self.assertEqual(torch_row.bits, PACKAGES.get(repo_id, 16))
                self.assertEqual(torch_row.gated, repo_id in PACKAGES)
                self.assertTrue(torch_row.explicit_download)
                self.assertEqual(torch_row.recommended, repo_id == PACKAGE_8BIT)
        # Every name of a row resolves to the one parent entry.
        for repo_id in rows["diffusers"]:
            self.assertEqual(_registry().get(repo_id).model_id, SOURCE)

    def test_the_rows_and_the_notes_state_no_memory_figure_and_no_speed(self):
        spec = _registry().get(SOURCE)
        texts = [spec.notes, *[d.notes for d in spec.downloads if d.engine == "diffusers"]]
        for text in texts:
            self.assertNotRegex(text, r"\d+(\.\d+)?\s*(GB|GiB|MB|s/step|seconds|minutes)\b")
        self.assertIn("NVIDIA", spec.notes)

    def test_either_backend_serves_the_two_video_tasks(self):
        spec = _registry().get(SOURCE)
        self.assertEqual(sorted(spec.tasks), ["image_to_video", "text_to_video"])
        for task in spec.tasks.values():
            self.assertEqual(
                task.requires,
                {
                    "backend": "mlx-gen",
                    "min_runtime_version": "0.40.3",
                    "alternatives": [
                        {"backend": "diffusers", "min_runtime_version": h3.DIFFUSERS_FLOOR}
                    ],
                },
            )

    def test_the_validator_checks_the_alternatives_of_a_task(self):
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
        data = json.loads(path.read_text(encoding="utf-8"))
        validate_capabilities_json(data)
        for alternatives, message in (
            ([], "non-empty list"),
            ("diffusers", "non-empty list"),
            ([{"min_runtime_version": "0.40.0"}], "missing required key"),
            ([{"backend": "diffusers", "device": "cuda"}], "unknown requires key"),
            ([{"backend": 3}], "expected"),
        ):
            with self.subTest(alternatives=alternatives):
                broken = copy.deepcopy(data)
                requires = broken["models"][SOURCE]["tasks"]["text_to_video"]["requires"]
                requires["alternatives"] = alternatives
                with self.assertRaises(ValueError) as raised:
                    validate_capabilities_json(broken)
                self.assertIn(message, str(raised.exception))
                self.assertIn("alternatives", str(raised.exception))

    def test_the_diffusers_backend_reads_the_alternatives_and_lists_the_video_tasks(self):
        from abstractvision.backends.huggingface_diffusers import (
            HuggingFaceDiffusersBackendConfig,
            HuggingFaceDiffusersVisionBackend,
        )

        backend = HuggingFaceDiffusersVisionBackend(
            config=HuggingFaceDiffusersBackendConfig(model_id="runwayml/stable-diffusion-v1-5")
        )
        supports = backend._registry_task_supports_diffusers
        self.assertTrue(supports(_registry().get(SOURCE).tasks["text_to_video"]))
        self.assertTrue(supports(SimpleNamespace(requires={"backend": "diffusers"})))
        self.assertTrue(supports(SimpleNamespace(requires=None)))
        # A task only MLX-Gen serves stays out of this backend's list.
        mlx_only = _registry().get("ByteDance-Seed/SeedVR2-3B").tasks["image_upscale"]
        self.assertEqual(mlx_only.requires["backend"], "mlx-gen")
        self.assertFalse(supports(mlx_only))
        with (
            patch.object(type(backend), "_resolve_snapshot_dir", return_value=None),
            patch.object(type(backend), "_resolve_any_snapshot_dir", return_value=None),
        ):
            for name in (SOURCE, PACKAGE_8BIT, "minimax-h3-turbo-544p"):
                self.assertEqual(
                    backend._supported_task_names(name), ["image_to_video", "text_to_video"], name
                )
            # MiniMax-H3-Image is another model, and no catalog entry.
            self.assertFalse(backend._runs_minimax_h3("MiniMaxAI/MiniMax-H3-Image"))
            self.assertFalse(backend._runs_minimax_h3("black-forest-labs/flux-3-image-klein"))


class TestMiniMaxH3DownloadPresets(unittest.TestCase):
    def test_each_repository_has_one_preset_per_engine(self):
        for repo_id in (*PACKAGES, SOURCE):
            found = sorted((p.engine, p.target) for p in md._all_presets() if p.repo_id == repo_id)
            self.assertEqual(found, [("diffusers", "diffusers"), ("mlx-gen", "mlx")], repo_id)

    def test_a_diffusers_preset_keeps_the_access_and_rank_of_its_repository(self):
        for repo_id, bits in PACKAGES.items():
            torch_preset, mlx_preset = _preset(repo_id), _preset(repo_id, "mlx-gen")
            with self.subTest(repo_id=repo_id):
                self.assertEqual(torch_preset.quantization_bits, bits)
                self.assertEqual(torch_preset.upstream_repo_id, SOURCE)
                self.assertTrue(torch_preset.gated and torch_preset.explicit_download)
                self.assertEqual(torch_preset.license_name, LICENSE_NAME)
                self.assertEqual(torch_preset.recommended, repo_id == PACKAGE_8BIT)
                self.assertEqual(torch_preset.source_priority, mlx_preset.source_priority)
        source = _preset(SOURCE)
        self.assertFalse(source.gated)
        self.assertTrue(source.explicit_download)
        self.assertIsNone(source.upstream_repo_id)

    def test_the_torch_preset_fetches_the_component_folders_and_the_licence_files(self):
        preset = _preset(PACKAGE_8BIT)
        self.assertEqual(preset.allow_patterns, md._MINIMAX_H3_DIFFUSERS_PATTERNS)
        for repo_id in (PACKAGE_4BIT, PACKAGE_BF16, SOURCE):
            self.assertEqual(_preset(repo_id).allow_patterns, preset.allow_patterns)
        allow, ignore = md.preset_download_patterns(preset)
        self.assertIsNone(ignore)
        self.assertEqual(
            _selected(PACKAGE_HUB_FILES, allow),
            sorted(name for name in PACKAGE_HUB_FILES if name != ".gitattributes"),
        )
        selected = _selected(SOURCE_HUB_FILES, allow)
        self.assertEqual(selected, sorted(set(SOURCE_HUB_FILES) - set(NEVER_FETCHED)))
        # Every part the torch pipeline needs is among the files selected.
        from abstractvision.model_cache import MINIMAX_H3_SNAPSHOT_FILES

        for files in (PACKAGE_HUB_FILES, SOURCE_HUB_FILES):
            chosen = _selected(files, allow)
            for pattern in MINIMAX_H3_SNAPSHOT_FILES:
                self.assertTrue(_selected(chosen, [pattern]), pattern)

    def test_the_default_listing_shows_the_quantized_packages_and_all_shows_the_rest(self):
        def listed(**kwargs):
            return {
                (p.repo_id, p.engine)
                for p in md.model_presets(**kwargs)
                if p.repo_id in (*PACKAGES, SOURCE)
            }

        with _profile("cuda"):
            self.assertEqual(listed(), {(PACKAGE_8BIT, "diffusers"), (PACKAGE_4BIT, "diffusers")})
            self.assertEqual(
                listed(include_non_8bit=True),
                {(repo_id, "diffusers") for repo_id in (*PACKAGES, SOURCE)},
            )
        with _profile("apple-silicon"):
            # MLX-Gen's rows are listed as before, the Diffusers ones beside them.
            self.assertEqual(
                listed(),
                {
                    (repo_id, engine)
                    for repo_id in (PACKAGE_8BIT, PACKAGE_4BIT)
                    for engine in ("mlx-gen", "diffusers")
                },
            )

    @unittest.skipUnless(_HUB, "huggingface_hub is not installed")
    def test_the_download_plan_keeps_every_component_of_a_modular_index(self):
        for repo_id, files, gated in (
            (PACKAGE_8BIT, PACKAGE_HUB_FILES, True),
            (SOURCE, SOURCE_HUB_FILES, False),
        ):
            siblings = [
                SimpleNamespace(rfilename=name, size=1000 + i, blob_id=f"blob{i:04d}", lfs=None)
                for i, name in enumerate(files)
            ]

            class _Api:
                def model_info(self, repo_id, siblings=siblings, **_kwargs):
                    return SimpleNamespace(sha="c0ffee", siblings=siblings, gated=False)

            with tempfile.TemporaryDirectory() as cache, tempfile.TemporaryDirectory() as legacy:
                env = {"HF_HUB_CACHE": cache, "ABSTRACTVISION_MODEL_DIR": legacy}
                with (
                    patch.dict("os.environ", env, clear=True),
                    patch("huggingface_hub.HfApi", _Api),
                ):
                    with patch.object(md, "_hub_json", return_value=MODULAR_INDEX) as index:
                        plan = md.plan_model_preset_download(_preset(repo_id))
            with self.subTest(repo_id=repo_id):
                # The index is read, names no `[library, class]` component, and trims nothing.
                index.assert_called_once()
                self.assertEqual(md.model_index_components(MODULAR_INDEX), [])
                self.assertEqual([part.role for part in plan.parts], ["package"])
                package = plan.parts[0].plan
                self.assertEqual(
                    sorted(f.name for f in package.files),
                    _selected(files, md._MINIMAX_H3_DIFFUSERS_PATTERNS),
                )
                self.assertEqual(package.gated, gated)
                self.assertEqual(package.license_name, LICENSE_NAME)

    @unittest.skipUnless(_HUB, "huggingface_hub is not installed")
    def test_a_classic_index_still_trims_a_diffusers_download(self):
        files = (
            "model_index.json",
            "unet/config.json",
            "unet/diffusion_pytorch_model.safetensors",
            "unet/diffusion_pytorch_model.fp16.safetensors",
            "safety_checker/model.safetensors",
        )
        keep = md.diffusers_download_files(files, components=["unet"], variant=None)
        self.assertEqual(
            keep,
            ["model_index.json", "unet/config.json", "unet/diffusion_pytorch_model.safetensors"],
        )


class TestMiniMaxH3PresetSelection(unittest.TestCase):
    """On a host without MLX the names of MiniMax-H3 select the same repositories as on Apple
    silicon, as rows of the Diffusers engine: the model id and the key name the recommended 8-bit
    package, `--bits` another, and the source needs `--allow-non-8bit` (or the provider named)."""

    FLAGS = ({}, {"bits": 4}, {"bits": 16}, {"allow_non_8bit": True})
    EXPECTED = {
        "{}": PACKAGE_8BIT,
        "{'bits': 4}": PACKAGE_4BIT,
        "{'bits': 16}": PACKAGE_BF16,
        "{'allow_non_8bit': True}": PACKAGE_8BIT,
    }

    def test_the_model_names_select_the_same_repository_on_every_host(self):
        for profile, engine in (
            ("apple-silicon", "mlx-gen"),
            ("cuda", "diffusers"),
            ("cpu", "diffusers"),
        ):
            for name in (SOURCE, "minimax-h3", "MiniMax-H3"):
                for flags in self.FLAGS:
                    expected = self.EXPECTED[str(flags)]
                    if name == SOURCE and flags.get("allow_non_8bit"):
                        expected = SOURCE  # the source id, asked for as it is
                    with self.subTest(profile=profile, name=name, flags=flags), _profile(profile):
                        chosen = md.select_download_preset(name, **flags)
                        self.assertEqual((chosen.repo_id, chosen.engine), (expected, engine))

    def test_the_diffusers_provider_selects_its_rows_on_every_host(self):
        for profile in ("apple-silicon", "cuda", "cpu"):
            with _profile(profile):
                for name, expected in (
                    ("minimax-h3", PACKAGE_8BIT),
                    # A source repository named with its engine is that repository, as for MLX-Gen.
                    (SOURCE, SOURCE),
                    (PACKAGE_4BIT, PACKAGE_4BIT),
                    ("minimax-h3-bf16", PACKAGE_BF16),
                ):
                    with self.subTest(profile=profile, name=name):
                        chosen = md.select_download_preset(name, engine="diffusers")
                        self.assertEqual(
                            (chosen.repo_id, chosen.engine, chosen.target),
                            (expected, "diffusers", "diffusers"),
                        )
                        cached = md.find_model_preset(
                            name, target="diffusers", engine="diffusers", require_8bit=False
                        )
                        self.assertEqual(cached.repo_id, expected)

    def test_a_package_id_selects_that_package_and_refuses_another_width(self):
        for profile, engine in (("apple-silicon", "mlx-gen"), ("cuda", "diffusers")):
            with _profile(profile):
                for repo_id, bits in PACKAGES.items():
                    for name in (repo_id, repo_id.rsplit("/", 1)[-1]):
                        for flags in ({}, {"allow_non_8bit": True}, {"bits": bits}):
                            with self.subTest(profile=profile, name=name, flags=flags):
                                chosen = md.select_download_preset(name, **flags)
                                self.assertEqual((chosen.repo_id, chosen.engine), (repo_id, engine))
                with self.assertRaisesRegex(ValueError, "is the 4-bit package"):
                    md.select_download_preset(PACKAGE_4BIT, bits=8)

    def test_other_models_keep_their_selection_on_the_diffusers_target(self):
        klein = "black-forest-labs/flux-3-image-klein"
        with _profile("cuda"):
            self.assertEqual(md.select_download_preset(klein).repo_id, klein)
            self.assertEqual(md.select_download_preset("flux3-image-klein").engine, "diffusers")
        with _profile("apple-silicon"):
            chosen = md.select_download_preset(klein, engine="diffusers")
            self.assertEqual((chosen.repo_id, chosen.engine), (klein, "diffusers"))

    def test_download_command_names_what_selects_the_repository_and_its_schedule(self):
        with _profile("cuda"):
            self.assertEqual(
                md.download_command(PACKAGE_8BIT, engine="diffusers"),
                f"abstractvision download {PACKAGE_8BIT}",
            )
            self.assertEqual(
                md.download_command(
                    PACKAGE_8BIT, engine="diffusers", base_model="MiniMax-H3-Turbo-544p"
                ),
                f"abstractvision download {PACKAGE_8BIT} --base-model minimax-h3-turbo-544p",
            )
            self.assertEqual(
                md.download_command(SOURCE, engine="diffusers"),
                f"abstractvision download {SOURCE} --allow-non-8bit",
            )
            with self.assertRaisesRegex(ValueError, "is not a schedule of"):
                md.download_command(PACKAGE_8BIT, engine="diffusers", base_model="wan2.2-ti2v-5b")
            with self.assertRaisesRegex(ValueError, "not a catalog package with schedules"):
                md.download_command(
                    "black-forest-labs/flux-3-image-klein",
                    engine="diffusers",
                    base_model="minimax-h3-turbo",
                )
        with _profile("apple-silicon"):
            # Where the host would pick the MLX-Gen row, the command names the provider.
            self.assertEqual(
                md.download_command(PACKAGE_8BIT, engine="diffusers"),
                f"abstractvision download {PACKAGE_8BIT} --provider diffusers",
            )


class TestMiniMaxH3ScheduleAdapter(unittest.TestCase):
    """`download --base-model` for the Diffusers rows: the schedules are the torch pipeline's, and
    the Turbo adapter goes into huggingface_hub's cache, where that pipeline looks for it."""

    def test_the_schedules_and_their_adapters_come_from_the_torch_pipeline(self):
        preset = _preset(PACKAGE_8BIT)
        self.assertEqual(md.package_schedules(preset), tuple(h3.H3_SCHEDULES))
        self.assertEqual(
            sorted(md.package_schedules(preset)),
            ["minimax-h3", "minimax-h3-turbo", "minimax-h3-turbo-544p"],
        )
        self.assertEqual(md.package_schedules(_preset(SOURCE)), tuple(h3.H3_SCHEDULES))
        self.assertEqual(md.package_schedules(_preset("black-forest-labs/flux-3-image-klein")), ())
        self.assertEqual(md.package_schedule(preset, " MiniMax-H3-Turbo "), "minimax-h3-turbo")
        with self.assertRaisesRegex(ValueError, "Choose one of: minimax-h3"):
            md.package_schedule(preset, "h3-fast")
        with tempfile.TemporaryDirectory() as cache:
            with patch("huggingface_hub.constants.HF_HUB_CACHE", cache) if _HUB else _nothing():
                self.assertIsNone(md.resolve_schedule_adapter(preset, "minimax-h3"))
                if _HUB:
                    self.assertEqual(
                        md.resolve_schedule_adapter(preset, "minimax-h3-turbo-544p"),
                        (f"hf:{TURBO_REPO}/{TURBO_544P_FILE}", None),
                    )
                    path = _cache_file(cache, TURBO_REPO, TURBO_544P_FILE)
                    self.assertEqual(
                        md.resolve_schedule_adapter(preset, "minimax-h3-turbo-544p"),
                        (f"hf:{TURBO_REPO}/{TURBO_544P_FILE}", str(path)),
                    )

    @unittest.skipUnless(_HUB, "huggingface_hub is not installed")
    def test_the_plan_fetches_the_adapter_of_a_turbo_schedule_and_none_for_the_base_one(self):
        listings = {
            PACKAGE_8BIT: PACKAGE_HUB_FILES,
            TURBO_REPO: (
                "README.md",
                TURBO_544P_FILE,
                "minimax_h3_fl2v_turbo_8step_v1.0_768p_bf16.safetensors",
            ),
        }

        class _Api:
            def model_info(self, repo_id, **_kwargs):
                siblings = [
                    SimpleNamespace(rfilename=name, size=10 + i, blob_id=f"{i:04d}", lfs=None)
                    for i, name in enumerate(listings[repo_id])
                ]
                return SimpleNamespace(sha="c0ffee", siblings=siblings, gated=False)

        with tempfile.TemporaryDirectory() as cache, tempfile.TemporaryDirectory() as legacy:
            env = {"HF_HUB_CACHE": cache, "ABSTRACTVISION_MODEL_DIR": legacy}
            with (
                patch.dict("os.environ", env, clear=True),
                patch("huggingface_hub.HfApi", _Api),
                patch("huggingface_hub.constants.HF_HUB_CACHE", cache),
                patch.object(md, "_hub_json", return_value=MODULAR_INDEX),
            ):
                preset = _preset(PACKAGE_8BIT)
                turbo = md.plan_model_preset_download(preset, base_model="minimax-h3-turbo-544p")
                base = md.plan_model_preset_download(preset, base_model="minimax-h3")
                with self.assertRaisesRegex(ValueError, "--base-model .*is not a schedule of"):
                    md.plan_model_preset_download(preset, base_model="flux2-klein-4b")
                with self.assertRaisesRegex(
                    ValueError, "schedule of an MLX-Gen package or of MiniMax-H3"
                ):
                    md.plan_model_preset_download(
                        _preset("black-forest-labs/flux-3-image-klein"),
                        base_model="minimax-h3-turbo",
                    )
                # Once the adapter is in the cache, it is no part of the download.
                path = _cache_file(cache, TURBO_REPO, TURBO_544P_FILE)
                cached = md.plan_model_preset_download(preset, base_model="minimax-h3-turbo-544p")
        self.assertEqual(
            [part.role for part in turbo.parts], ["package", "adapter (minimax-h3-turbo-544p)"]
        )
        adapter = turbo.parts[1].plan
        self.assertEqual(adapter.repo_id, TURBO_REPO)
        self.assertEqual([f.name for f in adapter.files], [TURBO_544P_FILE])
        self.assertEqual(Path(adapter.cache_dir), Path(cache))
        self.assertEqual(
            (turbo.base_model, turbo.adapter, turbo.adapter_path),
            ("minimax-h3-turbo-544p", f"hf:{TURBO_REPO}/{TURBO_544P_FILE}", None),
        )
        self.assertEqual([part.role for part in base.parts], ["package"])
        self.assertEqual((base.base_model, base.adapter), ("minimax-h3", None))
        self.assertIn("adapter (minimax-h3): this schedule loads none", base.summary_lines())
        self.assertEqual([part.role for part in cached.parts], ["package"])
        self.assertEqual(cached.adapter_path, str(path))


def _cache_file(cache, repo_id, filename):
    """One file of a repository in a Hugging Face cache, as `hf_hub_download` lays it out."""
    repo = Path(cache) / ("models--" + repo_id.replace("/", "--"))
    path = repo / "snapshots" / "c0ffee" / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"adapter")
    (repo / "refs").mkdir(exist_ok=True)
    (repo / "refs" / "main").write_text("c0ffee", encoding="utf-8")
    return path


@contextlib.contextmanager
def _nothing():
    yield


class TestMiniMaxH3SnapshotMarker(unittest.TestCase):
    H3_TRANSFORMER = json.dumps({"_class_name": "MiniMaxH3Transformer3DModel"})
    # Every file MINIMAX_H3_SNAPSHOT_FILES asks for, in a package's layout.
    COMPLETE = {
        "transformer/config.json": H3_TRANSFORMER,
        "transformer/0.safetensors": b"weights",
        "text_encoder/config.json": "{}",
        "text_encoder/0.safetensors": b"weights",
        "vae/config.json": "{}",
        "vae/0.safetensors": b"weights",
        "audio_vae/config.json": "{}",
        "audio_vae/0.safetensors": b"weights",
        "tokenizer/tokenizer.json": "{}",
    }

    def _snapshot(self, cache, files, repo_id=PACKAGE_8BIT):
        from abstractvision.model_cache import import_directory_to_hf_cache

        with tempfile.TemporaryDirectory() as src:
            for name, content in files.items():
                path = Path(src) / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content.encode() if isinstance(content, str) else content)
            return import_directory_to_hf_cache(
                Path(src), repo_id=repo_id, cache_dir=cache, cleanup_source=False
            )

    def test_a_folder_is_minimax_h3_by_its_transformer_config_whatever_its_name(self):
        from abstractvision.model_cache import (
            MINIMAX_H3_SNAPSHOT_FILES,
            is_diffusers_snapshot,
            is_minimax_h3_snapshot,
            minimax_h3_snapshot_missing_files,
        )

        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "any-name"
            for name, content in self.COMPLETE.items():
                path = folder / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content.encode() if isinstance(content, str) else content)
            self.assertTrue(is_minimax_h3_snapshot(folder))
            self.assertEqual(minimax_h3_snapshot_missing_files(folder), [])
            # No model_index.json is needed: the content is what the Diffusers backend loads.
            self.assertTrue(is_diffusers_snapshot(folder))
            (folder / "audio_vae" / "0.safetensors").unlink()
            (folder / "tokenizer" / "tokenizer.json").unlink()
            self.assertEqual(
                minimax_h3_snapshot_missing_files(folder),
                ["audio_vae/*.safetensors", "tokenizer/tokenizer.json"],
            )
            self.assertFalse(is_diffusers_snapshot(folder))
            # An index does not make an incomplete MiniMax-H3 folder loadable.
            (folder / "model_index.json").write_text("{}", encoding="utf-8")
            self.assertFalse(is_diffusers_snapshot(folder))
            (folder / "transformer" / "config.json").write_text(
                json.dumps({"_class_name": "MiniMaxH3ImageTransformer2DModel"}), encoding="utf-8"
            )
            self.assertFalse(is_minimax_h3_snapshot(folder))
        self.assertEqual(len(MINIMAX_H3_SNAPSHOT_FILES), 9)

    def test_a_complete_package_is_cached_for_the_diffusers_row_without_a_gap(self):
        from abstractvision.model_cache import is_diffusers_snapshot, resolve_hf_repo_snapshot
        from abstractvision.model_inventory import local_cache_state

        preset = _preset(PACKAGE_8BIT)
        required, weights = md.snapshot_requirements_for_preset(preset)
        self.assertEqual((required, weights), ((is_diffusers_snapshot,), True))
        with (
            tempfile.TemporaryDirectory() as cache,
            patch.dict("os.environ", {"HF_HUB_CACHE": cache}, clear=True),
        ):
            snapshot = self._snapshot(cache, self.COMPLETE)
            self.assertEqual(
                resolve_hf_repo_snapshot(
                    PACKAGE_8BIT,
                    cache_dir=cache,
                    required_files=required,
                    require_weight_files=weights,
                ),
                snapshot,
            )
            state = local_cache_state(preset, extra_roots=())
        self.assertEqual((state.state, state.gaps), ("cached", ()))

    def test_a_package_missing_a_part_is_incomplete_and_names_each_part(self):
        from abstractvision.model_cache import resolve_hf_repo_snapshot
        from abstractvision.model_inventory import local_cache_state

        files = {
            name: content
            for name, content in self.COMPLETE.items()
            if name not in ("vae/0.safetensors", "audio_vae/config.json")
        }
        preset = _preset(PACKAGE_8BIT)
        required, weights = md.snapshot_requirements_for_preset(preset)
        with (
            tempfile.TemporaryDirectory() as cache,
            patch.dict("os.environ", {"HF_HUB_CACHE": cache}, clear=True),
        ):
            self._snapshot(cache, files)
            self.assertIsNone(
                resolve_hf_repo_snapshot(
                    PACKAGE_8BIT,
                    cache_dir=cache,
                    required_files=required,
                    require_weight_files=weights,
                )
            )
            state = local_cache_state(preset, extra_roots=())
            # MLX-Gen judges its own row of the same snapshot.
            mlx_state = local_cache_state(_preset(PACKAGE_8BIT, "mlx-gen"), extra_roots=())
        self.assertEqual(state.state, "incomplete")
        self.assertEqual(state.gaps, ("no vae/*.safetensors", "no audio_vae/config.json"))
        self.assertEqual(mlx_state.gaps, ())

    @unittest.skipUnless(_TORCH_STACK, "torch and diffusers are not installed")
    def test_the_listing_gives_the_three_memory_modes_of_the_torch_pipeline(self):
        from abstractvision.model_inventory import _diffusers_memory_modes

        _diffusers_memory_modes.cache_clear()
        self.addCleanup(_diffusers_memory_modes.cache_clear)
        with patch.dict("os.environ", {"ABSTRACTVISION_DIFFUSERS_DEVICE": "cpu"}):
            self.assertEqual(_diffusers_memory_modes(PACKAGE_8BIT), ("default", "low", "lowest"))


class TestMiniMaxH3Cli(unittest.TestCase):
    _ABSENT = {
        "cache": "absent",
        "cache_bytes": None,
        "cache_gaps": [],
        "snapshot_dir": None,
        "memory_modes": ["default", "low", "lowest"],
    }

    def _run(self, argv, profile="cuda"):
        from abstractvision.cli import main

        buf = io.StringIO()
        with (
            _profile(profile),
            patch("abstractvision.cli.preset_status", return_value=dict(self._ABSENT)),
            patch("abstractvision.cli._mlx_gen_runtime_task_specs", return_value={}),
            patch("abstractvision.cli._schedule_adapters", return_value=[]),
            contextlib.redirect_stdout(buf),
        ):
            rc = main(argv)
        self.assertEqual(rc, 0)
        return buf.getvalue()

    def test_show_model_lists_both_engines_and_the_schedules_without_mlx_gen(self):
        with tempfile.TemporaryDirectory() as cache:
            with patch("huggingface_hub.constants.HF_HUB_CACHE", cache) if _HUB else _nothing():
                payload = json.loads(self._run(["show-model", SOURCE, "--json"]))
                text = self._run(["show-model", SOURCE])
        rows = sorted((d["engine"], d["repo_id"]) for d in payload["downloads"])
        self.assertEqual(
            rows,
            sorted(
                (engine, repo_id)
                for engine in ("diffusers", "mlx-gen")
                for repo_id in (*PACKAGES, SOURCE)
            ),
        )
        self.assertEqual(
            payload["task_specs"]["text_to_video"]["requires"]["alternatives"],
            [{"backend": "diffusers", "min_runtime_version": h3.DIFFUSERS_FLOOR}],
        )
        self.assertEqual(
            [item["base_model"] for item in payload["schedules"]], list(h3.H3_SCHEDULES)
        )
        by_schedule = {item["base_model"]: item for item in payload["schedules"]}
        self.assertIsNone(by_schedule["minimax-h3"]["adapter"])
        self.assertEqual(
            by_schedule["minimax-h3-turbo-544p"]["adapter"], f"hf:{TURBO_REPO}/{TURBO_544P_FILE}"
        )
        self.assertIn("schedules (base_model):", text)
        self.assertIn("  - minimax-h3: loads no adapter", text)
        self.assertIn("--base-model minimax-h3-turbo-544p` fetches it", text)

    def test_the_catalog_lists_the_packages_for_diffusers_on_an_nvidia_host(self):
        out = self._run(["catalog"])
        rows = {
            (row[0], row[2])
            for row in (line.split() for line in out.splitlines())
            if row[:1] and row[0] in (*PACKAGES, SOURCE)
        }
        self.assertEqual(rows, {(PACKAGE_8BIT, "diffusers"), (PACKAGE_4BIT, "diffusers")})

    def test_a_one_shot_command_passes_the_schedule_to_the_diffusers_backend(self):
        from abstractvision import cli

        # No cache of this machine is read or written while a model name is resolved.
        patcher = patch.object(cli, "ensure_hf_repo_snapshot")
        patcher.start()
        self.addCleanup(patcher.stop)
        parser = cli.build_parser()
        for flag in ("--base-model", "--mflux-base-model"):
            args = parser.parse_args(
                [
                    "t2v",
                    "a fox",
                    "--provider",
                    "diffusers",
                    "--model",
                    PACKAGE_8BIT,
                    flag,
                    "minimax-h3-turbo-544p",
                    "--soundscape",
                    "wind",
                    "--music",
                    "no music",
                    "--no-audio",
                ]
            )
            with self.subTest(flag=flag), tempfile.TemporaryDirectory() as store:
                args.store_dir = store
                manager = cli._build_manager_from_args(args)
                config = manager.backend._cfg
                self.assertEqual(
                    (config.model_id, config.base_model), (PACKAGE_8BIT, "minimax-h3-turbo-544p")
                )
                self.assertEqual(manager.backend._minimax_h3_schedule(), "minimax-h3-turbo-544p")
                self.assertEqual(
                    (args.soundscape, args.music, args.generate_audio), ("wind", "no music", False)
                )
        # A schedule name is a model id the catalog does not resolve: it reaches the backend as it is.
        args = parser.parse_args(
            ["i2v", "--image", "x.png", "--provider", "diffusers", "--model", "minimax-h3-turbo"]
        )
        with tempfile.TemporaryDirectory() as store:
            args.store_dir = store
            backend = cli._build_manager_from_args(args).backend
        self.assertEqual(backend._cfg.model_id, "minimax-h3-turbo")
        self.assertEqual(backend._minimax_h3_schedule(), "minimax-h3-turbo")
        # The key names the recommended package, as `download` does.
        args = parser.parse_args(
            ["t2v", "a fox", "--provider", "diffusers", "--model", "minimax-h3"]
        )
        with tempfile.TemporaryDirectory() as store:
            args.store_dir = store
            self.assertEqual(cli._build_manager_from_args(args).backend._cfg.model_id, PACKAGE_8BIT)

    def test_the_repl_takes_a_schedule_after_the_diffusers_model(self):
        from abstractvision import cli

        commands = iter(
            [
                f"/backend diffusers {PACKAGE_8BIT} cuda:1 minimax-h3-turbo-544p",
                "/config",
                f"/backend diffusers {PACKAGE_8BIT}",
                "/config",
                "/exit",
            ]
        )
        buf = io.StringIO()
        with (
            patch.object(cli, "ensure_hf_repo_snapshot"),
            patch("builtins.input", side_effect=lambda _prompt: next(commands)),
            contextlib.redirect_stdout(buf),
        ):
            self.assertEqual(cli.main(["cli"]), 0)
        first, second = (
            json.loads("{" + block.split("{", 1)[1].rsplit("}", 1)[0] + "}")
            for block in buf.getvalue().split("ok\n")[1:3]
        )
        self.assertEqual(
            (first["model_id"], first["diffusers_device"], first["mflux_base_model"]),
            (PACKAGE_8BIT, "cuda:1", "minimax-h3-turbo-544p"),
        )
        # Without a schedule the one of the earlier command is dropped; the device is kept.
        self.assertEqual((second["diffusers_device"], second["mflux_base_model"]), ("cuda:1", None))


if __name__ == "__main__":
    unittest.main()
