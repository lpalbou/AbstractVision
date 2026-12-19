"""Wan 2.2 in the catalog for the Diffusers backend: the rows of the AbstractFramework packages
beside the MLX-Gen ones on the same repositories, the tasks either backend serves, the download
presets, their selection on each host, the cache check and the CLI wiring.

No network, no weights and no torch: the Hub listing is the repositories' real file names, served
by a stand-in, and the snapshots are folders of config files."""

from __future__ import annotations

import contextlib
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

TI2V, T2V, I2V = "wan2.2-ti2v-5b", "wan2.2-t2v-a14b", "wan2.2-i2v-a14b"
# Catalog entry, official Diffusers repository and the tasks the torch pipeline runs, per key.
MODELS = {
    TI2V: (
        "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        ("image_to_video", "text_to_video"),
    ),
    T2V: ("Wan-AI/Wan2.2-T2V-A14B", "Wan-AI/Wan2.2-T2V-A14B-Diffusers", ("text_to_video",)),
    I2V: ("Wan-AI/Wan2.2-I2V-A14B", "Wan-AI/Wan2.2-I2V-A14B-Diffusers", ("image_to_video",)),
}
DIFFUSERS_FLOOR = "0.35.0"


def _package(key, suffix):
    return f"AbstractFramework/{key}-diffusers-{suffix}"


# AbstractFramework/wan2.2-t2v-a14b-diffusers-8bit as the Hub lists it (fewer weight shards).
PACKAGE_HUB_FILES = (
    ".gitattributes",
    "README.md",
    "model_index.json",
    "scheduler/scheduler_config.json",
    "text_encoder/config.json",
    "text_encoder/model-00001-of-00003.safetensors",
    "text_encoder/model-00002-of-00003.safetensors",
    "text_encoder/model.safetensors.index.json",
    "tokenizer/tokenizer.json",
    "tokenizer/tokenizer_config.json",
    "transformer/0.safetensors",
    "transformer/1.safetensors",
    "transformer/model.safetensors.index.json",
    "transformer_2/0.safetensors",
    "transformer_2/1.safetensors",
    "transformer_2/model.safetensors.index.json",
    "vae/0.safetensors",
    "vae/model.safetensors.index.json",
    "validation/t2v-clean/contact-sheet.png",
    "validation/t2v-clean/metrics.json",
    "validation/t2v-clean/prepared-bf16.mp4",
)
# Wan-AI/Wan2.2-T2V-A14B-Diffusers: the same component folders, and what no engine reads.
OFFICIAL_HUB_FILES = (
    ".gitattributes",
    "README.md",
    "assets/logo.png",
    "examples/i2v_input.JPG",
    "model_index.json",
    "scheduler/scheduler_config.json",
    "text_encoder/config.json",
    "text_encoder/model-00001-of-00003.safetensors",
    "text_encoder/model.safetensors.index.json",
    "tokenizer/special_tokens_map.json",
    "tokenizer/spiece.model",
    "tokenizer/tokenizer.json",
    "tokenizer/tokenizer_config.json",
    "transformer/config.json",
    "transformer/diffusion_pytorch_model-00001-of-00012.safetensors",
    "transformer/diffusion_pytorch_model.safetensors.index.json",
    "transformer_2/config.json",
    "transformer_2/diffusion_pytorch_model-00001-of-00012.safetensors",
    "transformer_2/diffusion_pytorch_model.safetensors.index.json",
    "vae/config.json",
    "vae/diffusion_pytorch_model.safetensors",
)
NEVER_FETCHED = (
    ".gitattributes",
    "assets/logo.png",
    "examples/i2v_input.JPG",
    "validation/t2v-clean/contact-sheet.png",
    "validation/t2v-clean/metrics.json",
    "validation/t2v-clean/prepared-bf16.mp4",
)
A14B_INDEX = {
    "_class_name": "WanPipeline",
    "_diffusers_version": "0.35.0.dev0",
    "boundary_ratio": 0.875,
    "scheduler": ["diffusers", "UniPCMultistepScheduler"],
    "text_encoder": ["transformers", "UMT5EncoderModel"],
    "tokenizer": ["transformers", "T5TokenizerFast"],
    "transformer": ["diffusers", "WanTransformer3DModel"],
    "transformer_2": ["diffusers", "WanTransformer3DModel"],
    "vae": ["diffusers", "AutoencoderKLWan"],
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


class TestWanCatalogEntries(unittest.TestCase):
    def test_each_package_has_a_diffusers_row_beside_its_mlx_gen_row(self):
        for key, (model_id, official, _tasks) in MODELS.items():
            spec = _registry().get(model_id)
            rows = {engine: {} for engine in ("mlx-gen", "diffusers")}
            for download in spec.downloads:
                rows[download.engine][download.repo_id] = download
            eight, bf16 = _package(key, "8bit"), _package(key, "bf16")
            with self.subTest(key=key):
                self.assertEqual(list(rows["diffusers"]), [eight, bf16, official])
                self.assertEqual(set(rows["mlx-gen"]), set(rows["diffusers"]))
                for repo_id, torch_row in rows["diffusers"].items():
                    mlx_row = rows["mlx-gen"][repo_id]
                    self.assertEqual((torch_row.target, torch_row.key), ("diffusers", key))
                    # The same repository: the same width, access and source.
                    for field in ("bits", "gated", "explicit_download", "source"):
                        self.assertEqual(getattr(torch_row, field), getattr(mlx_row, field), field)
                    self.assertEqual(torch_row.bits, 8 if repo_id == eight else 16)
                    self.assertFalse(torch_row.gated or torch_row.explicit_download)
                    # The Diffusers engine recommends the 8-bit package; MLX-Gen recommends none.
                    self.assertEqual(torch_row.recommended, repo_id == eight)
                    self.assertFalse(mlx_row.recommended)
                    # Every name of a row resolves to the one parent entry.
                    self.assertEqual(_registry().get(repo_id).model_id, model_id)

    def test_the_notes_name_the_practical_row_and_state_no_memory_figure_and_no_speed(self):
        for key, (model_id, official, _tasks) in MODELS.items():
            spec = _registry().get(model_id)
            notes = {d.repo_id: d.notes for d in spec.downloads if d.engine == "diffusers"}
            with self.subTest(key=key):
                for text in (spec.notes, *notes.values()):
                    # A card is named by its size; nothing says what a run takes.
                    plain = text.replace("16 GB card", "card")
                    self.assertNotRegex(
                        plain, r"\d+(\.\d+)?\s*(GB|GiB|MB|s/step|seconds|minutes)\b"
                    )
                self.assertIn("NVIDIA", spec.notes)
                self.assertIn("practical row on a 16 GB card", notes[_package(key, "8bit")])
                if key != TI2V:
                    # The official A14B repositories store float32: the notes say which row to take.
                    self.assertIn("float32", notes[official])
                    self.assertIn("the 8-bit package is the practical row", notes[official])
                    self.assertIn("the 8-bit package is the practical download", spec.notes)

    def test_either_backend_serves_the_tasks_the_torch_pipeline_runs(self):
        expected = {
            TI2V: {"text_to_video": "0.18.7", "image_to_video": "0.18.7"},
            T2V: {"text_to_video": "0.18.8"},
            I2V: {"image_to_video": "0.18.8"},
        }
        for key, (model_id, _official, tasks) in MODELS.items():
            spec = _registry().get(model_id)
            with self.subTest(key=key):
                self.assertEqual(sorted(expected[key]), sorted(tasks))
                for task, floor in expected[key].items():
                    self.assertEqual(
                        spec.tasks[task].requires,
                        {
                            "backend": "mlx-gen",
                            "min_runtime_version": floor,
                            "alternatives": [
                                {"backend": "diffusers", "min_runtime_version": DIFFUSERS_FLOOR}
                            ],
                        },
                    )
        # Video-to-video stays a task of MLX-Gen alone.
        video_to_video = _registry().get(MODELS[T2V][0]).tasks["video_to_video"]
        self.assertEqual(video_to_video.requires["backend"], "mlx-gen")
        self.assertNotIn("alternatives", video_to_video.requires)

    def test_the_diffusers_backend_lists_the_tasks_of_each_model_by_any_of_its_names(self):
        from abstractvision.backends import wan_torch
        from abstractvision.backends.huggingface_diffusers import (
            HuggingFaceDiffusersBackendConfig,
            HuggingFaceDiffusersVisionBackend,
        )

        self.assertEqual(wan_torch.DIFFUSERS_FLOOR, DIFFUSERS_FLOOR)
        self.assertEqual(sorted(wan_torch.WAN_KINDS), sorted(MODELS))
        backend = HuggingFaceDiffusersVisionBackend(
            config=HuggingFaceDiffusersBackendConfig(model_id="runwayml/stable-diffusion-v1-5")
        )
        with (
            patch.object(type(backend), "_resolve_snapshot_dir", return_value=None),
            patch.object(type(backend), "_resolve_any_snapshot_dir", return_value=None),
        ):
            for key, (model_id, official, tasks) in MODELS.items():
                names = (key, model_id, official, _package(key, "8bit"), _package(key, "bf16"))
                for name in names:
                    with self.subTest(name=name):
                        self.assertEqual(backend._wan_kind(name).key, key)
                        self.assertEqual(backend._supported_task_names(name), list(tasks))
                        self.assertEqual(backend._own_video_tasks(name), tasks)
            # Wan 2.1 and the other vendor video models stay closed on this backend.
            for name in ("Wan-AI/Wan2.1-VACE-1.3B-diffusers", "Lightricks/LTX-Video"):
                self.assertIsNone(backend._wan_kind(name), name)
                self.assertEqual(backend._own_video_tasks(name), ())


class TestWanDownloadPresets(unittest.TestCase):
    def test_each_repository_has_one_preset_per_engine(self):
        for key, (_model_id, official, _tasks) in MODELS.items():
            for repo_id in (_package(key, "8bit"), _package(key, "bf16"), official):
                found = sorted(
                    (p.engine, p.target) for p in md._all_presets() if p.repo_id == repo_id
                )
                self.assertEqual(found, [("diffusers", "diffusers"), ("mlx-gen", "mlx")], repo_id)

    def test_a_diffusers_preset_keeps_the_access_and_rank_of_its_repository(self):
        for key, (model_id, official, _tasks) in MODELS.items():
            for suffix, bits in (("8bit", 8), ("bf16", 16)):
                repo_id = _package(key, suffix)
                torch_preset, mlx_preset = _preset(repo_id), _preset(repo_id, "mlx-gen")
                with self.subTest(repo_id=repo_id):
                    self.assertEqual(
                        (torch_preset.key, torch_preset.quantization_bits), (key, bits)
                    )
                    self.assertEqual(torch_preset.upstream_repo_id, model_id)
                    self.assertFalse(torch_preset.gated or torch_preset.explicit_download)
                    self.assertEqual(torch_preset.license_name, mlx_preset.license_name)
                    self.assertEqual(torch_preset.recommended, bits == 8)
                    self.assertEqual(torch_preset.source_priority, mlx_preset.source_priority)
                    self.assertNotEqual(torch_preset.local_dir_name, mlx_preset.local_dir_name)
            # The official repository ranks after the packages.
            self.assertGreater(
                _preset(official).source_priority, _preset(_package(key, "bf16")).source_priority
            )

    def test_the_patterns_select_the_index_and_the_component_folders_of_a_repository(self):
        preset = _preset(_package(T2V, "8bit"))
        self.assertEqual(preset.allow_patterns, md._WAN_DIFFUSERS_PATTERNS)
        for key, (_model_id, official, _tasks) in MODELS.items():
            for repo_id in (_package(key, "8bit"), _package(key, "bf16"), official):
                self.assertEqual(_preset(repo_id).allow_patterns, preset.allow_patterns, repo_id)
        # MLX-Gen's rows of the same repositories keep their own patterns.
        self.assertNotEqual(
            _preset(_package(T2V, "8bit"), "mlx-gen").allow_patterns, preset.allow_patterns
        )
        allow, ignore = md.preset_download_patterns(preset)
        self.assertIsNone(ignore)
        for files in (PACKAGE_HUB_FILES, OFFICIAL_HUB_FILES):
            self.assertEqual(_selected(files, allow), sorted(set(files) - set(NEVER_FETCHED)))

    @unittest.skipUnless(_HUB, "huggingface_hub is not installed")
    def test_the_download_plan_fetches_what_the_pipeline_reads_and_nothing_else(self):
        for repo_id, files in (
            (_package(T2V, "8bit"), PACKAGE_HUB_FILES),
            (MODELS[T2V][1], OFFICIAL_HUB_FILES),
        ):
            siblings = [
                SimpleNamespace(rfilename=name, size=1000 + i, blob_id=f"blob{i:04d}", lfs=None)
                for i, name in enumerate(files)
            ]

            class _Api:
                def model_info(self, repo_id, siblings=siblings, **_kwargs):
                    return SimpleNamespace(sha="c0ffee", siblings=siblings, gated=False)

            # The trim asks for the fp16 weights on an NVIDIA host; these repositories ship none.
            for profile in ("cuda", "cpu"):
                with (
                    tempfile.TemporaryDirectory() as cache,
                    tempfile.TemporaryDirectory() as legacy,
                ):
                    env = {"HF_HUB_CACHE": cache, "ABSTRACTVISION_MODEL_DIR": legacy}
                    with (
                        patch.dict("os.environ", env, clear=True),
                        patch("huggingface_hub.HfApi", _Api),
                        patch.object(md, "_hub_json", return_value=A14B_INDEX),
                        _profile(profile),
                    ):
                        plan = md.plan_model_preset_download(_preset(repo_id))
                with self.subTest(repo_id=repo_id, profile=profile):
                    self.assertEqual([part.role for part in plan.parts], ["package"])
                    package = plan.parts[0].plan
                    self.assertEqual(
                        sorted(f.name for f in package.files),
                        sorted(set(files) - set(NEVER_FETCHED)),
                    )
                    self.assertFalse(package.gated)

    def test_the_default_listing_shows_the_8_bit_packages_and_all_shows_the_rest(self):
        every = {
            repo_id
            for key, (_model_id, official, _tasks) in MODELS.items()
            for repo_id in (_package(key, "8bit"), _package(key, "bf16"), official)
        }
        eight = {_package(key, "8bit") for key in MODELS}

        def listed(**kwargs):
            return {(p.repo_id, p.engine) for p in md.model_presets(**kwargs) if p.repo_id in every}

        for profile in ("cuda", "cpu"):
            with _profile(profile):
                self.assertEqual(listed(), {(repo_id, "diffusers") for repo_id in eight})
                self.assertEqual(
                    listed(include_non_8bit=True), {(repo_id, "diffusers") for repo_id in every}
                )
        with _profile("apple-silicon"):
            # MLX-Gen's rows are listed as before, the Diffusers ones beside them.
            self.assertEqual(
                listed(),
                {(repo_id, engine) for repo_id in eight for engine in ("mlx-gen", "diffusers")},
            )


class TestWanPresetSelection(unittest.TestCase):
    """On a host without MLX the names of a Wan 2.2 model select the recommended 8-bit package of
    the Diffusers engine, `--bits 16` the BF16 one, and a repository named by its id is that
    repository. On Apple silicon the MLX-Gen rows answer as before."""

    def test_the_names_of_a_model_select_the_8_bit_package_where_mlx_is_not_the_engine(self):
        for profile in ("cuda", "cpu"):
            for key, (model_id, _official, _tasks) in MODELS.items():
                for name in (key, model_id):
                    with self.subTest(profile=profile, name=name), _profile(profile):
                        chosen = md.select_download_preset(name)
                        self.assertEqual(
                            (chosen.repo_id, chosen.engine), (_package(key, "8bit"), "diffusers")
                        )
                        chosen = md.select_download_preset(name, bits=16)
                        self.assertEqual(chosen.repo_id, _package(key, "bf16"))
                        with self.assertRaisesRegex(ValueError, "No 4-bit package"):
                            md.select_download_preset(name, bits=4)

    def test_an_official_repository_is_selected_by_its_id(self):
        for profile in ("cuda", "cpu"):
            with _profile(profile):
                # The A14B repositories are not the ids of their catalog entries.
                for key in (T2V, I2V):
                    official = MODELS[key][1]
                    chosen = md.select_download_preset(official)
                    self.assertEqual((chosen.repo_id, chosen.engine), (official, "diffusers"))
                # TI2V-5B's repository is its entry's id: the id alone names the model.
                official = MODELS[TI2V][1]
                chosen = md.select_download_preset(official, allow_non_8bit=True)
                self.assertEqual((chosen.repo_id, chosen.engine), (official, "diffusers"))
                self.assertEqual(
                    md.download_command(official, engine="diffusers"),
                    f"abstractvision download {official} --allow-non-8bit",
                )

    def test_the_diffusers_provider_selects_its_rows_on_every_host(self):
        for profile in ("apple-silicon", "cuda", "cpu"):
            with _profile(profile):
                for key, (_model_id, official, _tasks) in MODELS.items():
                    for name, expected in (
                        (key, _package(key, "8bit")),
                        (official, official),
                        (_package(key, "bf16"), _package(key, "bf16")),
                        (f"{key}-diffusers-8bit", _package(key, "8bit")),
                    ):
                        with self.subTest(profile=profile, name=name):
                            chosen = md.select_download_preset(name, engine="diffusers")
                            self.assertEqual(
                                (chosen.repo_id, chosen.engine, chosen.target),
                                (expected, "diffusers", "diffusers"),
                            )
                            # What the one-shot commands resolve `--model` with.
                            cached = md.find_model_preset(
                                name, target="diffusers", engine="diffusers", require_8bit=False
                            )
                            self.assertEqual(cached.repo_id, expected)

    def test_apple_silicon_keeps_the_answers_of_the_mlx_gen_rows(self):
        with _profile("apple-silicon"):
            for key, (model_id, _official, _tasks) in MODELS.items():
                with self.subTest(key=key):
                    with self.assertRaisesRegex(ValueError, "names several MLX-Gen packages"):
                        md.select_download_preset(key)
                    for suffix in ("8bit", "bf16"):
                        chosen = md.select_download_preset(_package(key, suffix))
                        self.assertEqual(
                            (chosen.repo_id, chosen.engine), (_package(key, suffix), "mlx-gen")
                        )
                    chosen = md.select_download_preset(model_id, bits=16)
                    self.assertEqual(
                        (chosen.repo_id, chosen.engine), (_package(key, "bf16"), "mlx-gen")
                    )

    def test_download_command_names_what_selects_the_repository(self):
        eight = _package(I2V, "8bit")
        with _profile("cuda"):
            for repo_id in (eight, _package(I2V, "bf16"), MODELS[I2V][1]):
                self.assertEqual(
                    md.download_command(repo_id, engine="diffusers"),
                    f"abstractvision download {repo_id}",
                )
            self.assertEqual(
                md.download_command(eight, engine="mlx-gen"),
                f"abstractvision download {eight} --provider mlx-gen",
            )
            # A Wan package has no schedule to name.
            with self.assertRaisesRegex(ValueError, "not a catalog package with schedules"):
                md.download_command(eight, engine="diffusers", base_model="minimax-h3-turbo")
        with _profile("apple-silicon"):
            # Where the host would pick the MLX-Gen row, the command names the provider.
            self.assertEqual(
                md.download_command(eight, engine="diffusers"),
                f"abstractvision download {eight} --provider diffusers",
            )
            self.assertEqual(md.download_command(eight), f"abstractvision download {eight}")


class TestWanSnapshots(unittest.TestCase):
    # A package's layout: the index, and each component as config files and weight files.
    COMPLETE = {
        "model_index.json": json.dumps(A14B_INDEX),
        "scheduler/scheduler_config.json": "{}",
        "text_encoder/config.json": "{}",
        "text_encoder/model.safetensors": b"weights",
        "tokenizer/tokenizer.json": "{}",
        "transformer/0.safetensors": b"weights",
        "transformer/model.safetensors.index.json": json.dumps(
            {"metadata": {"quantization_level": "8"}, "weight_map": {"a": "0.safetensors"}}
        ),
        "transformer_2/0.safetensors": b"weights",
        "transformer_2/model.safetensors.index.json": json.dumps(
            {"metadata": {"quantization_level": "8"}, "weight_map": {"a": "0.safetensors"}}
        ),
        "vae/0.safetensors": b"weights",
        "vae/model.safetensors.index.json": json.dumps({"weight_map": {"a": "0.safetensors"}}),
    }

    def _snapshot(self, cache, files, repo_id):
        from abstractvision.model_cache import import_directory_to_hf_cache

        with tempfile.TemporaryDirectory() as src:
            for name, content in files.items():
                path = Path(src) / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content.encode() if isinstance(content, str) else content)
            return import_directory_to_hf_cache(
                Path(src), repo_id=repo_id, cache_dir=cache, cleanup_source=False
            )

    def test_a_cached_package_is_cached_for_both_rows_without_a_gap(self):
        from abstractvision.model_cache import is_diffusers_snapshot, resolve_hf_repo_snapshot
        from abstractvision.model_inventory import local_cache_state

        repo_id = _package(T2V, "8bit")
        preset = _preset(repo_id)
        required, weights = md.snapshot_requirements_for_preset(preset)
        self.assertEqual((required, weights), ((is_diffusers_snapshot,), True))
        with (
            tempfile.TemporaryDirectory() as cache,
            patch.dict("os.environ", {"HF_HUB_CACHE": cache}, clear=True),
        ):
            snapshot = self._snapshot(cache, self.COMPLETE, repo_id)
            self.assertEqual(
                resolve_hf_repo_snapshot(
                    repo_id, cache_dir=cache, required_files=required, require_weight_files=weights
                ),
                snapshot,
            )
            state = local_cache_state(preset, extra_roots=())
            mlx_state = local_cache_state(_preset(repo_id, "mlx-gen"), extra_roots=())
            # The other package of the model is another repository.
            other = local_cache_state(_preset(_package(T2V, "bf16")), extra_roots=())
        self.assertEqual((state.state, state.gaps), ("cached", ()))
        self.assertEqual((mlx_state.state, mlx_state.gaps), ("cached", ()))
        self.assertEqual(other.state, "absent")

    def test_a_weight_file_an_index_names_and_the_cache_lacks_is_a_gap(self):
        from abstractvision.model_inventory import local_cache_state

        repo_id = _package(T2V, "8bit")
        files = dict(self.COMPLETE)
        files["transformer_2/model.safetensors.index.json"] = json.dumps(
            {"weight_map": {"a": "0.safetensors", "b": "1.safetensors"}}
        )
        with (
            tempfile.TemporaryDirectory() as cache,
            patch.dict("os.environ", {"HF_HUB_CACHE": cache}, clear=True),
        ):
            self._snapshot(cache, files, repo_id)
            state = local_cache_state(_preset(repo_id), extra_roots=())
        self.assertEqual(state.state, "incomplete")
        self.assertTrue(any("1.safetensors" in gap for gap in state.gaps), state.gaps)

    def test_a_component_folder_the_index_names_and_the_cache_lacks_is_a_gap(self):
        from abstractvision.model_inventory import local_cache_state

        repo_id = _package(T2V, "8bit")
        files = {
            name: content
            for name, content in self.COMPLETE.items()
            if not name.startswith("transformer_2/")
        }
        with (
            tempfile.TemporaryDirectory() as cache,
            patch.dict("os.environ", {"HF_HUB_CACHE": cache}, clear=True),
        ):
            self._snapshot(cache, files, repo_id)
            state = local_cache_state(_preset(repo_id), extra_roots=())
            # A one-transformer model's index names no second transformer: nothing is missing.
            single = dict(files)
            single["model_index.json"] = json.dumps({**A14B_INDEX, "transformer_2": [None, None]})
            self._snapshot(cache, single, _package(TI2V, "8bit"))
            single_state = local_cache_state(_preset(_package(TI2V, "8bit")), extra_roots=())
        self.assertEqual(state.state, "incomplete")
        self.assertEqual(state.gaps, ("model_index.json names transformer_2, not in the snapshot",))
        self.assertEqual((single_state.state, single_state.gaps), ("cached", ()))

    @unittest.skipUnless(_TORCH_STACK, "torch and diffusers are not installed")
    def test_the_listing_gives_the_three_memory_modes_of_the_torch_pipeline(self):
        from abstractvision.model_inventory import _diffusers_memory_modes

        _diffusers_memory_modes.cache_clear()
        self.addCleanup(_diffusers_memory_modes.cache_clear)
        with patch.dict("os.environ", {"ABSTRACTVISION_DIFFUSERS_DEVICE": "cpu"}):
            for key, (_model_id, official, _tasks) in MODELS.items():
                for repo_id in (_package(key, "8bit"), official):
                    self.assertEqual(
                        _diffusers_memory_modes(repo_id), ("default", "low", "lowest"), repo_id
                    )


class TestWanCli(unittest.TestCase):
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

    def test_show_model_lists_both_engines_and_the_alternative_backend(self):
        model_id, official, _tasks = MODELS[T2V]
        payload = json.loads(self._run(["show-model", model_id, "--json"]))
        rows = sorted((d["engine"], d["repo_id"]) for d in payload["downloads"])
        self.assertEqual(
            rows,
            sorted(
                (engine, repo_id)
                for engine in ("diffusers", "mlx-gen")
                for repo_id in (_package(T2V, "8bit"), _package(T2V, "bf16"), official)
            ),
        )
        self.assertEqual(
            payload["task_specs"]["text_to_video"]["requires"]["alternatives"],
            [{"backend": "diffusers", "min_runtime_version": DIFFUSERS_FLOOR}],
        )
        self.assertNotIn("alternatives", payload["task_specs"]["video_to_video"]["requires"])
        # A Wan model has no schedule.
        self.assertFalse(payload.get("schedules"))
        self.assertNotIn("schedules (base_model):", self._run(["show-model", model_id]))

    def test_the_catalog_lists_the_8_bit_packages_for_diffusers_on_an_nvidia_host(self):
        out = self._run(["catalog"])
        every = {
            repo_id
            for key, (_model_id, official, _tasks) in MODELS.items()
            for repo_id in (_package(key, "8bit"), _package(key, "bf16"), official)
        }
        rows = {
            (row[0], row[2])
            for row in (line.split() for line in out.splitlines())
            if row[:1] and row[0] in every
        }
        self.assertEqual(rows, {(_package(key, "8bit"), "diffusers") for key in MODELS})

    def test_the_one_shot_commands_configure_the_diffusers_backend_with_a_wan_model(self):
        from abstractvision import cli

        # No cache of this machine is read or written while a model name is resolved.
        patcher = patch.object(cli, "ensure_hf_repo_snapshot")
        patcher.start()
        self.addCleanup(patcher.stop)
        parser = cli.build_parser()
        cases = (
            # The key names the recommended package, as `download` does.
            (["t2v", "a fox", "--model", T2V], _package(T2V, "8bit"), T2V),
            (["i2v", "--image", "x.png", "--model", I2V], _package(I2V, "8bit"), I2V),
            (["i2v", "--image", "x.png", "--model", _package(TI2V, "bf16")], None, TI2V),
            (["t2v", "a fox", "--model", MODELS[T2V][1]], None, T2V),
        )
        for argv, expected, key in cases:
            args = parser.parse_args([*argv, "--provider", "diffusers", "--flow-shift", "4.0"])
            with self.subTest(argv=argv), tempfile.TemporaryDirectory() as store:
                args.store_dir = store
                backend = cli._build_manager_from_args(args).backend
                self.assertEqual(backend._cfg.model_id, expected or argv[-1])
                with (
                    patch.object(type(backend), "_resolve_snapshot_dir", return_value=None),
                    patch.object(type(backend), "_resolve_any_snapshot_dir", return_value=None),
                ):
                    self.assertEqual(backend._wan_kind().key, key)
                    self.assertEqual(backend._own_video_tasks(), MODELS[key][2])
                self.assertEqual(args.flow_shift, 4.0)

    def test_the_repl_passes_the_typed_video_options_as_fields(self):
        from abstractvision import cli

        # The flags as typed, and `extra` as the commands build it (scalars coerced).
        flags = {"soundscape": "wind", "music": "no"}
        extra = {
            "flow_shift": 4.0,
            "soundscape": "wind",
            "music": False,
            "audio_shift": 3.0,
            "no_audio": True,
            "max_sequence_length": 256,
        }
        self.assertEqual(
            cli._repl_video_options(flags, extra),
            {
                "flow_shift": 4.0,
                "soundscape": "wind",
                # A section is the text as typed, not the boolean `extra` made of it.
                "music": "no",
                "audio_shift": 3.0,
                "generate_audio": False,
            },
        )
        # What is no typed field stays in `extra`, for the backend to read or refuse by name.
        self.assertEqual(extra, {"max_sequence_length": 256})
        # `--no-audio` followed by a word took that word as its value: it is left for the backend.
        taken = {"no_audio": "a"}
        self.assertEqual(cli._repl_video_options({}, taken), {})
        self.assertEqual(taken, {"no_audio": "a"})

        calls = []

        class _Manager:
            def generate_video(self, prompt, **kwargs):
                calls.append(("t2v", prompt, kwargs))
                raise RuntimeError("stop here")

            def image_to_video(self, image, **kwargs):
                calls.append(("i2v", kwargs.get("prompt"), kwargs))
                raise RuntimeError("stop here")

        with tempfile.TemporaryDirectory() as tmp:
            picture = Path(tmp) / "first.png"
            picture.write_bytes(b"png")
            commands = iter(
                [
                    "/t2v a fox --flow-shift 4.0 --soundscape wind --no-progress --no-audio",
                    f"/i2v --image {picture.as_posix()} it turns --flow-shift 2.5 --no-progress",
                    "/exit",
                ]
            )
            with (
                patch.object(cli, "_build_manager_from_state", return_value=_Manager()),
                patch("builtins.input", side_effect=lambda _prompt: next(commands)),
                contextlib.redirect_stdout(io.StringIO()),
            ):
                self.assertEqual(cli.main(["cli"]), 0)
        self.assertEqual([call[:2] for call in calls], [("t2v", "a fox"), ("i2v", "it turns")])
        first, second = calls[0][2], calls[1][2]
        self.assertEqual(
            (first["flow_shift"], first["soundscape"], first["generate_audio"]),
            (4.0, "wind", False),
        )
        self.assertNotIn("flow_shift", first["extra"])
        self.assertNotIn("no_audio", first["extra"])
        self.assertEqual(second["flow_shift"], 2.5)
        self.assertNotIn("generate_audio", second)


if __name__ == "__main__":
    unittest.main()
