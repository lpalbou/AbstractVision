"""A model id that names a precision (`-8bit`, `-4bit`, `-bf16`) resolves to exactly that package: the package's
cached snapshot, or the not-available refusal when it is not cached, never a cached sibling of another width
or the cached source snapshot."""

from __future__ import annotations

import contextlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from _flux3_package_catalog import flux3_base_package_catalog
from _mlx_gen_route_fixtures import snapshot
from _mlx_gen_versions import setUpModule, tearDownModule  # noqa: F401

MINIMAX_SOURCE = "MiniMaxAI/MiniMax-H3"
MINIMAX_8BIT = "AbstractFramework/minimax-h3-8bit"
MINIMAX_BF16 = "AbstractFramework/minimax-h3-bf16"
WAN_TI2V_SOURCE = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
WAN_TI2V_8BIT = "AbstractFramework/wan2.2-ti2v-5b-diffusers-8bit"
WAN_TI2V_BF16 = "AbstractFramework/wan2.2-ti2v-5b-diffusers-bf16"
WAN_T2V_SOURCE = "Wan-AI/Wan2.2-T2V-A14B-Diffusers"
WAN_T2V_8BIT = "AbstractFramework/wan2.2-t2v-a14b-diffusers-8bit"
WAN_T2V_BF16 = "AbstractFramework/wan2.2-t2v-a14b-diffusers-bf16"
FLUX3_SOURCE = "black-forest-labs/flux-3-image-klein"
FLUX3_BASE_SOURCE = "black-forest-labs/flux-3-image-klein-base"
FLUX3_BF16 = "AbstractFramework/flux-3-image-klein-bf16"
FLUX3_8BIT = "AbstractFramework/flux-3-image-klein-8bit"
FLUX3_BASE_BF16 = "AbstractFramework/flux-3-image-klein-base-bf16"


class ExactVariantCase(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.root = root
        self.cache = root / "hub"
        env = {"HF_HUB_CACHE": str(self.cache), "ABSTRACTVISION_MODEL_DIR": str(root / "legacy")}
        stack.enter_context(patch.dict("os.environ", env, clear=True))
        for module in ("abstractvision.model_cache", "abstractvision.backends.mflux"):
            stack.enter_context(patch(f"{module}.framework_hf_cache_roots", return_value=[]))
        self.stack = stack

    def cache_repo(self, repo_id):
        snap = snapshot(self.cache, repo_id)
        (snap / "model_index.json").write_text("{}", encoding="utf-8")
        return snap

    def with_flux3_base_packages(self):
        self.stack.enter_context(flux3_base_package_catalog(self.root))

    def resolve(self, model):
        from abstractvision.backends.mflux import MFluxBackendConfig, MFluxVisionBackend

        return MFluxVisionBackend(config=MFluxBackendConfig(model=model))._find_configured_model()

    def assert_not_available(self, model):
        from abstractvision.errors import OptionalDependencyMissingError

        with self.assertRaisesRegex(
            OptionalDependencyMissingError,
            rf"^MLX-Gen model preset {model!r} is not available in the Hugging Face cache\.",
        ):
            self.resolve(model)


class TestSixteenBitTails(ExactVariantCase):
    def test_a_bf16_tail_not_cached_is_refused_where_a_sibling_and_the_source_are_cached(self):
        for repo_id in (
            MINIMAX_SOURCE,
            MINIMAX_8BIT,
            WAN_TI2V_SOURCE,
            WAN_TI2V_8BIT,
            WAN_T2V_SOURCE,
            WAN_T2V_8BIT,
        ):
            self.cache_repo(repo_id)
        for model in (
            "minimax-h3-bf16",
            "MiniMax-H3-BF16",
            "wan2.2-ti2v-5b-diffusers-bf16",
            "wan2.2-t2v-a14b-diffusers-bf16",
        ):
            with self.subTest(model=model):
                self.assert_not_available(model)

    def test_a_bf16_tail_runs_its_own_cached_package(self):
        for repo_id in (MINIMAX_SOURCE, MINIMAX_8BIT, WAN_TI2V_8BIT, WAN_T2V_8BIT):
            self.cache_repo(repo_id)
        for model, package, base in (
            ("minimax-h3-bf16", MINIMAX_BF16, "minimax-h3"),
            ("MiniMax-H3-BF16", MINIMAX_BF16, "minimax-h3"),
            (MINIMAX_BF16, MINIMAX_BF16, "minimax-h3"),
            ("wan2.2-ti2v-5b-diffusers-bf16", WAN_TI2V_BF16, "wan2.2-ti2v-5b"),
            ("wan2.2-t2v-a14b-diffusers-bf16", WAN_T2V_BF16, "wan2.2-t2v-a14b"),
        ):
            with self.subTest(model=model):
                snap = self.cache_repo(package)
                self.assertEqual(self.resolve(model), (str(snap), base, 16))

    def test_the_org_qualified_bf16_id_was_already_exact(self):
        self.cache_repo(MINIMAX_8BIT)
        self.assert_not_available(MINIMAX_BF16)

    def test_eight_bit_tails_and_source_ids_resolve_as_before(self):
        source = self.cache_repo(MINIMAX_SOURCE)
        package = self.cache_repo(MINIMAX_8BIT)
        self.assertEqual(self.resolve("minimax-h3-8bit"), (str(package), "minimax-h3", 8))
        self.assertEqual(self.resolve(MINIMAX_SOURCE)[0], str(source))
        self.assert_not_available("minimax-h3-4bit")

    def test_a_bf16_tail_is_never_ambiguous_and_the_key_still_is(self):
        from abstractvision.backends.mflux import _ambiguous_mlx_gen_selector_choices

        for model in (
            "minimax-h3-bf16",
            MINIMAX_BF16,
            "wan2.2-ti2v-5b-diffusers-bf16",
            "minimax-h3-16bit",
        ):
            with self.subTest(model=model):
                self.assertEqual(_ambiguous_mlx_gen_selector_choices(model), ())
        self.assertEqual(
            _ambiguous_mlx_gen_selector_choices("minimax-h3"),
            ("AbstractFramework/minimax-h3-4bit", MINIMAX_8BIT, MINIMAX_BF16),
        )
        # One 8-bit package beside a bfloat16 one leaves the key unambiguous.
        for model in ("wan2.2-t2v-a14b", "wan2.2-i2v-a14b", "wan2.2-ti2v-5b", "Wan-AI/Wan2.2-T2V-A14B"):
            with self.subTest(model=model):
                self.assertEqual(_ambiguous_mlx_gen_selector_choices(model), ())

    def test_the_plugin_passes_a_precision_on_as_the_package_id(self):
        from abstractvision.integrations.abstractcore_plugin import _canonical_mflux_model_id

        for model, expected in (
            ("minimax-h3-bf16", MINIMAX_BF16),
            ("MiniMax-H3-BF16", MINIMAX_BF16),
            (MINIMAX_BF16, MINIMAX_BF16),
            ("wan2.2-ti2v-5b-diffusers-bf16", WAN_TI2V_BF16),
            ("minimax-h3", "minimax-h3"),
        ):
            with self.subTest(model=model):
                self.assertEqual(_canonical_mflux_model_id(model), expected)


class TestFlux3Packages(ExactVariantCase):
    # The distilled packages are the shipped catalog's; the base ones are added for these tests.
    def setUp(self):
        super().setUp()
        self.with_flux3_base_packages()

    def cache_flux3_source(self, repo_id):
        snap = snapshot(self.cache, repo_id)
        (snap / "modular_model_index.json").write_text("{}", encoding="utf-8")
        return snap

    def test_a_bf16_package_not_cached_is_refused_although_the_source_is_cached(self):
        self.cache_flux3_source(FLUX3_SOURCE)
        self.cache_flux3_source(FLUX3_BASE_SOURCE)
        self.cache_repo(FLUX3_8BIT)
        for model in (
            "flux-3-image-klein-bf16",
            FLUX3_BF16,
            FLUX3_BF16.lower(),
            "flux-3-image-klein-base-bf16",
            FLUX3_BASE_BF16,
        ):
            with self.subTest(model=model):
                self.assert_not_available(model)

    def test_a_cached_bf16_package_runs_as_itself(self):
        self.cache_flux3_source(FLUX3_SOURCE)
        for model, package, base in (
            ("flux-3-image-klein-bf16", FLUX3_BF16, "flux3-image-klein"),
            (FLUX3_BF16, FLUX3_BF16, "flux3-image-klein"),
            ("flux-3-image-klein-base-bf16", FLUX3_BASE_BF16, "flux3-image-klein-base"),
        ):
            with self.subTest(model=model):
                snap = self.cache_repo(package)
                self.assertEqual(self.resolve(model), (str(snap), base, 16))

    def test_the_source_id_keeps_running_the_cached_source(self):
        source = self.cache_flux3_source(FLUX3_SOURCE)
        self.cache_repo(FLUX3_8BIT)
        path, base, _bits = self.resolve(FLUX3_SOURCE)
        self.assertEqual((path, base), (str(source), "flux3-image-klein"))

    def test_the_plugin_passes_the_bf16_tail_on_as_the_package_id(self):
        from abstractvision.integrations.abstractcore_plugin import _canonical_mflux_model_id

        self.assertEqual(_canonical_mflux_model_id("flux-3-image-klein-bf16"), FLUX3_BF16)
        self.assertEqual(_canonical_mflux_model_id(FLUX3_BF16), FLUX3_BF16)


if __name__ == "__main__":
    unittest.main()
