"""Which backend a bare model name binds to when one repository serves both MLX-Gen and Diffusers.

A cached repository the catalog lists for both engines (the official FLUX.3 and Wan 2.2 snapshots)
binds to MLX-Gen only where the MLX-Gen runtime is installed, on any platform; without it, it binds to
the Diffusers route under the repository id, whichever spelling the catalog accepts named it. Explicit `mlx-gen/` and `diffusers/` prefixes keep winning, and a repository
listed for MLX-Gen only binds to MLX-Gen whether or not the runtime is installed.

All of it holds with the AbstractFramework packages the catalog lists beside the official FLUX.3 rows: the key
selects a package on MLX-Gen, and still names the official repository the Diffusers route serves. A package binds
to MLX-Gen. The same holds once the base checkpoint lists packages too.

The image packages the catalog also lists for Diffusers on NVIDIA hosts (`"profiles": ["cuda"]`), and the
video repositories (MiniMax-H3, Wan 2.2), whose Diffusers pipelines run on NVIDIA cards, are shared
repositories there and nowhere else, so every test names the host profile it describes: an NVIDIA host
unless it says otherwise.
"""

import contextlib
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

from abstractvision import model_downloads  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _flux3_package_catalog import flux3_base_package_catalog, package_id  # noqa: E402

FLUX3 = "black-forest-labs/flux-3-image-klein"
FLUX3_KEY = "flux3-image-klein"
# Every spelling the catalog accepts for the one repository: the key, the id, the id in another case.
FLUX3_SPELLINGS = (FLUX3_KEY, FLUX3, FLUX3.upper())
PLATFORMS = ("darwin", "linux", "win32")
FLUX2_PACKAGE = "AbstractFramework/flux.2-klein-4b-8bit"
WAN_TI2V = "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
MLX_GEN_RUNTIME_NAMES = {"mlx-gen", "mlx_gen", "mflux", "mlxgen"}
CATALOG_ASSET = SRC_DIR / "abstractvision" / "assets" / "vision_model_capabilities.json"


def _make_snapshot(cache_root: Path, repo_id: str, files) -> None:
    repo_dir = cache_root / f"models--{repo_id.replace('/', '--')}"
    snapshot = repo_dir / "snapshots" / "3b767ff9"
    for name in files:
        path = snapshot / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"{}" if name.endswith(".json") else b"x")
    (repo_dir / "refs").mkdir(parents=True, exist_ok=True)
    (repo_dir / "refs" / "main").write_text("3b767ff9", encoding="utf-8")


def _catalog_with_flux3(directory: Path):
    """The shipped catalog, with a FLUX.3 entry added when it does not list one: both engines on the
    official repository."""
    data = json.loads(CATALOG_ASSET.read_text(encoding="utf-8"))
    if FLUX3 in data["models"]:
        return None
    entry = copy.deepcopy(data["models"]["black-forest-labs/FLUX.2-klein-4B"])
    entry["downloads"] = [
        {
            "key": "flux3-image-klein",
            "engine": engine,
            "target": target,
            "bits": 16,
            "repo_id": FLUX3,
            "source": "official",
            "gated": True,
        }
        for engine, target in (("mlx-gen", "mlx"), ("diffusers", "diffusers"))
    ]
    data["models"][FLUX3] = entry
    path = directory / "vision_model_capabilities.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


class TestSharedRepositoryBinding(unittest.TestCase):
    # What _shared_repository_for_diffusers answers for each name of the FLUX.3 checkpoints and packages.
    SHARED_REPOSITORY = {
        FLUX3_KEY: FLUX3,
        FLUX3: FLUX3,
        FLUX3.upper(): FLUX3,
        "flux3-image-klein-base": f"{FLUX3}-base",
        f"{FLUX3}-base": f"{FLUX3}-base",
        **{package_id("flux-3-image-klein", suffix): None for suffix in ("8bit", "4bit", "bf16")},
        **{f"flux-3-image-klein-{suffix}": None for suffix in ("8bit", "4bit", "bf16")},
    }
    PACKAGES = tuple(package_id("flux-3-image-klein", suffix) for suffix in ("8bit", "4bit", "bf16"))

    def setUp(self):
        from abstractvision.integrations.abstractcore_plugin import _AbstractVisionCapability

        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        cache = root / "hub"
        self.cache = cache
        _make_snapshot(
            cache,
            FLUX3,
            (
                "modular_model_index.json",
                "transformer/config.json",
                "transformer/diffusion_pytorch_model-00001-of-00003.safetensors",
                "text_encoder/config.json",
                "text_encoder/model-00001-of-00002.safetensors",
                "vae/config.json",
                "vae/diffusion_pytorch_model.safetensors",
            ),
        )
        _make_snapshot(cache, FLUX2_PACKAGE, ("transformer/0.safetensors",))
        _make_snapshot(
            cache, WAN_TI2V, ("model_index.json", "transformer/diffusion_pytorch_model.safetensors")
        )
        env = {"HF_HUB_CACHE": str(cache), "ABSTRACTVISION_MODEL_DIR": str(root / "legacy")}
        catalog = _catalog_with_flux3(root)
        if catalog is not None:
            env["ABSTRACTVISION_MODEL_CAPABILITIES_PATH"] = str(catalog)
        stack.enter_context(patch.dict("os.environ", env, clear=True))
        stack.enter_context(
            patch("abstractvision.model_cache.framework_hf_cache_roots", return_value=[])
        )
        model_downloads._all_presets.cache_clear()
        stack.callback(model_downloads._all_presets.cache_clear)

        class _Owner:
            config = {}

        self.mlx_gen_backend = object()
        self.diffusers_backend = object()
        self.cap = _AbstractVisionCapability(_Owner())
        self.cap._make_mflux_backend = lambda **kwargs: self.mlx_gen_backend
        self.cap._make_diffusers_backend = lambda **kwargs: self.diffusers_backend

    def _bind(self, model, *, mlx_gen_installed, platform="linux", profile="cuda"):
        with self._host(mlx_gen_installed=mlx_gen_installed, platform=platform, profile=profile):
            return self.cap._resolve_backend_binding(model=model)

    @contextlib.contextmanager
    def _host(self, *, mlx_gen_installed, platform="linux", profile="cuda"):
        """A host with or without the MLX-Gen runtime, of one platform and one catalog profile
        (`cpu`, `cuda`, `apple-silicon`), whatever the machine that runs the tests is."""
        from abstractvision.integrations import abstractcore_plugin

        real = abstractcore_plugin._runtime_installed

        def _runtime_installed(provider):
            if str(provider).strip().lower() in MLX_GEN_RUNTIME_NAMES:
                return mlx_gen_installed
            return real(provider)

        with patch.object(abstractcore_plugin, "_runtime_installed", _runtime_installed):
            with patch.object(abstractcore_plugin.sys, "platform", platform):
                with patch.object(model_downloads, "local_model_profile", return_value=profile):
                    yield

    def test_without_the_mlx_gen_runtime_a_cached_shared_repository_binds_to_diffusers(self):
        for model in (FLUX3, WAN_TI2V):
            for platform in ("linux", "darwin"):
                with self.subTest(model=model, platform=platform):
                    binding = self._bind(model, mlx_gen_installed=False, platform=platform)

                    self.assertEqual(binding["backend_kind"], "diffusers")
                    self.assertIs(binding["backend"], self.diffusers_backend)
                    self.assertEqual(binding["model"], model)
                    self.assertEqual(binding["load_id"], f"diffusers/{model}")

    def test_with_the_mlx_gen_runtime_a_cached_shared_repository_binds_to_mlx_gen(self):
        for model in (FLUX3, WAN_TI2V):
            for platform in ("darwin", "linux"):
                with self.subTest(model=model, platform=platform):
                    binding = self._bind(model, mlx_gen_installed=True, platform=platform)

                    self.assertEqual(binding["backend_kind"], "mlx-gen")
                    self.assertIs(binding["backend"], self.mlx_gen_backend)

    def test_every_spelling_of_the_shared_repository_binds_to_diffusers_under_its_id_without_mlx_gen(self):
        for model in FLUX3_SPELLINGS:
            for platform in PLATFORMS:
                with self.subTest(model=model, platform=platform):
                    binding = self._bind(model, mlx_gen_installed=False, platform=platform)

                    self.assertEqual(binding["backend_kind"], "diffusers")
                    self.assertIs(binding["backend"], self.diffusers_backend)
                    self.assertEqual(binding["model"], FLUX3)
                    self.assertEqual(binding["load_id"], f"diffusers/{FLUX3}")

    def test_every_spelling_binds_to_mlx_gen_where_its_runtime_runs_and_to_diffusers_on_windows(self):
        for model in FLUX3_SPELLINGS:
            for platform in PLATFORMS:
                with self.subTest(model=model, platform=platform):
                    binding = self._bind(model, mlx_gen_installed=True, platform=platform)

                    if platform == "win32":
                        self.assertEqual(binding["backend_kind"], "diffusers")
                        self.assertEqual(binding["model"], FLUX3)
                    else:
                        self.assertEqual(binding["backend_kind"], "mlx-gen")
                        self.assertIs(binding["backend"], self.mlx_gen_backend)

    def test_without_cached_mlx_gen_weights_every_spelling_binds_to_diffusers_under_its_id(self):
        import shutil

        shutil.rmtree(self.cache / f"models--{FLUX3.replace('/', '--')}")
        for model in FLUX3_SPELLINGS:
            for platform in PLATFORMS:
                with self.subTest(model=model, platform=platform):
                    binding = self._bind(model, mlx_gen_installed=True, platform=platform)

                    self.assertEqual(binding["backend_kind"], "diffusers")
                    self.assertEqual(binding["model"], FLUX3)

    def test_explicit_prefixes_keep_winning_whatever_is_installed(self):
        for installed in (False, True):
            with self.subTest(mlx_gen_installed=installed):
                mlx_gen = self._bind(f"mlx-gen/{FLUX3}", mlx_gen_installed=installed)
                diffusers = self._bind(f"diffusers/{FLUX3}", mlx_gen_installed=installed)

                self.assertEqual(mlx_gen["backend_kind"], "mlx-gen")
                self.assertEqual(diffusers["backend_kind"], "diffusers")
                self.assertEqual(diffusers["model"], FLUX3)

    def test_an_abstractframework_mlx_only_package_binds_to_mlx_gen_as_before(self):
        """On a host other than an NVIDIA one the image package is listed for MLX-Gen only."""
        for installed in (False, True):
            with self.subTest(mlx_gen_installed=installed):
                binding = self._bind(FLUX2_PACKAGE, mlx_gen_installed=installed, profile="cpu")

                self.assertEqual(binding["backend_kind"], "mlx-gen")
                self.assertEqual(binding["model"], FLUX2_PACKAGE)

    def test_on_an_nvidia_host_an_image_package_is_a_shared_repository(self):
        """The catalog lists the image packages for Diffusers too on the `cuda` profile: there a
        package binds as every shared repository does, to Diffusers without the MLX-Gen runtime."""
        from abstractvision.integrations.abstractcore_plugin import _has_local_mflux_preset

        binding = self._bind(FLUX2_PACKAGE, mlx_gen_installed=False, profile="cuda")

        self.assertEqual(binding["backend_kind"], "diffusers")
        self.assertIs(binding["backend"], self.diffusers_backend)
        self.assertEqual(binding["model"], FLUX2_PACKAGE)
        with self._host(mlx_gen_installed=False, profile="cuda"):
            self.assertFalse(_has_local_mflux_preset(FLUX2_PACKAGE))
        with self._host(mlx_gen_installed=True, profile="cuda"):
            self.assertTrue(_has_local_mflux_preset(FLUX2_PACKAGE))
        mlx_gen = self._bind(f"mlx-gen/{FLUX2_PACKAGE}", mlx_gen_installed=False, profile="cuda")
        self.assertEqual(mlx_gen["backend_kind"], "mlx-gen")

    def test_the_local_mlx_gen_preset_check_follows_the_installed_runtime(self):
        from abstractvision.integrations.abstractcore_plugin import _has_local_mflux_preset

        with self._host(mlx_gen_installed=False):
            self.assertFalse(_has_local_mflux_preset(FLUX3))
            self.assertFalse(_has_local_mflux_preset(FLUX3_KEY))
            self.assertFalse(_has_local_mflux_preset(WAN_TI2V))
            self.assertTrue(_has_local_mflux_preset(package_id("flux-3-image-klein", "8bit")))
        with self._host(mlx_gen_installed=False, profile="cpu"):
            self.assertTrue(_has_local_mflux_preset(FLUX2_PACKAGE))
            # A video repository is shared on NVIDIA hosts only: elsewhere it stays with MLX-Gen.
            self.assertTrue(_has_local_mflux_preset(WAN_TI2V))
        with self._host(mlx_gen_installed=True):
            self.assertTrue(_has_local_mflux_preset(FLUX3))
            self.assertTrue(_has_local_mflux_preset(FLUX3_KEY))
            self.assertTrue(_has_local_mflux_preset(WAN_TI2V))
            self.assertTrue(_has_local_mflux_preset(FLUX2_PACKAGE))
        with self._host(mlx_gen_installed=True, platform="win32"):
            self.assertFalse(_has_local_mflux_preset(FLUX3))

    def test_the_key_still_names_the_official_repository_and_a_package_names_itself(self):
        from abstractvision.integrations.abstractcore_plugin import _shared_repository_for_diffusers
        from abstractvision.model_downloads import find_model_preset

        # The key selects the recommended package on MLX-Gen.
        preset = find_model_preset(FLUX3_KEY, target="mlx", engine="mlx-gen", require_8bit=False)
        self.assertEqual(preset.repo_id, package_id("flux-3-image-klein", "8bit"))
        for model, expected in self.SHARED_REPOSITORY.items():
            with self.subTest(model=model):
                self.assertEqual(_shared_repository_for_diffusers(model), expected)

    def test_a_cached_package_binds_to_mlx_gen_whatever_is_installed(self):
        for package in self.PACKAGES:
            _make_snapshot(self.cache, package, ("transformer/0.safetensors",))
            for installed in (False, True):
                with self.subTest(package=package, mlx_gen_installed=installed):
                    binding = self._bind(package, mlx_gen_installed=installed, platform="darwin")

                    self.assertEqual(binding["backend_kind"], "mlx-gen")
                    self.assertEqual(binding["model"], package)

    def test_with_a_package_cached_and_not_the_source_the_key_binds_where_the_runtime_runs(self):
        import shutil

        shutil.rmtree(self.cache / f"models--{FLUX3.replace('/', '--')}")
        _make_snapshot(self.cache, self.PACKAGES[0], ("transformer/0.safetensors",))
        for installed, key_backend in ((False, "diffusers"), (True, "mlx-gen")):
            with self.subTest(mlx_gen_installed=installed):
                key = self._bind(FLUX3_KEY, mlx_gen_installed=installed, platform="darwin")
                source = self._bind(FLUX3, mlx_gen_installed=installed, platform="darwin")

                # On MLX-Gen the key then names several packages, and the backend asks for one by id.
                self.assertEqual(key["backend_kind"], key_backend)
                self.assertEqual((source["backend_kind"], source["model"]), ("diffusers", FLUX3))


class TestSharedRepositoryBindingWithBasePackages(TestSharedRepositoryBinding):
    """Every binding above, with -8bit, -4bit and -bf16 packages of the base checkpoint added to the catalog."""

    SHARED_REPOSITORY = {
        **TestSharedRepositoryBinding.SHARED_REPOSITORY,
        **{package_id("flux-3-image-klein-base", suffix): None for suffix in ("8bit", "4bit", "bf16")},
        "flux-3-image-klein-base-4bit": None,
    }
    PACKAGES = (
        *TestSharedRepositoryBinding.PACKAGES,
        *(package_id("flux-3-image-klein-base", suffix) for suffix in ("8bit", "bf16")),
    )

    def setUp(self):
        super().setUp()
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(
            flux3_base_package_catalog(Path(stack.enter_context(tempfile.TemporaryDirectory())))
        )


class TestSharedRepositoryAnswersElsewhere(unittest.TestCase):
    """A package the catalog lists for MLX-Gen only is not a shared repository. The repositories of
    MiniMax-H3 and of Wan 2.2, packages included, are listed for both engines: each is its own shared
    repository, and a key names the repository its packages are made from. An image package is listed
    for Diffusers on NVIDIA hosts only, and is a shared repository there only."""

    def setUp(self):
        model_downloads._all_presets.cache_clear()
        self.addCleanup(model_downloads._all_presets.cache_clear)

    def test_an_image_package_is_a_shared_repository_on_an_nvidia_host_only(self):
        from abstractvision.integrations.abstractcore_plugin import _shared_repository_for_diffusers

        for profile, expected in (("cuda", FLUX2_PACKAGE), ("cpu", None), ("apple-silicon", None)):
            with self.subTest(profile=profile):
                with patch.object(model_downloads, "local_model_profile", return_value=profile):
                    self.assertEqual(_shared_repository_for_diffusers(FLUX2_PACKAGE), expected)

    def test_packages_and_keys_of_other_families_keep_their_answer(self):
        """The video repositories (the MiniMax-H3 and Wan 2.2 packages and official snapshots) and the
        image packages (`"profiles": ["cuda"]`) are shared repositories on NVIDIA hosts, where the
        Diffusers backend runs them; elsewhere those names answer as in 0.3.40, so that a name keeps
        binding to MLX-Gen, which names what to download."""
        from abstractvision.integrations.abstractcore_plugin import _shared_repository_for_diffusers

        for profile in ("cuda", "cpu", "apple-silicon"):
            nvidia = profile == "cuda"
            cases = (
                (
                    "AbstractFramework/wan2.2-ti2v-5b-diffusers-8bit",
                    "AbstractFramework/wan2.2-ti2v-5b-diffusers-8bit" if nvidia else None,
                ),
                (
                    "wan2.2-ti2v-5b-diffusers-bf16",
                    "AbstractFramework/wan2.2-ti2v-5b-diffusers-bf16" if nvidia else None,
                ),
                (WAN_TI2V, WAN_TI2V if nvidia else None),
                ("qwen-image", None),
                ("Qwen/Qwen-Image-2512", None),
                ("minimax-h3", "MiniMaxAI/MiniMax-H3" if nvidia else None),
                ("AbstractFramework/minimax-h3-bf16", "AbstractFramework/minimax-h3-bf16" if nvidia else None),
                ("MiniMaxAI/MiniMax-H3", "MiniMaxAI/MiniMax-H3" if nvidia else None),
                (FLUX2_PACKAGE, FLUX2_PACKAGE if nvidia else None),
                ("not-a-catalog-name", None),
            )
            with patch.object(model_downloads, "local_model_profile", return_value=profile):
                for model, expected in cases:
                    with self.subTest(profile=profile, model=model):
                        self.assertEqual(_shared_repository_for_diffusers(model), expected)


if __name__ == "__main__":
    unittest.main()
