"""An official FP8 transformer (a Diffusers component) on the Diffusers backend.

Black Forest Labs publish FLUX.2 [klein] 9B as an FP8 single-file transformer beside the 16-bit
snapshot (`black-forest-labs/FLUX.2-klein-9b-fp8`: no model_index.json, no pipeline). The catalog
listed it as a `diffusers-component` the Diffusers engine could not select or load. Now:

  1. the Diffusers engine selects it by its repository id, while the model name keeps our own
     8-bit package (the 9B and Base packages are listed for NVIDIA cards since 0.3.42);
  2. its download fetches the upstream repository's other parts (text encoder, VAE, tokenizer,
     scheduler), never the 16-bit transformer folder nor the root single-file checkpoint;
  3. the backend loads it with the upstream transformer's class from the single file, against the
     upstream transformer config, kept in FP8 storage and computed in the pipeline's dtype, and
     builds the upstream pipeline around it; an upstream snapshot id never selects the component.
"""

import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from abstractvision import model_downloads as md  # noqa: E402
from abstractvision.backends import huggingface_diffusers as hd  # noqa: E402

FP8 = "black-forest-labs/FLUX.2-klein-9b-fp8"
BASE = "black-forest-labs/FLUX.2-klein-9B"


class SelectionTests(unittest.TestCase):
    def test_the_diffusers_engine_selects_the_official_fp8_component(self):
        with mock.patch.object(md, "local_model_profile", return_value="cuda"):
            self.assertTrue(md.preset_engine_serves("diffusers-component", "diffusers"))
            self.assertFalse(md.preset_engine_serves("diffusers-component", "mlx-gen"))
            self.assertTrue(md.preset_engine_serves("diffusers", None))
            chosen = md.select_download_preset(FP8, engine="diffusers")
            self.assertEqual((chosen.repo_id, chosen.engine, chosen.target), (FP8, "diffusers-component", "fp8"))
            # The model name, with or without --bits 8, keeps our own 8-bit package (listed for NVIDIA
            # cards since 0.3.42): the vendor's component is what its own repository id selects.
            package = "AbstractFramework/flux.2-klein-9b-8bit"
            self.assertEqual(md.select_download_preset("flux2-klein-9b", engine="diffusers", bits=8).repo_id, package)
            self.assertEqual(md.select_download_preset("flux2-klein-9b", engine="diffusers").repo_id, package)
            self.assertEqual(md.download_command(FP8, engine="diffusers"), f"abstractvision download {FP8}")
            self.assertIn("fp8", md.catalog_target_scope(target="auto", engine="diffusers"))
            listed = {p.repo_id for p in md.model_presets(target="auto", engine="diffusers", include_non_8bit=True,
                                                          include_all_targets=False)}
            self.assertIn(FP8, listed)

    def test_the_download_brings_the_upstream_parts_without_the_transformer(self):
        preset = md.find_model_preset(FP8, target="fp8", engine="diffusers-component", require_8bit=False)
        patterns = md.upstream_component_patterns(preset)
        self.assertIn("text_encoder/*", patterns)
        self.assertIn("vae/*", patterns)
        self.assertIn("scheduler/*", patterns)
        self.assertIn("tokenizer/*", patterns)
        self.assertIn("model_index.json", patterns)
        self.assertNotIn("transformer/*", patterns)
        self.assertNotIn("*.safetensors", patterns)   # the root single-file 16-bit checkpoint stays on the Hub
        snapshot = md.find_model_preset(BASE, target="diffusers", engine="diffusers", require_8bit=False)
        self.assertEqual(md.upstream_component_patterns(snapshot), ())
        planned = []

        def fake_plan(repo_id, **kwargs):
            planned.append((repo_id, tuple(kwargs.get("allow_patterns") or ())))
            return mock.Mock(repo_id=repo_id)

        with mock.patch.object(md, "_plan_hub_download", side_effect=fake_plan), \
                mock.patch.object(md, "_catalog_access", return_value=(True, "flux-non-commercial-license")):
            parts = md._component_parts(preset, token=None)
        self.assertEqual([p.role for p in parts], ["pipeline parts"])
        self.assertEqual(planned, [(BASE, patterns)])
        self.assertEqual(md._component_parts(snapshot, token=None), [])


class _FakeTransformerClass:
    calls = []
    instance = None

    @classmethod
    def from_single_file(cls, path, **kwargs):
        cls.calls.append((path, kwargs))
        cls.instance = _FakeTransformer()
        return cls.instance


class _FakeTransformer:
    def __init__(self):
        self.casting = None
        self.device = None

    def enable_layerwise_casting(self, *, storage_dtype, compute_dtype):
        self.casting = (storage_dtype, compute_dtype)

    def to(self, device):
        self.device = device
        return self


class BackendTests(unittest.TestCase):
    def backend(self, model_id):
        return hd.HuggingFaceDiffusersVisionBackend(
            config=hd.HuggingFaceDiffusersBackendConfig(model_id=model_id, device="cuda"))

    def test_only_the_components_own_id_selects_it(self):
        with mock.patch.object(md, "local_model_profile", return_value="cuda"):
            spec = self.backend(FP8)._diffusers_fp8_transformer_spec()
            self.assertEqual((spec.base_model_id, spec.fp8_repo_id, spec.fp8_patterns), (BASE, FP8, ("*.safetensors",)))
            self.assertEqual(self.backend(FP8)._canonical_model_id(), BASE)
            for other in (BASE, "black-forest-labs/FLUX.2-klein-4B", "flux2-klein-9b", "AbstractFramework/flux.2-klein-4b-8bit"):
                self.assertIsNone(self.backend(other)._diffusers_fp8_transformer_spec(), other)

    def test_the_loader_reads_the_single_file_against_the_upstream_config_in_fp8_storage(self):
        import json
        import tempfile
        import types

        backend = self.backend(FP8)
        spec = hd._DiffusersFP8TransformerSpec(base_model_id=BASE, fp8_repo_id=FP8, fp8_patterns=("*.safetensors",))
        torch = types.SimpleNamespace(bfloat16="bf16", float8_e4m3fn="fp8")
        fake_diffusers = types.SimpleNamespace(Flux2Transformer2DModel=_FakeTransformerClass)
        _FakeTransformerClass.calls.clear()
        with tempfile.TemporaryDirectory() as folder:
            config = Path(folder) / "config.json"
            config.write_text(json.dumps({"_class_name": "Flux2Transformer2DModel"}), encoding="utf-8")
            fake_hub = types.SimpleNamespace(hf_hub_download=lambda repo, name, **kw: str(config))
            with mock.patch.dict(sys.modules, {"diffusers": fake_diffusers, "huggingface_hub": fake_hub}), \
                    mock.patch.object(backend, "_may_download", return_value=False):
                transformer = backend._load_fp8_transformer(
                    spec=spec, fp8_path=Path(folder) / "flux-2-klein-9b-fp8.safetensors", torch=torch,
                    torch_dtype="bf16", device="cuda:0")
        path, kwargs = _FakeTransformerClass.calls[0]
        self.assertTrue(path.endswith("flux-2-klein-9b-fp8.safetensors"))
        self.assertEqual((kwargs["config"], kwargs["subfolder"], kwargs["torch_dtype"]), (BASE, "transformer", "bf16"))
        self.assertTrue(kwargs["local_files_only"])
        self.assertEqual(transformer.casting, ("fp8", "bf16"))
        self.assertEqual(transformer.device, "cuda:0")
        self.assertTrue(getattr(transformer, "_abstractvision_fp8_storage"))

    def test_a_missing_component_names_the_download(self):
        backend = self.backend(FP8)
        spec = hd._DiffusersFP8TransformerSpec(base_model_id=BASE, fp8_repo_id=FP8, fp8_patterns=("*.safetensors",))
        with mock.patch.object(hd, "resolve_hf_repo_snapshot", return_value=None), \
                mock.patch.object(backend, "_may_download", return_value=False):
            with self.assertRaises(ValueError) as caught:
                backend._resolve_fp8_transformer_path(spec)
        self.assertIn(f"abstractvision download {FP8}", str(caught.exception))
        self.assertIn(BASE, str(caught.exception))


if __name__ == "__main__":
    unittest.main()
