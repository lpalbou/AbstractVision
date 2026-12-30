"""The package pipelines (0.3.44): a card preference per call, a decode that survives an
out-of-memory, the placement record, and LoRA adapters attached to packed layers.

On the miniature FLUX.2 [klein] (tests/_flux2_tiny.py), on the CPU: a second denoiser on the
same device stands in for a second card, a fake autoencoder for the card that runs out."""

from __future__ import annotations

import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

try:
    import numpy as np
except ImportError:  # the processor-only CI job; these tests skip there
    np = None

from abstractvision.backends import flux2_package as fp
from abstractvision.backends.packaged_lora import PackageLora, convert_flux2_lora_state_dict
from abstractvision.errors import CapabilityNotSupportedError


def _has_runtime() -> bool:
    try:
        import diffusers  # noqa: F401
        import peft  # noqa: F401
        import torch  # noqa: F401
        import transformers  # noqa: F401

        return hasattr(diffusers, "Flux2KleinPipeline") and hasattr(transformers, "Qwen3Model")
    except Exception:
        return False


if _has_runtime():
    from abstractvision.backends import packed_weights as pw
    from abstractvision.backends.packaged_image_torch import Denoiser


@unittest.skipUnless(_has_runtime(), "diffusers with FLUX.2, transformers with Qwen3 and peft needed")
class TinyModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from tests import _flux2_tiny as tiny
        except ImportError:
            import _flux2_tiny as tiny

        cls.tiny = tiny
        cls.dir = tempfile.mkdtemp(prefix="flux2-two-cards-")
        root = Path(cls.dir)
        cls.snapshot = tiny.write_snapshot(root / "snapshot")
        cls.packages = {
            bits: tiny.write_package(cls.snapshot, root / f"flux.2-klein-tiny-{bits}", bits)
            for bits in (None, 8, 4)
        }
        cls.sizes = mock.patch.dict(fp.SIZES, {"tiny": tiny.tiny_size()})
        cls.sizes.start()

    @classmethod
    def tearDownClass(cls):
        cls.sizes.stop()
        shutil.rmtree(cls.dir, ignore_errors=True)

    def _pipeline(self, bits, dtype="float32"):
        from abstractvision.backends.flux2_torch import Flux2TorchPipeline

        patch = mock.patch.object(Flux2TorchPipeline, "VAE_CONFIG", self.tiny.VAE)
        patch.start()
        self.addCleanup(patch.stop)
        pipe = Flux2TorchPipeline.from_pretrained(str(self.packages[bits]), torch_dtype=dtype)
        pipe.to("cpu")
        self.addCleanup(pipe.unload)
        return pipe

    def _vendor(self):
        import torch
        from diffusers import Flux2KleinPipeline

        return Flux2KleinPipeline.from_pretrained(str(self.snapshot), torch_dtype=torch.float32)

    @staticmethod
    def _noise(height, width=None, seed=0):
        import torch

        rows, cols = height // 16, (width or height) // 16
        return torch.randn((1, 128, rows, cols), generator=torch.Generator().manual_seed(seed))

    @staticmethod
    def _pixels(image):
        return np.asarray(image, dtype=np.int16)

    def _call(self, prompt="a red fox in the snow", **extra):
        return dict(prompt=prompt, width=64, height=64, num_inference_steps=2, latents=self._noise(64), **extra)

    # -- adapters ------------------------------------------------------------------------------

    def _write_lora(self, name, *, rank=2, alpha=None, scale=0.05, modules=None, seed=1, metadata=None):
        """A synthetic adapter in the Diffusers spelling on some packed layers of the tiny model."""
        import torch
        from safetensors.torch import save_file

        pipe = self._pipeline(None)
        packed = {n: m for n, m in pipe.denoisers[0].transformer.named_modules() if isinstance(m, (pw.PackedLinear, pw.DeltaLinear))}
        modules = modules or [n for n in packed if ".attn.to_q" in n or ".attn.to_out" in n or "to_qkv_mlp_proj" in n][:3]
        self.assertTrue(modules)
        generator = torch.Generator().manual_seed(seed)
        tensors = {}
        for module in modules:
            layer = packed[module]
            tensors[f"transformer.{module}.lora_A.weight"] = torch.randn(rank, layer.in_features, generator=generator) * scale
            tensors[f"transformer.{module}.lora_B.weight"] = torch.randn(layer.out_features, rank, generator=generator) * scale
        if metadata is None:
            metadata = {"format": "pt"}
            if alpha is not None:
                # As Diffusers saves a PEFT adapter: the alpha in the file's metadata.
                metadata["lora_adapter_metadata"] = json.dumps(
                    {"transformer.r": rank, "transformer.lora_alpha": alpha, "transformer.peft_type": "LORA",
                     "transformer.target_modules": sorted({m.rsplit(".", 1)[-1] for m in modules})}
                )
        path = Path(self.dir) / f"{name}.safetensors"
        save_file(tensors, str(path), metadata=metadata)
        pipe.unload()
        return path, modules

    def test_an_adapter_on_a_16_bit_package_gives_the_vendor_pipeline_s_image(self):
        import torch

        from abstractvision.backends.flux3_torch_lora import Flux3LoraAdapter

        path, modules = self._write_lora("delta", rank=2, alpha=4.0, scale=0.4)   # factor alpha / rank = 2
        vendor = self._vendor()
        vendor.load_lora_weights(str(path), adapter_name="delta")
        vendor.set_adapters(["delta"], adapter_weights=[0.7])
        expected = vendor(**self._call()).images[0]

        pipe = self._pipeline(None)
        pipe.apply_adapters([Flux3LoraAdapter(path=path, scale=0.7)])
        self.assertEqual(len(pipe.adapters), 1)
        got = pipe(**self._call()).images[0]
        self.assertLessEqual(np.abs(self._pixels(got) - self._pixels(expected)).max(), 2)
        # Off again: the package's own image, unchanged weights.
        pipe.apply_adapters([])
        plain = pipe(**self._call()).images[0]
        self.assertGreater(np.abs(self._pixels(plain) - self._pixels(got)).max(), 2)
        vendor.unload_lora_weights()
        self.assertLessEqual(np.abs(self._pixels(plain) - self._pixels(vendor(**self._call()).images[0])).max(), 1)

    def test_an_adapter_attaches_to_8_bit_and_4_bit_packages_without_changing_their_weights(self):
        from abstractvision.backends.flux3_torch_lora import Flux3LoraAdapter

        path, modules = self._write_lora("delta8", rank=2, scale=0.4)
        for bits in (8, 4):
            with self.subTest(bits=bits):
                pipe = self._pipeline(bits)
                plain = pipe(**self._call()).images[0]
                layer = dict(pipe.denoisers[0].transformer.named_modules())[modules[0]]
                stored = layer.weight.clone()
                pipe.apply_adapters([Flux3LoraAdapter(path=path, scale=1.0)])
                self.assertEqual(len(layer.deltas), 1)
                with_lora = pipe(**self._call()).images[0]
                self.assertGreater(np.abs(self._pixels(with_lora) - self._pixels(plain)).max(), 2)
                self.assertTrue((layer.weight == stored).all())        # the packed bytes are untouched
                # The same set again is no work; another scale is another set.
                pipe.apply_adapters([Flux3LoraAdapter(path=path, scale=1.0)])
                self.assertEqual(len(layer.deltas), 1)
                pipe.apply_adapters([Flux3LoraAdapter(path=path, scale=0.5)])
                self.assertEqual(len(layer.deltas), 1)
                self.assertAlmostEqual(layer.deltas[0].scale, 0.5)
                pipe.apply_adapters([])
                self.assertEqual(layer.deltas, [])
                self.assertTrue(np.array_equal(self._pixels(pipe(**self._call()).images[0]), self._pixels(plain)))

    def test_the_attached_set_follows_a_release_and_a_second_denoiser(self):
        from abstractvision.backends.flux3_torch_lora import Flux3LoraAdapter

        path, modules = self._write_lora("follow", rank=2, scale=0.4)
        pipe = self._pipeline(8)
        pipe.apply_adapters([Flux3LoraAdapter(path=path, scale=1.0)])
        with_lora = pipe(**self._call()).images[0]
        pipe.release()
        pipe.to("cpu")                                     # placed again: the deltas come back
        layer = dict(pipe.denoisers[0].transformer.named_modules())[modules[0]]
        self.assertEqual(len(layer.deltas), 1)
        self.assertTrue(np.array_equal(self._pixels(pipe(**self._call()).images[0]), self._pixels(with_lora)))
        pipe.denoisers.append(pipe._build_denoiser(pipe.main_device))
        pipe._lora.attach_to(pipe.denoisers[1].transformer)   # what add_denoiser does for a card
        second = dict(pipe.denoisers[1].transformer.named_modules())[modules[0]]
        self.assertEqual(len(second.deltas), 1)

    def test_files_that_are_not_this_model_s_lora_are_refused_before_any_delta_changes(self):
        import torch
        from safetensors.torch import save_file

        from abstractvision.backends.flux3_torch_lora import Flux3LoraAdapter

        pipe = self._pipeline(8)
        folder = Path(self.dir)
        lokr = folder / "lokr.safetensors"
        save_file({"transformer.transformer_blocks.0.attn.to_q.lokr_w1": torch.zeros(2, 2)}, str(lokr))
        with self.assertRaisesRegex(CapabilityNotSupportedError, "LoKr"):
            pipe.check_adapters([Flux3LoraAdapter(path=lokr, scale=1.0)], snapshot=None)
        other = folder / "other-model.safetensors"
        save_file({"transformer.blocks.0.q.lora_A.weight": torch.zeros(2, 8), "transformer.blocks.0.q.lora_B.weight": torch.zeros(8, 2)}, str(other))
        with self.assertRaisesRegex(CapabilityNotSupportedError, "another model"):
            pipe.apply_adapters([Flux3LoraAdapter(path=other, scale=1.0)])
        widths = folder / "widths.safetensors"
        save_file({"transformer.transformer_blocks.0.attn.to_q.lora_A.weight": torch.zeros(2, 8), "transformer.transformer_blocks.0.attn.to_q.lora_B.weight": torch.zeros(8, 2)}, str(widths))
        with self.assertRaisesRegex(CapabilityNotSupportedError, "other widths"):
            pipe.apply_adapters([Flux3LoraAdapter(path=widths, scale=1.0)])
        self.assertEqual(pipe.adapters, ())
        self.assertFalse(any(m.deltas for m in pipe.denoisers[0].transformer.modules() if isinstance(m, (pw.PackedLinear, pw.DeltaLinear))))

    def test_the_other_spellings_convert_to_the_diffusers_keys_and_the_alpha_is_read(self):
        import torch

        peft = {"base_model.model.transformer_blocks.0.attn.to_q.lora_A.weight": torch.zeros(2, 4),
                "base_model.model.transformer_blocks.0.attn.to_q.lora_B.weight": torch.zeros(4, 2)}
        converted = convert_flux2_lora_state_dict(peft)
        self.assertIn("transformer.transformer_blocks.0.attn.to_q.lora_A.weight", converted)
        with self.assertRaisesRegex(CapabilityNotSupportedError, "LoKr"):
            convert_flux2_lora_state_dict({"transformer.x.lokr_w1": torch.zeros(1)})
        lora = PackageLora()
        self.assertEqual(lora._alpha_from_metadata({"lora_adapter_metadata": json.dumps({"transformer.lora_alpha": 4, "transformer.r": 4})}), 4.0)
        self.assertEqual(lora._alpha_from_metadata({"ss_network_alpha": "8.0"}), 8.0)
        self.assertIsNone(lora._alpha_from_metadata({"format": "pt"}))

    # -- cards and decodes ---------------------------------------------------------------------

    def test_a_card_preference_picks_a_denoiser_that_holds_a_copy_and_never_loads_one(self):
        import torch

        pipe = self._pipeline(8)
        main = pipe.denoisers[0]
        self.assertIs(pipe.pick_denoiser([1, 0]), main)               # no CUDA copy: the main one
        self.assertIs(pipe.pick_denoiser("cuda:1"), main)
        self.assertIs(pipe.pick_denoiser([True, -1, "x"]), main)
        card0 = Denoiser(torch.device("cuda", 0), object(), object())
        card1 = Denoiser(torch.device("cuda", 1), object(), object())
        pipe.denoisers = [card0, card1]
        self.assertIs(pipe.pick_denoiser([1, 0]), card1)
        self.assertIs(pipe.pick_denoiser(1), card1)
        self.assertIs(pipe.pick_denoiser([3]), card0)                  # not a card holding a copy
        self.assertEqual([d.device.index for d in pipe.ordered_denoisers([1])], [1, 0])
        self.assertEqual(pipe.card_order([2, "1", 2, None]), [2, 1])
        pipe.denoisers = [main]

    def test_a_request_can_place_a_copy_on_its_preferred_card_when_it_fits(self):
        import torch

        pipe = self._pipeline(8)
        main = pipe.denoisers[0]
        built = []

        def build(device, vae_device=None):
            d = Denoiser(torch.device(device), object(), object())
            built.append(str(device))
            return d

        room = {"cuda:1": 30 * 2**30}
        with mock.patch.object(torch.cuda, "device_count", return_value=2), \
                mock.patch.object(torch.cuda, "is_available", return_value=True), \
                mock.patch.object(torch.cuda, "empty_cache"), \
                mock.patch.object(torch.cuda, "device"), \
                mock.patch.object(type(pipe), "_free", staticmethod(lambda card: room.get(str(card), 0))), \
                mock.patch.object(pipe, "_build_denoiser", side_effect=build):
            pipe._requested_device = torch.device("cuda")
            pipe.denoisers = [Denoiser(torch.device("cuda", 0), object(), object())]
            # No room on card 1: nothing is placed, the main card runs the image.
            room["cuda:1"] = 2 * 2**30
            self.assertEqual(pipe.place_copies([1, 0]), [0])
            self.assertEqual(built, [])
            self.assertEqual(pipe.pick_denoiser([1, 0]).device.index, 0)
            # Room: the copy is placed once, then the preference is honoured.
            room["cuda:1"] = 30 * 2**30
            self.assertEqual(pipe.place_copies([1, 0]), [1, 0])
            self.assertEqual(built, ["cuda:1"])
            self.assertEqual(pipe.pick_denoiser([1, 0]).device.index, 1)
            self.assertEqual(pipe.place_copies([1]), [1])
            self.assertEqual(built, ["cuda:1"])                      # not placed twice
            self.assertEqual(pipe.placement()["denoisers"], ["cuda:0", "cuda:1"])
            self.assertEqual(pipe.place_copies([5]), [])             # not a card
        pipe.denoisers = [main]
        pipe._requested_device = torch.device("cpu")

    def test_a_decode_that_runs_out_of_memory_is_done_in_tiles_and_recorded(self):
        import torch

        pipe = self._pipeline(8)
        d = pipe.denoisers[0]
        real = d.vae

        class Hungry:
            """The real autoencoder, out of memory unless it decodes in tiles."""

            def __init__(self):
                self.use_tiling = False
                self.calls = []

            def enable_tiling(self):
                self.use_tiling = True

            def disable_tiling(self):
                self.use_tiling = False

            def decode(self, latents, return_dict=False):
                self.calls.append(self.use_tiling)
                if not self.use_tiling:
                    raise torch.cuda.OutOfMemoryError("CUDA out of memory (stand-in)")
                return real.decode(latents, return_dict=return_dict)

            def __getattr__(self, name):
                return getattr(real, name)

        plain = pipe(**self._call()).images[0]
        self.assertEqual(pipe.placement()["decode_tiled"], False)
        d.vae = Hungry()
        tiled = pipe(**self._call()).images[0]
        self.assertEqual(d.vae.calls, [False, True])
        self.assertTrue(np.array_equal(self._pixels(tiled), self._pixels(plain)))  # the tiny picture is one tile
        placement = pipe.placement()
        self.assertEqual((placement["decode"], placement["decode_tiled"]), ("cpu", True))
        self.assertEqual(placement["transformer"], "cpu")
        self.assertEqual(placement["denoisers"], ["cpu"])
        self.assertIn("text_encoder", placement)
        self.assertIn("cards", placement)
        d.vae = real

    def test_the_backend_records_placement_and_timings_and_takes_the_card_extras(self):
        from abstractvision.backends import huggingface_diffusers as hd
        from abstractvision.backends.flux2_torch import Flux2TorchPipeline
        from abstractvision.types import ImageGenerationRequest
        from PIL import Image

        patch = mock.patch.object(Flux2TorchPipeline, "VAE_CONFIG", self.tiny.VAE)
        patch.start()
        self.addCleanup(patch.stop)
        backend = hd.HuggingFaceDiffusersVisionBackend(
            config=hd.HuggingFaceDiffusersBackendConfig(model_id=str(self.packages[8]), device="cpu", torch_dtype="float32")
        )
        self.addCleanup(backend.unload)
        self.assertIsNone(backend.placement())
        with mock.patch.object(Flux2TorchPipeline, "place_copies", return_value=[]) as place:
            asset = backend.generate_image(ImageGenerationRequest(
                prompt="a red fox", width=64, height=48, steps=1, seed=3,
                extra={"cuda_cards": [1, 0], "cuda_cards_place": True, "parallel_images": False},
            ))
        place.assert_called_once_with([1, 0])
        self.assertEqual(Image.open(io.BytesIO(asset.data)).size, (64, 48))
        placement = asset.metadata["placement"]
        self.assertEqual(placement["transformer"], "cpu")
        self.assertEqual(placement["decode"], "cpu")
        self.assertIn("denoise_s", asset.metadata["timings"])
        self.assertEqual(backend.placement()["transformer"], "cpu")
        batch = backend.generate_images([
            ImageGenerationRequest(prompt="a red fox", width=64, height=48, steps=1, seed=s, extra={"cuda_cards": [0], "parallel_images": False})
            for s in (1, 2)
        ])
        self.assertEqual(len(batch), 2)
        self.assertIn("placement", batch[0].metadata)


if __name__ == "__main__":
    unittest.main()
