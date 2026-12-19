"""ERNIE-Image packages on PyTorch: names, folders, and images against Diffusers' pipeline.

The image tests run a miniature model with random weights on the processor (`_ernie_tiny`).
"""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

try:
    import numpy as np
except ImportError:  # the processor-only CI job; the image tests skip there
    np = None

from abstractvision.backends import image_packages as ip


def _has_runtime() -> bool:
    try:
        import diffusers
        import torch  # noqa: F401
        import transformers

        return hasattr(diffusers, "ErnieImagePipeline") and hasattr(transformers, "MistralModel")
    except Exception:
        return False


class TestNames(unittest.TestCase):
    def test_package_names(self):
        from abstractvision.backends.ernie_torch import TURBO, ErnieTorchPipeline, checkpoint_for

        self.assertTrue(ErnieTorchPipeline.handles("AbstractFramework/ernie-image-turbo-8bit"))
        self.assertFalse(ErnieTorchPipeline.handles("baidu/ERNIE-Image-Turbo"))
        self.assertFalse(ErnieTorchPipeline.handles("AbstractFramework/z-image-turbo-8bit"))
        self.assertEqual(checkpoint_for("AbstractFramework/ernie-image-turbo-8bit"), TURBO)

    def test_keys_are_mlx_gen_s(self):
        from abstractvision.backends.ernie_torch import transformer_key

        self.assertEqual(
            transformer_key("adaLN_modulation.1.weight"), "adaLN_modulation.linear.weight"
        )
        self.assertEqual(
            transformer_key("layers.0.mlp.gate_proj.weight"), "layers.0.mlp.gate_proj.weight"
        )


@unittest.skipUnless(
    _has_runtime(), "diffusers with ERNIE-Image and transformers with Mistral needed"
)
class TestOnTinyModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from tests import _ernie_tiny as tiny
        except ImportError:  # run as a script from the tests folder
            import _ernie_tiny as tiny

        cls.tiny = tiny
        cls.dir = tempfile.mkdtemp(prefix="ernie-tiny-")
        root = Path(cls.dir)
        cls.snapshot = tiny.write_snapshot(root / "snapshot")
        cls.packages = {
            bits: tiny.write_package(cls.snapshot, root / f"ernie-image-turbo-tiny-{bits}", bits)
            for bits in (None, 8)
        }

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, ignore_errors=True)  # Windows keeps mapped files open

    def _pipeline(self, bits, dtype="float32"):
        from abstractvision.backends.ernie_torch import ErnieTorchPipeline

        for name, value in (
            ("TRANSFORMER_CONFIG", self.tiny.TRANSFORMER),
            ("VAE_CONFIG", self.tiny.VAE),
            ("TEXT_CONFIG", self.tiny.TEXT_CONFIG),
        ):
            patch = mock.patch.object(ErnieTorchPipeline, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        pipe = ErnieTorchPipeline.from_pretrained(str(self.packages[bits]), torch_dtype=dtype)
        pipe.to("cpu")
        self.addCleanup(pipe.unload)
        return pipe

    def _vendor(self):
        import torch
        from diffusers import ErnieImagePipeline

        return ErnieImagePipeline.from_pretrained(str(self.snapshot), torch_dtype=torch.float32)

    @staticmethod
    def _noise(height, width=None, seed=0):
        import torch

        rows, cols = height // 16, (width or height) // 16
        return torch.randn((1, 128, rows, cols), generator=torch.Generator().manual_seed(seed))

    @staticmethod
    def _pixels(image):
        return np.asarray(image, dtype=np.int16)

    def test_a_folder_is_recognised_by_its_content(self):
        self.assertEqual(ip.package_family(self.packages[8]), "ernie")
        self.assertEqual(ip.package_family(self.snapshot), None)

    def test_text_to_image_matches_diffusers(self):
        prompt = "a red fox sitting in fresh snow"
        for guidance, negative in ((1.0, None), (3.0, "blurry")):
            kwargs = {"negative_prompt": negative} if negative else {}
            expected = self._vendor()(
                prompt=prompt,
                width=64,
                height=48,
                num_inference_steps=3,
                guidance_scale=guidance,
                latents=self._noise(48, 64),
                use_pe=False,
                **kwargs,
            ).images[0]
            got = self._pipeline(None)(
                prompt=prompt,
                width=64,
                height=48,
                num_inference_steps=3,
                guidance_scale=guidance,
                latents=self._noise(48, 64),
                **kwargs,
            ).images[0]
            self.assertEqual(got.size, expected.size)
            self.assertLessEqual(
                np.abs(self._pixels(got) - self._pixels(expected)).max(), 1, guidance
            )

    def test_eight_bits_stay_close(self):
        prompt = "a red fox sitting in fresh snow"
        whole = self._pixels(
            self._pipeline(None)(
                prompt=prompt, width=64, height=64, num_inference_steps=2, latents=self._noise(64)
            ).images[0]
        )
        packed = self._pixels(
            self._pipeline(8)(
                prompt=prompt, width=64, height=64, num_inference_steps=2, latents=self._noise(64)
            ).images[0]
        )
        self.assertLess(np.abs(whole - packed).mean(), 2.0)

    def test_the_diffusers_backend_picks_this_pipeline_for_the_folder(self):
        from abstractvision.backends import huggingface_diffusers as hd
        from abstractvision.backends.ernie_torch import ErnieTorchPipeline

        self.assertIs(
            hd._packaged_image_pipeline_class(str(self.packages[8]), None), ErnieTorchPipeline
        )
        self.assertIsNone(hd._packaged_image_pipeline_class(str(self.snapshot), None))


if __name__ == "__main__":
    unittest.main()
