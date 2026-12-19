"""Z-Image packages on PyTorch: names, folders, and images against Diffusers' `ZImagePipeline`.

The image tests run a miniature model with random weights on the processor (`_zimage_tiny`).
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

        return hasattr(diffusers, "ZImagePipeline") and hasattr(transformers, "Qwen3Model")
    except Exception:
        return False


class TestNames(unittest.TestCase):
    def test_package_names(self):
        from abstractvision.backends.zimage_torch import (
            BASE,
            TURBO,
            ZImageTorchPipeline,
            checkpoint_for,
        )

        self.assertTrue(ZImageTorchPipeline.handles("AbstractFramework/z-image-turbo-8bit"))
        self.assertTrue(ZImageTorchPipeline.handles("AbstractFramework/z-image-4bit"))
        self.assertFalse(ZImageTorchPipeline.handles("Tongyi-MAI/Z-Image-Turbo"))
        self.assertFalse(ZImageTorchPipeline.handles("AbstractFramework/flux.2-klein-4b-8bit"))
        self.assertEqual(checkpoint_for("AbstractFramework/z-image-turbo-8bit"), TURBO)
        self.assertEqual(
            checkpoint_for("C:/hf/models--AbstractFramework--z-image-8bit/snapshots/x"), BASE
        )

    def test_keys_are_mlx_gen_s(self):
        from abstractvision.backends.zimage_torch import transformer_key, vae_key

        self.assertEqual(transformer_key("t_embedder.mlp.2.bias"), "t_embedder.linear2.bias")
        self.assertEqual(
            transformer_key("all_final_layer.2-1.adaLN_modulation.1.weight"),
            "all_final_layer.2-1.adaLN_modulation.0.weight",
        )
        self.assertEqual(
            transformer_key("layers.3.adaLN_modulation.0.weight"),
            "layers.3.adaLN_modulation.0.weight",
        )
        self.assertEqual(vae_key("decoder.conv_in.weight"), "decoder.conv_in.conv.weight")
        self.assertEqual(vae_key("encoder.conv_norm_out.bias"), "encoder.conv_norm_out.norm.bias")
        self.assertEqual(
            vae_key("decoder.mid_block.attentions.0.to_out.0.weight"),
            "decoder.mid_block.attentions.0.to_out.0.weight",
        )


@unittest.skipUnless(_has_runtime(), "diffusers with Z-Image and transformers with Qwen3 needed")
class TestOnTinyModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from tests import _zimage_tiny as tiny
        except ImportError:  # run as a script from the tests folder
            import _zimage_tiny as tiny

        cls.tiny = tiny
        cls.dir = tempfile.mkdtemp(prefix="zimage-tiny-")
        root = Path(cls.dir)
        cls.snapshot = tiny.write_snapshot(root / "snapshot")
        cls.packages = {
            bits: tiny.write_package(cls.snapshot, root / f"z-image-turbo-tiny-{bits}", bits)
            for bits in (None, 8)
        }

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.dir, ignore_errors=True)  # Windows keeps mapped files open

    def _pipeline(self, bits, dtype="float32"):
        from abstractvision.backends.zimage_torch import ZImageTorchPipeline

        for name, value in (
            ("TRANSFORMER_CONFIG", self.tiny.TRANSFORMER),
            ("VAE_CONFIG", self.tiny.VAE),
            ("TEXT_ENCODER", self.tiny.TEXT_ENCODER),
        ):
            patch = mock.patch.object(ZImageTorchPipeline, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        pipe = ZImageTorchPipeline.from_pretrained(str(self.packages[bits]), torch_dtype=dtype)
        pipe.to("cpu")
        self.addCleanup(pipe.unload)
        return pipe

    def _vendor(self):
        import torch
        from diffusers import ZImagePipeline

        return ZImagePipeline.from_pretrained(str(self.snapshot), torch_dtype=torch.float32)

    @staticmethod
    def _noise(height, width=None, seed=0):
        import torch

        rows, cols = 2 * (height // 16), 2 * ((width or height) // 16)
        return torch.randn((1, 16, rows, cols), generator=torch.Generator().manual_seed(seed))

    @staticmethod
    def _pixels(image):
        return np.asarray(image, dtype=np.int16)

    def test_a_folder_is_recognised_by_its_content(self):
        from abstractvision.backends.zimage_torch import ZImageTorchPipeline

        self.assertEqual(ip.package_family(self.packages[8]), "zimage")
        self.assertTrue(ZImageTorchPipeline.handles(str(self.packages[8])))
        self.assertFalse(ZImageTorchPipeline.handles(str(self.snapshot)))
        self.assertEqual(ip.missing_files(self.packages[8]), [])

    def test_text_to_image_matches_diffusers(self):
        prompt = "a red fox sitting in fresh snow"
        expected = self._vendor()(
            prompt=prompt,
            width=64,
            height=48,
            num_inference_steps=3,
            guidance_scale=0.0,
            latents=self._noise(48, 64),
        ).images[0]
        pipe = self._pipeline(None)
        got = pipe(
            prompt=prompt, width=64, height=48, num_inference_steps=3, latents=self._noise(48, 64)
        ).images[0]
        self.assertEqual(got.size, expected.size)
        self.assertLessEqual(np.abs(self._pixels(got) - self._pixels(expected)).max(), 1)
        other = pipe(
            prompt="blue sky over green hills",
            width=64,
            height=48,
            num_inference_steps=3,
            latents=self._noise(48, 64),
        ).images[0]
        self.assertGreater(np.abs(self._pixels(other) - self._pixels(expected)).max(), 2)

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

    def test_turbo_refuses_guidance_negative_prompts_and_images(self):
        from abstractvision.errors import CapabilityNotSupportedError

        pipe = self._pipeline(8)
        for kwargs, field in (
            ({"guidance_scale": 3.0}, "guidance_scale"),
            ({"negative_prompt": "blurry"}, "negative_prompt"),
        ):
            with self.assertRaises(CapabilityNotSupportedError) as caught:
                pipe(prompt="a red fox", width=64, height=64, **kwargs)
            self.assertEqual(caught.exception.field, field)

    def test_the_diffusers_backend_picks_this_pipeline_for_the_folder(self):
        from abstractvision.backends import huggingface_diffusers as hd
        from abstractvision.backends.zimage_torch import ZImageTorchPipeline

        self.assertIs(
            hd._packaged_image_pipeline_class(str(self.packages[8]), None), ZImageTorchPipeline
        )
        self.assertIsNone(hd._packaged_image_pipeline_class(str(self.snapshot), None))

    def test_image_to_image_matches_diffusers(self):
        import torch
        from diffusers import ZImageImg2ImgPipeline
        from diffusers.pipelines.z_image import pipeline_z_image_img2img as vendor_module
        from PIL import Image

        rng = np.random.default_rng(4)
        source = Image.fromarray(rng.integers(0, 255, (48, 64, 3), dtype=np.uint8))
        original = vendor_module.retrieve_latents

        def mean_latents(output, generator=None, sample_mode="sample"):
            return original(output, generator, sample_mode="argmax")

        prompt = "turn the scene into watercolor painting"
        with mock.patch.object(vendor_module, "retrieve_latents", mean_latents):
            vendor = ZImageImg2ImgPipeline.from_pretrained(
                str(self.snapshot), torch_dtype=torch.float32
            )
            expected = vendor(
                prompt=prompt,
                image=source,
                strength=0.5,
                num_inference_steps=4,
                guidance_scale=0.0,
                generator=torch.Generator().manual_seed(9),
            ).images[0]
        got = self._pipeline(None)(
            prompt=prompt,
            image=[source],
            image_strength=0.5,
            num_inference_steps=4,
            generator=torch.Generator().manual_seed(9),
        ).images[0]
        self.assertEqual(got.size, (64, 48))
        self.assertLessEqual(np.abs(self._pixels(got) - self._pixels(expected)).max(), 1)


if __name__ == "__main__":
    unittest.main()
