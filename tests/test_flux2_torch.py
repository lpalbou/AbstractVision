"""FLUX.2 [klein] packages on PyTorch: names, folders, and images against Diffusers' pipeline.

The image tests run a miniature model with random weights on the processor (`_flux2_tiny`): the
same snapshot through Diffusers' `Flux2KleinPipeline` and, written as an MLX-Gen package, through
`Flux2TorchPipeline`, from the same initial noise.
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

from abstractvision.backends import flux2_package as fp


def _has_runtime() -> bool:
    try:
        import diffusers  # noqa: F401
        import torch  # noqa: F401
        import transformers  # noqa: F401

        return hasattr(diffusers, "Flux2KleinPipeline") and hasattr(transformers, "Qwen3Model")
    except Exception:
        return False


class TestNames(unittest.TestCase):
    def test_package_names(self):
        from abstractvision.backends.flux2_torch import Flux2TorchPipeline

        for name in (
            "AbstractFramework/flux.2-klein-4b-8bit",
            "AbstractFramework/flux.2-klein-9b-4bit",
            "AbstractFramework/flux.2-klein-base-4b-8bit",
        ):
            self.assertTrue(Flux2TorchPipeline.handles(name), name)
        for name in (
            "black-forest-labs/FLUX.2-klein-4B",
            "AbstractFramework/flux-3-image-klein-8bit",
            "AbstractFramework/z-image-turbo-8bit",
            "",
        ):
            self.assertFalse(Flux2TorchPipeline.handles(name), name)

    def test_checkpoints(self):
        self.assertTrue(fp.checkpoint_for("AbstractFramework/flux.2-klein-9b-8bit").distilled)
        self.assertFalse(fp.checkpoint_for("AbstractFramework/flux.2-klein-base-4b-8bit").distilled)
        cache = "C:/hf/models--AbstractFramework--flux.2-klein-base-9b-8bit/snapshots/abc"
        self.assertEqual(fp.checkpoint_for(cache), fp.KLEIN_BASE)

    @unittest.skipUnless(_has_runtime(), "diffusers with FLUX.2 needed")
    def test_mu_is_diffusers(self):
        from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu as vendor

        from abstractvision.backends.flux2_torch import compute_empirical_mu

        for tokens, steps in ((4096, 4), (1024, 50), (6000, 4), (256, 1)):
            self.assertAlmostEqual(compute_empirical_mu(tokens, steps), vendor(tokens, steps))

    def test_package_keys_are_mlx_gen_s(self):
        from abstractvision.backends.flux2_torch import transformer_key, vae_key

        self.assertEqual(
            transformer_key("time_guidance_embed.timestep_embedder.linear_1.weight"),
            "time_guidance_embed.linear_1.weight",
        )
        self.assertEqual(
            transformer_key("transformer_blocks.3.attn.to_out.0.weight"),
            "transformer_blocks.3.attn.to_out.weight",
        )
        self.assertEqual(
            transformer_key("single_transformer_blocks.3.attn.to_out.weight"),
            "single_transformer_blocks.3.attn.to_out.weight",
        )
        self.assertEqual(
            vae_key("decoder.mid_block.attentions.0.to_out.0.bias"),
            "decoder.mid_block.attentions.0.to_out.bias",
        )


@unittest.skipUnless(_has_runtime(), "diffusers with FLUX.2 and transformers with Qwen3 needed")
class TestOnTinyModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from tests import _flux2_tiny as tiny
        except ImportError:  # run as a script from the tests folder
            import _flux2_tiny as tiny

        cls.tiny = tiny
        cls.dir = tempfile.mkdtemp(prefix="flux2-tiny-")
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
        shutil.rmtree(cls.dir, ignore_errors=True)  # Windows keeps mapped files open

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

    def _picture(self, side=96, seed=3):
        from PIL import Image

        rng = np.random.default_rng(seed)
        return Image.fromarray(rng.integers(0, 255, (side, side + 32, 3), dtype=np.uint8))

    def test_a_renamed_folder_says_its_checkpoint_or_is_refused(self):
        from abstractvision.backends.image_packages import UnknownCheckpointError

        renamed = Path(self.dir) / "my-model"
        if not renamed.exists():
            shutil.copytree(self.packages[8], renamed)
        self.assertEqual(fp.checkpoint_for(str(renamed)), fp.KLEIN)  # by its README
        (renamed / "README.md").unlink()
        with self.assertRaises(UnknownCheckpointError) as caught:
            fp.checkpoint_for(str(renamed))
        self.assertIn("flux.2-klein", str(caught.exception))

    def test_a_folder_is_recognised_by_its_content(self):
        from abstractvision.backends.flux2_torch import Flux2TorchPipeline

        self.assertTrue(fp.is_flux2_package(self.packages[8]))
        self.assertTrue(Flux2TorchPipeline.handles(str(self.packages[8])))
        self.assertFalse(Flux2TorchPipeline.handles(str(self.snapshot)))
        self.assertEqual(fp.missing_files(self.packages[8]), [])
        self.assertEqual(fp.package_size(self.packages[8]).key, "tiny")
        self.assertEqual(fp.package_size(self.packages[None]).key, "tiny")

    def test_text_to_image_matches_diffusers(self):
        prompt = "a red fox sitting in fresh snow"
        vendor = self._vendor()
        expected = vendor(
            prompt=prompt, width=64, height=64, num_inference_steps=3, latents=self._noise(64)
        ).images[0]
        pipe = self._pipeline(None)
        got = pipe(
            prompt=prompt, width=64, height=64, num_inference_steps=3, latents=self._noise(64)
        ).images[0]
        self.assertEqual(got.size, expected.size)
        self.assertLessEqual(np.abs(self._pixels(got) - self._pixels(expected)).max(), 1)
        # The comparison sees a different prompt.
        other = pipe(
            prompt="blue sky over green hills",
            width=64,
            height=64,
            num_inference_steps=3,
            latents=self._noise(64),
        ).images[0]
        self.assertGreater(np.abs(self._pixels(other) - self._pixels(expected)).max(), 2)

    def test_edit_matches_diffusers(self):
        prompt = "turn the scene into watercolor painting"
        source, second = self._picture(), self._picture(80, seed=5)
        vendor = self._vendor()
        expected = vendor(
            prompt=prompt,
            image=[source, second],
            num_inference_steps=2,
            latents=self._noise(96, 128),
        ).images[0]
        pipe = self._pipeline(None)
        got = pipe(
            prompt=prompt,
            image=[source, second],
            num_inference_steps=2,
            latents=self._noise(96, 128),
        ).images[0]
        self.assertEqual(got.size, expected.size)
        self.assertLessEqual(np.abs(self._pixels(got) - self._pixels(expected)).max(), 1)

    def test_packed_widths_stay_close(self):
        prompt = "a red fox sitting in fresh snow"
        whole = self._pipeline(None)
        reference = self._pixels(
            whole(
                prompt=prompt, width=64, height=64, num_inference_steps=2, latents=self._noise(64)
            ).images[0]
        )
        errors = {}
        for bits in (8, 4):
            pipe = self._pipeline(bits)
            image = pipe(
                prompt=prompt, width=64, height=64, num_inference_steps=2, latents=self._noise(64)
            ).images[0]
            errors[bits] = np.abs(self._pixels(image) - reference).mean()
        self.assertLess(errors[8], 2.0)
        self.assertLess(errors[8], errors[4])

    def test_encoded_prompts_are_kept_and_the_seed_decides(self):
        import torch

        pipe = self._pipeline(8, dtype="bfloat16")
        first = pipe(
            prompt="a red fox",
            width=64,
            height=64,
            num_inference_steps=1,
            generator=torch.Generator().manual_seed(7),
        ).images[0]
        self.assertEqual(len(pipe._prompts), 1)
        again = pipe(
            prompt="a red fox",
            width=64,
            height=64,
            num_inference_steps=1,
            generator=torch.Generator().manual_seed(7),
        ).images[0]
        self.assertEqual(len(pipe._prompts), 1)
        self.assertTrue(np.array_equal(self._pixels(first), self._pixels(again)))

    def test_a_distilled_package_refuses_guidance_and_negative_prompts(self):
        from abstractvision.errors import CapabilityNotSupportedError

        pipe = self._pipeline(8)
        with self.assertRaises(CapabilityNotSupportedError) as caught:
            pipe(prompt="a red fox", width=64, height=64, guidance_scale=3.0)
        self.assertEqual(caught.exception.field, "guidance_scale")
        with self.assertRaises(CapabilityNotSupportedError) as caught:
            pipe(prompt="a red fox", width=64, height=64, negative_prompt="blurry")
        self.assertEqual(caught.exception.field, "negative_prompt")

    def test_a_transient_text_encoder_gives_the_same_image(self):
        pipe = self._pipeline(8)
        resident = pipe(
            prompt="a red fox", width=64, height=64, num_inference_steps=1, latents=self._noise(64)
        ).images[0]
        pipe.release()
        pipe.place("cpu", text_resident=False)
        self.assertIsNone(pipe.text_encoder)
        transient = pipe(
            prompt="a red fox", width=64, height=64, num_inference_steps=1, latents=self._noise(64)
        ).images[0]
        self.assertTrue(np.array_equal(self._pixels(resident), self._pixels(transient)))

    def test_the_diffusers_backend_runs_a_package_folder(self):
        import io

        from PIL import Image

        from abstractvision.backends import huggingface_diffusers as hd
        from abstractvision.backends.flux2_torch import Flux2TorchPipeline
        from abstractvision.types import ImageEditRequest, ImageGenerationRequest

        patch = mock.patch.object(Flux2TorchPipeline, "VAE_CONFIG", self.tiny.VAE)
        patch.start()
        self.addCleanup(patch.stop)
        backend = hd.HuggingFaceDiffusersVisionBackend(
            config=hd.HuggingFaceDiffusersBackendConfig(
                model_id=str(self.packages[8]), device="cpu", torch_dtype="float32"
            )
        )
        self.addCleanup(backend.unload)
        self.assertIs(backend._own_pipeline_class(), Flux2TorchPipeline)
        asset = backend.generate_image(
            ImageGenerationRequest(prompt="a red fox", width=64, height=48, steps=1, seed=3)
        )
        self.assertEqual(Image.open(io.BytesIO(asset.data)).size, (64, 48))
        buffer = io.BytesIO()
        self._picture().save(buffer, format="PNG")
        edited = backend.edit_image(
            ImageEditRequest(prompt="watercolor painting", image=buffer.getvalue(), steps=1, seed=3)
        )
        self.assertEqual(Image.open(io.BytesIO(edited.data)).size, (128, 96))
        self.assertTrue(backend.has_loaded_model())
        # The command line's --strength (extra["strength"]) selects the latent route.
        with mock.patch.object(
            Flux2TorchPipeline,
            "_encode_source",
            wraps=None,
            autospec=True,
            side_effect=Flux2TorchPipeline._encode_source,
        ) as latent:
            backend.edit_image(
                ImageEditRequest(
                    prompt="watercolor painting",
                    image=buffer.getvalue(),
                    steps=2,
                    seed=3,
                    extra={"strength": 0.5},
                )
            )
        latent.assert_called_once()
        steps = []
        backend.generate_image_with_progress(
            ImageGenerationRequest(prompt="a red fox", width=64, height=48, steps=3, seed=3),
            progress_callback=lambda step, total: steps.append((step, total)),
        )
        self.assertEqual(steps[-1], (3, 3))
        import threading

        from abstractvision.errors import GenerationCancelledError

        cancel = threading.Event()
        cancel.set()
        with self.assertRaises(GenerationCancelledError):
            backend.generate_image(
                ImageGenerationRequest(
                    prompt="a red fox", width=64, height=48, steps=2, cancel_event=cancel
                )
            )

    def test_two_denoisers_give_the_images_of_one(self):
        import torch

        pipe = self._pipeline(8)
        calls = [
            {
                "prompt": "a red fox",
                "width": 64,
                "height": 64,
                "num_inference_steps": 1,
                "generator": torch.Generator().manual_seed(seed),
            }
            for seed in (1, 2, 3)
        ]
        alone = [o.images[0] for o in pipe.generate_many(calls, parallel=False)]
        # A second denoiser on the same device stands in for a second card.
        pipe.denoisers.append(pipe._build_denoiser(pipe.main_device))
        for call, seed in zip(calls, (1, 2, 3)):
            call["generator"] = torch.Generator().manual_seed(seed)
        together = [o.images[0] for o in pipe.generate_many(calls)]
        for a, b in zip(alone, together):
            self.assertTrue(np.array_equal(self._pixels(a), self._pixels(b)))

    def test_the_base_model_guides_like_diffusers_and_alike_on_a_second_denoiser(self):

        from abstractvision.backends.flux2_torch import Flux2TorchPipeline

        base = Path(self.dir) / "flux.2-klein-base-tiny-8"
        if not base.exists():
            shutil.copytree(self.packages[None], base)
            (base / "README.md").write_text(
                "---\nbase_model: black-forest-labs/FLUX.2-klein-base-4B\n---\n", encoding="utf-8"
            )
        patch = mock.patch.object(Flux2TorchPipeline, "VAE_CONFIG", self.tiny.VAE)
        patch.start()
        self.addCleanup(patch.stop)
        pipe = Flux2TorchPipeline.from_pretrained(str(base), torch_dtype="float32")
        pipe.to("cpu")
        self.addCleanup(pipe.unload)
        self.assertFalse(pipe.checkpoint.distilled)
        vendor = self._vendor()
        vendor.register_to_config(is_distilled=False)
        prompt = "a red fox sitting in fresh snow"
        expected = vendor(
            prompt=prompt,
            width=64,
            height=64,
            num_inference_steps=2,
            guidance_scale=3.0,
            latents=self._noise(64),
        ).images[0]
        pipe.split_guidance = False
        alone = pipe(
            prompt=prompt,
            width=64,
            height=64,
            num_inference_steps=2,
            guidance_scale=3.0,
            latents=self._noise(64),
        ).images[0]
        self.assertLessEqual(np.abs(self._pixels(alone) - self._pixels(expected)).max(), 1)
        pipe.split_guidance = True
        pipe.denoisers.append(pipe._build_denoiser(pipe.main_device))
        split = pipe(
            prompt=prompt,
            width=64,
            height=64,
            num_inference_steps=2,
            guidance_scale=3.0,
            latents=self._noise(64),
        ).images[0]
        self.assertTrue(pipe.timings["guidance_split"])
        self.assertTrue(np.array_equal(self._pixels(alone), self._pixels(split)))

    def test_a_batch_through_the_manager_gives_the_images_of_single_calls(self):
        from abstractvision.backends import huggingface_diffusers as hd
        from abstractvision.backends.flux2_torch import Flux2TorchPipeline
        from abstractvision.vision_manager import VisionManager

        patch = mock.patch.object(Flux2TorchPipeline, "VAE_CONFIG", self.tiny.VAE)
        patch.start()
        self.addCleanup(patch.stop)
        backend = hd.HuggingFaceDiffusersVisionBackend(
            config=hd.HuggingFaceDiffusersBackendConfig(
                model_id=str(self.packages[8]), device="cpu", torch_dtype="float32"
            )
        )
        self.addCleanup(backend.unload)
        manager = VisionManager(backend=backend)
        options = {"width": 64, "height": 64, "steps": 1}
        with mock.patch.object(backend, "generate_images", wraps=backend.generate_images) as batch:
            together = manager.generate_image_batch("a red fox", count=3, seed=11, **options)
        batch.assert_called_once()
        alone = [manager.generate_image("a red fox", seed=11 + i, **options) for i in range(3)]
        self.assertEqual([a.data for a in together], [a.data for a in alone])
        self.assertEqual(together[0].metadata["parallel_denoisers"], 1)

    def test_the_latent_route_starts_from_the_image(self):
        import torch

        pipe = self._pipeline(None)
        source = self._picture()  # 128x96
        full = pipe(
            prompt="a red fox",
            image=[source],
            image_strength=1.0,
            num_inference_steps=3,
            generator=torch.Generator().manual_seed(2),
        ).images[0]
        text_only = pipe(
            prompt="a red fox",
            width=128,
            height=96,
            num_inference_steps=3,
            generator=torch.Generator().manual_seed(2),
        ).images[0]
        # Strength 1 is all noise: the text-to-image result of the same canvas and seed.
        self.assertTrue(np.array_equal(self._pixels(full), self._pixels(text_only)))
        light = pipe(
            prompt="a red fox",
            image=[source],
            image_strength=0.34,
            num_inference_steps=3,
            generator=torch.Generator().manual_seed(2),
        ).images[0]
        self.assertEqual(light.size, (128, 96))
        self.assertFalse(np.array_equal(self._pixels(light), self._pixels(full)))


if __name__ == "__main__":
    unittest.main()
