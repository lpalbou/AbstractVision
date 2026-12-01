"""FLUX.3 Image Klein torch pipeline: recipe arithmetic, reference sizing, stepping and placement.

No weights are read: the transformer, text encoder, autoencoder and tokenizer are tiny fakes that
record what the pipeline hands them. Parts that need tensors run only where torch is installed.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

try:
    import torch
except ImportError:  # the base CI job has no torch
    torch = None

try:
    import numpy as np
    from PIL import Image
except ImportError:
    np = None
    Image = None

from abstractvision.backends.flux3_defaults import Flux3Defaults
from abstractvision.backends.flux3_torch import Flux3References, Flux3TorchPipeline
from abstractvision.errors import CapabilityNotSupportedError, OptionalDependencyMissingError

HAS_IMAGING = np is not None and Image is not None
HAS_TORCH = torch is not None and HAS_IMAGING
SRC = Path(__file__).resolve().parents[1] / "src"

SIGMAS_16 = [
    1.0, 0.99047166, 0.97980207, 0.96777314, 0.9541074, 0.9384464, 0.9203186, 0.8990919,
    0.8738966, 0.8435055, 0.8061264, 0.7590361, 0.6978852, 0.6152707, 0.4974874, 0.3160055, 0.0,
]  # fmt: skip

_Module = torch.nn.Module if torch is not None else object


class _Placed(_Module):
    """Records every device move; a move to a device this machine lacks is recorded only."""

    def __init__(self, name, log):
        super().__init__()
        self.name = name
        self.log = log

    def to(self, *args, **kwargs):
        device = kwargs.get("device", args[0] if args else None)
        if device is not None and not isinstance(device, torch.dtype):
            self.log.append(("to", self.name, str(device)))
            if torch.device(device).type != "cpu":
                return self
        return super().to(*args, **kwargs)


class _Tokenizer:
    """One token per character (its code point), padding id 0; the prompt comes first."""

    def __init__(self):
        self.templated = []

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=False):
        assert tokenize is False and add_generation_prompt is True
        self.templated.append(messages)
        return messages[0]["content"] + "|"

    def __call__(
        self, text, padding=None, padding_side=None, truncation=False, max_length=None,
        return_tensors=None,
    ):  # fmt: skip
        ids = [ord(char) for char in text][:max_length]
        mask = [1] * len(ids)
        if padding == "max_length":
            assert padding_side == "right"
            ids += [0] * (max_length - len(ids))
            mask += [0] * (max_length - len(mask))
        if return_tensors == "pt":
            return {"input_ids": torch.tensor([ids]), "attention_mask": torch.tensor([mask])}
        return {"input_ids": ids, "attention_mask": mask}


class _TextEncoder(_Placed):
    """Hidden state `k` of token `t` is `t / 100 + k` on two channels."""

    def __init__(self, log):
        super().__init__("text_encoder", log)
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.calls = []

    def forward(self, input_ids, attention_mask, position_ids, output_hidden_states, use_cache):
        assert output_hidden_states is True and use_cache is False
        self.log.append(("run", self.name))
        self.calls.append(
            {"input_ids": input_ids, "mask": attention_mask, "positions": position_ids}
        )
        base = input_ids.float()[..., None].expand(-1, -1, 2) / 100.0
        return SimpleNamespace(hidden_states=tuple(base + layer for layer in range(37)))


class _Layer(_Module):
    def __init__(self, index, calls):
        super().__init__()
        self.index = index
        self.calls = calls

    def forward(self, hidden):
        self.calls.append(self.index)
        return hidden * 1.5 + self.index


class _LayeredTextEncoder(_Module):
    """Qwen3-VL's layout: `model.visual` and `model.language_model.layers`. Hidden state `k` is the
    input of layer `k`; the last one is the final-normed output, as Transformers returns it."""

    def __init__(self, layer_count=36):
        super().__init__()
        self.layer_calls = []
        self.model = torch.nn.Module()
        self.model.visual = torch.nn.Linear(2, 2)
        self.model.language_model = torch.nn.Module()
        self.model.language_model.layers = torch.nn.ModuleList(
            _Layer(index, self.layer_calls) for index in range(layer_count)
        )

    def forward(self, input_ids, attention_mask, position_ids, output_hidden_states, use_cache):
        hidden = input_ids.float()[..., None].expand(-1, -1, 2) / 100.0
        states = []
        for layer in self.model.language_model.layers:
            states.append(hidden)
            hidden = layer(hidden)
        states.append(hidden / hidden.abs().amax())
        return SimpleNamespace(hidden_states=tuple(states))


class _Transformer(_Placed):
    """Velocity: the first value of the text embedding, everywhere."""

    def __init__(self, log, *, flow_map, dtype=None):
        super().__init__("transformer", log)
        self.config = SimpleNamespace(flow_map=flow_map)
        self.weight = torch.nn.Parameter(torch.zeros(1, dtype=dtype or torch.float32))
        self.calls = []

    def forward(
        self, *, hidden_states, encoder_hidden_states, timestep, target_timestep, img_ids, txt_ids,
        image_cond_hidden_states, image_cond_ids, return_dict,
    ):  # fmt: skip
        assert return_dict is False
        self.log.append(("run", self.name))
        self.calls.append(
            {
                "hidden_states": hidden_states.clone(),
                "text": float(encoder_hidden_states[0, 0, 0]),
                "timestep": timestep.clone(),
                "target": None if target_timestep is None else target_timestep.clone(),
                "img_ids": img_ids,
                "txt_ids": txt_ids,
                "cond": image_cond_hidden_states,
                "cond_ids": image_cond_ids,
            }
        )
        return (torch.full_like(hidden_states, float(encoder_hidden_states[0, 0, 0])),)


class _Vae(_Placed):
    """Batch-norm statistics with a unit spread; encode gives zeros, decode a grey image."""

    def __init__(self, log):
        super().__init__("vae", log)
        self.bn = torch.nn.BatchNorm2d(128, affine=False)
        self.bn.running_var.fill_(1.0 - 1e-4)
        self.config = SimpleNamespace(batch_norm_eps=1e-4)
        self.encoded = []
        self.decoded = []

    @property
    def dtype(self):
        return self.bn.running_mean.dtype

    def encode(self, pixels):
        self.log.append(("run", "vae.encode"))
        self.encoded.append(pixels)
        _, _, height, width = pixels.shape
        latents = torch.zeros(1, 32, height // 8, width // 8, dtype=pixels.dtype)
        return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: latents))

    def decode(self, latents, return_dict=True):
        self.log.append(("run", "vae.decode"))
        self.decoded.append(latents.clone())
        _, _, height, width = latents.shape
        return (torch.zeros(1, 3, height * 8, width * 8, dtype=latents.dtype),)


def _pipeline(*, flow_map=True, dtype=None):
    log = []
    pipe = Flux3TorchPipeline(
        tokenizer=_Tokenizer(),
        text_encoder=_TextEncoder(log),
        transformer=_Transformer(log, flow_map=flow_map, dtype=dtype),
        vae=_Vae(log),
    )
    return pipe, log


def _zeros(height, width):
    return torch.zeros(1, 128, height // 16, width // 16)


def _picture(width, height):
    pixels = np.arange(width * height * 3, dtype=np.uint32).reshape(height, width, 3) % 251
    return Image.fromarray(pixels.astype(np.uint8))


class TestFlux3Defaults(unittest.TestCase):
    def test_checkpoints(self):
        self.assertEqual(Flux3Defaults.KLEIN.repo_id, "black-forest-labs/flux-3-image-klein")
        self.assertEqual(Flux3Defaults.KLEIN.key, "flux3-image-klein")
        self.assertEqual((Flux3Defaults.KLEIN.steps, Flux3Defaults.KLEIN.guidance), (16, None))
        base = Flux3Defaults.KLEIN_BASE
        self.assertEqual(base.repo_id, "black-forest-labs/flux-3-image-klein-base")
        self.assertEqual(base.key, "flux3-image-klein-base")
        self.assertEqual((base.steps, base.guidance), (50, 3.5))
        self.assertEqual(Flux3Defaults.TEXT_LAYERS, (4, 8, 12, 16, 20, 24, 28, 32))
        self.assertEqual(Flux3TorchPipeline.reference_image_limit, 10)

    def test_checkpoint_for_names_base_before_distilled(self):
        base_names = [
            "black-forest-labs/flux-3-image-klein-base",
            "flux3-image-klein-base",
            "flux3-klein-base",
            "AbstractFramework/flux-3-image-klein-base-8bit",
            "/models/FLUX-3-Image-Klein-Base",
        ]
        distilled_names = [
            "black-forest-labs/flux-3-image-klein",
            "flux3-image-klein",
            "flux3-klein",
            "AbstractFramework/flux-3-image-klein-8bit",
            "unsloth/flux-3-image-klein",
            "diffusers/black-forest-labs/flux-3-image-klein",
            "/hub/models--black-forest-labs--flux-3-image-klein/snapshots/3b767ff9",
        ]
        for name in base_names:
            self.assertIs(Flux3Defaults.checkpoint_for(name), Flux3Defaults.KLEIN_BASE, name)
            self.assertTrue(Flux3TorchPipeline.handles(name))
        for name in distilled_names:
            self.assertIs(Flux3Defaults.checkpoint_for(name), Flux3Defaults.KLEIN, name)
            self.assertTrue(Flux3TorchPipeline.handles(name))

    def test_a_folder_is_handled_by_its_content_whatever_its_name(self):
        transformer = {"_class_name": "Flux3Transformer2DModel", "flow_map": True}
        with tempfile.TemporaryDirectory() as td:
            for name, config, handled in (
                ("unsloth-mirror", transformer, True),
                ("my model", transformer, True),
                ("flux-3-image-klein", {"_class_name": "Flux2Transformer2DModel"}, False),
                ("flux-3-image-klein-base", None, False),
            ):
                folder = Path(td) / name
                folder.mkdir()
                if config is not None:
                    (folder / "transformer").mkdir()
                    (folder / "transformer" / "config.json").write_text(json.dumps(config))
                with self.subTest(name=name):
                    self.assertIs(Flux3TorchPipeline.handles(str(folder)), handled)
                    self.assertIs(Flux3TorchPipeline.handles(folder), handled)

    def test_checkpoint_for_other_models_is_none(self):
        for name in [
            "black-forest-labs/FLUX.2-klein-4B",
            "black-forest-labs/FLUX.2-klein-base-4B",
            "flux2-klein-4b",
            "/models/flux-3-image-klein/some-other-model",
            "",
        ]:
            self.assertIsNone(Flux3Defaults.checkpoint_for(name), name)
            self.assertFalse(Flux3TorchPipeline.handles(name))


class TestFlux3Recipe(unittest.TestCase):
    def test_schedule_for_16_steps(self):
        sigmas = Flux3TorchPipeline.sigmas(16)
        self.assertEqual(len(sigmas), 17)
        for got, expected in zip(sigmas, SIGMAS_16):
            self.assertAlmostEqual(got, expected, delta=1e-6)
        self.assertEqual(sigmas[-1], 0.0)

    def test_schedule_refuses_zero_steps(self):
        with self.assertRaises(ValueError):
            Flux3TorchPipeline.sigmas(0)

    def test_prompt_window_is_a_multiple_of_80_capped_at_8192(self):
        counts = {1: 80, 80: 80, 81: 160, 159: 160, 8150: 8160, 8191: 8192, 9000: 8192}
        for real, padded in counts.items():
            self.assertEqual(Flux3TorchPipeline.padded_token_count(real), padded, real)

    def test_sizes_on_the_16_pixel_grid(self):
        Flux3TorchPipeline.require_grid(384, 512)
        for height, width in [(380, 512), (384, 500), (0, 512)]:
            with self.assertRaises(ValueError):
                Flux3TorchPipeline.require_grid(height, width)


class TestFlux3RuntimeGate(unittest.TestCase):
    def test_missing_classes_name_installed_and_needed_versions(self):
        versions = {"diffusers": "0.38.0", "transformers": "4.56.1"}
        with (
            mock.patch.object(
                Flux3TorchPipeline,
                "_has_class",
                side_effect=lambda module, name: module != "diffusers",
            ),
            mock.patch.object(Flux3TorchPipeline, "_installed_version", side_effect=versions.get),
        ):
            with self.assertRaises(OptionalDependencyMissingError) as caught:
                Flux3TorchPipeline.require_runtime()
        message = str(caught.exception)
        self.assertIn("diffusers >= 0.42.0 (installed 0.38.0)", message)
        self.assertIn("transformers >= 4.57.0 (installed 4.56.1)", message)
        self.assertIn("pip install -U 'diffusers>=0.42.0' 'transformers>=4.57.0'", message)

    def test_present_classes_pass(self):
        with mock.patch.object(Flux3TorchPipeline, "_has_class", return_value=True):
            Flux3TorchPipeline.require_runtime()

    def test_gate_runs_before_any_file_is_read(self):
        gate = OptionalDependencyMissingError("gate")
        with mock.patch.object(Flux3TorchPipeline, "require_runtime", side_effect=gate):
            with self.assertRaises(OptionalDependencyMissingError):
                Flux3TorchPipeline.from_pretrained("/nonexistent/flux-3-image-klein")

    def test_module_import_loads_no_heavy_library(self):
        heavy = ["torch", "diffusers", "transformers", "numpy", "PIL"]
        script = (
            "import sys\n"
            "import abstractvision.backends\n"
            "before = set(sys.modules)\n"
            "import abstractvision.backends.flux3_torch\n"
            "import abstractvision.backends.flux3_defaults\n"
            f"print(sorted(name for name in {heavy!r} if name in set(sys.modules) - before))\n"
        )
        env = dict(
            os.environ, PYTHONPATH=os.pathsep.join([str(SRC), os.environ.get("PYTHONPATH", "")])
        )
        result = subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True, env=env, check=True
        )
        self.assertEqual(result.stdout.strip().splitlines()[-1], "[]")


@unittest.skipUnless(HAS_IMAGING, "needs Pillow and numpy")
class TestFlux3ReferenceSizing(unittest.TestCase):
    def test_one_reference_is_padded_to_the_grid_and_cropped_back(self):
        original = _picture(500, 380)
        (prepared,) = Flux3References.prepare([original])
        self.assertEqual(prepared.image.size, (512, 384))
        self.assertEqual(prepared.crop_box, (6, 2, 506, 382))
        self.assertEqual(
            np.asarray(prepared.image.crop(prepared.crop_box)).tolist(),
            np.asarray(original).tolist(),
        )
        box = prepared.crop_box
        self.assertEqual(Flux3References.resolve_canvas([prepared], None, None), (512, 384, box))
        self.assertEqual(Flux3References.resolve_canvas([prepared], 500, 380), (512, 384, box))
        self.assertEqual(Flux3References.resolve_canvas([prepared], 768, 512), (768, 512, None))

    def test_several_references_are_fitted_and_centre_cropped(self):
        large, small = _picture(1500, 1000), _picture(300, 200)
        first, second = Flux3References.prepare([large, small])
        self.assertEqual(first.image.size, (1248, 832))  # 1254x836 under 1 MP, then the grid
        self.assertEqual(second.image.size, (288, 192))
        self.assertIsNone(first.crop_box)
        self.assertIsNone(second.crop_box)
        self.assertEqual(
            np.asarray(second.image).tolist(), np.asarray(small.crop((6, 4, 294, 196))).tolist()
        )
        self.assertEqual(
            Flux3References.resolve_canvas([first, second], None, None), (1248, 832, None)
        )

    def test_reference_limits(self):
        with self.assertRaises(ValueError):
            Flux3References.prepare([_picture(64, 64)] * 11)
        with self.assertRaises(ValueError):
            Flux3References.prepare([_picture(64, 64), _picture(10, 64)])
        self.assertEqual(Flux3References.resolve_canvas([], None, None), (1024, 1024, None))


@unittest.skipUnless(HAS_TORCH, "needs torch, Pillow and numpy")
class TestFlux3TorchPipeline(unittest.TestCase):
    def test_float16_is_refused(self):
        self.assertIs(Flux3TorchPipeline._model_dtype(torch, None), torch.bfloat16)
        self.assertIs(Flux3TorchPipeline._model_dtype(torch, torch.float32), torch.float32)
        for dtype in (torch.float16, "float16"):
            with self.assertRaises(CapabilityNotSupportedError) as caught:
                Flux3TorchPipeline._model_dtype(torch, dtype)
            self.assertEqual(caught.exception.field, "torch_dtype")
            self.assertEqual(caught.exception.supported, ("bfloat16", "float32"))
        with mock.patch.object(Flux3TorchPipeline, "require_runtime"):
            with self.assertRaises(CapabilityNotSupportedError):
                Flux3TorchPipeline.from_pretrained("flux-3-image-klein", torch_dtype=torch.float16)
        pipe, _ = _pipeline()
        with self.assertRaises(CapabilityNotSupportedError):
            pipe.to(dtype=torch.float16)

    def test_prompt_padding_positions_layers_and_ids(self):
        pipe, _ = _pipeline()
        embeds, text_ids = pipe.encode_prompt("abc")  # "abc|": four real tokens
        call = pipe.text_encoder.calls[-1]
        self.assertEqual(tuple(call["input_ids"].shape), (1, 80))
        self.assertEqual(call["mask"][0].tolist(), [1] * 4 + [0] * 76)
        self.assertEqual(call["positions"][0].tolist(), [0, 1, 2, 3] + [1] * 76)
        self.assertEqual(pipe.tokenizer.templated[-1], [{"role": "user", "content": "abc"}])
        self.assertEqual(tuple(embeds.shape), (1, 80, 16))
        first_token = ord("a") / 100.0
        for block, layer in enumerate(Flux3Defaults.TEXT_LAYERS):
            values = embeds[0, 0, block * 2 : block * 2 + 2].tolist()
            self.assertAlmostEqual(values[0], first_token + layer, places=5)
            self.assertAlmostEqual(values[1], first_token + layer, places=5)
        self.assertEqual(text_ids[:, :3].abs().sum().item(), 0.0)
        self.assertEqual(text_ids[:, 3].tolist(), list(range(80)))
        long_embeds, _ = pipe.encode_prompt("x" * 100)  # 101 real tokens
        self.assertEqual(long_embeds.shape[1], 160)

    def test_image_ids_halve_rows_and_columns(self):
        pipe, _ = _pipeline()
        ids = pipe._image_ids(2, 3, -2)
        self.assertEqual(
            ids.tolist(),
            [
                [0, 0, 0, -2], [0, 0, 0.5, -2], [0, 0, 1.0, -2],
                [0, 0.5, 0, -2], [0, 0.5, 0.5, -2], [0, 0.5, 1.0, -2],
            ],
        )  # fmt: skip
        self.assertEqual(ids.dtype, torch.float32)

    def test_distilled_targets_the_next_sigma_and_zero_at_the_end(self):
        pipe, _ = _pipeline(flow_map=True)
        steps = []
        result = pipe(
            prompt="a",
            width=32,
            height=48,
            num_inference_steps=4,
            latents=_zeros(48, 32),
            callback_on_step_end=lambda p, i, t, kw: steps.append((p, i, t, kw)),
        )
        sigmas = Flux3TorchPipeline.sigmas(4)
        calls = pipe.transformer.calls
        self.assertEqual(len(calls), 4)
        for index, call in enumerate(calls):
            self.assertAlmostEqual(call["timestep"].item(), sigmas[index], places=6)
            self.assertAlmostEqual(call["target"].item(), sigmas[index + 1], places=6)
            self.assertIsNone(call["cond"])
        self.assertEqual(calls[-1]["target"].item(), 0.0)
        self.assertEqual([step[1] for step in steps], [0, 1, 2, 3])
        self.assertTrue(all(step[0] is pipe and step[3] == {} for step in steps))
        self.assertAlmostEqual(steps[0][2], 1000.0)
        self.assertEqual(result.images[0].size, (32, 48))
        self.assertEqual(calls[0]["img_ids"][:, 3].abs().sum().item(), 0.0)

    def test_distilled_refuses_negative_prompt_and_guidance(self):
        pipe, _ = _pipeline(flow_map=True)
        for options, field in (
            ({"negative_prompt": "b"}, "negative_prompt"),
            ({"guidance_scale": 3.5}, "guidance_scale"),
        ):
            with self.subTest(field=field):
                with self.assertRaises(CapabilityNotSupportedError) as caught:
                    pipe(prompt="a", width=32, height=32, **options)
                self.assertEqual(caught.exception.field, field)
        self.assertEqual(pipe.transformer.calls, [])
        pipe(prompt="a", guidance_scale=1.0, width=32, height=32, num_inference_steps=2)
        self.assertEqual(len(pipe.transformer.calls), 2)

    def test_base_guides_in_float32(self):
        pipe, _ = _pipeline(flow_map=False)
        pipe(prompt="b", width=32, height=32, num_inference_steps=2, latents=_zeros(32, 32))
        calls = pipe.transformer.calls
        self.assertEqual(len(calls), 4)  # conditional then unconditional, per step
        self.assertTrue(all(call["target"] is None for call in calls))
        self.assertEqual(pipe.tokenizer.templated[-1], [{"role": "user", "content": ""}])
        conditional, unconditional = ord("b") / 100.0 + 4, ord("|") / 100.0 + 4
        self.assertAlmostEqual(calls[0]["text"], conditional, places=5)
        self.assertAlmostEqual(calls[1]["text"], unconditional, places=5)
        guided = unconditional + 3.5 * (conditional - unconditional)
        # Constant velocity over a schedule from 1 to 0: the final state is the start minus it.
        decoded = pipe.vae.decoded[-1]
        self.assertTrue(torch.allclose(decoded, torch.full_like(decoded, -guided), atol=1e-4))

        low = torch.tensor([1.0, 2.0], dtype=torch.bfloat16)
        high = torch.tensor([3.0, 2.5], dtype=torch.bfloat16)
        mixed = Flux3TorchPipeline.guided_velocity(high, low, 3.5)
        self.assertEqual(mixed.dtype, torch.float32)
        self.assertEqual(mixed.tolist(), [8.0, 3.75])

    def test_base_at_guidance_one_runs_the_conditional_pass_alone(self):
        pipe, _ = _pipeline(flow_map=False)
        pipe(
            prompt="b",
            width=32,
            height=32,
            num_inference_steps=2,
            guidance_scale=1.0,
            latents=_zeros(32, 32),
        )
        calls = pipe.transformer.calls
        self.assertEqual(len(calls), 2)  # one transformer call per step
        conditional = ord("b") / 100.0 + 4
        self.assertTrue(all(abs(call["text"] - conditional) < 1e-5 for call in calls))
        self.assertEqual(len(pipe.text_encoder.calls), 1)  # no unconditional prompt is encoded
        decoded = pipe.vae.decoded[-1]
        self.assertTrue(torch.allclose(decoded, torch.full_like(decoded, -conditional), atol=1e-4))

    def test_base_refuses_a_negative_prompt_at_guidance_one(self):
        pipe, _ = _pipeline(flow_map=False)
        with self.assertRaises(CapabilityNotSupportedError) as caught:
            pipe(prompt="b", negative_prompt="c", guidance_scale=1.0, width=32, height=32)
        self.assertEqual(caught.exception.field, "negative_prompt")
        self.assertEqual(pipe.transformer.calls, [])
        pipe(
            prompt="b",
            negative_prompt="c",
            guidance_scale=1.5,
            width=32,
            height=32,
            num_inference_steps=1,
        )
        self.assertEqual(len(pipe.transformer.calls), 2)

    def test_base_refuses_guidance_below_one(self):
        pipe, _ = _pipeline(flow_map=False)
        for scale in (0.5, 0.0, -2.0):
            with self.subTest(scale=scale):
                with self.assertRaises(CapabilityNotSupportedError) as caught:
                    pipe(prompt="b", guidance_scale=scale, width=32, height=32)
                self.assertEqual(caught.exception.field, "guidance_scale")
        self.assertEqual(pipe.transformer.calls, [])
        self.assertEqual(pipe.text_encoder.calls, [])

    def test_state_returns_to_the_model_dtype_each_step(self):
        pipe, _ = _pipeline(flow_map=True, dtype=torch.bfloat16)
        pipe(prompt="a", width=32, height=32, num_inference_steps=3)
        self.assertTrue(
            all(c["hidden_states"].dtype == torch.bfloat16 for c in pipe.transformer.calls)
        )
        self.assertTrue(all(c["timestep"].dtype == torch.bfloat16 for c in pipe.transformer.calls))
        self.assertEqual(pipe.vae.decoded[-1].dtype, torch.float32)

    def test_noise_is_drawn_on_the_cpu_from_the_generator(self):
        pipe, _ = _pipeline()
        pipe(
            prompt="a",
            width=32,
            height=48,
            num_inference_steps=2,
            generator=torch.Generator().manual_seed(7),
        )
        expected = torch.randn((1, 128, 3, 2), generator=torch.Generator().manual_seed(7))
        expected = expected.flatten(2).transpose(1, 2)
        self.assertTrue(torch.equal(pipe.transformer.calls[0]["hidden_states"], expected))
        with self.assertRaises(ValueError):
            pipe(prompt="a", width=32, height=32, latents=torch.zeros(1, 128, 3, 2))

    def test_one_reference_runs_on_its_canvas_and_crops_back(self):
        pipe, _ = _pipeline()
        result = pipe(prompt="a", image=_picture(500, 380), num_inference_steps=2)
        self.assertEqual(result.images[0].size, (500, 380))
        self.assertEqual(tuple(pipe.vae.encoded[0].shape), (1, 3, 384, 512))
        call = pipe.transformer.calls[0]
        self.assertEqual(tuple(call["hidden_states"].shape), (1, 24 * 32, 128))
        self.assertEqual(tuple(call["cond"].shape), (1, 24 * 32, 128))
        self.assertEqual(call["cond_ids"][:, 3].unique().tolist(), [-1.0])

    def test_several_references_keep_the_first_canvas(self):
        pipe, _ = _pipeline()
        result = pipe(prompt="a", image=[_picture(64, 48), _picture(32, 32)], num_inference_steps=2)
        self.assertEqual(result.images[0].size, (64, 48))
        call = pipe.transformer.calls[0]
        self.assertEqual(tuple(call["cond"].shape), (1, 12 + 4, 128))
        self.assertEqual(call["cond_ids"][:, 3].tolist(), [-1.0] * 12 + [-2.0] * 4)
        with self.assertRaises(ValueError):
            pipe(prompt="a", image=[_picture(32, 32)] * 11)

    def test_offload_places_one_network_at_a_time(self):
        pipe, log = _pipeline()
        pipe.enable_model_cpu_offload("cpu:0")
        self.assertEqual(str(pipe.device), "cpu")
        self.assertEqual(str(pipe._execution_device), "cpu:0")
        self.assertEqual(
            sorted(entry for entry in log if entry[0] == "to"),
            [("to", "text_encoder", "cpu"), ("to", "transformer", "cpu"), ("to", "vae", "cpu")],
        )
        log.clear()
        pipe(prompt="a", image=_picture(32, 32), num_inference_steps=2)
        self.assertEqual(
            log,
            [
                ("to", "text_encoder", "cpu:0"), ("run", "text_encoder"), ("to", "text_encoder", "cpu"),
                ("to", "vae", "cpu:0"), ("run", "vae.encode"), ("to", "vae", "cpu"),
                ("to", "transformer", "cpu:0"), ("run", "transformer"), ("run", "transformer"),
                ("to", "transformer", "cpu"),
                ("to", "vae", "cpu:0"), ("run", "vae.decode"), ("to", "vae", "cpu"),
            ],
        )  # fmt: skip

    def test_offload_on_cuda_empties_the_cache_between_stages(self):
        pipe, log = _pipeline()
        pipe.enable_model_cpu_offload("cuda:0")
        log.clear()
        with mock.patch.object(torch.cuda, "empty_cache") as empty_cache:
            with pipe._placed(pipe.transformer):
                self.assertEqual(log, [("to", "transformer", "cuda:0")])
        self.assertEqual(log[-1], ("to", "transformer", "cpu"))
        empty_cache.assert_called_once()

    def test_to_places_everything_and_keeps_the_autoencoder_in_float32(self):
        pipe, log = _pipeline(dtype=torch.float32)
        pipe.enable_model_cpu_offload("cpu:0")
        log.clear()
        pipe.to("cpu:0", dtype=torch.bfloat16)
        self.assertEqual(pipe.dtype, torch.bfloat16)
        self.assertEqual(pipe.text_encoder.weight.dtype, torch.bfloat16)
        self.assertEqual(pipe.vae.dtype, torch.float32)
        self.assertEqual(str(pipe.device), "cpu:0")
        self.assertEqual(
            [entry for entry in log if entry[0] == "to"],
            [
                ("to", "text_encoder", "cpu:0"),
                ("to", "transformer", "cpu:0"),
                ("to", "vae", "cpu:0"),
            ],
        )
        self.assertEqual(sorted(pipe.components), ["text_encoder", "transformer", "vae"])

    def test_raising_from_the_step_callback_stops_the_run(self):
        pipe, _ = _pipeline()

        def cancel(*_args):
            raise RuntimeError("cancelled")

        with self.assertRaises(RuntimeError):
            pipe(
                prompt="a", width=32, height=32, num_inference_steps=4, callback_on_step_end=cancel
            )
        self.assertEqual(len(pipe.transformer.calls), 1)
        self.assertEqual(pipe.vae.decoded, [])


@unittest.skipUnless(HAS_TORCH, "needs torch, Pillow and numpy")
class TestFlux3Loading(unittest.TestCase):
    def _load(self, source):
        log, tokenizer_calls, encoders = [], [], []

        def tokenizer(*args, **kwargs):
            tokenizer_calls.append((args, kwargs))
            return _Tokenizer()

        def text_encoder(*_args, **_kwargs):
            encoders.append(_LayeredTextEncoder())
            return encoders[-1]

        def loader(build):
            return SimpleNamespace(from_pretrained=build)

        modules = {
            "diffusers": SimpleNamespace(
                Flux3Transformer2DModel=loader(lambda *a, **k: _Transformer(log, flow_map=True)),
                AutoencoderKLFlux2=loader(lambda *a, **k: _Vae(log)),
            ),
            "transformers": SimpleNamespace(
                AutoTokenizer=loader(tokenizer),
                Qwen3VLForConditionalGeneration=loader(text_encoder),
            ),
        }
        with (
            mock.patch.object(Flux3TorchPipeline, "require_runtime"),
            mock.patch.dict(sys.modules, modules),
        ):
            pipe = Flux3TorchPipeline.from_pretrained(source)
        return pipe, tokenizer_calls, encoders

    def test_from_a_folder_the_tokenizer_is_read_from_its_text_encoder_folder(self):
        hub = {"local_files_only": True, "cache_dir": None, "revision": None}
        with tempfile.TemporaryDirectory() as td:
            _, calls, _ = self._load(td)
        self.assertEqual(calls, [((str(Path(td) / "text_encoder"),), hub)])
        repo_id = "black-forest-labs/flux-3-image-klein"
        _, calls, _ = self._load(repo_id)
        self.assertEqual(calls, [((repo_id,), dict(hub, subfolder="text_encoder"))])

    def test_loading_drops_the_vision_tower_and_the_layers_past_the_last_read_state(self):
        pipe, _, (encoder,) = self._load("black-forest-labs/flux-3-image-klein")
        self.assertIs(pipe.text_encoder, encoder)
        self.assertFalse(hasattr(encoder.model, "visual"))
        self.assertEqual(len(encoder.model.language_model.layers), 33)

    def test_dropped_layers_leave_the_read_hidden_states_unchanged(self):
        whole = _LayeredTextEncoder()
        trimmed = Flux3TorchPipeline._drop_unread_modules(_LayeredTextEncoder())
        inputs = {
            "input_ids": torch.tensor([[97, 98, 0]]),
            "attention_mask": torch.tensor([[1, 1, 0]]),
            "position_ids": torch.tensor([[0, 1, 1]]),
            "output_hidden_states": True,
            "use_cache": False,
        }
        expected = whole(**inputs).hidden_states
        got = trimmed(**inputs).hidden_states
        for index in range(max(Flux3Defaults.TEXT_LAYERS) + 1):
            self.assertTrue(torch.equal(got[index], expected[index]), index)
        self.assertEqual(trimmed.layer_calls, list(range(33)))

        pipes = []
        for encoder in (_LayeredTextEncoder(), trimmed):
            pipe, _ = _pipeline()
            pipe.text_encoder = encoder
            pipes.append(pipe)
        whole_embeds, whole_ids = pipes[0].encode_prompt("abc")
        trimmed_embeds, trimmed_ids = pipes[1].encode_prompt("abc")
        self.assertTrue(torch.equal(whole_embeds, trimmed_embeds))
        self.assertTrue(torch.equal(whole_ids, trimmed_ids))

    def test_an_encoder_of_another_layout_is_left_whole(self):
        flat = _TextEncoder([])
        self.assertIs(Flux3TorchPipeline._drop_unread_modules(flat), flat)
        short = _LayeredTextEncoder(layer_count=33)
        Flux3TorchPipeline._drop_unread_modules(short)
        self.assertEqual(len(short.model.language_model.layers), 33)
        self.assertTrue(hasattr(short.model, "visual"))
        blind = _LayeredTextEncoder()
        del blind.model.visual
        Flux3TorchPipeline._drop_unread_modules(blind)
        self.assertEqual(len(blind.model.language_model.layers), 36)

    def test_the_installed_qwen3_vl_class_keeps_the_read_hidden_states(self):
        try:
            from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration
        except ImportError:
            self.skipTest("needs a Transformers release with Qwen3-VL")
        import copy

        config = Qwen3VLConfig(
            text_config={
                "vocab_size": 128,
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_hidden_layers": 36,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 8,
                "rope_scaling": {"rope_type": "default", "mrope_section": [1, 1, 2]},
            },
            vision_config={
                "depth": 2,
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_heads": 2,
                "out_hidden_size": 16,
                "deepstack_visual_indexes": [0, 1],
                "patch_size": 4,
                "num_position_embeddings": 16,
            },
        )
        torch.manual_seed(0)
        whole = Qwen3VLForConditionalGeneration(config).eval()
        trimmed = Flux3TorchPipeline._drop_unread_modules(copy.deepcopy(whole))
        self.assertFalse(hasattr(trimmed.model, "visual"))
        self.assertEqual(len(trimmed.model.language_model.layers), 33)
        input_ids = torch.randint(1, 128, (1, 10))
        attention_mask = torch.ones_like(input_ids)
        attention_mask[:, 7:] = 0
        inputs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": torch.arange(10)[None].masked_fill(attention_mask == 0, 1),
            "output_hidden_states": True,
            "use_cache": False,
        }
        with torch.inference_mode():
            expected = whole(**inputs).hidden_states
            got = trimmed(**inputs).hidden_states
        for index in range(max(Flux3Defaults.TEXT_LAYERS) + 1):
            self.assertTrue(torch.equal(got[index], expected[index]), index)


if __name__ == "__main__":
    unittest.main()
