from __future__ import annotations

import importlib.util
import json
import re
import shutil
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from abstractvision.backends.flux3_torch_lora import (
    Flux3LoraAdapter,
    Flux3LoraHeader,
    Flux3LoraNames,
    Flux3LoraPlan,
    Flux3LoraSources,
    Flux3TorchLora,
    Flux3TransformerLayers,
)
from abstractvision.capability_assets import load_json_asset
from abstractvision.errors import CapabilityNotSupportedError
from abstractvision.types import LoRAAdapterSpec

try:
    import numpy as np
    import torch
    from safetensors.torch import save_file
except Exception:  # the runtime of the FLUX.3 torch pipeline is optional
    torch = None

try:
    from diffusers import Flux3Transformer2DModel
except Exception:
    Flux3Transformer2DModel = None

HAS_TORCH = torch is not None
# A cached repository is read through huggingface_hub, which a base install does not have.
HAS_HUB = importlib.util.find_spec("huggingface_hub") is not None

KEY_LISTS = Path(__file__).parent / "resources" / "flux3_lora_keys"
AUSBOSS = "ausboss__FLUX-3-Image-Klein-Outpaint-LoRA"
RELIGHT = "pandacooming__FLUX-3-Image-Klein-TrueRelight-LoRA"
MUINEZ = "Muinez__flux3-klein-distil-4step"
PDD_COMFY = "NoiseToNova__Flux-3-Klein-turbo-pdd-4_8-steps.comfy"
TERMINUS_COMFY = "terminusresearch__flux-3-klein-image-distilled-lora-extract.comfy"

# The adapter rules both repositories follow, with one synthetic file per case.
SHARED_CASES = json.loads((KEY_LISTS / "flux3_lora_cases.txt").read_text(encoding="utf-8"))

TENSOR_LINE = re.compile(r"^(\S+) ([A-Z0-9]+) ?(\S*)$")

# Files under a .safetensors name whose first eight bytes give no usable header length.
NOT_SAFETENSORS = (
    b"\0" * 4,
    b"version https://git-lfs.github.com/spec/v1\noid sha256:0000\nsize 123\n",
    b"<!DOCTYPE html><html><body>404</body></html>",
)


def _records(path=None):
    if path is None:
        record = load_json_asset(
            package="abstractvision",
            default_asset_path=Flux3TransformerLayers.ASSET,
            label="FLUX.3 transformer layers",
        )
    else:
        record = json.loads(Path(path).read_text(encoding="utf-8"))
    return record["checkpoints"]


FULL_SIZE = {record["config"]["flow_map"]: record for record in _records()}
TINY = {
    record["config"]["flow_map"]: record
    for record in _records(KEY_LISTS / "flux3_tiny_transformer_layers.json")
}


def _layers(record):
    return {name: tuple(shape) for name, shape in record["layers"].items()}


def _safetensors_bytes(header, data):
    text = json.dumps(header).encode()
    return struct.pack("<Q", len(text)) + text + data


def _undecodable_files():
    # Whole headers over bytes the safetensors reader would not give tensors from, beside the
    # same file intact; one rank-2 F32 pair on a layer of the tiny distilled transformer.
    module = "single_transformer_blocks.0.attn.to_q"
    out_features, in_features = _layers(TINY[True])[module]
    down, up = f"transformer.{module}.lora_A.weight", f"transformer.{module}.lora_B.weight"
    middle, end = 2 * in_features * 4, (2 * in_features + out_features * 2) * 4
    data = bytes(end)

    def pair(down_offsets=(0, middle), up_offsets=(middle, end), down_shape=(2, in_features)):
        return {
            down: {"dtype": "F32", "shape": list(down_shape), "data_offsets": list(down_offsets)},
            up: {"dtype": "F32", "shape": [out_features, 2], "data_offsets": list(up_offsets)},
        }

    alpha = {"dtype": "F32", "shape": [1], "data_offsets": [-4, 0]}
    return _safetensors_bytes(pair(), data), {
        "cut short": _safetensors_bytes(pair(), data[:-1]),
        "no data": _safetensors_bytes(pair(), b""),
        "trailing bytes": _safetensors_bytes(pair(), data + bytes(8)),
        "overlapping offsets": _safetensors_bytes(pair(up_offsets=(0, end - middle)), data),
        "negative offsets": _safetensors_bytes(
            {**pair(), f"transformer.{module}.alpha": alpha}, data
        ),
        "offsets not counts": _safetensors_bytes(pair(down_offsets=(0.0, middle)), data),
        "shape against its bytes": _safetensors_bytes(pair(down_shape=(1, in_features)), data),
        "metadata a number": _safetensors_bytes({**pair(), "__metadata__": 5}, data),
        "metadata a list": _safetensors_bytes({**pair(), "__metadata__": ["a"]}, data),
        "metadata a string": _safetensors_bytes({**pair(), "__metadata__": "abc"}, data),
        "metadata values not text": _safetensors_bytes(
            {**pair(), "__metadata__": {"lora_adapter_metadata": {"lora_alpha": 8}}}, data
        ),
    }


def _key_list_header(stem):
    # The lists hold names and shapes, no tensor values: every per-layer alpha reads as 1.
    shapes, dtypes = {}, {}
    for line in (KEY_LISTS / f"{stem}.keys.txt").read_text(encoding="utf-8").splitlines():
        if not line or line.startswith(("#", " ")):
            continue
        name, dtypes[name], shape = TENSOR_LINE.match(line).groups()
        shapes[name] = tuple(int(side) for side in shape.split("x")) if shape else ()
    alphas = {key: 1.0 for key in shapes if key.endswith(".alpha")}
    return Flux3LoraHeader(name=stem, shapes=shapes, dtypes=dtypes, metadata={}, alphas=alphas)


def _full_size_targets(flow_map):
    return Flux3LoraNames.targets(_layers(FULL_SIZE[flow_map]))


def _tiny(flow_map=True, dtype=None):
    # Plain torch layers under the names and shapes the Diffusers class gives them at a tiny size.
    torch.manual_seed(0)
    transformer = torch.nn.Module()
    for name, (out_features, in_features) in _layers(TINY[flow_map]).items():
        parent = transformer
        *path, leaf = name.split(".")
        for part in path:
            if part not in parent._modules:
                parent.add_module(part, torch.nn.Module())
            parent = parent._modules[part]
        parent.add_module(leaf, torch.nn.Linear(in_features, out_features, bias=False))
    transformer.config = SimpleNamespace(flow_map=flow_map)
    transformer.eval()
    return transformer.to(dtype) if dtype is not None else transformer


def _save_snapshot(transformer, folder, shards=1):
    folder.mkdir(parents=True)
    state = {
        name: tensor.detach().contiguous() for name, tensor in transformer.state_dict().items()
    }
    if shards == 1:
        save_file(state, str(folder / "diffusion_pytorch_model.safetensors"))
        return folder
    names = sorted(state)
    weight_map = {}
    for shard in range(shards):
        file = f"diffusion_pytorch_model-{shard + 1:05d}-of-{shards:05d}.safetensors"
        part = names[shard::shards]
        save_file({name: state[name] for name in part}, str(folder / file))
        weight_map.update(dict.fromkeys(part, file))
    (folder / Flux3TorchLora.INDEX_FILE).write_text(json.dumps({"weight_map": weight_map}))
    return folder


def _weights(transformer):
    return {name: param.detach().clone() for name, param in transformer.named_parameters()}


def _bits(tensor):
    view = {torch.bfloat16: torch.int16, torch.float32: torch.int32}[tensor.dtype]
    return tensor.detach().cpu().contiguous().view(view)


class Flux3TransformerLayersTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def _folder(self, config):
        folder = Path(self.tmp.name) / f"transformer{len(list(Path(self.tmp.name).iterdir()))}"
        folder.mkdir()
        (folder / "config.json").write_text(json.dumps(config))
        return folder

    def test_the_checkpoint_is_read_from_the_transformer_configuration(self):
        distilled = {"_class_name": "Flux3Transformer2DModel", **FULL_SIZE[True]["config"]}
        base = {key: value for key, value in distilled.items() if key != "flow_map"}
        self.assertEqual(len(Flux3TransformerLayers.recorded(self._folder(distilled))), 273)
        self.assertEqual(len(Flux3TransformerLayers.recorded(self._folder(base))), 271)
        self.assertIsNone(Flux3TransformerLayers.recorded(self._folder({**base, "num_layers": 6})))
        self.assertIsNone(Flux3TransformerLayers.recorded(Path(self.tmp.name) / "absent"))
        self.assertIsNone(Flux3TransformerLayers.recorded(None))

    @unittest.skipUnless(
        HAS_TORCH and Flux3Transformer2DModel is not None,
        "needs torch and a diffusers with Flux3Transformer2DModel",
    )
    def test_the_recorded_layers_are_those_of_the_diffusers_class(self):
        for record in [*FULL_SIZE.values(), *TINY.values()]:
            with torch.device("meta"):
                transformer = Flux3Transformer2DModel(**record["config"])
            live = Flux3TransformerLayers.of(transformer)
            self.assertEqual(
                Flux3TransformerLayers.architecture(dict(transformer.config)), record["config"]
            )
            self.assertEqual(live, _layers(record))
            self.assertEqual(list(live), list(record["layers"]))


class Flux3LoraNamesTests(unittest.TestCase):
    def test_every_linear_layer_has_its_diffusers_and_its_bfl_name(self):
        for flow_map, layers in ((True, 273), (False, 271)):
            targets = _full_size_targets(flow_map)
            modules = {target.module for target in targets.values()}
            self.assertEqual(len(modules), layers)
            self.assertEqual(len(targets), 2 * layers)
            self.assertEqual(
                [name for name, target in targets.items() if target.swap_halves],
                ["final_layer.image.adaLN_modulation.1"],
            )

    def test_the_names_of_each_kind_of_layer(self):
        expected = {
            "mode_blocks.image_cond.3.attn.to_out.0": "content_mode_blocks.image_cond.3.attn_out",
            "txt_mode_blocks.0.ff.linear_in": "txt_mode_blocks.0.mlp_in",
            "single_transformer_blocks.27.attn.to_k": "single_blocks.27.k_proj",
            "context_embedder": "txt_in",
            "timestep_embedder.linear_2": "time_in.out_layer",
            "target_timestep_embedder.linear_1": "ref_time_in.in_layer",
            "x_embedders.image_cond": "emb_in.image_cond",
            "early_stream_modulations.txt.linear": "early_stream_modulations.txt.lin",
            "single_stream_modulations.image.linear": "single_stream_modulations.image.lin",
            "norm_out.linear": "final_layer.image.adaLN_modulation.1",
            "proj_out": "final_layer.image.linear",
        }
        targets = _full_size_targets(True)
        for diffusers, bfl in expected.items():
            self.assertEqual(Flux3LoraNames.bfl_name(diffusers), bfl)
            self.assertEqual(targets[bfl].module, diffusers)


class Flux3LoraKeyListTests(unittest.TestCase):
    def _assert_read(self, stem, flow_map, layers):
        header = _key_list_header(stem)
        plan = Flux3LoraPlan.build(header, _full_size_targets(flow_map))
        self.assertEqual(len(plan), layers)
        used = [key for layer in plan for key in (layer.down_key, layer.up_key)]
        used += [key for key in header.shapes if key.endswith(".alpha")]
        # One key, one slot: every key used once, and nothing left over.
        self.assertEqual(sorted(used), sorted(header.shapes))
        self.assertEqual(len({layer.module for layer in plan}), layers)
        return plan

    def _assert_refused(self, stem, flow_map, words):
        with self.assertRaisesRegex(CapabilityNotSupportedError, words):
            Flux3LoraPlan.build(_key_list_header(stem), _full_size_targets(flow_map))

    def test_the_ai_toolkit_outpaint_adapter_is_read_on_both_models(self):
        for flow_map in (True, False):
            plan = self._assert_read(AUSBOSS, flow_map, 258)
            self.assertTrue(all(layer.rank == 32 for layer in plan))

    def test_the_diffusers_relight_adapter_is_read_on_both_models(self):
        for flow_map in (True, False):
            plan = self._assert_read(RELIGHT, flow_map, 258)
            self.assertTrue(all((layer.factor, layer.rank) == (1.0, 32) for layer in plan))
            self.assertIn("mode_blocks.image.0.attn.to_out.0", {layer.module for layer in plan})

    def test_the_kohya_style_adapter_is_read_with_its_globals_and_the_swapped_modulation(self):
        for flow_map in (True, False):
            plan = self._assert_read(MUINEZ, flow_map, 271)
            swapped = [layer.module for layer in plan if layer.swap_halves]
            self.assertEqual(swapped, ["norm_out.linear"])

    def test_the_few_step_adapter_with_output_heads_is_refused(self):
        for flow_map in (True, False):
            self._assert_refused(PDD_COMFY, flow_map, "few-step adapter with its own output heads")

    def test_the_distillation_extract_is_refused(self):
        for flow_map in (True, False):
            self._assert_refused(
                TERMINUS_COMFY, flow_map, "distillation extract: use the distilled model"
            )


class Flux3LoraPlanTests(unittest.TestCase):
    MODULE = "single_transformer_blocks.0.attn.to_q"

    def _build(self, rank=2, metadata=None):
        out_features, in_features = _layers(TINY[True])[self.MODULE]
        down = f"transformer.{self.MODULE}.lora_A.weight"
        up = f"transformer.{self.MODULE}.lora_B.weight"
        header = Flux3LoraHeader(
            name="style.safetensors",
            shapes={down: (rank, in_features), up: (out_features, rank)},
            dtypes={down: "F32", up: "F32"},
            metadata=metadata or {},
            alphas={},
        )
        return Flux3LoraPlan.build(header, Flux3LoraNames.targets(_layers(TINY[True])))

    def test_peft_numbers_a_float_cannot_hold_are_refused(self):
        huge = "1" + "0" * 400
        cases = (
            (f'{{"lora_alpha": {huge}}}', "lora_alpha that is not a finite positive number"),
            ('{"lora_alpha": 1e400}', "lora_alpha that is not a finite positive number"),
            (f'{{"r": {huge}, "lora_alpha": 8}}', "r = 1000.* which is not a finite number"),
            ('{"r": Infinity}', "r = inf in its PEFT metadata, which is not a finite number"),
        )
        for packed, words in cases:
            with self.subTest(packed=packed[:40]):
                with self.assertRaisesRegex(CapabilityNotSupportedError, words):
                    self._build(metadata={"lora_adapter_metadata": packed})
        self.assertEqual(self._build(metadata={"lora_adapter_metadata": '{"r": 2}'})[0].factor, 1.0)

    def test_matrices_of_rank_zero_are_refused_by_key(self):
        with self.assertRaisesRegex(
            CapabilityNotSupportedError,
            re.escape(
                f"style.safetensors does not fit this FLUX.3 transformer: "
                f"transformer.{self.MODULE}.lora_A.weight has the shape [0, "
            )
            + r".* with a rank of at least 1\.",
        ):
            self._build(rank=0)


@unittest.skipUnless(HAS_TORCH, "needs torch and safetensors")
class Flux3LoraSharedCasesTests(unittest.TestCase):
    SCALE = 0.75

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.transformer = _tiny()
        self.targets = Flux3LoraNames.targets(_layers(TINY[True]))
        self.snapshot = _save_snapshot(self.transformer, self.root / "snapshot" / "transformer")

    TYPES = {
        "F64": "float64",
        "F32": "float32",
        "F16": "float16",
        "BF16": "bfloat16",
        "I64": "int64",
        "I32": "int32",
        "I16": "int16",
        "I8": "int8",
        "U8": "uint8",
        "BOOL": "bool",
    }

    def _type(self, case, field):
        return getattr(torch, self.TYPES[case.get(field, "F32")])

    def _write(self, case):
        generator = torch.Generator().manual_seed(7)
        prefix, (down_suffix, up_suffix) = case["prefix"], case["suffix"]
        ranks = case.get("ranks") or [case["rank"]] * len(case["modules"])
        matrix_type = self._type(case, "matrix_dtype")
        known = self.targets[case["modules"][0]]
        suffixes = [(down_suffix, up_suffix)]
        if case.get("also_with_suffix"):
            suffixes.append(tuple(case["also_with_suffix"]))
        tensors, pairs = {}, []
        for module, rank in zip(case["modules"], ranks):
            out_features, in_features = self.targets.get(module, known).shape
            down = torch.randn(rank, in_features, generator=generator).to(matrix_type)
            up = torch.randn(out_features, rank, generator=generator).to(matrix_type)
            pairs.append((down, up))
            for down_name, up_name in suffixes:
                tensors[f"{prefix}{module}.{down_name}"] = down
                tensors[f"{prefix}{module}.{up_name}"] = up
        for index, values in case["alpha"].items():
            tensors[f"{prefix}{case['modules'][int(index)]}.alpha"] = torch.tensor(
                [float(value) for value in values]
            ).to(self._type(case, "alpha_dtype"))
        if case.get("also_with_prefix"):
            for key in list(tensors):
                tensors[case["also_with_prefix"] + key[len(prefix) :]] = tensors[key]
        for ending in case.get("drop_keys_ending", []):
            tensors = {key: value for key, value in tensors.items() if not key.endswith(ending)}
        metadata = {
            key: json.dumps(value) if isinstance(value, dict) else value
            for key, value in case["metadata"].items()
        }
        path = self.root / f"{case['name']}.safetensors"
        save_file(
            {key: value.clone() for key, value in tensors.items()},
            str(path),
            metadata=metadata or None,
        )
        return path, pairs

    def test_each_shared_case(self):
        self.assertEqual(len(SHARED_CASES["cases"]), 55)
        for case in SHARED_CASES["cases"]:
            with self.subTest(case=case["name"]):
                self._check(case)

    def _check(self, case):
        path, pairs = self._write(case)
        adapter = Flux3LoraAdapter(path=path, scale=self.SCALE)
        lora = Flux3TorchLora(self.transformer, self.snapshot)
        before = _weights(self.transformer)
        expect = case["expect"]
        if expect["outcome"] == "refused":
            for attempt in (
                # Before any weight loads, against the recorded layers; then at the merge.
                lambda: Flux3TorchLora.check([adapter], _layers(TINY[True])),
                lambda: lora.apply([adapter]),
            ):
                with self.assertRaises(CapabilityNotSupportedError) as raised:
                    attempt()
                self.assertIn(expect["about"].lower(), str(raised.exception).lower())
            for name, param in self.transformer.named_parameters():
                self.assertTrue(torch.equal(param, before[name]), name)
            return
        self.assertEqual(expect["outcome"], "read")
        lora.apply([adapter])
        modules = dict(self.transformer.named_modules())
        for module, (down, up), factor in zip(case["modules"], pairs, expect["factors"]):
            name = self.targets[module].module
            change = modules[name].weight.detach().double() - before[f"{name}.weight"].double()
            np.testing.assert_allclose(
                change.numpy(),
                (self.SCALE * factor * (up.double() @ down.double())).numpy(),
                rtol=1e-5,
                atol=1e-5,
            )
        lora.apply([])


@unittest.skipUnless(HAS_TORCH, "needs torch and safetensors")
class Flux3TorchLoraMergeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.count = 0

    def _snapshot(self, transformer, shards=1):
        self.count += 1
        return _save_snapshot(
            transformer, self.root / f"snapshot{self.count}" / "transformer", shards
        )

    def _file(self, tensors, metadata=None):
        self.count += 1
        path = self.root / f"adapter{self.count}.safetensors"
        save_file(
            {key: value.clone() for key, value in tensors.items()}, str(path), metadata=metadata
        )
        return path

    @staticmethod
    def _pair(transformer, module, rank, seed):
        generator = torch.Generator().manual_seed(seed)
        out_features, in_features = dict(transformer.named_modules())[module].weight.shape
        down = torch.randn(rank, in_features, generator=generator)
        up = torch.randn(out_features, rank, generator=generator)
        return down, up

    @staticmethod
    def _expected(weight, terms):
        result = weight.detach().double().numpy().copy()
        for scale, factor, down, up in terms:
            result += scale * factor * (up.double().numpy() @ down.double().numpy())
        return result

    def _lora(self, transformer):
        return Flux3TorchLora(transformer, self._snapshot(transformer))

    def test_the_bfl_final_modulation_is_swapped_and_the_diffusers_one_is_not(self):
        first, second = _tiny(), _tiny()
        down, up = self._pair(first, "norm_out.linear", 3, seed=2)
        half = up.shape[0] // 2
        swapped_up = torch.cat([up[half:], up[:half]])
        bfl = self._file(
            {
                "diffusion_model.final_layer.image.adaLN_modulation.1.lora_A.weight": down,
                "diffusion_model.final_layer.image.adaLN_modulation.1.lora_B.weight": swapped_up,
            }
        )
        diffusers = self._file(
            {
                "transformer.norm_out.linear.lora_A.weight": down,
                "transformer.norm_out.linear.lora_B.weight": up,
            }
        )
        original = first.norm_out.linear.weight.detach().clone()
        self._lora(first).apply([Flux3LoraAdapter(path=bfl)])
        self._lora(second).apply([Flux3LoraAdapter(path=diffusers)])
        expected = self._expected(original, [(1.0, 1.0, down, up)])
        np.testing.assert_allclose(
            first.norm_out.linear.weight.detach().double().numpy(), expected, atol=1e-6
        )
        np.testing.assert_allclose(
            second.norm_out.linear.weight.detach().double().numpy(), expected, atol=1e-6
        )

    def test_several_adapters_stack_each_with_its_scale(self):
        transformer = _tiny()
        module = "mode_blocks.image.0.ff.linear_in"
        down_1, up_1 = self._pair(transformer, module, 2, seed=3)
        down_2, up_2 = self._pair(transformer, module, 4, seed=4)
        first = self._file({f"{module}.lora_A.weight": down_1, f"{module}.lora_B.weight": up_1})
        second = self._file(
            {
                "diffusion_model.content_mode_blocks.image.0.mlp_in.lora_down.weight": down_2,
                "diffusion_model.content_mode_blocks.image.0.mlp_in.lora_up.weight": up_2,
                "diffusion_model.content_mode_blocks.image.0.mlp_in.alpha": torch.tensor(2.0),
            }
        )
        original = dict(transformer.named_modules())[module].weight.detach().clone()
        self._lora(transformer).apply(
            [Flux3LoraAdapter(path=first, scale=0.5), Flux3LoraAdapter(path=second, scale=-1.5)]
        )
        np.testing.assert_allclose(
            dict(transformer.named_modules())[module].weight.detach().double().numpy(),
            self._expected(original, [(0.5, 1.0, down_1, up_1), (-1.5, 0.5, down_2, up_2)]),
            rtol=1e-6,
            atol=1e-6,
        )

    def test_restore_gives_the_snapshots_bytes_from_one_file_and_from_shards(self):
        for shards in (1, 3):
            transformer = _tiny(dtype=torch.bfloat16)
            folder = self._snapshot(transformer, shards)
            self.assertEqual((folder / Flux3TorchLora.INDEX_FILE).is_file(), shards > 1)
            before = _weights(transformer)
            path = self._file(self._every_layer(transformer))
            lora = Flux3TorchLora(transformer, folder)
            lora.apply([Flux3LoraAdapter(path=path)])
            changed = [
                name
                for name, param in transformer.named_parameters()
                if not torch.equal(param, before[name])
            ]
            self.assertGreater(len(changed), 20)
            lora.apply([])
            for name, param in transformer.named_parameters():
                self.assertTrue(torch.equal(_bits(param), _bits(before[name])), name)
            self.assertEqual(lora.merged, ())

    def test_a_restore_that_failed_partway_is_finished_by_the_next_request(self):
        transformer = _tiny(dtype=torch.bfloat16)
        folder = self._snapshot(transformer, shards=3)
        before = _weights(transformer)
        path = self._file(self._every_layer(transformer))
        lora = Flux3TorchLora(transformer, folder)
        lora.apply([Flux3LoraAdapter(path=path)])
        # One shard is unreadable while the adapter is taken off.
        shard = sorted(folder.glob("*-of-*.safetensors"))[1]
        shutil.move(str(shard), str(self.root / "away"))
        with self.assertRaises(FileNotFoundError):
            lora.apply([])
        shutil.move(str(self.root / "away"), str(shard))
        self.assertEqual(lora.merged, ())
        self.assertTrue(
            any(
                not torch.equal(param, before[name])
                for name, param in transformer.named_parameters()
            )
        )
        lora.apply([])
        for name, param in transformer.named_parameters():
            self.assertTrue(torch.equal(_bits(param), _bits(before[name])), name)

    def _every_layer(self, transformer):
        tensors = {}
        for index, (module, layer) in enumerate(transformer.named_modules()):
            if isinstance(layer, torch.nn.Linear):
                down, up = self._pair(transformer, module, 2, seed=index)
                tensors[f"transformer.{module}.lora_A.weight"] = down * 0.1
                tensors[f"transformer.{module}.lora_B.weight"] = up * 0.1
        return tensors

    def test_every_refusal_by_kind_changes_no_weight(self):
        distilled, base = _tiny(), _tiny(flow_map=False)
        q, q_bfl = "single_transformer_blocks.0.attn.to_q", "diffusion_model.single_blocks.0.q_proj"
        down, up = self._pair(distilled, q, 2, seed=5)
        good = {f"{q_bfl}.lora_A.weight": down, f"{q_bfl}.lora_B.weight": up}
        rt_down, rt_up = self._pair(distilled, "target_timestep_embedder.linear_1", 2, seed=6)
        one = torch.zeros(8)
        cases = [
            ({**good, "pdd.heads": torch.zeros(4, 8, 16)}, distilled, "few-step adapter"),
            ({**good, "proj_out.weight": torch.zeros(4, 8, 16)}, distilled, "few-step adapter"),
            (
                {**good, "diffusion_model.single_blocks.0.norm.key_norm.diff": one},
                distilled,
                "extract",
            ),
            ({**good, "diffusion_model.ref_time_in.in_layer.set_weight": one}, base, "extract"),
            ({**good, "delta.single_blocks.0.norm.key_norm.scale": one}, distilled, "extract"),
            (
                {
                    **good,
                    "diffusion_model.ref_time_in.in_layer.lora_A.weight": rt_down,
                    "diffusion_model.ref_time_in.in_layer.lora_B.weight": rt_up,
                },
                base,
                "run it on flux3-image-klein",
            ),
            ({**good, f"{q_bfl}.lokr_w1": one}, distilled, "LoKr / DoRA"),
            ({**good, f"{q_bfl}.dora_scale": one}, distilled, "LoKr / DoRA"),
            ({**good, f"transformer.{q}.lora_magnitude_vector": one}, distilled, "LoKr / DoRA"),
            (
                {"lora_unet_single_blocks_0_q_proj.lora_down.weight": down},
                distilled,
                "re-export with dotted",
            ),
            ({**good, f"{q_bfl}.lora_B.weight": up[:, :1]}, distilled, "does not fit"),
        ]
        for tensors, transformer, words in cases:
            before = _weights(transformer)
            lora = self._lora(transformer)
            fine = self._file(good)
            path = self._file(tensors)
            adapters = [Flux3LoraAdapter(path=fine), Flux3LoraAdapter(path=path)]
            layers = _layers(TINY[transformer.config.flow_map])
            with self.assertRaisesRegex(CapabilityNotSupportedError, re.escape(words)):
                Flux3TorchLora.check(adapters, layers)
            with self.assertRaisesRegex(CapabilityNotSupportedError, re.escape(words)):
                # A good file before the refused one is not merged either.
                lora.apply(adapters)
            for key, param in transformer.named_parameters():
                self.assertTrue(torch.equal(param, before[key]), f"{words}: {key}")
            self.assertEqual(lora.merged, ())

    def test_a_file_that_is_not_safetensors_inside_is_refused_by_name(self):
        transformer = _tiny()
        before = _weights(transformer)
        lora = self._lora(transformer)
        for body in NOT_SAFETENSORS:
            path = self.root / "style.safetensors"
            path.write_bytes(body)
            for attempt in (
                lambda adapters: Flux3TorchLora.check(adapters, _layers(TINY[True])),
                lora.apply,
            ):
                with self.assertRaisesRegex(
                    CapabilityNotSupportedError, "style.safetensors is not a readable"
                ):
                    attempt([Flux3LoraAdapter(path=path)])
        for key, param in transformer.named_parameters():
            self.assertTrue(torch.equal(param, before[key]), key)

    def test_a_header_that_does_not_describe_the_bytes_is_refused_by_name(self):
        transformer = _tiny()
        before = _weights(transformer)
        lora = self._lora(transformer)
        path = self.root / "style.safetensors"
        intact, damaged = _undecodable_files()
        path.write_bytes(intact)
        self.assertEqual(
            len(Flux3TorchLora.check([Flux3LoraAdapter(path=path)], _layers(TINY[True]))[0][1]), 1
        )
        for label, body in damaged.items():
            path.write_bytes(body)
            for attempt in (
                lambda adapters: Flux3TorchLora.check(adapters, _layers(TINY[True])),
                lora.apply,
            ):
                with (
                    self.subTest(label=label),
                    self.assertRaisesRegex(
                        CapabilityNotSupportedError, "style.safetensors is not a readable"
                    ),
                ):
                    attempt([Flux3LoraAdapter(path=path)])
            for key, param in transformer.named_parameters():
                self.assertTrue(torch.equal(param, before[key]), f"{label}: {key}")
        self.assertEqual(lora.merged, ())


@unittest.skipUnless(HAS_TORCH, "needs torch and safetensors")
class Flux3TorchPipelineAdapterTests(unittest.TestCase):
    def setUp(self):
        from abstractvision.backends.flux3_torch import Flux3TorchPipeline

        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.transformer = _tiny(dtype=torch.bfloat16)
        folder = _save_snapshot(self.transformer, root / "snapshot" / "transformer")
        self.pipe = Flux3TorchPipeline(
            tokenizer=None,
            text_encoder=torch.nn.Linear(1, 1),
            transformer=self.transformer,
            vae=torch.nn.Linear(1, 1),
            transformer_weights=folder,
        )
        module = "txt_mode_blocks.0.attn.to_v"
        layer = dict(self.transformer.named_modules())[module]
        out_features, in_features = layer.weight.shape
        self.layer = layer
        self.path = root / "style.safetensors"
        save_file(
            {
                f"transformer.{module}.lora_A.weight": torch.randn(2, in_features),
                f"transformer.{module}.lora_B.weight": torch.randn(out_features, 2),
            },
            str(self.path),
        )
        self.before = _bits(layer.weight).clone()

    def test_the_same_set_twice_does_no_work_and_no_adapters_restores(self):
        with mock.patch.object(
            Flux3TorchLora, "_merge", autospec=True, side_effect=Flux3TorchLora._merge
        ) as merge:
            self.pipe.apply_adapters([Flux3LoraAdapter(path=self.path, scale=1.0)])
            merged = _bits(self.layer.weight).clone()
            self.pipe.apply_adapters([Flux3LoraAdapter(path=self.path, scale=1.0)])
            self.assertEqual(merge.call_count, 1)
            self.assertEqual(self.pipe.adapters, (Flux3LoraAdapter(path=self.path, scale=1.0),))
            # Another scale starts from the snapshot's weights, not from the merged ones.
            self.pipe.apply_adapters([Flux3LoraAdapter(path=self.path, scale=2.0)])
            self.pipe.apply_adapters([Flux3LoraAdapter(path=self.path, scale=1.0)])
            self.assertTrue(torch.equal(_bits(self.layer.weight), merged))
            self.assertEqual(merge.call_count, 3)
        self.assertFalse(torch.equal(merged, self.before))
        self.pipe.apply_adapters([])
        self.assertTrue(torch.equal(_bits(self.layer.weight), self.before))
        self.assertEqual(self.pipe.adapters, ())

    def test_under_model_offload_the_merge_runs_where_the_layer_waits(self):
        self.pipe.enable_model_cpu_offload(device="cpu")
        self.pipe.apply_adapters([Flux3LoraAdapter(path=self.path)])
        self.assertEqual(self.layer.weight.device.type, "cpu")
        self.assertFalse(torch.equal(_bits(self.layer.weight), self.before))
        self.pipe.apply_adapters([])
        self.assertTrue(torch.equal(_bits(self.layer.weight), self.before))

    def test_on_an_accelerator_the_merge_runs_on_it(self):
        device = (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else None
        )
        if device is None:
            self.skipTest("no accelerator")
        self.pipe.to(device)
        self.pipe.apply_adapters([Flux3LoraAdapter(path=self.path)])
        self.assertEqual(self.layer.weight.device.type, device)
        self.assertFalse(torch.equal(_bits(self.layer.weight), self.before))
        self.pipe.apply_adapters([])
        self.assertTrue(torch.equal(_bits(self.layer.weight), self.before))

    def test_a_file_that_is_not_safetensors_is_refused_by_name_before_the_load(self):
        from abstractvision.backends.flux3_torch import Flux3TorchPipeline

        snapshot = Path(self.tmp.name) / "full"
        (snapshot / "transformer").mkdir(parents=True)
        config = {"_class_name": "Flux3Transformer2DModel", **FULL_SIZE[True]["config"]}
        (snapshot / "transformer" / "config.json").write_text(json.dumps(config))
        for body in (*NOT_SAFETENSORS, *_undecodable_files()[1].values()):
            self.path.write_bytes(body)
            with self.assertRaisesRegex(
                CapabilityNotSupportedError, "style.safetensors is not a readable"
            ):
                Flux3TorchPipeline.check_adapters(
                    [Flux3LoraAdapter(path=self.path)], snapshot=snapshot
                )

    def test_a_pipeline_without_its_snapshot_folder_refuses_adapters_and_changes_nothing(self):
        from abstractvision.backends.flux3_torch import Flux3TorchPipeline

        pipe = Flux3TorchPipeline(
            tokenizer=None, text_encoder=None, transformer=self.transformer, vae=None
        )
        with self.assertRaisesRegex(CapabilityNotSupportedError, "transformer folder"):
            pipe.apply_adapters([Flux3LoraAdapter(path=self.path)])
        self.assertTrue(torch.equal(_bits(self.layer.weight), self.before))
        pipe.apply_adapters([])


class Flux3LoraSourcesTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def _touch(self, relative, base=None):
        path = (base or self.root) / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"\0")
        return path

    def _cache(self, repo_id, files):
        cache = self.root / "hub"
        repo = cache / f"models--{repo_id.replace('/', '--')}"
        commit = "0" * 40
        (repo / "refs").mkdir(parents=True)
        (repo / "refs" / "main").write_text(commit)
        for name in files:
            self._touch(name, repo / "snapshots" / commit)
        return cache

    def _resolve(self, spec, cache=None):
        return Flux3LoraSources.resolve(spec, local_files_only=True, cache_dir=cache)

    def test_a_local_file_and_a_folder_resolve_like_the_vendor_loader(self):
        single = self._touch("one/style.safetensors")
        self.assertEqual(self._resolve(LoRAAdapterSpec(source=str(single))), single)
        self.assertEqual(self._resolve(LoRAAdapterSpec(source=str(single.parent))), single)
        default = self._touch("two/pytorch_lora_weights.safetensors")
        self._touch("two/other.safetensors")
        self.assertEqual(self._resolve(LoRAAdapterSpec(source=str(default.parent))), default)
        named = self._touch("three/sub/b.safetensors")
        self._touch("three/a.safetensors")
        spec = LoRAAdapterSpec(
            source=str(named.parent.parent), subfolder="sub", weight_name="b.safetensors"
        )
        self.assertEqual(self._resolve(spec), named)
        self._touch("four/a.safetensors")
        self._touch("four/b.safetensors")
        with self.assertRaisesRegex(ValueError, "several .safetensors files"):
            self._resolve(LoRAAdapterSpec(source=str(self.root / "four")))

    def test_a_file_that_is_not_safetensors_is_refused(self):
        path = self._touch("style.pt")
        with self.assertRaisesRegex(CapabilityNotSupportedError, ".safetensors files"):
            self._resolve(LoRAAdapterSpec(source=str(path)))

    @unittest.skipUnless(HAS_HUB, "needs huggingface_hub to read a cached repository")
    def test_a_cached_repository_resolves_by_handle_by_name_or_alone(self):
        cache = self._cache("org/style", ["a.safetensors", "sub/b.safetensors", "README.md"])
        self.assertEqual(
            self._resolve(LoRAAdapterSpec(source="org/style:sub/b.safetensors"), cache).name,
            "b.safetensors",
        )
        spec = LoRAAdapterSpec(source="hf:org/style", weight_name="a.safetensors")
        self.assertEqual(self._resolve(spec, cache).name, "a.safetensors")
        # Only one file sits at the top level.
        self.assertEqual(
            self._resolve(LoRAAdapterSpec(source="org/style"), cache).name, "a.safetensors"
        )

    def test_an_adapter_not_in_the_cache_is_named(self):
        cache = self._cache("org/style", ["a.safetensors"])
        with self.assertRaisesRegex(
            ValueError, "org/style:missing.safetensors was not found in the local cache"
        ):
            self._resolve(LoRAAdapterSpec(source="org/style:missing.safetensors"), cache)
        with self.assertRaisesRegex(ValueError, "org/absent was not found"):
            self._resolve(LoRAAdapterSpec(source="org/absent"), cache)


if __name__ == "__main__":
    unittest.main()
