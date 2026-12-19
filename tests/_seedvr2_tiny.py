"""A miniature SeedVR2 with random weights, written as an MLX-Gen package.

The layout is MLX-Gen's: the keys are MLX module paths (`blocks.N.attn.proj_qkv_vid`, ...), the
convolution kernels channel-last `(out, kT, kH, kW, in)`, the tensors float16, the linear layers
with a multiple of 64 inputs packed at `bits` (as MLX-Gen's quantization predicate picks them), the
shared blocks' text copies of their video tensors written too, and the fixed text embedding beside
the components (`pos_emb.safetensors`). The key layout follows the headers of the published
`AbstractFramework/seedvr2-3b-8bit` package; this file holds no copy of them.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

TEXT_TOKENS = 58


def configs(style: str = "3b"):
    from abstractvision.backends import seedvr2_torch_nets as nets

    if style == "3b":
        transformer = replace(
            nets.CONFIG_3B,
            vid_dim=128,
            txt_in_dim=64,
            heads=4,
            head_dim=32,
            mlp_hidden=nets.swiglu_hidden(128),
            num_layers=3,
            mm_layers=1,
            rope_dim=30,
        )
    else:
        transformer = replace(
            nets.CONFIG_7B,
            vid_dim=128,
            txt_in_dim=64,
            heads=4,
            head_dim=32,
            mlp_hidden=4 * 128,
            num_layers=2,
            mm_layers=2,
            rope_dim=30,
        )
    vae = nets.VAEConfig(block_out_channels=(32, 32, 64, 64))
    return transformer, vae


def build_networks(style: str = "3b", seed: int = 0):
    """The tiny transformer and autoencoder, float32 on the CPU, with random weights."""
    import torch
    from torch import nn

    from abstractvision.backends import seedvr2_torch_nets as nets

    torch.manual_seed(seed)
    tconfig, vconfig = configs(style)
    transformer = nets.SeedVR2Transformer(tconfig)
    vae = nets.SeedVR2VAE(vconfig)
    with torch.no_grad():
        for module in list(transformer.modules()) + list(vae.modules()):
            if isinstance(module, nets.CausalConv3d):
                fan_in = module.weight[0].numel()
                module.weight.normal_(0.0, fan_in**-0.5)
                module.bias.normal_(0.0, 0.02)
            elif isinstance(module, nn.ParameterDict):
                for name, param in module.items():
                    param.copy_(
                        (1.0 if name.endswith("scale") else 0.0) + 0.1 * torch.randn_like(param)
                    )
            elif isinstance(module, (nets.RMSNorm, nn.GroupNorm)):
                module.weight.copy_(1.0 + 0.1 * torch.randn_like(module.weight))
                if getattr(module, "bias", None) is not None:
                    module.bias.normal_(0.0, 0.05)
        if tconfig.use_output_ada:
            transformer.out_shift.normal_(0.0, 0.1)
            transformer.out_scale.copy_(1.0 + 0.1 * torch.randn_like(transformer.out_scale))
    return transformer.eval(), vae.eval()


def _mlx_layout(tensor):
    if tensor.ndim == 5:
        return tensor.permute(0, 2, 3, 4, 1)
    return tensor


def write_component(folder: Path, root, bits: int | None, extra=None) -> None:
    """Write `root`'s tensors under their module paths, as MLX-Gen saves its module tree."""
    import torch
    from torch import nn

    from abstractvision.backends import packed_weights as pw

    writer = pw.PackageWriter(folder, bits, version="0.18.12")
    tensors: dict[str, torch.Tensor] = {}
    linears: dict[str, nn.Linear] = {}
    for path, module in root.named_modules():
        if isinstance(module, nn.Linear):
            linears[path] = module
            continue
        for name, param in module._parameters.items():
            if param is not None:
                tensors[f"{path}.{name}" if path else name] = _mlx_layout(param.detach())
    for path, extra_module in (extra or {}).items():
        if isinstance(extra_module, nn.Linear):
            linears[path] = extra_module
        else:
            tensors[f"{path}.weight"] = extra_module.weight.detach()
    for path, linear in linears.items():
        weight = linear.weight.detach().to(torch.float16)
        bias = None if linear.bias is None else linear.bias.detach().to(torch.float16)
        if bits is not None and linear.in_features % 64 == 0:
            writer.add_packed(path, weight, bits, bias)
        else:
            writer.add(f"{path}.weight", weight)
            if bias is not None:
                writer.add(f"{path}.bias", bias)
    for key, tensor in tensors.items():
        writer.add(key, tensor.to(torch.float16))
    writer.close()


def shared_text_copies(transformer) -> dict:
    """MLX-Gen stores a shared block's attention under its text names too (the same tensors)."""
    copies = {}
    for index, block in enumerate(transformer.blocks):
        if not block.shared_weights:
            continue
        attn = block.attn
        for name in ("proj_qkv", "proj_out", "norm_q", "norm_k"):
            copies[f"blocks.{index}.attn.{name}_txt"] = getattr(attn, f"{name}_vid")
    return copies


def write_package(
    root: Path, bits: int | None, style: str = "3b", seed: int = 0, networks=None
) -> Path:
    import torch
    from safetensors.torch import save_file

    root = Path(root)
    transformer, vae = networks if networks is not None else build_networks(style, seed)
    write_component(root / "transformer", transformer, bits, extra=shared_text_copies(transformer))
    write_component(root / "vae", vae, bits)
    generator = torch.Generator().manual_seed(seed + 1)
    embedding = torch.randn((TEXT_TOKENS, transformer.config.txt_in_dim), generator=generator) * 0.5
    save_file({"embedding": embedding.to(torch.float16)}, str(root / "pos_emb.safetensors"))
    return root
