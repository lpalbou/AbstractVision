"""The SeedVR2 networks in PyTorch: the NaDiT transformer and the 3-D causal autoencoder.

Ported from MLX-Gen (`mflux/models/seedvr2/model/`), with MLX-Gen's attribute names, so the tensors
of an MLX-Gen package (`AbstractFramework/seedvr2-*-8bit`) load under their stored keys:

- the transformer (`SeedVR2Transformer`): video and text tokens in multi-modal blocks, then blocks
  whose video and text weights are shared (3B), with attention inside 3-D windows that are shifted
  every other block, 3-axis rotary embeddings, adaptive modulation from the timestep and SwiGLU
  (3B) or GELU (7B) feed-forwards;
- the autoencoder (`SeedVR2VAE`): causal 3-D convolutions (the first frame is repeated in front of a
  clip), temporal and spatial down- and upsampling by 4 and 8, one attention per frame in the
  middle blocks, and the causal slicing of a clip with carried frames.

MLX keeps convolution kernels channel-last, `(out, kT, kH, kW, in)`; `conv_weight_to_torch` turns
them to PyTorch's `(out, in, kT, kH, kW)` on load. The MLX code runs one window at a time; here the
windows of one size run in one attention call (the same arithmetic per window).

Torch is imported at module level: import this module from code that needs it.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

# --------------------------------------------------------------------------- configuration


@dataclass(frozen=True)
class TransformerConfig:
    """`SeedVR2Transformer`'s arguments in MLX-Gen (model_config.py `seedvr2-3b` / `seedvr2-7b`)."""

    vid_in_channels: int = 33
    vid_out_channels: int = 16
    vid_dim: int = 2560
    txt_in_dim: int = 5120
    heads: int = 20
    head_dim: int = 128
    mlp_type: str = "swiglu"  # "swiglu" (3B) or "normal" (7B: GELU, with biases)
    mlp_hidden: int = 6912  # SwiGLU: 2 * dim * 4 / 3 rounded up to 256; GELU: 4 * dim
    rope_on_text: bool = True
    rope_freqs_for: str = "lang"
    text_rope_freqs_for: str | None = None
    use_output_ada: bool = True
    last_layer_vid_only: bool = True
    norm_eps: float = 1e-5
    patch_size: tuple[int, int, int] = (1, 2, 2)
    num_layers: int = 32
    mm_layers: int = 10
    rope_dim: int = 128
    window: tuple[int, int, int] = (4, 3, 3)
    text_attention_mode: str = "window_pool"  # "window_pool" (3B) or "global_text" (7B)

    @property
    def txt_dim(self) -> int:
        return self.vid_dim

    @property
    def emb_dim(self) -> int:
        return 6 * self.vid_dim

    @property
    def text_freqs(self) -> str:
        return self.text_rope_freqs_for or self.rope_freqs_for


def swiglu_hidden(dim: int, expand_ratio: int = 4, multiple_of: int = 256) -> int:
    hidden = int(2 * dim * expand_ratio / 3)
    return multiple_of * ((hidden + multiple_of - 1) // multiple_of)


CONFIG_3B = TransformerConfig(rope_freqs_for="lang", text_rope_freqs_for="lang")
CONFIG_7B = TransformerConfig(
    vid_dim=3072,
    heads=24,
    num_layers=36,
    mm_layers=36,
    rope_dim=64,
    rope_on_text=False,
    rope_freqs_for="pixel",
    text_attention_mode="global_text",
    mlp_type="normal",
    mlp_hidden=4 * 3072,
    use_output_ada=False,
    last_layer_vid_only=False,
)


def transformer_config_from_store(store: Any) -> TransformerConfig:
    """The transformer's configuration, read from the shapes of a package's tensors.

    The 3B and 7B styles (rotary kind, text attention, last block) are told apart by the output
    modulation, which only the 3B has; the sizes come from the tensors themselves.
    """
    keys = set(store.keys())
    base = CONFIG_3B if "out_shift" in keys else CONFIG_7B
    out_rows, patch_inputs = store.shape("vid_in.proj.weight")
    patch = base.patch_size[0] * base.patch_size[1] * base.patch_size[2]
    head_dim = store.shape("blocks.0.attn.norm_q_vid.weight")[0]
    qkv_rows = store.shape("blocks.0.attn.proj_qkv_vid.weight")[0]  # rows, packed or not
    layers = 1 + max(int(key.split(".")[1]) for key in keys if key.startswith("blocks."))
    shared = [
        int(key.split(".")[1])
        for key in keys
        if key.startswith("blocks.") and ".ada.params_all." in key
    ]
    mm_layers = min(shared) if shared else layers
    mlp = "mlp.all" if mm_layers == 0 else "mlp.vid"
    gate = f"blocks.0.{mlp}.proj_in_gate.weight" in keys
    hidden = store.shape(f"blocks.0.{mlp}.proj_in.weight")[0]
    freqs = store.shape("blocks.0.attn.rope.freqs")[0]
    if "txt_in.scales" in keys:  # packed: one scale per 64 inputs
        txt_in = store.shape("txt_in.scales")[-1] * 64
    else:
        txt_in = store.shape("txt_in.weight")[-1]
    return replace(
        base,
        vid_in_channels=patch_inputs // patch,
        vid_out_channels=store.shape("vid_out.proj.bias")[0] // patch,
        vid_dim=out_rows,
        txt_in_dim=txt_in,
        heads=qkv_rows // (3 * head_dim),
        head_dim=head_dim,
        mlp_type="swiglu" if gate else "normal",
        mlp_hidden=hidden,
        num_layers=layers,
        mm_layers=mm_layers,
        # Only the stored frequencies matter; the released rope_dim when they match it.
        rope_dim=base.rope_dim if base.rope_dim // 3 // 2 == freqs else 3 * 2 * freqs,
    )


@dataclass(frozen=True)
class VAEConfig:
    in_channels: int = 3
    out_channels: int = 3
    latent_channels: int = 16
    block_out_channels: tuple[int, ...] = (128, 256, 512, 512)
    encoder_layers: int = 2
    decoder_layers: int = 3
    temporal_blocks: int = 2
    scaling_factor: float = 0.9152
    spatial_scale: int = 8


def vae_config_from_store(store: Any) -> VAEConfig:
    keys = set(store.keys())
    blocks = 1 + max(
        int(key.split(".")[2]) for key in keys if key.startswith("encoder.down_blocks.")
    )
    channels = tuple(
        store.shape(f"encoder.down_blocks.{index}.resnets.0.conv1.bias")[0]
        for index in range(blocks)
    )
    return VAEConfig(
        in_channels=store.shape("encoder.conv_in.weight")[-1],
        out_channels=store.shape("decoder.conv_out.bias")[0],
        latent_channels=store.shape("decoder.conv_in.weight")[-1],
        block_out_channels=channels,
    )


def conv_weight_to_torch(path: str, tensor: torch.Tensor) -> torch.Tensor:
    """MLX's channel-last convolution kernels to PyTorch's layout (other tensors unchanged)."""
    if tensor.ndim == 5:
        return tensor.permute(0, 4, 1, 2, 3).contiguous()
    if tensor.ndim == 4:
        return tensor.permute(0, 3, 1, 2).contiguous()
    return tensor


# --------------------------------------------------------------------------- shared pieces


def rms_norm(x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    """`mx.fast.rms_norm`: float32 inside, the input's dtype out."""
    x32 = x.float()
    out = x32 * torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + eps)
    if weight is not None:
        out = out * weight.float()
    return out.to(x.dtype)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return rms_norm(x, self.weight, self.eps)


def group_norm(norm: nn.GroupNorm, x: torch.Tensor) -> torch.Tensor:
    """MLX-Gen's group norms run in float32 and return to the working dtype."""
    out = F.group_norm(x.float(), norm.num_groups, norm.weight.float(), norm.bias.float(), norm.eps)
    return out.to(x.dtype)


# --------------------------------------------------------------------------- windows


def make_windows(
    size: tuple[int, int, int], num_windows: tuple[int, int, int], shift: bool = False
) -> list[tuple[slice, slice, slice]]:
    """MLX-Gen's `WindowPartitioner._make_windows`: the (t, h, w) slices of a token grid."""
    t, h, w = size
    resized_nt, resized_nh, resized_nw = num_windows
    scale = math.sqrt((45 * 80) / (h * w))
    resized_h, resized_w = round(h * scale), round(w * scale)
    wh = math.ceil(resized_h / resized_nh)
    ww = math.ceil(resized_w / resized_nw)
    wt = math.ceil(min(t, 30) / resized_nt)
    if shift:
        st = 0.5 if wt < t else 0
        sh = 0.5 if wh < h else 0
        sw = 0.5 if ww < w else 0
        nt = math.ceil((t - st) / wt) + 1 if st > 0 else 1
        nh = math.ceil((h - sh) / wh) + 1 if sh > 0 else 1
        nw = math.ceil((w - sw) / ww) + 1 if sw > 0 else 1
    else:
        st = sh = sw = 0
        nt = math.ceil(t / wt)
        nh = math.ceil(h / wh)
        nw = math.ceil(w / ww)
    windows = []
    for iw in range(nw):
        w_start = max(int((iw - sw) * ww), 0)
        w_end = min(int((iw - sw + 1) * ww), w)
        if w_end <= w_start:
            continue
        for ih in range(nh):
            h_start = max(int((ih - sh) * wh), 0)
            h_end = min(int((ih - sh + 1) * wh), h)
            if h_end <= h_start:
                continue
            for it in range(nt):
                t_start = max(int((it - st) * wt), 0)
                t_end = min(int((it - st + 1) * wt), t)
                if t_end <= t_start:
                    continue
                windows.append(
                    (slice(t_start, t_end), slice(h_start, h_end), slice(w_start, w_end))
                )
    return windows


def window_partition(
    size: tuple[int, int, int], num_windows: tuple[int, int, int], shift: bool
) -> tuple[torch.Tensor, list[tuple[int, int, int]]]:
    """The token indices of every window, in MLX-Gen's window order, and the window shapes."""
    t, h, w = size
    grid = torch.arange(t * h * w).reshape(t, h, w)
    pieces, shapes = [], []
    for st, sh, sw in make_windows(size, num_windows, shift):
        piece = grid[st, sh, sw]
        shapes.append(tuple(piece.shape))
        pieces.append(piece.reshape(-1))
    return torch.cat(pieces), shapes


# --------------------------------------------------------------------------- rotary embeddings


def build_freqs(
    freqs_for: str, freq_dim: int, theta: float = 10000.0, max_freq: float = 256.0
) -> torch.Tensor:
    if freqs_for == "pixel":
        return torch.linspace(1.0, max_freq / 2.0, freq_dim // 2, dtype=torch.float32) * math.pi
    return 1.0 / (
        theta ** (torch.arange(0, freq_dim, 2, dtype=torch.float32)[: freq_dim // 2] / freq_dim)
    )


def _positions(kind: str, count: int) -> torch.Tensor:
    if kind == "pixel":
        return torch.linspace(-1.0, 1.0, count, dtype=torch.float32)
    return torch.arange(count, dtype=torch.float32)


def _axis_angles(positions: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
    """`outer(pos, freqs)` with every angle twice (interleaved pairs), float32."""
    return torch.outer(positions, freqs.float()).repeat_interleave(2, dim=-1)


def _grid_angles(
    t_pos: torch.Tensor, h_pos: torch.Tensor, w_pos: torch.Tensor, freqs: torch.Tensor
) -> torch.Tensor:
    """The (t * h * w, 6 * len(freqs)) angles of a window: the three axes concatenated."""
    at, ah, aw = (_axis_angles(p, freqs) for p in (t_pos, h_pos, w_pos))
    f, h, w = len(t_pos), len(h_pos), len(w_pos)
    k = at.shape[-1]
    return torch.cat(
        (
            at[:, None, None, :].expand(f, h, w, k),
            ah[None, :, None, :].expand(f, h, w, k),
            aw[None, None, :, :].expand(f, h, w, k),
        ),
        dim=-1,
    ).reshape(f * h * w, 3 * k)


def video_window_angles(
    shape: tuple[int, int, int],
    freqs: torch.Tensor,
    *,
    video_freqs_for: str,
    txt_len: int | None,
    text_freqs_for: str = "lang",
) -> torch.Tensor:
    """MLX-Gen's RoPEModule positions for one window (`txt_len` None: no rotary text)."""
    f, h, w = shape
    if txt_len is None:  # _apply_rope_3d
        return _grid_angles(
            _positions(video_freqs_for, f),
            _positions(video_freqs_for, h),
            _positions(video_freqs_for, w),
            freqs,
        )
    if video_freqs_for == "pixel" and text_freqs_for == "lang":  # the official 3B mmrope3d surface
        t_pos = _positions("pixel", 1024)[txt_len : txt_len + f]
        return _grid_angles(
            t_pos, _positions("pixel", 128)[:h], _positions("pixel", 128)[:w], freqs
        )
    if video_freqs_for == "pixel":
        t_pos = _positions("pixel", txt_len + f)[txt_len:]
        return _grid_angles(t_pos, _positions("pixel", h), _positions("pixel", w), freqs)
    # Positions on an integer grid: the video's time axis starts after the text.
    return _grid_angles(
        torch.arange(txt_len, txt_len + f, dtype=torch.float32),
        torch.arange(h, dtype=torch.float32),
        torch.arange(w, dtype=torch.float32),
        freqs,
    )


def text_angles(txt_len: int, freqs: torch.Tensor, text_freqs_for: str) -> torch.Tensor:
    return _axis_angles(_positions(text_freqs_for, txt_len), freqs).repeat(1, 3)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    pairs = x.reshape(*x.shape[:-1], -1, 2)
    return torch.stack((-pairs[..., 1], pairs[..., 0]), dim=-1).reshape(x.shape)


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate the first `cos.shape[-1]` features of `x` (tokens, heads, dim); float32 inside."""
    rot = cos.shape[-1]
    middle = x[..., :rot].float()
    turned = middle * cos[:, None, :] + rotate_half(middle) * sin[:, None, :]
    if rot == x.shape[-1]:
        return turned.to(x.dtype)
    return torch.cat((turned.to(x.dtype), x[..., rot:]), dim=-1)


class RoPEModule(nn.Module):
    """Holds the stored frequencies (`rope.freqs`); the angles are built by `WindowPlan`."""

    def __init__(self, dim: int, freqs_for: str, text_freqs_for: str | None = None):
        super().__init__()
        self.freqs_for = freqs_for
        self.text_freqs_for = text_freqs_for or freqs_for
        self.freq_dim = dim // 3
        self.freqs = nn.Parameter(build_freqs(freqs_for, self.freq_dim))

    def text_frequencies(self) -> torch.Tensor:
        if self.text_freqs_for == self.freqs_for:
            return self.freqs
        return build_freqs(self.text_freqs_for, self.freq_dim).to(self.freqs.device)


@dataclass
class WindowPlan:
    """The windows of one token grid for one shift: the tokens grouped by window size, so that
    the windows of one size run in one attention call, and their rotary tables in that order."""

    order: torch.Tensor  # token indices, windows of one size together
    groups: list[tuple[int, int]]  # (windows, tokens per window), in `order`
    windows: int
    cos: torch.Tensor | None = None
    sin: torch.Tensor | None = None
    txt_cos: torch.Tensor | None = None
    txt_sin: torch.Tensor | None = None


def plan_windows(
    size: tuple[int, int, int],
    num_windows: tuple[int, int, int],
    shift: bool,
    rope: RoPEModule,
    *,
    rope_on_text: bool,
    txt_len: int,
    device: torch.device,
) -> WindowPlan:
    order, shapes = window_partition(size, num_windows, shift)
    by_size: dict[int, list[int]] = {}
    starts, offset = [], 0
    for index, shape in enumerate(shapes):
        length = shape[0] * shape[1] * shape[2]
        starts.append(offset)
        offset += length
        by_size.setdefault(length, []).append(index)
    freqs = rope.freqs.detach().float().cpu()
    pieces, angles, groups = [], [], []
    for length, members in by_size.items():
        groups.append((len(members), length))
        for index in members:
            pieces.append(order[starts[index] : starts[index] + length])
            angles.append(
                video_window_angles(
                    shapes[index],
                    freqs,
                    video_freqs_for=rope.freqs_for,
                    txt_len=txt_len if rope_on_text else None,
                    text_freqs_for=rope.text_freqs_for,
                )
            )
    table = torch.cat(angles)
    plan = WindowPlan(
        order=torch.cat(pieces).to(device),
        groups=groups,
        windows=len(shapes),
        cos=table.cos().to(device),
        sin=table.sin().to(device),
    )
    if rope_on_text:
        text = text_angles(
            txt_len, rope.text_frequencies().detach().float().cpu(), rope.text_freqs_for
        )
        plan.txt_cos, plan.txt_sin = text.cos().to(device), text.sin().to(device)
    return plan


# --------------------------------------------------------------------------- transformer


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float) -> torch.Tensor:
    """(batch, tokens, heads, dim) in and out."""
    out = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), scale=scale
    )
    return out.transpose(1, 2)


class MMAttention(nn.Module):
    def __init__(self, config: TransformerConfig, shared_weights: bool, shift: bool):
        super().__init__()
        c = config
        self.shared_weights = shared_weights
        self.heads = c.heads
        self.head_dim = c.head_dim
        self.scale = c.head_dim**-0.5
        self.window = tuple(c.window)
        self.shift = shift
        self.rope_on_text = c.rope_on_text
        self.text_attention_mode = c.text_attention_mode
        inner = c.heads * c.head_dim
        self.proj_qkv_vid = nn.Linear(c.vid_dim, 3 * inner, bias=False)
        self.proj_out_vid = nn.Linear(inner, c.vid_dim, bias=True)
        self.norm_q_vid = RMSNorm(c.head_dim, eps=c.norm_eps)
        self.norm_k_vid = RMSNorm(c.head_dim, eps=c.norm_eps)
        # Shared blocks use the video weights for the text too (MLX-Gen aliases the modules, and
        # its packages store the same tensors under both names): no text modules here.
        if not shared_weights:
            self.proj_qkv_txt = nn.Linear(c.txt_dim, 3 * inner, bias=False)
            self.proj_out_txt = nn.Linear(inner, c.txt_dim, bias=True)
            self.norm_q_txt = RMSNorm(c.head_dim, eps=c.norm_eps)
            self.norm_k_txt = RMSNorm(c.head_dim, eps=c.norm_eps)
        self.rope = RoPEModule(c.rope_dim, c.rope_freqs_for, c.text_rope_freqs_for)

    def _txt(self, name: str) -> nn.Module:
        return getattr(self, f"{name}_vid" if self.shared_weights else f"{name}_txt")

    def forward(
        self, vid: torch.Tensor, txt: torch.Tensor, plan: WindowPlan, *, need_text: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        heads, dim = self.heads, self.head_dim
        L, Lt = vid.shape[1], txt.shape[1]
        qkv = self.proj_qkv_vid(vid[0]).reshape(L, 3, heads, dim)
        qkv_t = self._txt("proj_qkv")(txt[0]).reshape(Lt, 3, heads, dim)
        q_full, k_full, v_full = self.norm_q_vid(qkv[:, 0]), self.norm_k_vid(qkv[:, 1]), qkv[:, 2]
        q_t, k_t, v_t = (
            self._txt("norm_q")(qkv_t[:, 0]),
            self._txt("norm_k")(qkv_t[:, 1]),
            qkv_t[:, 2],
        )

        order = plan.order
        q_w = apply_rotary(q_full[order], plan.cos, plan.sin)
        k_w = apply_rotary(k_full[order], plan.cos, plan.sin)
        v_w = v_full[order]
        if self.rope_on_text:
            q_tr = apply_rotary(q_t, plan.txt_cos, plan.txt_sin)
            k_tr = apply_rotary(k_t, plan.txt_cos, plan.txt_sin)
        else:
            q_tr, k_tr = q_t, k_t

        # "window_pool": the text queries run in every window when their output is read.
        pool = self.text_attention_mode == "window_pool" and need_text
        out_w = torch.empty_like(q_w)
        txt_sum = (
            torch.zeros((Lt, heads, dim), dtype=torch.float32, device=vid.device) if pool else None
        )
        offset = 0
        for count, length in plan.groups:
            span = slice(offset, offset + count * length)
            q = q_w[span].reshape(count, length, heads, dim)
            k = k_w[span].reshape(count, length, heads, dim)
            v = v_w[span].reshape(count, length, heads, dim)
            k = torch.cat((k, k_tr.unsqueeze(0).expand(count, -1, -1, -1)), dim=1)
            v = torch.cat((v, v_t.unsqueeze(0).expand(count, -1, -1, -1)), dim=1)
            if pool:
                q = torch.cat((q, q_tr.unsqueeze(0).expand(count, -1, -1, -1)), dim=1)
            out = attention(q, k, v, self.scale)
            out_w[span] = out[:, :length].reshape(count * length, heads, dim)
            if pool:
                txt_sum += out[:, length:].float().sum(dim=0)
            offset += count * length
        vid_out = torch.empty_like(out_w)
        vid_out[order] = out_w
        vid_out = self.proj_out_vid(vid_out.reshape(L, heads * dim)).unsqueeze(0)
        if not need_text:
            return vid_out, None
        if self.text_attention_mode == "window_pool":
            # Every window's text output, averaged (MLX-Gen's "window_pool").
            txt_out = (txt_sum / plan.windows).to(vid.dtype)
        else:
            # The text attends to the whole clip and to itself, without rotary embeddings.
            k = torch.cat((k_full, k_t), dim=0).unsqueeze(0)
            v = torch.cat((v_full, v_t), dim=0).unsqueeze(0)
            txt_out = attention(q_t.unsqueeze(0), k, v, self.scale)[0]
        txt_out = self._txt("proj_out")(txt_out.reshape(Lt, heads * dim)).unsqueeze(0)
        return vid_out, txt_out


class SwiGLUMLP(nn.Module):
    def __init__(self, dim: int, hidden: int, bias: bool = False):
        super().__init__()
        self.proj_in = nn.Linear(dim, hidden, bias=bias)
        self.proj_in_gate = nn.Linear(dim, hidden, bias=bias)
        self.proj_out = nn.Linear(hidden, dim, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj_out(F.silu(self.proj_in_gate(x)) * self.proj_in(x))


class GELUMLP(nn.Module):
    def __init__(self, dim: int, hidden: int, bias: bool = True):
        super().__init__()
        self.proj_in = nn.Linear(dim, hidden, bias=bias)
        self.proj_out = nn.Linear(hidden, dim, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj_out(F.gelu(self.proj_in(x), approximate="tanh"))


class MMSwiGLU(nn.Module):
    def __init__(self, config: TransformerConfig, shared_weights: bool, is_last_layer: bool):
        super().__init__()
        self.shared_weights = shared_weights
        self.is_last_layer = is_last_layer

        def make() -> nn.Module:
            if config.mlp_type == "normal":
                return GELUMLP(config.vid_dim, config.mlp_hidden, bias=True)
            return SwiGLUMLP(config.vid_dim, config.mlp_hidden, bias=False)

        if shared_weights:
            self.all = make()
        else:
            self.vid = make()
            if not is_last_layer:
                self.txt = make()

    def forward(
        self, vid: torch.Tensor, txt: torch.Tensor, need_text: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.shared_weights:
            return self.all(vid), (self.all(txt) if need_text else txt)
        vid_out = self.vid(vid)
        txt_out = self.txt(txt) if (need_text and not self.is_last_layer) else txt
        return vid_out, txt_out


ADA_NAMES = ("attn_shift", "attn_scale", "attn_gate", "mlp_shift", "mlp_scale", "mlp_gate")


def _ada_params(dim: int) -> nn.ParameterDict:
    return nn.ParameterDict(
        {
            name: nn.Parameter(torch.ones(dim) if name.endswith("scale") else torch.zeros(dim))
            for name in ADA_NAMES
        }
    )


class AdaModulation(nn.Module):
    def __init__(self, dim: int, shared_weights: bool, is_last_layer: bool):
        super().__init__()
        self.shared_weights = shared_weights
        self.is_last_layer = is_last_layer
        if shared_weights:
            self.params_all = _ada_params(dim)
        else:
            self.params_vid = _ada_params(dim)
            if not is_last_layer:
                self.params_txt = _ada_params(dim)

    @staticmethod
    def _apply(
        hidden: torch.Tensor, emb: torch.Tensor, params: nn.ParameterDict, layer: str, mode: str
    ) -> torch.Tensor:
        mod = emb[:, :, 0 if layer == "attn" else 1, :]  # (batch, dim, 3)
        if mode == "in":
            shift = mod[..., 0][:, None] + params[f"{layer}_shift"]
            scale = mod[..., 1][:, None] + params[f"{layer}_scale"]
            return hidden * scale + shift
        gate = mod[..., 2][:, None] + params[f"{layer}_gate"]
        return hidden * gate

    def vid(self, hidden: torch.Tensor, emb: torch.Tensor, layer: str, mode: str) -> torch.Tensor:
        params = self.params_all if self.shared_weights else self.params_vid
        return self._apply(hidden, emb, params, layer, mode)

    def txt(self, hidden: torch.Tensor, emb: torch.Tensor, layer: str, mode: str) -> torch.Tensor:
        if self.is_last_layer:
            return hidden
        params = self.params_all if self.shared_weights else self.params_txt
        return self._apply(hidden, emb, params, layer, mode)


class TransformerBlock(nn.Module):
    def __init__(self, config: TransformerConfig, index: int):
        super().__init__()
        self.shared_weights = index >= config.mm_layers
        self.is_last_layer = config.last_layer_vid_only and index == config.num_layers - 1
        self.shift = index % 2 == 1
        self.norm_eps = config.norm_eps
        self.attn = MMAttention(config, self.shared_weights, self.shift)
        self.mlp = MMSwiGLU(config, self.shared_weights, self.is_last_layer)
        self.ada = AdaModulation(config.vid_dim, self.shared_weights, self.is_last_layer)

    def forward(
        self,
        vid: torch.Tensor,
        txt: torch.Tensor,
        emb: torch.Tensor,
        plan: WindowPlan,
        need_text: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # The text of the last block (and of any block once nothing reads it) is not computed:
        # MLX-Gen computes and drops it.
        need_text = need_text and not self.is_last_layer
        eps = self.norm_eps
        vid_attn = self.ada.vid(rms_norm(vid, None, eps), emb, "attn", "in")
        txt_attn = self.ada.txt(rms_norm(txt, None, eps), emb, "attn", "in")
        vid_attn, txt_attn = self.attn(vid_attn, txt_attn, plan, need_text=need_text)
        vid = vid + self.ada.vid(vid_attn, emb, "attn", "out")
        if need_text:
            txt = txt + self.ada.txt(txt_attn, emb, "attn", "out")
        vid_mlp = self.ada.vid(rms_norm(vid, None, eps), emb, "mlp", "in")
        txt_mlp = self.ada.txt(rms_norm(txt, None, eps), emb, "mlp", "in") if need_text else txt
        vid_mlp, txt_mlp = self.mlp(vid_mlp, txt_mlp, need_text)
        vid = vid + self.ada.vid(vid_mlp, emb, "mlp", "out")
        if need_text:
            txt = txt + self.ada.txt(txt_mlp, emb, "mlp", "out")
        return vid, txt


class PatchIn(nn.Module):
    def __init__(self, in_channels: int, patch_size: tuple[int, int, int], dim: int):
        super().__init__()
        self.patch_size = tuple(patch_size)
        t, h, w = self.patch_size
        self.proj = nn.Linear(in_channels * t * h * w, dim)

    def forward(self, vid: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int, int]]:
        t, h, w = self.patch_size
        B, C, T, H, W = vid.shape
        vid = vid.reshape(B, C, T // t, t, H // h, h, W // w, w)
        vid = vid.permute(0, 2, 4, 6, 3, 5, 7, 1).reshape(B, T // t, H // h, W // w, t * h * w * C)
        vid = self.proj(vid)
        return vid.reshape(B, -1, vid.shape[-1]), (T // t, H // h, W // w)


class PatchOut(nn.Module):
    def __init__(self, out_channels: int, patch_size: tuple[int, int, int], dim: int):
        super().__init__()
        self.patch_size = tuple(patch_size)
        t, h, w = self.patch_size
        self.proj = nn.Linear(dim, out_channels * t * h * w)

    def forward(self, vid: torch.Tensor, shape: tuple[int, int, int]) -> torch.Tensor:
        t, h, w = self.patch_size
        vid = self.proj(vid)
        B = vid.shape[0]
        T, H, W = shape
        C = vid.shape[-1] // (t * h * w)
        vid = vid.reshape(B, T, H, W, t, h, w, C).permute(0, 7, 1, 4, 2, 5, 3, 6)
        return vid.reshape(B, C, T * t, H * h, W * w)


class TimeEmbedding(nn.Module):
    def __init__(self, sinusoidal_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.sinusoidal_dim = sinusoidal_dim
        self.proj_in = nn.Linear(sinusoidal_dim, hidden_dim)
        self.proj_hid = nn.Linear(hidden_dim, hidden_dim)
        self.proj_out = nn.Linear(hidden_dim, output_dim)

    @staticmethod
    def sinusoid(timesteps: torch.Tensor, dim: int) -> torch.Tensor:
        half = dim // 2
        freqs = torch.exp(
            torch.arange(half, dtype=torch.float32, device=timesteps.device)
            * (-math.log(10000) / half)
        )
        args = timesteps.float()[:, None] * freqs
        return torch.cat((torch.sin(args), torch.cos(args)), dim=-1)

    def forward(self, timestep: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        timestep = timestep.reshape(-1)
        emb = self.sinusoid(timestep, self.sinusoidal_dim).to(dtype)
        emb = F.silu(self.proj_in(emb))
        emb = F.silu(self.proj_hid(emb))
        return self.proj_out(emb)


class SeedVR2Transformer(nn.Module):
    def __init__(self, config: TransformerConfig = CONFIG_3B):
        super().__init__()
        c = self.config = config
        self.vid_in = PatchIn(c.vid_in_channels, c.patch_size, c.vid_dim)
        self.txt_in = nn.Linear(c.txt_in_dim, c.txt_dim)
        self.emb_in = TimeEmbedding(256, max(c.vid_dim, c.txt_dim), c.emb_dim)
        self.blocks = nn.ModuleList(TransformerBlock(c, index) for index in range(c.num_layers))
        if c.use_output_ada:
            self.vid_out_norm = RMSNorm(c.vid_dim, eps=c.norm_eps)
            self.out_shift = nn.Parameter(torch.zeros(c.vid_dim))
            self.out_scale = nn.Parameter(torch.ones(c.vid_dim))
        self.vid_out = PatchOut(c.vid_out_channels, c.patch_size, c.vid_dim)
        self._plans: dict[tuple, WindowPlan] = {}

    def window_plan(
        self,
        block: TransformerBlock,
        shape: tuple[int, int, int],
        txt_len: int,
        device: torch.device,
    ) -> WindowPlan:
        """A block's windows and rotary tables for a token grid, kept for the next steps (one grid
        at a time). Blocks with the same shift and stored frequencies share one plan: the released
        checkpoints store the same frequencies in every block."""
        rope = block.attn.rope
        signature = getattr(rope, "signature", None)
        if signature is None:
            signature = rope.signature = tuple(rope.freqs.detach().float().cpu().tolist())
        key = (shape, block.shift, txt_len, str(device), signature)
        plan = self._plans.get(key)
        if plan is None:
            if any(k[0] != shape or k[2] != txt_len or k[3] != str(device) for k in self._plans):
                self._plans.clear()
            plan = plan_windows(
                shape, self.config.window, block.shift, rope,
                rope_on_text=self.config.rope_on_text, txt_len=txt_len, device=device,
            )  # fmt: skip
            self._plans[key] = plan
        return plan

    def forward(self, vid: torch.Tensor, txt: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        """`vid` (1, 33, T, H, W) and `txt` (1, tokens, 5120) in the working dtype; the noise
        prediction (1, 16, T, H, W)."""
        if vid.shape[0] != 1 or txt.shape[0] != 1:
            raise ValueError("SeedVR2Transformer runs one clip at a time (batch 1)")
        dtype = vid.dtype
        txt = self.txt_in(txt.to(dtype))
        vid, shape = self.vid_in(vid)
        emb = self.emb_in(timestep.to(vid.device), dtype).reshape(-1, self.config.vid_dim, 2, 3)
        # The text of block i feeds block i + 1; the text after the last block is read by nothing.
        last = len(self.blocks) - 1
        for index, block in enumerate(self.blocks):
            plan = self.window_plan(block, shape, txt.shape[1], vid.device)
            vid, txt = block(vid, txt, emb, plan, need_text=index < last)
        if self.config.use_output_ada:
            vid = self.vid_out_norm(vid)
            shift_a = emb[:, :, 0, 0][:, None, :]
            scale_a = emb[:, :, 0, 1][:, None, :]
            vid = vid * (scale_a + self.out_scale) + (shift_a + self.out_shift)
        return self.vid_out(vid, shape)


# --------------------------------------------------------------------------- autoencoder


class MemoryState:
    DISABLED = "disabled"
    INITIALIZING = "initializing"
    ACTIVE = "active"


def _triple(value: int | Sequence[int]) -> tuple[int, int, int]:
    return tuple(value) if isinstance(value, (tuple, list)) else (value, value, value)  # type: ignore[return-value]


class CausalConv3d(nn.Module):
    """MLX-Gen's causal 3-D convolution: the first frame repeated in front of the clip, or the
    frames carried from the previous slice (`memory`) when slicing."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple = 3,
        stride: int | tuple = 1,
        padding: int | tuple = 1,
        causal_temporal: bool = True,
        use_padding_causal: bool = False,
    ):
        super().__init__()
        self.kernel_size = _triple(kernel_size)
        self.stride = _triple(stride)
        self.padding = _triple(padding)
        self.causal_temporal = causal_temporal
        self.use_padding_causal = use_padding_causal
        self.weight = nn.Parameter(torch.zeros(out_channels, in_channels, *self.kernel_size))
        self.bias = nn.Parameter(torch.zeros(out_channels))
        self.memory: torch.Tensor | None = None

    def causal_pad(self) -> int:
        return 2 * self.padding[0] if self.use_padding_causal else self.kernel_size[0] - 1

    def forward(self, x: torch.Tensor, state: str = MemoryState.DISABLED) -> torch.Tensor:
        kt, st = self.kernel_size[0], self.stride[0]
        if state != MemoryState.ACTIVE:
            self.memory = None
        weight, bias = self.weight.to(x.dtype), self.bias.to(x.dtype)
        if not (self.causal_temporal and kt > 1):
            return F.conv3d(x, weight, bias, self.stride, (self.padding[0], *self.padding[1:]))
        if self.memory is not None and state == MemoryState.ACTIVE:
            x = torch.cat((self.memory.to(x.dtype), x), dim=2)
        elif x.shape[2] == 1 and state == MemoryState.DISABLED and self.causal_pad() == kt - 1:
            # One frame repeated kT times: the taps over time sum to one 2-D convolution (the
            # same sum as MLX-Gen's, in another order; a third of the work and memory).
            out = F.conv2d(x[:, :, 0], weight.sum(dim=2), bias, self.stride[1:], self.padding[1:])
            return out.unsqueeze(2)
        else:
            pad = self.causal_pad()
            x = torch.cat((x[:, :, :1].expand(-1, -1, pad, -1, -1), x), dim=2)
        if st != kt and state != MemoryState.DISABLED:
            self.memory = x[:, :, st - kt :].clone()
        return F.conv3d(x, weight, bias, self.stride, (0, *self.padding[1:]))


class Attention3D(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.group_norm = nn.GroupNorm(32, channels, eps=1e-6)
        self.to_q = nn.Linear(channels, channels)
        self.to_k = nn.Linear(channels, channels)
        self.to_v = nn.Linear(channels, channels)
        self.to_out = nn.ModuleList([nn.Linear(channels, channels)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, T, H, W = x.shape
        residual = x
        h = x.permute(0, 2, 1, 3, 4).reshape(B * T, C, H * W)
        h = group_norm(self.group_norm, h).transpose(1, 2)  # (frames, pixels, channels)
        q = self.to_q(h)[:, None]
        k = self.to_k(h)[:, None]
        v = self.to_v(h)[:, None]
        h = F.scaled_dot_product_attention(q, k, v, scale=C**-0.5)[:, 0]
        h = self.to_out[0](h).transpose(1, 2).reshape(B, T, C, H, W).permute(0, 2, 1, 3, 4)
        return h + residual


class ResnetBlock3D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(32, in_channels, eps=1e-6)
        self.norm2 = nn.GroupNorm(32, out_channels, eps=1e-6)
        self.conv1 = CausalConv3d(in_channels, out_channels, 3, 1, 1)
        self.conv2 = CausalConv3d(out_channels, out_channels, 3, 1, 1)
        self.conv_shortcut = (
            CausalConv3d(in_channels, out_channels, 1, 1, 0)
            if in_channels != out_channels
            else None
        )

    def forward(self, x: torch.Tensor, state: str = MemoryState.DISABLED) -> torch.Tensor:
        h = self.conv1(F.silu(group_norm(self.norm1, x)), state)
        h = self.conv2(F.silu(group_norm(self.norm2, h)), state)
        if self.conv_shortcut is not None:
            x = self.conv_shortcut(x, state)
        return h + x


class MidBlock3D(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.attentions = nn.ModuleList([Attention3D(channels)])
        self.resnets = nn.ModuleList(
            [ResnetBlock3D(channels, channels), ResnetBlock3D(channels, channels)]
        )

    def forward(self, x: torch.Tensor, state: str = MemoryState.DISABLED) -> torch.Tensor:
        x = self.resnets[0](x, state)
        x = self.attentions[0](x)
        return self.resnets[1](x, state)


class Downsample3D(nn.Module):
    def __init__(self, channels: int, spatial_only: bool):
        super().__init__()
        kt, st, pt = (1, 1, 0) if spatial_only else (3, 2, 1)
        self.conv = CausalConv3d(channels, channels, (kt, 3, 3), (st, 2, 2), (pt, 0, 0))

    def forward(self, x: torch.Tensor, state: str = MemoryState.DISABLED) -> torch.Tensor:
        return self.conv(F.pad(x, (0, 1, 0, 1)), state)


class DownBlock3D(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        layers: int,
        add_downsample: bool,
        temporal_down: bool,
    ):
        super().__init__()
        self.resnets = nn.ModuleList(
            ResnetBlock3D(in_channels if i == 0 else out_channels, out_channels)
            for i in range(layers)
        )
        self.downsamplers = nn.ModuleList(
            [Downsample3D(out_channels, spatial_only=not temporal_down)] if add_downsample else []
        )

    def forward(self, x: torch.Tensor, state: str = MemoryState.DISABLED) -> torch.Tensor:
        for resnet in self.resnets:
            x = resnet(x, state)
        for down in self.downsamplers:
            x = down(x, state)
        return x


class Upsample3D(nn.Module):
    def __init__(self, channels: int, temporal_up: bool):
        super().__init__()
        self.spatial_factor = 2
        self.temporal_factor = 2 if temporal_up else 1
        total = self.spatial_factor**2 * self.temporal_factor
        self.conv = CausalConv3d(channels, channels, 3, 1, 1, use_padding_causal=True)
        self.upscale_conv = CausalConv3d(channels, channels * total, 1, 1, 0)

    def forward(self, x: torch.Tensor, state: str = MemoryState.DISABLED) -> torch.Tensor:
        B, C, T, H, W = x.shape
        sf, tf = self.spatial_factor, self.temporal_factor
        x = self.upscale_conv(x, state)
        x = x.reshape(B, sf, sf, tf, C, T, H, W).permute(0, 4, 5, 3, 6, 1, 7, 2)
        x = x.reshape(B, C, T * tf, H * sf, W * sf)
        if tf > 1 and state != MemoryState.ACTIVE:
            # The first frame stands for itself only (causal: one frame, then groups of four).
            x = x[:, :, :1] if T == 1 else torch.cat((x[:, :, :1], x[:, :, 2:]), dim=2)
        return self.conv(x, state)


class UpBlock3D(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        layers: int,
        add_upsample: bool,
        temporal_up: bool,
    ):
        super().__init__()
        self.resnets = nn.ModuleList(
            ResnetBlock3D(in_channels if i == 0 else out_channels, out_channels)
            for i in range(layers)
        )
        self.upsamplers = nn.ModuleList(
            [Upsample3D(out_channels, temporal_up)] if add_upsample else []
        )

    def forward(self, x: torch.Tensor, state: str = MemoryState.DISABLED) -> torch.Tensor:
        for resnet in self.resnets:
            x = resnet(x, state)
        for up in self.upsamplers:
            x = up(x, state)
        return x


class Encoder3D(nn.Module):
    def __init__(self, c: VAEConfig):
        super().__init__()
        channels = c.block_out_channels
        self.conv_in = CausalConv3d(c.in_channels, channels[0], 3, 1, 1)
        blocks = len(channels)
        self.down_blocks = nn.ModuleList()
        out = channels[0]
        for i, channel in enumerate(channels):
            inp, out = out, channel
            final = i == blocks - 1
            temporal = (i >= blocks - c.temporal_blocks - 1) and not final
            self.down_blocks.append(DownBlock3D(inp, out, c.encoder_layers, not final, temporal))
        self.mid_block = MidBlock3D(channels[-1])
        self.conv_norm_out = nn.GroupNorm(32, channels[-1], eps=1e-6)
        self.conv_out = CausalConv3d(channels[-1], 2 * c.latent_channels, 3, 1, 1)

    def forward(self, x: torch.Tensor, state: str = MemoryState.DISABLED) -> torch.Tensor:
        x = self.conv_in(x, state)
        for block in self.down_blocks:
            x = block(x, state)
        x = self.mid_block(x, state)
        return self.conv_out(F.silu(group_norm(self.conv_norm_out, x)), state)


class Decoder3D(nn.Module):
    def __init__(self, c: VAEConfig):
        super().__init__()
        channels = list(reversed(c.block_out_channels))
        self.conv_in = CausalConv3d(c.latent_channels, channels[0], 3, 1, 1)
        self.mid_block = MidBlock3D(channels[0])
        self.up_blocks = nn.ModuleList()
        out = channels[0]
        for i, channel in enumerate(channels):
            inp, out = out, channel
            final = i == len(channels) - 1
            self.up_blocks.append(
                UpBlock3D(inp, out, c.decoder_layers, not final, i < c.temporal_blocks)
            )
        self.conv_norm_out = nn.GroupNorm(32, channels[-1], eps=1e-6)
        self.conv_out = CausalConv3d(channels[-1], c.out_channels, 3, 1, 1)

    def forward(self, z: torch.Tensor, state: str = MemoryState.DISABLED) -> torch.Tensor:
        x = self.conv_in(z, state)
        x = self.mid_block(x, state)
        for block in self.up_blocks:
            x = block(x, state)
        return self.conv_out(F.silu(group_norm(self.conv_norm_out, x)), state)


class SeedVR2VAE(nn.Module):
    """Encode `(B, 3, T, H, W)` pixels in [-1, 1] to scaled latents `(B, 16, 1 + (T - 1) / 4, H / 8,
    W / 8)` and back. Clips longer than the slice run in causal slices with carried frames, as
    MLX-Gen runs them (`set_causal_slicing(split_size=4)`): the group norms then see one slice."""

    def __init__(self, config: VAEConfig = VAEConfig(), split_size: int | None = 4):
        super().__init__()
        self.config = config
        self.encoder = Encoder3D(config)
        self.decoder = Decoder3D(config)
        self.set_causal_slicing(split_size)

    @property
    def latent_channels(self) -> int:
        return self.config.latent_channels

    def set_causal_slicing(self, split_size: int | None) -> None:
        if split_size is None:
            self.use_slicing = False
            self.sample_slice, self.latent_slice = 4, 1
            return
        if split_size <= 0:
            raise ValueError("split_size must be greater than zero")
        self.use_slicing = True
        self.sample_slice, self.latent_slice = split_size, max(1, split_size // 4)

    def _reset(self) -> None:
        for module in self.modules():
            if isinstance(module, CausalConv3d):
                module.memory = None

    def _sliced(self, network: nn.Module, x: torch.Tensor, size: int) -> torch.Tensor:
        self._reset()
        try:
            if not self.use_slicing or x.shape[2] <= size + 1:
                return network(x, MemoryState.DISABLED)
            outputs = [network(x[:, :, : 1 + size], MemoryState.INITIALIZING)]
            for start in range(1 + size, x.shape[2], size):
                outputs.append(network(x[:, :, start : start + size], MemoryState.ACTIVE))
            return torch.cat(outputs, dim=2)
        finally:
            self._reset()

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 4:
            x = x[:, :, None]
        h = self._sliced(self.encoder, x, self.sample_slice)
        return h[:, : self.config.latent_channels] * self.config.scaling_factor

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        if z.ndim == 4:
            z = z[:, :, None]
        return self._sliced(self.decoder, z / self.config.scaling_factor, self.latent_slice)
