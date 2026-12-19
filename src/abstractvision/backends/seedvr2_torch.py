"""SeedVR2 (image and video restoration) from MLX-Gen packages on PyTorch (NVIDIA cards).

`AbstractFramework/seedvr2-3b-8bit` and `-7b-8bit` (and their `-4bit` siblings) run here from the
files MLX-Gen runs on Apple silicon: the linear layers stay packed and are rebuilt for each call
(`packed_weights`), the networks are `seedvr2_torch_nets`'s ports of MLX-Gen's. The restoration
follows MLX-Gen's `SeedVR2` (`variants/upscale/seedvr2.py`, `seedvr2_util.py`):

- the source is resized (short edge `resolution`, or a scale such as "2x"; bicubic, after an
  optional `softness` blur by down- and upscaling), padded to a multiple of 16 (images, by
  reflection) or center-cropped to it (video), encoded, and its latent joined by a mask of ones is
  the condition;
- noise is denoised by the transformer with fixed text embeddings (no text encoder) on a uniform
  Euler schedule over 1000 training steps: one step (the distilled default); images in automatic
  mode take 4 steps when the one-step output shows the 8-pixel lattice residue MLX-Gen measures;
- the decode is tiled above one megapixel (512-pixel tiles, 64 overlapping), and the colours are
  brought back from the source by wavelet reconstruction (MLX-Gen's default);
- a video runs in chunks of 4n+1 frames that overlap (MLX-Gen's streamed restore), one noise for
  the whole clip, and the autoencoder slices each chunk causally.

The text embedding (58 tokens of 5120 features) is not in the packages: MLX-Gen ships it in its
source tree (`seedvr2_text_encoder/embeddings/pos_emb.safetensors`). It is read from the package
folder (`text_embedding/pos_emb.safetensors` or `pos_emb.safetensors`), from the file named by
`ABSTRACTVISION_SEEDVR2_POS_EMB`, from an installed MLX-Gen, or as given to `from_pretrained`.

Torch is imported inside functions: importing this module costs nothing.
"""

from __future__ import annotations

import contextlib
import math
import os
import random
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .packaged_image_torch import (
    GIB,
    Denoiser,
    PackagedImagePipeline,
    PackageFolder,
    check_layout,
    pack_modules,
    to_device,
)

DEFAULT_IMAGE_RESOLUTION = 384  # MLX-Gen's `--resolution` default (short edge, pixels)
DEFAULT_SOFTNESS = 0.0
DEFAULT_COLOR_CORRECTION = "wavelet"
COLOR_CORRECTION_MODES = ("wavelet", "lab", "off")
AUTO_REFINE_STEPS = 4
NUM_TRAIN_TIMESTEPS = 1000
LATENT_SCALE = 8
PAD_MULTIPLE = 16
DECODE_TILE_ABOVE_PIXELS = 1024 * 1024  # TilingConfig.vae_decode_auto_tile_min_pixels
DECODE_TILE_PIXELS = 512
DECODE_TILE_OVERLAP_LATENTS = 8
VIDEO_CHUNK_FRAMES = 49  # SeedVR2VideoRestorePlan.DEFAULT_TEMPORAL_CHUNK_SIZE
VIDEO_CHUNK_OVERLAP = 16
VIDEO_MIN_CHUNK_FRAMES = 29
VIDEO_MIN_OVERLAP_FRAMES = 8
TEXT_EMBEDDING_ENV = "ABSTRACTVISION_SEEDVR2_POS_EMB"
TEXT_EMBEDDING_FILES = (
    "text_embedding/pos_emb.safetensors",
    "pos_emb.safetensors",
    "text_embedding/pos_emb.pt",
    "pos_emb.pt",
)
MFLUX_TEXT_EMBEDDING = "models/seedvr2/model/seedvr2_text_encoder/embeddings/pos_emb.safetensors"


# --------------------------------------------------------------------------- sizes


@dataclass(frozen=True)
class Scale:
    """A scale factor for the source (MLX-Gen's `ScaleFactor`, "2x")."""

    value: float

    def __post_init__(self) -> None:
        if not self.value > 0:
            raise ValueError("a scale factor must be positive")


def parse_resolution(resolution: Any, *, default: int | Scale) -> int | Scale:
    """None (the default), a short edge in pixels, or a scale ("2x", "1.5x", `Scale(2)`)."""
    if resolution is None:
        return default
    if isinstance(resolution, Scale):
        return resolution
    if isinstance(resolution, int) and not isinstance(resolution, bool):
        if resolution <= 0:
            raise ValueError(f"resolution must be positive, got {resolution}")
        return resolution
    if isinstance(resolution, str):
        text = resolution.strip().lower()
        if text.isdigit():
            return parse_resolution(int(text), default=default)
        if text.endswith("x"):
            try:
                return Scale(float(text[:-1]))
            except ValueError:
                pass
    raise ValueError(
        f"resolution is a short edge in pixels or a scale such as '2x', got {resolution!r}"
    )


def _bicubic() -> Any:
    from PIL import Image

    return getattr(Image, "Resampling", Image).BICUBIC


def resize_and_soften(image: Any, resolution: int | Scale, softness: float) -> tuple[Any, int, int]:
    """MLX-Gen's `_resize_and_soften`: the source at the requested size, blurred by `softness`
    (0: none; 1: down by 8 and back up). Returns (image, height, width)."""
    w, h = image.size
    scale = float(resolution.value) if isinstance(resolution, Scale) else resolution / min(w, h)
    true_w = max(2, round(w * scale))
    true_h = max(2, round(h * scale))
    factor = 1.0 + max(0.0, min(1.0, float(softness))) * 7.0
    if factor <= 1.0 and true_w == w and true_h == h:
        return image.copy(), true_h, true_w
    if factor > 1.0:
        down = image.resize(
            (max(2, int(true_w / factor)), max(2, int(true_h / factor))), _bicubic()
        )
        return down.resize((true_w, true_h), _bicubic()), true_h, true_w
    return image.resize((true_w, true_h), _bicubic()), true_h, true_w


def pad_to_multiple(image: Any, factor: int = PAD_MULTIPLE) -> Any:
    """Pad right and bottom to a multiple of `factor` by reflection (edge for tiny images)."""
    import numpy as np
    from PIL import Image

    width, height = image.size
    pad_w = (factor - width % factor) % factor
    pad_h = (factor - height % factor) % factor
    if not pad_w and not pad_h:
        return image
    array = np.asarray(image)
    mode = "reflect" if pad_h < array.shape[0] and pad_w < array.shape[1] else "edge"
    return Image.fromarray(np.pad(array, ((0, pad_h), (0, pad_w), (0, 0)), mode=mode))


def center_crop_to_multiple(image: Any, factor: int = PAD_MULTIPLE) -> Any:
    width, height = image.size
    cw, ch = width - width % factor, height - height % factor
    left, top = max((width - cw) // 2, 0), max((height - ch) // 2, 0)
    return image.crop((left, top, left + cw, top + ch))


def pil_to_array(image: Any) -> Any:
    """(H, W, 3) float32 in [-1, 1]."""
    import numpy as np

    return np.clip(np.asarray(image, dtype=np.float32) / 255.0, 0.0, 1.0) * 2.0 - 1.0


def array_to_pil(frame: Any) -> Any:
    """A (3, H, W) array in [-1, 1] as an image (MLX-Gen's rounding)."""
    import numpy as np
    from PIL import Image

    pixels = (np.clip(frame / 2 + 0.5, 0, 1) * 255).round().astype("uint8")
    return Image.fromarray(np.ascontiguousarray(pixels.transpose(1, 2, 0)))


def preprocess_image(image: Any, resolution: int | Scale, softness: float) -> tuple[Any, int, int]:
    """(1, 3, H16, W16) float32 pixels, padded to a multiple of 16, and the true (height, width)."""
    import torch

    resized, true_h, true_w = resize_and_soften(image.convert("RGB"), resolution, softness)
    array = pil_to_array(pad_to_multiple(resized))
    return torch.from_numpy(array).permute(2, 0, 1)[None].contiguous(), true_h, true_w


def preprocess_video_frames(
    frames: list, resolution: int | Scale, softness: float
) -> tuple[Any, int, int]:
    """(1, 3, T, H, W) float32 pixels, center-cropped to a multiple of 16, and (height, width)."""
    import numpy as np
    import torch

    if not frames:
        raise ValueError("a video needs at least one frame")
    first, _, _ = resize_and_soften(frames[0].convert("RGB"), resolution, softness)
    first = center_crop_to_multiple(first)
    true_w, true_h = first.size
    video = np.empty((len(frames), true_h, true_w, 3), dtype=np.float32)
    video[0] = pil_to_array(first)
    for index, frame in enumerate(frames[1:], start=1):
        resized, _, _ = resize_and_soften(frame.convert("RGB"), resolution, softness)
        cropped = center_crop_to_multiple(resized)
        if cropped.size != (true_w, true_h):
            cropped = cropped.resize((true_w, true_h), _bicubic())
        video[index] = pil_to_array(cropped)
    return torch.from_numpy(video).permute(3, 0, 1, 2)[None].contiguous(), true_h, true_w


def resolved_video_frame_size(size: tuple[int, int], resolution: int | Scale) -> tuple[int, int]:
    from PIL import Image

    resized, _, _ = resize_and_soften(Image.new("RGB", size), resolution, 0.0)
    width, height = center_crop_to_multiple(resized).size
    return height, width


# --------------------------------------------------------------------------- frames and chunks


def padded_video_frame_count(frames: int) -> int:
    if frames <= 0:
        raise ValueError("frame count must be greater than zero")
    if frames == 1 or (frames - 1) % 4 == 0:
        return frames
    return frames + 4 - (frames - 1) % 4


def latent_video_frame_count(frames: int) -> int:
    if frames <= 0:
        raise ValueError("frame count must be greater than zero")
    return 1 if frames == 1 else (frames - 1) // 4 + 1


@dataclass(frozen=True)
class VideoChunk:
    input_start_frame: int
    input_end_frame: int
    trim_leading_context_frames: int
    output_frame_count: int
    target_input_frame_count: int


def plan_video_chunks(frame_count: int, chunk_size: int, overlap: int) -> list[VideoChunk]:
    """MLX-Gen's `plan_streamed_video_chunks`: input windows, the context to trim, the output."""
    if frame_count <= 0 or chunk_size <= 0:
        raise ValueError("frame_count and chunk_size must be greater than zero")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be at least zero and smaller than chunk_size")
    if chunk_size > 1 and (chunk_size - 1) % 4:
        raise ValueError("chunk_size must be 4n+1")
    if overlap % 4:
        raise ValueError("overlap must be a multiple of 4")
    chunks = []
    inputs = min(chunk_size, frame_count)
    stride = inputs if inputs >= frame_count else inputs - overlap - 1
    if stride <= 0:
        raise ValueError("overlap must leave at least one output frame per chunk")
    start = 0
    while start < frame_count:
        remaining = frame_count - start
        first = max(0, start - overlap)
        end = min(frame_count, first + inputs)
        if end - first < inputs:
            first = max(0, end - inputs)
        count = remaining if end >= frame_count else min(stride, remaining)
        chunks.append(
            VideoChunk(first, end, start - first, count, padded_video_frame_count(end - first))
        )
        start += count
    return chunks


def video_chunking(
    frame_count: int, chunk_size: int | None, overlap: int | None
) -> tuple[int, int]:
    """The chunk length and overlap MLX-Gen's plan settles on (`SeedVR2VideoRestorePlan`).

    MLX-Gen sizes a chunk from its memory model of the Mac it runs on; here the default chunk is
    at most `VIDEO_CHUNK_FRAMES`. An explicit `chunk_size` must be 4n+1 and an explicit `overlap`
    a multiple of 4; chunked runs keep MLX-Gen's floors (29 frames, 8 of overlap).
    """
    explicit_size, explicit_overlap = chunk_size is not None, overlap is not None
    size = VIDEO_CHUNK_FRAMES if chunk_size is None else int(chunk_size)
    wanted_overlap = VIDEO_CHUNK_OVERLAP if overlap is None else int(overlap)
    if size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if wanted_overlap < 0 or wanted_overlap >= size:
        raise ValueError("overlap must be at least zero and smaller than chunk_size")
    if explicit_size and size > 1 and (size - 1) % 4:
        raise ValueError(f"chunk_size must be 4n+1, got {size}")
    requested = padded_video_frame_count(frame_count) if size >= frame_count else size
    effective = requested
    while effective > 1 and (effective - 1) % 4:
        effective -= 1
    effective = max(effective, 1)
    if effective >= frame_count:
        return effective, 0
    if explicit_overlap:
        if wanted_overlap >= effective or wanted_overlap % 4:
            raise ValueError("overlap must be a multiple of 4, smaller than the chunk")
        chosen = wanted_overlap
    else:
        chosen = min(wanted_overlap, max(0, effective // 3))
        chosen -= chosen % 4
    if effective < VIDEO_MIN_CHUNK_FRAMES:
        raise ValueError(
            f"chunks shorter than {VIDEO_MIN_CHUNK_FRAMES} frames distort continuity (MLX-Gen refuses them)"
        )
    if chosen < VIDEO_MIN_OVERLAP_FRAMES:
        raise ValueError(
            f"chunk overlap under {VIDEO_MIN_OVERLAP_FRAMES} frames distorts continuity (MLX-Gen refuses it)"
        )
    return effective, chosen


# --------------------------------------------------------------------------- colour and residue


def _wavelet_blur(image: Any, radius: int) -> Any:
    import numpy as np

    radius = max(1, radius)
    h, w = int(image.shape[-2]), int(image.shape[-1])
    radius = min(radius, max(1, min(h, w) // 8))
    kernel = np.array(
        [[0.0625, 0.125, 0.0625], [0.125, 0.25, 0.125], [0.0625, 0.125, 0.0625]], dtype=np.float32
    )
    padded = np.pad(image, ((0, 0), (0, 0), (radius, radius), (radius, radius)), mode="edge")
    out = np.zeros_like(image, dtype=np.float32)
    for ky, dy in enumerate((-1, 0, 1)):
        ys = radius + dy * radius
        for kx, dx in enumerate((-1, 0, 1)):
            xs = radius + dx * radius
            out += kernel[ky, kx] * padded[:, :, ys : ys + h, xs : xs + w]
    return out


def _wavelet_decomposition(image: Any, levels: int = 5) -> tuple[Any, Any]:
    import numpy as np

    high = np.zeros_like(image, dtype=np.float32)
    current = image.astype(np.float32)
    for level in range(levels):
        low = _wavelet_blur(current, 2**level)
        high += current - low
        current = low
    return high, current


def wavelet_reconstruction(content: Any, style: Any) -> Any:
    """The content's detail on the style's colours (5 levels of a dilated 3x3 blur), (B, 3, H, W)."""
    import numpy as np

    if content.shape != style.shape:
        raise ValueError(
            f"wavelet reconstruction needs equal shapes, got {content.shape} and {style.shape}"
        )
    high, _ = _wavelet_decomposition(content)
    _, low = _wavelet_decomposition(style)
    return np.clip(high + low, -1.0, 1.0).astype(np.float32)


def _srgb_to_linear(x: Any) -> Any:
    import numpy as np

    return np.where(x > 0.04045, ((x + 0.055) / 1.055) ** 2.4, x / 12.92)


def _linear_to_srgb(x: Any) -> Any:
    import numpy as np

    return np.where(x > 0.0031308, 1.055 * np.maximum(x, 0.0) ** (1.0 / 2.4) - 0.055, 12.92 * x)


def _rgb_to_lab(rgb: Any) -> Any:
    import numpy as np

    linear = _srgb_to_linear(rgb.astype(np.float32))
    matrix = np.array(
        [
            [0.4124564, 0.3575761, 0.1804375],
            [0.2126729, 0.7151522, 0.0721750],
            [0.0193339, 0.1191920, 0.9503041],
        ],
        dtype=np.float32,
    )
    xyz = np.tensordot(linear, matrix.T, axes=([3], [0]))
    xyz[..., 0] /= 0.95047
    xyz[..., 2] /= 1.08883
    eps3 = (6.0 / 29.0) ** 3
    kappa = (29.0 / 3.0) ** 3
    f = np.where(xyz > eps3, np.cbrt(xyz), (kappa * xyz + 16.0) / 116.0)
    return np.stack(
        [
            116.0 * f[..., 1] - 16.0,
            500.0 * (f[..., 0] - f[..., 1]),
            200.0 * (f[..., 1] - f[..., 2]),
        ],
        axis=-1,
    ).astype(np.float32)


def _lab_to_rgb(lab: Any) -> Any:
    import numpy as np

    fy = (lab[..., 0] + 16.0) / 116.0
    fx = lab[..., 1] / 500.0 + fy
    fz = fy - lab[..., 2] / 200.0
    eps = 6.0 / 29.0
    kappa = (29.0 / 3.0) ** 3
    x = np.where(fx > eps, fx**3, (116.0 * fx - 16.0) / kappa) * 0.95047
    y = np.where(fy > eps, fy**3, (116.0 * fy - 16.0) / kappa)
    z = np.where(fz > eps, fz**3, (116.0 * fz - 16.0) / kappa) * 1.08883
    xyz = np.stack([x, y, z], axis=-1).astype(np.float32)
    inverse = np.array(
        [
            [3.2404542, -1.5371385, -0.4985314],
            [-0.9692660, 1.8760108, 0.0415560],
            [0.0556434, -0.2040259, 1.0572252],
        ],
        dtype=np.float32,
    )
    return _linear_to_srgb(np.tensordot(xyz, inverse.T, axes=([3], [0]))).astype(np.float32)


def _hist_match(source: Any, reference: Any) -> Any:
    import numpy as np

    out = np.empty_like(source, dtype=np.float32)
    for i in range(source.shape[0]):
        src = source[i].reshape(-1).astype(np.float32)
        ref = np.sort(reference[i].reshape(-1).astype(np.float32), kind="stable")
        inverse = np.argsort(np.argsort(src, kind="stable"), kind="stable")
        out[i] = ref[inverse].reshape(source.shape[1:])
    return out


def lab_color_transfer(content: Any, style: Any, luminance_weight: float = 0.8) -> Any:
    import numpy as np

    content = wavelet_reconstruction(content, style)
    c = np.clip((np.transpose(content, (0, 2, 3, 1)) + 1.0) * 0.5, 0.0, 1.0).astype(np.float32)
    s = np.clip((np.transpose(style, (0, 2, 3, 1)) + 1.0) * 0.5, 0.0, 1.0).astype(np.float32)
    c_lab, s_lab = _rgb_to_lab(c), _rgb_to_lab(s)
    a = _hist_match(c_lab[..., 1], s_lab[..., 1])
    b = _hist_match(c_lab[..., 2], s_lab[..., 2])
    if luminance_weight < 1.0:
        lum = luminance_weight * c_lab[..., 0] + (1.0 - luminance_weight) * _hist_match(
            c_lab[..., 0], s_lab[..., 0]
        )
    else:
        lum = c_lab[..., 0]
    rgb = np.clip(_lab_to_rgb(np.stack([lum, a, b], axis=-1)), 0.0, 1.0)
    return np.transpose(rgb * 2.0 - 1.0, (0, 3, 1, 2)).astype(np.float32)


def color_correct(content: Any, style: Any, mode: str) -> Any:
    """MLX-Gen's `apply_color_correction` on (B, 3, H, W) or (B, 3, T, H, W) arrays (per frame)."""
    import numpy as np

    if mode == "off":
        return content
    if mode not in COLOR_CORRECTION_MODES:
        raise ValueError(f"color correction is one of {COLOR_CORRECTION_MODES}, got {mode!r}")
    if content.ndim == 5:
        frames = [
            color_correct(content[:, :, t], style[:, :, t], mode) for t in range(content.shape[2])
        ]
        return np.stack(frames, axis=2)
    if mode == "wavelet":
        return wavelet_reconstruction(content, style)
    return lab_color_transfer(content, style)


ONE_STEP_RESIDUE_MIN_LATTICE_PCT = 3.0
ONE_STEP_RESIDUE_MIN_SOURCE_RATIO = 2.0
RESIDUE_TILE = 256


def max_tile_lattice_pct(image: Any) -> float:
    """MLX-Gen's `_max_tile_lattice_pct`: the largest share (%) of a 256-pixel tile's high-pass
    energy that sits on the autoencoder's 8-pixel lattice. NaN for images under 256 pixels."""
    import numpy as np

    array = np.asarray(image, dtype=np.float32)
    if array.ndim == 4:
        array = array[0]
    luminance = array.mean(axis=0)
    height, width = luminance.shape
    size = RESIDUE_TILE
    if height < size or width < size:
        return float("nan")
    window = np.hanning(size)
    fy, fx = np.mgrid[-size // 2 : size // 2, -size // 2 : size // 2]
    high_pass = fy * fy + fx * fx >= size
    on_lattice = ((np.abs(fy) % 32 <= 1) | (np.abs(fy) % 32 >= 31)) & (
        (np.abs(fx) % 32 <= 1) | (np.abs(fx) % 32 >= 31)
    )
    best = float("nan")
    for y0 in range(0, height - size + 1, size):
        for x0 in range(0, width - size + 1, size):
            patch = luminance[y0 : y0 + size, x0 : x0 + size]
            patch = (patch - patch.mean()) * window[:, None] * window[None, :]
            spectrum = np.abs(np.fft.fftshift(np.fft.fft2(patch))) ** 2
            total = spectrum[high_pass].sum()
            if total <= 0:
                continue
            pct = 100.0 * spectrum[high_pass & on_lattice].sum() / total
            if not np.isfinite(best) or pct > best:
                best = pct
    return best


def one_step_residue_detected(decoded_pct: float, reference_pct: float) -> bool:
    if not math.isfinite(decoded_pct):
        return False
    threshold = max(
        ONE_STEP_RESIDUE_MIN_LATTICE_PCT,
        ONE_STEP_RESIDUE_MIN_SOURCE_RATIO * max(reference_pct, 0.5),
    )
    return decoded_pct > threshold


# --------------------------------------------------------------------------- schedule and decode tiles


def euler_timesteps(steps: int, train_steps: int = NUM_TRAIN_TIMESTEPS) -> list[float]:
    """MLX-Gen's SeedVR2 Euler schedule: uniform from 1000 to 0 (steps + 1 values)."""
    size = float(train_steps) / steps
    return [max(float(train_steps) - i * size, 0.0) for i in range(steps + 1)]


def euler_step(
    prediction: Any, latents: Any, t: float, s: float, train_steps: int = NUM_TRAIN_TIMESTEPS
) -> Any:
    t_norm, s_norm = t / train_steps, s / train_steps
    x0 = latents - t_norm * prediction
    if s <= 0:
        return x0
    noise = latents + (1 - t_norm) * prediction
    return (1 - s_norm) * x0 + s_norm * noise


def _cos_ramp(n: int) -> Any:
    import numpy as np

    if n <= 0:
        return np.zeros((0,), dtype=np.float32)
    return (0.5 - 0.5 * np.cos(np.linspace(0.0, 1.0, num=n, dtype=np.float32) * np.pi)).astype(
        np.float32
    )


def decode_tiled(
    decode: Any, latent: Any, *, tile: int = DECODE_TILE_PIXELS, overlap: int = 64, scale: int = 8
) -> Any:
    """MLX-Gen's `VAETiler.decode_image_tiled`: a (1, C, 1, h, w) latent decoded in overlapping
    tiles blended by cosine ramps; `decode` returns a tile's (1, 3, 1, H, W) float32 array.
    Returns (1, 3, H, W) float32."""
    import numpy as np

    _, _, _, h_lat, w_lat = latent.shape
    h_out, w_out = h_lat * scale, w_lat * scale
    lat_tile = max(1, tile // scale)
    if h_lat <= lat_tile and w_lat <= lat_tile:
        return decode(latent)[:, :, 0]
    lat_overlap = max(0, min(overlap // scale, lat_tile - 1))
    stride = max(1, lat_tile - lat_overlap)
    ramp = _cos_ramp(overlap)
    out = count = None
    for y in range(0, h_lat, stride):
        y_end = min(y + lat_tile, h_lat)
        for x in range(0, w_lat, stride):
            x_end = min(x + lat_tile, w_lat)
            if (y > 0 and y_end - y <= lat_overlap) or (x > 0 and x_end - x <= lat_overlap):
                continue
            piece = decode(latent[:, :, :, y:y_end, x:x_end])[0, :, 0].transpose(1, 2, 0)
            y_out, x_out = y * scale, x * scale
            eff_h = min(y_end * scale - y_out, piece.shape[0], h_out - y_out)
            eff_w = min(x_end * scale - x_out, piece.shape[1], w_out - x_out)
            piece = piece[:eff_h, :eff_w]
            if out is None:
                out = np.zeros((h_out, w_out, piece.shape[2]), dtype=np.float32)
                count = np.zeros((h_out, w_out, 1), dtype=np.float32)
            ov_h, ov_w = max(0, min(overlap, eff_h - 1)), max(0, min(overlap, eff_w - 1))
            wh = np.ones((eff_h,), dtype=np.float32)
            ww = np.ones((eff_w,), dtype=np.float32)
            if ov_h > 0:
                if y > 0:
                    wh[:ov_h] = ramp[:ov_h]
                if y_end < h_lat:
                    wh[-ov_h:] = 1.0 - ramp[:ov_h]
            if ov_w > 0:
                if x > 0:
                    ww[:ov_w] = ramp[:ov_w]
                if x_end < w_lat:
                    ww[-ov_w:] = 1.0 - ramp[:ov_w]
            weight = (wh[:, None] * ww[None, :])[:, :, None]
            out[y_out : y_out + eff_h, x_out : x_out + eff_w] += piece * weight
            count[y_out : y_out + eff_h, x_out : x_out + eff_w] += weight
    out = out / np.clip(count, 1e-6, None)
    return out.transpose(2, 0, 1)[None]


# --------------------------------------------------------------------------- text embedding


VENDOR_TEXT_EMBEDDING = ("ByteDance-Seed/SeedVR2-3B", "pos_emb.pt")  # 0.6 MB, Apache-2.0


VENDOR_TEXT_EMBEDDING_COMMAND = "hf download ByteDance-Seed/SeedVR2-3B pos_emb.pt"


def vendor_text_embedding(allow_download: bool = False) -> Path | None:
    """The released `pos_emb.pt` of the official SeedVR2 repository (the vendor's fixed text
    embedding, 0.6 MB): from the Hugging Face cache; fetched only with `allow_download`. None when
    it is not there and may not be fetched."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        return None
    repo, name = VENDOR_TEXT_EMBEDDING
    try:
        return Path(hf_hub_download(repo, name, local_files_only=True))
    except Exception:
        pass
    if not allow_download:
        return None
    try:
        return Path(hf_hub_download(repo, name))
    except Exception:
        return None


def text_embedding_candidates(root: Path) -> list[Path]:
    candidates = [Path(root) / name for name in TEXT_EMBEDDING_FILES]
    configured = os.environ.get(TEXT_EMBEDDING_ENV)
    if configured:
        candidates.append(Path(configured).expanduser())
    try:
        import importlib.util

        spec = importlib.util.find_spec("mflux")
        for location in (spec.submodule_search_locations or []) if spec else []:
            candidates.append(Path(location) / MFLUX_TEXT_EMBEDDING)
    except (ImportError, ValueError):
        pass
    return candidates


def load_text_embedding(source: Any) -> Any:
    """The positive text embedding as a (1, tokens, features) float32 CPU tensor."""
    import torch

    if isinstance(source, torch.Tensor):
        tensor = source
    else:
        path = Path(source)
        if path.suffix == ".safetensors":
            from . import packed_weights as pw

            file = pw.TensorFile(path)
            try:
                key = "embedding" if "embedding" in file.entries else next(iter(file.entries))
                tensor = file.read(key)
            finally:
                file.close()
        else:
            loaded = torch.load(str(path), map_location="cpu", weights_only=True)
            if isinstance(loaded, dict):
                loaded = loaded.get("embedding", next(iter(loaded.values())))
            tensor = loaded
    tensor = tensor.detach().to("cpu", torch.float32)
    return tensor[None] if tensor.ndim == 2 else tensor


def _attention_kernels(device: Any) -> Any:
    """cuDNN's attention first on CUDA (as `minimax_h3_torch.attention_kernels`)."""
    import torch

    if torch.device(device).type != "cuda":
        return contextlib.nullcontext()
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel

        order = [
            SDPBackend.CUDNN_ATTENTION,
            SDPBackend.FLASH_ATTENTION,
            SDPBackend.EFFICIENT_ATTENTION,
            SDPBackend.MATH,
        ]
        return sdpa_kernel(order, set_priority=True)
    except (ImportError, TypeError):
        return contextlib.nullcontext()


# --------------------------------------------------------------------------- pipeline


class SeedVR2Package(PackageFolder):
    FILES = ("transformer/*.safetensors", "vae/*.safetensors")
    LABEL = "SeedVR2"


class SeedVR2TorchPipeline(PackagedImagePipeline):
    """SeedVR2 restoration from an MLX-Gen package: `upscale_image` and `restore_video`.

    Runs in bfloat16 on CUDA and float32 on the CPU unless `torch_dtype` says otherwise. With two
    cards the autoencoder sits on the second (the placement of `PackagedImagePipeline`: SeedVR2
    has no text encoder, so its slot is empty and the autoencoder takes that card).
    """

    LABEL = "SeedVR2"
    PACKAGE = SeedVR2Package
    # None: the transformer runs in `compute_dtype`; a dtype: in that one (see `_transformer_dtype`).
    transformer_dtype: Any = None
    RUNTIME_CLASSES = ()
    RUNTIME_HINT = "pip install -U torch"
    split_guidance = False
    reference_image_limit = 1

    def __init__(self, package: SeedVR2Package, *, dtype: Any = None, text_embedding: Any = None):
        from . import seedvr2_torch_nets as nets

        super().__init__(package, dtype=dtype)
        self._dtype_explicit = dtype is not None
        self.transformer_config = nets.transformer_config_from_store(package.store("transformer"))
        self.vae_config = nets.vae_config_from_store(package.store("vae"))
        self._text_source = text_embedding
        # Whether the vendor's text embedding may be fetched (the backend's `allow_download`).
        self.allow_download = False
        self._text: Any = None
        self._placed_text: dict[tuple, Any] = {}
        self._text_guard = threading.Lock()

    @classmethod
    def from_pretrained(
        cls,
        source: Any,
        *,
        torch_dtype: Any = None,
        text_embedding: Any = None,
        local_files_only: bool = True,
        cache_dir: Any = None,
        revision: str | None = None,
    ) -> SeedVR2TorchPipeline:
        """A package folder or repository (`AbstractFramework/seedvr2-3b-8bit`). `torch_dtype`
        None: bfloat16 on CUDA, float32 on the CPU. `text_embedding`: a tensor or file
        (`pos_emb.safetensors` / `.pt`) when the package folder has none."""
        import torch

        folder = Path(str(source)).expanduser()
        if not folder.is_dir():
            from huggingface_hub import snapshot_download

            folder = Path(
                snapshot_download(
                    str(source),
                    cache_dir=cache_dir,
                    revision=revision,
                    local_files_only=bool(local_files_only),
                )
            )
        dtype = None if torch_dtype is None else cls._model_dtype(torch, torch_dtype)
        return cls(cls.PACKAGE(folder), dtype=dtype, text_embedding=text_embedding)

    @staticmethod
    def handles(source: Any) -> bool:
        text = str(source or "").strip()
        if not text:
            return False
        folder = Path(text).expanduser()
        if folder.is_dir():
            index = folder / "transformer" / "model.safetensors.index.json"
            try:
                return "vid_in.proj.weight" in index.read_text(encoding="utf-8")
            except OSError:
                return False
        return "seedvr2" in text.lower()

    @staticmethod
    def _load_tokenizer(root: Path) -> Any:
        return None  # fixed text embeddings: no tokenizer

    # ------------------------------------------------------------------ sizes, dtype and networks

    def text_bytes(self) -> int:
        return 0

    def denoiser_bytes(self) -> int:
        import torch

        vae = self.package.store("vae").nbytes()
        return self.package.store("transformer").nbytes() + vae * (
            2 if self.compute_dtype == torch.float32 else 1
        )

    def activation_bytes(self) -> int:
        return 4 * GIB

    def vae_bytes(self) -> int:
        import torch

        stored = self.package.store("vae").nbytes()
        return stored * (2 if self.compute_dtype == torch.float32 else 1)

    def decode_bytes(self) -> int:
        return 4 * GIB  # the encode and the tiled decode of a 2048x2048 restoration

    def _default_dtype(self, device: Any) -> Any:
        import torch

        return torch.float32 if torch.device(device).type == "cpu" else torch.bfloat16

    def to(self, device: Any = None, dtype: Any = None) -> Any:
        import torch

        if isinstance(device, torch.dtype):
            device, dtype = None, device
        if dtype is not None:
            self._dtype_explicit = True
        return super().to(device, dtype)

    def place(self, device: Any, *, text_resident: bool | None = None) -> None:
        if not self._dtype_explicit:
            wanted = self._default_dtype(device)
            if wanted != self.compute_dtype and self.denoisers:
                self.release()
            self.compute_dtype = wanted
        super().place(device, text_resident=text_resident)

    def _ensure_placed(self) -> None:
        import torch

        if not self.denoisers:
            device = self._execution_device
            if (
                device.type == "cpu"
                and self._requested_device is None
                and torch.cuda.is_available()
            ):
                device = torch.device("cuda")
            self.place(device)

    def _release_locked(self) -> None:
        self._placed_text.clear()
        super()._release_locked()

    def _build_transformer(self, device: Any) -> Any:
        import torch

        from . import packed_weights as pw
        from . import seedvr2_torch_nets as nets

        with torch.device("meta"):
            model = nets.SeedVR2Transformer(self.transformer_config)
        store = self.package.store("transformer")
        pack_modules(model, store, lambda path: path)
        shared_from = self.transformer_config.mm_layers

        def text_copy(key: str) -> bool:
            # The shared blocks store their attention twice (video and text names, the same
            # values in MLX-Gen's mapping); the video copy is read.
            parts = key.split(".")
            return (
                len(parts) > 3
                and parts[0] == "blocks"
                and parts[1].isdigit()
                and int(parts[1]) >= shared_from
                and parts[3].endswith("_txt")
            )

        check_layout(model, store, label="SeedVR2 transformer", unread_ok=text_copy)
        dtype = self._transformer_dtype()
        # The rotary frequencies stay in float32 (stored as float16, as MLX-Gen reads them).
        pw.load_tensors(
            model,
            store,
            "",
            device,
            dtype=lambda path: torch.float32 if path.endswith(".freqs") else dtype,
        )
        return model.eval()

    def _build_vae(self, device: Any) -> Any:
        import torch

        from . import packed_weights as pw
        from . import seedvr2_torch_nets as nets

        with torch.device("meta"):
            model = nets.SeedVR2VAE(self.vae_config)
        store = self.package.store("vae")
        pack_modules(model, store, lambda path: path)
        check_layout(model, store, label="SeedVR2 autoencoder", channel_last=True)
        pw.load_tensors(
            model, store, "", device, dtype=self.compute_dtype, transform=nets.conv_weight_to_torch
        )
        return model.eval()

    def _build_text_encoder(self, device: Any) -> Any:
        return None

    # ------------------------------------------------------------------ text embedding

    def text_embedding(self) -> Any:
        """The positive text embedding, (1, tokens, features) float32 on the CPU."""
        with self._text_guard:
            if self._text is None:
                source = self._text_source
                if source is None:
                    found = [
                        path
                        for path in text_embedding_candidates(self.package.root)
                        if path.is_file()
                    ]
                    if not found:
                        vendor = vendor_text_embedding(self.allow_download)
                        if vendor is not None:
                            found = [vendor]
                    if not found:
                        raise FileNotFoundError(
                            "SeedVR2 needs its fixed text embedding, the file pos_emb.pt of the "
                            "official ByteDance-Seed/SeedVR2-3B repository (0.6 MB), which the "
                            "packages do not hold and which is not in the Hugging Face cache. "
                            f"Fetch it with: {VENDOR_TEXT_EMBEDDING_COMMAND} (or allow downloads: "
                            "--diffusers-allow-download). It is also read from "
                            f"{self.package.root / TEXT_EMBEDDING_FILES[0]} or the file named by "
                            f"{TEXT_EMBEDDING_ENV}."
                        )
                    source = found[0]
                tensor = load_text_embedding(source)
                features = self.transformer_config.txt_in_dim
                if tensor.ndim != 3 or tensor.shape[-1] != features:
                    raise ValueError(
                        f"the text embedding has the shape {tuple(tensor.shape)}; (tokens, {features}) expected"
                    )
                self._text = tensor
            return self._text

    def _transformer_dtype(self) -> Any:
        """The transformer computes in float32 (as on MLX-Gen, which applies its precision setting
        to the autoencoder only) unless `transformer_dtype` names another; the packed weights stay
        8-bit either way."""
        return self.compute_dtype if self.transformer_dtype is None else self.transformer_dtype

    def _text_on(self, device: Any) -> Any:
        dtype = self._transformer_dtype()
        key = (str(device), str(dtype))
        cached = self._placed_text.get(key)
        if cached is None:
            cached = self.text_embedding().to(device, dtype)
            self._placed_text[key] = cached
        return cached

    # ------------------------------------------------------------------ the steps of a restoration

    def _encode(self, d: Denoiser, pixels: Any) -> Any:
        """(1, 3, T, H, W) float32 pixels to the float32 latent on the transformer's device."""
        import torch

        x = pixels.to(d.vae_device, self.compute_dtype)
        latent = d.vae.encode(x).float()
        return to_device(latent, d.device).to(torch.float32)

    def _decode(self, d: Any, latents: Any, true_h: int, true_w: int) -> Any:
        """The float32 latent to a (1, 3, T, H, W) float32 array, tiled above one megapixel for a
        single frame (MLX-Gen decodes a clip whole)."""
        import torch

        z = to_device(latents, d.vae_device).to(self.compute_dtype)

        def decode(piece: Any) -> Any:
            return d.vae.decode(piece).to(torch.float32).cpu().numpy()

        if z.shape[2] == 1 and true_h * true_w > DECODE_TILE_ABOVE_PIXELS:
            overlap = DECODE_TILE_OVERLAP_LATENTS * LATENT_SCALE
            return decode_tiled(
                decode, z, tile=DECODE_TILE_PIXELS, overlap=overlap, scale=LATENT_SCALE
            )[:, :, None]
        return decode(z)

    def _denoise(self, d: Denoiser, noise: Any, condition: Any, steps: int) -> Any:
        import torch

        device, dtype = d.device, self._transformer_dtype()
        txt = self._text_on(device)
        timesteps = euler_timesteps(steps)
        latents = noise.to(device, torch.float32)
        for index in range(steps):
            model_input = torch.cat((latents, condition), dim=1).to(dtype)
            timestep = torch.tensor([timesteps[index]], dtype=torch.float32, device=device)
            prediction = d.transformer(model_input, txt, timestep).float()
            latents = euler_step(prediction, latents, timesteps[index], timesteps[index + 1])
        return latents

    @staticmethod
    def _condition(latent: Any) -> Any:
        import torch

        mask = torch.ones_like(latent[:, :1])
        return torch.cat((latent, mask), dim=1)

    @staticmethod
    def _noise(shape: tuple[int, ...], seed: int) -> Any:
        """Float32 noise drawn on the CPU: a seed gives the same noise on every device (not the
        noise MLX draws for that seed)."""
        import torch

        return torch.randn(
            shape, generator=torch.Generator().manual_seed(int(seed)), dtype=torch.float32
        )

    @staticmethod
    def _seed(seed: Any) -> int:
        return random.randrange(0, 2**31) if seed is None else int(seed)

    def _sync(self, d: Denoiser) -> None:
        import torch

        for device in {str(d.device): d.device, str(d.vae_device): d.vae_device}.values():
            if torch.device(device).type == "cuda":
                torch.cuda.synchronize(device)

    # ------------------------------------------------------------------ images

    def upscale_image(
        self,
        image: Any,
        *,
        resolution: Any = None,
        softness: float = DEFAULT_SOFTNESS,
        seed: int | None = None,
        steps: int | None = None,
        color_correction: str = DEFAULT_COLOR_CORRECTION,
    ) -> Any:
        """The restored image (PIL). `resolution`: the output's short edge in pixels (default 384,
        MLX-Gen's) or a scale ("2x"). `steps` None: one step, four when the one-step output shows
        the lattice residue. `softness` in [0, 1] blurs the source first."""
        self._ensure_placed()
        return self._generate(
            self.denoisers[0],
            image=image,
            resolution=resolution,
            softness=softness,
            seed=seed,
            steps=steps,
            color_correction=color_correction,
        )

    def _generate(
        self,
        d: Denoiser,
        *,
        image: Any,
        resolution: Any = None,
        softness: float = DEFAULT_SOFTNESS,
        seed: int | None = None,
        steps: int | None = None,
        color_correction: str = DEFAULT_COLOR_CORRECTION,
        **unused: Any,
    ) -> Any:
        import torch

        if unused:
            raise TypeError(f"SeedVR2 takes no {', '.join(sorted(unused))}")
        if image is None:
            raise ValueError("SeedVR2 restores an image: none was given")
        if isinstance(image, (list, tuple)):
            if len(image) != 1:
                raise ValueError(f"SeedVR2 restores one image at a time, got {len(image)}")
            image = image[0]
        if steps is not None and int(steps) < 1:
            raise ValueError("SeedVR2 needs at least one step")
        if color_correction not in COLOR_CORRECTION_MODES:
            raise ValueError(
                f"color_correction is one of {COLOR_CORRECTION_MODES}, got {color_correction!r}"
            )
        resolution = parse_resolution(resolution, default=DEFAULT_IMAGE_RESOLUTION)
        seed = self._seed(seed)
        auto = steps is None
        timings: dict[str, Any] = {"seed": seed, "device": str(d.device)}
        start = time.perf_counter()
        with d.lock, torch.inference_mode(), _attention_kernels(d.device):
            # As MLX-Gen: the pixels as they are stored (no EXIF rotation).
            pixels, true_h, true_w = preprocess_image(image, resolution, float(softness))
            mark = time.perf_counter()
            latent = self._encode(d, pixels[:, :, None])
            condition = self._condition(latent)
            noise = self._noise(tuple(latent.shape), seed)
            self._sync(d)
            timings["encode_s"] = time.perf_counter() - mark

            def run(count: int) -> Any:
                mark = time.perf_counter()
                latents = self._denoise(d, noise, condition, count)
                self._sync(d)
                timings["denoise_s"] = timings.get("denoise_s", 0.0) + time.perf_counter() - mark
                mark = time.perf_counter()
                decoded = self._decode(d, latents, true_h, true_w)[:, :, 0, :true_h, :true_w]
                timings["decode_s"] = timings.get("decode_s", 0.0) + time.perf_counter() - mark
                return decoded

            reference = pixels[:, :, :true_h, :true_w].numpy()
            decoded = run(1 if auto else int(steps))
            mode = "manual"
            if auto:
                mode = "auto"
                residue = max_tile_lattice_pct(decoded)
                if math.isfinite(residue):
                    timings["one_step_residue_pct"] = round(float(residue), 2)
                if one_step_residue_detected(residue, max_tile_lattice_pct(reference)):
                    mode = "auto-refined"
                    decoded = run(AUTO_REFINE_STEPS)
            timings["steps"] = (
                AUTO_REFINE_STEPS if mode == "auto-refined" else (1 if auto else int(steps))
            )
            timings["steps_mode"] = mode
            mark = time.perf_counter()
            decoded = color_correct(decoded, reference, color_correction)
            result = array_to_pil(decoded[0])
            timings["color_s"] = time.perf_counter() - mark
        timings["total_s"] = time.perf_counter() - start
        self.timings.update(timings)
        return result

    # ------------------------------------------------------------------ video

    def restore_video(
        self,
        frames: list,
        *,
        resolution: Any = None,
        softness: float = DEFAULT_SOFTNESS,
        seed: int | None = None,
        color_correction: str = DEFAULT_COLOR_CORRECTION,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        on_frames: Any = None,
    ) -> list:
        """The restored frames (PIL), one step per chunk as MLX-Gen restores video.

        `resolution` None keeps the source size (1x); the frames are center-cropped to a multiple
        of 16. Chunks of `chunk_size` frames (4n+1, default up to 49) overlap by `chunk_overlap`
        (default 16, at most a third of the chunk); each chunk is padded to 4n+1 by repeating its
        last frame. `on_frames(frames)` is called with each chunk's new frames as they are done.
        """
        import torch

        frames = list(frames)
        if not frames:
            raise ValueError("a video needs at least one frame")
        if color_correction not in COLOR_CORRECTION_MODES:
            raise ValueError(
                f"color_correction is one of {COLOR_CORRECTION_MODES}, got {color_correction!r}"
            )
        resolution = parse_resolution(resolution, default=Scale(1))
        seed = self._seed(seed)
        count = len(frames)
        size, overlap = video_chunking(count, chunk_size, chunk_overlap)
        plan = plan_video_chunks(count, size, overlap)
        true_h, true_w = resolved_video_frame_size(frames[0].size, resolution)
        latent_frames = latent_video_frame_count(padded_video_frame_count(count))
        channels = self.vae_config.latent_channels
        noise = self._noise(
            (1, channels, latent_frames, true_h // LATENT_SCALE, true_w // LATENT_SCALE), seed
        )
        self._ensure_placed()
        d = self.denoisers[0]
        outputs: list = []
        start = time.perf_counter()
        with d.lock, torch.inference_mode(), _attention_kernels(d.device):
            for chunk in plan:
                pieces = frames[chunk.input_start_frame : chunk.input_end_frame]
                pieces = pieces + [pieces[-1]] * (chunk.target_input_frame_count - len(pieces))
                first = chunk.input_start_frame // 4
                wanted = latent_video_frame_count(chunk.target_input_frame_count)
                piece_noise = noise[:, :, first : first + wanted]
                if piece_noise.shape[2] < wanted:
                    extra = piece_noise[:, :, -1:].expand(
                        -1, -1, wanted - piece_noise.shape[2], -1, -1
                    )
                    piece_noise = torch.cat((piece_noise, extra), dim=2)
                decoded = self._restore_frames(
                    d, pieces, resolution, float(softness), color_correction, piece_noise
                )
                body = decoded[0, :, chunk.trim_leading_context_frames :][
                    :, : chunk.output_frame_count
                ]
                done = [array_to_pil(body[:, t]) for t in range(body.shape[1])]
                outputs.extend(done)
                if on_frames is not None:
                    on_frames(done)
        self.timings.update(
            {
                "seed": seed,
                "device": str(d.device),
                "total_s": time.perf_counter() - start,
                "chunks": len(plan),
                "chunk_size": size,
                "chunk_overlap": overlap,
                "frames": count,
            }
        )
        return outputs

    def _restore_frames(
        self,
        d: Denoiser,
        frames: list,
        resolution: Any,
        softness: float,
        color_correction: str,
        noise: Any,
    ) -> Any:
        """MLX-Gen's `_restore_video_frames`: a (1, 3, T, H, W) float32 array of the chunk."""
        video, true_h, true_w = preprocess_video_frames(frames, resolution, softness)
        original = video.shape[2]
        padded = padded_video_frame_count(original)
        if padded != original:
            import torch

            video = torch.cat(
                (video, video[:, :, -1:].expand(-1, -1, padded - original, -1, -1)), dim=2
            )
        latent = self._encode(d, video)
        if tuple(noise.shape) != tuple(latent.shape):
            raise ValueError(
                f"the noise has the shape {tuple(noise.shape)}; {tuple(latent.shape)} expected"
            )
        condition = self._condition(latent)
        latents = self._denoise(d, noise, condition, 1)
        decoded = self._decode(d, latents, true_h, true_w)[:, :, :original, :true_h, :true_w]
        reference = video[:, :, :original, :true_h, :true_w].numpy()
        return color_correct(decoded, reference, color_correction)
