from __future__ import annotations

import io
import inspect
import logging
import os
import sys
import threading
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Tuple

from ..errors import (
    CapabilityNotSupportedError,
    GenerationCancelledError,
    GpuOutOfMemoryError,
    OptionalDependencyMissingError,
)
from ..lora_adapters import (
    LORA_EXTRA_KEYS,
    lora_adapter_signature,
    lora_scales_for_backend,
    recommended_lora_request_overrides,
    resolve_request_lora_adapters,
    resolved_adapter_name,
    serialize_lora_adapters,
)
from ..model_cache import (
    cached_hf_model_sources,
    flux3_snapshot_missing_files,
    hf_snapshot_has_incomplete_downloads,
    hf_snapshot_has_weight_files,
    hf_snapshot_is_usable,
    hf_snapshot_missing_indexed_weight_files,
    is_diffusers_snapshot,
    is_flux3_snapshot,
    is_minimax_h3_snapshot,
    local_model_name,
    minimax_h3_snapshot_missing_files,
    resolve_hf_repo_snapshot,
)
from ..model_capabilities import VisionModelCapabilitiesRegistry, VisionTaskSpec
from ..model_downloads import download_command
from ..types import (
    MEMORY_MODE_DEFAULT,
    MEMORY_MODE_LOW,
    MEMORY_MODE_LOWEST,
    MEMORY_MODES,
    GeneratedAsset,
    GeneratedAudioTrack,
    ImageEditRequest,
    ImageGenerationRequest,
    ImageToVideoRequest,
    MultiAngleRequest,
    ProviderModelInfo,
    VideoGenerationRequest,
    VideoProgressEvent,
    VisionBackendCapabilities,
)
from . import video_export
from .base_backend import VisionBackend, option_is_set, raise_if_cancelled
from .flux3_defaults import Flux3Defaults
from .flux3_torch import Flux3References, Flux3TorchPipeline
from .flux3_torch_lora import Flux3LoraAdapter, Flux3LoraSources
from .minimax_h3_torch import (
    H3_SCHEDULES,
    MINIMAX_H3_REPO_ID,
    H3Adapter,
    MiniMaxH3TorchPipeline,
    compose_prompt,
    turbo_adapter_path,
)
from .wan_torch import (
    EXPERT_ROLES,
    WAN_KINDS,
    WAN_MODEL_NAMES,
    WanAdapter,
    WanKind,
    WanTorchPipeline,
    wan_kind_of,
)


logger = logging.getLogger(__name__)


def _require_optional_dep(name: str, install_hint: str) -> None:
    import sys

    raise OptionalDependencyMissingError(
        f"Optional dependency missing: {name}. Install via: {install_hint} "
        f"(python={sys.executable})"
    )


_DIFFUSERS_RUNTIME_HINT = 'pip install "abstractvision[diffusers]"'
_LOCAL_RUNTIME_HINT = 'pip install "abstractvision[local]"'
_DIFFUSERS_CACHE_REQUIRED_FILES = (is_diffusers_snapshot,)
# A pipeline of our own (its loop written here, on vendor model classes) serves text-to-image and
# image-to-image from one loaded object.
_OWN_PIPELINE_KINDS = ("t2i", "i2i")
# Its preload warm-up runs a small square, the side the MLX-Gen backend warms image families at.
_OWN_PIPELINE_WARMUP_SIDE = 256
# MiniMax-H3 and Wan 2.2 run on video pipelines of our own with another interface
# (`MiniMaxH3TorchPipeline`, `WanTorchPipeline`): one object serves text-to-video and
# image-to-video where the model takes both.
_OWN_VIDEO_KINDS = ("t2v", "i2v")
# The tasks an MLX-Gen image package serves on the pipelines of our own, by family (Z-Image edits
# stay with MLX-Gen, as the catalog routes them).
_PACKAGE_FAMILY_TASKS = {
    "flux2": ("image_to_image", "text_to_image"),
    "zimage": ("text_to_image",),
    "ernie": ("text_to_image",),
    "seedvr2": ("image_upscale",),
}
_VIDEO_TASKS = ("image_to_video", "text_to_video")
# MiniMax-H3 writes 24 frames per second.
_MINIMAX_H3_FPS = 24
_MINIMAX_H3_DEFAULT_SCHEDULE = "minimax-h3"
# The request options the MiniMax-H3 route applies (`supported_request_options`).
_MINIMAX_H3_REQUEST_OPTIONS = frozenset({"soundscape", "music", "generate_audio", "audio_shift"})
# Wan 2.2 generates a silent clip: of the soundtrack options it takes `generate_audio=False` only.
_WAN_REQUEST_OPTIONS = frozenset({"generate_audio"})
# The option names a Wan request may carry unset in `extra`; a set one is refused by its name.
_WAN_READ_OPTIONS = frozenset({"soundscape", "music", "audio_shift", "generate_audio", "quantize"})
# The `extra` keys through which a host passes its progress callbacks.
_PROGRESS_EXTRA_KEYS = ("on_progress", "progress_event_callback", "progress_callback")
_STEP_PROGRESS_EXTRA_KEY = "_step_progress_callback"
# The `extra` keys every own video pipeline's request may carry: the callbacks and the LoRA
# adapters' legacy keys.
_OWN_VIDEO_EXTRA_KEYS = frozenset(
    {*_PROGRESS_EXTRA_KEYS, _STEP_PROGRESS_EXTRA_KEY, *LORA_EXTRA_KEYS}
)
_GLM_IMAGE_FALLBACK_CHAT_TEMPLATE = (
    "{%- for m in messages -%}\n"
    "{%- if m.content is string -%}\n"
    "{{ m.content }}\n"
    "{%- else -%}\n"
    "{%- for item in m.content -%}\n"
    "{%- if item.type == 'image' or item.get('image') is not none -%}\n"
    "<|dit_token_16384|><|image|><|dit_token_16385|>\n"
    "{%- elif item.type == 'text' -%}\n"
    "{{ item.text }}\n"
    "{%- endif -%}\n"
    "{%- endfor -%}\n"
    "{%- endif -%}\n"
    "{%- endfor -%}\n"
)
_ERNIE_PE_FALLBACK_CHAT_TEMPLATE = (
    "{{- bos_token }}[SYSTEM_PROMPT]你是一个专业的文生图 Prompt 增强助手。你将收到用户的简短图片描述及目标生成分辨率，请据此扩写为一段内容丰富、细节充分的视觉描述，以帮助文生图模型生成高质量的图片。仅输出增强后的描述，不要包含任何解释或前缀。[/SYSTEM_PROMPT]\n"
    "{%- for message in messages %}\n"
    "{%- if message['role'] == 'user' %}\n"
    "{{- '[INST]' + message['content'] + '[/INST]' }}\n"
    "{%- elif message['role'] == 'assistant' %}\n"
    "{%- generation %}{{ message['content'] }}{{ eos_token }}{% endgeneration %}\n"
    "{%- endif %}\n"
    "{%- endfor %}\n"
)
_GENERIC_CHAT_TEMPLATE_WITH_ASSISTANT_PROMPT = (
    "{%- for message in messages -%}\n"
    "{%- if message.content is string -%}\n"
    "{%- set content = message.content -%}\n"
    "{%- else -%}\n"
    "{%- set content = '' -%}\n"
    "{%- endif -%}\n"
    "{%- if message.role in ['user', 'system'] -%}\n"
    "{{- '<|im_start|>' + message.role + '\\n' + content + '<|im_end|>\\n' }}\n"
    "{%- elif message.role == 'assistant' -%}\n"
    "{{- '<|im_start|>assistant\\n' + content + '<|im_end|>\\n' }}\n"
    "{%- endif -%}\n"
    "{%- endfor -%}\n"
    "{%- if add_generation_prompt -%}\n"
    "{{- '<|im_start|>assistant\\n' }}\n"
    "{%- endif -%}\n"
)
_SUPPORTED_LOCAL_DIFFUSERS_TEXT_TO_VIDEO_MODELS = {
    "zai-org/cogvideox-2b",
    "thudm/cogvideox-2b",
}
_TEMPORARILY_DISABLED_LOCAL_DIFFUSERS_TASKS: Dict[str, set[str]] = {
    "zai-org/glm-image": {"text_to_image", "image_to_image"},
    "zai-org/cogvideox-2b": {"text_to_video"},
    "thudm/cogvideox-2b": {"text_to_video"},
}
_DEFAULT_REQUIRED_IMAGE_DIMENSION = 512


def _lazy_import_diffusers():
    try:
        import warnings

        # Some Diffusers modules decorate functions with `torch.autocast(device_type="cuda", ...)`,
        # which emits noisy warnings on non-CUDA machines (including Apple Silicon / MPS).
        warnings.filterwarnings(
            "ignore", message=r".*CUDA is not available.*Disabling autocast.*", category=UserWarning
        )
        warnings.filterwarnings(
            "ignore",
            message=r".*device_type of 'cuda'.*CUDA is not available.*",
            category=UserWarning,
        )
        import diffusers  # type: ignore
        from diffusers import DiffusionPipeline  # type: ignore
    except Exception as e:  # pragma: no cover
        raise OptionalDependencyMissingError(
            "Diffusers backend requested but the local Diffusers runtime is missing or failed to import. "
            f"Install via: {_DIFFUSERS_RUNTIME_HINT} (or {_LOCAL_RUNTIME_HINT}). "
            f"(python={__import__('sys').executable})"
        ) from e

    # AutoPipeline classes are optional here. Some environments may have diffusers installed but fail to import
    # AutoPipeline due to version mismatches with transformers/torch or other optional deps. We can still load
    # many text-to-image models via `DiffusionPipeline` and only require AutoPipeline for i2i/inpaint.
    AutoPipelineForText2Image = None
    AutoPipelineForImage2Image = None
    AutoPipelineForInpainting = None
    try:
        from diffusers import AutoPipelineForText2Image as _AutoPipelineForText2Image  # type: ignore

        AutoPipelineForText2Image = _AutoPipelineForText2Image
    except Exception:
        pass
    try:
        from diffusers import AutoPipelineForImage2Image as _AutoPipelineForImage2Image  # type: ignore

        AutoPipelineForImage2Image = _AutoPipelineForImage2Image
    except Exception:
        pass
    try:
        from diffusers import AutoPipelineForInpainting as _AutoPipelineForInpainting  # type: ignore

        AutoPipelineForInpainting = _AutoPipelineForInpainting
    except Exception:
        pass

    return (
        DiffusionPipeline,
        AutoPipelineForText2Image,
        AutoPipelineForImage2Image,
        AutoPipelineForInpainting,
        getattr(diffusers, "__version__", "unknown"),
    )


def _lazy_import_torch():
    try:
        import torch  # type: ignore
    except Exception:  # pragma: no cover
        _require_optional_dep(
            "torch",
            f"{_DIFFUSERS_RUNTIME_HINT} (or {_LOCAL_RUNTIME_HINT}); install a CUDA-enabled PyTorch wheel first if you need NVIDIA GPU support",
        )
    return torch


def _lazy_import_pil():
    try:
        from PIL import Image  # type: ignore
    except Exception:  # pragma: no cover
        _require_optional_dep("pillow", f"{_DIFFUSERS_RUNTIME_HINT} (or {_LOCAL_RUNTIME_HINT})")
    return Image


def _lazy_import_qwen_image_transformer_2d_model():
    try:
        from diffusers.models import QwenImageTransformer2DModel  # type: ignore
    except Exception:
        raise ValueError(
            "Rapid-AIO transformer override requires diffusers.models.QwenImageTransformer2DModel, "
            "which is not available in this diffusers build."
        )
    return QwenImageTransformer2DModel


def _lazy_import_gguf_quantization_config():
    try:
        from diffusers import GGUFQuantizationConfig  # type: ignore
    except Exception:
        raise ValueError(
            "Diffusers GGUF loading requires diffusers.GGUFQuantizationConfig, "
            "which is not available in this diffusers build."
        )
    return GGUFQuantizationConfig


def _read_chat_template_file(snapshot_dir: Optional[Path], *relative_paths: str) -> Optional[str]:
    if snapshot_dir is None:
        return None
    for rel in relative_paths:
        candidate = snapshot_dir / rel
        try:
            if candidate.is_file():
                text = candidate.read_text(encoding="utf-8").strip()
                if text:
                    return text
        except Exception:
            continue
    return None


def _maybe_set_chat_template(target: Any, template: Optional[str]) -> bool:
    if target is None or not str(template or "").strip():
        return False
    try:
        if getattr(target, "chat_template", None):
            return True
    except Exception:
        pass
    try:
        setattr(target, "chat_template", str(template))
        return True
    except Exception:
        return False


def _ensure_pipeline_chat_templates(
    pipe: Any,
    *,
    snapshot_dir: Optional[Path],
    model_id: Optional[str],
) -> None:
    # The model's own name, never a parent directory of a local path, decides a fallback template.
    model_hint = (
        " ".join(
            str(value or "")
            for value in (
                local_model_name(model_id),
                type(pipe).__name__,
                getattr(getattr(pipe, "tokenizer", None), "__class__", type(None)).__name__,
                getattr(getattr(pipe, "processor", None), "__class__", type(None)).__name__,
            )
        )
        .strip()
        .lower()
    )

    tokenizer = getattr(pipe, "tokenizer", None)
    processor = getattr(pipe, "processor", None)
    pe_tokenizer = getattr(pipe, "pe_tokenizer", None)

    tokenizer_targets = [
        (tokenizer, ("tokenizer/chat_template.jinja",), None),
        (
            pe_tokenizer,
            ("pe_tokenizer/chat_template.jinja", "pe/chat_template.jinja"),
            _ERNIE_PE_FALLBACK_CHAT_TEMPLATE if "ernie" in model_hint else None,
        ),
    ]
    if processor is not None:
        tokenizer_targets.append(
            (
                getattr(processor, "tokenizer", None),
                (
                    "processor/tokenizer/chat_template.jinja",
                    "tokenizer/chat_template.jinja",
                ),
                None,
            )
        )

    seen_tokenizers = set()
    for target, relative_paths, explicit_fallback in tokenizer_targets:
        if target is None or id(target) in seen_tokenizers:
            continue
        seen_tokenizers.add(id(target))
        if getattr(target, "chat_template", None):
            continue
        tokenizer_template = _read_chat_template_file(snapshot_dir, *relative_paths)
        if tokenizer_template is None:
            if explicit_fallback is not None:
                tokenizer_template = explicit_fallback
            elif any(token in model_hint for token in ("z-image", "flux2", "qwen")):
                tokenizer_template = _GENERIC_CHAT_TEMPLATE_WITH_ASSISTANT_PROMPT
        _maybe_set_chat_template(target, tokenizer_template)

    if processor is not None and not getattr(processor, "chat_template", None):
        processor_template = _read_chat_template_file(snapshot_dir, "processor/chat_template.jinja")
        if processor_template is None and "glm-image" in model_hint:
            processor_template = _GLM_IMAGE_FALLBACK_CHAT_TEMPLATE
        _maybe_set_chat_template(processor, processor_template)


_TRANSFORMERS_CLIP_POSITION_IDS_PATCHED = False
_TRANSFORMERS_GLM_IMAGE_MPS_GRID_SAMPLE_PATCHED = False


def _maybe_patch_transformers_clip_position_ids() -> None:
    """Fix Transformers v5 noisy LOAD REPORTs for common CLIP checkpoints.

    Transformers 5 logs a detailed load report when encountering unexpected keys like
    `*.embeddings.position_ids` in older CLIP checkpoints (e.g. SD1.5 text encoder / safety checker).

    The root cause is a small architecture/state-dict mismatch: those checkpoints include a persistent
    `position_ids` buffer, while newer CLIP embedding classes may not. We re-add that buffer so the
    checkpoint matches the instantiated model and no "UNEXPECTED" keys are reported.
    """

    global _TRANSFORMERS_CLIP_POSITION_IDS_PATCHED
    if _TRANSFORMERS_CLIP_POSITION_IDS_PATCHED:
        return

    try:
        import transformers  # type: ignore
        import torch as _torch  # type: ignore
    except Exception:
        return

    ver = str(getattr(transformers, "__version__", "0"))
    try:
        major = int(ver.split(".", 1)[0])
    except Exception:
        major = 0
    if major < 5:
        _TRANSFORMERS_CLIP_POSITION_IDS_PATCHED = True
        return

    try:
        from transformers.models.clip.modeling_clip import CLIPTextEmbeddings, CLIPVisionEmbeddings  # type: ignore
    except Exception:
        _TRANSFORMERS_CLIP_POSITION_IDS_PATCHED = True
        return

    def _patch(cls: Any) -> None:
        if bool(getattr(cls, "_abstractvision_position_ids_patched", False)):
            return
        orig_init = getattr(cls, "__init__", None)
        if not callable(orig_init):
            return

        def __init__(self, *args, **kwargs):  # type: ignore[no-redef]
            orig_init(self, *args, **kwargs)
            if hasattr(self, "position_ids"):
                # In Transformers 5, `position_ids` is sometimes registered as a non-persistent buffer
                # (`persistent=False`), so it isn't part of the state dict and is reported as UNEXPECTED
                # when loading older checkpoints that include it. Make it persistent.
                try:
                    buffers = getattr(self, "_buffers", None)
                    if isinstance(buffers, dict) and "position_ids" in buffers:
                        non_persistent = getattr(self, "_non_persistent_buffers_set", None)
                        if isinstance(non_persistent, set):
                            non_persistent.discard("position_ids")
                        return
                except Exception:
                    return
            pos_emb = getattr(self, "position_embedding", None)
            num = getattr(pos_emb, "num_embeddings", None) if pos_emb is not None else None
            if num is None:
                return
            try:
                position_ids = _torch.arange(int(num)).unsqueeze(0)
                self.register_buffer("position_ids", position_ids, persistent=True)
            except Exception:
                return

        setattr(cls, "__init__", __init__)
        setattr(cls, "_abstractvision_position_ids_patched", True)

    _patch(CLIPTextEmbeddings)
    _patch(CLIPVisionEmbeddings)
    _TRANSFORMERS_CLIP_POSITION_IDS_PATCHED = True


def _glm_image_position_embedding_with_cpu_grid_sample(
    self: Any,
    embeddings: Any,
    lengths: Any,
    image_shapes: Any,
    h_coords: Any,
    w_coords: Any,
    *,
    torch: Any,
    F: Any,
) -> Any:
    pos_embed_weight = self.position_embedding.weight
    hidden_size = pos_embed_weight.shape[1]
    device = pos_embed_weight.device

    if isinstance(lengths, list):
        lengths = torch.tensor(lengths, device=device, dtype=torch.long)

    orig_size_sq = pos_embed_weight.shape[0]
    orig_size = int(orig_size_sq**0.5)
    pos_embed_2d = (
        pos_embed_weight.view(orig_size, orig_size, hidden_size)
        .permute(2, 0, 1)
        .unsqueeze(0)
        .to(device=device, dtype=torch.float32)
    )

    target_h = torch.cat([image_shapes[i, 1].repeat(lengths[i]) for i in range(len(lengths))]).to(
        device=device, dtype=torch.float32
    )
    target_w = torch.cat([image_shapes[i, 2].repeat(lengths[i]) for i in range(len(lengths))]).to(
        device=device, dtype=torch.float32
    )

    norm_w = ((w_coords + 0.5) / target_w) * 2 - 1
    norm_h = ((h_coords + 0.5) / target_h) * 2 - 1
    grid = torch.stack((norm_w, norm_h), dim=-1).unsqueeze(0).unsqueeze(2)

    interpolated_embed_fp32 = F.grid_sample(
        pos_embed_2d.detach().to("cpu", dtype=torch.float32),
        grid.detach().to("cpu", dtype=torch.float32),
        mode=self.interpolated_method,
        align_corners=False,
        padding_mode="border",
    ).to(device=embeddings.device, dtype=torch.float32)

    adapted_pos_embed_fp32 = interpolated_embed_fp32.squeeze(0).squeeze(-1).permute(1, 0)
    adapted_pos_embed = adapted_pos_embed_fp32.to(pos_embed_weight.dtype).to(embeddings.device)
    return embeddings + adapted_pos_embed


def _maybe_patch_transformers_glm_image_mps_grid_sample() -> None:
    global _TRANSFORMERS_GLM_IMAGE_MPS_GRID_SAMPLE_PATCHED
    if _TRANSFORMERS_GLM_IMAGE_MPS_GRID_SAMPLE_PATCHED:
        return

    try:
        import torch as _torch  # type: ignore
        import torch.nn.functional as _F  # type: ignore
        from transformers.models.glm_image.modeling_glm_image import GlmImageVisionEmbeddings  # type: ignore
    except Exception:
        return

    if bool(getattr(GlmImageVisionEmbeddings, "_abstractvision_mps_grid_sample_patched", False)):
        _TRANSFORMERS_GLM_IMAGE_MPS_GRID_SAMPLE_PATCHED = True
        return

    orig_forward = getattr(GlmImageVisionEmbeddings, "forward", None)
    if not callable(orig_forward):
        return

    def _patched_forward(
        self: Any, embeddings: Any, lengths: Any, image_shapes: Any, h_coords: Any, w_coords: Any
    ) -> Any:
        try:
            return orig_forward(self, embeddings, lengths, image_shapes, h_coords, w_coords)
        except RuntimeError as e:
            msg = str(e or "")
            position_embedding = getattr(self, "position_embedding", None)
            weight = getattr(position_embedding, "weight", None)
            device = str(getattr(weight, "device", "") or "").lower()
            if "Unsupported Border padding mode" not in msg or not (
                device == "mps" or device.startswith("mps:")
            ):
                raise
            return _glm_image_position_embedding_with_cpu_grid_sample(
                self,
                embeddings,
                lengths,
                image_shapes,
                h_coords,
                w_coords,
                torch=_torch,
                F=_F,
            )

    setattr(GlmImageVisionEmbeddings, "forward", _patched_forward)
    setattr(GlmImageVisionEmbeddings, "_abstractvision_mps_grid_sample_patched", True)
    _TRANSFORMERS_GLM_IMAGE_MPS_GRID_SAMPLE_PATCHED = True


@contextmanager
def _hf_offline_env(enabled: bool):
    """Control Hugging Face offline mode within a scope.

    When `enabled=True`, we force offline mode (no network calls).
    When `enabled=False`, we permit online mode for explicitly enabled downloads.
    """

    # These are respected by huggingface_hub / transformers / diffusers.
    # We scope them to the load/call to avoid surprising other parts of the process.
    vars_to_set = {
        "HF_HUB_OFFLINE": "1" if enabled else "0",
        "TRANSFORMERS_OFFLINE": "1" if enabled else "0",
        "DIFFUSERS_OFFLINE": "1" if enabled else "0",
        # Avoid telemetry in both offline and explicitly-online scopes.
        "HF_HUB_DISABLE_TELEMETRY": "1",
    }
    if enabled:
        # In cache-only mode, avoid implicit token lookup/use as well as network calls.
        vars_to_set["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    old = {k: os.environ.get(k) for k in vars_to_set.keys()}
    try:
        for k, v in vars_to_set.items():
            os.environ[k] = v
        yield
    finally:
        for k, prev in old.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev


def _torch_dtype_from_str(torch: Any, value: Optional[str]) -> Any:
    if value is None:
        return None
    v = str(value).strip().lower()
    if not v or v == "auto":
        return None
    if v in {"float16", "fp16"}:
        return torch.float16
    if v in {"bfloat16", "bf16"}:
        return torch.bfloat16
    if v in {"float32", "fp32"}:
        return torch.float32
    raise ValueError(f"Unsupported torch_dtype: {value!r}")


def _default_torch_dtype_for_device(torch: Any, device: str) -> Any:
    d = str(device or "").strip().lower()
    if not d:
        return None
    if d.startswith("cuda"):
        return torch.float16
    if d == "mps" or d.startswith("mps:"):
        # Default to fp16 on Apple Silicon for broad model compatibility.
        # (Some pipelines mix dtypes when using bf16, which can crash with matmul dtype mismatches.)
        #
        # You can still force bf16 explicitly via `torch_dtype=bfloat16`.
        return torch.float16
    if d == "cpu" or d.startswith("cpu:"):
        # The processor computes in float32. Without an explicit dtype, Diffusers loads its own
        # models (UNet, VAE) in float32 but Transformers 5 loads text encoders in the checkpoint's
        # dtype, so a float16 checkpoint ran a float16 text encoder into a float32 UNet and every
        # generation failed with "mat1 and mat2 must have the same dtype" (segmind/tiny-sd on
        # Linux CPU, torch 2.15, diffusers 0.42.1, transformers 5.22.2).
        return getattr(torch, "float32", None)
    return None


def _require_device_available(torch: Any, device: str) -> None:
    d = str(device or "").strip().lower()
    if not d:
        return

    if d.startswith("cuda"):
        cuda = getattr(torch, "cuda", None)
        is_available = getattr(cuda, "is_available", None) if cuda is not None else None
        ok = bool(is_available()) if callable(is_available) else False
        if not ok:
            raise ValueError(
                "Device 'cuda' was requested, but torch.cuda.is_available() is False. "
                "Install a CUDA-enabled PyTorch build or use device='cpu'."
            )

    if d == "mps" or d.startswith("mps:"):
        backends = getattr(torch, "backends", None)
        mps = getattr(backends, "mps", None) if backends is not None else None
        is_available = getattr(mps, "is_available", None) if mps is not None else None
        ok = bool(is_available()) if callable(is_available) else False
        if not ok:
            raise ValueError(
                "Device 'mps' was requested, but torch.backends.mps.is_available() is False. "
                "On macOS this typically means you are not using an Apple Silicon + MPS-enabled PyTorch build. "
                "Use device='cpu', or use the stable-diffusion.cpp (sd-cli) backend for GGUF models."
            )


def _is_mps_device(device: Any) -> bool:
    d = str(device or "").strip().lower()
    return d == "mps" or d.startswith("mps:")


def _call_param_names(fn: Any) -> Optional[set[str]]:
    try:
        sig = inspect.signature(fn)
        for p in sig.parameters.values():
            if p.kind == p.VAR_KEYWORD:
                return None
        return {str(k) for k in sig.parameters.keys() if str(k) != "self"}
    except Exception:
        return None


def _looks_like_dtype_mismatch_error(e: Exception) -> bool:
    msg = str(e or "")
    m = msg.lower()
    return (
        "must have the same dtype" in m
        or ("input type" in m and "bias type" in m and "should be the same" in m)
        or ("expected scalar type" in m and "but found" in m)
    )


_INTERNAL_EXTRA_KEYS = {
    # Card choices for the pipelines of our own (`PackagedImagePipeline.pick_denoiser`,
    # `generate_many`): read here, never forwarded to a vendor pipeline.
    "cuda_cards",
    "cuda_cards_place",
    "parallel_images",
    # LoRA plumbing: parsed and applied by AbstractVision, should not reach Diffusers pipelines.
    "loras",
    "loras_json",
    "lora",
    "lora_json",
    # Rapid-AIO transformer override: parsed and applied by AbstractVision.
    "rapid_aio_repo",
    "rapid_aio_subfolder",
    "rapid_aio",
}


def _forward_extra_kwargs(extra: Any, *, call_params: Optional[set[str]]) -> Dict[str, Any]:
    """Filter `request.extra` before forwarding to a Diffusers pipeline.

    The REPL forwards unknown `--flags` via `request.extra`. Many Diffusers pipelines have a strict
    `__call__` signature (no `**kwargs`), so passing unknown keys raises:
      TypeError: <Pipeline>.__call__() got an unexpected keyword argument ...

    Strategy:
    - Always drop AbstractVision-internal keys (LoRA / Rapid-AIO controls).
    - If we have a concrete parameter set for the pipeline call (no `**kwargs`), drop unknown keys.
    - If the pipeline supports `**kwargs` (call_params is None), keep keys (best-effort).
    """

    if not isinstance(extra, dict) or not extra:
        return {}

    out: Dict[str, Any] = {}
    for k, v in extra.items():
        if k is None or v is None:
            continue
        key = str(k).strip()
        if not key or key in _INTERNAL_EXTRA_KEYS or key.startswith("__abstractvision_"):
            continue
        out[key] = v

    if call_params is not None:
        out = {k: v for k, v in out.items() if k in call_params}
    return out


def _round_up_to_multiple(value: Optional[int], multiple_of: Any) -> Optional[int]:
    if value is None:
        return None
    try:
        step = int(multiple_of)
    except Exception:
        return int(value)
    if step <= 1:
        return int(value)
    current = int(value)
    remainder = current % step
    if remainder == 0:
        return current
    return current + (step - remainder)


_GIB = 1024**3


def _pipe_component_bytes(pipe: Any, torch: Any, dtype: Any = None) -> Dict[str, int]:
    """Bytes of each torch module of a Diffusers pipeline (parameters and buffers), by component
    name, counted at `dtype` for floating-point tensors when given (what they will occupy after
    the cast). A tensor shared by several components is counted once, under the first."""

    components = getattr(pipe, "components", None)
    if not isinstance(components, dict):
        return {}
    nn_module = getattr(getattr(torch, "nn", None), "Module", None)
    target_size = None
    if dtype is not None:
        try:
            target_size = torch.tensor([], dtype=dtype).element_size()
        except Exception:
            target_size = None
    sizes: Dict[str, int] = {}
    seen: set[int] = set()
    for name, component in components.items():
        if nn_module is None or not isinstance(component, nn_module):
            continue
        total = 0
        tensors = list(component.parameters()) + list(component.buffers())
        for t in tensors:
            if id(t) in seen:
                continue
            seen.add(id(t))
            size = t.element_size()
            if target_size is not None and t.is_floating_point():
                size = target_size
            total += int(t.numel()) * int(size)
        sizes[str(name)] = total
    return sizes


def _pipe_module_bytes(pipe: Any, torch: Any, dtype: Any = None) -> int:
    """Bytes of every torch module of a Diffusers pipeline (parameters and buffers), counted at
    `dtype` for floating-point tensors when given (what they will occupy after the cast)."""

    return sum(_pipe_component_bytes(pipe, torch, dtype).values())


def _release_pipeline_adapters(pipe: Any) -> None:
    """Best-effort LoRA release; runs in its own frame so no local reference
    to `pipe` outlives the call (see `_unload_locked`)."""
    for name in ("unfuse_lora", "unload_lora_weights"):
        try:
            method = getattr(pipe, name, None)
            if callable(method):
                method()
        except Exception:
            pass
    if _pipe_is_own_video(pipe):
        # Its transformer blocks, decoders and open weight files are freed by its own unload.
        try:
            pipe.unload()
        except Exception:
            logger.exception("Releasing the video pipeline failed.")


def _return_freed_host_memory() -> None:
    """Hand freed heap pages back to the OS after an unload (glibc only).

    glibc keeps freed allocations in its arenas, so a process that unloaded a
    15 GB pipeline still shows (and holds) most of it: another process (the
    one-shot image worker, LM Studio) then runs out of host RAM. `malloc_trim(0)`
    returns them. No-op elsewhere (macOS/Windows allocators, musl)."""
    if not sys.platform.startswith("linux"):
        return
    try:
        import ctypes

        libc = ctypes.CDLL("libc.so.6")
        trim = getattr(libc, "malloc_trim", None)
        if trim is not None:
            trim(0)
    except Exception:
        pass


def _cuda_offload_decision(torch: Any, pipe: Any, device: str, dtype: Any, mode: str) -> Tuple[str, str]:
    """How to place a pipeline on a CUDA device, and why: "" (move it whole to the GPU), "model"
    (Diffusers' model CPU offload) or "sequential" (Diffusers' sequential CPU offload).

    `mode`: "none" never offloads, "model" always uses model CPU offload, "sequential" always uses
    sequential CPU offload, "auto" (default) picks the fastest placement that fits the GPU's free
    memory minus a working reserve (the larger of 1.5 GiB and 10% of the card):

    - the whole pipeline fits: move it whole;
    - otherwise its largest component fits: model CPU offload. It moves one component at a time to
      the GPU, whole, so its peak is the largest component plus activations;
    - otherwise: sequential CPU offload, which streams weights to the GPU one submodule at a time.
      Its GPU peak is far lower, but every step re-reads the weights from system memory, so each
      step is slower; a model that runs many steps is slower overall.

    Measured on a 16 GB Quadro RTX 5000 (framework backlogs 0989, 0991): FLUX.2 [klein] 4B in
    float16 is 14.9 GiB of weights (largest component about 7.5 GiB) and failed with CUDA out of
    memory when moved whole; with model CPU offload it generated 768x768 in 17 s with a 7.8 GiB peak
    on a free GPU. With another process holding 6.5 GiB (about 7.8 GiB free) the largest component
    plus the reserve no longer fits, so "auto" picks sequential CPU offload: about 1.4 GiB peak and
    10.9-15.6 s for 768x768 at 4 steps, against 13.4-18.5 s with model CPU offload (about 2.3 s per
    step against 1.5 s, so sequential offload loses once a model runs many steps)."""

    d = str(device or "").strip().lower()
    m = str(mode or "auto").strip().lower()
    if not d.startswith("cuda") or m in {"none", "off", "false", "no"}:
        return "", ""
    can_model = callable(getattr(pipe, "enable_model_cpu_offload", None))
    can_sequential = callable(getattr(pipe, "enable_sequential_cpu_offload", None))
    if m == "sequential":
        if can_sequential:
            return "sequential", "sequential CPU offload requested"
        fallback = "model CPU offload" if can_model else f"the whole pipeline on {d}"
        logger.warning(
            "Diffusers: sequential CPU offload was requested, but this pipeline (%s) does not support "
            "it; using %s instead",
            type(pipe).__name__,
            fallback,
        )
        if can_model:
            return "model", "sequential CPU offload requested but not supported by this pipeline"
        return "", ""
    if not can_model:
        return "", ""
    if m in {"model", "on", "true", "yes"}:
        return "model", "model CPU offload requested"
    try:
        index = torch.device(d).index
        free, total = torch.cuda.mem_get_info(index if index is not None else 0)
    except Exception:
        return "", ""
    sizes = _pipe_component_bytes(pipe, torch, dtype)
    need = sum(sizes.values())
    reserve = max(int(1.5 * _GIB), int(0.10 * total))
    usable = free - reserve
    if need <= usable:
        return "", ""
    room = (
        f"the GPU's free memory ({free / _GIB:.1f} GiB, keeping {reserve / _GIB:.1f} GiB for activations)"
    )
    largest_name, largest = max(sizes.items(), key=lambda kv: kv[1]) if sizes else ("", 0)
    if largest <= usable or not can_sequential:
        return "model", f"the pipeline's weights ({need / _GIB:.1f} GiB) do not fit {room}"
    return "sequential", (
        f"the pipeline's weights ({need / _GIB:.1f} GiB) do not fit {room}, nor does its largest "
        f"component ({largest_name}, {largest / _GIB:.1f} GiB), which model CPU offload moves to the "
        "GPU whole; sequential CPU offload streams the weights one submodule at a time, so it runs "
        "in much less GPU memory but each step is slower (slower overall for models with many steps)"
    )


# memory_mode -> the least CPU offload a CUDA pipeline must run with. The request only raises the
# placement: the configured `cpu_offload` (or what "auto" picks) wins when it is already higher.
_OFFLOAD_RANK: Dict[str, int] = {"": 0, "model": 1, "sequential": 2}
_MEMORY_MODE_OFFLOAD_FLOOR: Dict[str, str] = {
    MEMORY_MODE_DEFAULT: "",
    MEMORY_MODE_LOW: "model",
    MEMORY_MODE_LOWEST: "sequential",
}


def _pipe_cpu_offload_mode(pipe: Any) -> str:
    """The CPU offload a loaded pipeline runs with: "model", "sequential" or "" (none)."""

    if not getattr(pipe, "_abstractvision_cpu_offload", False):
        return ""
    return str(getattr(pipe, "_abstractvision_cpu_offload_mode", "") or "model")


def _pipe_compute_device(pipe: Any) -> Any:
    """Where the pipeline computes: its execution device under model CPU offload (whose
    `pipe.device` reports the CPU the idle weights wait on), else `pipe.device`."""

    if getattr(pipe, "_abstractvision_cpu_offload", False):
        device = getattr(pipe, "_execution_device", None)
        if device is not None:
            return device
    return getattr(pipe, "device", None)


def _own_pipeline_facts(pipe: Any) -> Dict[str, Any]:
    """What a pipeline of our own records about a run, for the asset's metadata: its `timings`
    (numbers and strings) and its `placement` (which card holds what, where the decode ran:
    `PackagedImagePipeline.placement`). Empty for a vendor pipeline."""
    facts: Dict[str, Any] = {}
    timings = getattr(pipe, "timings", None)
    if isinstance(timings, dict):
        facts["timings"] = {
            key: value for key, value in timings.items() if isinstance(value, (int, float, str))
        }
    placement = getattr(pipe, "placement", None)
    if callable(placement):
        try:
            facts["placement"] = placement()
        except Exception:
            pass
    return facts


def _own_pipeline_card_kwargs(pipe: Any, extra: Any) -> Dict[str, Any]:
    """The card preference of a request (`extra["cuda_cards"]`) as the call argument a pipeline
    of our own takes; nothing for a vendor pipeline or without a preference."""
    if not _pipe_is_own(pipe) or not isinstance(extra, dict) or extra.get("cuda_cards") is None:
        return {}
    out: Dict[str, Any] = {"cuda_cards": extra.get("cuda_cards")}
    if extra.get("cuda_cards_place"):
        out["cuda_cards_place"] = True
    return out


def _pipe_is_own(pipe: Any) -> bool:
    """Whether `pipe` is a pipeline of our own: the dtype and fp32 retries written for vendor
    pipelines do not apply to it."""

    return bool(getattr(pipe, "_abstractvision_own_pipeline", False))


def _pipe_is_own_video(pipe: Any) -> bool:
    """Whether `pipe` is a video pipeline of our own (MiniMax-H3, Wan 2.2), which is driven through
    `generate`, placed over its devices by itself and released through `unload`."""

    return bool(getattr(pipe, "_abstractvision_own_video", False))


def _reference_image_values(value: Any) -> List[Any]:
    """A request's `reference_images` as a list: one image given alone (bytes or a path) is a list
    of one."""

    if value is None or (isinstance(value, str) and not value.strip()):
        return []
    if isinstance(value, (str, bytes, bytearray, memoryview, Path)):
        return [value]
    return list(value)


def _read_image_input(value: Any) -> bytes:
    """Image bytes, or the bytes of the local file a path names."""

    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value)
    return Path(str(value)).expanduser().read_bytes()


def _own_pipeline_default_dtype(torch: Any, device: str) -> Any:
    """bfloat16 on an accelerator, float32 on the CPU. The float16 default kept for vendor
    pipelines never reaches a pipeline of our own: its models are trained in bfloat16."""

    d = str(device or "").strip().lower()
    if d == "cpu" or d.startswith("cpu:"):
        return torch.float32
    return torch.bfloat16


def _packaged_image_pipeline_class(source: str, raw_model_id: Optional[str]) -> Any:
    """The pipeline that runs an MLX-Gen image package (FLUX.2 [klein], Z-Image, ERNIE-Image) on PyTorch, or
    None. `source` is the resolved snapshot (answered by its content) or the canonical id;
    `raw_model_id`, the configured id when nothing is cached yet (answered by its name)."""

    from .flux2_torch import Flux2TorchPipeline
    from .ernie_torch import ErnieTorchPipeline
    from .zimage_torch import ZImageTorchPipeline

    for pipeline_class in (Flux2TorchPipeline, ZImageTorchPipeline, ErnieTorchPipeline):
        if (source and pipeline_class.handles(source)) or (
            raw_model_id and pipeline_class.handles(raw_model_id)
        ):
            return pipeline_class
    return None


def _move_pipe_to_device(pipe: Any, *, device: str, dtype: Any = None) -> Any:
    last_error: Optional[Exception] = None
    if dtype is not None:
        try:
            return pipe.to(device=str(device), dtype=dtype)
        except Exception as exc:
            last_error = exc
        try:
            pipe = pipe.to(dtype=dtype)
            return pipe.to(str(device))
        except Exception as exc:
            last_error = exc
    try:
        return pipe.to(str(device))
    except Exception as exc:
        last_error = exc
    if last_error is not None:
        raise last_error
    return pipe


def _video_request_number(
    label: str, name: str, value: Any, *, positive: bool = False
) -> float | None:
    """A video request value as a number, or None when it is unset; `label` names the model in
    messages. A value that is not a number is a ValueError; one that must be positive and is not
    is refused by name."""

    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} {name} must be a number, got {value!r}.")
    if positive and value <= 0:
        raise CapabilityNotSupportedError(
            f"{label} {name} must be positive, got {value!r}.", field=name
        )
    return float(value)


def _video_request_int(label: str, name: str, value: Any) -> int | None:
    number = _video_request_number(label, name, value)
    if number is None:
        return None
    if number != int(number):
        raise ValueError(f"{label} {name} must be a whole number, got {value!r}.")
    return int(number)


def _refuse_unread_extra_keys(extra: dict[str, Any], read: Any, *, model: str, task: str) -> None:
    """An `extra` key a video route does not read is refused by name, never ignored."""

    unknown = sorted(
        str(key) for key, value in extra.items() if value is not None and str(key) not in read
    )
    if unknown:
        raise CapabilityNotSupportedError(
            f"{model} {task} does not read the extra "
            f"{'key' if len(unknown) == 1 else 'keys'} {', '.join(unknown)}.",
            field=unknown[0] if len(unknown) == 1 else "extra",
            supported=(),
        )


def _wan_missing_parts(folder: Path) -> list[str]:
    """What a Wan 2.2 folder lacks to load: its index, or the component folders its model needs
    (a second transformer for the two-expert models)."""

    if not (folder / "model_index.json").is_file():
        return ["model_index.json"]
    kind = wan_kind_of(folder)
    experts = (
        ("transformer", "transformer_2")
        if kind is not None and kind.has_two_experts
        else ("transformer",)
    )
    components = (*experts, "text_encoder", "tokenizer", "vae", "scheduler")
    return [f"{name}/" for name in components if not (folder / name).is_dir()]


def _wan_conditioning_image(data: Any, *, width: int, height: int) -> tuple[Any, Any]:
    """The first frame of a Wan image-to-video request on its canvas, and what was done to it.

    As the MLX-Gen backend prepares it: the picture keeps its aspect ratio, is fitted inside the
    canvas and centred on black (`letterbox`); one that already has the canvas's size passes
    through. Transparency is flattened onto black. A value that is not a picture raises
    ValueError naming `image`."""

    Image = _lazy_import_pil()
    from PIL import ImageOps

    try:
        source = Image.open(io.BytesIO(bytes(data)))
        source.load()
    except Exception as e:
        raise ValueError(f"image could not be decoded as a picture: {e}") from None
    source = ImageOps.exif_transpose(source)
    source_width, source_height = source.size
    if source.mode in {"RGBA", "LA"} or (source.mode == "P" and "transparency" in source.info):
        rgba = source.convert("RGBA")
        opaque = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
        opaque.alpha_composite(rgba)
        source = opaque.convert("RGB")
    else:
        source = source.convert("RGB")
    if width <= 0 or height <= 0:
        return source, None  # the pipeline refuses the canvas
    described = {
        "source_width": source_width,
        "source_height": source_height,
        "conditioning_width": width,
        "conditioning_height": height,
    }
    if (source_width, source_height) == (width, height):
        return source, {"mode": "passthrough", **described}
    fitted = ImageOps.contain(source, (width, height), method=Image.Resampling.LANCZOS)
    pad_left = (width - fitted.width) // 2
    pad_top = (height - fitted.height) // 2
    canvas = Image.new("RGB", (width, height), (0, 0, 0))
    canvas.paste(fitted, (pad_left, pad_top))
    return canvas, {
        "mode": "letterbox",
        **described,
        "fit_width": fitted.width,
        "fit_height": fitted.height,
        "pad_left": pad_left,
        "pad_top": pad_top,
        "pad_right": width - fitted.width - pad_left,
        "pad_bottom": height - fitted.height - pad_top,
        "background": "black",
    }


class _OwnVideoProgress:
    """Delivers the progress of a video pipeline of our own to a request's callbacks.

    The pipeline reports `(phase, step, total)`: `start`, `denoise` after each step, `decode`, then
    `generated`. Event callbacks (`on_progress` and its aliases in `extra`) receive each one as a
    VideoProgressEvent; step callbacks (`*_with_progress`, `_step_progress_callback`) receive the
    denoising steps. A callback that raises is logged once and does not stop the run: a run stops
    through the request's `cancel_event`, which the pipeline reads before every step.
    """

    def __init__(
        self,
        extra: dict[str, Any],
        *,
        task: str,
        step_callback: Callable[[int, int | None], None] | None,
        cancel_event: Any,
    ) -> None:
        self.task = task
        self.event_callbacks = [
            extra[key] for key in _PROGRESS_EXTRA_KEYS if callable(extra.get(key))
        ]
        self.step_callbacks = [
            callback
            for callback in (step_callback, extra.get(_STEP_PROGRESS_EXTRA_KEY))
            if callable(callback)
        ]
        self.cancel_event = cancel_event
        self.cancelled = False
        self._error_logged = False

    def stop_requested(self) -> bool:
        is_set = getattr(self.cancel_event, "is_set", None)
        if callable(is_set) and is_set():
            self.cancelled = True
        return self.cancelled

    def __call__(self, phase: str, step: int, total: int) -> None:
        fraction = max(0.0, min(1.0, float(step) / float(total))) if total else None
        event = VideoProgressEvent(
            phase=str(phase),
            step=int(step),
            total_steps=int(total),
            progress=fraction,
            step_progress=fraction,
            task=self.task,
            raw={"phase": str(phase), "step": int(step), "total_steps": int(total)},
        )
        for callback in self.event_callbacks:
            self._deliver(callback, event)
        if phase == "denoise":
            for callback in self.step_callbacks:
                self._deliver(callback, int(step), int(total))

    def _deliver(self, callback: Callable[..., Any], *args: Any) -> None:
        try:
            callback(*args)
        except Exception:
            if not self._error_logged:
                self._error_logged = True
                logger.exception(
                    "A progress callback raised; the run continues (set the request's cancel_event "
                    "to stop it)."
                )


def _maybe_enable_video_pipeline_memory_savers(pipe: Any) -> None:
    for attr in ("enable_attention_slicing", "enable_vae_slicing", "enable_vae_tiling"):
        fn = getattr(pipe, attr, None)
        if callable(fn):
            try:
                fn()
            except Exception:
                pass

    vae = getattr(pipe, "vae", None)
    for attr in ("enable_slicing", "enable_tiling"):
        fn = getattr(vae, attr, None) if vae is not None else None
        if callable(fn):
            try:
                fn()
            except Exception:
                pass


def _maybe_upcast_vae_for_mps(
    torch: Any, pipe: Any, device: str, *, allow_fp32_vae: bool = True
) -> None:
    d = str(device or "").strip().lower()
    if d != "mps" and not d.startswith("mps:"):
        return
    if not allow_fp32_vae:
        return

    # On Apple Silicon, some pipelines can produce NaNs/black images when decoding with a float16 VAE.
    # A common fix is to keep the main model in fp16 but run VAE encode/decode in fp32.
    #
    # Diffusers pipelines do not consistently cast inputs to `vae.dtype` before calling `vae.encode/decode`.
    # If we upcast only the VAE weights to fp32 while the pipeline still produces fp16 latents/images,
    # PyTorch can raise dtype mismatch errors like:
    #   "Input type (c10::Half) and bias type (float) should be the same"
    #
    # To keep this backend robust across Diffusers versions, when we upcast the VAE we also wrap
    # `vae.encode` and `vae.decode` to cast their tensor inputs to the VAE's dtype.
    vae = getattr(pipe, "vae", None)
    if vae is None:
        return
    to_fn = getattr(vae, "to", None)
    if not callable(to_fn):
        return
    dtype = getattr(vae, "dtype", None)
    if dtype == getattr(torch, "float16", None):
        try:
            vae.to(dtype=torch.float32)
            _maybe_cast_vae_inputs_to_dtype(vae)
        except Exception:
            return


def _is_quantized_module(module: Any) -> bool:
    if module is None:
        return False
    return bool(
        getattr(module, "is_quantized", False)
        or getattr(module, "hf_quantizer", None) is not None
        or getattr(module, "quantization_method", None) is not None
    )


def _pipe_has_quantized_components(pipe: Any) -> bool:
    seen: set[int] = set()

    def check(module: Any) -> bool:
        if module is None:
            return False
        ident = id(module)
        if ident in seen:
            return False
        seen.add(ident)
        return _is_quantized_module(module)

    comps = getattr(pipe, "components", None)
    if isinstance(comps, dict):
        for v in comps.values():
            if check(v):
                return True

    for attr in (
        "model",
        "transformer",
        "unet",
        "text_encoder",
        "text_encoder_2",
        "image_encoder",
        "prior",
        "vae",
        "safety_checker",
    ):
        if check(getattr(pipe, attr, None)):
            return True
    return False


def _maybe_cast_pipe_modules_to_dtype(pipe: Any, *, dtype: Any) -> None:
    if dtype is None:
        return

    def _to(module: Any) -> None:
        if module is None:
            return
        if _is_quantized_module(module):
            return
        to_fn = getattr(module, "to", None)
        if not callable(to_fn):
            return
        try:
            module.to(dtype=dtype)
        except Exception:
            return

    # Best-effort: different pipelines use different component names (unet vs transformer, etc).
    for attr in (
        "model",
        "transformer",
        "unet",
        "text_encoder",
        "text_encoder_2",
        "image_encoder",
        "prior",
        "vae",
        "safety_checker",
    ):
        _to(getattr(pipe, attr, None))

    vae = getattr(pipe, "vae", None)
    if vae is not None:
        _to(getattr(vae, "encoder", None))
        _to(getattr(vae, "decoder", None))

    # As a fallback, cast all registered components when available (covers pipelines that don't follow
    # the common attribute naming patterns above).
    comps = getattr(pipe, "components", None)
    if isinstance(comps, dict):
        for v in comps.values():
            _to(v)


def _maybe_cast_vae_inputs_to_dtype(vae: Any) -> None:
    if getattr(vae, "_abstractvision_casts_inputs_to_dtype", False):
        return

    try:
        import types

        def _wrap(name: str) -> None:
            orig = getattr(vae, name, None)
            if not callable(orig):
                return

            def wrapper(self: Any, x: Any, *args: Any, **kwargs: Any) -> Any:
                try:
                    dtype = getattr(self, "dtype", None)
                    x_dtype = getattr(x, "dtype", None)
                    to_fn = getattr(x, "to", None)
                    if (
                        dtype is not None
                        and x_dtype is not None
                        and x_dtype != dtype
                        and callable(to_fn)
                    ):
                        x = x.to(dtype=dtype)
                except Exception:
                    pass
                return orig(x, *args, **kwargs)

            setattr(vae, name, types.MethodType(wrapper, vae))

        _wrap("encode")
        _wrap("decode")
        setattr(vae, "_abstractvision_casts_inputs_to_dtype", True)
    except Exception:
        return


@dataclass(frozen=True)
class _DiffusersGGUFTransformerSpec:
    base_model_id: str
    gguf_repo_id: Optional[str]
    gguf_patterns: Tuple[str, ...]
    gguf_path: Optional[Path] = None


@dataclass(frozen=True)
class _DiffusersFP8TransformerSpec:
    """An official FP8 transformer (a single safetensors file, `engine="diffusers-component"` in the
    catalog) that replaces the transformer of its upstream repository's pipeline: FLUX.2 [klein] 9B
    from `black-forest-labs/FLUX.2-klein-9b-fp8` inside `black-forest-labs/FLUX.2-klein-9B`."""

    base_model_id: str
    fp8_repo_id: str
    fp8_patterns: Tuple[str, ...]


@dataclass(frozen=True)
class HuggingFaceDiffusersBackendConfig:
    """Config for a local Diffusers backend.

    Notes:
    - Downloads are disabled by default; the runtime is cache-only/offline unless explicitly configured.
    - Pre-download model artifacts separately, or set `allow_download=True` when you want Diffusers to fetch them.
    """

    model_id: str
    device: str = "cpu"  # "cpu" | "cuda" | "mps" | "auto" | ...
    torch_dtype: Optional[str] = None  # "float16" | "bfloat16" | "float32" | None
    allow_download: bool = False
    auto_retry_fp32: bool = True
    cache_dir: Optional[str] = None
    revision: Optional[str] = None
    variant: Optional[str] = None
    use_safetensors: bool = True
    low_cpu_mem_usage: bool = True
    # CUDA only: "auto" picks the fastest placement that fits the GPU's free memory (whole, else
    # Diffusers' model CPU offload, else sequential CPU offload; see `_cuda_offload_decision`),
    # "model" always uses model CPU offload, "sequential" always sequential, "none" never offloads.
    cpu_offload: str = "auto"
    # MiniMax-H3 only: the schedule its weights run with (`minimax-h3`, `minimax-h3-turbo`,
    # `minimax-h3-turbo-544p`), the same choice as the MLX-Gen backend's `base_model`. Unset, a
    # model id that is a schedule name selects it, else `minimax-h3`. Other models do not read it.
    base_model: str | None = None


class HuggingFaceDiffusersVisionBackend(VisionBackend):
    """Local generative vision backend using HuggingFace Diffusers."""

    def __init__(self, *, config: HuggingFaceDiffusersBackendConfig):
        self._cfg = config
        self._backend_lock = threading.RLock()
        self._pipelines: Dict[str, Any] = {}
        self._call_params: Dict[str, Optional[set[str]]] = {}
        self._warmed_pipeline_ids: Dict[str, int] = {}
        self._fused_lora_signature: Dict[str, Optional[str]] = {}
        self._rapid_transformer_key: Optional[str] = None
        self._rapid_transformer: Any = None
        # What the loaded own video pipeline was built with; another value builds it again.
        self._own_video_key: tuple[Any, ...] | None = None
        self._resolved_device: Optional[str] = None
        self._capability_registry: Optional[VisionModelCapabilitiesRegistry] = None
        self._capability_registry_failed = False

    def _device_is_auto(self) -> bool:
        return str(getattr(self._cfg, "device", "") or "").strip().lower() in {"", "auto", "default"}

    def _effective_device(self, torch: Any) -> str:
        if self._resolved_device is not None:
            return self._resolved_device

        raw = str(getattr(self._cfg, "device", "") or "").strip()
        d = raw.lower()
        if self._device_is_auto():
            cuda = getattr(torch, "cuda", None)
            if (
                cuda is not None
                and callable(getattr(cuda, "is_available", None))
                and cuda.is_available()
            ):
                self._resolved_device = "cuda"
                return self._resolved_device

            backends = getattr(torch, "backends", None)
            mps = getattr(backends, "mps", None) if backends is not None else None
            if (
                mps is not None
                and callable(getattr(mps, "is_available", None))
                and mps.is_available()
            ):
                self._resolved_device = "mps"
                return self._resolved_device

            self._resolved_device = "cpu"
            return self._resolved_device

        # Normalize common spellings but preserve explicit device indexes (e.g. "cuda:0").
        if d == "gpu":
            self._resolved_device = "cuda"
        else:
            self._resolved_device = raw
        return self._resolved_device

    def preload(self, memory_mode: Optional[str] = None, quantize: Optional[int] = None) -> None:
        with self._backend_lock:
            video_tasks = self._own_video_tasks()
            if video_tasks:
                # A video pipeline of our own: its folder, its devices and (MiniMax-H3) its
                # schedule's adapter are checked and the weight files opened. No clip is
                # generated, so the pipeline is loaded, not warmed: its transformer is placed for
                # the sequence length of the first request.
                task = "text_to_video" if "text_to_video" in video_tasks else video_tasks[0]
                mode, _quantize = self._resolve_preload_options(memory_mode, quantize, task=task)
                self._load_own_video_pipeline(memory_mode=mode, lora_adapters=())
                return
            kind = self._preload_pipeline_kind()
            task = {"t2v": "text_to_video", "i2i": "image_to_image"}.get(kind, "text_to_image")
            # Checked as a request of that task carrying them is (this backend takes no quantize);
            # the pipeline loads with the placement that mode asks for, and so does the warmup.
            mode, _quantize = self._resolve_preload_options(memory_mode, quantize, task=task)
            pipe = self._get_or_load_pipeline(kind, memory_mode=mode)
            if self._is_pipeline_warm(kind, pipe):
                return
            if kind == "t2v":
                self.generate_video(
                    self.normalize_video_generation_request(self._warmup_video_generation_request(mode))
                )
            elif kind == "t2i":
                self.generate_image(self._warmup_generation_request(mode))
            elif kind == "i2i":
                self.edit_image(self.normalize_image_edit_request(self._warmup_edit_request(mode)))
            else:
                self._mark_pipeline_warm(kind, pipe)

    def unload(self) -> None:
        with self._backend_lock:
            self._unload_locked()

    def has_loaded_model(self) -> bool:
        return bool(self._pipelines) or self._rapid_transformer is not None

    def _unload_locked(self) -> None:
        # Best-effort: release pipelines and GPU cache.
        pipes = list(self._pipelines.values())
        self._pipelines.clear()
        self._call_params.clear()
        self._warmed_pipeline_ids.clear()
        self._fused_lora_signature.clear()
        self._rapid_transformer_key = None
        self._rapid_transformer = None
        self._own_video_key = None

        # Drop references and aggressively collect. Nothing in THIS frame may
        # still point at a pipeline when `gc.collect()` runs: a loop variable
        # or a bound method (`unfuse_lora`, `unload_lora_weights`) kept the last
        # pipeline alive, its reference cycles (accelerate offload hooks)
        # survived the collect, and the weights stayed in memory after an
        # unload that reported success. Measured on CUDA (FLUX.2 klein 4B,
        # model CPU offload): 18.8 GB RSS after the unload, 6.2 GB after one
        # more collect, 1.6 GB after returning the freed heap (framework
        # backlog 0991). The adapter release runs in its own frame for that reason.
        while pipes:
            _release_pipeline_adapters(pipes.pop())

        try:
            import gc

            gc.collect()
        except Exception:
            pass
        _return_freed_host_memory()

        try:
            torch = _lazy_import_torch()
            cuda = getattr(torch, "cuda", None)
            if (
                cuda is not None
                and callable(getattr(cuda, "is_available", None))
                and cuda.is_available()
            ):
                empty = getattr(cuda, "empty_cache", None)
                if callable(empty):
                    empty()
                ipc_collect = getattr(cuda, "ipc_collect", None)
                if callable(ipc_collect):
                    ipc_collect()

            mps = getattr(torch, "mps", None)
            empty_mps = getattr(mps, "empty_cache", None) if mps is not None else None
            if callable(empty_mps):
                empty_mps()
        except Exception:
            pass

    def _may_download(self, repo_id: Optional[str] = None) -> bool:
        """Whether generation may fetch `repo_id` (the configured model when None) from the Hub:
        `allow_download`, unless the catalog marks that repository for explicit download only."""
        if not self._cfg.allow_download:
            return False
        reg = self._registry()
        repo = str(repo_id if repo_id is not None else self._cfg.model_id or "")
        return reg is None or reg.explicit_download_model(repo) is None

    def _not_cached_error(self, model_id: str) -> ValueError:
        """The refusal of a model that is not in the cache and that this load may not download."""
        if self._cfg.allow_download:
            try:
                how = f"download it with `{download_command(model_id, engine='diffusers')}`"
            except ValueError:
                how = f"fetch it from https://huggingface.co/{model_id}"
            return ValueError(
                f"Model {model_id!r} is not available locally, and generation never downloads it: the "
                f"catalog marks it for explicit download only; {how}."
            )
        return ValueError(
            f"Model {model_id!r} is not available locally and downloads are disabled. "
            "Pre-download it outside the REPL (for example with `huggingface-cli download ...`) or explicitly "
            "enable runtime downloads (set allow_download=True in Python or ABSTRACTVISION_DIFFUSERS_ALLOW_DOWNLOAD=1). "
            "If the model is gated, accept its terms on Hugging Face and set `HF_TOKEN` before downloading."
        )

    def _registry(self) -> Optional[VisionModelCapabilitiesRegistry]:
        if self._capability_registry is not None:
            return self._capability_registry
        if self._capability_registry_failed:
            return None
        try:
            self._capability_registry = VisionModelCapabilitiesRegistry()
        except Exception:
            self._capability_registry_failed = True
            return None
        return self._capability_registry

    def _task_spec(self, task: str) -> Optional[VisionTaskSpec]:
        reg = self._registry()
        model_id = self._canonical_model_id()
        if reg is None or not model_id:
            return None
        try:
            return reg.get(model_id).tasks.get(str(task))
        except Exception:
            return None

    def _canonical_model_id(self, model_id: Optional[str] = None) -> str:
        raw = str(model_id if model_id is not None else self._cfg.model_id or "").strip()
        if not raw:
            return ""
        if model_id is None:
            gguf_spec = self._diffusers_gguf_transformer_spec()
            if gguf_spec is not None:
                raw = gguf_spec.base_model_id
            else:
                fp8_spec = self._diffusers_fp8_transformer_spec()
                if fp8_spec is not None:
                    raw = fp8_spec.base_model_id
        reg = self._registry()
        if reg is not None:
            try:
                return str(reg.get(raw).model_id or raw).strip()
            except Exception:
                return raw
        return raw

    def _diffusers_gguf_transformer_spec(self) -> Optional[_DiffusersGGUFTransformerSpec]:
        raw = str(self._cfg.model_id or "").strip()
        if not raw:
            return None

        raw_path = Path(raw).expanduser()
        if raw_path.is_file() and raw_path.suffix.lower() == ".gguf":
            base = self._base_model_id_for_gguf_name(raw_path.name)
            if base is None:
                return None
            return _DiffusersGGUFTransformerSpec(
                base_model_id=base,
                gguf_repo_id=None,
                gguf_patterns=(raw_path.name,),
                gguf_path=raw_path,
            )
        if raw_path.is_dir():
            gguf_path = self._find_first_file(raw_path, ("*.gguf",))
            if gguf_path is not None:
                base = self._base_model_id_for_gguf_name(gguf_path.name)
                if base is not None:
                    return _DiffusersGGUFTransformerSpec(
                        base_model_id=base,
                        gguf_repo_id=None,
                        gguf_patterns=(gguf_path.name,),
                        gguf_path=gguf_path,
                    )

        try:
            from ..model_downloads import find_model_preset

            preset = find_model_preset(raw, target="gguf", engine="diffusers", require_8bit=True)
            patterns = tuple(
                str(pattern)
                for pattern in preset.allow_patterns
                if ".gguf" in str(pattern).strip().lower()
            )
            return _DiffusersGGUFTransformerSpec(
                base_model_id=str(
                    preset.upstream_repo_id or self._canonical_model_id(preset.repo_id)
                ).strip(),
                gguf_repo_id=str(preset.repo_id).strip(),
                gguf_patterns=patterns or ("*.gguf",),
            )
        except Exception:
            pass

        lowered = raw.lower()
        if lowered in {
            "qwen-image-edit-2511-gguf",
            "qwen-image-edit-2511-gguf-q8_0",
            "unsloth/qwen-image-edit-2511-gguf",
        }:
            return _DiffusersGGUFTransformerSpec(
                base_model_id="Qwen/Qwen-Image-Edit-2511",
                gguf_repo_id="unsloth/Qwen-Image-Edit-2511-GGUF",
                gguf_patterns=("qwen-image-edit-2511-Q8_0.gguf",),
            )
        return None

    def _base_model_id_for_gguf_name(self, name: str) -> Optional[str]:
        normalized = str(name or "").strip().lower().replace("_", "-")
        if "qwen-image-edit-2511" in normalized:
            return "Qwen/Qwen-Image-Edit-2511"
        return None

    def _find_first_file(self, root: Path, patterns: Sequence[str]) -> Optional[Path]:
        for pattern in patterns:
            try:
                matches = sorted(path for path in root.glob(str(pattern)) if path.is_file())
            except Exception:
                matches = []
            if matches:
                return matches[0]
        return None

    def _diffusers_fp8_transformer_spec(self) -> Optional[_DiffusersFP8TransformerSpec]:
        """The official FP8 component the configured model id names, with the upstream repository
        whose pipeline it completes; None for any other model id."""
        raw = str(self._cfg.model_id or "").strip()
        if not raw or Path(raw).expanduser().exists():
            return None
        try:
            from ..model_downloads import find_model_preset

            preset = find_model_preset(raw, target="fp8", engine="diffusers-component", require_8bit=False)
        except Exception:
            return None
        # The component's own repository id, named exactly: a model name or an upstream snapshot id
        # (black-forest-labs/FLUX.2-klein-4B) selects the snapshot, never its FP8 side artifact.
        if (
            str(preset.engine) != "diffusers-component"
            or not preset.upstream_repo_id
            or str(preset.repo_id).strip().lower() != raw.lower()
        ):
            return None
        patterns = tuple(
            str(pattern) for pattern in preset.allow_patterns if ".safetensors" in str(pattern).strip().lower()
        )
        return _DiffusersFP8TransformerSpec(
            base_model_id=str(preset.upstream_repo_id).strip(),
            fp8_repo_id=str(preset.repo_id).strip(),
            fp8_patterns=patterns or ("*.safetensors",),
        )

    def _resolve_fp8_transformer_path(self, spec: _DiffusersFP8TransformerSpec) -> Path:
        snapshot = resolve_hf_repo_snapshot(
            spec.fp8_repo_id,
            revision=str(self._cfg.revision or "main").strip() or "main",
            extra_roots=self._hf_cache_roots(),
            require_weight_files=True,
        )
        if snapshot is not None:
            found = self._find_first_file(snapshot, spec.fp8_patterns)
            if found is not None:
                return found
        if self._may_download(spec.fp8_repo_id):
            try:
                from huggingface_hub import snapshot_download

                fetched = Path(
                    snapshot_download(
                        repo_id=spec.fp8_repo_id,
                        repo_type="model",
                        revision=str(self._cfg.revision or "main").strip() or None,
                        cache_dir=str(self._cfg.cache_dir) if self._cfg.cache_dir else None,
                        allow_patterns=list(spec.fp8_patterns) + ["*.json", "*.md", "LICENSE*"],
                    )
                )
                found = self._find_first_file(fetched, spec.fp8_patterns)
                if found is not None:
                    return found
            except Exception:
                pass
        raise ValueError(
            f"The FP8 transformer of {spec.fp8_repo_id} is not available locally (expected "
            f"{spec.fp8_patterns!r}). Download it first with `abstractvision download {spec.fp8_repo_id}`, "
            f"which also fetches the parts of {spec.base_model_id} the pipeline is built from."
        )

    def _load_fp8_transformer(
        self,
        *,
        spec: _DiffusersFP8TransformerSpec,
        fp8_path: Path,
        torch: Any,
        torch_dtype: Any,
        device: str,
    ) -> Any:
        """The upstream pipeline's transformer class, loaded from the single FP8 file against the
        upstream transformer config, its weights kept in FP8 storage and computed in `torch_dtype`
        (Diffusers' layerwise casting), so the component costs what it weighs on disk."""
        import json

        import diffusers  # type: ignore
        from huggingface_hub import hf_hub_download

        compute_dtype = torch_dtype or getattr(torch, "bfloat16", None)
        local_only = not self._may_download(spec.base_model_id)
        common: Dict[str, Any] = {"local_files_only": local_only}
        if self._cfg.cache_dir:
            common["cache_dir"] = str(self._cfg.cache_dir)
        if self._cfg.revision:
            common["revision"] = str(self._cfg.revision)
        with _hf_offline_env(local_only):
            config_path = hf_hub_download(spec.base_model_id, "transformer/config.json", **common)
            with open(config_path, "r", encoding="utf-8") as handle:
                class_name = str(json.load(handle).get("_class_name") or "")
            transformer_class = getattr(diffusers, class_name, None)
            if transformer_class is None or not hasattr(transformer_class, "from_single_file"):
                raise ValueError(
                    f"The transformer of {spec.base_model_id} ({class_name or 'unknown class'}) cannot be "
                    f"loaded from a single file by this diffusers build."
                )
            transformer = transformer_class.from_single_file(
                str(fp8_path),
                config=spec.base_model_id,
                subfolder="transformer",
                torch_dtype=compute_dtype,
                **common,
            )
        storage_dtype = getattr(torch, "float8_e4m3fn", None)
        if storage_dtype is not None and callable(getattr(transformer, "enable_layerwise_casting", None)):
            try:
                transformer.enable_layerwise_casting(storage_dtype=storage_dtype, compute_dtype=compute_dtype)
                setattr(transformer, "_abstractvision_fp8_storage", True)
            except Exception as exc:
                logger.warning("Diffusers: FP8 storage for %s not applied (%s); the transformer runs in %s",
                               spec.fp8_repo_id, exc, compute_dtype)
        try:
            return transformer.to(str(device))
        except Exception:
            return transformer

    def _resolve_gguf_transformer_path(self, spec: _DiffusersGGUFTransformerSpec) -> Path:
        if spec.gguf_path is not None:
            path = Path(spec.gguf_path).expanduser()
            if path.is_file():
                return path

        repo_id = str(spec.gguf_repo_id or "").strip()
        if repo_id:
            snapshot = resolve_hf_repo_snapshot(
                repo_id,
                revision=str(self._cfg.revision or "main").strip() or "main",
                extra_roots=self._hf_cache_roots(),
                require_weight_files=True,
            )
            if snapshot is not None:
                found = self._find_first_file(snapshot, spec.gguf_patterns)
                if found is not None:
                    return found

            if self._may_download(repo_id):
                concrete_patterns = [
                    p
                    for p in spec.gguf_patterns
                    if p.lower().endswith(".gguf")
                    and "*" not in p
                    and "?" not in p
                    and "[" not in p
                ]
                if concrete_patterns:
                    try:
                        from huggingface_hub import hf_hub_download

                        return Path(
                            hf_hub_download(
                                repo_id=repo_id,
                                filename=concrete_patterns[0],
                                repo_type="model",
                                revision=str(self._cfg.revision or "main").strip() or None,
                                cache_dir=str(self._cfg.cache_dir) if self._cfg.cache_dir else None,
                                local_files_only=False,
                            )
                        )
                    except Exception:
                        pass

        raise ValueError(
            "Diffusers GGUF transformer artifact is not available locally. "
            f"Expected {spec.gguf_patterns!r}"
            + (f" in {repo_id!r}. " if repo_id else ". ")
            + "Download the GGUF artifact first with `abstractvision download qwen-image-edit-2511-gguf --provider sdcpp`."
        )

    def _load_gguf_transformer(
        self,
        *,
        spec: _DiffusersGGUFTransformerSpec,
        gguf_path: Path,
        torch: Any,
        torch_dtype: Any,
        device: str,
    ) -> Any:
        GGUFQuantizationConfig = _lazy_import_gguf_quantization_config()
        QwenImageTransformer2DModel = _lazy_import_qwen_image_transformer_2d_model()
        q_config = GGUFQuantizationConfig(
            compute_dtype=torch_dtype or getattr(torch, "bfloat16", None)
        )

        kwargs: Dict[str, Any] = {
            "config": spec.base_model_id,
            "subfolder": "transformer",
            "quantization_config": q_config,
            "torch_dtype": torch_dtype,
            "local_files_only": not self._may_download(spec.base_model_id),
        }
        if self._cfg.cache_dir:
            kwargs["cache_dir"] = str(self._cfg.cache_dir)
        if self._cfg.revision:
            kwargs["revision"] = str(self._cfg.revision)
            kwargs["config_revision"] = str(self._cfg.revision)

        with _hf_offline_env(not self._may_download(spec.base_model_id)):
            transformer = QwenImageTransformer2DModel.from_single_file(str(gguf_path), **kwargs)

        try:
            return transformer.to(str(device))
        except Exception:
            return transformer

    def _needs_list_wrapped_i2i_image(self, pipe: Any = None) -> bool:
        model_id = self._canonical_model_id().lower()
        if model_id == "zai-org/glm-image":
            return True
        pipe_name = type(pipe).__name__ if pipe is not None else ""
        return pipe_name == "GlmImagePipeline"

    def _preferred_torch_dtype_for_kind(
        self,
        kind: str,
        device: Any,
        torch: Any,
        torch_dtype: Any,
    ) -> Any:
        if kind not in {"i2i", "inpaint"}:
            return torch_dtype
        device_name = str(device or "").strip().lower()
        if not (device_name == "mps" or device_name.startswith("mps:")):
            return torch_dtype
        gguf_spec = self._diffusers_gguf_transformer_spec()
        model_hint = (
            (gguf_spec.base_model_id if gguf_spec is not None else local_model_name(self._canonical_model_id()))
            .replace("_", "-")
            .lower()
        )
        wants_bf16 = model_hint == "zai-org/glm-image" or "qwen-image-edit" in model_hint
        if not wants_bf16:
            return torch_dtype
        # Only override when dtype selection is automatic (no explicit torch_dtype was requested).
        explicit = str(getattr(self._cfg, "torch_dtype", "") or "").strip().lower()
        if explicit and explicit not in {"auto", "default"}:
            return torch_dtype
        bf16 = getattr(torch, "bfloat16", None)
        fp16 = getattr(torch, "float16", None)
        if bf16 is None:
            return torch_dtype
        if torch_dtype is None or torch_dtype == fp16:
            return bf16
        return torch_dtype

    def _is_temporarily_disabled_task(self, task: str, *, model_id: Optional[str] = None) -> bool:
        canonical = self._canonical_model_id(model_id).lower()
        disabled = _TEMPORARILY_DISABLED_LOCAL_DIFFUSERS_TASKS.get(canonical)
        if not disabled:
            return False
        return str(task) in disabled

    def _supports_local_text_to_video(self, model_id: Optional[str] = None) -> bool:
        resolved_model_id = str(
            model_id if model_id is not None else self._cfg.model_id or ""
        ).strip()
        if not resolved_model_id:
            return False
        if self._is_temporarily_disabled_task("text_to_video", model_id=resolved_model_id):
            return False
        reg = self._registry()
        if reg is not None:
            try:
                if "text_to_video" not in reg.get(resolved_model_id).tasks:
                    return False
            except Exception:
                return False
        return (
            self._canonical_model_id(resolved_model_id).lower()
            in _SUPPORTED_LOCAL_DIFFUSERS_TEXT_TO_VIDEO_MODELS
        )

    def _supports_local_image_to_video(self, model_id: Optional[str] = None) -> bool:
        # Only the video pipelines of our own have an image-to-video path here.
        return "image_to_video" in self._own_video_tasks(model_id)

    def _supports_backend_task(self, task: str, *, model_id: Optional[str] = None) -> bool:
        if self._is_temporarily_disabled_task(task, model_id=model_id):
            return False
        video_tasks = self._own_video_tasks(model_id)
        if video_tasks:
            return task in video_tasks and self._own_pipelines_run_here()
        if task == "text_to_video":
            return self._supports_local_text_to_video(model_id=model_id)
        if task == "image_to_video":
            return self._supports_local_image_to_video(model_id=model_id)
        if task == "multi_view_image":
            return False
        return True

    def _supported_task_names(self, model_id: Optional[str] = None) -> List[str]:
        if model_id is None and self._seedvr2_source() is not None:
            # SeedVR2 from its MLX-Gen package (`seedvr2_torch`): restoration only.
            return ["image_upscale"] if self._own_pipelines_run_here() else []
        video_tasks = self._own_video_tasks(model_id)
        if video_tasks:
            # Also a folder or a mirror the registry does not list: its content names the model.
            # Where its pipeline does not run, the model is not advertised.
            return sorted(video_tasks) if self._own_pipelines_run_here() else []
        model_spec = None
        reg = self._registry()
        resolved_model_id = (
            str(model_id).strip() if model_id is not None else self._canonical_model_id()
        )
        if reg is not None and resolved_model_id:
            try:
                model_spec = reg.get(resolved_model_id)
            except Exception:
                model_spec = None
        if model_spec is None:
            return ["image_to_image", "text_to_image"]
        return sorted(
            str(task_name)
            for task_name in model_spec.tasks.keys()
            if self._registry_task_supports_diffusers(model_spec.tasks.get(str(task_name)))
            and self._supports_backend_task(str(task_name), model_id=resolved_model_id)
        )

    def _registry_task_supports_diffusers(self, task_spec: Any) -> bool:
        requires = getattr(task_spec, "requires", None)
        if not isinstance(requires, dict):
            return True
        # The task's own backend, then each of `alternatives`: any of them may serve the task.
        named = [requires, *(requires.get("alternatives") or ())]
        backends = [
            str(entry.get("backend") or "").strip().lower().replace("_", "-")
            for entry in named
            if isinstance(entry, dict)
        ]
        if not backends[0]:
            return True
        return any(
            backend in {"diffusers", "hf-diffusers", "huggingface-diffusers"}
            for backend in backends
        )

    def _preload_pipeline_kind(self) -> str:
        tasks = set(self._supported_task_names())
        if not tasks:
            raise CapabilityNotSupportedError(
                "This model is temporarily disabled in the local Diffusers backend pending runtime-quality investigation."
            )
        if "text_to_image" in tasks:
            return "t2i"
        if "text_to_video" in tasks:
            return "t2v"
        if "image_to_image" in tasks:
            return "i2i"
        return "t2i"

    def _warmup_generation_request(self, memory_mode: str) -> ImageGenerationRequest:
        side = _OWN_PIPELINE_WARMUP_SIDE if self._own_pipeline_class() is not None else None
        return ImageGenerationRequest(
            memory_mode=memory_mode,
            prompt="abstractvision preload warmup",
            steps=1,
            seed=0,
            width=side,
            height=side,
        )

    def _warmup_video_generation_request(self, memory_mode: str) -> VideoGenerationRequest:
        return VideoGenerationRequest(
            memory_mode=memory_mode,
            prompt="abstractvision preload warmup",
            steps=1,
            num_frames=9,
            fps=8,
            seed=0,
        )

    def _warmup_edit_request(self, memory_mode: str) -> ImageEditRequest:
        Image = _lazy_import_pil()
        img = Image.new("RGB", (256, 256), color=(180, 180, 180))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return ImageEditRequest(
            memory_mode=memory_mode,
            prompt="abstractvision preload warmup",
            image=buf.getvalue(),
            # Some edit pipelines can return NaNs/all-black images at extremely low step counts.
            # Keep this small, but not minimal, so warmup is reliable.
            steps=2,
            seed=0,
            guidance_scale=1.0,
        )

    def _normalize_int_param(
        self,
        value: Optional[int],
        spec: Optional[Dict[str, Any]],
    ) -> Optional[int]:
        if not isinstance(spec, dict):
            return value
        out = int(value) if value is not None else None
        if out is None and spec.get("default") is not None:
            try:
                out = int(spec.get("default"))
            except Exception:
                out = None
        if spec.get("const") is not None:
            try:
                out = int(spec.get("const"))
            except Exception:
                pass
        if out is not None and spec.get("min") is not None:
            try:
                out = max(out, int(spec.get("min")))
            except Exception:
                pass
        if out is not None and spec.get("multiple_of") is not None:
            out = _round_up_to_multiple(out, spec.get("multiple_of"))
        return out

    def _normalize_float_param(
        self,
        value: Optional[float],
        spec: Optional[Dict[str, Any]],
    ) -> Optional[float]:
        if not isinstance(spec, dict):
            return value
        out = float(value) if value is not None else None
        if out is None and spec.get("default") is not None:
            try:
                out = float(spec.get("default"))
            except Exception:
                out = None
        if spec.get("const") is not None:
            try:
                out = float(spec.get("const"))
            except Exception:
                pass
        if out is not None and spec.get("min") is not None:
            try:
                out = max(out, float(spec.get("min")))
            except Exception:
                pass
        return out

    def _normalize_required_image_dimensions(
        self,
        *,
        width_value: Optional[int],
        height_value: Optional[int],
        params: Dict[str, Any],
        input_image_size: Optional[Tuple[int, int]] = None,
    ) -> Tuple[Optional[int], Optional[int]]:
        width_spec = params.get("width")
        height_spec = params.get("height")

        width = self._normalize_int_param(width_value, width_spec)
        height = self._normalize_int_param(height_value, height_spec)

        width_required = isinstance(width_spec, dict) and bool(width_spec.get("required"))
        height_required = isinstance(height_spec, dict) and bool(height_spec.get("required"))
        width_auto = isinstance(width_spec, dict) and bool(
            width_spec.get("auto_derived_from_input")
        )
        height_auto = isinstance(height_spec, dict) and bool(
            height_spec.get("auto_derived_from_input")
        )

        if input_image_size is not None:
            image_width, image_height = input_image_size
            if width is None and (width_required or width_auto):
                width = self._normalize_int_param(int(image_width), width_spec)
            if height is None and (height_required or height_auto):
                height = self._normalize_int_param(int(image_height), height_spec)

        if width is None and width_required:
            width = self._normalize_int_param(_DEFAULT_REQUIRED_IMAGE_DIMENSION, width_spec)
        if height is None and height_required:
            height = self._normalize_int_param(_DEFAULT_REQUIRED_IMAGE_DIMENSION, height_spec)
        return width, height

    def normalize_image_generation_request(
        self,
        request: ImageGenerationRequest,
    ) -> ImageGenerationRequest:
        if request.control_image is not None:
            raise CapabilityNotSupportedError(
                "Diffusers backend does not support structured control images for text-to-image.",
                field="control_image",
                supported=(),
            )
        self._refuse_what_the_own_pipeline_lacks(request, task="text_to_image")
        spec = self._task_spec("text_to_image")
        if spec is None:
            return request
        params = spec.params if isinstance(spec.params, dict) else {}
        negative_prompt = request.negative_prompt
        negative_spec = params.get("negative_prompt")
        if isinstance(negative_spec, dict) and negative_spec.get("supported") is False:
            negative_prompt = None
        width, height = self._normalize_required_image_dimensions(
            width_value=request.width,
            height_value=request.height,
            params=params,
        )
        adapter_defaults = recommended_lora_request_overrides(
            request.lora_adapters,
            extra=request.extra,
            task="text_to_image",
            model=self._cfg.model_id,
        )
        return replace(
            request,
            negative_prompt=negative_prompt,
            width=width,
            height=height,
            steps=self._normalize_int_param(
                request.steps if request.steps is not None else adapter_defaults.get("steps"),
                params.get("steps"),
            ),
            guidance_scale=self._normalize_float_param(
                (
                    request.guidance_scale
                    if request.guidance_scale is not None
                    else adapter_defaults.get("guidance_scale")
                ),
                params.get("guidance_scale"),
            ),
        )

    def normalize_image_edit_request(
        self,
        request: ImageEditRequest,
    ) -> ImageEditRequest:
        self._refuse_what_the_own_pipeline_lacks(request, task="image_to_image")
        own_pipeline = self._own_pipeline_class() is not None
        extra = dict(request.extra or {})
        width_value = extra.get("width")
        height_value = extra.get("height")
        if own_pipeline:
            # A pipeline of our own sizes an edit itself: the size is checked, never rounded.
            self._check_own_pipeline_edit_size(request, width_value, height_value)
        spec = self._task_spec("image_to_image")
        if spec is None:
            return request
        params = spec.params if isinstance(spec.params, dict) else {}
        negative_prompt = request.negative_prompt
        negative_spec = params.get("negative_prompt")
        if isinstance(negative_spec, dict) and negative_spec.get("supported") is False:
            negative_prompt = None

        if own_pipeline:
            width = int(width_value) if width_value is not None else None
            height = int(height_value) if height_value is not None else None
        else:
            input_image_size: Optional[Tuple[int, int]] = None
            if width_value is None or height_value is None:
                try:
                    input_image_size = self._pil_from_bytes(request.image).size
                except Exception:
                    input_image_size = None

            width, height = self._normalize_required_image_dimensions(
                width_value=int(width_value) if width_value is not None else None,
                height_value=int(height_value) if height_value is not None else None,
                params=params,
                input_image_size=input_image_size,
            )
        if width is not None:
            extra["width"] = width
        if height is not None:
            extra["height"] = height
        adapter_defaults = recommended_lora_request_overrides(
            request.lora_adapters,
            extra=request.extra,
            task="image_to_image",
            model=self._cfg.model_id,
        )
        return replace(
            request,
            negative_prompt=negative_prompt,
            steps=self._normalize_int_param(
                request.steps if request.steps is not None else adapter_defaults.get("steps"),
                params.get("steps"),
            ),
            guidance_scale=self._normalize_float_param(
                (
                    request.guidance_scale
                    if request.guidance_scale is not None
                    else adapter_defaults.get("guidance_scale")
                ),
                params.get("guidance_scale"),
            ),
            extra=extra,
        )

    def normalize_video_generation_request(
        self,
        request: VideoGenerationRequest,
    ) -> VideoGenerationRequest:
        if self._runs_minimax_h3():
            # Checked, never rewritten: what is unset keeps the schedule's own default.
            self._check_minimax_h3_request(request, task="text_to_video")
            return request
        if self._wan_kind() is not None:
            return self._normalize_wan_request(request, task="text_to_video")
        spec = self._task_spec("text_to_video")
        if spec is None:
            return request
        params = spec.params if isinstance(spec.params, dict) else {}
        negative_prompt = request.negative_prompt
        negative_spec = params.get("negative_prompt")
        if isinstance(negative_spec, dict) and negative_spec.get("supported") is False:
            negative_prompt = None
        adapter_defaults = recommended_lora_request_overrides(
            request.lora_adapters,
            extra=request.extra,
            task="text_to_video",
            model=self._cfg.model_id,
        )
        return replace(
            request,
            negative_prompt=negative_prompt,
            width=self._normalize_int_param(request.width, params.get("width")),
            height=self._normalize_int_param(request.height, params.get("height")),
            fps=self._normalize_int_param(request.fps, params.get("fps")),
            num_frames=self._normalize_int_param(request.num_frames, params.get("num_frames")),
            steps=self._normalize_int_param(
                request.steps if request.steps is not None else adapter_defaults.get("steps"),
                params.get("steps"),
            ),
            guidance_scale=self._normalize_float_param(
                (
                    request.guidance_scale
                    if request.guidance_scale is not None
                    else adapter_defaults.get("guidance_scale")
                ),
                params.get("guidance_scale"),
            ),
        )

    def normalize_image_to_video_request(
        self,
        request: ImageToVideoRequest,
    ) -> ImageToVideoRequest:
        if self._runs_minimax_h3():
            self._check_minimax_h3_request(request, task="image_to_video")
            return request
        if self._wan_kind() is not None:
            return self._normalize_wan_request(request, task="image_to_video")
        spec = self._task_spec("image_to_video")
        if spec is None:
            return request
        params = spec.params if isinstance(spec.params, dict) else {}
        negative_prompt = request.negative_prompt
        negative_spec = params.get("negative_prompt")
        if isinstance(negative_spec, dict) and negative_spec.get("supported") is False:
            negative_prompt = None
        adapter_defaults = recommended_lora_request_overrides(
            request.lora_adapters,
            extra=request.extra,
            task="image_to_video",
            model=self._cfg.model_id,
        )
        return replace(
            request,
            negative_prompt=negative_prompt,
            width=self._normalize_int_param(request.width, params.get("width")),
            height=self._normalize_int_param(request.height, params.get("height")),
            fps=self._normalize_int_param(request.fps, params.get("fps")),
            num_frames=self._normalize_int_param(request.num_frames, params.get("num_frames")),
            steps=self._normalize_int_param(
                request.steps if request.steps is not None else adapter_defaults.get("steps"),
                params.get("steps"),
            ),
            guidance_scale=self._normalize_float_param(
                (
                    request.guidance_scale
                    if request.guidance_scale is not None
                    else adapter_defaults.get("guidance_scale")
                ),
                params.get("guidance_scale"),
            ),
        )

    def _apply_loras(
        self,
        *,
        kind: str,
        pipe: Any,
        request_lora_adapters: Any = None,
        extra: Any,
    ) -> Tuple[Optional[str], List[Dict[str, Any]]]:
        adapters = resolve_request_lora_adapters(request_lora_adapters, extra=extra)
        loras = serialize_lora_adapters(adapters)
        new_sig = lora_adapter_signature(adapters)
        cur_sig = self._fused_lora_signature.get(kind)
        if new_sig == cur_sig:
            return cur_sig, loras

        # Always clear previous adapters before applying a new set.
        if hasattr(pipe, "unfuse_lora"):
            try:
                pipe.unfuse_lora()
            except Exception:
                pass
        if hasattr(pipe, "unload_lora_weights"):
            try:
                pipe.unload_lora_weights()
            except Exception:
                pass

        if not loras:
            self._fused_lora_signature[kind] = None
            return None, []

        adapter_names: List[str] = []
        adapter_scales: List[float] = []

        with _hf_offline_env(not bool(self._cfg.allow_download)):
            for adapter_spec, spec in zip(adapters, loras):
                adapter_name = resolved_adapter_name(adapter_spec)
                adapter_names.append(adapter_name)
                adapter_scales.append(float(spec.get("scale") or 1.0))

                kwargs: Dict[str, Any] = {}
                if spec.get("weight_name"):
                    kwargs["weight_name"] = spec["weight_name"]
                if spec.get("subfolder"):
                    kwargs["subfolder"] = spec["subfolder"]
                kwargs["local_files_only"] = not self._may_download(str(spec["source"]))
                if self._cfg.cache_dir:
                    kwargs["cache_dir"] = str(self._cfg.cache_dir)

                load_fn = getattr(pipe, "load_lora_weights", None)
                if not callable(load_fn):
                    raise ValueError(
                        "This diffusers pipeline does not support LoRA adapters (missing load_lora_weights)."
                    )
                load_fn(spec["source"], adapter_name=adapter_name, **kwargs)

            if hasattr(pipe, "set_adapters"):
                try:
                    pipe.set_adapters(adapter_names, adapter_weights=adapter_scales)
                except Exception:
                    pass

            # Fused into the weights, then the adapter modules dropped: the steps pay nothing
            # for the adapter. Not under CPU offload: there the weights the forward uses are
            # the copies accelerate's hooks keep and bring to the card, and a fuse writes to
            # the module's placeholder, which nothing reads (measured: an adapter on a streamed
            # 16-bit transformer changed the image by nothing). The adapter modules stay
            # attached and active there (`set_adapters` above), under the same hooks.
            if _pipe_cpu_offload_mode(pipe):
                self._fused_lora_signature[kind] = new_sig
                return new_sig, loras

            if hasattr(pipe, "fuse_lora"):
                try:
                    pipe.fuse_lora()
                except Exception:
                    pass

            if hasattr(pipe, "unload_lora_weights"):
                try:
                    pipe.unload_lora_weights()
                except Exception:
                    pass

        self._fused_lora_signature[kind] = new_sig
        return new_sig, loras

    def _maybe_apply_rapid_aio_transformer(
        self, *, pipe: Any, extra: Any, torch_dtype: Any
    ) -> Optional[str]:
        """Optionally swap the pipeline's transformer with a Rapid-AIO distilled transformer.

        This is primarily useful for Qwen Image Edit pipelines (very fast 4-step inference), but we keep it
        generic: if a pipeline has a `.transformer` module and diffusers provides a compatible transformer
        class, we can hot-swap it.

        Downloads are disabled by default; set allow_download=True only when this override should be fetched online.
        """

        if not isinstance(extra, dict) or not extra:
            return None

        repo = None
        if extra.get("rapid_aio_repo"):
            repo = str(extra.get("rapid_aio_repo") or "").strip()
        elif extra.get("rapid_aio") is True:
            repo = "linoyts/Qwen-Image-Edit-Rapid-AIO"
        elif isinstance(extra.get("rapid_aio"), str) and str(extra.get("rapid_aio")).strip():
            repo = str(extra.get("rapid_aio")).strip()
        if not repo:
            return None

        subfolder = str(extra.get("rapid_aio_subfolder") or "transformer").strip() or "transformer"
        key = f"{repo}|{subfolder}|{torch_dtype}"
        if key == self._rapid_transformer_key and self._rapid_transformer is not None:
            tr = self._rapid_transformer
        else:
            QwenImageTransformer2DModel = _lazy_import_qwen_image_transformer_2d_model()
            kwargs: Dict[str, Any] = {
                "subfolder": subfolder,
                "local_files_only": not self._may_download(repo),
            }
            if self._cfg.cache_dir:
                kwargs["cache_dir"] = str(self._cfg.cache_dir)
            with _hf_offline_env(not self._may_download(repo)):
                tr = QwenImageTransformer2DModel.from_pretrained(
                    repo, torch_dtype=torch_dtype, **kwargs
                )
            torch = _lazy_import_torch()
            device = self._effective_device(torch)
            try:
                tr = tr.to(device=str(device), dtype=torch_dtype)
            except Exception:
                try:
                    tr = tr.to(dtype=torch_dtype)
                    tr = tr.to(str(device))
                except Exception:
                    pass

            self._rapid_transformer_key = key
            self._rapid_transformer = tr

        if hasattr(pipe, "register_modules"):
            try:
                pipe.register_modules(transformer=tr)
            except Exception:
                setattr(pipe, "transformer", tr)
        else:
            setattr(pipe, "transformer", tr)

        _maybe_cast_pipe_modules_to_dtype(pipe, dtype=torch_dtype)
        return repo

    def get_capabilities(self) -> VisionBackendCapabilities:
        supported_tasks = self._supported_task_names()
        task_spec = (
            self._task_spec("image_to_image") if "image_to_image" in set(supported_tasks) else None
        )
        supports_mask: Optional[bool] = None
        if task_spec is not None:
            params = task_spec.params if isinstance(task_spec.params, dict) else {}
            if "mask" in params:
                mask_meta = params.get("mask")
                if isinstance(mask_meta, dict):
                    supports_mask = False if mask_meta.get("supported") is False else True
                else:
                    supports_mask = True
            else:
                supports_mask = False
        minimax_h3 = self._runs_minimax_h3()
        own_video = minimax_h3 or self._wan_kind() is not None
        return VisionBackendCapabilities(
            supported_tasks=supported_tasks,
            supports_mask=supports_mask,
            supports_control_image=False,
            memory_modes=self.supported_memory_modes(),
            # cancel_event is checked before a run starts; a pipeline of our own also checks it
            # at every step and stops there.
            cancellation=(
                "step" if own_video or self._own_pipeline_class() is not None else "start"
            ),
            # MiniMax-H3 generates a soundtrack, Wan 2.2 a silent clip.
            generates_audio=minimax_h3 if own_video else None,
        )

    def supported_memory_modes(self, task: Optional[str] = None) -> Tuple[str, ...]:
        """"low"/"lowest" are model/sequential CPU offload, which this backend runs on CUDA only.

        An explicit device decides. With "auto", macOS has no CUDA (no torch needed); elsewhere
        torch answers, imported here once (the host where it matters, which runs on torch). A
        pipeline of our own without sequential offload lists no "lowest". MiniMax-H3 and Wan 2.2
        list the modes of their own video pipelines (`MEMORY_MODES`), which place the transformer
        blocks over the devices themselves and take the mode when they are built.
        """
        _ = task
        video_pipeline = self._own_video_pipeline_class()
        if video_pipeline is not None:
            return tuple(video_pipeline.MEMORY_MODES)
        if self._device_is_auto() and self._resolved_device is None:
            if sys.platform == "darwin":
                return (MEMORY_MODE_DEFAULT,)
            try:
                self._effective_device(_lazy_import_torch())
            except OptionalDependencyMissingError:
                return (MEMORY_MODE_DEFAULT,)  # without torch this backend runs nothing
        if str(self._effective_device(None)).strip().lower().startswith("cuda"):
            pipeline_class = self._own_pipeline_class()
            if pipeline_class is not None and not pipeline_class.supports_sequential_offload:
                return (MEMORY_MODE_DEFAULT, MEMORY_MODE_LOW)
            return MEMORY_MODES
        return (MEMORY_MODE_DEFAULT,)

    def supported_request_options(self, task: Optional[str] = None) -> FrozenSet[str]:
        # A pipeline of our own that conditions on several images takes them as reference_images.
        if task == "image_to_image":
            pipeline_class = self._own_pipeline_class()
            if pipeline_class is not None:
                # A pipeline on an MLX-Gen image package lists the edit options it applies
                # (Z-Image: `image_strength`, its latent image-to-image).
                options = set(getattr(pipeline_class, "edit_request_options", ()))
                if int(getattr(pipeline_class, "reference_image_limit", 1)) > 1:
                    options.add("reference_images")
                if options:
                    return frozenset(options)
        if task in _VIDEO_TASKS:
            # MiniMax-H3 generates a soundtrack with its clips; Wan 2.2 takes the request that
            # asks for none.
            if self._runs_minimax_h3():
                return _MINIMAX_H3_REQUEST_OPTIONS
            if self._wan_kind() is not None:
                return _WAN_REQUEST_OPTIONS
        return frozenset()

    def _drop_pipeline_locked(self, kind: str) -> None:
        # Offload is fixed when a pipeline loads; a request that needs more offload than the
        # loaded pipeline has reloads it (the same release steps as unload, for one kind, and for
        # every other kind the same object serves).
        pipe = self._pipelines.pop(kind, None)
        kinds = [kind] + [other for other, held in self._pipelines.items() if pipe is not None and held is pipe]
        for each in kinds:
            self._pipelines.pop(each, None)
            self._call_params.pop(each, None)
            self._warmed_pipeline_ids.pop(each, None)
            self._fused_lora_signature.pop(each, None)
        if pipe is not None:
            _release_pipeline_adapters(pipe)
            pipe = None
        try:
            import gc

            gc.collect()
        except Exception:
            pass
        _return_freed_host_memory()
        try:
            cuda = getattr(_lazy_import_torch(), "cuda", None)
            if cuda is not None and callable(getattr(cuda, "is_available", None)) and cuda.is_available():
                cuda.empty_cache()
        except Exception:
            pass

    def _is_hf_model_cached(self, model_id: str) -> bool:
        model_id = str(model_id or "").strip()
        if not model_id or "/" not in model_id:
            return False
        return bool(
            cached_hf_model_sources(
                model_id,
                extra_roots=self._hf_cache_roots(),
                required_files=_DIFFUSERS_CACHE_REQUIRED_FILES,
                require_weight_files=True,
            )
        )

    def _discover_cached_hf_diffusers_models(self) -> List[str]:
        out: List[str] = []
        seen: set[str] = set()
        for cache_root in self._hf_cache_roots():
            try:
                candidates = list(cache_root.glob("models--*"))
            except Exception:
                continue
            for folder in candidates:
                name = folder.name
                if not name.startswith("models--"):
                    continue
                model_id = name[len("models--") :].replace("--", "/")
                if "/" not in model_id or model_id in seen:
                    continue
                snap = resolve_hf_repo_snapshot(
                    model_id,
                    extra_roots=[cache_root],
                    required_files=_DIFFUSERS_CACHE_REQUIRED_FILES,
                    require_weight_files=True,
                )
                if snap is None:
                    continue
                seen.add(model_id)
                out.append(model_id)
        return sorted(out)

    def _discover_local_diffusers_models(self) -> List[str]:
        out: List[str] = []
        seen: set[str] = set()
        for root in self._local_diffusers_roots():
            try:
                folders = [model_index.parent for model_index in root.rglob("model_index.json")]
                # A FLUX.3 snapshot has no model_index.json: its transformer's config says what it is,
                # and it is listed once it holds every file it needs.
                folders += [
                    config.parent.parent
                    for config in root.rglob("transformer/config.json")
                    if is_flux3_snapshot(config.parent.parent)
                    and not flux3_snapshot_missing_files(config.parent.parent)
                ]
                # A MiniMax-H3 folder is listed the same way, whether or not it carries an index.
                folders += [
                    config.parent.parent
                    for config in root.rglob("transformer/config.json")
                    if is_minimax_h3_snapshot(config.parent.parent)
                    and not minimax_h3_snapshot_missing_files(config.parent.parent)
                ]
            except Exception:
                continue
            for folder in folders:
                name = folder.name
                model_id = name.replace("__", "/") if "__" in name else str(folder)
                if not model_id or model_id in seen:
                    continue
                seen.add(model_id)
                out.append(model_id)
        return sorted(out)

    def list_provider_models(self, *, task: Optional[str] = None) -> List[ProviderModelInfo]:
        """Return locally cached Diffusers/Hugging Face image models.

        Catalog discovery is intentionally non-mutating: it reports cached models
        and the configured model when downloads are explicitly allowed, but it
        never downloads or switches the active pipeline.
        """

        task_s = str(task or "").strip()
        out: List[ProviderModelInfo] = []
        seen: set[str] = set()

        def add_model(
            model_id: str,
            *,
            tasks: List[str],
            cached: bool,
            raw_extra: Optional[Dict[str, Any]] = None,
        ) -> None:
            mid = str(model_id or "").strip()
            if not mid or mid in seen:
                return
            if task_s and task_s not in tasks:
                return
            seen.add(mid)
            raw: Dict[str, Any] = {
                "id": mid,
                "provider": "huggingface",
                "backend": "diffusers",
                "model": f"diffusers/{mid}",
                "routed_model": f"diffusers/{mid}",
                "local_cached": bool(cached),
            }
            if raw_extra:
                raw.update(raw_extra)
            out.append(
                ProviderModelInfo(
                    id=mid,
                    object="model",
                    owned_by=str(raw.get("provider") or "huggingface"),
                    capabilities=tuple(tasks),
                    raw=raw,
                )
            )

        def task_specs_for_model(model_id: str, tasks: Sequence[str]) -> Dict[str, Dict[str, Any]]:
            try:
                spec = VisionModelCapabilitiesRegistry().get(str(model_id))
            except Exception:
                return {}
            allowed = {str(task_name) for task_name in tasks}
            return {
                str(task_name): {
                    "inputs": list(task_spec.inputs),
                    "outputs": list(task_spec.outputs),
                    "params": dict(task_spec.params),
                    "requires": (
                        dict(task_spec.requires) if isinstance(task_spec.requires, dict) else None
                    ),
                }
                for task_name, task_spec in spec.tasks.items()
                if str(task_name) in allowed
            }

        try:
            from ..model_capabilities import VisionModelCapabilitiesRegistry

            reg = VisionModelCapabilitiesRegistry()
            for model_id in reg.list_models():
                spec = reg.get(model_id)
                tasks = self._supported_task_names(str(model_id))
                if task_s and task_s not in tasks:
                    continue
                if not tasks:
                    continue
                if not self._is_hf_model_cached(model_id):
                    continue
                add_model(
                    str(model_id),
                    tasks=tasks,
                    cached=True,
                    raw_extra={
                        "license": spec.license,
                        "notes": spec.notes,
                        "task_specs": {
                            str(task_name): {
                                "inputs": list(task_spec.inputs),
                                "outputs": list(task_spec.outputs),
                                "params": dict(task_spec.params),
                                "requires": (
                                    dict(task_spec.requires)
                                    if isinstance(task_spec.requires, dict)
                                    else None
                                ),
                            }
                            for task_name, task_spec in spec.tasks.items()
                            if str(task_name) in set(tasks)
                        },
                    },
                )
        except Exception:
            pass

        try:
            from ..model_downloads import model_presets

            for preset in model_presets(
                target="auto",
                engine="diffusers",
                include_non_8bit=True,
                include_all_targets=False,
            ):
                if str(preset.target or "").strip().lower() not in {"gguf", "fp8"}:
                    continue
                base_model_id = str(preset.upstream_repo_id or preset.repo_id).strip()
                tasks = self._supported_task_names(base_model_id)
                if task_s and task_s not in tasks:
                    continue
                if not tasks:
                    continue
                gguf_cached_in = cached_hf_model_sources(
                    str(preset.repo_id),
                    extra_roots=self._hf_cache_roots(),
                    required_files=(),
                    require_weight_files=True,
                )
                base_cached = self._is_hf_model_cached(base_model_id)
                if (not gguf_cached_in or not base_cached) and not (
                    self._may_download(str(preset.repo_id)) and self._may_download(base_model_id)
                ):
                    continue
                add_model(
                    str(preset.key),
                    tasks=tasks,
                    cached=bool(gguf_cached_in) and base_cached,
                    raw_extra={
                        "base_model_id": base_model_id,
                        "canonical_model_id": base_model_id,
                        "download_repo_id": str(preset.repo_id),
                        "engine": str(preset.engine),
                        "target": str(preset.target),
                        "quantization_bits": preset.quantization_bits,
                        "variant": str(preset.display_name),
                        "local_cached": bool(gguf_cached_in) and base_cached,
                        "gguf_local_cached": bool(gguf_cached_in),
                        "base_local_cached": base_cached,
                        "cached_in": list(gguf_cached_in),
                        "task_specs": task_specs_for_model(base_model_id, tasks),
                    },
                )
        except Exception:
            pass

        for model_id in [
            *self._discover_cached_hf_diffusers_models(),
            *self._discover_local_diffusers_models(),
        ]:
            if model_id in seen:
                continue
            tasks = self._discovered_model_tasks(str(model_id))
            if not tasks:
                continue  # a folder whose pipeline does not run here is not offered
            add_model(
                str(model_id),
                tasks=tasks,
                cached=True,
                raw_extra={
                    "discovered": True,
                    "notes": (
                        "Discovered from local Diffusers cache metadata "
                        "(model_index.json present, or a FLUX.3 or MiniMax-H3 transformer config)."
                    ),
                },
            )

        configured_model = str(self._cfg.model_id or "").strip()
        if configured_model and configured_model not in seen:
            cached = self._is_hf_model_cached(configured_model)
            if cached or self._may_download(configured_model):
                add_model(
                    configured_model,
                    tasks=[str(t) for t in self.get_capabilities().supported_tasks],
                    cached=cached,
                    raw_extra={"configured": True},
                )

        return out

    def _pipeline_common_kwargs(self, model_id: str) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {
            "local_files_only": not self._may_download(model_id),
            "use_safetensors": bool(self._cfg.use_safetensors),
        }
        if self._cfg.cache_dir:
            kwargs["cache_dir"] = str(self._cfg.cache_dir)
        if self._cfg.revision:
            kwargs["revision"] = str(self._cfg.revision)
        if self._cfg.variant:
            kwargs["variant"] = str(self._cfg.variant)
        return kwargs

    def _hf_cache_root(self) -> Path:
        if self._cfg.cache_dir:
            return Path(self._cfg.cache_dir).expanduser()
        hub_cache = os.environ.get("HF_HUB_CACHE")
        if hub_cache:
            return Path(hub_cache).expanduser()
        hf_home = os.environ.get("HF_HOME")
        if hf_home:
            return Path(hf_home).expanduser() / "hub"
        return Path.home() / ".cache" / "huggingface" / "hub"

    def _framework_candidate_roots(self) -> List[Path]:
        roots: List[Path] = []
        for candidate in [Path.cwd(), *Path(__file__).resolve().parents]:
            try:
                root = candidate.expanduser().resolve()
            except Exception:
                continue
            if root not in roots:
                roots.append(root)
            if (root / "runtime").is_dir() or (root / "untracked").is_dir():
                parent = root.parent
                if parent not in roots:
                    roots.append(parent)
        return roots[:16]

    def _hf_cache_roots(self) -> List[Path]:
        roots: List[Path] = [self._hf_cache_root()]
        for key in (
            "ABSTRACTVISION_HF_HUB_CACHE",
            "ABSTRACTCORE_VISION_HF_HUB_CACHE",
            "HF_HUB_CACHE_DIR",
        ):
            value = os.environ.get(key)
            if value:
                roots.append(Path(value).expanduser())
        for root in self._framework_candidate_roots():
            roots.append(root / "runtime" / "hf-hub")
            quarantine = root / "runtime" / "model-quarantine"
            try:
                if quarantine.is_dir():
                    roots.extend(path / "hf-hub" for path in quarantine.iterdir() if path.is_dir())
            except Exception:
                pass
        out: List[Path] = []
        seen: set[str] = set()
        for root in roots:
            try:
                resolved = root.expanduser()
            except Exception:
                continue
            key = str(resolved)
            if key in seen:
                continue
            seen.add(key)
            if resolved.is_dir():
                out.append(resolved)
        return out

    def _local_diffusers_roots(self) -> List[Path]:
        roots: List[Path] = []
        for key in (
            "ABSTRACTVISION_MODELS_DIR",
            "ABSTRACTVISION_MODEL_DIR",
            "ABSTRACTCORE_VISION_MODELS_DIR",
            "ABSTRACTCORE_VISION_MODEL_DIR",
        ):
            value = os.environ.get(key)
            if value:
                roots.append(Path(value).expanduser())
        for root in self._framework_candidate_roots():
            roots.append(root / "untracked" / "models" / "abstractvision")
            roots.append(root / "runtime" / "models" / "abstractvision")
            quarantine = root / "runtime" / "model-quarantine"
            try:
                if quarantine.is_dir():
                    roots.extend(path / "models" for path in quarantine.iterdir() if path.is_dir())
            except Exception:
                pass
        out: List[Path] = []
        seen: set[str] = set()
        for root in roots:
            key = str(root)
            if key in seen:
                continue
            seen.add(key)
            if root.is_dir():
                out.append(root)
        return out

    def _resolve_snapshot_dir(self, model_id: Optional[str] = None) -> Optional[Path]:
        model_id = str(model_id if model_id is not None else self._cfg.model_id).strip()
        if not model_id:
            return None

        p = Path(model_id).expanduser()
        if p.exists():
            return p

        if "/" not in model_id:
            return None
        return resolve_hf_repo_snapshot(
            model_id,
            revision=str(self._cfg.revision or "main").strip() or "main",
            extra_roots=self._hf_cache_roots(),
            required_files=_DIFFUSERS_CACHE_REQUIRED_FILES,
            require_weight_files=True,
        )

    def _resolve_any_snapshot_dir(self, model_id: Optional[str] = None) -> Optional[Path]:
        model_id = str(model_id if model_id is not None else self._cfg.model_id).strip()
        if not model_id or "/" not in model_id:
            return None
        return resolve_hf_repo_snapshot(
            model_id,
            revision=str(self._cfg.revision or "main").strip() or "main",
            extra_roots=self._hf_cache_roots(),
            reject_incomplete=False,
        )

    def _preflight_check_model_index(self, model_id: Optional[str] = None) -> None:
        snap = self._resolve_snapshot_dir(model_id=model_id)
        if snap is None:
            return
        idx_path = snap / "model_index.json"
        if not idx_path.is_file():
            return

        try:
            import json

            model_index = json.loads(idx_path.read_text(encoding="utf-8"))
        except Exception:
            return

        class_name = str(model_index.get("_class_name") or "").strip()
        if not class_name:
            return

        (
            _DiffusionPipeline,
            _AutoPipelineForText2Image,
            _AutoPipelineForImage2Image,
            _AutoPipelineForInpainting,
            diffusers_version,
        ) = _lazy_import_diffusers()

        import diffusers as _diffusers  # type: ignore

        if not hasattr(_diffusers, class_name):
            required = str(model_index.get("_diffusers_version") or "unknown")
            install_hint = "pip install -U 'git+https://github.com/huggingface/diffusers@main'"
            install_hint_alt = "pip install -e '.[huggingface-dev]'"
            extra = ""
            if class_name == "Flux2KleinPipeline":
                extra = (
                    " Note: this model uses a different text encoder than the released Flux2Pipeline in diffusers 0.36 "
                    "(Klein uses Qwen3; Flux2Pipeline is built around Mistral3), so a newer diffusers is required."
                )
            raise ValueError(
                f"Diffusers pipeline class {class_name!r} is required by this model, but is not available in your "
                f"installed diffusers ({diffusers_version}). "
                f"The model's model_index.json was authored for diffusers {required}. "
                "This class is not available in the latest PyPI release at the time of writing. "
                f"Install a newer diffusers (offline runtime is still supported): {install_hint}. "
                f"If you're installing AbstractVision from a repo checkout, you can also use: {install_hint_alt}.{extra}"
            )

        # Optional: sanity-check that referenced Transformers classes exist to avoid late failures.
        try:
            import transformers  # type: ignore

            missing_tf: list[str] = []
            for v in model_index.values():
                if (
                    isinstance(v, list)
                    and len(v) == 2
                    and isinstance(v[0], str)
                    and isinstance(v[1], str)
                    and v[0].strip().lower() == "transformers"
                ):
                    tf_cls = v[1].strip()
                    if tf_cls and not hasattr(transformers, tf_cls):
                        missing_tf.append(tf_cls)
            if missing_tf:
                tf_ver = getattr(transformers, "__version__", "unknown")
                raise ValueError(
                    "This model references Transformers classes that are not available in your environment "
                    f"(transformers={tf_ver}): {', '.join(sorted(set(missing_tf)))}. "
                    "Upgrade transformers to a compatible version."
                )
        except ValueError:
            raise
        except Exception:
            pass

    def _get_or_load_pipeline(self, kind: str, *, memory_mode: str) -> Any:
        # A model with a video pipeline of our own loads through `_load_own_video_pipeline`; no
        # vendor pipeline reads its folder.
        self._refuse_image_task_on_own_video_model()
        # The least CPU offload the calling request's mode needs; a pipeline loaded with less is reloaded.
        floor = _MEMORY_MODE_OFFLOAD_FLOOR[memory_mode]
        existing = self._pipelines.get(kind)
        if existing is not None:
            if _OFFLOAD_RANK[_pipe_cpu_offload_mode(existing)] >= _OFFLOAD_RANK[floor]:
                return existing
            existing = None
            self._drop_pipeline_locked(kind)

        # A pipeline of our own (its loop written here, on vendor model classes) loads below in place
        # of a vendor pipeline and is placed like one; the vendor-only steps around it are skipped.
        own_pipeline_class = self._own_pipeline_class()
        if own_pipeline_class is not None:
            self._refuse_kind_the_own_pipeline_lacks(kind)
            variant = str(getattr(self._cfg, "variant", "") or "").strip()
            if variant:
                raise CapabilityNotSupportedError(
                    f"The Diffusers backend runs {self._cfg.model_id} on its own pipeline, which loads "
                    f"the snapshot's component folders and no weight variant, got variant={variant!r}.",
                    field="variant",
                    supported=(),
                )
            own_pipeline_class.require_runtime()

        (
            DiffusionPipeline,
            AutoPipelineForText2Image,
            AutoPipelineForImage2Image,
            AutoPipelineForInpainting,
            diffusers_version,
        ) = _lazy_import_diffusers()
        torch = _lazy_import_torch()
        device = self._effective_device(torch)
        _require_device_available(torch, device)

        gguf_spec = self._diffusers_gguf_transformer_spec()
        if gguf_spec is not None and _is_mps_device(device):
            raise ValueError(
                "Diffusers GGUF is not a native Apple MPS 8-bit execution path. "
                "Diffusers currently dequantizes GGUF weights for non-CUDA linear layers, which can be slower "
                "and use similar peak memory to BF16/FP16 on MPS. Use the stable-diffusion.cpp provider instead: "
                "`abstractvision i2i --provider sdcpp --model qwen-image-edit-2511-gguf ...`."
            )
        preflight_model_id = gguf_spec.base_model_id if gguf_spec is not None else None
        if own_pipeline_class is None:
            # It checks the vendor pipeline class a model_index.json names, which no own pipeline uses.
            self._preflight_check_model_index(model_id=preflight_model_id)
        _maybe_patch_transformers_clip_position_ids()

        torch_dtype = _torch_dtype_from_str(torch, self._cfg.torch_dtype)
        if torch_dtype is None and own_pipeline_class is not None:
            torch_dtype = _own_pipeline_default_dtype(torch, device)
        if torch_dtype is None:
            torch_dtype = _default_torch_dtype_for_device(torch, device)
        torch_dtype = self._preferred_torch_dtype_for_kind(kind, device, torch, torch_dtype)
        if own_pipeline_class is not None and torch_dtype not in (torch.bfloat16, torch.float32):
            raise CapabilityNotSupportedError(
                f"The Diffusers backend runs {self._cfg.model_id} in bfloat16 or float32, "
                f"not torch_dtype={self._cfg.torch_dtype!r}.",
                field="torch_dtype",
                supported=("bfloat16", "float32"),
            )
        fp8_spec = self._diffusers_fp8_transformer_spec() if gguf_spec is None else None
        component_spec = gguf_spec or fp8_spec
        load_model_id = str(
            component_spec.base_model_id if component_spec is not None else self._cfg.model_id
        )
        may_download = self._may_download(load_model_id)
        common = self._pipeline_common_kwargs(load_model_id)
        if bool(self._cfg.low_cpu_mem_usage):
            common["low_cpu_mem_usage"] = True

        gguf_transformer = None
        if gguf_spec is not None:
            if kind not in {"t2i", "i2i", "inpaint"}:
                raise ValueError(
                    "Diffusers GGUF transformer loading is only supported for image pipelines."
                )
            gguf_path = self._resolve_gguf_transformer_path(gguf_spec)
            gguf_transformer = self._load_gguf_transformer(
                spec=gguf_spec,
                gguf_path=gguf_path,
                torch=torch,
                torch_dtype=torch_dtype,
                device=str(device),
            )
        elif fp8_spec is not None:
            if kind not in {"t2i", "i2i", "inpaint"}:
                raise ValueError("An FP8 transformer component is loaded for image pipelines only.")
            fp8_path = self._resolve_fp8_transformer_path(fp8_spec)
            # The same slot as a GGUF transformer: the pipeline is built around it, and the
            # pipeline's dtype is left alone (the component keeps its own storage).
            gguf_transformer = self._load_fp8_transformer(
                spec=fp8_spec,
                fp8_path=fp8_path,
                torch=torch,
                torch_dtype=torch_dtype,
                device=str(device),
            )

        # Auto-select checkpoint variants when appropriate (best-effort).
        # Prefer fp16 on GPU backends (CUDA/MPS) to cut memory/disk use, but never on CPU.
        #
        # Important: many repos do NOT ship an fp16 variant, so we must fall back cleanly.
        auto_variant: Optional[str] = None
        if (
            component_spec is None
            and own_pipeline_class is None
            and not str(getattr(self._cfg, "variant", "") or "").strip()
            and str(device).strip().lower() != "cpu"
        ):
            if torch_dtype == getattr(torch, "float16", object()):
                auto_variant = "fp16"

        snap: Optional[Path] = None
        if not may_download:
            snap = self._resolve_snapshot_dir(model_id=load_model_id)
            if snap is not None:
                load_model_id = str(snap)
            elif "/" in load_model_id and self._resolve_any_snapshot_dir(model_id=load_model_id) is None:
                raise self._not_cached_error(load_model_id)

        def _from_pretrained(cls: Any) -> Any:
            load_common = dict(common)
            if gguf_transformer is not None:
                load_common["transformer"] = gguf_transformer
            if auto_variant:
                common2 = dict(load_common)
                common2["variant"] = auto_variant
                try:
                    return cls.from_pretrained(load_model_id, torch_dtype=torch_dtype, **common2)
                except Exception:
                    # If the repo doesn't provide the fp16 variant (common), fall back to regular weights.
                    return cls.from_pretrained(
                        load_model_id, torch_dtype=torch_dtype, **load_common
                    )
            return cls.from_pretrained(load_model_id, torch_dtype=torch_dtype, **load_common)

        def _maybe_raise_incomplete_snapshot_error(e: Optional[Exception]) -> None:
            model_id = str(
                gguf_spec.base_model_id if gguf_spec is not None else self._cfg.model_id or ""
            ).strip()
            snap = self._resolve_any_snapshot_dir(model_id=model_id)
            if snap is None and own_pipeline_class is not None:
                # A local folder a pipeline of our own runs is checked as a cached snapshot is.
                snap = self._resolve_snapshot_dir(model_id=model_id)
            if not model_id or not snap:
                return
            if hf_snapshot_is_usable(
                snap,
                required_files=_DIFFUSERS_CACHE_REQUIRED_FILES,
                require_weight_files=True,
            ):
                return
            details: List[str] = []
            if hf_snapshot_has_incomplete_downloads(snap):
                details.append("interrupted download markers were found")
            flux3_missing = flux3_snapshot_missing_files(snap) if is_flux3_snapshot(snap) else []
            if flux3_missing:
                details.append(f"FLUX.3 files are missing ({', '.join(flux3_missing)})")
            elif not hf_snapshot_has_weight_files(snap):
                details.append("model weight files are missing")
            missing_indexed = hf_snapshot_missing_indexed_weight_files(snap)
            if missing_indexed:
                preview = ", ".join(missing_indexed[:4])
                if len(missing_indexed) > 4:
                    preview += ", ..."
                details.append(f"indexed shard files are missing ({preview})")
            detail_s = "; ".join(details) if details else "required files are missing"
            raise ValueError(
                f"Local Diffusers snapshot for {model_id!r} is incomplete: {snap} ({detail_s}). "
                "Re-run `abstractvision download` for this model, or delete the broken cache snapshot and download it again."
            ) from e

        def _maybe_raise_missing_torchvision(e: Exception) -> None:
            msg = str(e or "")
            lowered = msg.lower()
            if "torchvision" not in lowered:
                return
            if "requires the torchvision library" not in lowered:
                return
            if "not found in your environment" not in lowered:
                return
            import sys

            raise OptionalDependencyMissingError(
                "Optional dependency missing: torchvision. "
                "Some Transformers processors used by Qwen Image Edit pipelines (e.g. Qwen2VLVideoProcessor) "
                "import torchvision at runtime. "
                f"Install via: {_DIFFUSERS_RUNTIME_HINT} (or {_LOCAL_RUNTIME_HINT}); or `pip install torchvision` "
                f"(python={sys.executable})"
            ) from e

        pipe = None
        if own_pipeline_class is not None and not may_download:
            # An incomplete snapshot is named before any of its components loads.
            _maybe_raise_incomplete_snapshot_error(None)
        with _hf_offline_env(not may_download):
            if own_pipeline_class is not None:
                try:
                    pipe = own_pipeline_class.from_pretrained(
                        load_model_id,
                        torch_dtype=torch_dtype,
                        local_files_only=not may_download,
                        cache_dir=common.get("cache_dir"),
                        revision=common.get("revision"),
                    )
                except Exception as e:
                    _maybe_raise_incomplete_snapshot_error(e)
                    raise
            elif kind == "t2i":
                # Prefer AutoPipeline when available, but fall back to DiffusionPipeline for robustness.
                if AutoPipelineForText2Image is not None:
                    try:
                        pipe = _from_pretrained(AutoPipelineForText2Image)
                    except Exception as e:
                        _maybe_raise_incomplete_snapshot_error(e)
                        _maybe_raise_missing_torchvision(e)
                        pipe = None
                if pipe is None:
                    try:
                        pipe = _from_pretrained(DiffusionPipeline)
                    except Exception as e:
                        _maybe_raise_incomplete_snapshot_error(e)
                        _maybe_raise_missing_torchvision(e)
                        raise
            elif kind == "i2i":
                if AutoPipelineForImage2Image is not None:
                    try:
                        pipe = _from_pretrained(AutoPipelineForImage2Image)
                    except Exception as e:
                        _maybe_raise_incomplete_snapshot_error(e)
                        _maybe_raise_missing_torchvision(e)
                        pipe = None
                if pipe is None:
                    try:
                        pipe = _from_pretrained(DiffusionPipeline)
                    except Exception as e:
                        _maybe_raise_incomplete_snapshot_error(e)
                        _maybe_raise_missing_torchvision(e)
                        raise ValueError(
                            "Diffusers could not load an image-to-image pipeline for this model id. "
                            "Install/upgrade diffusers (and compatible transformers/torch), or use a model repo that "
                            "ships an image-to-image pipeline. "
                            f"(diffusers={diffusers_version})"
                        ) from e
            elif kind == "inpaint":
                if AutoPipelineForInpainting is None:
                    raise ValueError(
                        "Diffusers inpainting pipeline is not available in this environment. "
                        "Install/upgrade diffusers (and compatible transformers/torch). "
                        f"(diffusers={diffusers_version})"
                    )
                try:
                    pipe = _from_pretrained(AutoPipelineForInpainting)
                except Exception as e:
                    _maybe_raise_incomplete_snapshot_error(e)
                    _maybe_raise_missing_torchvision(e)
                    raise
            elif kind == "t2v":
                try:
                    pipe = _from_pretrained(DiffusionPipeline)
                except Exception as e:
                    _maybe_raise_incomplete_snapshot_error(e)
                    _maybe_raise_missing_torchvision(e)
                    raise ValueError(
                        "Diffusers could not load a text-to-video pipeline for this model id. "
                        "Install/upgrade diffusers (and compatible transformers/torch), or use a model repo that "
                        "ships a text-to-video Diffusers pipeline. "
                        f"(diffusers={diffusers_version})"
                    ) from e
            else:
                raise ValueError(f"Unknown pipeline kind: {kind!r}")

        move_dtype = None if gguf_transformer is not None else torch_dtype
        offload, offload_reason = _cuda_offload_decision(
            torch, pipe, str(device), move_dtype, str(getattr(self._cfg, "cpu_offload", "auto") or "auto")
        )
        if _OFFLOAD_RANK.get(offload, 0) < _OFFLOAD_RANK[floor]:
            if not callable(getattr(pipe, f"enable_{floor}_cpu_offload", None)):
                raise CapabilityNotSupportedError(
                    f"memory_mode needs {floor} CPU offload, which this pipeline "
                    f"({type(pipe).__name__}) does not support.",
                    field="memory_mode",
                )
            offload, offload_reason = floor, f"{floor} CPU offload requested by memory_mode"
        if offload == "sequential":
            try:
                if move_dtype is not None:
                    pipe = pipe.to(dtype=move_dtype)
                pipe.enable_sequential_cpu_offload(device=str(device))
                setattr(pipe, "_abstractvision_cpu_offload", True)
                setattr(pipe, "_abstractvision_cpu_offload_mode", "sequential")
                logger.warning(
                    "Diffusers: sequential CPU offload on %s (much less GPU memory; each step slower than "
                    "model CPU offload): %s",
                    device,
                    offload_reason,
                )
            except Exception as exc:
                if floor == "sequential":
                    raise CapabilityNotSupportedError(
                        f"memory_mode='lowest' needs sequential CPU offload, which failed: {exc}",
                        field="memory_mode",
                    ) from exc
                logger.warning("Diffusers: sequential CPU offload failed (%s); trying model CPU offload", exc)
                offload = "model" if callable(getattr(pipe, "enable_model_cpu_offload", None)) else ""
        if offload == "model":
            try:
                if move_dtype is not None:
                    pipe = pipe.to(dtype=move_dtype)
                pipe.enable_model_cpu_offload(device=str(device))
                setattr(pipe, "_abstractvision_cpu_offload", True)
                setattr(pipe, "_abstractvision_cpu_offload_mode", "model")
                logger.info("Diffusers: model CPU offload on %s: %s", device, offload_reason)
            except Exception as exc:
                if floor:
                    raise CapabilityNotSupportedError(
                        f"memory_mode needs CPU offload, which failed: {exc}",
                        field="memory_mode",
                    ) from exc
                logger.warning("Diffusers: model CPU offload failed (%s); moving the whole pipeline to %s", exc, device)
                offload = ""
        if not offload:
            pipe = _move_pipe_to_device(pipe, device=str(device), dtype=move_dtype)
        if own_pipeline_class is not None:
            # One loaded object serves every kind it runs; the vendor post-load repairs below do not apply.
            setattr(pipe, "_abstractvision_own_pipeline", True)
            for each in _OWN_PIPELINE_KINDS:
                self._set_pipeline(each, pipe)
            return pipe
        template_snapshot = snap
        if template_snapshot is None:
            candidate = Path(str(load_model_id)).expanduser()
            if candidate.exists():
                template_snapshot = candidate
            else:
                template_snapshot = self._resolve_any_snapshot_dir(
                    model_id=gguf_spec.base_model_id if gguf_spec is not None else None
                )
        _ensure_pipeline_chat_templates(
            pipe, snapshot_dir=template_snapshot, model_id=str(self._cfg.model_id or "")
        )
        _maybe_cast_pipe_modules_to_dtype(pipe, dtype=torch_dtype)
        _maybe_upcast_vae_for_mps(torch, pipe, device, allow_fp32_vae=kind not in {"t2v", "i2v"})
        if kind in {"t2v", "i2v"}:
            _maybe_enable_video_pipeline_memory_savers(pipe)
        self._set_pipeline(kind, pipe)
        return pipe

    def placement(self) -> Optional[Dict[str, Any]]:
        """Which card holds what for the loaded image pipeline of our own, without loading
        anything (`PackagedImagePipeline.placement`): None when no such pipeline is loaded."""
        for kind in ("t2i", "i2i"):
            pipe = self._pipelines.get(kind)
            if pipe is not None and callable(getattr(pipe, "placement", None)):
                try:
                    return pipe.placement()
                except Exception:
                    return None
        return None

    def _own_pipeline_class(self) -> Optional[type[Flux3TorchPipeline]]:
        """The pipeline of our own that runs the configured model, or None for a vendor pipeline.
        The snapshot is resolved first, an incomplete one included, and answers by its content (a
        mirror or a local folder of any name); a model with no folder yet is recognised by its name."""
        snapshot = self._resolve_snapshot_dir() or self._resolve_any_snapshot_dir()
        source = str(snapshot) if snapshot is not None else self._canonical_model_id()
        if source and Flux3TorchPipeline.handles(source):
            return Flux3TorchPipeline
        # FLUX.2 [klein] and Z-Image from their MLX-Gen packages (`flux2_torch`, `zimage_torch`);
        # the official Diffusers snapshots keep the vendor pipelines.
        return _packaged_image_pipeline_class(
            source, None if snapshot is not None else str(self._cfg.model_id or "").strip()
        )

    def _refuse_what_the_own_pipeline_lacks(self, request: Any, *, task: str) -> None:
        """A pipeline of our own applies an option or refuses it by name, before anything loads: LoRA
        adapters on another component than the transformer, the Rapid-AIO transformer swap (written
        for vendor pipelines), more reference images than it conditions on, and what its catalog
        entry marks unsupported (a negative prompt; a guidance scale other than 1.0, which is no
        guidance)."""
        pipeline_class = self._own_pipeline_class()
        if pipeline_class is None:
            return
        model = self._cfg.model_id
        extra = request.extra if isinstance(request.extra, dict) else {}
        for adapter in resolve_request_lora_adapters(request.lora_adapters, extra=extra):
            if adapter.target_role and adapter.target_role != "transformer":
                raise CapabilityNotSupportedError(
                    f"{model} takes LoRA adapters on its transformer only, got "
                    f"target_role={adapter.target_role!r}.",
                    field="lora_adapters",
                    supported=("transformer",),
                )
        if extra.get("rapid_aio_repo") or extra.get("rapid_aio"):
            raise CapabilityNotSupportedError(
                f"The Diffusers backend runs {model} on its own pipeline, which takes no Rapid-AIO transformer.",
                field="rapid_aio",
                supported=(),
            )
        if task == "image_to_image":
            limit = int(getattr(pipeline_class, "reference_image_limit", 1))
            references = _reference_image_values(getattr(request, "reference_images", None))
            if 1 + len(references) > limit:
                raise CapabilityNotSupportedError(
                    f"{model} conditions on up to {limit} images: the source image and up to {limit - 1} "
                    f"reference_images, got {len(references)} reference_images.",
                    field="reference_images",
                )
        spec = self._task_spec(task)
        params = spec.params if spec is not None and isinstance(spec.params, dict) else {}

        def unsupported(name: str) -> bool:
            meta = params.get(name)
            return isinstance(meta, dict) and meta.get("supported") is False

        if option_is_set(request.negative_prompt) and unsupported("negative_prompt"):
            raise CapabilityNotSupportedError(
                f"{model} takes no negative_prompt.", field="negative_prompt", supported=()
            )
        if (
            request.guidance_scale is not None
            and unsupported("guidance_scale")
            and float(request.guidance_scale) != 1.0
        ):
            raise CapabilityNotSupportedError(
                f"{model} is guidance-distilled and takes no guidance_scale (leave it unset, or 1.0), "
                f"got {request.guidance_scale!r}.",
                field="guidance_scale",
                supported=(),
            )

    def _own_pipeline_lora_files(
        self, request: Any
    ) -> Optional[Tuple[List[Any], List[Flux3LoraAdapter]]]:
        # For a pipeline of our own, the request's adapter files, found and checked before the
        # pipeline loads; None for a vendor pipeline.
        pipeline_class = self._own_pipeline_class()
        if pipeline_class is None:
            return None
        adapters = resolve_request_lora_adapters(request.lora_adapters, extra=request.extra)
        files = []
        with _hf_offline_env(not bool(self._cfg.allow_download)):
            for spec, scale in zip(adapters, lora_scales_for_backend(adapters) or []):
                path = Flux3LoraSources.resolve(
                    spec,
                    local_files_only=not self._may_download(str(spec.source)),
                    cache_dir=str(self._cfg.cache_dir) if self._cfg.cache_dir else None,
                )
                files.append(Flux3LoraAdapter(path=path, scale=scale))
        pipeline_class.check_adapters(
            files, snapshot=self._resolve_snapshot_dir() or self._resolve_any_snapshot_dir()
        )
        return adapters, files

    @staticmethod
    def _apply_own_pipeline_loras(
        pipe: Any, lora_files: Tuple[List[Any], List[Flux3LoraAdapter]]
    ) -> Tuple[Optional[str], List[Dict[str, Any]]]:
        # The pipeline remembers which set is merged: the same set again does no work, and a
        # request without adapters restores the snapshot's weights first.
        adapters, files = lora_files
        pipe.apply_adapters(files)
        return lora_adapter_signature(adapters), serialize_lora_adapters(adapters)

    def _check_own_pipeline_edit_size(self, request: ImageEditRequest, width: Any, height: Any) -> None:
        """A pipeline of our own runs an edit at the size asked for when both sides are on its grid,
        or when the size is the source's own (the source sits on a padded canvas that is cropped back
        to it after decoding). Any other size is refused by the side that is off the grid."""
        grid = Flux3Defaults.TOKEN_PIXELS
        off_grid = [
            (name, int(value))
            for name, value in (("width", width), ("height", height))
            if value is not None and (int(value) < grid or int(value) % grid)
        ]
        if not off_grid:
            return
        references = _reference_image_values(getattr(request, "reference_images", None))
        if width is not None and height is not None and not references:
            try:
                box = Flux3References.prepare([self._pil_from_bytes(request.image)])[0].crop_box
            except Exception:
                box = None
            if box is not None and (int(width), int(height)) == (box[2] - box[0], box[3] - box[1]):
                return
        name, value = off_grid[0]
        raise CapabilityNotSupportedError(
            f"{self._cfg.model_id} edits at the source image's own size or at a size whose sides are "
            f"multiples of {grid} pixels, got {name}={value}.",
            field=name,
        )

    def _refuse_kind_the_own_pipeline_lacks(self, kind: str) -> None:
        if kind in _OWN_PIPELINE_KINDS:
            return
        if kind == "inpaint":
            raise CapabilityNotSupportedError(
                f"The Diffusers backend runs {self._cfg.model_id} on its own pipeline, which takes no "
                "mask: masked edits are not supported for this model.",
                field="mask",
                supported=(),
            )
        raise CapabilityNotSupportedError(
            f"The Diffusers backend runs {self._cfg.model_id} for text_to_image and image_to_image only."
        )

    # Video models that run on a pipeline of our own: MiniMax-H3 (`MiniMaxH3TorchPipeline`, a clip
    # with a soundtrack) and Wan 2.2 (`WanTorchPipeline`, a silent clip). Both are driven through
    # `generate`, place their weights over the devices themselves and are released by `unload`.

    def _runs_minimax_h3(self, model_id: str | None = None) -> bool:
        """Whether a model (the configured one when None) is MiniMax-H3, which runs on
        `MiniMaxH3TorchPipeline` in place of a vendor pipeline. A local folder answers by its
        content, the released snapshot or a package under any name; a name the catalog lists
        (a repository, an alias, a schedule name) by the pipeline's own list of names; any other
        repository id (a mirror) by its cached snapshot, a partial one included."""
        raw = str(model_id if model_id is not None else self._cfg.model_id or "").strip()
        if not raw:
            return False
        if MiniMaxH3TorchPipeline.handles(raw):
            return True
        if "/" not in raw or Path(raw).expanduser().exists():
            return False
        reg = self._registry()
        if reg is not None:
            try:
                return MiniMaxH3TorchPipeline.handles(str(reg.get(raw).model_id))
            except Exception:
                pass  # not a catalog name: its snapshot answers
        snapshot = self._resolve_snapshot_dir(raw) or self._resolve_any_snapshot_dir(raw)
        return snapshot is not None and MiniMaxH3TorchPipeline.handles(str(snapshot))

    def _wan_kind(self, model_id: str | None = None) -> WanKind | None:
        """Which Wan 2.2 model a model (the configured one when None) is, or None for any other:
        TI2V-5B, T2V-A14B or I2V-A14B, which run on `WanTorchPipeline`. A local folder answers by
        its `model_index.json`, an official snapshot or a package under any name; a name the
        pipeline or the catalog lists by that name (a catalog entry by the repositories it
        downloads); any other repository id (a mirror) by its cached snapshot."""
        raw = str(model_id if model_id is not None else self._cfg.model_id or "").strip()
        if not raw:
            return None
        folder = Path(raw).expanduser()
        if folder.is_dir():
            return wan_kind_of(folder)
        named = WAN_MODEL_NAMES.get(raw.lower())
        if named:
            return WAN_KINDS[named]
        reg = self._registry()
        if reg is not None:
            try:
                downloads = reg.get(raw).downloads
            except Exception:
                downloads = None  # not a catalog name: its snapshot answers
            if downloads is not None:
                for download in downloads:
                    named = WAN_MODEL_NAMES.get(str(download.repo_id).lower())
                    if named:
                        return WAN_KINDS[named]
                return None
        if "/" not in raw or folder.exists():
            return None
        snapshot = self._resolve_snapshot_dir(raw) or self._resolve_any_snapshot_dir(raw)
        return wan_kind_of(snapshot) if snapshot is not None else None

    def _own_video_tasks(self, model_id: str | None = None) -> tuple[str, ...]:
        """The video tasks a model's own pipeline serves; empty for a model that runs on none of
        them. MiniMax-H3 and Wan 2.2 TI2V-5B serve both, T2V-A14B text-to-video only and I2V-A14B
        image-to-video only."""
        if self._runs_minimax_h3(model_id):
            return _VIDEO_TASKS
        kind = self._wan_kind(model_id)
        if kind is None:
            return ()
        if kind.image == "never":
            return ("text_to_video",)
        if kind.image == "required":
            return ("image_to_video",)
        return _VIDEO_TASKS

    def _own_pipelines_run_here(self) -> bool:
        """Whether the pipelines of AbstractVision's own that run on NVIDIA cards (MiniMax-H3, Wan 2.2,
        SeedVR2 and the image packages) run with this configuration on this host. A device named
        `cpu` runs them on the processor; otherwise the host needs an NVIDIA card, as the catalog
        counts it (`local_model_profile`), so that a listing never offers what a request refuses."""
        configured = str(getattr(self._cfg, "device", "") or "").strip().lower()
        if configured == "cpu" or configured.startswith("cpu:"):
            return True
        from ..model_downloads import local_model_profile

        return local_model_profile() == "cuda"

    def _discovered_model_tasks(self, model_id: str) -> List[str]:
        """What a cached or local folder is listed for, by its content: MiniMax-H3 and Wan 2.2
        generate video and an MLX-Gen image package serves its family's tasks, both only where
        their pipelines run here; any other snapshot the vendor pipelines' image tasks."""
        video = sorted(self._own_video_tasks(model_id))
        if video:
            return video if self._own_pipelines_run_here() else []
        from .image_packages import package_family

        folder = Path(model_id).expanduser()
        snapshot = (
            folder
            if folder.is_dir()
            else self._resolve_snapshot_dir(model_id) or self._resolve_any_snapshot_dir(model_id)
        )
        family = package_family(snapshot) if snapshot is not None else None
        if family is None:
            return ["image_to_image", "text_to_image"]
        if not self._own_pipelines_run_here():
            return []
        return list(_PACKAGE_FAMILY_TASKS.get(family, ("image_to_image", "text_to_image")))

    def _own_video_label(self) -> str:
        """How messages name the configured model's family: `MiniMax-H3`, or the Wan model's key."""
        if self._runs_minimax_h3():
            return "MiniMax-H3"
        kind = self._wan_kind()
        return kind.key if kind is not None else ""

    def _own_video_pipeline_class(self) -> Any:
        if self._runs_minimax_h3():
            return MiniMaxH3TorchPipeline
        return WanTorchPipeline if self._wan_kind() is not None else None

    def _refuse_image_task_on_own_video_model(self) -> None:
        tasks = self._own_video_tasks()
        if tasks:
            raise CapabilityNotSupportedError(
                f"The Diffusers backend runs {self._cfg.model_id} ({self._own_video_label()}) for "
                f"{' and '.join(sorted(tasks, reverse=True))} only."
            )

    def _refuse_video_task_the_model_lacks(self, task: str) -> None:
        """T2V-A14B generates from text alone and I2V-A14B animates a first frame: the other task
        is refused by name before anything loads."""
        tasks = self._own_video_tasks()
        if not tasks or task in tasks:
            return
        label = self._own_video_label()
        if task == "image_to_video":
            reason = "generates from text alone and takes no first frame"
            other = "wan2.2-ti2v-5b or wan2.2-i2v-a14b"
        else:
            reason = "animates a first frame and needs an image"
            other = "wan2.2-ti2v-5b or wan2.2-t2v-a14b"
        raise CapabilityNotSupportedError(
            f"{self._cfg.model_id} ({label}) {reason}: it runs {tasks[0]} only, not {task}. "
            f"Use {other} for {task}.",
            field="image",
        )

    # Where the weights of an own video pipeline come from.

    def _own_video_catalog_repositories(self, name: str) -> list[str]:
        """The repositories the catalog lists for the model `name` on this backend, in its order."""
        reg = self._registry()
        if reg is None:
            return []
        try:
            downloads = reg.get(name).downloads
        except Exception:
            return []
        repos: list[str] = []
        for download in downloads:
            repo = str(download.repo_id)
            if str(download.engine).strip().lower() == "diffusers" and repo not in repos:
                repos.append(repo)
        return repos

    def _own_video_download_hint(self, repo_id: str, base_model: str | None = None) -> str:
        try:
            return f"`{download_command(repo_id, engine='diffusers', base_model=base_model)}`"
        except ValueError:
            return f"fetch it from https://huggingface.co/{repo_id}"

    def _cached_own_video_repository(
        self,
        repo_id: str,
        *,
        label: str,
        catalog: Sequence[str],
        missing_parts: Callable[[Path], list[str]],
        base_model: str | None = None,
    ) -> Path:
        """The complete cached snapshot of one repository; an incomplete or absent one is named
        with the command that fetches it. These weights are never fetched by a generation."""
        snapshot = self._resolve_snapshot_dir(repo_id)
        if snapshot is not None:
            return snapshot
        how = self._own_video_download_hint(repo_id, base_model)
        partial = self._resolve_any_snapshot_dir(repo_id)
        if partial is not None:
            details: list[str] = []
            if hf_snapshot_has_incomplete_downloads(partial):
                details.append("interrupted download markers were found")
            missing = missing_parts(partial)
            if missing:
                details.append(f"{label} files are missing ({', '.join(missing)})")
            shards = hf_snapshot_missing_indexed_weight_files(partial)
            if shards:
                preview = ", ".join(shards[:4]) + (", ..." if len(shards) > 4 else "")
                details.append(f"indexed shard files are missing ({preview})")
            raise ValueError(
                f"The cached {label} snapshot of {repo_id!r} is incomplete: {partial} "
                f"({'; '.join(details) or 'required files are missing'}). Complete it with {how}."
            )
        cached = [
            repo
            for repo in catalog
            if repo != repo_id and self._resolve_snapshot_dir(repo) is not None
        ]
        other = (
            f" The cache holds {', '.join(cached)}: name it as the model to run it."
            if cached
            else ""
        )
        raise ValueError(
            f"{repo_id!r} is not in the Hugging Face cache, and {label} weights are never "
            f"downloaded during generation. Download it first: {how}.{other}"
        )

    def _own_video_root(
        self,
        *,
        label: str,
        catalog: Sequence[str],
        missing_parts: Callable[[Path], list[str]],
        base_model: str | None = None,
        several_hint: str = "",
    ) -> Path:
        """The folder the pipeline reads: the configured folder, the cached snapshot of the
        configured repository (a catalog repository, a package named without its owner, or a
        mirror), or, for a name that stands for the model and not for one repository (a catalog
        key, a MiniMax-H3 schedule name), the one catalog repository the cache holds."""
        model = str(self._cfg.model_id or "").strip()
        local = Path(model).expanduser()
        if local.is_dir():
            missing = missing_parts(local)
            if missing:
                raise ValueError(
                    f"The {label} folder {str(local)!r} is incomplete: no {', '.join(missing)}."
                )
            return local
        cached_repository = {
            "label": label,
            "catalog": catalog,
            "missing_parts": missing_parts,
            "base_model": base_model,
        }
        repositories = {repo.lower(): repo for repo in catalog}
        packages = {
            repo.rsplit("/", 1)[-1].lower(): repo
            for repo in catalog
            if repo.lower().startswith("abstractframework/")
        }
        named = repositories.get(model.lower()) or packages.get(model.lower())
        if named:
            return self._cached_own_video_repository(named, **cached_repository)
        if "/" in model:
            reg = self._registry()
            try:
                listed = reg is not None and reg.get(model) is not None
            except Exception:
                listed = False
            if not listed:
                # A mirror: its own snapshot, or nothing.
                return self._cached_own_video_repository(model, **cached_repository)
        cached = [
            (repo, snapshot)
            for repo, snapshot in ((repo, self._resolve_snapshot_dir(repo)) for repo in catalog)
            if snapshot is not None
        ]
        if len(cached) == 1:
            return cached[0][1]
        if cached:
            raise ValueError(
                f"{model!r} names {label}, and the Hugging Face cache holds several of its "
                f"repositories: {', '.join(repo for repo, _ in cached)}. Name one of them as the "
                f"model{several_hint}."
            )
        first = catalog[0] if catalog else model
        raise ValueError(
            f"{model!r} names {label}, and the Hugging Face cache holds none of its repositories"
            + (f" ({', '.join(catalog)})" if catalog else "")
            + f". {label} weights are never downloaded during generation. Download one first: "
            f"{self._own_video_download_hint(first, base_model)}."
        )

    def _own_video_devices(self, torch: Any, label: str) -> list[str] | None:
        """The devices the pipeline spreads its transformer over, from the configured `device`:
        None (the pipeline's own default, every visible CUDA device) for "auto" and "cuda", one
        card for "cuda:N", the processor only when "cpu" is configured. Without CUDA, "auto" is
        refused instead of running on the processor."""
        configured = str(getattr(self._cfg, "device", "") or "").strip().lower()
        if self._device_is_auto() or configured in {"cuda", "gpu"}:
            cuda = getattr(torch, "cuda", None)
            if cuda is None or not cuda.is_available():
                raise CapabilityNotSupportedError(
                    f"The Diffusers backend runs {self._cfg.model_id} ({label}) on NVIDIA CUDA "
                    "devices, and torch.cuda.is_available() is False here. On Apple silicon the "
                    "MLX-Gen backend runs it. To run it on the processor, which is far slower, "
                    "configure device='cpu' (ABSTRACTVISION_DIFFUSERS_DEVICE=cpu, --diffusers-device cpu).",
                    field="device",
                    supported=("cuda", "cuda:N", "cpu"),
                )
            return None
        if configured == "cpu":
            return ["cpu"]
        if configured.startswith("cuda:"):
            _require_device_available(torch, configured)
            return [configured]
        raise CapabilityNotSupportedError(
            f"The Diffusers backend runs {self._cfg.model_id} ({label}) on CUDA devices or, when "
            f"configured explicitly, on the processor; device={self._cfg.device!r} is neither.",
            field="device",
            supported=("auto", "cuda", "cuda:N", "cpu"),
        )

    def _refuse_own_video_variant(self) -> None:
        variant = str(getattr(self._cfg, "variant", "") or "").strip()
        if variant:
            raise CapabilityNotSupportedError(
                f"The Diffusers backend runs {self._cfg.model_id} on its own pipeline, which loads "
                f"the folder's components and no weight variant, got variant={variant!r}.",
                field="variant",
                supported=(),
            )

    def _own_video_dtype(self, torch: Any) -> Any:
        """The configured dtype, bfloat16 or float32; None leaves the pipeline its own default."""
        dtype = _torch_dtype_from_str(torch, self._cfg.torch_dtype)
        if dtype is not None and dtype not in (torch.bfloat16, torch.float32):
            raise CapabilityNotSupportedError(
                f"The Diffusers backend runs {self._cfg.model_id} in bfloat16 or float32, "
                f"not torch_dtype={self._cfg.torch_dtype!r}.",
                field="torch_dtype",
                supported=("bfloat16", "float32"),
            )
        return dtype

    def _own_video_adapter_files(
        self, lora_adapters: Sequence[Any]
    ) -> list[tuple[Any, str, float]]:
        """Each of a request's adapters with the file it names and its scale. A file that is not
        on disk or in the cache is named; it is fetched only where downloads are allowed."""
        files: list[tuple[Any, str, float]] = []
        with _hf_offline_env(not bool(self._cfg.allow_download)):
            for spec, scale in zip(lora_adapters, lora_scales_for_backend(lora_adapters) or []):
                path = Flux3LoraSources.resolve(
                    spec,
                    local_files_only=not self._may_download(str(spec.source)),
                    cache_dir=str(self._cfg.cache_dir) if self._cfg.cache_dir else None,
                )
                files.append((spec, str(path), float(scale)))
        return files

    def _hold_own_video_pipeline(self, key: tuple[Any, ...], build: Callable[[], Any]) -> Any:
        """The loaded pipeline when it was built with `key` (its folder, devices, dtype, memory
        mode and adapter files, all fixed when a pipeline is built), else the one `build` makes
        after the loaded one is released. One object serves both video kinds."""
        existing = self._pipelines.get(_OWN_VIDEO_KINDS[0])
        if existing is not None and key == self._own_video_key:
            return existing
        if existing is not None:
            existing = None
            self._release_own_video_pipeline()
        pipe = build()
        pipe._abstractvision_own_video = True
        for kind in _OWN_VIDEO_KINDS:
            self._set_pipeline(kind, pipe)
        self._own_video_key = key
        return pipe

    def _release_own_video_pipeline(self) -> None:
        self._drop_pipeline_locked(_OWN_VIDEO_KINDS[0])
        self._own_video_key = None

    def _load_own_video_pipeline(self, *, memory_mode: str, lora_adapters: Sequence[Any]) -> Any:
        if self._runs_minimax_h3():
            return self._load_minimax_h3_pipeline(
                memory_mode=memory_mode, lora_adapters=lora_adapters
            )
        return self._load_wan_pipeline(memory_mode=memory_mode, lora_adapters=lora_adapters)

    def _run_own_video(
        self,
        relay: _OwnVideoProgress,
        generate: Callable[[], Any],
        *,
        memory_mode: str,
        task: str,
        modes: Sequence[str],
    ) -> Any:
        """One `generate` of an own video pipeline. A run its `cancel_event` stopped raises
        GenerationCancelledError (the pipelines stop with a RuntimeError when `cancelled` answers
        True), a CUDA out-of-memory a GpuOutOfMemoryError that names the lower modes."""
        try:
            # Tokenizers and processors load from the folder; nothing is fetched.
            with _hf_offline_env(True):
                return generate()
        except Exception as e:
            if relay.cancelled and isinstance(e, RuntimeError):
                raise GenerationCancelledError(
                    "The request was cancelled (cancel_event is set)."
                ) from e
            torch = sys.modules.get("torch")
            if torch is not None and isinstance(e, torch.cuda.OutOfMemoryError):
                raise self._own_video_out_of_memory_error(
                    e, memory_mode, task=task, modes=modes
                ) from e
            raise

    def _own_video_out_of_memory_error(
        self, error: Exception, memory_mode: str, *, task: str, modes: Sequence[str]
    ) -> GpuOutOfMemoryError:
        """A clear message for a CUDA out-of-memory during an own video pipeline's run, after the
        failed attempt's cached blocks are returned so the next request can run."""
        try:
            import traceback

            # The traceback pins the tensors the failed step allocated.
            traceback.clear_frames(error.__traceback__)
            _lazy_import_torch().cuda.empty_cache()
        except Exception:
            pass
        modes = tuple(modes)
        lower = list(modes[modes.index(memory_mode) + 1 :]) if memory_mode in modes else []
        advice = (
            f"memory_mode={' or '.join(repr(mode) for mode in lower)} lowers the peak, as does"
            if lower
            else "This is the lowest memory mode; what lowers the peak is"
        )
        return GpuOutOfMemoryError(
            f"The GPU ran out of memory generating {task} with {self._cfg.model_id} "
            f"(memory_mode={memory_mode!r}). {advice} a shorter clip or a smaller canvas."
        )

    def _own_video_asset(
        self,
        pipe: Any,
        relay: _OwnVideoProgress,
        output: Any,
        *,
        lora_adapters: Sequence[Any],
        named: dict[str, Any],
        audio: Any = None,
        sample_rate: int | None = None,
    ) -> GeneratedAsset:
        """The clip an own video pipeline returned, as an MP4 asset.

        The metadata holds what the pipeline reports about the run, then the export (encoder,
        codecs, whether a soundtrack is in the file), then `named`: the keys this backend sets,
        under the names the MLX-Gen backend uses. A run in "low" or "lowest" freed the
        transformer and the decoders, so the emptied pipeline is released, not kept as a loaded
        model."""
        mp4, export = video_export.encode_mp4(
            output.frames, output.fps, audio=audio, sample_rate=sample_rate
        )
        engine = dict(output.metadata)
        steps = int(engine.get("steps") or 0)
        relay("complete", steps, steps)
        meta: dict[str, Any] = {
            **engine,
            **export,
            "source": "diffusers",
            "model_id": self._cfg.model_id,
            "model": local_model_name(str(pipe.weights.root)),
            "num_frames": engine.get("frames"),
            **named,
        }
        if lora_adapters:
            serialized = serialize_lora_adapters(lora_adapters)
            meta["lora_signature"] = lora_adapter_signature(lora_adapters)
            meta["requested_lora_adapters"] = serialized
            meta["applied_lora_adapters"] = serialized
        if engine.get("transformer_released"):
            pipe = None
            self._release_own_video_pipeline()
        track = None
        if audio is not None:
            track = GeneratedAudioTrack(
                sample_rate=int(sample_rate or 0),
                channels=int(audio.shape[0]),
                duration_seconds=float(audio.shape[-1]) / float(sample_rate or 1),
                muxed=bool(export.get("audio_muxed")),
                codec=export.get("audio_codec"),
            )
        return GeneratedAsset(
            media_type="video", data=mp4, mime_type="video/mp4", metadata=meta, audio=track
        )

    def _generate_own_video(
        self,
        request: VideoGenerationRequest | ImageToVideoRequest,
        *,
        task: str,
        progress_callback: Callable[[int, int | None], None] | None = None,
    ) -> GeneratedAsset:
        self._refuse_video_task_the_model_lacks(task)
        if self._runs_minimax_h3():
            return self._generate_minimax_h3(
                request, task=task, progress_callback=progress_callback
            )
        return self._generate_wan(request, task=task, progress_callback=progress_callback)

    # MiniMax-H3.

    def _minimax_h3_schedule(self) -> str:
        """The schedule the weights run with: the configured `base_model`, else the model id when
        it is a schedule name, else the base schedule. The MLX-Gen backend's `base_model` makes
        the same choice with the same three names."""
        configured = str(getattr(self._cfg, "base_model", None) or "").strip().lower()
        if configured:
            if configured not in H3_SCHEDULES:
                raise ValueError(
                    f"base_model={self._cfg.base_model!r} is not a MiniMax-H3 schedule. "
                    f"Choose one of: {', '.join(sorted(H3_SCHEDULES))}."
                )
            return configured
        named = str(self._cfg.model_id or "").strip().lower()
        return named if named in H3_SCHEDULES else _MINIMAX_H3_DEFAULT_SCHEDULE

    def _minimax_h3_root(self) -> Path:
        schedule = self._minimax_h3_schedule()
        return self._own_video_root(
            label="MiniMax-H3",
            catalog=self._own_video_catalog_repositories(MINIMAX_H3_REPO_ID),
            missing_parts=minimax_h3_snapshot_missing_files,
            # The command that fetches the weights also fetches a Turbo schedule's adapter.
            base_model=schedule if H3_SCHEDULES[schedule].is_turbo else None,
            several_hint="; base_model selects the schedule",
        )

    def _minimax_h3_adapters(self, schedule: str, lora_adapters: Sequence[Any]) -> list[H3Adapter]:
        """The adapter files the pipeline is built with: the Turbo adapter of the schedule first,
        from the cache (a missing one raises with the command that fetches it), then the
        request's adapters at their scales."""
        turbo = turbo_adapter_path(
            schedule, cache_dir=str(self._cfg.cache_dir) if self._cfg.cache_dir else None
        )
        requested = [
            H3Adapter(path=path, scale=scale)
            for _spec, path, scale in self._own_video_adapter_files(lora_adapters)
        ]
        if turbo is None:
            return requested

        def is_turbo(adapter: H3Adapter) -> bool:
            try:
                return os.path.samefile(adapter.path, turbo)
            except OSError:
                return False

        # A request that lists the schedule's own adapter (as an MLX-Gen request must, to keep
        # it) decides its scale; the file is then not loaded a second time.
        if any(is_turbo(adapter) for adapter in requested):
            return requested
        return [H3Adapter(path=str(turbo), scale=1.0), *requested]

    def _load_minimax_h3_pipeline(self, *, memory_mode: str, lora_adapters: Sequence[Any]) -> Any:
        """The MiniMax-H3 pipeline for these settings: the loaded one when it was built with the
        same folder, schedule, devices, dtype, memory mode and adapter files, else a new one."""
        self._refuse_own_video_variant()
        MiniMaxH3TorchPipeline.require_runtime()
        torch = _lazy_import_torch()
        dtype = self._own_video_dtype(torch)
        schedule = self._minimax_h3_schedule()
        devices = self._own_video_devices(torch, "MiniMax-H3")
        root = self._minimax_h3_root()
        adapters = self._minimax_h3_adapters(schedule, lora_adapters)
        key = (
            "minimax-h3",
            str(root),
            schedule,
            tuple(devices) if devices is not None else None,
            str(dtype),
            memory_mode,
            tuple((adapter.path, adapter.scale) for adapter in adapters),
        )
        return self._hold_own_video_pipeline(
            key,
            lambda: MiniMaxH3TorchPipeline(
                root,
                schedule=schedule,
                devices=devices,
                adapters=adapters,
                memory_mode=memory_mode,
                dtype=dtype,
                log=logger.info,
            ),
        )

    def _check_minimax_h3_request(self, request: Any, *, task: str) -> None:
        """A MiniMax-H3 request is checked before anything loads. What the model does not take
        is refused by name with CapabilityNotSupportedError (a negative prompt, a guidance scale
        other than 1.0, a second guidance scale, a frame rate other than the 24 it writes, an
        `extra` key the route does not read, an adapter for another component); a value of the
        wrong type, or two values that contradict each other, is a ValueError. The pipeline
        itself refuses a canvas, a frame count or a step count outside what it runs."""
        model = self._cfg.model_id
        label = "MiniMax-H3"
        if option_is_set(request.negative_prompt):
            raise CapabilityNotSupportedError(
                f"{model} (MiniMax-H3) takes no negative_prompt.",
                field="negative_prompt",
                supported=(),
            )
        guidance = _video_request_number(label, "guidance_scale", request.guidance_scale)
        if guidance is not None and guidance != 1.0:
            raise CapabilityNotSupportedError(
                f"{model} (MiniMax-H3) runs without classifier-free guidance and takes no "
                f"guidance_scale (leave it unset, or 1.0), got {request.guidance_scale!r}.",
                field="guidance_scale",
                supported=(),
            )
        if request.guidance_2 is not None:
            raise CapabilityNotSupportedError(
                f"{model} (MiniMax-H3) has one transformer and takes no guidance_2.",
                field="guidance_2",
                supported=(),
            )
        fps = _video_request_number(label, "fps", request.fps)
        if fps is not None and fps != _MINIMAX_H3_FPS:
            raise CapabilityNotSupportedError(
                f"{model} (MiniMax-H3) writes {_MINIMAX_H3_FPS} frames per second, got fps={request.fps!r}.",
                field="fps",
                supported=(_MINIMAX_H3_FPS,),
            )
        extra = request.extra if isinstance(request.extra, dict) else {}
        # Before `resolve_memory_request` runs, `extra` may still carry the options it reads.
        read = _OWN_VIDEO_EXTRA_KEYS | _MINIMAX_H3_REQUEST_OPTIONS | {"memory_mode"}
        _refuse_unread_extra_keys(extra, read, model=f"{model} (MiniMax-H3)", task=task)
        for adapter in resolve_request_lora_adapters(request.lora_adapters, extra=extra):
            if adapter.target_role and adapter.target_role != "transformer":
                raise CapabilityNotSupportedError(
                    f"{model} (MiniMax-H3) takes LoRA adapters on its transformer only, got "
                    f"target_role={adapter.target_role!r}.",
                    field="lora_adapters",
                    supported=("transformer",),
                )
        prompt = request.prompt
        if prompt is not None and not isinstance(prompt, str):
            raise ValueError(f"MiniMax-H3 prompt must be a string, got {type(prompt).__name__}.")
        if not str(prompt or "").strip():
            raise ValueError("MiniMax-H3 needs a prompt (the integrated_multimodal_description).")
        sections = {}
        for name in ("soundscape", "music"):
            value = getattr(request, name, None)
            if value is None:
                value = extra.get(name)
            if value is not None and not isinstance(value, str):
                raise ValueError(f"MiniMax-H3 {name} must be a string, got {type(value).__name__}.")
            sections[name] = value
        generate_audio = request.generate_audio
        if generate_audio is None:
            generate_audio = extra.get("generate_audio")
        if generate_audio is not None and not isinstance(generate_audio, bool):
            raise ValueError(
                f"MiniMax-H3 generate_audio must be true or false, got {generate_audio!r}."
            )
        if (request.width is None) != (request.height is None):
            raise ValueError("MiniMax-H3 width and height must be given together, or neither.")
        for name in ("width", "height", "num_frames", "steps", "seed"):
            value = _video_request_int(label, name, getattr(request, name))
            # A zero step or frame count is refused here as the pipeline refuses it.
            if name in ("num_frames", "steps") and value is not None and value < 1:
                raise CapabilityNotSupportedError(
                    f"MiniMax-H3 {name} must be at least 1, got {value}.", field=name
                )
        _video_request_number(label, "flow_shift", request.flow_shift, positive=True)
        audio_shift = (
            request.audio_shift if request.audio_shift is not None else extra.get("audio_shift")
        )
        _video_request_number(label, "audio_shift", audio_shift, positive=True)
        try:
            # The pipeline's own composition, for its verdict on a section given twice.
            compose_prompt(str(prompt), sections["soundscape"], sections["music"])
        except ValueError as e:
            raise ValueError(f"MiniMax-H3 prompt: {e}") from None

    def _generate_minimax_h3(
        self,
        request: VideoGenerationRequest | ImageToVideoRequest,
        *,
        task: str,
        progress_callback: Callable[[int, int | None], None] | None = None,
    ) -> GeneratedAsset:
        """One MiniMax-H3 clip, with its soundtrack unless the request asks for none, as an MP4.

        The request's values reach the pipeline as they are: what is unset keeps the schedule's
        default (steps, shifts, canvas; a keyframe's own shape picks the canvas). `flow_shift` is
        the video shift. The first frame is the request's `image`; no request field carries a
        closing keyframe, so none is passed.
        """
        label = "MiniMax-H3"
        with self._backend_lock:
            request, memory_mode = self.resolve_memory_request(request, task=task)
            self._check_minimax_h3_request(request, task=task)
            extra = dict(request.extra or {})
            lora_adapters = resolve_request_lora_adapters(request.lora_adapters, extra=extra)
            keyframe = None
            if task == "image_to_video":
                try:
                    keyframe = self._pil_from_bytes(request.image)
                except Exception as e:
                    raise ValueError(
                        f"MiniMax-H3 image is not an image this backend can read: {e}"
                    ) from e
            pipe = self._load_minimax_h3_pipeline(
                memory_mode=memory_mode, lora_adapters=lora_adapters
            )
            relay = _OwnVideoProgress(
                extra,
                task=task,
                step_callback=progress_callback,
                cancel_event=request.cancel_event,
            )
            generate_audio = (
                True if request.generate_audio is None else bool(request.generate_audio)
            )
            output = self._run_own_video(
                relay,
                lambda: pipe.generate(
                    str(request.prompt),
                    soundscape=request.soundscape,
                    music=request.music,
                    image=keyframe,
                    width=_video_request_int(label, "width", request.width),
                    height=_video_request_int(label, "height", request.height),
                    num_frames=_video_request_int(label, "num_frames", request.num_frames),
                    steps=_video_request_int(label, "steps", request.steps),
                    video_shift=_video_request_number(label, "flow_shift", request.flow_shift),
                    audio_shift=_video_request_number(label, "audio_shift", request.audio_shift),
                    seed=_video_request_int(label, "seed", request.seed),
                    generate_audio=generate_audio,
                    progress=relay,
                    cancelled=relay.stop_requested,
                ),
                memory_mode=memory_mode,
                task=task,
                modes=MiniMaxH3TorchPipeline.MEMORY_MODES,
            )
            audio = output.audio if generate_audio else None
            return self._own_video_asset(
                pipe,
                relay,
                output,
                lora_adapters=lora_adapters,
                named={
                    "base_model": output.metadata.get("schedule"),
                    "dtype": str(pipe.dtype),
                },
                audio=audio,
                sample_rate=output.sample_rate if audio is not None else None,
            )

    # Wan 2.2.

    def _wan_root(self, kind: WanKind) -> Path:
        return self._own_video_root(
            label=f"Wan 2.2 ({kind.key})",
            catalog=self._own_video_catalog_repositories(kind.repo_id),
            missing_parts=_wan_missing_parts,
        )

    def _load_wan_pipeline(self, *, memory_mode: str, lora_adapters: Sequence[Any]) -> Any:
        """The Wan 2.2 pipeline for these settings: the loaded one when it was built with the
        same folder, devices, dtype, memory mode and adapter files, else a new one."""
        kind = self._wan_kind()
        self._refuse_own_video_variant()
        WanTorchPipeline.require_runtime()
        torch = _lazy_import_torch()
        dtype = self._own_video_dtype(torch)
        devices = self._own_video_devices(torch, kind.key)
        root = self._wan_root(kind)
        adapters = [
            WanAdapter(path=path, scale=scale, expert=spec.target_role or None)
            for spec, path, scale in self._own_video_adapter_files(lora_adapters)
        ]
        key = (
            "wan",
            str(root),
            tuple(devices) if devices is not None else None,
            str(dtype),
            memory_mode,
            tuple((adapter.path, adapter.scale, adapter.expert) for adapter in adapters),
        )
        return self._hold_own_video_pipeline(
            key,
            lambda: WanTorchPipeline(
                root,
                devices=devices,
                adapters=adapters,
                memory_mode=memory_mode,
                dtype=dtype,
                log=logger.info,
            ),
        )

    def _wan_request_values(self, request: Any, *, task: str, kind: WanKind) -> dict[str, Any]:
        """A Wan 2.2 request checked before anything loads, and the values it runs with.

        What the request leaves unset takes the defaults the MLX-Gen backend gives the same model
        (`WAN_VIDEO_DEFAULT_CANVASES`: canvas, frames, frame rate and steps; the model's guidance,
        and for the A14B models the low-noise expert's; a flow shift of 3 on TI2V-5B at 832x480
        or below), so a host gets the same clip settings from both engines. What the model does
        not take is refused by name with CapabilityNotSupportedError: a soundtrack option, a
        load-time `quantize`, an `extra` key the route does not read, an adapter without the
        expert it trains on a two-expert model, `guidance_2` on TI2V-5B, a TI2V-5B canvas below
        832x480. A value of the wrong type is a ValueError. The pipeline itself refuses a canvas
        off its grid, a frame count that is not 4n+1 and a step count or frame rate below 1."""
        from .mflux import (
            WAN_TI2V_480P_FLOW_SHIFT,
            WAN_TI2V_PRACTICAL_MIN_HEIGHT,
            WAN_TI2V_PRACTICAL_MIN_WIDTH,
            WAN_VIDEO_DEFAULT_CANVASES,
        )

        model = f"{self._cfg.model_id} ({kind.key})"
        label = "Wan"
        self._refuse_video_task_the_model_lacks(task)
        extra = request.extra if isinstance(request.extra, dict) else {}
        for name in ("soundscape", "music", "audio_shift"):
            value = getattr(request, name, None)
            if option_is_set(value if value is not None else extra.get(name)):
                raise CapabilityNotSupportedError(
                    f"{model} generates a silent clip and takes no {name}.",
                    field=name,
                    supported=(),
                )
        generate_audio = request.generate_audio
        if generate_audio is None:
            generate_audio = extra.get("generate_audio")
        if generate_audio is not None and not isinstance(generate_audio, bool):
            raise ValueError(f"Wan generate_audio must be true or false, got {generate_audio!r}.")
        if generate_audio:
            raise CapabilityNotSupportedError(
                f"{model} generates a silent clip: generate_audio=True cannot be honoured.",
                field="generate_audio",
                supported=(False,),
            )
        if request.quantize is not None or extra.get("quantize") is not None:
            raise CapabilityNotSupportedError(
                f"{model} runs at the width its weights are stored at and takes no quantize: "
                "name the 8-bit package to run 8-bit weights.",
                field="quantize",
                supported=(),
            )
        # Before `resolve_memory_request` runs, `extra` may still carry the options it reads.
        read = _OWN_VIDEO_EXTRA_KEYS | _WAN_READ_OPTIONS | {"memory_mode", "flow_shift"}
        _refuse_unread_extra_keys(extra, read, model=model, task=task)
        roles = (
            ("high_noise_transformer", "low_noise_transformer")
            if kind.has_two_experts
            else ("transformer",)
        )
        for adapter in resolve_request_lora_adapters(request.lora_adapters, extra=extra):
            role = str(adapter.target_role or "").strip().lower()
            if kind.has_two_experts and not role:
                raise CapabilityNotSupportedError(
                    f"{model} has a high-noise and a low-noise transformer: the adapter "
                    f"{adapter.source} needs target_role='high_noise_transformer' or "
                    "'low_noise_transformer'.",
                    field="lora_adapters",
                    supported=roles,
                )
            expert = EXPERT_ROLES.get(role) if role else "transformer"
            if expert is None or (not kind.has_two_experts and role not in ("", "transformer")):
                raise CapabilityNotSupportedError(
                    f"{model} takes LoRA adapters on {' or '.join(roles)}, got "
                    f"target_role={adapter.target_role!r}.",
                    field="lora_adapters",
                    supported=roles,
                )
        guidance_2 = _video_request_number(label, "guidance_2", request.guidance_2)
        if guidance_2 is not None and not kind.has_two_experts:
            raise CapabilityNotSupportedError(
                f"{model} has one transformer and takes no guidance_2: it is the low-noise "
                "expert's guidance on the A14B models.",
                field="guidance_2",
                supported=(),
            )
        prompt = request.prompt
        if prompt is not None and not isinstance(prompt, str):
            raise ValueError(f"Wan prompt must be a string, got {type(prompt).__name__}.")
        if not str(prompt or "").strip():
            raise ValueError(f"{model} needs a prompt, also with a first frame.")
        negative = request.negative_prompt
        if negative is not None and not isinstance(negative, str):
            raise ValueError(
                f"Wan negative_prompt must be a string, got {type(negative).__name__}."
            )

        defaults = WAN_VIDEO_DEFAULT_CANVASES[kind.key]
        adapter_defaults = recommended_lora_request_overrides(
            request.lora_adapters, extra=extra, task=task, model=kind.key
        )

        def number(name: str, default: Any, *, whole: bool = True) -> Any:
            convert = _video_request_int if whole else _video_request_number
            value = convert(label, name, getattr(request, name))
            return default if value is None else value

        width, height = number("width", defaults.width), number("height", defaults.height)
        if kind.key == "wan2.2-ti2v-5b" and width > 0 and height > 0:
            longer, shorter = max(width, height), min(width, height)
            if longer < WAN_TI2V_PRACTICAL_MIN_WIDTH or shorter < WAN_TI2V_PRACTICAL_MIN_HEIGHT:
                raise CapabilityNotSupportedError(
                    f"{model} is not run below {WAN_TI2V_PRACTICAL_MIN_WIDTH}x"
                    f"{WAN_TI2V_PRACTICAL_MIN_HEIGHT} (or {WAN_TI2V_PRACTICAL_MIN_HEIGHT}x"
                    f"{WAN_TI2V_PRACTICAL_MIN_WIDTH}) through AbstractVision, got {width}x{height}. "
                    "Use an A14B model for smaller canvases.",
                    field="width",
                )
        flow_shift = _video_request_number(
            label,
            "flow_shift",
            request.flow_shift if request.flow_shift is not None else extra.get("flow_shift"),
        )
        if flow_shift is None:
            small = max(width, height) <= 832 and min(width, height) <= 480
            flow_shift = (
                WAN_TI2V_480P_FLOW_SHIFT
                if kind.key == "wan2.2-ti2v-5b" and small
                else kind.flow_shift
            )
        return {
            "width": width,
            "height": height,
            "fps": number("fps", defaults.fps),
            "num_frames": number("num_frames", defaults.frames),
            "steps": number("steps", int(adapter_defaults.get("steps") or defaults.steps)),
            "guidance_scale": float(number("guidance_scale", kind.guidance_scale, whole=False)),
            "guidance_2": guidance_2 if guidance_2 is not None else kind.guidance_scale_2,
            "flow_shift": float(flow_shift),
            "seed": _video_request_int(label, "seed", request.seed),
        }

    def _normalize_wan_request(self, request: Any, *, task: str) -> Any:
        """The request with the values it runs with, as the MLX-Gen backend returns a Wan request."""
        values = self._wan_request_values(request, task=task, kind=self._wan_kind())
        values.pop("seed")
        return replace(request, **values)

    def _generate_wan(
        self,
        request: VideoGenerationRequest | ImageToVideoRequest,
        *,
        task: str,
        progress_callback: Callable[[int, int | None], None] | None = None,
    ) -> GeneratedAsset:
        """One silent Wan 2.2 clip as an MP4.

        A first frame is letterboxed onto the canvas, as the MLX-Gen backend prepares it. A
        request without a negative prompt runs with an empty one, as on the MLX-Gen backend
        (the pipeline's own default, the Wan repository's negative prompt, is not applied).
        """
        with self._backend_lock:
            kind = self._wan_kind()
            request, memory_mode = self.resolve_memory_request(request, task=task)
            values = self._wan_request_values(request, task=task, kind=kind)
            extra = dict(request.extra or {})
            lora_adapters = resolve_request_lora_adapters(request.lora_adapters, extra=extra)
            keyframe = conditioning = None
            if task == "image_to_video":
                keyframe, conditioning = _wan_conditioning_image(
                    request.image, width=values["width"], height=values["height"]
                )
            pipe = self._load_wan_pipeline(memory_mode=memory_mode, lora_adapters=lora_adapters)
            relay = _OwnVideoProgress(
                extra,
                task=task,
                step_callback=progress_callback,
                cancel_event=request.cancel_event,
            )
            output = self._run_own_video(
                relay,
                lambda: pipe.generate(
                    str(request.prompt),
                    negative_prompt=str(request.negative_prompt or ""),
                    image=keyframe,
                    width=values["width"],
                    height=values["height"],
                    num_frames=values["num_frames"],
                    steps=values["steps"],
                    guidance_scale=values["guidance_scale"],
                    guidance_scale_2=values["guidance_2"],
                    flow_shift=values["flow_shift"],
                    fps=values["fps"],
                    seed=values["seed"],
                    progress=relay,
                    cancelled=relay.stop_requested,
                ),
                memory_mode=memory_mode,
                task=task,
                modes=WanTorchPipeline.MEMORY_MODES,
            )
            engine = output.metadata
            widths = set((engine.get("weights_bits") or {}).values())
            named: dict[str, Any] = {
                "task": task,
                # The pipeline's `model` is the model's key, which the MLX-Gen backend reports as
                # `base_model`; `model` is the folder or repository that ran.
                "base_model": engine.get("model"),
                "quantization_bits": widths.pop() if len(widths) == 1 else None,
            }
            if engine.get("guidance_scale_2") is not None:
                named["guidance_2"] = engine["guidance_scale_2"]
            if conditioning is not None:
                named["conditioning_image"] = conditioning
            return self._own_video_asset(
                pipe, relay, output, lora_adapters=lora_adapters, named=named
            )

    def _set_pipeline(self, kind: str, pipe: Any) -> Any:
        current = self._pipelines.get(kind)
        if current is not pipe:
            self._warmed_pipeline_ids.pop(kind, None)
        self._pipelines[kind] = pipe
        self._call_params[kind] = _call_param_names(getattr(pipe, "__call__", None))
        return pipe

    def _is_pipeline_warm(self, kind: str, pipe: Any) -> bool:
        return self._warmed_pipeline_ids.get(kind) == id(pipe)

    def _mark_pipeline_warm(self, kind: str, pipe: Any) -> None:
        self._warmed_pipeline_ids[kind] = id(pipe)

    def _pil_from_bytes(self, data: bytes):
        Image = _lazy_import_pil()
        img = Image.open(io.BytesIO(bytes(data)))
        # Many pipelines expect RGB.
        return img.convert("RGB")

    def _png_bytes(self, img) -> bytes:
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    def _video_frames(self, out: Any) -> List[Any]:
        Image = _lazy_import_pil()
        raw_frames = getattr(out, "frames", None)
        if isinstance(raw_frames, list) and raw_frames:
            if isinstance(raw_frames[0], list):
                frames = raw_frames[0]
            else:
                frames = raw_frames
            if all(isinstance(frame, Image.Image) for frame in frames):
                return list(frames)
        raise ValueError("Diffusers pipeline returned no video frames")

    def _seed_generator(self, seed: Optional[int]):
        if seed is None:
            return None
        torch = _lazy_import_torch()
        d = str(self._effective_device(torch) or "").strip().lower()
        gen_device = (
            "cpu" if d == "mps" or d.startswith("mps:") else str(self._effective_device(torch))
        )
        try:
            gen = torch.Generator(device=gen_device)
        except Exception:
            gen = torch.Generator()
        gen.manual_seed(int(seed))
        return gen

    def _is_probably_all_black_image(self, img: Any) -> bool:
        try:
            rgb = img.convert("RGB")
            extrema = rgb.getextrema()
            if (
                isinstance(extrema, tuple)
                and len(extrema) == 2
                and all(isinstance(x, int) for x in extrema)
            ):
                _, mx = extrema
                return mx <= 1
            if isinstance(extrema, tuple):
                return all(isinstance(x, tuple) and len(x) == 2 and int(x[1]) <= 1 for x in extrema)
        except Exception:
            return False
        return False

    def _pipe_call(self, pipe: Any, kwargs: Dict[str, Any]):
        import warnings

        call_kwargs = dict(kwargs)
        cancel_event = call_kwargs.pop("__abstractvision_cancel_event", None)
        progress_cb = kwargs.get("__abstractvision_progress_callback")
        if callable(progress_cb) or cancel_event is not None:
            total_steps = kwargs.get("__abstractvision_progress_total_steps")
            call_kwargs.pop("__abstractvision_progress_callback", None)
            call_kwargs.pop("__abstractvision_progress_total_steps", None)
            try:
                call_kwargs = self._inject_progress_kwargs(
                    pipe=pipe,
                    kwargs=call_kwargs,
                    progress_callback=progress_cb if callable(progress_cb) else None,
                    total_steps=int(total_steps) if total_steps is not None else None,
                    cancel_event=cancel_event,
                )
            except Exception:
                # Best-effort: never break inference for progress reporting.
                pass

        try:
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always", RuntimeWarning)
                with _hf_offline_env(not self._may_download()):
                    out = pipe(**call_kwargs)
        except Exception as e:
            # torch's out-of-memory error; torch is imported when the pipeline raised one.
            torch = sys.modules.get("torch")
            if torch is not None and isinstance(e, torch.cuda.OutOfMemoryError):
                raise self._gpu_out_of_memory_error(pipe, call_kwargs, e) from e
            raise
        had_invalid_cast = any(
            issubclass(getattr(x, "category", Warning), RuntimeWarning)
            and "invalid value encountered in cast" in str(getattr(x, "message", ""))
            for x in w
        )
        return out, had_invalid_cast

    def _gpu_out_of_memory_error(self, pipe: Any, call_kwargs: Dict[str, Any], error: Exception) -> Exception:
        """A clear message for a CUDA out-of-memory during generation, after returning the
        failed attempt's cached blocks so the loaded model can serve the next request.

        Measured on a 16 GB Quadro RTX 5000 (2026-11-10): Z-Image in bfloat16 with model CPU
        offload at its default 1024x1024 surfaced torch's own traceback ("CUDA out of memory.
        Tried to allocate 3.75 GiB ...")."""

        free_total = None
        try:
            # The traceback pins every tensor the failed step allocated (the pipeline's frames
            # are on it); clear those frames first, or `empty_cache()` cannot return them and the
            # "free now" figure under-reports. The traceback text is kept.
            import traceback

            traceback.clear_frames(error.__traceback__)
        except Exception:
            pass
        try:
            torch = _lazy_import_torch()
            torch.cuda.empty_cache()
            device = torch.device(str(self._effective_device(torch)))
            free_total = torch.cuda.mem_get_info(device.index if device.index is not None else 0)
        except Exception:
            pass
        width, height = call_kwargs.get("width"), call_kwargs.get("height")
        size = f"{int(width)}x{int(height)}" if width and height else "the pipeline's default size"
        frames = call_kwargs.get("num_frames")
        if frames:
            size += f", {int(frames)} frames"
        offload = _pipe_cpu_offload_mode(pipe)
        placement = f"{offload} CPU offload" if offload else "the whole pipeline on the GPU"
        room = (
            f" {free_total[0] / _GIB:.1f} of {free_total[1] / _GIB:.1f} GiB are free now."
            if free_total
            else ""
        )
        hint = "a smaller width/height" + (" or fewer frames" if frames else "")
        if _pipe_is_own(pipe):
            # A pipeline of our own offers model offload only, and no GGUF build serves its model.
            if not offload:
                hint += ", or memory_mode='low' (one network on the GPU at a time)"
            return GpuOutOfMemoryError(
                f"The GPU ran out of memory generating with {self._cfg.model_id} at {size} ({placement}):"
                f"{room} Try {hint}."
            )
        if offload != "sequential":
            hint += ", cpu_offload='sequential' (much less GPU memory, slower steps)"
        return GpuOutOfMemoryError(
            f"The GPU ran out of memory generating with {self._cfg.model_id} at {size} ({placement}):"
            f"{room} Try {hint}, or this model's GGUF build on the stable-diffusion.cpp backend."
        )

    def _pipe_progress_param_names(self, pipe: Any) -> set[str]:
        fn = getattr(pipe, "__call__", None)
        if not callable(fn):
            return set()
        try:
            sig = inspect.signature(fn)
        except Exception:
            return set()
        return {str(k) for k in sig.parameters.keys() if str(k) != "self"}

    def _inject_progress_kwargs(
        self,
        *,
        pipe: Any,
        kwargs: Dict[str, Any],
        progress_callback: Optional[Callable[[int, Optional[int]], None]],
        total_steps: Optional[int],
        cancel_event: Any = None,
    ) -> Dict[str, Any]:
        names = self._pipe_progress_param_names(pipe)
        if not names:
            return kwargs

        if "callback_on_step_end" in names:

            def _on_step_end(*args: Any, **kw: Any) -> Any:
                # Expected signature: (pipe, step, timestep, callback_kwargs)
                step = None
                cb_kwargs = None
                try:
                    if len(args) >= 2:
                        step = args[1]
                    if len(args) >= 4:
                        cb_kwargs = args[3]
                    if cb_kwargs is None:
                        cb_kwargs = kw.get("callback_kwargs")
                except Exception:
                    pass
                try:
                    if step is not None and progress_callback is not None:
                        progress_callback(int(step) + 1, total_steps)
                except Exception:
                    pass
                # A set cancel_event stops the run between steps; an error of the progress
                # callback itself does not.
                raise_if_cancelled(cancel_event)
                return cb_kwargs if cb_kwargs is not None else {}

            kwargs["callback_on_step_end"] = _on_step_end
            # Avoid passing large tensors through callback_kwargs unless explicitly requested.
            if "callback_on_step_end_tensor_inputs" in names:
                kwargs.setdefault("callback_on_step_end_tensor_inputs", [])
            return kwargs

        if "callback" in names:

            def _callback(*args: Any, **_kw: Any) -> None:
                # Expected signature: (step, timestep, latents)
                try:
                    if args and progress_callback is not None:
                        progress_callback(int(args[0]) + 1, total_steps)
                except Exception:
                    pass

            kwargs["callback"] = _callback
            if "callback_steps" in names:
                kwargs["callback_steps"] = 1
            return kwargs

        return kwargs

    def _maybe_retry_on_dtype_mismatch(
        self,
        *,
        kind: str,
        pipe: Any,
        kwargs: Dict[str, Any],
        error: Exception,
        progress_callback: Optional[Callable[[int, Optional[int]], None]] = None,
        total_steps: Optional[int] = None,
    ) -> Optional[Any]:
        if not bool(getattr(self._cfg, "auto_retry_fp32", False)):
            return None
        if _pipe_has_quantized_components(pipe) or _pipe_is_own(pipe):
            return None
        if not _looks_like_dtype_mismatch_error(error):
            return None

        torch = _lazy_import_torch()
        device = self._effective_device(torch)
        d = str(device or "").strip().lower()
        if not (d == "mps" or d.startswith("mps:")):
            return None

        current_dtype = getattr(pipe, "dtype", None)
        if current_dtype is None:
            current_dtype = _torch_dtype_from_str(
                torch, self._cfg.torch_dtype
            ) or _default_torch_dtype_for_device(torch, device)

        if getattr(pipe, "_abstractvision_cpu_offload", False):
            # An offloaded pipeline never fits on the GPU whole: moving it for a dtype retry would OOM.
            return None
        candidates: list[Any] = []
        if current_dtype == getattr(torch, "bfloat16", object()):
            candidates.append(torch.float16)
        allow_fp32_retry = kind not in {"t2v", "i2v"}
        if allow_fp32_retry and current_dtype != getattr(torch, "float32", object()):
            candidates.append(torch.float32)

        for target in candidates:
            try:
                pipe2 = _move_pipe_to_device(pipe, device=str(device), dtype=target)
            except Exception:
                continue

            _maybe_upcast_vae_for_mps(torch, pipe2, device)
            self._set_pipeline(kind, pipe2)

            try:
                call_kwargs = dict(kwargs)
                if progress_callback is not None:
                    call_kwargs["__abstractvision_progress_callback"] = progress_callback
                    call_kwargs["__abstractvision_progress_total_steps"] = total_steps
                out2, _had_invalid_cast2 = self._pipe_call(pipe2, call_kwargs)
                return out2
            except Exception:
                continue
        return None

    def _maybe_retry_fp32_on_invalid_output(
        self,
        *,
        kind: str,
        pipe: Any,
        kwargs: Dict[str, Any],
        progress_callback: Optional[Callable[[int, Optional[int]], None]] = None,
        total_steps: Optional[int] = None,
    ) -> Optional[Any]:
        if not bool(getattr(self._cfg, "auto_retry_fp32", False)):
            return None
        if _pipe_has_quantized_components(pipe) or _pipe_is_own(pipe):
            return None
        torch = _lazy_import_torch()
        device = self._effective_device(torch)
        d = str(device or "").strip().lower()
        cfg_dtype = _torch_dtype_from_str(torch, self._cfg.torch_dtype)
        if cfg_dtype is None:
            cfg_dtype = _default_torch_dtype_for_device(torch, device)

        # Currently, we only auto-retry on Apple Silicon / MPS when running fp16,
        # because NaNs/black images are common for some models (e.g. Qwen Image).
        if not (d == "mps" or d.startswith("mps:")):
            return None
        if cfg_dtype != torch.float16:
            return None

        try:
            pipe_fp32 = _move_pipe_to_device(pipe, device=str(device), dtype=torch.float32)
        except Exception:
            return None

        _maybe_upcast_vae_for_mps(torch, pipe_fp32, device)
        self._set_pipeline(kind, pipe_fp32)

        call_kwargs = dict(kwargs)
        if progress_callback is not None:
            call_kwargs["__abstractvision_progress_callback"] = progress_callback
            call_kwargs["__abstractvision_progress_total_steps"] = total_steps
        out2, had_invalid_cast2 = self._pipe_call(pipe_fp32, call_kwargs)
        if had_invalid_cast2:
            raise ValueError(
                "Diffusers produced invalid pixel values (NaNs) while decoding the image "
                "(resulting in an all-black output). "
                "Tried an automatic fp32 retry on MPS and it still failed. "
                "Try setting torch_dtype=float32 explicitly, increasing steps, or use the stable-diffusion.cpp backend."
            )
        return out2

    def _seedvr2_source(self) -> Optional[str]:
        """The SeedVR2 package the configured model names (a folder, or a cached repository), or
        None for any other model. A SeedVR2 repository that is not cached yet answers by its name
        (`AbstractFramework/seedvr2-3b-8bit`)."""
        raw = str(self._cfg.model_id or "").strip()
        if "seedvr2" not in raw.lower() and not Path(raw).expanduser().is_dir():
            return None
        from .image_packages import package_family

        snapshot = self._resolve_snapshot_dir() or self._resolve_any_snapshot_dir()
        if snapshot is not None:
            return str(snapshot) if package_family(snapshot) == "seedvr2" else None
        lowered = raw.lower()
        return raw if lowered.startswith("abstractframework/seedvr2-") else None

    def upscale_image(self, request: Any) -> GeneratedAsset:
        """SeedVR2 restoration of one image, from its MLX-Gen package (`seedvr2_torch`)."""
        source = self._seedvr2_source()
        if source is None:
            return super().upscale_image(request)
        if request.quantize is not None:
            raise CapabilityNotSupportedError(
                f"{self._cfg.model_id} runs at the width it is stored at; quantize is refused.",
                field="quantize",
                supported=(),
            )
        if request.scale is not None and request.resolution is not None:
            raise ValueError("Pass resolution or scale, not both.")
        resolution = request.resolution
        if resolution is None and request.scale is not None:
            resolution = f"{str(request.scale).rstrip('xX')}x"
        with self._backend_lock:
            from .seedvr2_torch import SeedVR2TorchPipeline

            pipe = self._pipelines.get("upscale")
            if pipe is None:
                if Path(source).expanduser().is_dir():
                    folder = source
                elif self._may_download(source):
                    folder = source
                else:
                    raise self._not_cached_error(source)
                torch = _lazy_import_torch()
                device = self._effective_device(torch)
                _require_device_available(torch, device)
                dtype = _torch_dtype_from_str(torch, self._cfg.torch_dtype)
                pipe = SeedVR2TorchPipeline.from_pretrained(
                    folder,
                    torch_dtype=dtype,
                    local_files_only=not self._may_download(source),
                    cache_dir=self._cfg.cache_dir,
                )
                # The vendor's text embedding is fetched only when downloads are allowed.
                pipe.allow_download = bool(self._cfg.allow_download)
                pipe.to(device)
                self._set_pipeline("upscale", pipe)
            image = self._pil_from_bytes(request.image)
            restored = pipe.upscale_image(
                image,
                resolution=resolution,
                softness=0.0 if request.softness is None else float(request.softness),
                seed=request.seed,
            )
            timings = {
                key: value for key, value in pipe.timings.items() if isinstance(value, (int, float, str))
            }
            return GeneratedAsset(
                media_type="image",
                data=self._png_bytes(restored),
                mime_type="image/png",
                metadata={
                    "source": "diffusers",
                    "model_id": self._cfg.model_id,
                    "task": "image_upscale",
                    "width": restored.width,
                    "height": restored.height,
                    "timings": timings,
                },
            )

    def generate_images(self, requests: Sequence[ImageGenerationRequest]) -> List[GeneratedAsset]:
        """Several text-to-image requests (a batch: one prompt, several seeds). A pipeline on an
        MLX-Gen image package runs them two at a time when a second card holds a copy of its
        denoiser (`PackagedImagePipeline.generate_many`); any other runs them one by one."""
        requests = list(requests)
        pipeline_class = self._own_pipeline_class()
        if (
            len(requests) < 2
            or pipeline_class is None
            or not hasattr(pipeline_class, "generate_many")
            or any(r.cancel_event is not None for r in requests)
        ):
            return [self.generate_image(request) for request in requests]
        self._refuse_image_task_on_own_video_model()
        with self._backend_lock:
            prepared = []
            for request in requests:
                request, memory_mode = self.resolve_memory_request(request, task="text_to_image")
                prepared.append((self.normalize_image_generation_request(request), memory_mode))
            own_lora_files = self._own_pipeline_lora_files(prepared[0][0])
            pipe = self._get_or_load_pipeline("t2i", memory_mode=prepared[0][1])
            lora_sig = None
            if own_lora_files is not None:
                lora_sig, _ = self._apply_own_pipeline_loras(pipe, own_lora_files)
            calls = []
            for request, _ in prepared:
                call: Dict[str, Any] = {"prompt": request.prompt}
                if request.negative_prompt is not None:
                    call["negative_prompt"] = request.negative_prompt
                if request.width is not None:
                    call["width"] = int(request.width)
                if request.height is not None:
                    call["height"] = int(request.height)
                if request.steps is not None:
                    call["num_inference_steps"] = int(request.steps)
                if request.guidance_scale is not None:
                    call["guidance_scale"] = float(request.guidance_scale)
                generator = self._seed_generator(request.seed)
                if generator is not None:
                    call["generator"] = generator
                calls.append(call)
            extra = prepared[0][0].extra if isinstance(prepared[0][0].extra, dict) else {}
            many: Dict[str, Any] = {}
            if extra.get("parallel_images") is not None:
                many["parallel"] = bool(extra["parallel_images"])
            if extra.get("cuda_cards") is not None:
                many["cuda_cards"] = extra["cuda_cards"]
            try:
                outputs = pipe.generate_many(calls, **many)
            except Exception as e:
                torch = sys.modules.get("torch")
                if torch is not None and isinstance(e, torch.cuda.OutOfMemoryError):
                    raise self._gpu_out_of_memory_error(pipe, calls[0], e) from e
                raise
            self._mark_pipeline_warm("t2i", pipe)
            assets = []
            for (request, memory_mode), output in zip(prepared, outputs):
                meta: Dict[str, Any] = {
                    "source": "diffusers",
                    "model_id": self._cfg.model_id,
                    "dtype": str(getattr(pipe, "dtype", "")),
                    "device": str(_pipe_compute_device(pipe)),
                    "memory_mode": memory_mode,
                    "parallel_denoisers": len(getattr(pipe, "denoisers", []) or [1]),
                }
                if lora_sig:
                    meta["lora_signature"] = lora_sig
                meta.update(_own_pipeline_facts(pipe))
                assets.append(
                    GeneratedAsset(
                        media_type="image",
                        data=self._png_bytes(output.images[0]),
                        mime_type="image/png",
                        metadata=meta,
                    )
                )
            return assets

    def _image_progress(
        self,
        request: Any,
        *,
        task: str,
        progress_callback: Optional[Callable[[int, Optional[int]], None]],
    ) -> Tuple[Optional[_OwnVideoProgress], Optional[Callable[[int, Optional[int]], None]]]:
        """An image run's progress relay, and the step callback the pipeline call gets.

        Event callbacks (`on_progress` and its aliases in `extra`) hear `start` before the prompt is
        encoded, `denoise` after each step and `decode` when the last step is done, as the video
        pipelines report; step callbacks (`progress_callback`, `_step_progress_callback` in `extra`)
        hear the steps. Before this, an image request's event callbacks heard nothing on this
        backend: a host saw its model load and then its finished image, with the steps unreported.
        (None, progress_callback) when nobody listens.
        """
        extra = request.extra if isinstance(request.extra, dict) else {}
        relay = _OwnVideoProgress(extra, task=task, step_callback=progress_callback, cancel_event=None)
        if not relay.event_callbacks and not relay.step_callbacks:
            return None, progress_callback
        requested = int(request.steps) if request.steps else 0

        def on_step(step: int, total: Optional[int]) -> None:
            count = int(total or requested or 0)
            relay("denoise", int(step), count)
            if count and int(step) >= count:
                relay("decode", count, count)

        return relay, on_step

    def generate_image(self, request: ImageGenerationRequest) -> GeneratedAsset:
        return self.generate_image_with_progress(request, progress_callback=None)

    def generate_image_with_progress(
        self,
        request: ImageGenerationRequest,
        progress_callback: Optional[Callable[[int, Optional[int]], None]] = None,
    ) -> GeneratedAsset:
        self._refuse_image_task_on_own_video_model()
        if not self._supports_backend_task("text_to_image"):
            raise CapabilityNotSupportedError(
                "This model is temporarily disabled for local Diffusers text_to_image generation."
            )
        with self._backend_lock:
            request, memory_mode = self.resolve_memory_request(request, task="text_to_image")
            request = self.normalize_image_generation_request(request)
            own_lora_files = self._own_pipeline_lora_files(request)
            pipe = self._get_or_load_pipeline("t2i", memory_mode=memory_mode)
            call_params = self._call_params.get("t2i")
            total_steps = int(request.steps) if request.steps is not None else None

            torch_dtype = getattr(pipe, "dtype", None)
            if torch_dtype is None:
                torch = _lazy_import_torch()
                device = self._effective_device(torch)
                torch_dtype = _torch_dtype_from_str(
                    torch, self._cfg.torch_dtype
                ) or _default_torch_dtype_for_device(torch, device)
            rapid_repo = self._maybe_apply_rapid_aio_transformer(
                pipe=pipe, extra=request.extra, torch_dtype=torch_dtype
            )
            if own_lora_files is not None:
                lora_sig, lora_specs = self._apply_own_pipeline_loras(pipe, own_lora_files)
            else:
                lora_sig, lora_specs = self._apply_loras(
                    kind="t2i",
                    pipe=pipe,
                    request_lora_adapters=request.lora_adapters,
                    extra=request.extra,
                )

            kwargs: Dict[str, Any] = {
                "prompt": request.prompt,
            }
            if request.negative_prompt is not None:
                kwargs["negative_prompt"] = request.negative_prompt
            if request.width is not None:
                kwargs["width"] = int(request.width)
            if request.height is not None:
                kwargs["height"] = int(request.height)
            if request.steps is not None:
                kwargs["num_inference_steps"] = int(request.steps)
            if request.guidance_scale is not None:
                if call_params is not None and "true_cfg_scale" in call_params:
                    kwargs["true_cfg_scale"] = float(request.guidance_scale)
                    # Some pipelines (e.g. Qwen Image) only enable CFG when a `negative_prompt`
                    # is provided (even an empty one). Make `guidance_scale` behave consistently.
                    if request.negative_prompt is None and (
                        call_params is None or "negative_prompt" in call_params
                    ):
                        kwargs["negative_prompt"] = " "
                else:
                    kwargs["guidance_scale"] = float(request.guidance_scale)
            gen = self._seed_generator(request.seed)
            if gen is not None:
                kwargs["generator"] = gen

            kwargs.update(_forward_extra_kwargs(request.extra, call_params=call_params))
            kwargs.update(_own_pipeline_card_kwargs(pipe, request.extra))
            relay, progress_callback = self._image_progress(
                request, task="text_to_image", progress_callback=progress_callback
            )
            if relay is not None:
                relay("start", 0, int(total_steps or 0))

            try:
                call_kwargs = dict(kwargs)
                if progress_callback is not None:
                    call_kwargs["__abstractvision_progress_callback"] = progress_callback
                    call_kwargs["__abstractvision_progress_total_steps"] = total_steps
                if _pipe_is_own(pipe) and request.cancel_event is not None:
                    call_kwargs["__abstractvision_cancel_event"] = request.cancel_event
                out, had_invalid_cast = self._pipe_call(pipe, call_kwargs)
            except Exception as e:
                out2 = self._maybe_retry_on_dtype_mismatch(
                    kind="t2i",
                    pipe=pipe,
                    kwargs=kwargs,
                    error=e,
                    progress_callback=progress_callback,
                    total_steps=total_steps,
                )
                if out2 is None:
                    raise
                out, had_invalid_cast = out2, False
            retried_fp32 = False
            images = getattr(out, "images", None)
            if not isinstance(images, list) or not images:
                raise ValueError("Diffusers pipeline returned no images")
            if self._is_probably_all_black_image(images[0]):
                out2 = self._maybe_retry_fp32_on_invalid_output(
                    kind="t2i",
                    pipe=pipe,
                    kwargs=kwargs,
                    progress_callback=progress_callback,
                    total_steps=total_steps,
                )
                if out2 is not None:
                    out = out2
                    retried_fp32 = True
                    images = getattr(out, "images", None)
                    if not isinstance(images, list) or not images:
                        raise ValueError("Diffusers pipeline returned no images")
            if self._is_probably_all_black_image(images[0]):
                raise ValueError(
                    "Diffusers produced an all-black image output. "
                    + (
                        "An automatic fp32 retry was attempted and it still produced an all-black image. "
                        if retried_fp32
                        else "Try setting torch_dtype=float32. "
                    )
                    + "Try increasing steps, adjusting guidance_scale, or use the stable-diffusion.cpp backend."
                )
            current_pipe = self._pipelines.get("t2i", pipe)
            self._mark_pipeline_warm("t2i", current_pipe)
            png = self._png_bytes(images[0])
            meta = {"source": "diffusers", "model_id": self._cfg.model_id}
            if rapid_repo:
                meta["rapid_aio_repo"] = rapid_repo
            if lora_sig:
                meta["lora_signature"] = lora_sig
                meta["requested_lora_adapters"] = lora_specs
                meta["applied_lora_adapters"] = lora_specs
            if retried_fp32:
                meta["retried_fp32"] = True
            if had_invalid_cast:
                meta["had_invalid_cast_warning"] = True
            try:
                current_pipe = self._pipelines.get("t2i", pipe)
                dtype = getattr(current_pipe, "dtype", None)
                device = _pipe_compute_device(current_pipe)
                if dtype is not None:
                    meta["dtype"] = str(dtype)
                if device is not None:
                    meta["device"] = str(device)
                offload_mode = _pipe_cpu_offload_mode(current_pipe)
                if offload_mode:
                    meta["cpu_offload"] = offload_mode
            except Exception:
                pass
            # The mode this run ran with, "default" included: a host reads it, never guesses it.
            meta["memory_mode"] = memory_mode
            if _pipe_is_own(current_pipe):
                meta.update(_own_pipeline_facts(current_pipe))
            return GeneratedAsset(
                media_type="image",
                data=png,
                mime_type="image/png",
                metadata=meta,
            )

    def edit_image(self, request: ImageEditRequest) -> GeneratedAsset:
        return self.edit_image_with_progress(request, progress_callback=None)

    def edit_image_with_progress(
        self,
        request: ImageEditRequest,
        progress_callback: Optional[Callable[[int, Optional[int]], None]] = None,
    ) -> GeneratedAsset:
        self._refuse_image_task_on_own_video_model()
        if not self._supports_backend_task("image_to_image"):
            raise CapabilityNotSupportedError(
                "This model is temporarily disabled for local Diffusers image_to_image generation."
            )
        with self._backend_lock:
            request, memory_mode = self.resolve_memory_request(request, task="image_to_image")
            request = self.normalize_image_edit_request(request)
            own_lora_files = self._own_pipeline_lora_files(request)
            if request.mask is not None:
                pipe = self._get_or_load_pipeline("inpaint", memory_mode=memory_mode)
                call_params = self._call_params.get("inpaint")
                kind = "inpaint"
            else:
                pipe = self._get_or_load_pipeline("i2i", memory_mode=memory_mode)
                call_params = self._call_params.get("i2i")
                kind = "i2i"

            total_steps = int(request.steps) if request.steps is not None else None

            torch_dtype = getattr(pipe, "dtype", None)
            if torch_dtype is None:
                torch = _lazy_import_torch()
                device = self._effective_device(torch)
                torch_dtype = _torch_dtype_from_str(
                    torch, self._cfg.torch_dtype
                ) or _default_torch_dtype_for_device(torch, device)
            rapid_repo = self._maybe_apply_rapid_aio_transformer(
                pipe=pipe, extra=request.extra, torch_dtype=torch_dtype
            )
            if own_lora_files is not None:
                lora_sig, lora_specs = self._apply_own_pipeline_loras(pipe, own_lora_files)
            else:
                lora_sig, lora_specs = self._apply_loras(
                    kind=kind,
                    pipe=pipe,
                    request_lora_adapters=request.lora_adapters,
                    extra=request.extra,
                )

            img = self._pil_from_bytes(request.image)
            own_pipeline = _pipe_is_own(pipe)
            if own_pipeline:
                # The source and the reference images, in order.
                image_input: Any = [img] + [
                    self._pil_from_bytes(_read_image_input(value))
                    for value in _reference_image_values(request.reference_images)
                ]
            else:
                image_input = (
                    [img] if request.mask is None and self._needs_list_wrapped_i2i_image(pipe) else img
                )
            kwargs: Dict[str, Any] = {"prompt": request.prompt, "image": image_input}
            if own_pipeline and "image_strength" in getattr(pipe, "edit_request_options", ()):
                # A pipeline on an MLX-Gen image package applies it or refuses it by name; the
                # command line's `--strength` arrives as `extra["strength"]`.
                strength = getattr(request, "image_strength", None)
                if strength is None and isinstance(request.extra, dict):
                    strength = request.extra.get("image_strength", request.extra.get("strength"))
                if strength is not None:
                    kwargs["image_strength"] = float(strength)
            # Some modern edit pipelines (notably Qwen Image Edit) default to ~1MP output when
            # `width`/`height` are omitted, which can blow up memory unexpectedly. When the pipeline
            # supports explicit `width`/`height` and the caller didn't supply them, default to the
            # input image dimensions. A pipeline of our own sizes its canvas from the first image.
            try:
                extra = request.extra if isinstance(request.extra, dict) else {}
                wants_width = not own_pipeline and (call_params is None or "width" in call_params)
                wants_height = not own_pipeline and (call_params is None or "height" in call_params)
                has_width = isinstance(extra, dict) and extra.get("width") is not None
                has_height = isinstance(extra, dict) and extra.get("height") is not None
                in_w, in_h = img.size
                if wants_width and not has_width:
                    kwargs["width"] = int(in_w)
                if wants_height and not has_height:
                    kwargs["height"] = int(in_h)
            except Exception:
                pass
            if request.mask is not None:
                kwargs["mask_image"] = self._pil_from_bytes(request.mask)
            if request.negative_prompt is not None:
                kwargs["negative_prompt"] = request.negative_prompt
            if request.steps is not None:
                kwargs["num_inference_steps"] = int(request.steps)
            if request.guidance_scale is not None:
                if call_params is not None and "true_cfg_scale" in call_params:
                    kwargs["true_cfg_scale"] = float(request.guidance_scale)
                    if request.negative_prompt is None and (
                        call_params is None or "negative_prompt" in call_params
                    ):
                        kwargs["negative_prompt"] = " "
                else:
                    kwargs["guidance_scale"] = float(request.guidance_scale)
            gen = self._seed_generator(request.seed)
            if gen is not None:
                kwargs["generator"] = gen

            kwargs.update(_forward_extra_kwargs(request.extra, call_params=call_params))
            kwargs.update(_own_pipeline_card_kwargs(pipe, request.extra))
            relay, progress_callback = self._image_progress(
                request, task="image_to_image", progress_callback=progress_callback
            )
            if relay is not None:
                relay("start", 0, int(total_steps or 0))

            try:
                call_kwargs = dict(kwargs)
                if progress_callback is not None:
                    call_kwargs["__abstractvision_progress_callback"] = progress_callback
                    call_kwargs["__abstractvision_progress_total_steps"] = total_steps
                if _pipe_is_own(pipe) and request.cancel_event is not None:
                    call_kwargs["__abstractvision_cancel_event"] = request.cancel_event
                out, had_invalid_cast = self._pipe_call(pipe, call_kwargs)
            except Exception as e:
                out2 = self._maybe_retry_on_dtype_mismatch(
                    kind=kind,
                    pipe=pipe,
                    kwargs=kwargs,
                    error=e,
                    progress_callback=progress_callback,
                    total_steps=total_steps,
                )
                if out2 is None:
                    raise
                out, had_invalid_cast = out2, False
            retried_fp32 = False
            images = getattr(out, "images", None)
            if not isinstance(images, list) or not images:
                raise ValueError("Diffusers pipeline returned no images")
            if self._is_probably_all_black_image(images[0]):
                kind = "inpaint" if request.mask is not None else "i2i"
                out2 = self._maybe_retry_fp32_on_invalid_output(
                    kind=kind,
                    pipe=pipe,
                    kwargs=kwargs,
                    progress_callback=progress_callback,
                    total_steps=total_steps,
                )
                if out2 is not None:
                    out = out2
                    retried_fp32 = True
                    images = getattr(out, "images", None)
                    if not isinstance(images, list) or not images:
                        raise ValueError("Diffusers pipeline returned no images")
            if self._is_probably_all_black_image(images[0]):
                raise ValueError(
                    "Diffusers produced an all-black image output. "
                    + (
                        "An automatic fp32 retry was attempted and it still produced an all-black image. "
                        if retried_fp32
                        else "Try setting torch_dtype=bfloat16 (recommended on MPS) or torch_dtype=float32. "
                    )
                    + "Try increasing steps, adjusting guidance_scale, or use the stable-diffusion.cpp backend."
                )
            current_pipe = self._pipelines.get(kind, pipe)
            self._mark_pipeline_warm(kind, current_pipe)
            png = self._png_bytes(images[0])
            meta = {"source": "diffusers", "model_id": self._cfg.model_id}
            if rapid_repo:
                meta["rapid_aio_repo"] = rapid_repo
            if lora_sig:
                meta["lora_signature"] = lora_sig
                meta["requested_lora_adapters"] = lora_specs
                meta["applied_lora_adapters"] = lora_specs
            if retried_fp32:
                meta["retried_fp32"] = True
            if had_invalid_cast:
                meta["had_invalid_cast_warning"] = True
            try:
                current_pipe = self._pipelines.get(kind, pipe)
                dtype = getattr(current_pipe, "dtype", None)
                device = _pipe_compute_device(current_pipe)
                if dtype is not None:
                    meta["dtype"] = str(dtype)
                if device is not None:
                    meta["device"] = str(device)
                offload_mode = _pipe_cpu_offload_mode(current_pipe)
                if offload_mode:
                    meta["cpu_offload"] = offload_mode
            except Exception:
                pass
            # The mode this run ran with, "default" included: a host reads it, never guesses it.
            meta["memory_mode"] = memory_mode
            if _pipe_is_own(current_pipe):
                meta.update(_own_pipeline_facts(current_pipe))
            return GeneratedAsset(
                media_type="image",
                data=png,
                mime_type="image/png",
                metadata=meta,
            )

    def generate_angles(self, request: MultiAngleRequest) -> list[GeneratedAsset]:
        raise CapabilityNotSupportedError(
            "HuggingFaceDiffusersVisionBackend does not implement multi-view generation."
        )

    def generate_video(self, request: VideoGenerationRequest) -> GeneratedAsset:
        return self.generate_video_with_progress(request, progress_callback=None)

    def generate_video_with_progress(
        self,
        request: VideoGenerationRequest,
        progress_callback: Optional[Callable[[int, Optional[int]], None]] = None,
    ) -> GeneratedAsset:
        if self._own_video_tasks():
            return self._generate_own_video(
                request, task="text_to_video", progress_callback=progress_callback
            )
        if not self._supports_backend_task("text_to_video"):
            raise CapabilityNotSupportedError(
                "Local Diffusers text_to_video is experimental and temporarily disabled for this model."
            )
        with self._backend_lock:
            request, memory_mode = self.resolve_memory_request(request, task="text_to_video")
            pipe = self._get_or_load_pipeline("t2v", memory_mode=memory_mode)
            call_params = self._call_params.get("t2v")
            total_steps = int(request.steps) if request.steps is not None else None

            kwargs: Dict[str, Any] = {
                "prompt": request.prompt,
            }
            if request.negative_prompt is not None:
                kwargs["negative_prompt"] = request.negative_prompt
            if request.width is not None:
                kwargs["width"] = int(request.width)
            if request.height is not None:
                kwargs["height"] = int(request.height)
            if request.num_frames is not None:
                kwargs["num_frames"] = int(request.num_frames)
            if request.steps is not None:
                kwargs["num_inference_steps"] = int(request.steps)
            if request.guidance_scale is not None:
                kwargs["guidance_scale"] = float(request.guidance_scale)
            if call_params is None or "output_type" in call_params:
                kwargs["output_type"] = "pil"
            gen = self._seed_generator(request.seed)
            if gen is not None:
                kwargs["generator"] = gen

            kwargs.update(_forward_extra_kwargs(request.extra, call_params=call_params))

            try:
                call_kwargs = dict(kwargs)
                if progress_callback is not None:
                    call_kwargs["__abstractvision_progress_callback"] = progress_callback
                    call_kwargs["__abstractvision_progress_total_steps"] = total_steps
                out, _had_invalid_cast = self._pipe_call(pipe, call_kwargs)
            except Exception as e:
                out2 = self._maybe_retry_on_dtype_mismatch(
                    kind="t2v",
                    pipe=pipe,
                    kwargs=kwargs,
                    error=e,
                    progress_callback=progress_callback,
                    total_steps=total_steps,
                )
                if out2 is None:
                    raise
                out = out2

            frames = self._video_frames(out)
            fps = max(1, int(request.fps)) if request.fps is not None else 8
            # ffmpeg on PATH, else the one `imageio-ffmpeg` carries, else PyAV.
            mp4, export = video_export.encode_mp4(frames, fps)
            current_pipe = self._pipelines.get("t2v", pipe)
            self._mark_pipeline_warm("t2v", current_pipe)
            meta: Dict[str, Any] = {
                "source": "diffusers",
                "model_id": self._cfg.model_id,
                "fps": fps,
                "frame_count": len(frames),
                "encoder": export.get("encoder"),
                "video_codec": export.get("video_codec"),
            }
            try:
                width, height = frames[0].size
                meta["width"] = int(width)
                meta["height"] = int(height)
            except Exception:
                pass
            try:
                current_pipe = self._pipelines.get("t2v", pipe)
                dtype = getattr(current_pipe, "dtype", None)
                device = _pipe_compute_device(current_pipe)
                if dtype is not None:
                    meta["dtype"] = str(dtype)
                if device is not None:
                    meta["device"] = str(device)
                offload_mode = _pipe_cpu_offload_mode(current_pipe)
                if offload_mode:
                    meta["cpu_offload"] = offload_mode
            except Exception:
                pass
            # The mode this run ran with, "default" included: a host reads it, never guesses it.
            meta["memory_mode"] = memory_mode
            if _pipe_is_own(current_pipe):
                meta.update(_own_pipeline_facts(current_pipe))
            return GeneratedAsset(
                media_type="video",
                data=mp4,
                mime_type="video/mp4",
                metadata=meta,
            )

    def image_to_video(self, request: ImageToVideoRequest) -> GeneratedAsset:
        return self.image_to_video_with_progress(request, progress_callback=None)

    def image_to_video_with_progress(
        self,
        request: ImageToVideoRequest,
        progress_callback: Callable[[int, int | None], None] | None = None,
    ) -> GeneratedAsset:
        if self._own_video_tasks():
            return self._generate_own_video(
                request, task="image_to_video", progress_callback=progress_callback
            )
        raise CapabilityNotSupportedError(
            "HuggingFaceDiffusersVisionBackend implements local image_to_video for MiniMax-H3 and "
            "Wan 2.2 only."
        )
