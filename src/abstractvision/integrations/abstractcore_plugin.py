from __future__ import annotations

import dataclasses
import functools
import hashlib
import importlib.util
import inspect
import ipaddress
import logging
import os
import shlex
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, TypeVar, Union
from urllib.parse import urlparse

from ..artifacts import RuntimeArtifactStoreAdapter, get_artifact_id, is_artifact_ref
from ..backends.base_backend import OPTIONAL_REQUEST_FIELDS, VisionBackend, option_is_set
from ..backends.huggingface_diffusers import HuggingFaceDiffusersVisionBackend
from ..backends.mflux import MFluxVisionBackend
from ..backends.openai_compatible import OpenAICompatibleVisionBackend, looks_like_openai_api
from ..backends.stable_diffusion_cpp import StableDiffusionCppVisionBackend
from ..errors import AbstractVisionError, CapabilityNotSupportedError
from ..prompt_enhancement import ENHANCE_PROMPT_FIELD as _ENHANCE_PROMPT
from ..prompt_enhancement import PromptEnhancer
from ..types import (
    MEMORY_MODE_DEFAULT,
    ImageEditRequest,
    ImageGenerationRequest,
    ImageToVideoRequest,
    ImageUpscaleRequest,
    ProviderAdapterInfo,
    ProviderModelInfo,
    VideoGenerationRequest,
    VideoToVideoRequest,
    VideoUpscaleRequest,
)
from ..vision_manager import VisionManager

logger = logging.getLogger(__name__)

_DEFAULT_LOCAL_DIFFUSERS_MODEL_ID = "runwayml/stable-diffusion-v1-5"
_DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
_DEFAULT_OPENAI_IMAGE_MODEL_ID = "gpt-image-1"
_PROVIDER_RAW_MAX_DEPTH = 4
_PROVIDER_RAW_MAX_ITEMS = 50
_PROVIDER_RAW_MAX_STRING = 4096
_OPENAI_COMPATIBLE_BACKEND_KINDS = {
    "openai_compatible",
    "openai-compatible",
    "proxy",
}
_MLX_GEN_BACKEND_ALIASES = {"mflux", "m-flux", "mlx-gen", "mlxgen"}
_LOCAL_RESIDENCY_BACKEND_KINDS = {"diffusers", "mlx-gen", "mflux", "sdcpp"}
_RESIDENCY_TASK_ALIASES = {
    "text_to_image": "text_to_image",
    "text-to-image": "text_to_image",
    "t2i": "text_to_image",
    "image_generation": "text_to_image",
    "image-generation": "text_to_image",
    "image_to_image": "image_to_image",
    "image-to-image": "image_to_image",
    "i2i": "image_to_image",
    "image_edit": "image_to_image",
    "image-edit": "image_to_image",
    "image_upscale": "image_upscale",
    "image-upscale": "image_upscale",
    "upscale": "image_upscale",
    "upscale_image": "image_upscale",
    "super_resolution": "image_upscale",
    "super-resolution": "image_upscale",
    "text_to_video": "text_to_video",
    "text-to-video": "text_to_video",
    "t2v": "text_to_video",
    "video_generation": "text_to_video",
    "video-generation": "text_to_video",
    "image_to_video": "image_to_video",
    "image-to-video": "image_to_video",
    "i2v": "image_to_video",
    "video_to_video": "video_to_video",
    "video-to-video": "video_to_video",
    "v2v": "video_to_video",
    "video_upscale": "video_upscale",
    "video-upscale": "video_upscale",
    "upscale_video": "video_upscale",
    "video_restoration": "video_upscale",
    "video-restoration": "video_upscale",
}


def _env(key: str, default: Optional[str] = None) -> Optional[str]:
    v = os.environ.get(str(key), None)
    if v is None:
        return default
    s = str(v).strip()
    return s if s else default


def _env_first(*keys: str, default: Optional[str] = None) -> Optional[str]:
    for key in keys:
        v = _env(str(key))
        if v is not None:
            return v
    return default


def _optional_positive_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        parsed = float(value)
    except Exception:
        return None
    return parsed if parsed > 0 else None


def _strip_openai_model_prefixes(value: Any) -> str:
    model = str(value or "").strip()
    while "/" in model:
        head, tail = model.split("/", 1)
        if head.strip().lower().replace("_", "-") in {"openai", "openai-compatible"}:
            model = tail.strip()
            continue
        break
    return model


def _env_bool(key: str, default: bool = False) -> bool:
    v = _env(key)
    if v is None:
        return bool(default)
    return str(v).strip().lower() in {"1", "true", "yes", "on"}


def _split_multi_value(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return [str(item).strip() for item in value if str(item).strip()]
    text = str(value).strip()
    if not text:
        return []
    for separator in (";", ","):
        text = text.replace(separator, "\n")
    return [part.strip() for part in text.splitlines() if part.strip()]


def _owner_cfg(owner: Any, key: str) -> Optional[str]:
    try:
        cfg = getattr(owner, "config", None)
        if isinstance(cfg, dict):
            v = cfg.get(key)
            if v is None:
                return None
            s = str(v).strip()
            return s if s else None
    except Exception:
        return None
    return None


def _owner_cfg_bool(owner: Any, key: str, default: bool = False) -> bool:
    v = _owner_cfg(owner, key)
    if v is None:
        return bool(default)
    return str(v).strip().lower() in {"1", "true", "yes", "on"}


def _openai_api_key() -> Optional[str]:
    return _env("OPENAI_API_KEY")


def _internet_override_flags() -> tuple[bool, bool]:
    return (
        _env_bool("ABSTRACTVISION_ASSUME_OFFLINE", False)
        or _env_bool("ABSTRACTCORE_ASSUME_OFFLINE", False),
        _env_bool("ABSTRACTVISION_ASSUME_ONLINE", False)
        or _env_bool("ABSTRACTCORE_ASSUME_ONLINE", False),
    )


def _host_is_local(host: Optional[str]) -> bool:
    host_s = str(host or "").strip().lower()
    if not host_s:
        return False
    if host_s in {"localhost", "127.0.0.1", "::1"} or host_s.endswith(".local"):
        return True
    try:
        ip = ipaddress.ip_address(host_s)
    except ValueError:
        return False
    return bool(ip.is_loopback or ip.is_private or ip.is_link_local)


def _catalog_host_port(base_url: Optional[str]) -> tuple[Optional[str], Optional[int]]:
    url = str(base_url or "").strip()
    if not url:
        url = _DEFAULT_OPENAI_BASE_URL
    parsed = urlparse(url)
    host = parsed.hostname
    if not host:
        return None, None
    port = parsed.port
    if port is None:
        port = 443 if str(parsed.scheme or "").lower() == "https" else 80
    return host, int(port)


def _catalog_endpoint_reachable(base_url: Optional[str]) -> bool:
    host, port = _catalog_host_port(base_url)
    if not host or port is None:
        return False
    if _host_is_local(host):
        return True

    assume_offline, assume_online = _internet_override_flags()
    if assume_offline:
        return False
    if assume_online:
        return True
    try:
        with socket.create_connection((host, int(port)), timeout=0.5):
            return True
    except Exception:
        return False


def _remote_provider_catalog_enabled(
    provider_id: Optional[str],
    *,
    base_url: Optional[str],
    api_key: Optional[str],
) -> bool:
    provider = str(provider_id or "").strip().lower().replace("_", "-")
    if provider == "openai":
        if not str(api_key or "").strip():
            return False
        return _catalog_endpoint_reachable(base_url or _DEFAULT_OPENAI_BASE_URL)
    if provider == "openai-compatible":
        if not str(base_url or "").strip():
            return False
        return _catalog_endpoint_reachable(base_url)
    return True


def _backend_catalog_enabled(owner: Any, provider_id: Optional[str], backend: Any) -> bool:
    provider = str(provider_id or "").strip().lower().replace("_", "-")
    if provider not in {"openai", "openai-compatible"}:
        return True
    cfg = getattr(backend, "_cfg", None)
    base_url = getattr(cfg, "base_url", None)
    api_key = getattr(cfg, "api_key", None)
    if api_key is None:
        api_key = _owner_cfg(owner, "vision_api_key") or _openai_api_key()
    return _remote_provider_catalog_enabled(provider, base_url=base_url, api_key=api_key)

def _mflux_weights_present() -> bool:
    """Return True when MLX-Gen preset weights appear to be downloaded locally."""
    try:
        from ..model_cache import (
            default_hf_cache_root,
            default_legacy_model_root,
            framework_hf_cache_roots,
            resolve_hf_repo_snapshot,
        )
        from ..model_downloads import looks_like_hf_repo_id, model_presets
    except Exception:
        return False
    cache_root = str(default_hf_cache_root())
    legacy_root = default_legacy_model_root()
    for preset in model_presets(target="mlx", engine="mlx-gen", include_non_8bit=True):
        local_dir = legacy_root / preset.local_dir_name
        try:
            candidate_repo_ids = [preset.repo_id]
            for alias in preset.aliases or ():
                if looks_like_hf_repo_id(alias) and alias not in candidate_repo_ids:
                    candidate_repo_ids.append(alias)
            for repo_id in candidate_repo_ids:
                if resolve_hf_repo_snapshot(
                    repo_id,
                    cache_dir=cache_root,
                    require_weight_files=True,
                    extra_roots=framework_hf_cache_roots(),
                ) is not None:
                    return True
            if local_dir.is_dir() and any(local_dir.rglob("*.safetensors")):
                return True
        except Exception:
            continue
    return False


def _mlx_gen_runtime_supported_platform() -> bool:
    return sys.platform in {"darwin", "linux"}


def _runtime_installed(provider: str) -> bool | None:
    p = str(provider or "").strip().lower().replace("_", "-")
    if not p:
        return None
    if p in {"openai", "openai-compatible"}:
        return True
    if p in {"huggingface", "diffusers", "hf"}:
        # Diffusers backends require both diffusers and torch.
        return importlib.util.find_spec("diffusers") is not None and importlib.util.find_spec("torch") is not None
    if p in _MLX_GEN_BACKEND_ALIASES:
        if not _mlx_gen_runtime_supported_platform():
            return False
        return (
            (importlib.util.find_spec("mflux") is not None or importlib.util.find_spec("mlxgen") is not None)
            and importlib.util.find_spec("mlx") is not None
        )
    if p in {"sdcpp", "stable-diffusion.cpp", "stable-diffusion-cpp", "stable_diffusion_cpp"}:
        return importlib.util.find_spec("stable_diffusion_cpp") is not None
    return None


def _configured_openai_base_url(owner: Any) -> Optional[str]:
    return _owner_cfg(owner, "vision_base_url") or _env("OPENAI_BASE_URL")


def _base_url_implies_openai_compatible(base_url: Any) -> bool:
    return bool(str(base_url or "").strip()) and not looks_like_openai_api(str(base_url or ""))


def _truncate_string(value: str) -> str:
    if len(value) <= _PROVIDER_RAW_MAX_STRING:
        return value
    # #TRUNCATION: keep provider catalog raw metadata bounded for Core route payloads.
    return value[:_PROVIDER_RAW_MAX_STRING] + "...<truncated>"


def _json_safe_provider_value(value: Any, *, depth: int = 0) -> Any:
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, str):
        return _truncate_string(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if value == value and value not in {float("inf"), float("-inf")} else str(value)
    if isinstance(value, dict):
        if depth >= _PROVIDER_RAW_MAX_DEPTH:
            return {"__truncated__": "max_depth"}
        out: Dict[str, Any] = {}
        for idx, (k, v) in enumerate(value.items()):
            if idx >= _PROVIDER_RAW_MAX_ITEMS:
                # #TRUNCATION: keep provider catalog raw metadata bounded for Core route payloads.
                out["__truncated__"] = f"kept first {_PROVIDER_RAW_MAX_ITEMS} items"
                break
            out[_truncate_string(str(k))] = _json_safe_provider_value(v, depth=depth + 1)
        return out
    if isinstance(value, (list, tuple, set)):
        if depth >= _PROVIDER_RAW_MAX_DEPTH:
            return [{"__truncated__": "max_depth"}]
        out_list: List[Any] = []
        for idx, item in enumerate(value):
            if idx >= _PROVIDER_RAW_MAX_ITEMS:
                # #TRUNCATION: keep provider catalog raw metadata bounded for Core route payloads.
                out_list.append({"__truncated__": f"kept first {_PROVIDER_RAW_MAX_ITEMS} items"})
                break
            out_list.append(_json_safe_provider_value(item, depth=depth + 1))
        return out_list
    return _truncate_string(str(value))


def _provider_model_to_dict(info: ProviderModelInfo) -> Dict[str, Any]:
    raw = _json_safe_provider_value(info.raw if isinstance(info.raw, dict) else {})
    raw_obj = raw if isinstance(raw, dict) else {}
    provider = ""
    for key in ("provider", "provider_id", "provider_name", "backend", "engine_id", "owned_by"):
        value = raw_obj.get(key)
        if isinstance(value, str) and value.strip():
            provider = value.strip()
            break
    if not provider and info.owned_by is not None:
        provider = str(info.owned_by).strip()
    routed_model = ""
    for key in ("routed_model", "routing_model"):
        value = raw_obj.get(key)
        if isinstance(value, str) and value.strip():
            routed_model = value.strip()
            break
    model_value = raw_obj.get("model")
    if not isinstance(model_value, str) or not model_value.strip():
        model_value = routed_model or str(info.id)
    item = {
        "id": str(info.id),
        "model": str(model_value).strip(),
        "provider": provider or None,
        "routed_model": routed_model or None,
        "object": str(info.object) if info.object is not None else None,
        "created": int(info.created) if isinstance(info.created, int) else None,
        "owned_by": str(info.owned_by) if info.owned_by is not None else None,
        "capabilities": [str(c) for c in info.capabilities],
        "raw": raw_obj,
    }
    for key in ("parameter_defaults", "parameter_constraints", "parameters"):
        value = raw_obj.get(key)
        if isinstance(value, dict):
            item[key] = value
    return item


def _provider_adapter_to_dict(info: ProviderAdapterInfo) -> Dict[str, Any]:
    raw = _json_safe_provider_value(info.raw if isinstance(info.raw, dict) else {})
    raw_obj = raw if isinstance(raw, dict) else {}
    provider = ""
    for key in ("provider", "provider_id", "provider_name", "backend", "engine_id"):
        value = raw_obj.get(key)
        if isinstance(value, str) and value.strip():
            provider = value.strip()
            break
    return {
        "id": str(info.id),
        "adapter": str(info.id),
        "provider": provider or None,
        "repo_id": str(info.repo_id).strip() if info.repo_id is not None else None,
        "base_models": [str(value) for value in info.base_models],
        "compatible_models": [str(value) for value in info.compatible_models],
        "compatible_tasks": [str(value) for value in info.compatible_tasks],
        "suggested_target_roles": [str(value) for value in info.suggested_target_roles],
        "raw": raw_obj,
    }


def _backend_supports_provider_catalog(backend: Any) -> bool:
    # The base answer is "no catalog": a backend has one when it defines its own.
    return type(backend).list_provider_models is not VisionBackend.list_provider_models


# THE VISION BACKENDS ARE CATALOGUED TOGETHER, NOT ONE AFTER ANOTHER.
#
# A vision catalog fans out over backends that share nothing: one HTTP GET to a
# remote /models, one scan of the local MLX weight cache, one diffusers probe.
# Serially they add up -- measured on a cold process, the mlx-gen filesystem
# scan alone was 5.22s of wall (cProfile, cumulative) sitting behind a remote
# probe worth several seconds more. Together the catalog costs the SLOWEST
# backend instead of the sum.
#
# Safe to thread: every backend here is a DISTINCT object, and each is either
# freshly constructed by `_make_*_backend` for this call or the owner's single
# cached backend, which the catalog only reads. The remote path is a stateless
# urlopen; the mflux path reads constant module-level lookup tables and the
# filesystem, its one cache being an `lru_cache` (internally locked, and the
# builder is idempotent).
#
# Order is preserved: outcomes come back positionally, so the merged catalog is
# byte-identical to the serial one -- including which backend wins a duplicate
# (provider, model) key, and which error becomes `last_error`.
_VISION_CATALOG_MAX_WORKERS = 6


def _probe_backends_concurrently(
    owner: Any,
    backends: list[tuple[Any, Optional[str]]],
    injected_backend: bool,
    *,
    task: Optional[str],
) -> List[Dict[str, Any]]:
    """Catalog every backend at once; return one outcome per backend, in order.

    Each outcome is ``{}`` (backend has no catalog), ``{"skipped": True}``
    (remote catalog disabled), ``{"attempted": True, "models": [...]}`` or
    ``{"attempted": True, "error": exc}`` -- the same four cases the serial
    loop distinguished.
    """

    def _catalog_one(index: int) -> Dict[str, Any]:
        backend, provider = backends[index]
        if not (injected_backend and index == 0) and not _backend_catalog_enabled(owner, provider, backend):
            return {"skipped": True}
        if not _backend_supports_provider_catalog(backend):
            return {}
        try:
            return {"attempted": True, "models": list(backend.list_provider_models(task=task) or [])}
        except Exception as exc:  # noqa: BLE001 - mirrors the serial except branch
            return {"attempted": True, "error": exc}

    if not backends:
        return []
    if len(backends) == 1:
        return [_catalog_one(0)]

    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=min(len(backends), _VISION_CATALOG_MAX_WORKERS)) as pool:
        return list(pool.map(_catalog_one, range(len(backends))))


# The methods the plugin calls on every backend it holds; `VisionBackend` provides them all.
_BACKEND_CONTRACT_METHODS = (
    "has_loaded_model",
    "preload",
    "unload",
    "supported_memory_modes",
    "list_provider_models",
    "list_provider_adapters",
)


def _require_backend_contract(backend: Any) -> None:
    """Refuse an injected backend that lacks a method the plugin calls on every backend."""
    missing = [name for name in _BACKEND_CONTRACT_METHODS if not callable(getattr(backend, name, None))]
    if missing:
        raise TypeError(
            f"The injected vision backend {type(backend).__name__} lacks {', '.join(missing)}, which the "
            "AbstractVision plugin calls on every backend. Inherit "
            "abstractvision.backends.base_backend.VisionBackend, which provides them."
        )


def _provider_id_for_backend(backend: Any) -> Optional[str]:
    if isinstance(backend, MFluxVisionBackend):
        return "mlx-gen"
    if isinstance(backend, HuggingFaceDiffusersVisionBackend):
        return "huggingface"
    if isinstance(backend, StableDiffusionCppVisionBackend):
        return "sdcpp"
    if isinstance(backend, OpenAICompatibleVisionBackend):
        return "openai" if looks_like_openai_api(backend._cfg.base_url) else "openai-compatible"
    return None


def _canonical_backend_kind(value: Any) -> Optional[str]:
    provider = str(value or "").strip().lower().replace("_", "-")
    if not provider:
        return None
    if provider in {"huggingface", "hf", "diffusers", "hf-diffusers"}:
        return "diffusers"
    if provider in _MLX_GEN_BACKEND_ALIASES:
        return "mlx-gen"
    if provider in {
        "sdcpp",
        "sd-cpp",
        "stable-diffusion.cpp",
        "stable-diffusion-cpp",
        "stable-diffusion-cpp-python",
        "stable_diffusion_cpp",
    }:
        return "sdcpp"
    if provider in {"openai", "remote"}:
        return "openai"
    if provider in _OPENAI_COMPATIBLE_BACKEND_KINDS:
        return "openai-compatible"
    return provider


def _canonical_provider_for_backend_kind(backend_kind: Optional[str]) -> Optional[str]:
    kind = _canonical_backend_kind(backend_kind)
    if kind == "diffusers":
        return "huggingface"
    return kind


def _canonical_load_id(backend_kind: Optional[str], model_id: Optional[str]) -> str:
    kind = _canonical_backend_kind(backend_kind) or "unknown"
    model = str(model_id or "").strip()
    return f"{kind}/{model}" if model else f"{kind}/default"


def _normalize_residency_task(value: Any) -> Optional[str]:
    raw = str(value or "").strip().lower().replace(" ", "_")
    if not raw:
        return None
    task = _RESIDENCY_TASK_ALIASES.get(raw)
    if task is None:
        raise AbstractVisionError(
            f"Unsupported residency task {value!r}. Use 'text_to_image', 'image_to_image', 'image_upscale', 'text_to_video', 'image_to_video', 'video_to_video', or 'video_upscale'."
        )
    return task


def _shared_repository_for_diffusers(model_id: str) -> Optional[str]:
    """The repository a model name selects when the catalog serves that repository on both MLX-Gen and
    Diffusers, as the catalog spells it; None for any other name.

    Every spelling the catalog accepts counts: its key, the repository id in any letter case, an alias.
    A key that selects a prepared package still names the repository the package was made from; the
    package's own id names the package.
    """
    from ..model_capabilities import VisionModelCapabilitiesRegistry
    from ..model_downloads import find_model_preset

    requested = str(model_id or "").strip()
    try:
        preset = find_model_preset(requested, target="mlx", engine="mlx-gen", require_8bit=False)
        package = str(preset.repo_id).strip()
        spelled = requested.lower().replace("_", "-")
        names_package = spelled in {package.lower(), package.rsplit("/", 1)[-1].lower()}
        repository = package if names_package else str(preset.upstream_repo_id or package).strip()
        spec = VisionModelCapabilitiesRegistry().get(repository)
    except (ValueError, AbstractVisionError):
        # Not a catalog name, or a repository the catalog has no entry for.
        return None
    repo_id = repository.lower()
    # A row limited to some host profiles (`profiles`, e.g. the Diffusers rows of the image packages
    # on NVIDIA cards) does not exist on a host of another profile.
    from ..model_downloads import local_model_profile

    host = local_model_profile()
    engines = {
        str(download.engine).strip().lower(): str(download.repo_id).strip()
        for download in spec.downloads
        if str(download.repo_id).strip().lower() == repo_id
        and (not getattr(download, "profiles", None) or host in download.profiles)
    }
    if "mlx-gen" not in engines:
        return None
    # The Diffusers backend runs the video models (MiniMax-H3, Wan 2.2) on NVIDIA cards. Elsewhere their
    # repositories are not shared: a name keeps binding to MLX-Gen, which names what to download.
    tasks = set(getattr(spec, "tasks", None) or ())
    if host != "cuda" and tasks and tasks <= {"text_to_video", "image_to_video"}:
        return None
    return engines.get("diffusers")


def _has_local_mflux_preset(model_id: str) -> bool:
    if not _mlx_gen_runtime_supported_platform():
        return False
    try:
        from ..model_cache import (
            default_hf_cache_root,
            default_legacy_model_root,
            framework_hf_cache_roots,
            resolve_hf_repo_snapshot,
        )
        from ..model_downloads import find_model_preset, looks_like_hf_repo_id

        preset = find_model_preset(str(model_id), target="mlx", engine="mlx-gen", require_8bit=False)
        # A cached repository that the Diffusers route also serves binds to MLX-Gen only where the
        # MLX-Gen runtime is installed; a repository only MLX-Gen serves keeps binding to it, so a
        # missing runtime is reported by the backend that needs it.
        if not _runtime_installed("mlx-gen") and _shared_repository_for_diffusers(model_id):
            return False
        candidate_repo_ids = [preset.repo_id]
        for alias in preset.aliases or ():
            if looks_like_hf_repo_id(alias) and alias not in candidate_repo_ids:
                candidate_repo_ids.append(alias)
        for repo_id in candidate_repo_ids:
            if resolve_hf_repo_snapshot(
                repo_id,
                cache_dir=str(default_hf_cache_root()),
                require_weight_files=True,
                extra_roots=framework_hf_cache_roots(),
            ) is not None:
                return True
        local_dir = default_legacy_model_root() / preset.local_dir_name
        return local_dir.exists() and any(local_dir.rglob("*.safetensors"))
    except Exception:
        return False


def _is_known_mflux_model_alias(model_id: str) -> bool:
    if not _mlx_gen_runtime_supported_platform():
        return False
    try:
        from ..model_downloads import find_model_preset

        find_model_preset(str(model_id), target="mlx", engine="mlx-gen", require_8bit=False)
        return True
    except Exception:
        return False


def _canonical_mflux_model_id(model_id: Optional[str]) -> Optional[str]:
    s = str(model_id or "").strip()
    if not s:
        return None
    try:
        from ..model_downloads import find_model_preset

        preset = find_model_preset(s, target="mlx", engine="mlx-gen", require_8bit=False)
        requested = s.lower().replace("_", "-")
        repo_id = str(preset.repo_id or "").strip()
        repo = repo_id.lower().replace("_", "-")
        repo_tail = repo.rsplit("/", 1)[-1] if repo else ""
        upstream = str(preset.upstream_repo_id or "").strip().lower().replace("_", "-")
        if repo and requested in {repo, repo_tail}:
            return repo_id
        # Keep explicit q4/q8/bf16, legacy, dated, and exact download-repo selectors
        # intact so routed backends do not collapse distinct cached variants.
        if requested == str(preset.key).strip().lower().replace("_", "-"):
            return str(preset.key)
        if upstream and requested == upstream:
            from ..backends.mflux import MFluxVisionBackend

            # A source id the backend resolves to its own cached snapshot reaches it unchanged.
            if MFluxVisionBackend._cached_source_snapshot(s) is not None:
                return s
            return str(preset.key)
        if any(
            token in requested
            for token in ("q8", "8bit", "q4", "4bit", "bf16", "16bit", "legacy", "2509", "2511")
        ):
            return s
        if "/" in requested:
            return s
        return str(preset.key)
    except Exception:
        return s


def _read_bytes_from_path(path: Union[str, Path]) -> bytes:
    p = Path(str(path)).expanduser()
    return p.read_bytes()


# Fields passed positionally or resolved by the facade itself, never as keyword pass-through.
_FACADE_HANDLED_FIELDS = frozenset({"prompt", "image", "mask", "reference_images", "video"})
# Video-only keywords an image call refuses, rather than passing them on in `extra`.
_REFUSED_ON_IMAGE_CALLS = {
    ImageGenerationRequest: frozenset({"guidance_2"}),
    ImageEditRequest: frozenset({"guidance_2", "control_image", "control_strength"}),
}


def _request_kwarg_names(request_cls: Any) -> set:
    """The keyword options a facade method forwards as typed request fields: the request's own."""
    names = {field.name for field in dataclasses.fields(request_cls)} - _FACADE_HANDLED_FIELDS
    if request_cls is ImageToVideoRequest:
        names.add("prompt")
    return names


def _refuse_misplaced_typed_options(request_cls: Any, kwargs: Mapping[str, Any], *, method: str) -> None:
    """Refuse what the call's request type cannot take and no backend would read from `extra`.

    That is `guidance_2` on an image call, and a typed request option a backend must apply or
    refuse (OPTIONAL_REQUEST_FIELDS: the soundtrack options on an image call). Every other unknown
    keyword stays a backend-specific `extra` parameter (`vae_tiling` on `t2v`, which Wan reads there).
    """
    own = _request_kwarg_names(request_cls)
    refused_names = _REFUSED_ON_IMAGE_CALLS.get(request_cls, frozenset()) | frozenset(OPTIONAL_REQUEST_FIELDS)
    misplaced = sorted(
        key for key, value in kwargs.items() if option_is_set(value) and key in refused_names and key not in own
    )
    if misplaced:
        raise CapabilityNotSupportedError(
            f"{method}() does not take {', '.join(misplaced)}: "
            f"{'it is an option' if len(misplaced) == 1 else 'they are options'} of other tasks.",
            field=misplaced[0] if len(misplaced) == 1 else None,
            supported=() if len(misplaced) == 1 else None,
        )


# The owner's config key that names a text service to write captions with, ahead of the host's own.
_HOST_TEXT_SERVICE_CONFIG = "vision_host_text_service"

_FacadeMethod = TypeVar("_FacadeMethod", bound=Callable[..., Any])


def _pop_enhance_prompt(kwargs: dict[str, Any]) -> bool:
    """Take `enhance_prompt` out of a call's keywords and its `extra`: it is a request switch of the
    plugin, which backends refuse. The keyword wins over `extra`."""
    value = kwargs.pop(_ENHANCE_PROMPT, None)
    extra = kwargs.get("extra")
    if isinstance(extra, Mapping) and _ENHANCE_PROMPT in extra:
        remaining = dict(extra)
        in_extra = remaining.pop(_ENHANCE_PROMPT)
        kwargs["extra"] = remaining
        if value is None:
            value = in_extra
    return PromptEnhancer.requested(value)


def _enhance_prompt_switch(*, writes_caption: bool = False) -> Callable[[_FacadeMethod], _FacadeMethod]:
    """The one place a facade method's `enhance_prompt` is read, so no backend ever receives it.

    A method that writes captions gets the switch as its `enhance_prompt` keyword; any other refuses a
    true one (`field="enhance_prompt"`) and drops a false one.
    """

    def decorate(method: _FacadeMethod) -> _FacadeMethod:
        @functools.wraps(method)
        def call(self: Any, *args: Any, **kwargs: Any) -> Any:
            requested = _pop_enhance_prompt(kwargs)
            if writes_caption:
                return method(self, *args, enhance_prompt=requested, **kwargs)
            if requested:
                raise CapabilityNotSupportedError(
                    f"{method.__name__}() does not take enhance_prompt: captions are written for "
                    "text-to-image only (t2i and t2i_batch), by a host text service that takes text only. "
                    "Write the prompt in full, or use enhance_prompt with t2i.",
                    field=_ENHANCE_PROMPT,
                    supported=(False,),
                )
            return method(self, *args, **kwargs)

        return call  # type: ignore[return-value]

    return decorate


def _host_text_service(owner: Any) -> Any:
    """The text service that writes captions: the one the owner's config names under
    `vision_host_text_service`, else the one its AbstractCore host exposes (`capability_host_context.text`)."""
    config = getattr(owner, "config", None)
    configured = config.get(_HOST_TEXT_SERVICE_CONFIG) if isinstance(config, Mapping) else None
    if callable(getattr(configured, "generate_text", None)):
        return configured
    try:
        service = getattr(getattr(owner, "capability_host_context", None), "text", None)
    except Exception:
        # A host without capability services.
        return None
    return service if callable(getattr(service, "generate_text", None)) else None


def _media_bytes(asset: Any) -> bytes:
    """The bytes a facade method returns without an artifact store (the media file only)."""
    summary = asset.audio_summary() if callable(getattr(asset, "audio_summary", None)) else None
    if summary is not None and not summary["muxed"]:
        logger.warning(
            "The soundtrack of this video could not be muxed into the MP4 and is not in the returned "
            "bytes; pass an artifact_store to keep it (stored as a WAV artifact)."
        )
    return bytes(getattr(asset, "data", b""))


def _resolve_video_input(value: Any, *, artifact_store: Any) -> Union[bytes, Path]:
    """A source clip: a file path stays a path (read in place; it must exist), bytes stay bytes, an
    artifact ref is loaded as bytes."""
    if isinstance(value, (str, os.PathLike)):
        path = Path(value).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"File not found: {value}")
        return path
    return _resolve_bytes_input(value, artifact_store=artifact_store)


def _resolve_reference_images(value: Any, *, artifact_store: Any) -> List[bytes]:
    """An edit's `reference_images` as bytes, each item resolved as `image` is (one item may be given alone)."""
    if value is None:
        return []
    single = (bytes, bytearray, memoryview, dict, str, os.PathLike)
    items = [value] if isinstance(value, single) else list(value)
    return [_resolve_bytes_input(item, artifact_store=artifact_store) for item in items]


def _resolve_bytes_input(value: Union[bytes, Dict[str, Any], str, os.PathLike], *, artifact_store: Any) -> bytes:
    """An image input as bytes: bytes-like as they are, a file path (any path-like) read, an artifact ref loaded."""
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value)
    if isinstance(value, dict):
        if not is_artifact_ref(value):
            raise ValueError("Expected an artifact ref dict like {'$artifact': '...'}")
        if artifact_store is None:
            raise ValueError("artifact_store is required to resolve artifact refs to bytes")
        store = RuntimeArtifactStoreAdapter(artifact_store)
        return store.load_bytes(get_artifact_id(value))
    if isinstance(value, (str, os.PathLike)):
        p = Path(value).expanduser()
        if p.exists() and p.is_file():
            return p.read_bytes()
        raise FileNotFoundError(f"File not found: {value}")
    raise TypeError("Unsupported input type; expected bytes, artifact-ref dict, or file path")


class _AbstractVisionCapability:
    """AbstractCore VisionCapability backed by AbstractVision."""

    backend_id = "abstractvision:openai"
    legacy_backend_id = "abstractvision:openai-compatible"

    def __init__(self, owner: Any, *, backend_id: Optional[str] = None):
        self._owner = owner
        self.backend_id = backend_id or type(self).backend_id
        # An injected backend is taken, and checked against the plugin's contract, here and once.
        self._backend = self._injected_backend()
        self._routed_backends: Dict[tuple[Any, ...], Any] = {}
        self._state_lock = threading.RLock()
        # What only the plugin knows about the loads of its local backends, per backend key: the
        # binding, the tasks served, whether a load pinned it, when. Whether a model is loaded is
        # the backend's answer (`has_loaded_model`), read whenever the loads are listed.
        self._load_facts: Dict[tuple[Any, ...], Dict[str, Any]] = {}
        self._active_request_backend: Any = None
        self._active_request_backend_key: Optional[tuple[Any, ...]] = None
        self._backend_refcounts: Dict[int, int] = {}
        self._retired_backends: Dict[int, Any] = {}

    def _unload_backend(self, backend: Optional[Any]) -> None:
        if backend is None:
            return
        try:
            backend.unload()
        except Exception:
            pass

    def _retire_backend_locked(self, backend: Optional[Any]) -> Optional[Any]:
        if backend is None:
            return None
        backend_id = id(backend)
        if self._backend_refcounts.get(backend_id, 0) > 0:
            self._retired_backends[backend_id] = backend
            return None
        self._retired_backends.pop(backend_id, None)
        return backend

    def _acquire_backend_snapshot(self, backend: Any) -> None:
        with self._state_lock:
            backend_id = id(backend)
            self._backend_refcounts[backend_id] = self._backend_refcounts.get(backend_id, 0) + 1

    def _release_backend_snapshot(self, backend: Any) -> None:
        unload_after_lock: Optional[Any] = None
        with self._state_lock:
            backend_id = id(backend)
            remaining = self._backend_refcounts.get(backend_id, 0) - 1
            if remaining > 0:
                self._backend_refcounts[backend_id] = remaining
                return
            self._backend_refcounts.pop(backend_id, None)
            if self._active_request_backend is not backend:
                unload_after_lock = self._retired_backends.pop(backend_id, None)
        self._unload_backend(unload_after_lock)

    def _resolved_model_for_backend(
        self,
        backend: Any,
        *,
        backend_kind: Optional[str],
        requested_model: Optional[str] = None,
    ) -> Optional[str]:
        requested = str(requested_model or "").strip()
        cfg = getattr(backend, "_cfg", None)
        kind = _canonical_backend_kind(backend_kind)
        if kind == "diffusers":
            value = getattr(cfg, "model_id", None) or requested or _DEFAULT_LOCAL_DIFFUSERS_MODEL_ID
            return str(value).strip() or _DEFAULT_LOCAL_DIFFUSERS_MODEL_ID
        if kind == "mlx-gen":
            value = (
                getattr(cfg, "model", None)
                or requested
                or _owner_cfg(self._owner, "vision_mlx_gen_model")
                or _env("ABSTRACTVISION_MLX_GEN_MODEL")
                or _owner_cfg(self._owner, "vision_mflux_model")
                or _env("ABSTRACTVISION_MFLUX_MODEL")
                or _owner_cfg(self._owner, "vision_model_id")
                or _env("ABSTRACTVISION_MODEL")
                or _env("ABSTRACTVISION_MODEL_ID")
                or _env("ABSTRACTVISION_DIFFUSERS_MODEL_ID")
            )
            return str(value).strip() if value is not None else None
        if kind == "sdcpp":
            value = getattr(cfg, "model", None) or getattr(cfg, "diffusion_model", None) or requested
            return str(value).strip() if value is not None else None
        if kind in {"openai", "openai-compatible"}:
            value = (
                getattr(cfg, "model_id", None)
                or requested
                or _owner_cfg(self._owner, "vision_model_id")
                or _env("ABSTRACTVISION_MODEL")
                or _env("ABSTRACTVISION_MODEL_ID")
                or _env_first("OPENAI_IMAGE_MODEL_ID", "OPENAI_IMAGE_MODEL")
            )
            return str(value).strip() if value is not None else None
        return requested or None

    def _resolve_endpoint_profile(self, provider: str) -> Dict[str, Any]:
        """Resolve `endpoint:<id>` to {id, provider_family, base_url, api_key}.

        An endpoint profile is a named OpenAI-compatible connection (an
        AbstractCore `provider_profiles` row, or one a host such as
        AbstractGateway keeps in its own store). Resolution order, first hit
        wins:

        1. the resolver the host attached to the owning Core provider
           (`resolve_provider_endpoint_profile`; AbstractRuntime attaches the
           gateway's to every run client): it knows the host's scoping;
        2. the host-injected ambient resolver
           (`abstractcore.providers.endpoint_context`);
        3. AbstractCore's own config (`provider_profiles`), from the owner's
           config file when it names one.

        The key never appears in an error message.
        """
        spec = str(provider or "").strip()
        payload: Any = None
        resolvers: List[Any] = [getattr(self._owner, "resolve_provider_endpoint_profile", None)]
        try:
            from abstractcore.providers.endpoint_context import current_provider_endpoint_profile_resolver

            resolvers.append(current_provider_endpoint_profile_resolver())
        except Exception:
            pass
        for resolver in resolvers:
            if not callable(resolver):
                continue
            try:
                payload = resolver(spec)
            except Exception:
                payload = None
            if isinstance(payload, Mapping):
                break
            payload = None
        if payload is None:
            try:
                config_file = getattr(self._owner, "_abstractcore_config_file", None)
                if isinstance(config_file, str) and config_file.strip():
                    from abstractcore.config.manager import ConfigurationManager

                    manager = ConfigurationManager(config_file=config_file.strip(), apply_env=False)
                else:
                    from abstractcore.config import get_config_manager

                    manager = get_config_manager()
                profile = manager.resolve_provider_profile(spec)
                if profile is not None:
                    payload = profile.private_resolution()
            except Exception:
                payload = None
        if not isinstance(payload, Mapping) or payload.get("enabled") is False:
            raise AbstractVisionError(
                f"Unknown or disabled endpoint profile {spec!r}: neither the host's endpoint-profile "
                "resolver nor AbstractCore's provider profiles know it."
            )
        family = str(payload.get("provider_family") or payload.get("provider") or "").strip().lower().replace("_", "-")
        if family not in {"openai", "openai-compatible"}:
            raise AbstractVisionError(
                f"Endpoint profile {spec!r} uses provider family {family or '<none>'!r}; image and video "
                "generation through an endpoint needs an 'openai' or 'openai-compatible' profile."
            )
        return {
            "id": str(payload.get("id") or spec),
            "provider_family": family,
            "base_url": str(payload.get("base_url") or "").strip(),
            "api_key": str(payload.get("api_key") or "").strip(),
        }

    def _endpoint_backend_binding(self, provider: str, model: Any) -> Dict[str, Any]:
        endpoint = self._resolve_endpoint_profile(provider)
        model_id = _strip_openai_model_prefixes(str(model or "").strip())
        # The key is part of the cache identity (a rotated key must not reuse
        # the old backend), as a digest only.
        key = endpoint["api_key"]
        key_digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16] if key else ""
        backend_key = ("endpoint", provider.strip().lower(), endpoint["base_url"], key_digest, model_id)
        backend = self._routed_backends.get(backend_key)
        if backend is None:
            backend = self._make_openai_backend(
                model_id=model_id or None,
                provider_id=endpoint["provider_family"],
                endpoint=endpoint,
            )
            self._routed_backends[backend_key] = backend
        backend_kind = "openai-compatible" if endpoint["provider_family"] == "openai-compatible" else "openai"
        resolved_model = self._resolved_model_for_backend(
            backend,
            backend_kind=backend_kind,
            requested_model=model_id or None,
        )
        return {
            "backend": backend,
            "backend_key": backend_key,
            "backend_kind": backend_kind,
            "provider": _canonical_provider_for_backend_kind(backend_kind),
            "model": resolved_model,
            "remote_model": str(model or "").strip() or None,
            "load_id": _canonical_load_id(backend_kind, resolved_model),
            "local_control": False,
        }

    def _resolve_backend_binding(self, *, provider: Any = None, model: Any = None) -> Dict[str, Any]:
        raw_provider = str(provider or "").strip()
        if raw_provider.lower().startswith("endpoint:"):
            return self._endpoint_backend_binding(raw_provider, model)
        provider_id = raw_provider.lower().replace("_", "-")
        model_id = str(model or "").strip()
        # The model a remote backend sends: as the request names it, less an `openai/` or
        # `openai-compatible/` head that chose the provider here.
        remote_model = model_id
        if model_id and "/" in model_id:
            head, tail = model_id.split("/", 1)
            head_id = head.strip().lower().replace("_", "-")
            if head_id in _MLX_GEN_BACKEND_ALIASES:
                provider_id = "mlx-gen"
                model_id = tail.strip()
            elif head_id == "mlx":
                raise AbstractVisionError(
                    "AbstractVision does not have a generic MLX image/video backend yet. "
                    "Use provider/model `mlx-gen/<exact-huggingface-repo>` for MLX-Gen image/video models."
                )
            elif head_id in {"huggingface", "hf", "diffusers", "hf-diffusers"}:
                provider_id = "diffusers"
                model_id = tail.strip()
            elif head_id in {"openai", "openai-compatible"}:
                if not provider_id:
                    provider_id = "openai" if head_id == "openai" else "openai-compatible"
                    remote_model = tail.strip()
                model_id = _strip_openai_model_prefixes(model_id)
        if model_id and not provider_id:
            # A repository both engines serve runs on MLX-Gen where its runtime and its cached weights are
            # here, else on Diffusers under the repository id, whatever spelling named it.
            if _has_local_mflux_preset(model_id):
                provider_id = "mlx-gen"
            else:
                shared_repo_id = _shared_repository_for_diffusers(model_id)
                if shared_repo_id is not None:
                    provider_id, model_id = "diffusers", shared_repo_id
        if (
            not provider_id
            and model_id.count("/") == 1
            and not model_id.startswith(("./", "../", "/", "~"))
            and "://" not in model_id
        ):
            provider_id = "mlx-gen" if _has_local_mflux_preset(model_id) else "diffusers"
        if provider_id == "mlx":
            raise AbstractVisionError(
                "AbstractVision does not have a generic MLX image/video backend yet. "
                "Use provider 'mlx-gen' for MLX-Gen image/video models."
            )
        if provider_id in _MLX_GEN_BACKEND_ALIASES:
            model_id = _canonical_mflux_model_id(model_id)

        backend: Any
        backend_key: tuple[Any, ...]
        backend_kind: Optional[str]
        if provider_id in _MLX_GEN_BACKEND_ALIASES:
            backend_kind = "mlx-gen"
            backend_key = ("mlx-gen", model_id)
            backend = self._routed_backends.get(backend_key)
            if backend is None:
                backend = self._make_mflux_backend(model_id=model_id or None)
                self._routed_backends[backend_key] = backend
        elif provider_id in {"huggingface", "hf", "diffusers", "hf-diffusers"}:
            backend_kind = "diffusers"
            backend_key = ("diffusers", model_id or _DEFAULT_LOCAL_DIFFUSERS_MODEL_ID)
            backend = self._routed_backends.get(backend_key)
            if backend is None:
                backend = self._make_diffusers_backend(model_id=model_id or None)
                self._routed_backends[backend_key] = backend
        elif provider_id in {
            "sdcpp",
            "sd-cpp",
            "stable-diffusion.cpp",
            "stable-diffusion-cpp",
            "stable_diffusion_cpp",
        }:
            backend_kind = "sdcpp"
            backend_key = ("sdcpp", model_id or "default")
            backend = self._routed_backends.get(backend_key)
            if backend is None:
                backend = self._make_sdcpp_backend(model_id=model_id or None)
                self._routed_backends[backend_key] = backend
        elif provider_id in {"openai", "openai-compatible", "remote", "proxy"}:
            backend_kind = "openai-compatible" if provider_id in {"openai-compatible", "proxy"} else "openai"
            backend_key = ("openai", provider_id, model_id)
            backend = self._routed_backends.get(backend_key)
            if backend is None:
                backend = self._make_openai_backend(model_id=model_id or None, provider_id=provider_id)
                self._routed_backends[backend_key] = backend
        else:
            backend = self._get_backend()
            configured_kind = (
                getattr(backend, "backend_kind", None)
                or getattr(backend, "provider", None)
                or _owner_cfg(self._owner, "vision_backend")
                or _env("ABSTRACTVISION_PROVIDER")
                or _env("ABSTRACTVISION_BACKEND")
            )
            backend_kind = _canonical_backend_kind(_provider_id_for_backend(backend) or configured_kind)
            resolved_model = self._resolved_model_for_backend(
                backend,
                backend_kind=backend_kind,
                requested_model=model_id or None,
            )
            backend_key = ("configured", backend_kind or "unknown", resolved_model or "default")
            return {
                "backend": backend,
                "backend_key": backend_key,
                "backend_kind": backend_kind,
                "provider": _canonical_provider_for_backend_kind(backend_kind),
                "model": resolved_model,
                "remote_model": remote_model or None,
                "load_id": _canonical_load_id(backend_kind, resolved_model),
                "local_control": backend_kind in _LOCAL_RESIDENCY_BACKEND_KINDS,
            }

        resolved_model = self._resolved_model_for_backend(
            backend,
            backend_kind=backend_kind,
            requested_model=model_id or None,
        )
        return {
            "backend": backend,
            "backend_key": backend_key,
            "backend_kind": backend_kind,
            "provider": _canonical_provider_for_backend_kind(backend_kind),
            "model": resolved_model,
            "remote_model": remote_model or None,
            "load_id": _canonical_load_id(backend_kind, resolved_model),
            "local_control": backend_kind in _LOCAL_RESIDENCY_BACKEND_KINDS,
        }

    def _backend_for_request(self, *, provider: Any = None, model: Any = None):
        return self._resolve_backend_binding(provider=provider, model=model)["backend"]

    def _ensure_local_residency_supported(self, binding: Mapping[str, Any]) -> None:
        if bool(binding.get("local_control")):
            return
        raise AbstractVisionError(
            "Model residency control is only available for in-process local AbstractVision backends "
            "('diffusers', 'mlx-gen', and 'sdcpp'). OpenAI-compatible HTTP backends are not controllable "
            "through this plugin, even when they point to localhost."
        )

    def _normalize_loaded_filters(self, filters: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
        out = dict(filters or {})
        task = out.get("task")
        if task is not None:
            out["task"] = _normalize_residency_task(task)
        provider = out.get("provider") or out.get("backend") or out.get("backend_kind")
        if provider is not None:
            provider_kind = _canonical_backend_kind(provider)
            out["_provider_kind"] = provider_kind
            out["_provider_name"] = _canonical_provider_for_backend_kind(provider_kind)
        return out

    def _has_loaded_selector(self, filters: Mapping[str, Any]) -> bool:
        return any(
            str(filters.get(key) or "").strip()
            for key in ("provider", "backend", "backend_kind", "model", "load_id", "task")
        )

    def _match_loaded_record(self, record: Mapping[str, Any], filters: Mapping[str, Any]) -> bool:
        provider = str(filters.get("_provider_name") or "").strip()
        provider_kind = str(filters.get("_provider_kind") or "").strip()
        model = str(filters.get("model") or "").strip()
        load_id = str(filters.get("load_id") or "").strip()
        state = str(filters.get("state") or "").strip().lower()
        task_filter = filters.get("task")
        resident_filter = filters.get("resident")
        record_provider = str(record.get("provider") or "").strip()
        record_backend_kind = str(record.get("backend_kind") or "").strip()
        if provider and record_provider != provider:
            return False
        if provider_kind and record_backend_kind != provider_kind:
            return False
        if model and str(record.get("model") or "").strip() != model:
            return False
        if load_id and str(record.get("load_id") or "").strip() != load_id:
            return False
        if state and str(record.get("state") or "").strip().lower() != state:
            return False
        if task_filter is not None:
            record_tasks = record.get("tasks")
            if isinstance(record_tasks, list) and record_tasks:
                if str(task_filter) not in {str(item) for item in record_tasks}:
                    return False
            elif str(task_filter) != str(record.get("task") or ""):
                return False
        if resident_filter is not None and bool(record.get("resident")) is not bool(resident_filter):
            return False
        return True

    def _sorted_loaded_records(self, records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        return sorted(
            (dict(item) for item in records),
            key=lambda item: (
                0 if item.get("resident") else 1,
                str(item.get("provider") or ""),
                str(item.get("load_id") or ""),
            ),
        )

    def _held_backend_locked(self, backend_key: tuple[Any, ...]) -> Any:
        if self._active_request_backend_key == backend_key:
            return self._active_request_backend
        if backend_key in self._routed_backends:
            return self._routed_backends.get(backend_key)
        if backend_key and backend_key[0] == "configured":
            return self._backend
        return None

    def _live_loads_locked(self) -> Dict[tuple[Any, ...], tuple[Dict[str, Any], Any]]:
        """The loads the plugin's backends hold now: backend key -> (the plugin's facts, backend).

        A load whose backend holds no model any more ended (a run or a failed preload released
        it, or the backend was unloaded): its facts go, so the next load of that binding starts
        afresh, unpinned.
        """
        live: Dict[tuple[Any, ...], tuple[Dict[str, Any], Any]] = {}
        for backend_key, facts in list(self._load_facts.items()):
            backend = self._held_backend_locked(backend_key)
            if backend is None or not backend.has_loaded_model():
                del self._load_facts[backend_key]
                continue
            live[backend_key] = (facts, backend)
        return live

    @staticmethod
    def _loaded_record(facts: Mapping[str, Any]) -> Dict[str, Any]:
        pinned = bool(facts["pinned"])
        return {
            "task": facts["task"],
            "tasks": sorted(facts["tasks"]),
            "provider": facts["provider"],
            "model": facts["model"],
            "load_id": facts["load_id"],
            "backend_kind": facts["backend_kind"],
            "scope": "process",
            "state": "resident" if pinned else "active",
            "resident": pinned,
            "loaded": True,
            "source": facts["source"],
            "loaded_at": facts["loaded_at"],
            "last_used_at": facts["last_used_at"],
            # Whether the preload that pinned it warmed it (MLX-Gen); None when no preload said so.
            "warmed": facts.get("warmed"),
            "error": None,
        }

    @staticmethod
    def _absent_record(
        facts: Mapping[str, Any], *, task: Optional[str], state: str, reason: Optional[str] = None
    ) -> Dict[str, Any]:
        """The record of a binding whose backend holds no model: unloaded, or never loaded here."""
        record = {
            "task": task,
            "provider": facts.get("provider"),
            "model": facts.get("model"),
            "load_id": facts.get("load_id"),
            "backend_kind": facts.get("backend_kind"),
            "scope": "process",
            "state": state,
            "resident": False,
            "loaded": False,
            "source": facts.get("source"),
            "loaded_at": None,
            "last_used_at": facts.get("last_used_at"),
            "error": None,
        }
        if reason is not None:
            record["reason"] = reason
        return record

    def _note_load(
        self,
        binding: Mapping[str, Any],
        *,
        task: Optional[str],
        pinned: bool,
        source: Optional[str],
        warmed: Optional[bool] = None,
    ) -> Optional[Dict[str, Any]]:
        """Record the plugin's facts about a load of `binding` (a request for `task`, whatever its
        outcome, or a preload) when its backend holds a model now. Returns the load as listed, or
        None when the backend holds none. `source` is what loaded a model the plugin had not listed
        (`request`, `explicit_preload`, or None when unknown); a pinning preload makes it `explicit_preload`."""
        now = time.time()
        backend_key = tuple(binding["backend_key"])
        with self._state_lock:
            live = self._live_loads_locked()
            if backend_key in live:
                facts = live[backend_key][0]
            else:
                backend = self._held_backend_locked(backend_key)
                if backend is None or not backend.has_loaded_model():
                    return None
                facts = {
                    "provider": binding.get("provider"),
                    "model": binding.get("model"),
                    "load_id": binding.get("load_id"),
                    "backend_kind": binding.get("backend_kind"),
                    "task": None,
                    "tasks": set(),
                    "pinned": False,
                    "source": source,
                    "loaded_at": now,
                    "warmed": None,
                }
            if warmed is not None:
                facts["warmed"] = warmed
            if task:
                facts["task"] = str(task)
                facts["tasks"].add(str(task))
            facts["pinned"] = bool(facts["pinned"] or pinned)
            if pinned:
                facts["source"] = "explicit_preload"
            facts["last_used_at"] = now
            self._load_facts[backend_key] = facts
            return self._loaded_record(facts)

    def _record_request_run(self, binding: Mapping[str, Any], *, task: str) -> None:
        # After a request, whatever its outcome: the model its backend holds now is listed.
        if binding.get("local_control"):
            self._note_load(binding, task=task, pinned=False, source="request")

    def _enhanced_prompt(
        self,
        prompt: str,
        *,
        binding: Mapping[str, Any],
        tags: dict[str, str] | None,
        request_kwargs: Mapping[str, Any],
    ) -> tuple[str, dict[str, str]]:
        """The caption the owner's text model writes for the bound model, and the tags that record
        the typed prompt. The request (`request_kwargs`, as the image request is built from them) is
        checked by the bound backend first, so a request it refuses costs no text call. Runs before the
        image backend is activated: one heavy model at a time."""
        model = binding.get("model")
        profile = PromptEnhancer.profile_for(model)
        if profile is None:
            covered = ", ".join(PromptEnhancer.profile().models)
            raise CapabilityNotSupportedError(
                f"enhance_prompt has no caption profile for model {model or '(configured default)'!r}. "
                f"Models with one: {covered}. Send the prompt without enhance_prompt, written in full.",
                field=_ENHANCE_PROMPT,
                supported=(False,),
            )
        text_service = _host_text_service(self._owner)
        if text_service is None:
            raise CapabilityNotSupportedError(
                "enhance_prompt needs the text service of an AbstractCore host: call it through an "
                "AbstractCore instance whose text model writes the caption, or send the prompt without "
                "enhance_prompt.",
                field=_ENHANCE_PROMPT,
                supported=(False,),
            )
        normalize = getattr(binding["backend"], "normalize_image_generation_request", None)
        if callable(normalize):
            normalize(ImageGenerationRequest(prompt=str(prompt), **request_kwargs))
        caption = PromptEnhancer.enhance(prompt, profile=profile, text_service=text_service)
        recorded = dict(tags or {})
        recorded.update({"original_prompt": str(prompt), _ENHANCE_PROMPT: "true"})
        return caption, recorded

    def _activate_request_backend(self, binding: Mapping[str, Any]) -> Any:
        backend = binding["backend"]
        backend_key = tuple(binding["backend_key"])
        unload_after_lock: Optional[Any] = None
        with self._state_lock:
            # Read at every request start: a load that ended since (its backend released the
            # model) does not lend its facts to the load this request may start.
            live = self._live_loads_locked()
            previous = self._active_request_backend
            previous_key = self._active_request_backend_key
            self._active_request_backend = backend
            self._active_request_backend_key = backend_key
            if previous is None or previous is backend:
                return backend
            previous_load = live.get(previous_key or ())
            if previous_load is not None and previous_load[0]["pinned"]:
                return backend
            self._load_facts.pop(previous_key or (), None)
            unload_after_lock = self._retire_backend_locked(previous)
        self._unload_backend(unload_after_lock)
        return backend

    def _make_diffusers_backend(self, *, model_id: Optional[str] = None):
        resolved_model_id = (
            str(model_id).strip()
            if isinstance(model_id, str) and str(model_id).strip()
            else (
                _owner_cfg(self._owner, "vision_model_id")
                or _env("ABSTRACTVISION_DIFFUSERS_MODEL_ID")
                or _env("ABSTRACTVISION_MODEL")
                or _env("ABSTRACTVISION_MODEL_ID")
                or _DEFAULT_LOCAL_DIFFUSERS_MODEL_ID
            )
        )
        device = (
            _owner_cfg(self._owner, "vision_device")
            or _env("ABSTRACTVISION_DIFFUSERS_DEVICE", "auto")
            or "auto"
        )
        torch_dtype = _owner_cfg(self._owner, "vision_torch_dtype") or _env(
            "ABSTRACTVISION_DIFFUSERS_TORCH_DTYPE"
        )
        allow_download = _owner_cfg_bool(
            self._owner,
            "vision_allow_download",
            _env_bool("ABSTRACTVISION_DIFFUSERS_ALLOW_DOWNLOAD", False),
        )
        auto_retry_fp32 = _owner_cfg_bool(
            self._owner,
            "vision_auto_retry_fp32",
            _env_bool("ABSTRACTVISION_DIFFUSERS_AUTO_RETRY_FP32", True),
        )

        from ..backends.huggingface_diffusers import (
            HuggingFaceDiffusersBackendConfig,
            HuggingFaceDiffusersVisionBackend,
        )

        # The MiniMax-H3 schedule, under the names the MLX-Gen backend reads; no other model reads it.
        base_model = (
            _owner_cfg(self._owner, "vision_mlx_gen_base_model")
            or _env("ABSTRACTVISION_MLX_GEN_BASE_MODEL")
            or _owner_cfg(self._owner, "vision_mflux_base_model")
            or _env("ABSTRACTVISION_MFLUX_BASE_MODEL")
        )
        cfg = HuggingFaceDiffusersBackendConfig(
            model_id=str(resolved_model_id),
            device=str(device),
            torch_dtype=str(torch_dtype) if torch_dtype else None,
            allow_download=allow_download,
            auto_retry_fp32=auto_retry_fp32,
            base_model=str(base_model) if base_model else None,
        )
        return HuggingFaceDiffusersVisionBackend(config=cfg)

    def _make_openai_backend(
        self,
        *,
        model_id: Optional[str] = None,
        provider_id: Optional[str] = None,
        endpoint: Optional[Mapping[str, Any]] = None,
    ):
        """OpenAI(-compatible) HTTP backend.

        `endpoint` is a resolved endpoint profile (`_resolve_endpoint_profile`):
        its base URL and key replace the owner's single `vision_base_url` /
        `vision_api_key`. An `openai-compatible` endpoint never borrows the
        owner's or the environment's key (it would hand it to another server);
        an `openai` one with no key of its own uses OpenAI's.
        """
        configured_base_url = _configured_openai_base_url(self._owner)
        requested_provider = str(provider_id or "").strip().lower().replace("_", "-")
        explicit_openai_compatible = requested_provider in {"openai-compatible", "proxy"}

        base_url = configured_base_url
        if endpoint is not None:
            base_url = str(endpoint.get("base_url") or "").strip() or None
        if not base_url and not explicit_openai_compatible:
            base_url = _DEFAULT_OPENAI_BASE_URL

        owner_api_key = _owner_cfg(self._owner, "vision_api_key")
        if endpoint is not None:
            api_key = str(endpoint.get("api_key") or "").strip() or None
            if not api_key and not explicit_openai_compatible:
                api_key = _openai_api_key()
        elif owner_api_key:
            api_key = owner_api_key
        else:
            api_key = _openai_api_key()
        resolved_model_id = (
            str(model_id).strip()
            if isinstance(model_id, str) and str(model_id).strip()
            else (
                _owner_cfg(self._owner, "vision_model_id")
                or _env("ABSTRACTVISION_MODEL")
                or _env("ABSTRACTVISION_MODEL_ID")
            )
        )
        if resolved_model_id:
            resolved_model_id = _strip_openai_model_prefixes(resolved_model_id)
        if not resolved_model_id:
            resolved_model_id = _env_first("OPENAI_IMAGE_MODEL_ID", "OPENAI_IMAGE_MODEL")
        if not resolved_model_id and not explicit_openai_compatible:
            resolved_model_id = _DEFAULT_OPENAI_IMAGE_MODEL_ID
        timeout_s = _optional_positive_float(
            _owner_cfg(self._owner, "vision_timeout_s") or _env("ABSTRACTVISION_TIMEOUT_S")
        )
        if not base_url:
            raise AbstractVisionError(
                "Missing vision_base_url / OPENAI_BASE_URL. "
                "Configure an OpenAI-compatible endpoint or use OPENAI_API_KEY for OpenAI."
            )
        if not explicit_openai_compatible and not api_key:
            raise AbstractVisionError(
                "OpenAI image generation requires OPENAI_API_KEY."
            )

        t2v_path = _owner_cfg(self._owner, "vision_text_to_video_path") or _env(
            "ABSTRACTVISION_TEXT_TO_VIDEO_PATH"
        )
        i2v_path = _owner_cfg(self._owner, "vision_image_to_video_path") or _env(
            "ABSTRACTVISION_IMAGE_TO_VIDEO_PATH"
        )
        i2v_mode = _owner_cfg(self._owner, "vision_image_to_video_mode") or _env(
            "ABSTRACTVISION_IMAGE_TO_VIDEO_MODE", "multipart"
        )
        models_path = _owner_cfg(self._owner, "vision_models_path") or _env(
            "ABSTRACTVISION_MODELS_PATH", "/models"
        )

        from ..backends.openai_compatible import (
            OpenAICompatibleBackendConfig,
            OpenAICompatibleVisionBackend,
        )

        cfg = OpenAICompatibleBackendConfig(
            base_url=str(base_url),
            api_key=str(api_key) if api_key else None,
            model_id=str(resolved_model_id) if resolved_model_id else None,
            timeout_s=timeout_s if timeout_s is not None else 300.0,
            models_path=str(models_path or "/models"),
            text_to_video_path=str(t2v_path) if t2v_path else None,
            image_to_video_path=str(i2v_path) if i2v_path else None,
            image_to_video_mode=str(i2v_mode or "multipart"),
        )
        return OpenAICompatibleVisionBackend(config=cfg)

    def _make_mflux_backend(self, *, model_id: Optional[str] = None):
        resolved_model = (
            str(model_id).strip()
            if isinstance(model_id, str) and str(model_id).strip()
            else (
                _owner_cfg(self._owner, "vision_mflux_model")
                or _owner_cfg(self._owner, "vision_mlx_gen_model")
                or _env("ABSTRACTVISION_MLX_GEN_MODEL")
                or _env("ABSTRACTVISION_MFLUX_MODEL")
                or _owner_cfg(self._owner, "vision_model_id")
                or _env("ABSTRACTVISION_MODEL")
                or _env("ABSTRACTVISION_MODEL_ID")
                or _env("ABSTRACTVISION_DIFFUSERS_MODEL_ID")
            )
        )
        resolved_model = _canonical_mflux_model_id(str(resolved_model) if resolved_model else None)
        base_model = (
            _owner_cfg(self._owner, "vision_mlx_gen_base_model")
            or _env("ABSTRACTVISION_MLX_GEN_BASE_MODEL")
            or _owner_cfg(self._owner, "vision_mflux_base_model")
            or _env("ABSTRACTVISION_MFLUX_BASE_MODEL")
        )
        model_dir = _owner_cfg(self._owner, "vision_model_dir") or _env("ABSTRACTVISION_MODEL_DIR")
        allow_download = _owner_cfg_bool(
            self._owner,
            "vision_mlx_gen_allow_download",
            _env_bool(
                "ABSTRACTVISION_MLX_GEN_ALLOW_DOWNLOAD",
                _owner_cfg_bool(
                    self._owner,
                    "vision_mflux_allow_download",
                    _env_bool("ABSTRACTVISION_MFLUX_ALLOW_DOWNLOAD", False),
                ),
            ),
        )
        lora_paths = _split_multi_value(
            _owner_cfg(self._owner, "vision_mlx_gen_lora_paths")
            or _env("ABSTRACTVISION_MLX_GEN_LORA_PATHS")
            or _owner_cfg(self._owner, "vision_mflux_lora_paths")
            or _env("ABSTRACTVISION_MFLUX_LORA_PATHS")
        )
        lora_scales = [
            float(value)
            for value in _split_multi_value(
                _owner_cfg(self._owner, "vision_mlx_gen_lora_scales")
                or _env("ABSTRACTVISION_MLX_GEN_LORA_SCALES")
                or _owner_cfg(self._owner, "vision_mflux_lora_scales")
                or _env("ABSTRACTVISION_MFLUX_LORA_SCALES")
            )
        ]
        lora_target_roles = _split_multi_value(
            _owner_cfg(self._owner, "vision_mlx_gen_lora_target_roles")
            or _env("ABSTRACTVISION_MLX_GEN_LORA_TARGET_ROLES")
            or _owner_cfg(self._owner, "vision_mflux_lora_target_roles")
            or _env("ABSTRACTVISION_MFLUX_LORA_TARGET_ROLES")
        )

        from ..backends.mflux import MFluxBackendConfig, MFluxVisionBackend

        cfg = MFluxBackendConfig(
            model=str(resolved_model) if resolved_model else None,
            base_model=str(base_model) if base_model else None,
            model_dir=str(model_dir) if model_dir else None,
            lora_paths=tuple(lora_paths),
            lora_scales=tuple(lora_scales),
            lora_target_roles=tuple(lora_target_roles),
            allow_download=allow_download,
        )
        return MFluxVisionBackend(config=cfg)

    def _make_sdcpp_backend(self, *, model_id: Optional[str] = None):
        model = (
            str(model_id).strip()
            if isinstance(model_id, str) and str(model_id).strip()
            else (_owner_cfg(self._owner, "vision_sdcpp_model") or _env("ABSTRACTVISION_SDCPP_MODEL"))
        )
        diffusion_model = _owner_cfg(self._owner, "vision_sdcpp_diffusion_model") or _env(
            "ABSTRACTVISION_SDCPP_DIFFUSION_MODEL"
        )
        if not model and not diffusion_model:
            raise AbstractVisionError(
                "Missing stable-diffusion.cpp model configuration. Set vision_sdcpp_model, "
                "vision_sdcpp_diffusion_model, ABSTRACTVISION_SDCPP_MODEL, or ABSTRACTVISION_SDCPP_DIFFUSION_MODEL."
            )

        from ..backends.stable_diffusion_cpp import (
            StableDiffusionCppBackendConfig,
            StableDiffusionCppVisionBackend,
        )
        from ..model_downloads import MacOSGGUFUnsupportedError, resolve_sdcpp_model_selection

        vae = _owner_cfg(self._owner, "vision_sdcpp_vae") or _env("ABSTRACTVISION_SDCPP_VAE")
        llm = _owner_cfg(self._owner, "vision_sdcpp_llm") or _env("ABSTRACTVISION_SDCPP_LLM")
        llm_vision = _owner_cfg(self._owner, "vision_sdcpp_llm_vision") or _env("ABSTRACTVISION_SDCPP_LLM_VISION")
        extra_args = _owner_cfg(self._owner, "vision_sdcpp_extra_args") or _env(
            "ABSTRACTVISION_SDCPP_EXTRA_ARGS"
        )
        resolved_sdcpp = None
        if model and not any((diffusion_model, vae, llm, llm_vision)):
            try:
                model_path = Path(str(model)).expanduser()
            except Exception:
                model_path = None
            if model_path is None or not model_path.exists():
                try:
                    resolved_sdcpp = resolve_sdcpp_model_selection(str(model), allow_download=False)
                except MacOSGGUFUnsupportedError as e:
                    raise AbstractVisionError(str(e)) from e
                except ValueError:
                    resolved_sdcpp = None
                except RuntimeError as e:
                    raise AbstractVisionError(str(e)) from e

        cfg = StableDiffusionCppBackendConfig(
            sd_cli_path=_owner_cfg(self._owner, "vision_sdcpp_bin")
            or _env("ABSTRACTVISION_SDCPP_BIN", "sd-cli")
            or "sd-cli",
            model=resolved_sdcpp.model if resolved_sdcpp is not None else (str(model) if model else None),
            capabilities_model_id=(
                resolved_sdcpp.capabilities_model_id if resolved_sdcpp is not None else (str(model) if model else None)
            ),
            diffusion_model=(
                resolved_sdcpp.diffusion_model
                if resolved_sdcpp is not None
                else (str(diffusion_model) if diffusion_model else None)
            ),
            vae=resolved_sdcpp.vae if resolved_sdcpp is not None else vae,
            llm=resolved_sdcpp.llm if resolved_sdcpp is not None else llm,
            llm_vision=resolved_sdcpp.llm_vision if resolved_sdcpp is not None else llm_vision,
            clip_l=_owner_cfg(self._owner, "vision_sdcpp_clip_l")
            or _env("ABSTRACTVISION_SDCPP_CLIP_L"),
            clip_g=_owner_cfg(self._owner, "vision_sdcpp_clip_g")
            or _env("ABSTRACTVISION_SDCPP_CLIP_G"),
            t5xxl=_owner_cfg(self._owner, "vision_sdcpp_t5xxl")
            or _env("ABSTRACTVISION_SDCPP_T5XXL"),
            extra_args=tuple(shlex.split(str(extra_args))) if extra_args else (),
            timeout_s=_optional_positive_float(
                _owner_cfg(self._owner, "vision_timeout_s") or _env("ABSTRACTVISION_TIMEOUT_S")
            ),
        )
        return StableDiffusionCppVisionBackend(config=cfg)

    def _injected_backend(self) -> Any:
        """The owner's `vision_backend_instance`, else what its `vision_backend_factory` returns
        (called once), checked against the plugin's contract; None when neither is configured."""
        cfg = getattr(self._owner, "config", None)
        if not isinstance(cfg, dict):
            return None
        injected = cfg.get("vision_backend_instance")
        factory = cfg.get("vision_backend_factory")
        if injected is None and callable(factory):
            injected = factory(self._owner)
        if injected is not None:
            _require_backend_contract(injected)
        return injected

    def _get_backend(self):
        if self._backend is not None:
            return self._backend

        # Prefer AbstractCore config keys when present; fall back to standard OpenAI env vars.
        # Hosted OpenAI is the default unless a non-OpenAI base URL or the legacy
        # backend id explicitly selects compatible-endpoint semantics.
        owner_base_url = _owner_cfg(self._owner, "vision_base_url")
        env_base_url = _env("OPENAI_BASE_URL")
        configured_base_url = _configured_openai_base_url(self._owner)
        configured_backend_kind = (
            _owner_cfg(self._owner, "vision_backend")
            or _env("ABSTRACTVISION_PROVIDER")
            or _env("ABSTRACTVISION_BACKEND")
        )
        raw_backend_kind = str(configured_backend_kind or "").strip().lower()
        if not raw_backend_kind:
            if (
                self.backend_id == self.legacy_backend_id
                or bool(owner_base_url)
                or _base_url_implies_openai_compatible(env_base_url)
            ):
                raw_backend_kind = "openai-compatible"
            else:
                raw_backend_kind = "openai"

        explicit_openai_compatible = raw_backend_kind in _OPENAI_COMPATIBLE_BACKEND_KINDS
        backend_kind = raw_backend_kind
        if backend_kind in _OPENAI_COMPATIBLE_BACKEND_KINDS:
            backend_kind = "openai"
        elif backend_kind in {"huggingface", "hf", "hf-diffusers"}:
            backend_kind = "diffusers"
        elif backend_kind in {
            "sd-cpp",
            "stable-diffusion.cpp",
            "stable-diffusion-cpp",
            "stable_diffusion_cpp",
        }:
            backend_kind = "sdcpp"
        elif backend_kind in _MLX_GEN_BACKEND_ALIASES:
            backend_kind = "mlx-gen"

        configured_model_for_auto = (
            _owner_cfg(self._owner, "vision_mflux_model")
            or _env("ABSTRACTVISION_MFLUX_MODEL")
            or _owner_cfg(self._owner, "vision_model_id")
            or _env("ABSTRACTVISION_MODEL")
            or _env("ABSTRACTVISION_MODEL_ID")
            or _env("ABSTRACTVISION_DIFFUSERS_MODEL_ID")
        )
        explicit_remote = configured_base_url and raw_backend_kind in _OPENAI_COMPATIBLE_BACKEND_KINDS
        if (
            backend_kind in {"openai", "diffusers"}
            and not explicit_remote
            and configured_model_for_auto
            and (
                _has_local_mflux_preset(str(configured_model_for_auto))
                or raw_backend_kind in _MLX_GEN_BACKEND_ALIASES and _is_known_mflux_model_alias(str(configured_model_for_auto))
            )
            and raw_backend_kind in {"", "huggingface", "hf", "hf-diffusers", "diffusers", *_MLX_GEN_BACKEND_ALIASES}
        ):
            backend_kind = "mlx-gen"

        if backend_kind == "diffusers":
            self._backend = self._make_diffusers_backend()
            return self._backend

        if backend_kind == "sdcpp":
            self._backend = self._make_sdcpp_backend()
            return self._backend

        if backend_kind == "mlx-gen":
            self._backend = self._make_mflux_backend()
            return self._backend

        if backend_kind != "openai":
            raise AbstractVisionError(
                f"Unsupported AbstractVision backend for AbstractCore plugin: {backend_kind!r}. "
                "Use 'mlx-gen', 'diffusers', 'sdcpp', 'openai-compatible', or 'openai'."
            )

        base_url = configured_base_url
        if not base_url and not explicit_openai_compatible:
            base_url = _DEFAULT_OPENAI_BASE_URL

        owner_api_key = _owner_cfg(self._owner, "vision_api_key")
        if owner_api_key:
            api_key = owner_api_key
        else:
            api_key = _openai_api_key()
        model_id = (
            _owner_cfg(self._owner, "vision_model_id")
            or _env("ABSTRACTVISION_MODEL")
            or _env("ABSTRACTVISION_MODEL_ID")
        )
        if not model_id:
            model_id = _env_first("OPENAI_IMAGE_MODEL_ID", "OPENAI_IMAGE_MODEL")
        if not model_id and not explicit_openai_compatible:
            model_id = _DEFAULT_OPENAI_IMAGE_MODEL_ID
        timeout_s = _optional_positive_float(
            _owner_cfg(self._owner, "vision_timeout_s") or _env("ABSTRACTVISION_TIMEOUT_S")
        )

        if not base_url:
            raise AbstractVisionError(
                "Missing vision_base_url / OPENAI_BASE_URL. "
                "Configure an OpenAI-compatible endpoint (e.g. http://localhost:8000/v1), "
                "or use ABSTRACTVISION_BACKEND=openai with OPENAI_API_KEY for OpenAI."
            )

        if not explicit_openai_compatible and not api_key:
            raise AbstractVisionError(
                "OpenAI image generation requires OPENAI_API_KEY."
            )

        # Optional video endpoints (not standardized; only enabled when configured).
        t2v_path = _owner_cfg(self._owner, "vision_text_to_video_path") or _env(
            "ABSTRACTVISION_TEXT_TO_VIDEO_PATH"
        )
        i2v_path = _owner_cfg(self._owner, "vision_image_to_video_path") or _env(
            "ABSTRACTVISION_IMAGE_TO_VIDEO_PATH"
        )
        i2v_mode = _owner_cfg(self._owner, "vision_image_to_video_mode") or _env(
            "ABSTRACTVISION_IMAGE_TO_VIDEO_MODE", "multipart"
        )
        models_path = _owner_cfg(self._owner, "vision_models_path") or _env(
            "ABSTRACTVISION_MODELS_PATH", "/models"
        )

        # Import backend module lazily (keeps plugin import-light).
        from ..backends.openai_compatible import (
            OpenAICompatibleBackendConfig,
            OpenAICompatibleVisionBackend,
        )

        cfg = OpenAICompatibleBackendConfig(
            base_url=str(base_url),
            api_key=str(api_key) if api_key else None,
            model_id=str(model_id) if model_id else None,
            timeout_s=timeout_s if timeout_s is not None else 300.0,
            models_path=str(models_path or "/models"),
            text_to_video_path=str(t2v_path) if t2v_path else None,
            image_to_video_path=str(i2v_path) if i2v_path else None,
            image_to_video_mode=str(i2v_mode or "multipart"),
        )
        self._backend = OpenAICompatibleVisionBackend(config=cfg)
        return self._backend

    def _make_manager(self, *, artifact_store: Any) -> VisionManager:
        store = RuntimeArtifactStoreAdapter(artifact_store) if artifact_store is not None else None
        return VisionManager(backend=self._get_backend(), store=store)

    @staticmethod
    def _request_store_adapter(
        artifact_store: Any,
        *,
        run_id: Optional[str] = None,
        tags: Optional[Dict[str, str]] = None,
    ) -> Any:
        if artifact_store is None:
            return None
        return RuntimeArtifactStoreAdapter(artifact_store, run_id=run_id, tags=tags)

    def list_provider_models(self, *, task: Optional[str] = None) -> List[Dict[str, Any]]:
        backends: list[tuple[Any, Optional[str]]] = []
        last_error: Optional[Exception] = None
        injected_backend = False
        configured_base_url = _configured_openai_base_url(self._owner)
        configured_api_key = _owner_cfg(self._owner, "vision_api_key") or _openai_api_key()
        configured_remote_provider = (
            "openai-compatible"
            if _base_url_implies_openai_compatible(configured_base_url)
            else "openai"
        )
        skipped_remote_catalog = False
        attempted_catalog = False
        # A backend that states it has no model catalog (CapabilityNotSupportedError) neither
        # answered nor failed; when no backend did either, that is the answer.
        no_catalog: Optional[CapabilityNotSupportedError] = None
        try:
            owner_cfg = getattr(self._owner, "config", None)
            injected_backend = isinstance(owner_cfg, dict) and (
                owner_cfg.get("vision_backend_instance") is not None
                or owner_cfg.get("vision_backend_factory") is not None
            )
        except Exception:
            injected_backend = False

        try:
            active_backend = self._get_backend()
            backends.append((active_backend, _provider_id_for_backend(active_backend)))
        except Exception:
            pass

        active_provider = backends[0][1] if backends else None

        if not injected_backend and active_provider != "mlx-gen":
            try:
                backends.append((self._make_mflux_backend(), "mlx-gen"))
            except Exception:
                pass

        if not injected_backend and active_provider != "huggingface":
            try:
                backends.append((self._make_diffusers_backend(), "huggingface"))
            except Exception:
                pass

        if (
            not injected_backend
            and active_provider != configured_remote_provider
            and _remote_provider_catalog_enabled(
                configured_remote_provider,
                base_url=configured_base_url,
                api_key=configured_api_key,
            )
        ):
            try:
                backends.append(
                    (
                        self._make_openai_backend(provider_id=configured_remote_provider),
                        configured_remote_provider,
                    )
                )
            except Exception:
                pass

        out: List[Dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        for (backend, provider), outcome in zip(
            backends, _probe_backends_concurrently(self._owner, backends, injected_backend, task=task)
        ):
            if outcome.get("skipped"):
                skipped_remote_catalog = True
                continue
            if not outcome.get("attempted"):
                continue
            error = outcome.get("error")
            if isinstance(error, CapabilityNotSupportedError):
                no_catalog = error
                continue
            attempted_catalog = True
            if error is not None:
                last_error = error
                continue
            models = outcome.get("models") or []
            for model in models:
                item = _provider_model_to_dict(model)
                if provider and not item.get("provider"):
                    item["provider"] = provider
                model_id = str(item.get("model") or item.get("id") or "").strip()
                provider_id = str(item.get("provider") or provider or "").strip()
                if not model_id:
                    continue
                key = (provider_id, model_id)
                if key in seen:
                    continue
                seen.add(key)
                out.append(item)
        if out:
            return out
        if last_error is not None:
            raise AbstractVisionError(str(last_error))
        if not backends:
            return []
        if attempted_catalog or skipped_remote_catalog:
            return []
        raise no_catalog or CapabilityNotSupportedError(
            "The selected AbstractVision backend does not support provider model catalogs."
        )

    def list_provider_adapters(
        self,
        *,
        model: Optional[str] = None,
        task: Optional[str] = None,
        provider: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        backends: list[tuple[Any, Optional[str]]] = []
        last_error: Optional[Exception] = None
        injected_backend = False
        configured_base_url = _configured_openai_base_url(self._owner)
        configured_api_key = _owner_cfg(self._owner, "vision_api_key") or _openai_api_key()
        configured_remote_provider = (
            "openai-compatible"
            if _base_url_implies_openai_compatible(configured_base_url)
            else "openai"
        )

        if provider:
            binding = self._resolve_backend_binding(provider=provider, model=model)
            backends.append((binding["backend"], binding.get("provider")))
        else:
            try:
                owner_cfg = getattr(self._owner, "config", None)
                injected_backend = isinstance(owner_cfg, dict) and (
                    owner_cfg.get("vision_backend_instance") is not None
                    or owner_cfg.get("vision_backend_factory") is not None
                )
            except Exception:
                injected_backend = False

            try:
                active_backend = self._get_backend()
                backends.append((active_backend, _provider_id_for_backend(active_backend)))
            except Exception:
                pass

            active_provider = backends[0][1] if backends else None
            if not injected_backend and active_provider != "mlx-gen":
                try:
                    backends.append((self._make_mflux_backend(model_id=model), "mlx-gen"))
                except Exception:
                    pass
            if not injected_backend and active_provider != "huggingface":
                try:
                    backends.append((self._make_diffusers_backend(model_id=model), "huggingface"))
                except Exception:
                    pass
            if (
                not injected_backend
                and active_provider != configured_remote_provider
                and _remote_provider_catalog_enabled(
                    configured_remote_provider,
                    base_url=configured_base_url,
                    api_key=configured_api_key,
                )
            ):
                try:
                    backends.append(
                        (
                            self._make_openai_backend(
                                provider_id=configured_remote_provider,
                                model_id=model,
                            ),
                            configured_remote_provider,
                        )
                    )
                except Exception:
                    pass

        out: List[Dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        attempted = False
        # DELIBERATELY SERIAL, and measured that way. Unlike the model catalog
        # above, adapter listing never leaves the machine: `list_provider_adapters`
        # is implemented by exactly one backend (mflux, a local weight-cache
        # scan) and by nobody remote, so the fan-out has one real worker and
        # nothing to overlap. Threading it measured 1.13 / 1.95 / 1.79s against
        # 1.12 / 1.24 / 1.79s serial across three paired runs -- no win, so the
        # thread pool does not belong here.
        for idx, (backend, backend_provider) in enumerate(backends):
            if not (injected_backend and idx == 0) and not _backend_catalog_enabled(
                self._owner, backend_provider, backend
            ):
                continue
            attempted = True
            try:
                adapters = list(backend.list_provider_adapters(model=model, task=task) or [])
            except Exception as exc:
                last_error = exc
                continue
            for adapter in adapters:
                item = _provider_adapter_to_dict(adapter)
                if backend_provider and not item.get("provider"):
                    item["provider"] = backend_provider
                adapter_id = str(item.get("adapter") or item.get("id") or "").strip()
                provider_id = str(item.get("provider") or backend_provider or "").strip()
                if not adapter_id:
                    continue
                key = (provider_id, adapter_id)
                if key in seen:
                    continue
                seen.add(key)
                out.append(item)
        if out:
            return out
        if last_error is not None:
            raise AbstractVisionError(str(last_error))
        if attempted:
            return []
        return []

    def available_providers(self, *, task: Optional[str] = None) -> Dict[str, Any]:
        """Return fast provider availability without remote model discovery.

        This method is used by AbstractCore catalog routes and must be robust:
        it should not require outbound HTTP calls (e.g. `/models`) to determine
        provider availability.
        """
        configured_base_url = _configured_openai_base_url(self._owner)
        base_url = str(configured_base_url or "").strip() or None
        api_key = _owner_cfg(self._owner, "vision_api_key") or _openai_api_key()
        openai_available = _remote_provider_catalog_enabled(
            "openai",
            base_url=base_url or _DEFAULT_OPENAI_BASE_URL,
            api_key=api_key,
        )
        compatible_available = _remote_provider_catalog_enabled(
            "openai-compatible",
            base_url=base_url,
            api_key=api_key,
        )

        known = ["openai", "openai-compatible", "huggingface", "mlx-gen", "mflux", "sdcpp"]
        available: list[str] = []

        if _runtime_installed("huggingface"):
            available.append("huggingface")
        if _runtime_installed("mlx-gen") or _mflux_weights_present():
            available.append("mlx-gen")
        if _runtime_installed("sdcpp"):
            available.append("sdcpp")

        if base_url and _base_url_implies_openai_compatible(base_url):
            if compatible_available:
                available.append("openai-compatible")
        elif openai_available:
            available.append("openai")

        # Keep ordering stable for UIs.
        order = ["openai", "openai-compatible", "huggingface", "mlx-gen", "mflux", "sdcpp"]
        available_sorted = [provider for provider in order if provider in available]  # provider ids are canonical

        return {
            "task": task,
            "providers": list(known),
            "available_providers": available_sorted,
            "details": {
                provider: {
                    "id": provider,
                    "provider": provider,
                    "installed": _runtime_installed(provider),
                    "weights_present": _mflux_weights_present() if provider in {"mlx-gen", "mflux"} else None,
                    "remote": provider in {"openai", "openai-compatible"},
                    "local": provider not in {"openai", "openai-compatible"},
                    # Per-request `memory_mode` values the provider's backend can honour with its
                    # configured model and device. MLX-Gen also lists them per model, in each
                    # catalog entry's parameter_constraints["memory_mode"]["enum"].
                    "memory_modes": self._provider_memory_modes(provider, task),
                    "reachable": (
                        openai_available
                        if provider == "openai"
                        else compatible_available
                        if provider == "openai-compatible"
                        else None
                    ),
                }
                for provider in known
            },
            "base_url": base_url,
            "has_api_key": bool(str(api_key or "").strip()),
        }

    def _provider_memory_modes(self, provider: str, task: Optional[str]) -> List[str]:
        """`supported_memory_modes()` of the backend a request for `provider` runs on.

        The configured backend when it is that provider's (requests that name no provider run on
        it), else the one routed for the provider. Backends answer without loading a model or
        sending a request; one that cannot be built answers "default".
        """
        try:
            backend = self._get_backend()
        except Exception:
            backend = None
        try:
            if backend is None or _provider_id_for_backend(backend) != provider:
                backend = self._resolve_backend_binding(provider=provider)["backend"]
            return list(backend.supported_memory_modes(task))
        except Exception:
            return [MEMORY_MODE_DEFAULT]

    def memory_peaks(self, model: str) -> List[Dict[str, Any]]:
        """MLX-Gen's measured memory peaks for one catalog package (`model_inventory.memory_peaks`)."""
        from ..model_inventory import memory_peaks

        return memory_peaks(model)

    def list_available_providers(self, *, task: Optional[str] = None) -> Dict[str, Any]:
        return self.available_providers(task=task)

    def list_available_models(self, *, task: Optional[str] = None) -> List[Dict[str, Any]]:
        return self.list_provider_models(task=task)

    def load_resident_model(self, request: Mapping[str, Any]) -> Dict[str, Any]:
        payload = dict(request or {})
        task = _normalize_residency_task(payload.get("task"))
        provider = payload.get("provider") or payload.get("backend") or payload.get("backend_kind")
        model = payload.get("model") or payload.get("load_id")
        binding = self._resolve_backend_binding(provider=provider, model=model)
        self._ensure_local_residency_supported(binding)
        with self._state_lock:
            already_loaded = tuple(binding["backend_key"]) in self._live_loads_locked()
        # Loaded as requests with this memory_mode / quantize load it, so they reuse it. The keywords are
        # passed only when given, so a backend whose preload takes neither keeps working; `task`, the
        # hint of the task the host is about to run, and `warm_up` only to a preload that takes them.
        options = {name: payload[name] for name in ("memory_mode", "quantize") if payload.get(name) is not None}
        if task is not None and self._preload_takes(binding["backend"], "task"):
            options["task"] = task
        if payload.get("warm_up") is not None and self._preload_takes(binding["backend"], "warm_up"):
            options["warm_up"] = bool(payload["warm_up"])
        try:
            binding["backend"].preload(**options)
        except BaseException:
            # What a failed preload leaves held is listed, unpinned.
            self._note_load(binding, task=task, pinned=False, source="explicit_preload")
            raise
        record = self._note_load(
            binding, task=task, pinned=True, source="explicit_preload", warmed=self._preload_warmed(binding["backend"])
        )
        if record is None:
            record = self._absent_record(
                binding, task=task, state="not_loaded", reason="this backend holds no model in this process"
            )
        # Per-operation fact (not stored in the loaded-model record): whether this call loaded the
        # model or found it already in memory. Core and Runtime read it as the load's `loaded_new`.
        record["loaded_new"] = bool(record["loaded"]) and not already_loaded
        return record

    @staticmethod
    def _preload_takes(backend: Any, name: str) -> bool:
        # A parameter of that name, or `**kwargs`: the plugin takes backends by the methods they have.
        try:
            parameters = inspect.signature(backend.preload).parameters.values()
        except (TypeError, ValueError):
            return False
        return any(p.name == name or p.kind is inspect.Parameter.VAR_KEYWORD for p in parameters)

    @staticmethod
    def _preload_warmed(backend: Any) -> Optional[bool]:
        # Whether the preload warmed the model, from a backend that says (MLX-Gen); None from one that does not.
        answer = getattr(backend, "preload_warmed", None)
        if not callable(answer):
            return None
        try:
            warmed = answer()
        except Exception:
            return None
        return None if warmed is None else bool(warmed)

    def list_loaded_models(self, filters: Optional[Mapping[str, Any]] = None) -> List[Dict[str, Any]]:
        filter_map = self._normalize_loaded_filters(filters)
        with self._state_lock:
            records = [self._loaded_record(facts) for facts, _ in self._live_loads_locked().values()]
        filtered = [item for item in records if self._match_loaded_record(item, filter_map)]
        return self._sorted_loaded_records(filtered)

    def list_resident_models(self, filters: Optional[Mapping[str, Any]] = None) -> List[Dict[str, Any]]:
        filter_map = self._normalize_loaded_filters(filters)
        filter_map["resident"] = True
        return self.list_loaded_models(filter_map)

    def unload_resident_model(self, request: Mapping[str, Any]) -> Dict[str, Any]:
        payload = self._normalize_loaded_filters(request)
        with self._state_lock:
            loads = [
                (backend_key, self._loaded_record(facts), backend)
                for backend_key, (facts, backend) in self._live_loads_locked().items()
            ]
        matched = [load for load in loads if self._match_loaded_record(load[1], payload)]
        if len(matched) > 1:
            raise AbstractVisionError(
                "Ambiguous unload request: more than one loaded local model matched. "
                "Specify `load_id`, or include both provider/backend and model."
            )
        if matched:
            backend_key, record, backend = matched[0]
            task = record.get("task")
        else:
            if not self._has_loaded_selector(payload):
                raise AbstractVisionError(
                    "Unload request did not identify a model. Specify `load_id`, or include both "
                    "provider/backend and model."
                )
            binding = self._configured_binding_matching(payload)
            if binding is None:
                provider = payload.get("provider") or payload.get("backend") or payload.get("backend_kind")
                model = payload.get("model") or payload.get("load_id")
                binding = self._resolve_backend_binding(provider=provider, model=model)
            self._ensure_local_residency_supported(binding)
            backend_key, record, backend = tuple(binding["backend_key"]), binding, binding["backend"]
            task = _normalize_residency_task(payload.get("task"))
        unload_now: Optional[Any] = None
        with self._state_lock:
            facts = self._load_facts.get(backend_key)
            if facts is not None:
                facts["pinned"] = False
            if self._active_request_backend is backend:
                self._active_request_backend = None
                self._active_request_backend_key = None
            # A backend a running request holds is unloaded when that request ends.
            unload_now = self._retire_backend_locked(backend)
        self._unload_backend(unload_now)
        # Reported as listed now: a model a running request still holds stays listed until it ends.
        held = self._note_load({**record, "backend_key": backend_key}, task=None, pinned=False, source="request")
        return held if held is not None else self._absent_record(record, task=task, state="unloaded")

    def _configured_binding_matching(self, filters: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
        """The configured backend's binding when the plugin holds that backend and the unload
        selector names it; it is reached by no provider/model route of its own."""
        if self._backend is None:
            return None
        binding = self._resolve_backend_binding()
        return binding if self._match_loaded_record(binding, filters) else None

    # Aliases for Core route adapters that prefer load/list/unload naming.
    def load_model(self, request: Mapping[str, Any]) -> Dict[str, Any]:
        return self.load_resident_model(request)

    def unload_model(self, request: Mapping[str, Any]) -> Dict[str, Any]:
        return self.unload_resident_model(request)

    @_enhance_prompt_switch(writes_caption=True)
    def t2i(self, prompt: str, *, enhance_prompt: bool = False, **kwargs: Any):
        store = kwargs.pop("artifact_store", None)
        run_id = kwargs.pop("run_id", None)
        tags = kwargs.pop("tags", None)
        provider = kwargs.pop("provider", None)
        model = kwargs.pop("model", None)
        binding = self._resolve_backend_binding(provider=provider, model=model)
        backend = binding["backend"]
        if kwargs.get("control_image") is not None:
            kwargs["control_image"] = _resolve_bytes_input(kwargs["control_image"], artifact_store=store)
        allowed_request_keys = _request_kwarg_names(ImageGenerationRequest)
        _refuse_misplaced_typed_options(ImageGenerationRequest, kwargs, method="t2i")
        extra = kwargs.get("extra")
        merged_extra = dict(extra) if isinstance(extra, Mapping) else {}
        for key in list(kwargs.keys()):
            if key not in allowed_request_keys:
                value = kwargs.pop(key)
                if value is not None:
                    merged_extra[str(key)] = value
        if binding.get("remote_model") and isinstance(backend, OpenAICompatibleVisionBackend):
            merged_extra["model"] = binding["remote_model"]
        if merged_extra:
            kwargs["extra"] = merged_extra
        if enhance_prompt:
            prompt, tags = self._enhanced_prompt(str(prompt), binding=binding, tags=tags, request_kwargs=kwargs)
        backend = self._activate_request_backend(binding)
        vm = VisionManager(
            backend=backend,
            store=self._request_store_adapter(store, run_id=run_id, tags=tags),
        )
        self._acquire_backend_snapshot(backend)
        try:
            out = vm.generate_image(str(prompt), **kwargs)
            if isinstance(out, dict):
                return out
            return _media_bytes(out)
        finally:
            self._release_backend_snapshot(backend)
            self._record_request_run(binding, task="text_to_image")

    @_enhance_prompt_switch(writes_caption=True)
    def t2i_batch(self, prompt: str, *, enhance_prompt: bool = False, **kwargs: Any):
        store = kwargs.pop("artifact_store", None)
        run_id = kwargs.pop("run_id", None)
        tags = kwargs.pop("tags", None)
        provider = kwargs.pop("provider", None)
        model = kwargs.pop("model", None)
        count = kwargs.pop("count", 1)
        seeds = kwargs.pop("seeds", None)
        binding = self._resolve_backend_binding(provider=provider, model=model)
        backend = binding["backend"]
        if kwargs.get("control_image") is not None:
            kwargs["control_image"] = _resolve_bytes_input(kwargs["control_image"], artifact_store=store)
        allowed_request_keys = _request_kwarg_names(ImageGenerationRequest)
        _refuse_misplaced_typed_options(ImageGenerationRequest, kwargs, method="t2i_batch")
        extra = kwargs.get("extra")
        merged_extra = dict(extra) if isinstance(extra, Mapping) else {}
        for key in list(kwargs.keys()):
            if key not in allowed_request_keys:
                value = kwargs.pop(key)
                if value is not None:
                    merged_extra[str(key)] = value
        if binding.get("remote_model") and isinstance(backend, OpenAICompatibleVisionBackend):
            merged_extra["model"] = binding["remote_model"]
        if merged_extra:
            kwargs["extra"] = merged_extra
        if enhance_prompt:
            prompt, tags = self._enhanced_prompt(str(prompt), binding=binding, tags=tags, request_kwargs=kwargs)
        backend = self._activate_request_backend(binding)
        vm = VisionManager(
            backend=backend,
            store=self._request_store_adapter(store, run_id=run_id, tags=tags),
        )
        self._acquire_backend_snapshot(backend)
        try:
            outputs = vm.generate_image_batch(
                str(prompt),
                count=int(count or 1),
                seeds=seeds,
                **kwargs,
            )
            return [dict(item) if isinstance(item, dict) else _media_bytes(item) for item in outputs]
        finally:
            self._release_backend_snapshot(backend)
            self._record_request_run(binding, task="text_to_image")

    @_enhance_prompt_switch()
    def i2i(self, prompt: str, image: Union[bytes, Dict[str, Any], str], **kwargs: Any):
        store = kwargs.pop("artifact_store", None)
        run_id = kwargs.pop("run_id", None)
        tags = kwargs.pop("tags", None)
        provider = kwargs.pop("provider", None)
        model = kwargs.pop("model", None)
        image_b = _resolve_bytes_input(image, artifact_store=store)
        mask = kwargs.pop("mask", None)
        mask_b = None
        if mask is not None:
            mask_b = _resolve_bytes_input(mask, artifact_store=store)
        references = _resolve_reference_images(kwargs.pop("reference_images", None), artifact_store=store)
        binding = self._resolve_backend_binding(provider=provider, model=model)
        backend = self._activate_request_backend(binding)
        allowed_request_keys = _request_kwarg_names(ImageEditRequest)
        _refuse_misplaced_typed_options(ImageEditRequest, kwargs, method="i2i")
        extra = kwargs.get("extra")
        merged_extra = dict(extra) if isinstance(extra, Mapping) else {}
        for key in ("strength", "width", "height"):
            if key not in kwargs:
                continue
            value = kwargs.pop(key)
            if value is not None:
                merged_extra[str(key)] = value
        for key in list(kwargs.keys()):
            if key not in allowed_request_keys:
                value = kwargs.pop(key)
                if value is not None:
                    merged_extra[str(key)] = value
        if binding.get("remote_model") and isinstance(backend, OpenAICompatibleVisionBackend):
            merged_extra["model"] = binding["remote_model"]
        if merged_extra:
            kwargs["extra"] = merged_extra
        vm = VisionManager(
            backend=backend,
            store=self._request_store_adapter(store, run_id=run_id, tags=tags),
        )
        self._acquire_backend_snapshot(backend)
        try:
            out = vm.edit_image(str(prompt), image=image_b, mask=mask_b, reference_images=references, **kwargs)
            if isinstance(out, dict):
                return out
            return _media_bytes(out)
        finally:
            self._release_backend_snapshot(backend)
            self._record_request_run(binding, task="image_to_image")

    @_enhance_prompt_switch()
    def i2i_batch(self, prompt: str, image: Union[bytes, Dict[str, Any], str], **kwargs: Any):
        store = kwargs.pop("artifact_store", None)
        run_id = kwargs.pop("run_id", None)
        tags = kwargs.pop("tags", None)
        provider = kwargs.pop("provider", None)
        model = kwargs.pop("model", None)
        count = kwargs.pop("count", 1)
        seeds = kwargs.pop("seeds", None)
        image_b = _resolve_bytes_input(image, artifact_store=store)
        mask = kwargs.pop("mask", None)
        mask_b = None
        if mask is not None:
            mask_b = _resolve_bytes_input(mask, artifact_store=store)
        references = _resolve_reference_images(kwargs.pop("reference_images", None), artifact_store=store)
        binding = self._resolve_backend_binding(provider=provider, model=model)
        backend = self._activate_request_backend(binding)
        allowed_request_keys = _request_kwarg_names(ImageEditRequest)
        _refuse_misplaced_typed_options(ImageEditRequest, kwargs, method="i2i_batch")
        extra = kwargs.get("extra")
        merged_extra = dict(extra) if isinstance(extra, Mapping) else {}
        for key in ("strength", "width", "height"):
            if key not in kwargs:
                continue
            value = kwargs.pop(key)
            if value is not None:
                merged_extra[str(key)] = value
        for key in list(kwargs.keys()):
            if key not in allowed_request_keys:
                value = kwargs.pop(key)
                if value is not None:
                    merged_extra[str(key)] = value
        if binding.get("remote_model") and isinstance(backend, OpenAICompatibleVisionBackend):
            merged_extra["model"] = binding["remote_model"]
        if merged_extra:
            kwargs["extra"] = merged_extra
        vm = VisionManager(
            backend=backend,
            store=self._request_store_adapter(store, run_id=run_id, tags=tags),
        )
        self._acquire_backend_snapshot(backend)
        try:
            outputs = vm.edit_image_batch(
                str(prompt),
                image=image_b,
                mask=mask_b,
                reference_images=references,
                count=int(count or 1),
                seeds=seeds,
                **kwargs,
            )
            return [dict(item) if isinstance(item, dict) else _media_bytes(item) for item in outputs]
        finally:
            self._release_backend_snapshot(backend)
            self._record_request_run(binding, task="image_to_image")

    @_enhance_prompt_switch()
    def multi_view_image(self, prompt: str, **kwargs: Any):
        store = kwargs.pop("artifact_store", None)
        vm = self._make_manager(artifact_store=store)
        out = vm.generate_angles(str(prompt), **kwargs)
        if isinstance(out, list) and all(isinstance(x, dict) for x in out):
            return out
        return [_media_bytes(asset) for asset in out]

    def generate_angles(self, prompt: str, **kwargs: Any):
        return self.multi_view_image(prompt, **kwargs)

    @_enhance_prompt_switch()
    def upscale_image(self, image: Union[bytes, Dict[str, Any], str], **kwargs: Any):
        store = kwargs.pop("artifact_store", None)
        run_id = kwargs.pop("run_id", None)
        tags = kwargs.pop("tags", None)
        provider = kwargs.pop("provider", None)
        model = kwargs.pop("model", None)
        image_b = _resolve_bytes_input(image, artifact_store=store)
        binding = self._resolve_backend_binding(provider=provider, model=model)
        backend = self._activate_request_backend(binding)
        allowed_request_keys = _request_kwarg_names(ImageUpscaleRequest)
        _refuse_misplaced_typed_options(ImageUpscaleRequest, kwargs, method="upscale_image")
        extra = kwargs.get("extra")
        merged_extra = dict(extra) if isinstance(extra, Mapping) else {}
        for key in list(kwargs.keys()):
            if key not in allowed_request_keys:
                value = kwargs.pop(key)
                if value is not None:
                    merged_extra[str(key)] = value
        if merged_extra:
            kwargs["extra"] = merged_extra
        vm = VisionManager(
            backend=backend,
            store=self._request_store_adapter(store, run_id=run_id, tags=tags),
        )
        self._acquire_backend_snapshot(backend)
        try:
            out = vm.upscale_image(image=image_b, **kwargs)
            if isinstance(out, dict):
                return out
            return _media_bytes(out)
        finally:
            self._release_backend_snapshot(backend)
            self._record_request_run(binding, task="image_upscale")

    def image_upscale(self, image: Union[bytes, Dict[str, Any], str], **kwargs: Any):
        return self.upscale_image(image=image, **kwargs)

    @_enhance_prompt_switch()
    def t2v(self, prompt: str, **kwargs: Any):
        store = kwargs.pop("artifact_store", None)
        run_id = kwargs.pop("run_id", None)
        tags = kwargs.pop("tags", None)
        provider = kwargs.pop("provider", None)
        model = kwargs.pop("model", None)
        binding = self._resolve_backend_binding(provider=provider, model=model)
        backend = self._activate_request_backend(binding)
        allowed_request_keys = _request_kwarg_names(VideoGenerationRequest)
        _refuse_misplaced_typed_options(VideoGenerationRequest, kwargs, method="t2v")
        extra = kwargs.get("extra")
        merged_extra = dict(extra) if isinstance(extra, Mapping) else {}
        for key in list(kwargs.keys()):
            if key not in allowed_request_keys:
                value = kwargs.pop(key)
                if value is not None:
                    merged_extra[str(key)] = value
        if binding.get("remote_model") and isinstance(backend, OpenAICompatibleVisionBackend):
            merged_extra["model"] = binding["remote_model"]
        if merged_extra:
            kwargs["extra"] = merged_extra
        vm = VisionManager(
            backend=backend,
            store=self._request_store_adapter(store, run_id=run_id, tags=tags),
        )
        self._acquire_backend_snapshot(backend)
        try:
            out = vm.generate_video(str(prompt), **kwargs)
            if isinstance(out, dict):
                return out
            return _media_bytes(out)
        finally:
            self._release_backend_snapshot(backend)
            self._record_request_run(binding, task="text_to_video")

    @_enhance_prompt_switch()
    def t2v_batch(self, prompt: str, **kwargs: Any):
        store = kwargs.pop("artifact_store", None)
        run_id = kwargs.pop("run_id", None)
        tags = kwargs.pop("tags", None)
        provider = kwargs.pop("provider", None)
        model = kwargs.pop("model", None)
        count = kwargs.pop("count", 1)
        seeds = kwargs.pop("seeds", None)
        binding = self._resolve_backend_binding(provider=provider, model=model)
        backend = self._activate_request_backend(binding)
        allowed_request_keys = _request_kwarg_names(VideoGenerationRequest)
        _refuse_misplaced_typed_options(VideoGenerationRequest, kwargs, method="t2v_batch")
        extra = kwargs.get("extra")
        merged_extra = dict(extra) if isinstance(extra, Mapping) else {}
        for key in list(kwargs.keys()):
            if key not in allowed_request_keys:
                value = kwargs.pop(key)
                if value is not None:
                    merged_extra[str(key)] = value
        if binding.get("remote_model") and isinstance(backend, OpenAICompatibleVisionBackend):
            merged_extra["model"] = binding["remote_model"]
        if merged_extra:
            kwargs["extra"] = merged_extra
        vm = VisionManager(
            backend=backend,
            store=self._request_store_adapter(store, run_id=run_id, tags=tags),
        )
        self._acquire_backend_snapshot(backend)
        try:
            outputs = vm.generate_video_batch(
                str(prompt),
                count=int(count or 1),
                seeds=seeds,
                **kwargs,
            )
            return [dict(item) if isinstance(item, dict) else _media_bytes(item) for item in outputs]
        finally:
            self._release_backend_snapshot(backend)
            self._record_request_run(binding, task="text_to_video")

    @_enhance_prompt_switch()
    def i2v(self, image: Union[bytes, Dict[str, Any], str], **kwargs: Any):
        store = kwargs.pop("artifact_store", None)
        run_id = kwargs.pop("run_id", None)
        tags = kwargs.pop("tags", None)
        provider = kwargs.pop("provider", None)
        model = kwargs.pop("model", None)
        image_b = _resolve_bytes_input(image, artifact_store=store)
        binding = self._resolve_backend_binding(provider=provider, model=model)
        backend = self._activate_request_backend(binding)
        allowed_request_keys = _request_kwarg_names(ImageToVideoRequest)
        _refuse_misplaced_typed_options(ImageToVideoRequest, kwargs, method="i2v")
        extra = kwargs.get("extra")
        merged_extra = dict(extra) if isinstance(extra, Mapping) else {}
        for key in list(kwargs.keys()):
            if key not in allowed_request_keys:
                value = kwargs.pop(key)
                if value is not None:
                    merged_extra[str(key)] = value
        if merged_extra:
            kwargs["extra"] = merged_extra
        vm = VisionManager(
            backend=backend,
            store=self._request_store_adapter(store, run_id=run_id, tags=tags),
        )
        self._acquire_backend_snapshot(backend)
        try:
            out = vm.image_to_video(image=image_b, **kwargs)
            if isinstance(out, dict):
                return out
            return _media_bytes(out)
        finally:
            self._release_backend_snapshot(backend)
            self._record_request_run(binding, task="image_to_video")

    @_enhance_prompt_switch()
    def v2v(self, prompt: str, video: Union[bytes, Dict[str, Any], str, Path], **kwargs: Any):
        store = kwargs.pop("artifact_store", None)
        run_id = kwargs.pop("run_id", None)
        tags = kwargs.pop("tags", None)
        provider = kwargs.pop("provider", None)
        model = kwargs.pop("model", None)
        video_in = _resolve_video_input(video, artifact_store=store)
        mask = kwargs.pop("mask", None)
        mask_b = _resolve_bytes_input(mask, artifact_store=store) if mask is not None else None
        references = _resolve_reference_images(kwargs.pop("reference_images", None), artifact_store=store)
        binding = self._resolve_backend_binding(provider=provider, model=model)
        backend = self._activate_request_backend(binding)
        allowed_request_keys = _request_kwarg_names(VideoToVideoRequest)
        _refuse_misplaced_typed_options(VideoToVideoRequest, kwargs, method="v2v")
        extra = kwargs.get("extra")
        merged_extra = dict(extra) if isinstance(extra, Mapping) else {}
        for key in list(kwargs.keys()):
            if key not in allowed_request_keys:
                value = kwargs.pop(key)
                if value is not None:
                    merged_extra[str(key)] = value
        if merged_extra:
            kwargs["extra"] = merged_extra
        vm = VisionManager(
            backend=backend,
            store=self._request_store_adapter(store, run_id=run_id, tags=tags),
        )
        self._acquire_backend_snapshot(backend)
        try:
            out = vm.video_to_video(
                str(prompt), video=video_in, mask=mask_b, reference_images=references, **kwargs
            )
            if isinstance(out, dict):
                return out
            return _media_bytes(out)
        finally:
            self._release_backend_snapshot(backend)
            self._record_request_run(binding, task="video_to_video")

    @_enhance_prompt_switch()
    def upscale_video(self, video: Union[bytes, Dict[str, Any], str, Path], **kwargs: Any):
        """A source clip restored: `video` as v2v takes it (a path is read in place)."""
        store = kwargs.pop("artifact_store", None)
        run_id = kwargs.pop("run_id", None)
        tags = kwargs.pop("tags", None)
        provider = kwargs.pop("provider", None)
        model = kwargs.pop("model", None)
        video_in = _resolve_video_input(video, artifact_store=store)
        binding = self._resolve_backend_binding(provider=provider, model=model)
        backend = self._activate_request_backend(binding)
        allowed_request_keys = _request_kwarg_names(VideoUpscaleRequest)
        _refuse_misplaced_typed_options(VideoUpscaleRequest, kwargs, method="upscale_video")
        extra = kwargs.get("extra")
        merged_extra = dict(extra) if isinstance(extra, Mapping) else {}
        for key in list(kwargs.keys()):
            if key not in allowed_request_keys:
                value = kwargs.pop(key)
                if value is not None:
                    merged_extra[str(key)] = value
        if merged_extra:
            kwargs["extra"] = merged_extra
        vm = VisionManager(
            backend=backend,
            store=self._request_store_adapter(store, run_id=run_id, tags=tags),
        )
        self._acquire_backend_snapshot(backend)
        try:
            out = vm.upscale_video(video=video_in, **kwargs)
            if isinstance(out, dict):
                return out
            return _media_bytes(out)
        finally:
            self._release_backend_snapshot(backend)
            self._record_request_run(binding, task="video_upscale")

    @_enhance_prompt_switch()
    def i2v_batch(self, image: Union[bytes, Dict[str, Any], str], **kwargs: Any):
        store = kwargs.pop("artifact_store", None)
        run_id = kwargs.pop("run_id", None)
        tags = kwargs.pop("tags", None)
        provider = kwargs.pop("provider", None)
        model = kwargs.pop("model", None)
        count = kwargs.pop("count", 1)
        seeds = kwargs.pop("seeds", None)
        image_b = _resolve_bytes_input(image, artifact_store=store)
        binding = self._resolve_backend_binding(provider=provider, model=model)
        backend = self._activate_request_backend(binding)
        allowed_request_keys = _request_kwarg_names(ImageToVideoRequest)
        _refuse_misplaced_typed_options(ImageToVideoRequest, kwargs, method="i2v_batch")
        extra = kwargs.get("extra")
        merged_extra = dict(extra) if isinstance(extra, Mapping) else {}
        for key in list(kwargs.keys()):
            if key not in allowed_request_keys:
                value = kwargs.pop(key)
                if value is not None:
                    merged_extra[str(key)] = value
        if merged_extra:
            kwargs["extra"] = merged_extra
        vm = VisionManager(
            backend=backend,
            store=self._request_store_adapter(store, run_id=run_id, tags=tags),
        )
        self._acquire_backend_snapshot(backend)
        try:
            outputs = vm.image_to_video_batch(
                image=image_b,
                count=int(count or 1),
                seeds=seeds,
                **kwargs,
            )
            return [dict(item) if isinstance(item, dict) else _media_bytes(item) for item in outputs]
        finally:
            self._release_backend_snapshot(backend)
            self._record_request_run(binding, task="image_to_video")


def register(registry: Any) -> None:
    """Register AbstractVision as an AbstractCore capability plugin.

    This function is loaded via the `abstractcore.capabilities_plugins` entry point group.
    """

    def _factory(owner: Any) -> _AbstractVisionCapability:
        return _AbstractVisionCapability(owner, backend_id=_AbstractVisionCapability.backend_id)

    def _legacy_factory(owner: Any) -> _AbstractVisionCapability:
        return _AbstractVisionCapability(
            owner,
            backend_id=_AbstractVisionCapability.legacy_backend_id,
        )

    config_hint = (
        "Default: OpenAI HTTP via https://api.openai.com/v1. Set OPENAI_API_KEY. "
        "Set ABSTRACTVISION_PROVIDER=openai-compatible (alias: ABSTRACTVISION_BACKEND=openai-compatible) "
        "and OPENAI_BASE_URL to target a local/remote compatible /v1 endpoint. "
        "Set ABSTRACTVISION_PROVIDER=mflux|diffusers|sdcpp (alias: ABSTRACTVISION_BACKEND=...) to run local AbstractVision backends."
    )
    legacy_config_hint = (
        "Compatibility backend id: set OPENAI_BASE_URL to a local/remote compatible "
        "/v1 endpoint. New OpenAI configs should use abstractvision:openai or "
        "ABSTRACTVISION_PROVIDER=openai (alias: ABSTRACTVISION_BACKEND=openai) with OPENAI_API_KEY."
    )

    registry.register_vision_backend(
        backend_id=_AbstractVisionCapability.backend_id,
        factory=_factory,
        priority=0,
        description="AbstractVision capability plugin (OpenAI HTTP by default; compatible HTTP, MFLUX, Diffusers, or stable-diffusion.cpp via env/config).",
        config_hint=config_hint,
    )
    registry.register_vision_backend(
        backend_id=_AbstractVisionCapability.legacy_backend_id,
        factory=_legacy_factory,
        priority=-1,
        description="Compatibility backend id for AbstractVision OpenAI-compatible HTTP/local backend selection.",
        config_hint=legacy_config_hint,
    )
