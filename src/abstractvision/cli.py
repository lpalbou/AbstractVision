from __future__ import annotations

import argparse
import getpass
import json
import os
import shlex
import subprocess
import sys
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .artifacts import LocalAssetStore, is_artifact_ref
from .backends import (
    HuggingFaceDiffusersBackendConfig,
    HuggingFaceDiffusersVisionBackend,
    MFluxBackendConfig,
    MFluxVisionBackend,
    OpenAICompatibleBackendConfig,
    OpenAICompatibleVisionBackend,
    StableDiffusionCppBackendConfig,
    StableDiffusionCppVisionBackend,
)
from .backends.minimax_h3_torch import H3_SCHEDULES
from .errors import OptionalDependencyMissingError
from .lora_adapters import resolve_request_lora_adapters
from .model_capabilities import VisionModelCapabilitiesRegistry
from .model_downloads import (
    ABSTRACTFRAMEWORK_MLX_GEN_SOURCE,
    catalog_download_preset,
    catalog_target_scope,
    default_model_target,
    download_command,
    download_model_preset,
    find_model_preset,
    format_bytes,
    format_model_preset_rows,
    HuggingFaceAccessError,
    local_model_profile,
    MacOSGGUFUnsupportedError,
    model_presets,
    normalize_model_engine,
    package_schedule,
    package_schedules,
    plan_model_preset_download,
    resolve_hf_token,
    resolve_model_target_and_engine,
    resolve_schedule_adapter,
    resolve_sdcpp_model_selection,
    select_download_preset,
)
from .model_cache import default_hf_cache_root, default_legacy_model_root, ensure_hf_repo_snapshot
from .model_inventory import directory_files_and_bytes, preset_status
from .types import (
    MEMORY_MODES,
    ImageEditRequest,
    ImageGenerationRequest,
    ImageUpscaleRequest,
    ProviderAdapterInfo,
    VideoProgressEvent,
)
from .vision_manager import VisionManager

DEFAULT_REPL_BACKEND = ""
DEFAULT_DIFFUSERS_MODEL_ID = "runwayml/stable-diffusion-v1-5"
DEFAULT_DIFFUSERS_DEVICE = "auto"
DEFAULT_T2I_WIDTH = 512
DEFAULT_T2I_HEIGHT = 512
DEFAULT_T2I_STEPS = 10
DEFAULT_I2I_STEPS = 15
_REPEATED_REPL_FLAGS = {
    "lora",
    "lora_path",
    "lora_paths",
    "lora_scale",
    "lora_scales",
    "lora_weight_name",
    "lora_subfolder",
    "lora_adapter_name",
    "lora_target_role",
    "lora_target_roles",
    "reference_image",
    "reference_images",
}


class _CliVideoProgress:
    def __init__(self, *, enabled: bool = True, stream: Any = None) -> None:
        self.enabled = bool(enabled)
        self.stream = stream if stream is not None else sys.stderr
        self._wrote = False

    def __call__(self, event: VideoProgressEvent) -> None:
        if not self.enabled:
            return
        total_frames = event.total_frames
        step = event.step if event.step is not None else 0
        if event.total_steps is not None and event.total_steps > 0:
            primary_part = f"{step}/{event.total_steps} steps"
        else:
            primary_part = f"{step} steps"
        display_progress = event.progress if event.progress is not None else event.step_progress
        if display_progress is None and event.total_steps is not None and event.total_steps > 0:
            display_progress = float(step) / float(event.total_steps)
        if display_progress is None:
            display_progress = event.frame_progress
        if display_progress is not None:
            progress_part = f" ({max(0.0, min(1.0, float(display_progress))) * 100:5.1f}%)"
        else:
            progress_part = ""
        context_part = ""
        if total_frames is not None and total_frames > 0:
            frame = event.frame if event.frame is not None else 0
            context_part = f" frame {frame}/{total_frames}"
        task = str(event.task or "").replace("-", "_")
        media = "video" if "video" in task or total_frames is not None else "image"
        message = f"Generating {media}: {primary_part}{progress_part} {event.phase}{context_part}"
        print("\r" + message, end="", file=self.stream, flush=True)
        self._wrote = True
        if str(event.phase or "").lower() == "complete":
            self.close()

    def close(self) -> None:
        if self.enabled and self._wrote:
            print(file=self.stream, flush=True)
            self._wrote = False


def _generic_mlx_backend_error() -> str:
    return (
        "AbstractVision does not have a generic MLX image/video backend yet. "
        "Use `--target mlx` to browse MLX artifacts and `--provider mlx-gen` "
        "(or `mlx-gen/<exact-model-id>`) for MLX-Gen-compatible MLX image/video models."
    )


def _normalize_cli_provider(value: Any) -> str:
    provider = str(value or "").strip().lower().replace("_", "-")
    if provider in {"mflux", "m-flux", "mlxgen", "mlx-gen"}:
        return "mlx-gen"
    return provider


def _normalize_catalog_task_filter(value: Any) -> str:
    raw = str(value or "").strip().lower().replace("-", "_")
    return {
        "t2i": "text_to_image",
        "i2i": "image_to_image",
        "image_edit": "image_to_image",
        "upscale": "image_upscale",
        "image_upscale": "image_upscale",
        "image_upscaling": "image_upscale",
        "super_resolution": "image_upscale",
        "t2v": "text_to_video",
        "i2v": "image_to_video",
        "video": "text_to_video",
        "video_generation": "text_to_video",
    }.get(raw, raw)


def _env(key: str, default: Optional[str] = None) -> Optional[str]:
    v = os.environ.get(key)
    if v is None:
        return default
    s = str(v).strip()
    return s if s else default


def _env_bool(key: str, default: bool = False) -> bool:
    v = _env(key)
    if v is None:
        return bool(default)
    return str(v).strip().lower() in {"1", "true", "yes", "on"}


def _runtime_supported_tasks_for_catalog_preset(
    preset: Any,
    *,
    model_id: str,
    registry_tasks: Sequence[str],
) -> List[str]:
    tasks = [str(task_name) for task_name in registry_tasks]
    engine = normalize_model_engine(getattr(preset, "engine", None))
    try:
        if engine == "diffusers":
            backend = HuggingFaceDiffusersVisionBackend(
                config=HuggingFaceDiffusersBackendConfig(
                    model_id=str(model_id),
                    device="cpu",
                    allow_download=False,
                )
            )
        elif engine in {"mflux", "mlx-gen"}:
            backend = MFluxVisionBackend(
                config=MFluxBackendConfig(model=str(getattr(preset, "key", model_id)))
            )
        elif engine == "stable-diffusion.cpp":
            backend = StableDiffusionCppVisionBackend(
                config=StableDiffusionCppBackendConfig(
                    sd_cli_path="sd-cli",
                    model=str(getattr(preset, "key", model_id)),
                    capabilities_model_id=str(model_id),
                )
            )
        else:
            return tasks
        allowed = {str(task_name) for task_name in backend.get_capabilities().supported_tasks or []}
        return [task_name for task_name in tasks if task_name in allowed]
    except Exception:
        return tasks


def _default_repl_backend() -> str:
    explicit = _env("ABSTRACTVISION_PROVIDER") or _env("ABSTRACTVISION_BACKEND")
    if explicit:
        return str(explicit)
    if _env("OPENAI_BASE_URL"):
        return "openai"
    return DEFAULT_REPL_BACKEND


def _print_json(obj: Any) -> None:
    print(json.dumps(obj, indent=2, sort_keys=True))


def _open_file(path: Path) -> None:
    p = Path(path).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(str(p))
    if sys.platform == "darwin":
        subprocess.run(["open", str(p)], check=False)
        return
    if sys.platform.startswith("win"):
        # Best-effort. `start` is a shell built-in.
        subprocess.run(["cmd", "/c", "start", "", str(p)], check=False)
        return
    subprocess.run(["xdg-open", str(p)], check=False)


def _interactive_hf_token_retry(
    error: HuggingFaceAccessError,
    *,
    current_token: Optional[str] = None,
    json_mode: bool = False,
) -> Optional[str]:
    if json_mode or not sys.stdin.isatty():
        return None
    print(error, file=sys.stderr)
    if current_token:
        prompt = (
            "Paste a different Hugging Face token to retry now (input hidden, blank to abort): "
        )
    else:
        prompt = "Paste a Hugging Face token to retry now (input hidden, blank to abort): "
    try:
        entered = str(getpass.getpass(prompt)).strip()
    except (EOFError, KeyboardInterrupt):
        entered = ""
    return entered or None


def _build_openai_backend_from_args(args: argparse.Namespace) -> OpenAICompatibleVisionBackend:
    base_url = str(args.base_url or "").strip()
    if not base_url:
        raise SystemExit("Missing --base-url (or $OPENAI_BASE_URL).")
    timeout_s = getattr(args, "timeout_s", None)
    cfg = OpenAICompatibleBackendConfig(
        base_url=base_url,
        api_key=str(args.api_key) if args.api_key else None,
        model_id=str(args.model_id) if args.model_id else None,
        timeout_s=float(timeout_s) if timeout_s is not None else 300.0,
        models_path=str(getattr(args, "models_path", None) or "/models"),
        image_generations_path=str(args.images_generations_path),
        image_edits_path=str(args.images_edits_path),
        text_to_video_path=str(args.text_to_video_path) if args.text_to_video_path else None,
        image_to_video_path=str(args.image_to_video_path) if args.image_to_video_path else None,
        image_to_video_mode=str(args.image_to_video_mode),
    )
    return OpenAICompatibleVisionBackend(config=cfg)


def _first_nonempty(*values: Any) -> Optional[str]:
    for v in values:
        if v is None:
            continue
        s = str(v).strip()
        if s:
            return s
    return None


def _split_provider_prefix(model: Optional[str]) -> Tuple[Optional[str], Optional[str]]:
    s = str(model or "").strip()
    if not s or "/" not in s:
        return None, s or None
    head, tail = s.split("/", 1)
    head = head.strip().lower().replace("_", "-")
    if head in {
        "openai",
        "openai-compatible",
        "openai_compatible",
        "proxy",
        "diffusers",
        "huggingface",
        "hf",
        "mlx",
        "mlx-gen",
        "mlxgen",
        "mflux",
        "m-flux",
        "sdcpp",
        "stable-diffusion.cpp",
        "stable-diffusion-cpp",
        "stable_diffusion_cpp",
    }:
        return _normalize_cli_provider(head), tail.strip() or None
    return None, s or None


def _all_files_kwargs(args: argparse.Namespace) -> Dict[str, Any]:
    """`download --all-files`: Diffusers presets then take every file their patterns match."""

    return {"all_files": True} if bool(getattr(args, "all_files", False)) else {}


def _resolve_cached_diffusers_model_id(model_id: str) -> str:
    """Resolve a curated diffusers preset to the HF cache when possible."""

    candidate = str(model_id or "").strip()
    if not candidate:
        return candidate
    try:
        preset = find_model_preset(
            candidate, target="diffusers", engine="diffusers", require_8bit=False
        )
    except Exception:
        try:
            preset = find_model_preset(
                candidate, target="gguf", engine="diffusers", require_8bit=True
            )
        except MacOSGGUFUnsupportedError:
            raise
        except Exception:
            return candidate

    legacy_root = default_legacy_model_root()
    legacy_dir = legacy_root / preset.local_dir_name
    try:
        ensure_hf_repo_snapshot(
            preset.repo_id,
            source_dir=legacy_dir,
            cache_dir=str(default_hf_cache_root()),
            cleanup_source=True,
        )
    except Exception:
        pass
    return str(preset.repo_id).strip() or candidate


# The local default of the one-shot commands (t2i, i2i, ...) when no provider, model, environment
# variable or base URL is given: FLUX.2 [klein] 4B in 8 bits on the machine's own engine.
LOCAL_DEFAULT_MODEL_ID = "black-forest-labs/FLUX.2-klein-4B"
LOCAL_DEFAULT_MLX_GEN_MODEL_ID = "AbstractFramework/flux.2-klein-4b-8bit"
# On an NVIDIA card the Diffusers backend runs the same 8-bit package (`flux2_torch`).
LOCAL_DEFAULT_CUDA_MODEL_ID = "AbstractFramework/flux.2-klein-4b-8bit"


def default_local_provider(profile: Optional[str] = None) -> str:
    """The local engine for this machine: ``mlx-gen`` on Apple silicon, ``diffusers`` on an NVIDIA
    card (the AbstractFramework 8-bit package on a pipeline of AbstractVision's own) and on the
    processor (the official repository)."""
    profile = str(profile or local_model_profile()).strip().lower()
    if profile == "apple-silicon":
        return "mlx-gen"
    return "diffusers"


def default_local_model_id(provider_kind: str, profile: Optional[str] = None) -> str:
    if provider_kind == "mlx-gen":
        return LOCAL_DEFAULT_MLX_GEN_MODEL_ID
    profile = str(profile or local_model_profile()).strip().lower()
    if provider_kind == "diffusers" and profile == "cuda":
        return LOCAL_DEFAULT_CUDA_MODEL_ID
    return LOCAL_DEFAULT_MODEL_ID


def _local_default_download_command(provider_kind: str) -> str:
    """The `download` command that fetches the package `provider_kind` loads for this machine's local
    default (`download_command` of the package that engine selects; the model id alone selects by the
    host's target order, which on a processor-only host is the GGUF package, not the Diffusers pipeline)."""

    model = default_local_model_id(provider_kind)
    try:
        preset = select_download_preset(model, engine=provider_kind)
        return download_command(preset.repo_id, engine=preset.engine)
    except ValueError:
        return f"no `abstractvision download` command selects it on this host; see `abstractvision show-model {model}`"


def _build_manager_from_args(args: argparse.Namespace) -> VisionManager:
    store = LocalAssetStore(args.store_dir) if args.store_dir else LocalAssetStore()
    explicit_provider = (
        getattr(args, "provider", None)
        or getattr(args, "backend", None)
        or _env("ABSTRACTVISION_PROVIDER")
        or _env("ABSTRACTVISION_BACKEND")
    )
    defaulted_provider = False
    if explicit_provider:
        provider_kind = _normalize_cli_provider(explicit_provider)
    elif str(getattr(args, "base_url", None) or _env("OPENAI_BASE_URL") or "").strip():
        # A remote endpoint was configured: it is the choice.
        provider_kind = "openai"
    else:
        provider_kind = default_local_provider()
        defaulted_provider = True

    model_value = _first_nonempty(
        getattr(args, "model", None),
        getattr(args, "model_id", None),
        getattr(args, "mflux_model", None),
        _env("ABSTRACTVISION_MODEL"),
        _env("ABSTRACTVISION_MODEL_ID"),
        _env("ABSTRACTVISION_MFLUX_MODEL"),
    )
    prefix_provider, unprefixed_model = _split_provider_prefix(model_value)
    if prefix_provider == "mlx":
        raise SystemExit(_generic_mlx_backend_error())
    if prefix_provider and not str(getattr(args, "provider", "") or "").strip():
        provider_kind = prefix_provider
    if unprefixed_model is not None:
        model_value = unprefixed_model
    if defaulted_provider and not model_value:
        model_value = default_local_model_id(provider_kind)
        print(
            f"No --provider or --model: using {provider_kind} with {model_value}, this machine's local default "
            f"(FLUX.2 [klein] 4B). Download it once with: {_local_default_download_command(provider_kind)}",
            file=sys.stderr,
        )

    if provider_kind == "mlx":
        raise SystemExit(_generic_mlx_backend_error())
    if provider_kind == "mlx-gen":
        backend = MFluxVisionBackend(
            config=MFluxBackendConfig(
                model=str(model_value) if model_value else None,
                base_model=str(getattr(args, "mflux_base_model", None) or "") or None,
                model_dir=str(getattr(args, "mflux_model_dir", None) or "") or None,
                allow_download=bool(getattr(args, "mflux_allow_download", False)),
            )
        )
    elif provider_kind in {"openai", "openai-compatible", "openai_compatible", "proxy"}:
        if model_value and not getattr(args, "model_id", None):
            setattr(args, "model_id", model_value)
        backend = _build_openai_backend_from_args(args)
    elif provider_kind in {"diffusers", "huggingface", "hf", "hf-diffusers"}:
        model_id = str(model_value or DEFAULT_DIFFUSERS_MODEL_ID).strip()
        if not model_id:
            model_id = DEFAULT_DIFFUSERS_MODEL_ID
        try:
            model_id = _resolve_cached_diffusers_model_id(model_id)
        except MacOSGGUFUnsupportedError as e:
            raise SystemExit(str(e)) from e
        backend = HuggingFaceDiffusersVisionBackend(
            config=HuggingFaceDiffusersBackendConfig(
                model_id=model_id,
                device=str(
                    getattr(args, "diffusers_device", DEFAULT_DIFFUSERS_DEVICE)
                    or DEFAULT_DIFFUSERS_DEVICE
                ),
                torch_dtype=str(getattr(args, "diffusers_torch_dtype", None) or "") or None,
                allow_download=bool(getattr(args, "diffusers_allow_download", False)),
                auto_retry_fp32=bool(getattr(args, "diffusers_auto_retry_fp32", True)),
                # Read by the MiniMax-H3 route only: its schedule.
                base_model=str(getattr(args, "mflux_base_model", None) or "") or None,
            )
        )
    elif provider_kind in {
        "sdcpp",
        "stable-diffusion.cpp",
        "stable-diffusion-cpp",
        "stable_diffusion_cpp",
    }:
        sdcpp_model = str(model_value or getattr(args, "sdcpp_model", None) or "") or None
        sdcpp_diffusion_model = str(getattr(args, "sdcpp_diffusion_model", None) or "") or None
        sdcpp_vae = str(getattr(args, "sdcpp_vae", None) or "") or None
        sdcpp_llm = str(getattr(args, "sdcpp_llm", None) or "") or None
        sdcpp_llm_vision = str(getattr(args, "sdcpp_llm_vision", None) or "") or None
        resolved_sdcpp = None
        if sdcpp_model and not any((sdcpp_diffusion_model, sdcpp_vae, sdcpp_llm, sdcpp_llm_vision)):
            candidate_path = Path(str(sdcpp_model)).expanduser()
            if not candidate_path.exists():
                try:
                    resolved_sdcpp = resolve_sdcpp_model_selection(
                        str(sdcpp_model), allow_download=False
                    )
                except MacOSGGUFUnsupportedError as e:
                    raise SystemExit(str(e)) from e
                except ValueError:
                    resolved_sdcpp = None
                except RuntimeError as e:
                    raise SystemExit(str(e)) from e
        backend = StableDiffusionCppVisionBackend(
            config=StableDiffusionCppBackendConfig(
                sd_cli_path=str(getattr(args, "sdcpp_bin", None) or "sd-cli"),
                model=(resolved_sdcpp.model if resolved_sdcpp is not None else sdcpp_model),
                capabilities_model_id=(
                    resolved_sdcpp.capabilities_model_id if resolved_sdcpp is not None else None
                ),
                diffusion_model=(
                    resolved_sdcpp.diffusion_model
                    if resolved_sdcpp is not None
                    else sdcpp_diffusion_model or None
                ),
                vae=resolved_sdcpp.vae if resolved_sdcpp is not None else sdcpp_vae or None,
                llm=resolved_sdcpp.llm if resolved_sdcpp is not None else sdcpp_llm or None,
                llm_vision=(
                    resolved_sdcpp.llm_vision
                    if resolved_sdcpp is not None
                    else sdcpp_llm_vision or None
                ),
                extra_args=tuple(
                    shlex.split(str(getattr(args, "sdcpp_extra_args", "") or ""))
                    if getattr(args, "sdcpp_extra_args", None)
                    else ()
                ),
                timeout_s=(
                    float(getattr(args, "timeout_s"))
                    if getattr(args, "timeout_s", None) is not None
                    else None
                ),
                cwd=None,
            )
        )
    else:
        raise SystemExit(
            "Unknown provider/backend. Supported one-shot providers: openai, openai-compatible, diffusers, sdcpp, mlx-gen."
        )
    reg = VisionModelCapabilitiesRegistry()

    cap_model_id = (
        str(args.capabilities_model_id) if getattr(args, "capabilities_model_id", None) else None
    )
    if cap_model_id and cap_model_id not in set(reg.list_models()):
        raise SystemExit(
            f"--capabilities-model-id '{cap_model_id}' is not present in the registry. "
            "Use `abstractvision models` to list known ids, or omit this flag to disable gating."
        )

    return VisionManager(
        backend=backend, store=store, model_id=cap_model_id, registry=reg if cap_model_id else None
    )


def _download_entry(dl: Any, spec: Any) -> Dict[str, Any]:
    """One catalog download of `spec` with its state on this host."""

    entry: Dict[str, Any] = {
        "key": dl.key,
        "repo_id": dl.repo_id,
        "engine": dl.engine,
        "target": dl.target,
        "bits": dl.bits,
        "source": dl.source,
        "recommended": bool(dl.recommended),
        "gated": bool(dl.gated),
        "license_name": spec.license_name or None,
        "notes": dl.notes,
    }
    preset = catalog_download_preset(dl.repo_id, target=dl.target, engine=dl.engine)
    if preset is not None:
        entry.update(preset_status(preset))
    return entry


def _model_entry(spec: Any) -> Dict[str, Any]:
    return {
        "model_id": spec.model_id,
        "provider": spec.provider,
        "license": spec.license,
        "license_name": spec.license_name or None,
        "tasks": sorted(spec.tasks.keys()),
        "notes": spec.notes,
        "downloads": [_download_entry(dl, spec) for dl in spec.downloads],
    }


def _cmd_models(args: argparse.Namespace) -> int:
    reg = VisionModelCapabilitiesRegistry()
    if bool(getattr(args, "json", False)):
        _print_json([_model_entry(reg.get(mid)) for mid in reg.list_models()])
        return 0
    for mid in reg.list_models():
        print(mid)
    return 0


def _cmd_tasks(_: argparse.Namespace) -> int:
    reg = VisionModelCapabilitiesRegistry()
    for t in reg.list_tasks():
        task_spec = reg.get_task(t)
        desc = task_spec.get("description")
        maturity = str(task_spec.get("maturity") or "").strip().lower()
        maturity_suffix = " (experimental)" if maturity == "experimental" else ""
        if isinstance(desc, str) and desc.strip():
            print(f"{t}{maturity_suffix}: {desc.strip()}")
        else:
            print(f"{t}{maturity_suffix}")
    return 0


def _cmd_show_model(args: argparse.Namespace) -> int:
    reg = VisionModelCapabilitiesRegistry()
    spec = reg.get(str(args.model_id))
    entry = _model_entry(spec)
    downloads = entry["downloads"]
    mlx_gen_repos = [dl.repo_id for dl in spec.downloads if str(dl.engine) == "mlx-gen"]
    schedules = _schedule_adapters(spec.model_id, *mlx_gen_repos) if mlx_gen_repos else []
    if not schedules:
        # Without mlx-gen, the schedules of a package the Diffusers backend runs (MiniMax-H3).
        for dl in spec.downloads:
            preset = catalog_download_preset(dl.repo_id, target=dl.target, engine=dl.engine)
            if preset is not None and str(dl.engine) == "diffusers" and package_schedules(preset):
                schedules = _preset_schedule_adapters(preset)
                break
    if bool(getattr(args, "json", False)):
        if schedules:
            entry["schedules"] = schedules
        entry["task_specs"] = {
            task_name: {
                "inputs": list(ts.inputs),
                "outputs": list(ts.outputs),
                "params": dict(ts.params),
                "requires": dict(ts.requires) if isinstance(ts.requires, dict) else None,
            }
            for task_name, ts in sorted(spec.tasks.items())
        }
        _print_json(entry)
        return 0
    runtime_route_specs = _mlx_gen_runtime_task_specs(
        [
            str(args.model_id),
            str(spec.model_id),
            *[
                str(dl.repo_id)
                for dl in spec.downloads
                if str(getattr(dl, "engine", "") or "").strip().lower() == "mlx-gen"
            ],
        ]
    )
    print(spec.model_id)
    print(f"provider: {spec.provider}")
    print(f"license: {spec.license}" + (f" ({spec.license_name})" if spec.license_name else ""))
    if spec.notes:
        print(f"notes: {spec.notes}")
    if spec.downloads:
        print("downloads:")
        for entry in downloads:
            bits = str(entry["bits"]) if entry["bits"] is not None else "n/a"
            line = (
                f"  - {entry['key']}  engine={entry['engine']}  target={entry['target']}  bits={bits}  "
                f"repo={entry['repo_id']}"
            )
            if entry["source"]:
                line += f"  source={entry['source']}"
            if entry["recommended"]:
                line += "  (recommended)"
            print(line)
            for detail in _download_detail_lines(entry):
                print(f"      {detail}")
            if entry["notes"]:
                print(f"      notes: {entry['notes']}")
    if schedules:
        print("schedules (base_model):")
        for item in schedules:
            if item["adapter"] is None:
                print(f"  - {item['base_model']}: loads no adapter")
                continue
            state = f"cached at {item['adapter_path']}" if item["adapter_path"] else "absent"
            print(
                f"  - {item['base_model']}: loads {item['adapter']} ({state}); "
                f"`abstractvision download <package> --base-model {item['base_model']}` fetches it"
            )
    print("tasks:")
    for task_name, ts in sorted(spec.tasks.items()):
        print(f"  - {task_name}")
        if ts.requires:
            print(f"      requires: {json.dumps(ts.requires, sort_keys=True)}")
        if ts.params:
            required = sorted(
                [
                    k
                    for k, v in ts.params.items()
                    if isinstance(v, dict) and v.get("required") is True
                ]
            )
            optional = sorted(
                [
                    k
                    for k, v in ts.params.items()
                    if isinstance(v, dict) and v.get("required") is False
                ]
            )
            if required:
                print(f"      required params: {', '.join(required)}")
            if optional:
                print(f"      optional params: {', '.join(optional)}")
            defaults = {
                key: value.get("default")
                for key, value in sorted(ts.params.items())
                if isinstance(value, dict) and "default" in value
            }
            if defaults:
                print(
                    "      defaults: "
                    + ", ".join(f"{key}={json.dumps(value)}" for key, value in defaults.items())
                )
    if runtime_route_specs:
        print("runtime routes:")
        for route_model_id in sorted(runtime_route_specs.keys()):
            print(f"  - {route_model_id}")
            for task_name, task_spec in sorted(runtime_route_specs[route_model_id].items()):
                print(f"      task: {task_name}")
                if "supports_lora" in task_spec:
                    print(f"        supports_lora: {bool(task_spec.get('supports_lora'))}")
                if task_spec.get("lora_status") is not None:
                    print(f"        lora_status: {task_spec.get('lora_status')}")
                roles = [str(value) for value in (task_spec.get("lora_target_roles") or []) if str(value).strip()]
                if roles:
                    print(f"        lora_target_roles: {', '.join(roles)}")
                if task_spec.get("lora_validation_profile"):
                    print(
                        f"        lora_validation_profile: {task_spec.get('lora_validation_profile')}"
                    )
    return 0


def _download_detail_lines(entry: Dict[str, Any]) -> List[str]:
    lines: List[str] = []
    if entry["gated"]:
        terms = f"the {entry['license_name']}" if entry.get("license_name") else "its terms"
        facts = [f"access: gated (accept {terms} at https://huggingface.co/{entry['repo_id']} while logged in)"]
    else:
        facts = ["access: open"]
    if "cache" in entry:
        facts.append(f"cache: {_cache_label(entry)}")
    lines.append("  ".join(facts))
    if "memory_modes" in entry:
        lines.append(f"memory modes on this host: {_memory_modes_label(entry)}")
    lines.extend(_memory_peak_lines(entry))
    return lines


def _cache_label(status: Dict[str, Any], *, short: bool = False) -> str:
    """What a local look at the cache found (`preset_status`); only `download` compares it with the Hub."""

    state = status.get("cache")
    if state == "cached":
        return f"cached ({format_bytes(status.get('cache_bytes'))})"
    if state == "incomplete":
        if short:
            return "incomplete"
        held = f"{format_bytes(status['cache_bytes'])} in cache: " if status.get("cache_bytes") is not None else ""
        return f"incomplete ({held}{'; '.join(status.get('cache_gaps') or [])})"
    return "absent"


def _memory_modes_label(status: Dict[str, Any]) -> str:
    modes = status.get("memory_modes")
    return ",".join(modes) if modes else "not available on this host"


def _memory_peak_lines(status: Dict[str, Any]) -> List[str]:
    """`memory_peaks` (and the smallest memory tested) as listing lines; a run mlx-gen publishes on
    several tasks' rows is one line naming them."""

    tasks_of: Dict[Tuple[Any, ...], List[str]] = {}
    for peak in status.get("memory_peaks") or []:
        run = tuple(peak.get(key) for key in ("memory_mode", "width", "height", "frames", "steps", "peak_bytes"))
        tasks_of.setdefault(run, []).append(str(peak.get("task")))
    lines = [
        f"memory ({mode}, measured by mlx-gen): peak {format_bytes(peak_bytes)} at {width}x{height}, "
        f"{frames} frames, {steps} steps ({', '.join(tasks)})"
        for (mode, width, height, frames, steps, peak_bytes), tasks in tasks_of.items()
    ]
    smallest = status.get("smallest_tested_memory_gb") or {}
    if smallest:
        lines.append(
            "smallest memory mlx-gen tested: " + ", ".join(f"{mode} {gb} GB" for mode, gb in smallest.items())
        )
    return lines


def _preset_schedule_adapters(preset: Any) -> list[dict[str, Any]]:
    """Each schedule of a catalog package, with the adapter it loads and its cached path.

    Empty when the package has no schedule, none of them loads an adapter, or its engine cannot
    name them here (mlx-gen is not installed)."""

    try:
        out: list[dict[str, Any]] = []
        for schedule in package_schedules(preset):
            resolved = resolve_schedule_adapter(preset, schedule)
            out.append(
                {
                    "base_model": schedule,
                    "adapter": resolved[0] if resolved else None,
                    "adapter_path": resolved[1] if resolved else None,
                }
            )
    except Exception:
        return []
    return out if any(item["adapter"] for item in out) else []


def _schedule_adapters(*selectors: Any) -> List[Dict[str, Any]]:
    """Each schedule of the family `selectors` name, with the adapter it loads and its cached path.

    Empty without mlx-gen, or when no schedule of the family loads an adapter."""

    try:
        from .backends.mflux import mlx_gen_schedules, resolve_mlx_gen_schedule_adapter

        out: List[Dict[str, Any]] = []
        for schedule in mlx_gen_schedules(*selectors):
            resolved = resolve_mlx_gen_schedule_adapter(schedule)
            out.append(
                {
                    "base_model": schedule,
                    "adapter": resolved[0] if resolved else None,
                    "adapter_path": resolved[1] if resolved else None,
                }
            )
    except Exception:
        return []
    return out if any(item["adapter"] for item in out) else []


def _cmd_provider_models(args: argparse.Namespace) -> int:
    if bool(getattr(args, "openai", False)):
        base_url = (
            str(args.base_url).strip()
            if getattr(args, "base_url", None)
            else str(_env("OPENAI_BASE_URL", "https://api.openai.com/v1") or "").strip()
        )
    else:
        base_url = str(getattr(args, "base_url", None) or _env("OPENAI_BASE_URL") or "").strip()
    if not base_url:
        raise SystemExit("Missing --base-url (or use --openai for https://api.openai.com/v1).")

    api_key = getattr(args, "api_key", None)
    if api_key is None:
        api_key = _env("OPENAI_API_KEY")
    backend = OpenAICompatibleVisionBackend(
        config=OpenAICompatibleBackendConfig(
            base_url=base_url,
            api_key=str(api_key) if api_key else None,
            timeout_s=float(getattr(args, "timeout_s", 300.0)),
            models_path=str(getattr(args, "models_path", None) or "/models"),
        )
    )
    models = backend.list_provider_models(task=getattr(args, "task", None))
    if bool(getattr(args, "json", False)):
        _print_json([asdict(m) for m in models])
    else:
        for m in models:
            print(m.id)
    return 0


def _cmd_provider_adapters(args: argparse.Namespace) -> int:
    provider_kind = _normalize_cli_provider(
        getattr(args, "provider", None)
        or _env("ABSTRACTVISION_PROVIDER")
        or _env("ABSTRACTVISION_BACKEND")
        or "mlx-gen"
    )
    if provider_kind != "mlx-gen":
        raise SystemExit("Adapter discovery is currently implemented for the mlx-gen backend.")
    backend = MFluxVisionBackend(
        config=MFluxBackendConfig(
            model=str(getattr(args, "model", None) or "") or None,
            base_model=str(getattr(args, "mflux_base_model", None) or "") or None,
            model_dir=str(getattr(args, "mflux_model_dir", None) or "") or None,
        )
    )
    adapters = backend.list_provider_adapters(
        model=getattr(args, "model", None),
        task=getattr(args, "task", None),
    )
    if bool(getattr(args, "json", False)):
        _print_json([asdict(item) for item in adapters])
        return 0

    def _status_summary(item: ProviderAdapterInfo) -> str:
        raw = item.raw if isinstance(item.raw, dict) else {}
        routes = raw.get("compatible_routes") if isinstance(raw.get("compatible_routes"), list) else []
        statuses: List[str] = []
        for route in routes:
            if not isinstance(route, dict):
                continue
            task = str(route.get("task") or "").strip()
            status = str(route.get("lora_status") or "").strip()
            if not task or not status:
                continue
            label = f"{task}:{status}"
            if label not in statuses:
                statuses.append(label)
        return ",".join(statuses)

    rows = [
        [
            item.id,
            ",".join(item.compatible_models),
            ",".join(item.compatible_tasks),
            _status_summary(item),
            ",".join(item.suggested_target_roles),
        ]
        for item in adapters
    ]
    for line in _format_table(
        ("adapter", "models", "tasks", "status", "roles"),
        rows,
    ):
        print(line)
    if adapters:
        print(
            "\nTip: use `--json` to inspect adapter defaults, quantization guidance, "
            "compatibility notes, and documentation links."
        )
    return 0


def _cmd_model_presets(args: argparse.Namespace) -> int:
    target = str(getattr(args, "target", "auto") or "auto")
    engine = str(getattr(args, "engine", "auto") or "auto")
    all_flag = bool(getattr(args, "all", False))
    include_non_8bit = all_flag
    include_all_targets = bool(getattr(args, "all_targets", False))
    try:
        resolved_target, resolved_engine = resolve_model_target_and_engine(
            target=target, engine=engine
        )
        selected_targets = catalog_target_scope(
            target=target, engine=engine, include_all_targets=include_all_targets
        )
        presets = model_presets(
            target=target,
            engine=engine,
            include_non_8bit=include_non_8bit,
            include_all_targets=include_all_targets,
        )
    except ValueError as e:
        raise SystemExit(str(e)) from e
    # Diffusers artifacts are typically full snapshots; treat them as opt-in when
    # listing, but don't force an 8-bit-only view that would otherwise be empty.
    if not include_non_8bit and resolved_target in {"diffusers", "hf-snapshot"}:
        include_non_8bit = True
        presets = model_presets(
            target=target,
            engine=engine,
            include_non_8bit=include_non_8bit,
            include_all_targets=include_all_targets,
        )
    if bool(getattr(args, "json", False)):
        _print_json([p.to_dict() for p in presets])
        return 0

    selected_target = "all" if include_all_targets else ",".join(selected_targets)
    selected_engine = resolved_engine or "any"
    if (
        not include_all_targets
        and str(target).strip().lower() in {"", "auto", "default"}
        and resolved_engine is None
    ):
        print(f"platform: {local_model_profile()}")
    print(f"target: {selected_target} (auto default: {default_model_target()})")
    print(f"provider/engine: {selected_engine}")
    if all_flag:
        print("policy: showing all presets (including explicit non-8-bit fallbacks)")
    elif resolved_target == "mlx" or resolved_engine == "mlx-gen":
        print(
            "policy: MLX-Gen models are exact published repo ids; q4 is recommended first, q8 is quality-focused; video fallbacks are listed when no q4/q8 artifact exists"
        )
    elif resolved_target == "diffusers":
        print("policy: Diffusers target includes full snapshots (16-bit/FP) by default")
    elif resolved_target == "hf-snapshot":
        print("policy: HF snapshot targets include full snapshots by default")
    else:
        print(
            "policy: quantized presets only by default; pass --all to show explicit non-quantized fallbacks"
        )
    print("tip: `abstractvision catalog` joins presets with the capability registry (tasks)")
    print(
        "tip: `download org/name` downloads arbitrary Hugging Face repos (not shown here) into the HF cache"
    )
    print()
    for line in format_model_preset_rows(presets):
        print(line)
    return 0


def _format_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> List[str]:
    if not rows:
        return [" ".join(headers)]
    widths = [max(len(str(row[i])) for row in [headers, *rows]) for i in range(len(headers))]
    fmt = "  ".join(f"{{:{w}}}" for w in widths)
    out = [fmt.format(*headers), fmt.format(*("-" * w for w in widths))]
    for row in rows:
        out.append(fmt.format(*[str(x) for x in row]))
    return out


_ROUTE_DISCOVERY_KEYS = (
    "supports_lora",
    "lora_status",
    "lora_target_roles",
    "lora_validation_profile",
)


def _route_discovery_payload(task_spec: Any) -> Dict[str, Any]:
    if not isinstance(task_spec, dict):
        return {}
    out: Dict[str, Any] = {}
    for key in _ROUTE_DISCOVERY_KEYS:
        if key in task_spec:
            out[key] = task_spec.get(key)
    return out


def _mlx_gen_runtime_task_specs(model_ids: Sequence[str], task: Optional[str] = None) -> Dict[str, Dict[str, Dict[str, Any]]]:
    wanted = [str(value).strip() for value in model_ids if str(value).strip()]
    if not wanted:
        return {}
    wanted_set = set(wanted)
    try:
        infos = MFluxVisionBackend(config=MFluxBackendConfig()).list_provider_models(task=task)
    except Exception:
        return {}
    out: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for info in infos:
        raw = info.raw if isinstance(info.raw, dict) else {}
        task_specs = raw.get("task_specs") if isinstance(raw.get("task_specs"), dict) else {}
        if not task_specs:
            continue
        candidates = {
            str(info.id or "").strip(),
            str(raw.get("model") or "").strip(),
            str(raw.get("repo_id") or "").strip(),
            str(raw.get("upstream_repo_id") or "").strip(),
        }
        candidates.discard("")
        matched = sorted(candidates & wanted_set)
        if not matched:
            continue
        extracted = {
            str(task_name): _route_discovery_payload(task_spec)
            for task_name, task_spec in task_specs.items()
            if _route_discovery_payload(task_spec)
        }
        if not extracted:
            continue
        for model_id in matched:
            out[model_id] = extracted
    return out


def _is_package_row(preset: Any) -> bool:
    """An AbstractFramework package, as a row of the engine that runs it: MLX-Gen, or the Diffusers
    backend where a PyTorch pipeline of its own reads the same repository (MiniMax-H3)."""

    return preset.source == ABSTRACTFRAMEWORK_MLX_GEN_SOURCE and (preset.target, preset.engine) in {
        ("mlx", "mlx-gen"),
        ("diffusers", "diffusers"),
    }


def _catalog_row_model_id(preset: Any) -> str:
    """The id a catalog row is listed under: a package is a model of its own, any other row is the
    model it downloads."""

    if _is_package_row(preset):
        return str(preset.repo_id)
    return str(preset.upstream_repo_id or preset.repo_id)


def _cmd_model_catalog(args: argparse.Namespace) -> int:
    """List capability models that have curated download presets."""

    task = _normalize_catalog_task_filter(getattr(args, "task", "") or "")
    target = str(getattr(args, "target", "auto") or "auto")
    engine = str(getattr(args, "engine", "auto") or "auto")
    include_non_8bit = bool(getattr(args, "all", False))
    include_all_targets = bool(getattr(args, "all_targets", False))
    try:
        resolved_target, resolved_engine = resolve_model_target_and_engine(
            target=target, engine=engine
        )
        selected_targets = catalog_target_scope(
            target=target, engine=engine, include_all_targets=include_all_targets
        )
    except ValueError as e:
        raise SystemExit(str(e)) from e

    reg = VisionModelCapabilitiesRegistry()
    try:
        presets = model_presets(
            target=target,
            engine=engine,
            include_non_8bit=True,
            include_all_targets=include_all_targets,
        )
    except ValueError as e:
        raise SystemExit(str(e)) from e
    if not include_non_8bit:
        # Recommended view: include quantized presets, plus a best-effort
        # fallback for any key/target/engine group that lacks one.
        grouped: Dict[tuple[str, str, str], List[Any]] = {}
        for preset in presets:
            grouped.setdefault((preset.key, preset.target, preset.engine), []).append(preset)
        filtered = []
        for group_presets in grouped.values():
            quantized = [
                p
                for p in group_presets
                if p.quantization_bits == 8
                or (
                    p.target == "mlx"
                    and p.engine in {"mflux", "mlx-gen"}
                    and p.quantization_bits in {1, 2, 4, 8}
                )
                or (_is_package_row(p) and p.quantization_bits in {1, 2, 4, 8})
            ]
            if quantized:
                filtered.extend(sorted(quantized, key=lambda p: (p.source_priority, p.repo_id)))
            else:
                filtered.append(
                    sorted(group_presets, key=lambda p: (p.source_priority, p.repo_id))[0]
                )
        presets = sorted(filtered, key=lambda p: (p.key, p.source_priority, p.repo_id))

    rows: List[Sequence[Any]] = []
    statuses: Dict[Tuple[str, str], Dict[str, Any]] = {}

    def _cached_status(preset: Any) -> Dict[str, Any]:
        key = (preset.repo_id, preset.target)
        if key not in statuses:
            statuses[key] = preset_status(preset)
        return statuses[key]

    runtime_route_specs = _mlx_gen_runtime_task_specs(
        [_catalog_row_model_id(p) for p in presets],
        task=task or None,
    )
    for preset in presets:
        registry_model_id = str(preset.upstream_repo_id or preset.repo_id)
        model_id = _catalog_row_model_id(preset)
        try:
            spec = reg.get(registry_model_id)
            supported_tasks = _runtime_supported_tasks_for_catalog_preset(
                preset,
                model_id=registry_model_id,
                registry_tasks=sorted(spec.tasks.keys()),
            )
        except Exception:
            # #FALLBACK: allow listing presets even if the capability registry is missing an entry.
            supported_tasks = []
        if task and task not in supported_tasks:
            continue
        if not supported_tasks:
            continue
        tasks = ",".join(supported_tasks)
        # MLX-Gen's route rows describe its own runtime, not a Diffusers row of the same model.
        is_mlx_gen = preset.engine in {"mflux", "mlx-gen"}
        route_specs = runtime_route_specs.get(model_id, {}) if is_mlx_gen else {}
        lora_statuses = [
            str(route_specs.get(task_name, {}).get("lora_status") or "").strip()
            for task_name in supported_tasks
            if route_specs.get(task_name)
        ]
        lora_statuses = [value for value in lora_statuses if value]
        lora_roles = sorted(
            {
                str(role).strip()
                for task_name in supported_tasks
                for role in (route_specs.get(task_name, {}).get("lora_target_roles") or [])
                if str(role).strip()
            }
        )
        if any(task_name in route_specs for task_name in supported_tasks):
            lora_display = lora_statuses[0] if lora_statuses else (
                "supported" if any(route_specs.get(task_name, {}).get("supports_lora") for task_name in supported_tasks) else "no"
            )
        else:
            lora_display = ""
        status = _cached_status(preset)
        rows.append(
            (
                model_id,
                preset.target,
                preset.engine,
                (str(preset.quantization_bits) if preset.quantization_bits is not None else "n/a")
                + ("*" if preset.recommended else ""),
                "gated" if preset.gated else "open",
                _cache_label(status, short=True),
                _memory_modes_label(status),
                lora_display,
                ",".join(lora_roles),
                preset.repo_id,
                preset.source,
                tasks,
            )
        )

    if bool(getattr(args, "json", False)):
        out: List[Dict[str, Any]] = []
        json_ids = {_catalog_row_model_id(p) for p in presets}
        for model_id in sorted(json_ids):
            matching_presets = [p for p in presets if _catalog_row_model_id(p) == model_id]
            registry_model_id = (
                str((matching_presets[0].upstream_repo_id or matching_presets[0].repo_id))
                if matching_presets
                else model_id
            )
            spec = reg.get(registry_model_id) if registry_model_id in reg.list_models() else None
            matching = [
                {
                    **p.to_dict(),
                    "tasks": _runtime_supported_tasks_for_catalog_preset(
                        p,
                        model_id=model_id,
                        registry_tasks=sorted(spec.tasks.keys()) if spec else [],
                    ),
                    **_cached_status(p),
                }
                for p in matching_presets
            ]
            if not matching:
                continue
            runtime_tasks: List[str] = []
            for item in matching:
                runtime_tasks.extend(str(task_name) for task_name in item.get("tasks") or [])
            runtime_tasks = sorted(set(runtime_tasks))
            if task and task not in runtime_tasks:
                continue
            if not runtime_tasks:
                continue
            out.append(
                {
                    "model_id": model_id,
                    "provider": spec.provider if spec else "unknown",
                    "license": spec.license if spec else "unknown",
                    "license_name": (spec.license_name or None) if spec else None,
                    "notes": spec.notes if spec else "",
                    "tasks": runtime_tasks,
                    "task_specs": (
                        {
                            task_name: {
                                **{
                                    "inputs": list(task_spec.inputs),
                                    "outputs": list(task_spec.outputs),
                                    "params": dict(task_spec.params),
                                    "requires": (
                                        dict(task_spec.requires)
                                        if isinstance(task_spec.requires, dict)
                                        else None
                                    ),
                                },
                                **runtime_route_specs.get(model_id, {}).get(task_name, {}),
                            }
                            for task_name, task_spec in sorted(spec.tasks.items())
                            if task_name in runtime_tasks
                        }
                        if spec
                        else {}
                    ),
                    "downloads": matching,
                }
            )
        _print_json(out)
        return 0

    selected_target = "all" if include_all_targets else ",".join(selected_targets)
    selected_engine = resolved_engine or "any"
    print(f"task: {task or 'any'}")
    if (
        not include_all_targets
        and str(target).strip().lower() in {"", "auto", "default"}
        and resolved_engine is None
    ):
        print(f"platform: {local_model_profile()}")
    print(f"target: {selected_target} (auto default: {default_model_target()})")
    print(f"provider/engine: {selected_engine}")
    print(
        "policy: lists exact published model ids; MLX-Gen q4/q8 and vetted pre-packed low-bit artifacts are separate models; video fallbacks appear when no quantized artifact exists (pass --all for full list)"
    )
    print(
        "tip: use `abstractvision show-model <model_id>` for the exact route contract; `catalog` is the browsing view"
    )
    print(
        "tip: MLX-Gen rows include route-level LoRA status and target roles when the local runtime exposes them"
    )
    print("tip: `abstractvision model-presets --all-targets --all` shows the raw preset table")
    print(
        "tip: bits* is the recommended package; gated repos need their licence accepted on the Hugging Face "
        "page; memory modes are those this host can run (`show-model` adds MLX-Gen's measured peaks); "
        "`download <model> --dry-run` gives the download size"
    )
    print(
        "tip: cache is a local look: `cached` is a snapshot with no gap visible offline (partial file, "
        "missing link or indexed shard, model_index.json component the package's patterns name, no "
        "weight file), `incomplete` one with such a gap, `absent` nothing in the cache; only `download` "
        "(or `--dry-run`) compares it with the Hub listing"
    )
    print()
    for line in _format_table(
        (
            "model_id",
            "target",
            "engine",
            "bits",
            "access",
            "cache",
            "memory_modes",
            "lora",
            "roles",
            "repo",
            "source",
            "tasks",
        ),
        rows,
    ):
        print(line)
    return 0


def _download_dry_run(
    preset: Any,
    args: argparse.Namespace,
    *,
    token: Optional[str],
    schedule: Optional[str],
    json_mode: bool,
    model_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """`download --dry-run`: the plan the download would follow, and whether it fits; nothing is written."""

    plan = _download_plan(preset, args, token=token, schedule=schedule, model_dir=model_dir)
    fits = plan.disk_space_error()
    item = preset.to_dict()
    item.update(dry_run=True, plan=plan.to_dict())
    if plan.base_model is not None:
        item.update(base_model=plan.base_model, adapter=plan.adapter, adapter_path=plan.adapter_path)
    if not json_mode:
        if plan.legacy_import is not None:
            files, size = directory_files_and_bytes(plan.legacy_import)
            print(
                f"cache: the legacy directory {plan.legacy_import} ({files} files, {format_bytes(size)}) would be "
                "imported into the Hugging Face cache; it would not be compared with the Hub, and nothing would be "
                "fetched for the package"
            )
        if plan.legacy_remove is not None:
            print(f"legacy: {plan.legacy_remove} would be removed; the cache already holds a snapshot of {preset.repo_id}")
        for line in plan.summary_lines():
            print(line)
        if fits:
            print(fits)
        if schedule is None:
            for hint in _schedule_adapter_hints(preset):
                print(hint)
        imported = " or imported" if plan.legacy_import is not None else ""
        if not plan.listed:
            print(f"dry run: nothing was downloaded{imported}; without the Hub listing nothing was sized")
        elif fits:
            print(
                f"dry run: nothing was downloaded{imported}; the download would not fit "
                f"({format_bytes(plan.required_bytes)} needed, {format_bytes(plan.free_bytes)} free)"
            )
        else:
            print(f"dry run: nothing was downloaded{imported}")
    return item


def _download_plan(
    preset: Any, args: argparse.Namespace, *, token: Optional[str], schedule: Optional[str], model_dir: Optional[Path]
) -> Any:
    """The download's whole plan, or SystemExit saying why none can be made (nothing is fetched then)."""

    try:
        return plan_model_preset_download(
            preset, base_model=schedule, model_dir=model_dir, token=token, **_all_files_kwargs(args)
        )
    except (HuggingFaceAccessError, ValueError, OptionalDependencyMissingError) as e:
        raise SystemExit(f"{e}\nNothing was downloaded.") from None


def _download_preset(
    preset: Any,
    args: argparse.Namespace,
    *,
    token: Optional[str],
    schedule: Optional[str],
    model_dir: Optional[Path],
    report: Any,
) -> Path:
    """`download`: the whole plan (package, companions, adapter) first, then the fetch; a wrong
    --base-model or an adapter that cannot be named stops the command before anything is written."""

    try:
        return download_model_preset(
            preset,
            base_model=schedule,
            model_dir=model_dir,
            token=token,
            max_workers=int(getattr(args, "max_workers", 4) or 4),
            report=report,
            **_all_files_kwargs(args),
        )
    except (ValueError, OptionalDependencyMissingError) as e:
        raise SystemExit(f"{e}\nNothing was downloaded.") from None


def _schedule_adapter_hints(preset: Any) -> List[str]:
    """For a model with schedules that load an adapter, how to fetch it (and whether it is cached)."""

    lines = []
    for item in _preset_schedule_adapters(preset):
        if item["adapter"] is None:
            continue
        if item["adapter_path"]:
            lines.append(f"adapter ({item['base_model']}): cached at {item['adapter_path']}")
        else:
            command = download_command(preset.repo_id, engine=preset.engine, base_model=item["base_model"])
            lines.append(f"adapter ({item['base_model']}): absent; fetch it with `{command}`")
    return lines


def _cmd_download_model(args: argparse.Namespace) -> int:
    target = str(getattr(args, "target", "auto") or "auto")
    engine = str(getattr(args, "engine", "auto") or "auto")
    raw_names = getattr(args, "names", None)
    if raw_names is None:
        raw_names = [getattr(args, "name", "")]
    names = [str(n).strip() for n in raw_names if str(n or "").strip()]

    def _maybe_engine_prefix(value: str) -> Optional[str]:
        candidate = normalize_model_engine(value)
        if candidate in {"mflux", "mlx-gen", "mlx", "diffusers", "stable-diffusion.cpp"}:
            return candidate
        return None

    try:
        normalized_engine = normalize_model_engine(engine)
        if len(names) >= 2:
            prefix_engine = _maybe_engine_prefix(names[0])
            if prefix_engine is not None and (
                normalized_engine is None or normalized_engine == prefix_engine
            ):
                engine = prefix_engine
                normalized_engine = prefix_engine
                names = names[1:]
        if len(names) == 1:
            solo_engine = _maybe_engine_prefix(names[0])
            if solo_engine is not None and (
                normalized_engine is None or normalized_engine == solo_engine
            ):
                raise SystemExit(
                    f"Missing model name after engine prefix {names[0]!r}. "
                    f"List presets with: abstractvision model-presets --provider {names[0]}"
                )
    except ValueError as e:
        raise SystemExit(str(e)) from e
    if not names:
        raise SystemExit(
            "Missing model name. Use `abstractvision model-presets` to list curated presets."
        )

    try:
        # Validates --target/--provider; the download then reports the selected preset's own ones.
        resolve_model_target_and_engine(target=target, engine=engine)
    except ValueError as e:
        raise SystemExit(str(e)) from e
    model_dir = Path(str(args.model_dir)).expanduser() if getattr(args, "model_dir", None) else None
    results: List[Dict[str, Any]] = []
    json_mode = bool(getattr(args, "json", False))
    cli_token = resolve_hf_token(str(getattr(args, "token", None) or "") or None)
    allow_non_8bit = bool(getattr(args, "allow_non_8bit", False))
    bits = getattr(args, "bits", None)
    schedule = str(getattr(args, "base_model", None) or "").strip() or None

    def _report(line: str) -> None:
        if not json_mode:
            print(line)

    for idx, name in enumerate(names):
        if not json_mode and len(names) > 1:
            if idx:
                print()
            print(f"name: {name}")
        try:
            preset = select_download_preset(
                name, target=target, engine=engine, bits=bits, allow_non_8bit=allow_non_8bit
            )
        except ValueError as e:
            raise SystemExit(str(e)) from e

        if not json_mode:
            print(f"selected: {preset.repo_id}")
            if not preset.in_catalog:
                print("catalog: not in the AbstractVision catalog; every file of the repository is downloaded")
            else:
                print(
                    f"target: {preset.target}; engine: {preset.engine}; bits: {preset.quantization_bits or 'n/a'}"
                )
            if preset.upstream_repo_id and preset.source != "official":
                print(f"#FALLBACK: upstream source is {preset.upstream_repo_id}; this is its {preset.source} artifact.")
            if preset.notes:
                print(preset.notes)

        if bool(getattr(args, "dry_run", False)):
            results.append(
                _download_dry_run(preset, args, token=cli_token, schedule=schedule, json_mode=json_mode, model_dir=model_dir)
            )
            continue

        if preset.engine == "stable-diffusion.cpp":
            # Ensure the runtime exists (auto-installs `sd-cli` on Apple Silicon by default).
            try:
                from abstractvision.backends.stable_diffusion_cpp import require_sd_cli  # type: ignore

                require_sd_cli(os.environ.get("ABSTRACTVISION_SDCPP_BIN", "sd-cli") or "sd-cli")
            except Exception as e:
                raise SystemExit(str(e)) from e

        fetch = {"schedule": schedule, "model_dir": model_dir, "report": _report}
        try:
            try:
                path = _download_preset(preset, args, token=cli_token, **fetch)
            except HuggingFaceAccessError as e:
                retry_token = _interactive_hf_token_retry(
                    e, current_token=cli_token, json_mode=json_mode
                )
                if retry_token is None:
                    raise SystemExit(str(e)) from e
                try:
                    path = _download_preset(preset, args, token=retry_token, **fetch)
                    cli_token = retry_token
                except (HuggingFaceAccessError, RuntimeError) as e2:
                    raise SystemExit(str(e2)) from e2
            except RuntimeError as e:
                raise SystemExit(str(e)) from e
        except KeyboardInterrupt:
            print(
                f"Download of {preset.repo_id} interrupted. The files that completed stay in the Hugging Face "
                f"cache ({default_hf_cache_root()}); the same command continues with the rest.",
                file=sys.stderr,
            )
            raise SystemExit(130) from None

        item = preset.to_dict()
        item["snapshot_dir"] = str(path)
        if schedule is not None:
            item["base_model"] = package_schedule(preset, schedule)
            resolved_adapter = resolve_schedule_adapter(preset, item["base_model"])
            item["adapter"], item["adapter_path"] = resolved_adapter or (None, None)
        elif not json_mode:
            for hint in _schedule_adapter_hints(preset):
                print(hint)
        if preset.engine == "stable-diffusion.cpp":
            try:
                resolved = resolve_sdcpp_model_selection(preset.repo_id, allow_download=False)
            except (RuntimeError, ValueError) as e:
                raise SystemExit(str(e)) from e
            item.update(
                {
                    "resolved_model": resolved.model,
                    "resolved_diffusion_model": resolved.diffusion_model,
                    "resolved_vae": resolved.vae,
                    "resolved_llm": resolved.llm,
                    "resolved_llm_vision": resolved.llm_vision,
                }
            )
        results.append(item)
        if not json_mode:
            print(f"snapshot_dir: {path}")
            if preset.engine == "stable-diffusion.cpp":
                if item.get("resolved_model"):
                    print(f"resolved_model: {item['resolved_model']}")
                if item.get("resolved_diffusion_model"):
                    print(f"resolved_diffusion_model: {item['resolved_diffusion_model']}")
                if item.get("resolved_vae"):
                    print(f"resolved_vae: {item['resolved_vae']}")
                if item.get("resolved_llm"):
                    print(f"resolved_llm: {item['resolved_llm']}")
                if item.get("resolved_llm_vision"):
                    print(f"resolved_llm_vision: {item['resolved_llm_vision']}")

    if json_mode:
        _print_json(results[0] if len(results) == 1 else results)
    return 0


def _cmd_t2i(args: argparse.Namespace) -> int:
    vm = _build_manager_from_args(args)
    progress = _CliVideoProgress(enabled=bool(getattr(args, "progress", False)))
    extra: Dict[str, Any] = {}
    if progress.enabled:
        extra["on_progress"] = progress
    control_image = (
        Path(args.control_image).expanduser().read_bytes()
        if getattr(args, "control_image", None)
        else None
    )
    lora_adapters = _lora_adapters_from_mapping(vars(args))
    count, seeds = _seed_values_from_args(args)
    request = _resolve_t2i_request(
        vm,
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        width=args.width,
        height=args.height,
        steps=args.steps,
        guidance_scale=args.guidance_scale,
        seed=args.seed,
        control_image=control_image,
        control_strength=args.control_strength,
        lora_adapters=lora_adapters,
        extra=extra,
    )
    try:
        if count <= 1 and not seeds:
            out = vm.generate_image(
                request.prompt,
                negative_prompt=request.negative_prompt,
                width=request.width,
                height=request.height,
                steps=request.steps,
                guidance_scale=request.guidance_scale,
                seed=request.seed,
                control_image=request.control_image,
                control_strength=request.control_strength,
                lora_adapters=request.lora_adapters,
                memory_mode=getattr(args, "memory_mode", None),
                quantize=getattr(args, "load_quantize", None),
                extra=dict(request.extra or {}),
            )
        else:
            out = vm.generate_image_batch(
                request.prompt,
                count=count,
                seeds=seeds,
                negative_prompt=request.negative_prompt,
                width=request.width,
                height=request.height,
                steps=request.steps,
                guidance_scale=request.guidance_scale,
                seed=request.seed,
                control_image=request.control_image,
                control_strength=request.control_strength,
                lora_adapters=request.lora_adapters,
                memory_mode=getattr(args, "memory_mode", None),
                quantize=getattr(args, "load_quantize", None),
                extra=dict(request.extra or {}),
            )
    finally:
        progress.close()
    _print_json(out)
    for path in _artifact_paths_from_output(vm, out):
        print(str(path))
        if args.open:
            _open_file(path)
    return 0


def _resolve_t2i_request(
    vm: Any,
    *,
    prompt: str,
    negative_prompt: Optional[str],
    width: Optional[int],
    height: Optional[int],
    steps: Optional[int],
    guidance_scale: Optional[float],
    seed: Optional[int],
    control_image: Optional[bytes] = None,
    control_strength: Optional[float] = None,
    lora_adapters: Sequence[Any] = (),
    extra: Optional[Dict[str, Any]] = None,
) -> ImageGenerationRequest:
    request = ImageGenerationRequest(
        prompt=prompt,
        negative_prompt=negative_prompt,
        width=width,
        height=height,
        steps=steps,
        guidance_scale=guidance_scale,
        seed=seed,
        control_image=control_image,
        control_strength=control_strength,
        lora_adapters=tuple(lora_adapters),
        extra=dict(extra or {}),
    )
    backend = getattr(vm, "backend", None)
    normalize = getattr(backend, "normalize_image_generation_request", None)
    if callable(normalize):
        try:
            request = normalize(request)
        except Exception:
            pass
    if request.width is None:
        request = replace(request, width=DEFAULT_T2I_WIDTH)
    if request.height is None:
        request = replace(request, height=DEFAULT_T2I_HEIGHT)
    if request.steps is None:
        request = replace(request, steps=DEFAULT_T2I_STEPS)
    return request


def _resolve_i2i_steps(
    vm: Any,
    *,
    prompt: str,
    image: bytes,
    mask: Optional[bytes],
    negative_prompt: Optional[str],
    guidance_scale: Optional[float],
    seed: Optional[int],
    requested_steps: Optional[int],
) -> int:
    if requested_steps is not None:
        return int(requested_steps)
    backend = getattr(vm, "backend", None)
    normalize = getattr(backend, "normalize_image_edit_request", None)
    if callable(normalize):
        try:
            normalized = normalize(
                ImageEditRequest(
                    prompt=prompt,
                    image=image,
                    mask=mask,
                    negative_prompt=negative_prompt,
                    seed=seed,
                    steps=None,
                    guidance_scale=guidance_scale,
                    extra={},
                )
            )
            if getattr(normalized, "steps", None) is not None:
                return int(normalized.steps)
        except Exception:
            pass
    return DEFAULT_I2I_STEPS


def _cmd_i2i(args: argparse.Namespace) -> int:
    vm = _build_manager_from_args(args)
    image_bytes = Path(args.image).expanduser().read_bytes()
    mask_bytes = Path(args.mask).expanduser().read_bytes() if args.mask else None
    steps = _resolve_i2i_steps(
        vm,
        prompt=args.prompt,
        image=image_bytes,
        mask=mask_bytes,
        negative_prompt=args.negative_prompt,
        guidance_scale=args.guidance_scale,
        seed=args.seed,
        requested_steps=args.steps,
    )
    extra: Dict[str, Any] = {}
    if getattr(args, "strength", None) is not None:
        extra["strength"] = float(args.strength)
    reference_images = [
        Path(path).expanduser().read_bytes()
        for path in (getattr(args, "reference_images", None) or ())
    ]
    if reference_images:
        extra["reference_images"] = reference_images
    lora_adapters = _lora_adapters_from_mapping(vars(args))
    count, seeds = _seed_values_from_args(args)
    progress = _CliVideoProgress(enabled=bool(getattr(args, "progress", False)))
    if progress.enabled:
        extra["on_progress"] = progress
    try:
        if count <= 1 and not seeds:
            out = vm.edit_image(
                args.prompt,
                image=image_bytes,
                mask=mask_bytes,
                negative_prompt=args.negative_prompt,
                steps=steps,
                guidance_scale=args.guidance_scale,
                seed=args.seed,
                lora_adapters=lora_adapters,
                memory_mode=getattr(args, "memory_mode", None),
                quantize=getattr(args, "load_quantize", None),
                extra=extra,
            )
        else:
            out = vm.edit_image_batch(
                args.prompt,
                image_bytes,
                count=count,
                seeds=seeds,
                mask=mask_bytes,
                negative_prompt=args.negative_prompt,
                steps=steps,
                guidance_scale=args.guidance_scale,
                seed=args.seed,
                lora_adapters=lora_adapters,
                memory_mode=getattr(args, "memory_mode", None),
                quantize=getattr(args, "load_quantize", None),
                extra=extra,
            )
    finally:
        progress.close()
    _print_json(out)
    for path in _artifact_paths_from_output(vm, out):
        print(str(path))
        if args.open:
            _open_file(path)
    return 0


def _cmd_upscale(args: argparse.Namespace) -> int:
    if not _first_nonempty(
        getattr(args, "provider", None),
        getattr(args, "backend", None),
        _env("ABSTRACTVISION_PROVIDER"),
        _env("ABSTRACTVISION_BACKEND"),
    ):
        # SeedVR2 runs on MLX-Gen, and on an NVIDIA card on the Diffusers backend (`seedvr2_torch`).
        setattr(args, "provider", "diffusers" if local_model_profile() == "cuda" else "mlx-gen")
    if not _first_nonempty(
        getattr(args, "model", None),
        getattr(args, "model_id", None),
        getattr(args, "mflux_model", None),
        _env("ABSTRACTVISION_MODEL"),
        _env("ABSTRACTVISION_MODEL_ID"),
        _env("ABSTRACTVISION_MFLUX_MODEL"),
    ):
        setattr(args, "model", "AbstractFramework/seedvr2-3b-8bit")
    vm = _build_manager_from_args(args)
    image_bytes = Path(args.image).expanduser().read_bytes()
    progress = _CliVideoProgress(enabled=bool(getattr(args, "progress", True)))
    extra: Dict[str, Any] = {}
    if progress.enabled:
        extra["on_progress"] = progress
    resolution = getattr(args, "resolution", None)
    scale = getattr(args, "scale", None)
    if resolution is None and scale is None:
        resolution = "2x"
    softness = getattr(args, "softness", None)
    if softness is None:
        softness = 0.25
    request = ImageUpscaleRequest(
        image=image_bytes,
        resolution=resolution,
        scale=scale,
        seed=getattr(args, "seed", None),
        softness=softness,
        quantize=getattr(args, "quantize", None),
        vae_tiling=getattr(args, "vae_tiling", None),
        extra=extra,
    )
    backend = getattr(vm, "backend", None)
    normalize = getattr(backend, "normalize_image_upscale_request", None)
    if callable(normalize):
        try:
            request = normalize(request)
        except Exception:
            pass
    try:
        out = vm.upscale_image(
            image_bytes,
            resolution=request.resolution,
            scale=request.scale,
            seed=request.seed,
            softness=request.softness,
            quantize=request.quantize,
            vae_tiling=request.vae_tiling,
            memory_mode=getattr(args, "memory_mode", None),
            extra=dict(request.extra or {}),
        )
    finally:
        progress.close()
    _print_json(out)
    if isinstance(vm.store, LocalAssetStore) and isinstance(out, dict) and is_artifact_ref(out):
        p = vm.store.get_content_path(out["$artifact"])
        if p is not None:
            print(str(p))
            if args.open:
                _open_file(p)
    return 0


def _cmd_t2v(args: argparse.Namespace) -> int:
    vm = _build_manager_from_args(args)
    extra: Dict[str, Any] = {}
    if getattr(args, "max_sequence_length", None) is not None:
        extra["max_sequence_length"] = int(args.max_sequence_length)
    if getattr(args, "vae_tiling", True) is False:
        extra["vae_tiling"] = False
    lora_adapters = _lora_adapters_from_mapping(vars(args))
    count, seeds = _seed_values_from_args(args)
    progress = _CliVideoProgress(enabled=bool(getattr(args, "progress", True)))
    if progress.enabled:
        extra["on_progress"] = progress
    try:
        if count <= 1 and not seeds:
            out = vm.generate_video(
                args.prompt,
                negative_prompt=args.negative_prompt,
                width=args.width,
                height=args.height,
                fps=args.fps,
                num_frames=args.num_frames,
                steps=args.steps,
                guidance_scale=args.guidance_scale,
                guidance_2=args.guidance_2,
                flow_shift=getattr(args, "flow_shift", None),
                seed=args.seed,
                lora_adapters=lora_adapters,
                memory_mode=getattr(args, "memory_mode", None),
                quantize=getattr(args, "load_quantize", None),
                soundscape=getattr(args, "soundscape", None),
                music=getattr(args, "music", None),
                generate_audio=getattr(args, "generate_audio", None),
                audio_shift=getattr(args, "audio_shift", None),
                extra=extra or None,
            )
        else:
            out = vm.generate_video_batch(
                args.prompt,
                count=count,
                seeds=seeds,
                negative_prompt=args.negative_prompt,
                width=args.width,
                height=args.height,
                fps=args.fps,
                num_frames=args.num_frames,
                steps=args.steps,
                guidance_scale=args.guidance_scale,
                guidance_2=args.guidance_2,
                flow_shift=getattr(args, "flow_shift", None),
                seed=args.seed,
                lora_adapters=lora_adapters,
                memory_mode=getattr(args, "memory_mode", None),
                quantize=getattr(args, "load_quantize", None),
                soundscape=getattr(args, "soundscape", None),
                music=getattr(args, "music", None),
                generate_audio=getattr(args, "generate_audio", None),
                audio_shift=getattr(args, "audio_shift", None),
                extra=extra or None,
            )
    finally:
        progress.close()
    _print_json(out)
    for path in _artifact_paths_from_output(vm, out):
        print(str(path))
        if args.open:
            _open_file(path)
    return 0


def _cmd_i2v(args: argparse.Namespace) -> int:
    vm = _build_manager_from_args(args)
    image_bytes = Path(args.image).expanduser().read_bytes()
    extra: Dict[str, Any] = {}
    if getattr(args, "max_sequence_length", None) is not None:
        extra["max_sequence_length"] = int(args.max_sequence_length)
    if getattr(args, "vae_tiling", True) is False:
        extra["vae_tiling"] = False
    lora_adapters = _lora_adapters_from_mapping(vars(args))
    count, seeds = _seed_values_from_args(args)
    progress = _CliVideoProgress(enabled=bool(getattr(args, "progress", True)))
    if progress.enabled:
        extra["on_progress"] = progress
    try:
        if count <= 1 and not seeds:
            out = vm.image_to_video(
                image_bytes,
                prompt=args.prompt,
                negative_prompt=args.negative_prompt,
                width=args.width,
                height=args.height,
                fps=args.fps,
                num_frames=args.num_frames,
                steps=args.steps,
                guidance_scale=args.guidance_scale,
                guidance_2=args.guidance_2,
                flow_shift=getattr(args, "flow_shift", None),
                seed=args.seed,
                lora_adapters=lora_adapters,
                memory_mode=getattr(args, "memory_mode", None),
                quantize=getattr(args, "load_quantize", None),
                soundscape=getattr(args, "soundscape", None),
                music=getattr(args, "music", None),
                generate_audio=getattr(args, "generate_audio", None),
                audio_shift=getattr(args, "audio_shift", None),
                extra=extra or None,
            )
        else:
            out = vm.image_to_video_batch(
                image_bytes,
                count=count,
                seeds=seeds,
                prompt=args.prompt,
                negative_prompt=args.negative_prompt,
                width=args.width,
                height=args.height,
                fps=args.fps,
                num_frames=args.num_frames,
                steps=args.steps,
                guidance_scale=args.guidance_scale,
                guidance_2=args.guidance_2,
                flow_shift=getattr(args, "flow_shift", None),
                seed=args.seed,
                lora_adapters=lora_adapters,
                memory_mode=getattr(args, "memory_mode", None),
                quantize=getattr(args, "load_quantize", None),
                soundscape=getattr(args, "soundscape", None),
                music=getattr(args, "music", None),
                generate_audio=getattr(args, "generate_audio", None),
                audio_shift=getattr(args, "audio_shift", None),
                extra=extra or None,
            )
    finally:
        progress.close()
    _print_json(out)
    for path in _artifact_paths_from_output(vm, out):
        print(str(path))
        if args.open:
            _open_file(path)
    return 0


@dataclass
class _ReplState:
    backend_kind: str = field(default_factory=_default_repl_backend)
    base_url: Optional[str] = field(default_factory=lambda: _env("OPENAI_BASE_URL"))
    api_key: Optional[str] = field(default_factory=lambda: _env("OPENAI_API_KEY"))
    model_id: Optional[str] = field(default_factory=lambda: _env("ABSTRACTVISION_MODEL_ID"))
    capabilities_model_id: Optional[str] = field(
        default_factory=lambda: _env("ABSTRACTVISION_CAPABILITIES_MODEL_ID")
    )
    store_dir: Optional[str] = field(default_factory=lambda: _env("ABSTRACTVISION_STORE_DIR"))
    timeout_s: float = field(
        default_factory=lambda: float(_env("ABSTRACTVISION_TIMEOUT_S", "3600") or "3600")
    )

    images_generations_path: str = field(
        default_factory=lambda: _env(
            "ABSTRACTVISION_IMAGES_GENERATIONS_PATH", "/images/generations"
        )
        or "/images/generations"
    )
    images_edits_path: str = field(
        default_factory=lambda: _env("ABSTRACTVISION_IMAGES_EDITS_PATH", "/images/edits")
        or "/images/edits"
    )
    models_path: str = field(
        default_factory=lambda: _env("ABSTRACTVISION_MODELS_PATH", "/models") or "/models"
    )
    text_to_video_path: Optional[str] = field(
        default_factory=lambda: _env("ABSTRACTVISION_TEXT_TO_VIDEO_PATH")
    )
    image_to_video_path: Optional[str] = field(
        default_factory=lambda: _env("ABSTRACTVISION_IMAGE_TO_VIDEO_PATH")
    )
    image_to_video_mode: str = field(
        default_factory=lambda: _env("ABSTRACTVISION_IMAGE_TO_VIDEO_MODE", "multipart")
        or "multipart"
    )

    diffusers_device: str = field(
        default_factory=lambda: _env("ABSTRACTVISION_DIFFUSERS_DEVICE", DEFAULT_DIFFUSERS_DEVICE)
        or DEFAULT_DIFFUSERS_DEVICE
    )
    diffusers_torch_dtype: Optional[str] = field(
        default_factory=lambda: _env("ABSTRACTVISION_DIFFUSERS_TORCH_DTYPE")
    )
    diffusers_allow_download: bool = field(
        default_factory=lambda: _env_bool("ABSTRACTVISION_DIFFUSERS_ALLOW_DOWNLOAD", False)
    )
    diffusers_auto_retry_fp32: bool = field(
        default_factory=lambda: _env_bool("ABSTRACTVISION_DIFFUSERS_AUTO_RETRY_FP32", True)
    )

    sdcpp_bin: str = field(
        default_factory=lambda: _env("ABSTRACTVISION_SDCPP_BIN", "sd-cli") or "sd-cli"
    )
    sdcpp_model: Optional[str] = field(default_factory=lambda: _env("ABSTRACTVISION_SDCPP_MODEL"))
    sdcpp_diffusion_model: Optional[str] = field(
        default_factory=lambda: _env("ABSTRACTVISION_SDCPP_DIFFUSION_MODEL")
    )
    sdcpp_vae: Optional[str] = field(default_factory=lambda: _env("ABSTRACTVISION_SDCPP_VAE"))
    sdcpp_llm: Optional[str] = field(default_factory=lambda: _env("ABSTRACTVISION_SDCPP_LLM"))
    sdcpp_llm_vision: Optional[str] = field(
        default_factory=lambda: _env("ABSTRACTVISION_SDCPP_LLM_VISION")
    )
    sdcpp_extra_args: Optional[str] = field(
        default_factory=lambda: _env("ABSTRACTVISION_SDCPP_EXTRA_ARGS")
    )
    mflux_model: Optional[str] = field(default_factory=lambda: _env("ABSTRACTVISION_MFLUX_MODEL"))
    mflux_base_model: Optional[str] = field(
        default_factory=lambda: _env("ABSTRACTVISION_MFLUX_BASE_MODEL")
    )
    mflux_model_dir: Optional[str] = field(default_factory=lambda: _env("ABSTRACTVISION_MODEL_DIR"))
    mflux_allow_download: bool = field(
        default_factory=lambda: _env_bool("ABSTRACTVISION_MFLUX_ALLOW_DOWNLOAD", False)
    )

    defaults: Dict[str, Any] = None
    _cached_backend_key: Optional[Tuple[Any, ...]] = None
    _cached_backend: Any = None
    _cached_store_dir: Optional[str] = None
    _cached_store: Optional[LocalAssetStore] = None

    def __post_init__(self) -> None:
        if self.model_id is None and str(self.backend_kind or "").strip().lower() in {
            "diffusers",
            "huggingface",
            "hf",
            "hf-diffusers",
        }:
            self.model_id = DEFAULT_DIFFUSERS_MODEL_ID
        if self.mflux_model is None and _normalize_cli_provider(self.backend_kind) == "mlx-gen":
            self.mflux_model = self.model_id
        if self.defaults is None:
            self.defaults = {
                "t2i": {
                    "width": None,
                    "height": None,
                    "steps": None,
                    "guidance_scale": None,
                    "seed": None,
                    "negative_prompt": None,
                },
                "i2i": {
                    "steps": None,
                    "guidance_scale": None,
                    "seed": None,
                    "negative_prompt": None,
                },
                "t2v": {
                    "width": None,
                    "height": None,
                    "fps": None,
                    "num_frames": None,
                    "steps": None,
                    "guidance_scale": None,
                    "guidance_2": None,
                    "seed": None,
                    "negative_prompt": None,
                },
                "i2v": {
                    "width": None,
                    "height": None,
                    "fps": None,
                    "num_frames": None,
                    "steps": None,
                    "guidance_scale": None,
                    "guidance_2": None,
                    "seed": None,
                    "negative_prompt": None,
                },
            }


def _repl_help() -> str:
    return (
        "Commands:\n"
        "  /help                       Show this help\n"
        "  /exit                       Quit (aliases: /quit, /q)\n"
        "  /models                     List known capability model ids\n"
        "  /catalog [task]             List downloadable models from the registry + preset catalog\n"
        "  /provider-models            List models from the configured OpenAI-compatible provider\n"
        "  /tasks                      List known task keys\n"
        "  /show-model <id>            Show a model's tasks + params\n"
        "  /config                     Show current backend/store config\n"
        "  CLI: abstractvision model-presets lists curated cache-backed downloads\n"
        "\n"
        "Backends:\n"
        "  No backend is selected by default unless ABSTRACTVISION_BACKEND or OPENAI_BASE_URL is set.\n"
        "  /backend openai <base_url> [api_key] [model_id]\n"
        "  /backend diffusers <model_id_or_path> [device] [torch_dtype]\n"
        "      default model: runwayml/stable-diffusion-v1-5\n"
        "      MiniMax-H3 (NVIDIA): add its schedule, e.g. /backend diffusers AbstractFramework/minimax-h3-8bit minimax-h3-turbo-544p\n"
        "      cache-only by default; set ABSTRACTVISION_DIFFUSERS_ALLOW_DOWNLOAD=1 to permit downloads\n"
        "  /backend sdcpp <model_key|model.gguf|model.safetensors> [sd_cli_path]\n"
        "  /backend sdcpp <diffusion_model.gguf> <vae.safetensors> <llm.gguf> [sd_cli_path]\n"
        "      use a cached model key for curated Qwen/FLUX bundles; component mode remains available for explicit wiring\n"
        "  /backend mlx-gen <preset_or_local_path> [base_model]\n"
        "      Apple Silicon MLX-Gen engine for exact MLX-Gen image/video model ids (requires abstractvision[mlx-gen])\n"
        "\n"
        "Defaults and output:\n"
        "  /cap-model <id|off>         Set capability-gating model id (from registry) or 'off'\n"
        "  /store <dir|default>        Set local store dir\n"
        "  /set <k> <v>                Set a default param (width, height, steps, seed, guidance_scale, guidance_2, negative_prompt)\n"
        "  /unset <k>                  Unset a default param\n"
        "  /defaults                   Show current defaults\n"
        "  /open <artifact_id>         Open a locally stored artifact (LocalAssetStore only)\n"
        "\n"
        "Generation:\n"
        "  /t2i <prompt...> [--width N --height N --steps N --seed N --guidance-scale F --negative-prompt ... --control-image path --control-strength F] [--open]\n"
        "      (--control-image runs on MLX-Gen's AbstractFramework/qwen-image-8bit only; other models refuse it)\n"
        "  /i2i --image path <prompt...> [--reference-image path ... --mask path --steps N --seed N --guidance-scale F --negative-prompt ...] [--open]\n"
        "  /t2v <prompt...> [--width N --height N --fps N --num-frames N --max-sequence-length N --steps N --seed N --guidance-scale F --guidance-2 F --flow-shift F --negative-prompt ...] [--open] [--no-progress]\n"
        "  /i2v --image path [prompt...] [--width N --height N --fps N --num-frames N --max-sequence-length N --steps N --seed N --guidance-scale F --guidance-2 F --flow-shift F --negative-prompt ...] [--open] [--no-progress]\n"
        "      MiniMax-H3 (video with sound) also takes --soundscape ... --music ... --audio-shift F and, last, --no-audio\n"
        "      extra flags are forwarded through request.extra\n"
        "\n"
        "Quick examples:\n"
        "  # Local model download policy: q4 MLX-Gen on macOS, q8 available for quality, cache-backed by default\n"
        "  abstractvision model-presets\n"
        "  abstractvision download AbstractFramework/flux.2-klein-4b-4bit --provider mlx-gen\n"
        "  /backend mlx-gen AbstractFramework/flux.2-klein-4b-4bit\n"
        '  /t2i "a product photo of a matte black espresso machine" --steps 4 --guidance-scale 1.0 --open\n'
        "  abstractvision download briaai/FIBO --provider mlx-gen\n"
        "  /backend mlx-gen briaai/FIBO\n"
        '  /t2i "a studio product photo of a white ceramic mug" --steps 50 --guidance-scale 4.0 --open\n'
        "  abstractvision download prism-ml/bonsai-image-ternary-4B-mlx-2bit --provider mlx-gen\n"
        "  /backend mlx-gen prism-ml/bonsai-image-ternary-4B-mlx-2bit\n"
        '  /t2i "a bonsai tree in a quiet ceramic studio" --steps 4 --guidance-scale 1.0 --open\n'
        "  abstractvision download Wan-AI/Wan2.2-TI2V-5B-Diffusers --provider mlx-gen\n"
        "  /backend mlx-gen Wan-AI/Wan2.2-TI2V-5B-Diffusers\n"
        '  /t2v "a red fox walking through a snowy forest" --num-frames 121 --steps 50 --fps 24 --max-sequence-length 256 --open\n'
        '  /i2v --image ./first-frame.png "slow camera push-in" --num-frames 121 --steps 50 --fps 24 --max-sequence-length 256 --open\n'
        "\n"
        "  # Local Diffusers path: Stable Diffusion 1.5 (requires abstractvision[diffusers])\n"
        "  /backend diffusers runwayml/stable-diffusion-v1-5 auto\n"
        '  /t2i "a watercolor painting of a lighthouse" --width 512 --height 512 --steps 10 --open\n'
        "\n"
        "  # Modern small FLUX path: FLUX.2-klein-4B (requires Diffusers main today)\n"
        "  /backend diffusers black-forest-labs/FLUX.2-klein-4B mps float16\n"
        '  /t2i "a product photo of a matte black espresso machine" --steps 4 --guidance-scale 1.0 --open\n'
        "\n"
        "  # stable-diffusion.cpp single-model path, preferably with an sd-cli binary for GPU acceleration\n"
        "  /backend sdcpp /path/to/sd-v1-5.gguf /path/to/sd-cli\n"
        '  /t2i "a watercolor painting of a lighthouse" --width 512 --height 512 --steps 10 --open\n'
        "\n"
        "  # Curated stable-diffusion.cpp bundle path for FLUX/Qwen-class models\n"
        "  abstractvision download flux2-klein-base-4b --provider sdcpp\n"
        "  /backend sdcpp flux2-klein-base-4b /path/to/sd-cli\n"
        '  /t2i "a product photo of a matte black espresso machine" --steps 4 --guidance-scale 1.0 --open\n'
        "\n"
        "Tip: typing plain text runs /t2i with that prompt.\n"
    )


def _parse_flags_and_rest(tokens: List[str]) -> Tuple[Dict[str, Any], List[str]]:
    flags: Dict[str, Any] = {}
    rest: List[str] = []
    i = 0
    while i < len(tokens):
        t = tokens[i]
        if not t.startswith("--"):
            rest.append(t)
            i += 1
            continue
        key = t[2:].replace("-", "_")
        if i + 1 >= len(tokens):
            flags[key] = True
            i += 1
            continue
        val = tokens[i + 1]
        if val.startswith("--"):
            flags[key] = True
            i += 1
            continue
        if key in _REPEATED_REPL_FLAGS:
            existing = flags.get(key)
            if existing is None:
                flags[key] = [val]
            elif isinstance(existing, list):
                existing.append(val)
            else:
                flags[key] = [existing, val]
        else:
            flags[key] = val
        i += 2
    return flags, rest


def _parse_flag_args(tokens: List[str]) -> Dict[str, Any]:
    flags, _ = _parse_flags_and_rest(tokens)
    return flags


def _coerce_int(v: Any) -> Optional[int]:
    if v is None:
        return None
    if isinstance(v, int):
        return v
    s = str(v).strip()
    if not s:
        return None
    try:
        return int(s)
    except Exception:
        return None


def _coerce_float(v: Any) -> Optional[float]:
    if v is None:
        return None
    if isinstance(v, float):
        return v
    s = str(v).strip()
    if not s:
        return None
    try:
        return float(s)
    except Exception:
        return None


def _coerce_scalar(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, (bool, int, float)):
        return v
    s = str(v).strip()
    if not s:
        return None
    low = s.lower()
    if low in {"1", "true", "yes", "on"}:
        return True
    if low in {"0", "false", "no", "off"}:
        return False
    try:
        return int(s)
    except Exception:
        pass
    try:
        return float(s)
    except Exception:
        return s


def _flatten_cli_values(values: Any) -> List[Any]:
    if values is None:
        return []
    if isinstance(values, list):
        out: List[Any] = []
        for item in values:
            if isinstance(item, list):
                out.extend(item)
            else:
                out.append(item)
        return out
    return [values]


def _seed_values_from_args(args: argparse.Namespace) -> Tuple[int, Optional[Tuple[int, ...]]]:
    count = int(getattr(args, "count", 1) or 1)
    raw_values = _flatten_cli_values(getattr(args, "seeds", None))
    seeds: List[int] = []
    for raw in raw_values:
        for part in str(raw).replace(",", " ").split():
            text = str(part).strip()
            if text:
                seeds.append(int(text))
    if seeds:
        if count == 1:
            count = len(seeds)
        elif count != len(seeds):
            raise ValueError(
                f"--count ({count}) must match the number of explicit --seeds values ({len(seeds)})."
            )
    return count, tuple(seeds) if seeds else None


def _artifact_paths_from_output(vm: Any, output: Any) -> List[Path]:
    if not isinstance(vm.store, LocalAssetStore):
        return []
    outputs = output if isinstance(output, list) else [output]
    paths: List[Path] = []
    for item in outputs:
        if not isinstance(item, dict) or not is_artifact_ref(item):
            continue
        path = vm.store.get_content_path(item["$artifact"])
        if path is not None:
            paths.append(path)
    return paths


def _lora_adapters_from_mapping(mapping: Dict[str, Any]) -> Tuple[Any, ...]:
    sources = _flatten_cli_values(
        mapping.get("lora_paths")
        or mapping.get("lora_path")
        or mapping.get("lora")
    )
    if not sources:
        return ()
    scales = _flatten_cli_values(mapping.get("lora_scales") or mapping.get("lora_scale"))
    weight_names = _flatten_cli_values(mapping.get("lora_weight_name"))
    subfolders = _flatten_cli_values(mapping.get("lora_subfolder"))
    adapter_names = _flatten_cli_values(mapping.get("lora_adapter_name"))
    target_roles = _flatten_cli_values(
        mapping.get("lora_target_roles") or mapping.get("lora_target_role")
    )
    counts = {
        "lora scales": scales,
        "lora weight names": weight_names,
        "lora subfolders": subfolders,
        "lora adapter names": adapter_names,
        "lora target roles": target_roles,
    }
    for label, values in counts.items():
        if values and len(values) != len(sources):
            raise ValueError(
                f"Number of {label} ({len(values)}) must match the number of LoRA adapters ({len(sources)})."
            )
    raw = []
    for index, source in enumerate(sources):
        raw.append(
            {
                "source": str(source).strip(),
                "scale": float(scales[index]) if index < len(scales) and scales[index] not in (None, "") else None,
                "weight_name": (
                    str(weight_names[index]).strip()
                    if index < len(weight_names) and str(weight_names[index]).strip()
                    else None
                ),
                "subfolder": (
                    str(subfolders[index]).strip()
                    if index < len(subfolders) and str(subfolders[index]).strip()
                    else None
                ),
                "adapter_name": (
                    str(adapter_names[index]).strip()
                    if index < len(adapter_names) and str(adapter_names[index]).strip()
                    else None
                ),
                "target_role": (
                    str(target_roles[index]).strip()
                    if index < len(target_roles) and str(target_roles[index]).strip()
                    else None
                ),
            }
        )
    return resolve_request_lora_adapters(raw)


def _add_lora_cli_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--lora",
        "--lora-path",
        "--lora-paths",
        dest="lora_paths",
        action="append",
        default=None,
        help=(
            "Attach one LoRA adapter. Repeat per adapter. Accepts a local .safetensors path, "
            "a Hugging Face repo id, or repo:file.safetensors for MLX-Gen-compatible handles."
        ),
    )
    parser.add_argument(
        "--lora-scale",
        "--lora-scales",
        dest="lora_scales",
        action="append",
        type=float,
        default=None,
        help="Optional LoRA scale per adapter. Repeat in the same order as --lora.",
    )
    parser.add_argument(
        "--lora-weight-name",
        action="append",
        default=None,
        help="Optional adapter weight file name per --lora entry for backends that support repo + file resolution.",
    )
    parser.add_argument(
        "--lora-subfolder",
        action="append",
        default=None,
        help="Optional Hugging Face subfolder per --lora entry for backends that support it.",
    )
    parser.add_argument(
        "--lora-adapter-name",
        action="append",
        default=None,
        help="Optional stable adapter name per --lora entry.",
    )
    parser.add_argument(
        "--lora-target-role",
        "--lora-target-roles",
        dest="lora_target_roles",
        action="append",
        default=None,
        help=(
            "Optional target role per --lora entry. Required for MLX-Gen Wan A14B when the route "
            "expects explicit high/low-noise transformer assignment."
        ),
    )


def _add_memory_mode_cli_flag(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--memory-mode",
        dest="memory_mode",
        choices=list(MEMORY_MODES),
        default=None,
        help=(
            "Lower the run's memory peak at some cost in speed. MLX-Gen: low = its low-RAM mode, "
            "lowest = also streams transformer blocks (routes that support it). Diffusers on CUDA: "
            "low/lowest = model/sequential CPU offload. stable-diffusion.cpp: low = CPU offload of "
            "parameters. A mode the provider cannot honour is refused. Default: "
            "$ABSTRACTVISION_MEMORY_MODE, else default."
        ),
    )


def _add_quantize_cli_flag(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--quantize",
        dest="load_quantize",
        metavar="BITS",
        type=int,
        default=None,
        help=(
            "Load-time quantization in bits (MLX-Gen, on source snapshots; prepared packages are "
            "already quantized). Values a model does not accept are refused."
        ),
    )


def _add_soundtrack_cli_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--soundscape", default=None, help="Soundtrack routes (MiniMax-H3): diegetic sound design.")
    parser.add_argument("--music", default=None, help="Soundtrack routes (MiniMax-H3): the score, or 'no music'.")
    parser.add_argument(
        "--no-audio",
        dest="generate_audio",
        action="store_const",
        const=False,
        default=None,
        help="Soundtrack routes (MiniMax-H3): write a silent clip.",
    )
    parser.add_argument("--audio-shift", type=float, default=None, help="Soundtrack routes: audio flow shift.")


def _add_batch_cli_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--count",
        type=int,
        default=1,
        help="Generate N outputs in one command by repeating the same request with per-output seeds.",
    )
    parser.add_argument(
        "--seeds",
        action="append",
        default=None,
        help="Explicit output seeds. Repeat or pass a comma-separated list. Overrides random seed planning.",
    )


def _repl_video_options(flags: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    """The typed video options among a REPL command's flags, taken out of `extra`: the flow shift,
    the soundtrack sections and shift of the routes that generate one, and `--no-audio` (a flag,
    so the last word of the command or followed by another flag). A soundtrack section is the text
    as typed, where `extra` would hold "no" or "1" as a boolean."""

    options: dict[str, Any] = {}
    for name in ("flow_shift", "audio_shift", "generate_audio"):
        if name in extra:
            options[name] = extra.pop(name)
    for name in ("soundscape", "music"):
        if name in extra:
            extra.pop(name)
            options[name] = flags.get(name)
    if extra.get("no_audio") is True:
        extra.pop("no_audio")
        options["generate_audio"] = False
    return options


def _video_progress_enabled_from_flags(flags: Dict[str, Any]) -> bool:
    if bool(_coerce_scalar(flags.get("no_progress"))):
        return False
    if "progress" in flags:
        value = _coerce_scalar(flags.get("progress"))
        if value is not None:
            return bool(value)
    return True


def _build_openai_backend_from_state(state: _ReplState) -> OpenAICompatibleVisionBackend:
    backend_kind = _normalize_cli_provider(state.backend_kind)
    if backend_kind in {"openai-compatible", "openai_compatible", "proxy"}:
        backend_kind = "openai"
    if backend_kind != "openai":
        raise ValueError("Provider model listing requires an OpenAI-compatible backend.")
    base_url = str(state.base_url or "").strip()
    if not base_url:
        raise ValueError(
            "Backend is not configured. Use: /backend openai <base_url> [api_key] [model_id]"
        )
    return OpenAICompatibleVisionBackend(
        config=OpenAICompatibleBackendConfig(
            base_url=base_url,
            api_key=str(state.api_key) if state.api_key else None,
            model_id=str(state.model_id) if state.model_id else None,
            timeout_s=float(state.timeout_s),
            models_path=str(state.models_path),
            image_generations_path=str(state.images_generations_path),
            image_edits_path=str(state.images_edits_path),
            text_to_video_path=str(state.text_to_video_path) if state.text_to_video_path else None,
            image_to_video_path=(
                str(state.image_to_video_path) if state.image_to_video_path else None
            ),
            image_to_video_mode=str(state.image_to_video_mode),
        )
    )


def _build_manager_from_state(state: _ReplState) -> VisionManager:
    if state._cached_store is not None and state._cached_store_dir == state.store_dir:
        store = state._cached_store
    else:
        store = LocalAssetStore(state.store_dir) if state.store_dir else LocalAssetStore()
        state._cached_store = store
        state._cached_store_dir = state.store_dir

    backend_kind = str(state.backend_kind or "").strip().lower()
    if backend_kind in {"openai-compatible", "openai_compatible", "proxy"}:
        backend_kind = "openai"
    elif backend_kind in {"huggingface", "hf", "hf-diffusers"}:
        backend_kind = "diffusers"
    elif backend_kind in {
        "sd-cpp",
        "stable-diffusion.cpp",
        "stable_diffusion_cpp",
        "stable-diffusion-cpp",
    }:
        backend_kind = "sdcpp"
    backend_key: Tuple[Any, ...]
    if backend_kind == "openai":
        base_url = str(state.base_url or "").strip()
        if not base_url:
            raise ValueError(
                "Backend is not configured. Use: /backend openai <base_url> [api_key] [model_id]"
            )
        backend_key = (
            "openai",
            base_url,
            state.api_key,
            state.model_id,
            state.timeout_s,
            state.models_path,
            state.images_generations_path,
            state.images_edits_path,
            state.text_to_video_path,
            state.image_to_video_path,
            state.image_to_video_mode,
        )
        if state._cached_backend is not None and state._cached_backend_key == backend_key:
            backend = state._cached_backend
        else:
            cfg = OpenAICompatibleBackendConfig(
                base_url=base_url,
                api_key=str(state.api_key) if state.api_key else None,
                model_id=str(state.model_id) if state.model_id else None,
                timeout_s=float(state.timeout_s),
                models_path=str(state.models_path),
                image_generations_path=str(state.images_generations_path),
                image_edits_path=str(state.images_edits_path),
                text_to_video_path=(
                    str(state.text_to_video_path) if state.text_to_video_path else None
                ),
                image_to_video_path=(
                    str(state.image_to_video_path) if state.image_to_video_path else None
                ),
                image_to_video_mode=str(state.image_to_video_mode),
            )
            backend = OpenAICompatibleVisionBackend(config=cfg)
            state._cached_backend = backend
            state._cached_backend_key = backend_key
    elif backend_kind == "diffusers":
        model_id = str(state.model_id or "").strip()
        if not model_id:
            raise ValueError(
                "Diffusers backend is not configured. Use: /backend diffusers <model_id_or_path> [device]"
            )
        model_id = _resolve_cached_diffusers_model_id(model_id)
        backend_key = (
            "diffusers",
            model_id,
            str(state.diffusers_device),
            str(state.diffusers_torch_dtype) if state.diffusers_torch_dtype else None,
            bool(state.diffusers_allow_download),
            bool(state.diffusers_auto_retry_fp32),
            str(state.mflux_base_model) if state.mflux_base_model else None,
        )
        if state._cached_backend is not None and state._cached_backend_key == backend_key:
            backend = state._cached_backend
        else:
            cfg = HuggingFaceDiffusersBackendConfig(
                model_id=model_id,
                device=str(state.diffusers_device),
                torch_dtype=(
                    str(state.diffusers_torch_dtype) if state.diffusers_torch_dtype else None
                ),
                allow_download=bool(state.diffusers_allow_download),
                auto_retry_fp32=bool(state.diffusers_auto_retry_fp32),
                # Read by the MiniMax-H3 route only: its schedule.
                base_model=str(state.mflux_base_model) if state.mflux_base_model else None,
            )
            backend = HuggingFaceDiffusersVisionBackend(config=cfg)
            state._cached_backend = backend
            state._cached_backend_key = backend_key
    elif backend_kind in {
        "sdcpp",
        "stable-diffusion.cpp",
        "stable_diffusion_cpp",
        "stable-diffusion-cpp",
    }:
        sdcpp_model = str(state.sdcpp_model) if state.sdcpp_model else None
        sdcpp_diffusion_model = (
            str(state.sdcpp_diffusion_model) if state.sdcpp_diffusion_model else None
        )
        sdcpp_vae = str(state.sdcpp_vae) if state.sdcpp_vae else None
        sdcpp_llm = str(state.sdcpp_llm) if state.sdcpp_llm else None
        sdcpp_llm_vision = str(state.sdcpp_llm_vision) if state.sdcpp_llm_vision else None
        resolved_sdcpp = None
        if sdcpp_model and not any((sdcpp_diffusion_model, sdcpp_vae, sdcpp_llm, sdcpp_llm_vision)):
            candidate_path = Path(str(sdcpp_model)).expanduser()
            if not candidate_path.exists():
                try:
                    resolved_sdcpp = resolve_sdcpp_model_selection(
                        str(sdcpp_model), allow_download=False
                    )
                except ValueError:
                    resolved_sdcpp = None
                except RuntimeError as e:
                    raise ValueError(str(e)) from e
        backend_key = (
            "sdcpp",
            str(state.sdcpp_bin),
            resolved_sdcpp.model if resolved_sdcpp is not None else sdcpp_model,
            resolved_sdcpp.diffusion_model if resolved_sdcpp is not None else sdcpp_diffusion_model,
            resolved_sdcpp.vae if resolved_sdcpp is not None else sdcpp_vae,
            resolved_sdcpp.llm if resolved_sdcpp is not None else sdcpp_llm,
            resolved_sdcpp.llm_vision if resolved_sdcpp is not None else sdcpp_llm_vision,
            str(state.sdcpp_extra_args) if state.sdcpp_extra_args else None,
        )
        if state._cached_backend is not None and state._cached_backend_key == backend_key:
            backend = state._cached_backend
        else:
            cfg = StableDiffusionCppBackendConfig(
                sd_cli_path=str(state.sdcpp_bin),
                model=resolved_sdcpp.model if resolved_sdcpp is not None else sdcpp_model,
                capabilities_model_id=(
                    resolved_sdcpp.capabilities_model_id if resolved_sdcpp is not None else None
                ),
                diffusion_model=(
                    resolved_sdcpp.diffusion_model
                    if resolved_sdcpp is not None
                    else sdcpp_diffusion_model
                ),
                vae=resolved_sdcpp.vae if resolved_sdcpp is not None else sdcpp_vae,
                llm=resolved_sdcpp.llm if resolved_sdcpp is not None else sdcpp_llm,
                llm_vision=(
                    resolved_sdcpp.llm_vision if resolved_sdcpp is not None else sdcpp_llm_vision
                ),
                extra_args=(
                    shlex.split(str(state.sdcpp_extra_args)) if state.sdcpp_extra_args else ()
                ),
            )
            backend = StableDiffusionCppVisionBackend(config=cfg)
            state._cached_backend = backend
            state._cached_backend_key = backend_key
    elif backend_kind == "mlx-gen":
        backend_key = (
            "mlx-gen",
            str(state.mflux_model) if state.mflux_model else None,
            str(state.mflux_base_model) if state.mflux_base_model else None,
            str(state.mflux_model_dir) if state.mflux_model_dir else None,
            bool(state.mflux_allow_download),
        )
        if state._cached_backend is not None and state._cached_backend_key == backend_key:
            backend = state._cached_backend
        else:
            cfg = MFluxBackendConfig(
                model=str(state.mflux_model) if state.mflux_model else None,
                base_model=str(state.mflux_base_model) if state.mflux_base_model else None,
                model_dir=str(state.mflux_model_dir) if state.mflux_model_dir else None,
                allow_download=bool(state.mflux_allow_download),
            )
            backend = MFluxVisionBackend(config=cfg)
            state._cached_backend = backend
            state._cached_backend_key = backend_key
    elif not backend_kind:
        raise ValueError(
            "Backend is not configured. Use /backend openai <base_url>, "
            "/backend mlx-gen <preset_or_path>, /backend diffusers <model_id_or_path>, or /backend sdcpp <model_key_or_path>."
        )
    else:
        raise ValueError(
            f"Unknown backend kind: {backend_kind!r} (expected 'openai', 'mlx-gen', 'diffusers', or 'sdcpp')"
        )

    reg = VisionModelCapabilitiesRegistry()
    cap_id = str(state.capabilities_model_id) if state.capabilities_model_id else None
    if cap_id and cap_id not in set(reg.list_models()):
        raise ValueError(f"capability model id not in registry: {cap_id!r}")
    return VisionManager(
        backend=backend, store=store, model_id=cap_id, registry=reg if cap_id else None
    )


def _cmd_repl(_: argparse.Namespace) -> int:
    reg = VisionModelCapabilitiesRegistry()
    state = _ReplState()

    print("AbstractVision CLI")
    print(f"- registry schema_version: {reg.schema_version()}")
    print("Type /help for commands.\n")

    while True:
        try:
            line = input("abstractvision> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not line:
            continue
        if not line.startswith("/"):
            line = "/t2i " + line

        try:
            tokens = shlex.split(line)
        except ValueError as e:
            print(f"Parse error: {e}")
            continue
        if not tokens:
            continue
        cmd = tokens[0].lstrip("/").strip().lower()
        args = tokens[1:]

        try:
            if cmd in {"exit", "quit", "q"}:
                return 0
            if cmd == "help":
                print(_repl_help())
                continue
            if cmd == "models":
                for mid in reg.list_models():
                    print(mid)
                continue
            if cmd in {"catalog", "model-catalog"}:
                task = str(args[0]).strip() if args else ""
                _cmd_model_catalog(
                    argparse.Namespace(
                        task=task,
                        target="auto",
                        engine="auto",
                        all=False,
                        all_targets=True,
                        json=False,
                    )
                )
                continue
            if cmd in {"provider-models", "openai-models", "remote-models"}:
                flags = _parse_flag_args(args)
                models = _build_openai_backend_from_state(state).list_provider_models(
                    task=flags.get("task")
                )
                if bool(flags.get("json")):
                    _print_json([asdict(m) for m in models])
                else:
                    for m in models:
                        print(m.id)
                continue
            if cmd == "tasks":
                for t in reg.list_tasks():
                    desc = reg.get_task(t).get("description")
                    if isinstance(desc, str) and desc.strip():
                        print(f"{t}: {desc.strip()}")
                    else:
                        print(t)
                continue
            if cmd == "show-model":
                if not args:
                    print("Usage: /show-model <model_id>")
                    continue
                _cmd_show_model(argparse.Namespace(model_id=" ".join(args)))
                continue
            if cmd == "config":
                out: Dict[str, Any] = {
                    "backend_kind": state.backend_kind,
                    "base_url": state.base_url,
                    "model_id": state.model_id,
                    "capabilities_model_id": state.capabilities_model_id,
                    "store_dir": state.store_dir,
                    "timeout_s": state.timeout_s,
                    "models_path": state.models_path,
                    "images_generations_path": state.images_generations_path,
                    "images_edits_path": state.images_edits_path,
                    "text_to_video_path": state.text_to_video_path,
                    "image_to_video_path": state.image_to_video_path,
                    "image_to_video_mode": state.image_to_video_mode,
                    "diffusers_device": state.diffusers_device,
                    "diffusers_torch_dtype": state.diffusers_torch_dtype,
                    "diffusers_allow_download": state.diffusers_allow_download,
                    "diffusers_auto_retry_fp32": state.diffusers_auto_retry_fp32,
                    "sdcpp_bin": state.sdcpp_bin,
                    "sdcpp_model": state.sdcpp_model,
                    "sdcpp_diffusion_model": state.sdcpp_diffusion_model,
                    "sdcpp_vae": state.sdcpp_vae,
                    "sdcpp_llm": state.sdcpp_llm,
                    "sdcpp_llm_vision": state.sdcpp_llm_vision,
                    "sdcpp_extra_args": state.sdcpp_extra_args,
                    "mflux_model": state.mflux_model,
                    "mflux_base_model": state.mflux_base_model,
                    "mflux_model_dir": state.mflux_model_dir,
                    "mflux_allow_download": state.mflux_allow_download,
                    "defaults": state.defaults,
                }
                _print_json(out)
                continue
            if cmd == "backend":
                if not args:
                    print(
                        "Usage: /backend openai <base_url> [api_key] [model_id]  OR  "
                        "/backend diffusers <model_id_or_path> [device] [torch_dtype]  OR  "
                        "/backend sdcpp <model_key|model.gguf|model.safetensors> [sd_cli_path]  OR  "
                        "/backend sdcpp <diffusion_model.gguf> <vae.safetensors> <llm.gguf> [sd_cli_path]  OR  "
                        "/backend mlx-gen <preset_or_local_path> [base_model]"
                    )
                    continue
                kind = _normalize_cli_provider(args[0])
                if kind == "openai":
                    if len(args) < 2:
                        print("Usage: /backend openai <base_url> [api_key] [model_id]")
                        continue
                    state.backend_kind = "openai"
                    state.base_url = args[1]
                    state.api_key = args[2] if len(args) >= 3 else state.api_key
                    state.model_id = args[3] if len(args) >= 4 else None
                    print("ok")
                    continue
                if kind == "diffusers":
                    if len(args) < 2:
                        print(
                            "Usage: /backend diffusers <model_id_or_path> [device] [torch_dtype] "
                            "[minimax_h3_schedule]"
                        )
                        continue
                    state.backend_kind = "diffusers"
                    state.model_id = args[1]
                    # A MiniMax-H3 schedule name after the model selects that schedule; without
                    # one the schedule of an earlier command is dropped, as `/backend mlx-gen` does.
                    schedules = [a for a in args[2:] if str(a).strip().lower() in H3_SCHEDULES]
                    state.mflux_base_model = (
                        str(schedules[-1]).strip().lower() if schedules else None
                    )
                    args = [*args[:2], *[a for a in args[2:] if a not in schedules]]
                    # Allow: /backend diffusers <model> [device] [torch_dtype]
                    # And also: /backend diffusers <model> <torch_dtype>  (keeps existing device)
                    dtype_tokens = {
                        "auto",
                        "float16",
                        "fp16",
                        "bfloat16",
                        "bf16",
                        "float32",
                        "fp32",
                    }
                    if len(args) >= 3 and str(args[2]).strip().lower() in dtype_tokens:
                        state.diffusers_torch_dtype = str(args[2]).strip()
                    else:
                        state.diffusers_device = (
                            args[2] if len(args) >= 3 else state.diffusers_device
                        )
                        state.diffusers_torch_dtype = (
                            str(args[3]).strip() if len(args) >= 4 else state.diffusers_torch_dtype
                        )
                    state.model_id = _resolve_cached_diffusers_model_id(str(state.model_id))
                    print("ok")
                    continue
                if kind == "sdcpp":
                    if len(args) < 2:
                        print(
                            "Usage: /backend sdcpp <model_key|model.gguf|model.safetensors> [sd_cli_path]  OR  "
                            "/backend sdcpp <diffusion_model.gguf> <vae.safetensors> <llm.gguf> [sd_cli_path]"
                        )
                        continue
                    state.backend_kind = "sdcpp"
                    state.model_id = None
                    if len(args) <= 3:
                        state.sdcpp_model = args[1]
                        state.sdcpp_diffusion_model = None
                        state.sdcpp_vae = None
                        state.sdcpp_llm = None
                        state.sdcpp_llm_vision = None
                        state.sdcpp_bin = args[2] if len(args) == 3 else state.sdcpp_bin
                    else:
                        state.sdcpp_model = None
                        state.sdcpp_diffusion_model = args[1]
                        state.sdcpp_vae = args[2]
                        state.sdcpp_llm = args[3]
                        state.sdcpp_bin = args[4] if len(args) >= 5 else state.sdcpp_bin
                    print("ok")
                    continue
                if kind == "mlx-gen":
                    if len(args) < 2:
                        print("Usage: /backend mlx-gen <preset_or_local_path> [base_model]")
                        continue
                    if str(args[1] or "").strip().lower().startswith("mlx/"):
                        print(_generic_mlx_backend_error())
                        continue
                    state.backend_kind = "mlx-gen"
                    state.mflux_model = args[1]
                    state.mflux_base_model = args[2] if len(args) >= 3 else None
                    state.model_id = args[1]
                    print("ok")
                    continue
                if kind == "mlx":
                    print(_generic_mlx_backend_error())
                    continue
                print("Unknown backend kind. Use: openai | mlx-gen | diffusers | sdcpp")
                continue
            if cmd == "cap-model":
                if not args:
                    print("Usage: /cap-model <model_id|off>")
                    continue
                if args[0].lower() == "off":
                    state.capabilities_model_id = None
                    print("ok (capability gating disabled)")
                    continue
                mid = " ".join(args).strip()
                if mid not in set(reg.list_models()):
                    print("Unknown model id (use /models).")
                    continue
                state.capabilities_model_id = mid
                print("ok")
                continue
            if cmd == "store":
                if not args:
                    print("Usage: /store <dir|default>")
                    continue
                if args[0].lower() == "default":
                    state.store_dir = None
                else:
                    state.store_dir = str(Path(args[0]).expanduser())
                print("ok")
                continue
            if cmd == "set":
                if len(args) < 2:
                    print("Usage: /set <key> <value>")
                    continue
                key = args[0].replace("-", "_")
                value = " ".join(args[1:])
                updated = False
                for group in state.defaults.keys():
                    if key in state.defaults.get(group, {}):
                        state.defaults[group][key] = value
                        updated = True
                if not updated:
                    for group in state.defaults.keys():
                        state.defaults.setdefault(group, {})[key] = value
                print("ok")
                continue
            if cmd == "unset":
                if not args:
                    print("Usage: /unset <key>")
                    continue
                key = args[0].replace("-", "_")
                for group in state.defaults.keys():
                    if key in state.defaults.get(group, {}):
                        state.defaults[group][key] = None
                print("ok")
                continue
            if cmd == "defaults":
                _print_json(state.defaults)
                continue
            if cmd == "open":
                if not args:
                    print("Usage: /open <artifact_id>")
                    continue
                store = LocalAssetStore(state.store_dir) if state.store_dir else LocalAssetStore()
                p = store.get_content_path(args[0])
                if p is None:
                    print("Not found in local store.")
                    continue
                print(str(p))
                _open_file(p)
                continue
            if cmd == "t2i":
                if not args:
                    print(
                        "Usage: /t2i <prompt...> [--width ... --control-image path --control-strength F]"
                    )
                    continue
                flags, rest = _parse_flags_and_rest(args)
                prompt = " ".join(rest).strip()
                if not prompt:
                    print("Missing prompt.")
                    continue

                vm = _build_manager_from_state(state)
                d = dict(state.defaults.get("t2i", {}))
                d.update(flags)
                control_image_path = str(d.get("control_image") or "").strip()
                control_image = (
                    Path(control_image_path).expanduser().read_bytes()
                    if control_image_path
                    else None
                )
                extra = {
                    k: _coerce_scalar(v)
                    for k, v in d.items()
                    if k
                    not in {
                        "width",
                        "height",
                        "steps",
                        "guidance_scale",
                        "seed",
                        "control_image",
                        "control_strength",
                        "negative_prompt",
                        "open",
                    }
                    and v is not None
                }
                request = _resolve_t2i_request(
                    vm,
                    prompt=prompt,
                    negative_prompt=d.get("negative_prompt"),
                    width=_coerce_int(d.get("width")),
                    height=_coerce_int(d.get("height")),
                    steps=_coerce_int(d.get("steps")),
                    guidance_scale=_coerce_float(d.get("guidance_scale")),
                    seed=_coerce_int(d.get("seed")),
                    control_image=control_image,
                    control_strength=_coerce_float(d.get("control_strength")),
                    extra=extra,
                )
                out = vm.generate_image(
                    request.prompt,
                    negative_prompt=request.negative_prompt,
                    width=request.width,
                    height=request.height,
                    steps=request.steps,
                    guidance_scale=request.guidance_scale,
                    seed=request.seed,
                    control_image=request.control_image,
                    control_strength=request.control_strength,
                    extra=extra,
                )
                _print_json(out)
                if (
                    isinstance(vm.store, LocalAssetStore)
                    and isinstance(out, dict)
                    and is_artifact_ref(out)
                ):
                    p = vm.store.get_content_path(out["$artifact"])
                    if p is not None:
                        print(str(p))
                        if bool(flags.get("open")):
                            _open_file(p)
                continue
            if cmd == "i2i":
                if not args:
                    print(
                        "Usage: /i2i --image path <prompt...> [--reference-image path ... --mask path ...]"
                    )
                    continue
                flags, rest = _parse_flags_and_rest(args)
                image_path = flags.get("image")
                if not image_path:
                    print("Missing --image path")
                    continue
                mask_path = flags.get("mask")
                prompt = " ".join(rest).strip()
                if not prompt:
                    print("Missing prompt.")
                    continue

                vm = _build_manager_from_state(state)
                d = dict(state.defaults.get("i2i", {}))
                d.update(flags)
                extra = {
                    k: _coerce_scalar(v)
                    for k, v in d.items()
                    if k
                    not in {
                        "image",
                        "mask",
                        "steps",
                        "guidance_scale",
                        "seed",
                        "negative_prompt",
                        "open",
                    }
                    and v is not None
                }
                img = Path(str(image_path)).expanduser().read_bytes()
                mask = Path(str(mask_path)).expanduser().read_bytes() if mask_path else None
                steps = _resolve_i2i_steps(
                    vm,
                    prompt=prompt,
                    image=img,
                    mask=mask,
                    negative_prompt=d.get("negative_prompt"),
                    guidance_scale=_coerce_float(d.get("guidance_scale")),
                    seed=_coerce_int(d.get("seed")),
                    requested_steps=_coerce_int(d.get("steps")),
                )
                out = vm.edit_image(
                    prompt,
                    image=img,
                    mask=mask,
                    negative_prompt=d.get("negative_prompt"),
                    steps=steps,
                    guidance_scale=_coerce_float(d.get("guidance_scale")),
                    seed=_coerce_int(d.get("seed")),
                    extra=extra,
                )
                _print_json(out)
                if (
                    isinstance(vm.store, LocalAssetStore)
                    and isinstance(out, dict)
                    and is_artifact_ref(out)
                ):
                    p = vm.store.get_content_path(out["$artifact"])
                    if p is not None:
                        print(str(p))
                        if bool(flags.get("open")):
                            _open_file(p)
                continue
            if cmd == "t2v":
                if not args:
                    print(
                        "Usage: /t2v <prompt...> [--width ... --height ... --fps ... --num-frames ... --max-sequence-length ...]"
                    )
                    continue
                flags, rest = _parse_flags_and_rest(args)
                prompt = " ".join(rest).strip()
                if not prompt:
                    print("Missing prompt.")
                    continue

                vm = _build_manager_from_state(state)
                d = dict(state.defaults.get("t2v", {}))
                d.update(flags)
                if d.get("num_frames") is None and d.get("frames") is not None:
                    d["num_frames"] = d.get("frames")
                extra = {
                    k: _coerce_scalar(v)
                    for k, v in d.items()
                    if k
                    not in {
                        "width",
                        "height",
                        "fps",
                        "frames",
                        "num_frames",
                        "steps",
                        "guidance_scale",
                        "guidance_2",
                        "seed",
                        "negative_prompt",
                        "open",
                        "progress",
                        "no_progress",
                    }
                    and v is not None
                }
                progress = _CliVideoProgress(enabled=_video_progress_enabled_from_flags(d))
                if progress.enabled:
                    extra["on_progress"] = progress
                try:
                    out = vm.generate_video(
                        prompt,
                        negative_prompt=d.get("negative_prompt"),
                        width=_coerce_int(d.get("width")),
                        height=_coerce_int(d.get("height")),
                        fps=_coerce_int(d.get("fps")),
                        num_frames=_coerce_int(d.get("num_frames")),
                        steps=_coerce_int(d.get("steps")),
                        guidance_scale=_coerce_float(d.get("guidance_scale")),
                        guidance_2=_coerce_float(d.get("guidance_2")),
                        seed=_coerce_int(d.get("seed")),
                        **_repl_video_options(d, extra),
                        extra=extra,
                    )
                finally:
                    progress.close()
                _print_json(out)
                if (
                    isinstance(vm.store, LocalAssetStore)
                    and isinstance(out, dict)
                    and is_artifact_ref(out)
                ):
                    p = vm.store.get_content_path(out["$artifact"])
                    if p is not None:
                        print(str(p))
                        if bool(flags.get("open")):
                            _open_file(p)
                continue
            if cmd == "i2v":
                if not args:
                    print(
                        "Usage: /i2v --image path [prompt...] [--width ... --height ... --fps ... --num-frames ... --max-sequence-length ...]"
                    )
                    continue
                flags, rest = _parse_flags_and_rest(args)
                image_path = flags.get("image")
                if not image_path:
                    print("Missing --image path")
                    continue
                prompt = " ".join(rest).strip() or None

                vm = _build_manager_from_state(state)
                d = dict(state.defaults.get("i2v", {}))
                d.update(flags)
                if d.get("num_frames") is None and d.get("frames") is not None:
                    d["num_frames"] = d.get("frames")
                extra = {
                    k: _coerce_scalar(v)
                    for k, v in d.items()
                    if k
                    not in {
                        "image",
                        "width",
                        "height",
                        "fps",
                        "frames",
                        "num_frames",
                        "steps",
                        "guidance_scale",
                        "guidance_2",
                        "seed",
                        "negative_prompt",
                        "open",
                        "progress",
                        "no_progress",
                    }
                    and v is not None
                }
                img = Path(str(image_path)).expanduser().read_bytes()
                progress = _CliVideoProgress(enabled=_video_progress_enabled_from_flags(d))
                if progress.enabled:
                    extra["on_progress"] = progress
                try:
                    out = vm.image_to_video(
                        img,
                        prompt=prompt,
                        negative_prompt=d.get("negative_prompt"),
                        width=_coerce_int(d.get("width")),
                        height=_coerce_int(d.get("height")),
                        fps=_coerce_int(d.get("fps")),
                        num_frames=_coerce_int(d.get("num_frames")),
                        steps=_coerce_int(d.get("steps")),
                        guidance_scale=_coerce_float(d.get("guidance_scale")),
                        guidance_2=_coerce_float(d.get("guidance_2")),
                        seed=_coerce_int(d.get("seed")),
                        **_repl_video_options(d, extra),
                        extra=extra,
                    )
                finally:
                    progress.close()
                _print_json(out)
                if (
                    isinstance(vm.store, LocalAssetStore)
                    and isinstance(out, dict)
                    and is_artifact_ref(out)
                ):
                    p = vm.store.get_content_path(out["$artifact"])
                    if p is not None:
                        print(str(p))
                        if bool(flags.get("open")):
                            _open_file(p)
                continue

            print("Unknown command. Type /help.")
        except Exception as e:
            print(f"Error: {e}")


def _cmd_playground(args: argparse.Namespace) -> int:
    from .playground_server import PlaygroundServerConfig, run_playground_server

    cfg = PlaygroundServerConfig(host=str(args.host), port=int(args.port))
    return run_playground_server(cfg)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="abstractvision", description="AbstractVision CLI (capabilities + generation)."
    )
    import abstractvision

    p.add_argument("--version", action="version", version=f"abstractvision {abstractvision.__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    models_parser = sub.add_parser("models", help="List known model ids (from capability registry).")
    models_parser.add_argument(
        "--json",
        action="store_true",
        help="Print each model with its downloads: size, access, cache state, memory modes on this host.",
    )
    models_parser.set_defaults(_fn=_cmd_models)
    pm = sub.add_parser(
        "provider-models",
        aliases=["openai-models", "remote-models"],
        help="List models from an OpenAI/OpenAI-compatible provider catalog.",
    )
    pm.add_argument(
        "--openai",
        action="store_true",
        help="Use the official OpenAI API base URL (or OPENAI_BASE_URL if set).",
    )
    pm.add_argument(
        "--base-url",
        default=None,
        help="OpenAI-compatible base URL (e.g. http://localhost:1234/v1).",
    )
    pm.add_argument("--api-key", default=None, help="API key (Bearer).")
    pm.add_argument(
        "--models-path",
        default=_env("ABSTRACTVISION_MODELS_PATH", "/models"),
        help="Path for the provider model catalog (default: /models).",
    )
    pm.add_argument(
        "--task",
        default=None,
        help="Best-effort task filter (e.g. text_to_image, image_to_image).",
    )
    pm.add_argument("--timeout-s", type=float, default=30.0, help="HTTP timeout seconds.")
    pm.add_argument(
        "--json", action="store_true", help="Print full provider model entries as JSON."
    )
    pm.set_defaults(_fn=_cmd_provider_models)
    pa = sub.add_parser(
        "adapters",
        aliases=["provider-adapters", "list-adapters"],
        help="List locally discoverable adapters for the configured provider/backend.",
    )
    pa.add_argument(
        "--provider",
        "--backend",
        dest="provider",
        default="mlx-gen",
        help="Provider/backend. Adapter discovery currently targets mlx-gen cache-backed LoRAs.",
    )
    pa.add_argument(
        "--model",
        "--model-id",
        dest="model",
        default=None,
        help="Optional provider model id used to filter compatible adapters.",
    )
    pa.add_argument(
        "--mflux-base-model",
        default=_env("ABSTRACTVISION_MFLUX_BASE_MODEL"),
        help="Optional MLX-Gen base family hint for custom repos.",
    )
    pa.add_argument(
        "--mflux-model-dir",
        "--model-dir",
        dest="mflux_model_dir",
        default=_env("ABSTRACTVISION_MODEL_DIR"),
        help="Legacy MLX/MFLUX preset root imported into the Hugging Face cache when older installs are migrated.",
    )
    pa.add_argument(
        "--task",
        default="",
        help="Optional task filter (for example text_to_image, image_to_image, text_to_video, image_to_video).",
    )
    pa.add_argument("--json", action="store_true", help="Print full JSON.")
    pa.set_defaults(_fn=_cmd_provider_adapters)
    sub.add_parser("tasks", help="List known task keys (from capability registry).").set_defaults(
        _fn=_cmd_tasks
    )

    presets = sub.add_parser(
        "model-presets",
        aliases=["vision-models"],
        help="List curated cache-backed vision model download presets (quantized by default where available).",
    )
    presets.add_argument(
        "--target",
        default="auto",
        choices=["auto", "mlx", "gguf", "fp8", "diffusers", "hf-snapshot", "macos", "gpu"],
        help=(
            "Runtime artifact target (default: auto; Apple Silicon prefers mlx, CUDA hosts prefer gguf, others prefer diffusers). "
            "If left as auto, an explicit --provider/--engine will infer the matching target."
        ),
    )
    presets.add_argument(
        "--provider",
        "--engine",
        "--backend",
        dest="engine",
        default="auto",
        choices=[
            "auto",
            "any",
            "mlx-gen",
            "mlxgen",
            "mflux",
            "m-flux",
            "mlx",
            "gguf",
            "sdcpp",
            "stable-diffusion.cpp",
            "diffusers",
            "transformers",
        ],
        help="Runtime provider/engine filter (default: any for the selected target). Use --provider mlx-gen for the Apple Silicon runtime; use --target mlx to browse MLX artifacts.",
    )
    presets.add_argument(
        "--all", action="store_true", help="Also show explicit non-quantized fallbacks."
    )
    presets.add_argument(
        "--all-targets", action="store_true", help="Show presets for every target."
    )
    presets.add_argument("--json", action="store_true", help="Print full preset metadata as JSON.")
    presets.set_defaults(_fn=_cmd_model_presets)

    catalog = sub.add_parser(
        "catalog",
        aliases=["model-catalog", "download-catalog"],
        help="List downloadable models (capability registry joined with curated presets).",
    )
    catalog.add_argument(
        "--task",
        default="",
        help="Optional task filter (e.g. text_to_image, image_to_image).",
    )
    catalog.add_argument(
        "--target",
        default="auto",
        choices=["auto", "mlx", "gguf", "fp8", "diffusers", "hf-snapshot", "macos", "gpu"],
        help=(
            "Runtime artifact target (default: auto; Apple Silicon prefers mlx, CUDA hosts prefer gguf, others prefer diffusers). "
            "If left as auto, an explicit --provider/--engine will infer the matching target."
        ),
    )
    catalog.add_argument(
        "--provider",
        "--engine",
        "--backend",
        dest="engine",
        default="auto",
        choices=[
            "auto",
            "any",
            "mlx-gen",
            "mlxgen",
            "mflux",
            "m-flux",
            "mlx",
            "gguf",
            "sdcpp",
            "stable-diffusion.cpp",
            "diffusers",
            "transformers",
        ],
        help="Runtime provider/engine filter (default: any for the selected target). Use --provider mlx-gen for the Apple Silicon runtime; use --target mlx to browse MLX artifacts.",
    )
    catalog.add_argument(
        "--all", action="store_true", help="Also include explicit non-quantized fallbacks."
    )
    catalog.add_argument(
        "--all-targets", action="store_true", help="Show downloadable presets for every target."
    )
    catalog.add_argument("--json", action="store_true", help="Print the catalog as JSON.")
    catalog.set_defaults(_fn=_cmd_model_catalog)

    dl = sub.add_parser(
        "download",
        aliases=["download-model", "download-vision-model"],
        help="Download a curated vision model preset (quantized by default where available) or a Hugging Face repo snapshot.",
    )
    dl.add_argument(
        "names",
        nargs="+",
        help=(
            "Exact model id or Hugging Face repo id (e.g. AbstractFramework/flux.2-klein-4b-4bit). "
            "You can pass multiple names to download them in sequence. "
            "Shorthand: `download mlx-gen AbstractFramework/flux.2-klein-4b-4bit` (provider/engine prefix)."
        ),
    )
    dl.add_argument(
        "--target",
        default="auto",
        choices=["auto", "mlx", "gguf", "fp8", "diffusers", "hf-snapshot", "macos", "gpu"],
        help=(
            "Runtime artifact target (default: auto; Apple Silicon prefers mlx, CUDA hosts prefer gguf, others prefer diffusers). "
            "If left as auto, an explicit --provider/--engine will infer the matching target."
        ),
    )
    dl.add_argument(
        "--provider",
        "--engine",
        "--backend",
        dest="engine",
        default="auto",
        choices=[
            "auto",
            "any",
            "mlx-gen",
            "mlxgen",
            "mflux",
            "m-flux",
            "mlx",
            "gguf",
            "sdcpp",
            "stable-diffusion.cpp",
            "diffusers",
            "transformers",
        ],
        help="Runtime provider/engine filter (default: any for the selected target). Use --provider mlx-gen for the Apple Silicon runtime; use --target mlx to browse MLX artifacts.",
    )
    dl.add_argument(
        "--model-dir",
        default=_env("ABSTRACTVISION_MODEL_DIR"),
        help="Legacy preset root to import from (downloads now land in the Hugging Face cache).",
    )
    dl.add_argument(
        "--token",
        default=_env("HUGGINGFACE_HUB_TOKEN") or _env("HF_TOKEN"),
        help="Hugging Face token, if needed.",
    )
    dl.add_argument(
        "--max-workers", type=int, default=4, help="Hugging Face download workers (default: 4)."
    )
    dl.add_argument(
        "--allow-non-8bit",
        action="store_true",
        help=(
            "Do not prefer an 8-bit package: a repository named exactly (e.g. the MiniMaxAI/MiniMax-H3 source "
            "repository) selects that repository instead of a package made from it, and the host's target order "
            "decides even where a later target has an 8-bit package. A model with a single package selects it "
            "without this flag."
        ),
    )
    dl.add_argument(
        "--bits",
        type=int,
        choices=[1, 2, 4, 8, 16],
        default=None,
        help=(
            "Select a package of this width, in any target of this host (e.g. `download MiniMaxAI/MiniMax-H3 "
            "--bits 4`), or stop and list the widths there are. Without it, the recommended package is chosen."
        ),
    )
    dl.add_argument(
        "--base-model",
        default=None,
        help=(
            "Schedule to prepare (an MLX-Gen package, or MiniMax-H3 for the Diffusers backend): also fetches "
            "the adapter it loads, e.g. the MiniMax-H3 Turbo schedules minimax-h3-turbo-544p and "
            "minimax-h3-turbo (minimax-h3 loads none)."
        ),
    )
    dl.add_argument(
        "--all-files",
        action="store_true",
        help=(
            "Diffusers presets: download every weight file the repo ships (single-file checkpoints, "
            "fp32 and fp16 sets) instead of only what the Diffusers backend loads on this host."
        ),
    )
    dl.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Resolve the selection and print the plan the download would follow (access, size, files already "
            "complete in the cache, files to fetch, free disk space) without downloading. Reads the Hugging "
            "Face listing only."
        ),
    )
    dl.add_argument(
        "--json", action="store_true", help="Print selected preset + snapshot path as JSON."
    )
    dl.set_defaults(_fn=_cmd_download_model)

    sm = sub.add_parser(
        "show-model",
        help="Show a model's tasks, params and downloads (size, access, cache state, memory modes on this host).",
    )
    sm.add_argument("model_id")
    sm.add_argument("--json", action="store_true", help="Print the model as JSON.")
    sm.set_defaults(_fn=_cmd_show_model)

    repl = sub.add_parser(
        "cli",
        aliases=["repl"],
        help="Interactive CLI for testing capabilities, downloads, and generation.",
    )
    repl.set_defaults(_fn=_cmd_repl)

    playground = sub.add_parser(
        "playground",
        aliases=["serve"],
        help="Run the self-contained local web playground and API server.",
    )
    playground.add_argument(
        "--host", default="127.0.0.1", help="Host/interface to bind (default: 127.0.0.1)."
    )
    playground.add_argument("--port", type=int, default=8091, help="Port to bind (default: 8091).")
    playground.set_defaults(_fn=_cmd_playground)

    def _add_provider_flags(ap: argparse.ArgumentParser) -> None:
        ap.add_argument(
            "--provider",
            "--backend",
            dest="provider",
            default=None,
            help=(
                "Provider/backend: openai, openai-compatible, diffusers, sdcpp, or mlx-gen. "
                "Use --target mlx for MLX artifacts; generic provider 'mlx' is not supported."
            ),
        )
        ap.add_argument(
            "--model",
            "--model-id",
            dest="model",
            default=None,
            help="Provider model id, preset key, local path, or repo id (provider-specific).",
        )
        # Backward-compatible alias (kept visible so older docs still work).
        ap.add_argument(
            "--mflux-model",
            dest="model",
            default=None,
            help="Compatibility alias for --model when using --provider mlx-gen (preset, local path, or repo id).",
        )

        # OpenAI/OpenAI-compatible provider config.
        ap.add_argument(
            "--base-url",
            default=_env("OPENAI_BASE_URL"),
            help="OpenAI-compatible base URL (e.g. http://localhost:1234/v1).",
        )
        ap.add_argument("--api-key", default=_env("OPENAI_API_KEY"), help="API key (Bearer).")

        # Local Diffusers provider config.
        ap.add_argument(
            "--diffusers-device",
            default=_env("ABSTRACTVISION_DIFFUSERS_DEVICE", DEFAULT_DIFFUSERS_DEVICE),
            help="Diffusers device: cpu|cuda|mps|auto (default: auto).",
        )
        ap.add_argument(
            "--diffusers-torch-dtype",
            default=_env("ABSTRACTVISION_DIFFUSERS_TORCH_DTYPE"),
            help="Diffusers torch dtype (e.g. float16).",
        )
        ap.add_argument(
            "--diffusers-allow-download",
            action="store_true",
            default=_env_bool("ABSTRACTVISION_DIFFUSERS_ALLOW_DOWNLOAD", False),
            help="Allow Diffusers to download missing model files (default: cache-only).",
        )
        ap.add_argument(
            "--diffusers-auto-retry-fp32",
            dest="diffusers_auto_retry_fp32",
            action="store_true",
            default=_env_bool("ABSTRACTVISION_DIFFUSERS_AUTO_RETRY_FP32", True),
            help="Enable Diffusers fp32 retry fallback on dtype/device failures (default).",
        )
        ap.add_argument(
            "--diffusers-no-auto-retry-fp32",
            dest="diffusers_auto_retry_fp32",
            action="store_false",
            help="Disable Diffusers fp32 retry fallback on dtype/device failures.",
        )

        # stable-diffusion.cpp provider config.
        ap.add_argument(
            "--sdcpp-bin",
            default=_env("ABSTRACTVISION_SDCPP_BIN", "sd-cli"),
            help="Path to sd-cli (default: sd-cli).",
        )
        ap.add_argument(
            "--sdcpp-model",
            default=_env("ABSTRACTVISION_SDCPP_MODEL"),
            help="stable-diffusion.cpp model key or single-model path (overrides --model).",
        )
        ap.add_argument(
            "--sdcpp-diffusion-model",
            default=_env("ABSTRACTVISION_SDCPP_DIFFUSION_MODEL"),
            help="stable-diffusion.cpp diffusion_model path (GGUF).",
        )
        ap.add_argument(
            "--sdcpp-vae",
            default=_env("ABSTRACTVISION_SDCPP_VAE"),
            help="stable-diffusion.cpp VAE path (safetensors).",
        )
        ap.add_argument(
            "--sdcpp-llm",
            default=_env("ABSTRACTVISION_SDCPP_LLM"),
            help="stable-diffusion.cpp LLM path (safetensors or GGUF).",
        )
        ap.add_argument(
            "--sdcpp-llm-vision",
            default=_env("ABSTRACTVISION_SDCPP_LLM_VISION"),
            help="stable-diffusion.cpp vision LLM path (GGUF; optional, used by some Qwen variants).",
        )
        ap.add_argument(
            "--sdcpp-extra-args",
            default=_env("ABSTRACTVISION_SDCPP_EXTRA_ARGS"),
            help="Extra args forwarded to sd-cli / bindings (quoted string).",
        )

        # MLX-Gen provider config (env var names preserve MFLUX compatibility).
        ap.add_argument(
            "--mflux-base-model",
            "--base-model",
            dest="mflux_base_model",
            default=_env("ABSTRACTVISION_MFLUX_BASE_MODEL"),
            help="Optional MLX-Gen base family for local paths or custom repos: flux2-klein-4b, flux2-klein-9b, flux2-klein-base-4b, flux2-klein-base-9b, flux3-image-klein, flux3-image-klein-base, bonsai-image-ternary, bonsai-image-binary, z-image, z-image-turbo, qwen-image/qwen-image-2512, qwen-image-edit-2511, ernie-image-turbo, fibo, fibo-lite, fibo-edit, fibo-edit-rmbg, seedvr2-3b/seedvr2-7b, wan2.2-ti2v-5b, or the MiniMax-H3 schedule (minimax-h3-turbo-544p, minimax-h3-turbo, minimax-h3). With --provider diffusers it is the MiniMax-H3 schedule and nothing else reads it.",
        )
        ap.add_argument(
            "--mflux-model-dir",
            "--model-dir",
            dest="mflux_model_dir",
            default=_env("ABSTRACTVISION_MODEL_DIR"),
            help="Legacy MLX/MFLUX preset root imported into the Hugging Face cache when older installs are migrated.",
        )
        ap.add_argument(
            "--mflux-allow-download",
            action="store_true",
            default=_env_bool("ABSTRACTVISION_MFLUX_ALLOW_DOWNLOAD", False),
            help="Allow MLX-Gen to resolve/download non-local model ids (repo ids).",
        )

        ap.add_argument(
            "--capabilities-model-id",
            default=_env("ABSTRACTVISION_CAPABILITIES_MODEL_ID"),
            help="Optional: enforce support using a registry model id.",
        )
        ap.add_argument(
            "--timeout-s",
            type=float,
            default=None,
            help="Timeout seconds for OpenAI-compatible catalog/control calls. Local image/video generation has no default timeout.",
        )
        ap.add_argument(
            "--store-dir",
            default=_env("ABSTRACTVISION_STORE_DIR"),
            help="Local asset store dir (default: ~/.abstractvision/assets).",
        )
        ap.add_argument(
            "--images-generations-path",
            default=_env("ABSTRACTVISION_IMAGES_GENERATIONS_PATH", "/images/generations"),
            help="Path for image generations.",
        )
        ap.add_argument(
            "--images-edits-path",
            default=_env("ABSTRACTVISION_IMAGES_EDITS_PATH", "/images/edits"),
            help="Path for image edits.",
        )
        ap.add_argument(
            "--text-to-video-path",
            default=_env("ABSTRACTVISION_TEXT_TO_VIDEO_PATH"),
            help="Optional path for text-to-video.",
        )
        ap.add_argument(
            "--image-to-video-path",
            default=_env("ABSTRACTVISION_IMAGE_TO_VIDEO_PATH"),
            help="Optional path for image-to-video.",
        )
        ap.add_argument(
            "--image-to-video-mode",
            default=_env("ABSTRACTVISION_IMAGE_TO_VIDEO_MODE", "multipart"),
            help="image_to_video mode: multipart|json_b64.",
        )

    t2i = sub.add_parser(
        "t2i", help="One-shot text-to-image (stores output and prints artifact ref + path)."
    )
    _add_provider_flags(t2i)
    t2i.add_argument("prompt")
    t2i.add_argument("--negative-prompt", default=None)
    t2i.add_argument("--width", type=int, default=None)
    t2i.add_argument("--height", type=int, default=None)
    t2i.add_argument("--steps", type=int, default=None)
    t2i.add_argument("--guidance-scale", type=float, default=None, dest="guidance_scale")
    t2i.add_argument("--seed", type=int, default=None)
    t2i.add_argument(
        "--control-image",
        default=None,
        help=(
            "Structured control image path (edges, sketch, pose). MLX-Gen applies it on "
            "AbstractFramework/qwen-image-8bit; other models and backends refuse it (field control_image)."
        ),
    )
    t2i.add_argument(
        "--control-strength",
        type=float,
        default=None,
        help="Structured control strength for `--control-image` (MLX-Gen default 0.4; refused without it).",
    )
    t2i.add_argument("--open", action="store_true", help="Open the output file (best-effort).")
    t2i.add_argument(
        "--progress",
        dest="progress",
        action="store_true",
        default=False,
        help="Show local image generation progress on stderr.",
    )
    t2i.add_argument(
        "--no-progress",
        dest="progress",
        action="store_false",
        help="Disable image generation progress output.",
    )
    _add_batch_cli_flags(t2i)
    _add_lora_cli_flags(t2i)
    _add_memory_mode_cli_flag(t2i)
    _add_quantize_cli_flag(t2i)
    t2i.set_defaults(_fn=_cmd_t2i)

    i2i = sub.add_parser(
        "i2i", help="One-shot image-to-image edit (stores output and prints artifact ref + path)."
    )
    _add_provider_flags(i2i)
    i2i.add_argument("--image", required=True, help="Input image file path.")
    i2i.add_argument(
        "--reference-image",
        dest="reference_images",
        action="append",
        default=[],
        help="Additional reference image path for MLX-Gen multi-reference edit models.",
    )
    i2i.add_argument("--mask", default=None, help="Optional mask file path.")
    i2i.add_argument("prompt")
    i2i.add_argument("--negative-prompt", default=None)
    i2i.add_argument("--steps", type=int, default=None)
    i2i.add_argument("--guidance-scale", type=float, default=None, dest="guidance_scale")
    i2i.add_argument("--seed", type=int, default=None)
    i2i.add_argument(
        "--strength",
        type=float,
        default=None,
        help="Edit strength (img2img noising/unnoising; backend-dependent).",
    )
    i2i.add_argument("--open", action="store_true", help="Open the output file (best-effort).")
    i2i.add_argument(
        "--progress",
        dest="progress",
        action="store_true",
        default=False,
        help="Show local image edit progress on stderr.",
    )
    i2i.add_argument(
        "--no-progress",
        dest="progress",
        action="store_false",
        help="Disable image edit progress output.",
    )
    _add_batch_cli_flags(i2i)
    _add_lora_cli_flags(i2i)
    _add_memory_mode_cli_flag(i2i)
    _add_quantize_cli_flag(i2i)
    i2i.set_defaults(_fn=_cmd_i2i)

    upscale = sub.add_parser(
        "upscale",
        help=(
            "One-shot image upscaling with SeedVR2/MLX-Gen "
            "(defaults to --provider mlx-gen --model AbstractFramework/seedvr2-3b-8bit)."
        ),
    )
    _add_provider_flags(upscale)
    upscale.add_argument("--image", required=True, help="Input image file path.")
    upscale.add_argument(
        "--scale",
        default=None,
        help="Friendly scale factor such as 2, 2x, or 1.5x. Ignored when --resolution is set.",
    )
    upscale.add_argument(
        "--resolution",
        default=None,
        help="SeedVR2 target shortest edge in pixels or scale factor such as 2x.",
    )
    upscale.add_argument("--softness", type=float, default=None, help="SeedVR2 softness in [0.0, 1.0]. Default: 0.25.")
    upscale.add_argument("--seed", type=int, default=None)
    upscale.add_argument(
        "--quantize",
        type=int,
        choices=[3, 4, 5, 6, 8],
        default=None,
        help=(
            "Runtime quantization for official/source SeedVR2 model loading. "
            "The default CLI model is already the canonical 8-bit package."
        ),
    )
    upscale.add_argument(
        "--vae-tiling",
        action="store_true",
        default=None,
        help="Force SeedVR2 tiled VAE encode/decode. Omit to use the MLX-Gen runtime policy.",
    )
    upscale.add_argument("--open", action="store_true", help="Open the output file (best-effort).")
    upscale.add_argument(
        "--progress",
        dest="progress",
        action="store_true",
        default=True,
        help="Show image upscaling progress on stderr.",
    )
    upscale.add_argument(
        "--no-progress",
        dest="progress",
        action="store_false",
        help="Disable image upscaling progress output.",
    )
    _add_memory_mode_cli_flag(upscale)
    upscale.set_defaults(_fn=_cmd_upscale)

    t2v = sub.add_parser(
        "t2v", help="One-shot text-to-video (stores output and prints artifact ref + path)."
    )
    _add_provider_flags(t2v)
    t2v.add_argument("prompt")
    t2v.add_argument("--negative-prompt", default=None)
    t2v.add_argument("--width", type=int, default=None)
    t2v.add_argument("--height", type=int, default=None)
    t2v.add_argument("--fps", type=int, default=None)
    t2v.add_argument("--num-frames", "--frames", type=int, default=None, dest="num_frames")
    t2v.add_argument("--max-sequence-length", type=int, default=None)
    t2v.add_argument("--steps", type=int, default=None)
    t2v.add_argument("--guidance-scale", type=float, default=None, dest="guidance_scale")
    t2v.add_argument(
        "--guidance-2",
        type=float,
        default=None,
        dest="guidance_2",
        help="Optional second-stage low-noise guidance scale for dual-transformer Wan A14B models.",
    )
    t2v.add_argument(
        "--flow-shift",
        type=float,
        default=None,
        help="Optional Wan flow-matching shift. TI2V-5B practical 480p checks such as 832x480 typically use 3.0.",
    )
    t2v.add_argument("--seed", type=int, default=None)
    t2v.add_argument("--open", action="store_true", help="Open the output file (best-effort).")
    t2v.add_argument(
        "--progress",
        dest="progress",
        action="store_true",
        default=True,
        help="Show video generation progress on stderr.",
    )
    t2v.add_argument(
        "--no-progress",
        dest="progress",
        action="store_false",
        help="Disable video generation progress output.",
    )
    t2v.add_argument(
        "--no-vae-tiling",
        dest="vae_tiling",
        action="store_false",
        default=True,
        help="Wan video (MLX-Gen): decode the whole frame at once instead of in overlapping tiles. "
        "Faster decode, much higher peak memory.",
    )
    _add_batch_cli_flags(t2v)
    _add_lora_cli_flags(t2v)
    _add_memory_mode_cli_flag(t2v)
    _add_quantize_cli_flag(t2v)
    _add_soundtrack_cli_flags(t2v)
    t2v.set_defaults(_fn=_cmd_t2v)

    i2v = sub.add_parser(
        "i2v",
        help="One-shot image-to-video (experimental; stores output and prints artifact ref + path).",
    )
    _add_provider_flags(i2v)
    i2v.add_argument("--image", required=True, help="Input image file path.")
    i2v.add_argument("prompt", nargs="?", default=None, help="Optional guidance prompt.")
    i2v.add_argument("--negative-prompt", default=None)
    i2v.add_argument("--width", type=int, default=None)
    i2v.add_argument("--height", type=int, default=None)
    i2v.add_argument("--fps", type=int, default=None)
    i2v.add_argument("--num-frames", "--frames", type=int, default=None, dest="num_frames")
    i2v.add_argument("--max-sequence-length", type=int, default=None)
    i2v.add_argument("--steps", type=int, default=None)
    i2v.add_argument("--guidance-scale", type=float, default=None, dest="guidance_scale")
    i2v.add_argument(
        "--guidance-2",
        type=float,
        default=None,
        dest="guidance_2",
        help="Optional second-stage low-noise guidance scale for dual-transformer Wan A14B models.",
    )
    i2v.add_argument(
        "--flow-shift",
        type=float,
        default=None,
        help="Optional Wan flow-matching shift. TI2V-5B practical 480p checks such as 832x480 typically use 3.0.",
    )
    i2v.add_argument("--seed", type=int, default=None)
    i2v.add_argument("--open", action="store_true", help="Open the output file (best-effort).")
    i2v.add_argument(
        "--progress",
        dest="progress",
        action="store_true",
        default=True,
        help="Show video generation progress on stderr.",
    )
    i2v.add_argument(
        "--no-progress",
        dest="progress",
        action="store_false",
        help="Disable video generation progress output.",
    )
    i2v.add_argument(
        "--no-vae-tiling",
        dest="vae_tiling",
        action="store_false",
        default=True,
        help="Wan video (MLX-Gen): decode the whole frame at once instead of in overlapping tiles. "
        "Faster decode, much higher peak memory.",
    )
    _add_batch_cli_flags(i2v)
    _add_lora_cli_flags(i2v)
    _add_memory_mode_cli_flag(i2v)
    _add_quantize_cli_flag(i2v)
    _add_soundtrack_cli_flags(i2v)
    i2v.set_defaults(_fn=_cmd_i2v)

    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    fn = getattr(args, "_fn", None)
    if not callable(fn):
        raise SystemExit(2)
    return int(fn(args))


if __name__ == "__main__":
    raise SystemExit(main())
