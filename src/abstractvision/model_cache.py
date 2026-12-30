from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any, Callable, List, Optional, Sequence, Tuple, Union

from .backends.flux3_defaults import Flux3Defaults
from .backends.minimax_h3_torch import is_h3_folder

DEFAULT_LEGACY_MODEL_ROOT = Path("~/models")

# What a MiniMax-H3 folder (the released snapshot, or a package made from it) must hold to load,
# as glob patterns relative to the folder.
MINIMAX_H3_SNAPSHOT_FILES: tuple[str, ...] = (
    "transformer/config.json",
    "transformer/*.safetensors",
    "text_encoder/config.json",
    "text_encoder/*.safetensors",
    "vae/config.json",
    "vae/*.safetensors",
    "audio_vae/config.json",
    "audio_vae/*.safetensors",
    "tokenizer/tokenizer.json",
)


# A `required_files` entry: a glob of files that must exist in the snapshot, or a test of the
# snapshot folder itself (`is_diffusers_snapshot`).
SnapshotRequirement = Union[str, Callable[[Path], bool]]

_LEGACY_MODEL_DIR_ENV_KEYS = ("ABSTRACTVISION_MODEL_DIR", "ABSTRACTVISION_MODELS_DIR")
_LOCAL_MODEL_DIR_ENV_KEYS = (
    *_LEGACY_MODEL_DIR_ENV_KEYS,
    "ABSTRACTCORE_VISION_MODEL_DIR",
    "ABSTRACTCORE_VISION_MODELS_DIR",
)
_HF_CACHE_ENV_KEYS = (
    "ABSTRACTVISION_HF_HUB_CACHE",
    "ABSTRACTCORE_VISION_HF_HUB_CACHE",
    "HF_HUB_CACHE",
    "HF_HUB_CACHE_DIR",
)
_RootEntry = Tuple[str, Path]
_RootSpec = Union[Path, str, Tuple[str, Union[Path, str]]]

_WEIGHT_FILE_SUFFIXES = {
    ".safetensors",
    ".bin",
    ".gguf",
    ".ckpt",
    ".pt",
    ".pth",
    ".onnx",
    ".msgpack",
}


def _expand_path(value: str | Path) -> Path:
    return Path(str(value)).expanduser()


def _repo_dir_name(repo_id: str) -> str:
    return "models--" + str(repo_id).strip().replace("/", "--")


def looks_like_hf_repo_id(value: Any) -> bool:
    """Return True when ``value`` resembles a Hugging Face repo id like ``org/name``.

    This intentionally keeps the heuristic small and conservative so local paths
    (e.g. ``./models`` or ``~/models``) are not misclassified as repo ids.
    """

    s = str(value or "").strip()
    if not s:
        return False
    if s.startswith(("/", "./", "../", "~")):
        return False
    if "\\" in s or " " in s:
        return False
    return s.count("/") == 1 and all(part.strip() for part in s.split("/", 1))


def hf_cache_dir_repo_id(name: str) -> Optional[str]:
    text = str(name or "").strip()
    if not text.startswith("models--"):
        return None
    tail = text[len("models--") :]
    if "--" not in tail:
        return None
    org, repo = tail.split("--", 1)
    if not org or not repo:
        return None
    return f"{org}/{repo}"


def hf_cache_snapshot_repo_id(path: Path) -> Optional[str]:
    # A Hugging Face cache snapshot: <root>/models--<org>--<name>/snapshots/<revision>.
    if path.parent.name != "snapshots":
        return None
    return hf_cache_dir_repo_id(path.parent.parent.name)


def local_model_name(value: Any) -> Any:
    # What names a local model, the rule mlx-gen's `ConfigResolution.identifying_name` follows too: a repository
    # id, an alias or a relative text that is not on disk is its own name; a local path inside a Hugging Face
    # cache is the repository id, followed by the path below the snapshot; any other local path is its own last
    # component. A parent directory never decides.
    if isinstance(value, os.PathLike):
        value = os.fspath(value)
    if not isinstance(value, str):
        return value
    text = value.strip()
    if not text or not _is_local_path_text(text):
        return text
    path = Path(os.path.abspath(os.path.expanduser(text)))
    return _hf_cache_layout_name(path) or path.name


def _is_local_path_text(text: str) -> bool:
    if text.startswith(("/", "./", "../", "~")) or text in {".", ".."}:
        return True
    return os.path.exists(text)


def _hf_cache_layout_name(path: Path) -> str | None:
    # <cache>/models--<org>--<name>[/snapshots/<revision>[/<rest>]]; the innermost cache folder wins.
    parts = path.parts
    if parts and parts[-1].startswith("models--"):
        return _hf_cache_folder_repo_id(parts[-1])
    for index in range(len(parts) - 3, -1, -1):
        if parts[index].startswith("models--") and parts[index + 1] == "snapshots":
            repo_id = _hf_cache_folder_repo_id(parts[index])
            if repo_id:
                return "/".join((repo_id, *parts[index + 3 :]))
    return None


def _hf_cache_folder_repo_id(name: str) -> str | None:
    repo_id = hf_cache_dir_repo_id(name)
    if repo_id:
        return repo_id
    tail = name[len("models--") :]
    return tail if tail and "--" not in tail else None


def _dedupe_root_entries(entries: Sequence[_RootEntry]) -> List[_RootEntry]:
    out: List[_RootEntry] = []
    for label, path in entries:
        try:
            resolved = path.expanduser().resolve()
        except Exception:
            resolved = path.expanduser()
        if not resolved.is_dir():
            continue
        duplicate = False
        for _, existing in out:
            try:
                if existing.resolve() == resolved:
                    duplicate = True
                    break
            except Exception:
                if existing == resolved:
                    duplicate = True
                    break
        if not duplicate:
            out.append((label, resolved))
    return out


def framework_candidate_roots() -> List[Path]:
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


def framework_hf_cache_roots() -> List[_RootEntry]:
    roots: List[_RootEntry] = []
    for root in framework_candidate_roots():
        roots.append(("runtime HF cache", root / "runtime" / "hf-hub"))
        quarantine = root / "runtime" / "model-quarantine"
        try:
            if quarantine.is_dir():
                roots.extend(
                    ("quarantined HF cache", entry / "hf-hub")
                    for entry in quarantine.iterdir()
                    if entry.is_dir()
                )
        except Exception:
            pass
    return _dedupe_root_entries(roots)


def framework_local_model_roots() -> List[_RootEntry]:
    roots: List[_RootEntry] = []
    for key in _LOCAL_MODEL_DIR_ENV_KEYS:
        value = os.environ.get(key)
        if value:
            roots.append((key, _expand_path(value)))
    for root in framework_candidate_roots():
        roots.append(("runtime local models", root / "runtime" / "models" / "abstractvision"))
        roots.append(("untracked local models", root / "untracked" / "models" / "abstractvision"))
        quarantine = root / "runtime" / "model-quarantine"
        try:
            if quarantine.is_dir():
                roots.extend(
                    ("quarantined local models", entry / "models")
                    for entry in quarantine.iterdir()
                    if entry.is_dir()
                )
        except Exception:
            pass
    return _dedupe_root_entries(roots)


def default_legacy_model_root() -> Path:
    """Return the legacy preset root used by older AbstractVision builds."""

    for key in _LEGACY_MODEL_DIR_ENV_KEYS:
        value = os.environ.get(key)
        if value:
            return _expand_path(value)
    return DEFAULT_LEGACY_MODEL_ROOT.expanduser()


def default_hf_cache_root() -> Path:
    """Return the primary Hugging Face cache root used by this process."""

    for key in _HF_CACHE_ENV_KEYS:
        value = os.environ.get(key)
        if value:
            return _expand_path(value)
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        return _expand_path(hf_home) / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def _hub_client_cache_root() -> Path:
    """The cache huggingface_hub reads, by the precedence of its `constants.HF_HUB_CACHE` (0.x and 1.x).

    Read from the environment when called, as the other roots are: the library's constant is fixed when
    huggingface_hub is imported.
    """

    for key in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        value = os.environ.get(key)
        if value:
            return _expand_path(value)
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        return _expand_path(hf_home) / "hub"
    xdg_cache = os.environ.get("XDG_CACHE_HOME")
    return (_expand_path(xdg_cache) if xdg_cache else Path.home() / ".cache") / "huggingface" / "hub"


def hf_cache_roots(
    *,
    cache_dir: Optional[str] = None,
    extra_roots: Optional[Sequence[_RootSpec]] = None,
) -> List[Tuple[str, Path]]:
    """Return all cache roots that may contain Hugging Face snapshots.

    The primary cache root is used for downloads and writes; the additional roots
    exist so we can discover caches created by other frontends or older layouts.
    """

    roots: List[Tuple[str, Path]] = []

    def add(label: str, value: Optional[Path | str]) -> None:
        if value is None:
            return
        path = _expand_path(value)
        try:
            resolved = path.resolve()
        except Exception:
            resolved = path
        for _, existing in roots:
            try:
                if existing.resolve() == resolved:
                    return
            except Exception:
                if existing == path:
                    return
        roots.append((label, path))

    if cache_dir:
        add("configured cache", cache_dir)
    for key in _HF_CACHE_ENV_KEYS:
        value = os.environ.get(key)
        if value:
            add(key, value)
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        add("HF_HOME", _expand_path(hf_home) / "hub")
    add("default HF cache", default_hf_cache_root())
    add("huggingface_hub cache", _hub_client_cache_root())
    for root in extra_roots or ():
        if isinstance(root, tuple) and len(root) == 2:
            label, value = root
            add(str(label or "extra cache root"), value)
        else:
            add("extra cache root", root)
    return roots


def hf_repo_dir(repo_id: str, *, cache_dir: Optional[str] = None) -> Path:
    """Return the cache directory that stores the given repository snapshots."""

    return hf_cache_roots(cache_dir=cache_dir)[0][1] / _repo_dir_name(repo_id)


def hf_snapshot_has_incomplete_downloads(snapshot_dir: Path | str) -> bool:
    snapshot = _expand_path(snapshot_dir)

    repo_dir: Optional[Path] = None
    try:
        if snapshot.parent.name == "snapshots":
            repo_dir = snapshot.parent.parent
    except Exception:
        repo_dir = None

    download_dirs = [snapshot / ".cache" / "huggingface" / "download"]
    if repo_dir is not None:
        download_dirs.append(repo_dir / ".cache" / "huggingface" / "download")

    try:
        for download_dir in download_dirs:
            if not download_dir.is_dir():
                continue
            for root, _dirs, files in os.walk(download_dir):
                for name in files:
                    if str(name).endswith(".incomplete"):
                        return True
        if repo_dir is not None:
            blobs_dir = repo_dir / "blobs"
            if blobs_dir.is_dir():
                for path in blobs_dir.iterdir():
                    if path.is_file() and str(path.name).endswith(".incomplete"):
                        return True
    except Exception:
        return False
    return False


def hf_snapshot_has_weight_files(snapshot_dir: Path | str) -> bool:
    snapshot = _expand_path(snapshot_dir)
    if not snapshot.is_dir():
        return False
    try:
        for root, dirs, files in os.walk(snapshot):
            try:
                rel = Path(root).relative_to(snapshot)
            except Exception:
                rel = Path(root)
            if rel.parts[:1] == (".cache",):
                dirs[:] = []
                continue
            for name in files:
                candidate = Path(root) / name
                if Path(name).suffix.lower() in _WEIGHT_FILE_SUFFIXES and candidate.is_file():
                    return True
    except Exception:
        return False
    return False


def hf_snapshot_missing_indexed_weight_files(snapshot_dir: Path | str) -> List[str]:
    snapshot = _expand_path(snapshot_dir)
    if not snapshot.is_dir():
        return []

    missing: List[str] = []
    seen: set[str] = set()

    def add(path: Path) -> None:
        try:
            rel = path.relative_to(snapshot)
        except Exception:
            rel = path
        text = str(rel)
        if text and text not in seen:
            seen.add(text)
            missing.append(text)

    try:
        for root, dirs, files in os.walk(snapshot):
            try:
                rel = Path(root).relative_to(snapshot)
            except Exception:
                rel = Path(root)
            if rel.parts[:1] == (".cache",):
                dirs[:] = []
                continue
            for name in files:
                if not str(name).endswith(".index.json"):
                    continue
                index_path = Path(root) / name
                if not index_path.is_file():
                    add(index_path)
                    continue
                try:
                    payload = json.loads(index_path.read_text(encoding="utf-8"))
                except Exception:
                    add(index_path)
                    continue
                weight_map = payload.get("weight_map")
                if not isinstance(weight_map, dict):
                    continue
                for rel_name in sorted({str(v).strip() for v in weight_map.values() if str(v).strip()}):
                    target_path = index_path.parent / rel_name
                    if not target_path.is_file():
                        add(target_path)
    except Exception:
        return missing
    return missing


def is_flux3_snapshot(snapshot_dir: Path | str) -> bool:
    """Whether a folder is a FLUX.3 snapshot, by its content: its `transformer/config.json` names
    FLUX.3's transformer class. Such a snapshot has no `model_index.json`; its index, when it has
    one, is `modular_model_index.json`. The folder's name plays no part."""

    config = _expand_path(snapshot_dir) / "transformer" / "config.json"
    try:
        payload = json.loads(config.read_text(encoding="utf-8"))
    except Exception:
        return False
    return isinstance(payload, dict) and payload.get("_class_name") == Flux3Defaults.TRANSFORMER_CLASS


def flux3_snapshot_missing_files(snapshot_dir: Path | str) -> List[str]:
    """The patterns of `Flux3Defaults.SNAPSHOT_FILES` a FLUX.3 snapshot holds no file for, in that
    order; empty for a complete one."""

    snapshot = _expand_path(snapshot_dir)
    return [pattern for pattern in Flux3Defaults.SNAPSHOT_FILES if not snapshot_meets(snapshot, pattern)]


def is_minimax_h3_snapshot(snapshot_dir: Path | str) -> bool:
    """Whether a folder holds MiniMax-H3, the released snapshot or a package made from it, by its
    content: its `transformer/config.json` names MiniMax-H3's transformer class. The folder's name
    plays no part."""

    return is_h3_folder(_expand_path(snapshot_dir))


def minimax_h3_snapshot_missing_files(snapshot_dir: Path | str) -> list[str]:
    """The patterns of `MINIMAX_H3_SNAPSHOT_FILES` a MiniMax-H3 folder holds no file for, in that
    order; empty for a complete one."""

    snapshot = _expand_path(snapshot_dir)
    return [
        pattern for pattern in MINIMAX_H3_SNAPSHOT_FILES if not snapshot_meets(snapshot, pattern)
    ]


def is_diffusers_snapshot(snapshot_dir: Path | str) -> bool:
    """Whether the Diffusers backend loads a folder: a FLUX.3 snapshot (`is_flux3_snapshot`) holding
    every file of `Flux3Defaults.SNAPSHOT_FILES`, a MiniMax-H3 folder (`is_minimax_h3_snapshot`)
    holding every file of `MINIMAX_H3_SNAPSHOT_FILES`, or a classic pipeline snapshot
    (`model_index.json`). A modular index alone does not make one: only FLUX.3 and MiniMax-H3 have
    a load path here. Usable as a `required_files` entry."""

    snapshot = _expand_path(snapshot_dir)
    if is_flux3_snapshot(snapshot):
        return not flux3_snapshot_missing_files(snapshot)
    if is_minimax_h3_snapshot(snapshot):
        return not minimax_h3_snapshot_missing_files(snapshot)
    # An MLX-Gen image package (FLUX.2 [klein], Z-Image, ERNIE-Image; no model_index.json): the
    # pipelines on `packaged_image_torch` load it.
    from .backends.image_packages import missing_files as image_package_missing_files
    from .backends.image_packages import package_family

    if package_family(snapshot) is not None:
        return not image_package_missing_files(snapshot)
    return (snapshot / "model_index.json").is_file()


def snapshot_meets(snapshot_dir: Path | str, requirement: SnapshotRequirement) -> bool:
    """Whether a snapshot meets one `required_files` entry: a test of the folder, or a glob of
    files of which at least one must exist."""

    snapshot = _expand_path(snapshot_dir)
    try:
        if callable(requirement):
            return bool(requirement(snapshot))
        return any(path.exists() for path in snapshot.glob(str(requirement)))
    except Exception:
        return False


def hf_snapshot_is_usable(
    snapshot_dir: Path | str,
    *,
    required_files: Optional[Sequence[SnapshotRequirement]] = None,
    require_weight_files: bool = False,
    reject_incomplete: bool = True,
) -> bool:
    snapshot = _expand_path(snapshot_dir)
    if not snapshot.is_dir():
        return False
    for requirement in required_files or ():
        if not snapshot_meets(snapshot, requirement):
            return False
    if require_weight_files and not hf_snapshot_has_weight_files(snapshot):
        return False
    if hf_snapshot_missing_indexed_weight_files(snapshot):
        return False
    if reject_incomplete and hf_snapshot_has_incomplete_downloads(snapshot):
        # A download that was interrupted and then completed by a later run leaves its first
        # attempt's `.incomplete` blobs behind (huggingface_hub writes a fresh partial file per
        # attempt). When the snapshot's weight indexes name every shard and each is present and
        # not empty, the markers are leftovers, not a missing weight; a snapshot without such an
        # index cannot prove itself complete, and the markers stand.
        if not hf_snapshot_indexes_prove_completeness(snapshot):
            return False
    return True


def hf_snapshot_indexes_prove_completeness(snapshot_dir: Path | str) -> bool:
    """Whether the snapshot's `*.safetensors.index.json` files (at least one) name only shards that
    are present and not empty: the proof that a download finished, whatever partial files an earlier
    attempt left in the repository's blobs."""
    snapshot = _expand_path(snapshot_dir)
    indexes = [path for path in snapshot.rglob("*.safetensors.index.json") if path.is_file()]
    if not indexes:
        return False
    if hf_snapshot_missing_indexed_weight_files(snapshot):
        return False
    for index in indexes:
        try:
            weight_map = json.loads(index.read_text(encoding="utf-8")).get("weight_map") or {}
        except Exception:
            return False
        for shard in set(str(name) for name in weight_map.values()):
            try:
                if (index.parent / shard).stat().st_size == 0:
                    return False
            except OSError:
                return False
    return True


def iter_hf_repo_snapshots(
    repo_id: str,
    *,
    cache_dir: Optional[str] = None,
    revision: Optional[str] = None,
    extra_roots: Optional[Sequence[_RootSpec]] = None,
) -> List[Tuple[str, Path]]:
    out: List[Tuple[str, Path]] = []
    if "/" not in str(repo_id or ""):
        return out
    repo_dir_name = _repo_dir_name(repo_id)
    for label, root in hf_cache_roots(cache_dir=cache_dir, extra_roots=extra_roots):
        snap = _snapshot_from_repo_dir(root / repo_dir_name, revision)
        if snap is not None:
            out.append((label, snap))
    return out


def cached_hf_model_sources(
    model_id: str,
    *,
    cache_dir: Optional[str] = None,
    extra_roots: Optional[Sequence[_RootSpec]] = None,
    required_files: Optional[Sequence[SnapshotRequirement]] = None,
    require_weight_files: bool = False,
    reject_incomplete: bool = True,
) -> List[str]:
    """Return cache labels that already contain at least one snapshot for a repo."""

    sources: List[str] = []
    for label, snap in iter_hf_repo_snapshots(model_id, cache_dir=cache_dir, extra_roots=extra_roots):
        if hf_snapshot_is_usable(
            snap,
            required_files=required_files,
            require_weight_files=require_weight_files,
            reject_incomplete=reject_incomplete,
        ):
            sources.append(label)
    return sources


def incomplete_hf_model_sources(
    model_id: str,
    *,
    cache_dir: Optional[str] = None,
    extra_roots: Optional[Sequence[_RootSpec]] = None,
    required_files: Optional[Sequence[SnapshotRequirement]] = None,
    require_weight_files: bool = False,
    reject_incomplete: bool = True,
) -> List[str]:
    sources: List[str] = []
    repo_dir_name = _repo_dir_name(model_id)
    for label, root in hf_cache_roots(cache_dir=cache_dir, extra_roots=extra_roots):
        repo_dir = root / repo_dir_name
        lock_dir = root / ".locks" / repo_dir_name
        snap = _snapshot_from_repo_dir(repo_dir, None)
        if snap is None:
            if repo_dir.exists() or lock_dir.exists():
                sources.append(label)
            continue
        if not hf_snapshot_is_usable(
            snap,
            required_files=required_files,
            require_weight_files=require_weight_files,
            reject_incomplete=reject_incomplete,
        ):
            sources.append(label)
    return sources


def _snapshot_from_repo_dir(repo_dir: Path, revision: Optional[str]) -> Optional[Path]:
    snaps = repo_dir / "snapshots"
    if not snaps.is_dir():
        return None

    candidates: List[Path] = []
    if revision:
        ref = repo_dir / "refs" / str(revision).strip()
        try:
            if ref.is_file():
                commit = ref.read_text(encoding="utf-8").strip()
                snap_dir = snaps / commit
                if snap_dir.is_dir():
                    return snap_dir
        except Exception:
            pass

    main_ref = repo_dir / "refs" / "main"
    try:
        if main_ref.is_file():
            commit = main_ref.read_text(encoding="utf-8").strip()
            snap_dir = snaps / commit
            if snap_dir.is_dir():
                return snap_dir
    except Exception:
        pass

    try:
        candidates = [entry for entry in snaps.iterdir() if entry.is_dir()]
    except Exception:
        candidates = []
    if not candidates:
        return None
    return max(candidates, key=lambda entry: entry.stat().st_mtime)


def resolve_hf_repo_snapshot(
    repo_id: str,
    *,
    cache_dir: Optional[str] = None,
    revision: Optional[str] = None,
    extra_roots: Optional[Sequence[_RootSpec]] = None,
    required_files: Optional[Sequence[SnapshotRequirement]] = None,
    require_weight_files: bool = False,
    reject_incomplete: bool = True,
) -> Optional[Path]:
    """Return the best local snapshot path for a Hugging Face repository."""

    for _, snap in iter_hf_repo_snapshots(repo_id, cache_dir=cache_dir, revision=revision, extra_roots=extra_roots):
        if hf_snapshot_is_usable(
            snap,
            required_files=required_files,
            require_weight_files=require_weight_files,
            reject_incomplete=reject_incomplete,
        ):
            return snap
    return None


def _legacy_snapshot_name(repo_id: str, source_dir: Path) -> str:
    digest = hashlib.sha1(f"{repo_id}\0{str(source_dir.resolve())}".encode("utf-8")).hexdigest()
    return digest


def write_hf_ref(repo_dir: Path, ref_name: str, snapshot_name: str) -> None:
    """Record that the revision `ref_name` (a branch or tag) is the snapshot `snapshot_name`, as
    huggingface_hub does: `refs/<ref_name>` holds it. An unchanged ref is not rewritten.

    A name with `/` (`refs/pr/1`, `release/v1`) is a nested ref, as huggingface_hub writes it; a name
    that would leave `refs/` (an absolute path, an empty, `.` or `..` component) raises ValueError."""

    parts = str(ref_name).replace("\\", "/").split("/")
    if str(ref_name).startswith(("/", "\\")) or any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"{ref_name!r} is not a revision name a cache ref can hold.")
    ref = repo_dir / "refs" / ref_name
    if ref.is_file() and ref.read_text(encoding="utf-8").strip() == snapshot_name:
        return
    ref.parent.mkdir(parents=True, exist_ok=True)
    ref.write_text(snapshot_name, encoding="utf-8")


def _best_effort_remove(path: Path) -> None:
    try:
        if path.is_dir():
            shutil.rmtree(path)
        elif path.exists():
            path.unlink()
    except Exception:
        pass


def import_directory_to_hf_cache(
    source_dir: Path | str,
    *,
    repo_id: str,
    cache_dir: Optional[str] = None,
    ref_name: str = "main",
    cleanup_source: bool = True,
) -> Path:
    """Move a legacy model directory into a Hugging Face cache snapshot layout."""

    source = _expand_path(source_dir)
    if not source.exists() or not source.is_dir():
        raise FileNotFoundError(f"Legacy model directory does not exist: {source}")

    repo_dir = hf_repo_dir(repo_id, cache_dir=cache_dir)
    snapshots_dir = repo_dir / "snapshots"
    snapshots_dir.mkdir(parents=True, exist_ok=True)

    snapshot_name = _legacy_snapshot_name(repo_id, source)
    snapshot_dir = snapshots_dir / snapshot_name
    if snapshot_dir.exists():
        write_hf_ref(repo_dir, ref_name, snapshot_name)
        if cleanup_source and source.resolve() != snapshot_dir.resolve():
            _best_effort_remove(source)
        return snapshot_dir

    snapshot_dir.parent.mkdir(parents=True, exist_ok=True)
    try:
        try:
            source.replace(snapshot_dir)
        except OSError:
            shutil.copytree(source, snapshot_dir)
            if cleanup_source:
                _best_effort_remove(source)
    except Exception:
        _best_effort_remove(snapshot_dir)
        raise

    write_hf_ref(repo_dir, ref_name, snapshot_name)
    return snapshot_dir


def ensure_hf_repo_snapshot(
    repo_id: str,
    *,
    source_dir: Optional[Path | str] = None,
    cache_dir: Optional[str] = None,
    revision: Optional[str] = None,
    extra_roots: Optional[Sequence[_RootSpec]] = None,
    ref_name: str = "main",
    cleanup_source: bool = True,
    required_files: Optional[Sequence[SnapshotRequirement]] = None,
    require_weight_files: bool = False,
    reject_incomplete: bool = True,
) -> Optional[Path]:
    """Resolve a cached snapshot, or import a legacy tree into the HF cache."""

    snap = resolve_hf_repo_snapshot(
        repo_id,
        cache_dir=cache_dir,
        revision=revision,
        extra_roots=extra_roots,
        required_files=required_files,
        require_weight_files=require_weight_files,
        reject_incomplete=reject_incomplete,
    )
    if snap is not None:
        if source_dir is not None and cleanup_source:
            source = _expand_path(source_dir)
            if source.exists() and source.resolve() != snap.resolve():
                _best_effort_remove(source)
        return snap

    if source_dir is None:
        return None
    source = _expand_path(source_dir)
    if not source.exists() or not source.is_dir():
        return None
    return import_directory_to_hf_cache(
        source,
        repo_id=repo_id,
        cache_dir=cache_dir,
        ref_name=ref_name,
        cleanup_source=cleanup_source,
    )
