"""The shipped catalog with AbstractFramework packages beside each official FLUX.3 row (-8bit recommended,
-4bit, -bf16), as the catalog will list them once the packages are published; the official rows stay."""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
from unittest.mock import patch

CATALOG_ASSET = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "abstractvision"
    / "assets"
    / "vision_model_capabilities.json"
)
CHECKPOINTS = (
    ("black-forest-labs/flux-3-image-klein", "flux3-image-klein", "flux-3-image-klein"),
    (
        "black-forest-labs/flux-3-image-klein-base",
        "flux3-image-klein-base",
        "flux-3-image-klein-base",
    ),
)


def package_id(name: str, suffix: str) -> str:
    return f"AbstractFramework/{name}-{suffix}"


def write_catalog(directory: Path) -> Path:
    data = json.loads(CATALOG_ASSET.read_text(encoding="utf-8"))
    for model_id, key, name in CHECKPOINTS:
        entry = data["models"][model_id]
        packages = [
            {
                "key": key,
                "engine": "mlx-gen",
                "target": "mlx",
                "bits": bits,
                "repo_id": package_id(name, suffix),
                "source": "abstractframework-mlx-gen",
                "gated": True,
                **({"recommended": True} if bits == 8 else {}),
            }
            for bits, suffix in ((8, "8bit"), (4, "4bit"), (16, "bf16"))
        ]
        entry["downloads"] = packages + entry["downloads"]
    path = directory / "vision_model_capabilities.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


@contextlib.contextmanager
def flux3_package_catalog(directory: Path):
    """Every catalog reader sees the catalog with packages; the caches built from it are cleared around it."""
    from abstractvision import model_downloads
    from abstractvision.backends import mflux
    from abstractvision.model_capabilities import VisionModelCapabilitiesRegistry

    def clear():
        model_downloads._all_presets.cache_clear()
        mflux._mflux_capability_registry.cache_clear()

    clear()
    try:
        with patch.object(
            VisionModelCapabilitiesRegistry, "DEFAULT_ASSET_PATH", str(write_catalog(directory))
        ):
            yield
    finally:
        clear()
