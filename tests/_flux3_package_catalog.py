"""The shipped catalog with AbstractFramework packages beside the official FLUX.3 base rows (-8bit
recommended, -4bit, -bf16), listed as the distilled checkpoint's packages are: for tests of packages of
the base checkpoint, which the shipped catalog does not list. The official rows stay."""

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
BASE_MODEL_ID = "black-forest-labs/flux-3-image-klein-base"
BASE_KEY = "flux3-image-klein-base"
BASE_NAME = "flux-3-image-klein-base"


def package_id(name: str, suffix: str) -> str:
    return f"AbstractFramework/{name}-{suffix}"


def write_catalog(directory: Path) -> Path:
    data = json.loads(CATALOG_ASSET.read_text(encoding="utf-8"))
    entry = data["models"][BASE_MODEL_ID]
    packages = [
        {
            "key": BASE_KEY,
            "engine": "mlx-gen",
            "target": "mlx",
            "bits": bits,
            "repo_id": package_id(BASE_NAME, suffix),
            "source": "abstractframework-mlx-gen",
            "gated": True,
            **({"recommended": True} if bits == 8 else {}),
        }
        for bits, suffix in ((8, "8bit"), (16, "bf16"), (4, "4bit"))
    ]
    entry["downloads"] = packages + entry["downloads"]
    path = directory / "vision_model_capabilities.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


@contextlib.contextmanager
def flux3_base_package_catalog(directory: Path):
    """Every catalog reader sees the catalog with base packages; its caches are cleared around it."""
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
