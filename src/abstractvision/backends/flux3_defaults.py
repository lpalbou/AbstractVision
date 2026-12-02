"""FLUX.3 Image Klein: the two published checkpoints and the constants of their recipe.

Torch-free, so the torch pipeline, the MLX-Gen rows and the catalog checks read one set of values.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Flux3Checkpoint:
    key: str
    repo_id: str
    steps: int
    guidance: float | None  # None: the checkpoint takes no guidance scale


class Flux3Defaults:
    KLEIN = Flux3Checkpoint(
        key="flux3-image-klein",
        repo_id="black-forest-labs/flux-3-image-klein",
        steps=16,
        guidance=None,
    )
    KLEIN_BASE = Flux3Checkpoint(
        key="flux3-image-klein-base",
        repo_id="black-forest-labs/flux-3-image-klein-base",
        steps=50,
        guidance=3.5,
    )

    # The class `transformer/config.json` names in every FLUX.3 snapshot: what makes a folder one.
    TRANSFORMER_CLASS = "Flux3Transformer2DModel"
    # What a FLUX.3 snapshot must hold to load, as glob patterns relative to the snapshot folder.
    SNAPSHOT_FILES: tuple[str, ...] = (
        "transformer/config.json",
        "transformer/*.safetensors",
        "text_encoder/config.json",
        "text_encoder/*.safetensors",
        "text_encoder/tokenizer.json",
        "vae/config.json",
        "vae/*.safetensors",
    )

    SHIFT = 6.93
    PAD_MULTIPLE = 80
    MAX_TOKENS = 8192
    TEXT_LAYERS: tuple[int, ...] = (4, 8, 12, 16, 20, 24, 28, 32)
    IMAGE_ROPE_SCALE = 0.5
    TOKEN_PIXELS = 16
    LATENT_CHANNELS = 128
    DEFAULT_SIDE = 1024
    MAX_REFERENCES = 10
    SINGLE_REFERENCE_MAX_PIXELS = 4 * 1024 * 1024
    MULTI_REFERENCE_MAX_PIXELS = 1024 * 1024
    REFERENCE_MIN_SIDE = 64
    REFERENCE_MAX_SIDE = 4096

    # Names that identify each checkpoint inside a repository id or a folder name. The base names
    # contain the distilled ones, so they are tested first.
    _IDENTIFYING_NAMES: tuple[tuple[tuple[str, ...], Flux3Checkpoint], ...] = (
        (("flux-3-image-klein-base", "flux3-image-klein-base", "flux3-klein-base"), KLEIN_BASE),
        (("flux-3-image-klein", "flux3-image-klein", "flux3-klein"), KLEIN),
    )

    @staticmethod
    def checkpoint_for(model_name: str) -> Flux3Checkpoint | None:
        name = Flux3Defaults._identifying_name(model_name)
        if not name:
            return None
        for names, checkpoint in Flux3Defaults._IDENTIFYING_NAMES:
            if any(candidate in name for candidate in names):
                return checkpoint
        return None

    @staticmethod
    def _identifying_name(model_name: str) -> str:
        # A repository id is named by its last segment, a folder by its own name, and a Hugging Face
        # cache path by its `models--org--name` folder; a parent directory never names the model.
        path = str(model_name or "").strip().lower().replace("\\", "/")
        parts = [part for part in path.split("/") if part]
        for part in parts:
            if part.startswith("models--"):
                return part
        return parts[-1] if parts else ""
