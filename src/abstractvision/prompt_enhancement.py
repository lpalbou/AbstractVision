from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from .backends.flux3_defaults import Flux3Defaults
from .capability_assets import load_json_asset
from .errors import CapabilityNotSupportedError, UnknownModelError
from .model_capabilities import VisionModelCapabilitiesRegistry

ENHANCE_PROMPT_FIELD = "enhance_prompt"
PROMPT_ENHANCEMENT_PURPOSE = "abstractvision.prompt_enhancement"
# A reasoning block a text model left in its answer; one never closed runs to the end of the answer.
_THINKING_BLOCK = re.compile(r"<think>.*?(?:</think>|$)", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class PromptEnhancementProfile:
    """The models whose text-to-image prompts a language model expands into full captions, and how."""

    models: tuple[str, ...]
    system_prompt: str
    max_output_tokens: int
    temperature: float
    thinking: bool


class PromptEnhancer:
    """Rewrites a typed prompt into a full caption through any service with a `generate_text` method."""

    ASSET_PATH = "assets/prompt_enhancement_profiles.json"

    @staticmethod
    def requested(value: Any) -> bool:
        """The `enhance_prompt` switch: a bool, or a true/false word as a form field carries it."""
        if value is None or isinstance(value, bool):
            return bool(value)
        text = str(value).strip().lower()
        if text in {"1", "true", "yes", "on"}:
            return True
        if text in {"", "0", "false", "no", "off"}:
            return False
        raise CapabilityNotSupportedError(
            f"enhance_prompt takes true or false, not {value!r}.",
            field=ENHANCE_PROMPT_FIELD,
            supported=(True, False),
        )

    @staticmethod
    @lru_cache(maxsize=1)
    def profile() -> PromptEnhancementProfile:
        data = load_json_asset(
            package="abstractvision",
            default_asset_path=PromptEnhancer.ASSET_PATH,
            label="Prompt enhancement profile",
        )
        return PromptEnhancementProfile(
            models=tuple(str(model) for model in data["models"]),
            system_prompt=str(data["system_prompt"]),
            max_output_tokens=int(data["max_output_tokens"]),
            temperature=float(data["temperature"]),
            thinking=bool(data["thinking"]),
        )

    @staticmethod
    def profile_for(model_id: str | None) -> PromptEnhancementProfile | None:
        requested = str(model_id or "").strip()
        if not requested:
            return None
        names = {requested}
        # The catalog maps keys, repositories and package aliases to the model they belong to.
        try:
            names.add(VisionModelCapabilitiesRegistry().get(requested).model_id)
        except UnknownModelError:
            pass
        # A FLUX.3 mirror, local folder, alias or prepared package is named by the checkpoint it holds.
        checkpoint = Flux3Defaults.checkpoint_for(requested)
        if checkpoint is not None:
            names.add(checkpoint.repo_id)
        profile = PromptEnhancer.profile()
        covered = {model.lower() for model in profile.models}
        return profile if {name.lower() for name in names} & covered else None

    @staticmethod
    def enhance(prompt: str, *, profile: PromptEnhancementProfile, text_service: Any) -> str:
        result = text_service.generate_text(
            str(prompt),
            system_prompt=profile.system_prompt,
            max_output_tokens=profile.max_output_tokens,
            temperature=profile.temperature,
            thinking=profile.thinking,
            purpose=PROMPT_ENHANCEMENT_PURPOSE,
        )
        # The AbstractCore host text service answers with a result whose `content` is the text.
        content = getattr(result, "content", result)
        caption = _THINKING_BLOCK.sub("", content).strip() if isinstance(content, str) else ""
        if not caption:
            raise CapabilityNotSupportedError(
                "enhance_prompt: the host text model returned an empty caption. Check the text model "
                "configured for this AbstractCore instance, or send the prompt without enhance_prompt.",
                field=ENHANCE_PROMPT_FIELD,
                supported=(False,),
            )
        if caption == str(prompt).strip():
            raise CapabilityNotSupportedError(
                "enhance_prompt: the host returned the prompt unchanged, so it has no language model "
                "behind this call. Call t2i through an AbstractCore instance created with a text model, "
                "or send the prompt without enhance_prompt, written in full.",
                field=ENHANCE_PROMPT_FIELD,
                supported=(False,),
            )
        return caption
