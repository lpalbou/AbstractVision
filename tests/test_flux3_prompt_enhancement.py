"""Prompt enhancement: the FLUX.3 caption profile, applied by the AbstractCore plugin facade through
the host's text service once the bound backend has checked the request and before it is activated, or
refused with field `enhance_prompt`; every backend refuses a request that still asks for it."""

import hashlib
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from abstractvision.backends.base_backend import VisionBackend  # noqa: E402
from abstractvision.errors import CapabilityNotSupportedError  # noqa: E402
from abstractvision.prompt_enhancement import PromptEnhancementProfile, PromptEnhancer  # noqa: E402
from abstractvision.types import GeneratedAsset, ImageEditRequest, ImageGenerationRequest  # noqa: E402
from abstractvision.vision_manager import VisionManager  # noqa: E402

FLUX3 = "black-forest-labs/flux-3-image-klein"
FLUX3_BASE = "black-forest-labs/flux-3-image-klein-base"
FLUX2 = "black-forest-labs/FLUX.2-klein-4B"
PNG = b"\x89PNG\r\n\x1a\n" + (b"\x00" * 16)
PROFILE_ASSET = REPO_ROOT / "src" / "abstractvision" / "assets" / "prompt_enhancement_profiles.json"
# sha256 of the "t2i" text of black-forest-labs/flux-3-image-klein-pup system_prompts.json (UTF-8).
FLUX3_T2I_SYSTEM_PROMPT_SHA256 = "8b235a421bce2213d11ada01f5a1244443dd72303ffbb4cc9e5a0d8b0de5ab6f"


class _CoreTextResult:
    """The shape AbstractCore's host text service returns: the text in `content`."""

    def __init__(self, content, model="host-llm"):
        self.content = content
        self.model = model


class _TextService:
    def __init__(self, events, caption="  A full scene caption.\n"):
        self.events = events
        self.caption = caption
        self.calls = []

    def generate_text(self, prompt="", **kwargs):
        self.events.append("text")
        self.calls.append({"prompt": prompt, **kwargs})
        return _CoreTextResult(self.caption)


class _HostContext:
    def __init__(self, text):
        self.text = text


class _Owner:
    def __init__(self, text_service=None):
        self.config = {}
        if text_service is not None:
            self.capability_host_context = _HostContext(text_service)


class _Backend:
    holds = False

    def __init__(self, events):
        self.events = events
        self.requests = []

    def has_loaded_model(self):
        return self.holds

    def generate_image(self, request):
        self.holds = True
        self.events.append("generate")
        self.requests.append(request)
        return GeneratedAsset(media_type="image", data=PNG, mime_type="image/png", metadata={})

    def edit_image(self, request):
        self.events.append("edit")
        self.requests.append(request)
        return GeneratedAsset(media_type="image", data=PNG, mime_type="image/png", metadata={})

    def upscale_image(self, request):
        self.events.append("upscale")
        self.requests.append(request)
        return GeneratedAsset(media_type="image", data=PNG, mime_type="image/png", metadata={})

    def generate_video(self, request):
        self.events.append("video")
        self.requests.append(request)
        return GeneratedAsset(media_type="video", data=b"v", mime_type="video/mp4", metadata={})

    def image_to_video(self, request):
        self.events.append("video")
        self.requests.append(request)
        return GeneratedAsset(media_type="video", data=b"v", mime_type="video/mp4", metadata={})


class _CheckingBackend(VisionBackend):
    """A backend whose image entry points resolve their request options, as every backend's do."""

    def __init__(self, events=None):
        self.events = events if events is not None else []
        self.requests = []

    def _run(self, request, task):
        request, _mode = self.resolve_memory_request(request, task=task)
        self.events.append(task)
        self.requests.append(request)
        return GeneratedAsset(media_type="image", data=PNG, mime_type="image/png", metadata={})

    def generate_image(self, request):
        return self._run(request, "text_to_image")

    def edit_image(self, request):
        return self._run(request, "image_to_image")

    def generate_angles(self, request):
        raise NotImplementedError

    def generate_video(self, request):
        raise NotImplementedError

    def image_to_video(self, request):
        raise NotImplementedError


class _Store:
    def __init__(self):
        self.tags = []

    def store(
        self,
        content,
        *,
        content_type="application/octet-stream",
        run_id=None,
        tags=None,
        artifact_id=None,
    ):
        self.tags.append(dict(tags or {}))
        return {"artifact_id": f"img-{len(self.tags)}"}


class TestPromptEnhancementProfile(unittest.TestCase):
    def test_flux3_profile_carries_the_published_system_prompt_and_decoding(self):
        profile = PromptEnhancer.profile_for(FLUX3)

        self.assertIsInstance(profile, PromptEnhancementProfile)
        self.assertEqual(
            hashlib.sha256(profile.system_prompt.encode("utf-8")).hexdigest(),
            FLUX3_T2I_SYSTEM_PROMPT_SHA256,
        )
        self.assertTrue(
            profile.system_prompt.startswith(
                "You are the prompt upsampler of a text-to-image model."
            )
        )
        self.assertEqual(profile.max_output_tokens, 3584)
        self.assertEqual(profile.temperature, 0.0)
        self.assertFalse(profile.thinking)

    def test_the_packaged_asset_names_its_source_and_licence(self):
        data = json.loads(PROFILE_ASSET.read_text(encoding="utf-8"))

        self.assertEqual(
            data["source"],
            'black-forest-labs/flux-3-image-klein-pup system_prompts.json, entry "t2i"',
        )
        self.assertEqual(data["license"], "Apache-2.0")

    def test_both_flux3_checkpoints_share_the_profile_whatever_the_case_of_the_id(self):
        self.assertIs(PromptEnhancer.profile_for(FLUX3_BASE), PromptEnhancer.profile_for(FLUX3))
        self.assertIsNotNone(PromptEnhancer.profile_for(FLUX3.upper()))
        self.assertEqual(PromptEnhancer.profile().models, (FLUX3, FLUX3_BASE))

    def test_a_name_that_holds_a_flux3_checkpoint_finds_the_profile(self):
        for model in (
            "flux3-image-klein",
            "flux3-klein",
            "flux3-klein-base",
            "flux-3-image-klein",
            "unsloth/flux-3-image-klein",
            "/models/flux-3-image-klein",
            "C:\\models\\flux-3-image-klein-base",
            "AbstractFramework/flux-3-image-klein-8bit",
            "/Users/someone/.cache/huggingface/hub/models--black-forest-labs--flux-3-image-klein/snapshots/0a1b",
        ):
            with self.subTest(model=model):
                self.assertIs(PromptEnhancer.profile_for(model), PromptEnhancer.profile())

    def test_other_models_and_empty_ids_have_no_profile(self):
        self.assertIsNone(PromptEnhancer.profile_for(FLUX2))
        self.assertIsNone(PromptEnhancer.profile_for("/models/flux-3-image-klein/sdxl"))
        self.assertIsNone(PromptEnhancer.profile_for(None))
        self.assertIsNone(PromptEnhancer.profile_for(""))

    def test_an_id_the_catalog_maps_to_a_profiled_model_finds_its_profile(self):
        class _Registry:
            def get(self, model_id):
                self.asked = model_id
                return SimpleNamespace(model_id=FLUX3)

        with patch("abstractvision.prompt_enhancement.VisionModelCapabilitiesRegistry", _Registry):
            profile = PromptEnhancer.profile_for("flux3-image-klein")

        self.assertIs(profile, PromptEnhancer.profile())

    def test_the_switch_reads_booleans_and_true_false_words_and_refuses_anything_else(self):
        for value in (True, "true", "1", "Yes", " on "):
            with self.subTest(value=value):
                self.assertTrue(PromptEnhancer.requested(value))
        for value in (None, False, "", "false", "0", "no", "OFF"):
            with self.subTest(value=value):
                self.assertFalse(PromptEnhancer.requested(value))
        with self.assertRaises(CapabilityNotSupportedError) as ctx:
            PromptEnhancer.requested("sometimes")
        self.assertEqual(ctx.exception.field, "enhance_prompt")


class TestPromptEnhancerCall(unittest.TestCase):
    def test_enhance_calls_generate_text_with_the_profile_and_returns_the_stripped_caption(self):
        events = []
        service = _TextService(events)
        profile = PromptEnhancer.profile_for(FLUX3)

        caption = PromptEnhancer.enhance("a cat on a sofa", profile=profile, text_service=service)

        self.assertEqual(caption, "A full scene caption.")
        self.assertEqual(
            service.calls,
            [
                {
                    "prompt": "a cat on a sofa",
                    "system_prompt": profile.system_prompt,
                    "max_output_tokens": 3584,
                    "temperature": 0.0,
                    "thinking": False,
                    "purpose": "abstractvision.prompt_enhancement",
                }
            ],
        )

    def test_a_plain_string_result_is_taken_as_the_caption(self):
        class _StringService:
            def generate_text(self, prompt="", **kwargs):
                return " caption text "

        profile = PromptEnhancer.profile_for(FLUX3)
        self.assertEqual(
            PromptEnhancer.enhance("x", profile=profile, text_service=_StringService()),
            "caption text",
        )

    def test_an_empty_caption_is_refused_on_enhance_prompt(self):
        profile = PromptEnhancer.profile_for(FLUX3)
        for caption in ("", "   \n", None):
            with self.subTest(caption=caption):
                with self.assertRaises(CapabilityNotSupportedError) as ctx:
                    PromptEnhancer.enhance(
                        "x", profile=profile, text_service=_TextService([], caption=caption)
                    )
                self.assertEqual(ctx.exception.field, "enhance_prompt")

    def test_a_reasoning_block_left_in_the_answer_is_removed(self):
        profile = PromptEnhancer.profile_for(FLUX3)
        for answer in (
            "<think>plan the scene</think>A fox on snow.",
            "<THINK>\nplan\n</THINK>\n\n  A fox on snow. ",
            "<think>one</think>A fox<think>two</think> on snow.",
        ):
            with self.subTest(answer=answer):
                self.assertEqual(
                    PromptEnhancer.enhance(
                        "a fox", profile=profile, text_service=_TextService([], caption=answer)
                    ),
                    "A fox on snow.",
                )

    def test_an_answer_that_is_only_reasoning_is_the_empty_caption_refusal(self):
        profile = PromptEnhancer.profile_for(FLUX3)
        for answer in ("<think>plan</think>", "<think>  </think>\n ", "<think>never closed, A fox"):
            with self.subTest(answer=answer):
                with self.assertRaises(CapabilityNotSupportedError) as ctx:
                    PromptEnhancer.enhance(
                        "a fox", profile=profile, text_service=_TextService([], caption=answer)
                    )
                self.assertEqual(ctx.exception.field, "enhance_prompt")
                self.assertIn("empty caption", str(ctx.exception))

    def test_a_caption_equal_to_the_request_is_refused_as_no_language_model(self):
        profile = PromptEnhancer.profile_for(FLUX3)
        for caption in ("a cat on a sofa", "  a cat on a sofa \n"):
            with self.subTest(caption=caption):
                with self.assertRaises(CapabilityNotSupportedError) as ctx:
                    PromptEnhancer.enhance(
                        " a cat on a sofa",
                        profile=profile,
                        text_service=_TextService([], caption=caption),
                    )
                self.assertEqual(ctx.exception.field, "enhance_prompt")
                self.assertIn("no language model", str(ctx.exception))


class TestPluginPromptEnhancement(unittest.TestCase):
    def setUp(self):
        from abstractvision.integrations.abstractcore_plugin import _AbstractVisionCapability

        self.events = []
        self.backend = _Backend(self.events)
        self.service = _TextService(self.events)
        self.capability_cls = _AbstractVisionCapability
        env = patch.dict("os.environ", {}, clear=True)
        env.start()
        self.addCleanup(env.stop)

    def _capability(self, owner):
        cap = self.capability_cls(owner)
        original_activate = cap._activate_request_backend

        def _activate(binding):
            self.events.append("activate")
            return original_activate(binding)

        cap._activate_request_backend = _activate
        cap._make_diffusers_backend = lambda **kwargs: self.backend
        return cap

    def test_t2i_generates_from_the_caption_and_records_the_typed_prompt(self):
        cap = self._capability(_Owner(self.service))
        store = _Store()

        out = cap.t2i(
            "a cat on a sofa",
            provider="diffusers",
            model=FLUX3,
            enhance_prompt=True,
            artifact_store=store,
            tags={"node_id": "n1"},
            steps=4,
        )

        self.assertEqual(out["$artifact"], "img-1")
        self.assertEqual(self.events, ["text", "activate", "generate"])
        request = self.backend.requests[0]
        self.assertEqual(request.prompt, "A full scene caption.")
        self.assertNotIn("enhance_prompt", request.extra or {})
        self.assertEqual(store.tags[0]["original_prompt"], "a cat on a sofa")
        self.assertEqual(store.tags[0]["enhance_prompt"], "true")
        self.assertEqual(store.tags[0]["node_id"], "n1")
        self.assertEqual(self.service.calls[0]["prompt"], "a cat on a sofa")
        self.assertEqual(self.service.calls[0]["max_output_tokens"], 3584)

    def test_t2i_reads_the_switch_from_extra_and_keeps_the_other_extra_options(self):
        cap = self._capability(_Owner(self.service))

        out = cap.t2i(
            "a cat on a sofa",
            model=f"diffusers/{FLUX3}",
            extra={"enhance_prompt": True, "vae_tiling": True},
        )

        self.assertTrue(out.startswith(b"\x89PNG"))
        self.assertEqual(self.events, ["text", "activate", "generate"])
        request = self.backend.requests[0]
        self.assertEqual(request.prompt, "A full scene caption.")
        self.assertEqual(request.extra.get("vae_tiling"), True)
        self.assertNotIn("enhance_prompt", request.extra)

    def test_t2i_batch_writes_one_caption_before_activation_for_every_image(self):
        cap = self._capability(_Owner(self.service))

        outputs = cap.t2i_batch(
            "a cat on a sofa", provider="diffusers", model=FLUX3, count=2, enhance_prompt="true"
        )

        self.assertEqual(len(outputs), 2)
        self.assertEqual(self.events, ["text", "activate", "generate", "generate"])
        self.assertEqual(
            {request.prompt for request in self.backend.requests}, {"A full scene caption."}
        )
        self.assertEqual(len(self.service.calls), 1)

    def test_unset_or_false_uses_the_typed_prompt_and_makes_no_text_call(self):
        for switch in (
            {},
            {"enhance_prompt": False},
            {"extra": {"enhance_prompt": False}},
            {"enhance_prompt": "off"},
        ):
            with self.subTest(switch=switch):
                self.events.clear()
                self.backend.requests.clear()
                cap = self._capability(_Owner(self.service))

                cap.t2i("a cat on a sofa", provider="diffusers", model=FLUX3, **switch)

                self.assertEqual(self.events, ["activate", "generate"])
                request = self.backend.requests[0]
                self.assertEqual(request.prompt, "a cat on a sofa")
                self.assertNotIn("enhance_prompt", request.extra or {})
        self.assertEqual(self.service.calls, [])

    def test_a_model_without_a_profile_is_refused_before_any_text_call_or_activation(self):
        cap = self._capability(_Owner(self.service))

        with self.assertRaises(CapabilityNotSupportedError) as ctx:
            cap.t2i("a cat", provider="diffusers", model=FLUX2, enhance_prompt=True)

        self.assertEqual(ctx.exception.field, "enhance_prompt")
        self.assertIn(FLUX3, str(ctx.exception))
        self.assertEqual(self.events, [])

    def test_an_owner_without_a_host_text_service_is_refused(self):
        cap = self._capability(_Owner())

        with self.assertRaises(CapabilityNotSupportedError) as ctx:
            cap.t2i_batch("a cat", provider="diffusers", model=FLUX3, enhance_prompt=True)

        self.assertEqual(ctx.exception.field, "enhance_prompt")
        self.assertIn("text service", str(ctx.exception))
        self.assertEqual(self.events, [])

    def test_an_empty_caption_is_refused_before_activation(self):
        self.service.caption = "  "
        cap = self._capability(_Owner(self.service))

        with self.assertRaises(CapabilityNotSupportedError) as ctx:
            cap.t2i("a cat", provider="diffusers", model=FLUX3, enhance_prompt=True)

        self.assertEqual(ctx.exception.field, "enhance_prompt")
        self.assertEqual(self.events, ["text"])

    def test_a_host_that_echoes_the_prompt_is_refused_before_activation(self):
        self.service.caption = "a cat"
        cap = self._capability(_Owner(self.service))

        with self.assertRaises(CapabilityNotSupportedError) as ctx:
            cap.t2i("a cat", provider="diffusers", model=FLUX3, enhance_prompt=True)

        self.assertEqual(ctx.exception.field, "enhance_prompt")
        self.assertIn("no language model", str(ctx.exception))
        self.assertEqual(self.events, ["text"])

    def test_a_backend_that_checks_its_request_runs_the_caption_from_the_facade(self):
        backend = _CheckingBackend(self.events)
        cap = self._capability(_Owner(self.service))
        cap._make_diffusers_backend = lambda **kwargs: backend

        cap.t2i(
            "a cat on a sofa", provider="diffusers", model=FLUX3, extra={"enhance_prompt": True}
        )
        cap.i2i("make it night", image=PNG, provider="diffusers", model=FLUX3, enhance_prompt=False)

        self.assertEqual(
            self.events, ["text", "activate", "text_to_image", "activate", "image_to_image"]
        )
        self.assertEqual(backend.requests[0].prompt, "A full scene caption.")
        for request in backend.requests:
            self.assertNotIn("enhance_prompt", request.extra or {})

    def test_image_to_image_refuses_the_switch_because_the_caption_must_see_the_images(self):
        cap = self._capability(_Owner(self.service))
        for method, extra in (("i2i", {}), ("i2i_batch", {"count": 1})):
            for switch in ({"enhance_prompt": True}, {"extra": {"enhance_prompt": True}}):
                with self.subTest(method=method, switch=switch):
                    with self.assertRaises(CapabilityNotSupportedError) as ctx:
                        getattr(cap, method)(
                            "make it night",
                            image=PNG,
                            provider="diffusers",
                            model=FLUX3,
                            **switch,
                            **extra,
                        )
                    self.assertEqual(ctx.exception.field, "enhance_prompt")
                    self.assertIn("text only", str(ctx.exception))
        self.assertEqual(self.events, [])
        self.assertEqual(self.service.calls, [])

    def test_image_to_image_drops_a_false_switch_instead_of_passing_it_to_the_backend(self):
        cap = self._capability(_Owner(self.service))

        cap.i2i("make it night", image=PNG, provider="diffusers", model=FLUX3, enhance_prompt=False)

        self.assertEqual(self.events, ["activate", "edit"])
        self.assertNotIn("enhance_prompt", self.backend.requests[0].extra or {})

    def test_a_value_that_is_not_a_boolean_is_refused(self):
        cap = self._capability(_Owner(self.service))

        with self.assertRaises(CapabilityNotSupportedError) as ctx:
            cap.t2i("a cat", provider="diffusers", model=FLUX3, enhance_prompt="sometimes")

        self.assertEqual(ctx.exception.field, "enhance_prompt")
        self.assertEqual(self.events, [])

    def test_a_configured_text_service_takes_precedence_over_the_hosts_own(self):
        configured = _TextService(self.events, caption="A caption from the configured service.")
        owner = _Owner(self.service)
        owner.config = {"vision_host_text_service": configured}
        cap = self._capability(owner)

        cap.t2i("a cat", provider="diffusers", model=FLUX3, enhance_prompt=True)

        self.assertEqual(self.backend.requests[0].prompt, "A caption from the configured service.")
        self.assertEqual(self.service.calls, [])
        self.assertEqual(len(configured.calls), 1)

    def test_only_the_hosts_text_service_and_the_config_key_are_read(self):
        class _ServiceLookupContext:
            def __init__(self, text):
                self._text = text

            def service(self, name):
                return self._text

        class _LookupOwner:
            config = {}

            def __init__(self, text):
                self.capability_host_context = _ServiceLookupContext(text)

        class _OtherConfigKeyOwner:
            def __init__(self, text):
                self.config = {"host_text_service": text}
                self.text_generation_service = text

        for owner in (_LookupOwner(self.service), _OtherConfigKeyOwner(self.service)):
            with self.subTest(owner=type(owner).__name__):
                cap = self._capability(owner)
                with self.assertRaises(CapabilityNotSupportedError) as ctx:
                    cap.t2i("a cat", provider="diffusers", model=FLUX3, enhance_prompt=True)
                self.assertEqual(ctx.exception.field, "enhance_prompt")
                self.assertIn("text service", str(ctx.exception))
        self.assertEqual(self.events, [])

    def test_a_request_the_backend_refuses_costs_no_text_call(self):
        class _RefusingBackend(_Backend):
            def normalize_image_generation_request(self, request):
                self.events.append("normalize")
                raise CapabilityNotSupportedError(
                    "takes no guidance_scale", field="guidance_scale", supported=()
                )

        backend = _RefusingBackend(self.events)
        cap = self._capability(_Owner(self.service))
        cap._make_diffusers_backend = lambda **kwargs: backend

        for method, extra in (("t2i", {}), ("t2i_batch", {"count": 2})):
            with self.subTest(method=method):
                self.events.clear()
                with self.assertRaises(CapabilityNotSupportedError) as ctx:
                    getattr(cap, method)(
                        "a cat",
                        provider="diffusers",
                        model=FLUX3,
                        enhance_prompt=True,
                        guidance_scale=4.0,
                        **extra,
                    )
                self.assertEqual(ctx.exception.field, "guidance_scale")
                self.assertEqual(self.events, ["normalize"])
        self.assertEqual(self.service.calls, [])

    def test_the_request_is_checked_with_the_typed_prompt_then_run_with_the_caption(self):
        class _NormalizingBackend(_Backend):
            def normalize_image_generation_request(self, request):
                self.events.append(f"normalize:{request.prompt}")
                return request

        backend = _NormalizingBackend(self.events)
        cap = self._capability(_Owner(self.service))
        cap._make_diffusers_backend = lambda **kwargs: backend

        cap.t2i("a cat", provider="diffusers", model=FLUX3, enhance_prompt=True, steps=4)

        self.assertEqual(
            self.events,
            [
                "normalize:a cat",
                "text",
                "activate",
                "normalize:A full scene caption.",
                "generate",
            ],
        )

    def test_a_flux3_mirror_folder_alias_or_package_name_gets_the_caption_profile(self):
        cap = self._capability(_Owner(self.service))
        for model in (
            "flux3-klein",
            "flux-3-image-klein",
            "unsloth/flux-3-image-klein",
            "/models/flux-3-image-klein",
            "AbstractFramework/flux-3-image-klein-8bit",
            "AbstractFramework/flux-3-image-klein-base-4bit",
        ):
            with self.subTest(model=model):
                self.events.clear()
                cap.t2i("a cat", provider="diffusers", model=model, enhance_prompt=True)
                self.assertEqual(self.events, ["text", "activate", "generate"])


class TestEveryFacadeMethodReadsTheSwitchOnce(unittest.TestCase):
    """`enhance_prompt` never reaches a backend: true is refused on a method that writes no caption, and
    false is dropped."""

    def setUp(self):
        from abstractvision.integrations.abstractcore_plugin import _AbstractVisionCapability

        env = patch.dict("os.environ", {}, clear=True)
        env.start()
        self.addCleanup(env.stop)
        self.events = []
        self.backend = _Backend(self.events)
        self.cap = _AbstractVisionCapability(_Owner(_TextService(self.events)))
        self.cap._make_diffusers_backend = lambda **kwargs: self.backend

    def _calls(self):
        common = {"provider": "diffusers", "model": "Wan-AI/Wan2.2-TI2V-5B-Diffusers"}
        return (
            ("t2v", ("a fox",), common),
            ("t2v_batch", ("a fox",), dict(common, count=1)),
            ("i2v", (PNG,), common),
            ("i2v_batch", (PNG,), dict(common, count=1)),
            ("upscale_image", (PNG,), common),
            ("image_upscale", (PNG,), common),
        )

    def test_true_is_refused_before_anything_is_activated(self):
        for method, args, kwargs in self._calls():
            for switch in ({"enhance_prompt": True}, {"extra": {"enhance_prompt": "yes"}}):
                with self.subTest(method=method, switch=switch):
                    with self.assertRaises(CapabilityNotSupportedError) as ctx:
                        getattr(self.cap, method)(*args, **kwargs, **switch)
                    self.assertEqual(ctx.exception.field, "enhance_prompt")
                    self.assertEqual(ctx.exception.supported, (False,))
        self.assertEqual(self.events, [])

    def test_false_never_travels_on_to_the_backend(self):
        for method, args, kwargs in self._calls():
            for switch in ({"enhance_prompt": False}, {"extra": {"enhance_prompt": "off"}}):
                with self.subTest(method=method, switch=switch):
                    self.backend.requests.clear()
                    getattr(self.cap, method)(*args, **kwargs, **switch)
                    (request,) = self.backend.requests
                    self.assertNotIn("enhance_prompt", request.extra or {})


class TestBackendsRefuseTheSwitch(unittest.TestCase):
    def _requests(self, extra):
        return (
            ("generate_image", ImageGenerationRequest(prompt="a cat", extra=extra)),
            ("edit_image", ImageEditRequest(prompt="make it night", image=PNG, extra=extra)),
        )

    def test_a_true_switch_that_reaches_a_backend_is_refused_for_both_image_tasks(self):
        for value in (True, "true", 1):
            for method, request in self._requests({"enhance_prompt": value, "seed_hint": 3}):
                with self.subTest(value=value, method=method):
                    backend = _CheckingBackend()

                    with self.assertRaises(CapabilityNotSupportedError) as ctx:
                        getattr(backend, method)(request)

                    self.assertEqual(ctx.exception.field, "enhance_prompt")
                    self.assertEqual(ctx.exception.supported, (False,))
                    self.assertIn("no caption writer", str(ctx.exception))
                    self.assertIn("AbstractCore plugin facade", str(ctx.exception))
                    self.assertEqual(backend.requests, [])

    def test_a_false_or_absent_switch_changes_nothing(self):
        for extra in (
            {},
            {"enhance_prompt": False},
            {"enhance_prompt": "false"},
            {"enhance_prompt": None},
        ):
            for method, request in self._requests(dict(extra, seed_hint=3)):
                with self.subTest(extra=extra, method=method):
                    backend = _CheckingBackend()

                    getattr(backend, method)(request)

                    self.assertEqual(backend.requests[0].extra, dict(extra, seed_hint=3))

    def test_the_vision_manager_path_reaches_the_same_refusal(self):
        backend = _CheckingBackend()
        manager = VisionManager(backend=backend)

        with self.assertRaises(CapabilityNotSupportedError) as ctx:
            manager.generate_image("a cat", extra={"enhance_prompt": True})

        self.assertEqual(ctx.exception.field, "enhance_prompt")
        self.assertEqual(backend.requests, [])


if __name__ == "__main__":
    unittest.main()
