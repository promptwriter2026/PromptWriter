import inspect
import json
import re
import sqlite3
import tempfile
import threading
import time
import tkinter
import unittest
import warnings
import zipfile
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import requests
import customtkinter as ctk
from tkinterdnd2 import DND_FILES

from promptwriter.config import LOCAL_ENGINE, MODEL_PLACEHOLDER
from promptwriter.services import (
    llm_client,
    lm_studio_api,
    model_catalog,
    vram_cleanup_api,
    vram_monitor,
)
from promptwriter.storage import (
    app_files,
    backup_restore,
    config_store,
    history_db,
    personal_data_reset,
    profile_store,
)
from promptwriter.services.prompt_builder import (
    VISION_DEFAULT_USER_PROMPT,
    assemble_image_request,
    assemble_text_request,
)
from promptwriter.ui import (
    app as app_module,
    generator_tab,
    help_tab,
    image_tab,
    lm_studio_panel,
    settings_tab,
    vram_ui,
)
from promptwriter.ui.generation_cancel import (
    GenerationCancelMixin,
    LocalGenerationCoordinator,
    get_local_generation_coordinator,
    schedule_ui_callback,
)
from promptwriter.ui.generator_tab import GeneratorTabMixin
from promptwriter.ui.image_tab import ImagePromptTabMixin
from promptwriter.ui.lm_studio_panel import (
    LMStudioMixin,
    UNLOAD_BLOCKED_BY_GENERATION_STATUS,
    describe_lm_studio_error,
    lm_studio_endpoint,
)
from promptwriter.ui.model_selector import (
    ModelSelectorMixin,
    build_selection_payload,
    resolve_saved_engine_models,
)
from promptwriter.ui.settings_tab import (
    PROMPT_NAME_ERROR,
    SettingsTabMixin,
    collect_selected_backup_categories,
    is_valid_lm_studio_url,
    is_valid_prompt_name,
    restore_category_states,
)
from promptwriter.ui.help_tab import (
    HELP_GUIDE_TAB,
    HELP_LICENSE_TAB,
    HELP_LINKS,
    KOFI_URL,
    LICENSE_ENTRIES,
    HelpTabMixin,
)
from promptwriter.ui.tooltip import ToolTip, clamp_tooltip_position
from promptwriter.ui.vram_ui import VRAMMixin
from promptwriter.utils.text import strip_think_tags


class FakeResponse:
    def __init__(self, payload, status_code=200, headers=None):
        self._payload = payload
        self.status_code = status_code
        self.headers = headers or {}
        self.content = json.dumps(payload).encode("utf-8") if payload is not None else b""

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.exceptions.HTTPError(response=self)


def chat_response(content, reasoning_content=None):
    message = {"role": "assistant", "content": content}
    if reasoning_content is not None:
        message["reasoning_content"] = reasoning_content
    return FakeResponse({"choices": [{"message": message}]})


class PromptAssemblyTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.prompt_path = Path(self.temp_dir.name) / "Model.txt"
        self.prompt_path.write_text("SYSTEM RULES", encoding="utf-8")

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_text_assembly_separates_system_and_user(self):
        parts = assemble_text_request(
            self.prompt_path, "None", [], "50mm lens", "a cat in space"
        )
        self.assertIn("SYSTEM RULES", parts["system"])
        self.assertIn("50mm lens", parts["system"])
        self.assertNotIn("a cat in space", parts["system"])
        self.assertEqual(parts["user"], "User's rough idea:\na cat in space")

    def test_vision_assembly_separates_system_and_user(self):
        parts = assemble_image_request(self.prompt_path, "None", [], "make it cinematic")
        self.assertEqual(parts["system"], "SYSTEM RULES")
        self.assertEqual(
            parts["user"],
            f"{VISION_DEFAULT_USER_PROMPT}\n\n"
            "Additional context and instructions:\nmake it cinematic",
        )

    def test_vision_assembly_trims_context_before_appending(self):
        parts = assemble_image_request(
            self.prompt_path, "None", [], "  make it cinematic \n"
        )
        self.assertEqual(
            parts["user"],
            f"{VISION_DEFAULT_USER_PROMPT}\n\n"
            "Additional context and instructions:\nmake it cinematic",
        )

    def test_vision_assembly_defaults_user_prompt_when_context_empty(self):
        parts = assemble_image_request(self.prompt_path, "None", [], "")
        self.assertEqual(parts["user"], VISION_DEFAULT_USER_PROMPT)

    def test_vision_assembly_treats_whitespace_context_as_empty(self):
        parts = assemble_image_request(self.prompt_path, "None", [], "  \n\t ")
        self.assertEqual(parts["user"], VISION_DEFAULT_USER_PROMPT)

    def test_vision_assembly_treats_none_context_as_empty(self):
        parts = assemble_image_request(self.prompt_path, "None", [], None)
        self.assertEqual(parts["user"], VISION_DEFAULT_USER_PROMPT)


class PayloadTests(unittest.TestCase):
    def _capture(self, engine, response, **kwargs):
        with patch.object(
            llm_client.requests, "post", return_value=response
        ) as post:
            result = llm_client.request_generated_prompt(
                engine, "key", "model", **kwargs
            )
        return result, post

    def test_local_text_payload_uses_system_and_user_roles(self):
        _, post = self._capture(
            LOCAL_ENGINE,
            chat_response("a prompt"),
            request_text={"system": "SYS", "user": "USER"},
            temperature=0.9,
            base_url="http://127.0.0.1:1234",
        )
        payload = post.call_args.kwargs["json"]
        self.assertEqual(
            payload["messages"],
            [
                {"role": "system", "content": "SYS"},
                {"role": "user", "content": "USER"},
            ],
        )
        self.assertNotIn("cache_prompt", payload)
        self.assertEqual(payload["max_tokens"], 2048)
        self.assertEqual(payload["top_p"], 0.95)
        self.assertNotIn("min_p", payload)
        self.assertNotIn("repeat_penalty", payload)
        self.assertEqual(
            post.call_args.args[0], "http://127.0.0.1:1234/v1/chat/completions"
        )

    def test_local_vision_payload_keeps_image_in_user_message(self):
        _, post = self._capture(
            LOCAL_ENGINE,
            chat_response("a prompt"),
            request_text={"system": "SYS", "user": "Describe this"},
            image_base64="abc123",
            base_url="http://127.0.0.1:1234",
        )
        messages = post.call_args.kwargs["json"]["messages"]
        self.assertEqual(messages[0], {"role": "system", "content": "SYS"})
        self.assertEqual(messages[1]["role"], "user")
        content = messages[1]["content"]
        self.assertEqual(content[0], {"type": "text", "text": "Describe this"})
        self.assertEqual(
            content[1],
            {
                "type": "image_url",
                "image_url": {"url": "data:image/jpeg;base64,abc123"},
            },
        )
        self.assertEqual(post.call_args.kwargs["json"]["top_p"], 0.2)
        self.assertNotIn("reasoning_effort", post.call_args.kwargs["json"])

    def test_groq_never_receives_local_only_fields(self):
        _, post = self._capture(
            "Groq",
            chat_response("a prompt"),
            request_text={"system": "SYS", "user": "USER"},
            min_p=0.05,
            repeat_penalty=1.1,
            disable_thinking=True,
        )
        payload = post.call_args.kwargs["json"]
        self.assertNotIn("cache_prompt", payload)
        self.assertNotIn("min_p", payload)
        self.assertNotIn("repeat_penalty", payload)
        self.assertNotIn("reasoning_effort", payload)
        self.assertEqual(payload["messages"][1]["content"], "USER")
        self.assertEqual(payload["max_tokens"], 6500)
        self.assertEqual(payload["top_p"], 0.95)

    def test_presence_penalty_is_sent_to_groq_and_local(self):
        for engine in ("Groq", LOCAL_ENGINE):
            with self.subTest(engine=engine):
                _, post = self._capture(
                    engine,
                    chat_response("a prompt"),
                    request_text={"system": "SYS", "user": "USER"},
                    presence_penalty=1.25,
                    base_url="http://127.0.0.1:1234",
                )
                self.assertEqual(
                    post.call_args.kwargs["json"]["presence_penalty"], 1.25
                )

    def test_presence_penalty_is_omitted_when_inactive_or_out_of_range(self):
        for engine in ("Groq", LOCAL_ENGINE):
            for value in (0.0, -0.5, 2.5):
                with self.subTest(engine=engine, value=value):
                    _, post = self._capture(
                        engine,
                        chat_response("a prompt"),
                        request_text={"system": "SYS", "user": "USER"},
                        presence_penalty=value,
                        base_url="http://127.0.0.1:1234",
                    )
                    self.assertNotIn(
                        "presence_penalty", post.call_args.kwargs["json"]
                    )

    def test_gemini_never_receives_presence_penalty(self):
        response = FakeResponse(
            {"candidates": [{"content": {"parts": [{"text": "a prompt"}]}}]}
        )
        _, post = self._capture(
            "Gemini",
            response,
            request_text={"system": "SYS", "user": "USER"},
            presence_penalty=1.25,
        )
        payload = post.call_args.kwargs["json"]
        self.assertNotIn("presence_penalty", payload)
        self.assertNotIn("presencePenalty", payload["generationConfig"])

    def test_local_only_fields_are_included_when_explicitly_provided(self):
        _, post = self._capture(
            LOCAL_ENGINE,
            chat_response("a prompt"),
            request_text={"system": "SYS", "user": "USER"},
            min_p=0.05,
            repeat_penalty=1.1,
            top_p=0.5,
            max_tokens=512,
            disable_thinking=True,
            base_url="http://127.0.0.1:1234",
        )
        payload = post.call_args.kwargs["json"]
        self.assertNotIn("cache_prompt", payload)
        self.assertEqual(payload["min_p"], 0.05)
        self.assertEqual(payload["repeat_penalty"], 1.1)
        self.assertEqual(payload["top_p"], 0.5)
        self.assertEqual(payload["max_tokens"], 512)
        self.assertEqual(payload["reasoning_effort"], "none")
        self.assertEqual(payload["messages"][1]["content"], "USER")

    def test_local_payload_omits_reasoning_effort_when_thinking_enabled(self):
        _, post = self._capture(
            LOCAL_ENGINE,
            chat_response("a prompt"),
            request_text={"system": "SYS", "user": "USER"},
            disable_thinking=False,
            base_url="http://127.0.0.1:1234",
        )
        payload = post.call_args.kwargs["json"]
        self.assertNotIn("reasoning_effort", payload)
        self.assertEqual(payload["messages"][1]["content"], "USER")

    def test_disable_thinking_sets_reasoning_effort_for_vision(self):
        _, post = self._capture(
            LOCAL_ENGINE,
            chat_response("a prompt"),
            request_text={"system": "SYS", "user": "Describe this"},
            image_base64="abc123",
            disable_thinking=True,
            base_url="http://127.0.0.1:1234",
        )
        payload = post.call_args.kwargs["json"]
        self.assertEqual(payload["reasoning_effort"], "none")
        content = payload["messages"][1]["content"]
        self.assertEqual(content[0], {"type": "text", "text": "Describe this"})
        self.assertEqual(content[1]["type"], "image_url")

    def test_gemini_uses_system_instruction(self):
        response = FakeResponse(
            {
                "candidates": [
                    {"content": {"parts": [{"text": "a prompt"}]}}
                ]
            }
        )
        _, post = self._capture(
            "Gemini",
            response,
            request_text={"system": "SYS", "user": "USER"},
            image_base64="abc123",
            temperature=0.4,
        )
        payload = post.call_args.kwargs["json"]
        self.assertEqual(
            payload["system_instruction"], {"parts": [{"text": "SYS"}]}
        )
        self.assertEqual(payload["contents"][0]["parts"][0], {"text": "USER"})
        self.assertEqual(
            payload["contents"][0]["parts"][1],
            {"inline_data": {"mime_type": "image/jpeg", "data": "abc123"}},
        )
        self.assertEqual(payload["generationConfig"], {"temperature": 0.4})
        self.assertNotIn("messages", payload)

    def test_plain_string_request_text_still_works(self):
        _, post = self._capture(
            LOCAL_ENGINE,
            chat_response("a prompt"),
            request_text="legacy request",
            base_url="http://127.0.0.1:1234",
        )
        messages = post.call_args.kwargs["json"]["messages"]
        self.assertEqual(messages, [{"role": "user", "content": "legacy request"}])


class ReasoningCleanupTests(unittest.TestCase):
    def test_strip_think_tag_variants(self):
        cases = {
            "<think>reasoning</think>final": "final",
            "<THINK>reasoning</THINK>final": "final",
            "<thinking>reasoning</thinking>final": "final",
            "<Thinking>reasoning</Thinking>final": "final",
            "<|think|>reasoning<|/think|>final": "final",
            "<think>a</think> <think>b</think>final": "final",
            "<think>unfinished reasoning": "",
            "final<think>unfinished reasoning": "final",
            "<|think|>unfinished reasoning": "",
            "final prompt": "final prompt",
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(strip_think_tags(raw), expected)

    def test_strip_gemma_channel_thought_blocks(self):
        cases = {
            "<|channel>thought\nreasoning<channel|>final": "final",
            "<|CHANNEL>thought reasoning<CHANNEL|>final": "final",
            "<|channel>thought<channel|>A<|channel>thought\nB<channel|>": "A",
            "final<|channel>thought unclosed": "final",
            "<|channel>thought unclosed": "",
            "final prompt": "final prompt",
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(strip_think_tags(raw), expected)

    def test_client_strips_reasoning_before_returning(self):
        response = chat_response("<think>reasoning</think>final prompt")
        with patch.object(llm_client.requests, "post", return_value=response):
            result = llm_client.request_generated_prompt(
                LOCAL_ENGINE,
                "key",
                "model",
                "USER",
                base_url="http://127.0.0.1:1234",
            )
        self.assertEqual(result, "final prompt")

    def test_unclosed_reasoning_reports_clear_error(self):
        response = chat_response("<think>I am still thinking")
        with patch.object(llm_client.requests, "post", return_value=response):
            with self.assertRaisesRegex(ValueError, "only reasoning text"):
                llm_client.request_generated_prompt(
                    LOCAL_ENGINE,
                    "key",
                    "model",
                    "USER",
                    base_url="http://127.0.0.1:1234",
                )

    def test_empty_content_with_reasoning_content_reports_budget_error(self):
        for content in ("", None, "   "):
            response = chat_response(content, reasoning_content="deep thoughts")
            with self.subTest(content=content):
                with patch.object(
                    llm_client.requests, "post", return_value=response
                ):
                    with self.assertRaisesRegex(
                        ValueError, "Increase max_tokens"
                    ):
                        llm_client.request_generated_prompt(
                            LOCAL_ENGINE,
                            "key",
                            "model",
                            "USER",
                            base_url="http://127.0.0.1:1234",
                        )

    def test_reasoning_content_is_ignored_when_content_present(self):
        response = chat_response(
            "final prompt", reasoning_content="hidden reasoning"
        )
        with patch.object(llm_client.requests, "post", return_value=response):
            result = llm_client.request_generated_prompt(
                LOCAL_ENGINE,
                "key",
                "model",
                "USER",
                base_url="http://127.0.0.1:1234",
            )
        self.assertEqual(result, "final prompt")


class ProviderErrorMessageTests(unittest.TestCase):
    def test_empty_choices_reports_active_engine(self):
        for engine in (LOCAL_ENGINE, "Groq"):
            response = FakeResponse({"choices": []})
            with self.subTest(engine=engine):
                with patch.object(
                    llm_client.requests, "post", return_value=response
                ):
                    with self.assertRaisesRegex(
                        ValueError,
                        re.escape(
                            f"{engine} returned no chat completion choices"
                        ),
                    ):
                        llm_client.request_generated_prompt(
                            engine,
                            "key",
                            "model",
                            "USER",
                            base_url="http://127.0.0.1:1234",
                        )

    def test_numeric_output_is_rejected(self):
        response = chat_response("42")
        with patch.object(llm_client.requests, "post", return_value=response):
            with self.assertRaisesRegex(ValueError, "numeric content"):
                llm_client.request_generated_prompt(
                    LOCAL_ENGINE,
                    "key",
                    "model",
                    "USER",
                    base_url="http://127.0.0.1:1234",
                )


class LmStudioApiTests(unittest.TestCase):
    def test_load_model_posts_native_payload(self):
        with patch.object(
            lm_studio_api.requests, "post", return_value=FakeResponse({"id": "x"})
        ) as post:
            result = lm_studio_api.load_model(
                "model@q4", context_length=8192, base_url="http://host:1234"
            )
        self.assertEqual(result, {"id": "x"})
        self.assertEqual(
            post.call_args.args[0], "http://host:1234/api/v1/models/load"
        )
        self.assertEqual(
            post.call_args.kwargs["json"],
            {"model": "model@q4", "context_length": 8192},
        )

    def test_load_model_omits_context_length_when_not_given(self):
        with patch.object(
            lm_studio_api.requests, "post", return_value=FakeResponse({})
        ) as post:
            lm_studio_api.load_model("model", base_url="http://host:1234")
        self.assertEqual(post.call_args.kwargs["json"], {"model": "model"})

    def test_load_model_requires_model_key(self):
        for model_key in ("", "   ", None):
            with self.subTest(model_key=model_key):
                with self.assertRaises(ValueError):
                    lm_studio_api.load_model(model_key)

    def test_load_model_raises_on_http_error(self):
        with patch.object(
            lm_studio_api.requests,
            "post",
            return_value=FakeResponse({"error": "bad"}, status_code=400),
        ):
            with self.assertRaises(requests.exceptions.HTTPError):
                lm_studio_api.load_model("model", base_url="http://host:1234")


class BaseUrlConfigTests(unittest.TestCase):
    def test_default_base_url(self):
        from promptwriter.storage import config_store

        with patch.object(config_store, "load_config", return_value={}):
            self.assertEqual(
                config_store.get_lm_studio_base_url(), "http://127.0.0.1:1234"
            )

    def test_custom_base_url_is_normalized(self):
        from promptwriter.storage import config_store

        config = {"lm_studio_base_url": " http://192.168.1.5:5555/v1/ "}
        with patch.object(config_store, "load_config", return_value=config):
            self.assertEqual(
                config_store.get_lm_studio_base_url(), "http://192.168.1.5:5555"
            )

    def test_model_catalog_listing_uses_configured_base_url(self):
        response = FakeResponse({"data": [{"id": "local-model"}]})
        with patch.object(model_catalog.requests, "get", return_value=response) as get:
            models, fallback = model_catalog.fetch_provider_models(
                LOCAL_ENGINE, "", base_url="http://host:9999"
            )
        self.assertEqual(models, ["local-model"])
        self.assertIsNone(fallback)
        self.assertEqual(get.call_args.args[0], "http://host:9999/v1/models")


GROQ_MODELS_RESPONSE = {
    "data": [
        {
            "id": "qwen/qwen3.8-27b",
            "input_modalities": ["text", "image"],
            "output_modalities": ["text"],
        },
        {
            "id": "whisper-large-v3",
            "input_modalities": ["audio"],
            "output_modalities": ["transcription"],
        },
        {
            "id": "canopylabs/orpheus-v1-english",
            "input_modalities": ["text"],
            "output_modalities": ["speech"],
        },
        {
            "id": "openai/gpt-oss-20b",
            "input_modalities": ["text"],
            "output_modalities": ["text"],
        },
        {
            "id": "meta-llama/llama-prompt-guard-2-22m",
            "input_modalities": ["text"],
            "output_modalities": ["text"],
        },
        {
            "id": "allam-2-7b",
            "input_modalities": ["text"],
            "output_modalities": ["text"],
        },
        {
            "id": "openai/gpt-oss-safeguard-20b",
            "input_modalities": ["text"],
            "output_modalities": ["text"],
        },
        {
            "id": "openai/gpt-oss-120b",
            "input_modalities": ["text"],
            "output_modalities": ["text"],
        },
    ]
}

EXPECTED_GROQ_MODELS = [
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-20b",
    "allam-2-7b",
    "openai/gpt-oss-120b",
]


class GroqModelFetchTests(unittest.TestCase):
    def test_filter_keeps_chat_and_vision_models(self):
        self.assertEqual(
            model_catalog.filter_groq_models(GROQ_MODELS_RESPONSE["data"]),
            EXPECTED_GROQ_MODELS,
        )

    def test_filter_excludes_non_chat_modalities_without_blacklist_terms(self):
        model_data = [
            {
                "id": "vendor/audio-model",
                "input_modalities": ["audio"],
                "output_modalities": ["transcription"],
            },
            {
                "id": "vendor/speech-model",
                "input_modalities": ["text"],
                "output_modalities": ["speech"],
            },
            {
                "id": "vendor/chat-model",
                "input_modalities": ["text"],
                "output_modalities": ["text"],
            },
        ]
        self.assertEqual(
            model_catalog.filter_groq_models(model_data), ["vendor/chat-model"]
        )

    def test_filter_keeps_models_without_modality_fields_and_dedupes(self):
        model_data = [
            {"id": "legacy-model"},
            {"id": "legacy-model"},
            {"id": "new-model", "input_modalities": ["text"]},
            "not-a-dict",
            {"id": 123},
        ]
        self.assertEqual(
            model_catalog.filter_groq_models(model_data),
            ["legacy-model", "new-model"],
        )

    def test_fetch_provider_models_returns_filtered_groq_models(self):
        response = FakeResponse(GROQ_MODELS_RESPONSE)
        with patch.object(model_catalog.requests, "get", return_value=response) as get:
            models, fallback = model_catalog.fetch_provider_models(
                "Groq", "secret-key"
            )
        self.assertEqual(models, EXPECTED_GROQ_MODELS)
        self.assertIsNone(fallback)
        self.assertEqual(get.call_args.args[0], "https://api.groq.com/openai/v1/models")
        self.assertEqual(
            get.call_args.kwargs["headers"]["Authorization"], "Bearer secret-key"
        )
        self.assertNotIn("secret-key", get.call_args.args[0])

    def test_fetch_provider_models_raises_when_groq_returns_only_non_chat(self):
        response = FakeResponse(
            {
                "data": [
                    {
                        "id": "whisper-large-v3",
                        "input_modalities": ["audio"],
                        "output_modalities": ["transcription"],
                    }
                ]
            }
        )
        with patch.object(model_catalog.requests, "get", return_value=response):
            with self.assertRaisesRegex(
                ValueError, "Groq returned no available models"
            ):
                model_catalog.fetch_provider_models("Groq", "secret-key")


class ProfileStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.path = Path(self.temp_dir.name) / "model_profiles.json"
        self.path.write_text("{}", encoding="utf-8")
        self.path_patch = patch.object(
            profile_store, "MODEL_PROFILES_PATH", self.path
        )
        self.path_patch.start()

    def tearDown(self):
        self.path_patch.stop()
        self.temp_dir.cleanup()

    def test_engine_and_mode_defaults(self):
        gemini_text = profile_store.default_profile("Gemini", "text")
        self.assertEqual(gemini_text["temperature"], 0.7)
        self.assertEqual(gemini_text["top_p"], 0.95)
        self.assertEqual(gemini_text["presence_penalty"], 0.0)
        self.assertIsNone(gemini_text["max_tokens"])
        vision_local = profile_store.default_profile(LOCAL_ENGINE, "vision")
        self.assertEqual(vision_local["temperature"], 0.1)
        self.assertEqual(vision_local["top_p"], 0.2)
        self.assertEqual(vision_local["presence_penalty"], 0.0)
        self.assertEqual(vision_local["max_tokens"], 2048)
        self.assertEqual(
            profile_store.default_profile("Groq", "text")["max_tokens"], 6500
        )
        self.assertFalse(vision_local["disable_thinking"])

    def test_save_get_keeps_mode_and_model_profiles_separate(self):
        saved = profile_store.save_profile(
            "Gemini",
            "gemini-test",
            "text",
            {"temperature": 0.3, "top_p": 0.9, "max_tokens": 1234},
        )
        self.assertEqual(saved["temperature"], 0.3)
        self.assertEqual(saved["top_p"], 0.9)
        self.assertEqual(saved["max_tokens"], 1234)
        self.assertEqual(
            profile_store.get_profile("Gemini", "gemini-test", "text")["temperature"],
            0.3,
        )
        self.assertEqual(
            profile_store.get_saved_profile("Gemini", "gemini-test", "text")[
                "top_p"
            ],
            0.9,
        )
        self.assertIsNone(
            profile_store.get_saved_profile("Gemini", "gemini-test", "vision")
        )

        profile_store.save_profile(
            "Gemini", "gemini-test", "vision", {"temperature": 0.2}
        )
        self.assertEqual(
            profile_store.get_profile("Gemini", "gemini-test", "vision")[
                "temperature"
            ],
            0.2,
        )
        self.assertEqual(
            profile_store.get_profile("Gemini", "gemini-test", "vision")["top_p"],
            0.2,
        )
        entries = profile_store.list_profiles()
        self.assertEqual(len(entries), 2)
        self.assertEqual(
            {entry["mode"] for entry in entries}, {"text", "vision"}
        )

    def test_partial_profile_falls_back_to_defaults(self):
        profile_store.save_profile(
            "Groq", "qwen-test", "text", {"temperature": 0.6}
        )
        profile = profile_store.get_profile("Groq", "qwen-test", "text")
        self.assertEqual(profile["temperature"], 0.6)
        self.assertEqual(profile["top_p"], 0.95)
        self.assertEqual(profile["max_tokens"], 6500)

    def test_profile_temperature_above_one_is_capped(self):
        for temperature in (1.1, 1.5, 2.0):
            with self.subTest(temperature=temperature):
                saved = profile_store.save_profile(
                    "Gemini", "gemini-test", "text", {"temperature": temperature}
                )
                self.assertEqual(saved["temperature"], 1.0)
                self.assertEqual(
                    profile_store.get_profile(
                        "Gemini", "gemini-test", "text"
                    )["temperature"],
                    1.0,
                )
        entries = profile_store.list_profiles()
        self.assertTrue(all(entry["profile"]["temperature"] <= 1.0 for entry in entries))

    def test_presence_penalty_defaults_and_validation(self):
        self.path.write_text(
            json.dumps(
                {"Groq": {"legacy": {"text": {"temperature": 0.4}}}}
            ),
            encoding="utf-8",
        )
        legacy = profile_store.get_profile("Groq", "legacy", "text")
        self.assertEqual(legacy["presence_penalty"], 0.0)

        saved = profile_store.save_profile(
            "Groq", "pp-test", "text", {"presence_penalty": 1.25}
        )
        self.assertEqual(saved["presence_penalty"], 1.25)
        self.assertEqual(
            profile_store.get_profile("Groq", "pp-test", "text")[
                "presence_penalty"
            ],
            1.25,
        )

        for value in (2.5, -0.1):
            with self.subTest(value=value):
                saved = profile_store.save_profile(
                    "Groq", "pp-test", "text", {"presence_penalty": value}
                )
                self.assertEqual(saved["presence_penalty"], 0.0)

    def test_delete_profile_and_list(self):
        profile_store.save_profile(
            LOCAL_ENGINE, "model-a", "text", {"context_length": 8192}
        )
        self.assertEqual(len(profile_store.list_profiles()), 1)
        self.assertTrue(
            profile_store.delete_profile(LOCAL_ENGINE, "model-a", "text")
        )
        self.assertEqual(profile_store.list_profiles(), [])
        self.assertFalse(
            profile_store.delete_profile(LOCAL_ENGINE, "model-a", "text")
        )

    def test_profile_summary(self):
        default = profile_store.default_profile(LOCAL_ENGINE, "text")
        self.assertEqual(
            profile_store.format_profile_summary(
                LOCAL_ENGINE, default, False
            ),
            "Default profile",
        )
        saved = dict(default)
        saved.update(
            {
                "context_length": 8192,
                "max_tokens": 2048,
                "top_p": 0.95,
                "min_p": 0.05,
            }
        )
        summary = profile_store.format_profile_summary(
            LOCAL_ENGINE, saved, True, temperature=0.55
        )
        self.assertIn("Temp:\u00A00.55", summary)
        self.assertIn("Ctx:\u00A08192", summary)
        self.assertIn("Max:\u00A02048", summary)
        self.assertIn("Top-P:\u00A00.95", summary)
        self.assertIn("Min-P:\u00A00.05", summary)
        self.assertTrue(summary.endswith("Think:\u00A0On"))
        first_row, second_row = summary.splitlines()
        self.assertIn("Min-P:", first_row)
        self.assertIn("Ctx:", second_row)
        saved["disable_thinking"] = True
        summary = profile_store.format_profile_summary(
            LOCAL_ENGINE, saved, True, temperature=0.55
        )
        self.assertTrue(summary.endswith("Think:\u00A0Off"))

    def test_presence_penalty_summary_only_when_active_and_supported(self):
        def summary(engine, value):
            profile = profile_store.default_profile(engine, "text")
            profile["presence_penalty"] = value
            return profile_store.format_profile_summary(engine, profile, True)

        groq_row_one, groq_row_two = summary("Groq", 1.25).splitlines()
        self.assertIn("Pres:\u00A01.25", groq_row_two)
        self.assertNotIn("Pres:", groq_row_one)

        local_row_one, local_row_two = summary(LOCAL_ENGINE, 1.25).splitlines()
        self.assertIn("Pres:\u00A01.25", local_row_one)
        self.assertIn("Think:\u00A0On", local_row_two)

        self.assertNotIn("Pres:", summary("Groq", 0.0))
        self.assertNotIn("Pres:", summary("Gemini", 1.25))


class ProfileInjectionTests(unittest.TestCase):
    def _profile(self, engine, mode, **overrides):
        profile = profile_store.default_profile(engine, mode)
        profile.update(overrides)
        return profile

    def test_cache_prompt_is_removed_from_client_signature(self):
        signature = inspect.signature(llm_client.request_generated_prompt)
        self.assertNotIn("cache_prompt", signature.parameters)

    def test_local_profile_injects_all_sampling_fields(self):
        profile = self._profile(
            LOCAL_ENGINE,
            "text",
            temperature=0.8,
            top_p=0.5,
            presence_penalty=1.25,
            min_p=0.05,
            repeat_penalty=1.1,
            max_tokens=1024,
            disable_thinking=True,
        )
        kwargs = profile_store.profile_request_kwargs(LOCAL_ENGINE, profile)
        self.assertEqual(kwargs["presence_penalty"], 1.25)
        with patch.object(
            llm_client.requests, "post", return_value=chat_response("a prompt")
        ) as post:
            llm_client.request_generated_prompt(
                LOCAL_ENGINE,
                "key",
                "local-model",
                "USER",
                base_url="http://127.0.0.1:1234",
                **kwargs,
            )
        payload = post.call_args.kwargs["json"]
        self.assertEqual(payload["temperature"], 0.8)
        self.assertEqual(payload["top_p"], 0.5)
        self.assertEqual(payload["presence_penalty"], 1.25)
        self.assertEqual(payload["min_p"], 0.05)
        self.assertEqual(payload["repeat_penalty"], 1.1)
        self.assertEqual(payload["max_tokens"], 1024)
        self.assertNotIn("cache_prompt", payload)
        self.assertEqual(payload["reasoning_effort"], "none")
        self.assertEqual(payload["messages"][-1]["content"], "USER")

    def test_groq_profile_omits_local_only_fields(self):
        profile = self._profile(
            "Groq",
            "text",
            temperature=0.6,
            top_p=0.7,
            max_tokens=700,
            min_p=0.05,
            repeat_penalty=1.2,
            disable_thinking=True,
        )
        kwargs = profile_store.profile_request_kwargs("Groq", profile)
        self.assertEqual(set(kwargs), {"temperature", "top_p", "max_tokens"})
        with patch.object(
            llm_client.requests, "post", return_value=chat_response("a prompt")
        ) as post:
            llm_client.request_generated_prompt(
                "Groq", "key", "groq-model", "USER", **kwargs
            )
        payload = post.call_args.kwargs["json"]
        self.assertEqual(payload["temperature"], 0.6)
        self.assertEqual(payload["top_p"], 0.7)
        self.assertEqual(payload["max_tokens"], 700)
        self.assertNotIn("min_p", payload)
        self.assertNotIn("repeat_penalty", payload)
        self.assertNotIn("presence_penalty", payload)
        self.assertNotIn("cache_prompt", payload)
        self.assertEqual(payload["messages"][-1]["content"], "USER")

    def test_presence_penalty_kwargs_follow_engine_support(self):
        for engine in ("Groq", LOCAL_ENGINE):
            with self.subTest(engine=engine):
                active = self._profile(
                    engine, "text", presence_penalty=1.25
                )
                self.assertEqual(
                    profile_store.profile_request_kwargs(engine, active)[
                        "presence_penalty"
                    ],
                    1.25,
                )
                inactive = self._profile(
                    engine, "text", presence_penalty=0.0
                )
                self.assertNotIn(
                    "presence_penalty",
                    profile_store.profile_request_kwargs(engine, inactive),
                )
        gemini = self._profile("Gemini", "text", presence_penalty=1.25)
        self.assertNotIn(
            "presence_penalty",
            profile_store.profile_request_kwargs("Gemini", gemini),
        )

    def test_profile_context_length_is_local_only(self):
        local = self._profile(LOCAL_ENGINE, "text", context_length=4096)
        self.assertEqual(
            profile_store.profile_context_length(LOCAL_ENGINE, local), 4096
        )
        auto = self._profile(LOCAL_ENGINE, "text")
        self.assertIsNone(
            profile_store.profile_context_length(LOCAL_ENGINE, auto)
        )
        self.assertIsNone(profile_store.profile_context_length("Groq", local))

    def test_gemini_profile_maps_top_p_and_max_tokens(self):
        profile = self._profile(
            "Gemini",
            "text",
            temperature=0.4,
            top_p=0.8,
            presence_penalty=1.25,
            max_tokens=1024,
        )
        kwargs = profile_store.profile_request_kwargs("Gemini", profile)
        self.assertNotIn("presence_penalty", kwargs)
        response = FakeResponse(
            {
                "candidates": [
                    {"content": {"parts": [{"text": "a prompt"}]}}
                ]
            }
        )
        with patch.object(
            llm_client.requests, "post", return_value=response
        ) as post:
            llm_client.request_generated_prompt(
                "Gemini", "key", "gemini-model", "USER", **kwargs
            )
        payload = post.call_args.kwargs["json"]
        generation_config = payload["generationConfig"]
        self.assertEqual(generation_config["temperature"], 0.4)
        self.assertEqual(generation_config["topP"], 0.8)
        self.assertEqual(generation_config["maxOutputTokens"], 1024)
        self.assertNotIn("presence_penalty", payload)
        self.assertNotIn("presencePenalty", generation_config)


class EnsureModelLoadedTests(unittest.TestCase):
    def test_loads_model_when_context_length_is_set_and_model_is_unloaded(self):
        models = FakeResponse(
            {
                "models": [
                    {
                        "key": "local-model",
                        "display_name": "Local Model",
                        "loaded_instances": [],
                    }
                ]
            }
        )
        with patch.object(
            lm_studio_api.requests, "get", return_value=models
        ) as get, patch.object(
            lm_studio_api.requests, "post", return_value=FakeResponse({})
        ) as post:
            loaded = lm_studio_api.ensure_model_loaded(
                "local-model", context_length=8192, base_url="http://host:1234"
            )
        self.assertTrue(loaded)
        self.assertEqual(get.call_args.args[0], "http://host:1234/api/v1/models")
        self.assertEqual(
            post.call_args.args[0], "http://host:1234/api/v1/models/load"
        )
        self.assertEqual(
            post.call_args.kwargs["json"],
            {"model": "local-model", "context_length": 8192},
        )

    def test_skips_load_when_loaded_context_length_matches(self):
        models = FakeResponse(
            {
                "models": [
                    {
                        "key": "local-model",
                        "display_name": "Local Model",
                        "loaded_instances": [
                            {
                                "id": "instance-1",
                                "config": {"context_length": 8192},
                            }
                        ],
                    }
                ]
            }
        )
        with patch.object(
            lm_studio_api.requests, "get", return_value=models
        ), patch.object(lm_studio_api.requests, "post") as post:
            loaded = lm_studio_api.ensure_model_loaded(
                "local-model", context_length=8192, base_url="http://host:1234"
            )
        self.assertFalse(loaded)
        post.assert_not_called()

    def test_reloads_when_loaded_context_length_differs(self):
        models = FakeResponse(
            {
                "models": [
                    {
                        "key": "local-model",
                        "display_name": "Local Model",
                        "loaded_instances": [
                            {
                                "id": "instance-1",
                                "config": {"context_length": 8192},
                            }
                        ],
                    }
                ]
            }
        )
        with patch.object(
            lm_studio_api.requests, "get", return_value=models
        ), patch.object(
            lm_studio_api.requests,
            "post",
            side_effect=[FakeResponse({}), FakeResponse({})],
        ) as post:
            loaded = lm_studio_api.ensure_model_loaded(
                "local-model", context_length=4096, base_url="http://host:1234"
            )
        self.assertTrue(loaded)
        self.assertEqual(len(post.call_args_list), 2)
        unload_call, load_call = post.call_args_list
        self.assertEqual(
            unload_call.args[0], "http://host:1234/api/v1/models/unload"
        )
        self.assertEqual(unload_call.kwargs["json"], {"instance_id": "instance-1"})
        self.assertEqual(load_call.args[0], "http://host:1234/api/v1/models/load")
        self.assertEqual(
            load_call.kwargs["json"],
            {"model": "local-model", "context_length": 4096},
        )

    def test_matches_display_name_and_leaves_auto_model_for_jit_loading(self):
        models = FakeResponse(
            {
                "models": [
                    {
                        "key": "vendor/model",
                        "display_name": "local-model",
                        "loaded_instances": [],
                    }
                ]
            }
        )
        with patch.object(
            lm_studio_api.requests, "get", return_value=models
        ), patch.object(lm_studio_api.requests, "post") as post:
            loaded = lm_studio_api.ensure_model_loaded(
                "local-model", context_length=None, base_url="http://host:1234"
            )
        self.assertFalse(loaded)
        post.assert_not_called()

    def test_unloads_different_model_when_context_length_is_auto(self):
        models = FakeResponse(
            {
                "models": [
                    {
                        "key": "local-model",
                        "display_name": "Local Model",
                        "loaded_instances": [],
                    },
                    {
                        "key": "other-model",
                        "display_name": "Other Model",
                        "loaded_instances": [{"id": "other-1"}],
                    },
                ]
            }
        )
        with patch.object(
            lm_studio_api.requests, "get", return_value=models
        ), patch.object(
            lm_studio_api.requests, "post", return_value=FakeResponse({})
        ) as post:
            loaded = lm_studio_api.ensure_model_loaded(
                "local-model", context_length=None, base_url="http://host:1234"
            )
        self.assertFalse(loaded)
        self.assertEqual(len(post.call_args_list), 1)
        self.assertEqual(
            post.call_args.args[0], "http://host:1234/api/v1/models/unload"
        )
        self.assertEqual(post.call_args.kwargs["json"], {"instance_id": "other-1"})

    def test_keeps_target_instance_loaded_when_context_length_is_auto(self):
        models = FakeResponse(
            {
                "models": [
                    {
                        "key": "local-model",
                        "display_name": "Local Model",
                        "loaded_instances": [{"id": "target-1"}],
                    },
                    {
                        "key": "other-model",
                        "display_name": "Other Model",
                        "loaded_instances": [{"id": "other-1"}],
                    },
                ]
            }
        )
        with patch.object(
            lm_studio_api.requests, "get", return_value=models
        ), patch.object(
            lm_studio_api.requests, "post", return_value=FakeResponse({})
        ) as post:
            loaded = lm_studio_api.ensure_model_loaded(
                "local-model", context_length=None, base_url="http://host:1234"
            )
        self.assertFalse(loaded)
        self.assertEqual(len(post.call_args_list), 1)
        self.assertEqual(post.call_args.kwargs["json"], {"instance_id": "other-1"})

    def test_load_errors_are_not_swallowed(self):
        models = FakeResponse(
            {
                "models": [
                    {
                        "key": "local-model",
                        "display_name": "Local Model",
                        "loaded_instances": [],
                    }
                ]
            }
        )
        with patch.object(
            lm_studio_api.requests, "get", return_value=models
        ), patch.object(
            lm_studio_api.requests,
            "post",
            return_value=FakeResponse({"error": "bad load"}, status_code=400),
        ):
            with self.assertRaises(requests.exceptions.HTTPError):
                lm_studio_api.ensure_model_loaded(
                    "local-model",
                    context_length=4096,
                    base_url="http://host:1234",
                )


class VRAMMonitorTests(unittest.TestCase):
    def setUp(self):
        vram_monitor.shutdown_nvml()

    def tearDown(self):
        vram_monitor.shutdown_nvml()

    def test_format_vram_usage(self):
        memory = {"used_gb": 8.04, "total_gb": 16.0, "percent": 50.2}
        self.assertEqual(
            vram_monitor.format_vram_usage(memory), "VRAM: 8.0 / 16.0 GB (50%)"
        )

    def test_format_falls_back_to_na(self):
        for memory in (None, {}, {"used_gb": "bad"}):
            with self.subTest(memory=memory):
                self.assertEqual(
                    vram_monitor.format_vram_usage(memory), "VRAM: N/A"
                )

    def test_color_thresholds(self):
        cases = {
            0: vram_monitor.VRAM_COLOR_GREEN,
            69.9: vram_monitor.VRAM_COLOR_GREEN,
            70: vram_monitor.VRAM_COLOR_ORANGE,
            85: vram_monitor.VRAM_COLOR_ORANGE,
            85.1: vram_monitor.VRAM_COLOR_RED,
            99.9: vram_monitor.VRAM_COLOR_RED,
        }
        for percent, expected in cases.items():
            with self.subTest(percent=percent):
                self.assertEqual(vram_monitor.vram_usage_color(percent), expected)
        self.assertEqual(
            vram_monitor.vram_usage_color(None),
            vram_monitor.VRAM_COLOR_NEUTRAL,
        )

    def test_returns_none_when_nvml_module_is_unavailable(self):
        with patch.object(vram_monitor, "pynvml", None):
            self.assertIsNone(vram_monitor.get_gpu_memory_usage())

    def test_returns_none_when_nvml_init_fails(self):
        fake_pynvml = Mock()
        fake_pynvml.nvmlInit.side_effect = RuntimeError("no driver")
        with patch.object(vram_monitor, "pynvml", fake_pynvml):
            self.assertIsNone(vram_monitor.get_gpu_memory_usage())
            self.assertIsNone(vram_monitor.get_gpu_memory_usage())
        fake_pynvml.nvmlInit.assert_called_once()

    def test_returns_none_when_device_query_fails(self):
        fake_pynvml = Mock()
        fake_pynvml.nvmlDeviceGetHandleByIndex.side_effect = RuntimeError("gone")
        with patch.object(vram_monitor, "pynvml", fake_pynvml):
            self.assertIsNone(vram_monitor.get_gpu_memory_usage())

    def test_non_nvidia_device_failure_is_cached(self):
        fake_pynvml = Mock()
        fake_pynvml.nvmlDeviceGetHandleByIndex.side_effect = RuntimeError(
            "not an NVIDIA GPU"
        )
        with patch.object(vram_monitor, "pynvml", fake_pynvml):
            self.assertIsNone(vram_monitor.get_gpu_memory_usage())
            self.assertFalse(vram_monitor.is_vram_supported())
            self.assertIsNone(vram_monitor.get_gpu_memory_usage())
            self.assertIsNone(vram_monitor.get_gpu_memory_usage())
        fake_pynvml.nvmlDeviceGetHandleByIndex.assert_called_once_with(0)

    def test_unsupported_label_for_non_nvidia_device(self):
        fake_pynvml = Mock()
        fake_pynvml.nvmlDeviceGetHandleByIndex.side_effect = RuntimeError(
            "not an NVIDIA GPU"
        )
        with patch.object(vram_monitor, "pynvml", fake_pynvml):
            memory = vram_monitor.get_gpu_memory_usage()
            self.assertEqual(
                vram_monitor.vram_label_text(memory), "VRAM: Not supported"
            )

    def test_unsupported_label_when_nvml_module_is_missing(self):
        with patch.object(vram_monitor, "pynvml", None):
            self.assertIsNone(vram_monitor.get_gpu_memory_usage())
            self.assertFalse(vram_monitor.is_vram_supported())
            self.assertEqual(
                vram_monitor.vram_label_text(None), "VRAM: Not supported"
            )

    def test_na_label_for_unreadable_memory_on_supported_device(self):
        fake_pynvml = Mock()
        fake_pynvml.nvmlDeviceGetMemoryInfo.return_value = SimpleNamespace(
            total=0, used=0
        )
        with patch.object(vram_monitor, "pynvml", fake_pynvml):
            memory = vram_monitor.get_gpu_memory_usage()
            self.assertIsNone(memory)
            self.assertTrue(vram_monitor.is_vram_supported())
            self.assertEqual(vram_monitor.vram_label_text(memory), "VRAM: N/A")

    def test_supported_label_for_live_memory(self):
        memory = {"used_gb": 8.04, "total_gb": 16.0, "percent": 50.2}
        self.assertEqual(
            vram_monitor.vram_label_text(memory), "VRAM: 8.0 / 16.0 GB (50%)"
        )

    def test_shutdown_clears_cached_unsupported_state(self):
        fake_pynvml = Mock()
        fake_pynvml.nvmlDeviceGetHandleByIndex.side_effect = RuntimeError(
            "not an NVIDIA GPU"
        )
        with patch.object(vram_monitor, "pynvml", fake_pynvml):
            self.assertIsNone(vram_monitor.get_gpu_memory_usage())
            self.assertFalse(vram_monitor.is_vram_supported())
            vram_monitor.shutdown_nvml()
            fake_pynvml.nvmlDeviceGetHandleByIndex.side_effect = None
            fake_pynvml.nvmlDeviceGetMemoryInfo.return_value = SimpleNamespace(
                total=100, used=10
            )
            self.assertTrue(vram_monitor.is_vram_supported())
            self.assertIsNotNone(vram_monitor.get_gpu_memory_usage())
        self.assertEqual(
            fake_pynvml.nvmlDeviceGetHandleByIndex.call_count, 2
        )

    def test_reads_device_zero_memory(self):
        total = 16 * vram_monitor.BYTES_PER_GB
        used = 8 * vram_monitor.BYTES_PER_GB
        fake_pynvml = Mock()
        fake_pynvml.nvmlDeviceGetMemoryInfo.return_value = SimpleNamespace(
            total=total, used=used
        )
        with patch.object(vram_monitor, "pynvml", fake_pynvml):
            memory = vram_monitor.get_gpu_memory_usage()
        fake_pynvml.nvmlDeviceGetHandleByIndex.assert_called_once_with(0)
        self.assertAlmostEqual(memory["used_gb"], 8.0)
        self.assertAlmostEqual(memory["total_gb"], 16.0)
        self.assertAlmostEqual(memory["percent"], 50.0)
        self.assertEqual(
            vram_monitor.format_vram_usage(memory), "VRAM: 8.0 / 16.0 GB (50%)"
        )

    def test_init_runs_once_and_shutdown_is_clean(self):
        fake_pynvml = Mock()
        fake_pynvml.nvmlDeviceGetMemoryInfo.return_value = SimpleNamespace(
            total=100, used=10
        )
        with patch.object(vram_monitor, "pynvml", fake_pynvml):
            vram_monitor.get_gpu_memory_usage()
            vram_monitor.get_gpu_memory_usage()
            fake_pynvml.nvmlInit.assert_called_once()
            vram_monitor.shutdown_nvml()
            fake_pynvml.nvmlShutdown.assert_called_once()


class VramCleanupApiTests(unittest.TestCase):
    def test_free_comfyui_vram_payload_and_timeout(self):
        with patch.object(
            vram_cleanup_api.requests, "post", return_value=FakeResponse({})
        ) as post:
            vram_cleanup_api.free_comfyui_vram("http://comfy:8188/")
        self.assertEqual(post.call_args.args[0], "http://comfy:8188/free")
        self.assertEqual(
            post.call_args.kwargs["json"],
            {"unload_models": True, "free_memory": True},
        )
        self.assertEqual(post.call_args.kwargs["timeout"], 1.5)

    def test_free_forge_vram_payload_and_timeout(self):
        with patch.object(
            vram_cleanup_api.requests, "post", return_value=FakeResponse({})
        ) as post:
            vram_cleanup_api.free_forge_vram("http://forge:7860")
        self.assertEqual(
            post.call_args.args[0],
            "http://forge:7860/sdapi/v1/unload-checkpoint",
        )
        self.assertEqual(post.call_args.kwargs["json"], {})
        self.assertEqual(post.call_args.kwargs["timeout"], 1.5)

    def test_free_functions_raise_on_http_error(self):
        for free_func in (
            vram_cleanup_api.free_comfyui_vram,
            vram_cleanup_api.free_forge_vram,
        ):
            with self.subTest(free_func=free_func.__name__):
                with patch.object(
                    vram_cleanup_api.requests,
                    "post",
                    return_value=FakeResponse({}, status_code=500),
                ):
                    with self.assertRaises(requests.exceptions.HTTPError):
                        free_func("http://host:1")

    def test_free_external_vram_reports_successful_backends(self):
        with patch.object(
            vram_cleanup_api.requests, "post", return_value=FakeResponse({})
        ) as post:
            freed = vram_cleanup_api.free_external_vram(
                "http://comfy:8188", "http://forge:7860", timeout=2.0
            )
        self.assertEqual(freed, ["ComfyUI", "Forge Neo"])
        self.assertEqual(len(post.call_args_list), 2)
        for call in post.call_args_list:
            self.assertEqual(call.kwargs["timeout"], 2.0)

    def test_free_external_vram_skips_blank_urls(self):
        with patch.object(
            vram_cleanup_api.requests, "post", return_value=FakeResponse({})
        ) as post:
            freed = vram_cleanup_api.free_external_vram("", "   ")
        self.assertEqual(freed, [])
        post.assert_not_called()

    def test_free_external_vram_tolerates_connection_errors(self):
        with patch.object(
            vram_cleanup_api.requests,
            "post",
            side_effect=requests.exceptions.ConnectionError("refused"),
        ):
            freed = vram_cleanup_api.free_external_vram(
                "http://comfy:8188", "http://forge:7860"
            )
        self.assertEqual(freed, [])

    def test_free_external_vram_keeps_partial_success(self):
        def post(url, **kwargs):
            if url.startswith("http://comfy"):
                raise requests.exceptions.Timeout("slow")
            return FakeResponse({})

        with patch.object(vram_cleanup_api.requests, "post", side_effect=post):
            freed = vram_cleanup_api.free_external_vram(
                "http://comfy:8188", "http://forge:7860"
            )
        self.assertEqual(freed, ["Forge Neo"])

    def test_free_external_vram_uses_configured_urls(self):
        with patch.object(
            vram_cleanup_api,
            "get_comfyui_base_url",
            return_value="http://comfy:9000",
        ), patch.object(
            vram_cleanup_api, "get_forge_base_url", return_value=""
        ), patch.object(
            vram_cleanup_api.requests, "post", return_value=FakeResponse({})
        ) as post:
            freed = vram_cleanup_api.free_external_vram_from_config()
        self.assertEqual(freed, ["ComfyUI"])
        self.assertEqual(post.call_args.args[0], "http://comfy:9000/free")

    def test_config_url_helpers_use_defaults_and_trim(self):
        from promptwriter.storage import config_store

        self.assertEqual(
            config_store.get_comfyui_base_url({}), "http://127.0.0.1:8188"
        )
        self.assertEqual(
            config_store.get_forge_base_url({}), "http://127.0.0.1:7860"
        )
        config = {
            "comfyui_base_url": " http://comfy:9000/ ",
            "forge_base_url": "   ",
        }
        self.assertEqual(
            config_store.get_comfyui_base_url(config), "http://comfy:9000"
        )
        self.assertEqual(
            config_store.get_forge_base_url(config), "http://127.0.0.1:7860"
        )


class VramPreflightConditionTests(unittest.TestCase):
    def test_prompts_only_when_high_vram_and_no_loaded_model(self):
        memory = {"used_gb": 9.0, "total_gb": 16.0, "percent": 56.0}
        self.assertTrue(
            vram_cleanup_api.should_prompt_vram_unload(memory, [])
        )
        self.assertFalse(
            vram_cleanup_api.should_prompt_vram_unload(
                memory, [("Model", "instance-1")]
            )
        )
        self.assertFalse(
            vram_cleanup_api.should_prompt_vram_unload(memory, None)
        )

    def test_skips_at_or_below_fifty_percent(self):
        for percent in (0.0, 25.0, 50.0):
            with self.subTest(percent=percent):
                memory = {
                    "used_gb": 8.0,
                    "total_gb": 16.0,
                    "percent": percent,
                }
                self.assertFalse(
                    vram_cleanup_api.should_prompt_vram_unload(memory, [])
                )

    def test_prompts_just_above_fifty_percent(self):
        memory = {"used_gb": 8.1, "total_gb": 16.0, "percent": 50.1}
        self.assertTrue(vram_cleanup_api.should_prompt_vram_unload(memory, []))

    def test_skips_when_vram_is_unavailable(self):
        for memory in (None, {}, {"percent": "high"}):
            with self.subTest(memory=memory):
                self.assertFalse(
                    vram_cleanup_api.should_prompt_vram_unload(memory, [])
                )

    def test_dialog_outcomes_map_to_generation_flags(self):
        self.assertEqual(
            vram_cleanup_api.preflight_flags(
                vram_cleanup_api.PREFLIGHT_UNLOAD
            ),
            (True, True),
        )
        self.assertEqual(
            vram_cleanup_api.preflight_flags(
                vram_cleanup_api.PREFLIGHT_LOAD_ANYWAY
            ),
            (True, False),
        )
        self.assertEqual(
            vram_cleanup_api.preflight_flags(
                vram_cleanup_api.PREFLIGHT_CANCEL
            ),
            (False, False),
        )
        self.assertEqual(
            vram_cleanup_api.preflight_flags("unknown"), (False, False)
        )


class HistoryStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.path = Path(self.temp_dir.name) / "history.db"
        self.path_patch = patch.object(history_db, "HISTORY_DB_PATH", self.path)
        self.path_patch.start()
        history_db.initialize_history_database()

    def tearDown(self):
        self.path_patch.stop()
        self.temp_dir.cleanup()

    def _insert(self, idea, prompt):
        history_db.insert_generation(
            idea,
            prompt,
            {"llm_engine": "Groq"},
            source_tab="generator",
            engine="Groq",
            model="test-model",
        )

    def test_delete_generation_removes_entry(self):
        self._insert("idea one", "prompt one")
        entry_id = history_db.fetch_recent_generations()[0][0]

        self.assertTrue(history_db.delete_generation(entry_id))
        self.assertEqual(history_db.fetch_recent_generations(), [])
        self.assertIsNone(history_db.fetch_generation(entry_id))
        self.assertFalse(history_db.delete_generation(entry_id))

    def test_delete_removes_favorite_prompt(self):
        self._insert("favorite idea", "favorite prompt")
        entry_id = history_db.fetch_recent_generations()[0][0]
        history_db.toggle_favorite(entry_id)

        history_db.delete_generation(entry_id)

        self.assertEqual(history_db.fetch_favorite_prompts(), [])
        self.assertEqual(
            history_db.fetch_recent_generations("", favorites_only=True), []
        )

    def test_search_reaches_entries_beyond_previous_list_window(self):
        self._insert("needle idea", "first prompt")
        for index in range(60):
            self._insert(f"filler idea {index}", f"filler prompt {index}")

        rows = history_db.fetch_recent_generations("needle")

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][2], "needle idea")

    def test_favorites_only_filter_keeps_favorite_entries(self):
        self._insert("plain idea", "plain prompt")
        self._insert("favorite idea", "favorite prompt")
        favorite_id = history_db.fetch_recent_generations()[0][0]
        history_db.toggle_favorite(favorite_id)

        rows = history_db.fetch_recent_generations("", favorites_only=True)

        self.assertEqual([row[0] for row in rows], [favorite_id])
        self.assertEqual(history_db.fetch_favorite_prompts(), ["favorite prompt"])

    def test_bulk_delete_keeps_favorites_by_default(self):
        self._insert("idea one", "prompt one")
        self._insert("idea two", "prompt two")
        self._insert("favorite idea", "favorite prompt")
        favorite_id = history_db.fetch_recent_generations()[0][0]
        history_db.toggle_favorite(favorite_id)

        self.assertEqual(history_db.count_generations_for_delete(), 2)
        self.assertEqual(history_db.bulk_delete_generations(), 2)

        remaining = history_db.fetch_recent_generations()
        self.assertEqual([row[0] for row in remaining], [favorite_id])
        self.assertEqual(history_db.fetch_favorite_prompts(), ["favorite prompt"])

    def test_bulk_delete_includes_favorites_when_requested(self):
        self._insert("idea one", "prompt one")
        self._insert("favorite idea", "favorite prompt")
        favorite_id = history_db.fetch_recent_generations()[0][0]
        history_db.toggle_favorite(favorite_id)

        self.assertEqual(
            history_db.count_generations_for_delete(include_favorites=True), 2
        )
        self.assertEqual(history_db.bulk_delete_generations(include_favorites=True), 2)

        self.assertEqual(history_db.fetch_recent_generations(), [])
        self.assertEqual(history_db.fetch_favorite_prompts(), [])

    def test_bulk_delete_cutoff_removes_only_older_entries(self):
        self._insert("old idea", "old prompt")
        old_id = history_db.fetch_recent_generations()[0][0]
        self._insert("new idea", "new prompt")
        connection = sqlite3.connect(self.path)
        try:
            connection.execute(
                "UPDATE generations SET timestamp = ? WHERE id = ?",
                ("2020-01-01T00:00:00+00:00", old_id),
            )
            connection.commit()
        finally:
            connection.close()

        cutoff = datetime.now().astimezone() - timedelta(days=30)

        self.assertEqual(
            history_db.count_generations_for_delete(older_than=cutoff), 1
        )
        self.assertEqual(history_db.bulk_delete_generations(older_than=cutoff), 1)

        remaining = history_db.fetch_recent_generations()
        self.assertEqual([row[2] for row in remaining], ["new idea"])

    def test_search_escapes_like_wildcards(self):
        self._insert("100% done idea", "percent prompt")
        self._insert("100 done idea", "plain prompt")
        self._insert("abc_def idea", "underscore prompt")
        self._insert("abcdef idea", "letters prompt")
        self._insert("path\\idea", "slash prompt")

        self.assertEqual(
            [row[2] for row in history_db.fetch_recent_generations("100%")],
            ["100% done idea"],
        )
        self.assertEqual(
            [row[2] for row in history_db.fetch_recent_generations("abc_")],
            ["abc_def idea"],
        )
        self.assertEqual(
            [row[2] for row in history_db.fetch_recent_generations("path\\")],
            ["path\\idea"],
        )
        self.assertEqual(
            [row[2] for row in history_db.fetch_recent_generations("%")],
            ["100% done idea"],
        )


class PersonalDataResetTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        root = Path(self.temp_dir.name)
        self.data_dir = root / "data"
        self.data_dir.mkdir()
        self.text_dir = root / "system_prompts"
        self.vision_dir = root / "system_prompts_vision"
        self.text_dir.mkdir()
        self.vision_dir.mkdir()
        self.config_path = root / "config.json"
        self.rough_path = root / "rough_idea_cache.txt"
        self.history_path = self.data_dir / "history.db"
        self.cameras_path = self.data_dir / "cameras.json"
        self.lora_path = self.data_dir / "lora_profiles.json"
        self.profiles_path = self.data_dir / "model_profiles.json"
        self.json_files = {
            self.cameras_path: [],
            self.lora_path: [],
            self.profiles_path: {},
        }

        self.path_patch = patch.multiple(
            personal_data_reset,
            CONFIG_PATH=self.config_path,
            ROUGH_IDEA_CACHE_PATH=self.rough_path,
            BASELINE_PROMPTS={
                self.text_dir: ("single_prompt.txt", "multi_prompt.txt"),
                self.vision_dir: ("image_to_prompt.txt",),
            },
            DEFAULT_JSON_FILES=self.json_files,
        )
        self.path_patch.start()
        self.history_patch = patch.multiple(
            history_db,
            HISTORY_DB_PATH=self.history_path,
            DATA_DIR=self.data_dir,
        )
        self.history_patch.start()

        self.config_path.write_text(
            json.dumps(
                {
                    "gemini_api_key": "gemini-key",
                    "groq_api_key": "groq-key",
                    "engine": "Groq",
                    "selected_api_model": "custom-model",
                    "selected_api_models": {
                        "Gemini": "custom-model",
                        "Groq": "custom-model",
                    },
                    "available_models": {"Gemini": ["custom-model"]},
                    "cached_models_gemini": ["custom-model"],
                    "cached_models_groq": ["custom-model"],
                    "ui_state": {"generator": {"engine": "Groq"}},
                }
            ),
            encoding="utf-8",
        )
        self.cameras_path.write_text(json.dumps(["Camera X"]), encoding="utf-8")
        self.lora_path.write_text(
            json.dumps([{"name": "Hero", "trigger_word": "hero"}]), encoding="utf-8"
        )
        self.profiles_path.write_text(
            json.dumps({"Groq": {"custom-model": {"text": {"temperature": 0.9}}}}),
            encoding="utf-8",
        )
        self.rough_path.write_text("old idea", encoding="utf-8")
        history_db.initialize_history_database()
        history_db.insert_generation("idea", "prompt", {"llm_engine": "Groq"})
        history_db.insert_generation("idea 2", "prompt 2", {"llm_engine": "Groq"})
        for directory, name, text in (
            (self.text_dir, "single_prompt.txt", "old single\n"),
            (self.text_dir, "multi_prompt.txt", "old multi\n"),
            (self.vision_dir, "image_to_prompt.txt", "old image\n"),
        ):
            (directory / name).write_text(text, encoding="utf-8")
        (self.text_dir / "CustomPrompt.txt").write_text("custom\n", encoding="utf-8")
        (self.vision_dir / "CustomVision.txt").write_text(
            "custom vision\n", encoding="utf-8"
        )

    def tearDown(self):
        self.history_patch.stop()
        self.path_patch.stop()
        self.temp_dir.cleanup()

    def _load_config(self):
        return json.loads(self.config_path.read_text(encoding="utf-8"))

    def _load_json(self, path):
        return json.loads(path.read_text(encoding="utf-8"))

    def _baseline_text(self, name):
        return (personal_data_reset.BASELINE_PROMPTS_DIR / name).read_text(
            encoding="utf-8"
        )

    def test_reset_keeps_api_keys_when_toggle_is_off(self):
        summary = personal_data_reset.reset_personal_data(delete_api_keys=False)

        config = self._load_config()
        self.assertEqual(config["gemini_api_key"], "gemini-key")
        self.assertEqual(config["groq_api_key"], "groq-key")
        self.assertEqual(config["cached_models_gemini"], [])
        self.assertEqual(config["cached_models_groq"], [])
        self.assertEqual(config["selected_api_model"], "")
        self.assertNotIn("ui_state", config)

        self.assertEqual(self._load_json(self.cameras_path), [])
        self.assertEqual(self._load_json(self.lora_path), [])
        self.assertEqual(self._load_json(self.profiles_path), {})
        self.assertEqual(history_db.fetch_recent_generations(), [])
        self.assertFalse(self.rough_path.exists())
        self.assertFalse((self.text_dir / "CustomPrompt.txt").exists())
        self.assertFalse((self.vision_dir / "CustomVision.txt").exists())

        self.assertEqual(summary["history_entries_deleted"], 2)
        self.assertEqual(summary["prompts_removed"], 2)
        self.assertEqual(summary["errors"], [])
        self.assertFalse(summary["api_keys_deleted"])

    def test_reset_keeps_baseline_prompts_intact(self):
        personal_data_reset.reset_personal_data(delete_api_keys=True)

        for directory, name in (
            (self.text_dir, "single_prompt.txt"),
            (self.text_dir, "multi_prompt.txt"),
            (self.vision_dir, "image_to_prompt.txt"),
        ):
            with self.subTest(name=name):
                self.assertTrue((directory / name).is_file())
                self.assertEqual(
                    (directory / name).read_text(encoding="utf-8"),
                    self._baseline_text(name),
                )

    def test_reset_restores_deleted_baseline_prompts(self):
        self.text_dir.joinpath("single_prompt.txt").unlink()
        self.vision_dir.joinpath("image_to_prompt.txt").unlink()

        summary = personal_data_reset.reset_personal_data(delete_api_keys=False)

        self.assertEqual(
            self.text_dir.joinpath("single_prompt.txt").read_text(encoding="utf-8"),
            self._baseline_text("single_prompt.txt"),
        )
        self.assertEqual(
            self.vision_dir.joinpath("image_to_prompt.txt").read_text(
                encoding="utf-8"
            ),
            self._baseline_text("image_to_prompt.txt"),
        )
        self.assertEqual(
            sorted(summary["baseline_prompts"]),
            ["image_to_prompt.txt", "multi_prompt.txt", "single_prompt.txt"],
        )

    def test_reset_deletes_api_keys_when_toggle_is_on(self):
        summary = personal_data_reset.reset_personal_data(delete_api_keys=True)

        config = self._load_config()
        self.assertEqual(config["gemini_api_key"], "")
        self.assertEqual(config["groq_api_key"], "")
        self.assertTrue(summary["api_keys_deleted"])

    def test_reset_tolerates_missing_files(self):
        self.config_path.unlink()
        self.rough_path.unlink()
        self.history_path.unlink()
        for path in self.json_files:
            path.unlink()
        (self.text_dir / "CustomPrompt.txt").unlink()
        (self.vision_dir / "CustomVision.txt").unlink()

        summary = personal_data_reset.reset_personal_data(delete_api_keys=False)

        self.assertEqual(summary["errors"], [])
        self.assertEqual(summary["prompts_removed"], 0)
        self.assertEqual(summary["history_entries_deleted"], 0)
        self.assertEqual(self._load_config()["gemini_api_key"], "")
        self.assertEqual(history_db.fetch_recent_generations(), [])
        self.assertTrue((self.text_dir / "multi_prompt.txt").is_file())
        self.assertTrue((self.vision_dir / "image_to_prompt.txt").is_file())


class GeminiModelFetchTests(unittest.TestCase):
    def test_unusable_catalog_returns_message_instead_of_fallback(self):
        fake_model = SimpleNamespace(
            name="models/gemini-embedding-001",
            supported_actions=["embedContent"],
        )
        fake_genai = SimpleNamespace(
            Client=lambda api_key: SimpleNamespace(
                models=SimpleNamespace(list=lambda: [fake_model])
            )
        )
        fake_google = SimpleNamespace(genai=fake_genai)

        with patch.dict(
            "sys.modules", {"google": fake_google, "google.genai": fake_genai}
        ):
            models, message = model_catalog.fetch_provider_models("Gemini", "key")

        self.assertEqual(models, [])
        self.assertIsNotNone(message)


class AppFilesBootstrapTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        root = Path(self.temp_dir.name)
        self.text_dir = root / "system_prompts"
        self.vision_dir = root / "system_prompts_vision"
        self.defaults_dir = root / "defaults"
        self.defaults_dir.mkdir()
        for name in ("single_prompt.txt", "multi_prompt.txt", "image_to_prompt.txt"):
            (self.defaults_dir / name).write_text(
                f"baseline {name}\n", encoding="utf-8"
            )
        self.patcher = patch.multiple(
            app_files,
            APP_DIR=root,
            CONFIG_PATH=root / "config.json",
            DATA_DIR=root / "data",
            SYSTEM_PROMPTS_DIR=self.text_dir,
            VISION_SYSTEM_PROMPTS_DIR=self.vision_dir,
            BASELINE_PROMPTS_DIR=self.defaults_dir,
            BASELINE_PROMPTS={
                self.text_dir: ("single_prompt.txt", "multi_prompt.txt"),
                self.vision_dir: ("image_to_prompt.txt",),
            },
            LEGACY_BOOTSTRAP_PROMPTS={
                self.text_dir: ("Flux-2-Klein.txt",),
                self.vision_dir: ("Vision-Default.txt",),
            },
            DEFAULT_JSON_FILES={},
        )
        self.patcher.start()
        self.history_patcher = patch.object(app_files, "initialize_history_database")
        self.history_patcher.start()

    def tearDown(self):
        self.history_patcher.stop()
        self.patcher.stop()
        self.temp_dir.cleanup()

    def _prompt_names(self, directory):
        return sorted(path.name for path in directory.glob("*.txt"))

    def test_first_run_seeds_only_baseline_prompts(self):
        app_files.ensure_app_files()

        self.assertEqual(
            self._prompt_names(self.text_dir),
            ["multi_prompt.txt", "single_prompt.txt"],
        )
        self.assertEqual(
            self._prompt_names(self.vision_dir), ["image_to_prompt.txt"]
        )
        self.assertEqual(
            (self.text_dir / "single_prompt.txt").read_text(encoding="utf-8"),
            "baseline single_prompt.txt\n",
        )

    def test_first_run_replaces_legacy_bootstrap_prompts(self):
        self.text_dir.mkdir()
        (self.text_dir / "Flux-2-Klein.txt").write_text("legacy\n", encoding="utf-8")
        self.vision_dir.mkdir()
        (self.vision_dir / "Vision-Default.txt").write_text(
            "legacy\n", encoding="utf-8"
        )

        app_files.ensure_app_files()

        self.assertEqual(
            self._prompt_names(self.text_dir),
            ["multi_prompt.txt", "single_prompt.txt"],
        )
        self.assertEqual(
            self._prompt_names(self.vision_dir), ["image_to_prompt.txt"]
        )

    def test_existing_user_prompts_are_kept(self):
        self.text_dir.mkdir()
        (self.text_dir / "MyPrompt.txt").write_text("mine\n", encoding="utf-8")
        self.vision_dir.mkdir()

        app_files.ensure_app_files()

        self.assertEqual(self._prompt_names(self.text_dir), ["MyPrompt.txt"])
        self.assertEqual(
            self._prompt_names(self.vision_dir), ["image_to_prompt.txt"]
        )

    def test_missing_baseline_source_raises(self):
        self.defaults_dir.joinpath("single_prompt.txt").unlink()

        with self.assertRaises(FileNotFoundError):
            app_files.ensure_app_files()


class _GeneratorErrorHost(GeneratorTabMixin, tkinter.Frame):
    def __init__(self, master):
        tkinter.Frame.__init__(self, master)
        self._status_wrap_job = None
        self._status_wrap_width = None
        self._status_wrap_busy = False
        self.generate_button = tkinter.Button(self, state="normal")
        self.rough_idea_text = tkinter.Text(self)
        self.rough_idea_text.insert("1.0", "A lone lighthouse at dusk")
        self.status_label = ctk.CTkLabel(self, text="Ready", wraplength=400)
        self.status_label.pack()
        self.model_menu = SimpleNamespace(get=lambda: "single_prompt")
        self.lora_menu = SimpleNamespace(get=lambda: "None")
        self.camera_menu = SimpleNamespace(get=lambda: "None / Auto")
        self.engine_menu = SimpleNamespace(get=lambda: "Gemini")
        self.lora_profiles = []


class GeneratorStatusWrapTests(unittest.TestCase):
    def setUp(self):
        try:
            self.root = tkinter.Tk()
        except tkinter.TclError:
            self.skipTest("Tk is unavailable")
        self.root.withdraw()
        self.errors = []
        self.root.report_callback_exception = (
            lambda exc, val, tb: self.errors.append(val)
        )
        self.host = _GeneratorErrorHost(self.root)
        self.host.pack()
        self.root.update_idletasks()

    def tearDown(self):
        try:
            self.root.destroy()
        except tkinter.TclError:
            pass

    def _pump(self, seconds):
        deadline = time.time() + seconds
        while time.time() < deadline:
            self.root.update()
            time.sleep(0.01)

    def test_missing_api_key_error_has_no_recursive_wrap_loop(self):
        with patch.object(generator_tab, "load_config", return_value={}):
            self.host._generate_prompt()

        self.assertIn("API Key missing", self.host.status_label.cget("text"))
        self.assertEqual(self.errors, [])

        configure_calls = []
        original_configure = self.host.status_label.configure

        def reentrant_configure(**kwargs):
            configure_calls.append(kwargs.get("wraplength"))
            if len(configure_calls) > 25:
                raise RecursionError("recursive wraplength configure loop")
            # Simulate the <Configure> Tk may dispatch while the label resizes:
            # the new width feeds straight back into the scheduler.
            self.host._update_status_wraplength(
                SimpleNamespace(width=int(kwargs.get("wraplength", 200)) + 24)
            )
            return original_configure(**kwargs)

        self.host.status_label.configure = reentrant_configure
        for width in (329, 780, 340, 520, 340, 940, 329):
            self.host._update_status_wraplength(SimpleNamespace(width=width))
            self._pump(0.12)
        self._pump(0.3)

        self.assertLessEqual(len(configure_calls), 25)
        self.assertEqual(self.errors, [])
        self.assertIsNone(self.host._status_wrap_job)

    def test_nested_apply_callback_is_ignored(self):
        configure_calls = []
        original_configure = self.host.status_label.configure

        def nested_apply_configure(**kwargs):
            self.host._apply_status_wraplength(999)
            configure_calls.append(kwargs.get("wraplength"))
            return original_configure(**kwargs)

        self.host.status_label.configure = nested_apply_configure
        self.host._apply_status_wraplength(321)

        self.assertEqual(configure_calls, [321])

    def test_wraplength_update_is_deferred_not_synchronous(self):
        self.host._update_status_wraplength(SimpleNamespace(width=640))
        self.assertIsNotNone(self.host._status_wrap_job)
        self.assertEqual(self.host.status_label.cget("wraplength"), 400)

        self._pump(0.2)
        self.assertEqual(self.host.status_label.cget("wraplength"), 616)
        self.assertIsNone(self.host._status_wrap_job)


class TooltipPositionTests(unittest.TestCase):
    def test_keeps_position_inside_secondary_monitor(self):
        work_area = (1920, 0, 3600, 1032)

        self.assertEqual(
            clamp_tooltip_position(2500, 500, 300, 100, work_area),
            (2500, 500),
        )
        self.assertEqual(
            clamp_tooltip_position(3590, 1030, 300, 100, work_area),
            (3296, 928),
        )
        self.assertEqual(
            clamp_tooltip_position(1900, 300, 300, 100, work_area),
            (1924, 300),
        )

    def test_keeps_position_inside_left_monitor(self):
        work_area = (-1920, 0, 0, 1032)

        self.assertEqual(
            clamp_tooltip_position(-1930, 10, 300, 100, work_area),
            (-1916, 10),
        )

    def test_oversized_tooltip_anchors_to_work_area_corner(self):
        work_area = (0, 0, 200, 100)

        self.assertEqual(
            clamp_tooltip_position(50, 50, 300, 200, work_area),
            (4, 4),
        )


class HelpContentTests(unittest.TestCase):
    def test_cloud_api_and_lm_studio_links(self):
        self.assertEqual(
            dict(HELP_LINKS),
            {
                "Google Gemini API (Google AI Studio)": (
                    "https://aistudio.google.com/"
                ),
                "Groq API": "https://console.groq.com/",
                "LM Studio": "https://lmstudio.ai/",
            },
        )

    def test_intro_entries_include_overview_context_and_all_links(self):
        entries = HelpTabMixin._help_intro_entries(None)
        links = [value for tag, value in entries if tag == "link"]
        text = "".join(
            value if isinstance(value, str) else value[1] for _, value in entries
        )
        self.assertIn(("LM Studio", "https://lmstudio.ai/"), links)
        self.assertIn(
            ("Google Gemini API (Google AI Studio)", "https://aistudio.google.com/"),
            links,
        )
        self.assertIn(("Groq API", "https://console.groq.com/"), links)
        self.assertIn("PWLP was tested with", text)
        for phrase in (
            "System prompt matters most",
            "free cloud key",
            "GPU VRAM usage",
        ):
            with self.subTest(phrase=phrase):
                self.assertIn(phrase, text)

    def test_license_entries_cover_disclaimer(self):
        text = " ".join(
            value if isinstance(value, str) else value[1]
            for _, value in LICENSE_ENTRIES
        ).lower()
        for phrase in (
            "mit license",
            "permission is hereby granted",
            "completely free",
            "as-is",
            "warranty",
            "responsible",
            "liability",
            "data loss",
            "third-party",
            "lm studio",
            "gemini",
            "groq",
            "not affiliated",
            "endorsed",
            "ko-fi",
        ):
            with self.subTest(phrase=phrase):
                self.assertIn(phrase, text)

    def test_license_entries_include_kofi_link(self):
        links = [value for tag, value in LICENSE_ENTRIES if tag == "link"]
        self.assertIn(("Ko-fi", KOFI_URL), links)

    def test_guide_entries_cover_backup_restore_and_restore_modes(self):
        entries = HelpTabMixin._help_guide_entries(None)
        text = " ".join(
            value if isinstance(value, str) else value[1]
            for _, value in entries
        )
        for phrase in (
            "Backup & Restore",
            "Settings & Model Profiles",
            "System Prompts",
            "API Keys",
            "History",
            "Select All",
            "Export Backup...",
            "Choose Backup...",
            "Restore Backup",
            "backups/",
            "pre-restore-...zip",
            "Restore mode (History / System Prompts)",
            "Replace overwrites those categories with the backup",
            "Merge keeps existing History rows and prompt files",
            "keeps the existing version of same-named prompt files",
        ):
            with self.subTest(phrase=phrase):
                self.assertIn(phrase, text)

    def test_guide_entries_cover_cancellation_and_current_labels(self):
        entries = HelpTabMixin._help_guide_entries(None)
        text = " ".join(
            value if isinstance(value, str) else value[1]
            for _, value in entries
        )
        for phrase in (
            "button changes to Stop to cancel",
            "button changes to Stop while generating",
            "ComfyUI base URL (VRAM unload)",
            "Forge Neo base URL (VRAM unload)",
            "click Add Camera",
            "Also delete saved API keys",
        ):
            with self.subTest(phrase=phrase):
                self.assertIn(phrase, text)


class ReleaseFilesTests(unittest.TestCase):
    root = Path(__file__).resolve().parent.parent

    def test_requirements_include_tkinterdnd2_and_drop_unused_groq(self):
        text = (self.root / "requirements.txt").read_text(encoding="utf-8")
        names = {
            re.split(r"[<>=!~\s]", line.strip(), maxsplit=1)[0].lower()
            for line in text.splitlines()
            if line.strip() and not line.strip().startswith("#")
        }
        self.assertIn("tkinterdnd2", names)
        self.assertNotIn("groq", names)

    def test_root_license_is_mit(self):
        text = (self.root / "LICENSE").read_text(encoding="utf-8")
        self.assertIn("MIT License", text)
        self.assertIn("Copyright (c) 2026 The PWLP Authors", text)
        self.assertIn("Permission is hereby granted", text)

    def test_readme_documents_setup_and_safety_notes(self):
        text = (self.root / "README.md").read_text(encoding="utf-8")
        for phrase in (
            "pip install -r requirements.txt",
            "LM Studio",
            "Gemini",
            "Groq",
            "NVIDIA",
            "Reset / Delete All Personal Data",
            "https://ko-fi.com/promptwriter",
            "as-is",
            "MIT License",
        ):
            with self.subTest(phrase=phrase):
                self.assertIn(phrase, text)

    def test_third_party_notices_cover_bundled_components(self):
        text = (self.root / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
        for phrase in (
            "CustomTkinter",
            "tkinterdnd2",
            "TkDND",
            "Requests",
            "Pillow",
            "nvidia-ml-py",
            "Roboto",
            "Apache License 2.0",
            "MPL-2.0",
            "PSF License 2.0",
            "George Petasis",
        ):
            with self.subTest(phrase=phrase):
                self.assertIn(phrase, text)


class _HelpTabHost(tkinter.Frame, HelpTabMixin):
    def __init__(self, master):
        super().__init__(master)
        self.help_tab = tkinter.Frame(self)
        self.help_tab.pack(fill="both", expand=True)

    def _add_tooltip(self, widget, text):
        return None


class HelpTabLayoutTests(unittest.TestCase):
    def setUp(self):
        try:
            self.root = tkinter.Tk()
        except tkinter.TclError:
            self.skipTest("Tk is unavailable")
        self.root.withdraw()
        self.host = _HelpTabHost(self.root)
        self.host.pack(fill="both", expand=True)
        self.host._build_help_tab()
        self.root.update_idletasks()

    def tearDown(self):
        try:
            self.root.destroy()
        except tkinter.TclError:
            pass

    def test_inner_tabs_exist(self):
        tabview = self.host.help_tabview
        self.assertIsNotNone(tabview.tab(HELP_GUIDE_TAB))
        self.assertIsNotNone(tabview.tab(HELP_LICENSE_TAB))
        self.assertEqual(HELP_GUIDE_TAB, "Guide / Usage")
        self.assertEqual(HELP_LICENSE_TAB, "License & Disclaimer")

    def test_kofi_button_sits_between_intro_and_guide(self):
        rows = (
            int(self.host.help_intro_text.grid_info()["row"]),
            int(self.host.kofi_button.grid_info()["row"]),
            int(self.host.help_text.grid_info()["row"]),
        )
        self.assertEqual(rows, (0, 1, 2))
        self.assertEqual(
            self.host.kofi_button.cget("text"), "Support PWLP on Ko-fi"
        )

    def test_intro_renders_clickable_lm_studio_link(self):
        raw = self.host.help_intro_text._textbox
        link_tags = [tag for tag in raw.tag_names() if tag.startswith("link_")]
        self.assertEqual(len(link_tags), 3)
        self.assertIn("https://lmstudio.ai/", raw.get("1.0", "end"))
        self.assertTrue(
            raw.tk.call(raw._w, "tag", "bind", link_tags[0], "<Button-1>")
        )
        self.assertEqual(KOFI_URL, "https://ko-fi.com/promptwriter")

    def test_guide_starts_with_generator_tab_after_kofi(self):
        intro = self.host.help_intro_text._textbox.get("1.0", "end")
        guide = self.host.help_text._textbox.get("1.0", "end")
        for context in (
            "System prompt matters most",
            "free cloud key",
            "GPU VRAM usage",
        ):
            with self.subTest(phrase=context):
                self.assertIn(context, intro)
                self.assertNotIn(context, guide)
        first_line = next(line for line in guide.splitlines() if line.strip())
        self.assertEqual(first_line.strip(), "Generator tab")
        for heading in (
            "Generator tab",
            "Image to Prompt tab",
            "Settings tab",
            "History tab",
        ):
            with self.subTest(heading=heading):
                self.assertIn(heading, guide)

    def test_license_tab_renders_disclaimer(self):
        raw = self.host.help_license_text._textbox
        text = raw.get("1.0", "end")
        lowered = text.lower()
        self.assertIn("mit license", lowered)
        self.assertIn("permission is hereby granted", lowered)
        self.assertIn("as-is", lowered)
        self.assertIn("no liability", lowered)
        self.assertIn("third-party names", lowered)
        self.assertIn(KOFI_URL, text)
        link_tags = [tag for tag in raw.tag_names() if tag.startswith("link_")]
        self.assertTrue(link_tags)
        self.assertTrue(
            raw.tk.call(
                raw._w, "tag", "bind", link_tags[-1], "<Button-1>"
            )
        )

    def test_intro_height_fits_content_and_caps_for_guide(self):
        host = self.host
        with (
            patch.object(
                host.help_intro_text._textbox, "count", return_value=(204,)
            ),
            patch.object(host.help_tabview, "winfo_height", return_value=600),
        ):
            host._fit_help_intro_height()
        self.assertEqual(int(float(host.help_intro_text.cget("height"))), 214)

        with (
            patch.object(
                host.help_intro_text._textbox, "count", return_value=(1000,)
            ),
            patch.object(host.help_tabview, "winfo_height", return_value=600),
        ):
            host._fit_help_intro_height()
        self.assertEqual(int(float(host.help_intro_text.cget("height"))), 330)

    def test_kofi_button_opens_browser_safely(self):
        with patch.object(
            help_tab.webbrowser, "open", return_value=True
        ) as opener:
            self.assertTrue(self.host._open_kofi())
        opener.assert_called_once_with(KOFI_URL, new=2)

        with patch.object(
            help_tab.webbrowser, "open", side_effect=OSError("no browser")
        ):
            self.assertFalse(self.host._open_kofi())


class TooltipDismissBindingTests(unittest.TestCase):
    def setUp(self):
        try:
            self.root = tkinter.Tk()
        except tkinter.TclError:
            self.skipTest("Tk is unavailable")
        self.root.withdraw()
        self.frame = tkinter.Frame(self.root)
        self.frame.pack()

    def tearDown(self):
        try:
            self.root.destroy()
        except tkinter.TclError:
            pass

    def _bind_script(self, sequence):
        return self.root.tk.call("bind", self.root._w, sequence) or ""

    def _add_labels(self, count, prefix):
        for index in range(count):
            label = tkinter.Label(self.frame, text=f"{prefix} {index}")
            label.pack()
            ToolTip(label, f"{prefix} tip {index}")

    def test_toplevel_dismiss_bindings_do_not_grow_with_tooltips(self):
        self._add_labels(3, "first")
        unmap_before = self._bind_script("<Unmap>")
        focus_before = self._bind_script("<FocusOut>")

        self._add_labels(40, "extra")

        self.assertEqual(self._bind_script("<Unmap>"), unmap_before)
        self.assertEqual(self._bind_script("<FocusOut>"), focus_before)
        self.assertLess(len(unmap_before), 1000)

    def test_hide_without_open_window_is_a_no_op(self):
        label = tkinter.Label(self.frame, text="x")
        label.pack()
        tooltip = ToolTip(label, "tip")

        tooltip._hide()

        self.assertIsNone(tooltip._window)


def gemini_ok_response(text):
    return FakeResponse(
        {"candidates": [{"content": {"parts": [{"text": text}]}}]}
    )


def gemini_error_response(status, message, api_status="ERROR"):
    return FakeResponse(
        {"error": {"code": status, "status": api_status, "message": message}},
        status_code=status,
    )


class GeminiErrorParsingTests(unittest.TestCase):
    def test_error_body_message_and_status_are_parsed(self):
        response = gemini_error_response(
            400, "API key not valid. Please pass a valid API key.", "INVALID_ARGUMENT"
        )
        with patch.object(
            llm_client.requests, "post", return_value=response
        ) as post:
            with self.assertRaises(llm_client.GeminiAPIError) as ctx:
                llm_client.request_generated_prompt(
                    "Gemini", "key", "gemini-2.5-pro", "USER"
                )
        error = ctx.exception
        self.assertEqual(error.status_code, 400)
        self.assertIn("Gemini API error 400", str(error))
        self.assertIn("INVALID_ARGUMENT", str(error))
        self.assertIn("API key not valid", str(error))
        self.assertEqual(post.call_count, 1)

    def test_503_error_body_is_surfaced_after_retries(self):
        response = gemini_error_response(
            503, "The model is overloaded.", "UNAVAILABLE"
        )
        with patch.object(
            llm_client.requests, "post", return_value=response
        ) as post:
            with self.assertRaises(llm_client.GeminiAPIError) as ctx:
                llm_client.request_generated_prompt(
                    "Gemini",
                    "key",
                    "gemini-2.5-pro",
                    "USER",
                    sleep_fn=lambda _delay: None,
                    jitter_fn=lambda low, high: 0.0,
                )
        self.assertIn("overloaded", str(ctx.exception))
        self.assertEqual(post.call_count, 4)


class GeminiRetryAndFallbackTests(unittest.TestCase):
    def test_transient_5xx_retries_with_exponential_backoff_and_jitter(self):
        responses = [
            gemini_error_response(503, "overloaded"),
            gemini_error_response(503, "overloaded"),
            gemini_error_response(503, "overloaded"),
            gemini_ok_response("a prompt"),
        ]
        sleeps, statuses = [], []
        with patch.object(
            llm_client.requests, "post", side_effect=responses
        ) as post:
            result = llm_client.request_generated_prompt(
                "Gemini",
                "key",
                "gemini-2.5-flash",
                "USER",
                status_callback=statuses.append,
                sleep_fn=sleeps.append,
                jitter_fn=lambda low, high: 0.5,
                return_model=True,
            )
        self.assertEqual(result, ("a prompt", None, 0, "gemini-2.5-flash"))
        self.assertEqual(post.call_count, 4)
        self.assertEqual([round(delay, 1) for delay in sleeps], [2.5, 4.5, 8.5])
        self.assertEqual(
            statuses,
            [
                "Gemini 503 overloaded, retrying (1/3)...",
                "Gemini 503 overloaded, retrying (2/3)...",
                "Gemini 503 overloaded, retrying (3/3)...",
            ],
        )

    def test_429_retries_once_then_fails_over(self):
        responses = [
            gemini_error_response(429, "quota exhausted"),
            gemini_error_response(429, "quota exhausted"),
            gemini_ok_response("fallback prompt"),
        ]
        sleeps, statuses = [], []
        with patch.object(
            llm_client.requests, "post", side_effect=responses
        ) as post:
            result = llm_client.request_generated_prompt(
                "Gemini",
                "key",
                "gemini-2.5-pro",
                "USER",
                fallback_models=["gemini-2.5-flash"],
                status_callback=statuses.append,
                sleep_fn=sleeps.append,
                jitter_fn=lambda low, high: 0.0,
                return_model=True,
            )
        self.assertEqual(result[0], "fallback prompt")
        self.assertEqual(result[3], "gemini-2.5-flash")
        self.assertEqual(post.call_count, 3)
        self.assertEqual([round(delay, 1) for delay in sleeps], [2.0])
        self.assertEqual(
            statuses,
            [
                "Gemini 429 rate limited, retrying (1/1)...",
                "Switching to fallback model gemini-2.5-flash...",
            ],
        )
        url_0 = post.call_args_list[0].args[0]
        url_2 = post.call_args_list[2].args[0]
        self.assertIn("models/gemini-2.5-pro:generateContent", url_0)
        self.assertIn("models/gemini-2.5-flash:generateContent", url_2)

    def test_400_and_404_fail_over_without_retry(self):
        for status in (400, 404):
            with self.subTest(status=status):
                responses = [
                    gemini_error_response(status, "bad request"),
                    gemini_ok_response("ok"),
                ]
                sleeps, statuses = [], []
                with patch.object(
                    llm_client.requests, "post", side_effect=responses
                ) as post:
                    result = llm_client.request_generated_prompt(
                        "Gemini",
                        "key",
                        "gemini-2.5-pro",
                        "USER",
                        fallback_models=["gemini-2.5-flash"],
                        status_callback=statuses.append,
                        sleep_fn=sleeps.append,
                        jitter_fn=lambda low, high: 0.0,
                        return_model=True,
                    )
                self.assertEqual(result[3], "gemini-2.5-flash")
                self.assertEqual(post.call_count, 2)
                self.assertEqual(sleeps, [])
                self.assertEqual(
                    statuses, ["Switching to fallback model gemini-2.5-flash..."]
                )

    def test_fatal_client_error_does_not_fail_over(self):
        with patch.object(
            llm_client.requests,
            "post",
            return_value=gemini_error_response(401, "unauthorized"),
        ) as post:
            with self.assertRaises(llm_client.GeminiAPIError):
                llm_client.request_generated_prompt(
                    "Gemini",
                    "key",
                    "gemini-2.5-pro",
                    "USER",
                    fallback_models=["gemini-2.5-flash"],
                    sleep_fn=lambda _delay: None,
                    jitter_fn=lambda low, high: 0.0,
                )
        self.assertEqual(post.call_count, 1)

    def test_fallback_prefers_flash_models_and_skips_pro(self):
        responses = [gemini_error_response(503, "overloaded")] * 4 + [
            gemini_ok_response("ok")
        ]
        with patch.object(
            llm_client.requests, "post", side_effect=responses
        ) as post:
            result = llm_client.request_generated_prompt(
                "Gemini",
                "key",
                "gemini-2.5-pro",
                "USER",
                fallback_models=[
                    "gemini-2.5-pro-aux",
                    "gemini-2.5-flash",
                    "gemini-2.5-flash-lite",
                ],
                sleep_fn=lambda _delay: None,
                jitter_fn=lambda low, high: 0.0,
                return_model=True,
            )
        self.assertEqual(result[3], "gemini-2.5-flash-lite")
        urls = [call.args[0] for call in post.call_args_list]
        self.assertIn("gemini-2.5-flash-lite", urls[-1])
        self.assertFalse(any("gemini-2.5-pro-aux" in url for url in urls))

    def test_fallback_is_limited_to_two_models(self):
        responses = [gemini_error_response(400, "bad")] * 5
        with patch.object(
            llm_client.requests, "post", side_effect=responses
        ) as post:
            with self.assertRaises(llm_client.GeminiAPIError):
                llm_client.request_generated_prompt(
                    "Gemini",
                    "key",
                    "gemini-2.5-pro",
                    "USER",
                    fallback_models=["gemini-a", "gemini-b", "gemini-c"],
                    sleep_fn=lambda _delay: None,
                    jitter_fn=lambda low, high: 0.0,
                )
        urls = [call.args[0] for call in post.call_args_list]
        self.assertEqual(len(urls), 3)
        self.assertFalse(any("gemini-c" in url for url in urls))

    def test_model_used_reported_for_primary_success(self):
        with patch.object(
            llm_client.requests, "post", return_value=gemini_ok_response("p")
        ):
            result = llm_client.request_generated_prompt(
                "Gemini",
                "key",
                "gemini-2.5-flash",
                "USER",
                return_model=True,
            )
        self.assertEqual(result, ("p", None, 0, "gemini-2.5-flash"))


class PreferredDefaultModelTests(unittest.TestCase):
    def test_prefers_flash_even_when_not_alphabetically_first(self):
        models = ["gemini-2.5-embedding", "gemini-2.5-flash", "gemini-2.5-pro"]
        self.assertEqual(
            model_catalog.preferred_default_model(models), "gemini-2.5-flash"
        )

    def test_prefers_standard_flash_over_flash_lite(self):
        models = ["gemini-2.5-flash-lite", "gemini-2.5-flash"]
        self.assertEqual(
            model_catalog.preferred_default_model(models), "gemini-2.5-flash"
        )

    def test_falls_back_to_flash_lite_when_only_lite_available(self):
        models = ["custom-a", "gemini-2.5-flash-lite", "gemini-2.5-pro"]
        self.assertEqual(
            model_catalog.preferred_default_model(models), "gemini-2.5-flash-lite"
        )

    def test_falls_back_to_first_model_when_no_flash_family(self):
        models = ["qwen-72b", "llama-3"]
        self.assertEqual(
            model_catalog.preferred_default_model(models), "qwen-72b"
        )

    def test_empty_list_returns_empty_string(self):
        self.assertEqual(model_catalog.preferred_default_model([]), "")


class _MenuRecorder:
    def __init__(self):
        self.values = None
        self.value = None

    def configure(self, **kwargs):
        if "values" in kwargs:
            self.values = list(kwargs["values"])

    def set(self, value):
        self.value = value

    def get(self):
        return self.value


class DefaultModelSelectionTests(unittest.TestCase):
    def _host(self, models):
        return SimpleNamespace(
            available_models={"Gemini": models, "Groq": [], LOCAL_ENGINE: []},
            api_model_menu=_MenuRecorder(),
            generator_selected_models={},
            saved_generator_api_model=None,
            saved_generator_api_engine=None,
            image_api_model_menu=_MenuRecorder(),
            vision_selected_models={},
            saved_vision_api_model=None,
            saved_vision_api_engine=None,
        )

    def test_set_api_model_options_selects_preferred_default(self):
        host = self._host(
            ["gemini-2.5-embedding", "gemini-2.5-flash", "gemini-2.5-pro"]
        )
        ModelSelectorMixin._set_api_model_options(host, "generator", "Gemini")
        self.assertEqual(host.api_model_menu.get(), "gemini-2.5-flash")
        self.assertEqual(
            host.generator_selected_models["Gemini"], "gemini-2.5-flash"
        )

    def test_saved_model_is_kept_over_preferred_default(self):
        host = self._host(
            ["gemini-2.5-embedding", "gemini-2.5-flash", "gemini-2.5-pro"]
        )
        host.saved_generator_api_model = "gemini-2.5-pro"
        host.saved_generator_api_engine = "Gemini"
        ModelSelectorMixin._set_api_model_options(host, "generator", "Gemini")
        self.assertEqual(host.api_model_menu.get(), "gemini-2.5-pro")


class EngineModelPersistenceTests(unittest.TestCase):
    def test_legacy_config_restores_active_generator_and_distinct_vision_model(self):
        config = {
            "engine": "Gemini",
            "selected_api_model": "gemini-3.5-flash",
            "selected_api_models": {
                "Gemini": "gemini-3.8-flash",
                "Groq": "",
                LOCAL_ENGINE: "",
            },
            "generator_engine": "Gemini",
            "generator_model": "gemini-3.5-flash",
            "vision_engine": LOCAL_ENGINE,
            "vision_model": "qwen-vl",
        }
        resolved = resolve_saved_engine_models(config)
        self.assertEqual(resolved["generator_engine"], "Gemini")
        self.assertEqual(resolved["vision_engine"], LOCAL_ENGINE)
        self.assertEqual(
            resolved["generator_selected_models"]["Gemini"], "gemini-3.5-flash"
        )
        self.assertEqual(
            resolved["vision_selected_models"][LOCAL_ENGINE], "qwen-vl"
        )

    def test_legacy_selected_api_model_used_when_no_models_map(self):
        config = {
            "engine": "Gemini",
            "selected_api_model": "gemini-3.5-flash",
            "selected_api_models": {},
        }
        resolved = resolve_saved_engine_models(config)
        self.assertEqual(
            resolved["generator_selected_models"]["Gemini"], "gemini-3.5-flash"
        )
        self.assertEqual(
            resolved["vision_selected_models"]["Gemini"], "gemini-3.5-flash"
        )

    def test_switching_to_local_preserves_gemini_selection_across_restart(self):
        config = {
            "gemini_api_key": "secret",
            "engine": "Gemini",
            "selected_api_model": "gemini-3.5-flash",
            "selected_api_models": {
                "Gemini": "gemini-3.8-flash",
                "Groq": "",
                LOCAL_ENGINE: "",
            },
            "generator_engine": "Gemini",
            "generator_model": "gemini-3.5-flash",
            "vision_engine": "Gemini",
            "vision_model": "gemini-3.5-flash-lite",
        }
        initial = resolve_saved_engine_models(config)
        payload = build_selection_payload(
            "Gemini",
            initial["generator_selected_models"],
            "gemini-3.5-flash",
            "Gemini",
            initial["vision_selected_models"],
            "gemini-3.5-flash-lite",
        )
        config.update(payload)
        payload = build_selection_payload(
            LOCAL_ENGINE,
            config["generator_selected_models"],
            "qwen3-local",
            "Gemini",
            config["vision_selected_models"],
            "gemini-3.5-flash-lite",
        )
        config.update(payload)
        self.assertEqual(config["engine"], LOCAL_ENGINE)
        self.assertEqual(config["generator_model"], "qwen3-local")
        self.assertEqual(
            config["selected_api_models"]["Gemini"], "gemini-3.5-flash"
        )

        restored = resolve_saved_engine_models(config)
        self.assertEqual(restored["generator_engine"], LOCAL_ENGINE)
        self.assertEqual(
            restored["generator_selected_models"]["Gemini"], "gemini-3.5-flash"
        )
        self.assertEqual(
            restored["generator_selected_models"][LOCAL_ENGINE], "qwen3-local"
        )
        self.assertNotEqual(
            restored["generator_selected_models"]["Gemini"], "gemini-3.8-flash"
        )

    def test_generator_and_vision_maps_do_not_clobber_each_other(self):
        config = {
            "engine": "Gemini",
            "generator_engine": "Gemini",
            "vision_engine": "Groq",
            "generator_selected_models": {
                "Gemini": "gemini-3.5-flash",
                "Groq": "",
                LOCAL_ENGINE: "qwen-gen",
            },
            "vision_selected_models": {
                "Gemini": "gemini-3.5-flash-lite",
                "Groq": "llama-vision",
                LOCAL_ENGINE: "qwen-vl",
            },
        }
        item = build_selection_payload(
            "Gemini",
            config["generator_selected_models"],
            "gemini-3.5-flash",
            "Groq",
            config["vision_selected_models"],
            "llama-vision",
        )
        self.assertEqual(
            item["generator_selected_models"]["Gemini"], "gemini-3.5-flash"
        )
        self.assertEqual(
            item["vision_selected_models"]["Gemini"], "gemini-3.5-flash-lite"
        )
        self.assertEqual(item["selected_api_model"], "gemini-3.5-flash")
        self.assertEqual(item["vision_model"], "llama-vision")
        self.assertEqual(item["generator_model"], "gemini-3.5-flash")
        self.assertEqual(
            item["vision_selected_models"][LOCAL_ENGINE], "qwen-vl"
        )
        self.assertEqual(
            item["generator_selected_models"][LOCAL_ENGINE], "qwen-gen"
        )

        restored = resolve_saved_engine_models(item)
        self.assertEqual(
            restored["generator_selected_models"]["Gemini"], "gemini-3.5-flash"
        )
        self.assertEqual(
            restored["vision_selected_models"]["Gemini"], "gemini-3.5-flash-lite"
        )
        self.assertEqual(
            restored["vision_selected_models"]["Groq"], "llama-vision"
        )

    def test_new_per_tab_maps_win_over_stale_legacy_keys(self):
        config = {
            "engine": LOCAL_ENGINE,
            "selected_api_models": {
                "Gemini": "gemini-3.8-flash",
                "Groq": "",
                LOCAL_ENGINE: "qwen-gen",
            },
            "generator_engine": LOCAL_ENGINE,
            "generator_model": "qwen-gen",
            "vision_engine": "Gemini",
            "vision_model": "gemini-3.5-flash-lite",
            "generator_selected_models": {
                "Gemini": "gemini-3.5-flash",
                "Groq": "",
                LOCAL_ENGINE: "qwen-gen",
            },
            "vision_selected_models": {
                "Gemini": "gemini-3.5-flash-lite",
                "Groq": "",
                LOCAL_ENGINE: "",
            },
        }
        resolved = resolve_saved_engine_models(config)
        self.assertEqual(
            resolved["generator_selected_models"]["Gemini"], "gemini-3.5-flash"
        )
        self.assertEqual(
            resolved["vision_selected_models"]["Gemini"], "gemini-3.5-flash-lite"
        )

    def test_placeholder_menu_does_not_erase_remembered_model(self):
        payload = build_selection_payload(
            "Gemini",
            {"Gemini": "gemini-3.5-flash"},
            MODEL_PLACEHOLDER,
            "Gemini",
            {"Gemini": "gemini-3.5-flash-lite"},
            MODEL_PLACEHOLDER,
        )
        self.assertEqual(
            payload["generator_selected_models"]["Gemini"], "gemini-3.5-flash"
        )
        self.assertEqual(payload["generator_model"], "gemini-3.5-flash")
        self.assertEqual(
            payload["vision_selected_models"]["Gemini"], "gemini-3.5-flash-lite"
        )
        self.assertEqual(payload["vision_model"], "gemini-3.5-flash-lite")

        resolved = resolve_saved_engine_models(
            {
                "engine": "Gemini",
                "generator_engine": "Gemini",
                "generator_model": MODEL_PLACEHOLDER,
                "generator_selected_models": {"Gemini": "gemini-3.5-flash"},
            }
        )
        self.assertEqual(
            resolved["generator_selected_models"]["Gemini"], "gemini-3.5-flash"
        )

    def test_selection_state_payload_syncs_maps_and_handlers_persist(self):
        host = SimpleNamespace(
            engine_menu=_MenuRecorder(),
            api_model_menu=_MenuRecorder(),
            image_engine_menu=_MenuRecorder(),
            image_api_model_menu=_MenuRecorder(),
            generator_selected_models={"Gemini": "gemini-3.5-flash"},
            vision_selected_models={"Gemini": "gemini-3.5-flash-lite"},
            config_data={"gemini_api_key": "keep-me"},
        )
        host._selection_state_payload = lambda: (
            ModelSelectorMixin._selection_state_payload(host)
        )
        host.engine_menu.set("Gemini")
        host.api_model_menu.set("gemini-3.5-flash")
        host.image_engine_menu.set("Gemini")
        host.image_api_model_menu.set("gemini-3.5-flash-lite")
        saved = {}
        with patch(
            "promptwriter.ui.model_selector.save_config",
            side_effect=lambda data: saved.update(data),
        ):
            result = ModelSelectorMixin._persist_selection_state(host)
        self.assertTrue(result)
        self.assertEqual(saved["gemini_api_key"], "keep-me")
        self.assertEqual(
            saved["generator_selected_models"]["Gemini"], "gemini-3.5-flash"
        )
        self.assertEqual(
            saved["vision_selected_models"]["Gemini"], "gemini-3.5-flash-lite"
        )
        self.assertEqual(host.config_data, saved)

        generator_host = SimpleNamespace(
            engine_menu=_MenuRecorder(),
            generator_selected_models={},
            _refresh_profile=Mock(),
            _persist_selection_state=Mock(),
        )
        generator_host.engine_menu.set("Gemini")
        ModelSelectorMixin._on_api_model_changed(
            generator_host, "gemini-3.5-flash"
        )
        self.assertEqual(
            generator_host.generator_selected_models["Gemini"],
            "gemini-3.5-flash",
        )
        generator_host._persist_selection_state.assert_called_once_with()

        image_host = SimpleNamespace(
            image_engine_menu=_MenuRecorder(),
            vision_selected_models={},
            _refresh_profile=Mock(),
            _persist_selection_state=Mock(),
        )
        image_host.image_engine_menu.set("Gemini")
        ModelSelectorMixin._on_image_api_model_changed(
            image_host, "gemini-3.5-flash-lite"
        )
        self.assertEqual(
            image_host.vision_selected_models["Gemini"],
            "gemini-3.5-flash-lite",
        )
        image_host._persist_selection_state.assert_called_once_with()

    def test_engine_handlers_persist_selection(self):
        for handler, changed in (
            ("_on_generator_engine_selected", "_on_engine_changed"),
            ("_on_image_engine_selected", "_on_image_engine_changed"),
        ):
            host = SimpleNamespace(
                _refresh_profile=Mock(),
                update_engine_color=Mock(),
                _persist_selection_state=Mock(),
            )
            setattr(host, changed, Mock())
            getattr(ModelSelectorMixin, handler)(host, LOCAL_ENGINE)
            getattr(host, changed).assert_called_once_with(
                LOCAL_ENGINE, sync_profile=True
            )
            host.update_engine_color.assert_called_once_with()
            host._persist_selection_state.assert_called_once_with()


class _FakeCancelEvent:
    def __init__(self, trigger_on_wait=True):
        self.wait_delays = []
        self.trigger_on_wait = trigger_on_wait
        self._set = False

    def is_set(self):
        return self._set

    def set(self):
        self._set = True

    def wait(self, timeout):
        self.wait_delays.append(timeout)
        if self.trigger_on_wait:
            self._set = True
            return True
        time.sleep(timeout)
        return self._set


class LlmCancellationTests(unittest.TestCase):
    def test_cancel_before_request_raises_without_http_call(self):
        cancel_event = threading.Event()
        cancel_event.set()
        with patch.object(llm_client.requests, "post") as post:
            with self.assertRaises(llm_client.GenerationCancelled):
                llm_client.request_generated_prompt(
                    "Groq",
                    "key",
                    "model",
                    "USER",
                    cancel_event=cancel_event,
                )
        post.assert_not_called()

    def test_gemini_retry_backoff_wait_is_interrupted_by_cancel(self):
        cancel_event = _FakeCancelEvent()
        messages = []
        sleep_fn = Mock(side_effect=AssertionError("sleep should be cancelled"))
        response = FakeResponse(
            {
                "error": {
                    "code": 503,
                    "status": "UNAVAILABLE",
                    "message": "The model is overloaded.",
                }
            },
            status_code=503,
        )
        with patch.object(llm_client.requests, "post", return_value=response) as post:
            with self.assertRaises(llm_client.GenerationCancelled):
                llm_client.request_generated_prompt(
                    "Gemini",
                    "key",
                    "gemini-3.5-flash",
                    "USER",
                    fallback_models=["gemini-3.5-flash-lite"],
                    status_callback=messages.append,
                    sleep_fn=sleep_fn,
                    jitter_fn=lambda _min, _max: 0.0,
                    cancel_event=cancel_event,
                )
        self.assertEqual(post.call_count, 1)
        self.assertEqual(cancel_event.wait_delays, [2.0])
        sleep_fn.assert_not_called()
        self.assertEqual(messages, ["Gemini 503 overloaded, retrying (1/3)..."])

    def test_429_retry_wait_is_interrupted_by_cancel(self):
        cancel_event = _FakeCancelEvent()
        response = FakeResponse(
            {"error": {"code": 429, "message": "quota reached"}},
            status_code=429,
        )
        with patch.object(llm_client.requests, "post", return_value=response):
            with self.assertRaises(llm_client.GenerationCancelled):
                llm_client.request_generated_prompt(
                    "Gemini",
                    "key",
                    "gemini-3.5-flash",
                    "USER",
                    sleep_fn=Mock(),
                    jitter_fn=lambda _min, _max: 0.5,
                    cancel_event=cancel_event,
                )
        self.assertEqual(cancel_event.wait_delays, [2.5])

    def test_real_backoff_wait_stops_promptly_when_cancelled(self):
        cancel_event = threading.Event()
        response = FakeResponse(
            {"error": {"code": 503, "status": "UNAVAILABLE"}},
            status_code=503,
        )

        def cancel_later():
            time.sleep(0.05)
            cancel_event.set()

        canceller = threading.Thread(target=cancel_later, daemon=True)
        canceller.start()
        started = time.time()
        with patch.object(
            llm_client, "GEMINI_5XX_BACKOFF_SECONDS", (30.0,)
        ), patch.object(llm_client.requests, "post", return_value=response):
            with self.assertRaises(llm_client.GenerationCancelled):
                llm_client.request_generated_prompt(
                    "Gemini",
                    "key",
                    "gemini-3.5-flash",
                    "USER",
                    jitter_fn=lambda _min, _max: 0.0,
                    cancel_event=cancel_event,
                )
        canceller.join(1)
        self.assertLess(time.time() - started, 1.5)

    def test_cancel_after_http_response_is_ignored(self):
        cancel_event = threading.Event()

        def post_and_cancel(*_args, **_kwargs):
            cancel_event.set()
            return chat_response("late prompt")

        with patch.object(
            llm_client.requests, "post", side_effect=post_and_cancel
        ):
            with self.assertRaises(llm_client.GenerationCancelled):
                llm_client.request_generated_prompt(
                    LOCAL_ENGINE,
                    "local-key",
                    "local-model",
                    "USER",
                    base_url="http://127.0.0.1:1234",
                    cancel_event=cancel_event,
                )

    def test_cancel_during_gemini_error_skips_fallback_model(self):
        cancel_event = threading.Event()

        def post_and_cancel(*_args, **_kwargs):
            cancel_event.set()
            return FakeResponse(
                {"error": {"code": 400, "message": "bad request"}},
                status_code=400,
            )

        with patch.object(
            llm_client.requests, "post", side_effect=post_and_cancel
        ) as post:
            with self.assertRaises(llm_client.GenerationCancelled):
                llm_client.request_generated_prompt(
                    "Gemini",
                    "key",
                    "gemini-3.5-flash",
                    "USER",
                    fallback_models=["gemini-3.5-flash-lite"],
                    cancel_event=cancel_event,
                )
        self.assertEqual(post.call_count, 1)


class _FakeWidget:
    def __init__(self, **options):
        self.options = {"state": "normal", "text": ""}
        self.options.update(options)

    def configure(self, **kwargs):
        self.options.update(kwargs)

    def cget(self, key):
        return self.options.get(key)

    def get(self, *_args):
        return ""


class _FakeText:
    def __init__(self):
        self.text = ""
        self.state = "disabled"

    def configure(self, **kwargs):
        if "state" in kwargs:
            self.state = kwargs["state"]

    def delete(self, *_args):
        self.text = ""

    def insert(self, *_args):
        self.text = _args[-1]

    def get(self, *_args):
        return self.text


class _FakeGeneratorCancelHost(GeneratorTabMixin):
    def __init__(self):
        self.generate_button = _FakeWidget(
            state="normal", text="Generate Prompt"
        )
        self.status_label = _FakeWidget(text="Ready")
        self.time_label = _FakeWidget(text="Time: --")
        self.quota_label = _FakeWidget(text="Quota: N/A")
        self.output_text = _FakeText()
        self.errors = []
        self.after_jobs = []

    def after(self, _delay, callback, *args):
        self.after_jobs.append((callback, args))

    def flush_after(self):
        jobs, self.after_jobs = self.after_jobs, []
        for callback, args in jobs:
            callback(*args)

    def set_retry_status(self, message, context, cancel_event=None):
        if cancel_event is not None and not self._is_generation_current(
            context, cancel_event
        ):
            return
        self.status_label.configure(text=message, text_color="orange")

    def handle_generation_error(
        self, error_msg, context, elapsed=None, engine=None, cancel_event=None
    ):
        if cancel_event is not None and not self._is_generation_current(
            context, cancel_event
        ):
            return False
        self._finish_generation(context, cancel_event)
        self.errors.append(error_msg)
        self.generate_button.configure(text="Generate Prompt", state="normal")
        self.status_label.configure(text="Generation failed", text_color="red")
        return True

    def _free_external_vram_in_worker(self, _context):
        pass

    def _auto_unload_lm_studio_model(self):
        pass

    def _update_quota_label(self, *_args):
        pass

    def _refresh_history(self):
        pass


class _FakeImageCancelHost(ImagePromptTabMixin):
    def __init__(self):
        self.generate_image_prompt_button = _FakeWidget(
            state="normal", text="Generate Prompt from Image"
        )
        self.select_image_button = _FakeWidget(state="normal", text="Select Image")
        self.image_status_label = _FakeWidget(text="Ready")
        self.image_time_label = _FakeWidget(text="Time: --")
        self.image_quota_label = _FakeWidget(text="Quota: N/A")
        self.image_output_text = _FakeText()
        self._image_drop_targets = ()
        self._image_selection_locked = False
        self.errors = []
        self.after_jobs = []

    def after(self, _delay, callback, *args):
        self.after_jobs.append((callback, args))

    def flush_after(self):
        jobs, self.after_jobs = self.after_jobs, []
        for callback, args in jobs:
            callback(*args)

    def set_retry_status(self, message, context, cancel_event=None):
        if cancel_event is not None and not self._is_generation_current(
            context, cancel_event
        ):
            return
        self.image_status_label.configure(text=message, text_color="orange")

    def handle_generation_error(
        self, error_msg, context, elapsed=None, engine=None, cancel_event=None
    ):
        if cancel_event is not None and not self._is_generation_current(
            context, cancel_event
        ):
            return False
        self._finish_generation(context, cancel_event)
        self._set_image_selection_locked(False)
        self.errors.append(error_msg)
        self.generate_image_prompt_button.configure(
            text="Generate Prompt from Image", state="normal"
        )
        self.image_status_label.configure(
            text="Generation failed", text_color="red"
        )
        return True

    def _free_external_vram_in_worker(self, _context):
        pass

    def _auto_unload_lm_studio_model(self):
        pass

    def _update_quota_label(self, *_args):
        pass

    def _refresh_history(self):
        pass


class GenerationCancelControlTests(unittest.TestCase):
    def test_generator_stop_toggle_cancels_active_generation(self):
        host = _FakeGeneratorCancelHost()
        cancel_event = host._begin_generation("generator")
        host.generate_button.configure(text="Stop", state="normal")
        host._generate_prompt()
        self.assertTrue(cancel_event.is_set())
        self.assertIsNone(host._generation_cancel_event("generator"))
        self.assertEqual(host.generate_button.options["text"], "Generate Prompt")
        self.assertEqual(host.generate_button.options["state"], "normal")
        self.assertEqual(
            host.status_label.options["text"], "Generation cancelled."
        )
        self.assertEqual(host.errors, [])

    def test_generator_worker_cancel_during_request_resets_ui(self):
        host = _FakeGeneratorCancelHost()
        cancel_event = host._begin_generation("generator")
        host.generate_button.configure(text="Stop", state="normal")
        started = threading.Event()

        def fake_request(*_args, **kwargs):
            started.set()
            if not kwargs.get("cancel_event").wait(2):
                raise AssertionError("cancel was not signalled")
            raise llm_client.GenerationCancelled("Generation cancelled.")

        with patch.object(
            generator_tab, "request_generated_prompt", side_effect=fake_request
        ) as request:
            worker = threading.Thread(
                target=host._generation_worker,
                args=(
                    "Groq",
                    "key",
                    "model",
                    {"system": "", "user": "idea"},
                    "idea",
                    {"temperature": 0.7, "auto_unload": False},
                    True,
                    False,
                    None,
                    cancel_event,
                ),
            )
            worker.start()
            self.assertTrue(started.wait(2))
            self.assertTrue(host._cancel_generator_generation())
            worker.join(2)
        self.assertFalse(worker.is_alive())
        host.flush_after()
        self.assertEqual(request.call_args.kwargs["cancel_event"], cancel_event)
        self.assertEqual(host.errors, [])
        self.assertEqual(host.generate_button.options["text"], "Generate Prompt")
        self.assertEqual(host.generate_button.options["state"], "normal")
        self.assertEqual(
            host.status_label.options["text"], "Generation cancelled."
        )
        self.assertEqual(host.output_text.text, "")

    def test_generator_late_worker_callbacks_are_ignored(self):
        host = _FakeGeneratorCancelHost()
        cancel_event = host._begin_generation("generator")
        host._cancel_generator_generation()
        host._on_generation_success(
            "late prompt",
            "Groq",
            None,
            0,
            0.1,
            "idea",
            {"temperature": 0.7},
            "model",
            True,
            "model",
            cancel_event,
        )
        host._on_generation_error("Groq", "late failure", 0.1, cancel_event)
        host.set_retry_status("late retry", "generator", cancel_event)
        self.assertEqual(host.output_text.text, "")
        self.assertEqual(host.errors, [])
        self.assertEqual(
            host.status_label.options["text"], "Generation cancelled."
        )

        new_event = host._begin_generation("generator")
        host.generate_button.configure(text="Stop", state="normal")
        host._on_generation_success(
            "stale prompt",
            "Groq",
            None,
            0,
            0.1,
            "idea",
            {"temperature": 0.7},
            "model",
            True,
            "model",
            cancel_event,
        )
        host._on_generation_error("Groq", "stale failure", 0.1, cancel_event)
        self.assertEqual(host.output_text.text, "")
        self.assertEqual(host.errors, [])
        self.assertEqual(host.generate_button.options["text"], "Stop")
        self.assertIs(host._generation_cancel_event("generator"), new_event)

    def test_image_stop_toggle_cancels_active_generation(self):
        host = _FakeImageCancelHost()
        cancel_event = host._begin_generation("image")
        host.generate_image_prompt_button.configure(text="Stop", state="normal")
        host._generate_image_prompt()
        self.assertTrue(cancel_event.is_set())
        self.assertIsNone(host._generation_cancel_event("image"))
        self.assertEqual(
            host.generate_image_prompt_button.options["text"],
            "Generate Prompt from Image",
        )
        self.assertEqual(host.select_image_button.options["state"], "normal")
        self.assertEqual(
            host.image_status_label.options["text"], "Generation cancelled."
        )
        self.assertEqual(host.errors, [])

    def test_image_worker_cancel_during_request_resets_ui(self):
        host = _FakeImageCancelHost()
        cancel_event = host._begin_generation("image")
        host.generate_image_prompt_button.configure(text="Stop", state="normal")
        started = threading.Event()

        def fake_request(*_args, **kwargs):
            started.set()
            if not kwargs.get("cancel_event").wait(2):
                raise AssertionError("cancel was not signalled")
            raise llm_client.GenerationCancelled("Generation cancelled.")

        with patch.object(
            image_tab, "optimize_image_for_api", return_value="image-data"
        ), patch.object(
            image_tab, "request_generated_prompt", side_effect=fake_request
        ) as request:
            worker = threading.Thread(
                target=host._image_generation_worker,
                args=(
                    "Groq",
                    "key",
                    "vision-model",
                    {"system": "", "user": "describe"},
                    "image.png",
                    "",
                    0.1,
                    False,
                    "context",
                    {"temperature": 0.1, "auto_unload": False},
                    True,
                    False,
                    None,
                    cancel_event,
                ),
            )
            worker.start()
            self.assertTrue(started.wait(2))
            self.assertTrue(host._cancel_image_generation())
            worker.join(2)
        self.assertFalse(worker.is_alive())
        host.flush_after()
        self.assertEqual(request.call_args.kwargs["cancel_event"], cancel_event)
        self.assertEqual(host.errors, [])
        self.assertEqual(
            host.generate_image_prompt_button.options["text"],
            "Generate Prompt from Image",
        )
        self.assertEqual(
            host.generate_image_prompt_button.options["state"], "normal"
        )
        self.assertEqual(
            host.image_status_label.options["text"], "Generation cancelled."
        )
        self.assertEqual(host.image_output_text.text, "")

    def test_image_late_success_callback_is_ignored(self):
        host = _FakeImageCancelHost()
        cancel_event = host._begin_generation("image")
        host._cancel_image_generation()
        host._on_image_generation_success(
            "late prompt",
            "Groq",
            None,
            0,
            0.1,
            "context",
            {"temperature": 0.1},
            "vision-model",
            "image.png",
            True,
            "vision-model",
            cancel_event,
        )
        self.assertEqual(host.image_output_text.text, "")
        self.assertEqual(
            host.image_status_label.options["text"], "Generation cancelled."
        )


class GeminiFetchFastTests(unittest.TestCase):
    def test_fetch_issues_no_per_model_pings(self):
        listed = [
            SimpleNamespace(
                name="models/gemini-2.5-flash",
                supported_actions=["generateContent"],
            ),
            SimpleNamespace(
                name="models/gemini-2.5-pro",
                supported_actions=["generateContent"],
            ),
        ]

        def generate_content(**_kwargs):
            raise AssertionError("per-model ping is not allowed during fetch")

        fake_genai = SimpleNamespace(
            Client=lambda api_key: SimpleNamespace(
                models=SimpleNamespace(
                    list=lambda: list(listed),
                    generate_content=generate_content,
                )
            )
        )
        fake_google = SimpleNamespace(genai=fake_genai)

        with patch.dict(
            "sys.modules", {"google": fake_google, "google.genai": fake_genai}
        ):
            models, message = model_catalog.fetch_provider_models("Gemini", "key")

        self.assertIsNone(message)
        self.assertEqual(models, ["gemini-2.5-flash", "gemini-2.5-pro"])


class _ConfigureRecorder:
    def __init__(self, state=None):
        self.calls = []
        self.options = {}
        self.state = state

    def configure(self, **kwargs):
        self.calls.append(kwargs)
        self.options.update(kwargs)
        if "state" in kwargs:
            self.state = kwargs["state"]


class _ValueStub:
    def __init__(self, value=""):
        self.value = value

    def get(self):
        return self.value

    def set(self, value):
        self.value = value


class _TextStub:
    def __init__(self, content=""):
        self.content = content

    def get(self, _start="1.0", _end="end"):
        return self.content

    def delete(self, _start, _end):
        self.content = ""

    def insert(self, _index, text):
        self.content += text


class AtomicJsonStorageTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_write_json_replaces_without_leaving_temp_files(self):
        path = self.root / "data.json"
        app_files.write_json(path, {"first": 1})
        app_files.write_json(path, {"second": 2})

        self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"second": 2})
        self.assertEqual([item.name for item in self.root.iterdir()], ["data.json"])

    def test_failed_replace_preserves_existing_json_and_cleans_temp(self):
        path = self.root / "config.json"
        path.write_text('{"old": true}', encoding="utf-8")
        with patch.object(
            app_files.os, "replace", side_effect=OSError("replace failed")
        ):
            with self.assertRaises(OSError):
                app_files.write_json(path, {"new": 1})

        self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"old": True})
        self.assertEqual([item.name for item in self.root.iterdir()], ["config.json"])

    def test_corrupt_config_loads_defaults_and_quarantines_original(self):
        path = self.root / "config.json"
        corrupt = '{"gemini_api_key": "key",'
        path.write_text(corrupt, encoding="utf-8")

        with patch.object(config_store, "CONFIG_PATH", path):
            loaded = config_store.load_config()

        self.assertEqual(loaded["gemini_api_key"], "")
        self.assertEqual(loaded["lm_studio_base_url"], "http://127.0.0.1:1234")
        backup = self.root / "config.json.corrupt.bak"
        self.assertTrue(backup.is_file())
        self.assertEqual(backup.read_text(encoding="utf-8"), corrupt)
        self.assertEqual(json.loads(path.read_text(encoding="utf-8")), loaded)

    def test_wrong_type_config_is_quarantined_and_replaced(self):
        path = self.root / "config.json"
        corrupt = '["not", "a", "dict"]'
        path.write_text(corrupt, encoding="utf-8")

        with patch.object(config_store, "CONFIG_PATH", path):
            loaded = config_store.load_config()

        self.assertIsInstance(loaded, dict)
        backup = self.root / "config.json.corrupt.bak"
        self.assertEqual(backup.read_text(encoding="utf-8"), corrupt)
        self.assertIn("generator_selected_models", loaded)

    def test_repeated_corruption_creates_unique_backups(self):
        path = self.root / "config.json"
        with patch.object(config_store, "CONFIG_PATH", path):
            path.write_text("{bad", encoding="utf-8")
            config_store.load_config()
            path.write_text("[]", encoding="utf-8")
            config_store.load_config()

        self.assertEqual(
            (self.root / "config.json.corrupt.bak").read_text(encoding="utf-8"),
            "{bad",
        )
        self.assertEqual(
            (self.root / "config.json.corrupt.2.bak").read_text(encoding="utf-8"),
            "[]",
        )

    def test_read_json_safe_handles_os_error_without_crashing(self):
        default = []
        with patch.object(
            app_files, "read_json", side_effect=OSError("permission denied")
        ):
            result = app_files.read_json_safe(self.root / "missing.json", default)

        self.assertEqual(result, [])
        result.append("mutated")
        self.assertEqual(default, [])

    def test_corrupt_profile_store_is_backed_up_before_new_save(self):
        path = self.root / "model_profiles.json"
        corrupt = '{"Gemini":'
        path.write_text(corrupt, encoding="utf-8")
        with patch.object(profile_store, "MODEL_PROFILES_PATH", path):
            self.assertEqual(profile_store.load_profiles(), {})
            profile_store.save_profile(
                "Gemini", "gemini-test", "text", {"temperature": 0.4}
            )
            profile = profile_store.get_profile("Gemini", "gemini-test", "text")

        self.assertEqual(profile["temperature"], 0.4)
        backup = self.root / "model_profiles.json.corrupt.bak"
        self.assertEqual(backup.read_text(encoding="utf-8"), corrupt)

    def test_corrupt_list_json_is_recovered_as_empty_list(self):
        path = self.root / "cameras.json"
        corrupt = '["50mm",'
        path.write_text(corrupt, encoding="utf-8")

        self.assertEqual(app_files.read_json_safe(path, []), [])
        self.assertEqual(
            (self.root / "cameras.json.corrupt.bak").read_text(encoding="utf-8"),
            corrupt,
        )
        self.assertEqual(json.loads(path.read_text(encoding="utf-8")), [])


class PromptNameValidationTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.text_dir = self.root / "system_prompts"
        self.vision_dir = self.root / "system_prompts_vision"
        self.text_dir.mkdir()
        self.vision_dir.mkdir()
        self.dir_patches = (
            patch.object(settings_tab, "SYSTEM_PROMPTS_DIR", self.text_dir),
            patch.object(
                settings_tab, "VISION_SYSTEM_PROMPTS_DIR", self.vision_dir
            ),
        )
        for patcher in self.dir_patches:
            patcher.start()

    def tearDown(self):
        for patcher in reversed(self.dir_patches):
            patcher.stop()
        self.temp_dir.cleanup()

    def _host(self, name):
        host = SettingsTabMixin()
        host.settings_status = _ConfigureRecorder()
        host.prompt_name_menu = _ValueStub(name)
        host.vision_prompt_name_menu = _ValueStub(name)
        host.prompt_editor = _TextStub()
        host.vision_prompt_editor = _TextStub()
        host.refreshes = []
        host._refresh_prompt_name_options = lambda: host.refreshes.append("names")
        host._refresh_generator_options = lambda: host.refreshes.append("options")
        return host

    def test_prompt_name_safety_helper(self):
        for valid in ("single_prompt", "My Prompt 1.2", "prompt-name", "日本語"):
            self.assertTrue(is_valid_prompt_name(valid), valid)
        for invalid in (
            "",
            "   ",
            ".",
            "..",
            "../secret",
            "..\\secret",
            "sub/dir",
            "sub\\dir",
            "bad:name",
            "bad*name",
            "bad\nname",
        ):
            self.assertFalse(is_valid_prompt_name(invalid), repr(invalid))

    def test_load_and_delete_reject_traversal_names(self):
        secret = self.root / "secret.txt"
        secret.write_text("do not touch", encoding="utf-8")
        for unsafe_name in ("../secret", "..\\secret", ".."):
            with self.subTest(unsafe_name=unsafe_name):
                host = self._host(unsafe_name)
                SettingsTabMixin._load_prompt(host, "text")
                self.assertEqual(
                    host.settings_status.options.get("text"), PROMPT_NAME_ERROR
                )
                self.assertEqual(host.prompt_editor.content, "")

                with patch.object(
                    settings_tab.messagebox, "askyesno"
                ) as ask_yes_no:
                    SettingsTabMixin._delete_prompt(host, "text")
                ask_yes_no.assert_not_called()
                self.assertEqual(
                    host.settings_status.options.get("text"), PROMPT_NAME_ERROR
                )
        self.assertEqual(secret.read_text(encoding="utf-8"), "do not touch")

    def test_save_prompt_rejects_traversal_names(self):
        host = self._host("../evil")
        host.prompt_editor.content = "new prompt"
        with patch.object(settings_tab.messagebox, "askyesno") as ask_yes_no:
            SettingsTabMixin._save_prompt(host, "text")

        ask_yes_no.assert_not_called()
        self.assertFalse((self.root / "evil.txt").exists())
        self.assertEqual(
            host.settings_status.options.get("text"), PROMPT_NAME_ERROR
        )

    def test_valid_prompt_load_and_delete_still_work(self):
        prompt_path = self.text_dir / "GoodPrompt.txt"
        prompt_path.write_text("Loaded instructions\n", encoding="utf-8")
        host = self._host("GoodPrompt")

        SettingsTabMixin._load_prompt(host, "text")
        self.assertEqual(host.prompt_editor.content, "Loaded instructions\n")

        with patch.object(settings_tab.messagebox, "askyesno", return_value=True):
            SettingsTabMixin._delete_prompt(host, "text")

        self.assertFalse(prompt_path.exists())
        self.assertEqual(host.prompt_name_menu.get(), "")
        self.assertEqual(host.prompt_editor.content, "")
        self.assertEqual(host.refreshes, ["names", "options"])
        self.assertEqual(
            host.settings_status.options.get("text"), "Deleted GoodPrompt.txt"
        )


class SettingsSaveTests(unittest.TestCase):
    def _host(self, config_data=None, lm_url="http://127.0.0.1:1234"):
        host = SettingsTabMixin()
        host.config_data = (
            dict(config_data) if config_data is not None else {}
        )
        host.gemini_key_entry = _ValueStub("gem-key")
        host.groq_key_entry = _ValueStub("groq-key")
        host.lm_studio_url_entry = _ValueStub(lm_url)
        host.comfyui_url_entry = _ValueStub("http://127.0.0.1:8188")
        host.forge_url_entry = _ValueStub("http://127.0.0.1:7860")
        host.available_models = {
            "Gemini": ["gemini-2.5-flash"],
            "Groq": [],
            LOCAL_ENGINE: [],
        }
        host.settings_status = _ConfigureRecorder()
        host.after_calls = []
        host._refresh_lm_studio_status = lambda: None
        host.after = lambda delay, callback, *args: host.after_calls.append(
            (delay, callback, args)
        )
        host._collect_ui_state = lambda: {"force_single_line": True}
        host._selection_state_payload = lambda: {
            "engine": "Gemini",
            "selected_api_model": "gemini-2.5-flash",
            "selected_api_models": {
                "Gemini": "gemini-2.5-flash",
                "Groq": "",
                LOCAL_ENGINE: "",
            },
            "generator_engine": "Gemini",
            "generator_model": "gemini-2.5-flash",
            "vision_engine": "Groq",
            "vision_model": "",
            "generator_selected_models": {
                "Gemini": "gemini-2.5-flash",
                "Groq": "",
                LOCAL_ENGINE: "",
            },
            "vision_selected_models": {
                "Gemini": "",
                "Groq": "",
                LOCAL_ENGINE: "",
            },
        }
        return host

    def test_save_settings_preserves_existing_and_unknown_keys(self):
        host = self._host(
            {
                "gemini_api_key": "old-key",
                "custom_future_key": {"nested": [1, 2]},
                "legacy_feature_flag": True,
            },
            lm_url="http://127.0.0.1:9999",
        )
        with patch.object(settings_tab, "save_config") as save_config:
            host._save_settings()

        saved = save_config.call_args.args[0]
        self.assertEqual(saved["custom_future_key"], {"nested": [1, 2]})
        self.assertTrue(saved["legacy_feature_flag"])
        self.assertEqual(saved["gemini_api_key"], "gem-key")
        self.assertEqual(saved["lm_studio_base_url"], "http://127.0.0.1:9999")
        self.assertEqual(saved["ui_state"], {"force_single_line": True})
        self.assertEqual(host.config_data["custom_future_key"], {"nested": [1, 2]})
        self.assertEqual(len(host.after_calls), 1)

    def test_save_settings_failure_does_not_mutate_in_memory_config(self):
        original = {
            "gemini_api_key": "old-key",
            "custom_future_key": "keep-me",
        }
        host = self._host(original)
        with patch.object(
            settings_tab, "save_config", side_effect=OSError("disk full")
        ):
            host._save_settings()

        self.assertEqual(host.config_data, original)
        self.assertIn(
            "Could not save settings", host.settings_status.options["text"]
        )
        self.assertEqual(host.after_calls, [])

    def test_save_settings_rejects_malformed_lm_studio_urls(self):
        for malformed in (
            "http://127.0.0.1:abc",
            "http://127.0.0.1:99999",
            "http://[::1",
            "not a url",
            "ftp://127.0.0.1:1234",
        ):
            with self.subTest(url=malformed):
                host = self._host({"custom": "keep"}, lm_url=malformed)
                with patch.object(settings_tab, "save_config") as save_config:
                    host._save_settings()

                save_config.assert_not_called()
                self.assertIn(
                    "valid LM Studio URL",
                    host.settings_status.options["text"],
                )
                self.assertEqual(host.config_data, {"custom": "keep"})
                self.assertEqual(host.after_calls, [])


class _ModelFetchHost(ModelSelectorMixin):
    def __init__(
        self,
        available_models,
        generator_models=None,
        vision_models=None,
    ):
        self.available_models = available_models
        self.engine_menu = _ValueStub("Gemini")
        self.image_engine_menu = _ValueStub("Gemini")
        self.api_model_menu = _MenuRecorder()
        self.image_api_model_menu = _MenuRecorder()
        self.api_model_menu.configure(values=[MODEL_PLACEHOLDER])
        self.api_model_menu.set(MODEL_PLACEHOLDER)
        self.image_api_model_menu.configure(values=[MODEL_PLACEHOLDER])
        self.image_api_model_menu.set(MODEL_PLACEHOLDER)
        self.generator_selected_models = dict(generator_models or {})
        self.vision_selected_models = dict(vision_models or {})
        self.saved_generator_api_model = None
        self.saved_generator_api_engine = None
        self.saved_vision_api_model = None
        self.saved_vision_api_engine = None
        self.generator_fetch_button = _ConfigureRecorder()
        self.image_fetch_button = _ConfigureRecorder()
        self.status_label = _ConfigureRecorder()
        self.image_status_label = _ConfigureRecorder()
        self.profile_refreshes = []

    def _refresh_profile(self, mode, sync_temperature=None):
        self.profile_refreshes.append((mode, sync_temperature))


class ModelFetchFailureTests(unittest.TestCase):
    def test_failed_fetch_preserves_cached_options_and_selection(self):
        cached = ["gemini-2.5-flash", "gemini-2.5-pro"]
        host = _ModelFetchHost(
            {"Gemini": list(cached), "Groq": [], LOCAL_ENGINE: []},
            generator_models={"Gemini": "gemini-2.5-pro"},
            vision_models={"Gemini": "gemini-2.5-flash"},
        )

        host._on_models_error("Gemini", RuntimeError("offline"), "generator")

        self.assertEqual(host.available_models["Gemini"], cached)
        self.assertEqual(host.api_model_menu.values, cached)
        self.assertEqual(host.api_model_menu.get(), "gemini-2.5-pro")
        self.assertEqual(host.image_api_model_menu.values, cached)
        self.assertEqual(host.image_api_model_menu.get(), "gemini-2.5-flash")
        self.assertIn(
            "Could not fetch Gemini models: offline",
            host.status_label.options["text"],
        )
        self.assertEqual(host.generator_fetch_button.state, "normal")
        self.assertEqual(host.image_fetch_button.state, "normal")
        self.assertIn(("text", False), host.profile_refreshes)
        self.assertIn(("vision", False), host.profile_refreshes)

    def test_empty_fetch_result_preserves_cached_options_and_selection(self):
        cached = ["gemini-2.5-flash"]
        host = _ModelFetchHost(
            {"Gemini": list(cached), "Groq": [], LOCAL_ENGINE: []},
            generator_models={"Gemini": "gemini-2.5-flash"},
            vision_models={"Gemini": "gemini-2.5-flash"},
        )

        host._on_models_fetched(
            "Gemini", [], "No Gemini models were returned.", "generator"
        )

        self.assertEqual(host.available_models["Gemini"], cached)
        self.assertEqual(host.api_model_menu.values, cached)
        self.assertEqual(host.api_model_menu.get(), "gemini-2.5-flash")
        self.assertEqual(host.image_api_model_menu.values, cached)
        self.assertIn(
            "No Gemini models were returned.",
            host.status_label.options["text"],
        )

    def test_failed_fetch_without_cached_models_keeps_placeholder(self):
        host = _ModelFetchHost(
            {"Gemini": [], "Groq": [], LOCAL_ENGINE: []}
        )

        host._on_models_error("Gemini", RuntimeError("offline"), "generator")

        self.assertEqual(host.api_model_menu.values, [MODEL_PLACEHOLDER])
        self.assertEqual(host.api_model_menu.get(), MODEL_PLACEHOLDER)
        self.assertEqual(host.image_api_model_menu.values, [MODEL_PLACEHOLDER])
        self.assertEqual(host.image_api_model_menu.get(), MODEL_PLACEHOLDER)


class _InvalidJsonResponse(FakeResponse):
    def __init__(self, status_code=200):
        super().__init__(None, status_code=status_code)

    def json(self):
        raise ValueError("Expecting value")


class GeminiMalformedResponseTests(unittest.TestCase):
    def test_thought_parts_are_filtered_from_generated_prompt(self):
        response = FakeResponse(
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": "secret reasoning", "thought": True},
                                {"text": "visible part"},
                                {"text": "final prompt", "thought": False},
                            ]
                        }
                    }
                ]
            }
        )
        with patch.object(llm_client.requests, "post", return_value=response):
            result = llm_client.request_generated_prompt(
                "Gemini", "key", "gemini-2.5-flash", "USER"
            )

        self.assertEqual(result, "visible part\nfinal prompt")
        self.assertNotIn("secret reasoning", result)

    def test_malformed_200_retries_then_fails_over(self):
        responses = [_InvalidJsonResponse() for _ in range(4)] + [
            gemini_ok_response("fallback prompt")
        ]
        sleeps, statuses = [], []
        with patch.object(
            llm_client.requests, "post", side_effect=responses
        ) as post:
            result = llm_client.request_generated_prompt(
                "Gemini",
                "key",
                "gemini-2.5-pro",
                "USER",
                fallback_models=["gemini-2.5-flash"],
                status_callback=statuses.append,
                sleep_fn=sleeps.append,
                jitter_fn=lambda low, high: 0.0,
                return_model=True,
            )

        self.assertEqual(result[0], "fallback prompt")
        self.assertEqual(result[3], "gemini-2.5-flash")
        self.assertEqual(post.call_count, 5)
        self.assertEqual(sleeps, [2.0, 4.0, 8.0])
        self.assertEqual(
            statuses,
            [
                "Gemini invalid response, retrying (1/3)...",
                "Gemini invalid response, retrying (2/3)...",
                "Gemini invalid response, retrying (3/3)...",
                "Switching to fallback model gemini-2.5-flash...",
            ],
        )

    def test_empty_or_blocked_200_payloads_retry_then_fail_over(self):
        bad_payloads = (
            {"candidates": []},
            {"candidates": ["not a dict"]},
            {"candidates": [{"content": "not a dict"}]},
            {"candidates": [{"content": {"parts": []}}]},
            {"candidates": [{"content": {"parts": [{"text": "   "}]}}]},
            {"promptFeedback": {"blockReason": "SAFETY"}},
        )
        for bad_payload in bad_payloads:
            with self.subTest(payload=bad_payload):
                responses = [
                    FakeResponse(bad_payload) for _ in range(4)
                ] + [gemini_ok_response("fallback prompt")]
                sleeps = []
                with patch.object(
                    llm_client.requests, "post", side_effect=responses
                ) as post:
                    result = llm_client.request_generated_prompt(
                        "Gemini",
                        "key",
                        "gemini-2.5-pro",
                        "USER",
                        fallback_models=["gemini-2.5-flash"],
                        sleep_fn=sleeps.append,
                        jitter_fn=lambda low, high: 0.0,
                        return_model=True,
                    )

                self.assertEqual(result[0], "fallback prompt")
                self.assertEqual(result[3], "gemini-2.5-flash")
                self.assertEqual(post.call_count, 5)
                self.assertEqual(sleeps, [2.0, 4.0, 8.0])

    def test_malformed_200_without_fallback_raises_gemini_api_error(self):
        responses = [_InvalidJsonResponse() for _ in range(4)]
        sleeps = []
        with patch.object(
            llm_client.requests, "post", side_effect=responses
        ) as post:
            with self.assertRaises(llm_client.GeminiAPIError) as ctx:
                llm_client.request_generated_prompt(
                    "Gemini",
                    "key",
                    "gemini-2.5-pro",
                    "USER",
                    sleep_fn=sleeps.append,
                    jitter_fn=lambda low, high: 0.0,
                )

        self.assertEqual(post.call_count, 4)
        self.assertEqual(sleeps, [2.0, 4.0, 8.0])
        self.assertIn("invalid response", str(ctx.exception))

    def test_blocked_prompt_feedback_message_reaches_final_error(self):
        responses = [
            FakeResponse({"promptFeedback": {"blockReason": "SAFETY"}})
            for _ in range(4)
        ]
        with patch.object(
            llm_client.requests, "post", side_effect=responses
        ):
            with self.assertRaises(llm_client.GeminiAPIError) as ctx:
                llm_client.request_generated_prompt(
                    "Gemini",
                    "key",
                    "gemini-2.5-pro",
                    "USER",
                    sleep_fn=lambda _delay: None,
                    jitter_fn=lambda low, high: 0.0,
                )

        self.assertIn("Gemini blocked the request: SAFETY.", str(ctx.exception))


class ProfileFiniteNumberTests(unittest.TestCase):
    def test_non_finite_profile_numbers_fall_back_to_defaults(self):
        expected = profile_store.default_profile(LOCAL_ENGINE, "text")
        profile = profile_store.merge_profile(
            {
                "temperature": float("nan"),
                "top_p": float("inf"),
                "presence_penalty": float("-inf"),
                "min_p": float("nan"),
                "repeat_penalty": float("inf"),
            },
            LOCAL_ENGINE,
            "text",
        )

        self.assertEqual(profile, expected)

    def test_non_finite_presence_penalty_is_not_sent_in_request_kwargs(self):
        kwargs = profile_store.profile_request_kwargs(
            "Groq",
            {
                "temperature": 0.5,
                "top_p": 0.9,
                "max_tokens": 100,
                "presence_penalty": float("nan"),
            },
        )

        self.assertNotIn("presence_penalty", kwargs)

    def test_non_finite_values_in_profile_file_use_defaults(self):
        with tempfile.TemporaryDirectory() as temp_name:
            path = Path(temp_name) / "model_profiles.json"
            path.write_text(
                '{"Local (LM Studio)": {"model": {"text": '
                '{"temperature": NaN, "top_p": Infinity}}}}',
                encoding="utf-8",
            )
            with patch.object(profile_store, "MODEL_PROFILES_PATH", path):
                profile = profile_store.get_profile(
                    LOCAL_ENGINE, "model", "text"
                )

        self.assertEqual(profile["temperature"], 0.7)
        self.assertEqual(profile["top_p"], 0.95)


class _LMStatusHost(LMStudioMixin):
    def __init__(self):
        self._closing = False
        self._lm_studio_status_check_in_progress = True
        self.scheduled = []

    def _schedule_ui(self, delay, callback, *args):
        self.scheduled.append((delay, callback, args))


class LmStudioSafetyTests(unittest.TestCase):
    def test_lm_studio_endpoint_handles_supported_and_malformed_urls(self):
        cases = (
            ("http://127.0.0.1:1234", "127.0.0.1:1234"),
            ("https://localhost", "localhost"),
            ("http://127.0.0.1:abc", "http://127.0.0.1:abc"),
            ("http://127.0.0.1:99999", "http://127.0.0.1:99999"),
            ("http://[::1", "http://[::1"),
        )
        for url, expected in cases:
            with self.subTest(url=url):
                with patch.object(
                    lm_studio_panel,
                    "get_lm_studio_base_url",
                    return_value=url,
                ):
                    self.assertEqual(lm_studio_endpoint(), expected)

    def test_describe_error_handles_malformed_url_without_raising(self):
        with patch.object(
            lm_studio_panel,
            "get_lm_studio_base_url",
            return_value="http://127.0.0.1:abc",
        ):
            message = describe_lm_studio_error(
                requests.exceptions.ConnectionError("offline")
            )

        self.assertTrue(message.startswith("Offline"), message)
        self.assertIn("http://127.0.0.1:abc", message)

    def test_status_worker_clears_flag_on_connection_error(self):
        host = _LMStatusHost()
        with patch.object(
            lm_studio_panel,
            "get_lm_studio_loaded_models",
            side_effect=requests.exceptions.ConnectionError("down"),
        ), patch.object(
            lm_studio_panel,
            "get_lm_studio_base_url",
            return_value="http://127.0.0.1:abc",
        ):
            host._lm_studio_status_worker()

        self.assertFalse(host._lm_studio_status_check_in_progress)
        self.assertEqual(len(host.scheduled), 1)
        _, callback, args = host.scheduled[0]
        self.assertEqual(callback.__name__, "_finish_lm_studio_status_refresh")
        self.assertIn("Offline", args[0])
        self.assertEqual(args[1], "red")

    def test_status_worker_clears_flag_in_finally_when_schedule_fails(self):
        host = _LMStatusHost()
        host._schedule_ui = Mock(side_effect=RuntimeError("window closed"))
        with patch.object(
            lm_studio_panel, "get_lm_studio_loaded_models", return_value=[]
        ):
            with self.assertRaises(RuntimeError):
                host._lm_studio_status_worker()

        self.assertFalse(host._lm_studio_status_check_in_progress)

    def test_status_worker_handles_unexpected_errors_and_clears_flag(self):
        host = _LMStatusHost()
        with patch.object(
            lm_studio_panel,
            "get_lm_studio_loaded_models",
            side_effect=RuntimeError("boom"),
        ):
            host._lm_studio_status_worker()

        self.assertFalse(host._lm_studio_status_check_in_progress)
        self.assertEqual(host.scheduled[0][2][0], "boom")
        self.assertEqual(host.scheduled[0][2][1], "red")

    def test_lm_studio_url_validation_helper(self):
        self.assertTrue(is_valid_lm_studio_url("http://127.0.0.1:1234"))
        self.assertTrue(is_valid_lm_studio_url("https://localhost"))
        for malformed in (
            "http://127.0.0.1:abc",
            "http://[::1",
            "http://127.0.0.1:99999",
            "not a url",
            "ftp://127.0.0.1:1234",
        ):
            with self.subTest(url=malformed):
                self.assertFalse(is_valid_lm_studio_url(malformed))


class _AfterWidget:
    def __init__(self, closing=False, error=None):
        self._closing = closing
        self.error = error
        self.calls = []

    def after(self, delay, callback, *args):
        if self.error is not None:
            raise self.error
        self.calls.append((delay, callback, args))


class ClosingSafeSchedulingTests(unittest.TestCase):
    def test_schedule_ui_callback_skips_closing_and_swallows_tk_errors(self):
        callback = lambda: None
        open_widget = _AfterWidget()
        self.assertTrue(schedule_ui_callback(open_widget, 50, callback, 1))
        self.assertEqual(open_widget.calls, [(50, callback, (1,))])

        closing_widget = _AfterWidget(closing=True)
        self.assertFalse(schedule_ui_callback(closing_widget, 0, callback))
        self.assertEqual(closing_widget.calls, [])

        for error in (
            RuntimeError("main thread is not in main loop"),
            tkinter.TclError("application has been destroyed"),
            ValueError("invalid command name"),
        ):
            with self.subTest(error=type(error).__name__):
                widget = _AfterWidget(error=error)
                self.assertFalse(schedule_ui_callback(widget, 0, callback))

    def test_mixin_schedule_ui_skips_after_when_closing(self):
        host = _FakeGeneratorCancelHost()
        host._closing = True
        self.assertFalse(host._schedule_ui(0, lambda: None))
        self.assertEqual(host.after_jobs, [])

    def test_generator_worker_error_during_teardown_does_not_schedule_tk(self):
        host = _FakeGeneratorCancelHost()
        host._closing = True
        cancel_event = host._begin_generation("generator")
        with patch.object(
            generator_tab,
            "request_generated_prompt",
            side_effect=requests.exceptions.ConnectionError("down"),
        ):
            host._generation_worker(
                "Groq",
                "key",
                "model",
                {"system": "", "user": "idea"},
                "idea",
                {"temperature": 0.7, "auto_unload": False},
                True,
                False,
                None,
                cancel_event,
            )
        self.assertEqual(host.after_jobs, [])
        self.assertEqual(host.errors, [])

    def test_model_fetch_worker_skips_ui_callback_when_closing(self):
        host = _ModelFetchHost({"Gemini": []})
        host._closing = True
        host.after = Mock(side_effect=AssertionError("should not schedule"))
        with patch(
            "promptwriter.ui.model_selector.fetch_provider_models",
            return_value=(["gemini-2.5-flash"], None),
        ):
            host._fetch_models_worker("Gemini", "key", "generator")
        host.after.assert_not_called()


class LocalGenerationCoordinatorTests(unittest.TestCase):
    def test_register_claim_and_owner_token_behavior(self):
        coordinator = LocalGenerationCoordinator()
        token = object()
        coordinator.register(token)
        self.assertTrue(coordinator.has_active())
        self.assertEqual(coordinator.claim_unload(), "active")
        self.assertIsNone(coordinator.claim_unload(owner_token=token))
        self.assertEqual(coordinator.claim_unload(owner_token=token), "busy")
        self.assertEqual(coordinator.claim_unload(), "active")
        coordinator.unregister(token)
        self.assertEqual(coordinator.claim_unload(), "busy")
        coordinator.finish_unload()
        self.assertFalse(coordinator.has_active())
        self.assertIsNone(coordinator.claim_unload())
        coordinator.finish_unload()

    def test_wait_for_unload_wakes_after_finish(self):
        coordinator = LocalGenerationCoordinator()
        self.assertIsNone(coordinator.claim_unload())
        finished = threading.Event()

        def wait():
            coordinator.wait_for_unload()
            finished.set()

        worker = threading.Thread(target=wait, daemon=True)
        worker.start()
        try:
            self.assertFalse(finished.wait(0.1))
            coordinator.finish_unload()
            self.assertTrue(finished.wait(1))
        finally:
            coordinator.finish_unload()
            worker.join(1)

    def test_wait_for_unload_is_cancellable(self):
        coordinator = LocalGenerationCoordinator()
        self.assertIsNone(coordinator.claim_unload())
        cancel_event = threading.Event()
        cancel_event.set()
        try:
            with self.assertRaises(llm_client.GenerationCancelled):
                coordinator.wait_for_unload(cancel_event)
        finally:
            coordinator.finish_unload()

    def test_lazy_coordinator_is_shared_per_host(self):
        host = SimpleNamespace()
        first = get_local_generation_coordinator(host)
        second = get_local_generation_coordinator(host)
        self.assertIs(first, second)


class LmStudioApiCancellationTests(unittest.TestCase):
    def test_pre_cancelled_ensure_model_loaded_makes_no_http_calls(self):
        cancel_event = threading.Event()
        cancel_event.set()
        with patch.object(lm_studio_api.requests, "get") as get, patch.object(
            lm_studio_api.requests, "post"
        ) as post:
            with self.assertRaises(llm_client.GenerationCancelled):
                lm_studio_api.ensure_model_loaded(
                    "local-model", context_length=8192, cancel_event=cancel_event
                )
        get.assert_not_called()
        post.assert_not_called()

    def test_cancel_after_models_get_prevents_load_request(self):
        cancel_event = threading.Event()
        models = FakeResponse(
            {
                "models": [
                    {
                        "key": "local-model",
                        "display_name": "Local Model",
                        "loaded_instances": [],
                    }
                ]
            }
        )

        def fake_get(*_args, **_kwargs):
            cancel_event.set()
            return models

        with patch.object(
            lm_studio_api.requests, "get", side_effect=fake_get
        ), patch.object(lm_studio_api.requests, "post") as post:
            with self.assertRaises(llm_client.GenerationCancelled):
                lm_studio_api.ensure_model_loaded(
                    "local-model",
                    context_length=4096,
                    cancel_event=cancel_event,
                )
        post.assert_not_called()

    def test_cancel_during_unload_stops_before_next_instance(self):
        cancel_event = threading.Event()
        models = FakeResponse(
            {
                "models": [
                    {
                        "key": "local-model",
                        "display_name": "Local Model",
                        "loaded_instances": [],
                    },
                    {
                        "key": "other-model",
                        "display_name": "Other Model",
                        "loaded_instances": [
                            {"id": "other-1"},
                            {"id": "other-2"},
                        ],
                    },
                ]
            }
        )

        def fake_post(*_args, **_kwargs):
            cancel_event.set()
            return FakeResponse({})

        with patch.object(
            lm_studio_api.requests, "get", return_value=models
        ), patch.object(
            lm_studio_api.requests, "post", side_effect=fake_post
        ) as post:
            with self.assertRaises(llm_client.GenerationCancelled):
                lm_studio_api.ensure_model_loaded(
                    "local-model",
                    context_length=None,
                    cancel_event=cancel_event,
                )
        self.assertEqual(post.call_count, 1)

    def test_load_model_cancellation_before_and_after_request(self):
        cancel_event = threading.Event()
        cancel_event.set()
        with patch.object(lm_studio_api.requests, "post") as post:
            with self.assertRaises(llm_client.GenerationCancelled):
                lm_studio_api.load_model(
                    "local-model", context_length=4096, cancel_event=cancel_event
                )
        post.assert_not_called()

        cancel_during = threading.Event()

        def fake_post(*_args, **_kwargs):
            cancel_during.set()
            return FakeResponse({})

        with patch.object(
            lm_studio_api.requests, "post", side_effect=fake_post
        ) as post:
            with self.assertRaises(llm_client.GenerationCancelled):
                lm_studio_api.load_model(
                    "local-model",
                    context_length=4096,
                    cancel_event=cancel_during,
                )
        self.assertEqual(post.call_count, 1)

    def test_pre_cancelled_unload_makes_no_http_calls(self):
        cancel_event = threading.Event()
        cancel_event.set()
        with patch.object(lm_studio_api.requests, "get") as get, patch.object(
            lm_studio_api.requests, "post"
        ) as post:
            with self.assertRaises(llm_client.GenerationCancelled):
                lm_studio_api.unload_lm_studio_models(cancel_event=cancel_event)
        get.assert_not_called()
        post.assert_not_called()


class _VRAMWorkerHost(VRAMMixin, GenerationCancelMixin):
    def __init__(self):
        self.events = {"generator": None, "image": None}
        self.statuses = []

    def _generation_cancel_event(self, context):
        return self.events.get(context)

    def _schedule_ui(self, _delay, callback, *args):
        callback(*args)
        return True

    def _set_generation_status(self, context, text, color):
        self.statuses.append((context, text, color))


class WorkerPreflightCancellationTests(unittest.TestCase):
    def test_external_vram_worker_cancelled_during_release_wait(self):
        cancel_event = _FakeCancelEvent(trigger_on_wait=True)
        host = _VRAMWorkerHost()
        host.events["generator"] = cancel_event
        with patch.object(
            vram_ui, "free_external_vram_from_config", return_value=["model"]
        ):
            with self.assertRaises(llm_client.GenerationCancelled):
                host._free_external_vram_in_worker("generator")
        self.assertEqual(
            cancel_event.wait_delays, [vram_ui.VRAM_RELEASE_WAIT_SECONDS]
        )
        self.assertEqual(
            host.statuses,
            [("generator", "Unloading ComfyUI / Forge Neo VRAM...", "gray")],
        )

    def test_external_vram_worker_pre_cancelled_skips_unloading(self):
        cancel_event = threading.Event()
        cancel_event.set()
        host = _VRAMWorkerHost()
        host.events["generator"] = cancel_event
        with patch.object(
            vram_ui, "free_external_vram_from_config"
        ) as free_vram:
            with self.assertRaises(llm_client.GenerationCancelled):
                host._free_external_vram_in_worker("generator")
        free_vram.assert_not_called()
        self.assertEqual(host.statuses, [])

    def test_external_vram_worker_normal_path_reports_generating(self):
        host = _VRAMWorkerHost()
        host.events["generator"] = threading.Event()
        with patch.object(
            vram_ui, "free_external_vram_from_config", return_value=[]
        ):
            self.assertEqual(host._free_external_vram_in_worker("generator"), [])
        self.assertEqual(
            host.statuses,
            [
                ("generator", "Unloading ComfyUI / Forge Neo VRAM...", "gray"),
                ("generator", "Generating...", "gray"),
            ],
        )

    def test_generator_local_worker_cancelled_during_ensure_model_loaded(self):
        host = _FakeGeneratorCancelHost()
        cancel_event = host._begin_generation("generator")
        host._register_local_generation(cancel_event)

        def fake_ensure(_model, context_length=None, cancel_event=None):
            cancel_event.set()
            return False

        with patch.object(
            generator_tab, "ensure_model_loaded", side_effect=fake_ensure
        ) as ensure, patch.object(
            generator_tab, "request_generated_prompt"
        ) as request:
            host._generation_worker(
                LOCAL_ENGINE,
                "local-key",
                "local-model",
                {"system": "", "user": "idea"},
                "idea",
                {
                    "temperature": 0.7,
                    "auto_unload": False,
                    "context_length": None,
                },
                True,
                False,
                None,
                cancel_event,
            )
        ensure.assert_called_once()
        request.assert_not_called()
        self.assertFalse(host._has_active_local_generation())
        self.assertEqual(len(host.after_jobs), 1)
        host.flush_after()
        self.assertEqual(
            host.status_label.options["text"], "Generation cancelled."
        )
        self.assertIsNone(host._generation_cancel_event("generator"))

    def test_generator_worker_waits_for_in_progress_unload_before_loading(self):
        host = _FakeGeneratorCancelHost()
        coordinator = get_local_generation_coordinator(host)
        self.assertIsNone(coordinator.claim_unload())
        cancel_event = host._begin_generation("generator")
        host._register_local_generation(cancel_event)
        ensure_called = threading.Event()

        def fake_ensure(*_args, **_kwargs):
            ensure_called.set()
            return False

        worker = threading.Thread(
            target=host._generation_worker,
            args=(
                LOCAL_ENGINE,
                "local-key",
                "local-model",
                {"system": "", "user": "idea"},
                "idea",
                {
                    "temperature": 0.7,
                    "auto_unload": False,
                    "context_length": None,
                },
                True,
                False,
                None,
                cancel_event,
            ),
        )
        try:
            with patch.object(
                generator_tab, "ensure_model_loaded", side_effect=fake_ensure
            ) as ensure, patch.object(
                generator_tab,
                "request_generated_prompt",
                return_value=("prompt", None, 0, "local-model"),
            ):
                worker.start()
                self.assertFalse(ensure_called.wait(0.15))
                coordinator.finish_unload()
                worker.join(2)
                self.assertFalse(worker.is_alive())
                self.assertTrue(ensure_called.is_set())
                ensure.assert_called_once()
        finally:
            coordinator.finish_unload()
            coordinator.unregister(cancel_event)
            worker.join(1)

    def test_generator_worker_unregisters_own_token_before_auto_unload(self):
        host = _FakeGeneratorCancelHost()
        cancel_event = host._begin_generation("generator")
        host._register_local_generation(cancel_event)
        observed = []

        def fake_auto_unload():
            observed.append(host._has_active_local_generation())

        host._auto_unload_lm_studio_model = fake_auto_unload
        with patch.object(
            generator_tab, "ensure_model_loaded", return_value=False
        ), patch.object(
            generator_tab,
            "request_generated_prompt",
            return_value=("prompt", None, 0, "local-model"),
        ):
            host._generation_worker(
                LOCAL_ENGINE,
                "local-key",
                "local-model",
                {"system": "", "user": "idea"},
                "idea",
                {
                    "temperature": 0.7,
                    "auto_unload": True,
                    "context_length": None,
                },
                True,
                False,
                None,
                cancel_event,
            )
        self.assertEqual(observed, [False])
        self.assertFalse(host._has_active_local_generation())
        self.assertEqual(len(host.after_jobs), 1)

    def test_image_worker_cancelled_after_optimize_skips_request(self):
        host = _FakeImageCancelHost()
        cancel_event = host._begin_generation("image")
        host._register_local_generation(cancel_event)

        def fake_optimize(_path):
            cancel_event.set()
            return "image-data"

        with patch.object(
            image_tab, "ensure_model_loaded", return_value=False
        ), patch.object(
            image_tab, "optimize_image_for_api", side_effect=fake_optimize
        ) as optimize, patch.object(
            image_tab, "request_generated_prompt"
        ) as request:
            host._image_generation_worker(
                LOCAL_ENGINE,
                "local-key",
                "vision-model",
                {"system": "", "user": "describe"},
                "image.png",
                "",
                0.1,
                False,
                "context",
                {
                    "temperature": 0.1,
                    "auto_unload": False,
                    "context_length": None,
                },
                True,
                False,
                None,
                cancel_event,
            )
        optimize.assert_called_once_with("image.png")
        request.assert_not_called()
        self.assertFalse(host._has_active_local_generation())
        host.flush_after()
        self.assertEqual(
            host.image_status_label.options["text"], "Generation cancelled."
        )
        self.assertEqual(host.select_image_button.options["state"], "normal")

    def test_image_worker_cancelled_while_waiting_for_unload(self):
        host = _FakeImageCancelHost()
        cancel_event = host._begin_generation("image")
        host._register_local_generation(cancel_event)
        with patch.object(
            host,
            "_wait_for_lm_studio_unload",
            side_effect=llm_client.GenerationCancelled("Generation cancelled."),
        ), patch.object(image_tab, "optimize_image_for_api") as optimize:
            host._image_generation_worker(
                LOCAL_ENGINE,
                "local-key",
                "local-model",
                {"system": "", "user": "describe"},
                "image.png",
                "",
                0.1,
                False,
                "context",
                {
                    "temperature": 0.1,
                    "auto_unload": False,
                    "context_length": None,
                },
                True,
                False,
                None,
                cancel_event,
            )
        optimize.assert_not_called()
        self.assertFalse(host._has_active_local_generation())
        host.flush_after()
        self.assertEqual(
            host.image_status_label.options["text"], "Generation cancelled."
        )


class _LayoutWidget(_FakeWidget):
    def __init__(self, **options):
        super().__init__(**options)
        self.grid_calls = 0
        self.grid_remove_calls = 0

    def grid(self):
        self.grid_calls += 1

    def grid_remove(self):
        self.grid_remove_calls += 1


class _LMUnloadHost(LMStudioMixin, GenerationCancelMixin):
    def __init__(self):
        self._closing = False
        self._lm_studio_unload_lock = threading.Lock()
        self._lm_studio_status_check_in_progress = False
        self.engine_menu = _ValueStub(LOCAL_ENGINE)
        self.image_engine_menu = _ValueStub(LOCAL_ENGINE)
        self.generator_auto_unload_checkbox = _LayoutWidget()
        self.image_auto_unload_checkbox = _LayoutWidget()
        self.generator_clear_vram_button = _LayoutWidget()
        self.image_clear_vram_button = _LayoutWidget()
        self.generator_lm_studio_status_label = _LayoutWidget(text="")
        self.image_lm_studio_status_label = _LayoutWidget(text="")
        self.after_jobs = []

    def after(self, delay, callback, *args):
        self.after_jobs.append((delay, callback, args))

    def flush_after(self):
        jobs, self.after_jobs = self.after_jobs, []
        for _delay, callback, args in jobs:
            callback(*args)

    def _schedule_generator_controls_sync(self):
        pass


class LmStudioUnloadCoordinationTests(unittest.TestCase):
    def test_manual_unload_blocked_while_local_generation_active(self):
        host = _LMUnloadHost()
        token = object()
        host._register_local_generation(token)
        try:
            with patch.object(
                lm_studio_panel.threading, "Thread"
            ) as thread_cls, patch.object(
                lm_studio_panel, "unload_lm_studio_models"
            ) as unload:
                host._clear_lm_studio_vram()
            thread_cls.assert_not_called()
            unload.assert_not_called()
            self.assertIn(
                UNLOAD_BLOCKED_BY_GENERATION_STATUS,
                host.generator_lm_studio_status_label.options["text"],
            )
            self.assertEqual(
                host.generator_lm_studio_status_label.options["text_color"],
                "orange",
            )
            self.assertEqual(
                host.generator_clear_vram_button.options["state"], "normal"
            )
        finally:
            host._unregister_local_generation(token)

    def test_manual_unload_worker_rechecks_active_generation_race(self):
        host = _LMUnloadHost()
        token = object()
        host._register_local_generation(token)
        try:
            with patch.object(
                lm_studio_panel, "unload_lm_studio_models"
            ) as unload:
                host._clear_lm_studio_vram_worker()
            unload.assert_not_called()
            host.flush_after()
            self.assertIn(
                UNLOAD_BLOCKED_BY_GENERATION_STATUS,
                host.image_lm_studio_status_label.options["text"],
            )
            self.assertEqual(
                host.generator_clear_vram_button.options["state"], "normal"
            )
        finally:
            host._unregister_local_generation(token)
        coordinator = get_local_generation_coordinator(host)
        self.assertIsNone(coordinator.claim_unload())
        coordinator.finish_unload()

    def test_manual_unload_worker_success_updates_status_and_controls(self):
        host = _LMUnloadHost()
        with patch.object(
            lm_studio_panel, "unload_lm_studio_models"
        ) as unload, patch.object(
            lm_studio_panel, "get_lm_studio_loaded_models", return_value=[]
        ):
            host._clear_lm_studio_vram_worker()
            unload.assert_called_once_with()
            host.flush_after()
        self.assertEqual(
            host.generator_lm_studio_status_label.options["text"],
            "LM Studio Status: Empty",
        )
        self.assertEqual(
            host.generator_lm_studio_status_label.options["text_color"], "gray"
        )
        self.assertEqual(
            host.image_clear_vram_button.options["state"], "normal"
        )
        coordinator = get_local_generation_coordinator(host)
        self.assertIsNone(coordinator.claim_unload())
        coordinator.finish_unload()

    def test_manual_unload_worker_failure_shows_status_and_releases_claim(self):
        host = _LMUnloadHost()
        with patch.object(
            lm_studio_panel,
            "unload_lm_studio_models",
            side_effect=requests.exceptions.ConnectionError("down"),
        ), patch.object(
            lm_studio_panel, "get_lm_studio_loaded_models"
        ) as loaded, patch.object(
            lm_studio_panel,
            "get_lm_studio_base_url",
            return_value="http://127.0.0.1:1234",
        ):
            host._clear_lm_studio_vram_worker()
            loaded.assert_not_called()
            host.flush_after()
        self.assertIn(
            "Unload failed: Offline",
            host.generator_lm_studio_status_label.options["text"],
        )
        self.assertEqual(
            host.generator_lm_studio_status_label.options["text_color"], "red"
        )
        coordinator = get_local_generation_coordinator(host)
        self.assertIsNone(coordinator.claim_unload())
        coordinator.finish_unload()

    def test_manual_unload_worker_waits_when_another_unload_is_busy(self):
        host = _LMUnloadHost()
        coordinator = get_local_generation_coordinator(host)
        self.assertIsNone(coordinator.claim_unload())
        finished = threading.Event()
        with patch.object(
            lm_studio_panel, "unload_lm_studio_models"
        ) as unload:
            worker = threading.Thread(
                target=lambda: (
                    host._clear_lm_studio_vram_worker(),
                    finished.set(),
                ),
                daemon=True,
            )
            worker.start()
            try:
                self.assertFalse(finished.wait(0.1))
                unload.assert_not_called()
            finally:
                coordinator.finish_unload()
                worker.join(1)
            self.assertTrue(finished.is_set())
        host.flush_after()
        self.assertEqual(
            host.generator_clear_vram_button.options["state"], "normal"
        )
        self.assertEqual(
            host.image_clear_vram_button.options["state"], "normal"
        )

    def test_auto_unload_skipped_while_other_tab_generation_is_active(self):
        host = _LMUnloadHost()
        token = object()
        host._register_local_generation(token)
        try:
            with patch.object(
                lm_studio_panel, "unload_lm_studio_models"
            ) as unload:
                self.assertFalse(host._auto_unload_lm_studio_model())
            unload.assert_not_called()
            self.assertTrue(host.after_jobs)
            self.assertEqual(
                host.after_jobs[-1][1].__name__, "_refresh_lm_studio_status"
            )
        finally:
            host._unregister_local_generation(token)
        with patch.object(
            lm_studio_panel, "unload_lm_studio_models"
        ) as unload:
            self.assertTrue(host._auto_unload_lm_studio_model())
            unload.assert_called_once_with()
        coordinator = get_local_generation_coordinator(host)
        self.assertIsNone(coordinator.claim_unload())
        coordinator.finish_unload()

    def test_image_generation_blocks_generator_auto_unload_until_finished(self):
        host = _LMUnloadHost()
        image_event = host._begin_generation("image")
        host._register_local_generation(image_event)
        with patch.object(
            lm_studio_panel, "unload_lm_studio_models"
        ) as unload:
            self.assertFalse(host._auto_unload_lm_studio_model())
        unload.assert_not_called()
        host._unregister_local_generation(image_event)
        host._finish_generation("image", image_event)
        with patch.object(
            lm_studio_panel, "unload_lm_studio_models"
        ) as unload:
            self.assertTrue(host._auto_unload_lm_studio_model())
            unload.assert_called_once_with()
        coordinator = get_local_generation_coordinator(host)
        self.assertIsNone(coordinator.claim_unload())
        coordinator.finish_unload()

    def test_auto_unload_skipped_when_manual_unload_in_progress(self):
        host = _LMUnloadHost()
        coordinator = get_local_generation_coordinator(host)
        self.assertIsNone(coordinator.claim_unload())
        try:
            with patch.object(
                lm_studio_panel, "unload_lm_studio_models"
            ) as unload:
                self.assertFalse(host._auto_unload_lm_studio_model())
            unload.assert_not_called()
        finally:
            coordinator.finish_unload()

    def test_auto_unload_failure_reports_error_and_releases_claim(self):
        host = _LMUnloadHost()
        with patch.object(
            lm_studio_panel,
            "unload_lm_studio_models",
            side_effect=RuntimeError("boom"),
        ):
            self.assertFalse(host._auto_unload_lm_studio_model())
        self.assertEqual(
            host.after_jobs[-1][1].__name__, "_set_lm_studio_status"
        )
        self.assertIn("Unload failed: boom", host.after_jobs[-1][2][0])
        self.assertEqual(host.after_jobs[-1][2][1], "red")
        coordinator = get_local_generation_coordinator(host)
        self.assertIsNone(coordinator.claim_unload())
        coordinator.finish_unload()


class _DropTargetRecorder:
    def __init__(self):
        self.unregister_calls = 0
        self.register_calls = []

    def drop_target_unregister(self):
        self.unregister_calls += 1

    def drop_target_register(self, kind):
        self.register_calls.append(kind)


class _ImageGenerationLockHost(_FakeImageCancelHost):
    def __init__(self):
        super().__init__()
        self.image_context_text = _TextStub("context")
        self.image_engine_menu = _ValueStub("Groq")
        self.image_api_model_menu = _ValueStub("vision-model")
        self.image_target_model_menu = _ValueStub("Model")
        self.image_lora_menu = _ValueStub("None")
        self.lora_profiles = []
        self._selected_image_path = "image.png"
        self._selected_image = None
        self.auto_unload_var = _ValueStub(False)
        self.force_single_line_var = _ValueStub(True)
        self.vision_profile = {}
        self.vision_temp_var = _ValueStub(0.1)


class ImageSelectionLockTests(unittest.TestCase):
    def test_lock_disables_button_and_drop_targets_and_unlocks(self):
        host = _FakeImageCancelHost()
        target = _DropTargetRecorder()
        host._image_drop_targets = (target,)
        host._set_image_selection_locked(True)
        self.assertEqual(host.select_image_button.options["state"], "disabled")
        self.assertEqual(target.unregister_calls, 1)
        self.assertEqual(target.register_calls, [])
        host._set_image_selection_locked(False)
        self.assertEqual(host.select_image_button.options["state"], "normal")
        self.assertEqual(target.register_calls, [DND_FILES])

    def test_lock_tolerates_targets_without_drag_methods(self):
        host = _FakeImageCancelHost()
        host._image_drop_targets = (SimpleNamespace(),)
        host._set_image_selection_locked(True)
        host._set_image_selection_locked(False)
        self.assertFalse(host._image_selection_locked)

    def test_selection_and_drop_paths_are_blocked_while_locked(self):
        host = _FakeImageCancelHost()
        host._selected_image_path = "original.png"
        host._selected_image = "original-image"
        host._set_image_selection_locked(True)
        with patch.object(
            image_tab.filedialog, "askopenfilename"
        ) as ask_filename:
            host._select_image()
        ask_filename.assert_not_called()
        with patch.object(image_tab, "Image") as image_module:
            host._load_image_path("new.png")
        image_module.open.assert_not_called()
        self.assertEqual(
            host._handle_image_drop(SimpleNamespace(data="new.png")), "copy"
        )
        self.assertEqual(host._selected_image_path, "original.png")
        self.assertEqual(host._selected_image, "original-image")

    def test_active_generation_blocks_selection_even_before_lock_flag(self):
        host = _FakeImageCancelHost()
        cancel_event = host._begin_generation("image")
        try:
            self.assertTrue(host._image_generation_active())
            host._load_image_path("new.png")
            self.assertFalse(hasattr(host, "_selected_image_path"))
            self.assertEqual(
                host._handle_image_drop(SimpleNamespace(data="new.png")),
                "copy",
            )
        finally:
            host._finish_generation("image", cancel_event)

    def test_generate_prompt_locks_selection_until_cancelled(self):
        host = _ImageGenerationLockHost()
        target = _DropTargetRecorder()
        host._image_drop_targets = (target,)
        created = {}

        class DummyThread:
            def __init__(self, target=None, args=(), daemon=None, **_kwargs):
                self.target = target
                self.args = args
                self.daemon = daemon
                self.started = False

            def start(self):
                self.started = True

        def make_thread(*args, **kwargs):
            thread = DummyThread(*args, **kwargs)
            created["thread"] = thread
            return thread

        with patch.object(
            image_tab, "load_config", return_value={"groq_api_key": "key"}
        ), patch.object(
            image_tab,
            "assemble_image_request",
            return_value={"system": "s", "user": "u"},
        ), patch.object(image_tab.threading, "Thread", side_effect=make_thread):
            host._generate_image_prompt()

        self.assertIsNotNone(host._generation_cancel_event("image"))
        self.assertTrue(host._image_selection_locked)
        self.assertEqual(host.select_image_button.options["state"], "disabled")
        self.assertEqual(target.unregister_calls, 1)
        self.assertEqual(host.generate_image_prompt_button.options["text"], "Stop")
        self.assertTrue(created["thread"].started)

        self.assertTrue(host._cancel_image_generation())
        self.assertFalse(host._image_selection_locked)
        self.assertEqual(host.select_image_button.options["state"], "normal")
        self.assertEqual(target.register_calls, [DND_FILES])
        self.assertIsNone(host._generation_cancel_event("image"))
        self.assertEqual(
            host.generate_image_prompt_button.options["text"],
            "Generate Prompt from Image",
        )

    def test_success_restores_selection_and_history_matches_image_path(self):
        host = _FakeImageCancelHost()
        target = _DropTargetRecorder()
        host._image_drop_targets = (target,)
        host._set_image_selection_locked(True)
        cancel_event = host._begin_generation("image")
        with patch.object(image_tab, "insert_generation") as insert:
            host._on_image_generation_success(
                "A prompt",
                "Gemini",
                None,
                0,
                0.5,
                "context",
                {"temperature": 0.1},
                "primary-model",
                "original.png",
                False,
                "gemini-fallback",
                cancel_event,
            )
        self.assertEqual(
            insert.call_args.args, ("context", "A prompt", {"temperature": 0.1})
        )
        self.assertEqual(
            insert.call_args.kwargs,
            {
                "source_tab": "image_to_prompt",
                "engine": "Gemini",
                "model": "gemini-fallback",
                "image_path": "original.png",
            },
        )
        self.assertFalse(host._image_selection_locked)
        self.assertEqual(host.select_image_button.options["state"], "normal")
        self.assertEqual(target.register_calls, [DND_FILES])
        self.assertIsNone(host._generation_cancel_event("image"))
        self.assertEqual(host.image_output_text.text, "A prompt")
        self.assertEqual(
            host.image_status_label.options["text"],
            "Ready (used fallback model: gemini-fallback)",
        )

    def test_error_restores_selection_and_stale_error_keeps_new_lock(self):
        host = _FakeImageCancelHost()
        target = _DropTargetRecorder()
        host._image_drop_targets = (target,)
        old_event = host._begin_generation("image")
        host._set_image_selection_locked(True)
        self.assertTrue(
            host.handle_generation_error(
                "failed", "image", 0.2, "Gemini", old_event
            )
        )
        self.assertFalse(host._image_selection_locked)
        self.assertEqual(host.select_image_button.options["state"], "normal")
        self.assertEqual(target.register_calls, [DND_FILES])
        self.assertIsNone(host._generation_cancel_event("image"))

        new_event = host._begin_generation("image")
        host._set_image_selection_locked(True)
        self.assertFalse(
            host.handle_generation_error(
                "stale", "image", 0.2, "Gemini", old_event
            )
        )
        self.assertTrue(host._image_selection_locked)
        self.assertEqual(host.select_image_button.options["state"], "disabled")
        self.assertIs(host._generation_cancel_event("image"), new_event)
        self.assertEqual(host.errors, ["failed"])

    def test_late_error_and_retry_callbacks_ignored_after_cancel(self):
        host = _FakeImageCancelHost()
        cancel_event = host._begin_generation("image")
        host._set_image_selection_locked(True)
        host._cancel_image_generation()
        host._on_image_generation_error(
            "Gemini", "late failure", 0.1, cancel_event
        )
        host.set_retry_status("late retry", "image", cancel_event)
        host.handle_generation_error(
            "late error", "image", 0.1, "Gemini", cancel_event
        )
        self.assertEqual(host.errors, [])
        self.assertEqual(
            host.image_status_label.options["text"], "Generation cancelled."
        )
        self.assertEqual(host.image_output_text.text, "")
        self.assertEqual(host.select_image_button.options["state"], "normal")


class SelectionPersistenceFailureTests(unittest.TestCase):
    def test_persist_selection_state_failure_preserves_config(self):
        host = SimpleNamespace(
            engine_menu=_MenuRecorder(),
            api_model_menu=_MenuRecorder(),
            image_engine_menu=_MenuRecorder(),
            image_api_model_menu=_MenuRecorder(),
            generator_selected_models={"Gemini": "gemini-3.5-flash"},
            vision_selected_models={"Gemini": "gemini-3.5-flash-lite"},
            config_data={"gemini_api_key": "keep", "custom": "value"},
        )
        host._selection_state_payload = lambda: (
            ModelSelectorMixin._selection_state_payload(host)
        )
        host.engine_menu.set("Gemini")
        host.api_model_menu.set("gemini-3.5-flash")
        host.image_engine_menu.set("Gemini")
        host.image_api_model_menu.set("gemini-3.5-flash-lite")
        with patch(
            "promptwriter.ui.model_selector.save_config",
            side_effect=OSError("disk full"),
        ):
            result = ModelSelectorMixin._persist_selection_state(host)
        self.assertFalse(result)
        self.assertEqual(
            host.config_data, {"gemini_api_key": "keep", "custom": "value"}
        )

    def test_save_ui_state_updates_config_and_reports_failure(self):
        class Host:
            config_data = {"custom": "keep"}

            def _selection_state_payload(self):
                return {"engine": "Gemini", "generator_model": "m"}

            def _collect_ui_state(self):
                return {"generator": {"engine": "Gemini"}}

        host = Host()
        saved = {}
        with patch.object(
            app_module,
            "save_config",
            side_effect=lambda data: saved.update(data),
        ):
            self.assertTrue(app_module.PromptGeneratorApp.save_ui_state(host))
        self.assertEqual(saved["custom"], "keep")
        self.assertEqual(saved["ui_state"], {"generator": {"engine": "Gemini"}})
        self.assertEqual(host.config_data, saved)

        failed_host = Host()
        with patch.object(
            app_module, "save_config", side_effect=OSError("disk full")
        ), patch.object(app_module.messagebox, "showerror") as showerror:
            self.assertFalse(
                app_module.PromptGeneratorApp.save_ui_state(failed_host)
            )
        showerror.assert_called_once()
        self.assertEqual(failed_host.config_data, {"custom": "keep"})


class ClosingCancellationTests(unittest.TestCase):
    def test_on_closing_signals_both_generations_and_runs_cleanup(self):
        class Host(GenerationCancelMixin):
            def __init__(self):
                self._closing = False
                self._generator_cancel_event = self._begin_generation(
                    "generator"
                )
                self._image_cancel_event = self._begin_generation("image")
                self.events = []

            def _stop_vram_polling(self):
                self.events.append("stop")

            def _save_rough_idea(self):
                self.events.append("rough")

            def save_ui_state(self):
                self.events.append("save")

            def destroy(self):
                self.events.append("destroy")

        host = Host()
        generator_event = host._generator_cancel_event
        image_event = host._image_cancel_event
        app_module.PromptGeneratorApp.on_closing(host)
        self.assertTrue(host._closing)
        self.assertTrue(generator_event.is_set())
        self.assertTrue(image_event.is_set())
        self.assertEqual(
            host.events, ["stop", "rough", "save", "destroy"]
        )

    def test_cancel_generation_is_idempotent_without_active_generation(self):
        host = _FakeGeneratorCancelHost()
        self.assertFalse(host._cancel_generation("generator"))
        event = host._begin_generation("generator")
        self.assertTrue(host._cancel_generation("generator"))
        self.assertTrue(event.is_set())
        self.assertFalse(host._cancel_generation("generator"))


class GeminiConnectionReliabilityTests(unittest.TestCase):
    def test_connection_error_retries_with_backoff_then_succeeds(self):
        sleeps, statuses = [], []
        with patch.object(
            llm_client.requests,
            "post",
            side_effect=[
                requests.exceptions.ConnectionError("down"),
                gemini_ok_response("ok"),
            ],
        ) as post:
            result = llm_client.request_generated_prompt(
                "Gemini",
                "key",
                "gemini-2.5-flash",
                "USER",
                status_callback=statuses.append,
                sleep_fn=sleeps.append,
                jitter_fn=lambda low, high: 0.5,
                return_model=True,
            )
        self.assertEqual(result, ("ok", None, 0, "gemini-2.5-flash"))
        self.assertEqual(post.call_count, 2)
        self.assertEqual([round(delay, 1) for delay in sleeps], [2.5])
        self.assertEqual(
            statuses, ["Gemini connection error, retrying (1/3)..."]
        )

    def test_connection_errors_exhaust_retries_then_fail_over(self):
        responses = [
            requests.exceptions.ConnectionError("down")
        ] * 4 + [gemini_ok_response("fallback prompt")]
        sleeps, statuses = [], []
        with patch.object(
            llm_client.requests, "post", side_effect=responses
        ) as post:
            result = llm_client.request_generated_prompt(
                "Gemini",
                "key",
                "gemini-2.5-pro",
                "USER",
                fallback_models=["gemini-2.5-flash"],
                status_callback=statuses.append,
                sleep_fn=sleeps.append,
                jitter_fn=lambda low, high: 0.0,
                return_model=True,
            )
        self.assertEqual(result[0], "fallback prompt")
        self.assertEqual(result[3], "gemini-2.5-flash")
        self.assertEqual(post.call_count, 5)
        self.assertEqual(sleeps, [2.0, 4.0, 8.0])
        self.assertEqual(
            statuses,
            [
                "Gemini connection error, retrying (1/3)...",
                "Gemini connection error, retrying (2/3)...",
                "Gemini connection error, retrying (3/3)...",
                "Switching to fallback model gemini-2.5-flash...",
            ],
        )

    def test_invalid_json_error_body_is_parsed_and_retried(self):
        response = _InvalidJsonResponse(status_code=502)
        with patch.object(
            llm_client.requests, "post", return_value=response
        ) as post:
            with self.assertRaises(llm_client.GeminiAPIError) as ctx:
                llm_client.request_generated_prompt(
                    "Gemini",
                    "key",
                    "gemini-2.5-pro",
                    "USER",
                    sleep_fn=lambda _delay: None,
                    jitter_fn=lambda low, high: 0.0,
                )
        self.assertEqual(ctx.exception.status_code, 502)
        self.assertIn("Gemini API error 502", str(ctx.exception))
        self.assertIn("HTTP 502", str(ctx.exception))
        self.assertEqual(post.call_count, 4)


class BackupRestoreTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.data_dir = self.root / "data"
        self.data_dir.mkdir()
        self.text_dir = self.root / "system_prompts"
        self.vision_dir = self.root / "system_prompts_vision"
        self.text_dir.mkdir()
        self.vision_dir.mkdir()
        self.backups_dir = self.root / "backups"
        self.config_path = self.root / "config.json"
        self.cameras_path = self.data_dir / "cameras.json"
        self.lora_path = self.data_dir / "lora_profiles.json"
        self.profiles_path = self.data_dir / "model_profiles.json"
        self.history_path = self.data_dir / "history.db"

        self.path_patch = patch.multiple(
            backup_restore,
            CONFIG_PATH=self.config_path,
            CAMERAS_PATH=self.cameras_path,
            LORA_PROFILES_PATH=self.lora_path,
            MODEL_PROFILES_PATH=self.profiles_path,
            SYSTEM_PROMPTS_DIR=self.text_dir,
            VISION_SYSTEM_PROMPTS_DIR=self.vision_dir,
            HISTORY_DB_PATH=self.history_path,
            BACKUPS_DIR=self.backups_dir,
        )
        self.path_patch.start()
        self.history_patch = patch.multiple(
            history_db,
            HISTORY_DB_PATH=self.history_path,
            DATA_DIR=self.data_dir,
        )
        self.history_patch.start()
        self._write_fixture()

    def tearDown(self):
        self.history_patch.stop()
        self.path_patch.stop()
        self.temp_dir.cleanup()

    def _write_json(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, indent=2), encoding="utf-8")

    def _read_json(self, path):
        return json.loads(path.read_text(encoding="utf-8"))

    def _write_history_rows(self, rows, path=None):
        path = self.history_path if path is None else Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        for suffix in ("", "-wal", "-shm"):
            candidate = Path(f"{path}{suffix}")
            if candidate.exists():
                candidate.unlink()
        connection = sqlite3.connect(str(path))
        try:
            connection.execute(history_db.HISTORY_SCHEMA_SQL)
            for row in rows:
                connection.execute(
                    """
                    INSERT INTO generations (
                        timestamp, source_tab, rough_idea, generated_prompt,
                        engine, model, is_favorite, image_path, settings_json
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    row,
                )
            connection.commit()
        finally:
            connection.close()

    def _write_history(self, rows):
        self._write_history_rows(
            [
                (
                    f"2026-12-16T00:0{index}:00+00:00",
                    "generator",
                    idea,
                    prompt,
                    "Gemini",
                    "gemini-model",
                    0,
                    None,
                    "{}",
                )
                for index, (idea, prompt) in enumerate(rows)
            ]
        )

    def _read_history_rows(self, path=None):
        path = self.history_path if path is None else Path(path)
        connection = sqlite3.connect(str(path))
        try:
            return connection.execute(
                """
                SELECT
                    id, timestamp, source_tab, rough_idea, generated_prompt,
                    engine, model, is_favorite, image_path, settings_json
                FROM generations
                ORDER BY id
                """
            ).fetchall()
        finally:
            connection.close()

    def _history_prompts(self):
        return [row[4] for row in self._read_history_rows()]

    def _write_fixture(
        self,
        engine="Gemini",
        gemini_key="gem-key",
        groq_key="groq-key",
    ):
        self._write_json(
            self.config_path,
            {
                "gemini_api_key": gemini_key,
                "groq_api_key": groq_key,
                "engine": engine,
                "selected_api_models": {"Gemini": "gemini-model"},
                "ui_state": {"force_single_line": True},
                "custom_future_key": {"keep": True},
            },
        )
        self._write_json(self.cameras_path, ["Camera A"])
        self._write_json(
            self.lora_path,
            [{"name": "Hero", "trigger_word": "hero", "description": "desc"}],
        )
        self._write_json(
            self.profiles_path,
            {
                "Gemini": {
                    "gemini-model": {"text": {"temperature": 0.4}}
                }
            },
        )
        (self.text_dir / "single_prompt.txt").write_text(
            "source single\n", encoding="utf-8"
        )
        (self.text_dir / "CustomPrompt.txt").write_text(
            "source custom\n", encoding="utf-8"
        )
        (self.vision_dir / "image_to_prompt.txt").write_text(
            "source vision\n", encoding="utf-8"
        )
        (self.vision_dir / "CustomVision.txt").write_text(
            "source custom vision\n", encoding="utf-8"
        )
        self._write_history(
            [("first idea", "first prompt"), ("second idea", "second prompt")]
        )

    def _manifest(self, categories, **overrides):
        manifest = {
            "format": backup_restore.BACKUP_FORMAT,
            "version": backup_restore.BACKUP_VERSION,
            "timestamp": "2026-12-16T12:00:00+00:00",
            "app_version": "test",
            "categories": list(categories),
        }
        manifest.update(overrides)
        return json.dumps(manifest)

    def _write_zip(self, path, entries):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name, content in entries.items():
                if isinstance(content, str):
                    content = content.encode("utf-8")
                archive.writestr(name, content)
        return path

    def _assert_invalid_archive(self, entries):
        archive_path = self._write_zip(
            self.root / "invalid.zip", entries
        )
        with self.assertRaises(backup_restore.BackupError):
            backup_restore.inspect_backup(archive_path)
        with self.assertRaises(backup_restore.BackupError):
            backup_restore.restore_backup(archive_path)
        self.assertFalse(self.backups_dir.exists())

    def test_export_full_backup_has_clean_layout_and_separate_keys(self):
        destination = self.root / "full.zip"

        result = backup_restore.export_backup(destination)

        self.assertEqual(
            result["categories"], list(backup_restore.CATEGORY_ORDER)
        )
        self.assertEqual(result["path"], str(destination))
        self.assertTrue(destination.is_file())
        with zipfile.ZipFile(destination, "r") as archive:
            names = sorted(archive.namelist())
            self.assertEqual(
                names,
                sorted(
                    [
                        "manifest.json",
                        "settings/config.json",
                        "settings/model_profiles.json",
                        "settings/lora_profiles.json",
                        "settings/cameras.json",
                        "api_keys/api_keys.json",
                        "system_prompts/text/CustomPrompt.txt",
                        "system_prompts/text/single_prompt.txt",
                        "system_prompts/vision/CustomVision.txt",
                        "system_prompts/vision/image_to_prompt.txt",
                        "history/history.db",
                    ]
                ),
            )
            manifest = json.loads(archive.read("manifest.json"))
            settings_config = json.loads(
                archive.read("settings/config.json")
            )
            api_keys = json.loads(archive.read("api_keys/api_keys.json"))

        self.assertEqual(manifest["format"], backup_restore.BACKUP_FORMAT)
        self.assertEqual(manifest["version"], backup_restore.BACKUP_VERSION)
        self.assertEqual(
            manifest["categories"], list(backup_restore.CATEGORY_ORDER)
        )
        datetime.fromisoformat(manifest["timestamp"])
        self.assertEqual(manifest["app_version"], backup_restore.__version__)
        self.assertNotIn("gemini_api_key", settings_config)
        self.assertNotIn("groq_api_key", settings_config)
        self.assertEqual(settings_config["engine"], "Gemini")
        self.assertEqual(
            settings_config["custom_future_key"], {"keep": True}
        )
        self.assertEqual(
            api_keys, {"gemini_api_key": "gem-key", "groq_api_key": "groq-key"}
        )
        self.assertEqual(
            self._read_json(self.cameras_path), ["Camera A"]
        )
        self.assertEqual(
            self._read_json(self.profiles_path),
            {"Gemini": {"gemini-model": {"text": {"temperature": 0.4}}}},
        )

        info = backup_restore.inspect_backup(destination)
        self.assertEqual(
            info["categories"], list(backup_restore.CATEGORY_ORDER)
        )
        self.assertEqual(info["version"], backup_restore.BACKUP_VERSION)
        self.assertEqual(info["timestamp"], manifest["timestamp"])
        self.assertEqual(info["file_count"], len(names) - 1)

    def test_export_selective_categories_only_includes_selected(self):
        cases = {
            backup_restore.CATEGORY_SETTINGS: {
                "manifest.json",
                "settings/config.json",
                "settings/model_profiles.json",
                "settings/lora_profiles.json",
                "settings/cameras.json",
            },
            backup_restore.CATEGORY_API_KEYS: {
                "manifest.json",
                "api_keys/api_keys.json",
            },
            backup_restore.CATEGORY_SYSTEM_PROMPTS: {
                "manifest.json",
                "system_prompts/text/CustomPrompt.txt",
                "system_prompts/text/single_prompt.txt",
                "system_prompts/vision/CustomVision.txt",
                "system_prompts/vision/image_to_prompt.txt",
            },
            backup_restore.CATEGORY_HISTORY: {
                "manifest.json",
                "history/history.db",
            },
        }
        for index, (category, expected_names) in enumerate(cases.items()):
            with self.subTest(category=category):
                destination = self.root / f"selective-{index}.zip"
                result = backup_restore.export_backup(
                    destination, categories=[category]
                )
                self.assertEqual(result["categories"], [category])
                with zipfile.ZipFile(destination, "r") as archive:
                    self.assertEqual(
                        set(archive.namelist()), expected_names
                    )
                self.assertEqual(
                    backup_restore.inspect_backup(destination)["categories"],
                    [category],
                )

        for bad_categories in ([], ["unknown"], "unknown", 123, [["settings"]]):
            with self.subTest(bad_categories=bad_categories):
                with self.assertRaises(backup_restore.BackupError):
                    backup_restore.export_backup(
                        self.root / "bad.zip", categories=bad_categories
                    )

    def test_restore_roundtrip_and_pre_restore_backup(self):
        archive_path = self.root / "full.zip"
        backup_restore.export_backup(archive_path)

        self._write_fixture(
            engine="Groq", gemini_key="current-gem", groq_key="current-groq"
        )
        self._write_json(
            self.config_path,
            {
                "gemini_api_key": "current-gem",
                "groq_api_key": "current-groq",
                "engine": "Groq",
                "current_only_key": "keep-me",
                "custom_future_key": {"keep": False},
            },
        )
        self._write_json(self.cameras_path, ["Current Camera"])
        self._write_json(self.lora_path, [])
        self._write_json(self.profiles_path, {})
        (self.text_dir / "single_prompt.txt").write_text(
            "current single\n", encoding="utf-8"
        )
        (self.text_dir / "CustomPrompt.txt").unlink()
        (self.text_dir / "Extra.txt").write_text(
            "current extra\n", encoding="utf-8"
        )
        (self.vision_dir / "image_to_prompt.txt").write_text(
            "current vision\n", encoding="utf-8"
        )
        (self.vision_dir / "CustomVision.txt").unlink()
        self._write_history([("current idea", "current prompt")])

        result = backup_restore.restore_backup(archive_path)

        self.assertEqual(
            result["categories"], list(backup_restore.CATEGORY_ORDER)
        )
        pre_backup = Path(result["pre_restore_backup"])
        self.assertTrue(pre_backup.is_file())
        self.assertEqual(pre_backup.parent, self.backups_dir)
        self.assertTrue(pre_backup.name.startswith("pre-restore-"))

        restored_config = self._read_json(self.config_path)
        self.assertEqual(restored_config["engine"], "Gemini")
        self.assertEqual(restored_config["gemini_api_key"], "gem-key")
        self.assertEqual(restored_config["groq_api_key"], "groq-key")
        self.assertEqual(
            restored_config["custom_future_key"], {"keep": True}
        )
        self.assertEqual(restored_config["current_only_key"], "keep-me")
        self.assertEqual(self._read_json(self.cameras_path), ["Camera A"])
        self.assertEqual(
            self._read_json(self.lora_path),
            [{"name": "Hero", "trigger_word": "hero", "description": "desc"}],
        )
        self.assertEqual(
            self._read_json(self.profiles_path),
            {"Gemini": {"gemini-model": {"text": {"temperature": 0.4}}}},
        )
        self.assertEqual(
            (self.text_dir / "single_prompt.txt").read_text(encoding="utf-8"),
            "source single\n",
        )
        self.assertEqual(
            (self.text_dir / "CustomPrompt.txt").read_text(encoding="utf-8"),
            "source custom\n",
        )
        self.assertFalse((self.text_dir / "Extra.txt").exists())
        self.assertEqual(
            (self.vision_dir / "CustomVision.txt").read_text(encoding="utf-8"),
            "source custom vision\n",
        )
        self.assertEqual(
            self._history_prompts(), ["first prompt", "second prompt"]
        )

        with zipfile.ZipFile(pre_backup, "r") as pre_archive:
            pre_config = json.loads(
                pre_archive.read("settings/config.json")
            )
            pre_keys = json.loads(
                pre_archive.read("api_keys/api_keys.json")
            )
            pre_text_prompts = {
                name
                for name in pre_archive.namelist()
                if name.startswith("system_prompts/text/")
            }
        self.assertEqual(pre_config["engine"], "Groq")
        self.assertEqual(
            pre_keys,
            {
                "gemini_api_key": "current-gem",
                "groq_api_key": "current-groq",
            },
        )
        self.assertIn("system_prompts/text/Extra.txt", pre_text_prompts)
        self.assertNotIn(
            "system_prompts/text/CustomPrompt.txt", pre_text_prompts
        )

    def test_restore_settings_without_api_keys_preserves_current_keys(self):
        archive_path = self.root / "full.zip"
        backup_restore.export_backup(archive_path)
        self._write_json(
            self.config_path,
            {
                "gemini_api_key": "current-gem",
                "groq_api_key": "current-groq",
                "engine": "Groq",
                "current_only_key": "keep-me",
            },
        )
        self._write_json(self.profiles_path, {})
        (self.text_dir / "CustomPrompt.txt").write_text(
            "current custom\n", encoding="utf-8"
        )
        self._write_history([("current idea", "current prompt")])

        result = backup_restore.restore_backup(
            archive_path, categories=[backup_restore.CATEGORY_SETTINGS]
        )

        self.assertEqual(result["categories"], [backup_restore.CATEGORY_SETTINGS])
        config = self._read_json(self.config_path)
        self.assertEqual(config["engine"], "Gemini")
        self.assertEqual(config["gemini_api_key"], "current-gem")
        self.assertEqual(config["groq_api_key"], "current-groq")
        self.assertEqual(config["current_only_key"], "keep-me")
        self.assertEqual(
            self._read_json(self.profiles_path),
            {"Gemini": {"gemini-model": {"text": {"temperature": 0.4}}}},
        )
        self.assertEqual(
            (self.text_dir / "CustomPrompt.txt").read_text(encoding="utf-8"),
            "current custom\n",
        )
        self.assertEqual(self._history_prompts(), ["current prompt"])

    def test_restore_api_keys_only_preserves_settings(self):
        archive_path = self.root / "full.zip"
        backup_restore.export_backup(archive_path)
        self._write_json(
            self.config_path,
            {
                "gemini_api_key": "current-gem",
                "groq_api_key": "current-groq",
                "engine": "Groq",
                "current_only_key": "keep-me",
            },
        )
        self._write_json(self.profiles_path, {})
        (self.text_dir / "CustomPrompt.txt").write_text(
            "current custom\n", encoding="utf-8"
        )
        self._write_history([("current idea", "current prompt")])

        result = backup_restore.restore_backup(
            archive_path, categories=[backup_restore.CATEGORY_API_KEYS]
        )

        self.assertEqual(result["categories"], [backup_restore.CATEGORY_API_KEYS])
        config = self._read_json(self.config_path)
        self.assertEqual(config["engine"], "Groq")
        self.assertEqual(config["gemini_api_key"], "gem-key")
        self.assertEqual(config["groq_api_key"], "groq-key")
        self.assertEqual(config["current_only_key"], "keep-me")
        self.assertEqual(self._read_json(self.profiles_path), {})
        self.assertEqual(
            (self.text_dir / "CustomPrompt.txt").read_text(encoding="utf-8"),
            "current custom\n",
        )
        self.assertEqual(self._history_prompts(), ["current prompt"])

    def test_restore_prompts_only_replaces_prompt_sets(self):
        archive_path = self.root / "full.zip"
        backup_restore.export_backup(archive_path)
        self._write_json(
            self.config_path,
            {
                "gemini_api_key": "current-gem",
                "groq_api_key": "current-groq",
                "engine": "Groq",
            },
        )
        (self.text_dir / "single_prompt.txt").write_text(
            "current single\n", encoding="utf-8"
        )
        (self.text_dir / "CustomPrompt.txt").unlink()
        (self.text_dir / "Extra.txt").write_text(
            "current extra\n", encoding="utf-8"
        )
        (self.vision_dir / "CustomVision.txt").unlink()
        self._write_history([("current idea", "current prompt")])

        result = backup_restore.restore_backup(
            archive_path, categories=[backup_restore.CATEGORY_SYSTEM_PROMPTS]
        )

        self.assertEqual(result["mode"], backup_restore.RESTORE_MODE_REPLACE)
        self.assertEqual(
            result["categories"], [backup_restore.CATEGORY_SYSTEM_PROMPTS]
        )
        self.assertEqual(
            (self.text_dir / "single_prompt.txt").read_text(encoding="utf-8"),
            "source single\n",
        )
        self.assertEqual(
            (self.text_dir / "CustomPrompt.txt").read_text(encoding="utf-8"),
            "source custom\n",
        )
        self.assertFalse((self.text_dir / "Extra.txt").exists())
        self.assertEqual(
            (self.vision_dir / "CustomVision.txt").read_text(encoding="utf-8"),
            "source custom vision\n",
        )
        self.assertEqual(self._read_json(self.config_path)["engine"], "Groq")
        self.assertEqual(
            self._read_json(self.config_path)["gemini_api_key"], "current-gem"
        )
        self.assertEqual(self._history_prompts(), ["current prompt"])

    def test_restore_history_only_replaces_database(self):
        archive_path = self.root / "full.zip"
        backup_restore.export_backup(archive_path)
        self._write_json(
            self.config_path,
            {
                "gemini_api_key": "current-gem",
                "groq_api_key": "current-groq",
                "engine": "Groq",
            },
        )
        (self.text_dir / "CustomPrompt.txt").write_text(
            "current custom\n", encoding="utf-8"
        )
        self._write_history([("current idea", "current prompt")])

        result = backup_restore.restore_backup(
            archive_path, categories=[backup_restore.CATEGORY_HISTORY]
        )

        self.assertEqual(result["mode"], backup_restore.RESTORE_MODE_REPLACE)
        self.assertEqual(result["categories"], [backup_restore.CATEGORY_HISTORY])
        self.assertEqual(
            self._history_prompts(), ["first prompt", "second prompt"]
        )
        self.assertEqual(self._read_json(self.config_path)["engine"], "Groq")
        self.assertEqual(
            (self.text_dir / "CustomPrompt.txt").read_text(encoding="utf-8"),
            "current custom\n",
        )

    def test_restore_history_merge_keeps_existing_and_deduplicates(self):
        shared_row = (
            "2026-12-16T00:00:00+00:00",
            "generator",
            "shared idea",
            "shared prompt",
            "Gemini",
            "gemini-model",
            1,
            None,
            '{"temperature": 0.4}',
        )
        backup_extra_row = (
            "2026-12-16T00:05:00+00:00",
            "image_to_prompt",
            "backup extra idea",
            "backup extra prompt",
            "Groq",
            "groq-model",
            0,
            None,
            "{}",
        )
        self._write_history_rows(
            [shared_row, shared_row, backup_extra_row]
        )
        archive_path = self.root / "history-backup.zip"
        backup_restore.export_backup(
            archive_path, categories=[backup_restore.CATEGORY_HISTORY]
        )

        newer_row = (
            "2026-12-16T01:00:00+00:00",
            "generator",
            "newer idea",
            "newer prompt",
            "Gemini",
            "gemini-model",
            0,
            None,
            "{}",
        )
        self._write_history_rows([newer_row, shared_row])
        result = backup_restore.restore_backup(
            archive_path,
            categories=[backup_restore.CATEGORY_HISTORY],
            mode=backup_restore.RESTORE_MODE_MERGE,
        )

        self.assertEqual(result["mode"], backup_restore.RESTORE_MODE_MERGE)
        rows = self._read_history_rows()
        self.assertEqual([row[0] for row in rows], [1, 2, 3])
        self.assertEqual(
            [row[4] for row in rows],
            ["newer prompt", "shared prompt", "backup extra prompt"],
        )
        self.assertEqual(rows[1][1:], shared_row)
        self.assertEqual(rows[2][1:], backup_extra_row)

        pre_archive = Path(result["pre_restore_backup"])
        with zipfile.ZipFile(pre_archive, "r") as archive:
            pre_history = self.root / "pre-merge-history.db"
            pre_history.write_bytes(archive.read("history/history.db"))
        self.assertEqual(
            [row[4] for row in self._read_history_rows(pre_history)],
            ["newer prompt", "shared prompt"],
        )

    def test_restore_history_merge_creates_missing_database(self):
        archive_path = self.root / "history-backup.zip"
        backup_restore.export_backup(
            archive_path, categories=[backup_restore.CATEGORY_HISTORY]
        )
        self.history_path.unlink()

        result = backup_restore.restore_backup(
            archive_path,
            categories=[backup_restore.CATEGORY_HISTORY],
            mode=backup_restore.RESTORE_MODE_MERGE,
        )

        self.assertEqual(result["mode"], backup_restore.RESTORE_MODE_MERGE)
        self.assertEqual(
            self._history_prompts(), ["first prompt", "second prompt"]
        )

    def test_restore_prompts_merge_keeps_existing_and_adds_missing(self):
        archive_path = self.root / "prompt-backup.zip"
        backup_restore.export_backup(
            archive_path,
            categories=[backup_restore.CATEGORY_SYSTEM_PROMPTS],
        )
        (self.text_dir / "single_prompt.txt").write_text(
            "current single\n", encoding="utf-8"
        )
        (self.text_dir / "CustomPrompt.txt").unlink()
        (self.text_dir / "Extra.txt").write_text(
            "current extra\n", encoding="utf-8"
        )
        (self.vision_dir / "image_to_prompt.txt").write_text(
            "current vision\n", encoding="utf-8"
        )
        (self.vision_dir / "CustomVision.txt").unlink()
        (self.vision_dir / "ExtraVision.txt").write_text(
            "current extra vision\n", encoding="utf-8"
        )

        result = backup_restore.restore_backup(
            archive_path,
            categories=[backup_restore.CATEGORY_SYSTEM_PROMPTS],
            mode=backup_restore.RESTORE_MODE_MERGE,
        )

        self.assertEqual(result["mode"], backup_restore.RESTORE_MODE_MERGE)
        self.assertEqual(
            (self.text_dir / "single_prompt.txt").read_text(encoding="utf-8"),
            "current single\n",
        )
        self.assertEqual(
            (self.text_dir / "CustomPrompt.txt").read_text(encoding="utf-8"),
            "source custom\n",
        )
        self.assertEqual(
            (self.text_dir / "Extra.txt").read_text(encoding="utf-8"),
            "current extra\n",
        )
        self.assertEqual(
            (
                self.vision_dir / "image_to_prompt.txt"
            ).read_text(encoding="utf-8"),
            "current vision\n",
        )
        self.assertEqual(
            (self.vision_dir / "CustomVision.txt").read_text(encoding="utf-8"),
            "source custom vision\n",
        )
        self.assertEqual(
            (self.vision_dir / "ExtraVision.txt").read_text(encoding="utf-8"),
            "current extra vision\n",
        )

    def test_restore_prompts_merge_preserves_case_insensitive_same_name(self):
        (self.text_dir / "single_prompt.txt").write_text(
            "current single\n", encoding="utf-8"
        )
        archive_path = self._write_zip(
            self.root / "case-prompt.zip",
            {
                "manifest.json": self._manifest(
                    [backup_restore.CATEGORY_SYSTEM_PROMPTS]
                ),
                "system_prompts/text/SINGLE_PROMPT.txt": "backup upper\n",
                "system_prompts/text/NewPrompt.txt": "backup new\n",
            },
        )

        backup_restore.restore_backup(
            archive_path,
            categories=[backup_restore.CATEGORY_SYSTEM_PROMPTS],
            mode=backup_restore.RESTORE_MODE_MERGE,
        )

        self.assertEqual(
            (self.text_dir / "single_prompt.txt").read_text(encoding="utf-8"),
            "current single\n",
        )
        self.assertEqual(
            (self.text_dir / "NewPrompt.txt").read_text(encoding="utf-8"),
            "backup new\n",
        )
        self.assertEqual(
            [
                path.name.casefold()
                for path in sorted(self.text_dir.glob("*.txt"))
            ].count("single_prompt.txt"),
            1,
        )

    def test_restore_rejects_unknown_mode_without_side_effects(self):
        archive_path = self.root / "full.zip"
        backup_restore.export_backup(archive_path)
        before_config = self.config_path.read_bytes()
        before_history = self.history_path.read_bytes()

        for mode in ("overwrite", "", None):
            with self.subTest(mode=mode):
                with self.assertRaises(backup_restore.BackupError):
                    backup_restore.restore_backup(
                        archive_path,
                        categories=[backup_restore.CATEGORY_HISTORY],
                        mode=mode,
                    )

        self.assertEqual(self.config_path.read_bytes(), before_config)
        self.assertEqual(self.history_path.read_bytes(), before_history)
        self.assertFalse(self.backups_dir.exists())

    def test_restore_settings_sanitizes_api_keys_hidden_in_config(self):
        archive_path = self._write_zip(
            self.root / "hidden-keys.zip",
            {
                "manifest.json": self._manifest(
                    [backup_restore.CATEGORY_SETTINGS]
                ),
                "settings/config.json": json.dumps(
                    {
                        "engine": "Groq",
                        "gemini_api_key": "ARCHIVE-GEM",
                        "groq_api_key": "ARCHIVE-GROQ",
                    }
                ),
            },
        )
        self._write_json(
            self.config_path,
            {
                "gemini_api_key": "current-gem",
                "groq_api_key": "current-groq",
                "engine": "Gemini",
            },
        )

        backup_restore.restore_backup(
            archive_path, categories=[backup_restore.CATEGORY_SETTINGS]
        )

        config = self._read_json(self.config_path)
        self.assertEqual(config["engine"], "Groq")
        self.assertEqual(config["gemini_api_key"], "current-gem")
        self.assertEqual(config["groq_api_key"], "current-groq")

    def test_archive_path_traversal_and_unsafe_names_rejected(self):
        unsafe_names = (
            "../escape.txt",
            "/absolute.txt",
            "C:/evil.txt",
            "C:\\evil.txt",
            "settings/../../evil.txt",
            "system_prompts/text/../evil.txt",
            "\\\\server\\share\\evil.txt",
            "system_prompts\\text\\prompt.txt",
        )
        for index, unsafe_name in enumerate(unsafe_names):
            with self.subTest(unsafe_name=unsafe_name):
                archive_path = self._write_zip(
                    self.root / "archives" / f"unsafe-{index}.zip",
                    {
                        "manifest.json": self._manifest(
                            [backup_restore.CATEGORY_SETTINGS]
                        ),
                        "settings/config.json": "{}",
                        unsafe_name: "evil",
                    },
                )
                with self.assertRaises(backup_restore.BackupError):
                    backup_restore.inspect_backup(archive_path)
                with self.assertRaises(backup_restore.BackupError):
                    backup_restore.restore_backup(archive_path)
                self.assertFalse((self.root / "escape.txt").exists())
                self.assertFalse(
                    (self.root / "archives" / "escape.txt").exists()
                )
                self.assertFalse(self.backups_dir.exists())

    def test_manifest_and_archive_structure_validation(self):
        valid_settings = {"settings/config.json": "{}"}
        cases = [
            ("missing manifest", {"settings/config.json": "{}"}),
            ("empty archive", {}),
            (
                "invalid manifest json",
                {"manifest.json": "{not json"},
            ),
            (
                "non-object manifest",
                {"manifest.json": "[]"},
            ),
            (
                "wrong format",
                {
                    "manifest.json": self._manifest(
                        [backup_restore.CATEGORY_SETTINGS], format="other"
                    ),
                    **valid_settings,
                },
            ),
            (
                "unsupported version",
                {
                    "manifest.json": self._manifest(
                        [backup_restore.CATEGORY_SETTINGS], version=2
                    ),
                    **valid_settings,
                },
            ),
            (
                "boolean version",
                {
                    "manifest.json": self._manifest(
                        [backup_restore.CATEGORY_SETTINGS], version=True
                    ),
                    **valid_settings,
                },
            ),
            (
                "missing timestamp",
                {
                    "manifest.json": self._manifest(
                        [backup_restore.CATEGORY_SETTINGS], timestamp=""
                    ),
                    **valid_settings,
                },
            ),
            (
                "unknown category",
                {
                    "manifest.json": self._manifest(["mystery"]),
                    **valid_settings,
                },
            ),
            (
                "duplicate category",
                {
                    "manifest.json": self._manifest(
                        [
                            backup_restore.CATEGORY_SETTINGS,
                            backup_restore.CATEGORY_SETTINGS,
                        ]
                    ),
                    **valid_settings,
                },
            ),
            (
                "empty categories",
                {
                    "manifest.json": self._manifest([]),
                    **valid_settings,
                },
            ),
            (
                "settings listed without files",
                {
                    "manifest.json": self._manifest(
                        [backup_restore.CATEGORY_SETTINGS]
                    )
                },
            ),
            (
                "api keys missing file",
                {
                    "manifest.json": self._manifest(
                        [backup_restore.CATEGORY_API_KEYS]
                    )
                },
            ),
            (
                "history missing file",
                {
                    "manifest.json": self._manifest(
                        [backup_restore.CATEGORY_HISTORY]
                    )
                },
            ),
            (
                "unexpected file",
                {
                    "manifest.json": self._manifest(
                        [backup_restore.CATEGORY_SETTINGS]
                    ),
                    "settings/config.json": "{}",
                    "settings/extra.json": "{}",
                },
            ),
            (
                "category not in manifest",
                {
                    "manifest.json": self._manifest(
                        [backup_restore.CATEGORY_SETTINGS]
                    ),
                    "settings/config.json": "{}",
                    "api_keys/api_keys.json": "{}",
                },
            ),
            (
                "wrong settings json type",
                {
                    "manifest.json": self._manifest(
                        [backup_restore.CATEGORY_SETTINGS]
                    ),
                    "settings/config.json": "[]",
                },
            ),
            (
                "non-text api key",
                {
                    "manifest.json": self._manifest(
                        [backup_restore.CATEGORY_API_KEYS]
                    ),
                    "api_keys/api_keys.json": json.dumps(
                        {"gemini_api_key": 123}
                    ),
                },
            ),
            (
                "nested prompt path",
                {
                    "manifest.json": self._manifest(
                        [backup_restore.CATEGORY_SYSTEM_PROMPTS]
                    ),
                    "system_prompts/text/nested/prompt.txt": "x",
                },
            ),
            (
                "invalid prompt name",
                {
                    "manifest.json": self._manifest(
                        [backup_restore.CATEGORY_SYSTEM_PROMPTS]
                    ),
                    "system_prompts/text/..txt": "x",
                },
            ),
            (
                "non-utf8 prompt",
                {
                    "manifest.json": self._manifest(
                        [backup_restore.CATEGORY_SYSTEM_PROMPTS]
                    ),
                    "system_prompts/text/prompt.txt": b"\xff\xfe",
                },
            ),
            (
                "corrupt history",
                {
                    "manifest.json": self._manifest(
                        [backup_restore.CATEGORY_HISTORY]
                    ),
                    "history/history.db": b"not a sqlite database",
                },
            ),
        ]
        for label, entries in cases:
            with self.subTest(case=label):
                self._assert_invalid_archive(entries)

    def test_history_archive_requires_generations_schema(self):
        empty_db = self.root / "empty.sqlite"
        connection = sqlite3.connect(str(empty_db))
        try:
            connection.execute("CREATE TABLE unrelated (id INTEGER)")
            connection.commit()
        finally:
            connection.close()
        self._assert_invalid_archive(
            {
                "manifest.json": self._manifest(
                    [backup_restore.CATEGORY_HISTORY]
                ),
                "history/history.db": empty_db.read_bytes(),
            }
        )

        incomplete_db = self.root / "incomplete.sqlite"
        connection = sqlite3.connect(str(incomplete_db))
        try:
            connection.execute(
                "CREATE TABLE generations (id INTEGER PRIMARY KEY)"
            )
            connection.commit()
        finally:
            connection.close()
        self._assert_invalid_archive(
            {
                "manifest.json": self._manifest(
                    [backup_restore.CATEGORY_HISTORY]
                ),
                "history/history.db": incomplete_db.read_bytes(),
            }
        )

    def test_duplicate_archive_members_rejected(self):
        archive_path = self.root / "duplicate.zip"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr(
                    "manifest.json",
                    self._manifest(
                        [backup_restore.CATEGORY_SETTINGS]
                    ),
                )
                archive.writestr("settings/config.json", "{}")
                archive.writestr("settings/config.json", "{}")
        with self.assertRaises(backup_restore.BackupError):
            backup_restore.inspect_backup(archive_path)

    def test_restore_missing_requested_category_rejected(self):
        archive_path = self.root / "settings-only.zip"
        backup_restore.export_backup(
            archive_path, categories=[backup_restore.CATEGORY_SETTINGS]
        )
        before = self.config_path.read_bytes()

        with self.assertRaises(backup_restore.BackupError):
            backup_restore.restore_backup(
                archive_path, categories=[backup_restore.CATEGORY_HISTORY]
            )
        with self.assertRaises(backup_restore.BackupError):
            backup_restore.restore_backup(
                archive_path, categories=["unknown"]
            )

        self.assertEqual(self.config_path.read_bytes(), before)
        self.assertFalse(self.backups_dir.exists())

    def test_export_missing_files_uses_empty_defaults(self):
        self.config_path.unlink()
        self.cameras_path.unlink()
        self.lora_path.unlink()
        self.profiles_path.unlink()
        self.history_path.unlink()
        for path in list(self.text_dir.glob("*.txt")) + list(
            self.vision_dir.glob("*.txt")
        ):
            path.unlink()

        destination = self.root / "empty-source.zip"
        result = backup_restore.export_backup(destination)

        self.assertEqual(
            result["categories"], list(backup_restore.CATEGORY_ORDER)
        )
        with zipfile.ZipFile(destination, "r") as archive:
            settings_config = json.loads(
                archive.read("settings/config.json")
            )
            api_keys = json.loads(archive.read("api_keys/api_keys.json"))
            names = set(archive.namelist())
        self.assertEqual(
            settings_config,
            {
                key: value
                for key, value in backup_restore.DEFAULT_CONFIG.items()
                if key not in backup_restore.API_KEY_FIELDS
            },
        )
        self.assertEqual(
            api_keys, {"gemini_api_key": "", "groq_api_key": ""}
        )
        with zipfile.ZipFile(destination, "r") as archive:
            self.assertEqual(
                json.loads(archive.read("settings/cameras.json")), []
            )
        self.assertIn("history/history.db", names)

        backup_restore.restore_backup(
            destination, categories=[backup_restore.CATEGORY_HISTORY]
        )
        self.assertEqual(self._history_prompts(), [])

    def test_export_failure_leaves_destination_and_no_temp_files(self):
        destination = self.root / "existing.zip"
        destination.write_bytes(b"old content")
        with patch.object(
            backup_restore.os, "replace", side_effect=OSError("replace failed")
        ):
            with self.assertRaises(OSError):
                backup_restore.export_backup(destination)

        self.assertEqual(destination.read_bytes(), b"old content")
        self.assertEqual(
            list(self.root.glob(f".{destination.name}.*.tmp")), []
        )

    def test_pre_restore_backup_collision_gets_unique_name(self):
        archive_path = self.root / "full.zip"
        backup_restore.export_backup(archive_path)

        with patch.object(backup_restore, "datetime") as fake_datetime:
            fake_datetime.now.return_value = datetime(2026, 12, 16, 12, 0, 0)
            first = backup_restore.restore_backup(
                archive_path, categories=[backup_restore.CATEGORY_SETTINGS]
            )
            second = backup_restore.restore_backup(
                archive_path, categories=[backup_restore.CATEGORY_SETTINGS]
            )

        first_path = Path(first["pre_restore_backup"])
        second_path = Path(second["pre_restore_backup"])
        self.assertNotEqual(first_path, second_path)
        self.assertTrue(first_path.is_file())
        self.assertTrue(second_path.is_file())
        self.assertEqual(first_path.name, "pre-restore-20261216-120000.zip")
        self.assertEqual(second_path.name, "pre-restore-20261216-120000-2.zip")

    def test_atomic_helpers_replace_without_temp_files(self):
        json_path = self.root / "atomic.json"
        bytes_path = self.root / "atomic.bin"
        app_files.write_json_atomic(json_path, {"first": 1})
        app_files.write_json_atomic(json_path, {"second": 2})
        app_files.write_bytes_atomic(bytes_path, b"one")
        app_files.write_bytes_atomic(bytes_path, b"two")

        self.assertEqual(json.loads(json_path.read_text(encoding="utf-8")), {"second": 2})
        self.assertEqual(bytes_path.read_bytes(), b"two")
        self.assertEqual(list(self.root.glob(".*.tmp")), [])


class BackupRestoreUiLogicTests(unittest.TestCase):
    def _host(self):
        host = SettingsTabMixin()
        host.backup_export_vars = {
            category: _ValueStub(True)
            for category in backup_restore.CATEGORY_ORDER
        }
        host.backup_restore_vars = {
            category: _ValueStub(False)
            for category in backup_restore.CATEGORY_ORDER
        }
        host.backup_restore_checkboxes = {
            category: _FakeWidget(state="disabled")
            for category in backup_restore.CATEGORY_ORDER
        }
        host.backup_export_select_all_var = _ValueStub(True)
        host.backup_restore_select_all_var = _ValueStub(False)
        host.backup_restore_select_all_checkbox = _FakeWidget(
            state="disabled"
        )
        host.backup_restore_mode_var = _ValueStub(
            backup_restore.RESTORE_MODE_REPLACE
        )
        host.backup_restore_replace_radio = _FakeWidget(state="disabled")
        host.backup_restore_merge_radio = _FakeWidget(state="disabled")
        host.backup_restore_mode_hint = _ConfigureRecorder()
        host.restore_backup_button = _FakeWidget(state="disabled")
        host.backup_status = _ConfigureRecorder()
        host.backup_restore_archive_path = None
        host._restore_available_categories = set()
        return host

    def test_collect_and_restore_state_helpers(self):
        category_vars = {
            category: _ValueStub(category in (
                backup_restore.CATEGORY_SETTINGS,
                backup_restore.CATEGORY_HISTORY,
            ))
            for category in backup_restore.CATEGORY_ORDER
        }
        self.assertEqual(
            collect_selected_backup_categories(category_vars),
            [
                backup_restore.CATEGORY_SETTINGS,
                backup_restore.CATEGORY_HISTORY,
            ],
        )
        self.assertEqual(
            collect_selected_backup_categories(
                category_vars,
                available=[backup_restore.CATEGORY_HISTORY],
            ),
            [backup_restore.CATEGORY_HISTORY],
        )
        states = restore_category_states(
            [
                backup_restore.CATEGORY_SETTINGS,
                backup_restore.CATEGORY_API_KEYS,
            ]
        )
        self.assertEqual(
            states[backup_restore.CATEGORY_SETTINGS],
            {"enabled": True, "checked": True},
        )
        self.assertEqual(
            states[backup_restore.CATEGORY_SYSTEM_PROMPTS],
            {"enabled": False, "checked": False},
        )
        self.assertEqual(
            states[backup_restore.CATEGORY_API_KEYS],
            {"enabled": True, "checked": True},
        )
        self.assertEqual(
            states[backup_restore.CATEGORY_HISTORY],
            {"enabled": False, "checked": False},
        )

    def test_set_restore_archive_enables_and_checks_only_present(self):
        host = self._host()
        info = {
            "categories": [
                backup_restore.CATEGORY_SETTINGS,
                backup_restore.CATEGORY_HISTORY,
            ]
        }
        with patch.object(
            settings_tab, "inspect_backup", return_value=info
        ):
            returned = host._set_restore_archive("archive.zip")

        self.assertEqual(returned, info)
        self.assertEqual(host.backup_restore_archive_path, "archive.zip")
        self.assertEqual(
            host._restore_available_categories,
            {
                backup_restore.CATEGORY_SETTINGS,
                backup_restore.CATEGORY_HISTORY,
            },
        )
        for category in backup_restore.CATEGORY_ORDER:
            present = category in (
                backup_restore.CATEGORY_SETTINGS,
                backup_restore.CATEGORY_HISTORY,
            )
            self.assertEqual(
                host.backup_restore_vars[category].get(), present, category
            )
            self.assertEqual(
                host.backup_restore_checkboxes[category].options["state"],
                "normal" if present else "disabled",
                category,
            )
        self.assertTrue(host.backup_restore_select_all_var.get())
        self.assertEqual(
            host.backup_restore_select_all_checkbox.options["state"],
            "normal",
        )
        self.assertEqual(
            host.backup_restore_mode_var.get(),
            backup_restore.RESTORE_MODE_REPLACE,
        )
        self.assertEqual(
            host.backup_restore_replace_radio.options["state"], "normal"
        )
        self.assertEqual(
            host.backup_restore_merge_radio.options["state"], "normal"
        )
        self.assertIn(
            "Merge keeps existing", host.backup_restore_mode_hint.options["text"]
        )
        self.assertEqual(host.restore_backup_button.options["state"], "normal")
        self.assertEqual(
            host._selected_restore_categories(),
            [
                backup_restore.CATEGORY_SETTINGS,
                backup_restore.CATEGORY_HISTORY,
            ],
        )

        host.backup_restore_vars[backup_restore.CATEGORY_HISTORY].set(False)
        host._sync_restore_select_all()
        host._sync_restore_mode_state()
        self.assertFalse(host.backup_restore_select_all_var.get())
        self.assertEqual(
            host.backup_restore_mode_var.get(),
            backup_restore.RESTORE_MODE_REPLACE,
        )
        self.assertEqual(
            host.backup_restore_replace_radio.options["state"], "disabled"
        )
        self.assertEqual(
            host.backup_restore_merge_radio.options["state"], "disabled"
        )
        host.backup_restore_select_all_var.set(True)
        host._toggle_restore_select_all()
        self.assertTrue(
            host.backup_restore_vars[backup_restore.CATEGORY_SETTINGS].get()
        )
        self.assertTrue(
            host.backup_restore_vars[backup_restore.CATEGORY_HISTORY].get()
        )
        self.assertFalse(
            host.backup_restore_vars[backup_restore.CATEGORY_API_KEYS].get()
        )
        self.assertEqual(
            host.backup_restore_replace_radio.options["state"], "normal"
        )

    def test_export_select_all_toggles_and_export_flow(self):
        host = self._host()
        for variable in host.backup_export_vars.values():
            variable.set(False)
        host._sync_export_select_all()
        self.assertFalse(host.backup_export_select_all_var.get())
        host.backup_export_select_all_var.set(True)
        host._toggle_export_select_all()
        self.assertTrue(
            all(var.get() for var in host.backup_export_vars.values())
        )
        self.assertEqual(
            host._selected_export_categories(),
            list(backup_restore.CATEGORY_ORDER),
        )

        with patch.object(
            settings_tab.filedialog, "asksaveasfilename"
        ) as ask_save:
            for variable in host.backup_export_vars.values():
                variable.set(False)
            host._export_selected_backup()
        ask_save.assert_not_called()
        self.assertIn(
            "Select at least one category", host.backup_status.options["text"]
        )

        host.backup_export_vars[backup_restore.CATEGORY_SETTINGS].set(True)
        with patch.object(
            settings_tab.filedialog,
            "asksaveasfilename",
            return_value="chosen.zip",
        ), patch.object(
            settings_tab,
            "export_backup",
            return_value={
                "path": "chosen.zip",
                "categories": [backup_restore.CATEGORY_SETTINGS],
                "manifest": {},
            },
        ) as export_mock:
            host._export_selected_backup()
        self.assertEqual(
            export_mock.call_args.kwargs["categories"],
            [backup_restore.CATEGORY_SETTINGS],
        )
        self.assertIn("Backup exported: chosen.zip", host.backup_status.options["text"])

    def test_choose_restore_invalid_archive_clears_controls(self):
        host = self._host()
        host.backup_restore_archive_path = "old.zip"
        host._restore_available_categories = {
            backup_restore.CATEGORY_SETTINGS
        }
        host.backup_restore_vars[backup_restore.CATEGORY_SETTINGS].set(True)
        host.backup_restore_checkboxes[backup_restore.CATEGORY_SETTINGS].configure(
            state="normal"
        )
        host.restore_backup_button.configure(state="normal")
        with patch.object(
            settings_tab.filedialog,
            "askopenfilename",
            return_value="broken.zip",
        ), patch.object(
            settings_tab,
            "inspect_backup",
            side_effect=backup_restore.BackupError("bad archive"),
        ):
            host._choose_restore_backup()

        self.assertIsNone(host.backup_restore_archive_path)
        self.assertEqual(host._restore_available_categories, set())
        for category in backup_restore.CATEGORY_ORDER:
            self.assertFalse(host.backup_restore_vars[category].get())
            self.assertEqual(
                host.backup_restore_checkboxes[category].options["state"],
                "disabled",
            )
        self.assertEqual(
            host.backup_restore_select_all_checkbox.options["state"],
            "disabled",
        )
        self.assertEqual(host.restore_backup_button.options["state"], "disabled")
        self.assertEqual(
            host.backup_restore_mode_var.get(),
            backup_restore.RESTORE_MODE_REPLACE,
        )
        self.assertEqual(
            host.backup_restore_replace_radio.options["state"], "disabled"
        )
        self.assertEqual(
            host.backup_restore_merge_radio.options["state"], "disabled"
        )
        self.assertIn(
            "Select History or System Prompts",
            host.backup_restore_mode_hint.options["text"],
        )
        self.assertIn(
            "Could not use backup", host.backup_status.options["text"]
        )

    def test_restore_selected_backup_uses_checked_categories(self):
        host = self._host()
        info = {
            "categories": [
                backup_restore.CATEGORY_SETTINGS,
                backup_restore.CATEGORY_SYSTEM_PROMPTS,
            ]
        }
        with patch.object(
            settings_tab, "inspect_backup", return_value=info
        ):
            host._set_restore_archive("archive.zip")
        host.backup_restore_vars[
            backup_restore.CATEGORY_SYSTEM_PROMPTS
        ].set(False)
        host._sync_restore_select_all()
        applied = []
        host._apply_backup_restore = lambda categories: applied.append(
            list(categories)
        )
        with patch.object(
            settings_tab.messagebox, "askyesno", return_value=True
        ) as ask_yes_no, patch.object(
            settings_tab,
            "restore_backup",
            return_value={
                "pre_restore_backup": "/tmp/pre-restore-test.zip",
                "categories": [backup_restore.CATEGORY_SETTINGS],
            },
        ) as restore_mock:
            host._restore_selected_backup()

        ask_yes_no.assert_called_once()
        confirmation = ask_yes_no.call_args.args[1]
        self.assertIn(
            "restore saved settings and profiles from the backup", confirmation
        )
        restore_mock.assert_called_once_with(
            "archive.zip",
            categories=[backup_restore.CATEGORY_SETTINGS],
            mode=backup_restore.RESTORE_MODE_REPLACE,
        )
        self.assertEqual(applied, [[backup_restore.CATEGORY_SETTINGS]])
        self.assertIn(
            "pre-restore-test.zip", host.backup_status.options["text"]
        )

        applied.clear()
        with patch.object(
            settings_tab.messagebox, "askyesno", return_value=False
        ), patch.object(settings_tab, "restore_backup") as restore_mock:
            host._restore_selected_backup()
        restore_mock.assert_not_called()
        self.assertEqual(applied, [])

    def test_apply_restore_updates_api_key_entries_only(self):
        host = self._host()
        host.gemini_key_entry = _TextStub("old gem")
        host.groq_key_entry = _TextStub("old groq")
        host.config_data = {"route": "old"}
        with patch.object(
            settings_tab,
            "load_config",
            return_value={
                "gemini_api_key": "new-gem",
                "groq_api_key": "new-groq",
                "engine": "Gemini",
            },
        ):
            host._apply_backup_restore([backup_restore.CATEGORY_API_KEYS])

        self.assertEqual(host.gemini_key_entry.content, "new-gem")
        self.assertEqual(host.groq_key_entry.content, "new-groq")
        self.assertEqual(
            host.config_data["gemini_api_key"], "new-gem"
        )

    def test_restore_mode_selector_and_merge_confirmation(self):
        host = self._host()
        with patch.object(
            settings_tab,
            "inspect_backup",
            return_value={"categories": [backup_restore.CATEGORY_SETTINGS]},
        ):
            host._set_restore_archive("settings.zip")
        self.assertEqual(
            host.backup_restore_mode_var.get(),
            backup_restore.RESTORE_MODE_REPLACE,
        )
        self.assertEqual(
            host.backup_restore_replace_radio.options["state"], "disabled"
        )
        self.assertEqual(
            host.backup_restore_merge_radio.options["state"], "disabled"
        )

        host = self._host()
        info = {
            "categories": [
                backup_restore.CATEGORY_SETTINGS,
                backup_restore.CATEGORY_SYSTEM_PROMPTS,
                backup_restore.CATEGORY_HISTORY,
            ]
        }
        with patch.object(
            settings_tab, "inspect_backup", return_value=info
        ):
            host._set_restore_archive("archive.zip")
        self.assertEqual(
            host.backup_restore_mode_var.get(),
            backup_restore.RESTORE_MODE_REPLACE,
        )
        self.assertEqual(
            host.backup_restore_replace_radio.options["state"], "normal"
        )
        self.assertEqual(
            host.backup_restore_merge_radio.options["state"], "normal"
        )

        host.backup_restore_mode_var.set(
            backup_restore.RESTORE_MODE_MERGE
        )
        host.backup_restore_vars[
            backup_restore.CATEGORY_SYSTEM_PROMPTS
        ].set(False)
        host._on_restore_category_toggled()
        self.assertEqual(
            host.backup_restore_merge_radio.options["state"], "normal"
        )
        host.backup_restore_vars[backup_restore.CATEGORY_HISTORY].set(False)
        host._on_restore_category_toggled()
        self.assertEqual(
            host.backup_restore_replace_radio.options["state"], "disabled"
        )
        self.assertEqual(
            host.backup_restore_merge_radio.options["state"], "disabled"
        )

        host.backup_restore_vars[backup_restore.CATEGORY_HISTORY].set(True)
        host.backup_restore_vars[
            backup_restore.CATEGORY_SYSTEM_PROMPTS
        ].set(True)
        host.backup_restore_vars[backup_restore.CATEGORY_SETTINGS].set(False)
        host._on_restore_category_toggled()
        host.backup_restore_mode_var.set(
            backup_restore.RESTORE_MODE_MERGE
        )
        applied = []
        host._apply_backup_restore = lambda categories: applied.append(
            list(categories)
        )
        with patch.object(
            settings_tab.messagebox, "askyesno", return_value=True
        ) as ask_yes_no, patch.object(
            settings_tab,
            "restore_backup",
            return_value={
                "pre_restore_backup": "pre-restore-test.zip",
                "categories": [
                    backup_restore.CATEGORY_HISTORY,
                    backup_restore.CATEGORY_SYSTEM_PROMPTS,
                ],
                "mode": backup_restore.RESTORE_MODE_MERGE,
            },
        ) as restore_mock:
            host._restore_selected_backup()

        confirmation = ask_yes_no.call_args.args[1]
        self.assertIn("merge backup entries into current history", confirmation)
        self.assertIn("merge backup prompts", confirmation)
        self.assertIn("same-named prompt files keep the existing version", confirmation)
        restore_mock.assert_called_once_with(
            "archive.zip",
            categories=[
                backup_restore.CATEGORY_SYSTEM_PROMPTS,
                backup_restore.CATEGORY_HISTORY,
            ],
            mode=backup_restore.RESTORE_MODE_MERGE,
        )
        self.assertEqual(
            applied,
            [[
                backup_restore.CATEGORY_SYSTEM_PROMPTS,
                backup_restore.CATEGORY_HISTORY,
            ]],
        )
        status_text = host.backup_status.options["text"]
        self.assertIn("(Merge mode)", status_text)
        self.assertIn("pre-restore-test.zip", status_text)


if __name__ == "__main__":
    unittest.main()
