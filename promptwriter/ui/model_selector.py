import json
import threading

from promptwriter.config import (
    LLM_ENGINES,
    LOCAL_ENGINE,
    MODEL_PLACEHOLDER,
    model_cache_key,
)
from promptwriter.services.model_catalog import (
    fetch_provider_models,
    preferred_default_model,
)
from promptwriter.storage.config_store import load_config, save_config
from promptwriter.ui.generation_cancel import schedule_ui_callback


def _clean_engine_model_map(mapping):
    cleaned = {}
    for provider in LLM_ENGINES:
        value = mapping.get(provider, "") if isinstance(mapping, dict) else ""
        if not isinstance(value, str):
            value = ""
        value = value.strip()
        if value == MODEL_PLACEHOLDER:
            value = ""
        cleaned[provider] = value
    return cleaned


def _merge_engine_model_map(raw_map, legacy_map):
    mapping = dict(legacy_map)
    if not isinstance(raw_map, dict):
        return mapping, False
    for provider in LLM_ENGINES:
        value = raw_map.get(provider)
        if isinstance(value, str):
            value = value.strip()
            if value and value != MODEL_PLACEHOLDER:
                mapping[provider] = value
    return mapping, True


def resolve_saved_engine_models(config_data):
    if not isinstance(config_data, dict):
        config_data = {}
    legacy_engine = config_data.get("engine", "Gemini")
    if legacy_engine not in LLM_ENGINES:
        legacy_engine = "Gemini"
    legacy_map = _clean_engine_model_map(config_data.get("selected_api_models", {}))
    legacy_selected_model = config_data.get("selected_api_model", "")
    if not isinstance(legacy_selected_model, str):
        legacy_selected_model = ""
    legacy_selected_model = legacy_selected_model.strip()
    if legacy_selected_model == MODEL_PLACEHOLDER:
        legacy_selected_model = ""

    generator_engine = config_data.get("generator_engine", legacy_engine)
    if generator_engine not in LLM_ENGINES:
        generator_engine = legacy_engine
    vision_engine = config_data.get("vision_engine", legacy_engine)
    if vision_engine not in LLM_ENGINES:
        vision_engine = legacy_engine

    generator_map, has_generator_map = _merge_engine_model_map(
        config_data.get("generator_selected_models"), legacy_map
    )
    vision_map, has_vision_map = _merge_engine_model_map(
        config_data.get("vision_selected_models"), legacy_map
    )

    generator_model = config_data.get("generator_model", "")
    if not isinstance(generator_model, str):
        generator_model = ""
    generator_model = generator_model.strip()
    if generator_model == MODEL_PLACEHOLDER:
        generator_model = ""
    if generator_model and (
        not has_generator_map or not generator_map.get(generator_engine)
    ):
        generator_map[generator_engine] = generator_model
    if not generator_map.get(generator_engine) and generator_engine == legacy_engine:
        if legacy_selected_model:
            generator_map[generator_engine] = legacy_selected_model

    vision_model = config_data.get("vision_model", "")
    if not isinstance(vision_model, str):
        vision_model = ""
    vision_model = vision_model.strip()
    if vision_model == MODEL_PLACEHOLDER:
        vision_model = ""
    if vision_model and (not has_vision_map or not vision_map.get(vision_engine)):
        vision_map[vision_engine] = vision_model
    if not vision_map.get(vision_engine) and vision_engine == legacy_engine:
        if legacy_selected_model:
            vision_map[vision_engine] = legacy_selected_model

    return {
        "legacy_engine": legacy_engine,
        "generator_engine": generator_engine,
        "vision_engine": vision_engine,
        "generator_selected_models": generator_map,
        "vision_selected_models": vision_map,
    }


def build_selection_payload(
    generator_engine,
    generator_selected_models,
    generator_menu_value,
    vision_engine,
    vision_selected_models,
    vision_menu_value,
):
    generator_map = _clean_engine_model_map(generator_selected_models)
    vision_map = _clean_engine_model_map(vision_selected_models)
    generator_menu_value = (
        generator_menu_value.strip()
        if isinstance(generator_menu_value, str)
        else ""
    )
    if generator_menu_value and generator_menu_value != MODEL_PLACEHOLDER:
        generator_map[generator_engine] = generator_menu_value
    vision_menu_value = (
        vision_menu_value.strip() if isinstance(vision_menu_value, str) else ""
    )
    if vision_menu_value and vision_menu_value != MODEL_PLACEHOLDER:
        vision_map[vision_engine] = vision_menu_value
    generator_model = generator_map.get(generator_engine, "")
    vision_model = vision_map.get(vision_engine, "")
    return {
        "engine": generator_engine,
        "selected_api_model": generator_model,
        "selected_api_models": dict(generator_map),
        "generator_engine": generator_engine,
        "generator_model": generator_model,
        "vision_engine": vision_engine,
        "vision_model": vision_model,
        "generator_selected_models": generator_map,
        "vision_selected_models": vision_map,
    }


class ModelSelectorMixin:
    def _set_api_model_options(self, context, engine):
        cached_models = self.available_models.get(engine, [])
        models = []
        if isinstance(cached_models, (list, tuple)):
            for model in cached_models:
                if model is None:
                    continue
                model_name = str(model).strip()
                if model_name and model_name not in models:
                    models.append(model_name)
        if context == "generator":
            menu = self.api_model_menu
            selected_models = self.generator_selected_models
            saved_model = self.saved_generator_api_model
            saved_engine = self.saved_generator_api_engine
        else:
            menu = self.image_api_model_menu
            selected_models = self.vision_selected_models
            saved_model = self.saved_vision_api_model
            saved_engine = self.saved_vision_api_engine

        selected_model = selected_models.get(engine, "")
        if not models:
            menu.configure(values=[MODEL_PLACEHOLDER])
            menu.set(MODEL_PLACEHOLDER)
            return
        model_list = [str(model) for model in models]
        menu.configure(values=model_list)
        default_model = preferred_default_model(model_list)
        menu.set(default_model)
        if saved_engine == engine:
            if saved_model in model_list:
                selected_model = saved_model
            if context == "generator":
                self.saved_generator_api_model = None
                self.saved_generator_api_engine = None
            else:
                self.saved_vision_api_model = None
                self.saved_vision_api_engine = None
        if selected_model not in model_list:
            selected_model = default_model
        menu.set(selected_model)
        selected_models[engine] = selected_model

    def _selection_state_payload(self):
        payload = build_selection_payload(
            self.engine_menu.get(),
            self.generator_selected_models,
            self.api_model_menu.get(),
            self.image_engine_menu.get(),
            self.vision_selected_models,
            self.image_api_model_menu.get(),
        )
        self.generator_selected_models = payload["generator_selected_models"]
        self.vision_selected_models = payload["vision_selected_models"]
        return payload

    def _persist_selection_state(self, include_ui_state=True):
        payload = self._selection_state_payload()
        config_data = getattr(self, "config_data", None)
        config_data = dict(config_data) if isinstance(config_data, dict) else {}
        config_data.update(payload)
        if include_ui_state and hasattr(self, "_collect_ui_state"):
            config_data["ui_state"] = self._collect_ui_state()
        try:
            save_config(config_data)
        except (OSError, ValueError):
            return False
        self.config_data = config_data
        return True

    def _on_engine_changed(self, engine, sync_profile=None):
        self._set_api_model_options("generator", engine)
        self._update_lm_studio_controls(
            engine,
            self.generator_auto_unload_checkbox,
            self.generator_clear_vram_button,
            self.generator_lm_studio_status_label,
        )
        self._refresh_profile("text", sync_temperature=sync_profile)
        schedule_ui_callback(self, 200, self._refresh_lm_studio_status)

    def _on_generator_engine_selected(self, engine):
        self._on_engine_changed(engine, sync_profile=True)
        self.update_engine_color()
        self._persist_selection_state()

    def _on_image_engine_selected(self, engine):
        self._on_image_engine_changed(engine, sync_profile=True)
        self.update_engine_color()
        self._persist_selection_state()

    def _on_api_model_changed(self, model):
        engine = self.engine_menu.get()
        if model and model != MODEL_PLACEHOLDER:
            self.generator_selected_models[engine] = model
        self._persist_selection_state()
        self._refresh_profile("text", sync_temperature=True)

    def _on_image_engine_changed(self, engine, sync_profile=None):
        self._set_api_model_options("vision", engine)
        self._update_lm_studio_controls(
            engine,
            self.image_auto_unload_checkbox,
            self.image_clear_vram_button,
            self.image_lm_studio_status_label,
        )
        self._refresh_profile("vision", sync_temperature=sync_profile)
        schedule_ui_callback(self, 200, self._refresh_lm_studio_status)

    def _on_image_api_model_changed(self, model):
        engine = self.image_engine_menu.get()
        if model and model != MODEL_PLACEHOLDER:
            self.vision_selected_models[engine] = model
        self._persist_selection_state()
        self._refresh_profile("vision", sync_temperature=True)

    def _fetch_available_models(self, context):
        if context == "generator":
            engine = self.engine_menu.get()
            status_label = self.status_label
        else:
            engine = self.image_engine_menu.get()
            status_label = self.image_status_label
        try:
            config_data = load_config()
        except (OSError, ValueError, json.JSONDecodeError) as error:
            status_label.configure(
                text=f"Could not read saved API settings: {error}",
                text_color="red",
            )
            return
        api_key = (
            ""
            if engine == LOCAL_ENGINE
            else config_data.get(
                "gemini_api_key" if engine == "Gemini" else "groq_api_key", ""
            )
        )
        if not isinstance(api_key, str):
            api_key = ""
        api_key = api_key.strip()
        if engine != LOCAL_ENGINE and not api_key:
            status_label.configure(
                text=f"Save your {engine} API key in Settings before fetching models.",
                text_color="red",
            )
            return
        self._set_fetch_buttons_state("disabled")
        status_label.configure(
            text=f"Fetching {engine} models...", text_color="gray"
        )
        threading.Thread(
            target=self._fetch_models_worker,
            args=(engine, api_key, context),
            daemon=True,
        ).start()

    def _fetch_models_worker(self, engine, api_key, context):
        try:
            models, fallback_message = fetch_provider_models(engine, api_key)
        except Exception as error:
            if engine == LOCAL_ENGINE:
                print(f"Could not fetch Local models: {error}")
            schedule_ui_callback(
                self, 0, self._on_models_error, engine, error, context
            )
            return
        schedule_ui_callback(
            self,
            0,
            self._on_models_fetched,
            engine,
            models,
            fallback_message,
            context,
        )

    def _on_models_fetched(
        self, engine, models, fallback_message=None, context="generator"
    ):
        model_list = []
        if isinstance(models, (list, tuple)):
            for model in models:
                if model is None:
                    continue
                model_name = str(model).strip()
                if model_name and model_name not in model_list:
                    model_list.append(str(model_name))
        if not model_list:
            self._on_models_error(
                engine,
                fallback_message or f"No {engine} models were returned.",
                context,
            )
            return
        models = model_list
        self.available_models[engine] = models
        cache_error = None
        if fallback_message is None:
            try:
                config_data = load_config()
                available_models = config_data.get("available_models", {})
                if not isinstance(available_models, dict):
                    available_models = {}
                available_models[engine] = models
                config_data["available_models"] = available_models
                config_data[model_cache_key(engine)] = models
                save_config(config_data)
                self.config_data = config_data
            except (OSError, ValueError, json.JSONDecodeError) as error:
                cache_error = error

        if self.engine_menu.get() == engine:
            self._set_api_model_options("generator", engine)
            self._refresh_profile("text", sync_temperature=True)
        if self.image_engine_menu.get() == engine:
            self._set_api_model_options("vision", engine)
            self._refresh_profile("vision", sync_temperature=True)
        self._persist_selection_state()
        self._set_fetch_buttons_state("normal")
        status_label = (
            self.status_label if context == "generator" else self.image_status_label
        )
        status_label.configure(
            text=(
                fallback_message
                or (
                    f"Fetched {len(models)} {engine} models, but could not cache them: "
                    f"{cache_error}"
                    if cache_error
                    else f"Fetched and cached {len(models)} {engine} models."
                )
            ),
            text_color="red" if fallback_message or cache_error else "green",
        )

    def _on_models_error(self, engine, error, context):
        self._set_fetch_buttons_state("normal")
        cached_models = self.available_models.get(engine, [])
        has_cached_models = isinstance(cached_models, (list, tuple)) and any(
            model is not None and str(model).strip()
            for model in cached_models
        )
        if has_cached_models:
            if self.engine_menu.get() == engine:
                self._set_api_model_options("generator", engine)
                self._refresh_profile("text", sync_temperature=False)
            if self.image_engine_menu.get() == engine:
                self._set_api_model_options("vision", engine)
                self._refresh_profile("vision", sync_temperature=False)
        status_label = (
            self.status_label if context == "generator" else self.image_status_label
        )
        status_label.configure(
            text=f"Could not fetch {engine} models: {error}", text_color="red"
        )

    def _set_fetch_buttons_state(self, state):
        self.generator_fetch_button.configure(state=state)
        self.image_fetch_button.configure(state=state)
