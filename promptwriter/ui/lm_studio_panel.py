import threading
from urllib.parse import urlparse

import requests

from promptwriter.config import LOCAL_ENGINE
from promptwriter.services.lm_studio_api import (
    get_lm_studio_loaded_models,
    unload_lm_studio_models,
)
from promptwriter.storage.config_store import get_lm_studio_base_url
from promptwriter.ui.generation_cancel import (
    get_local_generation_coordinator,
    schedule_ui_callback,
)


UNLOAD_BLOCKED_BY_GENERATION_STATUS = (
    "Cannot unload while a Local generation is running."
)


def lm_studio_endpoint():
    base_url = get_lm_studio_base_url()
    try:
        parsed = urlparse(base_url)
        hostname = parsed.hostname
        port = parsed.port
    except ValueError:
        return base_url
    if port:
        return f"{hostname}:{port}"
    return hostname or base_url


def describe_lm_studio_error(error):
    endpoint = lm_studio_endpoint()
    if isinstance(error, requests.exceptions.Timeout):
        return f"Timed out ({endpoint})"
    if isinstance(error, requests.exceptions.HTTPError):
        response = getattr(error, "response", None)
        status_code = getattr(response, "status_code", None)
        if status_code:
            return f"HTTP {status_code} ({endpoint})"
        return f"HTTP error ({endpoint})"
    if isinstance(error, requests.exceptions.RequestException):
        return f"Offline — cannot connect to {endpoint}"
    message = " ".join(str(error).split())
    if len(message) > 100:
        message = message[:99].rstrip() + "…"
    return message or "Unknown error"


def format_lm_studio_status(status):
    text = " ".join(str(status).split())
    if len(text) > 160:
        text = text[:159].rstrip() + "…"
    return f"LM Studio Status: {text}"


class LMStudioMixin:
    def _update_lm_studio_controls(
        self, engine, auto_unload_checkbox, clear_vram_button, status_label
    ):
        state = "normal" if engine == LOCAL_ENGINE else "disabled"
        auto_unload_checkbox.configure(state=state)
        clear_vram_button.configure(state=state)
        if engine == LOCAL_ENGINE:
            auto_unload_checkbox.grid()
            clear_vram_button.grid()
            status_label.grid()
            status_label.configure(state="normal")
        else:
            auto_unload_checkbox.grid_remove()
            clear_vram_button.grid_remove()
            status_label.grid_remove()
        if hasattr(self, "_schedule_generator_controls_sync"):
            self._schedule_generator_controls_sync()

    def _schedule_ui(self, delay, callback, *args):
        return schedule_ui_callback(self, delay, callback, *args)

    def _has_active_local_generation(self, exclude_token=None):
        return get_local_generation_coordinator(self).has_active(
            exclude_token=exclude_token
        )

    def _lm_studio_unload_lock_handle(self):
        lock = getattr(self, "_lm_studio_unload_lock", None)
        if lock is None:
            lock = threading.Lock()
            self._lm_studio_unload_lock = lock
        return lock

    def _has_local_engine_selected(self):
        return (
            self.engine_menu.get() == LOCAL_ENGINE
            or self.image_engine_menu.get() == LOCAL_ENGINE
        )

    def _refresh_lm_studio_status(self):
        if not self._has_local_engine_selected():
            return
        if self._lm_studio_status_check_in_progress:
            return
        self._lm_studio_status_check_in_progress = True
        if not self._schedule_ui(200, self._start_lm_studio_status_worker):
            self._lm_studio_status_check_in_progress = False

    def _start_lm_studio_status_worker(self):
        if not self._has_local_engine_selected():
            self._lm_studio_status_check_in_progress = False
            return
        threading.Thread(
            target=self._lm_studio_status_worker, daemon=True
        ).start()

    def _lm_studio_status_worker(self):
        try:
            try:
                loaded_models = get_lm_studio_loaded_models()
                model_names = list(dict.fromkeys(name for name, _ in loaded_models))
                status = ", ".join(model_names) if model_names else "Empty"
                color = "gray"
            except Exception as error:
                status = describe_lm_studio_error(error)
                color = "red"
            self._schedule_ui(
                0, self._finish_lm_studio_status_refresh, status, color
            )
        finally:
            self._lm_studio_status_check_in_progress = False

    def _finish_lm_studio_status_refresh(self, status, color):
        status_text = format_lm_studio_status(status)
        self.generator_lm_studio_status_label.configure(
            text=status_text, text_color=color
        )
        self.image_lm_studio_status_label.configure(
            text=status_text, text_color=color
        )
        self._schedule_generator_controls_sync()
        self._lm_studio_status_check_in_progress = False
        if self._has_local_engine_selected() and not getattr(
            self, "_closing", False
        ):
            self._schedule_ui(4000, self._refresh_lm_studio_status)

    def _clear_lm_studio_vram(self):
        if self._has_active_local_generation():
            self._set_lm_studio_status(
                UNLOAD_BLOCKED_BY_GENERATION_STATUS, "orange"
            )
            return
        self.generator_clear_vram_button.configure(state="disabled")
        self.image_clear_vram_button.configure(state="disabled")
        self._set_lm_studio_status("Unloading...", "gray")
        threading.Thread(
            target=self._clear_lm_studio_vram_worker,
            daemon=True,
        ).start()

    def _clear_lm_studio_vram_worker(self):
        coordinator = get_local_generation_coordinator(self)
        claim = coordinator.claim_unload()
        if claim == "active":
            self._schedule_ui(
                0,
                self._finish_lm_studio_unload,
                UNLOAD_BLOCKED_BY_GENERATION_STATUS,
                "orange",
            )
            return
        if claim == "busy":
            coordinator.wait_for_unload()
            self._schedule_ui(0, self._restore_lm_studio_controls)
            self._schedule_ui(0, self._refresh_lm_studio_status)
            return
        try:
            try:
                with self._lm_studio_unload_lock_handle():
                    unload_lm_studio_models()
                loaded_models = get_lm_studio_loaded_models()
                model_names = list(dict.fromkeys(name for name, _ in loaded_models))
                status = ", ".join(model_names) if model_names else "Empty"
                color = "gray"
            except Exception as error:
                status = f"Unload failed: {describe_lm_studio_error(error)}"
                color = "red"
        finally:
            coordinator.finish_unload()
        self._schedule_ui(0, self._finish_lm_studio_unload, status, color)

    def _finish_lm_studio_unload(self, status, color):
        self._set_lm_studio_status(status, color)
        self._restore_lm_studio_controls()

    def _restore_lm_studio_controls(self):
        self._update_lm_studio_controls(
            self.engine_menu.get(),
            self.generator_auto_unload_checkbox,
            self.generator_clear_vram_button,
            self.generator_lm_studio_status_label,
        )
        self._update_lm_studio_controls(
            self.image_engine_menu.get(),
            self.image_auto_unload_checkbox,
            self.image_clear_vram_button,
            self.image_lm_studio_status_label,
        )

    def _set_lm_studio_status(self, status, color):
        status_text = format_lm_studio_status(status)
        self.generator_lm_studio_status_label.configure(
            text=status_text, text_color=color
        )
        self.image_lm_studio_status_label.configure(
            text=status_text, text_color=color
        )
        self._schedule_generator_controls_sync()

    def _auto_unload_lm_studio_model(self):
        coordinator = get_local_generation_coordinator(self)
        claim = coordinator.claim_unload()
        if claim is not None:
            self._schedule_ui(0, self._refresh_lm_studio_status)
            return False
        try:
            try:
                with self._lm_studio_unload_lock_handle():
                    unload_lm_studio_models()
            except Exception as error:
                self._schedule_ui(
                    0,
                    self._set_lm_studio_status,
                    f"Unload failed: {describe_lm_studio_error(error)}",
                    "red",
                )
                return False
        finally:
            coordinator.finish_unload()
        self._schedule_ui(0, self._refresh_lm_studio_status)
        return True
