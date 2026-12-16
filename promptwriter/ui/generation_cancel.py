import threading
import tkinter

from promptwriter.services.llm_client import GenerationCancelled


_COORDINATOR_INIT_LOCK = threading.Lock()
_COORDINATOR_ATTR = "_local_generation_coordinator_instance"


def raise_if_generation_cancelled(cancel_event):
    if cancel_event is not None and cancel_event.is_set():
        raise GenerationCancelled("Generation cancelled.")


def schedule_ui_callback(widget, delay, callback, *args):
    """Schedule a Tk callback safely, skipping it once the window is closing."""
    if getattr(widget, "_closing", False):
        return False
    try:
        widget.after(delay, callback, *args)
    except (RuntimeError, tkinter.TclError, ValueError):
        return False
    return True


class LocalGenerationCoordinator:
    """Coordinates active Local generations with LM Studio unload requests."""

    def __init__(self):
        self._condition = threading.Condition()
        self._active_tokens = set()
        self._unloading = False

    def register(self, token):
        if token is None:
            return
        with self._condition:
            self._active_tokens.add(token)

    def unregister(self, token):
        if token is None:
            return
        with self._condition:
            self._active_tokens.discard(token)
            self._condition.notify_all()

    def has_active(self, exclude_token=None):
        with self._condition:
            return any(
                token is not exclude_token for token in self._active_tokens
            )

    def claim_unload(self, owner_token=None):
        with self._condition:
            if any(
                token is not owner_token for token in self._active_tokens
            ):
                return "active"
            if self._unloading:
                return "busy"
            self._unloading = True
            return None

    def finish_unload(self):
        with self._condition:
            self._unloading = False
            self._condition.notify_all()

    def wait_for_unload(self, cancel_event=None):
        while True:
            raise_if_generation_cancelled(cancel_event)
            with self._condition:
                if not self._unloading:
                    return
                self._condition.wait(timeout=0.05)


def get_local_generation_coordinator(host):
    coordinator = getattr(host, _COORDINATOR_ATTR, None)
    if coordinator is not None:
        return coordinator
    with _COORDINATOR_INIT_LOCK:
        coordinator = getattr(host, _COORDINATOR_ATTR, None)
        if coordinator is None:
            coordinator = LocalGenerationCoordinator()
            setattr(host, _COORDINATOR_ATTR, coordinator)
    return coordinator


class GenerationCancelMixin:
    def _cancel_attr(self, context):
        return "_image_cancel_event" if context == "image" else "_generator_cancel_event"

    def _generation_cancel_event(self, context):
        return getattr(self, self._cancel_attr(context), None)

    def _schedule_ui(self, delay, callback, *args):
        return schedule_ui_callback(self, delay, callback, *args)

    def _register_local_generation(self, cancel_event):
        get_local_generation_coordinator(self).register(cancel_event)

    def _unregister_local_generation(self, cancel_event):
        get_local_generation_coordinator(self).unregister(cancel_event)

    def _has_active_local_generation(self, exclude_token=None):
        return get_local_generation_coordinator(self).has_active(
            exclude_token=exclude_token
        )

    def _wait_for_lm_studio_unload(self, cancel_event=None):
        get_local_generation_coordinator(self).wait_for_unload(
            cancel_event=cancel_event
        )

    def _begin_generation(self, context):
        cancel_event = threading.Event()
        setattr(self, self._cancel_attr(context), cancel_event)
        return cancel_event

    def _finish_generation(self, context, cancel_event=None):
        current = self._generation_cancel_event(context)
        if current is None:
            return False
        if cancel_event is not None and current is not cancel_event:
            return False
        setattr(self, self._cancel_attr(context), None)
        return True

    def _is_generation_current(self, context, cancel_event):
        current = self._generation_cancel_event(context)
        if cancel_event is None:
            return current is None
        return current is cancel_event and not cancel_event.is_set()

    def _cancel_generation(self, context):
        cancel_event = self._generation_cancel_event(context)
        if cancel_event is None:
            return False
        cancel_event.set()
        return self._finish_generation(context, cancel_event)

    def _signal_cancel_all_generations(self):
        for context in ("generator", "image"):
            cancel_event = self._generation_cancel_event(context)
            if cancel_event is not None:
                cancel_event.set()
