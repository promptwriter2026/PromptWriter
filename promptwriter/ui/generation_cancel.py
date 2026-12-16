import threading

from promptwriter.services.llm_client import GenerationCancelled


def raise_if_generation_cancelled(cancel_event):
    if cancel_event is not None and cancel_event.is_set():
        raise GenerationCancelled("Generation cancelled.")


class GenerationCancelMixin:
    def _cancel_attr(self, context):
        return "_image_cancel_event" if context == "image" else "_generator_cancel_event"

    def _generation_cancel_event(self, context):
        return getattr(self, self._cancel_attr(context), None)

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
