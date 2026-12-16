import random
import re
import threading
import time
from urllib.parse import quote

import requests

from promptwriter.config import LOCAL_ENGINE
from promptwriter.storage.config_store import get_lm_studio_base_url
from promptwriter.utils.text import strip_think_tags

DEFAULT_TEXT_TOP_P = 0.95
DEFAULT_VISION_TOP_P = 0.2
DEFAULT_GROQ_MAX_TOKENS = 6500
DEFAULT_LOCAL_MAX_TOKENS = 2048
MAX_PRESENCE_PENALTY = 2.0

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
# Transient Gemini failures retry with an exponential backoff before failing over.
GEMINI_5XX_MAX_RETRIES = 3
GEMINI_5XX_BACKOFF_SECONDS = (2.0, 4.0, 8.0)
# Rate-limited models only get one quick retry so zero-quota models do not stall.
GEMINI_429_MAX_RETRIES = 1
GEMINI_429_RETRY_DELAY_SECONDS = 2.0
GEMINI_RETRY_JITTER_MIN = 0.2
GEMINI_RETRY_JITTER_MAX = 1.2
# How many alternate models to try after the selected model keeps failing.
GEMINI_MAX_FALLBACK_MODELS = 2
GEMINI_TRANSIENT_STATUS_CODES = frozenset({408, 500, 502, 503, 504})
GEMINI_FAILOVER_STATUS_CODES = frozenset({400, 404})
GEMINI_STATUS_REASONS = {
    429: "rate limited",
    500: "server error",
    502: "bad gateway",
    503: "overloaded",
    504: "gateway timeout",
}


class GeminiAPIError(requests.exceptions.RequestException):
    """Gemini HTTP/API failure with the parsed detail and a failover hint."""

    def __init__(
        self,
        message,
        status_code=None,
        api_status=None,
        allow_failover=True,
        retry_label=None,
    ):
        super().__init__(message)
        self.status_code = status_code
        self.api_status = api_status
        self.allow_failover = allow_failover
        self.retry_label = retry_label


class GenerationCancelled(Exception):
    """Raised when an in-progress generation is cancelled by the user."""


def _raise_if_cancelled(cancel_event):
    if cancel_event is not None and cancel_event.is_set():
        raise GenerationCancelled("Generation cancelled.")


def _wait_with_cancel(cancel_event, sleep_fn, delay):
    _raise_if_cancelled(cancel_event)
    if cancel_event is None:
        sleep_fn(delay)
        return
    wait = getattr(cancel_event, "wait", None)
    if callable(wait):
        if wait(delay) or cancel_event.is_set():
            raise GenerationCancelled("Generation cancelled.")
        return
    sleep_fn(delay)
    _raise_if_cancelled(cancel_event)


def _post_with_cancel(url, headers, payload, timeout, cancel_event):
    if cancel_event is None:
        return requests.post(url, headers=headers, json=payload, timeout=timeout)
    _raise_if_cancelled(cancel_event)
    result = {}
    finished = threading.Event()

    def _make_request():
        try:
            result["response"] = requests.post(
                url, headers=headers, json=payload, timeout=timeout
            )
        except Exception as error:
            result["error"] = error
        finally:
            finished.set()

    threading.Thread(target=_make_request, daemon=True).start()
    while not finished.wait(0.05):
        if cancel_event.is_set():
            raise GenerationCancelled("Generation cancelled.")
    _raise_if_cancelled(cancel_event)
    if "error" in result:
        raise result["error"]
    return result["response"]


def _presence_penalty_value(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    penalty = float(value)
    if not 0.0 < penalty <= MAX_PRESENCE_PENALTY:
        return None
    return penalty


def _split_request_text(request_text, system_prompt):
    if isinstance(request_text, dict):
        system = request_text.get("system", system_prompt)
        user_text = request_text.get("user", "")
    else:
        system = system_prompt
        user_text = request_text
    if not isinstance(system, str):
        system = ""
    if not isinstance(user_text, str):
        raise ValueError("The user prompt must be text.")
    return system.strip(), user_text.strip()


def _build_user_content(user_text, image_base64):
    if not image_base64:
        return user_text
    return [
        {"type": "text", "text": user_text},
        {
            "type": "image_url",
            "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"},
        },
    ]


def _build_chat_messages(system_prompt, user_text, image_base64):
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append(
        {"role": "user", "content": _build_user_content(user_text, image_base64)}
    )
    return messages


def _gemini_url(model):
    return f"{GEMINI_API_BASE}/{quote(model, safe='')}:generateContent"


def _gemini_error_details(response):
    """Extract status code, message, and API status from a Gemini error body."""
    status_code = getattr(response, "status_code", None)
    if not isinstance(status_code, int):
        status_code = None
    message = None
    api_status = None
    try:
        data = response.json()
    except ValueError:
        data = None
    if isinstance(data, dict):
        error = data.get("error")
        if isinstance(error, dict):
            text = error.get("message")
            if isinstance(text, str) and text.strip():
                message = text.strip()
            status = error.get("status")
            if isinstance(status, str) and status.strip():
                api_status = status.strip()
            code = error.get("code")
            if status_code is None and isinstance(code, int):
                status_code = code
    if message is None:
        reason = getattr(response, "reason", None)
        if isinstance(reason, str) and reason.strip():
            message = reason.strip()
        elif status_code is not None:
            message = f"HTTP {status_code}"
        else:
            message = "unknown error"
    return status_code, message, api_status


def _format_gemini_error(status_code, message, api_status):
    label = "Gemini API error"
    if status_code is not None:
        label += f" {status_code}"
    if api_status:
        label += f" ({api_status})"
    return f"{label}: {message}"


def _gemini_error_kind(status_code):
    if status_code is None:
        return "fatal"
    if status_code in GEMINI_TRANSIENT_STATUS_CODES or status_code >= 500:
        return "transient"
    if status_code == 429:
        return "rate_limited"
    if status_code in GEMINI_FAILOVER_STATUS_CODES:
        return "failover"
    return "fatal"


def _gemini_retry_message(status_code, attempt, total):
    reason = GEMINI_STATUS_REASONS.get(status_code)
    if not reason:
        reason = (
            "temporarily unavailable"
            if status_code is not None and status_code >= 500
            else "error"
        )
    return f"Gemini {status_code} {reason}, retrying ({attempt}/{total})..."


def _gemini_fallback_rank(name):
    normalized = name.lower()
    if "flash-lite" in normalized:
        return 0
    if "flash" in normalized:
        return 1
    if "pro" in normalized:
        return 3
    return 2


def _gemini_candidate_models(primary, fallback_models):
    ordered = [primary]
    seen = {primary}
    ranked = []
    for position, model in enumerate(fallback_models or []):
        if not isinstance(model, str):
            continue
        name = model.strip()
        if not name or name in seen:
            continue
        ranked.append((_gemini_fallback_rank(name), position, name))
    ranked.sort(key=lambda item: (item[0], item[1]))
    for _, _, name in ranked:
        if len(ordered) - 1 >= GEMINI_MAX_FALLBACK_MODELS:
            break
        if name in seen:
            continue
        seen.add(name)
        ordered.append(name)
    return ordered


def _parse_gemini_response(response):
    response_data = response.json()
    if not isinstance(response_data, dict):
        raise ValueError("Gemini returned an invalid response.")
    candidates = response_data.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        prompt_feedback = response_data.get("promptFeedback")
        block_reason = (
            prompt_feedback.get("blockReason")
            if isinstance(prompt_feedback, dict)
            else None
        )
        if isinstance(block_reason, str) and block_reason.strip():
            raise ValueError(
                f"Gemini blocked the request: {block_reason.strip()}."
            )
        raise ValueError("Gemini returned no generated candidates.")
    candidate = candidates[0]
    content = candidate.get("content", {}) if isinstance(candidate, dict) else {}
    parts = content.get("parts", []) if isinstance(content, dict) else []
    generated_text = "\n".join(
        part["text"]
        for part in parts
        if isinstance(part, dict)
        and part.get("thought") is not True
        and isinstance(part.get("text"), str)
    ).strip()
    if not generated_text:
        raise ValueError("Gemini returned an empty response.")
    usage = response_data.get("usage", {})
    total_used = usage.get("total_tokens", 0) if isinstance(usage, dict) else 0
    return generated_text, total_used


def _wait_before_retry(
    sleep_fn,
    jitter_fn,
    base_delay,
    status_callback,
    api_error,
    attempt,
    total,
    cancel_event=None,
):
    _raise_if_cancelled(cancel_event)
    if status_callback:
        if api_error.status_code is None:
            reason = api_error.retry_label or "connection error"
            message = f"Gemini {reason}, retrying ({attempt}/{total})..."
        else:
            message = _gemini_retry_message(api_error.status_code, attempt, total)
        status_callback(message)
    delay = base_delay + jitter_fn(GEMINI_RETRY_JITTER_MIN, GEMINI_RETRY_JITTER_MAX)
    _wait_with_cancel(cancel_event, sleep_fn, delay)


def _request_gemini_attempt(
    api_key,
    model,
    payload,
    *,
    status_callback,
    sleep_fn,
    jitter_fn,
    timeout,
    cancel_event=None,
):
    url = _gemini_url(model)
    headers = {
        "x-goog-api-key": api_key,
        "Content-Type": "application/json",
    }
    transient_retries = 0
    rate_limit_retries = 0
    while True:
        _raise_if_cancelled(cancel_event)
        try:
            response = _post_with_cancel(
                url, headers, payload, timeout, cancel_event
            )
        except GenerationCancelled:
            raise
        except requests.exceptions.RequestException as error:
            kind = "transient"
            api_error = GeminiAPIError(
                f"Gemini connection error: {error}",
                status_code=None,
                allow_failover=True,
            )
        else:
            _raise_if_cancelled(cancel_event)
            if 200 <= response.status_code < 300:
                try:
                    parsed = _parse_gemini_response(response)
                except (ValueError, requests.exceptions.RequestException) as error:
                    _raise_if_cancelled(cancel_event)
                    detail = str(error).strip() or "invalid response"
                    message = (
                        detail
                        if detail.lower().startswith("gemini ")
                        else f"Gemini returned an invalid response: {detail}"
                    )
                    kind = "transient"
                    api_error = GeminiAPIError(
                        message,
                        status_code=None,
                        allow_failover=True,
                        retry_label="invalid response",
                    )
                else:
                    _raise_if_cancelled(cancel_event)
                    return parsed
            else:
                status_code, message, api_status = _gemini_error_details(response)
                kind = _gemini_error_kind(status_code)
                api_error = GeminiAPIError(
                    _format_gemini_error(status_code, message, api_status),
                    status_code=status_code,
                    api_status=api_status,
                    allow_failover=kind != "fatal",
                )

        if kind == "transient" and transient_retries < GEMINI_5XX_MAX_RETRIES:
            transient_retries += 1
            delay = GEMINI_5XX_BACKOFF_SECONDS[transient_retries - 1]
            _wait_before_retry(
                sleep_fn,
                jitter_fn,
                delay,
                status_callback,
                api_error,
                transient_retries,
                GEMINI_5XX_MAX_RETRIES,
                cancel_event=cancel_event,
            )
            continue
        if kind == "rate_limited" and rate_limit_retries < GEMINI_429_MAX_RETRIES:
            rate_limit_retries += 1
            _wait_before_retry(
                sleep_fn,
                jitter_fn,
                GEMINI_429_RETRY_DELAY_SECONDS,
                status_callback,
                api_error,
                rate_limit_retries,
                GEMINI_429_MAX_RETRIES,
                cancel_event=cancel_event,
            )
            continue
        raise api_error


def _request_gemini(
    api_key,
    api_model,
    payload,
    *,
    fallback_models=None,
    status_callback=None,
    sleep_fn=None,
    jitter_fn=None,
    timeout=60,
    cancel_event=None,
):
    if sleep_fn is None:
        sleep_fn = time.sleep
    if jitter_fn is None:
        jitter_fn = random.uniform
    models = _gemini_candidate_models(api_model, fallback_models)
    last_error = None
    for index, model in enumerate(models):
        _raise_if_cancelled(cancel_event)
        if index > 0 and status_callback:
            status_callback(f"Switching to fallback model {model}...")
        try:
            generated_text, total_used = _request_gemini_attempt(
                api_key,
                model,
                payload,
                status_callback=status_callback,
                sleep_fn=sleep_fn,
                jitter_fn=jitter_fn,
                timeout=timeout,
                cancel_event=cancel_event,
            )
        except GeminiAPIError as error:
            last_error = error
            if not error.allow_failover:
                raise
            continue
        _raise_if_cancelled(cancel_event)
        return generated_text, total_used, model
    if last_error is not None:
        raise last_error
    raise ValueError("Gemini request failed.")


def request_generated_prompt(
    engine,
    api_key,
    api_model,
    request_text,
    image_base64=None,
    include_quota=False,
    temperature=0.7,
    system_prompt=None,
    top_p=None,
    presence_penalty=None,
    min_p=None,
    repeat_penalty=None,
    max_tokens=None,
    disable_thinking=False,
    base_url=None,
    fallback_models=None,
    status_callback=None,
    return_model=False,
    sleep_fn=None,
    jitter_fn=None,
    cancel_event=None,
):
    _raise_if_cancelled(cancel_event)
    system_text, user_text = _split_request_text(request_text, system_prompt)
    default_top_p = DEFAULT_VISION_TOP_P if image_base64 else DEFAULT_TEXT_TOP_P

    url = None
    headers = None
    payload = None
    if engine == "Gemini":
        parts = [{"text": user_text}]
        if image_base64:
            parts.append(
                {
                    "inline_data": {
                        "mime_type": "image/jpeg",
                        "data": image_base64,
                    }
                }
            )
        generation_config = {"temperature": float(temperature)}
        if top_p is not None:
            generation_config["topP"] = float(top_p)
        if max_tokens is not None:
            generation_config["maxOutputTokens"] = int(max_tokens)
        payload = {
            "contents": [{"parts": parts}],
            "generationConfig": generation_config,
        }
        if system_text:
            payload["system_instruction"] = {"parts": [{"text": system_text}]}
    elif engine == "Groq":
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": api_model,
            "messages": _build_chat_messages(
                system_text, user_text, image_base64
            ),
            "temperature": float(temperature),
            "top_p": float(default_top_p if top_p is None else top_p),
            "max_tokens": int(
                DEFAULT_GROQ_MAX_TOKENS if max_tokens is None else max_tokens
            ),
        }
        presence = _presence_penalty_value(presence_penalty)
        if presence is not None:
            payload["presence_penalty"] = presence
    elif engine == LOCAL_ENGINE:
        lm_base_url = (base_url or get_lm_studio_base_url()).rstrip("/")
        url = f"{lm_base_url}/v1/chat/completions"
        headers = {
            "Authorization": "Bearer local-key",
            "Content-Type": "application/json",
        }
        payload = {
            "model": api_model,
            "messages": _build_chat_messages(
                system_text, user_text, image_base64
            ),
            "temperature": float(temperature),
            "top_p": float(default_top_p if top_p is None else top_p),
            "max_tokens": int(
                DEFAULT_LOCAL_MAX_TOKENS if max_tokens is None else max_tokens
            ),
        }
        presence = _presence_penalty_value(presence_penalty)
        if presence is not None:
            payload["presence_penalty"] = presence
        if disable_thinking:
            # LM Studio rejects "off"; "none" is its supported disable value.
            payload["reasoning_effort"] = "none"
        if min_p is not None:
            payload["min_p"] = float(min_p)
        if repeat_penalty is not None:
            payload["repeat_penalty"] = float(repeat_penalty)
    else:
        raise ValueError(f"Unsupported LLM engine: {engine}")

    timeout = 300 if engine == LOCAL_ENGINE else 60
    model_used = api_model

    if engine == "Gemini":
        generated_text, total_used, model_used = _request_gemini(
            api_key,
            api_model,
            payload,
            fallback_models=fallback_models,
            status_callback=status_callback,
            sleep_fn=sleep_fn,
            jitter_fn=jitter_fn,
            timeout=timeout,
            cancel_event=cancel_event,
        )
        quota = None
    else:
        _raise_if_cancelled(cancel_event)
        response = _post_with_cancel(
            url, headers, payload, timeout, cancel_event
        )
        _raise_if_cancelled(cancel_event)
        response.raise_for_status()
        quota = None
        if engine == "Groq":
            quota = (
                response.headers.get("x-ratelimit-remaining-tokens"),
                response.headers.get("x-ratelimit-limit-tokens"),
            )
        response_data = response.json()
        _raise_if_cancelled(cancel_event)
        if not isinstance(response_data, dict):
            raise ValueError(f"{engine} returned an invalid response.")
        usage = response_data.get("usage", {})
        total_used = usage.get("total_tokens", 0) if isinstance(usage, dict) else 0
        choices = response_data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ValueError(f"{engine} returned no chat completion choices.")
        message = choices[0].get("message", {})
        if not isinstance(message, dict):
            raise ValueError(f"{engine} returned an invalid chat message.")
        content = message.get("content")
        reasoning_content = message.get("reasoning_content")
        if content is None:
            content = ""
        if isinstance(content, list):
            content = "\n".join(
                part["text"]
                for part in content
                if isinstance(part, dict) and isinstance(part.get("text"), str)
            )
        if not isinstance(content, str):
            raise ValueError(f"{engine} returned a response without text content.")
        generated_text = content.strip()
        if not generated_text:
            if isinstance(reasoning_content, str) and reasoning_content.strip():
                raise ValueError(
                    f"{engine} used its entire output budget on reasoning and "
                    "returned no final answer. Increase max_tokens or disable the "
                    "model's thinking mode."
                )
            raise ValueError(f"{engine} returned an empty response.")

    generated_text = strip_think_tags(generated_text)
    _raise_if_cancelled(cancel_event)
    if not generated_text:
        raise ValueError(
            f"{engine} returned only reasoning text without a final answer."
        )
    if re.fullmatch(
        r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?",
        generated_text,
    ):
        raise ValueError(
            f"{engine} returned numeric content instead of a generated prompt: "
            f"{generated_text}"
        )
    _raise_if_cancelled(cancel_event)
    if return_model:
        return generated_text, quota, total_used, model_used
    if include_quota:
        return generated_text, quota, total_used
    return generated_text
