import re

PROMPT_NAME_PATTERN = re.compile(r"[\w .-]+", flags=re.UNICODE)
PROMPT_NAME_ERROR = (
    "Use letters, numbers, spaces, dots, underscores, or hyphens"
)


def is_valid_prompt_name(model_name):
    if not isinstance(model_name, str):
        return False
    model_name = model_name.strip()
    if not model_name or model_name in (".", ".."):
        return False
    return PROMPT_NAME_PATTERN.fullmatch(model_name) is not None
