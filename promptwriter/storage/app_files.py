import copy
import json
import os
import shutil
import tempfile
from pathlib import Path

from promptwriter.config import (
    APP_DIR,
    BASELINE_PROMPTS,
    BASELINE_PROMPTS_DIR,
    CONFIG_PATH,
    DATA_DIR,
    DEFAULT_CONFIG,
    DEFAULT_JSON_FILES,
    SYSTEM_PROMPTS_DIR,
    VISION_SYSTEM_PROMPTS_DIR,
)
from promptwriter.storage.history_db import initialize_history_database


LEGACY_BOOTSTRAP_PROMPTS = {
    SYSTEM_PROMPTS_DIR: ("Flux-2-Klein.txt",),
    VISION_SYSTEM_PROMPTS_DIR: ("Vision-Default.txt",),
}


def _ensure_baseline_prompts():
    for directory, names in BASELINE_PROMPTS.items():
        legacy_names = LEGACY_BOOTSTRAP_PROMPTS.get(directory, ())
        existing = list(directory.glob("*.txt"))
        if any(path.name not in legacy_names for path in existing):
            continue
        for path in existing:
            path.unlink(missing_ok=True)
        for name in names:
            source = BASELINE_PROMPTS_DIR / name
            if not source.is_file():
                raise FileNotFoundError(
                    f"Default system prompt is missing: {source}"
                )
            shutil.copyfile(source, directory / name)


def ensure_app_files():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    SYSTEM_PROMPTS_DIR.mkdir(parents=True, exist_ok=True)
    VISION_SYSTEM_PROMPTS_DIR.mkdir(parents=True, exist_ok=True)
    (APP_DIR / "defaults").mkdir(parents=True, exist_ok=True)

    for path, default_value in DEFAULT_JSON_FILES.items():
        if not path.exists():
            write_json(path, default_value)

    if not CONFIG_PATH.exists():
        write_json(CONFIG_PATH, DEFAULT_CONFIG)
    initialize_history_database()

    _ensure_baseline_prompts()


def read_json(path, default_value):
    with path.open("r", encoding="utf-8") as data_file:
        value = json.load(data_file)
    if not isinstance(value, type(default_value)):
        raise ValueError(f"Expected {type(default_value).__name__} in {path.name}")
    return value


def write_bytes_atomic(path, content):
    """Write bytes to a sibling temp file, then replace the target atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    temp_path = Path(temp_name)
    try:
        with os.fdopen(fd, "wb") as data_file:
            fd = None
            data_file.write(content)
            data_file.flush()
            os.fsync(data_file.fileno())
        os.replace(temp_path, path)
        temp_path = None
    except Exception:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        if temp_path is not None:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise


def write_text_atomic(path, content):
    """Write text to a sibling temp file, then replace the target atomically."""
    write_bytes_atomic(path, content.encode("utf-8"))


def write_json_atomic(path, value):
    write_text_atomic(path, json.dumps(value, indent=2))


def write_json(path, value):
    write_json_atomic(path, value)


def _corrupt_backup_path(path):
    candidate = path.with_name(f"{path.name}.corrupt.bak")
    index = 2
    while candidate.exists():
        candidate = path.with_name(f"{path.name}.corrupt.{index}.bak")
        index += 1
    return candidate


def quarantine_corrupt_json(path):
    """Move a corrupt JSON file to a unique backup path when possible."""
    try:
        if not path.exists():
            return None
        backup_path = _corrupt_backup_path(path)
        path.replace(backup_path)
        return backup_path
    except OSError:
        return None


def read_json_safe(path, default_value):
    """Read JSON, replacing malformed/type-invalid files with a valid default.

    Corrupt files are preserved as ``<name>.corrupt.bak`` before a default is
    written, so invalid input cannot crash startup or silently destroy data.
    """
    try:
        return read_json(path, default_value)
    except FileNotFoundError:
        return copy.deepcopy(default_value)
    except (json.JSONDecodeError, UnicodeDecodeError, ValueError):
        quarantine_corrupt_json(path)
        try:
            write_json(path, copy.deepcopy(default_value))
        except (OSError, TypeError, ValueError):
            pass
        return copy.deepcopy(default_value)
    except OSError:
        return copy.deepcopy(default_value)
