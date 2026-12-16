import copy
import json
import os
import sqlite3
import tempfile
import zipfile
from contextlib import closing
from datetime import datetime
from pathlib import Path

from promptwriter import __version__
from promptwriter.config import (
    BACKUPS_DIR,
    CAMERAS_PATH,
    CONFIG_PATH,
    DEFAULT_CONFIG,
    HISTORY_DB_PATH,
    LORA_PROFILES_PATH,
    MODEL_PROFILES_PATH,
    SYSTEM_PROMPTS_DIR,
    VISION_SYSTEM_PROMPTS_DIR,
)
from promptwriter.storage.app_files import (
    write_bytes_atomic,
    write_json_atomic,
    write_text_atomic,
)
from promptwriter.storage.history_db import HISTORY_COLUMNS, HISTORY_SCHEMA_SQL
from promptwriter.storage.personal_data_reset import API_KEY_FIELDS
from promptwriter.utils.prompt_names import is_valid_prompt_name

BACKUP_FORMAT = "pwlp-backup"
BACKUP_VERSION = 1
MANIFEST_NAME = "manifest.json"

CATEGORY_SETTINGS = "settings"
CATEGORY_SYSTEM_PROMPTS = "system_prompts"
CATEGORY_API_KEYS = "api_keys"
CATEGORY_HISTORY = "history"
CATEGORY_ORDER = (
    CATEGORY_SETTINGS,
    CATEGORY_SYSTEM_PROMPTS,
    CATEGORY_API_KEYS,
    CATEGORY_HISTORY,
)
CATEGORY_LABELS = {
    CATEGORY_SETTINGS: "Settings & Model Profiles",
    CATEGORY_SYSTEM_PROMPTS: "System Prompts",
    CATEGORY_API_KEYS: "API Keys",
    CATEGORY_HISTORY: "History",
}

RESTORE_MODE_REPLACE = "replace"
RESTORE_MODE_MERGE = "merge"
RESTORE_MODES = (RESTORE_MODE_REPLACE, RESTORE_MODE_MERGE)

SETTINGS_CONFIG_MEMBER = "settings/config.json"
SETTINGS_MODEL_PROFILES_MEMBER = "settings/model_profiles.json"
SETTINGS_LORA_PROFILES_MEMBER = "settings/lora_profiles.json"
SETTINGS_CAMERAS_MEMBER = "settings/cameras.json"
SETTINGS_MEMBER_TYPES = {
    SETTINGS_CONFIG_MEMBER: dict,
    SETTINGS_MODEL_PROFILES_MEMBER: dict,
    SETTINGS_LORA_PROFILES_MEMBER: list,
    SETTINGS_CAMERAS_MEMBER: list,
}
API_KEYS_MEMBER = "api_keys/api_keys.json"
HISTORY_MEMBER = "history/history.db"
PROMPTS_TEXT_PREFIX = "system_prompts/text/"
PROMPTS_VISION_PREFIX = "system_prompts/vision/"
_HISTORY_CONTENT_COLUMNS = tuple(
    column for column in HISTORY_COLUMNS if column != "id"
)


class BackupError(ValueError):
    """Raised when a backup archive cannot be created, read, or restored."""


def _normalize_restore_mode(mode):
    if mode not in RESTORE_MODES:
        raise BackupError(f"Unknown restore mode: {mode!r}")
    return mode


def _normalize_categories(categories):
    if categories is None:
        return list(CATEGORY_ORDER)
    if isinstance(categories, str):
        categories = [categories]
    try:
        selected = list(categories)
    except TypeError:
        raise BackupError("Backup categories must be a collection of names.")
    unknown = [
        category for category in selected if category not in CATEGORY_ORDER
    ]
    if unknown:
        raise BackupError(f"Unknown backup category: {unknown[0]}")
    ordered = [category for category in CATEGORY_ORDER if category in selected]
    if not ordered:
        raise BackupError("Select at least one backup category.")
    return ordered


def _json_bytes(value):
    return json.dumps(value, indent=2).encode("utf-8")


def _read_export_json(path, default, expected_type):
    path = Path(path)
    if not path.is_file():
        return copy.deepcopy(default)
    try:
        with path.open("r", encoding="utf-8") as data_file:
            value = json.load(data_file)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise BackupError(f"Could not read {path.name} for backup: {error}")
    if not isinstance(value, expected_type):
        raise BackupError(
            f"Expected {expected_type.__name__} in {path.name} for backup."
        )
    return value


def _collect_prompt_entries(directory, prefix, entries):
    directory = Path(directory)
    if not directory.is_dir():
        return
    for path in sorted(directory.glob("*.txt")):
        if not path.is_file():
            continue
        if not is_valid_prompt_name(path.stem):
            raise BackupError(
                f"Invalid system prompt file name for backup: {path.name}"
            )
        try:
            raw = path.read_bytes()
            raw.decode("utf-8")
        except (OSError, UnicodeDecodeError) as error:
            raise BackupError(
                f"Could not read system prompt {path.name} for backup: {error}"
            )
        entries[f"{prefix}{path.name}"] = raw


def _history_snapshot_bytes():
    try:
        with tempfile.TemporaryDirectory() as temp_dir:
            snapshot_path = Path(temp_dir) / "history.db"
            if Path(HISTORY_DB_PATH).is_file():
                source = sqlite3.connect(str(HISTORY_DB_PATH), timeout=10)
                try:
                    target = sqlite3.connect(str(snapshot_path))
                    try:
                        source.backup(target)
                    finally:
                        target.close()
                finally:
                    source.close()
            else:
                with closing(
                    sqlite3.connect(str(snapshot_path))
                ) as connection, connection:
                    connection.execute(HISTORY_SCHEMA_SQL)
            return snapshot_path.read_bytes()
    except (OSError, sqlite3.Error) as error:
        raise BackupError(f"Could not read history database for backup: {error}")


def _write_zip_atomic(destination, entries):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=str(destination.parent),
    )
    os.close(fd)
    temp_path = Path(temp_name)
    try:
        with zipfile.ZipFile(
            temp_path, "w", compression=zipfile.ZIP_DEFLATED
        ) as archive:
            for name, content in entries.items():
                archive.writestr(name, content)
        os.replace(temp_path, destination)
        temp_path = None
    except Exception:
        if temp_path is not None:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                pass
        raise


def export_backup(destination, categories=None):
    destination = Path(destination)
    selected = _normalize_categories(categories)
    entries = {}
    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")

    if CATEGORY_SETTINGS in selected:
        config = _read_export_json(CONFIG_PATH, DEFAULT_CONFIG, dict)
        settings_config = {
            key: value
            for key, value in config.items()
            if key not in API_KEY_FIELDS
        }
        entries[SETTINGS_CONFIG_MEMBER] = _json_bytes(settings_config)
        for member, path, default, expected_type in (
            (
                SETTINGS_MODEL_PROFILES_MEMBER,
                MODEL_PROFILES_PATH,
                {},
                dict,
            ),
            (
                SETTINGS_LORA_PROFILES_MEMBER,
                LORA_PROFILES_PATH,
                [],
                list,
            ),
            (SETTINGS_CAMERAS_MEMBER, CAMERAS_PATH, [], list),
        ):
            value = _read_export_json(path, default, expected_type)
            entries[member] = _json_bytes(value)

    if CATEGORY_API_KEYS in selected:
        config = _read_export_json(CONFIG_PATH, DEFAULT_CONFIG, dict)
        api_keys = {}
        for field in API_KEY_FIELDS:
            value = config.get(field, "")
            api_keys[field] = value if isinstance(value, str) else ""
        entries[API_KEYS_MEMBER] = _json_bytes(api_keys)

    if CATEGORY_SYSTEM_PROMPTS in selected:
        _collect_prompt_entries(
            SYSTEM_PROMPTS_DIR, PROMPTS_TEXT_PREFIX, entries
        )
        _collect_prompt_entries(
            VISION_SYSTEM_PROMPTS_DIR, PROMPTS_VISION_PREFIX, entries
        )

    if CATEGORY_HISTORY in selected:
        entries[HISTORY_MEMBER] = _history_snapshot_bytes()

    manifest = {
        "format": BACKUP_FORMAT,
        "version": BACKUP_VERSION,
        "timestamp": timestamp,
        "app_version": __version__,
        "categories": list(selected),
    }
    entries[MANIFEST_NAME] = _json_bytes(manifest)
    _write_zip_atomic(destination, entries)
    return {
        "path": str(destination),
        "categories": list(selected),
        "manifest": manifest,
    }


def _validate_member_name(raw_name):
    if not isinstance(raw_name, str) or not raw_name:
        raise BackupError("Backup archive contains an empty file name.")
    if "\x00" in raw_name:
        raise BackupError("Backup archive contains an invalid file name.")
    is_directory = raw_name.endswith("/")
    candidate = raw_name[:-1] if is_directory else raw_name
    if (
        not candidate
        or candidate.startswith("/")
        or "\\" in candidate
        or ":" in candidate
        or any(ord(character) < 32 for character in candidate)
    ):
        raise BackupError(f"Unsafe path in backup archive: {raw_name}")
    parts = candidate.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise BackupError(f"Unsafe path in backup archive: {raw_name}")
    return parts, is_directory


def _parse_json_member(name, data):
    try:
        return json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise BackupError(f"Invalid JSON in backup file {name}: {error}")


def _validate_manifest(raw_bytes):
    manifest = _parse_json_member(MANIFEST_NAME, raw_bytes)
    if not isinstance(manifest, dict):
        raise BackupError("Backup manifest must be a JSON object.")
    if "format" in manifest and manifest.get("format") != BACKUP_FORMAT:
        raise BackupError("Unrecognized backup manifest format.")
    version = manifest.get("version")
    if isinstance(version, bool) or not isinstance(version, int):
        raise BackupError(f"Unsupported backup version: {version!r}")
    if version != BACKUP_VERSION:
        raise BackupError(f"Unsupported backup version: {version!r}")
    timestamp = manifest.get("timestamp")
    if not isinstance(timestamp, str) or not timestamp.strip():
        raise BackupError("Backup manifest is missing a timestamp.")
    categories = manifest.get("categories")
    if not isinstance(categories, list) or not categories:
        raise BackupError("Backup manifest must include categories.")
    seen = []
    for category in categories:
        if not isinstance(category, str) or category not in CATEGORY_ORDER:
            raise BackupError(f"Unknown backup category in manifest: {category!r}")
        if category in seen:
            raise BackupError(f"Duplicate backup category in manifest: {category}")
        seen.append(category)
    validated = dict(manifest)
    validated["categories"] = [
        category for category in CATEGORY_ORDER if category in seen
    ]
    return validated


def _classify_member(name):
    if name in SETTINGS_MEMBER_TYPES:
        return CATEGORY_SETTINGS
    if name == API_KEYS_MEMBER:
        return CATEGORY_API_KEYS
    if name == HISTORY_MEMBER:
        return CATEGORY_HISTORY
    for prefix in (PROMPTS_TEXT_PREFIX, PROMPTS_VISION_PREFIX):
        if name.startswith(prefix):
            filename = name[len(prefix) :]
            if (
                "/" in filename
                or not filename.endswith(".txt")
                or not is_valid_prompt_name(filename[:-4])
            ):
                raise BackupError(
                    f"Invalid system prompt file in backup archive: {name}"
                )
            return CATEGORY_SYSTEM_PROMPTS
    raise BackupError(f"Unexpected file in backup archive: {name}")


def _validate_history_bytes(data):
    if not data.startswith(b"SQLite format 3\x00"):
        raise BackupError("Invalid history database in backup archive.")
    try:
        with tempfile.TemporaryDirectory() as temp_dir:
            db_path = Path(temp_dir) / "history.db"
            db_path.write_bytes(data)
            with closing(sqlite3.connect(str(db_path))) as connection:
                check = connection.execute("PRAGMA quick_check").fetchone()
                if not check or check[0] != "ok":
                    raise BackupError(
                        "Invalid history database in backup archive."
                    )
                columns = {
                    row[1]
                    for row in connection.execute(
                        "PRAGMA table_info(generations)"
                    )
                }
    except sqlite3.Error as error:
        raise BackupError(
            f"Invalid history database in backup archive: {error}"
        )
    if not columns:
        raise BackupError(
            "Backup history database is missing the generations table."
        )
    missing = [
        column for column in HISTORY_COLUMNS if column not in columns
    ]
    if missing:
        raise BackupError(
            "Backup history database is missing columns: "
            + ", ".join(missing)
        )


def _load_archive(archive_path):
    archive_path = Path(archive_path)
    try:
        archive = zipfile.ZipFile(archive_path, "r")
    except FileNotFoundError:
        raise BackupError(f"Backup file not found: {archive_path.name}")
    except (OSError, zipfile.BadZipFile) as error:
        raise BackupError(f"Could not open backup archive: {error}")

    with archive:
        infos = archive.infolist()
        if not infos:
            raise BackupError("Backup archive is empty.")
        seen_names = set()
        file_infos = []
        for info in infos:
            parts, is_directory = _validate_member_name(info.filename)
            if info.filename in seen_names:
                raise BackupError(
                    f"Duplicate file in backup archive: {info.filename}"
                )
            seen_names.add(info.filename)
            if is_directory:
                continue
            file_infos.append((info, "/".join(parts)))

        if not any(name == MANIFEST_NAME for _, name in file_infos):
            raise BackupError("Backup archive is missing manifest.json.")

        contents = {}
        for info, normalized_name in file_infos:
            try:
                contents[normalized_name] = archive.read(info)
            except (OSError, RuntimeError, zipfile.BadZipFile) as error:
                raise BackupError(
                    f"Could not read {normalized_name} from backup: {error}"
                )

    manifest = _validate_manifest(contents.pop(MANIFEST_NAME))
    categories = {category: {} for category in manifest["categories"]}

    for name, data in contents.items():
        category = _classify_member(name)
        if category not in categories:
            raise BackupError(
                "Backup archive contains files for a category not listed "
                f"in manifest.json: {category}"
            )
        if category == CATEGORY_SETTINGS:
            value = _parse_json_member(name, data)
            if not isinstance(value, SETTINGS_MEMBER_TYPES[name]):
                raise BackupError(
                    f"Backup file {name} has the wrong JSON type."
                )
        elif category == CATEGORY_API_KEYS:
            value = _parse_json_member(name, data)
            if not isinstance(value, dict):
                raise BackupError(
                    "Backup API keys file must be a JSON object."
                )
            for field in API_KEY_FIELDS:
                if field in value and not isinstance(value[field], str):
                    raise BackupError(
                        f"Backup API key field '{field}' must be text."
                    )
        elif category == CATEGORY_SYSTEM_PROMPTS:
            try:
                data.decode("utf-8")
            except UnicodeDecodeError as error:
                raise BackupError(
                    f"Backup system prompt {name} is not valid UTF-8: {error}"
                )
        elif category == CATEGORY_HISTORY:
            _validate_history_bytes(data)
        categories[category][name] = data

    if CATEGORY_SETTINGS in categories and not categories[CATEGORY_SETTINGS]:
        raise BackupError("Backup archive is missing settings data.")
    if CATEGORY_API_KEYS in categories and API_KEYS_MEMBER not in categories[
        CATEGORY_API_KEYS
    ]:
        raise BackupError("Backup archive is missing API key data.")
    if CATEGORY_HISTORY in categories and HISTORY_MEMBER not in categories[
        CATEGORY_HISTORY
    ]:
        raise BackupError("Backup archive is missing history data.")

    return {
        "path": archive_path,
        "manifest": manifest,
        "members": contents,
        "categories": categories,
    }


def inspect_backup(archive_path):
    plan = _load_archive(archive_path)
    manifest = plan["manifest"]
    return {
        "path": str(plan["path"]),
        "version": manifest["version"],
        "timestamp": manifest["timestamp"],
        "app_version": manifest.get("app_version", ""),
        "categories": list(manifest["categories"]),
        "manifest": manifest,
        "file_count": len(plan["members"]),
    }


def _read_existing_config():
    path = Path(CONFIG_PATH)
    if not path.is_file():
        return copy.deepcopy(DEFAULT_CONFIG)
    try:
        with path.open("r", encoding="utf-8") as data_file:
            value = json.load(data_file)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return copy.deepcopy(DEFAULT_CONFIG)
    if not isinstance(value, dict):
        return copy.deepcopy(DEFAULT_CONFIG)
    return value


def _settings_file_targets():
    return {
        SETTINGS_CONFIG_MEMBER: CONFIG_PATH,
        SETTINGS_MODEL_PROFILES_MEMBER: MODEL_PROFILES_PATH,
        SETTINGS_LORA_PROFILES_MEMBER: LORA_PROFILES_PATH,
        SETTINGS_CAMERAS_MEMBER: CAMERAS_PATH,
    }


def _restore_prompt_files(prompt_members, mode=RESTORE_MODE_REPLACE):
    prompt_targets = (
        (PROMPTS_TEXT_PREFIX, Path(SYSTEM_PROMPTS_DIR)),
        (PROMPTS_VISION_PREFIX, Path(VISION_SYSTEM_PROMPTS_DIR)),
    )
    for prefix, directory in prompt_targets:
        directory.mkdir(parents=True, exist_ok=True)
        incoming = {}
        for name, data in prompt_members.items():
            if name.startswith(prefix):
                filename = name[len(prefix) :]
                incoming[filename] = data.decode("utf-8")
        if mode == RESTORE_MODE_MERGE:
            existing_names = {
                path.name.casefold()
                for path in directory.glob("*.txt")
                if path.is_file()
            }
            for filename in sorted(incoming):
                normalized_name = filename.casefold()
                if normalized_name in existing_names:
                    continue
                write_text_atomic(directory / filename, incoming[filename])
                existing_names.add(normalized_name)
        else:
            for filename in sorted(incoming):
                write_text_atomic(directory / filename, incoming[filename])
            incoming_names = {
                filename.casefold() for filename in incoming
            }
            for existing in sorted(directory.glob("*.txt")):
                if (
                    existing.is_file()
                    and existing.name.casefold() not in incoming_names
                ):
                    existing.unlink()


def _merge_history_bytes(archive_bytes):
    try:
        with tempfile.TemporaryDirectory() as temp_dir:
            backup_path = Path(temp_dir) / "backup.db"
            merged_path = Path(temp_dir) / "merged.db"
            backup_path.write_bytes(archive_bytes)
            if Path(HISTORY_DB_PATH).is_file():
                source = sqlite3.connect(str(HISTORY_DB_PATH), timeout=10)
                try:
                    target = sqlite3.connect(str(merged_path))
                    try:
                        source.backup(target)
                    finally:
                        target.close()
                finally:
                    source.close()

            columns = ", ".join(_HISTORY_CONTENT_COLUMNS)
            placeholders = ", ".join(
                "?" for _ in _HISTORY_CONTENT_COLUMNS
            )
            with closing(
                sqlite3.connect(str(merged_path), timeout=10)
            ) as connection, connection:
                connection.execute(HISTORY_SCHEMA_SQL)
                existing = {
                    tuple(row)
                    for row in connection.execute(
                        f"SELECT {columns} FROM generations"
                    )
                }
                with closing(sqlite3.connect(str(backup_path))) as backup_db:
                    backup_rows = backup_db.execute(
                        f"SELECT {columns} FROM generations"
                    ).fetchall()
                for row in backup_rows:
                    values = tuple(row)
                    if values in existing:
                        continue
                    connection.execute(
                        f"INSERT INTO generations ({columns}) "
                        f"VALUES ({placeholders})",
                        values,
                    )
                    existing.add(values)
            return merged_path.read_bytes()
    except (OSError, sqlite3.Error) as error:
        raise BackupError(
            f"Could not merge history database: {error}"
        )


def _create_pre_restore_backup(backup_root):
    backup_root = Path(backup_root)
    backup_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    candidate = backup_root / f"pre-restore-{stamp}.zip"
    index = 2
    while candidate.exists():
        candidate = backup_root / f"pre-restore-{stamp}-{index}.zip"
        index += 1
    result = export_backup(candidate, categories=list(CATEGORY_ORDER))
    return Path(result["path"])


def restore_backup(
    archive_path,
    categories=None,
    backups_dir=None,
    mode=RESTORE_MODE_REPLACE,
):
    mode = _normalize_restore_mode(mode)
    plan = _load_archive(archive_path)
    archive_categories = plan["manifest"]["categories"]
    if categories is None:
        selected = [
            category
            for category in CATEGORY_ORDER
            if category in archive_categories
        ]
    else:
        selected = _normalize_categories(categories)
    unavailable = [
        category for category in selected if category not in archive_categories
    ]
    if unavailable:
        labels = ", ".join(CATEGORY_LABELS[category] for category in unavailable)
        raise BackupError(f"Backup archive does not contain: {labels}.")

    backup_root = Path(BACKUPS_DIR if backups_dir is None else backups_dir)
    pre_restore_path = _create_pre_restore_backup(backup_root)

    restored = []
    settings_files = plan["categories"].get(CATEGORY_SETTINGS, {})
    api_key_files = plan["categories"].get(CATEGORY_API_KEYS, {})
    config_changed = False

    if CATEGORY_SETTINGS in selected or CATEGORY_API_KEYS in selected:
        merged_config = _read_existing_config()
        if CATEGORY_SETTINGS in selected:
            if SETTINGS_CONFIG_MEMBER in settings_files:
                archive_config = _parse_json_member(
                    SETTINGS_CONFIG_MEMBER, settings_files[SETTINGS_CONFIG_MEMBER]
                )
                merged_config.update(
                    {
                        key: value
                        for key, value in archive_config.items()
                        if key not in API_KEY_FIELDS
                    }
                )
                config_changed = True
            for member, target in _settings_file_targets().items():
                if member == SETTINGS_CONFIG_MEMBER:
                    continue
                if member in settings_files:
                    value = _parse_json_member(member, settings_files[member])
                    write_json_atomic(target, value)
            restored.append(CATEGORY_SETTINGS)
        if CATEGORY_API_KEYS in selected:
            api_keys = _parse_json_member(
                API_KEYS_MEMBER, api_key_files[API_KEYS_MEMBER]
            )
            for field in API_KEY_FIELDS:
                if field in api_keys:
                    merged_config[field] = api_keys[field]
            config_changed = True
            restored.append(CATEGORY_API_KEYS)
        if config_changed:
            write_json_atomic(CONFIG_PATH, merged_config)

    if CATEGORY_SYSTEM_PROMPTS in selected:
        _restore_prompt_files(
            plan["categories"][CATEGORY_SYSTEM_PROMPTS], mode=mode
        )
        restored.append(CATEGORY_SYSTEM_PROMPTS)

    if CATEGORY_HISTORY in selected:
        history_bytes = plan["categories"][CATEGORY_HISTORY][HISTORY_MEMBER]
        if mode == RESTORE_MODE_MERGE:
            history_bytes = _merge_history_bytes(history_bytes)
        write_bytes_atomic(HISTORY_DB_PATH, history_bytes)
        restored.append(CATEGORY_HISTORY)

    restored.sort(key=CATEGORY_ORDER.index)
    return {
        "archive_path": str(Path(archive_path)),
        "categories": restored,
        "pre_restore_backup": str(pre_restore_path),
        "manifest": plan["manifest"],
        "mode": mode,
    }
