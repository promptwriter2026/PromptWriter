from datetime import datetime
from pathlib import Path
import tkinter
from tkinter import filedialog, messagebox
from urllib.parse import urlparse

import customtkinter as ctk

from promptwriter.config import (
    CAMERAS_PATH,
    DEFAULT_COMFYUI_BASE_URL,
    DEFAULT_FORGE_BASE_URL,
    DEFAULT_LM_STUDIO_BASE_URL,
    LLM_ENGINES,
    LORA_PROFILES_PATH,
    SYSTEM_PROMPTS_DIR,
    VISION_SYSTEM_PROMPTS_DIR,
    model_cache_key,
)
from promptwriter.services.lora import lora_profile_value
from promptwriter.storage.app_files import read_json_safe, write_json
from promptwriter.storage.backup_restore import (
    CATEGORY_API_KEYS,
    CATEGORY_HISTORY,
    CATEGORY_LABELS,
    CATEGORY_ORDER,
    CATEGORY_SETTINGS,
    CATEGORY_SYSTEM_PROMPTS,
    RESTORE_MODE_MERGE,
    RESTORE_MODE_REPLACE,
    RESTORE_MODES,
    BackupError,
    export_backup,
    inspect_backup,
    restore_backup,
)
from promptwriter.storage.config_store import load_config, save_config
from promptwriter.storage.personal_data_reset import reset_personal_data
from promptwriter.storage.profile_store import delete_profile, list_profiles
from promptwriter.ui.model_selector import resolve_saved_engine_models
from promptwriter.utils.prompt_names import (
    PROMPT_NAME_ERROR,
    PROMPT_NAME_PATTERN,
    is_valid_prompt_name,
)


def collect_selected_backup_categories(category_vars, available=None):
    available_categories = set(CATEGORY_ORDER if available is None else available)
    selected = []
    for category in CATEGORY_ORDER:
        if category not in available_categories:
            continue
        variable = category_vars.get(category)
        if variable is not None and bool(variable.get()):
            selected.append(category)
    return selected


def restore_category_states(available_categories):
    available = set(available_categories)
    return {
        category: {
            "enabled": category in available,
            "checked": category in available,
        }
        for category in CATEGORY_ORDER
    }


def restore_mode_applies(categories):
    return any(
        category in (CATEGORY_HISTORY, CATEGORY_SYSTEM_PROMPTS)
        for category in categories
    )


def build_restore_confirmation(categories, mode=RESTORE_MODE_REPLACE):
    merge_mode = mode == RESTORE_MODE_MERGE
    lines = [
        "Restore the following categories from this backup?",
        "",
    ]
    for category in categories:
        if category == CATEGORY_HISTORY:
            action = (
                "merge backup entries into current history; existing rows are kept"
                if merge_mode
                else "replace current history with the backup history"
            )
        elif category == CATEGORY_SYSTEM_PROMPTS:
            action = (
                "merge backup prompts; existing files are kept, same-named "
                "prompt files keep the existing version, and missing prompts are added"
                if merge_mode
                else "replace current prompts; prompt files not in the backup are removed"
            )
        elif category == CATEGORY_SETTINGS:
            action = "restore saved settings and profiles from the backup"
        elif category == CATEGORY_API_KEYS:
            action = "overlay API keys from the backup"
        else:
            action = "restore from the backup"
        lines.append(f"- {CATEGORY_LABELS[category]}: {action}.")
    lines.extend(
        [
            "",
            "A timestamped backup of your current data will be saved first.",
            "Continue?",
        ]
    )
    return "\n".join(lines)


def is_valid_lm_studio_url(url):
    try:
        parsed = urlparse(url)
        parsed.port
    except ValueError:
        return False
    return parsed.scheme in ("http", "https") and bool(parsed.hostname)


class SettingsTabMixin:
    def _build_settings_tab(self):
        tab = ctk.CTkScrollableFrame(self.settings_tab)
        tab.grid(row=0, column=0, sticky="nsew")
        self.settings_tab.grid_columnconfigure(0, weight=1)
        self.settings_tab.grid_rowconfigure(0, weight=1)
        self.settings_content = tab
        tab.grid_columnconfigure(0, weight=1)
        tab.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(tab, text="Gemini API key").grid(
            row=0, column=0, padx=12, pady=(12, 4), sticky="w"
        )
        self.gemini_key_entry = ctk.CTkEntry(tab, show="*")
        self.gemini_key_entry.grid(
            row=1, column=0, padx=12, pady=(0, 12), sticky="ew"
        )
        self._add_tooltip(
            self.gemini_key_entry,
            "Enter your API key. This is saved locally in your config file.",
        )

        ctk.CTkLabel(tab, text="Groq API key").grid(
            row=0, column=1, padx=12, pady=(12, 4), sticky="w"
        )
        self.groq_key_entry = ctk.CTkEntry(tab, show="*")
        self.groq_key_entry.grid(
            row=1, column=1, padx=12, pady=(0, 12), sticky="ew"
        )
        self._add_tooltip(
            self.groq_key_entry,
            "Enter your API key. This is saved locally in your config file.",
        )

        ctk.CTkLabel(tab, text="LM Studio base URL (Local)").grid(
            row=2, column=0, columnspan=2, padx=12, pady=(4, 4), sticky="w"
        )
        self.lm_studio_url_entry = ctk.CTkEntry(tab)
        self.lm_studio_url_entry.grid(
            row=3, column=0, columnspan=2, padx=12, pady=(0, 8), sticky="ew"
        )
        self._add_tooltip(
            self.lm_studio_url_entry,
            "Address of the LM Studio server, for example http://127.0.0.1:1234.",
        )

        ctk.CTkLabel(tab, text="ComfyUI base URL (VRAM unload)").grid(
            row=4, column=0, padx=12, pady=(0, 4), sticky="w"
        )
        self.comfyui_url_entry = ctk.CTkEntry(tab)
        self.comfyui_url_entry.grid(
            row=5, column=0, padx=12, pady=(0, 8), sticky="ew"
        )
        self._add_tooltip(
            self.comfyui_url_entry,
            "Address of the ComfyUI server, for example http://127.0.0.1:8188.",
        )
        ctk.CTkLabel(tab, text="Forge Neo base URL (VRAM unload)").grid(
            row=4, column=1, padx=12, pady=(0, 4), sticky="w"
        )
        self.forge_url_entry = ctk.CTkEntry(tab)
        self.forge_url_entry.grid(
            row=5, column=1, padx=12, pady=(0, 8), sticky="ew"
        )
        self._add_tooltip(
            self.forge_url_entry,
            "Address of the Forge Neo server, for example http://127.0.0.1:7860.",
        )

        self.save_settings_button = ctk.CTkButton(
            tab, text="Save Settings", command=self._save_settings
        )
        self.save_settings_button.grid(
            row=6, column=0, columnspan=2, padx=12, pady=(0, 12), sticky="ew"
        )
        self._add_tooltip(
            self.save_settings_button, "Save your API keys and configuration."
        )
        ctk.CTkLabel(tab, text="Saved model profiles").grid(
            row=7, column=0, columnspan=2, padx=12, pady=(0, 4), sticky="w"
        )
        profiles_frame = ctk.CTkFrame(tab, fg_color="transparent")
        profiles_frame.grid(
            row=8, column=0, columnspan=2, padx=12, pady=(0, 8), sticky="ew"
        )
        profiles_frame.grid_columnconfigure(0, weight=1)
        self.saved_profiles_count = ctk.CTkLabel(
            profiles_frame, text="Saved profiles: 0", anchor="w"
        )
        self.saved_profiles_count.grid(
            row=0, column=0, columnspan=2, pady=(0, 4), sticky="w"
        )
        self.saved_profile_menu = ctk.CTkComboBox(
            profiles_frame, values=["No saved profiles"], state="readonly"
        )
        self.saved_profile_menu.grid(row=1, column=0, padx=(0, 6), sticky="ew")
        self._add_tooltip(
            self.saved_profile_menu,
            "Profiles saved per engine, model, and tab.",
        )
        self.delete_saved_profile_button = ctk.CTkButton(
            profiles_frame,
            text="Delete",
            width=80,
            command=self._delete_saved_profile,
        )
        self.delete_saved_profile_button.grid(row=1, column=1, sticky="e")
        self._add_tooltip(
            self.delete_saved_profile_button,
            "Delete the selected saved model profile.",
        )
        self.saved_profiles_status = ctk.CTkLabel(
            profiles_frame, text="", anchor="w"
        )
        self.saved_profiles_status.grid(
            row=2, column=0, columnspan=2, pady=(4, 0), sticky="w"
        )
        self.settings_status = ctk.CTkLabel(tab, text="")
        self.settings_status.grid(
            row=15, column=0, columnspan=2, padx=12, pady=(0, 12), sticky="e"
        )
        self._refresh_saved_profiles()

        ctk.CTkLabel(tab, text="Add a camera / lens").grid(
            row=9, column=0, padx=12, pady=(12, 4), sticky="w"
        )
        self.camera_entry = ctk.CTkEntry(tab, placeholder_text="Camera and lens")
        self.camera_entry.grid(
            row=10, column=0, padx=12, pady=(0, 8), sticky="ew"
        )
        self._add_tooltip(
            self.camera_entry,
            "Add a new camera and lens combination to your local database.",
        )
        self.add_camera_button = ctk.CTkButton(
            tab, text="Add Camera", command=self._add_camera
        )
        self.add_camera_button.grid(
            row=10, column=1, padx=12, pady=(0, 8), sticky="ew"
        )
        self._add_tooltip(
            self.add_camera_button,
            "Add a new camera and lens combination to your local database.",
        )

        ctk.CTkLabel(tab, text="Text System Prompts").grid(
            row=11, column=0, padx=12, pady=(12, 4), sticky="w"
        )
        self.prompt_name_menu = ctk.CTkComboBox(
            tab,
            values=self._get_model_names(),
            command=self.load_selected_text_prompt,
        )
        self.prompt_name_menu.grid(
            row=12, column=0, padx=12, pady=(0, 8), sticky="new"
        )
        self._add_tooltip(
            self.prompt_name_menu,
            "Select, edit, or save your system prompt templates.",
        )
        self.prompt_editor = ctk.CTkTextbox(tab, wrap="word")
        self.prompt_editor.grid(
            row=13, column=0, columnspan=2, padx=12, pady=(0, 8), sticky="nsew"
        )
        self._add_tooltip(
            self.prompt_editor,
            "Select, edit, or save your system prompt templates.",
        )
        self.prompt_editor._textbox.bind(
            "<Button-3>", self._show_text_context_menu
        )
        self.prompt_editor._textbox.bind(
            "<<SelectAll>>", self._select_all_text
        )
        tab.grid_rowconfigure(13, weight=1)

        prompt_actions = ctk.CTkFrame(tab, fg_color="transparent")
        prompt_actions.grid(
            row=14, column=0, columnspan=2, padx=12, pady=(0, 12), sticky="ew"
        )
        prompt_actions.grid_columnconfigure((0, 1, 2), weight=1)
        self.delete_prompt_button = ctk.CTkButton(
            prompt_actions,
            text="Delete Prompt",
            command=self.delete_text_prompt,
        )
        self.delete_prompt_button.grid(row=0, column=0, padx=(0, 6), sticky="ew")
        self._add_tooltip(
            self.delete_prompt_button,
            "Delete the selected system prompt template.",
        )
        self.save_prompt_button = ctk.CTkButton(
            prompt_actions,
            text="Save / Create Prompt",
            command=lambda: self._save_prompt("text"),
        )
        self.save_prompt_button.grid(row=0, column=1, padx=6, sticky="ew")
        self._add_tooltip(
            self.save_prompt_button,
            "Select, edit, or save your system prompt templates.",
        )

        ctk.CTkLabel(tab, text="Vision System Prompts").grid(
            row=16, column=0, padx=12, pady=(12, 4), sticky="w"
        )
        self.vision_prompt_name_menu = ctk.CTkComboBox(
            tab,
            values=self._get_model_names(VISION_SYSTEM_PROMPTS_DIR),
            command=self.load_selected_vision_prompt,
        )
        self.vision_prompt_name_menu.grid(
            row=17, column=0, padx=12, pady=(0, 8), sticky="new"
        )
        self._add_tooltip(
            self.vision_prompt_name_menu,
            "Select, edit, or save your vision system prompt templates.",
        )
        self.vision_prompt_editor = ctk.CTkTextbox(tab, wrap="word")
        self.vision_prompt_editor.grid(
            row=18, column=0, columnspan=2, padx=12, pady=(0, 8), sticky="nsew"
        )
        self._add_tooltip(
            self.vision_prompt_editor,
            "Edit the instructions used to analyze images.",
        )
        self.vision_prompt_editor._textbox.bind(
            "<Button-3>", self._show_text_context_menu
        )
        self.vision_prompt_editor._textbox.bind(
            "<<SelectAll>>", self._select_all_text
        )
        tab.grid_rowconfigure(18, weight=1)

        vision_prompt_actions = ctk.CTkFrame(tab, fg_color="transparent")
        vision_prompt_actions.grid(
            row=19, column=0, columnspan=2, padx=12, pady=(0, 12), sticky="ew"
        )
        vision_prompt_actions.grid_columnconfigure((0, 1, 2), weight=1)
        self.delete_vision_prompt_button = ctk.CTkButton(
            vision_prompt_actions,
            text="Delete Prompt",
            command=self.delete_vision_prompt,
        )
        self.delete_vision_prompt_button.grid(
            row=0, column=0, padx=(0, 6), sticky="ew"
        )
        self._add_tooltip(
            self.delete_vision_prompt_button,
            "Delete the selected vision system prompt template.",
        )
        self.save_vision_prompt_button = ctk.CTkButton(
            vision_prompt_actions,
            text="Save / Create Prompt",
            command=lambda: self._save_prompt("vision"),
        )
        self.save_vision_prompt_button.grid(
            row=0, column=1, padx=6, sticky="ew"
        )
        self._add_tooltip(
            self.save_vision_prompt_button,
            "Select, edit, or save your vision system prompt templates.",
        )

        ctk.CTkLabel(tab, text="Character / LoRA Management").grid(
            row=21, column=0, columnspan=2, padx=12, pady=(16, 4), sticky="w"
        )
        self.lora_name_menu = ctk.CTkComboBox(
            tab,
            values=[
                profile.get("name", profile.get("Name", ""))
                for profile in self.lora_profiles
                if profile.get("name", profile.get("Name", ""))
            ],
            command=self._load_lora_profile,
        )
        self.lora_name_menu.set("")
        self.lora_name_menu.grid(
            row=22, column=0, columnspan=2, padx=12, pady=(0, 8), sticky="ew"
        )
        self._add_tooltip(
            self.lora_name_menu,
            "Manage your character profiles to override default AI generation styles.",
        )
        self.lora_name_menu.bind(
            "<<ComboboxSelected>>",
            lambda event: self._load_lora_profile(self.lora_name_menu.get()),
        )
        ctk.CTkLabel(tab, text="Trigger Words").grid(
            row=23, column=0, padx=12, pady=(4, 4), sticky="w"
        )
        self.lora_trigger_entry = ctk.CTkEntry(
            tab, placeholder_text="Exact trigger words"
        )
        self.lora_trigger_entry.grid(
            row=24, column=0, padx=12, pady=(0, 8), sticky="ew"
        )
        self._add_tooltip(
            self.lora_trigger_entry,
            "Manage your character profiles to override default AI generation styles.",
        )
        ctk.CTkLabel(tab, text="Character Profile / Description").grid(
            row=23, column=1, padx=12, pady=(4, 4), sticky="w"
        )
        self.lora_description_text = ctk.CTkTextbox(tab, wrap="word", height=110)
        self.lora_description_text.grid(
            row=24, column=1, rowspan=2, padx=12, pady=(0, 8), sticky="nsew"
        )
        self._add_tooltip(
            self.lora_description_text,
            "Manage your character profiles to override default AI generation styles.",
        )
        self.lora_description_text._textbox.bind(
            "<Button-3>", self._show_text_context_menu
        )
        self.lora_description_text._textbox.bind(
            "<<SelectAll>>", self._select_all_text
        )
        lora_actions = ctk.CTkFrame(tab, fg_color="transparent")
        lora_actions.grid(
            row=25, column=0, padx=12, pady=(0, 8), sticky="ew"
        )
        lora_actions.grid_columnconfigure((0, 1), weight=1)
        self.save_lora_button = ctk.CTkButton(
            lora_actions, text="Save LoRA", command=self._save_lora_profile
        )
        self.save_lora_button.grid(row=0, column=0, padx=(0, 6), sticky="ew")
        self._add_tooltip(
            self.save_lora_button,
            "Manage your character profiles to override default AI generation styles.",
        )
        self.delete_lora_button = ctk.CTkButton(
            lora_actions, text="Delete LoRA", command=self._delete_lora_profile
        )
        self.delete_lora_button.grid(row=0, column=1, padx=(6, 0), sticky="ew")
        self._add_tooltip(
            self.delete_lora_button,
            "Manage your character profiles to override default AI generation styles.",
        )
        self.lora_status = ctk.CTkLabel(tab, text="")
        self.lora_status.grid(
            row=26, column=0, columnspan=2, padx=12, pady=(0, 12), sticky="e"
        )

        ctk.CTkLabel(tab, text="Backup & Restore").grid(
            row=27, column=0, columnspan=2, padx=12, pady=(16, 4), sticky="w"
        )
        self._build_backup_export_controls(tab, row=28)
        self._build_backup_restore_controls(tab, row=29)
        self.backup_status = ctk.CTkLabel(tab, text="")
        self.backup_status.grid(
            row=30, column=0, columnspan=2, padx=12, pady=(0, 8), sticky="e"
        )

        ctk.CTkLabel(tab, text="Reset / Delete All Personal Data").grid(
            row=31, column=0, columnspan=2, padx=12, pady=(16, 4), sticky="w"
        )
        self.reset_delete_keys_var = tkinter.BooleanVar(master=self, value=False)
        self.reset_delete_keys_checkbox = ctk.CTkCheckBox(
            tab,
            text="Also delete saved API keys",
            variable=self.reset_delete_keys_var,
        )
        self.reset_delete_keys_checkbox.grid(
            row=32, column=0, columnspan=2, padx=12, pady=(0, 8), sticky="w"
        )
        self._add_tooltip(
            self.reset_delete_keys_checkbox,
            "When checked, the reset also removes the saved Gemini and Groq API keys.",
        )
        self.reset_personal_data_button = ctk.CTkButton(
            tab,
            text="Reset / Delete All Personal Data",
            fg_color="#7a2d2d",
            hover_color="#5e2222",
            command=self._confirm_reset_personal_data,
        )
        self.reset_personal_data_button.grid(
            row=33, column=0, columnspan=2, padx=12, pady=(0, 12), sticky="ew"
        )
        self._add_tooltip(
            self.reset_personal_data_button,
            "Delete local settings, profiles, custom prompts, history, and caches. "
            "The 3 baseline system prompts are kept.",
        )

    def _build_backup_export_controls(self, parent, row):
        frame = ctk.CTkFrame(parent, fg_color="transparent")
        frame.grid(
            row=row, column=0, columnspan=2, padx=12, pady=(0, 8), sticky="ew"
        )
        frame.grid_columnconfigure((0, 1), weight=1)
        ctk.CTkLabel(frame, text="Export backup").grid(
            row=0, column=0, columnspan=2, pady=(0, 4), sticky="w"
        )
        self.backup_export_vars = {}
        self.backup_export_checkboxes = {}
        for index, category in enumerate(CATEGORY_ORDER):
            variable = tkinter.BooleanVar(master=self, value=True)
            self.backup_export_vars[category] = variable
            checkbox = ctk.CTkCheckBox(
                frame,
                text=CATEGORY_LABELS[category],
                variable=variable,
                command=self._sync_export_select_all,
            )
            checkbox.grid(
                row=1 + index // 2,
                column=index % 2,
                padx=(0, 8) if index % 2 == 0 else (8, 0),
                pady=2,
                sticky="w",
            )
            self.backup_export_checkboxes[category] = checkbox
        self.backup_export_select_all_var = tkinter.BooleanVar(
            master=self, value=True
        )
        self.backup_export_select_all_checkbox = ctk.CTkCheckBox(
            frame,
            text="Select All",
            variable=self.backup_export_select_all_var,
            command=self._toggle_export_select_all,
        )
        self.backup_export_select_all_checkbox.grid(
            row=3, column=0, padx=(0, 8), pady=(6, 4), sticky="w"
        )
        self.export_backup_button = ctk.CTkButton(
            frame,
            text="Export Backup...",
            command=self._export_selected_backup,
        )
        self.export_backup_button.grid(
            row=4, column=0, columnspan=2, pady=(4, 0), sticky="ew"
        )
        self._add_tooltip(
            self.export_backup_button,
            "Save the selected categories into a single ZIP backup archive.",
        )

    def _build_backup_restore_controls(self, parent, row):
        frame = ctk.CTkFrame(parent, fg_color="transparent")
        frame.grid(
            row=row, column=0, columnspan=2, padx=12, pady=(0, 4), sticky="ew"
        )
        frame.grid_columnconfigure((0, 1), weight=1)
        ctk.CTkLabel(frame, text="Restore backup").grid(
            row=0, column=0, columnspan=2, pady=(0, 4), sticky="w"
        )
        self.backup_restore_vars = {}
        self.backup_restore_checkboxes = {}
        self._restore_available_categories = set()
        self.backup_restore_archive_path = None
        for index, category in enumerate(CATEGORY_ORDER):
            variable = tkinter.BooleanVar(master=self, value=False)
            self.backup_restore_vars[category] = variable
            checkbox = ctk.CTkCheckBox(
                frame,
                text=CATEGORY_LABELS[category],
                variable=variable,
                command=self._on_restore_category_toggled,
            )
            checkbox.configure(state="disabled")
            checkbox.grid(
                row=1 + index // 2,
                column=index % 2,
                padx=(0, 8) if index % 2 == 0 else (8, 0),
                pady=2,
                sticky="w",
            )
            self.backup_restore_checkboxes[category] = checkbox
        ctk.CTkLabel(frame, text="Restore mode (History / System Prompts)").grid(
            row=3, column=0, columnspan=2, pady=(6, 2), sticky="w"
        )
        self.backup_restore_mode_var = tkinter.StringVar(
            master=self, value=RESTORE_MODE_REPLACE
        )
        self.backup_restore_replace_radio = ctk.CTkRadioButton(
            frame,
            text="Replace",
            variable=self.backup_restore_mode_var,
            value=RESTORE_MODE_REPLACE,
        )
        self.backup_restore_replace_radio.grid(
            row=4, column=0, padx=(0, 8), pady=2, sticky="w"
        )
        self.backup_restore_replace_radio.configure(state="disabled")
        self._add_tooltip(
            self.backup_restore_replace_radio,
            "Replace current History and/or System Prompts with the backup contents.",
        )
        self.backup_restore_merge_radio = ctk.CTkRadioButton(
            frame,
            text="Merge",
            variable=self.backup_restore_mode_var,
            value=RESTORE_MODE_MERGE,
        )
        self.backup_restore_merge_radio.grid(
            row=4, column=1, padx=(8, 0), pady=2, sticky="w"
        )
        self.backup_restore_merge_radio.configure(state="disabled")
        self._add_tooltip(
            self.backup_restore_merge_radio,
            "Keep existing History entries and prompt files; add only missing "
            "backup entries. Same-named prompt files keep the existing version.",
        )
        self.backup_restore_mode_hint = ctk.CTkLabel(
            frame,
            text="Select History or System Prompts to choose Replace or Merge.",
            wraplength=560,
            justify="left",
            anchor="w",
        )
        self.backup_restore_mode_hint.grid(
            row=5, column=0, columnspan=2, pady=(0, 2), sticky="w"
        )
        self.backup_restore_select_all_var = tkinter.BooleanVar(
            master=self, value=False
        )
        self.backup_restore_select_all_checkbox = ctk.CTkCheckBox(
            frame,
            text="Select All",
            variable=self.backup_restore_select_all_var,
            command=self._toggle_restore_select_all,
        )
        self.backup_restore_select_all_checkbox.configure(state="disabled")
        self.backup_restore_select_all_checkbox.grid(
            row=6, column=0, padx=(0, 8), pady=(6, 4), sticky="w"
        )
        self.choose_restore_backup_button = ctk.CTkButton(
            frame,
            text="Choose Backup...",
            command=self._choose_restore_backup,
        )
        self.choose_restore_backup_button.grid(
            row=7, column=0, padx=(0, 6), pady=(4, 0), sticky="ew"
        )
        self._add_tooltip(
            self.choose_restore_backup_button,
            "Open a PWLP ZIP backup and enable its available categories.",
        )
        self.restore_backup_button = ctk.CTkButton(
            frame,
            text="Restore Backup",
            command=self._restore_selected_backup,
        )
        self.restore_backup_button.configure(state="disabled")
        self.restore_backup_button.grid(
            row=7, column=1, padx=(6, 0), pady=(4, 0), sticky="ew"
        )
        self._add_tooltip(
            self.restore_backup_button,
            "Restore the checked categories after saving a timestamped backup "
            "of your current data.",
        )

    def _sync_export_select_all(self):
        self.backup_export_select_all_var.set(
            bool(self.backup_export_vars)
            and all(
                bool(variable.get())
                for variable in self.backup_export_vars.values()
            )
        )

    def _toggle_export_select_all(self):
        value = bool(self.backup_export_select_all_var.get())
        for variable in self.backup_export_vars.values():
            variable.set(value)

    def _sync_restore_select_all(self):
        available = getattr(self, "_restore_available_categories", set())
        self.backup_restore_select_all_var.set(
            bool(available)
            and all(
                bool(self.backup_restore_vars[category].get())
                for category in available
            )
        )

    def _on_restore_category_toggled(self):
        self._sync_restore_select_all()
        self._sync_restore_mode_state()

    def _sync_restore_mode_state(self):
        applies = restore_mode_applies(self._selected_restore_categories())
        state = "normal" if applies else "disabled"
        self.backup_restore_replace_radio.configure(state=state)
        self.backup_restore_merge_radio.configure(state=state)
        if applies:
            hint = (
                "Merge keeps existing history rows and prompt files; "
                "same-named prompt files keep the existing file."
            )
        else:
            hint = "Select History or System Prompts to choose Replace or Merge."
        self.backup_restore_mode_hint.configure(text=hint)

    def _toggle_restore_select_all(self):
        value = bool(self.backup_restore_select_all_var.get())
        for category in getattr(self, "_restore_available_categories", set()):
            self.backup_restore_vars[category].set(value)
        self._sync_restore_mode_state()

    def _selected_export_categories(self):
        return collect_selected_backup_categories(self.backup_export_vars)

    def _selected_restore_categories(self):
        return collect_selected_backup_categories(
            self.backup_restore_vars,
            available=getattr(self, "_restore_available_categories", set()),
        )

    def _clear_restore_archive_selection(self):
        self.backup_restore_archive_path = None
        self._restore_available_categories = set()
        for category, checkbox in self.backup_restore_checkboxes.items():
            self.backup_restore_vars[category].set(False)
            checkbox.configure(state="disabled")
        self.backup_restore_mode_var.set(RESTORE_MODE_REPLACE)
        self.backup_restore_select_all_var.set(False)
        self.backup_restore_select_all_checkbox.configure(state="disabled")
        self.restore_backup_button.configure(state="disabled")
        self._sync_restore_mode_state()

    def _set_restore_archive(self, archive_path):
        info = inspect_backup(archive_path)
        states = restore_category_states(info["categories"])
        self.backup_restore_archive_path = archive_path
        self._restore_available_categories = {
            category
            for category, state in states.items()
            if state["enabled"]
        }
        for category, state in states.items():
            self.backup_restore_vars[category].set(state["checked"])
            self.backup_restore_checkboxes[category].configure(
                state="normal" if state["enabled"] else "disabled"
            )
        any_available = bool(self._restore_available_categories)
        self.backup_restore_mode_var.set(RESTORE_MODE_REPLACE)
        self.backup_restore_select_all_var.set(any_available)
        self.backup_restore_select_all_checkbox.configure(
            state="normal" if any_available else "disabled"
        )
        self.restore_backup_button.configure(
            state="normal" if any_available else "disabled"
        )
        self._sync_restore_mode_state()
        return info

    def _choose_restore_backup(self):
        path = filedialog.askopenfilename(
            title="Choose PWLP Backup",
            filetypes=[("ZIP backup", "*.zip"), ("All files", "*.*")],
            parent=self,
        )
        if not path:
            return
        try:
            info = self._set_restore_archive(path)
        except (BackupError, OSError) as error:
            self._clear_restore_archive_selection()
            self.backup_status.configure(
                text=f"Could not use backup: {error}", text_color="red"
            )
            return
        category_names = ", ".join(
            CATEGORY_LABELS[category] for category in info["categories"]
        )
        self.backup_status.configure(
            text=(
                f"Backup loaded: {Path(path).name} ({category_names}). "
                "Check categories and click Restore Backup."
            ),
            text_color="gray",
        )

    def _export_selected_backup(self):
        categories = self._selected_export_categories()
        if not categories:
            self.backup_status.configure(
                text="Select at least one category to export.", text_color="red"
            )
            return
        default_name = (
            f"PWLP-backup-{datetime.now().strftime('%Y%m%d-%H%M%S')}.zip"
        )
        path = filedialog.asksaveasfilename(
            title="Export PWLP Backup",
            defaultextension=".zip",
            initialfile=default_name,
            filetypes=[("ZIP backup", "*.zip"), ("All files", "*.*")],
            parent=self,
        )
        if not path:
            return
        try:
            summary = export_backup(path, categories=categories)
        except (BackupError, OSError) as error:
            self.backup_status.configure(
                text=f"Could not export backup: {error}", text_color="red"
            )
            return
        self.backup_status.configure(
            text=f"Backup exported: {Path(summary['path']).name}",
            text_color="green",
        )

    def _restore_selected_backup(self):
        archive_path = self.backup_restore_archive_path
        if not archive_path:
            self.backup_status.configure(
                text="Choose a backup archive first.", text_color="red"
            )
            return
        categories = self._selected_restore_categories()
        if not categories:
            self.backup_status.configure(
                text="Select at least one category to restore.", text_color="red"
            )
            return
        mode = self.backup_restore_mode_var.get()
        if mode not in RESTORE_MODES:
            mode = RESTORE_MODE_REPLACE
        confirmation = build_restore_confirmation(categories, mode)
        if not messagebox.askyesno(
            "Confirm Restore", confirmation, icon="warning", parent=self
        ):
            return
        try:
            summary = restore_backup(
                archive_path, categories=categories, mode=mode
            )
        except (BackupError, OSError) as error:
            self.backup_status.configure(
                text=f"Could not restore backup: {error}", text_color="red"
            )
            return
        self._apply_backup_restore(categories)
        mode_note = (
            " (Merge mode)"
            if mode == RESTORE_MODE_MERGE
            and restore_mode_applies(categories)
            else ""
        )
        self.backup_status.configure(
            text=(
                "Restored "
                + ", ".join(CATEGORY_LABELS[category] for category in categories)
                + mode_note
                + ". Pre-restore backup: "
                + Path(summary["pre_restore_backup"]).name
            ),
            text_color="green",
        )

    def _apply_backup_restore(self, categories):
        restored = set(categories)
        if CATEGORY_SETTINGS in restored:
            self.config_data = load_config()
            self.cameras = read_json_safe(CAMERAS_PATH, [])
            self.lora_profiles = read_json_safe(LORA_PROFILES_PATH, [])
            for entry in (
                self.gemini_key_entry,
                self.groq_key_entry,
                self.lm_studio_url_entry,
                self.comfyui_url_entry,
                self.forge_url_entry,
            ):
                entry.delete(0, "end")
            self._load_settings()
            self.lora_name_menu.set("")
            self.lora_trigger_entry.delete(0, "end")
            self.lora_description_text.delete("1.0", "end")
            self.lora_status.configure(text="")
            self.saved_profiles_status.configure(text="")
            self._refresh_generator_options()
            self._on_engine_changed(self.engine_menu.get(), sync_profile=True)
            self._on_image_engine_changed(
                self.image_engine_menu.get(), sync_profile=True
            )
        elif CATEGORY_API_KEYS in restored:
            self.config_data = load_config()
            for entry, field in (
                (self.gemini_key_entry, "gemini_api_key"),
                (self.groq_key_entry, "groq_api_key"),
            ):
                entry.delete(0, "end")
                value = self.config_data.get(field, "")
                entry.insert(0, value if isinstance(value, str) else "")
        if CATEGORY_SYSTEM_PROMPTS in restored:
            self.prompt_name_menu.set("")
            self.vision_prompt_name_menu.set("")
            self.prompt_editor.delete("1.0", "end")
            self.vision_prompt_editor.delete("1.0", "end")
            self._refresh_prompt_name_options()
            self._refresh_generator_options()
        if CATEGORY_HISTORY in restored:
            self._refresh_history()
            self._clear_history_selection()

    def _load_lora_profile(self, profile_name):
        profile = next(
            (
                item
                for item in self.lora_profiles
                if isinstance(item, dict)
                and lora_profile_value(item, "name") == profile_name
            ),
            None,
        )
        self.lora_trigger_entry.delete(0, "end")
        self.lora_description_text.delete("1.0", "end")
        if profile is None:
            return
        self.lora_trigger_entry.insert(
            0, lora_profile_value(profile, "trigger_word")
        )
        self.lora_description_text.insert(
            "1.0", lora_profile_value(profile, "description")
        )

    def _save_lora_profile(self):
        profile = {
            "name": self.lora_name_menu.get().strip(),
            "trigger_word": self.lora_trigger_entry.get().strip(),
            "description": self.lora_description_text.get("1.0", "end").strip(),
        }
        if not all(profile.values()):
            self.lora_status.configure(
                text="Enter a name, trigger words, and profile description.",
                text_color="red",
            )
            return
        if not messagebox.askyesno(
            "Confirm Save", "Are you sure you want to save this LoRA profile?"
        ):
            return

        existing_index = next(
            (
                index
                for index, existing in enumerate(self.lora_profiles)
                if isinstance(existing, dict)
                and lora_profile_value(existing, "name") == profile["name"]
            ),
            None,
        )
        updated_profiles = list(self.lora_profiles)
        if existing_index is None:
            updated_profiles.append(profile)
        else:
            updated_profiles[existing_index] = profile
        try:
            write_json(LORA_PROFILES_PATH, updated_profiles)
        except (OSError, TypeError, ValueError) as error:
            self.lora_status.configure(
                text=f"Could not save LoRA profile: {error}", text_color="red"
            )
            return

        self.lora_profiles = updated_profiles
        self._refresh_lora_options(profile["name"])
        self.lora_status.configure(
            text=f"Saved LoRA profile '{profile['name']}'.", text_color="green"
        )

    def _delete_lora_profile(self):
        profile_name = self.lora_name_menu.get().strip()
        if not profile_name:
            self.lora_status.configure(
                text="Select a LoRA profile to delete.", text_color="red"
            )
            return
        if not messagebox.askyesno(
            "Confirm Delete",
            f"Are you sure you want to delete the LoRA profile '{profile_name}'?",
        ):
            return
        updated_profiles = [
            profile
            for profile in self.lora_profiles
            if not (
                isinstance(profile, dict)
                and lora_profile_value(profile, "name") == profile_name
            )
        ]
        if len(updated_profiles) == len(self.lora_profiles):
            self.lora_status.configure(
                text=f"LoRA profile not found: {profile_name}", text_color="red"
            )
            return
        try:
            write_json(LORA_PROFILES_PATH, updated_profiles)
        except (OSError, TypeError, ValueError) as error:
            self.lora_status.configure(
                text=f"Could not delete LoRA profile: {error}", text_color="red"
            )
            return

        self.lora_profiles = updated_profiles
        self.lora_name_menu.set("")
        self.lora_trigger_entry.delete(0, "end")
        self.lora_description_text.delete("1.0", "end")
        self._refresh_lora_options()
        self.lora_status.configure(
            text=f"Deleted LoRA profile '{profile_name}'.", text_color="green"
        )

    def _load_settings(self):
        self.gemini_key_entry.insert(0, self.config_data.get("gemini_api_key", ""))
        self.groq_key_entry.insert(0, self.config_data.get("groq_api_key", ""))
        base_url = self.config_data.get(
            "lm_studio_base_url", DEFAULT_LM_STUDIO_BASE_URL
        )
        if not isinstance(base_url, str) or not base_url.strip():
            base_url = DEFAULT_LM_STUDIO_BASE_URL
        self.lm_studio_url_entry.insert(0, base_url.strip())
        comfyui_url = self.config_data.get(
            "comfyui_base_url", DEFAULT_COMFYUI_BASE_URL
        )
        if not isinstance(comfyui_url, str) or not comfyui_url.strip():
            comfyui_url = DEFAULT_COMFYUI_BASE_URL
        self.comfyui_url_entry.insert(0, comfyui_url.strip())
        forge_url = self.config_data.get("forge_base_url", DEFAULT_FORGE_BASE_URL)
        if not isinstance(forge_url, str) or not forge_url.strip():
            forge_url = DEFAULT_FORGE_BASE_URL
        self.forge_url_entry.insert(0, forge_url.strip())
        self._refresh_saved_profiles()
        saved_available_models = self.config_data.get("available_models", {})
        if not isinstance(saved_available_models, dict):
            saved_available_models = {}
        self.available_models = {}
        for provider in LLM_ENGINES:
            models = self.config_data.get(model_cache_key(provider))
            if not isinstance(models, list):
                models = saved_available_models.get(provider, [])
            self.available_models[provider] = (
                [model for model in models if isinstance(model, str)]
                if isinstance(models, list)
                else []
            )
        resolved = resolve_saved_engine_models(self.config_data)
        generator_engine = resolved["generator_engine"]
        vision_engine = resolved["vision_engine"]
        self.generator_selected_models = resolved["generator_selected_models"]
        self.vision_selected_models = resolved["vision_selected_models"]

        self.engine_menu.set(generator_engine)
        self.image_engine_menu.set(vision_engine)
        self._set_api_model_options("generator", generator_engine)
        self._set_api_model_options("vision", vision_engine)

    def _save_settings(self):
        selection = self._selection_state_payload()
        generator_engine = selection["generator_engine"]
        generator_model = selection["generator_model"]
        vision_engine = selection["vision_engine"]
        vision_model = selection["vision_model"]
        base_url = self.lm_studio_url_entry.get().strip()
        if not base_url:
            base_url = DEFAULT_LM_STUDIO_BASE_URL
        if not is_valid_lm_studio_url(base_url):
            self.settings_status.configure(
                text=(
                    "Enter a valid LM Studio URL, for example "
                    "http://127.0.0.1:1234"
                ),
                text_color="red",
            )
            return
        comfyui_url = (
            self.comfyui_url_entry.get().strip() or DEFAULT_COMFYUI_BASE_URL
        )
        forge_url = self.forge_url_entry.get().strip() or DEFAULT_FORGE_BASE_URL
        existing_config = (
            self.config_data if isinstance(getattr(self, "config_data", None), dict) else {}
        )
        config_data = dict(existing_config)
        config_data.update(
            {
                "gemini_api_key": self.gemini_key_entry.get().strip(),
                "groq_api_key": self.groq_key_entry.get().strip(),
                "lm_studio_base_url": base_url,
                "comfyui_base_url": comfyui_url,
                "forge_base_url": forge_url,
                "engine": selection["engine"],
                "selected_api_model": selection["selected_api_model"],
                "selected_api_models": selection["selected_api_models"],
                "generator_engine": generator_engine,
                "generator_model": generator_model,
                "vision_engine": vision_engine,
                "vision_model": vision_model,
                "generator_selected_models": selection[
                    "generator_selected_models"
                ],
                "vision_selected_models": selection["vision_selected_models"],
                "ui_state": self._collect_ui_state(),
                "available_models": {
                    provider: models
                    for provider, models in self.available_models.items()
                },
                **{
                    model_cache_key(engine): models
                    for engine, models in self.available_models.items()
                },
            }
        )
        try:
            save_config(config_data)
        except (OSError, TypeError, ValueError) as error:
            self.settings_status.configure(
                text=f"Could not save settings: {error}", text_color="red"
            )
            return
        self.config_data = config_data
        self.settings_status.configure(text="Settings saved", text_color="green")
        self.after(200, self._refresh_lm_studio_status)

    def _refresh_saved_profiles(self):
        entries = list_profiles()
        self._saved_profile_entries = entries
        self.saved_profiles_count.configure(
            text=f"Saved profiles: {len(entries)}"
        )
        labels = [
            (
                f"{entry['engine']} · {entry['model_id']} · "
                f"{'Image' if entry['mode'] == 'vision' else 'Text'}"
            )
            for entry in entries
        ]
        self.saved_profile_menu.configure(
            values=labels or ["No saved profiles"]
        )
        current = self.saved_profile_menu.get()
        fallback = labels[0] if labels else "No saved profiles"
        self.saved_profile_menu.set(current if current in labels else fallback)
        self.delete_saved_profile_button.configure(
            state="normal" if entries else "disabled"
        )

    def _delete_saved_profile(self):
        labels = list(self.saved_profile_menu.cget("values"))
        selection = self.saved_profile_menu.get()
        if selection not in labels or not self._saved_profile_entries:
            self.saved_profiles_status.configure(
                text="Select a saved profile to delete.", text_color="red"
            )
            return
        entry = self._saved_profile_entries[labels.index(selection)]
        mode_label = "Image to Prompt" if entry["mode"] == "vision" else "Generator"
        if not messagebox.askyesno(
            "Confirm Delete",
            f"Delete the {mode_label} profile for '{entry['model_id']}'?",
            parent=self,
        ):
            return
        try:
            delete_profile(entry["engine"], entry["model_id"], entry["mode"])
        except (OSError, ValueError) as error:
            self.saved_profiles_status.configure(
                text=f"Could not delete profile: {error}", text_color="red"
            )
            return
        self._refresh_saved_profiles()
        self._refresh_profile(entry["mode"], sync_temperature=True)
        self.saved_profiles_status.configure(
            text="Profile deleted.", text_color="green"
        )

    def _confirm_reset_personal_data(self):
        delete_keys = bool(self.reset_delete_keys_var.get())
        lines = [
            "This permanently deletes:",
            "- Saved settings, model profiles, and last-used model selections",
            "- LoRA profiles and camera / lens entries",
            "- Custom system prompt .txt files (the 3 baseline prompts are kept)",
            "- All history entries",
            "- The saved rough idea and other session state",
            "- Cached / fetched model lists",
            (
                "- Saved Gemini and Groq API keys"
                if delete_keys
                else "- Saved API keys will be KEPT because the checkbox is off"
            ),
            "",
            "This cannot be undone. Continue?",
        ]
        if not messagebox.askyesno(
            "Delete All Personal Data",
            "\n".join(lines),
            icon="warning",
            parent=self,
        ):
            return
        try:
            summary = reset_personal_data(delete_api_keys=delete_keys)
        except OSError as error:
            self.settings_status.configure(
                text=f"Could not reset personal data: {error}", text_color="red"
            )
            return
        self._apply_personal_data_reset()
        if summary["errors"]:
            self.settings_status.configure(
                text=f"Reset finished with errors: {summary['errors'][0]}",
                text_color="red",
            )
            return
        self.settings_status.configure(
            text="All personal data deleted.", text_color="green"
        )

    def _apply_personal_data_reset(self):
        self.config_data = load_config()
        self.cameras = read_json_safe(CAMERAS_PATH, [])
        self.lora_profiles = read_json_safe(LORA_PROFILES_PATH, [])
        for entry in (
            self.gemini_key_entry,
            self.groq_key_entry,
            self.lm_studio_url_entry,
            self.comfyui_url_entry,
            self.forge_url_entry,
        ):
            entry.delete(0, "end")
        self._load_settings()

        self.prompt_name_menu.set("")
        self.vision_prompt_name_menu.set("")
        self.prompt_editor.delete("1.0", "end")
        self.vision_prompt_editor.delete("1.0", "end")
        self.lora_name_menu.set("")
        self.lora_trigger_entry.delete(0, "end")
        self.lora_description_text.delete("1.0", "end")
        self.lora_status.configure(text="")
        self.saved_profiles_status.configure(text="")
        self.rough_idea_text.delete("1.0", "end")
        self.auto_unload_var.set(False)
        self.force_single_line_var.set(True)

        self._refresh_prompt_name_options()
        self._refresh_generator_options()
        self._on_engine_changed(self.engine_menu.get(), sync_profile=True)
        self._on_image_engine_changed(
            self.image_engine_menu.get(), sync_profile=True
        )

        self.history_search_entry.delete(0, "end")
        self.favorites_only_switch.deselect()
        self._refresh_history()
        self._clear_history_selection()
        self.history_status_label.configure(text="")

        self.reset_delete_keys_var.set(False)

    def _add_camera(self):
        camera = self.camera_entry.get().strip()
        if not camera:
            self.settings_status.configure(
                text="Enter a camera / lens first", text_color="red"
            )
            return
        if camera not in self.cameras:
            updated_cameras = [*self.cameras, camera]
            try:
                write_json(CAMERAS_PATH, updated_cameras)
            except (OSError, TypeError, ValueError) as error:
                self.settings_status.configure(
                    text=f"Could not save camera: {error}", text_color="red"
                )
                return
            self.cameras = updated_cameras
        self.camera_entry.delete(0, "end")
        self._refresh_generator_options()
        self.settings_status.configure(text="Camera added", text_color="green")

    def _load_prompt(self, prompt_type):
        if prompt_type == "vision":
            prompt_directory = VISION_SYSTEM_PROMPTS_DIR
            prompt_name_menu = self.vision_prompt_name_menu
            prompt_editor = self.vision_prompt_editor
        else:
            prompt_directory = SYSTEM_PROMPTS_DIR
            prompt_name_menu = self.prompt_name_menu
            prompt_editor = self.prompt_editor

        model_name = prompt_name_menu.get().strip()
        if not model_name:
            self.settings_status.configure(
                text="Select a system prompt to load", text_color="red"
            )
            return
        if not is_valid_prompt_name(model_name):
            self.settings_status.configure(
                text=PROMPT_NAME_ERROR, text_color="red"
            )
            return
        prompt_path = prompt_directory / f"{model_name}.txt"
        if not prompt_path.is_file():
            self.settings_status.configure(
                text=f"System prompt not found: {model_name}.txt", text_color="red"
            )
            return
        try:
            instructions = prompt_path.read_text(encoding="utf-8")
        except OSError as error:
            self.settings_status.configure(
                text=f"Could not load system prompt: {error}", text_color="red"
            )
            return
        prompt_editor.delete("1.0", "end")
        prompt_editor.insert("1.0", instructions)
        self.settings_status.configure(
            text=f"Loaded {model_name}.txt", text_color="green"
        )

    def load_selected_text_prompt(self, _prompt_name=None):
        self._load_prompt("text")

    def load_selected_vision_prompt(self, _prompt_name=None):
        self._load_prompt("vision")

    def delete_text_prompt(self):
        self._delete_prompt("text")

    def delete_vision_prompt(self):
        self._delete_prompt("vision")

    def _delete_prompt(self, prompt_type):
        if prompt_type == "vision":
            prompt_directory = VISION_SYSTEM_PROMPTS_DIR
            prompt_name_menu = self.vision_prompt_name_menu
            prompt_editor = self.vision_prompt_editor
        else:
            prompt_directory = SYSTEM_PROMPTS_DIR
            prompt_name_menu = self.prompt_name_menu
            prompt_editor = self.prompt_editor

        model_name = prompt_name_menu.get().strip()
        if not model_name:
            self.settings_status.configure(
                text="Select a system prompt to delete", text_color="red"
            )
            return
        if not is_valid_prompt_name(model_name):
            self.settings_status.configure(
                text=PROMPT_NAME_ERROR, text_color="red"
            )
            return
        prompt_path = prompt_directory / f"{model_name}.txt"
        if not prompt_path.is_file():
            self.settings_status.configure(
                text=f"System prompt not found: {model_name}.txt", text_color="red"
            )
            return
        if not messagebox.askyesno(
            "Confirm Delete",
            f"Are you sure you want to delete the system prompt '{model_name}'?",
        ):
            return
        try:
            prompt_path.unlink()
        except OSError as error:
            self.settings_status.configure(
                text=f"Could not delete system prompt: {error}", text_color="red"
            )
            return

        self._refresh_prompt_name_options()
        self._refresh_generator_options()
        prompt_name_menu.set("")
        prompt_editor.delete("1.0", "end")
        self.settings_status.configure(
            text=f"Deleted {model_name}.txt", text_color="green"
        )

    def _save_prompt(self, prompt_type):
        if prompt_type == "vision":
            prompt_directory = VISION_SYSTEM_PROMPTS_DIR
            prompt_name_menu = self.vision_prompt_name_menu
            prompt_editor = self.vision_prompt_editor
        else:
            prompt_directory = SYSTEM_PROMPTS_DIR
            prompt_name_menu = self.prompt_name_menu
            prompt_editor = self.prompt_editor

        model_name = prompt_name_menu.get().strip()
        instructions = prompt_editor.get("1.0", "end").strip()
        if not model_name or not instructions:
            self.settings_status.configure(
                text="Enter a model name and system prompt", text_color="red"
            )
            return
        if not is_valid_prompt_name(model_name):
            self.settings_status.configure(
                text=PROMPT_NAME_ERROR, text_color="red"
            )
            return
        if not messagebox.askyesno(
            "Confirm Save", "Are you sure you want to save this system prompt?"
        ):
            return

        prompt_path = prompt_directory / f"{model_name}.txt"
        try:
            prompt_path.write_text(instructions + "\n", encoding="utf-8")
        except OSError as error:
            self.settings_status.configure(
                text=f"Could not save system prompt: {error}", text_color="red"
            )
            return
        self._refresh_prompt_name_options()
        self._refresh_generator_options()
        target_model_menu = (
            self.image_target_model_menu
            if prompt_type == "vision"
            else self.model_menu
        )
        target_model_menu.set(model_name)
        self.settings_status.configure(text="System prompt saved", text_color="green")
