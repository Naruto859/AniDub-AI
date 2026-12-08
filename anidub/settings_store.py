"""Persisted, validated AniDub-AI settings shared by the web app and the chat assistant.

The settings file lives next to the repo (``config/settings.json``) and is the single
source of truth for the options the dashboard exposes. Every write is validated
against a strict schema: a chat assistant that can change settings must never be able
to write a value the pipeline cannot use.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import threading
from pathlib import Path
from typing import Any, Dict, Tuple

ENGINES = ("chatterbox", "voxcpm2", "omnivoice", "all")

# name -> (kind, minimum, maximum, default). ``kind`` is "choice", "float" or "int".
SCHEMA: Dict[str, Tuple[str, Any, Any, Any]] = {
    "tts_engine": ("choice", ENGINES, None, "chatterbox"),
    "exaggeration": ("float", 0.0, 1.5, 0.5),
    "cfg_weight": ("float", 0.0, 1.0, 0.5),
    "bgm_duck_db": ("float", -40.0, 0.0, -18.0),
    "speed_max": ("float", 1.0, 2.0, 1.25),
    "auto_stop_minutes": ("int", 1, 30, 2),
    "source_lang": ("choice", ("auto", "ja", "zh", "en"), None, "auto"),
    "max_segments": ("int", 0, 10000, 0),
}


class SettingsError(ValueError):
    """A proposed settings change is not usable by the pipeline."""


def default_settings() -> Dict[str, Any]:
    return {key: spec[3] for key, spec in SCHEMA.items()}


def _coerce(key: str, value: Any) -> Any:
    kind, low, high, _ = SCHEMA[key]
    if kind == "choice":
        text = str(value).strip().lower()
        if text not in low:
            raise SettingsError("%s must be one of %s" % (key, ", ".join(low)))
        return text
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise SettingsError("%s must be a number" % key) from None
    if not math.isfinite(number) or number < float(low) or number > float(high):
        raise SettingsError("%s must be between %s and %s" % (key, low, high))
    if kind == "int":
        return int(round(number))
    return round(number, 3)


def validate(patch: Dict[str, Any]) -> Dict[str, Any]:
    """Return a cleaned patch containing only known keys."""
    if not isinstance(patch, dict):
        raise SettingsError("settings patch must be an object")
    clean: Dict[str, Any] = {}
    for key, value in patch.items():
        if key not in SCHEMA:
            raise SettingsError("unknown setting: %s" % key)
        clean[key] = _coerce(key, value)
    if not clean:
        raise SettingsError("no settings to change")
    return clean


class SettingsStore:
    """JSON-backed settings with atomic writes."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self._lock = threading.Lock()

    def load(self) -> Dict[str, Any]:
        data = default_settings()
        if self.path.is_file():
            try:
                stored = json.loads(self.path.read_text())
            except ValueError:
                stored = {}
            for key, value in (stored or {}).items():
                if key in SCHEMA:
                    try:
                        data[key] = _coerce(key, value)
                    except SettingsError:
                        continue
        return data

    def save(self, patch: Dict[str, Any]) -> Dict[str, Any]:
        clean = validate(patch)
        with self._lock:
            return self._save(clean)

    def _save(self, clean: Dict[str, Any]) -> Dict[str, Any]:
        merged = self.load()
        merged.update(clean)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=str(self.path.parent), prefix=".settings-")
        try:
            with os.fdopen(fd, "w") as handle:
                json.dump(merged, handle, indent=1, sort_keys=True)
            os.replace(tmp, self.path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
        try:
            os.chmod(self.path, 0o600)
        except OSError:
            pass
        return merged

    def describe(self) -> Dict[str, Any]:
        """Settings plus the schema, so the chat assistant can reason about ranges."""
        return {
            "values": self.load(),
            "schema": {
                key: {"kind": spec[0], "min": spec[1] if spec[0] != "choice" else None,
                      "max": spec[2] if spec[0] != "choice" else None,
                      "choices": list(spec[1]) if spec[0] == "choice" else None,
                      "default": spec[3]}
                for key, spec in SCHEMA.items()
            },
        }
