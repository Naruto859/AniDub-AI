"""Configuration loading for AniDub-AI (VPS side only, no GPU imports)."""

from __future__ import annotations

import csv
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent

DEFAULTS: Dict[str, str] = {
    "KAGGLE_OWNER": "",
    "KAGGLE_KERNEL_SLUG": "anidub-worker",
    "KAGGLE_DATASET_SLUG": "anidub-jobs",
    "KAGGLE_ACCELERATOR": "NvidiaTeslaT4",
    "KAGGLE_TIMEOUT_SECONDS": "43200",
    "LLM_BASE_URL": "https://api.openai.com/v1",
    "LLM_MODEL": "gpt-4o-mini",
    "LLM_API_MODE": "chat_completions",
    "LLM_TIMEOUT_SECONDS": "180",
    "LLM_BATCH_SEGMENTS": "40",
    "SOURCE_LANG": "auto",
    "TARGET_LANG": "hi",
    "TTS_MODEL": "ResembleAI/chatterbox",
    "TTS_EXAGGERATION_DEFAULT": "0.5",
    "ATEMPO_MIN": "0.9",
    "ATEMPO_MAX": "1.25",
    "TARGET_LUFS": "-16.0",
    "DUCK_DB": "-18.0",
    "MAX_SEGMENTS": "0",
    "WORK_DIR": "work",
    "OUTPUT_DIR": "outputs",
    "LIGHTNING_STUDIO": "anidub-studio",
    "LIGHTNING_TEAMSPACE": "",
    "LIGHTNING_USER": "",
}

SECRET_KEYS = ("KAGGLE_KEY", "LLM_API_KEY", "HF_TOKEN", "PYANNOTE_TOKEN")

_ENV_LINE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$")


class ConfigError(RuntimeError):
    """Raised when configuration is missing or malformed."""


def parse_env_file(path: Path) -> Dict[str, str]:
    """Parse a dotenv file without any third-party dependency."""
    values: Dict[str, str] = {}
    if not path.is_file():
        return values
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _ENV_LINE.match(line)
        if not match:
            continue
        key, val = match.group(1), match.group(2).strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        if " #" in val:
            val = val.split(" #", 1)[0].strip()
        values[key] = val
    return values


@dataclass
class KaggleKey:
    """One credential row."""

    username: str
    api_key: str
    tier: str = "primary"

    def masked(self) -> str:
        return "KGAT_****" if self.api_key.startswith("KGAT_") else "****"


@dataclass
class Config:
    """Resolved configuration for one CLI invocation."""

    values: Dict[str, str] = field(default_factory=dict)
    env_path: Optional[Path] = None
    keys: List[KaggleKey] = field(default_factory=list)

    # -- typed accessors -------------------------------------------------
    def get(self, key: str, default: Optional[str] = None) -> Optional[str]:
        return self.values.get(key, DEFAULTS.get(key, default))

    def get_bool(self, key: str, default: bool = False) -> bool:
        raw = (self.get(key) or "").strip().lower()
        if not raw:
            return default
        return raw in ("1", "true", "yes", "on")

    def get_int(self, key: str, default: int = 0) -> int:
        try:
            return int(float(self.get(key) or default))
        except (TypeError, ValueError):
            return default

    def get_float(self, key: str, default: float = 0.0) -> float:
        try:
            return float(self.get(key) or default)
        except (TypeError, ValueError):
            return default

    def work_dir(self) -> Path:
        return _resolve_path(self.get("WORK_DIR") or "work")

    def output_dir(self) -> Path:
        return _resolve_path(self.get("OUTPUT_DIR") or "outputs")

    def key_file(self) -> Optional[Path]:
        raw = (self.get("KAGGLE_KEY_FILE") or "").strip()
        if not raw:
            return None
        path = Path(os.path.expanduser(raw))
        return path if path.is_absolute() else REPO_ROOT / path

    def require(self, key: str) -> str:
        val = (self.get(key) or "").strip()
        if not val:
            raise ConfigError(
                "missing %s - set it in .env (copy .env.example) or export it" % key
            )
        return val

    def describe(self) -> List[str]:
        """Human readable, secret-free summary used by `anidub check`."""
        lines = []
        for key in sorted(DEFAULTS):
            val = self.get(key) or ""
            lines.append("%-24s %s" % (key, val if val else "(unset)"))
        for key in SECRET_KEYS:
            val = (self.get(key) or "").strip()
            lines.append("%-24s %s" % (key, "set" if val else "unset"))
        lines.append("%-24s %d" % ("kaggle_keys", len(self.keys)))
        return lines


def _resolve_path(raw: str) -> Path:
    path = Path(os.path.expanduser(raw))
    return path if path.is_absolute() else REPO_ROOT / path


def parse_key_csv(path: Path) -> List[KaggleKey]:
    """Parse a rotation file: `username,api_key,tier`, with or without a header row.

    The legacy format used across the fleet has no header, so a headerless file
    must work: rows are read positionally and blank or commented rows skipped.
    """
    if not path or not path.is_file():
        return []
    rows = []
    with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        for raw in csv.reader(handle):
            cells = [(cell or "").strip() for cell in raw]
            if not any(cells) or cells[0].startswith("#"):
                continue
            rows.append(cells)
    if not rows:
        return []
    if rows[0][0].lower() in ("username", "user", "name"):
        rows = rows[1:]
    keys: List[KaggleKey] = []
    for cells in rows:
        if len(cells) < 2:
            continue
        user, secret = cells[0], cells[1]
        if not user or not secret:
            continue
        tier = cells[2] if len(cells) > 2 else "primary"
        keys.append(KaggleKey(user, secret, tier or "primary"))
    return keys


def load_config(env_path: Optional[Path] = None, environ: Optional[Dict[str, str]] = None) -> Config:
    """Load .env then let real environment variables win."""
    environ = dict(os.environ if environ is None else environ)
    raw_env = environ.get("ANIDUB_ENV_FILE")
    if env_path is None:
        env_path = Path(os.path.expanduser(raw_env)) if raw_env else REPO_ROOT / ".env"
    values = parse_env_file(env_path)
    for key in set(DEFAULTS) | set(SECRET_KEYS) | {"KAGGLE_KEY_FILE", "KAGGLE_USERNAME"}:
        if environ.get(key):
            values[key] = environ[key]
    for key, val in DEFAULTS.items():
        values.setdefault(key, val)

    cfg = Config(values=values, env_path=env_path)
    cfg.keys = _collect_keys(cfg)
    return cfg


def _collect_keys(cfg: Config) -> List[KaggleKey]:
    keys = parse_key_csv(cfg.key_file()) if cfg.key_file() else []
    env_user = (cfg.get("KAGGLE_USERNAME") or "").strip()
    env_key = (cfg.get("KAGGLE_KEY") or "").strip()
    if env_user and env_key:
        keys.insert(0, KaggleKey(env_user, env_key, "env"))
    return keys
