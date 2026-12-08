"""Small VPS-side helpers: media probing, downloads, hashing, ASCII-safe logging."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

USER_AGENT = "AniDub-AI/0.1 (+https://github.com/)"
SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")


class AniDubError(RuntimeError):
    """Base error for all AniDub failures."""


class MediaError(AniDubError):
    """ffmpeg/ffprobe or input media problem."""


class NetworkError(AniDubError):
    """Download or remote API problem."""


def ascii_safe(value: Any, fallback: str = "?") -> str:
    """Force any string into printable ASCII. Used for every log line."""
    text = str(value)
    text = unicodedata.normalize("NFKD", text)
    text = text.encode("ascii", "replace").decode("ascii")
    text = re.sub(r"[\x00-\x08\x0b-\x1f\x7f]+", " ", text)
    return text or fallback


def log(message: str) -> None:
    """ASCII-only stdout logger with a UTC timestamp."""
    stamp = time.strftime("%H:%M:%S", time.gmtime())
    print("[anidub %s] %s" % (stamp, ascii_safe(message)), flush=True)


def warn(message: str) -> None:
    stamp = time.strftime("%H:%M:%S", time.gmtime())
    print("[anidub %s] WARN %s" % (stamp, ascii_safe(message)), file=sys.stderr, flush=True)


def is_url(value: str) -> bool:
    lowered = (value or "").strip().lower()
    return lowered.startswith("http://") or lowered.startswith("https://")


def sanitize_name(value: str, max_len: int = 60) -> str:
    """Filesystem-safe token derived from arbitrary input."""
    stem = Path(value).stem or "clip"
    stem = SAFE_NAME.sub("-", ascii_safe(stem))
    stem = re.sub(r"[-_.]{2,}", "-", stem).strip("-._")
    return (stem or "clip")[:max_len]


def new_job_id(name_hint: str, now: Optional[float] = None) -> str:
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime(now))
    return "%s-%s" % (stamp, sanitize_name(name_hint, 32))


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def human_bytes(num: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(num) < 1024.0:
            return "%.1f %s" % (num, unit)
        num /= 1024.0
    return "%.1f PB" % num


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def run(cmd: Iterable[str], cwd: Optional[Path] = None, check: bool = True,
        timeout: Optional[int] = None) -> subprocess.CompletedProcess:
    """Run a command, keeping stdout/stderr ASCII-clean in the log."""
    args = [str(part) for part in cmd]
    log("run: %s" % " ".join(args[:8]) + (" ..." if len(args) > 8 else ""))
    proc = subprocess.run(args, cwd=str(cwd) if cwd else None, capture_output=True,
                          text=True, timeout=timeout)
    if proc.returncode != 0:
        tail = ascii_safe((proc.stderr or proc.stdout or "").strip().splitlines()[-3:])
        if check:
            raise MediaError("command failed (exit %d): %s" % (proc.returncode, tail))
        warn("command failed (exit %d): %s" % (proc.returncode, tail))
    return proc


def ffprobe_meta(path: Path) -> Dict[str, Any]:
    """Return duration/size/stream facts for a media file."""
    if not Path(path).is_file():
        raise MediaError("input not found: %s" % path)
    cmd = ["ffprobe", "-v", "error", "-print_format", "json",
           "-show_format", "-show_streams", str(path)]
    proc = run(cmd, check=False)
    if proc.returncode != 0:
        raise MediaError("ffprobe could not read %s" % Path(path).name)
    data = json.loads(proc.stdout or "{}")
    streams = data.get("streams") or []
    video = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    duration = float((data.get("format") or {}).get("duration") or 0.0)
    fps = 0.0
    if video and video.get("r_frame_rate"):
        num, _, den = video["r_frame_rate"].partition("/")
        try:
            fps = float(num) / float(den or 1)
        except (TypeError, ZeroDivisionError, ValueError):
            fps = 0.0
    return {
        "duration": round(duration, 3),
        "size": int((data.get("format") or {}).get("size") or Path(path).stat().st_size),
        "has_video": video is not None,
        "has_audio": audio is not None,
        "width": int(video.get("width") or 0) if video else 0,
        "height": int(video.get("height") or 0) if video else 0,
        "fps": round(fps, 3),
        "video_codec": (video or {}).get("codec_name", ""),
        "audio_codec": (audio or {}).get("codec_name", ""),
    }


def download_url(url: str, dest: Path, max_bytes: int = 8 * 1024 ** 3,
                 timeout: int = 60, check_cancelled: Optional[Callable[[], None]] = None) -> Path:
    """Stream an http(s) URL to disk with a size cap. No third-party deps needed."""
    if not is_url(url):
        raise NetworkError("not an http(s) URL: %s" % ascii_safe(url)[:120])
    import urllib.request

    ensure_dir(Path(dest).parent)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    written = 0
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response, \
                Path(dest).open("wb") as handle:
            while True:
                if check_cancelled:
                    check_cancelled()
                block = response.read(1 << 20)
                if not block:
                    break
                written += len(block)
                if written > max_bytes:
                    raise NetworkError("download exceeded cap of %s" % human_bytes(max_bytes))
                handle.write(block)
    except (OSError, ValueError, NetworkError) as exc:
        if check_cancelled:
            check_cancelled()
        message = re.sub(r'[^\x00-\x7F]+', ' ', str(exc))
        raise NetworkError("download failed: %s" % ascii_safe(message)[:160]) from exc
    log("downloaded %s (%s)" % (Path(dest).name, human_bytes(written)))
    return Path(dest)


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    ensure_dir(Path(path).parent)
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1, ensure_ascii=True), encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path, default: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return dict(default or {})


def which(binary: str) -> Optional[str]:
    return shutil.which(binary)


def split_stem(path: Path) -> Tuple[str, str]:
    return Path(path).stem, Path(path).suffix


def flatten(items: Iterable[Iterable[Any]]) -> List[Any]:
    return [item for group in items for item in group]
