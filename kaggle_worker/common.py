"""Shared plumbing for the Kaggle worker: checkpoints, pure helpers, ffmpeg builders.

Every heavy import (torch/demucs/whisperx/...) lives inside a function so this module stays
importable on a CPU-only box, which is what makes the pipeline unit-testable and dry-runnable.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

STAGES = ("stage1", "stage2", "stage3", "stage4", "stage5", "stage6")


class PipelineError(RuntimeError):
    """Any fatal pipeline problem, with a message meant for humans."""


# ---------------------------------------------------------------------------
# logging / ascii
# ---------------------------------------------------------------------------

def ascii_safe(value: Any) -> str:
    text = unicodedata.normalize("NFKD", str(value))
    text = text.encode("ascii", "replace").decode("ascii")
    return re.sub(r"[\x00-\x1f\x7f]+", " ", text)


def log(message: str, stage: str = "") -> None:
    stamp = time.strftime("%H:%M:%S", time.gmtime())
    prefix = "[anidub:%s %s]" % (stage or "-", stamp)
    print("%s %s" % (prefix, ascii_safe(message)), flush=True)


# ---------------------------------------------------------------------------
# paths and checkpoints
# ---------------------------------------------------------------------------

def stage_dirs(root: Path) -> Dict[str, Path]:
    root = Path(root)
    return {
        "root": root,
        "audio": root / "audio",
        "stems": root / "stems",
        "diar": root / "diarization",
        "overlap": root / "overlap",
        "asr": root / "asr",
        "refs": root / "refs",
        "tts": root / "tts",
        "final": root / "final",
        "checkpoints": root / "checkpoints",
    }


def ensure_dirs(root: Path) -> Dict[str, Path]:
    dirs = stage_dirs(root)
    for path in dirs.values():
        if path != dirs["root"]:
            Path(path).mkdir(parents=True, exist_ok=True)
    return dirs


def probe_duration(path: Path) -> Optional[float]:
    """Container duration in seconds, or None when ffprobe cannot read it."""
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                              "-of", "csv=p=0", str(path)],
                             capture_output=True, text=True, timeout=60).stdout.strip()
        return float(out) if out else None
    except Exception:  # noqa: BLE001 - a missing duration must never break a mix
        return None


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    """Content hash of a file, used to prove a cached stage belongs to this source."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def file_fingerprint(paths: Sequence[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted(Path(p) for p in paths):
        digest.update(str(Path(path).name).encode())
        if Path(path).is_file():
            digest.update(str(Path(path).stat().st_size).encode())
            with Path(path).open("rb") as handle:
                while True:
                    block = handle.read(1 << 20)
                    if not block:
                        break
                    digest.update(block)
    return digest.hexdigest()


def checkpoint_path(root: Path, stage: str) -> Path:
    return Path(root) / "checkpoints" / ("%s.json" % stage)


def clear_checkpoints(root: Path) -> int:
    """Drop every stage checkpoint so no stale artifact can be reused for a new source."""
    removed = 0
    folder = Path(root) / "checkpoints"
    if folder.is_dir():
        for marker in folder.glob("*.json"):
            marker.unlink()
            removed += 1
    return removed


def mark_done(root: Path, stage: str, fingerprint: str, extra: Optional[Dict[str, Any]] = None) -> None:
    ensure_dirs(root)
    payload = {"stage": stage, "done": True, "fingerprint": fingerprint,
               "finished_at": time.time()}
    if extra:
        payload["extra"] = extra
    path = checkpoint_path(root, stage)
    path.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    index_path = Path(root) / "checkpoints" / "index.json"
    try:
        index = json.loads(index_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        index = {}
    index[stage] = True
    index_path.write_text(json.dumps(index, indent=1, sort_keys=True), encoding="utf-8")


def is_done(root: Path, stage: str, fingerprint: Optional[str] = None) -> bool:
    path = checkpoint_path(root, stage)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not payload.get("done"):
        return False
    if fingerprint is not None and payload.get("fingerprint") != fingerprint:
        log("checkpoint for %s is stale, rerunning" % stage, stage)
        return False
    return True


# ---------------------------------------------------------------------------
# ffmpeg command builders (pure: same input -> same argv, unit tested)
# ---------------------------------------------------------------------------

def extract_audio_cmd(src: Path, dst: Path, sample_rate: int = 44100) -> List[str]:
    return ["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", str(src),
            "-vn", "-ac", "2", "-ar", str(sample_rate), "-c:a", "pcm_s16le", str(dst)]


def demucs_cmd(audio: Path, out_dir: Path, model: str = "htdemucs") -> List[str]:
    return [sys.executable, "-m", "demucs.separate", "--two-stems", "vocals",
            "-n", model, "-o", str(out_dir), str(audio)]


def mux_cmd(video: Path, audio: Path, out: Path, aac_bitrate: str = "192k") -> List[str]:
    return ["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", str(video), "-i", str(audio),
            "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac",
            "-b:a", aac_bitrate, "-shortest", str(out)]


def loudnorm_cmd(src: Path, dst: Path, target_lufs: float = -16.0) -> List[str]:
    return ["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", str(src), "-af",
            "loudnorm=I=%s:TP=-1.5:LRA=11" % target_lufs, "-ar", "44100", str(dst)]


def build_mix_filtergraph(duck_db: float = -18.0) -> str:
    """Duck the original vocal by `duck_db` and mix under the dubbed track."""
    return ("[0:a]volume=%sdB[bed];"
            "[1:a]volume=1.0[dub];"
            "[bed][dub]amix=inputs=2:duration=first:dropout_transition=0:normalize=0[mix]"
            % duck_db)


def mix_cmd(bgm: Path, dub_track: Path, out: Path, duck_db: float = -12.0,
            pad_seconds: Optional[float] = None,
            keep_vocals: Optional[Path] = None) -> List[str]:
    """Mix the dubbed Hindi over the BGM/SFX stem, with music ducked under speech.

    The original vocals are deliberately NOT part of the mix. Mixing them back in
    even at -18 dB kept the Japanese dialogue audible underneath the dub (the
    "double audio" complaint); now the source language only survives as whatever
    bleed Demucs leaves in the BGM stem, and the BGM dips under each Hindi line so
    that bleed sits behind the dub instead of competing with it.

    ``keep_vocals`` is an optional stem carrying ONLY the intervals the translator
    asked to keep in the original language (songs, untranslatable lines) - without it
    those intervals would fall silent. ``pad_seconds`` pads the dub with silence up to
    the BGM length, because sidechaincompress otherwise ends the mix where the dub
    ends and the mux step (-shortest) would truncate the video.
    """
    cmd = ["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", str(bgm), "-i", str(dub_track)]
    parts: List[str] = []
    if duck_db < 0:
        # sidechaincompress: the dub keys the compressor, so music only dips while
        # a Hindi line is actually speaking.
        parts.append("[0:a][1:a]sidechaincompress=threshold=0.03:ratio=8:"
                     "attack=15:release=320[bg]")
        bed = "[bg]"
    else:
        parts.append("[0:a]anull[b]")
        bed = "[b]"
    dub_in = "[1:a]" if not pad_seconds else "[1:a]apad=whole_dur=%.3f," % float(pad_seconds)
    parts.append("%sasetnsamples=1024[dpad]" % dub_in)
    parts.append("%s[dpad]amix=inputs=2:duration=longest:normalize=0[pre]" % bed)
    if keep_vocals is not None:
        cmd += ["-i", str(keep_vocals)]
        parts.append("[pre][2:a]amix=inputs=2:duration=longest:normalize=0,"
                     "alimiter=limit=0.97[mix]")
    else:
        parts.append("[pre]alimiter=limit=0.97[mix]")
    cmd += ["-filter_complex", ";".join(parts), "-map", "[mix]", "-ar", "44100", str(out)]
    return cmd


def atempo_chain(speed: float, lo: float = 0.9, hi: float = 1.25) -> List[str]:
    """Clamp a tempo factor and split it into legal atempo steps (0.5-2.0 each)."""
    try:
        speed = float(speed)
    except (TypeError, ValueError):
        speed = 1.0
    if speed != speed or speed <= 0:  # NaN or non-positive
        speed = 1.0
    speed = max(float(lo), min(float(hi), speed))
    filters: List[str] = []
    remaining = speed
    while remaining > 2.0:
        filters.append("atempo=2.0")
        remaining /= 2.0
    while remaining < 0.5:
        filters.append("atempo=0.5")
        remaining /= 0.5
    filters.append("atempo=%.4f" % remaining)
    return filters


def fit_clip_cmd(src: Path, dst: Path, target_seconds: float, lo: float = 0.9,
                 hi: float = 1.25) -> List[str]:
    """Build a command that time-fits one dubbed line to its original slot."""
    import wave

    duration = target_seconds
    try:
        with wave.open(str(src), "rb") as handle:
            duration = handle.getnframes() / float(handle.getframerate() or 1) or target_seconds
    except (OSError, EOFError, wave.Error):
        duration = target_seconds
    speed = 1.0
    if duration > 0 and target_seconds > 0:
        speed = duration / target_seconds
    chain = atempo_chain(speed, lo, hi)
    return ["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", str(src),
            "-filter:a", ",".join(chain), "-ar", "44100", str(dst)]


def build_dub_batch_cmd(inputs: Sequence[Sequence[Any]], out: Path,
                        sample_rate: int = 44100) -> List[str]:
    """Mix a batch of (clip, offset_ms) pairs into one track."""
    if not inputs:
        raise PipelineError("build_dub_batch_cmd called with no inputs")
    args: List[str] = ["ffmpeg", "-nostdin", "-y", "-v", "error"]
    for path, _ in inputs:
        args += ["-i", str(path)]
    chains = []
    for index, (_, offset) in enumerate(inputs):
        delay = max(0, int(offset))
        chains.append("[%d:a]adelay=%d|%d,aresample=%d[d%d]"
                      % (index, delay, delay, sample_rate, index))
    mix_inputs = "".join("[d%d]" % i for i in range(len(inputs)))
    graph = ";".join(chains) + ";%samix=inputs=%d:duration=longest:normalize=0[mix]" \
        % (mix_inputs, len(inputs))
    args += ["-filter_complex", graph, "-map", "[mix]", "-ar", str(sample_rate), str(out)]
    return args


# ---------------------------------------------------------------------------
# diarization logic (pure)
# ---------------------------------------------------------------------------

def find_overlaps(turns: Sequence[Dict[str, Any]], min_seconds: float = 0.15) -> List[Dict[str, Any]]:
    """Return windows where two or more distinct speakers are active at once.

    `turns` items: {"start": float, "end": float, "speaker": str}. Input may be unsorted and
    may contain the same speaker twice; both are handled here rather than by the models.
    """
    windows: List[Dict[str, Any]] = []
    clean = [t for t in turns if float(t.get("end", 0)) > float(t.get("start", 0))]
    for i, left in enumerate(clean):
        for right in clean[i + 1:]:
            if float(right["start"]) >= float(left["end"]):
                continue
            if left.get("speaker") == right.get("speaker"):
                continue
            start = max(float(left["start"]), float(right["start"]))
            end = min(float(left["end"]), float(right["end"]))
            if end - start < min_seconds:
                continue
            speakers = sorted({str(left.get("speaker")), str(right.get("speaker"))})
            if windows and abs(windows[-1]["start"] - start) < 0.05:
                windows[-1]["end"] = max(windows[-1]["end"], end)
                windows[-1]["speakers"] = sorted(set(windows[-1]["speakers"]) | set(speakers))
            else:
                windows.append({"start": round(start, 3), "end": round(end, 3),
                                "speakers": speakers})
    return windows


def assign_speaker(segment: Dict[str, Any], turns: Sequence[Dict[str, Any]],
                   default: str = "SPEAKER_00") -> str:
    """Attribute a transcript segment to the speaker with the largest temporal overlap."""
    scores: Dict[str, float] = {}
    seg_start, seg_end = float(segment.get("start", 0.0)), float(segment.get("end", 0.0))
    for turn in turns:
        start = max(seg_start, float(turn.get("start", 0.0)))
        end = min(seg_end, float(turn.get("end", 0.0)))
        if end <= start:
            continue
        speaker = str(turn.get("speaker") or default)
        scores[speaker] = scores.get(speaker, 0.0) + (end - start)
    if not scores:
        return default
    return max(scores.items(), key=lambda item: item[1])[0]


def overlap_for_segment(segment: Dict[str, Any], overlaps: Sequence[Dict[str, Any]]) -> bool:
    start, end = float(segment.get("start", 0.0)), float(segment.get("end", 0.0))
    for window in overlaps:
        if min(end, float(window["end"])) - max(start, float(window["start"])) > 0.05:
            return True
    return False


def pick_reference_clips(segments: Sequence[Dict[str, Any]], overlaps: Sequence[Dict[str, Any]],
                         min_seconds: float = 6.0, max_seconds: float = 10.0) -> Dict[str, Dict[str, Any]]:
    """Choose the cleanest solo clip per speaker, closest to 8s, never inside an overlap."""
    best: Dict[str, Dict[str, Any]] = {}
    for seg in segments:
        speaker = str(seg.get("speaker") or "SPEAKER_00")
        duration = float(seg.get("end", 0.0)) - float(seg.get("start", 0.0))
        if duration < min_seconds or overlap_for_segment(seg, overlaps):
            continue
        score = -abs(duration - 8.0) + min(duration, max_seconds) * 0.1
        current = best.get(speaker)
        if current is None or score > current["score"]:
            best[speaker] = {"segment_id": seg.get("id"), "start": seg.get("start"),
                             "end": seg.get("end"), "score": round(score, 3),
                             "text": seg.get("text", "")}
    return best


# ---------------------------------------------------------------------------
# prosody analysis (pure): a 10s clone reference decides the mood of the whole
# dub, so the reference window must be the calmest one, and each line's delivery
# must be scaled relative to that same baseline.
# ---------------------------------------------------------------------------

def _frames(samples: Any, sample_rate: int, window: float = 0.04, hop: float = 0.02):
    """Yield (frame_array, rms) windows without importing numpy at module load."""
    import numpy as np

    values = np.asarray(samples, dtype="float32")
    if values.ndim > 1:
        values = values.mean(axis=1)
    size = max(8, int(sample_rate * window))
    step = max(1, int(sample_rate * hop))
    if values.size < size * 3:
        return
    for start in range(0, values.size - size, step):
        chunk = values[start:start + size]
        yield chunk, float(np.sqrt(np.mean(chunk * chunk)))


def decode_pcm(path: Path, sample_rate: int = 16000) -> Any:
    """Decode a wav to a mono float32 array once, so per-line windows are just slices."""
    import wave as _wave

    import numpy as np

    raw = Path(str(path) + ".%d.raw.wav" % sample_rate)
    run_cmd(["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", str(path), "-ac", "1",
             "-ar", str(sample_rate), "-c:a", "pcm_s16le", str(raw)])
    with _wave.open(str(raw), "rb") as handle:
        data = handle.readframes(handle.getnframes())
    return np.frombuffer(data, dtype="<i2").astype("float32") / 32768.0


def prosody_stats(samples: Any, sample_rate: int) -> Optional[Dict[str, float]]:
    """Summarise pitch and loudness *variability* of a clip.

    Neutral speech is narrow-band in pitch and steady in level; anger, crying or
    shouting widen both. Returns ``None`` when there is too little speech.
    """
    import numpy as np

    rms_values: List[float] = []
    f0_values: List[float] = []
    clipped = 0
    total = 0
    for chunk, rms in _frames(samples, sample_rate) or ():
        rms_values.append(rms)
        total += chunk.size
        clipped += int(np.count_nonzero(np.abs(chunk) > 0.995))
        # Pitch only where there is energy to measure; silence would fake calm.
        if rms < 0.01:
            continue
        centred = chunk - chunk.mean()
        spectrum = np.fft.rfft(centred, n=chunk.size * 2)
        power = np.abs(spectrum) ** 2
        acf = np.fft.irfft(power)[:chunk.size]
        if acf[0] <= 0:
            continue
        lo = max(2, int(sample_rate / 400.0))
        hi = min(acf.size - 1, int(sample_rate / 70.0))
        if hi <= lo:
            continue
        peak = int(np.argmax(acf[lo:hi])) + lo
        if acf[peak] / acf[0] < 0.3:
            continue
        f0_values.append(float(sample_rate) / peak)

    if len(rms_values) < 10 or len(f0_values) < 10:
        return None

    rms_db = 20.0 * np.log10(np.maximum(np.asarray(rms_values, dtype="float64"), 1e-6))
    f0 = np.asarray(f0_values, dtype="float64")
    semitones = 12.0 * np.log2(f0 / 100.0)
    return {
        "median_f0": float(np.median(f0)),
        "f0_std_st": float(np.std(semitones)),
        "level_range_db": float(np.percentile(rms_db, 95) - np.percentile(rms_db, 10)),
        "clip_ratio": float(clipped) / float(max(1, total)),
        "speech_ratio": float(len(f0_values)) / float(len(rms_values)),
        "frames": float(len(rms_values)),
    }


def neutral_score(stats: Optional[Dict[str, float]]) -> float:
    """Lower is calmer. Punishes wide pitch swings, shouting and clipped audio."""
    if not stats:
        return 99.0
    return (
        float(stats.get("f0_std_st", 0.0))
        + 0.35 * max(0.0, float(stats.get("level_range_db", 0.0)) - 6.0) / 10.0
        + 8.0 * float(stats.get("clip_ratio", 0.0))
    )


def exaggeration_for_line(reference: Optional[Dict[str, float]],
                          line: Optional[Dict[str, float]],
                          base: float = 0.5,
                          lo: float = 0.3,
                          hi: float = 0.75) -> float:
    """Scale one line's expressiveness against the reference clip's own delivery.

    The reference already sets the timbre; if the source line is angrier than the
    reference we lean up, if calmer we lean down, and we never climb into shouting
    territory that would make a normal scene sound permanently furious.
    """
    base = clamp_exaggeration(base, 0.5)
    if not line:
        return round(max(lo, min(hi, base)), 3)
    ref_sd = float((reference or {}).get("f0_std_st") or 0.0)
    line_sd = float(line.get("f0_std_st") or 0.0)
    ref_range = float((reference or {}).get("level_range_db") or 0.0)
    line_range = float(line.get("level_range_db") or 0.0)
    delta = (line_sd - ref_sd) * 0.12 + (line_range - ref_range) * 0.01
    return round(max(lo, min(hi, base + delta)), 3)


# ---------------------------------------------------------------------------
# translation payload schema (pure)
# ---------------------------------------------------------------------------

_REQUIRED = ("id", "hindi", "keep_original", "exaggeration")


def clamp_exaggeration(value: Any, default: float = 0.5) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    if num != num:
        return default
    return round(max(0.0, min(1.0, num)), 3)


def normalize_translation_items(items: Any) -> List[Dict[str, Any]]:
    """Fill in the optional fields an LLM likes to omit before validation.

    Models drop ``keep_original``/``exaggeration`` surprisingly often. A missing
    ``keep_original`` is unambiguous - the line was translated, so keep_original
    is false exactly when a non-empty hindi text exists - and a missing
    ``exaggeration`` falls back to the neutral default. Rejecting the whole batch
    over a derivable field wastes a full GPU session.
    """
    if not isinstance(items, list):
        return items  # type: ignore[return-value] - validator reports the shape error
    normalized: List[Dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            normalized.append(item)
            continue
        fixed = dict(item)
        hindi = fixed.get("hindi")
        hindi_text = hindi.strip() if isinstance(hindi, str) else ""
        if "keep_original" not in fixed or not isinstance(fixed.get("keep_original"), bool):
            fixed["keep_original"] = not hindi_text
        if "hindi" not in fixed or not isinstance(fixed.get("hindi"), str):
            fixed["hindi"] = "" if fixed.get("keep_original") else str(fixed.get("hindi") or "")
        if fixed["keep_original"]:
            fixed["hindi"] = ""
        if "exaggeration" not in fixed:
            fixed["exaggeration"] = 0.5
        normalized.append(fixed)
    return normalized


def looks_like_hindi(text: str) -> bool:
    """True when the string contains Devanagari code points (U+0900-U+097F)."""
    return any("\u0900" <= ch <= "\u097f" for ch in str(text))


def validate_translation_payload(items: Any, expected_ids: Iterable[int]) -> Tuple[bool, List[str]]:
    """Validate the stage-5 LLM answer against the schema this pipeline requires."""
    errors: List[str] = []
    if not isinstance(items, list):
        return False, ["payload is not a JSON list"]
    seen: Dict[int, Dict[str, Any]] = {}
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            errors.append("item %d is not an object" % index)
            continue
        missing = [key for key in _REQUIRED if key not in item]
        if missing:
            errors.append("item %d missing %s" % (index, ",".join(missing)))
            continue
        try:
            ident = int(item["id"])
        except (TypeError, ValueError):
            errors.append("item %d has non-integer id" % index)
            continue
        if ident in seen:
            errors.append("duplicate id %d" % ident)
        seen[ident] = item
        keep = item["keep_original"]
        if not isinstance(keep, bool):
            errors.append("item %d keep_original must be boolean" % index)
        if not keep:
            if not isinstance(item["hindi"], str) or not item["hindi"].strip():
                errors.append("item %d needs hindi text when keep_original is false" % index)
        try:
            value = float(item["exaggeration"])
            if not 0.0 <= value <= 1.0:
                errors.append("item %d exaggeration out of 0..1" % index)
        except (TypeError, ValueError):
            errors.append("item %d exaggeration is not numeric" % index)
    for wanted in sorted({int(i) for i in expected_ids}):
        if wanted not in seen:
            errors.append("missing id %d" % wanted)
    return (not errors), errors


def chunked(items: Sequence[Any], size: int) -> List[List[Any]]:
    size = max(1, int(size or 1))
    return [list(items[i:i + size]) for i in range(0, len(items), size)]


def write_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=1, ensure_ascii=True), encoding="utf-8")
    tmp.replace(path)


def read_json(path: Path, default: Any = None) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def run_cmd(cmd: Sequence[str], check: bool = True, timeout: Optional[int] = None) -> int:
    import subprocess

    log("exec: %s" % " ".join(str(c) for c in cmd[:8]))
    proc = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        tail = ascii_safe((proc.stderr or proc.stdout or "").strip()[-600:])
        if check:
            raise PipelineError("command failed (%d): %s" % (proc.returncode, tail))
        log("non-fatal command failure (%d): %s" % (proc.returncode, tail))
    return proc.returncode


def require_file(path: Path, what: str = "file") -> Path:
    if not Path(path).is_file() or Path(path).stat().st_size == 0:
        raise PipelineError("missing or empty %s: %s" % (what, path))
    return Path(path)


def env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default
