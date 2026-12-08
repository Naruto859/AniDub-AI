"""Small, ASCII artifacts for the studio playback and speaker strip."""

from __future__ import annotations

import math
import re
import shutil
from collections import Counter
from pathlib import Path

from common import write_json


def _stamp(ms: int) -> str:
    seconds, remainder = divmod(ms, 1000)
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    return "%02d:%02d:%02d,%03d" % (hours, minutes, seconds, remainder)


def write_speakers(final: Path, asr: dict) -> None:
    counts = Counter(row.get("speaker") or "unknown" for row in asr.get("segments") or [])
    refs = asr.get("refs") or {}
    speakers = []
    for number, (speaker, count) in enumerate(counts.items(), 1):
        entry = {"label": "Speaker %d" % number, "segment_count": count}
        if refs.get(speaker):
            source = Path(refs[speaker])
            if source.is_file() and source.stat().st_size:
                sample = "speaker-%03d.wav" % number
                shutil.copyfile(source, final / sample)
                entry["sample"] = sample
        speakers.append(entry)
    write_json(final / "speakers.json", speakers)


def write_subtitles(final: Path, asr: dict, translations: dict) -> None:
    english = {line["id"]: line.get("english") for line in translations.get("lines") or []}
    cues = []
    for segment in asr.get("segments") or []:
        raw = english.get(segment["id"]) or (segment.get("text") if asr.get("language") == "en" else "")
        text = " ".join(re.sub(r'[^\x00-\x7F]+', ' ', str(raw or "")).split())
        text = re.sub(r"[\x00-\x1F\x7F]+", " ", text)
        start, end = float(segment["start"]), float(segment["end"])
        if not text or not math.isfinite(start) or not math.isfinite(end):
            continue
        begin, finish = round(max(0, start) * 1000), round(end * 1000)
        if begin < finish:
            cues.append((begin, finish, text))
    if cues:
        blocks = ["%d\n%s --> %s\n%s\n" % (number, _stamp(start), _stamp(end), text)
                  for number, (start, end, text) in enumerate(sorted(cues), 1)]
        (final / "english.srt").write_text("\n".join(blocks), encoding="ascii")
