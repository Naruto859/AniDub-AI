"""Stage 4 - automatic-language ASR, word alignment, speaker attribution, voice references."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from common import (PipelineError, assign_speaker, decode_pcm, ensure_dirs, file_fingerprint,
                    log, mark_done, neutral_score, overlap_for_segment, pick_reference_clips,
                    prosody_stats, read_json, require_file, run_cmd, write_json)

SUPPORTED = ("zh", "ja", "en")
REF_CANDIDATES = 4
REF_MIN, REF_MAX = 4.0, 12.0


def _pick_neutral_reference(vocals: Path, segments: Sequence[Dict[str, Any]],
                            overlaps: Sequence[Dict[str, Any]], speaker: str,
                            fallback: Dict[str, Any], dirs: Dict[str, Path]):
    """Return the calmest solo window for a speaker plus its prosody stats.

    A cloned 10s reference sets the emotional baseline for every dubbed line, so an
    angry or crying window would make the entire episode sound angry. Candidates are
    scored on measured pitch/level variability; the flattest wins.
    """
    pool = []
    for seg in segments:
        if str(seg.get("speaker") or "SPEAKER_00") != speaker:
            continue
        duration = float(seg.get("end", 0.0)) - float(seg.get("start", 0.0))
        if duration < REF_MIN or duration > REF_MAX or overlap_for_segment(seg, overlaps):
            continue
        if not (seg.get("text") or "").strip():
            continue
        pool.append(seg)
    pool.sort(key=lambda s: abs((float(s["end"]) - float(s["start"])) - 8.0))
    chosen, best_stats, best = fallback, None, neutral_score(None)
    if not pool:
        return chosen, None
    try:
        rate = 16000
        pcm = decode_pcm(vocals, rate)
    except Exception as exc:  # noqa: BLE001 - prosody is optional, never fatal
        log("reference prosody skipped (%s)" % exc, "stage4")
        return chosen, None
    for seg in pool[:REF_CANDIDATES]:
        start = max(0, int(float(seg["start"]) * rate))
        end = min(pcm.size, int(float(seg["end"]) * rate))
        if end - start < rate:
            continue
        stats = prosody_stats(pcm[start:end], rate)
        score = neutral_score(stats)
        if score < best:
            best, best_stats = score, stats
            chosen = {"segment_id": seg.get("id"), "start": seg["start"], "end": seg["end"],
                      "score": round(score, 3), "text": seg.get("text", "")}
    if best_stats:
        log("reference for %s: %.1fs window, neutrality %.2f (f0 sd %.2f st)"
            % (speaker, float(chosen["end"]) - float(chosen["start"]), best,
               float(best_stats.get("f0_std_st") or 0.0)), "stage4")
    return chosen, best_stats


def _transcribe_faster_whisper(vocals: Path, language: str) -> Dict[str, Any]:
    """Fallback used when whisperx is absent (its numpy pins break Python 3.13)."""
    from faster_whisper import WhisperModel  # type: ignore

    device, compute_type = "cuda", "float16"
    try:
        import torch  # type: ignore

        if not torch.cuda.is_available():
            device, compute_type = "cpu", "int8"
    except Exception:  # noqa: BLE001
        device, compute_type = "cpu", "int8"

    # Decode with ffmpeg instead of letting faster-whisper use PyAV: some image
    # builds ship an av version without the metadata_errors kwarg and the call dies.
    wav = Path(str(vocals) + ".asr16k.wav")
    subprocess.run(["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", str(vocals),
                    "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(wav)],
                   check=True, capture_output=True)
    import soundfile as sf  # type: ignore

    audio, _sr = sf.read(str(wav), dtype="float32", always_2d=False)

    model = WhisperModel("large-v3", device=device, compute_type=compute_type)
    segments, info = model.transcribe(audio, language=None if language == "auto" else language,
                                      vad_filter=True, word_timestamps=True, beam_size=5)
    rows: List[Dict[str, Any]] = []
    for seg in segments:
        rows.append({"start": float(seg.start), "end": float(seg.end), "text": seg.text,
                     "words": [{"word": w.word, "start": float(w.start), "end": float(w.end)}
                               for w in (seg.words or [])]})
    log("faster-whisper fallback produced %d segments" % len(rows), "stage4")
    return {"language": getattr(info, "language", language) or language, "segments": rows}


def _transcribe(vocals: Path, language: str) -> Dict[str, Any]:
    try:
        import whisperx  # type: ignore
    except Exception as exc:  # noqa: BLE001
        log("whisperx unavailable (%s); using faster-whisper" % str(exc)[:120], "stage4")
        return _transcribe_faster_whisper(vocals, language)

    device, compute_type = "cuda", "float16"
    try:
        import torch  # type: ignore

        if not torch.cuda.is_available():
            device, compute_type = "cpu", "int8"
    except Exception:  # noqa: BLE001
        device, compute_type = "cpu", "int8"

    model = whisperx.load_model("large-v3", device, compute_type=compute_type,
                                language=None if language == "auto" else language)
    audio = whisperx.load_audio(str(vocals))
    result = model.transcribe(audio, batch_size=8)
    detected = result.get("language") or language
    if detected not in SUPPORTED:
        log("detected language %s is outside %s; continuing with %s"
            % (detected, ",".join(SUPPORTED), detected), "stage4")

    try:
        align_model, metadata = whisperx.load_align_model(language_code=detected,
                                                          device=device)
        result = whisperx.align(result["segments"], align_model, metadata, audio, device,
                                return_char_alignments=False)
    except Exception as exc:  # noqa: BLE001 - alignment is an upgrade, not a requirement
        log("word alignment unavailable (%s); keeping segment timestamps" % str(exc)[:120],
            "stage4")
    return {"language": detected, "segments": result.get("segments") or []}


def transcribe(workdir: Path, vocals: Path, diarization: Dict[str, Any], language: str = "auto",
               force: bool = False) -> Dict[str, Any]:
    dirs = ensure_dirs(workdir)
    out_path = Path(dirs["asr"]) / "segments.json"
    require_file(vocals, "vocals stem")

    if not force and out_path.is_file():
        cached = read_json(out_path, {})
        if cached.get("segments"):
            log("reusing ASR (%d segments)" % len(cached["segments"]), "stage4")
            return cached

    raw = _transcribe(vocals, language)
    turns = diarization.get("turns") or []
    overlaps = diarization.get("overlaps") or []

    segments: List[Dict[str, Any]] = []
    for index, seg in enumerate(raw["segments"]):
        text = (seg.get("text") or "").strip()
        if not text:
            continue
        item = {
            "id": index,
            "start": round(float(seg.get("start", 0.0)), 3),
            "end": round(float(seg.get("end", 0.0)), 3),
            "text": text,
            "language": raw["language"],
            "speaker": assign_speaker(seg, turns),
            "overlap": overlap_for_segment(seg, overlaps),
            "words": [{"word": w.get("word"), "start": w.get("start"), "end": w.get("end")}
                      for w in (seg.get("words") or [])],
        }
        segments.append(item)

    refs = pick_reference_clips(segments, overlaps)
    ref_paths: Dict[str, str] = {}
    ref_prosody: Dict[str, Any] = {}
    for speaker, info in refs.items():
        # A 10s reference decides the mood of the WHOLE dub, so never take the first
        # clean window: measure the calmest candidate for this speaker and use that.
        chosen, stats = _pick_neutral_reference(vocals, segments, overlaps, speaker, info, dirs)
        target = Path(dirs["refs"]) / ("ref_%s.wav" % speaker)
        start, end = float(chosen["start"]), float(chosen["end"])
        # Trim dead air and normalise level so cloning is not driven by a loud/quiet take.
        run_cmd(["ffmpeg", "-nostdin", "-y", "-v", "error", "-ss", "%.3f" % start,
                 "-t", "%.3f" % max(1.0, end - start), "-i", str(vocals),
                 "-af", "silenceremove=start_periods=1:start_threshold=-45dB:"
                        "stop_periods=-1:stop_threshold=-45dB,loudnorm=I=-18:TP=-2:LRA=9",
                 "-ac", "1", "-ar", "24000", str(target)])
        refs[speaker] = chosen
        ref_paths[speaker] = str(target)
        if stats:
            ref_prosody[str(speaker)] = stats

    payload = {"language": raw["language"], "segments": segments, "refs": ref_paths,
               "ref_windows": refs, "ref_prosody": ref_prosody, "segment_count": len(segments)}
    write_json(out_path, payload)
    mark_done(workdir, "stage4", file_fingerprint([vocals]),
              {"segments": len(segments), "refs": len(ref_paths), "language": raw["language"]})
    log("ASR: %d segments, language=%s, %d voice references"
        % (len(segments), raw["language"], len(ref_paths)), "stage4")
    return payload
