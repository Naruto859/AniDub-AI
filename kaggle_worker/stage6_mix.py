"""Stage 6 - cross-lingual Hindi voice cloning, time fitting, final mix and mux.

Chatterbox-Multilingual is conditioned on a 6-10s reference clip per speaker, which is what keeps
the character's timbre. Lines marked keep_original are never synthesized: the original vocal stays
in the bed at full level, and everything else is ducked under the Hindi dub.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from common import (PipelineError, build_dub_batch_cmd, ensure_dirs, file_fingerprint,
                    fit_clip_cmd, log, mark_done, mix_cmd, mux_cmd, read_json, require_file,
                    run_cmd, write_json)

BATCH = 20


def _load_tts(model_id: str, device: str = "cuda"):
    try:
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise PipelineError("chatterbox unavailable: %s" % str(exc)[:140]) from exc
    try:
        model = ChatterboxMultilingualTTS.from_pretrained(device=device)
    except Exception:  # older signature
        model = ChatterboxMultilingualTTS.from_pretrained(model_id, device=device)
    return model


def _synthesize(model, text: str, language: str, ref: Optional[str], exaggeration: float,
                out_wav: Path) -> Path:
    import torchaudio  # type: ignore

    kwargs: Dict[str, Any] = {"language_id": language, "exaggeration": float(exaggeration)}
    if ref and Path(ref).is_file():
        kwargs["audio_prompt_path"] = str(ref)
    try:
        wav = model.generate(text, **kwargs)
    except TypeError:
        kwargs.pop("exaggeration", None)
        wav = model.generate(text, **kwargs)
    torchaudio.save(str(out_wav), wav.detach().cpu(), model.sr)
    return require_file(out_wav, "synthesized line")


def _silence(path: Path, seconds: float, sample_rate: int = 44100) -> Path:
    run_cmd(["ffmpeg", "-nostdin", "-y", "-v", "error", "-f", "lavfi", "-i",
             "anullsrc=r=%d:cl=stereo" % sample_rate, "-t", "%.3f" % max(0.1, seconds),
             "-ar", str(sample_rate), str(path)])
    return require_file(path, "silence bed")


def _assemble(tts_dir: Path, clips: Sequence[Tuple[Path, float]], total_seconds: float,
              sample_rate: int = 44100) -> Path:
    """Place every fitted clip at its original timestamp, batched to keep filtergraphs small."""
    current = _silence(Path(tts_dir) / "dub_base.wav", total_seconds, sample_rate)
    for batch_index in range(0, len(clips), BATCH):
        batch = clips[batch_index:batch_index + BATCH]
        inputs = [(path, int(round(offset * 1000))) for path, offset in batch]
        inputs.insert(0, (current, 0))
        target = Path(tts_dir) / ("dub_mix_%02d.wav" % (batch_index // BATCH))
        run_cmd(build_dub_batch_cmd(inputs, target, sample_rate))
        current = target
    return current


def synthesize_and_mix(workdir: Path, media: Path, lines: Dict[str, Any],
                       config: Dict[str, Any], force: bool = False) -> Dict[str, Any]:
    dirs = ensure_dirs(workdir)
    vocals = require_file(Path(dirs["stems"]) / "vocals.wav", "vocals stem")
    bed = require_file(Path(dirs["stems"]) / "no_vocals.wav", "bgm/sfx stem")
    tts_dir = Path(dirs["tts"])
    final_dir = Path(dirs["final"])
    out_mp4 = final_dir / (config.get("output_name") or "final_hi.mp4")

    entries: List[Dict[str, Any]] = list(lines.get("lines") or [])
    if not entries:
        raise PipelineError("stage 6 has no translated lines")

    refs = read_json(Path(workdir) / "asr" / "segments.json", {}).get("refs", {})
    target_lufs = float(config.get("target_lufs") or -16.0)
    duck_db = float(config.get("duck_db") or -18.0)
    atempo_lo = float(config.get("atempo_min") or 0.9)
    atempo_hi = float(config.get("atempo_max") or 1.25)

    if not force and (final_dir / "dub_track.wav").is_file() and out_mp4.is_file():
        log("reusing existing mix", "stage6")
        return {"output": str(out_mp4), "reused": True}

    model = None
    clips: List[Tuple[Path, float]] = []
    spoken = 0
    for entry in entries:
        if entry.get("keep_original"):
            continue
        text = (entry.get("hindi") or "").strip()
        if not text:
            continue
        slot = max(0.2, float(entry["end"]) - float(entry["start"]))
        raw = tts_dir / ("line_%04d_raw.wav" % int(entry["id"]))
        fitted = tts_dir / ("line_%04d.wav" % int(entry["id"]))
        if model is None:
            model = _load_tts(config.get("tts_model") or "ResembleAI/chatterbox")
        _synthesize(model, text, config.get("target_lang") or "hi",
                    refs.get(str(entry.get("speaker"))), float(entry.get("exaggeration") or 0.5),
                    raw)
        run_cmd(fit_clip_cmd(raw, fitted, slot, atempo_lo, atempo_hi))
        clips.append((require_file(fitted, "fitted line"), float(entry["start"])))
        spoken += 1

    if not clips:
        raise PipelineError("no line was synthesized (all segments marked keep_original?)")

    total_seconds = 0.0
    for entry in entries:
        total_seconds = max(total_seconds, float(entry["end"]))
    dub_track = _assemble(tts_dir, clips, total_seconds)
    dub_track_norm = Path(tts_dir) / "dub_track.wav"
    run_cmd(["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", str(dub_track), "-af",
             "loudnorm=I=%s:TP=-1.5:LRA=11" % target_lufs, "-ar", "44100", str(dub_track_norm)])
    require_file(dub_track_norm, "normalized dub track")

    mixed = final_dir / "mix.wav"
    run_cmd(mix_cmd(vocals, dub_track_norm, bed, mixed, duck_db))
    require_file(mixed, "final mix")

    run_cmd(mux_cmd(media, mixed, out_mp4))
    require_file(out_mp4, "final video")
    mark_done(workdir, "stage6", file_fingerprint([vocals, bed]),
              {"lines": spoken, "output_bytes": out_mp4.stat().st_size})
    log("final video: %s (%d lines dubbed)" % (out_mp4, spoken), "stage6")
    return {"output": str(out_mp4), "lines_dubbed": spoken,
            "kept_original": len(entries) - spoken, "reused": False}
