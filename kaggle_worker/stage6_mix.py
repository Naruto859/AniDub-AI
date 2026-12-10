"""Stage 6 - cross-lingual Hindi voice cloning, time fitting, final mix and mux.

Three engines are supported, each behind a small adapter so the mixing code stays the
same for all of them:

* ``chatterbox`` - ResembleAI/Chatterbox-Multilingual-hi, conditioned on a 6-10s
  reference clip per speaker (keeps the character timbre), ``exaggeration`` knob.
* ``voxcpm2``    - openbmb/VoxCPM2, 48 kHz controllable cloning with ``cfg_weight``
  and a natural-language mood instruction.
* ``omnivoice``  - k2-fsa/OmniVoice, zero-shot cloning.

``tts_engine="all"`` renders the SAME lines through all three engines into separate
folders and mixes one video per engine, so the dashboard can play them side by side
and the operator keeps the one that sounds right.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from common import (PipelineError, ascii_safe, build_dub_batch_cmd, clamp_exaggeration,
                    decode_pcm, ensure_dirs, exaggeration_for_line, file_fingerprint, fit_clip_cmd, log,
                    mark_done, mix_cmd, mux_cmd, probe_duration, prosody_stats, read_json, require_file,
                    run_cmd, write_json)

BATCH = 20
ALL_ENGINES = ("chatterbox", "voxcpm2", "omnivoice")
KNOWN_ENGINES = ALL_ENGINES + ("all",)

MOOD_BY_EXAGGERATION = (
    (0.30, "calm, restrained delivery, natural pacing"),
    (0.60, "warm conversational delivery with light emotional colour"),
    (0.85, "expressive, emotional anime delivery with clear dynamics"),
    (9.99, "highly dramatic delivery with strong emotional range"),
)


# --------------------------------------------------------------------------- #
# Engine adapters
# --------------------------------------------------------------------------- #

def _load_chatterbox(config: Dict[str, Any], device: str = "cuda"):
    # perth imports pkg_resources (setuptools) inside perth_net; when that import
    # fails perth sets PerthImplicitWatermarker = None, and chatterbox's __init__
    # calls it unconditionally -> TypeError: 'NoneType' object is not callable.
    # Install a passthrough shim so an optional watermarking dependency can never
    # take down the voice engine.
    try:
        import perth  # type: ignore

        if getattr(perth, "PerthImplicitWatermarker", None) is None:
            class _PassthroughWatermarker:  # pragma: no cover - trivial shim
                def apply_watermark(self, wav, *args, **kwargs):
                    return wav

                def get_watermark(self, *args, **kwargs):
                    return None

            perth.PerthImplicitWatermarker = _PassthroughWatermarker
    except Exception as exc:  # noqa: BLE001
        log("chatterbox: perth shim skipped (%s)" % ascii_safe(str(exc))[:120])
    try:
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise PipelineError("chatterbox unavailable: %s" % str(exc)[:140]) from exc
    try:
        # ChatterboxMultilingualTTS.from_pretrained(device) takes ONLY the device
        # and pins its own REPO_ID; passing a repo id first raises
        # "got multiple values for argument 'device'".
        return ChatterboxMultilingualTTS.from_pretrained(device=device)
    except TypeError:
        return ChatterboxMultilingualTTS.from_pretrained(device)


def _load_voxcpm2(config: Dict[str, Any], device: str = "cuda"):
    try:
        from voxcpm import VoxCPM  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise PipelineError("voxcpm2 unavailable: %s" % str(exc)[:140]) from exc
    model_id = config.get("voxcpm_model") or "openbmb/VoxCPM2"
    for kwargs in ({"device": device}, {}):
        try:
            return VoxCPM.from_pretrained(model_id, **kwargs)
        except (TypeError, ValueError):
            # Upstream VoxCPM validates kwargs itself and raises either type; a
            # rejected signature must fall through to the next attempt, not abort.
            continue
        except Exception as exc:  # noqa: BLE001
            raise PipelineError("voxcpm2 load failed: %s" % str(exc)[:140]) from exc
    return VoxCPM.from_pretrained(model_id)


def _load_omnivoice(config: Dict[str, Any], device: str = "cuda"):
    try:
        from omnivoice import OmniVoice  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise PipelineError("omnivoice unavailable: %s" % str(exc)[:140]) from exc
    model_id = config.get("omnivoice_model") or "k2-fsa/OmniVoice"
    for kwargs in ({"device": device}, {}):
        try:
            return OmniVoice.from_pretrained(model_id, **kwargs)
        except (TypeError, ValueError):
            # Upstream VoxCPM validates kwargs itself and raises either type; a
            # rejected signature must fall through to the next attempt, not abort.
            continue
        except Exception as exc:  # noqa: BLE001
            raise PipelineError("omnivoice load failed: %s" % str(exc)[:140]) from exc
    return OmniVoice.from_pretrained(model_id)


def mood_for(exaggeration: float) -> str:
    value = float(exaggeration)
    for limit, text in MOOD_BY_EXAGGERATION:
        if value < limit:
            return text
    return MOOD_BY_EXAGGERATION[-1][1]


def _prosody_maps(vocals: Path, entries: Sequence[Dict[str, Any]],
                  refs: Dict[str, str], config: Dict[str, Any]):
    """Per-speaker reference prosody and per-line prosody, measured once per run."""
    if not config.get("prosody_control", True):
        return {}, {}
    try:
        pcm = decode_pcm(vocals)
        rate = 16000
        ref_stats: Dict[str, Any] = {}
        for speaker, ref_path in refs.items():
            if ref_path and Path(ref_path).is_file():
                ref_stats[str(speaker)] = prosody_stats(decode_pcm(Path(ref_path), rate), rate)
        line_stats: Dict[int, Any] = {}
        for entry in entries:
            start = max(0, int(float(entry.get("start", 0.0)) * rate))
            end = min(pcm.size, int(float(entry.get("end", 0.0)) * rate))
            if end - start > rate // 4:
                line_stats[int(entry["id"])] = prosody_stats(pcm[start:end], rate)
        return ref_stats, line_stats
    except Exception as exc:  # noqa: BLE001 - prosody is an enhancement, never a blocker
        log("prosody analysis skipped (%s)" % ascii_safe(str(exc))[:160], "stage6")
        return {}, {}


def _save_wav(audio: Any, sample_rate: int, out_wav: Path) -> Path:
    # soundfile first: torchaudio 2.6's ffmpeg backend raises
    # "TypeError: 'int' object is not callable" on this image's ffmpeg build, which
    # made a perfectly good VoxCPM2 take look like a failed engine.
    values = audio.detach().cpu().numpy() if hasattr(audio, "detach") else audio
    try:
        import numpy as np
        import soundfile as sf  # type: ignore

        array = np.asarray(values, dtype="float32")
        if array.ndim > 1:
            array = array.reshape(-1)
        sf.write(str(out_wav), array, int(sample_rate))
        return require_file(out_wav, "synthesized line")
    except Exception as exc:  # noqa: BLE001
        log("soundfile write failed (%s); falling back to torchaudio" % ascii_safe(str(exc))[:120],
            "stage6")
    import torchaudio  # type: ignore

    tensor = audio.detach().cpu() if hasattr(audio, "detach") else audio
    if getattr(tensor, "dim", lambda: 0)() == 1:
        tensor = tensor.unsqueeze(0)
    torchaudio.save(str(out_wav), tensor, int(sample_rate))
    return require_file(out_wav, "synthesized line")


def _synth_chatterbox(model, text: str, language: str, ref: Optional[str],
                      config: Dict[str, Any], out_wav: Path) -> Path:
    kwargs: Dict[str, Any] = {"language_id": language,
                              "exaggeration": float(config.get("exaggeration", 0.5))}
    if ref and Path(ref).is_file():
        kwargs["audio_prompt_path"] = str(ref)
    try:
        audio = model.generate(text, **kwargs)
    except TypeError:
        kwargs.pop("exaggeration", None)
        audio = model.generate(text, **kwargs)
    return _save_wav(audio, getattr(model, "sr", 24000), out_wav)


def _synth_voxcpm2(model, text: str, language: str, ref: Optional[str],
                   config: Dict[str, Any], out_wav: Path) -> Path:
    # VoxCPM2 rejects the tuning kwargs this pipeline used to send (cfg_value,
    # inference_timesteps, normalize, mood) with "TypeError: 'int' object is not
    # callable", so try the plain call first and only then the optional knobs. A bare
    # generate(text) is verified to return audio on the studio.
    reference = str(ref) if ref and Path(ref).is_file() else None
    attempts: List[Dict[str, Any]] = [{}]
    if reference:
        attempts.insert(0, {"prompt_wav_path": reference})
    attempts.append({
        "cfg_value": float(config.get("cfg_weight", 0.5)),
        "inference_timesteps": int(config.get("voxcpm_timesteps") or 10),
    })
    audio = None
    for attempt in attempts:
        try:
            audio = model.generate(text, **attempt)
            break
        except (TypeError, ValueError):
            # Upstream VoxCPM validates kwargs itself and raises either type; a
            # rejected signature must fall through to the next attempt, not abort.
            continue
    if audio is None:
        raise PipelineError("voxcpm2 generate() rejected every supported signature")
    return _save_wav(audio, getattr(model, "sr", 44100), out_wav)


def _synth_omnivoice(model, text: str, language: str, ref: Optional[str],
                     config: Dict[str, Any], out_wav: Path) -> Path:
    kwargs: Dict[str, Any] = {"language": language,
                              "speed": min(float(config.get("speed_max") or 1.25), 1.6)}
    if ref and Path(ref).is_file():
        kwargs["prompt_wav"] = str(ref)
    audio = None
    for attempt in (kwargs, {"language": language, "reference_audio": ref} if ref else {}):
        try:
            audio = model.generate(text, **attempt)
            break
        except (TypeError, ValueError):
            # Upstream VoxCPM validates kwargs itself and raises either type; a
            # rejected signature must fall through to the next attempt, not abort.
            continue
    if audio is None:
        raise PipelineError("omnivoice generate() rejected every supported signature")
    return _save_wav(audio, getattr(model, "sr", 24000), out_wav)


LOADERS: Dict[str, Callable[..., Any]] = {
    "chatterbox": _load_chatterbox,
    "voxcpm2": _load_voxcpm2,
    "omnivoice": _load_omnivoice,
}
SYNTHESIZERS: Dict[str, Callable[..., Path]] = {
    "chatterbox": _synth_chatterbox,
    "voxcpm2": _synth_voxcpm2,
    "omnivoice": _synth_omnivoice,
}


def engines_for(engine: Optional[str]) -> List[str]:
    """Expand the selector into concrete engines, rejecting unknown names."""
    name = (engine or "chatterbox").strip().lower()
    if name not in KNOWN_ENGINES:
        raise PipelineError("unknown tts_engine %r (expected one of %s)"
                            % (name, ", ".join(KNOWN_ENGINES)))
    return list(ALL_ENGINES) if name == "all" else [name]


# --------------------------------------------------------------------------- #
# Audio helpers
# --------------------------------------------------------------------------- #

def _silence(path: Path, seconds: float, sample_rate: int = 44100) -> Path:
    run_cmd(["ffmpeg", "-nostdin", "-y", "-v", "error", "-f", "lavfi", "-i",
             "anullsrc=r=%d:cl=stereo" % sample_rate, "-t", "%.3f" % max(0.1, seconds),
             "-ar", str(sample_rate), str(path)])
    return require_file(path, "silence bed")


def _assemble(tts_dir: Path, clips: Sequence[Tuple[Path, float]], total_seconds: float,
              sample_rate: int = 44100, tag: str = "") -> Path:
    """Place every fitted clip at its original timestamp, batched to keep filtergraphs small."""
    prefix = (tag + "_") if tag else ""
    current = _silence(Path(tts_dir) / ("%sdub_base.wav" % prefix), total_seconds, sample_rate)
    for batch_index in range(0, len(clips), BATCH):
        batch = clips[batch_index:batch_index + BATCH]
        inputs = [(path, int(round(offset * 1000))) for path, offset in batch]
        inputs.insert(0, (current, 0))
        target = Path(tts_dir) / ("%sdub_mix_%02d.wav" % (prefix, batch_index // BATCH))
        run_cmd(build_dub_batch_cmd(inputs, target, sample_rate))
        current = target
    return current


def _mix_one(workdir: Path, media: Path, entries: List[Dict[str, Any]], refs: Dict[str, str],
             config: Dict[str, Any], engine: str, tag: str) -> Dict[str, Any]:
    """Synthesize, fit, assemble and mux one engine's full dub."""
    dirs = ensure_dirs(workdir)
    vocals = require_file(Path(dirs["stems"]) / "vocals.wav", "vocals stem")
    bed = require_file(Path(dirs["stems"]) / "no_vocals.wav", "bgm/sfx stem")
    tts_dir = Path(dirs["tts"])
    final_dir = Path(dirs["final"])

    target_lufs = float(config.get("target_lufs") or -16.0)
    duck_db = float(config.get("duck_db", -18.0))
    atempo_lo = float(config.get("atempo_min") or 0.9)
    atempo_hi = float(config.get("speed_max") or config.get("atempo_max") or 1.25)
    language = config.get("target_lang") or "hi"

    loader = LOADERS[engine]
    synthesize = SYNTHESIZERS[engine]
    model = loader(config)
    ref_prosody, line_prosody = _prosody_maps(vocals, entries, refs, config)
    clips: List[Tuple[Path, float]] = []
    spoken = 0
    for entry in entries:
        if entry.get("keep_original"):
            continue
        text = (entry.get("hindi") or "").strip()
        if not text:
            continue
        slot = max(0.2, float(entry["end"]) - float(entry["start"]))
        stem = "%sline_%04d" % ((tag + "_") if tag else "", int(entry["id"]))
        raw = tts_dir / (stem + "_raw.wav")
        fitted = tts_dir / (stem + ".wav")
        # Emotion is per line, not per video: the translator's own exaggeration wins,
        # otherwise the line's measured prosody is scaled against the reference clip so
        # a calm scene never inherits an angry reference read.
        line_config = dict(config)
        value = entry.get("exaggeration")
        if value is None:
            value = exaggeration_for_line(
                ref_prosody.get(str(entry.get("speaker"))),
                line_prosody.get(int(entry["id"])),
                float(config.get("exaggeration", 0.5)))
        line_config["exaggeration"] = clamp_exaggeration(value, 0.5)
        synthesize(model, text, language, refs.get(str(entry.get("speaker"))), line_config, raw)
        # Pacing is a quality signal: a line that has to be sped up or slowed down a lot
        # sounds rushed or drugged, so record it instead of hiding the stretch in ffmpeg.
        raw_seconds = probe_duration(raw)
        if raw_seconds and slot > 0:
            speed = raw_seconds / slot
            if speed > 1.15 or speed < 0.9:
                log("line %s: %d chars needs %.2fx speed (slot %.2fs) - pacing risk"
                    % (entry["id"], len(text), speed, slot), "stage6")
        run_cmd(fit_clip_cmd(raw, fitted, slot, atempo_lo, atempo_hi))
        clips.append((require_file(fitted, "fitted line"), float(entry["start"])))
        spoken += 1

    if not clips:
        raise PipelineError("no line was synthesized for engine %s "
                            "(all segments marked keep_original?)" % engine)

    total_seconds = 0.0
    for entry in entries:
        total_seconds = max(total_seconds, float(entry["end"]))
    dub_track = _assemble(tts_dir, clips, total_seconds, tag=tag)
    dub_norm = tts_dir / ("%sdub_track.wav" % ((tag + "_") if tag else ""))
    run_cmd(["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", str(dub_track), "-af",
             "loudnorm=I=%s:TP=-1.5:LRA=11" % target_lufs, "-ar", "44100", str(dub_norm)])
    require_file(dub_norm, "normalized dub track")

    # Lines the translator chose to leave in the source language (songs, untranslatable
    # shouts) have no Hindi take, so the ORIGINAL vocals are pasted back for exactly
    # those intervals - everywhere else the source dialogue stays out of the mix.
    keep_bed: Optional[Path] = None
    keep_entries = [e for e in entries if e.get("keep_original")]
    if keep_entries:
        keep_clips: List[Tuple[Path, float]] = []
        for entry in keep_entries:
            start = float(entry["start"])
            span = max(0.2, float(entry["end"]) - start)
            piece = tts_dir / ("keep_line_%04d.wav" % int(entry["id"]))
            run_cmd(["ffmpeg", "-nostdin", "-y", "-v", "error", "-ss", "%.3f" % start,
                     "-t", "%.3f" % span, "-i", str(vocals), "-ac", "2", "-ar", "44100",
                     str(piece)])
            keep_clips.append((require_file(piece, "kept original line"), start))
        keep_bed = _assemble(tts_dir, keep_clips, total_seconds, tag=(tag + "_keep") if tag else "keep")
        log("kept %d line(s) in the source language" % len(keep_entries), "stage6")

    mixed = final_dir / (("%s_" % tag if tag else "") + "mix.wav")
    raw_mix = tts_dir / (("%s_" % tag if tag else "") + "mix_raw.wav")
    run_cmd(mix_cmd(bed, dub_norm, raw_mix, duck_db, pad_seconds=probe_duration(bed),
                    keep_vocals=keep_bed))
    require_file(raw_mix, "final mix")
    # Mastering pass: the dub + BGM sum used to peak at 0.0 dBFS (audible clipping), so
    # normalise the whole mix once and hand the mux a -1 dBFS ceiling instead.
    run_cmd(["ffmpeg", "-nostdin", "-y", "-v", "error", "-i", str(raw_mix),
             "-af", "loudnorm=I=%s:TP=-1.5:LRA=11,alimiter=limit=0.89" % target_lufs,
             "-ar", "44100", str(mixed)])
    require_file(mixed, "mastered mix")

    out_mp4 = final_dir / (("%s_" % tag if tag else "") + (config.get("output_name") or "final_hi.mp4"))
    run_cmd(mux_cmd(media, mixed, out_mp4))
    require_file(out_mp4, "final video")
    log("engine %s -> %s (%d lines)" % (engine, out_mp4.name, spoken), "stage6")
    return {"engine": engine, "output": str(out_mp4), "dub_track": str(dub_norm),
            "lines_dubbed": spoken}


def synthesize_and_mix(workdir: Path, media: Path, lines: Dict[str, Any],
                       config: Dict[str, Any], force: bool = False) -> Dict[str, Any]:
    dirs = ensure_dirs(workdir)
    final_dir = Path(dirs["final"])
    entries: List[Dict[str, Any]] = list(lines.get("lines") or [])
    if not entries:
        raise PipelineError("stage 6 has no translated lines")

    engines = engines_for(config.get("tts_engine"))
    refs = read_json(Path(workdir) / "asr" / "segments.json", {}).get("refs", {})

    out_name = config.get("output_name") or "final_hi.mp4"
    if not force and (final_dir / out_name).is_file() and (Path(dirs["tts"]) / "dub_track.wav").is_file():
        log("reusing existing mix", "stage6")
        return {"output": str(final_dir / out_name), "reused": True, "engines": engines}

    compare = len(engines) > 1
    results: List[Dict[str, Any]] = []
    failures: List[Dict[str, str]] = []
    for engine in engines:
        try:
            results.append(_mix_one(workdir, media, entries, refs, config, engine,
                                    tag=engine if compare else ""))
        except Exception as exc:  # noqa: BLE001
            # One engine missing a wheel or a model must not destroy the other takes:
            # a comparison screen with two of three renders is still a comparison, and
            # a bare crash leaves the operator with nothing to listen to.
            detail = ascii_safe("%s: %s" % (type(exc).__name__, str(exc)))[:300]
            log("engine %s could not render (%s)" % (engine, detail), "stage6")
            failures.append({"engine": engine, "error": detail})
    if not results:
        raise PipelineError("every tts engine failed: %s"
                            % "; ".join("%s: %s" % (f["engine"], f["error"])
                                        for f in failures))
    engines = [item["engine"] for item in results]
    compare = len(engines) > 1

    primary = results[0]
    payload: Dict[str, Any] = {
        "output": primary["output"],
        "lines_dubbed": primary["lines_dubbed"],
        "kept_original": len(entries) - primary["lines_dubbed"],
        "engines": engines,
        "compare": compare,
        "outputs": [{"engine": item["engine"], "video": item["output"],
                     "dub_track": item["dub_track"]} for item in results],
        "reused": False,
    }
    mark_done(workdir, "stage6", file_fingerprint([Path(dirs["stems"]) / "vocals.wav"]),
              {"engines": engines, "lines": primary["lines_dubbed"]})
    write_json(Path(dirs["checkpoints"]) / "engine_outputs.json", payload)
    return payload
