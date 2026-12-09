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

from common import (PipelineError, ascii_safe, build_dub_batch_cmd, ensure_dirs, file_fingerprint,
                    fit_clip_cmd, log, mark_done, mix_cmd, mux_cmd, read_json, require_file,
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
        log("chatterbox: perth shim skipped (%s)" % ascii_safe(str(exc), 120))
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
        except TypeError:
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
        except TypeError:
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


def _save_wav(audio: Any, sample_rate: int, out_wav: Path) -> Path:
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
    kwargs: Dict[str, Any] = {
        "cfg_value": float(config.get("cfg_weight", 0.5)),
        "inference_timesteps": int(config.get("voxcpm_timesteps") or 10),
        "normalize": True,
        "prompt_wav_path": str(ref) if ref and Path(ref).is_file() else None,
        "prompt_text": config.get("prompt_text") or None,
        "mood": mood_for(config.get("exaggeration", 0.5)),
    }
    kwargs = {k: v for k, v in kwargs.items() if v is not None}
    audio = None
    for attempt in (kwargs, {k: v for k, v in kwargs.items() if k != "mood"}):
        try:
            audio = model.generate(text, **attempt)
            break
        except TypeError:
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
        except TypeError:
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
        synthesize(model, text, language, refs.get(str(entry.get("speaker"))), config, raw)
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

    mixed = final_dir / (("%s_" % tag if tag else "") + "mix.wav")
    run_cmd(mix_cmd(vocals, dub_norm, bed, mixed, duck_db))
    require_file(mixed, "final mix")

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
