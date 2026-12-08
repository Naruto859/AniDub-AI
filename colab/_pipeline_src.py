"""AniDub-AI standalone pipeline for Google Colab (ASCII only).

Six stages, executed in order, all on the free Colab T4:
    1. Demucs vocal / music separation
    2. Speaker diarization (pyannote when a HF token is available)
    3. Overlap detection and split
    4. Speech recognition with word timestamps (faster-whisper)
    5. Hindi translation (OpenAI-compatible or Anthropic wire shape)
    6. Chatterbox Hindi voice clone, time fit, remix with original music and SFX

The caller only needs to pass a dict; every stage is resumable because each one
checks whether its own artefact already exists under workdir.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
import urllib.error
import urllib.request
from pathlib import Path

LOG_LINES = []


def log(msg):
    """Append one ASCII line to the live log buffer and echo it."""
    text = re.sub(r"[^\x00-\x7F]+", " ", str(msg))
    line = "[%s] %s" % (time.strftime("%H:%M:%S"), text)
    LOG_LINES.append(line)
    print(line, flush=True)


def drain_log():
    """Return everything logged so far and clear the buffer."""
    if not LOG_LINES:
        return ""
    out = "\n".join(LOG_LINES)
    LOG_LINES.clear()
    return out


def run_cmd(cmd, tag, timeout=7200):
    """Run a command, stream nothing, raise with a trimmed stderr on failure."""
    log("%s: %s" % (tag, " ".join(str(c) for c in cmd[:6])))
    proc = subprocess.run([str(c) for c in cmd], capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-6:]
        raise RuntimeError("%s failed (exit %d): %s" % (tag, proc.returncode, " | ".join(tail)))
    return proc


def ffprobe_duration(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "default=nw=1:nk=1", str(path)],
                         capture_output=True, text=True).stdout.strip()
    try:
        return float(out)
    except ValueError:
        return 0.0


def fetch_source(video_path, video_url, workdir):
    """Return a local mp4 path: upload wins, otherwise download the URL with yt-dlp."""
    workdir = Path(workdir)
    if video_path:
        src = Path(video_path)
        if not src.is_file():
            raise RuntimeError("uploaded file not found: %s" % src)
        return src
    if not video_url:
        raise RuntimeError("provide a video upload or a URL")
    out_tpl = str(workdir / "source.%(ext)s")
    run_cmd(["yt-dlp", "-q", "--no-warnings", "-f", "bv*[height<=1080]+ba/b",
             "--merge-output-format", "mp4", "-o", out_tpl, video_url], "source download")
    hits = sorted(workdir.glob("source.*"))
    if not hits:
        raise RuntimeError("download produced no file")
    return hits[0]


def stage1_separate(src, workdir):
    """Demucs two-stem separation -> vocals.wav and no_vocals.wav."""
    workdir = Path(workdir)
    out_dir = workdir / "stems"
    vocals = out_dir / "vocals.wav"
    bed = out_dir / "no_vocals.wav"
    if vocals.is_file() and bed.is_file():
        log("stage 1 already done, reusing stems")
        return vocals, bed
    out_dir.mkdir(parents=True, exist_ok=True)
    run_cmd([sys.executable, "-m", "demucs.separate", "-n", "htdemucs", "--two-stems", "vocals",
             "-o", str(workdir / "demucs"), str(src)], "demucs", timeout=5400)
    found = list((workdir / "demucs").rglob("vocals.wav"))
    if not found:
        raise RuntimeError("demucs produced no vocals stem")
    shutil.copy(found[0], vocals)
    shutil.copy(found[0].with_name("no_vocals.wav"), bed)
    log("stage 1 done: vocals %.1fs" % ffprobe_duration(vocals))
    return vocals, bed


def stage2_diarize(vocals, workdir, hf_token):
    """Speaker turns from pyannote. Degrades to a single speaker when unavailable."""
    workdir = Path(workdir)
    out = workdir / "diarization.json"
    if out.is_file():
        log("stage 2 already done, reusing turns")
        return json.loads(out.read_text())
    turns = []
    if hf_token:
        try:
            from pyannote.audio import Pipeline
            pipe = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1",
                                            use_auth_token=hf_token)
            import torch
            if torch.cuda.is_available():
                pipe.to(torch.device("cuda"))
            raw = pipe(str(vocals))
            for turn, _, label in raw.itertracks(yield_label=True):
                turns.append({"start": round(float(turn.start), 3),
                              "end": round(float(turn.end), 3), "speaker": str(label)})
            log("stage 2 done: %d turns, %d speakers" % (len(turns),
                                                         len({t["speaker"] for t in turns})))
        except Exception as exc:
            log("stage 2 diarization unavailable (%s), single speaker fallback" % str(exc)[:120])
    if not turns:
        turns = [{"start": 0.0, "end": round(ffprobe_duration(vocals), 3), "speaker": "SPEAKER_00"}]
        log("stage 2 fallback: one speaker span")
    out.write_text(json.dumps(turns, indent=1))
    return turns


def stage3_overlap(turns, workdir):
    """Flag speech windows where two speakers overlap."""
    out = Path(workdir) / "overlaps.json"
    if out.is_file():
        log("stage 3 already done, reusing overlaps")
        return json.loads(out.read_text())
    overlaps = []
    for i, a in enumerate(turns):
        for b in turns[i + 1:]:
            lo, hi = max(a["start"], b["start"]), min(a["end"], b["end"])
            if hi - lo > 0.25 and a["speaker"] != b["speaker"]:
                overlaps.append({"start": round(lo, 3), "end": round(hi, 3),
                                 "a": a["speaker"], "b": b["speaker"]})
    overlaps.sort(key=lambda x: x["start"])
    out.write_text(json.dumps(overlaps, indent=1))
    log("stage 3 done: %d overlap windows" % len(overlaps))
    return overlaps


def stage4_asr(vocals, workdir, language, max_segments):
    """Word-level transcription with faster-whisper; segments carry speaker ids."""
    out = Path(workdir) / "asr.json"
    if out.is_file():
        log("stage 4 already done, reusing transcript")
        return json.loads(out.read_text())
    from faster_whisper import WhisperModel
    model = WhisperModel("large-v3", device="cuda", compute_type="float16")
    lang = None if language in ("", "auto") else language
    segments, info = model.transcribe(str(vocals), language=lang, vad_filter=True,
                                      word_timestamps=True, beam_size=5)
    rows = []
    for seg in segments:
        text = (seg.text or "").strip()
        if not text:
            continue
        rows.append({"start": round(float(seg.start), 3), "end": round(float(seg.end), 3),
                     "text": text,
                     "words": [{"w": w.word, "s": round(float(w.start), 3),
                                "e": round(float(w.end), 3)} for w in (seg.words or [])]})
        if max_segments and len(rows) >= max_segments:
            break
    data = {"language": info.language, "duration": round(float(info.duration), 3), "segments": rows}
    out.write_text(json.dumps(data, indent=1))
    log("stage 4 done: %d segments, language %s" % (len(rows), info.language))
    return data


def assign_speakers(asr, turns):
    """Nearest diarization turn wins; keeps a stable speaker per segment."""
    for seg in asr["segments"]:
        best, best_gap = None, 1e9
        mid = (seg["start"] + seg["end"]) / 2.0
        for t in turns:
            gap = abs(((t["start"] + t["end"]) / 2.0) - mid)
            if gap < best_gap:
                best, best_gap = t["speaker"], gap
        seg["speaker"] = best or "SPEAKER_00"
    return asr


def build_prompt(segments):
    lines = []
    for seg in segments:
        lines.append("[%d] %s" % (seg["idx"], seg["text"]))
    return "\n".join(lines)


def translate(segments, base_url, api_key, model, mode):
    """Translate subtitle lines to natural Hindi, keeping indices stable."""
    system = ("You are a professional anime dubbing translator. Translate every numbered line into"
              " natural spoken Hindi (Devanagari). Keep names, places, honorifics and sound effects"
              " as they are. Do not merge, split, drop or reorder lines. Answer with JSON only:"
              ' {"lines":[{"idx":0,"hi":"..."}]}')
    body_lines = build_prompt(segments)
    if mode == "claude":
        url = base_url.rstrip("/") + "/v1/messages"
        payload = {"model": model, "max_tokens": 8000, "system": system,
                   "messages": [{"role": "user", "content": body_lines}]}
        headers = {"content-type": "application/json", "x-api-key": api_key,
                   "anthropic-version": "2023-06-01"}
    else:
        url = base_url.rstrip("/") + "/v1/chat/completions"
        payload = {"model": model, "max_tokens": 8000, "temperature": 0.3,
                   "messages": [{"role": "system", "content": system},
                                {"role": "user", "content": body_lines}]}
        headers = {"content-type": "application/json", "authorization": "Bearer " + api_key}
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers)
    raw = urllib.request.urlopen(req, timeout=300).read().decode()
    outer = json.loads(raw)
    if mode == "claude":
        text = "".join(part.get("text", "") for part in outer["content"])
    else:
        text = outer["choices"][0]["message"]["content"]
    match = re.search(r"\{.*\}", text, re.S)
    if not match:
        raise RuntimeError("translator returned no JSON")
    parsed = json.loads(match.group(0))
    table = {int(row["idx"]): row["hi"] for row in parsed.get("lines", [])}
    missing = [s["idx"] for s in segments if s["idx"] not in table]
    if missing:
        log("translator missed %d lines, keeping source text" % len(missing))
    for seg in segments:
        seg["hi"] = table.get(seg["idx"], seg["text"])
    return segments


def stage5_translate(asr, workdir, llm):
    """Chunked translation with a strict index map."""
    out = Path(workdir) / "translated.json"
    if out.is_file():
        log("stage 5 already done, reusing translation")
        return json.loads(out.read_text())
    segs = []
    for i, seg in enumerate(asr["segments"]):
        segs.append({"idx": i, "start": seg["start"], "end": seg["end"],
                     "speaker": seg.get("speaker", "SPEAKER_00"), "text": seg["text"]})
    done = []
    for i in range(0, len(segs), 12):
        chunk = segs[i:i + 12]
        done.extend(translate(chunk, llm["base_url"], llm["api_key"], llm["model"], llm["mode"]))
        log("stage 5 translated %d/%d lines" % (min(i + 12, len(segs)), len(segs)))
    out.write_text(json.dumps(done, indent=1, ensure_ascii=False))
    return done


def pick_reference(vocals, speaker, turns, workdir):
    """Cut a 7s clean reference clip for one speaker from the isolated vocals."""
    ref = Path(workdir) / ("ref_%s.wav" % speaker)
    if ref.is_file():
        return ref
    spans = [t for t in turns if t["speaker"] == speaker]
    if not spans:
        spans = turns
    for span in sorted(spans, key=lambda t: -(t["end"] - t["start"])):
        length = float(span["end"]) - float(span["start"])
        if length >= 4.0:
            take = min(7.0, length)
            subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", str(span["start"]),
                            "-t", str(take), "-i", str(vocals), "-ar", "24000", "-ac", "1",
                            str(ref)], check=True)
            log("reference clip for %s: %.1fs" % (speaker, take))
            return ref
    return None


def stage6_tts_mix(lines, vocals, bed, turns, workdir, tts_cfg):
    """Chatterbox Hindi per line, tempo fit to the original slot, then remix."""
    import torch
    workdir = Path(workdir)
    dub_dir = workdir / "dub"
    dub_dir.mkdir(parents=True, exist_ok=True)
    from chatterbox.mtl_tts import ChatterboxMultilingualTTS
    model = ChatterboxMultilingualTTS.from_pretrained(device="cuda")
    refs = {}
    pieces = []
    for seg in lines:
        speaker = seg["speaker"]
        if speaker not in refs:
            refs[speaker] = pick_reference(vocals, speaker, turns, workdir)
        out_wav = dub_dir / ("%04d.wav" % seg["idx"])
        if not out_wav.is_file():
            kwargs = {"language_id": "hi", "exaggeration": float(tts_cfg["exaggeration"]),
                      "cfg_weight": float(tts_cfg["cfg_weight"])}
            if refs[speaker]:
                kwargs["audio_prompt_path"] = str(refs[speaker])
            wav = model.generate(seg["hi"], **kwargs)
            import torchaudio
            torchaudio.save(str(out_wav), wav.detach().cpu(), model.sr)
        slot = max(0.6, float(seg["end"]) - float(seg["start"]))
        got = ffprobe_duration(out_wav) or slot
        speed = max(0.75, min(1.6, got / slot))
        pieces.append({"idx": seg["idx"], "start": float(seg["start"]), "end": float(seg["end"]),
                       "wav": str(out_wav), "speed": round(speed, 3)})
    log("stage 6 synthesized %d lines" % len(pieces))

    fitted = workdir / "fitted"
    fitted.mkdir(exist_ok=True)
    for piece in pieces:
        target = fitted / ("%04d.wav" % piece["idx"])
        run_cmd(["ffmpeg", "-y", "-v", "error", "-i", piece["wav"],
                 "-filter:a", "atempo=%.3f,aresample=48000" % piece["speed"],
                 "-ac", "1", str(target)], "time fit")
        piece["fitted"] = str(target)

    dub_track = workdir / "dub_track.wav"
    inputs = []
    filters = []
    for i, piece in enumerate(pieces):
        inputs.extend(["-i", piece["fitted"]])
        delay = int(float(piece["start"]) * 1000)
        filters.append("[%d:a]adelay=%d|%d[d%d]" % (i + 1, delay, delay, i))
    mix_inputs = "".join("[d%d]" % i for i in range(len(pieces)))
    filters.append("%samix=inputs=%d:duration=longest:dropout_transition=0[out]"
                   % (mix_inputs, len(pieces)))
    run_cmd(["ffmpeg", "-y", "-v", "error"] + inputs +
            ["-filter_complex", ";".join(filters), "-map", "[out]", "-ar", "48000", str(dub_track)],
            "dub track")

    final = workdir / "final_hindi.mp4"
    run_cmd(["ffmpeg", "-y", "-v", "error", "-i", str(workdir / "source.mp4"),
             "-i", str(dub_track), "-i", str(bed),
             "-filter_complex",
             "[1:a]loudnorm=I=-16:TP=-1.5:LRA=11[dub];"
             "[2:a]volume=0.7[bed];"
             "[dub][bed]amix=inputs=2:duration=first:dropout_transition=0[aout]",
             "-map", "0:v", "-map", "[aout]", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
             "-shortest", str(final)], "final mix")
    log("stage 6 done: %s (%.1fs)" % (final.name, ffprobe_duration(final)))
    return final


def write_subtitles(lines, workdir):
    """Emit JSON and SRT next to the video."""
    workdir = Path(workdir)
    js = workdir / "hindi_lines.json"
    js.write_text(json.dumps(lines, indent=1, ensure_ascii=False))
    srt = workdir / "hindi.srt"

    def stamp(value):
        hours, rest = divmod(max(0.0, float(value)), 3600)
        minutes, seconds = divmod(rest, 60)
        return "%02d:%02d:%06.3f" % (hours, minutes, seconds)

    rows = []
    for i, seg in enumerate(lines, 1):
        rows.append("%d\n%s --> %s\n%s\n" % (i, stamp(seg["start"]).replace(".", ","),
                                             stamp(seg["end"]).replace(".", ","), seg["hi"]))
    srt.write_text("\n".join(rows))
    return js, srt


def run_pipeline(video_path, video_url, source_language, max_segments, exaggeration,
                 cfg_weight, llm, hf_token, workdir):
    """Execute all six stages and return a dict of deliverables."""
    started = time.time()
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    src = fetch_source(video_path, video_url, workdir)
    stable = workdir / "source.mp4"
    if src.resolve() != stable.resolve():
        shutil.copy(src, stable)
    log("stage 0/6 input ready: %s (%.1fs)" % (stable.name, ffprobe_duration(stable)))
    vocals, bed = stage1_separate(stable, workdir)
    turns = stage2_diarize(vocals, workdir, hf_token)
    overlaps = stage3_overlap(turns, workdir)
    asr = stage4_asr(vocals, workdir, source_language, max_segments)
    if not asr["segments"]:
        raise RuntimeError("no speech found in the source audio")
    asr = assign_speakers(asr, turns)
    lines = stage5_translate(asr, workdir, llm)
    final = stage6_tts_mix(lines, vocals, bed, turns, workdir,
                          {"exaggeration": exaggeration, "cfg_weight": cfg_weight})
    docs = write_subtitles(lines, workdir)
    log("all stages finished in %.1fs" % (time.time() - started))
    return {"video": str(final), "json": str(docs[0]), "srt": str(docs[1]),
            "speakers": len({t["speaker"] for t in turns}), "lines": len(lines),
            "overlaps": len(overlaps), "elapsed": round(time.time() - started, 1)}


def safe_run(fn, *args, **kwargs):
    """Run a callable and return (result, error_text) with a full traceback."""
    try:
        return fn(*args, **kwargs), ""
    except Exception:
        return None, traceback.format_exc()
