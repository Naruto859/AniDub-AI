"""Stage 3 - separate simultaneous speakers, only inside flagged overlap windows.

Running separation on the whole episode would cost the entire session; anime overlap is a small
fraction of runtime, so this stage cuts each flagged window and separates it individually.
Primary model: MossFormer2 (speechbrain). Fallback: any speechbrain separation model that loads.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from common import (PipelineError, ensure_dirs, file_fingerprint, log, mark_done, read_json,
                    require_file, run_cmd, write_json)

CANDIDATE_MODELS = (
    "speechbrain/mossformer2-wsj02mix",
    "speechbrain/sepformer-whamr16k",
    "speechbrain/resepformer-wsj02mix",
)


def _cut(src: Path, dst: Path, start: float, end: float) -> Path:
    span = max(0.2, float(end) - float(start))
    run_cmd(["ffmpeg", "-nostdin", "-y", "-v", "error", "-ss", "%.3f" % start,
             "-t", "%.3f" % span, "-i", str(src), "-ac", "1", "-ar", "16000", str(dst)])
    return require_file(dst, "overlap window")


def _load_separator():
    """Load the first separation model that works. Cached across windows."""
    try:
        from speechbrain.inference.separation import SepformerSeparation as Separator  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise PipelineError("speechbrain separation unavailable: %s" % str(exc)[:120]) from exc

    last_error = ""
    for model_id in CANDIDATE_MODELS:
        try:
            model = Separator.from_hparams(source=model_id, savedir="/kaggle/working/models/%s"
                                           % model_id.split("/")[-1])
            log("overlap separator: %s" % model_id, "stage3")
            return model
        except Exception as exc:  # noqa: BLE001
            last_error = str(exc)[:160]
            log("separator %s failed: %s" % (model_id, last_error), "stage3")
    raise PipelineError("no overlap separation model could be loaded: %s" % last_error)


def separate_overlaps(workdir: Path, vocals: Path, diarization: Dict[str, Any],
                      force: bool = False) -> Dict[str, Any]:
    dirs = ensure_dirs(workdir)
    out_json = Path(dirs["overlap"]) / "overlap_tracks.json"
    require_file(vocals, "vocals stem")

    overlaps: Sequence[Dict[str, Any]] = diarization.get("overlaps") or []
    if not force and out_json.is_file():
        cached = read_json(out_json, {})
        if cached.get("windows") is not None:
            log("reusing overlap separation (%d windows)" % len(cached["windows"]), "stage3")
            return cached

    if not overlaps:
        payload = {"windows": [], "skipped": True, "engine": "none"}
        write_json(out_json, payload)
        mark_done(workdir, "stage3", file_fingerprint([vocals]), {"windows": 0})
        log("no overlap windows flagged, nothing to separate", "stage3")
        return payload

    model = _load_separator()
    import soundfile as sf  # type: ignore

    windows: List[Dict[str, Any]] = []
    for index, window in enumerate(overlaps):
        raw = Path(dirs["overlap"]) / ("window_%03d.wav" % index)
        _cut(vocals, raw, float(window["start"]), float(window["end"]))
        try:
            estimate = model.separate_file(path=str(raw))
            tracks = []
            count = int(estimate.shape[-1]) if hasattr(estimate, "shape") else 1
            for speaker_index in range(min(2, max(1, count))):
                track_path = Path(dirs["overlap"]) / ("window_%03d_spk%d.wav" % (index, speaker_index))
                data = estimate[:, :, speaker_index].detach().cpu().numpy().squeeze()
                sf.write(str(track_path), data, 16000)
                tracks.append(str(track_path))
            windows.append({"index": index, "start": window["start"], "end": window["end"],
                            "speakers": window.get("speakers", []), "tracks": tracks})
        except Exception as exc:  # noqa: BLE001 - single window failure must not kill the job
            log("window %d separation failed: %s" % (index, str(exc)[:120]), "stage3")
            windows.append({"index": index, "start": window["start"], "end": window["end"],
                            "speakers": window.get("speakers", []), "tracks": [],
                            "error": str(exc)[:200]})

    payload = {"windows": windows, "engine": "speechbrain-separation",
               "separated": sum(1 for w in windows if w.get("tracks"))}
    write_json(out_json, payload)
    mark_done(workdir, "stage3", file_fingerprint([vocals]),
              {"windows": len(windows), "separated": payload["separated"]})
    log("overlap separation: %d/%d windows separated"
        % (payload["separated"], len(windows)), "stage3")
    return payload
