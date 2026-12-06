"""Stage 2 - multi-speaker diarization with explicit overlap flags.

Primary engine: NVIDIA NeMo Sortformer (streaming, no separate VAD needed).
Fallback: pyannote/speaker-diarization-3.1 when NeMo is unavailable.
Overlap detection itself is pure logic in common.find_overlaps() so it is testable here on a
CPU-only machine.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from common import (PipelineError, ensure_dirs, file_fingerprint, find_overlaps, log, mark_done,
                    read_json, require_file, write_json)


def _nemo_turns(vocals: Path) -> Optional[List[Dict[str, Any]]]:
    try:
        from nemo.collections.asr.models import SortformerEncLabelModel  # type: ignore
    except Exception:  # noqa: BLE001 - any import problem means "not available"
        return None
    try:
        model = SortformerEncLabelModel.from_pretrained("nvidia/diar_sortformer_4spk-v1")
        model.eval()
        labels = model.diarize(audio=[str(vocals)], batch_size=1)
        turns: List[Dict[str, Any]] = []
        for item in labels[0]:
            start, end, speaker = item.split()
            turns.append({"start": float(start), "end": float(end), "speaker": "SPEAKER_%02d" % int(speaker)})
        return turns or None
    except Exception as exc:  # noqa: BLE001
        log("Sortformer failed (%s), falling back" % str(exc)[:120], "stage2")
        return None


def _pyannote_turns(vocals: Path, token: str = "") -> Optional[List[Dict[str, Any]]]:
    try:
        from pyannote.audio import Pipeline  # type: ignore
    except Exception:  # noqa: BLE001
        return None
    try:
        pipeline = Pipeline.from_pretrained("pyannote/speaker-diarization-3.1",
                                            use_auth_token=token or None)
        annotation = pipeline(str(vocals))
        mapping: Dict[str, str] = {}
        turns: List[Dict[str, Any]] = []
        for turn, _, label in annotation.itertracks(yield_label=True):
            if label not in mapping:
                mapping[label] = "SPEAKER_%02d" % len(mapping)
            turns.append({"start": round(float(turn.start), 3), "end": round(float(turn.end), 3),
                          "speaker": mapping[label]})
        return turns or None
    except Exception as exc:  # noqa: BLE001
        log("pyannote failed (%s)" % str(exc)[:120], "stage2")
        return None


def diarize(workdir: Path, vocals: Path, token: str = "", force: bool = False) -> Dict[str, Any]:
    dirs = ensure_dirs(workdir)
    out_path = Path(dirs["diar"]) / "diarization.json"
    require_file(vocals, "vocals stem")

    if not force and out_path.is_file():
        cached = read_json(out_path, {})
        if cached.get("turns"):
            log("reusing diarization (%d turns)" % len(cached["turns"]), "stage2")
            return cached

    turns = _nemo_turns(vocals) or _pyannote_turns(vocals, token)
    if not turns:
        raise PipelineError("no diarization engine available (needs NeMo Sortformer or pyannote)")

    overlaps = find_overlaps(turns)
    speakers = sorted({str(t["speaker"]) for t in turns})
    payload = {
        "engine": "nemo-sortformer" if _nemo_available() else "pyannote",
        "turns": turns,
        "overlaps": overlaps,
        "speakers": speakers,
        "turn_count": len(turns),
        "overlap_count": len(overlaps),
    }
    write_json(out_path, payload)
    mark_done(workdir, "stage2", file_fingerprint([vocals]),
              {"turns": len(turns), "overlaps": len(overlaps), "speakers": len(speakers)})
    log("diarization: %d turns, %d speakers, %d overlap windows"
        % (len(turns), len(speakers), len(overlaps)), "stage2")
    return payload


def _nemo_available() -> bool:
    try:
        import nemo  # type: ignore  # noqa: F401
    except Exception:  # noqa: BLE001
        return False
    return True
