"""Stage 2 - multi-speaker diarization with explicit overlap flags.

Primary engine: NVIDIA NeMo Sortformer (streaming, no separate VAD needed).
Fallback: pyannote/speaker-diarization-3.1 when NeMo is unavailable.
Overlap detection itself is pure logic in common.find_overlaps() so it is testable here on a
CPU-only machine.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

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


def _vad_windows(samples, sample_rate: int, min_seg: float = 0.6, max_seg: float = 10.0,
                 frame_s: float = 0.03, rel_db: float = -30.0,
                 bridge_s: float = 0.25) -> List[Dict[str, float]]:
    """Frame-energy VAD -> contiguous speech windows.

    Pure numpy so it is unit-testable off-device. Relative threshold (peak - rel_db) keeps it
    usable on clips whose level was never normalised, which is the normal case for job input.
    """
    import numpy as np

    frame = max(1, int(sample_rate * frame_s))
    count = len(samples) // frame
    if count <= 0:
        return []
    energy = np.abs(np.asarray(samples[: count * frame]).reshape(count, frame)).mean(axis=1)
    peak = float(energy.max())
    if peak <= 0:
        return []
    active = energy >= peak * (10 ** (rel_db / 20.0))

    bridge = max(1, int(round(bridge_s / frame_s)))
    runs: List[List[int]] = []
    start = None
    for index, flag in enumerate(active):
        if flag and start is None:
            start = index
        elif not flag and start is not None:
            runs.append([start, index])
            start = None
    if start is not None:
        runs.append([start, count])

    # bridge short silences so a single sentence is not chopped into pieces
    merged: List[List[int]] = []
    for run in runs:
        if merged and run[0] - merged[-1][1] <= bridge:
            merged[-1][1] = run[1]
        else:
            merged.append(list(run))

    windows: List[Dict[str, float]] = []
    for begin, end in merged:
        length = (end - begin) * frame_s
        if length < min_seg:
            continue
        # split over-long runs into max_seg chunks so each embedding sees one local voice
        cursor = begin
        while cursor < end:
            stop = min(end, cursor + int(round(max_seg / frame_s)))
            if (stop - cursor) * frame_s >= min_seg:
                windows.append({"start": round(cursor * frame_s, 3),
                                "end": round(stop * frame_s, 3)})
            cursor = stop
    return windows


def _cluster_speakers(vectors, max_speakers: int = 4, distance_threshold: float = 0.55):
    """Agglomerative cosine clustering of speaker embeddings -> integer labels."""
    import numpy as np

    matrix = np.asarray(vectors, dtype="float64")
    if matrix.ndim != 2 or len(matrix) == 0:
        return []
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    matrix = matrix / np.clip(norms, 1e-9, None)
    if len(matrix) == 1:
        return [0]
    try:
        from sklearn.cluster import AgglomerativeClustering  # type: ignore

        model = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average",
                                        distance_threshold=distance_threshold)
        return [int(label) for label in model.fit_predict(matrix)]
    except Exception as exc:  # noqa: BLE001 - sklearn missing/stacked badly: fall back to k-means
        log("sklearn clustering unavailable (%s), using numpy k-means" % str(exc)[:80], "stage2")
        return _kmeans_labels(matrix, max_speakers=max_speakers)


def _kmeans_labels(matrix, max_speakers: int = 4, iterations: int = 25):
    """Deterministic 2-means in cosine space, used only when sklearn is unavailable."""
    import numpy as np

    k = min(max_speakers, 2, len(matrix))
    if k < 2:
        return [0] * len(matrix)
    anchors = np.empty((k, matrix.shape[1]), dtype=matrix.dtype)
    anchors[0] = matrix[0]
    distances = 1.0 - matrix @ anchors[0]
    anchors[1] = matrix[int(np.argmax(distances))]
    labels = np.zeros(len(matrix), dtype=int)
    for _ in range(iterations):
        similarities = matrix @ anchors.T
        new_labels = np.argmax(similarities, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for index in range(k):
            members = matrix[labels == index]
            if len(members):
                anchors[index] = members.mean(axis=0)
    return [int(label) for label in labels]


def _speechbrain_turns(vocals: Path) -> Optional[List[Dict[str, Any]]]:
    """Token-free last resort: ECAPA embeddings over VAD windows + cosine clustering.

    Needs neither a Hugging Face token nor NeMo, so a queued job can never die because
    `pyannote/speaker-diarization-3.1` is gated. Single-speaker input legitimately returns one
    speaker here - that is a valid answer, not a failure.
    """
    try:
        import numpy as np  # type: ignore  # noqa: F401
        import soundfile as sf
        import torch
        from speechbrain.inference.speaker import EncoderClassifier
    except Exception as exc:  # noqa: BLE001
        log("speechbrain diarizer unavailable (%s)" % str(exc)[:120], "stage2")
        return None

    try:
        data, sample_rate = sf.read(str(vocals), dtype="float32", always_2d=True)
        mono = data.mean(axis=1)
        if sample_rate != 16000:
            import torchaudio.functional as taf

            mono = taf.resample(torch.from_numpy(mono), sample_rate, 16000).numpy()
        windows = _vad_windows(mono, 16000)
        if not windows:
            log("VAD found no speech windows", "stage2")
            return None

        device = "cuda" if torch.cuda.is_available() else "cpu"
        encoder = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb",
                                                savedir="/kaggle/working/anidub/models/ecapa",
                                                run_opts={"device": device})
        vectors = []
        for window in windows:
            begin = int(window["start"] * 16000)
            end = int(window["end"] * 16000)
            clip = torch.from_numpy(mono[begin:end]).unsqueeze(0).to(device)
            with torch.no_grad():
                vectors.append(encoder.encode_batch(clip).squeeze().detach().cpu().numpy())

        labels = _cluster_speakers(vectors)
        turns = [{"start": window["start"], "end": window["end"],
                  "speaker": "SPEAKER_%02d" % label}
                 for window, label in zip(windows, labels)]
        log("speechbrain fallback produced %d turns across %d speakers"
            % (len(turns), len({t['speaker'] for t in turns})), "stage2")
        return turns or None
    except Exception as exc:  # noqa: BLE001
        log("speechbrain diarizer failed (%s)" % str(exc)[:160], "stage2")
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

    engines = (
        ("nemo-sortformer", lambda: _nemo_turns(vocals)),
        ("pyannote", lambda: _pyannote_turns(vocals, token)),
        ("speechbrain-ecapa", lambda: _speechbrain_turns(vocals)),
    )
    turns: Optional[List[Dict[str, Any]]] = None
    engine = ""
    for name, probe in engines:
        found = probe()
        if found:
            turns, engine = found, name
            break
    if not turns:
        # No engine is mandatory: one speaker span still lets every later stage run,
        # and the remix keeps the original vocals bed untouched.
        duration = 0.0
        try:
            probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                    "-of", "default=nw=1:nk=1", str(vocals)],
                                   capture_output=True, text=True)
            duration = float((probe.stdout or "0").strip() or 0.0)
        except Exception:  # noqa: BLE001
            duration = 0.0
        turns = [{"start": 0.0, "end": round(duration, 3), "speaker": "SPEAKER_00"}]
        engine = "single-speaker-fallback"
        log("no diarizer available; using one speaker span (0-%.1fs)" % duration, "stage2")

    overlaps = find_overlaps(turns)
    speakers = sorted({str(t["speaker"]) for t in turns})
    payload = {
        "engine": engine,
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
