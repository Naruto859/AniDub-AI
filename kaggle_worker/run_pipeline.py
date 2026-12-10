"""Resumable orchestration of the six dubbing stages inside a Kaggle kernel."""

from __future__ import annotations

import json
import os
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Dict, Optional

import common
import stage1_separate
import stage2_diarize
import stage3_overlap
import stage4_asr
import stage5_translate
import stage6_mix
import studio_exports

# Kaggle writes under /kaggle/working; a Lightning studio uses its persistent disk.
WORKDIR = Path(os.environ.get("ANIDUB_WORKDIR") or "/kaggle/working/anidub")


def _find_media(dataset_dir: Path, cfg: Dict[str, Any]) -> Path:
    name = cfg.get("media_filename")
    if name:
        candidate = Path(dataset_dir) / "input" / name
        if candidate.is_file():
            return candidate
    for item in sorted((Path(dataset_dir) / "input").glob("*")):
        if item.is_file():
            return item
    raise common.PipelineError("no media file found in %s/input" % dataset_dir)


def _stage_artifacts_ready(stage: str, dirs: Dict[str, Path]) -> bool:
    """True when the files a later stage reads are all present on disk."""
    needed = {
        "stage1": [Path(dirs["stems"]) / "vocals.wav", Path(dirs["stems"]) / "no_vocals.wav"],
        "stage2": [Path(dirs["diar"]) / "diarization.json"],
        "stage3": [Path(dirs["diar"]) / "diarization.json"],
        "stage4": [Path(dirs["asr"]) / "segments.json"],
        "stage5": [Path(dirs["tts"]) / "lines.json"],
    }.get(stage, [])
    return bool(needed) and all(path.is_file() and path.stat().st_size > 0 for path in needed)


def run(dataset_dir: str, cfg: Dict[str, Any]) -> Dict[str, Any]:
    root = WORKDIR
    dirs = common.ensure_dirs(root)
    media = _find_media(Path(dataset_dir), cfg)
    common.log("source: %s (%d bytes)" % (media.name, media.stat().st_size), "pipeline")

    # GPU minutes are the scarce resource, so a re-run of the SAME source can reuse the
    # expensive earlier stages (demucs, diarization, ASR, translation) and only redo the
    # voice/mix stage. The source hash guards against reusing a different video's work.
    media_hash = common.sha256_file(media)
    reuse_ok = bool(cfg.get("reuse_previous"))
    previous = common.read_json(root / "status.json", {}) if reuse_ok else {}
    if reuse_ok and (not previous or previous.get("media_sha256") != media_hash):
        common.log("reuse requested but the source hash changed; clearing stale stages", "pipeline")
        common.clear_checkpoints(root)
        reuse_ok = False

    status: Dict[str, Any] = {"media": str(media), "media_sha256": media_hash,
                              "started_at": time.time(), "stages": {}}
    loops: Dict[str, Any] = {}

    for stage in common.STAGES:
        begin = time.time()
        if reuse_ok and stage != "stage6" and _stage_artifacts_ready(stage, dirs):
            prev = (previous.get("stages") or {}).get(stage) or {}
            if prev.get("ok"):
                common.log("reused %s from the previous run (no GPU spent)" % stage, stage)
                status["stages"][stage] = {"ok": True, "reused": True,
                                           "seconds": round(time.time() - begin, 1)}
                continue
        common.log("starting %s" % stage, stage)
        try:
            if stage == "stage1":
                result = stage1_separate.separate(root, media)
            elif stage == "stage2":
                result = stage2_diarize.diarize(root, Path(dirs["stems"]) / "vocals.wav",
                                                cfg.get("pyannote_token") or "")
            elif stage == "stage3":
                diar = common.read_json(Path(dirs["diar"]) / "diarization.json", {})
                result = stage3_overlap.separate_overlaps(
                    root, Path(dirs["stems"]) / "vocals.wav", diar)
            elif stage == "stage4":
                diar = common.read_json(Path(dirs["diar"]) / "diarization.json", {})
                result = stage4_asr.transcribe(root, Path(dirs["stems"]) / "vocals.wav", diar,
                                               cfg.get("source_lang") or "auto")
                if cfg.get("studio_exports"):
                    studio_exports.write_speakers(Path(dirs["final"]), result)
            elif stage == "stage5":
                asr = common.read_json(Path(dirs["asr"]) / "segments.json", {})
                result = stage5_translate.translate(root, asr, cfg)
                if cfg.get("studio_exports"):
                    studio_exports.write_subtitles(Path(dirs["final"]), asr, result)
            else:
                lines = common.read_json(Path(dirs["tts"]) / "lines.json", {})
                result = stage6_mix.synthesize_and_mix(root, media, lines, cfg)
        except Exception as exc:  # noqa: BLE001 - recorded and re-raised for a clear exit code
            common.log("FAILED %s: %s" % (stage, common.ascii_safe(exc)[:300]), stage)
            status["stages"][stage] = {"ok": False, "error": common.ascii_safe(exc)[:600],
                                       "seconds": round(time.time() - begin, 1)}
            status["finished_at"] = time.time()
            status["ok"] = False
            common.write_json(root / "status.json", status)
            traceback.print_exc()
            return status
        status["stages"][stage] = {"ok": True, "seconds": round(time.time() - begin, 1)}
        loops[stage] = result
        common.log("%s done in %.1fs" % (stage, time.time() - begin), stage)

    # Reused stages skip the hooks that normally write the deliverable side files, so
    # regenerate them from the JSON artefacts when a run borrows earlier work.
    if reuse_ok and cfg.get("studio_exports"):
        try:
            asr = common.read_json(Path(dirs["asr"]) / "segments.json", {})
            lines = common.read_json(Path(dirs["tts"]) / "lines.json", {})
            studio_exports.write_speakers(Path(dirs["final"]), asr)
            studio_exports.write_subtitles(Path(dirs["final"]), asr, lines)
        except Exception as exc:  # noqa: BLE001 - side files must not fail a good dub
            common.log("side export skipped: %s" % common.ascii_safe(str(exc))[:200], "pipeline")

    status["finished_at"] = time.time()
    status["ok"] = True
    status["segments"] = common.read_json(root / "asr" / "segments.json", {}).get("segment_count")
    status["lines_dubbed"] = loops.get("stage6", {}).get("lines_dubbed", 0)
    common.write_json(root / "status.json", status)
    common.log("pipeline complete: %s" % loops.get("stage6", {}).get("output"), "pipeline")
    return status


def main(dataset_dir: str = "/kaggle/input/anidub-jobs",
         cfg: Optional[Dict[str, Any]] = None) -> int:
    cfg = cfg or {}
    if not cfg:
        path = Path(dataset_dir) / "job_config.json"
        cfg = json.loads(path.read_text()) if path.is_file() else {}
    finished = threading.Event()

    def heartbeat() -> None:
        while not finished.wait(20):
            common.log("worker heartbeat", "pipeline")

    if cfg.get("studio_exports"):
        threading.Thread(target=heartbeat, daemon=True).start()
    try:
        status = run(dataset_dir, cfg)
    finally:
        finished.set()
    print(json.dumps({k: v for k, v in status.items() if k != "stages"}, indent=1))
    return 0 if status.get("ok") else 1


def parse_argv(argv: list) -> "tuple[str, Optional[str]]":
    """Extract the job dir and an optional --tts engine override."""
    dataset_dir = "/kaggle/input/anidub-jobs"
    engine = None
    rest = list(argv)
    if rest and not rest[0].startswith("--"):
        dataset_dir = rest.pop(0)
    while rest:
        token = rest.pop(0)
        if token == "--tts" and rest:
            engine = rest.pop(0)
    return dataset_dir, engine


if __name__ == "__main__":
    dataset, tts = parse_argv(sys.argv[1:])
    cfg_override: Dict[str, Any] = {}
    if tts:
        cfg_override["tts_engine"] = tts
    if cfg_override:
        path = Path(dataset) / "job_config.json"
        merged = json.loads(path.read_text()) if path.is_file() else {}
        merged.update(cfg_override)
        sys.exit(main(dataset, merged))
    sys.exit(main(dataset))
