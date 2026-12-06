"""Stage 1 - extract audio and split vocals from the music/SFX bed with Demucs."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from common import (PipelineError, demucs_cmd, ensure_dirs, extract_audio_cmd, file_fingerprint,
                    log, mark_done, require_file, run_cmd)


def separate(workdir: Path, media: Path, model: str = "htdemucs",
             force: bool = False) -> Dict[str, Any]:
    """Produce vocals.wav (to be replaced by Hindi) and no_vocals.wav (never touched)."""
    dirs = ensure_dirs(workdir)
    source_wav = Path(dirs["audio"]) / "source.wav"
    vocals = Path(dirs["stems"]) / "vocals.wav"
    bed = Path(dirs["stems"]) / "no_vocals.wav"

    if source_wav.is_file() and source_wav.stat().st_size > 1024 and vocals.is_file() and \
            bed.is_file() and not force:
        log("reusing existing stems", "stage1")
        return {"vocals": str(vocals), "no_vocals": str(bed), "source_wav": str(source_wav),
                "reused": True}

    run_cmd(extract_audio_cmd(media, source_wav, 44100))
    require_file(source_wav, "extracted audio")

    run_cmd(demucs_cmd(source_wav, Path(dirs["stems"]), model))
    produced = Path(dirs["stems"]) / model
    found_vocals = next(iter(produced.glob("*/vocals.wav")), None)
    found_bed = next(iter(produced.glob("*/no_vocals.wav")), None)
    if not found_vocals or not found_bed:
        raise PipelineError("demucs did not produce the expected two-stem output")
    vocals.write_bytes(Path(found_vocals).read_bytes())
    bed.write_bytes(Path(found_bed).read_bytes())
    require_file(vocals, "vocals stem")
    require_file(bed, "no_vocals stem")

    fingerprint = file_fingerprint([media])
    mark_done(workdir, "stage1", fingerprint,
              {"vocals_bytes": vocals.stat().st_size, "bed_bytes": bed.stat().st_size})
    log("stems ready: vocals=%d B bed=%d B" % (vocals.stat().st_size, bed.stat().st_size),
        "stage1")
    return {"vocals": str(vocals), "no_vocals": str(bed), "source_wav": str(source_wav),
            "reused": False}
