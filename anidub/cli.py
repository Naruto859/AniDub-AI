"""AniDub-AI command line interface (VPS side, lightweight)."""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from . import config as config_mod
from . import kaggle_runner as runner
from .utils import (AniDubError, ascii_safe, download_url, ensure_dir, ffprobe_meta,
                    human_bytes, is_url, log, new_job_id, read_json, sanitize_name,
                    sha256_file, warn, which, write_json)

WORKER_DIR = Path(__file__).resolve().parent.parent / "kaggle_worker"
VERSION = "0.1.0"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="anidub",
        description="Dub anime/video into Hindi on Kaggle GPU while keeping original BGM and SFX.",
    )
    parser.add_argument("--version", action="version", version="anidub " + VERSION)
    subs = parser.add_subparsers(dest="command", required=True)

    dub = subs.add_parser("dub", help="run a dubbing job")
    dub.add_argument("--input", required=True, help="local video path or direct http(s) URL")
    dub.add_argument("--lang", default="auto", choices=["auto", "zh", "ja", "en"],
                     help="source language (auto detects)")
    dub.add_argument("--target", default="hi", help="target language tag (only hi supported)")
    dub.add_argument("--out", default=None, help="output mp4 path (default outputs/<job>.mp4)")
    dub.add_argument("--job", default=None, help="reuse an explicit job id")
    dub.add_argument("--dry-run", action="store_true",
                     help="build the bundle and print the plan without pushing to Kaggle")
    dub.add_argument("--no-wait", action="store_true", help="push and return without polling")
    dub.add_argument("--max-segments", type=int, default=0,
                     help="truncate the job to N translated segments (smoke test)")
    dub.add_argument("--poll", type=int, default=60, help="poll interval seconds")

    status = subs.add_parser("status", help="show job progress")
    status.add_argument("--job", required=True, help="job id under work/")
    status.add_argument("--remote", action="store_true", help="also query the Kaggle kernel")

    subs.add_parser("check", help="verify VPS dependencies and configuration")
    return parser


def _job_config(cfg: config_mod.Config, args: argparse.Namespace, out_name: str) -> Dict[str, Any]:
    return {
        "source_lang": args.lang,
        "target_lang": args.target,
        "tts_model": cfg.get("TTS_MODEL"),
        "llm_base_url": cfg.get("LLM_BASE_URL"),
        "llm_api_key": cfg.get("LLM_API_KEY") or "",
        "llm_model": cfg.get("LLM_MODEL"),
        "llm_api_mode": cfg.get("LLM_API_MODE") or "chat_completions",
        "llm_timeout_seconds": cfg.get_int("LLM_TIMEOUT_SECONDS", 180),
        "llm_batch_segments": cfg.get_int("LLM_BATCH_SEGMENTS", 40),
        "exaggeration_default": cfg.get_float("TTS_EXAGGERATION_DEFAULT", 0.5),
        "atempo_min": cfg.get_float("ATEMPO_MIN", 0.9),
        "atempo_max": cfg.get_float("ATEMPO_MAX", 1.25),
        "target_lufs": cfg.get_float("TARGET_LUFS", -16.0),
        "duck_db": cfg.get_float("DUCK_DB", -18.0),
        "max_segments": int(args.max_segments or cfg.get_int("MAX_SEGMENTS", 0)),
        "output_name": out_name,
        "hf_token": cfg.get("HF_TOKEN") or "",
        "pyannote_token": cfg.get("PYANNOTE_TOKEN") or "",
    }


def _resolve_input(raw: str, job_dir: Path) -> Path:
    if is_url(raw):
        log("input is a URL; downloading to the job folder")
        name = sanitize_name(raw.rsplit("/", 1)[-1] or "video") + ".mp4"
        return download_url(raw, ensure_dir(job_dir / "input") / name)
    path = Path(raw).expanduser().resolve()
    if not path.is_file():
        raise AniDubError("input file not found: %s" % ascii_safe(path))
    return path


def cmd_dub(cfg: config_mod.Config, args: argparse.Namespace) -> int:
    if (args.target or "hi").lower() not in ("hi", "hin", "hindi"):
        warn("target %s requested; this build only ships Hindi voices" % args.target)

    job_id = args.job or new_job_id(Path(args.input).name if not is_url(args.input) else "url")
    job_dir = ensure_dir(cfg.work_dir() / job_id)
    state_path = job_dir / "state.json"
    state = read_json(state_path, {"job_id": job_id, "stages": {}, "created": time.time()})

    media = _resolve_input(args.input, job_dir)
    meta = ffprobe_meta(media)
    if not meta["has_audio"]:
        raise AniDubError("input has no audio track; nothing to dub")
    log("input %s | %s | %.1fs | %dx%d | audio=%s" % (
        media.name, human_bytes(meta["size"]), meta["duration"],
        meta["width"], meta["height"], meta["audio_codec"]))

    out_name = "final_%s.mp4" % (args.target or "hi")
    job_config = _job_config(cfg, args, out_name)
    out_path = Path(args.out).expanduser().resolve() if args.out else \
        cfg.output_dir() / ("%s_%s.mp4" % (job_id, (args.target or "hi")))

    ready, missing = check_environment(cfg, need_kaggle=not args.dry_run)
    if not ready:
        for line in missing:
            warn(line)
        if not args.dry_run:
            raise AniDubError("environment not ready; run `anidub check` for details")

    pool = runner.KeyPool(cfg.keys) if cfg.keys else None
    receipt: Dict[str, Any] = {}
    if args.dry_run:
        owner = (cfg.get("KAGGLE_OWNER") or "").strip() or (
            runner.key_owner(pool.current()) if pool else "owner")
        runner.build_dataset_dir(job_dir, media, WORKER_DIR, job_config, owner,
                                 (cfg.get("KAGGLE_DATASET_SLUG") or "anidub-jobs").strip())
        runner.build_kernel_dir(job_dir, owner, (cfg.get("KAGGLE_KERNEL_SLUG") or "anidub-worker").strip(),
                                (cfg.get("KAGGLE_DATASET_SLUG") or "anidub-jobs").strip(),
                                (cfg.get("KAGGLE_ACCELERATOR") or "NvidiaTeslaT4").strip())
        log("dry run complete: bundle at %s (nothing pushed)" % (job_dir / "dataset"))
        receipt = {"dry_run": True, "owner": owner}
    else:
        receipt = runner.submit_job(cfg, job_dir, media, WORKER_DIR, job_config, pool=pool)

    state.update({
        "job_id": job_id,
        "media": str(media),
        "media_sha256": sha256_file(media),
        "media_meta": meta,
        "job_config": {k: v for k, v in job_config.items() if k != "llm_api_key"},
        "receipt": receipt,
        "status": "pushed" if not args.dry_run else "dry-run",
        "updated": time.time(),
    })
    write_json(state_path, state)

    if args.dry_run or args.no_wait:
        log("job id: %s" % job_id)
        if not args.dry_run:
            log("not waiting; use `anidub status --job %s`" % job_id)
        return 0

    owner = str(receipt.get("owner") or (pool.current().username if pool else "owner"))
    slug = str(receipt.get("kernel") or (cfg.get("KAGGLE_KERNEL_SLUG") or "anidub-worker"))
    assert pool is not None
    runner.wait_for_job(cfg, owner, slug, pool, poll_seconds=args.poll)

    out_dir = ensure_dir(job_dir / "out")
    runner.download_output(owner, slug, out_dir, pool.current())
    produced = sorted(out_dir.rglob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not produced:
        raise AniDubError("kernel finished but produced no mp4 in %s" % out_dir)
    final = produced[0]
    ensure_dir(out_path.parent)
    shutil.copy2(final, out_path)
    state.update({"status": "done", "output": str(out_path),
                  "output_sha256": sha256_file(out_path), "updated": time.time()})
    write_json(state_path, state)
    log("done: %s (%s)" % (out_path, human_bytes(out_path.stat().st_size)))
    print(out_path)
    return 0


def cmd_status(cfg: config_mod.Config, args: argparse.Namespace) -> int:
    job_dir = cfg.work_dir() / args.job
    state = read_json(job_dir / "state.json")
    if not state:
        raise AniDubError("unknown job: %s" % args.job)
    print("job      : %s" % state.get("job_id"))
    print("status   : %s" % state.get("status"))
    print("media    : %s" % state.get("media"))
    print("output   : %s" % state.get("output", "-"))
    stages = sorted(read_json(job_dir / "out" / "checkpoints" / "index.json").items()) \
        if (job_dir / "out" / "checkpoints" / "index.json").is_file() else []
    for name, done in stages:
        print("stage    : %-12s %s" % (name, "done" if done else "pending"))
    if args.remote and cfg.keys and state.get("receipt"):
        pool = runner.KeyPool(cfg.keys)
        owner = state["receipt"].get("owner") or pool.current().username
        slug = state["receipt"].get("kernel") or cfg.get("KAGGLE_KERNEL_SLUG")
        try:
            remote = runner.kernel_status(owner, slug, pool.current())
            print("remote   : %s" % remote.get("state"))
        except AniDubError as exc:
            print("remote   : unavailable (%s)" % ascii_safe(exc)[:80])
    return 0


def check_environment(cfg: config_mod.Config, need_kaggle: bool = True) -> "tuple[bool, List[str]]":
    problems: List[str] = []
    if sys.version_info < (3, 10):
        problems.append("python 3.10+ required, found %d.%d" % sys.version_info[:2])
    for binary in ("ffmpeg", "ffprobe"):
        if not which(binary):
            problems.append("%s not found on PATH" % binary)
    if need_kaggle:
        if not cfg.keys:
            problems.append("no Kaggle credentials: set KAGGLE_USERNAME/KAGGLE_KEY or "
                            "config/kaggle_keys.csv")
        if not runner.kaggle_binary():
            problems.append("kaggle CLI not found (pip install kaggle)")
    if not (cfg.get("LLM_BASE_URL") or "").strip():
        problems.append("LLM_BASE_URL is not set")
    if not (cfg.get("LLM_API_KEY") or "").strip():
        problems.append("LLM_API_KEY is not set (stage 5 translation will fail)")
    if not WORKER_DIR.is_dir():
        problems.append("kaggle_worker/ directory is missing")
    return (not problems), problems


def cmd_check(cfg: config_mod.Config) -> int:
    print("anidub %s environment check" % VERSION)
    print("python   : %s" % sys.version.split()[0])
    print("ffmpeg   : %s" % (which("ffmpeg") or "MISSING"))
    print("ffprobe  : %s" % (which("ffprobe") or "MISSING"))
    print("kaggle   : %s" % (runner.kaggle_binary() or "MISSING (pip install kaggle)"))
    print("env file : %s%s" % (cfg.env_path, "" if cfg.env_path and cfg.env_path.is_file()
                               else " (missing)"))
    print("worker   : %s%s" % (WORKER_DIR, "" if WORKER_DIR.is_dir() else " (missing)"))
    for line in cfg.describe():
        print("config   : %s" % line)
    ready, problems = check_environment(cfg, need_kaggle=True)
    if ready:
        print("result   : OK - ready to push a job")
        return 0
    print("result   : NOT READY (%d issue%s)" % (len(problems), "" if len(problems) == 1 else "s"))
    for line in problems:
        print("  - %s" % line)
    return 1


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        cfg = config_mod.load_config()
        if args.command == "check":
            return cmd_check(cfg)
        if args.command == "status":
            return cmd_status(cfg, args)
        return cmd_dub(cfg, args)
    except AniDubError as exc:
        warn(str(exc))
        return 2
    except KeyboardInterrupt:
        warn("interrupted")
        return 130
