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
from . import lightning_runner as lightning
from .settings_store import ENGINES, SettingsStore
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
    dub.add_argument("--backend", default="kaggle", choices=["kaggle", "lightning"],
                     help="where the heavy pipeline runs (lightning = free T4 studio)")
    dub.add_argument("--tts", default=None, choices=list(ENGINES),
                     help="voice engine for this run (overrides the saved setting)")

    status = subs.add_parser("status", help="show job progress")
    status.add_argument("--job", required=True, help="job id under work/")
    status.add_argument("--remote", action="store_true", help="also query the Kaggle kernel")

    subs.add_parser("check", help="verify VPS dependencies and configuration")

    setup = subs.add_parser("lightning-setup",
                            help="prepare the free CPU studio (installs models, no GPU credits)")
    setup.add_argument("--studio", default="anidub-studio", help="studio name")

    doctor = subs.add_parser("lightning-doctor", help="check whether the key can create studios")
    doctor.add_argument("--probe-studio", action="store_true",
                        help="also create and immediately stop a CPU studio")

    web = subs.add_parser("web", help="run the studio dashboard")
    web.add_argument("--host", default="127.0.0.1", help="bind address")
    web.add_argument("--port", type=int, default=8791, help="bind port")
    return parser


def _settings() -> Dict[str, Any]:
    """Saved studio settings (dashboard / AI chat) merged over the env defaults."""
    try:
        return SettingsStore(Path(__file__).resolve().parent.parent / "config" / "settings.json").load()
    except Exception:  # noqa: BLE001 - a broken settings file must not block a dub
        warn("config/settings.json unreadable; using defaults")
        return {}


def _job_config(cfg: config_mod.Config, args: argparse.Namespace, out_name: str) -> Dict[str, Any]:
    result = pipeline_config(cfg, _settings(), args.lang, args.target, getattr(args, "tts", None),
                             int(args.max_segments or cfg.get_int("MAX_SEGMENTS", 0)), out_name)
    result["duck_db"] = cfg.get_float("DUCK_DB", -18.0)
    return result


def pipeline_config(cfg: config_mod.Config, settings: Dict[str, Any], source_lang: str,
                    target_lang: str, engine: Optional[str], max_segments: int,
                    out_name: str) -> Dict[str, Any]:
    """Build worker settings for either the dashboard or the CLI."""
    return {
        "source_lang": source_lang,
        "target_lang": target_lang,
        "tts_model": cfg.get("TTS_MODEL"),
        "llm_base_url": cfg.get("LLM_BASE_URL"),
        "llm_api_key": cfg.get("LLM_API_KEY") or "",
        "llm_model": cfg.get("LLM_MODEL"),
        "llm_api_mode": cfg.get("LLM_API_MODE") or "chat_completions",
        "llm_timeout_seconds": cfg.get_int("LLM_TIMEOUT_SECONDS", 180),
        "llm_batch_segments": cfg.get_int("LLM_BATCH_SEGMENTS", 40),
        "exaggeration_default": cfg.get_float("TTS_EXAGGERATION_DEFAULT", 0.5),
        "tts_engine": engine or settings.get("tts_engine") or "chatterbox",
        "exaggeration": settings.get("exaggeration", 0.5),
        "cfg_weight": settings.get("cfg_weight", 0.5),
        "bgm_duck_db": settings.get("bgm_duck_db", -18.0),
        "duck_db": settings.get("bgm_duck_db", cfg.get_float("DUCK_DB", -18.0)),
        "speed_max": settings.get("speed_max", cfg.get_float("ATEMPO_MAX", 1.25)),
        "auto_stop_minutes": settings.get("auto_stop_minutes", 2),
        "atempo_min": cfg.get_float("ATEMPO_MIN", 0.9),
        "atempo_max": cfg.get_float("ATEMPO_MAX", 1.25),
        "target_lufs": cfg.get_float("TARGET_LUFS", -16.0),
        "max_segments": max_segments,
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

    if getattr(args, "backend", "kaggle") == "lightning":
        return cmd_dub_lightning(cfg, args, job_id, job_dir, media, job_config, out_path)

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
        "backend": "kaggle",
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


def _lightning_keys(cfg: config_mod.Config) -> List[Dict[str, str]]:
    root = Path(__file__).resolve().parent.parent
    return lightning.load_keys(root / ".env", root / "config" / "lightning_keys.csv")


def cmd_lightning_setup(cfg: config_mod.Config, args: argparse.Namespace) -> int:
    keys = _lightning_keys(cfg)
    log("lightning: using account '%s' (no GPU credits are spent in setup)" % keys[0]["name"])
    session = lightning.LightningSession(keys[0]["api_key"], studio_name=args.studio,
                                        idle_seconds=lightning.DEFAULT_IDLE_SECONDS,
                                        heartbeat=lambda message: log("lightning: " + message))
    result = lightning.lightning_setup(session)
    for step in result.get("steps", []):
        print("step     : %-16s %s" % (step["step"], "ok" if step["ok"] else "FAILED"))
    print("result   : %s" % ("READY" if result["ok"] else "INCOMPLETE"))
    return 0 if result.get("ok") else 1


def cmd_lightning_doctor(cfg: config_mod.Config, args: argparse.Namespace) -> int:
    keys = _lightning_keys(cfg)
    for entry in keys:
        report = lightning.account_report(entry["api_key"])
        print("account  : %s" % entry["name"])
        print("user     : %s" % (report.get("username") or "-"))
        print("signup   : %s" % ("complete" if report.get("signup_complete") else "INCOMPLETE"))
        print("teamspace: %s" % (", ".join(report.get("teamspaces") or []) or "none"))
        print("orgs     : %s" % (", ".join(report.get("orgs") or []) or "none"))
        print("key type : %s" % (report.get("auth_provider") or "unknown"))
        print("verdict  : %s" % ("ready" if report.get("ok") else report.get("hint", "not ready")))
        if report.get("ok") and args.probe_studio:
            session = lightning.LightningSession(entry["api_key"], studio_name="anidub-probe",
                                                 idle_seconds=60)
            try:
                session.start("cpu", ready_timeout=180)
                print("probe    : CPU studio started and stopped")
            finally:
                session.stop()
    return 0


def cmd_web(cfg: config_mod.Config, args: argparse.Namespace) -> int:
    import uvicorn

    log("anidub web on http://%s:%d" % (args.host, args.port))
    uvicorn.run("anidub.web.app:app", host=args.host, port=args.port, log_level="info")
    return 0


def _duck_out(cfg: config_mod.Config, args: argparse.Namespace, job_id: str) -> Path:
    out_name = "final_%s.mp4" % (args.target or "hi")
    return Path(args.out).expanduser().resolve() if args.out else \
        cfg.output_dir() / ("%s_%s.mp4" % (job_id, (args.target or "hi")))


def _lightning_env() -> Dict[str, str]:
    """Read the Lightning account settings straight from .env.

    A service-account key cannot resolve an org-owned teamspace by name (the org
    directory endpoints answer 403), so the CLI must ship the same teamspace /
    project-id handles the web job runner already uses instead of relying on the
    SDK defaults.
    """
    try:
        env_path = Path(__file__).resolve().parent.parent / ".env"
        return dict(config_mod.load_config(Path(env_path)).values)
    except Exception:  # noqa: BLE001 - a bad env file must not block the CLI
        return {}


def cmd_dub_lightning(cfg: config_mod.Config, args: argparse.Namespace, job_id: str,
                      job_dir: Path, media: Path, job_config: Dict[str, Any],
                      out_path: Path) -> int:
    keys = _lightning_keys(cfg)
    env_values = _lightning_env()
    idle_seconds = int(job_config.get("auto_stop_minutes", 2)) * 60
    session = lightning.LightningSession(
        keys[0]["api_key"],
        studio_name=str(env_values.get("LIGHTNING_STUDIO") or "anidub-studio"),
        user=(env_values.get("LIGHTNING_USER") or "").strip() or None,
        teamspace=(env_values.get("LIGHTNING_TEAMSPACE") or "").strip() or None,
        teamspace_id=(env_values.get("LIGHTNING_TEAMSPACE_ID") or "").strip() or None,
        idle_seconds=idle_seconds,
        heartbeat=lambda message: log("lightning: " + message))
    remote_root = lightning.REMOTE_ROOT
    remote_job = "%s/jobs/%s" % (remote_root, job_id)
    try:
        log("lightning: preparing free-CPU studio (setup only, no GPU credits)")
        # keep_open=True keeps the CPU studio alive so the media upload below can
        # reach it; without it lightning_setup() stops the studio first and every
        # later run() answers 403 on the stopped cloudspace.
        setup = lightning.lightning_setup(session, keep_open=True)
        if not setup.get("ok"):
            raise lightning.LightningError("studio setup incomplete: %s" % setup.get("steps"))

        log("lightning: uploading media and job config")
        session.run("mkdir -p %s/input %s/run" % (remote_job, remote_job), timeout=300)
        session.upload_file(media, "%s/input/%s" % (remote_job, media.name))
        job_config_with_media = dict(job_config)
        job_config_with_media["media_filename"] = media.name
        local_cfg = job_dir / "job_config.json"
        write_json(local_cfg, job_config_with_media)
        session.upload_file(local_cfg, "%s/job_config.json" % remote_job)
        if not session.stop():
            raise lightning.LightningError("could not stop the CPU studio before switching to T4")

        log("lightning: waking T4 and running the six stages")
        run = lightning.run_remote_job(session, job_id, str(job_config.get("tts_engine") or "chatterbox"))
        if not run.get("ok"):
            log("remote output: %s" % run.get("output", "")[-1200:])
            raise lightning.LightningError("remote pipeline failed; see output above")

        out_dir = ensure_dir(job_dir / "out" / "final")
        engines = [e for e in ("chatterbox", "voxcpm2", "omnivoice")
                   if job_config.get("tts_engine") in (e, "all")]
        produced: List[Path] = []
        for engine in engines:
            for suffix in ("mp4", "wav"):
                remote = "%s/run/final/%s.%s" % (remote_job, engine, suffix)
                local = out_dir / ("%s.%s" % (engine, suffix))
                try:
                    session.download_file(remote, local)
                    produced.append(local)
                except Exception as exc:  # noqa: BLE001
                    log("download skipped %s: %s" % (remote, ascii_safe(exc)[:120]))
        mp4s = [p for p in produced if p.suffix == ".mp4"]
        if not mp4s:
            raise lightning.LightningError("pipeline finished but no mp4 was downloaded")
        ensure_dir(out_path.parent)
        shutil.copy2(mp4s[0], out_path)

        log("lightning: cleaning studio temp media (10 GB free-tier limit)")
        session.run("find %s -maxdepth 2 -name '*.mp4' -delete; "
                    "find %s/run/tts -name '*.wav' -delete" % (remote_job, remote_job), timeout=300)
    except lightning.LightningError:
        raise
    except Exception as exc:  # noqa: BLE001 - keep the CLI message clean, never a raw traceback
        raise lightning.LightningError("lightning run failed: %s" % ascii_safe(exc)[:300]) from exc
    finally:
        session.stop()

    state_path = job_dir / "state.json"
    state = read_json(state_path, {"job_id": job_id})
    state.update({"status": "done", "output": str(out_path), "backend": "lightning",
                  "output_sha256": sha256_file(out_path), "updated": time.time()})
    write_json(state_path, state)
    log("done: %s (%s)" % (out_path, human_bytes(out_path.stat().st_size)))
    print(out_path)
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        cfg = config_mod.load_config()
        if args.command == "check":
            return cmd_check(cfg)
        if args.command == "status":
            return cmd_status(cfg, args)
        if args.command == "lightning-setup":
            return cmd_lightning_setup(cfg, args)
        if args.command == "lightning-doctor":
            return cmd_lightning_doctor(cfg, args)
        if args.command == "web":
            return cmd_web(cfg, args)
        return cmd_dub(cfg, args)
    except AniDubError as exc:
        warn(str(exc))
        return 2
    except KeyboardInterrupt:
        warn("interrupted")
        return 130
