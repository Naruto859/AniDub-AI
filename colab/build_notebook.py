"""Build colab/AniDub_AI_Colab.ipynb from _pipeline_src.py (ASCII only, no secrets)."""

import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
PIPE = (HERE / "_pipeline_src.py").read_text()

CELL1 = '''#@title 1. Setup: GPU check, dependencies, pipeline module
# ASCII only. No secrets are stored in this notebook.
!nvidia-smi || echo "NO GPU: in Colab use Runtime > Change runtime type > T4 GPU"
!apt-get -qq install -y ffmpeg > /tmp/apt.log 2>&1 || echo "apt install failed, see /tmp/apt.log"

%pip install -q --upgrade pip
%pip install -q gradio yt-dlp demucs faster-whisper chatterbox-tts torchaudio soundfile
%pip install -q pyannote.audio || echo "pyannote optional, diarization will fall back to one speaker"

import os
import sys
import torch

print("torch", torch.__version__, "| cuda:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device:", torch.cuda.get_device_name(0))

PIPELINE_SRC = __PIPELINE_SRC__
PIPELINE_PATH = "/content/anidub_pipeline.py"
with open(PIPELINE_PATH, "w", encoding="utf-8") as handle:
    handle.write(PIPELINE_SRC)
sys.path.insert(0, "/content")
import anidub_pipeline
print("pipeline module loaded:", anidub_pipeline.__file__)

import subprocess
probe = subprocess.run([sys.executable, "-c", "import demucs, faster_whisper"],
                       capture_output=True, text=True)
print("dependency probe exit:", probe.returncode)
if probe.returncode != 0:
    print("DEPENDENCY PROBE FAILED, the subprocess interpreter cannot import the dubbing stack:")
    print((probe.stderr or "").strip()[-600:])
    print("Fix: Runtime > Disconnect and delete runtime, then run cell 1 again.")
else:
    print("dependency probe OK: demucs and faster-whisper import in a subprocess")
print("NEXT: run cell 2 to set the translation model, then cell 3 for the dashboard.")
'''

CELL2 = '''#@title 2. Configuration (paste your own values, they are never saved to git)
LLM_BASE_URL = ""  #@param {type:"string"}
LLM_API_KEY = ""  #@param {type:"string"}
LLM_MODEL = ""  #@param {type:"string"}
LLM_API_MODE = "openai"  #@param ["openai", "claude"]
HF_TOKEN = ""  #@param {type:"string"}

import os

os.environ["ANIDUB_LLM_BASE_URL"] = LLM_BASE_URL
os.environ["ANIDUB_LLM_API_KEY"] = LLM_API_KEY
os.environ["ANIDUB_LLM_MODEL"] = LLM_MODEL
os.environ["ANIDUB_LLM_API_MODE"] = LLM_API_MODE
os.environ["ANIDUB_HF_TOKEN"] = HF_TOKEN

missing = [name for name, value in (("LLM_BASE_URL", LLM_BASE_URL),
                                    ("LLM_API_KEY", LLM_API_KEY),
                                    ("LLM_MODEL", LLM_MODEL)) if not value.strip()]
print("LLM config:", "OK" if not missing else "missing " + ", ".join(missing))
print("HF token:", "set (diarization on)" if HF_TOKEN.strip() else "empty (single speaker fallback)")
print("NEXT: run cell 3, wait for the public link, open it on your phone.")
'''

CELL3 = '''#@title 3. Launch the AniDub-AI dashboard (mobile friendly, Gradio 5 and 6)
import inspect
import os
import threading
import traceback

import gradio as gr
import anidub_pipeline as api

WORKDIR = "/content/anidub_work"
LOG_PATH = os.path.join(WORKDIR, "run.log")
RESULT = {}
STATUS = {"busy": False, "text": "idle"}

TEXTBOX_PARAMS = inspect.signature(gr.Textbox.__init__).parameters
if "buttons" in TEXTBOX_PARAMS:
    COPY_KW = {"buttons": ["copy"]}
elif "show_copy_button" in TEXTBOX_PARAMS:
    COPY_KW = {"show_copy_button": True}
else:
    COPY_KW = {}
print("copy button option:", COPY_KW or "not supported by this Gradio")

ORIGINAL_LOG = api.log


def _write_log(line):
    try:
        os.makedirs(WORKDIR, exist_ok=True)
        with open(LOG_PATH, "a", encoding="utf-8") as handle:
            handle.write(line + "\\n")
    except Exception:
        pass


def _tee_log(msg):
    """Every pipeline stage line reaches stdout and the live log file."""
    ORIGINAL_LOG(msg)
    line = api.LOG_LINES[-1] if api.LOG_LINES else "[log] " + str(msg)
    _write_log(line)


api.log = _tee_log
_write_log("[ui] dashboard ready, waiting for a job")


def _tail(limit=140):
    if not os.path.isfile(LOG_PATH):
        return "waiting for the first stage..."
    with open(LOG_PATH, "r", encoding="utf-8", errors="replace") as handle:
        lines = handle.read().splitlines()
    return "\\n".join(lines[-limit:]) if lines else "waiting for the first stage..."


def _resolve_path(video_file):
    """Gradio may hand back a path string, a dict, or an object with .name."""
    if not video_file:
        return None
    if isinstance(video_file, str):
        return video_file if os.path.isfile(video_file) else None
    if isinstance(video_file, dict):
        for key in ("path", "name", "video", "file"):
            value = video_file.get(key)
            if isinstance(value, str) and os.path.isfile(value):
                return value
        return None
    for attr in ("name", "path"):
        value = getattr(video_file, attr, None)
        if isinstance(value, str) and os.path.isfile(value):
            return value
    return None


def start_job(video_file, video_url, source_language, max_segments, exaggeration, cfg_weight):
    """Kick the pipeline off in a worker thread so the UI stays responsive."""
    if STATUS["busy"]:
        return "a job is already running", _tail()
    local_video = _resolve_path(video_file)
    link = (video_url or "").strip()
    if not local_video and not link:
        return "provide a video file or a URL", _tail()
    llm = {
        "base_url": os.environ.get("ANIDUB_LLM_BASE_URL", "").strip(),
        "api_key": os.environ.get("ANIDUB_LLM_API_KEY", "").strip(),
        "model": os.environ.get("ANIDUB_LLM_MODEL", "").strip(),
        "mode": os.environ.get("ANIDUB_LLM_API_MODE", "openai").strip() or "openai",
    }
    if not llm["base_url"] or not llm["api_key"] or not llm["model"]:
        return "cell 2 is empty: set LLM_BASE_URL, LLM_API_KEY and LLM_MODEL first", _tail()
    os.makedirs(WORKDIR, exist_ok=True)
    open(LOG_PATH, "w", encoding="utf-8").close()
    STATUS.update(busy=True, text="running")
    _write_log("[ui] job accepted: video=%s url=%s" % (local_video or "-", link or "-"))

    def worker():
        try:
            RESULT.clear()
            RESULT.update(api.run_pipeline(
                video_path=local_video,
                video_url=link or None,
                source_language=source_language,
                max_segments=int(max_segments or 0),
                exaggeration=float(exaggeration),
                cfg_weight=float(cfg_weight),
                llm=llm,
                hf_token=os.environ.get("ANIDUB_HF_TOKEN", "").strip() or None,
                workdir=WORKDIR))
        except Exception:
            api.log("PIPELINE FAILED")
            api.log(traceback.format_exc())
        finally:
            STATUS.update(busy=False, text="finished")

    threading.Thread(target=worker, daemon=True).start()
    return "job started, watch the log below", _tail()


def poll():
    """Stream status text, log tail and deliverables to the UI."""
    summary = "idle"
    if RESULT:
        summary = "lines=%s speakers=%s overlaps=%s elapsed=%ss" % (
            RESULT.get("lines"), RESULT.get("speakers"),
            RESULT.get("overlaps"), RESULT.get("elapsed"))
    elif STATUS["busy"]:
        summary = "running, see log"
    video = RESULT.get("video")
    return ("status: %s | %s" % (STATUS["text"], summary), _tail(), video, video,
            RESULT.get("json"), RESULT.get("srt"), gr.update(interactive=not STATUS["busy"]))


with gr.Blocks(title="AniDub-AI") as demo:
    gr.Markdown("## AniDub-AI - anime dubbing to Hindi\\n"
                "Six stages: Demucs separation, diarization, overlap split, ASR, "
                "Hindi translation, Chatterbox clone plus remix. Everything runs on this free T4.")
    with gr.Row():
        with gr.Column(scale=1):
            video_in = gr.Video(label="Upload video", sources=["upload"])
            url_in = gr.Textbox(label="or paste a video / YouTube URL", lines=1)
            lang_in = gr.Dropdown(["auto", "zh", "ja", "en"], value="auto", label="Source language")
            seg_in = gr.Number(value=20, precision=0, label="Max segments (0 = full video)")
            exag_in = gr.Slider(0.2, 1.2, value=0.7, step=0.05, label="Exaggeration")
            cfg_in = gr.Slider(0.0, 1.0, value=0.1, step=0.05, label="CFG weight")
            go = gr.Button("Start dubbing", variant="primary")
        with gr.Column(scale=2):
            status_out = gr.Textbox(label="Live status", lines=2)
            log_out = gr.Textbox(label="Stage log", lines=18, max_lines=18,
                                 autoscroll=True, **COPY_KW)
            video_out = gr.Video(label="Hindi dub")
            file_out = gr.File(label="Download MP4")
            with gr.Row():
                json_out = gr.File(label="Translated JSON")
                srt_out = gr.File(label="Subtitles SRT")

    go.click(start_job, [video_in, url_in, lang_in, seg_in, exag_in, cfg_in],
             [status_out, log_out])
    outputs = [status_out, log_out, video_out, file_out, json_out, srt_out, go]
    try:
        timer = gr.Timer(3.0)
        timer.tick(poll, [], outputs)
        print("live refresh: gr.Timer every 3s")
    except Exception as exc:
        print("gr.Timer unavailable (%s), adding a manual refresh button" % exc)
        refresh = gr.Button("Refresh status")
        refresh.click(poll, [], outputs)

LAUNCH_KWARGS = {"share": True, "debug": True}
if "theme" in inspect.signature(demo.launch).parameters:
    LAUNCH_KWARGS["theme"] = gr.themes.Soft()
    print("theme passed to launch")
print("starting dashboard, the public share link appears below in a few seconds")
demo.queue().launch(**LAUNCH_KWARGS)
'''


def build():
    cell1 = CELL1.replace("__PIPELINE_SRC__", json.dumps(PIPE))
    cells = [
        ("markdown", "# AniDub-AI on Google Colab\n"
                     "Free T4 GPU, six-stage Hindi dubbing pipeline, mobile friendly dashboard.\n\n"
                     "**How to run:** Runtime > Change runtime type > T4 GPU, then Run all three "
                     "cells in order. Cell 3 prints a public `share=True` link that opens on a phone.\n\n"
                     "No keys are stored in this file: cell 2 asks for the translation endpoint."),
        ("code", cell1),
        ("code", CELL2),
        ("code", CELL3),
    ]
    notebook = {
        "nbformat": 4,
        "nbformat_minor": 0,
        "metadata": {
            "colab": {"provenance": [], "gpuType": "T4", "toc_visible": True},
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        },
        "cells": [],
    }
    for kind, src in cells:
        entry = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
        if kind == "code":
            entry.update(execution_count=None, outputs=[])
        notebook["cells"].append(entry)
    out = HERE / "AniDub_AI_Colab.ipynb"
    out.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
    return out, [src for kind, src in cells if kind == "code"]


if __name__ == "__main__":
    path, code_cells = build()
    print("wrote", path, "code cells:", len(code_cells))
