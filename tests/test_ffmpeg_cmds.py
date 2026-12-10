"""FFmpeg command construction: every flag is asserted so drift is visible in a diff."""

import wave
from pathlib import Path

import pytest

from common import (atempo_chain, build_dub_batch_cmd, build_mix_filtergraph, demucs_cmd,
                    extract_audio_cmd, fit_clip_cmd, loudnorm_cmd, mix_cmd, mux_cmd)


def test_extract_audio_cmd_pcm_stereo_44k():
    cmd = extract_audio_cmd(Path("in.mp4"), Path("out.wav"))
    assert cmd[0] == "ffmpeg"
    assert "-vn" in cmd
    assert cmd[cmd.index("-ar") + 1] == "44100"
    assert cmd[cmd.index("-c:a") + 1] == "pcm_s16le"
    assert cmd[-1] == "out.wav"


def test_demucs_cmd_uses_two_stems_htdemucs():
    cmd = demucs_cmd(Path("src.wav"), Path("stems"))
    assert "--two-stems" in cmd
    assert cmd[cmd.index("--two-stems") + 1] == "vocals"
    assert "htdemucs" in cmd


def test_mux_cmd_copies_video_stream():
    cmd = mux_cmd(Path("src.mp4"), Path("mix.wav"), Path("out.mp4"))
    assert cmd[cmd.index("-c:v") + 1] == "copy"
    assert cmd[cmd.index("-c:a") + 1] == "aac"
    assert cmd[cmd.index("-map") + 1] == "0:v:0"
    assert cmd[-1] == "out.mp4"


def test_loudnorm_cmd_embeds_target():
    cmd = loudnorm_cmd(Path("a.wav"), Path("b.wav"), -16.0)
    assert "loudnorm=I=-16.0:TP=-1.5:LRA=11" in cmd


def test_mix_cmd_drops_the_original_vocals():
    """Double-audio regression gate: only BGM + dub may reach the mix."""
    cmd = mix_cmd(Path("bgm.wav"), Path("dub.wav"), Path("out.wav"), -18.0)
    assert cmd.count("-i") == 2
    assert "bgm.wav" in cmd and "dub.wav" in cmd
    graph = cmd[cmd.index("-filter_complex") + 1]
    assert "amix=inputs=2" in graph
    assert "sidechaincompress" in graph


def test_mix_cmd_can_disable_ducking():
    cmd = mix_cmd(Path("bgm.wav"), Path("dub.wav"), Path("out.wav"), 0.0)
    graph = cmd[cmd.index("-filter_complex") + 1]
    assert "sidechaincompress" not in graph
    assert "amix=inputs=2" in graph


def test_mix_cmd_pads_the_dub_to_the_bgm_length():
    """Regression gate: a 40s dub over a 60s BGM must not truncate the mix to 40s."""
    cmd = mix_cmd(Path("bgm.wav"), Path("dub.wav"), Path("out.wav"), -12.0, pad_seconds=60.0)
    graph = cmd[cmd.index("-filter_complex") + 1]
    assert "apad=whole_dur=60.000" in graph


def test_mix_cmd_carries_kept_original_lines_as_a_third_input():
    cmd = mix_cmd(Path("bgm.wav"), Path("dub.wav"), Path("out.wav"), -12.0,
                  pad_seconds=60.0, keep_vocals=Path("keep.wav"))
    assert cmd.count("-i") == 3
    assert "keep.wav" in cmd
    graph = cmd[cmd.index("-filter_complex") + 1]
    assert "[2:a]" in graph


def test_build_mix_filtergraph_is_pure():
    assert build_mix_filtergraph(-12.0).count("volume=-12.0dB") == 1


def test_atempo_chain_clamps_out_of_range_values():
    assert atempo_chain(0.2) == ["atempo=0.9000"]
    assert atempo_chain(4.0) == ["atempo=1.2500"]
    assert atempo_chain(1.0) == ["atempo=1.0000"]


def test_atempo_chain_splits_extreme_speeds_into_legal_steps():
    chain = atempo_chain(2.5, lo=0.5, hi=3.0)
    assert chain == ["atempo=2.0", "atempo=1.2500"]
    slow = atempo_chain(0.25, lo=0.1, hi=3.0)
    assert slow == ["atempo=0.5", "atempo=0.5000"]


def test_atempo_chain_survives_bad_input():
    assert atempo_chain("garbage") == ["atempo=1.0000"]
    assert atempo_chain(None) == ["atempo=1.0000"]


def test_fit_clip_cmd_reads_real_wav_duration(tmp_path):
    src = tmp_path / "line.wav"
    with wave.open(str(src), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(16000)
        handle.writeframes(b"\x00\x00" * 16000)  # 1.0 second
    cmd = fit_clip_cmd(src, tmp_path / "fitted.wav", 2.0)
    chain = cmd[cmd.index("-filter:a") + 1]
    assert chain.startswith("atempo=")
    assert float(chain.split("=")[1]) == pytest.approx(0.9, abs=0.01)


def test_fit_clip_cmd_missing_file_degrades_to_no_stretch(tmp_path):
    cmd = fit_clip_cmd(tmp_path / "absent.wav", tmp_path / "out.wav", 3.0)
    assert cmd[cmd.index("-filter:a") + 1] == "atempo=1.0000"


def test_build_dub_batch_cmd_places_each_clip_at_offset():
    cmd = build_dub_batch_cmd([(Path("a.wav"), 0), (Path("b.wav"), 1500)], Path("mix.wav"))
    graph = cmd[cmd.index("-filter_complex") + 1]
    assert "adelay=0|0" in graph
    assert "adelay=1500|1500" in graph
    assert "amix=inputs=2" in graph


def test_build_dub_batch_cmd_rejects_empty_input():
    with pytest.raises(Exception):
        build_dub_batch_cmd([], Path("x.wav"))
