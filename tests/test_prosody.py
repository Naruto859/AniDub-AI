"""Prosody helpers: the reference clip decides the mood of the whole dub."""

import numpy as np

from common import exaggeration_for_line, neutral_score, prosody_stats


def _voice(f0_hz=130.0, seconds=3.0, rate=16000, wobble_hz=0.0, level_db=-12.0):
    """Synthesise a voiced, harmonic signal with optional pitch wobble."""
    t = np.arange(int(rate * seconds), dtype="float32") / rate
    if wobble_hz:
        # Slow vibrato makes the pitch trace wide, which is what anger/crying does.
        phase = 2 * np.pi * f0_hz * t + wobble_hz * np.sin(2 * np.pi * 2.0 * t)
    else:
        phase = 2 * np.pi * f0_hz * t
    signal = 0.6 * np.sin(phase) + 0.25 * np.sin(2 * phase) + 0.15 * np.sin(3 * phase)
    return (signal * (10 ** (level_db / 20.0))).astype("float32")


def test_steady_voice_scores_more_neutral_than_wobbling_voice():
    calm = prosody_stats(_voice(130.0), 16000)
    angry = prosody_stats(_voice(190.0, wobble_hz=9.0), 16000)
    assert calm and angry
    assert neutral_score(calm) < neutral_score(angry)


def test_clipping_makes_a_clip_score_worse():
    clean = prosody_stats(_voice(level_db=-18.0), 16000)
    loud = _voice(level_db=-1.0)
    clipped = prosody_stats(np.clip(loud * 3.0, -1.0, 1.0), 16000)
    assert neutral_score(clean) < neutral_score(clipped)


def test_silence_yields_no_stats():
    assert prosody_stats(np.zeros(16000, dtype="float32"), 16000) is None


def test_exaggeration_tracks_the_line_relative_to_the_reference():
    reference = {"f0_std_st": 2.0, "level_range_db": 12.0}
    calm_line = {"f0_std_st": 0.5, "level_range_db": 6.0}
    hot_line = {"f0_std_st": 8.0, "level_range_db": 26.0}
    assert exaggeration_for_line(reference, calm_line) < exaggeration_for_line(reference, hot_line)


def test_exaggeration_never_reaches_shouting_territory():
    reference = {"f0_std_st": 0.5, "level_range_db": 4.0}
    screaming = {"f0_std_st": 40.0, "level_range_db": 60.0}
    assert exaggeration_for_line(reference, screaming) <= 0.75


def test_exaggeration_falls_back_to_the_base_when_a_line_is_unmeasurable():
    assert exaggeration_for_line({"f0_std_st": 2.0}, None, base=0.5) == 0.5
