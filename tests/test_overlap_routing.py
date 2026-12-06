"""Overlap detection, speaker attribution and reference-clip selection (pure logic)."""

import pytest

from common import (assign_speaker, find_overlaps, overlap_for_segment, pick_reference_clips)

TURNS = [
    {"start": 0.0, "end": 2.0, "speaker": "SPEAKER_00"},
    {"start": 1.5, "end": 3.5, "speaker": "SPEAKER_01"},
    {"start": 5.0, "end": 9.0, "speaker": "SPEAKER_00"},
    {"start": 5.2, "end": 6.0, "speaker": "SPEAKER_01"},
    {"start": 10.0, "end": 12.0, "speaker": "SPEAKER_01"},
]


def test_find_overlaps_flags_only_simultaneous_different_speakers():
    overlaps = find_overlaps(TURNS)
    assert len(overlaps) == 2
    assert overlaps[0]["start"] == 1.5 and overlaps[0]["end"] == 2.0
    assert overlaps[0]["speakers"] == ["SPEAKER_00", "SPEAKER_01"]
    assert overlaps[1]["start"] == 5.2 and overlaps[1]["end"] == 6.0


def test_find_overlaps_ignores_same_speaker_and_tiny_slivers():
    turns = [{"start": 0.0, "end": 4.0, "speaker": "SPEAKER_00"},
             {"start": 1.0, "end": 2.0, "speaker": "SPEAKER_00"},
             {"start": 3.99, "end": 4.5, "speaker": "SPEAKER_01"}]
    assert find_overlaps(turns) == []


def test_find_overlaps_merges_adjacent_identical_windows():
    turns = [{"start": 0.0, "end": 3.0, "speaker": "SPEAKER_00"},
             {"start": 0.0, "end": 3.0, "speaker": "SPEAKER_01"},
             {"start": 0.0, "end": 3.0, "speaker": "SPEAKER_02"}]
    overlaps = find_overlaps(turns)
    assert len(overlaps) == 1
    assert overlaps[0]["speakers"] == ["SPEAKER_00", "SPEAKER_01", "SPEAKER_02"]


def test_find_overlaps_handles_empty_input():
    assert find_overlaps([]) == []


def test_assign_speaker_picks_largest_temporal_overlap():
    segment = {"start": 1.6, "end": 3.4}
    assert assign_speaker(segment, TURNS) == "SPEAKER_01"


def test_assign_speaker_falls_back_when_no_turns_match():
    assert assign_speaker({"start": 40.0, "end": 41.0}, TURNS) == "SPEAKER_00"
    assert assign_speaker({"start": 40.0, "end": 41.0}, TURNS, "SPEAKER_09") == "SPEAKER_09"


def test_overlap_for_segment_true_and_false():
    overlaps = find_overlaps(TURNS)
    assert overlap_for_segment({"start": 1.0, "end": 2.5}, overlaps) is True
    assert overlap_for_segment({"start": 6.5, "end": 7.5}, overlaps) is False


def test_pick_reference_clips_skips_overlap_and_too_short():
    segments = [
        {"id": 0, "start": 1.0, "end": 2.0, "speaker": "SPEAKER_00", "text": "short"},
        {"id": 1, "start": 1.5, "end": 2.7, "speaker": "SPEAKER_00", "text": "inside overlap"},
        {"id": 2, "start": 20.0, "end": 28.0, "speaker": "SPEAKER_00", "text": "best eight sec"},
        {"id": 3, "start": 30.0, "end": 37.0, "speaker": "SPEAKER_01", "text": "other speaker"},
    ]
    best = pick_reference_clips(segments, find_overlaps(TURNS))
    assert best["SPEAKER_00"]["segment_id"] == 2
    assert best["SPEAKER_01"]["segment_id"] == 3


def test_pick_reference_clips_prefers_closest_to_eight_seconds():
    segments = [
        {"id": 0, "start": 100.0, "end": 110.0, "speaker": "SPEAKER_00", "text": "ten"},
        {"id": 1, "start": 120.0, "end": 128.0, "speaker": "SPEAKER_00", "text": "eight"},
    ]
    best = pick_reference_clips(segments, [])
    assert best["SPEAKER_00"]["segment_id"] == 1


def test_pick_reference_clips_returns_empty_when_nothing_qualifies():
    assert pick_reference_clips([{"id": 0, "start": 0.0, "end": 1.0,
                                  "speaker": "SPEAKER_00"}], []) == {}
