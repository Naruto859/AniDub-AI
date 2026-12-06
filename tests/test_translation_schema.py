"""Stage 5 schema: the LLM contract this pipeline depends on."""

import json

import pytest

import stage5_translate as s5
from common import clamp_exaggeration, looks_like_hindi, validate_translation_payload


def _good():
    return [
        {"id": 0, "hindi": "kya baat hai", "keep_original": False, "exaggeration": 0.5},
        {"id": 1, "hindi": "", "keep_original": True, "exaggeration": 0.85},
    ]


def test_accepts_well_formed_payload():
    ok, errors = validate_translation_payload(_good(), [0, 1])
    assert ok, errors


def test_rejects_missing_field():
    payload = [{"id": 0, "hindi": "x", "exaggeration": 0.5}]
    ok, errors = validate_translation_payload(payload, [0])
    assert not ok
    assert any("keep_original" in e for e in errors)


def test_rejects_missing_segment_id():
    ok, errors = validate_translation_payload(_good(), [0, 1, 2])
    assert not ok
    assert any("missing id 2" in e for e in errors)


def test_rejects_duplicate_ids():
    payload = _good() + [_good()[0]]
    ok, errors = validate_translation_payload(payload, [0, 1])
    assert not ok
    assert any("duplicate" in e for e in errors)


def test_rejects_empty_hindi_when_not_kept_original():
    payload = [{"id": 0, "hindi": "   ", "keep_original": False, "exaggeration": 0.5}]
    ok, errors = validate_translation_payload(payload, [0])
    assert not ok


def test_rejects_non_boolean_keep_original():
    payload = [{"id": 0, "hindi": "x", "keep_original": "true", "exaggeration": 0.5}]
    ok, errors = validate_translation_payload(payload, [0])
    assert not ok


def test_rejects_out_of_range_exaggeration():
    payload = [{"id": 0, "hindi": "x", "keep_original": False, "exaggeration": 1.4}]
    ok, errors = validate_translation_payload(payload, [0])
    assert not ok


def test_rejects_non_list_payload():
    ok, errors = validate_translation_payload({"lines": []}, [0])
    assert not ok


def test_clamp_exaggeration_bounds_and_garbage():
    assert clamp_exaggeration(0.85) == 0.85
    assert clamp_exaggeration(-3) == 0.0
    assert clamp_exaggeration(9) == 1.0
    assert clamp_exaggeration("bad", 0.5) == 0.5
    assert clamp_exaggeration(None, 0.3) == 0.3


def test_looks_like_hindi_detects_devanagari():
    assert looks_like_hindi("\u0928\u092e\u0938\u094d\u0924\u0947")
    assert not looks_like_hindi("hello there")


def test_parse_response_handles_bare_list_fence_and_wrapper():
    body = json.dumps(_good())
    assert len(s5.parse_response(body)) == 2
    assert len(s5.parse_response("```json\n%s\n```" % body)) == 2
    assert len(s5.parse_response(json.dumps({"lines": _good()}))) == 2


def test_parse_response_rejects_non_json():
    with pytest.raises(Exception):
        s5.parse_response("sorry, I cannot do that")


def test_build_request_is_json_mode_with_all_ids():
    segments = [{"id": 3, "speaker": "SPEAKER_00", "start": 1.0, "end": 2.5, "text": "hi"}]
    payload = s5.build_request(segments, "model-x")
    assert payload["response_format"]["type"] == "json_object"
    assert payload["model"] == "model-x"
    user = payload["messages"][1]["content"]
    assert '"id": 3' in user and '"duration": 1.5' in user


def test_system_prompt_mentions_keep_original_and_exaggeration():
    assert "keep_original" in s5.SYSTEM_PROMPT
    assert "exaggeration" in s5.SYSTEM_PROMPT
