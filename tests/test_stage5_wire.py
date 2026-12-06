"""Stage 5 wire-shape support: OpenAI chat completions and Anthropic messages."""

import json

import pytest

import stage5_translate as s5

SEGMENTS = [
    {"id": 0, "speaker": "SPEAKER_00", "start": 0.0, "end": 2.0, "text": "attack now!"},
    {"id": 1, "speaker": "SPEAKER_01", "start": 2.0, "end": 3.0, "text": "(screams)"},
]


def test_chat_request_uses_system_message_and_json_mode():
    payload = s5.build_request(SEGMENTS, "m")
    assert payload["response_format"] == {"type": "json_object"}
    assert payload["messages"][0]["role"] == "system"


def test_anthropic_request_moves_system_out_of_messages():
    payload = s5.build_request(SEGMENTS, "claude-x", "anthropic_messages")
    assert payload["system"] == s5.SYSTEM_PROMPT
    assert [m["role"] for m in payload["messages"]] == ["user"]
    assert payload["max_tokens"] > 0
    assert "response_format" not in payload


@pytest.mark.parametrize("base,expected", [
    ("https://api.openai.com/v1", "https://api.openai.com/v1/chat/completions"),
    ("https://api.openai.com/v1/", "https://api.openai.com/v1/chat/completions"),
    ("https://host.example", "https://host.example/v1/chat/completions"),
])
def test_request_target_chat_shape(base, expected):
    assert s5.request_target(base, "chat_completions") == expected


@pytest.mark.parametrize("base,expected", [
    ("https://gw.example", "https://gw.example/v1/messages"),
    ("https://gw.example/v1", "https://gw.example/v1/messages"),
    ("https://gw.example/v1/messages", "https://gw.example/v1/messages"),
])
def test_request_target_anthropic_shape(base, expected):
    assert s5.request_target(base, "anthropic_messages") == expected


def test_headers_differ_per_shape():
    chat = s5.request_headers("k", "chat_completions")
    anth = s5.request_headers("k", "anthropic_messages")
    assert chat["Authorization"] == "Bearer k"
    assert anth["x-api-key"] == "k" and anth["anthropic-version"] == "2023-06-01"
    assert "Authorization" not in anth


def test_extract_content_reads_both_envelopes():
    chat = json.dumps({"choices": [{"message": {"content": "{\"lines\": []}"}}]})
    anth = json.dumps({"content": [{"type": "text", "text": "{\"lines\": []}"}]})
    assert s5.extract_content(chat, "chat_completions") == '{"lines": []}'
    assert s5.extract_content(anth, "anthropic_messages") == '{"lines": []}'


def test_extract_content_rejects_bad_envelopes():
    with pytest.raises(Exception):
        s5.extract_content("not json", "chat_completions")
    with pytest.raises(Exception):
        s5.extract_content(json.dumps({"content": []}), "anthropic_messages")
    with pytest.raises(Exception):
        s5.extract_content(json.dumps({"nope": 1}), "chat_completions")
