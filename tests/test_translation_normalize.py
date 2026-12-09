"""Regression tests for the stage-5 translation normalizer (Ciel, 2026-12-09)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kaggle_worker"))

from common import normalize_translation_items, validate_translation_payload  # noqa: E402


def test_missing_keep_original_derived_from_hindi():
    items = [{"id": 1, "hindi": "नमस्ते"}, {"id": 2, "hindi": ""}]
    out = normalize_translation_items(items)
    assert out[0]["keep_original"] is False
    assert out[1]["keep_original"] is True
    ok, errors = validate_translation_payload(out, [1, 2])
    assert ok, errors


def test_missing_hindi_becomes_keep_original():
    items = [{"id": 3, "keep_original": True}]
    out = normalize_translation_items(items)
    assert out[0]["hindi"] == ""
    ok, errors = validate_translation_payload(out, [3])
    assert ok, errors


def test_missing_exaggeration_defaults():
    items = [{"id": 4, "hindi": "स्वागत है", "keep_original": False}]
    out = normalize_translation_items(items)
    assert out[0]["exaggeration"] == 0.5
    ok, errors = validate_translation_payload(out, [4])
    assert ok, errors


def test_string_keep_original_coerced():
    items = [{"id": 5, "hindi": "अरे!", "keep_original": "false"}]
    out = normalize_translation_items(items)
    assert out[0]["keep_original"] is False
    ok, errors = validate_translation_payload(out, [5])
    assert ok, errors


def test_explicit_true_clears_hindi():
    items = [{"id": 6, "hindi": "हा हा", "keep_original": True}]
    out = normalize_translation_items(items)
    assert out[0]["hindi"] == ""


def test_non_list_passthrough():
    assert normalize_translation_items("nope") == "nope"


def test_bad_items_still_rejected():
    items = normalize_translation_items([{"hindi": "x"}])  # no id at all
    ok, errors = validate_translation_payload(items, [7])
    assert not ok
