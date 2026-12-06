"""CLI parsing and wiring, without touching Kaggle or ffmpeg."""

import pytest

from anidub import cli


def test_dub_defaults():
    args = cli.build_parser().parse_args(["dub", "--input", "ep1.mp4"])
    assert args.command == "dub"
    assert args.lang == "auto"
    assert args.target == "hi"
    assert args.dry_run is False
    assert args.max_segments == 0


def test_dub_url_input_and_flags():
    args = cli.build_parser().parse_args([
        "dub", "--input", "https://example.com/ep.mp4", "--lang", "ja",
        "--out", "/tmp/o.mp4", "--max-segments", "12", "--dry-run"])
    assert args.input.startswith("https://")
    assert args.lang == "ja"
    assert args.max_segments == 12
    assert args.dry_run is True


def test_lang_choices_are_restricted():
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["dub", "--input", "x.mp4", "--lang", "hi"])


def test_missing_input_is_a_usage_error():
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["dub"])


def test_status_requires_job():
    args = cli.build_parser().parse_args(["status", "--job", "abc"])
    assert args.job == "abc"
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["status"])


def test_check_command_and_help_parse():
    assert cli.build_parser().parse_args(["check"]).command == "check"
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["--help"])


def test_job_config_hides_nothing_secret_from_caller():
    cfg = _fake_config()
    args = cli.build_parser().parse_args(["dub", "--input", "a.mp4", "--lang", "zh"])
    payload = cli._job_config(cfg, args, "final_hi.mp4")
    assert payload["source_lang"] == "zh"
    assert payload["output_name"] == "final_hi.mp4"
    assert payload["atempo_min"] == 0.9 and payload["atempo_max"] == 1.25


def test_resolve_input_rejects_missing_file(tmp_path):
    with pytest.raises(Exception):
        cli._resolve_input(str(tmp_path / "nope.mp4"), tmp_path)


def _fake_config():
    from anidub.config import Config

    return Config(values={"TTS_MODEL": "ResembleAI/chatterbox", "LLM_MODEL": "m",
                          "ATEMPO_MIN": "0.9", "ATEMPO_MAX": "1.25",
                          "LLM_API_KEY": "sk-hidden", "TTS_EXAGGERATION_DEFAULT": "0.5"})
