"""Config parsing, key file parsing and rotation."""

from pathlib import Path

import pytest

from anidub.config import Config, KaggleKey, load_config, parse_env_file, parse_key_csv
from anidub.kaggle_runner import KeyPool


def test_parse_env_file_handles_comments_quotes_and_export_style(tmp_path):
    env = tmp_path / ".env"
    env.write_text(
        "# comment\n"
        "LLM_MODEL=my-model\n"
        "LLM_API_KEY = 'sk-quoted'\n"
        "TARGET_LUFS=\"-16.0\"\n"
        "MAX_SEGMENTS=25  # inline comment\n"
        "\n"
        "BAD LINE WITHOUT EQUALS\n",
        encoding="utf-8",
    )
    values = parse_env_file(env)
    assert values["LLM_MODEL"] == "my-model"
    assert values["LLM_API_KEY"] == "sk-quoted"
    assert values["TARGET_LUFS"] == "-16.0"
    assert values["MAX_SEGMENTS"] == "25"
    assert "BAD LINE WITHOUT EQUALS" not in values


def test_missing_env_file_is_not_an_error(tmp_path):
    assert parse_env_file(tmp_path / "absent.env") == {}


def test_load_config_environment_overrides_file(tmp_path):
    env = tmp_path / ".env"
    env.write_text("LLM_MODEL=file-model\nKAGGLE_KEY_FILE=config/keys.csv\n", encoding="utf-8")
    cfg = load_config(env_path=env, environ={"LLM_MODEL": "env-model"})
    assert cfg.get("LLM_MODEL") == "env-model"
    assert cfg.get_int("LLM_BATCH_SEGMENTS") == 40
    assert cfg.get_float("ATEMPO_MAX") == 1.25


def test_typed_accessors_survive_garbage(tmp_path):
    cfg = Config(values={"MAX_SEGMENTS": "not-a-number", "TARGET_LUFS": ""})
    assert cfg.get_int("MAX_SEGMENTS", 7) == 7
    assert cfg.get_float("TARGET_LUFS", -16.0) == -16.0
    assert cfg.get_bool("MISSING", True) is True


def test_require_raises_for_empty_key():
    cfg = Config(values={})
    with pytest.raises(Exception):
        cfg.require("LLM_API_KEY")


def test_parse_key_csv_order_and_skips_bad_rows(tmp_path):
    path = tmp_path / "keys.csv"
    path.write_text("username,api_key,tier\n"
                    "u1,KGAT_aaa,primary\n"
                    ",KGAT_nouser,primary\n"
                    "u2,,backup\n"
                    "u3,KGAT_ccc,backup\n", encoding="utf-8")
    keys = parse_key_csv(path)
    assert [k.username for k in keys] == ["u1", "u3"]
    assert keys[1].tier == "backup"


def test_env_credentials_take_priority(tmp_path):
    env = tmp_path / ".env"
    env.write_text("KAGGLE_KEY_FILE=%s\n" % (tmp_path / "keys.csv"), encoding="utf-8")
    (tmp_path / "keys.csv").write_text("username,api_key,tier\nu1,KGAT_aaa,primary\n",
                                       encoding="utf-8")
    cfg = load_config(env_path=env, environ={"KAGGLE_USERNAME": "envuser",
                                             "KAGGLE_KEY": "KGAT_env"})
    assert cfg.keys[0].username == "envuser"
    assert cfg.keys[0].tier == "env"


def test_key_pool_rotation_is_bounded():
    pool = KeyPool([KaggleKey("a", "k1"), KaggleKey("b", "k2")])
    assert pool.current().username == "a"
    assert pool.rotate("quota").username == "b"
    assert pool.rotate("quota") is None
    assert len(pool.failed) == 2


def test_masked_key_never_leaks_secret():
    key = KaggleKey("u", "KGAT_verysecretvalue")
    assert "verysecret" not in key.masked()


def test_describe_reports_secret_presence_not_value():
    cfg = Config(values={"LLM_API_KEY": "sk-supersecret", "TTS_MODEL": "x"})
    joined = "\n".join(cfg.describe())
    assert "supersecret" not in joined
    assert "LLM_API_KEY" in joined


def test_parse_key_csv_without_header():
    from anidub.config import parse_key_csv
    import tempfile, os
    fd, path = tempfile.mkstemp(suffix=".csv")
    os.write(fd, b"alice,KGAT_aaa,primary\n# comment\n\nbob,KGAT_bbb\n")
    os.close(fd)
    try:
        keys = parse_key_csv(__import__("pathlib").Path(path))
    finally:
        os.unlink(path)
    assert [(k.username, k.tier) for k in keys] == [("alice", "primary"), ("bob", "primary")]


def test_parse_key_csv_with_header():
    from anidub.config import parse_key_csv
    import tempfile, os
    fd, path = tempfile.mkstemp(suffix=".csv")
    os.write(fd, b"username,api_key,tier\ncarol,KGAT_ccc,backup\n")
    os.close(fd)
    try:
        keys = parse_key_csv(__import__("pathlib").Path(path))
    finally:
        os.unlink(path)
    assert [(k.username, k.tier) for k in keys] == [("carol", "backup")]
