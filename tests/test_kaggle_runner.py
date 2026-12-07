"""Kaggle runner helpers: owner detection and readable CLI errors."""

import subprocess

import pytest

from anidub import kaggle_runner as runner
from anidub.config import KaggleKey


def test_clean_cli_output_drops_progress_bars():
    raw = (
        "  0%|          | 0.00/18.5k [00:00<?, ?B/s]\n"
        "100%|##########| 18.5k/18.5k [00:00<00:00, 40.7kB/s]\n"
        "Dataset creation error: You are not allowed to create a dataset as this owner\n"
    )
    cleaned = runner._clean_cli_output(raw)
    assert "not allowed to create a dataset" in cleaned
    assert "%|" not in cleaned
    assert "kB/s" not in cleaned


def test_clean_cli_output_keeps_plain_lines():
    assert runner._clean_cli_output("403 Client Error: Forbidden") == "403 Client Error: Forbidden"


def test_key_owner_reads_account_from_private_listing(monkeypatch):
    runner._OWNER_CACHE.clear()
    key = KaggleKey("label_only", "KGAT_token", "primary")

    class Proc:
        stdout = "ref,title,size\nredzoneqw/anidub-jobs,AniDub job bundle,388000\n"

    monkeypatch.setattr(runner, "_cli", lambda args, k, timeout=120: Proc())
    assert runner.key_owner(key) == "redzoneqw"
    assert runner._OWNER_CACHE["KGAT_token"] == "redzoneqw"


def test_key_owner_falls_back_to_csv_label(monkeypatch):
    runner._OWNER_CACHE.clear()
    key = KaggleKey("csv_label", "KGAT_other", "primary")

    class Proc:
        stdout = "ref,title,size\n"

    monkeypatch.setattr(runner, "_cli", lambda args, k, timeout=120: Proc())
    assert runner.key_owner(key) == "csv_label"


def test_key_owner_falls_back_on_error(monkeypatch):
    runner._OWNER_CACHE.clear()
    key = KaggleKey("csv_label", "KGAT_bad", "primary")

    def boom(args, k, timeout=120):
        raise runner.KaggleError("401 Unauthorized")

    monkeypatch.setattr(runner, "_cli", boom)
    assert runner.key_owner(key) == "csv_label"


def test_push_dataset_creates_when_version_missing(monkeypatch):
    calls = []

    def fake_cli(args, key, timeout=900):
        calls.append(list(args))
        if args[:2] == ["datasets", "version"]:
            raise runner.KaggleError("404 Not Found")
        return subprocess.CompletedProcess(args, 0, "created", "")

    monkeypatch.setattr(runner, "_cli", fake_cli)
    runner.push_dataset(runner.Path("/tmp/unused"), KaggleKey("u", "KGAT_x"), update=True)
    assert calls[0][:2] == ["datasets", "version"]
    assert calls[-1][:2] == ["datasets", "create"]


def test_build_kernel_dir_writes_valid_python(tmp_path):
    import ast
    job = tmp_path / "job"
    runner.build_kernel_dir(job, "owner", "worker", "jobs", "NvidiaTeslaP100")
    code = (job / "kernel" / "main.py").read_text()
    ast.parse(code)  # raises SyntaxError if the template is broken
    assert "/kaggle/input" in code
    assert "job_config.json" in code
    assert "[bootstrap]" in code
    assert "sys.path.insert(0, str(WORKER))" in code
