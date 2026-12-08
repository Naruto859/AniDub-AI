"""Static and runtime checks for the Colab notebook deliverable."""

import json
import pathlib
import re

import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]
NOTEBOOK = REPO / "colab" / "AniDub_AI_Colab.ipynb"


def _code_cells():
    doc = json.loads(NOTEBOOK.read_text())
    return [''.join(cell["source"]) for cell in doc["cells"] if cell["cell_type"] == "code"]


def test_notebook_json_and_cells():
    cells = _code_cells()
    assert len(cells) == 3


def test_notebook_is_ascii_and_has_no_secrets():
    blob = "\n".join(_code_cells())
    assert not re.search(r"[^\x00-\x7F]", blob)
    assert 'LLM_API_KEY = ""' in blob
    assert 'HF_TOKEN = ""' in blob
    assert "share" in blob


def test_code_cells_compile():
    shell = re.compile(r"^\s*(!\S|%%?[a-z])")
    for source in _code_cells():
        body = "\n".join("pass" if shell.match(line) else line for line in source.splitlines())
        compile(body, "cell.py", "exec")


def test_cell3_builds_with_real_gradio():
    gradio = pytest.importorskip("gradio")
    cells = _code_cells()
    patched = cells[2].replace("demo.queue().launch(**LAUNCH_KWARGS)",
                               "assert COPY_KW in ({'buttons': ['copy']}, "
                               "{'show_copy_button': True}, {})")
    import sys
    import types

    sys.path.insert(0, str(REPO / "colab"))
    module = types.ModuleType("anidub_pipeline")
    exec(compile((REPO / "colab" / "_pipeline_src.py").read_text(), "_pipeline_src.py", "exec"),
         module.__dict__)
    sys.modules["anidub_pipeline"] = module
    exec(compile(patched, "cell3.py", "exec"), {"__name__": "__main__"})
    assert gradio is not None

def test_pipeline_uses_own_interpreter():
    """The pipeline must not shell out to a bare 'python3'.

    On Colab the notebook installs its packages into the interpreter that runs
    the cells, while a bare 'python3' can resolve to /usr/bin/python3, which has
    none of them. That produced a live "No module named 'demucs'" failure.
    """
    import json

    path = pathlib.Path(__file__).resolve().parents[1] / "colab" / "AniDub_AI_Colab.ipynb"
    notebook = json.loads(path.read_text())
    source = "".join("".join(cell.get("source", [])) for cell in notebook["cells"])
    assert '"python3", \\"-m\\", \\"demucs.separate\\"' not in source
    assert "sys.executable" in source
