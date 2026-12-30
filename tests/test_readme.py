"""The programs in both READMEs are the files, and every example prints what is shown there."""

import re
import runpy
from pathlib import Path

import pytest

from grounded_bridge.adapters import claude_code_model
from grounded_bridge.app import assembly
from grounded_bridge.testing.fakes import PhraseTagger, ScriptedModel

ROOT = Path(__file__).parent.parent
EXAMPLES = [ROOT / "examples" / name for name in ("demo.py", "with_claude.py", "after_retriever.py")]
# What claude-opus-5-6 chose for the example.
REPLY = """{"chain": ["h1: [1] -> Lothair II's mother = Ermengarde of Tours",
 "h2: [3] -> Ermengarde of Tours died on 20 March 851"], "selected": [1, 3]}"""


@pytest.mark.parametrize("name", ["README.md", "README.ko.md"])
def test_examples_print_what_the_readme_shows(
    name: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    readme = (ROOT / name).read_text(encoding="utf-8")
    blocks = {
        kind: re.findall(rf"^```{kind}\n(.*?)^```", readme, re.DOTALL | re.MULTILINE) for kind in ("python", "text")
    }
    assert blocks["python"] == [EXAMPLES[place].read_text(encoding="utf-8") for place in (0, 2)]
    assert all(f"(examples/{path.name})" in readme for path in EXAMPLES)
    monkeypatch.setattr(claude_code_model, "ClaudeCodeModel", lambda *name: ScriptedModel([REPLY]))
    monkeypatch.setattr(assembly, "SpacyTagger", lambda: PhraseTagger({"Ermengarde of Tours": "PERSON"}))
    monkeypatch.setattr("sys.argv", ["with_claude.py", "claude-code"])
    monkeypatch.chdir(tmp_path)
    printed = []
    for path in EXAMPLES:
        runpy.run_path(str(path), run_name="__main__")
        printed.append(capsys.readouterr().out)
    assert printed == blocks["text"]


def test_the_retrievers_order_stands_when_the_model_fails(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        claude_code_model, "ClaudeCodeModel", lambda *name: ScriptedModel(["not in the asked form"] * 9)
    )
    monkeypatch.setattr(assembly, "SpacyTagger", lambda: PhraseTagger({"Ermengarde of Tours": "PERSON"}))
    monkeypatch.chdir(tmp_path)
    example = runpy.run_path(str(EXAMPLES[2]))
    assert example["find"]("When did Lothair II's mother die?") == example["CORPUS"]


def test_the_saved_index_is_read_at_the_next_start(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    tagger = PhraseTagger({"Ermengarde of Tours": "PERSON"})
    monkeypatch.setattr(claude_code_model, "ClaudeCodeModel", lambda *name: ScriptedModel([REPLY]))
    monkeypatch.setattr(assembly, "SpacyTagger", lambda: tagger)
    monkeypatch.chdir(tmp_path)
    runpy.run_path(str(EXAMPLES[2]))
    monkeypatch.setattr(assembly.EntityIndex, "build", lambda *corpus: pytest.fail("the index was built again"))
    runpy.run_path(str(EXAMPLES[2]))
