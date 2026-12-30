"""Build the wheel, install it with the locked dependencies into an empty environment and use it there.

The installed package builds an index in a file and reranks, and a second process does the same from that file.

Usage: python tools/prod/install.py    (needs `uv` on the PATH)
"""

import json
import os
import subprocess
import tempfile
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[2]
TIMEOUT_SECONDS = 600

# Counts what the script itself calls in the installed package, not what the package calls in turn.
COUNT = """
import atexit, sys

calls = []

def count(frame, event, _):
    caller = frame.f_back
    if event != "call" or caller is None or caller.f_globals.get("__name__") != "__main__":
        return
    if frame.f_globals.get("__name__", "").startswith("grounded_bridge") and frame.f_code.co_name[0] != "<":
        calls.append(frame.f_code.co_qualname)

atexit.register(lambda: print("\\nAPI calls:", len(calls)))
sys.setprofile(count)
"""
USE = """
import sys
from pathlib import Path

import grounded_bridge as gb
from grounded_bridge.testing.fakes import PhraseTagger, ScriptedModel

assert Path(gb.__file__).is_relative_to(sys.prefix), f"not the installed package: {gb.__file__}"
corpus = [
    gb.Passage("film", "The Silver Harbor", "The Silver Harbor was directed by Ada Quill."),
    gb.Passage("ship", "Silver Harbor", "A harbor for silver ships."),
    gb.Passage("person", "Ada Quill", "Ada Quill was born in Port Ellis."),
]
model = ScriptedModel(['{"chain": ["[1] The film was directed by Ada Quill."], "selected": [1]}'])
tagger = PhraseTagger({"Ada Quill": "PERSON"})
settings = gb.RerankSettings(selection_size=2)
reranker = gb.open_reranker(corpus, sys.argv[1], model, tagger, settings)
found = reranker.rerank("Where was the director of The Silver Harbor born?", corpus)
print([passage.passage_id for passage in found.passages])
"""
EXPECTED = "['film', 'person']"


class StepError(RuntimeError):
    """A command failed or printed something else than expected."""


def call(*command: str | Path, cwd: Path = REPOSITORY) -> str:
    """Run a command without this repository on the import path and return its output.

    Raises:
        StepError: With the end of the error output if it fails.
    """
    environment = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "VIRTUAL_ENV")}
    done = subprocess.run(
        list(map(str, command)), cwd=cwd, env=environment, capture_output=True, text=True, timeout=TIMEOUT_SECONDS
    )
    if done.returncode:
        raise StepError(f"{' '.join(map(str, command[:3]))} failed: {done.stderr[-2000:]}")
    return done.stdout


def run_counted(python: Path, script: str, *arguments: str | Path, cwd: Path) -> tuple[str, int]:
    """Run a script with the installed package. Returns what it printed and how often it called the package.

    Raises:
        StepError: If it fails.
    """
    printed, _, calls = call(python, "-I", "-c", COUNT + script, *arguments, cwd=cwd).rpartition("\nAPI calls: ")
    return printed, int(calls)


def install(folder: Path) -> Path:
    """Build and install into a new environment in `folder`. Returns its interpreter."""
    call("uv", "build", "--wheel", "--out-dir", folder / "dist")
    (wheel,) = (folder / "dist").glob("*.whl")
    locked = folder / "requirements.txt"
    call("uv", "export", "--frozen", "--no-dev", "--no-emit-project", "--output-file", locked)
    call("uv", "venv", folder / "environment")
    python = folder / "environment" / "bin" / "python"
    call("uv", "pip", "install", "--python", python, "--require-hashes", "--requirement", locked)
    call("uv", "pip", "install", "--python", python, "--no-deps", wheel)
    return python


def use(python: Path, folder: Path) -> int:
    """Rerank with the installed package in two separate processes. Returns the number of API calls.

    Raises:
        StepError: If a call fails or selects something else than expected.
    """
    index = folder / "entities.json"
    calls = 0
    for _ in range(2):
        printed, counted = run_counted(python, USE, index, cwd=folder)
        if printed.strip() != EXPECTED:
            raise StepError(f"the installed package selected {printed.strip()} instead of {EXPECTED}")
        calls += counted
    return calls


def main() -> int:
    """Install, use and report. Returns the exit code."""
    evidence = {"built": 0, "installed": 0, "api_calls": 0, "failures": 0}
    with tempfile.TemporaryDirectory(prefix="grounded-bridge-install-") as name:
        folder = Path(name).resolve()
        try:
            python = install(folder)
            evidence.update(built=1, installed=1)
            evidence["api_calls"] = use(python, folder)
        except StepError as error:
            print(error)
            evidence["failures"] = 1
    print("EVIDENCE " + json.dumps(evidence))
    return evidence["failures"]


if __name__ == "__main__":
    raise SystemExit(main())
