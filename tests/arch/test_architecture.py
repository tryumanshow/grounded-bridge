"""Generated file: do not edit by hand.

The import structure this repository promises: the units, the directions between them,
and the limits in architecture.json. _arch.py is the checker
(standard library only), so this test needs nothing but pytest.
"""
import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def _checker():
    spec = importlib.util.spec_from_file_location("_repository_arch", HERE / "_arch.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(module)
    return module


def test_architecture_keeps_its_declaration():
    checker = _checker()
    declared = json.loads((HERE / "architecture.json").read_text(encoding="utf-8"))
    errors, _ = checker.check(ROOT, declared["architecture"], frozenset(declared["forbidden"]))
    assert errors == [], "\n".join(errors)
