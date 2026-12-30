"""Generated file: do not edit by hand.

Every argument of every public call gets wrong values and has to be refused by an error that names it. One right call of each
is in tools/prod/arg_examples.py. _arguments.py is the check (standard library only).
"""
import importlib.util
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PACKAGES = ["grounded_bridge"]


def _checker():
    spec = importlib.util.spec_from_file_location("_repository_arguments", HERE / "_arguments.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve annotations through sys.modules
    spec.loader.exec_module(module)
    return module


def test_every_public_call_refuses_wrong_arguments_by_name():
    env = {**os.environ, "PYTHONPATH": str(ROOT / 'src')}
    errors, _ = _checker().check(ROOT, sys.executable, env, PACKAGES)
    assert errors == [], "\n".join(errors)
