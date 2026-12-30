"""Spec of the rows beside the prompts: HotpotQA, answer scores, backbone, documentation."""

import importlib
import inspect
import json
import os
import pkgutil
import re
import subprocess
import sys
from pathlib import Path

import pytest

# --- Table 3, HotpotQA


def test_hotpotqa_keeps_every_question_and_passage(tmp_path):
    """Table 3 "multi-hop 2 1,000 9,811": two hops, 1,000 questions, 9,811 passages."""
    from grounded_bridge.evaluation.questions import load_wikipedia_benchmark

    corpus = [{"title": f"Title {n}", "text": f"Sentence about {n}."} for n in range(9811)]
    questions = []
    for n in range(1000):
        pair = [corpus[2 * n], corpus[2 * n + 1]]
        questions.append(
            {
                "_id": f"q{n}",
                "question": f"Question {n}?",
                "answer": f"answer {n}",
                "type": "bridge",
                "level": "hard",
                "supporting_facts": [[passage["title"], 0] for passage in pair],
                "context": [[passage["title"], [passage["text"]]] for passage in pair],
            }
        )
    (tmp_path / "hotpotqa.json").write_text(json.dumps(questions), encoding="utf-8")
    (tmp_path / "hotpotqa_corpus.json").write_text(json.dumps(corpus), encoding="utf-8")

    benchmark = load_wikipedia_benchmark(tmp_path / "hotpotqa.json", tmp_path / "hotpotqa_corpus.json")

    assert len(benchmark.questions) == 1000
    assert [(p.title, p.text) for p in benchmark.corpus] == [(p["title"], p["text"]) for p in corpus]
    titles = {passage.passage_id: passage.title for passage in benchmark.corpus}
    assert len(titles) == 9811
    for n, question in enumerate(benchmark.questions):
        assert question.text == f"Question {n}?"
        assert question.answers == (f"answer {n}",)
        assert question.kind == "bridge"
        assert {titles[gold] for gold in question.gold_ids} == {f"Title {2 * n}", f"Title {2 * n + 1}"}


# --- SQuAD normalization


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("North Holland", "north holland"),
        ("The Beatles, a band and an act", "beatles band and act"),
        ("U.S. well-known", "us wellknown"),
        ("  many \t spaces\nhere ", "many spaces here"),
        ("theater another Ana", "theater another ana"),
        ("t.h.e. end", "end"),
        ("1,000", "1000"),
        ("Café – Bar", "café – bar"),
        ("The", ""),
        ("", ""),
    ],
)
def test_normalization_of_squad(text, expected):
    """§5 "with standard SQuAD normalization": case, punctuation, articles, spaces."""
    from grounded_bridge.evaluation.answer_scores import normalize_answer

    assert normalize_answer(text) == expected


@pytest.mark.parametrize(
    ("prediction", "answers", "exact", "f1"),
    [
        ("The North Holland!", ["north holland"], 1.0, 1.0),
        ("the cat sat", ["cat sat down"], 0.0, 0.8),
        ("cat cat", ["cat"], 0.0, 2 / 3),
        ("sat cat", ["cat sat"], 0.0, 1.0),
        ("yes it is", ["yes"], 0.0, 0.5),
        ("dog", ["cat"], 0.0, 0.0),
        ("", ["cat"], 0.0, 0.0),
        ("New York City", ["Boston", "New York", "York"], 0.0, 0.8),
        ("York", ["New York", "York"], 1.0, 1.0),
    ],
)
def test_exact_match_and_f1_after_normalization(prediction, answers, exact, f1):
    """§5 "QA F1/EM with standard SQuAD normalization": best over the answers."""
    from grounded_bridge.evaluation.answer_scores import exact_match, f1_score

    assert exact_match(prediction, answers) == exact
    assert f1_score(prediction, answers) == pytest.approx(f1)


# --- the backbone


def test_default_model_is_claude_and_the_paper_model_is_named(monkeypatch):
    """Appendix B: the default model is Claude, the paper model has the same contract (our reading of §5)."""
    from grounded_bridge.adapters.claude_model import ClaudeModel
    from grounded_bridge.adapters.openai_model import OpenAIModel
    from grounded_bridge.core.config import DEFAULT_CLAUDE_MODEL, PAPER_MODEL
    from grounded_bridge.core.contracts import LanguageModel

    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-a-key")
    default = ClaudeModel()
    paper = OpenAIModel(PAPER_MODEL, base_url="http://127.0.0.1:9/v1")
    assert DEFAULT_CLAUDE_MODEL.startswith("claude-")
    assert DEFAULT_CLAUDE_MODEL in default.name
    assert "Qwen2.5-14B" in PAPER_MODEL
    assert PAPER_MODEL in paper.name
    assert isinstance(default, LanguageModel)
    assert isinstance(paper, LanguageModel)


def test_one_model_serves_reranker_and_reader():
    """Appendix B "Grounded Bridge reranking call (Stage 1) and the reader" use one backbone."""
    from grounded_bridge.core.passages import Passage
    from grounded_bridge.evaluation.reader import Reader
    from grounded_bridge.index.entity_index import EntityIndex
    from grounded_bridge.method.reranker import GroundedBridgeReranker
    from grounded_bridge.testing.fakes import PhraseTagger, ScriptedModel

    pool = [Passage("a", "Castricum", "A town in North Holland."), Passage("b", "Remkes", "A politician.")]
    tagger = PhraseTagger({"North Holland": "GPE"})
    model = ScriptedModel(
        [
            '{"chain":["h1: [1] -> North Holland", "h2: [2] -> Johan Remkes"], "selected":[1,2]}',
            "Thought: Remkes was in charge. Answer: Johan Remkes",
        ]
    )
    selection = GroundedBridgeReranker(model, EntityIndex.build(pool, tagger), tagger).rerank("Who led it?", pool)
    answer = Reader(model).answer("Who led it?", selection.passages)
    assert selection.passages == tuple(pool)
    assert "Johan Remkes" in answer.text
    assert (selection.usage.calls, answer.usage.calls, len(model.requests)) == (1, 1, 2)


# --- the documented interface


def public_names():
    """Every class and function that a module of the package offers, with the module."""
    import grounded_bridge

    for found in pkgutil.walk_packages(grounded_bridge.__path__, "grounded_bridge."):
        if found.name.endswith("__main__"):
            continue
        module = importlib.import_module(found.name)
        for name in getattr(module, "__all__", ()):
            offered = getattr(module, name)
            if inspect.isclass(offered) or inspect.isfunction(offered):
                yield f"{found.name}.{name}", offered


def callables_of(label, offered):
    """The function itself, or the constructor and public methods that a class defines."""
    if inspect.isfunction(offered):
        yield label, offered
        return
    for name, member in vars(offered).items():
        function = member.fget if isinstance(member, property) else getattr(member, "__func__", member)
        written_here = inspect.isfunction(function) and function.__module__ == offered.__module__
        if written_here and (name == "__init__" or not name.startswith("_")):
            yield f"{label}.{name}", function


def test_every_public_name_has_a_docstring():
    """Library use: "Every public name has a docstring and type annotations"."""
    names = dict(public_names())
    assert "grounded_bridge.prompts.selection_prompts.bridge_request" in names
    missing = []
    for label, offered in names.items():
        written = offered.__doc__ or ""
        # a dataclass without a docstring gets its signature as one
        if not written.strip() or written.startswith(f"{offered.__name__}("):
            missing.append(label)
        for part, function in callables_of(label, offered):
            if not part.endswith(".__init__") and not (function.__doc__ or "").strip():
                missing.append(part)
    assert missing == []


def test_every_public_name_has_type_annotations():
    """Library use: "a docstring and type annotations"."""
    missing = []
    for label, offered in public_names():
        for part, function in callables_of(label, offered):
            signature = inspect.signature(function)
            if signature.return_annotation is inspect.Signature.empty:
                missing.append(f"{part} -> ?")
            for place, parameter in enumerate(signature.parameters.values()):
                bound = place == 0 and parameter.name in ("self", "cls")
                if not bound and parameter.annotation is inspect.Parameter.empty:
                    missing.append(f"{part}({parameter.name})")
    assert missing == []


def test_readme_example_runs_in_a_new_process(tmp_path):
    """Library use: "call the main entry points with a short runnable example", offline."""
    import grounded_bridge

    readme = Path(grounded_bridge.__file__).parents[2] / "README.md"
    blocks = re.findall(r"^```python\n(.*?)^```", readme.read_text(encoding="utf-8"), re.DOTALL | re.MULTILINE)
    offline = [block for block in blocks if "grounded_bridge.testing" in block and ".rerank(" in block]
    assert offline, "no example in the README reranks with the stand-ins of grounded_bridge.testing"
    script = tmp_path / "example.py"
    script.write_text(offline[0], encoding="utf-8")
    environment = {name: setting for name, setting in os.environ.items() if not name.endswith("_API_KEY")}
    out = subprocess.run(
        [sys.executable, str(script)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        cwd=tmp_path,
        env=environment,
    )
    assert out.returncode == 0, out.stderr
