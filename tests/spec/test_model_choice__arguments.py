"""Spec: public functions name the argument they refuse."""

import math
import re
from importlib import import_module

import pytest
from helpers_model_choice import QUESTION, make_kit, make_pool, make_settings

NAN = math.nan
INF = math.inf

# Every target: where it is, and valid arguments made from a kit. A place that starts with a dot is in the kit.
TARGETS = {
    "listwise": ("baselines.model_choice:ListwiseReranker", lambda k: {"model": k.model, "settings": None}),
    "coverage": ("baselines.model_choice:CoverageSelector", lambda k: {"model": k.model, "settings": None}),
    "relevance": ("baselines.relevance:RelevanceReranker", lambda k: {"scorer": k.scorer, "settings": None}),
    "order": ("baselines.retriever_order:RetrieverOrder", lambda k: {"settings": None}),
    "relevance_scores": (
        "baselines.relevance:relevance_scores",
        lambda k: {"scorer": k.scorer, "query": QUESTION, "passages": k.pool},
    ),
    "utility_scores": (
        "baselines.relevance:utility_scores",
        lambda k: {"scorer": k.scorer, "query": QUESTION, "bridges": ["Town 2"], "passages": k.pool},
    ),
    "settings": ("helpers", lambda k: {}),
    "usage": ("core.contracts:TokenUsage", lambda k: {}),
    "request": ("core.contracts:ModelRequest", lambda k: {"system": "Rank.", "prompt": "Rank these."}),
    "reply": ("core.contracts:ModelReply", lambda k: {"text": "[1]", "usage": k.usage}),
    "passage": ("core.passages:Passage", lambda k: {"passage_id": "p1", "title": "", "text": "Mills."}),
    "check_pool": ("core.passages:check_pool", lambda k: {"pool": k.pool, "pool_size": 50}),
    "normalize_entity": ("index.entities:normalize_entity", lambda k: {"text": "Town 1"}),
    "keep_entities": ("index.entities:keep_entities", lambda k: {"mentions": k.mentions}),
    "index": ("index.entity_index:EntityIndex", lambda k: {"entities": {"p1": ["town 1"]}, "tagger_name": "phrases"}),
    "index.build": ("index.entity_index:EntityIndex.build", lambda k: {"corpus": k.pool, "tagger": k.tagger}),
    "index.load": ("index.entity_index:EntityIndex.load", lambda k: {}),
    "index.save": (".index.save", lambda k: {}),
    "index.entities_of": (".index.entities_of", lambda k: {}),
    "index.document_frequency": (".index.document_frequency", lambda k: {}),
    "parse_chain": ("method.chain:parse_chain", lambda k: {}),
    "chain.cited_numbers": (".chain.cited_numbers", lambda k: {}),
    "chain.base_numbers": (".chain.base_numbers", lambda k: {"pool_size": 6, "selection_size": 5}),
    "gate_bridges": (
        "method.grounding:gate_bridges",
        lambda k: {"entities": ["town 1"], "index": k.index, "max_document_frequency": 5},
    ),
    "grounded_passages": (
        "method.grounding:grounded_passages",
        lambda k: {
            "pool": k.pool,
            "base": k.pool[:2],
            "bridges": ["town 3"],
            "index": k.index,
            "max_inserted": 1,
        },
    ),
    "fill_selection": (
        "method.grounding:fill_selection",
        lambda k: {"chosen": k.pool[:2], "pool": k.pool, "selection_size": 5},
    ),
    "gbr": (
        "method.reranker:GroundedBridgeReranker",
        lambda k: {"model": k.model, "index": k.index, "tagger": k.tagger, "settings": None},
    ),
    "gbr.rerank": (".reranker.rerank", lambda k: {"query": QUESTION, "pool": k.pool}),
    "gbr.reason": (".reranker.reason", lambda k: {"query": QUESTION, "pool": k.pool}),
    "gbr.select": (".reranker.select", lambda k: {"reasoning": k.reasoning, "pool": k.pool, "settings": None}),
    "open_reranker": (
        "app.assembly:open_reranker",
        lambda k: {"corpus": k.pool, "index_file": None, "model": k.model, "tagger": k.tagger, "settings": None},
    ),
    "candidate_block": (
        "prompts.selection_prompts:candidate_block",
        lambda k: {"pool": k.pool, "candidate_characters": 200},
    ),
    "bridge_request": (
        "prompts.selection_prompts:bridge_request",
        lambda k: {"query": QUESTION, "pool": k.pool, "candidate_characters": 200},
    ),
    "permutation_request": (
        "prompts.selection_prompts:permutation_request",
        lambda k: {"query": QUESTION, "pool": k.pool, "candidate_characters": 200},
    ),
    "set_selection_request": (
        "prompts.selection_prompts:set_selection_request",
        lambda k: {"query": QUESTION, "pool": k.pool, "candidate_characters": 200},
    ),
    "read_request": ("prompts.reader_prompts:read_request", lambda k: {"question": QUESTION, "passages": k.pool}),
    "next_hop_request": (
        "prompts.reader_prompts:next_hop_request",
        lambda k: {"question": QUESTION, "passages": k.pool, "thoughts": []},
    ),
    "retriever": (
        "retrieval.dense:DenseRetriever",
        lambda k: {"corpus": k.pool, "encoder": k.encoder, "vectors": None},
    ),
    "normalize_answer": ("evaluation.answer_scores:normalize_answer", lambda k: {}),
    "exact_match": ("evaluation.answer_scores:exact_match", lambda k: {"prediction": "2", "answers": ["2"]}),
    "f1_score": ("evaluation.answer_scores:f1_score", lambda k: {"prediction": "2", "answers": ["2"]}),
    "evaluate": (
        "evaluation.benchmark:evaluate_reranker",
        lambda k: {"reranker": k.reranker, "questions": k.questions, "pools": k.pools},
    ),
    "summarize": ("evaluation.benchmark:summarize", lambda k: {"results": k.results}),
    "compare": ("evaluation.benchmark:compare_methods", lambda k: {"first": k.results, "second": k.results}),
    "control_bridges": (
        "evaluation.bridge_probe:control_bridges",
        lambda k: {"questions": k.questions, "index": k.index, "tagger": k.tagger},
    ),
    "probe": (
        "evaluation.bridge_probe:probe_bridges",
        lambda k: {
            "questions": k.questions,
            "pools": k.pools,
            "scorer": k.scorer,
            "index": k.index,
            "tagger": k.tagger,
        },
    ),
    "overlap": ("evaluation.diagnosis:lexical_overlap", lambda k: {"question": QUESTION, "passage": "Mills."}),
    "diagnose": ("evaluation.diagnosis:diagnose_pools", lambda k: {"questions": k.questions, "pools": k.pools}),
    "hop_positions": ("evaluation.diagnosis:hop_positions", lambda k: {"questions": k.questions, "pools": k.pools}),
    "interleaved": (
        "evaluation.interleaved:InterleavedSearch",
        lambda k: {"model": k.model, "search": lambda query: k.pool},
    ),
    "chunk_article": ("evaluation.news:chunk_article", lambda k: {"text": "It has mills.", "chunk_words": 256}),
    "load_news": (
        "evaluation.news:load_news_benchmark",
        lambda k: {"questions_file": "absent.json", "articles_file": "absent.json"},
    ),
    "load_wikipedia": (
        "evaluation.questions:load_wikipedia_benchmark",
        lambda k: {"questions_file": "absent.json", "corpus_file": "absent.json"},
    ),
    "question": (
        "evaluation.questions:BenchmarkQuestion",
        lambda k: {"question_id": "q1", "text": QUESTION, "answers": ("2",), "gold_ids": frozenset({"p1"})},
    ),
    "reader": ("evaluation.reader:Reader", lambda k: {}),
    "recall": ("evaluation.retrieval_scores:recall", lambda k: {"selected": k.pool, "gold_ids": {"p1"}}),
    "complete_support": (
        "evaluation.retrieval_scores:complete_support",
        lambda k: {"selected": k.pool, "gold_ids": {"p1"}},
    ),
    "account_for_gold": (
        "evaluation.retrieval_scores:account_for_gold",
        lambda k: {"selections": [k.pool[:5]], "pools": [k.pool], "gold_ids": [{"p1"}]},
    ),
    "grounding_effect": (
        "evaluation.retrieval_scores:grounding_effect",
        lambda k: {"before": [k.pool[:5]], "after": [k.pool[1:]], "gold_ids": [{"p1"}]},
    ),
    "bootstrap": (
        "evaluation.significance:paired_bootstrap",
        lambda k: {"first": [1.0, 0.5], "second": [0.5, 0.5], "resamples": 10},
    ),
    "sign_test": ("evaluation.significance:sign_test", lambda k: {"gained": 3, "lost": 1}),
    "require_text": ("core.checks:require_text", lambda k: {"name": "speed"}),
    "require_count": ("core.checks:require_count", lambda k: {"name": "speed", "minimum": 1}),
    "require_positive": ("core.checks:require_positive", lambda k: {"name": "speed"}),
    "require_temperature": ("core.checks:require_temperature", lambda k: {"name": "speed"}),
    "require_callable": ("core.checks:require_callable", lambda k: {"name": "speed"}),
    "require_instance": ("core.checks:require_instance", lambda k: {"name": "speed", "kind": str}),
    "require_items": ("core.checks:require_items", lambda k: {"name": "speed", "kind": str}),
    "require_numbers": ("core.checks:require_numbers", lambda k: {"name": "speed"}),
    "require_vector": ("core.checks:require_vector", lambda k: {"name": "speed"}),
}


def find(target, kit):
    """The callable of a target and its valid arguments."""
    place, arguments = TARGETS[target]
    if place == "helpers":
        return make_settings, arguments(kit)
    if place.startswith("."):
        found = kit
        path = place[1:]
    else:
        module, path = place.split(":")
        found = import_module(f"grounded_bridge.{module}")
    for part in path.split("."):
        found = getattr(found, part)
    return found, arguments(kit)


def refuse(call, error, name, /, *arguments, **named):
    """Check that a call raises an error of the package that names the argument."""
    from grounded_bridge.core import errors

    with pytest.raises(getattr(errors, error)) as caught:
        call(*arguments, **named)
    assert re.search(rf"\b{name}\b", str(caught.value)), str(caught.value)


WRONG_TYPES = [
    *[(target, "settings", "fast") for target in ("listwise", "coverage", "relevance", "order")],
    *[(target, "settings", "fast") for target in ("gbr", "gbr.select", "open_reranker")],
    *[(target, "model", 3) for target in ("listwise", "coverage", "gbr", "reader", "interleaved", "open_reranker")],
    *[(target, "scorer", 3) for target in ("relevance", "relevance_scores", "utility_scores", "probe")],
    *[(target, "tagger", 3) for target in ("gbr", "index.build", "open_reranker", "control_bridges", "probe")],
    *[(target, "index", 3) for target in ("gbr", "gate_bridges", "grounded_passages", "control_bridges", "probe")],
    *[(target, "query", 3) for target in ("relevance_scores", "utility_scores", "gbr.rerank", "gbr.reason")],
    *[(target, "query", None) for target in ("bridge_request", "permutation_request", "set_selection_request")],
    *[(target, "pool", "p1") for target in ("check_pool", "gbr.rerank", "gbr.reason", "gbr.select", "candidate_block")],
    *[(target, "pool", ["p1"]) for target in ("check_pool", "fill_selection", "grounded_passages")],
    *[(target, "passages", ["p1"]) for target in ("relevance_scores", "utility_scores", "read_request")],
    *[(target, "corpus", ["p1"]) for target in ("index.build", "retriever", "open_reranker")],
    *[(target, "questions", ["q1"]) for target in ("evaluate", "control_bridges", "probe", "diagnose")],
    *[(target, "questions", ["q1"]) for target in ("hop_positions",)],
    *[(target, "pools", 3) for target in ("evaluate", "probe", "diagnose", "hop_positions", "account_for_gold")],
    *[(target, "selection_size", "5") for target in ("probe", "diagnose", "hop_positions", "fill_selection")],
    *[(target, "selection_size", 2.5) for target in ("settings", "chain.base_numbers")],
    *[(target, "candidate_characters", "200") for target in ("settings", "candidate_block", "set_selection_request")],
    *[(target, "seed", "x") for target in ("compare", "bootstrap")],
    *[(target, "answers", "2") for target in ("exact_match", "f1_score", "question")],
    *[(target, "prediction", 2) for target in ("exact_match", "f1_score")],
    *[(target, "selected", ["p1"]) for target in ("recall", "complete_support")],
    *[(target, "gold_ids", 3) for target in ("recall", "complete_support", "account_for_gold", "question")],
    ("utility_scores", "bridges", "Town 2"),
    ("settings", "pool_size", "50"),
    ("settings", "pool_size", None),
    ("settings", "max_document_frequency", 1.5),
    ("settings", "max_inserted", "1"),
    ("usage", "input_tokens", 1.5),
    ("usage", "output_tokens", "1"),
    ("usage", "calls", None),
    ("request", "system", 3),
    ("request", "prompt", None),
    ("request", "reply_schema", "json"),
    ("request", "examples", 3),
    ("request", "max_tokens", 1.5),
    ("request", "temperature", "cold"),
    ("reply", "text", 3),
    ("reply", "usage", 3),
    ("passage", "passage_id", 1),
    ("passage", "title", None),
    ("passage", "text", b"Mills."),
    ("check_pool", "pool_size", "50"),
    ("normalize_entity", "text", 3),
    ("keep_entities", "mentions", ["Town 1"]),
    ("index", "entities", 3),
    ("index", "tagger_name", 3),
    ("index.load", "path", 3),
    ("index.save", "path", 3),
    ("index.entities_of", "passage_id", 3),
    ("index.document_frequency", "entity", 3),
    ("parse_chain", "reply", 3),
    ("chain.cited_numbers", "pool_size", "6"),
    ("gate_bridges", "max_document_frequency", "5"),
    ("grounded_passages", "max_inserted", "1"),
    ("fill_selection", "chosen", ["p1"]),
    ("gbr.select", "reasoning", "h1"),
    ("open_reranker", "index_file", 3),
    ("read_request", "question", 3),
    ("next_hop_request", "question", 3),
    ("next_hop_request", "thoughts", "A thought."),
    ("retriever", "encoder", 3),
    ("retriever", "vectors", "x"),
    ("normalize_answer", "text", 3),
    ("evaluate", "reranker", 3),
    ("evaluate", "reader", 3),
    ("evaluate", "workers", "2"),
    ("evaluate", "on_result", 3),
    ("summarize", "results", ["q1"]),
    ("summarize", "kind", 3),
    ("compare", "first", ["q1"]),
    ("compare", "second", ["q1"]),
    ("overlap", "question", 3),
    ("overlap", "passage", 3),
    ("interleaved", "search", 3),
    ("interleaved", "max_steps", "6"),
    ("interleaved", "shown_passages", 1.5),
    ("chunk_article", "text", 3),
    ("chunk_article", "chunk_words", "256"),
    ("load_news", "questions_file", 3),
    ("load_news", "articles_file", 3),
    ("load_wikipedia", "questions_file", 3),
    ("load_wikipedia", "corpus_file", 3),
    ("question", "question_id", 3),
    ("question", "text", 3),
    ("question", "kind", 3),
    ("question", "hops", 3),
    ("account_for_gold", "selections", 3),
    ("grounding_effect", "before", 3),
    ("grounding_effect", "after", 3),
    ("bootstrap", "first", "ab"),
    ("bootstrap", "second", ["a", "b"]),
    ("bootstrap", "resamples", 1.5),
    ("bootstrap", "level", "high"),
    ("sign_test", "gained", 1.5),
    ("sign_test", "lost", "1"),
]


@pytest.mark.parametrize(("target", "name", "bad"), WRONG_TYPES)
def test_wrong_type_is_named(target, name, bad):
    """Library use: "reject arguments of the wrong type" "with a clear error that names the argument"."""
    call, arguments = find(target, make_kit())
    refuse(call, "ArgumentTypeError", name, **(arguments | {name: bad}))


WRONG_RANGES = [
    *[(target, "query", " ") for target in ("relevance_scores", "utility_scores", "gbr.rerank", "gbr.reason")],
    *[(target, "query", "") for target in ("bridge_request", "permutation_request", "set_selection_request")],
    *[(target, "pool", []) for target in ("check_pool", "gbr.rerank", "gbr.reason")],
    *[(target, "corpus", []) for target in ("index.build", "retriever", "open_reranker")],
    *[(target, "selection_size", 0) for target in ("settings", "probe", "diagnose", "hop_positions")],
    *[(target, "candidate_characters", 0) for target in ("settings", "candidate_block", "permutation_request")],
    *[(target, "pool_size", 0) for target in ("settings", "check_pool")],
    *[(target, "max_inserted", -1) for target in ("settings", "grounded_passages")],
    *[(target, "answers", []) for target in ("exact_match", "f1_score")],
    ("settings", "pool_size", -1),
    ("settings", "max_document_frequency", -1),
    ("usage", "input_tokens", -1),
    ("usage", "output_tokens", -1),
    ("usage", "calls", -1),
    ("request", "system", " "),
    ("request", "prompt", ""),
    ("request", "max_tokens", 0),
    ("request", "temperature", -0.1),
    ("request", "temperature", NAN),
    ("request", "temperature", INF),
    ("passage", "passage_id", ""),
    ("passage", "text", "  "),
    ("evaluate", "workers", 0),
    ("evaluate", "pools", []),
    ("probe", "pools", []),
    ("diagnose", "pools", []),
    ("hop_positions", "pools", []),
    ("interleaved", "max_steps", 0),
    ("interleaved", "shown_passages", 0),
    ("chunk_article", "chunk_words", 0),
    ("question", "text", ""),
    ("question", "answers", ()),
    ("question", "gold_ids", frozenset()),
    ("bootstrap", "first", [NAN, 1.0]),
    ("bootstrap", "second", [INF, 1.0]),
    ("bootstrap", "resamples", 0),
    ("bootstrap", "level", 0.0),
    ("bootstrap", "level", NAN),
    ("sign_test", "gained", -1),
    ("sign_test", "lost", -1),
]


@pytest.mark.parametrize(("target", "name", "bad"), WRONG_RANGES)
def test_wrong_range_is_named(target, name, bad):
    """Library use: "arguments of the wrong type, shape or range": empty, blank, negative, not finite."""
    call, arguments = find(target, make_kit())
    refuse(call, "ArgumentValueError", name, **(arguments | {name: bad}))


@pytest.mark.parametrize("kind", ["ListwiseReranker", "CoverageSelector", "RelevanceReranker", "RetrieverOrder"])
@pytest.mark.parametrize(
    ("error", "name", "bad"),
    [
        ("ArgumentTypeError", "query", 3),
        ("ArgumentValueError", "query", " \n"),
        ("ArgumentTypeError", "pool", "p1"),
        ("ArgumentTypeError", "pool", ["p1"]),
        ("ArgumentTypeError", "pool", None),
        ("ArgumentValueError", "pool", []),
        ("ArgumentValueError", "pool", "twice"),
    ],
    ids=["query-type", "query-blank", "pool-text", "pool-items", "pool-none", "pool-empty", "pool-twice"],
)
def test_baselines_refuse_before_asking_a_model(kind, error, name, bad):
    """Library use: "instead of failing deep inside": the model has not been asked when the error comes."""
    from grounded_bridge.baselines.model_choice import CoverageSelector, ListwiseReranker
    from grounded_bridge.baselines.relevance import RelevanceReranker
    from grounded_bridge.baselines.retriever_order import RetrieverOrder
    from grounded_bridge.testing.fakes import ScriptedModel, WordScorer

    model = ScriptedModel(["[1]"])
    rerankers = {
        "ListwiseReranker": lambda: ListwiseReranker(model),
        "CoverageSelector": lambda: CoverageSelector(model),
        "RelevanceReranker": lambda: RelevanceReranker(WordScorer()),
        "RetrieverOrder": RetrieverOrder,
    }
    pool = make_pool(3)
    if name == "pool" and bad == "twice":
        bad = [*pool, pool[0]]
    refuse(rerankers[kind]().rerank, error, name, **({"query": QUESTION, "pool": pool} | {name: bad}))
    assert len(model.requests) == 0


@pytest.mark.parametrize(
    ("error", "name", "bad"),
    [
        ("ArgumentTypeError", "questions", QUESTION),
        ("ArgumentTypeError", "questions", [3]),
        ("ArgumentValueError", "questions", []),
        ("ArgumentValueError", "questions", [QUESTION, " "]),
        ("ArgumentTypeError", "pool_size", "5"),
        ("ArgumentValueError", "pool_size", 0),
    ],
)
def test_search_names_the_argument(error, name, bad):
    """Library use: "error that names the argument": the questions and the size of a dense search."""
    from grounded_bridge.retrieval.dense import DenseRetriever

    kit = make_kit()
    retriever = DenseRetriever(kit.pool, kit.encoder)
    refuse(retriever.search, error, name, **({"questions": [QUESTION], "pool_size": 5} | {name: bad}))


@pytest.mark.parametrize("shape", [(5, 4), (24,), (6, 4, 1)], ids=["too-few-rows", "flat", "three-axes"])
def test_vectors_of_another_shape_are_refused(shape):
    """Library use: "wrong type, shape or range": the vectors have one row per passage."""
    import numpy as np

    from grounded_bridge.retrieval.dense import DenseRetriever

    kit = make_kit()
    vectors = np.ones(shape, dtype=np.float32)
    refuse(DenseRetriever, "ArgumentValueError", "vectors", kit.pool, kit.encoder, vectors)


@pytest.mark.parametrize("method", ["answer", "answer_from_chain", "run"])
@pytest.mark.parametrize(("error", "bad"), [("ArgumentTypeError", 3), ("ArgumentValueError", " ")])
def test_reading_names_the_question(method, error, bad):
    """Library use: "error that names the argument": the question of the reader and of the loop."""
    from grounded_bridge.evaluation.interleaved import InterleavedSearch
    from grounded_bridge.evaluation.reader import Reader

    kit = make_kit()
    calls = {
        "answer": lambda question: Reader(kit.model).answer(question, kit.pool),
        "answer_from_chain": lambda question: Reader(kit.model).answer_from_chain(question, kit.chain),
        "run": lambda question: InterleavedSearch(kit.model, lambda query: kit.pool).run(question),
    }
    refuse(calls[method], error, "question", bad)
    assert len(kit.model.requests) == 0


@pytest.mark.parametrize(("method", "name"), [("answer", "passages"), ("answer_from_chain", "chain")])
def test_reader_names_what_it_cannot_read(method, name):
    """Library use: "reject arguments of the wrong type": the passages or the chain of the reader."""
    from grounded_bridge.evaluation.reader import Reader

    kit = make_kit()
    refuse(getattr(Reader(kit.model), method), "ArgumentTypeError", name, QUESTION, 3)


@pytest.mark.parametrize("model", ["ClaudeModel", "ClaudeCodeModel", "OpenAIModel"])
@pytest.mark.parametrize(
    ("error", "name", "bad"),
    [
        ("ArgumentTypeError", "model_name", 3),
        ("ArgumentValueError", "model_name", " "),
        ("ArgumentTypeError", "timeout_seconds", "60"),
        ("ArgumentValueError", "timeout_seconds", 0),
        ("ArgumentValueError", "timeout_seconds", -1.0),
        ("ArgumentValueError", "timeout_seconds", NAN),
        ("ArgumentValueError", "timeout_seconds", INF),
        ("ArgumentTypeError", "max_retries", 1.5),
        ("ArgumentValueError", "max_retries", -1),
    ],
)
def test_real_models_name_the_argument(monkeypatch, tmp_path, model, error, name, bad):
    """Library use: "a clear error that names the argument", with the key and the command in place."""
    modules = {"ClaudeModel": "claude_model", "ClaudeCodeModel": "claude_code_model", "OpenAIModel": "openai_model"}
    command = tmp_path / "claude"
    command.write_text("#!/bin/sh\n", encoding="utf-8")
    command.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path), prepend=":")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "unused")
    monkeypatch.setenv("OPENAI_API_KEY", "unused")
    build = getattr(import_module(f"grounded_bridge.adapters.{modules[model]}"), model)
    refuse(build, error, name, **({"model_name": "some-model"} | {name: bad}))


@pytest.mark.parametrize(
    ("error", "name", "bad"),
    [
        ("ArgumentTypeError", "model_name", 3),
        ("ArgumentValueError", "model_name", ""),
        ("ArgumentTypeError", "texts", "Town 1"),
        ("ArgumentTypeError", "texts", [3]),
        ("ArgumentValueError", "texts", []),
    ],
)
def test_tagger_names_the_argument(error, name, bad):
    """Library use: "a clear error that names the argument": the pipeline name and the texts."""
    from grounded_bridge.adapters.spacy_tagger import SpacyTagger

    if name == "model_name":
        refuse(SpacyTagger, error, name, bad)
    else:
        refuse(SpacyTagger().tag, error, name, bad)


@pytest.mark.parametrize(
    ("check", "error", "bad"),
    [
        ("require_text", "ArgumentTypeError", 3),
        ("require_text", "ArgumentValueError", " "),
        ("require_count", "ArgumentTypeError", 2.0),
        ("require_count", "ArgumentValueError", 0),
        ("require_positive", "ArgumentTypeError", "1"),
        ("require_positive", "ArgumentValueError", 0),
        ("require_positive", "ArgumentValueError", NAN),
        ("require_positive", "ArgumentValueError", INF),
        ("require_temperature", "ArgumentTypeError", None),
        ("require_temperature", "ArgumentValueError", -0.1),
        ("require_temperature", "ArgumentValueError", NAN),
        ("require_callable", "ArgumentTypeError", 3),
        ("require_instance", "ArgumentTypeError", 3),
        ("require_items", "ArgumentTypeError", [3]),
        ("require_items", "ArgumentTypeError", "text"),
        ("require_numbers", "ArgumentTypeError", ["a"]),
        ("require_vector", "ArgumentTypeError", "text"),
    ],
)
def test_checks_name_what_they_were_told(check, error, bad):
    """Library use: "error that names the argument": the shared checks use the name they are given."""
    call, arguments = find(check, None)
    refuse(call, error, "speed", **(arguments | {"candidate": bad}))


@pytest.mark.parametrize(
    ("check", "good"),
    [("require_text", "a b"), ("require_count", 1), ("require_positive", 0.5), ("require_temperature", 0.0)],
)
def test_checks_hand_back_good_values(check, good):
    """Library use: "reject arguments of the wrong type, shape or range" only: the edge itself passes."""
    call, arguments = find(check, None)
    assert call(**(arguments | {"candidate": good})) == good


@pytest.mark.parametrize(
    ("name", "edge"),
    [
        ("pool_size", 1),
        ("selection_size", 1),
        ("max_document_frequency", 1),
        ("max_document_frequency", None),
        ("max_inserted", 0),
        ("candidate_characters", 1),
        ("candidate_characters", None),
    ],
)
def test_settings_take_the_edge_values(name, edge):
    """Library use: "wrong type, shape or range" does not hold for the smallest value, nor for no limit."""
    changed = {name: edge} | ({"selection_size": 1} if name == "pool_size" else {})
    assert getattr(make_settings(**changed), name) == edge
