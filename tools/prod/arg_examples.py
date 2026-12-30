"""One right call of every public function, from which the argument check makes wrong ones."""

import json
import os
import sys
import tempfile
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np

import grounded_bridge as gb
from grounded_bridge.adapters.claude_code_model import ClaudeCodeModel
from grounded_bridge.adapters.claude_model import ClaudeModel
from grounded_bridge.adapters.cross_encoder import CrossEncoderScorer
from grounded_bridge.adapters.openai_model import OpenAIModel
from grounded_bridge.adapters.sentence_encoder import SentenceEncoder
from grounded_bridge.adapters.spacy_tagger import SpacyTagger
from grounded_bridge.baselines.model_choice import CoverageSelector, ListwiseReranker
from grounded_bridge.baselines.relevance import RelevanceReranker
from grounded_bridge.baselines.retriever_order import RetrieverOrder
from grounded_bridge.core.contracts import Mention, ModelRequest, TokenUsage
from grounded_bridge.evaluation.benchmark import QuestionResult
from grounded_bridge.evaluation.bridge_probe import ProbeArm
from grounded_bridge.evaluation.diagnosis import HopPosition
from grounded_bridge.evaluation.interleaved import InterleavedSearch, SearchTrace
from grounded_bridge.evaluation.questions import BenchmarkQuestion, Hop, save_pools
from grounded_bridge.evaluation.reader import Reader
from grounded_bridge.method.chain import BridgeChain
from grounded_bridge.method.reranker import Reasoning
from grounded_bridge.retrieval.dense import DenseRetriever
from grounded_bridge.testing.fakes import PhraseTagger, ScriptedModel, WordEncoder, WordScorer

os.environ.setdefault("ANTHROPIC_API_KEY", "none")  # the clients are made here but never reach a server
os.environ.setdefault("OPENAI_API_KEY", "none")

FILM = gb.Passage("film", "The Silver Harbor", "It was directed by Ada Quill.")
PERSON = gb.Passage("person", "Ada Quill", "Ada Quill was born in Port Ellis.")
CORPUS = (FILM, PERSON, gb.Passage("other", "Bo Wren", "Bo Wren was born in Ostrava."))
QUERY = "Where was the director of The Silver Harbor born?"
QUESTION = BenchmarkQuestion(
    "q1",
    QUERY,
    ("Port Ellis",),
    frozenset({"film", "person"}),
    "2hop",
    (Hop("Ada Quill", "film"), Hop("Port Ellis", "person")),
)
OTHER = BenchmarkQuestion(
    "q2",
    "Where was the author of Low Tide born?",
    ("Ostrava",),
    frozenset({"film", "other"}),
    "2hop",
    (Hop("Bo Wren", "film"), Hop("Ostrava", "other")),
)
USAGE = TokenUsage(3, 1, 1)
CHAIN = BridgeChain(("[1] It was directed by Ada Quill.",), (1,))
RESULT = QuestionResult("q1", "2hop", ("film", "person"), 1.0, True, USAGE, "Port Ellis", 1.0, 1.0, USAGE)
TEXT = json.dumps({"chain": ["[1] It was directed by Ada Quill."], "selected": [1], "order": [1, 2, 3]})
ROW = np.array([1.0, 0.0], np.float32)


def model(text: str = TEXT) -> ScriptedModel:
    """Return a model that always gives one reply."""
    return ScriptedModel(lambda _: text)


def tagger() -> PhraseTagger:
    """Return a tagger that knows the people of the corpus."""
    return PhraseTagger({"Ada Quill": "PERSON", "Bo Wren": "PERSON"})


def index() -> gb.EntityIndex:
    """Return the index of the corpus."""
    return gb.EntityIndex.build(CORPUS, tagger())


def reranker() -> gb.GroundedBridgeReranker:
    """Return a reranker over the corpus."""
    return gb.GroundedBridgeReranker(model(), index(), tagger())


def request() -> ModelRequest:
    """Return a request that a stand-in can answer."""
    return ModelRequest("system", "prompt", {"type": "object"}, max_tokens=10)


def path(name: str = "index.json") -> Path:
    """Return a path in a new empty directory below the current one."""
    return Path(tempfile.mkdtemp(dir=".")).resolve() / name


def written(name: str, content: object) -> Path:
    """Return a new file that holds a value as JSON."""
    file = path(name)
    file.write_text(json.dumps(content))
    return file


def saved_index() -> Path:
    """Return the file of an index."""
    file = path()
    index().save(file)
    return file


def kept_vectors() -> Path:
    """Return the file of the embeddings of the corpus."""
    file = path("vectors.npz")
    DenseRetriever(CORPUS, WordEncoder()).save(file)
    return file


def pools_file() -> dict[str, object]:
    """A file of pools and the corpus it is of."""
    kept = path()
    save_pools(kept, CORPUS, {"q1": CORPUS})
    return {"pools_file": kept, "corpus": CORPUS}


def wikipedia_files() -> dict[str, object]:
    """Return a data set in the form of HotpotQA and its corpus."""
    question = {
        "_id": "q1",
        "question": QUERY,
        "answer": "Port Ellis",
        "type": "bridge",
        "supporting_facts": [["The Silver Harbor", 0], ["Ada Quill", 0]],
        "context": [["The Silver Harbor", [FILM.text]], ["Ada Quill", [PERSON.text]]],
    }
    corpus = [{"title": passage.title, "text": passage.text} for passage in CORPUS]
    return {"questions_file": written("questions.json", [question]), "corpus_file": written("corpus.json", corpus)}


def news_files() -> dict[str, object]:
    """Return a data set in the form of MultiHop-RAG and its articles."""
    evidence = [{"title": "Harbor news", "fact": "Ada Quill directed the film.", "url": "https://example.org/1"}]
    question = {"query": QUERY, "answer": "Port Ellis", "question_type": "inference_query", "evidence_list": evidence}
    article = {"title": "Harbor news", "body": "Ada Quill directed the film.", "url": "https://example.org/1"}
    return {
        "questions_file": written("questions.json", [question]),
        "articles_file": written("articles.json", [article]),
    }


def claude() -> ClaudeModel:
    """Return the adapter with a client that answers at once."""
    made = ClaudeModel()
    message = SimpleNamespace(content=[SimpleNamespace(type="text", text=TEXT)], stop_reason="end_turn", usage=USAGE)
    made._client = SimpleNamespace(messages=SimpleNamespace(create=lambda **_: message))
    return made


def gpt() -> OpenAIModel:
    """Return the adapter with a client that answers at once."""
    made = OpenAIModel("a-model")
    choice = SimpleNamespace(message=SimpleNamespace(content=TEXT, refusal=None), finish_reason="stop")
    completion = SimpleNamespace(choices=[choice], usage=None)
    made._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **_: completion)))
    return made


def install_stand_ins() -> None:
    """Put a command and packages in place that this machine may not have."""
    usage = {"input_tokens": 1, "output_tokens": 1}
    report = json.dumps({"structured_output": json.loads(TEXT), "stop_reason": "tool_use", "usage": usage})
    command = path("claude")
    command.write_text(f"#!/bin/sh\ncat > /dev/null\necho '{report}'\n")
    command.chmod(0o755)
    os.environ["PATH"] = f"{command.parent}{os.pathsep}{os.environ['PATH']}"
    transformers = ModuleType("sentence_transformers")
    transformers.SentenceTransformer = lambda *_, **__: SimpleNamespace(
        encode=lambda texts, **_: np.tile(ROW, (len(texts), 1)), max_seq_length=512
    )
    transformers.CrossEncoder = lambda *_, **__: SimpleNamespace(predict=lambda pairs, **_: np.ones(len(pairs)))
    spacy = ModuleType("spacy")
    spacy.load = lambda *_, **__: SimpleNamespace(
        pipe=lambda texts, **_: [SimpleNamespace(ents=[]) for _ in texts], pipe_names=[]
    )
    for module in (transformers, spacy):
        module.__spec__ = ModuleSpec(module.__name__, None)
        sys.modules[module.__name__] = module


install_stand_ins()
ASKED = {"query": QUERY, "pool": CORPUS}
PAIRS = {"questions": [QUESTION, OTHER], "pools": [CORPUS, CORPUS]}
MODEL_SETTINGS = {"timeout_seconds": 1.0, "max_retries": 0}
P = "grounded_bridge."
A, B, C, E, M, S, T = (
    P + part for part in ("adapters.", "baselines.", "core.", "evaluation.", "method.", "prompts.", "testing.fakes.")
)

EXAMPLES = {
    P + "BridgeSelection": lambda: {
        "passages": (FILM, PERSON),
        "usage": USAGE,
        "chain": CHAIN,
        "cited": (FILM,),
        "bridges": frozenset({"ada quill"}),
        "inserted": (PERSON,),
    },
    P + "EntityIndex": lambda: {
        "entities": {"film": ["ada quill"]},
        "tagger_name": "phrases",
        "corpus_digest": "digest",
    },
    P + "EntityIndex.build": lambda: {"corpus": CORPUS, "tagger": tagger()},
    P + "EntityIndex.document_frequency": lambda: {"self": index(), "entity": "ada quill"},
    P + "EntityIndex.entities_of": lambda: {"self": index(), "passage_id": "film"},
    P + "EntityIndex.is_of": lambda: {"self": index(), "corpus": CORPUS},
    P + "EntityIndex.load": lambda: {"path": saved_index()},
    P + "EntityIndex.save": lambda: {"self": index(), "path": path()},
    P + "GroundedBridgeReranker": lambda: {
        "model": model(),
        "index": index(),
        "tagger": tagger(),
        "settings": gb.RerankSettings(),
    },
    P + "GroundedBridgeReranker.reason": lambda: {"self": reranker(), **ASKED},
    P + "GroundedBridgeReranker.rerank": lambda: {"self": reranker(), **ASKED},
    P + "GroundedBridgeReranker.select": lambda: {
        "self": reranker(),
        "reasoning": Reasoning(CHAIN, USAGE),
        "pool": CORPUS,
        "settings": gb.RerankSettings(),
    },
    P + "Passage": lambda: {"passage_id": "film", "title": "The Silver Harbor", "text": "A film."},
    P + "RerankSettings": lambda: {
        "pool_size": 50,
        "selection_size": 5,
        "max_document_frequency": 5,
        "max_inserted": 1,
        "candidate_characters": 200,
        "fidelity": "official",
    },
    P + "open_reranker": lambda: {
        "corpus": CORPUS,
        "index_file": path(),
        "model": model(),
        "tagger": tagger(),
        "settings": gb.RerankSettings(),
    },
    "grounded_bridge.app.assembly.open_index": lambda: {"corpus": CORPUS, "index_file": path(), "tagger": tagger()},
    A + "claude_code_model.ClaudeCodeModel": lambda: {"model_name": "claude-haiku-5-5", **MODEL_SETTINGS},
    A + "claude_code_model.ClaudeCodeModel.complete": lambda: {"self": ClaudeCodeModel(), "request": request()},
    A + "claude_model.ClaudeModel": lambda: {"model_name": "claude-haiku-5-5", **MODEL_SETTINGS},
    A + "claude_model.ClaudeModel.complete": lambda: {"self": claude(), "request": request()},
    A + "cross_encoder.CrossEncoderScorer": lambda: {"model_name": "a-model"},
    A + "cross_encoder.CrossEncoderScorer.score": lambda: {
        "self": CrossEncoderScorer(),
        "query": QUERY,
        "passages": CORPUS,
    },
    A + "openai_model.OpenAIModel": lambda: {
        "model_name": "a-model",
        "base_url": "http://localhost:1/v1",
        **MODEL_SETTINGS,
    },
    A + "openai_model.OpenAIModel.complete": lambda: {"self": gpt(), "request": request()},
    A + "sentence_encoder.SentenceEncoder": lambda: {"model_name": "a-model"},
    A + "sentence_encoder.SentenceEncoder.encode_passages": lambda: {"self": SentenceEncoder(), "passages": CORPUS},
    A + "sentence_encoder.SentenceEncoder.encode_queries": lambda: {"self": SentenceEncoder(), "queries": [QUERY]},
    A + "spacy_tagger.SpacyTagger": lambda: {"model_name": "en_core_web_sm"},
    A + "spacy_tagger.SpacyTagger.tag": lambda: {"self": SpacyTagger(), "texts": ["Ada Quill"]},
    B + "model_choice.CoverageSelector": lambda: {"model": model(), "settings": gb.RerankSettings()},
    B + "model_choice.CoverageSelector.rerank": lambda: {"self": CoverageSelector(model()), **ASKED},
    B + "model_choice.ListwiseReranker": lambda: {"model": model(), "settings": gb.RerankSettings()},
    B + "model_choice.ListwiseReranker.rerank": lambda: {"self": ListwiseReranker(model("[1] > [2]")), **ASKED},
    B + "relevance.RelevanceReranker": lambda: {"scorer": WordScorer(), "settings": gb.RerankSettings()},
    B + "relevance.RelevanceReranker.rerank": lambda: {
        "self": RelevanceReranker(WordScorer()),
        **ASKED,
        "bridges": ("Ada Quill",),
    },
    B + "relevance.relevance_scores": lambda: {"scorer": WordScorer(), "query": QUERY, "passages": CORPUS},
    B + "relevance.utility_scores": lambda: {
        "scorer": WordScorer(),
        "query": QUERY,
        "bridges": ("Ada Quill",),
        "passages": CORPUS,
    },
    B + "retriever_order.RetrieverOrder": lambda: {"settings": gb.RerankSettings()},
    B + "retriever_order.RetrieverOrder.rerank": lambda: {"self": RetrieverOrder(), **ASKED},
    C + "contracts.Mention": lambda: {"text": "Ada Quill", "label": "PERSON"},
    C + "contracts.ModelReply": lambda: {"text": TEXT, "usage": USAGE},
    C + "contracts.ModelRequest": lambda: {
        "system": "system",
        "prompt": "prompt",
        "reply_schema": {"type": "object"},
        "examples": (("asked", "answered"),),
        "max_tokens": 10,
        "temperature": 0.0,
    },
    C + "contracts.Selection": lambda: {"passages": (FILM,), "usage": USAGE},
    C + "contracts.TokenUsage": lambda: {"input_tokens": 1, "output_tokens": 1, "calls": 1},
    C + "passages.check_pool": lambda: {"pool": CORPUS, "pool_size": 50},
    E + "answer_scores.exact_match": lambda: {"prediction": "Port Ellis", "answers": ["Port Ellis"]},
    E + "answer_scores.f1_score": lambda: {"prediction": "Port Ellis", "answers": ["Port Ellis"]},
    E + "answer_scores.normalize_answer": lambda: {"text": "The Port"},
    E + "benchmark.MethodSummary": lambda: {
        "questions": 1,
        "recall": 1.0,
        "complete_support": 1.0,
        "f1": 1.0,
        "exact": 1.0,
        "rerank_tokens": USAGE,
        "reader_tokens": USAGE,
    },
    E + "benchmark.QuestionResult": lambda: {
        "question_id": "q1",
        "kind": "2hop",
        "selected": ("film", "person"),
        "recall": 1.0,
        "complete": True,
        "rerank_usage": USAGE,
        "answer": "Port Ellis",
        "f1": 1.0,
        "exact": 1.0,
        "reader_usage": USAGE,
    },
    E + "benchmark.compare_methods": lambda: {"first": [RESULT], "second": [RESULT], "seed": 0},
    E + "benchmark.evaluate_reranker": lambda: {
        "reranker": RetrieverOrder(),
        **PAIRS,
        "reader": Reader(model("Answer: Port Ellis")),
        "workers": 1,
        "on_result": print,
    },
    E + "benchmark.summarize": lambda: {"results": [RESULT], "kind": "2hop"},
    E + "comparison.paper_methods": lambda: {
        "model": model(),
        "index": gb.EntityIndex.build(CORPUS, tagger()),
        "tagger": tagger(),
        "scorer": WordScorer(),
        "settings": gb.RerankSettings(),
    },
    E + "comparison.evaluate_methods": lambda: {
        "rerankers": {"none": RetrieverOrder()},
        **PAIRS,
        "reader": Reader(model("Answer: Port Ellis")),
        "workers": 1,
        "on_result": print,
        "on_unanswered": print,
    },
    E + "bridge_probe.ProbeArm": lambda: {"last_hop": HopPosition(0.5, 4.0), "first_hop": HopPosition(0.5, 4.0)},
    E + "bridge_probe.ProbeResult": lambda: {
        "questions": 1,
        **dict.fromkeys(("original", "oracle", "control"), ProbeArm(HopPosition(0.5, 4.0), HopPosition(0.5, 4.0))),
    },
    E + "bridge_probe.control_bridges": lambda: {"questions": [QUESTION, OTHER], "index": index(), "tagger": tagger()},
    E + "bridge_probe.probe_bridges": lambda: {
        **PAIRS,
        "scorer": WordScorer(),
        "index": index(),
        "tagger": tagger(),
        "selection_size": 2,
    },
    E + "diagnosis.HopPosition": lambda: {"top_rate": 0.5, "median_rank": 4.0},
    E + "diagnosis.PoolDiagnosis": lambda: {
        "selection_gap": 0.5,
        "ranked_below": 0.5,
        "overlap_rank_correlation": -0.1,
        "low_overlap_median_rank": 4.0,
        "high_overlap_median_rank": 2.0,
    },
    E + "diagnosis.diagnose_pools": lambda: {**PAIRS, "selection_size": 2},
    E + "diagnosis.hop_positions": lambda: {**PAIRS, "selection_size": 2},
    E + "diagnosis.lexical_overlap": lambda: {"question": QUERY, "passage": FILM.text},
    E + "interleaved.InterleavedSearch": lambda: {
        "model": model(),
        "search": lambda _: CORPUS,
        "max_steps": 2,
        "shown_passages": 2,
    },
    E + "interleaved.InterleavedSearch.run": lambda: {
        "self": InterleavedSearch(model("So the answer is: Port Ellis."), lambda _: CORPUS),
        "question": QUERY,
    },
    E + "interleaved.SearchTrace": lambda: {"pool": CORPUS, "thoughts": ("A film.",), "usage": USAGE},
    E + "interleaved.rerank_trace": lambda: {
        "trace": SearchTrace(CORPUS, ("A film.",), USAGE),
        "question": QUERY,
        "model": model(),
        "index": gb.EntityIndex.build(CORPUS, tagger()),
        "tagger": tagger(),
        "settings": gb.RerankSettings(),
    },
    E + "news.chunk_article": lambda: {"text": "One sentence. Another one.", "chunk_words": 2},
    E + "news.load_news_benchmark": news_files,
    E + "questions.Benchmark": lambda: {"corpus": CORPUS, "questions": (QUESTION,)},
    E + "questions.BenchmarkQuestion": lambda: {
        "question_id": "q1",
        "text": QUERY,
        "answers": ("Port Ellis",),
        "gold_ids": frozenset({"film", "person"}),
        "kind": "2hop",
        "hops": QUESTION.hops,
        "gold_copies": (("copy", "film"),),
    },
    E + "questions.BenchmarkQuestion.under_gold_names": lambda: {"self": QUESTION, "passages": CORPUS},
    E + "questions.Hop": lambda: {"answer": "Ada Quill", "gold_id": "film"},
    E + "questions.load_wikipedia_benchmark": wikipedia_files,
    E + "questions.load_pools": pools_file,
    E + "questions.save_pools": lambda: {"pools_file": path(), "corpus": CORPUS, "pools": {"q1": CORPUS}},
    E + "reader.Answer": lambda: {"text": "Port Ellis", "usage": USAGE},
    E + "reader.Reader": lambda: {"model": model(), "explain": True},
    E + "reader.Reader.answer": lambda: {
        "self": Reader(model("Answer: Port Ellis")),
        "question": QUERY,
        "passages": CORPUS,
    },
    E + "reader.Reader.answer_from_chain": lambda: {
        "self": Reader(model("Answer: Port Ellis")),
        "question": QUERY,
        "chain": CHAIN,
    },
    E + "retrieval_scores.GoldAccount": lambda: {
        "selected": 1,
        "missed_outside_pool": 0,
        "missed_in_pool": 1,
        "questions_all_in_pool": 1,
    },
    E + "retrieval_scores.GroundingEffect": lambda: {"fires": 1, "gained": 1, "lost": 0, "net_gold": 1},
    E + "retrieval_scores.account_for_gold": lambda: {
        "selections": [(FILM,)],
        "pools": [CORPUS],
        "gold_ids": [frozenset({"film"})],
        "pool_size": 2,
    },
    E + "retrieval_scores.mean_gold_found": lambda: {
        "selections": [(FILM,)],
        "gold_ids": [frozenset({"film"})],
    },
    E + "retrieval_scores.reachable_recall": lambda: {
        "pool": CORPUS,
        "gold_ids": frozenset({"film"}),
        "selection_size": 1,
        "pool_size": 2,
    },
    E + "retrieval_scores.complete_support": lambda: {"selected": CORPUS, "gold_ids": frozenset({"film"})},
    E + "retrieval_scores.grounding_effect": lambda: {
        "before": [(FILM,)],
        "after": [(PERSON,)],
        "gold_ids": [frozenset({"person"})],
    },
    E + "retrieval_scores.recall": lambda: {"selected": CORPUS, "gold_ids": frozenset({"film"})},
    E + "significance.Comparison": lambda: {
        "difference": 0.1,
        "p_value": 0.5,
        "verdict": "tie",
        "interval": (-0.1, 0.3),
    },
    E + "significance.paired_bootstrap": lambda: {
        "first": [1.0, 0.5],
        "second": [0.0, 0.5],
        "resamples": 100,
        "level": 0.05,
        "seed": 0,
    },
    E + "significance.sign_test": lambda: {"gained": 3, "lost": 1},
    P + "index.entities.keep_entities": lambda: {"mentions": [Mention("Ada Quill", "PERSON")]},
    P + "index.entities.normalize_entity": lambda: {"text": "Ada Quill"},
    M + "chain.BridgeChain": lambda: {"hops": CHAIN.hops, "selected": CHAIN.selected},
    M + "chain.BridgeChain.base_numbers": lambda: {"self": CHAIN, "pool_size": 3, "selection_size": 2},
    M + "chain.BridgeChain.cited_numbers": lambda: {"self": CHAIN, "pool_size": 3},
    M + "chain.parse_chain": lambda: {"reply": TEXT},
    M + "grounding.fill_selection": lambda: {"chosen": (FILM,), "pool": CORPUS, "selection_size": 2},
    M + "grounding.gate_bridges": lambda: {
        "entities": frozenset({"ada quill"}),
        "index": index(),
        "max_document_frequency": 5,
    },
    M + "grounding.grounded_passages": lambda: {
        "pool": CORPUS,
        "base": (FILM,),
        "bridges": frozenset({"ada quill"}),
        "index": index(),
        "max_inserted": 1,
    },
    M + "reranker.Reasoning": lambda: {"chain": CHAIN, "usage": USAGE},
    S + "reader_prompts.next_hop_request": lambda: {"question": QUERY, "passages": CORPUS, "thoughts": ["A film."]},
    S + "reader_prompts.read_request": lambda: {"question": QUERY, "passages": CORPUS, "explain": True},
    **{
        f"{S}selection_prompts.{kind}_request": lambda: {**ASKED, "candidate_characters": 200}
        for kind in ("permutation", "set_selection")
    },
    S + "selection_prompts.bridge_request": lambda: {**ASKED, "candidate_characters": 200, "selection_size": 5},
    S + "selection_prompts.candidate_block": lambda: {"pool": CORPUS, "candidate_characters": 200},
    P + "retrieval.dense.DenseRetriever": lambda: {
        "corpus": CORPUS,
        "encoder": WordEncoder(),
        "vectors": WordEncoder().encode_passages(CORPUS),
    },
    P + "retrieval.dense.DenseRetriever.save": lambda: {
        "self": DenseRetriever(CORPUS, WordEncoder()),
        "path": path("vectors.npz"),
    },
    P + "retrieval.dense.DenseRetriever.load": lambda: {
        "path": kept_vectors(),
        "corpus": CORPUS,
        "encoder": WordEncoder(),
    },
    P + "retrieval.dense.DenseRetriever.search": lambda: {
        "self": DenseRetriever(CORPUS, WordEncoder()),
        "questions": [QUERY],
        "pool_size": 2,
    },
    T + "PhraseTagger": lambda: {"labels": {"Ada Quill": "PERSON"}, "name": "phrases"},
    T + "PhraseTagger.tag": lambda: {"self": tagger(), "texts": ["Ada Quill"]},
    T + "ScriptedModel": lambda: {"replies": [TEXT], "name": "scripted"},
    T + "ScriptedModel.complete": lambda: {"self": model(), "request": request()},
    T + "WordEncoder.encode_passages": lambda: {"self": WordEncoder(), "passages": CORPUS},
    T + "WordEncoder.encode_queries": lambda: {"self": WordEncoder(), "queries": [QUERY]},
    T + "WordScorer.score": lambda: {"self": WordScorer(), "query": QUERY, "passages": CORPUS},
}

RESULT_ONLY = "The package makes it and only gives it back; nothing reads it from the caller."
ACCEPTS = {
    C + "contracts.ModelRequest.reply_schema": "Which JSON schemas are valid is for the provider to say.",
    C + "contracts.Selection": "A reranker makes it; the scores check the passages that they are given.",
    P + "BridgeSelection": RESULT_ONLY,
    E + "benchmark.QuestionResult": "evaluate_reranker makes it from scores that it computed itself.",
    **{
        E + name: RESULT_ONLY
        for name in (
            "benchmark.MethodSummary",
            "bridge_probe.ProbeArm",
            "bridge_probe.ProbeResult",
            "diagnosis.HopPosition",
            "diagnosis.PoolDiagnosis",
            "interleaved.SearchTrace",
            "reader.Answer",
            "retrieval_scores.GoldAccount",
            "retrieval_scores.GroundingEffect",
            "significance.Comparison",
        )
    },
}
