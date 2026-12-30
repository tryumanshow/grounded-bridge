"""Runs our package on the same cases: ``run_ours.py <cases> <out>`` writes <out>/<same name>.

Every function only turns a case into the arguments of public functions and their results into the shape that
run_official.py writes. An error that the package raises on purpose is written as the output. The language model, the
cross-encoder and the sentence encoder are the same stand-ins as on the official side; the tagger is the real one.
"""

import http.server
import inspect
import json
import os
import re
import sys
import threading
import traceback
from pathlib import Path

import numpy as np

from grounded_bridge import EntityIndex, GroundedBridgeReranker, Passage, RerankSettings, open_reranker
from grounded_bridge.adapters.claude_model import ClaudeModel
from grounded_bridge.adapters.openai_model import OpenAIModel
from grounded_bridge.adapters.spacy_tagger import SpacyTagger
from grounded_bridge.baselines.model_choice import CoverageSelector, ListwiseReranker
from grounded_bridge.baselines.retriever_order import RetrieverOrder
from grounded_bridge.core import config
from grounded_bridge.core.contracts import Mention, ModelReply, TokenUsage
from grounded_bridge.core.errors import GroundedBridgeError
from grounded_bridge.evaluation.bridge_probe import probe_bridges
from grounded_bridge.evaluation.diagnosis import diagnose_pools, lexical_overlap
from grounded_bridge.evaluation.news import chunk_article
from grounded_bridge.evaluation.questions import BenchmarkQuestion, Hop
from grounded_bridge.evaluation.reader import Reader
from grounded_bridge.evaluation.retrieval_scores import account_for_gold, grounding_effect, recall
from grounded_bridge.evaluation.significance import paired_bootstrap
from grounded_bridge.index.entities import keep_entities
from grounded_bridge.method.chain import parse_chain
from grounded_bridge.method.grounding import fill_selection
from grounded_bridge.retrieval.dense import DenseRetriever

TAGGER = SpacyTagger()


# ---------------------------------------------------------------- the same stand-ins as on the official side


class FakeModel:
    """Gives one scripted reply and keeps every request."""

    name = "scripted"

    def __init__(self, reply):
        self.reply = reply
        self.requests = []

    def complete(self, request):
        self.requests.append(request)
        return ModelReply(self.reply, TokenUsage(1, 1, 1))


def messages_of(request):
    """The messages of a request in the order of a chat API."""
    turns = [["system", request.system]]
    for asked, answered in request.examples:
        turns += [["user", asked], ["assistant", answered]]
    return [*turns, ["user", request.prompt]]


def words(text):
    return set(re.findall(r"[a-z0-9]+", text.lower()))


class SharedWords:
    """The cross-encoder: the number of different words that query and passage share."""

    name = "shared words of the case"

    def __init__(self):
        self.queries = set()

    def score(self, query, passages):
        self.queries.add(query)
        return [float(len(words(query) & words(f"{p.title}: {p.text}"))) for p in passages]


class GivenMentions:
    """A tagger whose answer is given, so that only the filter behind it is compared."""

    name = "given mentions"

    def __init__(self, documents):
        self.documents = documents

    def tag(self, texts):
        return [[Mention(text, label) for text, label in mentions] for mentions in self.documents[: len(texts)]]


class GivenVectors:
    name = "given vectors"

    def __init__(self, similarity):
        self.rows = [[s, (1 - s * s) ** 0.5] for s in similarity]

    def encode_queries(self, queries):
        return np.array([[1.0, 0.0] for _ in queries], dtype=np.float32)

    def encode_passages(self, passages):
        return np.array([self.rows[int(p.passage_id)] for p in passages], dtype=np.float32)


class LocalServer:
    """A server on this machine that speaks the chat API, to see what the client really sends."""

    def __init__(self):
        seen = self.seen = []
        server = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                message = {"role": "assistant", "content": server.reply}
                body = json.dumps(
                    {
                        "id": "1",
                        "object": "chat.completion",
                        "created": 1,
                        "model": "local",
                        "choices": [{"index": 0, "finish_reason": "stop", "message": message, "logprobs": None}],
                        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                    }
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_args):
                """Stay quiet."""

        self.reply = ""
        self.http = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.http.server_port}/v1"
        threading.Thread(target=self.http.serve_forever, daemon=True).start()


# ---------------------------------------------------------------- one function per kind of case


def corpus_of(args):
    return [Passage(str(i), p["title"], p["text"]) for i, p in enumerate(args["corpus"])]


def pool_of(args):
    corpus = corpus_of(args)
    return [corpus[i] for i in args["pool"]]


def numbered(ids):
    """Passages that differ in nothing but their name, for functions that look at names only."""
    return [Passage(str(i), f"T{i}", f"Text {i}") for i in ids]


def ids(passages):
    return [int(p.passage_id) for p in passages]


def settings_of(args):
    if args.get("single_hop"):
        return RerankSettings(max_document_frequency=0)
    return RerankSettings(**args["settings"]) if args.get("settings") else None


def call_gbr(args):
    model = FakeModel(args["reply"])
    if args.get("index") is None:
        reranker = open_reranker(corpus_of(args), model=model, settings=settings_of(args))
    else:
        index = EntityIndex({str(i): names for i, names in enumerate(args["index"])}, TAGGER.name)
        reranker = GroundedBridgeReranker(model, index, TAGGER, settings_of(args))
    result = reranker.rerank(args["question"], pool_of(args))
    read = sum(len(text) for request in model.requests for _, text in messages_of(request))
    everything = {
        "selected": ids(result.passages),
        "bridges": sorted(result.bridges),
        "inserted": ids(result.inserted),
        "base": ids(result.cited),
        "model_calls": len(model.requests),
        "work": {"model_calls": len(model.requests), "characters_read": read},
    }
    return {name: everything[name] for name in args["show"]}


def call_cited(args):
    chain = parse_chain(json.dumps({"chain": args["chain"], "selected": args["selected"]}))
    return {"cited": list(chain.cited_numbers(args["pool_size"]))}


def call_chain_filter(args):
    return {"entities": sorted(keep_entities([Mention(text, label) for text, label in args["mentions"]]))}


def call_index(args):
    corpus = corpus_of(args)
    index = EntityIndex.build(corpus, GivenMentions(args["mentions"]) if args.get("mentions") else TAGGER)
    everything = {
        "entities": [sorted(index.entities_of(p.passage_id)) for p in corpus],
        "document_frequency": {name: index.document_frequency(name) for name in args.get("ask", [])},
    }
    return {name: everything[name] for name in args["show"]}


def call_fill(args):
    chosen, pool = numbered(args["chosen"]), numbered(args["pool"])
    return {"selected": ids(fill_selection(chosen, pool, RerankSettings().selection_size))}


def ask(method, args, model):
    """Send what a method sends for a question; the reranker needs an index, which plays no part in the request."""
    question, pool = args["question"], pool_of(args)
    if method == "gbr":
        index = EntityIndex({p.passage_id: [] for p in pool}, TAGGER.name)
        return GroundedBridgeReranker(model, index, TAGGER).rerank(question, pool)
    if method == "reader":
        return Reader(model).answer(question, RetrieverOrder().rerank(question, pool).passages)
    return {"rankgpt": ListwiseReranker, "setr": CoverageSelector}[method](model).rerank(question, pool)


CANDIDATE_LINE = re.compile(r"^\[\d+\] .*$", re.MULTILINE)


def shown(messages, show):
    """The messages, or only the numbered lines of the last one, so that other wording does not cover them."""
    everything = {"messages": messages, "candidates": CANDIDATE_LINE.findall(messages[-1][1])}
    return {name: everything[name] for name in show}


def call_messages(args):
    model = FakeModel(args["reply"])
    ask(args["method"], args, model)
    messages = [turn for request in model.requests for turn in messages_of(request)]
    return shown(messages, args.get("show", ["messages"]))


def call_temperature(args):
    server = LocalServer()
    model = OpenAIModel(config.PAPER_MODEL, base_url=server.url)
    found = {}
    for method, reply in args["replies"].items():
        server.reply = reply
        server.seen.clear()
        ask(method, args, model)
        found[method] = [body.get("temperature") for body in server.seen]
    return {"temperature": found}


def call_baseline(args):
    return {"selected": ids(ask(args["method"], args, FakeModel(args["reply"])).passages)}


def call_retrieve(args):
    pools = DenseRetriever(corpus_of(args), GivenVectors(args["similarity"])).search([args["question"]])
    return {"pool": ids(pools[0])}


def call_recall(args):
    base = RetrieverOrder()
    return {
        "recall": [
            recall(base.rerank("Which?", numbered(q["pool"])).passages, {str(g) for g in q["gold"]})
            for q in args["questions"]
        ]
    }


def call_defaults(_args):
    settings = RerankSettings()
    return {"max_document_frequency": settings.max_document_frequency, "max_inserted": settings.max_inserted}


def call_model_name(_args):
    """The model that open_reranker takes when none is given: Claude through its API. No call is made."""
    os.environ.setdefault("ANTHROPIC_API_KEY", "unused")
    return {"model": ClaudeModel().name}


def call_encoder_name(_args):
    """The default of the encoder's constructor, read without sentence-transformers, which need not be installed."""
    from grounded_bridge.adapters.sentence_encoder import SentenceEncoder

    return {"encoder": inspect.signature(SentenceEncoder).parameters["model_name"].default}


def call_chunk(args):
    return {"chunks": list(chunk_article(args["article"]))}


def call_bootstrap(args):
    seed = {"seed": args["seed"]} if "seed" in args else {}
    result = paired_bootstrap(args["first"], args["second"], **seed)
    everything = {
        "difference": float(result.difference),
        "p_value": float(result.p_value),
        "verdict": result.verdict,
        "resamples": inspect.signature(paired_bootstrap).parameters["resamples"].default,
    }
    return {name: everything[name] for name in args["show"]}


def call_overlap(args):
    return {"overlap": [lexical_overlap(question, passage) for question, passage in args["pairs"]]}


def call_diagnose(args):
    corpus = corpus_of(args)
    questions = [
        BenchmarkQuestion(str(i), q["question"], ("unused",), frozenset(str(g) for g in q["gold"]))
        for i, q in enumerate(args["questions"])
    ]
    result = diagnose_pools(questions, [[corpus[p] for p in q["pool"]] for q in args["questions"]])
    everything = {"correlation": float(result.overlap_rank_correlation), "selection_gap": float(result.selection_gap)}
    return {name: everything[name] for name in args["show"]}


def call_probe(args):
    corpus = corpus_of(args)
    questions, pools = [], []
    for q in args["questions"]:
        hops = tuple(Hop(hop["answer"], str(hop["gold"])) for hop in q["hops"])
        questions.append(
            BenchmarkQuestion(
                q["id"], q["question"], (hops[-1].answer,), frozenset(hop.gold_id for hop in hops), "", hops
            )
        )
        pools.append([corpus[p] for p in q["pool"]])
    scorer = SharedWords()
    result = probe_bridges(questions, pools, scorer, EntityIndex.build(corpus, TAGGER), TAGGER)

    def arm(found):
        return {
            name: {"median_rank": place.median_rank, "top_rate": float(place.top_rate)}
            for name, place in (("last", found.last_hop), ("first", found.first_hop))
        }

    everything = {
        "questions": result.questions,
        "original": arm(result.original),
        "oracle": arm(result.oracle),
        "control": arm(result.control),
        "queries": sorted(scorer.queries),
    }
    return {name: everything[name] for name in args["show"]}


def call_gold_account(args):
    result = account_for_gold(
        [numbered(q["selected"]) for q in args["questions"]],
        [numbered(q["pool"]) for q in args["questions"]],
        [{str(g) for g in q["gold"]} for q in args["questions"]],
    )
    return {"missed_outside_pool": result.missed_outside_pool, "missed_in_pool": result.missed_in_pool}


def call_grounding_effect(args):
    result = grounding_effect(
        [numbered(q["before"]) for q in args["questions"]],
        [numbered(q["after"]) for q in args["questions"]],
        [{str(g) for g in q["gold"]} for q in args["questions"]],
    )
    return {"fires": result.fires, "gained": result.gained, "lost": result.lost, "net_gold": result.net_gold}


def main():
    cases, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    failed = 0
    for path in sorted(cases.glob("*.json")):
        given = json.loads(path.read_text(encoding="utf-8"))["input"]
        try:
            output = globals()["call_" + given["call"]](given["args"])
        except GroundedBridgeError as error:
            output = {"error": type(error).__name__, "message": str(error)}
        except Exception:
            failed += 1
            print(f"{path.name}: no output", file=sys.stderr)
            traceback.print_exc()
            continue
        (out / path.name).write_text(json.dumps(output, ensure_ascii=False, indent=1), encoding="utf-8")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
