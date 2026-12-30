"""Pools, models and rerankers for the tests of the published settings."""

import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer

BRIDGE = "North Holland"
QUERY = "Who was in charge of the place where Castricum is located?"


def record(number, extra=""):
    """Passage at rank `number`; its id is its rank."""
    from grounded_bridge.core.passages import Passage

    text = f"Record {number:03d} describes a quiet village.{extra}"
    return Passage(passage_id=str(number), title=f"Village {number:03d}", text=text)


def records(size, carriers=()):
    """Passages of rank 1 to `size`; those in `carriers` name the bridge."""
    return [record(n, f" It lies in {BRIDGE}." if n in carriers else "") for n in range(1, size + 1)]


def ids(passages):
    """Ranks of passages, in their order."""
    return [int(passage.passage_id) for passage in passages]


class LastFirstScorer:
    """Scores a passage by its rank, so the end of the pool looks best."""

    name = "last first"

    def score(self, query, passages):
        """Give every passage its rank."""
        return [float(passage.passage_id) for passage in passages]


def chain_reply(numbers):
    """Reply of Stage 1 that cites `numbers` and names the bridge at each hop."""
    hops = [f"h{hop}: [{n}] -> {BRIDGE}" for hop, n in enumerate(numbers, start=1)]
    return json.dumps({"chain": hops, "selected": list(numbers)})


def tagger():
    """Tagger that knows the bridge."""
    from grounded_bridge.testing.fakes import PhraseTagger

    return PhraseTagger({BRIDGE: "GPE"})


def grounded(corpus, numbers=(1,), settings=None):
    """Return the reranker of the paper over `corpus`, and the model that answers it."""
    from grounded_bridge.index.entity_index import EntityIndex
    from grounded_bridge.method.reranker import GroundedBridgeReranker
    from grounded_bridge.testing.fakes import ScriptedModel

    model = ScriptedModel(lambda request: chain_reply(numbers))
    index = EntityIndex.build(corpus, tagger())
    return GroundedBridgeReranker(model, index, tagger(), settings), model


def make_reranker(kind, corpus, numbers, settings=None):
    """Build one method; those with a model propose `numbers`, best first."""
    from grounded_bridge.baselines.model_choice import CoverageSelector, ListwiseReranker
    from grounded_bridge.baselines.relevance import RelevanceReranker
    from grounded_bridge.baselines.retriever_order import RetrieverOrder
    from grounded_bridge.testing.fakes import ScriptedModel

    if kind == "base":
        return RetrieverOrder(settings)
    if kind == "relevance":
        return RelevanceReranker(LastFirstScorer(), settings)
    if kind == "listwise":
        reply = " > ".join(f"[{n}]" for n in numbers)
        return ListwiseReranker(ScriptedModel(lambda request: reply), settings)
    if kind == "coverage":
        reply = json.dumps({"selected": list(numbers)})
        return CoverageSelector(ScriptedModel(lambda request: reply), settings)
    return grounded(corpus, numbers, settings)[0]


@contextmanager
def recording_server():
    """Local server that keeps the JSON bodies it gets and refuses every call."""
    bodies = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            bodies.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            answer = b'{"error": {"type": "invalid_request_error", "message": "refused"}}'
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(answer)))
            self.end_headers()
            self.wfile.write(answer)

        def log_message(self, format, *args):
            """Stay silent."""

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", bodies
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
