"""Runs the authors' code on /cases/*.json and writes what it gives to /out/<same name>.

The official scripts read files and call models while they are imported. So their functions and top-level statements
are cut out of the source with ``ast`` and executed as they stand; no line of their logic is written again here.
Replaced are the language model (the ``openai`` client), the cross-encoder, the sentence encoder, and the files that
the scripts open. The entity tagger is the real spaCy pipeline.
"""

import ast
import functools
import io
import json
import os
import re
import sys
import traceback
import types
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import spacy

OFFICIAL = Path(__file__).resolve().parent.parent / "official"
sys.path.insert(0, str(OFFICIAL))


# ---------------------------------------------------------------- cutting the official source


def quiet(*_args, **_kwargs):
    """Takes the place of print."""


def assigned(node):
    if isinstance(node, ast.FunctionDef | ast.ClassDef):
        return {node.name}
    if isinstance(node, ast.Assign):
        return {n.id for target in node.targets for n in ast.walk(target) if isinstance(n, ast.Name)}
    return set()


def cut(script, namespace, names=(), loops=()):
    """Execute the top-level statements of a script that define ``names`` or loop as in ``loops``, in their order.

    A loop is named by the text ``target in iterable``. A name that is not there is an error.
    """
    wanted, wanted_loops = set(names), set(loops)
    found = set()
    for node in ast.parse((OFFICIAL / script).read_text(encoding="utf-8")).body:
        hit = assigned(node) & wanted
        if isinstance(node, ast.For):
            hit = {f"{ast.unparse(node.target)} in {ast.unparse(node.iter)}"} & wanted_loops
        if hit:
            found |= hit
            exec(compile(ast.Module(body=[node], type_ignores=[]), script, "exec"), namespace)
    missing = (wanted | wanted_loops) - found
    if missing:
        raise LookupError(f"{script} has no {sorted(missing)}")
    return namespace


def fresh(**extra):
    base = {
        "re": re,
        "json": json,
        "os": os,
        "np": np,
        "spacy": spacy,
        "Counter": Counter,
        "defaultdict": defaultdict,
        "print": quiet,
    }
    return base | extra


@functools.cache
def pipeline(script):
    return cut(script, fresh(), ["nlp"])["nlp"]


def locals_at_return(function, *args):
    """Call a function unchanged and keep its local variables as they are when it returns."""
    kept = {}

    def watch(frame, event, _arg):
        if event == "return" and frame.f_code is function.__code__:
            kept.update(frame.f_locals)

    sys.setprofile(watch)
    try:
        result = function(*args)
    finally:
        sys.setprofile(None)
    return result, kept


# ---------------------------------------------------------------- what is faked


class FakeOpenAI:
    """The client that the official LLMClient talks to: gives one scripted reply and keeps every request."""

    reply = ""
    requests = []  # noqa: RUF012

    def __init__(self, **_kwargs):
        self.chat = types.SimpleNamespace(completions=types.SimpleNamespace(create=self.create))

    def create(self, **body):
        FakeOpenAI.requests.append(body)
        message = types.SimpleNamespace(content=FakeOpenAI.reply)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)])


class FakeSentenceTransformer:
    loaded = []  # noqa: RUF012

    def __init__(self, name, **_kwargs):
        FakeSentenceTransformer.loaded.append(name)

    def get_sentence_embedding_dimension(self):
        return 2


sys.modules["openai"] = types.SimpleNamespace(OpenAI=FakeOpenAI)
sys.modules["sentence_transformers"] = types.SimpleNamespace(SentenceTransformer=FakeSentenceTransformer)


def script_model(reply):
    FakeOpenAI.reply = reply
    FakeOpenAI.requests = []


def words(text):
    return set(re.findall(r"[a-z0-9]+", text.lower()))


class SharedWords:
    """The cross-encoder: the number of different words that query and passage share."""

    def __init__(self):
        self.queries = set()

    def predict(self, pairs, **_kwargs):
        self.queries |= {query for query, _ in pairs}
        return [float(len(words(query) & words(passage))) for query, passage in pairs]


# ---------------------------------------------------------------- pieces of the official pipeline


def candidates(question, corpus, retrieve):
    """The line that cache_top50_any.py writes for one question, read back."""
    out = io.StringIO()
    query = types.SimpleNamespace(qid="q", question=question, gold_pids=set())
    namespace = fresh(
        corpus_raw=corpus,
        N=1,
        fout=out,
        ds=types.SimpleNamespace(queries=[query]),
        r=types.SimpleNamespace(retrieve=retrieve),
    )
    cut("scripts/cache_top50_any.py", namespace, ["title", "text", "qg"], ["(i, q) in enumerate(ds.queries[:N])"])
    return json.loads(out.getvalue())


def row_of(args):
    return candidates(args["question"], args["corpus"], lambda _question, top_k: args["pool"][:top_k])


def corpus_entities(corpus, nlp=None):
    namespace = fresh(corpus=corpus, nlp=nlp or pipeline("scripts/build_corpus_ner.py"))
    cut(
        "scripts/build_corpus_ner.py",
        namespace,
        ["ENT", "norm", "texts", "pid2ents"],
        ["(i, doc) in enumerate(nlp.pipe(texts, batch_size=256))"],
    )
    return namespace["pid2ents"]


def suite(argv_tail=(), **extra):
    """The functions of suite_qa.py; ``argv_tail`` stands for [degcap] [addcap] on its command line."""
    argv = ["suite_qa.py", "dense", "b", "d", "c", "http://model/v1", "1", "out.json", *map(str, argv_tail)]
    from src.common.llm import LLMClient
    from src.reader.qa import QAReader

    namespace = fresh(
        sys=types.SimpleNamespace(argv=argv),
        url=argv[5],
        LLMClient=LLMClient,
        QAReader=QAReader,
        nlp=pipeline("scripts/suite_qa.py"),
        pid2ents={},
        gbd={},
    )
    namespace |= extra
    return cut(
        "scripts/suite_qa.py",
        namespace,
        [
            "DEGCAP",
            "ADDCAP",
            "df",
            "ENT",
            "_DATE",
            "norm",
            "ch_text",
            "cited",
            "chain_ents",
            "fill5",
            "llm",
            "reader",
            "RG_SYS",
            "rankgpt",
            "SETR_SYS",
            "setr_zs",
            "gbr",
        ],
        ["ents in pid2ents.values()"],
    )


def stage_one(row):
    """The one model call of grounded_bridge_rerank.py and the record that suite_qa.py reads."""
    from src.common.llm import LLMClient

    namespace = cut(
        "scripts/grounded_bridge_rerank.py",
        fresh(LLMClient=LLMClient, urls=["http://model/v1"]),
        ["clients", "SYS", "lines_of", "prompt_gb", "pick", "densefill"],
    )
    pids, chain = namespace["pick"](namespace["clients"][0], row, namespace["prompt_gb"], 600, want_chain=True)
    return {"gb_top5": namespace["densefill"](pids, row["cands"]), "chain": chain}


def single_hop_arguments():
    """The two last arguments that run_sh_suite.sh gives to suite_qa.py."""
    shell = (OFFICIAL / "scripts/run_sh_suite.sh").read_text(encoding="utf-8")
    line = next(text for text in shell.splitlines() if "scripts/suite_qa.py" in text and "$V" in text)
    return line.split()[-2:]


def work_done():
    return {
        "model_calls": len(FakeOpenAI.requests),
        "characters_read": sum(len(m["content"]) for body in FakeOpenAI.requests for m in body["messages"]),
    }


# ---------------------------------------------------------------- one function per kind of case


def call_gbr(args):
    script_model(args["reply"])
    row = row_of(args)
    record = stage_one(row)
    given = args.get("index")
    entities = dict(enumerate(given)) if given is not None else corpus_entities(args["corpus"])
    settings = args.get("settings")
    if args.get("single_hop"):
        tail = single_hop_arguments()
    elif settings:
        tail = [settings["max_document_frequency"], settings["max_inserted"]]
    else:
        tail = []
    namespace = suite(tail, pid2ents=entities, gbd={"q": record})
    selected, inside = locals_at_return(namespace["gbr"], "q", [c["pid"] for c in row["cands"]])
    everything = {
        "selected": selected,
        "bridges": sorted(inside["spec"]),
        "inserted": inside["gsug"],
        "base": inside["base"],
        "model_calls": len(FakeOpenAI.requests),
        "work": work_done(),
    }
    return {name: everything[name] for name in args["show"]}


def call_cited(args):
    return {"cited": suite()["cited"](args["chain"], list(range(1, args["pool_size"] + 1)))}


class GivenMentions:
    """Real spaCy documents whose entities are given, so that only the filter behind the tagger is compared."""

    def __init__(self, documents):
        self.documents = documents
        self.vocab = pipeline("scripts/suite_qa.py").vocab

    def document(self, mentions):
        doc = spacy.tokens.Doc(self.vocab, words=[text for text, _ in mentions])
        doc.ents = [spacy.tokens.Span(doc, i, i + 1, label=label) for i, (_, label) in enumerate(mentions)]
        return doc

    def __call__(self, _text):
        return self.document(self.documents[0])

    def pipe(self, _texts, **_kwargs):
        return [self.document(mentions) for mentions in self.documents]


def call_chain_filter(args):
    namespace = suite(nlp=GivenMentions([args["mentions"]]))
    return {"entities": sorted(namespace["chain_ents"](["h1: [1] -> given mentions"]))}


def call_index(args):
    given = args.get("mentions")
    entities = corpus_entities(args["corpus"], GivenMentions(given) if given else None)
    frequencies = suite(pid2ents=entities)["df"]
    everything = {
        "entities": [entities[i] for i in range(len(args["corpus"]))],
        "document_frequency": {name: frequencies.get(name, 0) for name in args.get("ask", [])},
    }
    return {name: everything[name] for name in args["show"]}


def call_fill(args):
    return {"selected": suite()["fill5"](args["chosen"], args["pool"])}


def ask(method, args, row):
    pids = [c["pid"] for c in row["cands"]]
    if method == "gbr":
        return stage_one(row)
    if method == "reader":
        from src.common.data import Passage

        passages = [Passage(i, args["corpus"][i]["title"], args["corpus"][i]["text"]) for i in args["pool"][:5]]
        return suite()["reader"].answer(args["question"], passages)
    return suite()[{"rankgpt": "rankgpt", "setr": "setr_zs"}[method]](args["question"], row["cands"], pids)


CANDIDATE_LINE = re.compile(r"^\[\d+\] .*$", re.MULTILINE)


def shown(messages, show):
    """The messages, or only the numbered lines of the last one, so that other wording does not cover them."""
    everything = {"messages": messages, "candidates": CANDIDATE_LINE.findall(messages[-1][1])}
    return {name: everything[name] for name in show}


def call_messages(args):
    script_model(args["reply"])
    ask(args["method"], args, row_of(args))
    messages = [[m["role"], m["content"]] for body in FakeOpenAI.requests for m in body["messages"]]
    return shown(messages, args.get("show", ["messages"]))


def call_temperature(args):
    found = {}
    for method, reply in args["replies"].items():
        script_model(reply)
        ask(method, args, row_of(args))
        found[method] = [body["temperature"] for body in FakeOpenAI.requests]
    return {"temperature": found}


def call_baseline(args):
    script_model(args["reply"])
    return {"selected": ask(args["method"], args, row_of(args))}


def call_retrieve(args):
    from src.common.data import Passage
    from src.retrievers.dense.retriever import DenseRetriever

    corpus = [Passage(i, p["title"], p["text"]) for i, p in enumerate(args["corpus"])]
    rows = {p.as_text(): [s, (1 - s * s) ** 0.5] for p, s in zip(corpus, args["similarity"], strict=True)}
    embedder = types.SimpleNamespace(
        dim=2,
        model_name="given vectors",
        encode_passages=lambda texts, show=False: np.array([rows[t] for t in texts], dtype=np.float32),
        encode_queries=lambda queries: np.array([[1.0, 0.0] for _ in queries], dtype=np.float32),
    )
    retriever = DenseRetriever({"cache_dir": "/nowhere", "dataset": "given"}, embedder)
    retriever.index(corpus)
    return {"pool": [c["pid"] for c in candidates(args["question"], args["corpus"], retriever.retrieve)["cands"]]}


def call_recall(args):
    from src.common.metrics import recall_at_k

    return {"recall": [recall_at_k(suite()["fill5"]([], q["pool"]), set(q["gold"]), 5) for q in args["questions"]]}


def call_defaults(_args):
    namespace = suite()
    return {"max_document_frequency": namespace["DEGCAP"], "max_inserted": namespace["ADDCAP"]}


def call_model_name(args):
    script_model(args["reply"])
    stage_one(row_of(args))
    return {"model": FakeOpenAI.requests[0]["model"]}


def call_encoder_name(_args):
    from src.common.embedder import E5Embedder

    FakeSentenceTransformer.loaded = []
    E5Embedder()
    return {"encoder": FakeSentenceTransformer.loaded[0]}


def call_chunk(args):
    namespace = fresh(corpus_raw=[{"title": "Article", "body": args["article"]}])
    cut(
        "scripts/build_multihoprag.py",
        namespace,
        ["norm", "sent_split", "CHUNK", "corpus", "title2pids", "pid_norm"],
        ["art in corpus_raw"],
    )
    return {"chunks": [chunk["text"] for chunk in namespace["corpus"]]}


def call_bootstrap(args):
    namespace = cut("scripts/build_paper_tables.py", fresh(), ["SEED", "B", "boot_diff", "star"])
    points, p_value = namespace["boot_diff"](args["first"], args["second"])
    side = "win" if points > 0 else "loss"
    everything = {
        "difference": float(points) / 100,
        "p_value": float(p_value),
        "verdict": "tie" if namespace["star"](p_value) == "ns" else side,
        "resamples": namespace["B"],
    }
    return {name: everything[name] for name in args["show"]}


def call_overlap(args):
    namespace = cut("scripts/quant_c1.py", fresh(), ["STOP", "toks", "jac"])
    return {"overlap": [namespace["jac"](question, passage) for question, passage in args["pairs"]]}


def call_diagnose(args):
    """The loop of quant_c1.py over one benchmark; its files are given from the case."""
    top, perq = [], []
    for i, q in enumerate(args["questions"]):
        top.append(
            json.dumps(
                {"qid": str(i), "question": q["question"], "gold": q["gold"], "cands": [{"pid": p} for p in q["pool"]]}
            )
        )
        methods = {m: {"pids": q["pool"][:5]} for m in ("base", "bge", "gbr")}
        perq.append(json.dumps({"qid": str(i), "gold": q["gold"], "methods": methods}))
    passages = [types.SimpleNamespace(title=p["title"], text=p["text"]) for p in args["corpus"]]
    namespace = cut(
        "scripts/quant_c1.py",
        fresh(
            _os=types.SimpleNamespace(path=types.SimpleNamespace(exists=lambda _path: True)),
            open=lambda path: top if "/pools/" in path else perq,
            load_dataset=lambda _name: types.SimpleNamespace(corpus=passages),
        ),
        ["STOP", "toks", "jac", "gtext_fn", "jac_provider", "qkey"],
    )
    namespace["BENCH"] = [("musique", "musique", "musique")]
    cut("scripts/quant_c1.py", namespace, [], ["(b, stem, dsn) in BENCH"])
    recall = namespace["R"]
    everything = {
        "correlation": float(namespace["pear"]),
        "selection_gap": float(np.mean(recall[50]) - np.mean(recall[5])),
    }
    return {name: everything[name] for name in args["show"]}


def call_probe(args):
    from src.common import data

    corpus = args["corpus"]
    data.open = lambda _path: io.StringIO(json.dumps(corpus))
    _, by_text, by_title = data._load_corpus("musique")
    records, top = {}, {}
    for q in args["questions"]:
        gold = [corpus[hop["gold"]] for hop in q["hops"]]
        records[q["id"]] = {
            "question": q["question"],
            "paragraphs": [{"title": p["title"], "paragraph_text": p["text"]} for p in gold],
            "question_decomposition": [
                {"answer": hop["answer"], "paragraph_support_idx": i} for i, hop in enumerate(q["hops"])
            ],
        }
        top[q["id"]] = row_of({"question": q["question"], "corpus": corpus, "pool": q["pool"]})
    scorer = SharedWords()
    namespace = cut(
        "scripts/bridge_injection.py",
        fresh(D=data, recs=records, top=top, by_text=by_text, by_title=by_title, ce=scorer),
        ["hop_gold", "bridges", "qids", "ctrl_of", "queries", "ranks", "collect", "last", "first"],
        ["(qid, r) in recs.items()", "cond in ('orig', 'bridge', 'control')"],
    )

    def arm(condition):
        places = {}
        for hop in ("last", "first"):
            ranks, hits = namespace[hop][condition]
            places[hop] = {"median_rank": float(np.median(ranks)), "top_rate": float(np.mean(hits))}
        return places

    everything = {
        "questions": len(namespace["qids"]),
        "original": arm("orig"),
        "oracle": arm("bridge"),
        "control": arm("control"),
        "queries": sorted(scorer.queries),
    }
    return {name: everything[name] for name in args["show"]}


def call_gold_account(args):
    """The loop of stage2_funnel.py, which sorts missed gold; the selection of the case stands for its first stage."""
    perq, top, gb = {}, {}, {}
    for i, q in enumerate(args["questions"]):
        chosen = {"pids": q["selected"]}
        perq[str(i)] = {"gold": q["gold"], "methods": {"chain": chosen, "resolve": chosen}}
        top[str(i)] = {"cands": [{"pid": p, "title": f"T{p}"} for p in q["pool"]]}
        gb[str(i)] = {"gb_top5": q["selected"], "chain": None}

    def loadj(path):
        return perq if "/perq/" in path else gb if "/gb_" in path else top

    namespace = cut(
        "scripts/stage2_funnel.py",
        fresh(
            loadj=loadj,
            open=quiet,
            pickle=types.SimpleNamespace(load=lambda _file: {}),
            nlp=pipeline("scripts/stage2_funnel.py"),
        ),
        [
            "DEGCAP",
            "ENT",
            "_DATE",
            "norm",
            "ch_text",
            "cited",
            "chain_ents",
            "GT",
            "GQ",
            "cited_hist",
            "recovered_check",
            "U",
            "gate_df_blocked",
        ],
    )
    namespace["BENCH"] = [("given", "given", "given")]
    cut("scripts/stage2_funnel.py", namespace, ["tm", "inpool"], ["(stem, gbn, cache) in BENCH"])
    missed, outside = namespace["tm"], namespace["GT"]["OUT_OF_POOL"]
    return {"missed_outside_pool": outside / missed, "missed_in_pool": namespace["inpool"] / missed}


def call_grounding_effect(args):
    lines = [
        json.dumps(
            {
                "qid": str(i),
                "gold": q["gold"],
                "methods": {"chain": {"pids": q["before"]}, "resolve": {"pids": q["after"]}},
            }
        )
        for i, q in enumerate(args["questions"])
    ]
    exists = types.SimpleNamespace(path=types.SimpleNamespace(exists=lambda _path: True))
    namespace = cut(
        "scripts/analyze_grounding.py", fresh(os=exists, open=lambda _path: lines, PERQ="perq"), ["recovery_table"]
    )
    namespace["BENCH"] = [("Given", "given", "given")]
    total = namespace["recovery_table"]()
    return {
        "fires": total["act"],
        "gained": total["add"],
        "lost": total["drop"],
        "net_gold": total["rec"] - total["lost"],
    }


def main():
    failed = 0
    for path in sorted(Path("/cases").glob("*.json")):
        given = json.loads(path.read_text(encoding="utf-8"))["input"]
        try:
            output = globals()["call_" + given["call"]](given["args"])
        except Exception:
            failed += 1
            print(f"{path.name}: no output", file=sys.stderr)
            traceback.print_exc()
            continue
        Path("/out", path.name).write_text(json.dumps(output, ensure_ascii=False, indent=1), encoding="utf-8")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
