"""Compare rerankers over the same pools with a real language model: recall@5, and F1 with --reader.

Usage: python repro/compare.py --data ../data/musique.json --replies ../artifacts/replies.jsonl --reader

The corpus of NAME.json lies beside it as NAME_corpus.json and the pools as NAME_pools.json (repro/pools.py). A question
that a model refuses or answers out of form for one method is left out for all of them, and counted. The gate of `gbr`
is open; for single-hop questions the paper closes it, which is `gb-core`. `--methods cross-encoder` runs its supervised
baseline on this machine and needs the extra `local`.

Asks the Claude API (ANTHROPIC_API_KEY), or an OpenAI-compatible server with --base-url. --claude-code asks the Claude
Code command line of your own subscription, for personal research only. Every reply is kept in the --replies file: run
the same command again after a stop, and only what is missing is asked. Claude is asked for the answer alone, since it
refuses the worked example of the paper, which wants the reasoning written out; other models get that example.
"""

import argparse
import json
import math
import os
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import fmean

from kept_replies import KeptReplies

from grounded_bridge.adapters.claude_code_model import ClaudeCodeModel
from grounded_bridge.adapters.claude_model import ClaudeModel
from grounded_bridge.adapters.cross_encoder import CrossEncoderScorer
from grounded_bridge.adapters.openai_model import OpenAIModel
from grounded_bridge.adapters.spacy_tagger import SpacyTagger
from grounded_bridge.app.assembly import open_index
from grounded_bridge.core.contracts import LanguageModel, TokenUsage
from grounded_bridge.core.passages import Passage
from grounded_bridge.evaluation.benchmark import QuestionResult, compare_methods, summarize
from grounded_bridge.evaluation.comparison import evaluate_methods, paper_methods
from grounded_bridge.evaluation.questions import Benchmark, BenchmarkQuestion, load_pools, load_wikipedia_benchmark
from grounded_bridge.evaluation.reader import Reader
from grounded_bridge.evaluation.retrieval_scores import recall

METHODS = ("none", "rankgpt", "setr", "gb-core", "gbr")
SELECTED = 5  # recall@5, as in Table 4 of the paper
GROUNDED = {"gb-core", "gbr"}  # these need the entities of the corpus


def read_arguments() -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, nargs="+", required=True, help="question files of the data sets")
    parser.add_argument("--replies", type=Path, required=True, help="file that keeps the replies of the model")
    parser.add_argument("--methods", nargs="+", choices=(*METHODS, "cross-encoder"), default=METHODS)
    parser.add_argument("--pools", default="pools", help="read the pools from NAME_POOLS.json, for another retriever")
    parser.add_argument("--limit", type=int, default=100, help="first questions of every data set")
    parser.add_argument("--reader", action="store_true", help="also answer from the selection and score the answer")
    parser.add_argument("--model", default="claude-haiku-5-5")
    parser.add_argument("--base-url", help="an OpenAI-compatible server that serves --model")
    parser.add_argument("--claude-code", action="store_true", help="ask through `claude -p`, for personal research")
    parser.add_argument("--workers", type=int, default=4)
    arguments = parser.parse_args()
    if len({file.stem for file in arguments.data}) < len(arguments.data):
        parser.error("--data holds two files of one name")
    return arguments


def open_model(arguments: argparse.Namespace) -> LanguageModel:
    """Set up the model that was asked for."""
    if arguments.base_url:
        return OpenAIModel(arguments.model, arguments.base_url)
    return ClaudeCodeModel(arguments.model) if arguments.claude_code else ClaudeModel(arguments.model)


def load(file: Path, pools_name: str) -> tuple[Benchmark, dict[str, list[Passage]]]:
    """Read a data set and the pools of its questions."""
    benchmark = load_wikipedia_benchmark(file, file.with_name(f"{file.stem}_corpus.json"))
    return benchmark, load_pools(file.with_name(f"{file.stem}_{pools_name}.json"), benchmark.corpus)


def narrow(arguments: argparse.Namespace, wanted: list[str]) -> None:
    """Leave only the data sets and methods behind the named measurements, each `DATA-METHOD-recall`."""
    pairs = [name.removesuffix("-recall").split("-", 1) for name in wanted]
    arguments.data = [file for file in arguments.data if file.stem in {data for data, _ in pairs}]
    arguments.methods = [method for method in arguments.methods if method in {method for _, method in pairs}]
    arguments.reader = False


def report(name: str, results: dict[str, list[QuestionResult]]) -> None:
    """Print the scores of every method and what GBR gains over the others."""
    for method, rows in results.items():
        mean = summarize(rows)
        line = {"data": name, "method": method, "questions": mean.questions, "recall_at_5": round(mean.recall, 4)}
        line |= {"complete": round(mean.complete_support, 4), "f1": mean.f1, "exact": mean.exact}
        line |= {"input_tokens": mean.rerank_tokens.input_tokens / mean.questions}
        line |= {"output_tokens": mean.rerank_tokens.output_tokens / mean.questions}
        print(json.dumps(line), flush=True)
    for method, rows in results.items():
        if method != "gbr" and "gbr" in results:
            for score, found in compare_methods(results["gbr"], rows).items():
                line = {"data": name, "gbr_against": method, "score": score, "difference": found.difference}
                print(
                    json.dumps(line | {"interval": found.interval, "p": found.p_value, "verdict": found.verdict}),
                    flush=True,
                )


def write_items(folder: Path, name: str, results: dict[str, list[QuestionResult]]) -> None:
    """Write the scores of every question, one file per measured mean."""
    for method, rows in results.items():
        for score in ("recall", "complete", "f1", "exact"):
            values = {row.question_id: getattr(row, score) for row in rows}
            if None not in values.values():
                lines = [json.dumps({"id": asked, "value": float(value)}) for asked, value in values.items()]
                (folder / f"{name}-{method}-{score}.jsonl").write_text("\n".join(lines) + "\n")


def write_retriever_recall(
    folder: Path, name: str, benchmark: Benchmark, pools: Mapping[str, Sequence[Passage]]
) -> None:
    """Write recall@5 of the retriever alone for every question of the data set, which costs no call."""
    lines = []
    for asked in benchmark.questions:
        first = asked.under_gold_names(pools[asked.question_id][:SELECTED])
        lines.append(json.dumps({"id": asked.question_id, "value": recall(first, asked.gold_ids)}))
    (folder / f"{name}-retriever-recall.jsonl").write_text("\n".join(lines) + "\n")


def pair_up(name: str, results: dict[str, list[QuestionResult]]) -> list[str]:
    """Return the recall of GBR beside that of the retriever for every question, if both were measured."""
    pairs = zip(results.get("gbr", []), results.get("none", []), strict=False)
    return [
        json.dumps({"id": f"{name}/{row.question_id}", "metric": row.recall, "baseline": base.recall})
        for row, base in pairs
    ]


class Progress:
    """Prints how far every method is and counts the questions it answered."""

    def __init__(self, name: str, questions: int) -> None:
        """Start counting for a data set."""
        self.answered: Counter[str] = Counter()
        self._name = name
        self._questions = questions

    def show(self, method: str, _: QuestionResult) -> None:
        """Count a result and print every tenth."""
        self.answered[method] += 1
        if self.answered[method] % 10 == 0:
            line = {"data": self._name, "method": method, "done": self.answered[method], "of": self._questions}
            print(json.dumps(line), flush=True)

    def warn(self, method: str, error: Exception) -> None:
        """Print which questions got no usable reply."""
        print(json.dumps({"data": self._name, "method": method, "failed": str(error)}), flush=True)


def main() -> None:
    """Measure, report, and end with one line of evidence."""
    arguments = read_arguments()
    items = os.environ.get("REPRO_ITEMS")
    if wanted := json.loads(os.environ.get("REPRO_ONLY", "[]")):
        narrow(arguments, wanted)
    arguments.replies.parent.mkdir(parents=True, exist_ok=True)
    model = KeptReplies(open_model(arguments), arguments.replies)
    reader = Reader(model, explain=bool(arguments.base_url)) if arguments.reader else None
    scorer = CrossEncoderScorer() if "cross-encoder" in arguments.methods else None
    recalls: dict[str, list[float]] = {}
    tokens: dict[str, TokenUsage] = {}
    effect: list[str] = []
    failed = asked = left_out = 0
    for file in arguments.data:
        name = file.stem
        benchmark, all_pools = load(file, arguments.pools)
        if items:
            write_retriever_recall(Path(items), name, benchmark, all_pools)
        if not arguments.methods:
            continue
        questions: list[BenchmarkQuestion] = list(benchmark.questions[: arguments.limit])
        pools = [all_pools[question.question_id] for question in questions]
        tagger = SpacyTagger() if GROUNDED & set(arguments.methods) else None
        index_file = arguments.replies.parent / f"{name}_entities.json"
        index = open_index(benchmark.corpus, index_file, tagger) if tagger else None
        methods = paper_methods(model, index, tagger, scorer)
        chosen = {method: methods[method] for method in arguments.methods}
        progress = Progress(name, len(questions))
        results = evaluate_methods(chosen, questions, pools, reader, arguments.workers, progress.show, progress.warn)
        asked += len(questions) * len(chosen)
        failed += len(questions) * len(chosen) - progress.answered.total()
        shared = len(results[arguments.methods[0]])
        left_out += len(questions) - shared
        if not shared:
            continue
        for method, rows in results.items():
            recalls.setdefault(method, []).extend(row.recall for row in rows)
            tokens[method] = sum((row.rerank_usage for row in rows), tokens.get(method, TokenUsage()))
        effect += pair_up(name, results)
        report(name, results)
        if items:
            write_items(Path(items), name, results)
    if items and effect:
        (Path(items) / "effect.jsonl").write_text("\n".join(effect) + "\n")
    means = {method: fmean(found) for method, found in recalls.items()}
    evidence: dict[str, float] = {"real_inputs": asked - failed, "steps_failed": failed, "parse_failures": failed}
    evidence |= {"questions_left_out": left_out}
    evidence |= {"nan_count": sum(map(math.isnan, means.values())), "llm_calls_real": len(model), "llm_calls_fake": 0}
    named = {"gbr": "recall_at_5", "none": "no_rerank_recall_at_5"}
    evidence |= {named[method]: mean for method, mean in means.items() if method in named}
    if "gbr" in means:  # per question, as in Table 6 of the paper
        evidence["rerank_input_tokens"] = tokens["gbr"].input_tokens / len(recalls["gbr"])
        evidence["rerank_output_tokens"] = tokens["gbr"].output_tokens / len(recalls["gbr"])
    print(f"EVIDENCE {json.dumps(evidence)}")


if __name__ == "__main__":
    main()
