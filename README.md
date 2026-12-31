# grounded-bridge

English | [Korean](README.ko.md)

![Card of this repository: recall@5 goes from 70.9 with the retriever alone to 82.1 with GBR, measured on 897 multi-hop questions with Claude Haiku 5.5](assets/card.png)

Unofficial implementation of "Reranking Misses the Bridge: Diagnosing Multi-Hop RAG Failures with Grounded-Bridge Reranking" ([arXiv 2612.06892](https://arxiv.org/abs/2612.06892)) by [tryumanshow](https://github.com/tryumanshow).

This is a Python reranker for multi-hop questions, which take several steps to answer. In one call, a language model writes the chain of steps. An entity lookup on the names in that chain then finds passages that the question never mentions.

## Results

**GBR finds more of the passages that an answer needs than the retriever alone, as the paper says.** We measure recall@5: the share of the needed passages that are among the five selected.

| | recall@5, 897 questions | Difference to the retriever alone (95% interval) | Tokens per question |
|---|---|---|---|
| Retriever alone, its first five | 0.709 | | 0 |
| GBR (this repository) | 0.821 | +0.112 (+0.098 to +0.126) | 6,598 |
| The authors' code | 0.823 | +0.114 (+0.099 to +0.128) | 6,105 |

- **Models:** we used Claude Haiku 5.5 to rerank and to answer. The paper uses Qwen2.5-14B-Instruct-AWQ, and in smaller tests Qwen2.5-7B and GPT-4o. We ran none of these. How capable the model is can affect the results: on the same questions, the authors' own code scores 3.8 to 12.5 points higher with our model than in their published results, though the temperature and the output limit differ too. No model grades the answers.
- **Setup:** the first 300 questions each of MuSiQue, HotpotQA and 2WikiMultiHopQA, less 3 for which another method gave no readable reply. Pools of 50 passages from the dense retriever e5. One run on 2026-12-27.
- **The lead over other rerankers is small.** RankGPT has a model sort the passages, and SetR has it pick a set of them. GBR is 1.4 points of 100 ahead of RankGPT (+0.5 to +2.2). Its 0.5 points over SetR are not a clear lead (-0.1 to +1.1).
- **On 2WikiMultiHopQA GBR is behind both.** In recall@5 it is 0.8 points behind RankGPT and 0.6 behind SetR, and both differences are significant. In F1, which compares the words of the answers, it scores 37.3 against 39.3 and 39.5. That difference is not significant.
- **Most of the gain comes from the model call.** The entity lookup adds 0.25 points (-0.01 to +0.55), which cannot be told apart from no effect.
- **It writes 1.3 times fewer tokens than RankGPT.** The paper reports 3.5 times.
- **5 of the 12 numbers of the paper that we measured came out within our tolerance of 2.5 or 3.5 points.** The other 7 are higher than in the paper. The paper used 1,000 questions of each dataset.

[REPLICATION.md](REPLICATION.md) has the numbers for each dataset, the comparison with the paper and with the authors' code, and what was not measured.

## Run it

You need Python and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/tryumanshow/grounded-bridge-rebuilt
cd grounded-bridge-rebuilt
uv sync --extra anthropic --extra spacy
uv run python -m spacy download en_core_web_sm
```

### Without an API key

[`examples/demo.py`](examples/demo.py) uses a fixed text in place of the model's reply:

```bash
.venv/bin/python examples/demo.py
```

```python
"""Show what the reranker does with one question. Needs no key and no network: the model's reply is a fixed text.

Usage: python examples/demo.py
"""

from grounded_bridge import Passage, RerankSettings, open_reranker
from grounded_bridge.testing.fakes import PhraseTagger, ScriptedModel

QUESTION = "In which town was the director of The Silver Harbor born?"
POOL = [
    Passage("film", "The Silver Harbor", "The Silver Harbor is a 1962 drama directed by Ada Quill."),
    Passage("town", "Silver Harbor, Maine", "Silver Harbor is a town where many directors were born."),
    Passage("song", "Harbor of Silver", "Harbor of Silver is a song about a town."),
    Passage("person", "Ada Quill", "Ada Quill (1921-1999) was born in Port Ellis."),
]
REPLY = '{"chain": ["h1: [1] -> director = Ada Quill"], "selected": [1]}'


def main() -> None:
    """Rerank and print the evidence."""
    tagger = PhraseTagger({"Ada Quill": "PERSON"})
    reranker = open_reranker(POOL, None, ScriptedModel([REPLY]), tagger, RerankSettings(selection_size=2))
    found = reranker.rerank(QUESTION, POOL)
    print(f"Question: {QUESTION}")
    print(f"The retriever's first two:  {', '.join(passage.title for passage in POOL[:2])}")
    print(f"The model's chain:          {'; '.join(found.chain.hops)}")
    print(f"Bridge found in the corpus: {', '.join(sorted(found.bridges))}")
    print(f"Selected:                   {', '.join(passage.title for passage in found.passages)}")


if __name__ == "__main__":
    main()
```

It prints:

```text
Question: In which town was the director of The Silver Harbor born?
The retriever's first two:  The Silver Harbor, Silver Harbor, Maine
The model's chain:          h1: [1] -> director = Ada Quill
Bridge found in the corpus: ada quill
Selected:                   The Silver Harbor, Ada Quill
```

### With a real model

[`examples/with_claude.py`](examples/with_claude.py) asks Claude about three passages. With `claude-code`, it uses your own [Claude Code](https://code.claude.com/docs/en/overview) login:

```bash
.venv/bin/python examples/with_claude.py claude-code
```

It prints the passages, best first, and the name that the lookup found. This is what `claude-opus-5-6` gave:

```text
['Lothair II', 'Tours', 'Aachen']
['ermengarde of tours']
```

Use the login for personal research only. A product, a service or requests from other people need an API key ([terms](https://code.claude.com/docs/en/legal-and-compliance)). Without `claude-code`, the example calls the paid API and needs `ANTHROPIC_API_KEY`.

To run the benchmark, see [Measure again](REPLICATION.md#measure-again). It costs about $5.

## Use it in your own code

You do not need a copy of this repository. In your own project:

```bash
uv add "grounded-bridge[anthropic,spacy] @ git+https://github.com/tryumanshow/grounded-bridge-rebuilt"
uv add "en-core-web-sm @ https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"
```

Put the reranker right after your retriever. Save [`examples/after_retriever.py`](examples/after_retriever.py) in your project and replace `CORPUS` and `search`:

```python
"""Put the reranker right after your own retriever. Needs the extra `spacy` and your login of the `claude` command."""

import logging

from grounded_bridge import Passage, open_reranker
from grounded_bridge.adapters.claude_code_model import ClaudeCodeModel
from grounded_bridge.core.errors import GroundedBridgeError

# Every passage that your retriever can return, each with an id of its own.
CORPUS = [
    Passage("1", "Lothair II", "Lothair II was a son of Emperor Lothair I and Ermengarde of Tours."),
    Passage("2", "Aachen", "Aachen was a residence of the Carolingian kings."),
    Passage("3", "Tours", "Ermengarde of Tours died on 20 March 851."),
]


def search(question: str) -> list[Passage]:
    """Your own retriever goes here. It returns what it found, best first; about 50 passages work well."""
    return CORPUS


# Open it once, when your program starts. The file keeps the index of names for the next start.
reranker = open_reranker(CORPUS, index_file="passages.index", model=ClaudeCodeModel("claude-haiku-5-5"))


def find(question: str) -> list[Passage]:
    """Return the five passages to put into the prompt."""
    found = search(question)
    try:
        return list(reranker.rerank(question, found).passages)
    except GroundedBridgeError:
        logging.exception("no reranking for this question")
        return found[:5]


if __name__ == "__main__":
    for passage in find("When did Lothair II's mother die?"):
        print(passage.title)
```

It prints the titles of the passages for the prompt:

```text
Lothair II
Tours
Aachen
```

- **Keep it after a restart:** `index_file` keeps the index of names in a file, so the corpus is read only once. When the passages change, name another file. [More](USING.md#index).
- **Your own model:** pass another model as `model`, or your own object with a `name` and the method `complete`. [All ways to a model](USING.md#models).
- **When the model fails,** `find` returns the retriever's first five passages.
- **Time:** about 3 seconds per question with three passages and Claude Haiku 5.5, nearly all of it the model call. [What we timed](USING.md#time).
- There is no MCP server.

## How it works

| Step | What it does | Code | Test |
|---|---|---|---|
| Find what is missed (§1) | Measures how much gold is in the pool but missed by the first five, how deep it ranks, and whether passages that share few words with the question rank deeper. | [`diagnose_pools`](src/grounded_bridge/evaluation/diagnosis.py#L77-L119) | [pool diagnosis](tests/test_scores_unit.py#L133-L141) |
| Test the cause (§1) | Adds the true bridge entity to the question and scores the pool again. The control uses a matched entity from another question. | [`probe_bridges`](src/grounded_bridge/evaluation/bridge_probe.py#L96-L143) | [only the true bridge lifts the last step](tests/test_benchmark_unit.py#L210-L230) |
| Choose passages (§1) | Asks the model once for a chain of steps that cite passages, then takes the cited passages in chain order. | [`BridgeChain`](src/grounded_bridge/method/chain.py#L20-L78) | [passage numbers come from the chain, in chain order](tests/test_method_unit.py#L35-L38) |
| Add the missed name (§1) | Extracts the names from the chain, keeps those that appear in few passages of the corpus, and adds a passage from the pool that contains one. | [`GroundedBridgeReranker.select`](src/grounded_bridge/method/reranker.py#L148-L177) | [the bridge adds a passage the chain does not cite](tests/test_method_unit.py#L81-L88) |
| Find the ceiling (§1) | Counts every gold passage as selected, in the pool but dropped, or outside the pool. | [`account_for_gold`](src/grounded_bridge/evaluation/retrieval_scores.py#L131-L173) | [every gold passage is counted once](tests/test_scores_unit.py#L37-L43) |

The sentences of the paper behind each step are in [REPLICATION.md](REPLICATION.md#the-papers-words-behind-each-step).

## Architecture

- **Modular monolith:** one library that runs inside your process, with a folder for each part ([`GroundedBridgeReranker`](src/grounded_bridge/method/reranker.py#L59-L184)).
- **Ports and adapters:** the reranker knows only contracts for the model and the entity tagger, and a class for each tool fulfils them ([`LanguageModel`](src/grounded_bridge/core/contracts.py#L156-L178), [`ClaudeModel`](src/grounded_bridge/adapters/claude_model.py#L19-L93)).
- **Direction of imports**, from left to right only, checked by a test: `retrieval`, `evaluation`, `app`, `testing` → `baselines`, `adapters` → `method` → `prompts`, `index` → `core`. We wrote the reasons below down only after the design was fixed.

| Choice | Why | What we did not choose | What it costs | Whose reason |
|---|---|---|---|---|
| The reranker takes the results of any retriever. | It works after the search, so you can keep the search you have. | A search and a reranker built as one. | It cannot bring back a passage that the search missed. | the paper's |
| The step that calls the model (`reason`) and the step that does not (`select`) are separate. | You can repeat the second with other settings without another model call. | One method that only does both. | If you call them yourself, you have to pass the same passages to both. | ours |
| The names in the corpus are extracted once and kept in an index. | The rare names have to be known for the whole corpus, not only for the passages found. | Extracting names again for every question. | When the corpus changes, the index has to be built again. | the paper's |

## Where the paper is unclear, and what we chose

| The paper | Our choice | Why |
|---|---|---|
| One place says the citations inside the chain decide. Another gives the reply a `selected` field. | Every passage number named in the chain counts. If the chain names none, we start from the passages the model proposes, and a grounded passage can take a free place. `RerankSettings(fidelity="official")` fills the places in retriever order first, as the authors' code does. | Algorithm 1 takes the citations from the chain, and so does the authors' code. The setting made no difference on the authors' 3,000 published replies, 8 of which cite nothing. |
| The prompt shows the passages but does not say how much of each. | We show the full title and the first 200 characters of each passage. | This gives about the number of input tokens that Table 6 reports. |
| SetR-ZS is told to list the needed facts first, but its reply is described as the selected numbers alone. | The reply also contains the list. Only the numbers are used. | If the reply has no place for the list, a model that does not think first skips the step. |
| Qwen2.5-14B reranks and reads. | Claude is the default. The paper's model runs through an OpenAI-compatible server. | The project measures with Claude and has no graphics card. |
| The reader follows a worked example that writes out its reasoning. | We ask Claude for the answer alone, for every method alike. | Claude refuses requests to write out its reasoning. |

## Limitations and open defects

- The code that calls the Claude API was not run with a real model. The real replies came through Claude Code.
- Only the dense retriever was measured. The paper's graph retrievers (PropRAG, HippoRAG2, HopRAG) are not part of this package, but you can pass their results to the reranker as pools.
- Every passage number in the chain counts as cited, even one that the model names only to reject it. So a model that explains a lot gives slots to passages it ruled out. The paper and the authors' code do the same.
- If a corpus contains the same passage twice, it is counted twice when deciding whether a name is rare.
