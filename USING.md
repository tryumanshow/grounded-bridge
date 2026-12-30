# Make it your own

English | [Korean](USING.ko.md)

How to put the reranker behind your own retriever, keep its index, and choose the model.

## 1. Install it in your own project

```bash
uv add "grounded-bridge[anthropic,spacy] @ git+https://github.com/tryumanshow/grounded-bridge-rebuilt"
uv add "en-core-web-sm @ https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"
```

- The second line adds the small English model of spaCy, which finds the names. `uv add` does not fetch it on its own.
- The package needs Python 3.12 or newer. Name your project something other than `grounded-bridge`, because uv refuses a project that depends on its own name.
- Without the extra `spacy`, pass your own `tagger`: an object with the methods of `EntityTagger` in `grounded_bridge.core.contracts`.

## 2. Put it after your retriever

[`examples/after_retriever.py`](examples/after_retriever.py) is a whole program. Replace two parts of it:

- `CORPUS` holds **every** passage that your retriever can return, as `Passage(id, title, text)`. Each id may occur once. The reranker counts in how many of them a name appears, and refuses a passage it does not know.
- `search` is your retriever. It returns the passages it found, best first. We measured with 50.

`find` returns the five passages for your prompt. If the model cannot be reached, refuses or replies in another form, the package raises a `GroundedBridgeError`. `find` logs it and returns the retriever's first five passages.

The result of `rerank` also tells why a passage was chosen:

| Field | What it holds |
|---|---|
| `passages` | the chosen passages in reading order |
| `chain.hops` | the steps that the model wrote |
| `bridges` | the names from the chain that were found in the corpus |

`RerankSettings(selection_size=...)` changes how many passages are chosen. The paper and our measurements use five.

## 3. Keep the index <a id="index"></a>

- With `index_file`, the first start reads the whole corpus and writes the index. Later starts read the file.
- The file belongs to one set of passages. If you add, remove or change a passage, `open_reranker` refuses the file. Use a new name and it builds a new index. It cannot add single passages.
- The folder of the file has to exist.
- Open the reranker once, when your program starts, and not for every question.

## 4. Choose the model <a id="models"></a>

| `model=` | Reads | Tested with the real model |
|---|---|---|
| `ClaudeCodeModel("claude-haiku-5-5")` from `grounded_bridge.adapters.claude_code_model` | the sign-in of the `claude` command | yes |
| `ClaudeModel("claude-haiku-5-5")` from `grounded_bridge.adapters.claude_model` | `ANTHROPIC_API_KEY` | no |
| `OpenAIModel(name, base_url=...)` from `grounded_bridge.adapters.openai_model`, extra `openai` | `OPENAI_API_KEY`, or no key for a server of your own | no |
| your own object | whatever you like | no |

- Without `model`, the reranker uses `ClaudeModel` with its default model, which is a paid API.
- The sign-in of the `claude` command is for personal research only. A product, a service or requests from other people need an API key.
- Your own object needs a property `name` and a method `complete(request)` that returns a `ModelReply`. `request` holds `system`, `prompt` and `reply_schema`, a JSON schema that the reply has to follow. Raise `ModelCallError` when the model fails, so that `find` falls back to the retriever.
- Our scores are from Claude Haiku 5.5. How capable your model is can affect them.

## 5. How long it takes <a id="time"></a>

We timed the example with its three passages and Claude Haiku 5.5 through `claude`, on a busy laptop:

| | Seconds |
|---|---|
| Whole program, first start | 31 |
| Whole program, later starts | 5 |
| One question in a program that stays open | 3 to 10 |

With 50 passages the model reads more. Our benchmark counted 6,598 tokens per question.

## 6. Before you rely on it

Read the [results](README.md#results) and the [limitations](README.md#limitations-and-open-defects) first. The lead over other rerankers is small, and only one retriever was measured. There is no MCP server.
