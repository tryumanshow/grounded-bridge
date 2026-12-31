# Replication record

Back to the [README](README.md).

This page says what was measured and how, how the numbers compare with those of the paper, what did not come out, and what is still open.

## What was measured

- One run on 27 December 2026: the first 300 questions each of MuSiQue, HotpotQA and 2WikiMultiHopQA, with pools of 50 passages from the dense retriever e5. One call per question and method, no repetition.
- The model is `claude-haiku-5-5`, called through the command line of Claude Code, as reranker and as reader. The paper uses Qwen2.5-14B-Instruct-AWQ and 1,000 questions of each data set.
- The questions, the comparisons and the tolerances were written down before the first call, except that the recall of the retriever alone was already known. A tolerance covers the chance of the questions, not another model.
- Three questions are left out for every method, because RankGPT's reply to them could not be read: one of MuSiQue and two of 2WikiMultiHopQA. That leaves 299, 300 and 298 questions, 897 together. GBR answered all three; with them its gain over the retriever is +0.113 in place of +0.112.
- 95% intervals come from a paired bootstrap over the questions with 10,000 samples. They hold the chance of the questions only, not that of a second run.
- After the measurement three things changed in the package:
  - `claude -p` no longer opens a file that a passage names as `@path`. Of the 5,593 requests of the run 35 hold an `@`; none was read as a path, and the text that is sent is the same.
  - The bridge prompt asks for as many passages as `selection_size` says. The run used the default of 5, which is what the prompt said before.
  - When a corpus holds a gold passage twice, either copy counts as found. MuSiQue holds two passages twice, and neither is a gold passage of any question.
- The kept replies were then scored again with the changed code: every request was the same as in the run, and so was every score of every question.

### Measure again

recall@5 and F1 of five methods on 300 questions from each of the three data sets cost about $5.00. You need the question and corpus files from the HippoRAG release, and the pools that `repro/pools.py` builds from them with the extra `local`. We did not run this from a fresh copy.

```bash
python repro/compare.py --data ../data/musique.json ../data/hotpotqa.json ../data/2wikimultihopqa.json --replies ../artifacts/replies.jsonl --limit 300 --reader
```

## recall@5 beside the paper

In percent. A question that was left out counts as 0 here, which makes our values up to 0.5 points too low.

| Data set | Method | Paper | Ours | Tolerance | Within |
|---|---|---|---|---|---|
| MuSiQue | the retriever's first five (1,000 questions) | 55.2 | 57.1 | ±2.5 | yes |
| MuSiQue | RankGPT | 56.9 | 67.8 | ±3.5 | **no** |
| MuSiQue | SetR-ZS | 58.5 | 68.6 | ±3.5 | **no** |
| MuSiQue | GBR | 62.1 | 70.3 | ±3.5 | **no** |
| HotpotQA | the retriever's first five (1,000 questions) | 87.1 | 86.6 | ±2.5 | yes |
| HotpotQA | RankGPT | 87.5 | 92.3 | ±3.5 | **no** |
| HotpotQA | SetR-ZS | 90.0 | 94.5 | ±3.5 | **no** |
| HotpotQA | GBR | 93.3 | 94.8 | ±3.5 | yes |
| 2WikiMultiHopQA | the retriever's first five (1,000 questions) | 70.9 | 71.2 | ±2.5 | yes |
| 2WikiMultiHopQA | RankGPT | 76.3 | 81.2 | ±3.5 | **no** |
| 2WikiMultiHopQA | SetR-ZS | 74.7 | 80.9 | ±3.5 | **no** |
| 2WikiMultiHopQA | GBR | 78.4 | 80.3 | ±3.5 | yes |

5 of 12 numbers lie within the tolerance. All seven others are higher than in the paper. The other model is a likely reason, but we did not test it alone: the authors' own code rises by 3.8 to 12.5 points on the same questions when it gets our model, and with the same model our code and theirs differ by at most 1.2 points. Temperature and output limit differ too and were not separated from the model. On MuSiQue, over the same 299 questions, the authors' code scores 60.8 with the paper's model and 70.5 with ours, and our code scores 70.5 with ours (95% interval of the difference -1.4 to +1.3).

The paper gives one value for each data set and none for the three together, so the 0.821 of the README has no number of the paper beside it.

## The lead of GBR over each method

Points of 100, with the 95% interval. **Bold** marks a difference that is clear of zero and against GBR.

| recall@5 | MuSiQue (299) | HotpotQA (300) | 2WikiMultiHopQA (298) |
|---|---|---|---|
| over the retriever's first five | +15.1 (+12.5 to +17.7) | +8.8 (+6.7 to +11.2) | +9.7 (+7.6 to +11.9) |
| over RankGPT | +2.5 (+0.4 to +4.5) | +2.5 (+1.2 to +3.8) | **-0.8 (-1.7 to -0.2)** |
| over SetR-ZS | +1.7 (+0.1 to +3.3) | +0.3 (-0.3 to +1.0) | **-0.6 (-1.3 to -0.1)** |

Over all 897 questions GBR is 1.4 points ahead of RankGPT (+0.5 to +2.2) and 0.5 ahead of SetR-ZS (-0.1 to +1.1). With the paper's Qwen2.5-14B, the authors' published results on the same questions put it 3.7 and 3.5 ahead. The authors' code with our model gives +1.6 and +0.3, so the smaller lead comes with the model, not from this code. The paper did not run RankGPT or SetR-ZS with a stronger model.

The paper's claim: “Across four retrievers and six benchmarks it improves recall@5 (significantly on every multi-hop cell), never significantly loses on F1, and surpasses a zero-shot set selector.” It reports a clear win in all 48 comparisons of this kind. Here two of nine are losses. With the authors' code and our model GBR is behind on 2WikiMultiHopQA too, but not clearly: -0.4 (-1.1 to +0.2) to RankGPT and -0.1 (-0.3 to 0.0) to SetR-ZS. With their code and the paper's model it leads there by 2.6 and 4.6 points.

F1 of the answers that the reader gives from the five passages:

| Mean F1 | MuSiQue (299) | HotpotQA (300) | 2WikiMultiHopQA (298) |
|---|---|---|---|
| the retriever's first five | 33.2 | 51.3 | 34.4 |
| RankGPT | 41.0 | 55.5 | 39.3 |
| SetR-ZS | 42.1 | 53.5 | 39.5 |
| GBR, first stage only | 41.7 | 56.8 | 37.3 |
| GBR | 41.9 | 57.9 | 37.3 |

| Lead of GBR in F1 | MuSiQue (299) | HotpotQA (300) | 2WikiMultiHopQA (298) |
|---|---|---|---|
| over the retriever's first five | +8.7 (+4.7 to +12.7) | +6.5 (+2.8 to +10.3) | +3.0 (-1.0 to +7.0) |
| over RankGPT | +0.9 (-2.5 to +4.3) | +2.4 (-1.2 to +6.0) | -1.9 (-6.0 to +2.2) |
| over SetR-ZS | -0.2 (-3.1 to +2.7) | +4.3 (+1.4 to +7.4) | -2.2 (-4.8 to +0.5) |

- No loss in F1 is clear of zero, as the paper says. The intervals are wide: on 2WikiMultiHopQA a loss of several points is not ruled out.
- On 2WikiMultiHopQA GBR has a lower F1 than both other rerankers, and its gain over no reranking is not clear of zero. In the paper it is ahead in 40 of 48 comparisons and tied in 8.
- The authors' code was run with our model for recall@5 only. Whether its F1 is lower there too is not known.

## What did not come out

- **The two losses in recall@5 on 2WikiMultiHopQA**, above.
- **A clear lead over the zero-shot set selector.** Over the 897 questions GBR is 0.5 points ahead of SetR-ZS (-0.1 to +1.1).
- **A clear gain of the second stage.** The look-up of entities adds 0.25 points (-0.01 to +0.55).
- **3.5 times fewer output tokens than RankGPT.** Here it is 597 against 759 per question, 1.3 times fewer. Our model probably writes reasoning that is counted as output; this is a guess, not measured.

## Not measured

The paper has 191 rows of results. The 12 numbers above come from 3 of them. The rest:

| Rows | Why they were not run |
|---|---|
| 120 | They belong to Qwen2.5 on a large graphics card with all 1,000 questions |
| 52 | They need PropRAG, HippoRAG2, HopRAG, the news benchmark or GPT-4o |
| 13 | They state no number |
| 3 | They repeat the main claim, which the run above tests as the gain over no reranking |

The probe that adds the true bridge to the question, the single-hop data sets, the news benchmark and the cross-encoder are implemented and tested with small inputs, but no number of the paper was repeated with them.

## Against the authors' code

This code was written from the paper alone and frozen before the [authors' code](https://github.com/jeewooyoon-raondata/GBR-AAAI27) was opened. Then the same 179 small cases ([`diff/cases`](diff/cases)) went through both.

| | Same output | Different |
|---|---|---|
| First look, nothing changed yet | 139 of 179 | 40: the paper does not say 30, ours is against the paper 9, theirs is against the paper 1 |
| After our fixes, with their code open | 150 of 179 | 29, each with the open point in its case file |

Only the first row shows how much we got right from the paper alone.

The authors also publish 3,000 replies of their model with the five passages chosen from each. From the same replies our code chose the same five for 2,793 before any fixes, and for all 3,000 after them. This covers what happens after the reply, not the prompt or the model.

A model of another family sorted the 40. Four of the 9 cases against us rest on which names in the chain count as its entities, and we do not agree with that ruling; the numbers stand as they were given.

Where the two still differ:

- **A chain that cites nothing.** We start from what the model proposes and leave places free for a grounded passage. The authors' code fills up in the order of the retriever first; `RerankSettings(fidelity="official")` does the same.
- **How a citation may be written.** We also read `[ 9 ]` and `[8, 12]`.
- **Long passages.** We read the entities of the whole passage, the authors' code those of the first 2,000 characters.
- **Dates.** We leave out `4 July 1776` and `May 1950` as dates, in the chain and in the index. Their code knows bare months and bare numbers only.
- **An insertion limit of zero** inserts nothing here and one passage there.
- **The control of the bridge probe** is matched in length, type and frequency here, as the paper says. Their code takes the bridges of the next question.
- **Accented letters** stay inside a word here when overlap is counted.
- **A first-step passage outside the pool** counts as missed here and is left out there.
- **A saved index of names.** The authors' script [saves only the names](https://github.com/jeewooyoon-raondata/GBR-AAAI27/blob/817b60ac2d7fb4913783d3277396bccb822577b3/scripts/build_corpus_ner.py#L19), not which tagger or which rules found them. If either changes, an old file is still read and can change which passages are chosen, without an error. This is a risk in their code, not something we saw go wrong. Our file records the tagger, the corpus and a format number, and one that does not fit is refused. A test fails when the rules change and the number does not (`tests/test_index_unit.py::test_new_rules_for_names_need_a_new_index_format`).
- **A reply that is not in the asked form** is an error here. Their code returns the order of the retriever.
- **Baseline prompts** are longer here, because the parts that the paper leaves out come from the published RankGPT prompt.

## The paper's words behind each step

The steps are those of the table "How it works" in the README. All quotes are from §1 of the paper.

| Step | The paper says |
|---|---|
| Find what is missed | “the bottleneck is selection, not retrieval” |
| Test the cause | “An oracle bridge-injection probe establishes the cause, not just the correlation.” |
| Choose passages | “whose workhorse is a single-call, bridge-aware selection (chaining)” |
| Add the missed name | “LLM-free second stage grounds the recovered bridge by a named-entity index lookup” |
| Find the ceiling | “We characterize the realizable ceiling of fixed-pool reranking” |

## Choices where the paper is silent

The README has the five that matter most. The others:

| Open in the paper | Our choice |
|---|---|
| Whether passage numbers start at 0 or 1 | 1 |
| Whether the index reads titles (§4.3) | Yes: title, full stop, text |
| How the tagger reads the chain (§4.2) | All steps as one text with their marks, as in the authors' code |
| Words and stopwords for the overlap (§3) | Runs of letters and digits; the stopword list of the authors' code |
| Groups of low and high overlap (§3) | The lowest and the highest third; equal values stay together |
| How articles are cut into chunks of 256 words (§5) | Whole sentences until 256 words are reached, no overlap |
| Seed of the bootstrap (Appendix G) | 0, a setting |
| A baseline reply with fewer than five numbers (Appendix F) | Filled in the order of the retriever |
| Prompts and end of the interleaved loop (Appendix J) | One sentence per step is the next query; it ends at `So the answer is:` or after 6 steps |
| Denominator of the two kinds of missed gold (Table 15) | The missed gold, as the numbers of the table show |
| Temperature 0 with a model that takes none | The client does not send it |

## How the code was checked, and how far

- 344 statements of the paper and of ordinary library use were taken as things to implement. 341 have a named test. Three differ from the paper on purpose, all for one reason: the default model is Claude.
- The tests in `tests/spec` were written from the paper by another agent than the one that wrote the code. [`tests/spec/branches.jsonl`](tests/spec/branches.jsonl) lists the sentence behind each of them.
- That does not make every statement equally sure. 130 of the 344 have such a test and also passed a review by two other models, and for 52 of these the authors' code gives the same output or a number of the paper came out. 23 have one of the two. **The other 191 have neither and rest on our reading and our own tests.**
- 391 small faults were put into the code, one at a time. The tests noticed 222 and missed 169.
- Speed on the same small cases: 2.18 seconds against 1.68 for the authors' code. In real use the time goes to the model.

## Still open

Remarks of the reviewing models that were not settled:

- **Prompts.** The tests check the texts of Appendix F where they are built, not as a model receives them. Both reviewers wanted the second for the system texts, the steps and the reply form of all three methods. Both found the texts themselves right.
- **SetR-ZS writes more than the paper asks.** Its reply also holds the list of needed facts, while Appendix F.3 describes the selected numbers alone. That can change its choice and its output tokens, and so the comparison with it.
- **Four readings of the paper** on which a reviewer disagrees with us or with the paper itself: which chunks of a news article count as gold when a fact occurs twice; filling up a short RankGPT ranking; filling up a short SetR-ZS selection; the denominator in Table 15.
- **NQ.** The test of its size builds the benchmark in memory and does not read the published file.
- **`repro/compare.py`** calls the model for every request that has no kept reply, so running it again without the kept replies costs money. With `--methods cross-encoder` it still wants a Claude client, although that method needs none.
- **`tools/prod/bench.py`** reports how long a question takes, not how many are answered per second.
- **15 parts were changed after a reviewer had approved them.** Only the review of that change looked at them again.

Known defects:

- A corpus that holds the same passage twice counts both copies when it is decided whether a name is rare.
- The client for the Claude API was not run on a real model; the real replies came through Claude Code.
