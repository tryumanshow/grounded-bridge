# grounded-bridge

[English](README.md) | 한국어

![레포 소개 카드: Claude Haiku 5.5로 멀티홉 질문 897개를 평가한 recall@5. 검색기만 쓰면 70.9, GBR을 쓰면 82.1](assets/card.png)

논문 "Reranking Misses the Bridge: Diagnosing Multi-Hop RAG Failures with Grounded-Bridge Reranking" ([arXiv 2612.06892](https://arxiv.org/abs/2612.06892))의 비공식 재구현입니다. [tryumanshow](https://github.com/tryumanshow)가 만들었습니다.

여러 단계를 거쳐야 답이 나오는 멀티홉 질문용 Python 재정렬기(reranker)입니다. 재정렬기는 검색기가 찾아온 문단의 순서를 다시 매겨, 답에 필요한 문단을 앞으로 올립니다. 이 재정렬기는 언어 모델을 한 번 호출해 추론 단계를 쓰게 합니다. 그리고 추론에 나온 이름을 찾아, 질문에는 없던 문단을 위로 올립니다.

## 결과

**논문의 주장대로, 검색기만 쓸 때보다 답에 필요한 문단을 더 많이 찾습니다.** 지표는 recall@5입니다. 답에 필요한 문단 가운데 최종 다섯 문단에 들어간 비율입니다.

| | recall@5, 질문 897개 | 검색기만 쓸 때와의 차이 (95% 구간) | 문항당 토큰 |
|---|---|---|---|
| 검색기의 상위 다섯 문단 | 0.709 | | 0 |
| GBR (이 레포) | 0.821 | +0.112 (+0.098 ~ +0.126) | 6,598 |
| 저자 코드 | 0.823 | +0.114 (+0.099 ~ +0.128) | 6,105 |

- **모델:** 재정렬과 답변에 Claude Haiku 5.5를 썼습니다. 논문은 Qwen2.5-14B-Instruct-AWQ를 썼고, 작은 실험에서는 Qwen2.5-7B와 GPT-4o도 썼습니다. 이 모델들로는 실행하지 않았습니다. 모델의 능력에 따라 결과가 달라질 수 있습니다. 같은 질문에서 저자 코드의 점수도 우리 모델로 실행하면 저자가 공개한 결과보다 3.8~12.5점 높습니다. 다만 temperature와 출력 길이 제한도 함께 달랐습니다. 채점에는 모델을 쓰지 않습니다.
- **측정 조건:** MuSiQue, HotpotQA, 2WikiMultiHopQA에서 앞의 질문 300개씩을 썼고, 다른 방법의 답을 읽을 수 없었던 3개는 뺐습니다. 후보는 dense 검색기 e5가 준 문단 50개입니다. 2026-12-27에 한 번 측정했습니다.
- **다른 재정렬 방법과의 차이는 작습니다.** RankGPT는 모델이 문단의 순서를 매기는 방법이고, SetR은 모델이 문단 묶음을 고르는 방법입니다. 100점 만점에서 RankGPT보다 1.4점 높습니다(+0.5 ~ +2.2). SetR보다는 0.5점 높지만 뚜렷한 차이는 아닙니다(-0.1 ~ +1.1).
- **2WikiMultiHopQA에서는 두 방법보다 낮습니다.** recall@5가 RankGPT보다 0.8점, SetR보다 0.6점 낮고, 두 차이 모두 유의합니다. 답변의 단어가 정답과 겹치는 정도인 F1은 37.3으로, 39.3과 39.5보다 낮습니다. F1의 차이는 유의하지 않습니다.
- **상승폭은 대부분 모델 호출에서 나옵니다.** 이름을 찾는 단계가 더하는 것은 0.25점(-0.01 ~ +0.55)이라 효과가 없는 경우와 구별되지 않습니다.
- **출력 토큰은 RankGPT보다 1.3배 적습니다.** 논문은 3.5배 적다고 보고합니다.
- **논문의 수치 12개를 측정했고, 5개가 미리 정한 허용 오차(2.5점 또는 3.5점) 안에 들었습니다.** 나머지 7개는 논문보다 높습니다. 논문은 데이터셋마다 질문 1,000개를 측정했습니다.

데이터셋별 수치, 논문이나 저자 코드와의 비교, 측정하지 않은 것은 [REPLICATION.md](REPLICATION.md)(영어)에 있습니다.

## 실행 방법

Python과 [uv](https://docs.astral.sh/uv/)가 필요합니다.

```bash
git clone https://github.com/tryumanshow/grounded-bridge-rebuilt
cd grounded-bridge-rebuilt
uv sync --extra anthropic --extra spacy
uv run python -m spacy download en_core_web_sm
```

### API 키 없이

[`examples/demo.py`](examples/demo.py)는 모델 대신 미리 정해 둔 답을 쓰는 예제입니다.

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

출력:

```text
Question: In which town was the director of The Silver Harbor born?
The retriever's first two:  The Silver Harbor, Silver Harbor, Maine
The model's chain:          h1: [1] -> director = Ada Quill
Bridge found in the corpus: ada quill
Selected:                   The Silver Harbor, Ada Quill
```

### 실제 모델로

[`examples/with_claude.py`](examples/with_claude.py)는 문단 세 개를 주고 Claude에게 질문하는 예제입니다. `claude-code`를 붙이면 본인의 [Claude Code](https://code.claude.com/docs/en/overview) 로그인을 사용합니다.

```bash
.venv/bin/python examples/with_claude.py claude-code
```

선택한 문단을 관련성이 높은 순서로 출력하고, 이어서 찾아낸 이름을 출력합니다. 아래는 `claude-opus-5-6`으로 실행한 결과입니다.

```text
['Lothair II', 'Tours', 'Aachen']
['ermengarde of tours']
```

로그인을 쓰는 방식은 개인 연구용입니다. 제품이나 서비스에 쓰거나 다른 사람의 요청을 처리하려면 API 키가 필요합니다([약관](https://code.claude.com/docs/en/legal-and-compliance)). `claude-code` 없이 실행하면 유료 API를 호출하며 `ANTHROPIC_API_KEY`가 필요합니다.

벤치마크를 실행하는 방법은 [Measure again](REPLICATION.md#measure-again)(영어)에 있습니다. 비용은 약 $5입니다.

## 내 코드에 넣기

레포를 받지 않아도 됩니다. 내 프로젝트에서 설치합니다.

```bash
uv add "grounded-bridge[anthropic,spacy] @ git+https://github.com/tryumanshow/grounded-bridge-rebuilt"
uv add "en-core-web-sm @ https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"
```

재정렬기를 검색기 바로 뒤에 끼웁니다. [`examples/after_retriever.py`](examples/after_retriever.py)를 내 프로젝트에 저장하고 `CORPUS`와 `search`를 내 것으로 바꿉니다.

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

프롬프트에 넣을 문단의 제목을 출력합니다.

```text
Lothair II
Tours
Aachen
```

- **다시 시작해도 유지하기:** `index_file`이 이름 색인을 파일에 저장하므로 말뭉치는 한 번만 읽습니다. 문단이 바뀌면 다른 파일 이름을 씁니다. [자세히](USING.ko.md#index).
- **내 모델 쓰기:** `model`에 다른 모델을 넣거나, `name`과 `complete` 메서드가 있는 객체를 직접 만들어 넣습니다. [모델 호출 방식](USING.ko.md#models).
- **모델 호출이 실패하면** `find`는 검색기의 상위 다섯 문단을 돌려줍니다.
- **시간:** 문단 세 개와 Claude Haiku 5.5로 질문 하나에 3초쯤 걸렸고, 거의 전부 모델 호출 시간입니다. [측정한 시간](USING.ko.md#time).
- MCP 서버는 없습니다.

## 작동 방식

| 단계 | 하는 일 | 코드 | 테스트 |
|---|---|---|---|
| 놓친 문단 진단 (§1) | 후보에는 있지만 상위 다섯에 들지 못한 정답 문단의 비율과 순위를 측정합니다. 질문과 겹치는 단어가 적은 문단일수록 순위가 더 낮은지도 확인합니다. | [`diagnose_pools`](src/grounded_bridge/evaluation/diagnosis.py#L77-L119) | [diagnosis of pools](tests/test_scores_unit.py#L133-L141) |
| 원인 확인 (§1) | 정답 연결 고리의 이름을 질문에 붙여 후보 순위를 다시 매깁니다. 비교용으로 다른 질문에서 고른 비슷한 이름도 같은 방식으로 실험합니다. | [`probe_bridges`](src/grounded_bridge/evaluation/bridge_probe.py#L96-L143) | [only the true bridge lifts the last step](tests/test_benchmark_unit.py#L210-L230) |
| 문단 선택 (§1) | 문단 번호를 인용하는 추론 단계를 호출 한 번으로 모두 생성합니다. 인용된 문단은 추론 단계 순서대로 선택합니다. | [`BridgeChain`](src/grounded_bridge/method/chain.py#L20-L78) | [numbers come from the chain in its order](tests/test_method_unit.py#L35-L38) |
| 빠진 이름 보충 (§1) | 추론 단계에서 이름을 추출하고, 말뭉치의 적은 문단에만 나오는 이름을 남깁니다. 그 이름이 들어 있는 후보 문단을 결과에 추가합니다. | [`GroundedBridgeReranker.select`](src/grounded_bridge/method/reranker.py#L148-L177) | [bridge brings up a passage the chain does not cite](tests/test_method_unit.py#L81-L88) |
| 상한 계산 (§1) | 정답 문단을 선택된 것, 후보에 있었지만 탈락한 것, 후보에 없었던 것으로 나누어 셉니다. | [`account_for_gold`](src/grounded_bridge/evaluation/retrieval_scores.py#L131-L173) | [every gold passage is counted once](tests/test_scores_unit.py#L37-L43) |

각 단계의 근거가 된 논문 문장은 [REPLICATION.md](REPLICATION.md#the-papers-words-behind-each-step)(영어)에 있습니다.

## 아키텍처

- **모듈러 모놀리스(modular monolith):** 내 프로세스 안에서 도는 라이브러리 하나이고, 단위마다 폴더가 따로 있습니다 ([`GroundedBridgeReranker`](src/grounded_bridge/method/reranker.py#L59-L184)).
- **포트와 어댑터(ports and adapters):** 리랭커는 모델과 개체 추출기의 규격만 알고, 실제 연결은 도구별 클래스가 맡습니다 ([`LanguageModel`](src/grounded_bridge/core/contracts.py#L156-L178), [`ClaudeModel`](src/grounded_bridge/adapters/claude_model.py#L19-L93)).
- **import 방향**은 왼쪽에서 오른쪽뿐이고 테스트로 확인합니다: `retrieval`, `evaluation`, `app`, `testing` → `baselines`, `adapters` → `method` → `prompts`, `index` → `core`. 아래 이유는 설계를 확정한 뒤에 적었습니다.

| 선택 | 이유 | 고르지 않은 방법 | 대가 | 누구의 이유 |
|---|---|---|---|---|
| 어떤 검색기의 결과든 받아서 순위를 다시 매깁니다. | 검색이 끝난 뒤에 동작하므로 지금 쓰는 검색을 그대로 둘 수 있습니다. | 검색과 리랭커를 하나로 묶는 방법. | 검색이 놓친 문서는 되찾을 수 없습니다. | 논문 |
| 모델을 호출하는 단계(`reason`)와 호출하지 않는 단계(`select`)를 나눴습니다. | 모델을 다시 호출하지 않고 둘째 단계만 다른 설정으로 반복할 수 있습니다. | 둘을 한꺼번에만 하는 메서드 하나. | 직접 나눠 호출할 때는 두 단계에 같은 문서를 넘겨야 합니다. | 우리 |
| 문서 전체의 이름을 한 번만 뽑아 색인에 보관합니다. | 어떤 이름이 드문지는 찾은 문서만이 아니라 문서 전체를 봐야 알 수 있습니다. | 질문마다 이름을 다시 뽑는 방법. | 문서가 바뀌면 색인을 다시 만들어야 합니다. | 논문 |

## 논문이 명확하지 않은 부분과 우리의 선택

| 논문 | 구현 선택 | 이유 |
|---|---|---|
| 한 부분에서는 추론 단계 안의 인용이 선택을 결정한다고 설명합니다. 다른 부분에서는 답변에 `selected` 필드를 둡니다. | 추론 단계에 나온 문단 번호를 모두 사용합니다. 번호가 하나도 없으면 모델이 제안한 문단에서 시작하고, 이름으로 찾은 문단이 남은 자리에 들어갈 수 있습니다. `RerankSettings(fidelity="official")`로 설정하면 저자 코드처럼 검색기 순위대로 자리를 먼저 채웁니다. | Algorithm 1은 추론 단계에서 인용을 추출하며, 저자 코드도 같은 방식입니다. 저자가 공개한 답변 3,000개에서는 이 설정에 따른 차이가 없었습니다. 그중 8개는 아무 문단도 인용하지 않습니다. |
| 프롬프트에 문단을 넣지만, 얼마나 넣는지는 밝히지 않습니다. | 문단마다 제목 전체와 본문의 처음 200자를 넣습니다. | 입력 토큰 수가 Table 6에 적힌 값과 비슷해집니다. |
| SetR-ZS는 필요한 사실을 먼저 적으라고 지시합니다. 그런데 답변은 선택한 번호뿐이라고 설명합니다. | 답변에 사실 목록도 포함하게 하고, 번호만 사용합니다. | 목록을 출력할 필드가 없으면, 먼저 생각하지 않는 모델은 이 단계를 건너뜁니다. |
| Qwen2.5-14B가 순위를 다시 매기고 답변도 생성합니다. | 기본 모델은 Claude입니다. 논문의 모델은 OpenAI 호환 서버로 사용할 수 있습니다. | 이 프로젝트는 Claude로 측정하며, 그래픽 카드가 없습니다. |
| 답변 모델에 추론 과정을 써 내려가는 예시를 보여 줍니다. | 모든 방법에서 똑같이 Claude에게 답만 요청합니다. | 추론 과정을 써 달라고 요청하면 Claude가 거절합니다. |

## 한계와 남은 결함

- Claude API를 호출하는 코드는 실제 모델로 실행하지 않았습니다. 실제 답변은 Claude Code로 받았습니다.
- dense 검색기 하나로만 측정했습니다. 논문의 그래프 검색기(PropRAG, HippoRAG2, HopRAG)는 이 패키지에 없습니다. 다만 그 검색 결과를 후보 목록으로 넘길 수는 있습니다.
- 추론 단계에 나온 문단 번호는 모두 인용으로 처리합니다. 모델이 제외하려고 언급한 번호도 포함됩니다. 그래서 설명이 긴 모델을 쓰면 모델 스스로 제외한 문단도 자리를 차지합니다. 논문과 저자 코드도 같은 방식입니다.
- 같은 문단이 말뭉치에 두 번 있으면, 이름이 얼마나 드문지 계산할 때도 두 번 셉니다.
