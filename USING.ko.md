# 내 것으로 바꿔 쓰기

[English](USING.md) | 한국어

내 검색기 뒤에 재정렬기를 붙이고, 색인을 저장하고, 모델을 고르는 방법입니다.

## 1. 내 프로젝트에 설치하기

```bash
uv add "grounded-bridge[anthropic,spacy] @ git+https://github.com/tryumanshow/grounded-bridge-rebuilt"
uv add "en-core-web-sm @ https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"
```

- 둘째 줄은 이름을 찾는 spaCy의 작은 영어 모델을 설치합니다. 첫째 줄만으로는 설치되지 않습니다.
- Python 3.12 이상이 필요합니다. 프로젝트 이름은 `grounded-bridge`가 아니어야 합니다. `uv add`는 프로젝트와 이름이 같은 패키지를 받지 않습니다.
- `spacy` 없이 쓰려면 `tagger`를 직접 넘깁니다. `grounded_bridge.core.contracts`의 `EntityTagger`에 있는 메서드를 갖춘 객체면 됩니다.

## 2. 검색기 뒤에 붙이기

[`examples/after_retriever.py`](examples/after_retriever.py)는 그대로 실행되는 프로그램입니다. 두 곳을 내 것으로 바꿉니다.

- `CORPUS`에는 검색기가 돌려줄 수 있는 문단을 **전부** `Passage(id, title, text)`로 넣습니다. 같은 id를 두 번 쓸 수 없습니다. 재정렬기는 이름이 문단 몇 개에 나오는지 여기서 세고, 여기에 없는 문단은 받지 않습니다.
- `search`는 내 검색기입니다. 찾은 문단을 관련성이 높은 순서로 돌려줍니다. 우리는 50개로 측정했습니다.

`find`는 프롬프트에 넣을 문단 다섯 개를 돌려줍니다. 모델에 연결할 수 없거나, 모델이 거절하거나, 답의 형식이 다르면 패키지가 `GroundedBridgeError`를 일으킵니다. 그러면 `find`는 오류를 기록하고 검색기의 상위 다섯 문단을 돌려줍니다.

`rerank`의 결과에서는 문단을 고른 까닭도 볼 수 있습니다.

| 필드 | 내용 |
|---|---|
| `passages` | 고른 문단, 읽을 순서대로 |
| `chain.hops` | 모델이 쓴 추론 단계 |
| `bridges` | 추론 단계에 나온 이름 가운데 말뭉치에서 찾은 것 |

`RerankSettings(selection_size=...)`로 고를 문단 수를 바꿉니다. 논문과 우리 측정은 다섯 개를 씁니다.

## 3. 색인 저장하기 <a id="index"></a>

- `index_file`을 주면 처음 시작할 때 말뭉치 전체를 읽어 색인을 저장하고, 다음부터는 그 파일을 읽습니다.
- 색인 파일은 한 문단 모음에만 맞습니다. 문단을 더하거나 빼거나 고치면 `open_reranker`가 그 파일을 받지 않습니다. 새 파일 이름을 주면 색인을 새로 만듭니다. 문단 몇 개만 더하는 기능은 없습니다.
- 파일을 둘 폴더는 미리 있어야 합니다.
- 재정렬기는 질문마다 열지 말고, 프로그램이 시작할 때 한 번만 엽니다.

## 4. 모델 고르기 <a id="models"></a>

| `model=` | 읽는 값 | 실제 모델로 테스트했는지 |
|---|---|---|
| `grounded_bridge.adapters.claude_code_model`의 `ClaudeCodeModel("claude-haiku-5-5")` | `claude` 명령의 로그인 | 예 |
| `grounded_bridge.adapters.claude_model`의 `ClaudeModel("claude-haiku-5-5")` | `ANTHROPIC_API_KEY` | 아니요 |
| `grounded_bridge.adapters.openai_model`의 `OpenAIModel(name, base_url=...)`, `openai` 추가 설치 | `OPENAI_API_KEY`, 직접 띄운 서버라면 키 없이 | 아니요 |
| 직접 만든 객체 | 원하는 대로 | 아니요 |

- `model`을 주지 않으면 `ClaudeModel`의 기본 모델을 사용하며, 유료 API입니다.
- `claude` 명령의 로그인을 쓰는 방식은 개인 연구용입니다. 제품이나 서비스에 쓰거나 다른 사람의 요청을 처리하려면 API 키가 필요합니다.
- 직접 만든 객체에는 `name` 속성과 `ModelReply`를 돌려주는 `complete(request)` 메서드가 필요합니다. `request`에는 `system`, `prompt`, 그리고 답이 따라야 할 JSON 스키마인 `reply_schema`가 있습니다. 모델 호출이 실패하면 `ModelCallError`를 일으켜야 `find`가 검색기의 결과로 넘어갑니다.
- 우리 점수는 Claude Haiku 5.5로 얻은 것입니다. 모델의 능력에 따라 점수가 달라질 수 있습니다.

## 5. 걸리는 시간 <a id="time"></a>

예제의 문단 세 개와 Claude Haiku 5.5로, 다른 작업이 많은 노트북에서 `claude` 명령을 통해 측정했습니다.

| | 초 |
|---|---|
| 프로그램 전체, 첫 실행 | 31 |
| 프로그램 전체, 그다음 실행 | 5 |
| 계속 켜져 있는 프로그램에서 질문 하나 | 3~10 |

문단이 50개면 모델이 더 많이 읽습니다. 벤치마크에서는 문항당 6,598토큰이었습니다.

## 6. 쓰기 전에 알아 둘 점

먼저 [결과](README.ko.md#결과)와 [한계](README.ko.md#한계와-남은-결함)를 읽어 보세요. 다른 재정렬 방법과의 차이는 작고, 검색기 하나로만 측정했습니다. MCP 서버는 없습니다.
