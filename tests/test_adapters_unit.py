"""The adapters against a local server, a local command and a local module that stand in for the real ones."""

import json
import socket
import stat
import sys
import threading
import time
from collections.abc import Iterator, Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import spacy

from grounded_bridge import Passage
from grounded_bridge.adapters import claude_code_model
from grounded_bridge.adapters.claude_code_model import ClaudeCodeModel
from grounded_bridge.adapters.claude_model import THINKING_TOKENS, ClaudeModel
from grounded_bridge.adapters.cross_encoder import CrossEncoderScorer
from grounded_bridge.adapters.openai_model import OpenAIModel
from grounded_bridge.adapters.sentence_encoder import SentenceEncoder
from grounded_bridge.adapters.spacy_tagger import SpacyTagger
from grounded_bridge.app.assembly import open_reranker
from grounded_bridge.core.config import SPACY_MODEL
from grounded_bridge.core.contracts import (
    EntityTagger,
    LanguageModel,
    Mention,
    ModelRequest,
    RelevanceScorer,
    TextEncoder,
    TokenUsage,
)
from grounded_bridge.core.errors import (
    ArgumentTypeError,
    ArgumentValueError,
    IndexFileError,
    MissingResourceError,
    ModelCallError,
    ModelRefusalError,
    ModelReplyError,
)
from grounded_bridge.testing.fakes import PhraseTagger, ScriptedModel

SCHEMA = {"type": "object", "properties": {"selected": {"type": "array", "items": {"type": "integer"}}}}
CORPUS = [Passage("a", "Castricum", "A town in North Holland."), Passage("b", "", "Nothing.")]
REQUEST = ModelRequest("Answer in JSON.", "Which ones?", SCHEMA, max_tokens=100, temperature=0.7)


class FakeServer:
    """Gives the next (status, body) and keeps what it was sent."""

    def __init__(self) -> None:
        self.replies: list[tuple[int, dict[str, object]]] = []
        self.bodies: list[dict[str, object]] = []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                fake.bodies.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                status, body = fake.replies.pop(0)
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(body).encode())

            def log_message(self, *_: object) -> None:
                pass

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.http.server_port}"


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeServer]:
    fake = FakeServer()
    threading.Thread(target=fake.http.serve_forever, daemon=True).start()
    monkeypatch.setenv("ANTHROPIC_BASE_URL", fake.url)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "for the local server")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    yield fake
    fake.http.shutdown()
    fake.http.server_close()


def claude_message(text: str, stop_reason: str = "end_turn") -> dict[str, object]:
    return {
        "id": "m",
        "type": "message",
        "role": "assistant",
        "model": "claude",
        "content": [{"type": "text", "text": text}],
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 7, "output_tokens": 3},
    }


def gpt_completion(text: str | None, finish_reason: str = "stop", refusal: str | None = None) -> dict[str, object]:
    message = {"role": "assistant", "content": text, "refusal": refusal}
    return {
        "id": "c",
        "object": "chat.completion",
        "created": 0,
        "model": "gpt",
        "choices": [{"index": 0, "finish_reason": finish_reason, "message": message}],
        "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10},
    }


def test_claude_gets_the_form_and_room_to_think_but_no_temperature(server: FakeServer) -> None:
    server.replies = [(200, claude_message("{}"))]
    model = ClaudeModel()
    assert isinstance(model, LanguageModel)
    reply = model.complete(REQUEST)
    assert (reply.text, reply.usage) == ("{}", TokenUsage(7, 3, 1))
    (body,) = server.bodies
    assert body["output_config"] == {"format": {"type": "json_schema", "schema": SCHEMA}}
    assert body["max_tokens"] == 100 + THINKING_TOKENS
    assert "temperature" not in body


def test_every_model_gets_the_system_text_and_the_example(
    server: FakeServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked = ModelRequest("Be brief.", "Q2", examples=(("Q1", "A1"),))
    turns = [
        {"role": "user", "content": "Q1"},
        {"role": "assistant", "content": "A1"},
        {"role": "user", "content": "Q2"},
    ]
    server.replies = [(200, claude_message("A2")), (200, gpt_completion("A2"))]
    assert ClaudeModel().complete(asked).text == "A2"
    assert OpenAIModel("gpt", base_url=server.url).complete(asked).text == "A2"
    claude, gpt = server.bodies
    assert (claude["system"], claude["messages"]) == ("Be brief.", turns)
    assert gpt["messages"] == [{"role": "system", "content": "Be brief."}, *turns]
    assert "output_config" not in claude
    assert "response_format" not in gpt
    call = install_command(tmp_path, '{"result": "A {2}", "stop_reason": "end_turn"}', monkeypatch)
    assert ClaudeCodeModel().complete(asked).text == "A {2}"
    arguments, prompt, _ = json.loads(call.read_text())
    assert arguments[arguments.index("--system-prompt") + 1] == "Be brief."
    assert prompt == "Q1\nA1\n\nQ2"


def test_gpt_gets_the_form_and_the_temperature(server: FakeServer) -> None:
    server.replies = [(200, gpt_completion("{}"))]
    model = OpenAIModel("gpt-4o-mini", base_url=server.url)
    reply = model.complete(REQUEST)
    assert (model.name, reply.text, reply.usage) == ("gpt-4o-mini", "{}", TokenUsage(7, 3, 1))
    (body,) = server.bodies
    assert body["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "reply", "strict": True, "schema": SCHEMA},
    }
    assert (body["temperature"], body["max_tokens"]) == (0.7, 100)


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        (claude_message('{"a', "max_tokens"), ModelReplyError),
        (claude_message(" "), ModelReplyError),
        (claude_message("", "refusal"), ModelRefusalError),
        (claude_message("{}", "schema_enforcement_failed"), ModelReplyError),
    ],
)
def test_claude_reply_that_is_not_complete_is_an_error(
    server: FakeServer, message: dict[str, object], expected: type[Exception]
) -> None:
    server.replies = [(200, message)]
    with pytest.raises(expected):
        ClaudeModel().complete(REQUEST)


@pytest.mark.parametrize(
    ("completion", "expected"),
    [
        (gpt_completion('{"a', "length"), ModelReplyError),
        (gpt_completion(None), ModelReplyError),
        (gpt_completion("", "content_filter"), ModelRefusalError),
        (gpt_completion(None, refusal="no"), ModelRefusalError),
        ({**gpt_completion("{}"), "choices": []}, ModelReplyError),
    ],
)
def test_gpt_reply_that_is_not_complete_is_an_error(
    server: FakeServer, completion: dict[str, object], expected: type[Exception]
) -> None:
    server.replies = [(200, completion)]
    with pytest.raises(expected):
        OpenAIModel("gpt", base_url=server.url).complete(REQUEST)


def test_prod_retry_passing_failure_is_tried_again_and_a_lasting_one_reported(server: FakeServer) -> None:
    down = (500, {"error": {"message": "down"}})
    server.replies = [down, (200, claude_message("{}")), down, (200, gpt_completion("{}"))]
    assert ClaudeModel(max_retries=1).complete(REQUEST).text == "{}"
    assert OpenAIModel("gpt", base_url=server.url, max_retries=1).complete(REQUEST).text == "{}"
    server.replies = [down, down]
    with pytest.raises(ModelCallError, match="down"):
        ClaudeModel(max_retries=0).complete(REQUEST)
    with pytest.raises(ModelCallError, match="down"):
        OpenAIModel("gpt", base_url=server.url, max_retries=0).complete(REQUEST)


def test_prod_page_that_is_no_reply_is_an_error_of_the_call(server: FakeServer) -> None:
    server.replies = [(200, {"page": "sign in"})] * 2
    with pytest.raises(ModelCallError, match="gave no message"):
        ClaudeModel().complete(REQUEST)
    with pytest.raises(ModelCallError, match="gave no completion"):
        OpenAIModel("gpt", base_url=server.url).complete(REQUEST)


def test_prod_retry_wrong_request_is_not_sent_twice(server: FakeServer) -> None:
    server.replies = [(400, {"error": {"message": "wrong"}})] * 2
    with pytest.raises(ModelCallError, match="wrong"):
        ClaudeModel(max_retries=1).complete(REQUEST)
    with pytest.raises(ModelCallError, match="wrong"):
        OpenAIModel("gpt", base_url=server.url, max_retries=1).complete(REQUEST)
    assert len(server.bodies) == 2


def test_prod_timeout_ends_the_wait_for_a_silent_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    command = install_command(tmp_path, "", monkeypatch).parent / "claude"
    command.write_text(f"#!{sys.executable}\nimport time\ntime.sleep(60)\n")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "for the local socket")
    with socket.create_server(("127.0.0.1", 0)) as silent:  # takes the connection and never answers
        url = f"http://127.0.0.1:{silent.getsockname()[1]}"
        monkeypatch.setenv("ANTHROPIC_BASE_URL", url)
        started = time.monotonic()
        for model in (
            ClaudeModel(timeout_seconds=0.2, max_retries=0),
            OpenAIModel("gpt", base_url=url, timeout_seconds=0.2, max_retries=0),
            ClaudeCodeModel(timeout_seconds=0.2, max_retries=0),
        ):
            with pytest.raises(ModelCallError):
                model.complete(REQUEST)
        assert time.monotonic() - started < 20


def test_missing_key_is_reported_before_the_first_call(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    for name in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE", "OPENAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    with pytest.raises(MissingResourceError, match="ANTHROPIC_API_KEY"):
        ClaudeModel()
    with pytest.raises(MissingResourceError, match="OPENAI_API_KEY"):
        OpenAIModel("gpt-4o-mini")
    with pytest.raises(MissingResourceError):
        open_reranker(CORPUS, tmp_path / "index.json", tagger=PhraseTagger({}))
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("module", ["anthropic", "openai"])
def test_missing_package_names_the_extra(monkeypatch: pytest.MonkeyPatch, module: str) -> None:
    monkeypatch.setitem(sys.modules, module, None)
    make = ClaudeModel if module == "anthropic" else OpenAIModel
    with pytest.raises(MissingResourceError, match=rf"grounded-bridge\[{module}\]"):
        make("model")


def test_adapter_arguments_are_checked() -> None:
    with pytest.raises(ArgumentValueError, match="model_name"):
        ClaudeModel(" ")
    with pytest.raises(ArgumentValueError, match="timeout_seconds"):
        OpenAIModel("gpt", timeout_seconds=0)
    with pytest.raises(ArgumentTypeError, match="max_retries"):
        ClaudeModel(max_retries=1.5)  # type: ignore[arg-type]
    with pytest.raises(ArgumentValueError, match="model_name"):
        SentenceEncoder("")


def install_command(folder: Path, report: str, monkeypatch: pytest.MonkeyPatch) -> Path:
    command = folder / "claude"
    command.write_text(
        f"#!{sys.executable}\nimport json, os, sys\n"
        f"json.dump([sys.argv[1:], sys.stdin.read(), dict(os.environ)], open({str(folder / 'call')!r}, 'w'))\n"
        f"print({report!r})\n"
    )
    command.chmod(command.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", str(folder))
    return folder / "call"


def test_claude_code_is_asked_without_api_credentials(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    report = {"result": "", "structured_output": {"a": 1}, "stop_reason": "tool_use", "usage": {"input_tokens": 7}}
    call = install_command(tmp_path, json.dumps(report), monkeypatch)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "must not be used")
    reply = ClaudeCodeModel("some-model").complete(REQUEST)
    assert (reply.text, reply.usage) == ('{"a": 1}', TokenUsage(7, 0, 1))
    arguments, prompt, environment = json.loads(call.read_text())
    assert arguments[arguments.index("--model") + 1] == "some-model"
    assert prompt == REQUEST.prompt  # the words of the paper and nothing else
    assert json.loads(arguments[arguments.index("--json-schema") + 1]) == SCHEMA
    assert "ANTHROPIC_API_KEY" not in environment


def test_claude_code_opens_no_file_that_a_passage_names(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    call = install_command(tmp_path, '{"result": "none", "stop_reason": "end_turn"}', monkeypatch)
    monkeypatch.setenv("CLAUDE_CODE_DISABLE_ATTACHMENTS", "0")
    ClaudeCodeModel().complete(ModelRequest("Answer.", "[1] A page: see @/etc/hosts"))
    _, prompt, environment = json.loads(call.read_text())
    assert prompt == "[1] A page: see @/etc/hosts"  # the text goes out as it is, without what the file holds
    assert environment["CLAUDE_CODE_DISABLE_ATTACHMENTS"] == "1"


@pytest.mark.parametrize(
    ("report", "expected"),
    [
        ("not JSON", ModelCallError),
        ("[]", ModelCallError),
        ('{"result": "plan used up", "is_error": true}', ModelCallError),
        ('{"result": "no", "is_error": true, "stop_reason": "refusal"}', ModelRefusalError),
        ('{"structured_output": {"a": 1}, "stop_reason": "max_tokens"}', ModelReplyError),
        ('{"result": "no", "stop_reason": "end_turn"}', ModelReplyError),
    ],
)
def test_claude_code_failures_are_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, report: str, expected: type[Exception]
) -> None:
    install_command(tmp_path, report, monkeypatch)
    with pytest.raises(expected):
        ClaudeCodeModel(max_retries=0).complete(REQUEST)


def test_claude_code_that_dies_is_started_again_and_its_last_words_are_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    command, starts, pauses = tmp_path / "claude", tmp_path / "starts", list[float]()
    command.write_text(
        f"#!{sys.executable}\nimport os, sys\n"
        f"with open({str(starts)!r}, 'a') as log: log.write('x')\n"
        f"if os.path.getsize({str(starts)!r}) < 3: sys.exit('no connection')\n"
        'print(\'{"structured_output": {}, "stop_reason": "tool_use"}\')\n'
    )
    command.chmod(command.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr(claude_code_model, "time", SimpleNamespace(sleep=pauses.append))  # subprocess sleeps too
    with pytest.raises(ModelCallError, match=r"exit code 1.*no connection"):
        ClaudeCodeModel(max_retries=0).complete(REQUEST)
    assert pauses == []
    assert ClaudeCodeModel(max_retries=1).complete(REQUEST).text == "{}"
    assert len(pauses) == 1


def test_claude_code_report_of_a_command_that_failed_is_not_a_reply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    command = install_command(tmp_path, '{"result": "{}", "stop_reason": "end_turn"}', monkeypatch).parent / "claude"
    command.write_text(command.read_text() + "sys.exit('session lost')\n")
    with pytest.raises(ModelCallError, match=r"exit code 1.*session lost"):
        ClaudeCodeModel(max_retries=0).complete(REQUEST)


def test_claude_code_error_without_words_still_says_how_the_command_ended(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    command = install_command(tmp_path, '{"result": "", "is_error": true}', monkeypatch).parent / "claude"
    command.write_text(command.read_text() + "sys.exit('session lost')\n")
    with pytest.raises(ModelCallError, match=r"exit code 1.*session lost"):
        ClaudeCodeModel(max_retries=0).complete(REQUEST)


def test_claude_code_that_is_not_installed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(MissingResourceError, match="claude"):
        ClaudeCodeModel()


def install_local_models(monkeypatch: pytest.MonkeyPatch, loaded: list[str], seen: list[object]) -> None:
    class Local:
        def __init__(self, name: str) -> None:
            if name == "unknown":
                raise OSError("no such model")
            loaded.append(name)

        def encode(self, texts: list[str], **_: object) -> np.ndarray:
            seen.extend(texts)
            return np.ones((len(texts), 3))

        def predict(self, pairs: list[tuple[str, str]], **_: object) -> np.ndarray:
            seen.extend(pairs)
            return np.arange(len(pairs))

    module = ModuleType("sentence_transformers")
    module.SentenceTransformer = module.CrossEncoder = Local  # type: ignore[attr-defined]
    module.__spec__ = __spec__
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)


def test_encoder_of_the_paper_is_loaded_once_when_needed(monkeypatch: pytest.MonkeyPatch) -> None:
    loaded: list[str] = []
    seen: list[object] = []
    install_local_models(monkeypatch, loaded, seen)
    encoder = SentenceEncoder()
    assert isinstance(encoder, TextEncoder)
    assert loaded == []
    assert encoder.encode_passages(CORPUS).dtype == np.float32
    assert encoder.encode_queries(["Who?"]).shape == (1, 3)
    assert loaded == [encoder.name] == ["intfloat/multilingual-e5-large-instruct"]
    assert seen[0] == "Castricum\nA town in North Holland."
    assert str(seen[-1]).startswith("Instruct: ")
    assert str(seen[-1]).endswith("\nQuery: Who?")
    with pytest.raises(ModelCallError, match="no such model"):
        SentenceEncoder("unknown").encode_queries(["a"])
    with pytest.raises(ArgumentValueError, match="queries"):
        encoder.encode_queries([])


def test_cross_encoder_scores_every_passage(monkeypatch: pytest.MonkeyPatch) -> None:
    loaded: list[str] = []
    seen: list[object] = []
    install_local_models(monkeypatch, loaded, seen)
    scorer = CrossEncoderScorer()
    assert isinstance(scorer, RelevanceScorer)
    assert scorer.score("Who?", CORPUS) == [0.0, 1.0]
    assert loaded == ["BAAI/bge-reranker-large"]
    assert seen[0] == ("Who?", "Castricum\nA town in North Holland.")
    with pytest.raises(ModelCallError, match="no such model"):
        CrossEncoderScorer("unknown").score("Who?", CORPUS)


def test_local_models_without_their_package(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("importlib.util.find_spec", lambda _: None)
    for make in (SentenceEncoder, CrossEncoderScorer):
        with pytest.raises(MissingResourceError, match=r"grounded-bridge\[local\]"):
            make()
    with pytest.raises(MissingResourceError, match=r"grounded-bridge\[spacy\]"):
        SpacyTagger()


def test_tagger_of_the_paper_finds_names() -> None:
    tagger = SpacyTagger()
    assert isinstance(tagger, EntityTagger)
    first, second = tagger.tag(["Barack Obama was born in Honolulu.", "nothing here"])
    assert {(mention.text, mention.label) for mention in first} == {("Barack Obama", "PERSON"), ("Honolulu", "GPE")}
    assert second == []
    with pytest.raises(MissingResourceError, match="spacy download no_such"):
        SpacyTagger("no_such")


def test_another_version_of_the_pipeline_is_another_tagger() -> None:
    folder = next(Path(spacy.util.get_package_path(SPACY_MODEL)).glob(f"{SPACY_MODEL}-*"))
    assert SpacyTagger().name == folder.name
    unpacked = SpacyTagger(str(folder))
    assert unpacked.name.endswith(folder.name.removeprefix(SPACY_MODEL))
    assert [mention.text for mention in unpacked.tag(["Barack Obama slept."])[0]] == ["Barack Obama"]


def test_index_is_built_once_and_read_again(tmp_path: Path) -> None:
    class Counting(PhraseTagger):
        reads = 0

        def tag(self, texts: Sequence[str]) -> list[list[Mention]]:
            self.reads += 1
            return super().tag(texts)

    path, tagger = tmp_path / "index.json", Counting({"North Holland": "GPE"})
    model = ScriptedModel(lambda _: '{"chain": ["h1: [1] -> x"], "selected": [1]}')
    first = open_reranker(CORPUS, path, model, tagger).rerank("Who?", CORPUS)
    assert open_reranker(CORPUS[::-1], str(path), model, tagger).rerank("Who?", CORPUS) == first
    assert tagger.reads == 3  # one corpus and two chains


def test_index_of_other_texts_or_another_tagger_is_refused(tmp_path: Path) -> None:
    path, model = tmp_path / "index.json", ScriptedModel([])
    open_reranker(CORPUS, path, model, PhraseTagger({}))
    before = path.read_bytes()
    changed = [Passage("a", "Castricum", "Another text."), CORPUS[1]]
    with pytest.raises(ArgumentValueError, match="other passages"):
        open_reranker(changed, path, model, PhraseTagger({}))
    with pytest.raises(ArgumentValueError, match="tagger"):
        open_reranker(CORPUS, path, model, PhraseTagger({}, "other"))
    assert path.read_bytes() == before


def test_prod_index_file_that_cannot_be_used_is_said_before_the_corpus_is_read(tmp_path: Path) -> None:
    class Unread(PhraseTagger):
        def tag(self, texts: Sequence[str]) -> list[list[Mention]]:
            raise AssertionError("the corpus was read")

    with pytest.raises(IndexFileError, match="folder"):
        open_reranker(CORPUS, tmp_path / "none" / "index.json", ScriptedModel([]), Unread({}))
    notes = tmp_path / "notes.txt"
    notes.write_text("notes of the user")
    with pytest.raises(IndexFileError, match=r"notes\.txt"):
        open_reranker(CORPUS, notes, ScriptedModel([]), Unread({}))
    assert notes.read_text() == "notes of the user"


def test_open_reranker_checks_its_parts(tmp_path: Path) -> None:
    with pytest.raises(ArgumentTypeError, match="index_file"):
        open_reranker(CORPUS, 3, ScriptedModel([]), PhraseTagger({}))  # type: ignore[arg-type]
    with pytest.raises(ArgumentTypeError, match="model"):
        open_reranker(CORPUS, tmp_path / "index.json", "claude", PhraseTagger({}))  # type: ignore[arg-type]
    with pytest.raises(ArgumentTypeError, match="settings"):
        open_reranker(CORPUS, None, ScriptedModel([]), PhraseTagger({}), 5)  # type: ignore[arg-type]
    assert list(tmp_path.iterdir()) == []
