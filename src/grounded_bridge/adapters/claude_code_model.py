"""Claude through the command line of Claude Code, for personal research only."""

import json
import os
import shutil
import subprocess
import tempfile
import time
from collections.abc import Mapping, Sequence
from typing import Any

from grounded_bridge.core.checks import require_count, require_instance, require_positive, require_text
from grounded_bridge.core.config import (
    CLAUDE_CODE_TIMEOUT_SECONDS,
    DEFAULT_CLAUDE_MODEL,
    MAX_RETRIES,
    SHOWN_CHARACTERS,
)
from grounded_bridge.core.contracts import ModelReply, ModelRequest, TokenUsage
from grounded_bridge.core.errors import MissingResourceError, ModelCallError, ModelRefusalError, ModelReplyError

__all__ = ["ClaudeCodeModel"]

# With one of these set, Claude Code would bill the API instead of the plan it is signed in to.
_API_CREDENTIALS = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL")
# Doubled after every attempt, so the default number of attempts spans a quarter of a minute.
_FIRST_PAUSE_SECONDS = 1.0


class ClaudeCodeModel:
    """Claude through ``claude -p``. For personal research only: do not build a product or service on it.

    The terms are at https://code.claude.com/docs/en/legal-and-compliance.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_CLAUDE_MODEL,
        timeout_seconds: float = CLAUDE_CODE_TIMEOUT_SECONDS,
        max_retries: int = MAX_RETRIES,
    ) -> None:
        """Find the command; no call is made yet.

        Args:
            model_name: The model to ask.
            timeout_seconds: Longest wait for one attempt.
            max_retries: Further attempts after the command died or hung, with growing pauses. What it reports itself
                is not tried again, since Claude Code has done so already.

        Raises:
            ArgumentTypeError: If an argument is of the wrong type.
            ArgumentValueError: If an argument is blank or out of range.
            MissingResourceError: If the ``claude`` command is not installed.
        """
        self._name = require_text("model_name", model_name)
        self._timeout_seconds = require_positive("timeout_seconds", timeout_seconds)
        self._max_retries = require_count("max_retries", max_retries, minimum=0)
        command = shutil.which("claude")
        if command is None:
            raise MissingResourceError("the `claude` command is not installed")
        self._command = [command, "-p", "--model", model_name, "--output-format", "json"]
        self._command += ["--tools", "", "--setting-sources", ""]
        self._command += ["--strict-mcp-config", "--no-session-persistence", "--disable-slash-commands"]

    @property
    def name(self) -> str:
        """Name of the model, as recorded with results."""
        return self._name

    def complete(self, request: ModelRequest) -> ModelReply:
        """Answer one request; the command takes neither a temperature nor a limit of tokens.

        Args:
            request: The messages and the form of the reply.

        Returns:
            The complete reply.

        Raises:
            ArgumentTypeError: If the request is of the wrong type.
            ModelCallError: If the model failed, refused, or could not be reached.
            ModelReplyError: If the reply was cut off or empty.
        """
        require_instance("request", request, ModelRequest)
        options = ["--system-prompt", request.system]
        if request.reply_schema is not None:
            options += ["--json-schema", json.dumps(request.reply_schema)]
        report, ending = self._run(options, _as_one_message(request))
        text, stop_reason = str(report.get("result", "")), report.get("stop_reason")
        if stop_reason == "refusal":
            raise ModelRefusalError(f"{self._name} refused to answer: {text[:SHOWN_CHARACTERS]}")
        if report.get("is_error"):
            raise ModelCallError(f"Claude Code cannot answer, {ending}: {text[:SHOWN_CHARACTERS]}")
        formed = report.get("structured_output")  # the command hands a reply in the asked form over as a tool call
        if request.reply_schema is None:
            reply, complete = text, stop_reason == "end_turn"
        else:
            reply, complete = "" if formed is None else json.dumps(formed), stop_reason in ("end_turn", "tool_use")
        if not complete or not reply.strip():
            raise ModelReplyError(
                f"Claude Code gave no complete reply, stop reason {stop_reason}: {text[:SHOWN_CHARACTERS]!r}"
            )
        return ModelReply(reply, _tokens_of(report.get("usage") or {}))

    def _run(self, options: Sequence[str], prompt: str) -> tuple[Mapping[str, Any], str]:
        for attempt in range(self._max_retries):
            try:
                return self._start(options, prompt)
            except ModelCallError:
                time.sleep(_FIRST_PAUSE_SECONDS * 2**attempt)
        return self._start(options, prompt)

    def _start(self, options: Sequence[str], prompt: str) -> tuple[Mapping[str, Any], str]:
        """Run the command once. Returns its report, and its exit code with what it wrote to stderr."""
        environment = {name: value for name, value in os.environ.items() if name not in _API_CREDENTIALS}
        environment["DISABLE_PROMPT_CACHING"] = "1"  # prompts hardly ever repeat, and writing a cache costs extra
        # Otherwise Claude Code opens every file that a passage or a question names as @path, and sends its content.
        environment["CLAUDE_CODE_DISABLE_ATTACHMENTS"] = "1"
        try:
            with tempfile.TemporaryDirectory() as folder:  # so that no instructions of a project are read
                done = subprocess.run(
                    [*self._command, *options],
                    input=prompt,
                    capture_output=True,
                    text=True,
                    timeout=self._timeout_seconds,
                    cwd=folder,
                    env=environment,
                    check=False,
                )
        except (OSError, subprocess.TimeoutExpired, ValueError) as error:
            raise ModelCallError(f"Claude Code did not answer: {type(error).__name__}") from error
        ending = f"exit code {done.returncode} {done.stderr.strip()[-SHOWN_CHARACTERS:]}".rstrip()
        try:
            report = json.loads(done.stdout)
        except ValueError as error:
            raise ModelCallError(f"Claude Code gave no report, {ending}: {done.stdout[-SHOWN_CHARACTERS:]}") from error
        if not isinstance(report, dict):
            raise ModelCallError("Claude Code gave a report of an unknown form")
        if done.returncode and not report.get("is_error"):  # a report of an error says itself what went wrong
            raise ModelCallError(f"Claude Code failed, {ending}")
        return report, ending


def _as_one_message(request: ModelRequest) -> str:
    """The command takes one message, so the examples are written into it."""
    turns = [f"{asked}\n{answer}" for asked, answer in request.examples]
    return "\n\n".join([*turns, request.prompt])


def _tokens_of(usage: Mapping[str, Any]) -> TokenUsage:
    read = ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens")
    return TokenUsage(sum(usage.get(name) or 0 for name in read), usage.get("output_tokens") or 0, 1)
