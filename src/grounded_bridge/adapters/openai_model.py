"""Models behind the OpenAI API or a server that speaks it, such as vLLM with the model of the paper."""

import os
from typing import TYPE_CHECKING, Any

from grounded_bridge.core.checks import require_count, require_instance, require_positive, require_text
from grounded_bridge.core.config import MAX_RETRIES, REQUEST_TIMEOUT_SECONDS, SHOWN_CHARACTERS
from grounded_bridge.core.contracts import ModelReply, ModelRequest, TokenUsage
from grounded_bridge.core.errors import MissingResourceError, ModelCallError, ModelRefusalError, ModelReplyError

if TYPE_CHECKING:
    from openai.types.chat import ChatCompletionMessageParam

__all__ = ["OpenAIModel"]


class OpenAIModel:
    """A chat model that takes a sampling temperature."""

    def __init__(
        self,
        model_name: str,
        base_url: str | None = None,
        timeout_seconds: float = REQUEST_TIMEOUT_SECONDS,
        max_retries: int = MAX_RETRIES,
    ) -> None:
        """Set up the client; no call is made yet.

        Args:
            model_name: The model to ask; it has to take a sampling temperature.
            base_url: Another server with the same API, for example a local Ollama. It needs no key, and gets that
                of OPENAI_API_KEY only if the variable is set.
            timeout_seconds: Longest wait for one attempt.
            max_retries: Further attempts after a passing failure, with growing pauses.

        Raises:
            ArgumentTypeError: If an argument is of the wrong type.
            ArgumentValueError: If an argument is blank or out of range.
            MissingResourceError: If the client package or its key is missing.
        """
        self._name = require_text("model_name", model_name)
        if base_url is not None:
            require_text("base_url", base_url)
        require_positive("timeout_seconds", timeout_seconds)
        require_count("max_retries", max_retries, minimum=0)
        try:
            import openai
        except ImportError as error:
            raise MissingResourceError("this model needs the package: pip install 'grounded-bridge[openai]'") from error
        self._sdk = openai
        key = os.environ.get("OPENAI_API_KEY") or (None if base_url is None else "not needed")
        try:
            self._client = openai.OpenAI(
                api_key=key, base_url=base_url, timeout=timeout_seconds, max_retries=max_retries
            )
        except openai.OpenAIError as error:
            raise MissingResourceError(f"{model_name} cannot be asked, set OPENAI_API_KEY: {error}") from error

    @property
    def name(self) -> str:
        """Name of the model, as recorded with results."""
        return self._name

    def complete(self, request: ModelRequest) -> ModelReply:
        """Answer one request.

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
        try:
            completion = self._client.chat.completions.create(
                model=self._name,
                messages=_messages(request),
                max_tokens=request.max_tokens,
                temperature=request.temperature,
                **_form(request),
            )
        except self._sdk.OpenAIError as error:
            raise ModelCallError(f"{self._name} failed: {error}") from error
        if not isinstance(getattr(completion, "choices", None), list):  # a page of a proxy, or another service
            raise ModelCallError(f"{self._name} gave no completion, but {str(completion)[:SHOWN_CHARACTERS]!r}")
        if not completion.choices:
            raise ModelReplyError(f"{self._name} gave no reply")
        choice = completion.choices[0]
        if choice.message.refusal or choice.finish_reason == "content_filter":
            raise ModelRefusalError(f"{self._name} refused to answer")
        text = choice.message.content or ""
        if choice.finish_reason != "stop" or not text.strip():
            raise ModelReplyError(f"{self._name} gave no complete reply, it stopped because of {choice.finish_reason}")
        usage = completion.usage
        read, written = (usage.prompt_tokens, usage.completion_tokens) if usage else (0, 0)
        return ModelReply(text, TokenUsage(read, written, 1))


def _messages(request: ModelRequest) -> "list[ChatCompletionMessageParam]":
    messages: list[ChatCompletionMessageParam] = [{"role": "system", "content": request.system}]
    for asked, answer in request.examples:
        messages += [{"role": "user", "content": asked}, {"role": "assistant", "content": answer}]
    messages.append({"role": "user", "content": request.prompt})
    return messages


def _form(request: ModelRequest) -> dict[str, Any]:
    if request.reply_schema is None:
        return {}
    schema = {"name": "reply", "strict": True, "schema": dict(request.reply_schema)}
    return {"response_format": {"type": "json_schema", "json_schema": schema}}
