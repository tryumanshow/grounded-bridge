"""Claude through the Anthropic API."""

from typing import TYPE_CHECKING, Any

from grounded_bridge.core.checks import require_count, require_instance, require_positive, require_text
from grounded_bridge.core.config import DEFAULT_CLAUDE_MODEL, MAX_RETRIES, REQUEST_TIMEOUT_SECONDS, SHOWN_CHARACTERS
from grounded_bridge.core.contracts import ModelReply, ModelRequest, TokenUsage
from grounded_bridge.core.errors import MissingResourceError, ModelCallError, ModelRefusalError, ModelReplyError

if TYPE_CHECKING:
    from anthropic.types import Message, MessageParam

__all__ = ["ClaudeModel"]

# Claude counts its thinking as part of the reply, so it gets room beyond what the caller allows.
THINKING_TOKENS = 8000


class ClaudeModel:
    """Claude; it takes no sampling temperature, so that of a request is not sent."""

    def __init__(
        self,
        model_name: str = DEFAULT_CLAUDE_MODEL,
        timeout_seconds: float = REQUEST_TIMEOUT_SECONDS,
        max_retries: int = MAX_RETRIES,
    ) -> None:
        """Set up the client; no call is made yet.

        Args:
            model_name: The model to ask.
            timeout_seconds: Longest wait for one attempt.
            max_retries: Further attempts after a passing failure, with growing pauses.

        Raises:
            ArgumentTypeError: If an argument is of the wrong type.
            ArgumentValueError: If an argument is blank or out of range.
            MissingResourceError: If the client package, or a key or sign-in for the API, is missing.
        """
        self._name = require_text("model_name", model_name)
        require_positive("timeout_seconds", timeout_seconds)
        require_count("max_retries", max_retries, minimum=0)
        try:
            import anthropic
        except ImportError as error:
            raise MissingResourceError("Claude needs the package: pip install 'grounded-bridge[anthropic]'") from error
        self._sdk = anthropic
        self._client = anthropic.Anthropic(timeout=timeout_seconds, max_retries=max_retries)
        client = self._client
        if client.api_key is None and client.auth_token is None and client.credentials is None:
            raise MissingResourceError(f"{model_name} cannot be asked, set ANTHROPIC_API_KEY")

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
            message = self._client.messages.create(
                model=self._name,
                max_tokens=request.max_tokens + THINKING_TOKENS,
                system=request.system,
                messages=[*_turns(request), {"role": "user", "content": request.prompt}],
                **_form(request),
            )
        except self._sdk.AnthropicError as error:
            raise ModelCallError(f"{self._name} failed: {error}") from error
        return self._read(message)

    def _read(self, message: "Message") -> ModelReply:
        if not isinstance(getattr(message, "content", None), list):  # a page of a proxy, or another service
            raise ModelCallError(f"{self._name} gave no message, but {str(message)[:SHOWN_CHARACTERS]!r}")
        if message.stop_reason == "refusal":
            raise ModelRefusalError(f"{self._name} refused to answer")
        text = "".join(block.text for block in message.content if block.type == "text")
        if message.stop_reason != "end_turn" or not text.strip():
            raise ModelReplyError(f"{self._name} gave no complete reply, it stopped because of {message.stop_reason}")
        return ModelReply(text, TokenUsage(message.usage.input_tokens, message.usage.output_tokens, 1))


def _turns(request: ModelRequest) -> "list[MessageParam]":
    turns: list[MessageParam] = []
    for asked, answer in request.examples:
        turns += [{"role": "user", "content": asked}, {"role": "assistant", "content": answer}]
    return turns


def _form(request: ModelRequest) -> dict[str, Any]:
    if request.reply_schema is None:
        return {}
    return {"output_config": {"format": {"type": "json_schema", "schema": dict(request.reply_schema)}}}
