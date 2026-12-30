"""A language model that keeps its replies in a file, so that a stopped measurement goes on and asks nothing twice."""

import fcntl
import hashlib
import json
import threading
from dataclasses import asdict
from pathlib import Path

from grounded_bridge.core.contracts import LanguageModel, ModelReply, ModelRequest, TokenUsage


class KeptReplies:
    """Asks the model only what the file does not answer.

    Two methods that send the same request read the same reply. So GBR and GB-core, which differ after the call, start
    from one chain, as the ablations of the paper do. A reply out of form is kept like any other and its question counts
    as failed: to ask until a reply fits would give every method as many tries as it needs.
    """

    def __init__(self, model: LanguageModel, file: Path) -> None:
        """Read what is kept; a last line that was cut off is asked again.

        The file belongs to this object until the process ends: a second one could cut off what the first writes.
        """
        self._model = model
        self._replies: dict[str, ModelReply] = {}
        self._lock = threading.Lock()
        self._waiting: dict[str, threading.Lock] = {}
        self._file = file.open("a+b")
        try:
            fcntl.flock(self._file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise SystemExit(f"{file} is in use by another measurement") from error
        self._file.seek(0)
        whole = b""
        for line in self._file.readlines():
            if not line.endswith(b"\n"):
                break
            whole += line
            kept = json.loads(line)
            self._replies[kept["key"]] = ModelReply(kept["text"], TokenUsage(**kept["usage"]))
        self._file.truncate(len(whole))

    @property
    def name(self) -> str:
        """Name of the model."""
        return self._model.name

    def __len__(self) -> int:
        """Count the replies that are kept."""
        return len(self._replies)

    def complete(self, request: ModelRequest) -> ModelReply:
        """Give the reply that is kept, or ask, keep and give it."""
        asked = json.dumps([self.name, asdict(request)], sort_keys=True)
        key = hashlib.sha256(asked.encode()).hexdigest()
        with self._lock:
            waiting = self._waiting.setdefault(key, threading.Lock())
        with waiting:
            if key not in self._replies:
                reply = self._model.complete(request)
                line = {"key": key, "text": reply.text, "usage": asdict(reply.usage)}
                with self._lock:
                    self._file.write(json.dumps(line).encode() + b"\n")
                    self._file.flush()
                    self._replies[key] = reply
            return self._replies[key]
