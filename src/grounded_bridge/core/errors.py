"""The one exception hierarchy of the package."""

__all__ = [
    "ArgumentTypeError",
    "ArgumentValueError",
    "DatasetError",
    "GroundedBridgeError",
    "IndexFileError",
    "MissingResourceError",
    "ModelCallError",
    "ModelRefusalError",
    "ModelReplyError",
]


class GroundedBridgeError(Exception):
    """Base of every error this package raises on purpose."""


class ArgumentTypeError(GroundedBridgeError, TypeError):
    """An argument has the wrong type; the message names it."""


class ArgumentValueError(GroundedBridgeError, ValueError):
    """An argument has the wrong range or shape; the message names it."""


class ModelCallError(GroundedBridgeError):
    """An outside model failed, refused, or could not be reached."""


class ModelRefusalError(ModelCallError):
    """A model refused this one request; it may still answer others."""


class ModelReplyError(GroundedBridgeError):
    """A model answered, but the answer is empty, cut off or not in the asked form."""


class IndexFileError(GroundedBridgeError):
    """A saved entity index is missing, damaged, or of another version."""


class DatasetError(GroundedBridgeError):
    """A benchmark file is missing or not in the expected form."""


class MissingResourceError(GroundedBridgeError):
    """An optional package, model or key is missing; the message says how to get it."""
