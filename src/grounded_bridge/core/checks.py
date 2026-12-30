"""Argument checks that name the offending argument."""

import math
from collections.abc import Collection, Sequence
from numbers import Integral, Real
from pathlib import Path

import numpy as np

from grounded_bridge.core.errors import ArgumentTypeError, ArgumentValueError

__all__: list[str] = []  # for the modules of this package only


def require_instance(name: str, candidate: object, kind: type) -> None:
    """Refuse ``candidate`` unless it is a ``kind``; a protocol asks for its methods.

    Args:
        name: Name of the argument for the message.
        candidate: What the caller passed.
        kind: The class or runtime protocol it must be.

    Raises:
        ArgumentTypeError: If it is something else.
    """
    if not isinstance(candidate, kind):
        raise ArgumentTypeError(f"{name} must be a {kind.__name__}, got {type(candidate).__name__}")


def require_items(name: str, candidate: object, kind: type) -> None:
    """Refuse ``candidate`` unless it is a sequence that holds only ``kind``.

    Args:
        name: Name of the argument for the message.
        candidate: What the caller passed.
        kind: The class of every item.

    Raises:
        ArgumentTypeError: If it is not a sequence, or an item is something else.
    """
    if not isinstance(candidate, Sequence) or isinstance(candidate, str):
        raise ArgumentTypeError(f"{name} must be a list or tuple, got {type(candidate).__name__}")
    for position, item in enumerate(candidate):
        require_instance(f"{name}[{position}]", item, kind)


def require_members(name: str, candidate: object, kind: type) -> None:
    """Refuse ``candidate`` unless it is a collection, ordered or not, that holds only ``kind``.

    Args:
        name: Name of the argument for the message.
        candidate: What the caller passed.
        kind: The class of every member.

    Raises:
        ArgumentTypeError: If it is no collection, or a member is something else.
    """
    if not isinstance(candidate, Collection) or isinstance(candidate, str):
        raise ArgumentTypeError(f"{name} must be a collection, got {type(candidate).__name__}")
    require_items(name, tuple(candidate), kind)


def require_numbers(name: str, candidate: object) -> None:
    """Refuse ``candidate`` unless it is an array of real numbers; its shape is left to the caller.

    Args:
        name: Name of the argument for the message.
        candidate: What the caller passed.

    Raises:
        ArgumentTypeError: If it is not an array, or holds text, objects, truth values or complex numbers.
    """
    if not isinstance(candidate, np.ndarray):
        raise ArgumentTypeError(f"{name} must be an array, got {type(candidate).__name__}")
    if candidate.dtype.kind not in "iuf":
        raise ArgumentTypeError(f"{name} must hold real numbers, got {candidate.dtype}")


def require_vector(name: str, candidate: object) -> None:
    """Refuse ``candidate`` unless it is one row of finite real numbers.

    Args:
        name: Name of the argument for the message.
        candidate: What the caller passed.

    Raises:
        ArgumentTypeError: If it is not an array of real numbers.
        ArgumentValueError: If it is empty, has another shape, or holds NaN or infinity.
    """
    require_numbers(name, candidate)
    vector = np.asarray(candidate)
    if vector.ndim != 1 or not vector.size:
        raise ArgumentValueError(f"{name} must be one row of numbers, got an array of shape {vector.shape}")
    if not np.isfinite(vector).all():
        raise ArgumentValueError(f"{name} must hold only finite numbers")


def require_text(name: str, candidate: object) -> str:
    """Return ``candidate`` if it is a string with more than white space.

    Args:
        name: Name of the argument for the message.
        candidate: What the caller passed.

    Returns:
        The same string.

    Raises:
        ArgumentTypeError: If it is not a string.
        ArgumentValueError: If it is blank or cannot be written as UTF-8.
    """
    if not isinstance(candidate, str):
        raise ArgumentTypeError(f"{name} must be a string, got {type(candidate).__name__}")
    if not candidate.strip():
        raise ArgumentValueError(f"{name} must not be blank")
    try:
        candidate.encode()
    except UnicodeEncodeError as error:
        raise ArgumentValueError(f"{name} holds a character that cannot be stored: {error.reason}") from error
    return candidate


def require_count(name: str, candidate: object, minimum: int = 1) -> int:
    """Return ``candidate`` if it is a whole number of at least ``minimum``; a bool is not a number.

    Args:
        name: Name of the argument for the message.
        candidate: What the caller passed.
        minimum: Smallest number accepted.

    Returns:
        The number as an int.

    Raises:
        ArgumentTypeError: If it is not a whole number.
        ArgumentValueError: If it is too small.
    """
    if isinstance(candidate, bool) or not isinstance(candidate, Integral):
        raise ArgumentTypeError(f"{name} must be a whole number, got {type(candidate).__name__}")
    if candidate < minimum:
        raise ArgumentValueError(f"{name} must be at least {minimum}, got {candidate}")
    return int(candidate)


def require_optional_count(name: str, candidate: object, minimum: int = 1) -> int | None:
    """Return ``candidate`` if it is None or a whole number that is large enough.

    Args:
        name: Name of the argument for the message.
        candidate: What the caller passed.
        minimum: Smallest number to accept.

    Returns:
        The same.

    Raises:
        ArgumentTypeError: If it is neither.
        ArgumentValueError: If the number is too small.
    """
    return None if candidate is None else require_count(name, candidate, minimum)


def require_positive(name: str, candidate: object) -> float:
    """Return ``candidate`` if it is a finite number above zero; a bool is not a number.

    Args:
        name: Name of the argument for the message.
        candidate: What the caller passed.

    Returns:
        The number as a float.

    Raises:
        ArgumentTypeError: If it is not a number.
        ArgumentValueError: If it is zero, negative or not finite.
    """
    if isinstance(candidate, bool) or not isinstance(candidate, Real):
        raise ArgumentTypeError(f"{name} must be a number, got {type(candidate).__name__}")
    number = float(candidate)
    if not 0 < number < math.inf:
        raise ArgumentValueError(f"{name} must be a finite number above zero, got {number}")
    return number


def require_temperature(name: str, candidate: object) -> float:
    """Return ``candidate`` if it is a finite number of at least zero; a bool is not a number.

    Args:
        name: Name of the argument for the message.
        candidate: What the caller passed.

    Returns:
        The number as a float.

    Raises:
        ArgumentTypeError: If it is not a number.
        ArgumentValueError: If it is negative or not finite.
    """
    return 0.0 if candidate == 0 and not isinstance(candidate, bool) else require_positive(name, candidate)


def require_path(name: str, candidate: object) -> Path:
    """Return ``candidate`` as a path if it is one or a string that names one.

    Args:
        name: Name of the argument for the message.
        candidate: What the caller passed.

    Returns:
        The path.

    Raises:
        ArgumentTypeError: If it is neither.
        ArgumentValueError: If it is an empty string.
    """
    if not isinstance(candidate, str | Path):
        raise ArgumentTypeError(f"{name} must be a string or a path, got {type(candidate).__name__}")
    if not str(candidate):
        raise ArgumentValueError(f"{name} must not be empty")
    return Path(candidate)


def require_callable(name: str, candidate: object) -> None:
    """Refuse ``candidate`` unless it can be called.

    Args:
        name: Name of the argument for the message.
        candidate: What the caller passed.

    Raises:
        ArgumentTypeError: If it cannot be called.
    """
    if not callable(candidate):
        raise ArgumentTypeError(f"{name} must be callable, got {type(candidate).__name__}")
