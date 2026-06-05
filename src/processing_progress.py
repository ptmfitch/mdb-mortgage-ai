from __future__ import annotations

import contextvars
from collections.abc import Callable

ProgressCallback = Callable[[str, dict], None]

_progress_callback: contextvars.ContextVar[ProgressCallback | None] = contextvars.ContextVar(
    "progress_callback",
    default=None,
)


def set_progress_callback(callback: ProgressCallback | None) -> contextvars.Token:
    return _progress_callback.set(callback)


def reset_progress_callback(token: contextvars.Token) -> None:
    _progress_callback.reset(token)


def report(step: str, **details) -> None:
    callback = _progress_callback.get()
    if callback:
        callback(step, details)
