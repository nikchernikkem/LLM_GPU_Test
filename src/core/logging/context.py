"""Manages context variables for structured logging.

This module provides a centralized way to set and get contextual information,
such as request IDs, user IDs, and tracing information (trace and span IDs).
This data is stored in `contextvars`, making it accessible throughout an
asynchronous call stack, which is ideal for enriching log records without
having to pass context down through every function call.
"""

from __future__ import annotations

from contextvars import ContextVar
from typing import Optional

# Context variable for the request ID.
_request_id: ContextVar[Optional[str]] = ContextVar("request_id", default=None)
# Backward-compatible alias for legacy modules.
request_id_ctx = _request_id
# Context variable for the user ID.
_user_id: ContextVar[Optional[str]] = ContextVar("user_id", default=None)
# Context variable for the trace ID (e.g., from a distributed tracing system).
_trace_id: ContextVar[Optional[str]] = ContextVar("trace_id", default=None)
# Context variable for the span ID (e.g., from a distributed tracing system).
_span_id: ContextVar[Optional[str]] = ContextVar("span_id", default=None)


def set_request_id(value: Optional[str]) -> None:
    """Sets the request ID in the current context.

    Args:
        value (Optional[str]): The request ID to set.
    """
    _request_id.set(value)


def get_request_id() -> Optional[str]:
    """Gets the request ID from the current context.

    Returns:
        Optional[str]: The current request ID, or None if not set.
    """
    return _request_id.get()


def set_user_id(value: Optional[str]) -> None:
    """Sets the user ID in the current context.

    Args:
        value (Optional[str]): The user ID to set.
    """
    _user_id.set(value)


def get_user_id() -> Optional[str]:
    """Gets the user ID from the current context.

    Returns:
        Optional[str]: The current user ID, or None if not set.
    """
    return _user_id.get()


def set_trace_id(value: Optional[str]) -> None:
    """Sets the trace ID in the current context.

    Args:
        value (Optional[str]): The trace ID to set.
    """
    _trace_id.set(value)


def get_trace_id() -> Optional[str]:
    """Gets the trace ID from the current context.

    Returns:
        Optional[str]: The current trace ID, or None if not set.
    """
    return _trace_id.get()


def set_span_id(value: Optional[str]) -> None:
    """Sets the span ID in the current context.

    Args:
        value (Optional[str]): The span ID to set.
    """
    _span_id.set(value)


def get_span_id() -> Optional[str]:
    """Gets the span ID from the current context.

    Returns:
        Optional[str]: The current span ID, or None if not set.
    """
    return _span_id.get()


def clear_context() -> None:
    """Clears all logging context variables."""
    for cv in (_request_id, _user_id, _trace_id, _span_id):
        try:
            cv.set(None)
        except Exception:
            # This can fail if the context is not set, which is fine.
            pass


__all__ = [
    "set_request_id",
    "get_request_id",
    "set_user_id",
    "get_user_id",
    "set_trace_id",
    "get_trace_id",
    "set_span_id",
    "get_span_id",
    "clear_context",
    "request_id_ctx",
]