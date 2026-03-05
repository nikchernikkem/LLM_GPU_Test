"""A centralized logging system for the RAG application.

This package provides a comprehensive logging setup that includes:
-   Configuration from a YAML file or a dictionary.
-   Context-aware logging with request IDs, user IDs, and trace information.
-   Custom filters and formatters for structured and human-readable logs.
-   Middleware for integrating with web frameworks like FastAPI.

The main entry points are `configure_logging` to set up the logging system
and `get_logger` to obtain a configured logger instance.
"""
from .setup import configure_logging, get_logger, shutdown_logging
from .context import (
    set_request_id,
    get_request_id,
    set_user_id,
    get_user_id,
    set_trace_id,
    get_trace_id,
    set_span_id,
    get_span_id,
    clear_context,
)

__all__ = [
    "configure_logging",
    "get_logger",
    "shutdown_logging",
    "set_request_id",
    "get_request_id",
    "set_user_id",
    "get_user_id",
    "set_trace_id",
    "get_trace_id",
    "set_span_id",
    "get_span_id",
    "clear_context",
]
