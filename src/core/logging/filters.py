"""Custom logging filters for enriching and sanitizing log records.

This module provides `logging.Filter` subclasses to:
- Inject contextual information (like request and trace IDs) into log records.
- Redact sensitive information (like API keys and passwords) from log messages.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from .context import get_request_id, get_user_id, get_trace_id, get_span_id


class ContextFilter(logging.Filter):
    """A logging filter that injects contextual information into log records.

    This filter automatically adds service and environment details, along with
    request-specific context like request ID, user ID, and trace IDs, to each
    log record. This is useful for correlating logs in a distributed system.

    Attributes:
        service (str): The name of the service.
        env (str): The deployment environment (e.g., 'dev', 'prod').
    """
    def __init__(self, service_name: str, env: str) -> None:
        """Initializes the ContextFilter.

        Args:
            service_name (str): The name of the service, to be added to logs.
            env (str): The deployment environment, to be added to logs.
        """
        super().__init__()
        self.service = service_name
        self.env = env

    def filter(self, record: logging.LogRecord) -> bool:
        """Adds context attributes to the log record.

        Args:
            record (logging.LogRecord): The log record to be processed.

        Returns:
            bool: Always returns True to allow the record to be processed.
        """
        record.request_id = get_request_id() or "-"
        record.user_id = get_user_id() or "-"
        record.trace_id = get_trace_id() or "-"
        record.span_id = get_span_id() or "-"
        record.service = self.service
        record.env = self.env
        return True


class RedactSecretsFilter(logging.Filter):
    """A logging filter that redacts sensitive information from log messages.

    This filter uses a set of regular expressions to find and replace common
    secret formats, such as API keys, bearer tokens, and passwords, with a
    redacted placeholder.
    """
    SECRET_PATTERNS: list[tuple[re.Pattern[str], str]] = [
        (re.compile(r"(sk-[A-Za-z0-9]{8,})", re.I), r"sk-***"),
        (re.compile(r"(Bearer\s+[A-Za-z0-9\._\-]{8,})", re.I), r"Bearer ***"),
        (re.compile(r"(api[_-]?key\s*[:=]\s*)([^\s]+)", re.I), r"\1***"),
        (re.compile(r"(authorization\s*[:=]\s*)([^\s]+)", re.I), r"\1***"),
        (re.compile(r"(password\s*[:=]\s*)([^\s]+)", re.I), r"\1***"),
    ]

    def filter(self, record: logging.LogRecord) -> bool:
        """Scans and redacts secrets in the log message.

        Args:
            record (logging.LogRecord): The log record to be processed.

        Returns:
            bool: Always returns True to allow the record to be processed.
        """
        try:
            msg = record.getMessage()
            for pattern, repl in self.SECRET_PATTERNS:
                msg = pattern.sub(repl, msg)
            # Replace the original message and clear args to prevent re-formatting
            record.msg = msg
            record.args = ()
        except Exception:
            # Ignore any errors during redaction to ensure logging doesn't fail.
            pass
        return True


__all__ = ["ContextFilter", "RedactSecretsFilter"]