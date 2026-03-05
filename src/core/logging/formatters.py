"""Custom logging formatters for text and JSON output.

This module provides formatters to ensure consistent and structured logging.
It includes a formatter for UTC timestamps and a factory for creating a
JSON formatter, which is recommended for production environments.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

try:
    # Attempt to import the optional dependency for JSON logging.
    from pythonjsonlogger import jsonlogger
except ImportError:
    jsonlogger = None


class UtcFormatter(logging.Formatter):
    """A logging formatter that ensures timestamps are in UTC.

    This formatter overrides the default time formatting to convert the record's
    creation time to UTC before formatting it as an ISO 8601 string.
    """

    def formatTime(self, record: logging.LogRecord, datefmt: str | None = None) -> str:
        """Formats the log record's creation time in UTC.

        Args:
            record (logging.LogRecord): The log record.
            datefmt (str | None, optional): A `strftime` format string. If None,
                the time is formatted in ISO 8601 format.

        Returns:
            str: The formatted timestamp string.
        """
        dt = datetime.fromtimestamp(record.created, tz=timezone.utc)
        if datefmt:
            return dt.strftime(datefmt)
        return dt.isoformat(timespec="milliseconds")


def make_json_formatter() -> logging.Formatter:
    """Creates a JSON log formatter if `python-json-logger` is available.

    If the `python-json-logger` library is installed, this function returns a
    customized `JsonFormatter` that includes UTC timestamps and all contextual
    fields added by `ContextFilter`.

    If the library is not available, it falls back to the `UtcFormatter` for
    plain text logging with UTC timestamps.

    Returns:
        logging.Formatter: An instance of a JSON formatter or a text formatter.
    """
    if jsonlogger is None:
        # Fallback to a simple text formatter with UTC timestamps.
        fmt = "%(asctime)s %(levelname)s %(name)s - %(message)s"
        return UtcFormatter(fmt)

    class JsonUtcFormatter(jsonlogger.JsonFormatter):
        """A JSON formatter that adds UTC timestamps and context fields."""
        def add_fields(
            self,
            log_record: dict[str, Any],
            record: logging.LogRecord,
            message_dict: dict[str, Any]
        ) -> None:
            """Adds custom fields to the JSON log record.

            This method enriches the log with a UTC timestamp and fields from
            the logging context (e.g., request_id, service, env).

            Args:
                log_record (dict[str, Any]): The dictionary that will be logged.
                record (logging.LogRecord): The original log record.
                message_dict (dict[str, Any]): The dictionary from the message.
            """
            super().add_fields(log_record, record, message_dict)
            if not log_record.get("timestamp"):
                log_record["timestamp"] = datetime.fromtimestamp(
                    record.created, tz=timezone.utc
                ).isoformat(timespec="milliseconds")

            log_record.setdefault("level", record.levelname)
            log_record.setdefault("logger", record.name)

            # Add context variables populated by the ContextFilter.
            for key in ("request_id", "user_id", "trace_id", "span_id", "service", "env"):
                value = getattr(record, key, None)
                if value is not None:
                    log_record[key] = value

    return JsonUtcFormatter()


__all__ = ["make_json_formatter", "UtcFormatter"]