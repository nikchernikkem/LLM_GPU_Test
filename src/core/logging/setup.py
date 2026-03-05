"""Initializes and configures the application's logging system.

This module provides the main `configure_logging` function that sets up the
entire logging infrastructure based on the application's settings. It handles
different environments, formatters (text, JSON, Rich), and optional third-party
integrations like Sentry and OpenTelemetry.
"""

from __future__ import annotations

import logging
import sys
import os
from logging.handlers import QueueHandler, QueueListener
from queue import Queue
from typing import Optional

from src.core.settings import Settings
from .filters import ContextFilter, RedactSecretsFilter
from .formatters import make_json_formatter

# Module-level flags to ensure configuration happens only once.
_configured = False
_listener: Optional[QueueListener] = None


def configure_logging(settings: Settings) -> None:
    """Configures the root logger and handlers for the entire application.

    This function sets up a robust logging system that is non-blocking and
    environment-aware. It uses a queue-based approach to handle log records
    asynchronously, preventing logging from blocking application code.

    Key features:
    - Sets the global logging level from settings.
    - Uses `rich` for pretty, human-readable logs in 'dev' environment.
    - Uses structured JSON logging in other environments (e.g., 'prod').
    - Injects context (e.g., request ID) and redacts secrets using filters.
    - Optionally writes logs to a file.
    - Optionally integrates with Sentry for error tracking.
    - Optionally integrates with OpenTelemetry for distributed tracing.

    This function is idempotent; it will only perform configuration once.

    Args:
        settings (Settings): The application's settings object.
    """
    global _configured, _listener
    if _configured:
        return

    level = getattr(logging, (settings.log_level or "INFO").upper(), logging.INFO)
    env = settings.environment
    service_name = settings.service_name
    env_marker = env.lower()
    is_dev = env_marker in {"dev", "development", "local", "test"}

    # Determine the appropriate handler for console output
    if is_dev:
        try:
            from rich.logging import RichHandler
            console_handler = RichHandler(rich_tracebacks=False, show_path=False)
            formatter = logging.Formatter("%(message)s [rid=%(request_id)s]")
        except ImportError:
            # Fallback for dev if rich is not installed
            console_handler = logging.StreamHandler(sys.stdout)
            formatter = make_json_formatter()
    else:
        # Production-style JSON logging
        console_handler = logging.StreamHandler(sys.stdout)
        formatter = make_json_formatter()

    console_handler.setFormatter(formatter)
    console_handler.addFilter(ContextFilter(service_name, env))
    console_handler.addFilter(RedactSecretsFilter())

    # Use a queue for non-blocking logging
    log_queue: Queue = Queue(maxsize=10000)
    queue_handler = QueueHandler(log_queue)

    # Configure the root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(level)
    root_logger.handlers = [queue_handler]

    # Set up the listener with the configured handlers
    handlers = [console_handler]

    # Optional file logging
    if getattr(settings, "log_to_files", False):
        try:
            logs_dir = settings.get_absolute_path(settings.logs_dir)
            os.makedirs(logs_dir, exist_ok=True)
            file_path = os.path.join(logs_dir, "app.jsonl")
            file_handler = logging.FileHandler(file_path, encoding="utf-8")
            file_handler.setFormatter(make_json_formatter())
            file_handler.addFilter(ContextFilter(service_name, env))
            file_handler.addFilter(RedactSecretsFilter())
            handlers.append(file_handler)
        except Exception as e:
            logging.warning(f"Could not configure file logging: {e}")

    _listener = QueueListener(log_queue, *handlers)
    _listener.start()

    # Optional Sentry integration
    if getattr(settings, "sentry_dsn", None):
        try:
            import sentry_sdk
            from sentry_sdk.integrations.logging import LoggingIntegration
            sentry_logging = LoggingIntegration(level=level, event_level=logging.ERROR)
            sentry_sdk.init(
                dsn=settings.sentry_dsn,
                integrations=[sentry_logging],
                enable_tracing=True,
                environment=env,
            )
        except ImportError:
            logging.warning("Sentry SDK not installed. Skipping Sentry integration.")
        except Exception as e:
            logging.error(f"Failed to initialize Sentry: {e}")

    # Optional OpenTelemetry integration
    if os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT"):
        try:
            from opentelemetry import trace
            from opentelemetry.sdk.resources import Resource
            from opentelemetry.sdk.trace import TracerProvider
            from opentelemetry.sdk.trace.export import BatchSpanProcessor
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
            from opentelemetry.instrumentation.logging import LoggingInstrumentor

            resource = Resource.create({"service.name": service_name})
            provider = TracerProvider(resource=resource)
            exporter = OTLPSpanExporter(endpoint=os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT"))
            provider.add_span_processor(BatchSpanProcessor(exporter))
            trace.set_tracer_provider(provider)
            LoggingInstrumentor().instrument(set_logging_format=False)
        except ImportError:
            logging.warning("OpenTelemetry SDK not installed. Skipping OTel integration.")
        except Exception as e:
            logging.error(f"Failed to initialize OpenTelemetry: {e}")

    _configured = True


def get_logger(name: str) -> logging.Logger:
    """Returns a logger instance with the specified name.

    This is a convenience wrapper around `logging.getLogger`. It should be used
    throughout the application to obtain logger instances.

    Args:
        name (str): The name of the logger, typically `__name__`.

    Returns:
        logging.Logger: An instance of a logger.
    """
    return logging.getLogger(name)


def shutdown_logging() -> None:
    """Stops queue listeners and clears root handlers.

    Useful for tests or reconfiguration scenarios.
    """
    global _configured, _listener
    if _listener:
        _listener.stop()
        _listener = None

    root_logger = logging.getLogger()
    for handler in list(root_logger.handlers):
        root_logger.removeHandler(handler)
        handler.close()

    _configured = False


__all__ = ["configure_logging", "get_logger", "shutdown_logging"]
