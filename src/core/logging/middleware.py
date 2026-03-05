"""ASGI middleware for structured request logging.

This module provides an ASGI-compliant middleware that can be used with
frameworks like FastAPI or Starlette to automatically log HTTP requests.
It captures request details, sets logging context variables, and logs the
start and completion of each request, including its duration.
"""

from __future__ import annotations

import time
import uuid
from typing import Callable

try:
    # FastAPI is an optional dependency, only needed if using this middleware.
    from fastapi import Request
except ImportError:
    Request = object  # type: ignore

from .setup import get_logger
from .context import set_request_id, set_user_id, clear_context


class RequestLoggingMiddleware:
    """An ASGI middleware for logging HTTP requests and managing context.

    This middleware intercepts incoming HTTP requests to:
    1.  Set context variables (`request_id`, `user_id`) for the request's lifetime.
    2.  Log the start of the request with key details.
    3.  Log the completion of the request, including the HTTP status code and
        total duration.
    4.  Ensure context is cleared after the request is complete.

    It extracts `x-request-id` and `x-user-id` from request headers if present.
    If `x-request-id` is missing, a new one is generated.

    Attributes:
        app (Callable): The next ASGI application in the middleware stack.
        logger (logging.Logger): The logger instance for this middleware.
    """

    def __init__(self, app: Callable):
        """Initializes the RequestLoggingMiddleware.

        Args:
            app (Callable): The ASGI application to be wrapped.
        """
        self.app = app
        self.logger = get_logger(__name__)

    async def __call__(self, scope, receive, send):
        """Processes an incoming ASGI request.

        This is the main entry point for the middleware, executed for each request.

        Args:
            scope: The ASGI scope dictionary.
            receive: The ASGI receive channel.
            send: The ASGI send channel.
        """
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        start_time = time.perf_counter()
        headers = {k.decode().lower(): v.decode() for k, v in scope.get("headers", [])}

        # Set context variables for this request
        request_id = headers.get("x-request-id") or uuid.uuid4().hex[:12]
        user_id = headers.get("x-user-id")
        set_request_id(request_id)
        if user_id:
            set_user_id(user_id)

        self.logger.info("request_started", extra={
            "method": scope.get("method"),
            "path": scope.get("path"),
        })

        try:
            # Wrap the send channel to intercept the response start message
            async def send_wrapper(message):
                if message.get("type") == "http.response.start":
                    status_code = message.get("status")
                    duration_ms = (time.perf_counter() - start_time) * 1000.0
                    self.logger.info("request_completed", extra={
                        "status_code": status_code,
                        "duration_ms": round(duration_ms, 2),
                    })
                await send(message)

            await self.app(scope, receive, send_wrapper)
        finally:
            # Ensure context is cleared after the request is handled
            clear_context()


__all__ = ["RequestLoggingMiddleware"]