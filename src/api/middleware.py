"""Request middleware: request ID injection and structured logging."""

from __future__ import annotations

import time
import uuid

import structlog
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response

log = structlog.get_logger()


class RequestIDMiddleware(BaseHTTPMiddleware):
    """Inject or pass through an ``X-Request-ID`` header on every request.

    If the incoming request has an ``X-Request-ID`` header, it is preserved.
    Otherwise a new UUID is generated. The ID is stored on ``request.state``
    and added to the response headers.
    """

    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        """Process the request and attach a request ID.

        Args:
            request: Incoming HTTP request.
            call_next: The next middleware or route handler.

        Returns:
            Response with the ``X-Request-ID`` header set.
        """
        request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
        request.state.request_id = request_id

        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        return response


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """Log every request with method, path, status code, and latency."""

    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        """Log request entry and completion.

        Args:
            request: Incoming HTTP request.
            call_next: The next middleware or route handler.

        Returns:
            The downstream response.
        """
        start = time.monotonic()
        response = await call_next(request)
        latency_ms = round((time.monotonic() - start) * 1000, 2)

        request_id = getattr(request.state, "request_id", "unknown")

        # Skip noisy health/metrics endpoints from verbose logging
        path = request.url.path
        if path not in ("/health", "/ready", "/metrics"):
            log.info(
                "http_request",
                method=request.method,
                path=path,
                status_code=response.status_code,
                latency_ms=latency_ms,
                request_id=request_id,
            )

        return response
