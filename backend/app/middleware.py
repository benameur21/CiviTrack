"""FastAPI authentication, rate-limiting, and security headers middleware for CiviTrack."""

from __future__ import annotations

import time
from collections import defaultdict, deque
from typing import Callable

from fastapi import Request, Response
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from backend.app.auth import decode_access_token, extract_token

# Public routes that do NOT require authentication
PUBLIC_PATHS = {
    "/",
    "/api/health",
    "/api/auth/login",
    "/api/auth/register",
    "/api/auth/logout",
    "/docs",
    "/redoc",
    "/openapi.json",
}

# Sliding-window rate limits: (path_prefix, max_requests, window_seconds)
RATE_LIMITS: list[tuple[str, int, int]] = [
    ("/api/auth/login", 10, 60),
    ("/api/auth/register", 10, 60),
    ("/api/analyze", 15, 60),
    ("/api/complaints/submit", 15, 60),
]


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Lightweight in-memory sliding-window rate limiter keyed by client IP + route."""

    def __init__(self, app):
        super().__init__(app)
        self._hits: dict[tuple[str, str], deque[float]] = defaultdict(deque)

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        path = request.url.path
        rule = next((r for r in RATE_LIMITS if path.startswith(r[0])), None)
        if rule and request.method != "OPTIONS":
            prefix, max_req, window = rule
            client_ip = request.client.host if request.client else "unknown"
            key = (client_ip, prefix)
            now = time.monotonic()
            bucket = self._hits[key]
            while bucket and now - bucket[0] > window:
                bucket.popleft()
            if len(bucket) >= max_req:
                retry_after = max(1, int(window - (now - bucket[0])))
                return JSONResponse(
                    status_code=429,
                    content={"detail": f"Rate limit exceeded. Try again in {retry_after}s."},
                    headers={"Retry-After": str(retry_after)},
                )
            bucket.append(now)

        return await call_next(request)


class AuthMiddleware(BaseHTTPMiddleware):
    """
    Centralized authentication middleware.

    Verifies the signed JWT from either `Authorization: Bearer <token>` or the
    `HttpOnly` auth cookie on all protected `/api/*` routes (including uploaded images).
    """

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        path = request.url.path

        if (
            request.method == "OPTIONS"
            or not path.startswith("/api/")
            or path in PUBLIC_PATHS
        ):
            return await call_next(request)

        token = extract_token(request)
        if not token:
            return JSONResponse(
                status_code=401,
                content={"detail": "Authentication required"},
            )

        try:
            payload = decode_access_token(token)
        except Exception:
            return JSONResponse(
                status_code=401,
                content={"detail": "Invalid or expired authentication token"},
            )

        request.state.user_id = int(payload["sub"])
        request.state.user_email = payload.get("email", "")
        request.state.user_role = payload.get("role", "citizen")

        return await call_next(request)


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Adds baseline HTTP security headers (incl. CSP) and request timing telemetry."""

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        start = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; "
            "img-src 'self' data: blob: https://*.tile.openstreetmap.org https://unpkg.com; "
            "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com https://unpkg.com; "
            "font-src 'self' https://fonts.gstatic.com; "
            "script-src 'self' https://unpkg.com; "
            "frame-ancestors 'none';"
        )
        response.headers["X-Process-Time"] = f"{elapsed_ms:.1f}ms"
        return response
