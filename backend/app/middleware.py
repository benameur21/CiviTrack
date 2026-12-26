"""FastAPI authentication and security headers middleware for CiviTrack."""

from __future__ import annotations

import time
from typing import Callable

from fastapi import Request, Response
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from backend.app.auth import decode_access_token

# Public routes that do NOT require a Bearer token
PUBLIC_PATHS = {
    "/",
    "/api/health",
    "/api/auth/login",
    "/api/auth/register",
    "/docs",
    "/redoc",
    "/openapi.json",
}


class AuthMiddleware(BaseHTTPMiddleware):
    """
    Centralized authentication middleware.

    Verifies the HMAC-signed Bearer token on all protected `/api/*` routes and
    attaches user claims (`user_id`, `user_email`, `user_role`) to `request.state`.
    """

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        path = request.url.path

        # Allow CORS preflight, non-API routes, and explicitly public endpoints
        if (
            request.method == "OPTIONS"
            or not path.startswith("/api/")
            or path in PUBLIC_PATHS
        ):
            return await call_next(request)

        auth_header = request.headers.get("Authorization", "")
        if not auth_header.startswith("Bearer "):
            return JSONResponse(
                status_code=401,
                content={"detail": "Authentication required (missing Bearer token)"},
            )

        token = auth_header[len("Bearer "):].strip()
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
    """Adds baseline HTTP security headers and request timing telemetry."""

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        start = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["X-Process-Time"] = f"{elapsed_ms:.1f}ms"
        return response
