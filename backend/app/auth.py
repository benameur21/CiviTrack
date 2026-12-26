"""Authentication helpers using bcrypt password hashing and PyJWT (HS256) tokens."""

from __future__ import annotations

import os
import time
from typing import Any

import bcrypt
import jwt
from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from backend.app.db import UserRecord, get_db

IS_PRODUCTION = os.getenv("ENV", "development").lower() == "production"
DEV_SECRET_FALLBACK = "citizen-complaint-nlp-dev-secret-change-me"
SECRET_KEY = os.getenv("AUTH_SECRET_KEY", DEV_SECRET_FALLBACK)
if IS_PRODUCTION and (not os.getenv("AUTH_SECRET_KEY") or SECRET_KEY == DEV_SECRET_FALLBACK):
    raise RuntimeError("AUTH_SECRET_KEY must be set to a strong random secret in production.")

AUTH_COOKIE_NAME = "civitrack_token"
JWT_ALGORITHM = "HS256"
TOKEN_TTL_SECONDS = 60 * 60 * 24 * 7  # 7 days

bearer_scheme = HTTPBearer(auto_error=False)


def hash_password(password: str) -> str:
    """Hash a plaintext password using bcrypt with a random salt."""
    hashed = bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt())
    return hashed.decode("utf-8")


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a plaintext password against a stored bcrypt hash."""
    try:
        return bcrypt.checkpw(password.encode("utf-8"), stored_hash.encode("utf-8"))
    except (ValueError, TypeError):
        return False


def create_access_token(user: UserRecord) -> str:
    """Create a signed JWT (HS256) containing user id, email, role, and expiration."""
    now = int(time.time())
    payload = {
        "sub": str(user.id),
        "email": user.email,
        "role": user.role,
        "iat": now,
        "exp": now + TOKEN_TTL_SECONDS,
    }
    return jwt.encode(payload, SECRET_KEY, algorithm=JWT_ALGORITHM)


def decode_access_token(token: str) -> dict[str, Any]:
    """Verify signature and expiration of a JWT and return its decoded claims."""
    try:
        return jwt.decode(token, SECRET_KEY, algorithms=[JWT_ALGORITHM])
    except jwt.ExpiredSignatureError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication token has expired",
        ) from exc
    except jwt.InvalidTokenError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication token",
        ) from exc


def extract_token(request: Request, credentials: HTTPAuthorizationCredentials | None = None) -> str | None:
    """Read JWT from Authorization Bearer header or HttpOnly cookie."""
    if credentials and credentials.scheme.lower() == "bearer":
        return credentials.credentials
    auth_header = request.headers.get("Authorization", "")
    if auth_header.startswith("Bearer "):
        return auth_header[len("Bearer "):].strip()
    cookie_token = request.cookies.get(AUTH_COOKIE_NAME)
    if cookie_token:
        return cookie_token.strip()
    return None


def protect(
    request: Request,
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    db: Session = Depends(get_db),
) -> UserRecord:
    """
    Sentinel guard (`protect`): verifies `Authorization: Bearer <JWT>`
    or the `HttpOnly` auth cookie and returns the authenticated user record.
    """
    token = extract_token(request, credentials)
    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required",
        )
    payload = decode_access_token(token)
    user = db.query(UserRecord).filter(UserRecord.id == int(payload["sub"])).first()
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User not found",
        )
    return user


# Backwards-compatible alias
get_current_user = protect


def require_admin(user: UserRecord = Depends(protect)) -> UserRecord:
    """Role guard allowing only `admin` (or legacy `staff`) accounts."""
    if user.role not in {"admin", "staff"}:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin access required",
        )
    return user


# Backwards-compatible alias
require_staff = require_admin
