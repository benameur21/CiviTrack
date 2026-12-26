"""Unit tests for bcrypt password hashing and PyJWT token helpers."""

import time
from types import SimpleNamespace

import jwt
import pytest
from fastapi import HTTPException

from backend.app.auth import (
    JWT_ALGORITHM,
    SECRET_KEY,
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
)


def test_bcrypt_hash_and_verify():
    raw = "S3curePass!"
    hashed = hash_password(raw)
    assert hashed != raw
    assert hashed.startswith("$2")  # bcrypt prefix
    assert verify_password(raw, hashed) is True
    assert verify_password("WrongPassword", hashed) is False


def test_jwt_roundtrip():
    user = SimpleNamespace(id=7, email="alice@city.gov", role="citizen")
    token = create_access_token(user)
    claims = decode_access_token(token)
    assert claims["sub"] == "7"
    assert claims["email"] == "alice@city.gov"
    assert claims["role"] == "citizen"
    assert claims["exp"] > claims["iat"]


def test_jwt_rejects_expired_token():
    expired = jwt.encode(
        {"sub": "1", "email": "x@city.gov", "role": "citizen", "exp": int(time.time()) - 10},
        SECRET_KEY,
        algorithm=JWT_ALGORITHM,
    )
    with pytest.raises(HTTPException) as exc:
        decode_access_token(expired)
    assert exc.value.status_code == 401


def test_jwt_rejects_tampered_signature():
    bad = jwt.encode(
        {"sub": "1", "email": "x@city.gov", "role": "admin", "exp": int(time.time()) + 3600},
        "wrong-secret-key",
        algorithm=JWT_ALGORITHM,
    )
    with pytest.raises(HTTPException) as exc:
        decode_access_token(bad)
    assert exc.value.status_code == 401
