"""Integration tests for FastAPI auth middleware, JWT login/register, and RBAC."""

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from backend.app import main as app_main
from backend.app.db import SessionLocal, UserRecord


class _StubAnalyzer:
    _classifier_kind = "stub"
    _faiss_index = None
    _groq_client = None
    groq_model = "stub"
    categories = ["Public lighting", "Roads & sidewalks"]

    def analyze(self, text: str) -> dict:
        return {
            "input_text": text,
            "language": "en",
            "complaint_category": "Public lighting",
            "category_confidence": 0.95,
            "category_source": "stub",
            "priority_level": "High",
            "priority_reason": "Stubbed urgency",
            "responsible_department": "Department of Transportation (Street Lighting)",
            "location": None,
            "similar_complaints": {"count": 12, "top_matches": []},
            "suggested_action": "Inspection and maintenance",
            "engine": {"classifier": "stub", "faiss_enabled": False, "groq_used": False, "groq_model": None},
        }


@pytest.fixture
def client():
    with patch.object(app_main, "get_analyzer", return_value=_StubAnalyzer()):
        with TestClient(app_main.app) as c:
            yield c


def _cleanup_email(email: str) -> None:
    db = SessionLocal()
    try:
        db.query(UserRecord).filter(UserRecord.email == email).delete()
        db.commit()
    finally:
        db.close()


def test_health_is_public(client: TestClient):
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_protected_routes_require_bearer_token(client: TestClient):
    assert client.get("/api/auth/me").status_code == 401
    assert client.get("/api/complaints").status_code == 401
    assert client.get("/api/analytics").status_code == 401


def test_register_login_and_rbac(client: TestClient):
    email = "pytest-citizen@city.gov"
    _cleanup_email(email)
    try:
        # 1) Register new citizen
        reg = client.post(
            "/api/auth/register",
            json={"full_name": "Test Citizen", "email": email, "password": "password123"},
        )
        assert reg.status_code == 200
        token = reg.json()["access_token"]
        headers = {"Authorization": f"Bearer {token}"}

        # 2) Duplicate register returns 409
        dup = client.post(
            "/api/auth/register",
            json={"full_name": "Test Citizen", "email": email, "password": "password123"},
        )
        assert dup.status_code == 409

        # 3) Wrong password returns 401
        bad_login = client.post(
            "/api/auth/login", json={"email": email, "password": "wrongpassword"}
        )
        assert bad_login.status_code == 401

        # 4) /api/auth/me works with valid JWT
        me = client.get("/api/auth/me", headers=headers)
        assert me.status_code == 200
        assert me.json()["email"] == email

        # 5) Citizen is forbidden from admin-only analytics
        assert client.get("/api/analytics", headers=headers).status_code == 403

        # 6) Citizen can submit & analyze a complaint
        an = client.post(
            "/api/analyze",
            json={"text": "No public lighting in our street for three days."},
            headers=headers,
        )
        assert an.status_code == 200
        cid = an.json()["id"]

        # 7) Citizen cannot override status/priority (admin-only)
        assert (
            client.patch(f"/api/complaints/{cid}", json={"status": "Resolved"}, headers=headers).status_code
            == 403
        )

        # 8) Submission recorded an initial audit log entry
        audit_res = client.get(f"/api/complaints/{cid}/audit", headers=headers)
        assert audit_res.status_code == 200
        assert len(audit_res.json()) == 1
        assert audit_res.json()[0]["action"] == "created"

        # 9) Citizen can delete their own complaint while status is 'New'
        assert client.delete(f"/api/complaints/{cid}", headers=headers).status_code == 200
    finally:
        _cleanup_email(email)


def test_admin_can_access_analytics(client: TestClient):
    login = client.post(
        "/api/auth/login", json={"email": "admin@city.gov", "password": "admin123"}
    )
    assert login.status_code == 200
    headers = {"Authorization": f"Bearer {login.json()['access_token']}"}
    r = client.get("/api/analytics", headers=headers)
    assert r.status_code == 200
    assert "total_complaints" in r.json()
