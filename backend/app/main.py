"""FastAPI backend wrapping the hybrid citizen complaint NLP pipeline with role-based auth."""

from __future__ import annotations

import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sqlalchemy import or_
from sqlalchemy.orm import Session

# Allow importing ml.pipeline from project root
ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.app.auth import (
    create_access_token,
    hash_password,
    protect,
    require_admin,
    verify_password,
)
from backend.app.db import ComplaintRecord, SessionLocal, UserRecord, get_db, init_db
from backend.app.middleware import AuthMiddleware, SecurityHeadersMiddleware
from ml.pipeline import ComplaintAnalyzer

app = FastAPI(
    title="CiviTrack API",
    description="Automated citizen complaint classification, urgency scoring, NER location extraction, FAISS similarity, Groq reasoning, and role-based auth.",
    version="1.2.0",
)

allowed_origins = [
    origin.strip()
    for origin in os.getenv(
        "ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
    ).split(",")
    if origin.strip()
]

# Middleware execution order (last added runs first):
# SecurityHeaders -> CORS -> AuthMiddleware -> Route handler
app.add_middleware(AuthMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(SecurityHeadersMiddleware)

PRIORITY_RANK = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3}

_analyzer: ComplaintAnalyzer | None = None


def get_analyzer() -> ComplaintAnalyzer:
    global _analyzer
    if _analyzer is None:
        _analyzer = ComplaintAnalyzer(use_groq=True)
    return _analyzer


def seed_demo_users() -> None:
    db = SessionLocal()
    try:
        defaults = [
            ("Municipal Admin", "admin@city.gov", "admin123", "admin"),
            ("Demo Citizen", "citizen@city.gov", "citizen123", "citizen"),
        ]
        for name, email, pwd, role in defaults:
            if not db.query(UserRecord).filter(UserRecord.email == email).first():
                db.add(
                    UserRecord(
                        full_name=name,
                        email=email,
                        password_hash=hash_password(pwd),
                        role=role,
                    )
                )
        db.commit()
    finally:
        db.close()


@app.on_event("startup")
def on_startup() -> None:
    init_db()
    seed_demo_users()


class RegisterRequest(BaseModel):
    full_name: str = Field(..., min_length=2, max_length=120)
    email: str = Field(..., min_length=5, max_length=180)
    password: str = Field(..., min_length=6, max_length=128)


class LoginRequest(BaseModel):
    email: str
    password: str


class AnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=3, max_length=2000, description="Raw citizen complaint text")


class ComplaintPatch(BaseModel):
    status: str | None = None
    complaint_category: str | None = None
    priority_level: str | None = None
    responsible_department: str | None = None


@app.get("/api/health")
def health() -> dict[str, Any]:
    analyzer = get_analyzer()
    return {
        "status": "ok",
        "classifier": analyzer._classifier_kind,
        "faiss_enabled": analyzer._faiss_index is not None,
        "groq_enabled": analyzer._groq_client is not None,
        "groq_model": analyzer.groq_model if analyzer._groq_client is not None else None,
        "categories": analyzer.categories,
    }


@app.post("/api/auth/register")
def register(payload: RegisterRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    email = payload.email.strip().lower()
    if "@" not in email or "." not in email.split("@")[-1]:
        raise HTTPException(status_code=400, detail="Please enter a valid email address")
    if db.query(UserRecord).filter(UserRecord.email == email).first():
        raise HTTPException(status_code=409, detail="An account with this email already exists")

    user = UserRecord(
        full_name=payload.full_name.strip(),
        email=email,
        password_hash=hash_password(payload.password),
        role="citizen",
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    return {
        "access_token": create_access_token(user),
        "token_type": "bearer",
        "user": user.to_public_dict(),
    }


@app.post("/api/auth/login")
def login(payload: LoginRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    email = payload.email.strip().lower()
    user = db.query(UserRecord).filter(UserRecord.email == email).first()
    if not user or not verify_password(payload.password, user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password",
        )
    return {
        "access_token": create_access_token(user),
        "token_type": "bearer",
        "user": user.to_public_dict(),
    }


@app.get("/api/auth/me")
def me(user: UserRecord = Depends(protect)) -> dict[str, Any]:
    return user.to_public_dict()


@app.post("/api/analyze")
def analyze_complaint(
    payload: AnalyzeRequest,
    user: UserRecord = Depends(protect),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    analyzer = get_analyzer()
    result = analyzer.analyze(payload.text)

    record = ComplaintRecord(
        user_id=user.id,
        submitted_by=user.full_name,
        input_text=result["input_text"],
        language=result["language"],
        complaint_category=result["complaint_category"],
        category_confidence=result["category_confidence"],
        category_source=result.get("category_source", analyzer._classifier_kind),
        priority_level=result["priority_level"],
        priority_reason=result["priority_reason"],
        responsible_department=result["responsible_department"],
        location=result["location"],
        location_required=result.get("location_required", True),
        location_missing=result.get("location_missing", False),
        similar_count=result["similar_complaints"]["count"],
        similar_matches_json=json.dumps(result["similar_complaints"]["top_matches"]),
        suggested_action=result["suggested_action"],
        engine_json=json.dumps(result["engine"]),
        status="New",
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record.to_dict()


@app.get("/api/complaints")
def list_complaints(
    category: str | None = Query(default=None),
    priority: str | None = Query(default=None),
    status_filter: str | None = Query(default=None, alias="status"),
    search: str | None = Query(default=None),
    sort_by: str = Query(default="priority"),
    user: UserRecord = Depends(protect),
    db: Session = Depends(get_db),
) -> list[dict[str, Any]]:
    q = db.query(ComplaintRecord)
    # Citizens only see their own submitted complaints; staff/admin see all
    if user.role not in {"staff", "admin"}:
        q = q.filter(ComplaintRecord.user_id == user.id)
    if category:
        q = q.filter(ComplaintRecord.complaint_category == category)
    if priority:
        q = q.filter(ComplaintRecord.priority_level == priority)
    if status_filter:
        q = q.filter(ComplaintRecord.status == status_filter)
    if search:
        like = f"%{search.strip()}%"
        q = q.filter(
            or_(
                ComplaintRecord.input_text.ilike(like),
                ComplaintRecord.location.ilike(like),
                ComplaintRecord.complaint_category.ilike(like),
            )
        )

    rows = q.order_by(ComplaintRecord.created_at.desc()).all()
    if sort_by == "priority":
        rows.sort(key=lambda r: (PRIORITY_RANK.get(r.priority_level, 9), -(r.id or 0)))
    return [r.to_dict() for r in rows]


@app.patch("/api/complaints/{complaint_id}")
def update_complaint(
    complaint_id: int,
    patch: ComplaintPatch,
    _admin: UserRecord = Depends(require_admin),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    record = db.query(ComplaintRecord).filter(ComplaintRecord.id == complaint_id).first()
    if not record:
        raise HTTPException(status_code=404, detail="Complaint not found")

    if patch.status is not None:
        record.status = patch.status
    if patch.complaint_category is not None:
        record.complaint_category = patch.complaint_category
    if patch.priority_level is not None:
        record.priority_level = patch.priority_level
    if patch.responsible_department is not None:
        record.responsible_department = patch.responsible_department

    db.commit()
    db.refresh(record)
    return record.to_dict()


@app.get("/api/analytics")
def analytics(
    _admin: UserRecord = Depends(require_admin),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    rows = db.query(ComplaintRecord).all()
    by_category = Counter(r.complaint_category for r in rows)
    by_priority = Counter(r.priority_level for r in rows)
    by_status = Counter(r.status for r in rows)
    by_language = Counter(r.language for r in rows)

    eval_path = ROOT_DIR / "ml" / "artifacts" / "evaluation" / "evaluation_summary.json"
    eval_summary = None
    if eval_path.exists():
        eval_summary = json.loads(eval_path.read_text(encoding="utf-8"))

    return {
        "total_complaints": len(rows),
        "by_category": dict(by_category.most_common()),
        "by_priority": {k: by_priority.get(k, 0) for k in ["Critical", "High", "Medium", "Low"]},
        "by_status": dict(by_status),
        "by_language": dict(by_language),
        "model_evaluation": eval_summary,
    }
