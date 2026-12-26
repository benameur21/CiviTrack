"""FastAPI backend wrapping the hybrid citizen complaint NLP pipeline with role-based auth."""

from __future__ import annotations

import json
import os
import secrets
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Response, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy import or_
from sqlalchemy.orm import Session

# Allow importing ml.pipeline from project root
ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.app.auth import (
    AUTH_COOKIE_NAME,
    IS_PRODUCTION,
    TOKEN_TTL_SECONDS,
    create_access_token,
    hash_password,
    protect,
    require_admin,
    verify_password,
)
from backend.app.db import (
    AuditLogRecord,
    ComplaintRecord,
    NotificationRecord,
    SessionLocal,
    UserRecord,
    get_db,
    init_db,
)
from backend.app.middleware import AuthMiddleware, RateLimitMiddleware, SecurityHeadersMiddleware
from ml.pipeline import ComplaintAnalyzer

UPLOAD_DIR = ROOT_DIR / "backend" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
ALLOWED_IMAGE_TYPES = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"}
MAX_IMAGE_BYTES = 5 * 1024 * 1024  # 5 MB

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
# SecurityHeaders -> RateLimit -> CORS -> AuthMiddleware -> Route handler
app.add_middleware(AuthMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(RateLimitMiddleware)
app.add_middleware(SecurityHeadersMiddleware)

PRIORITY_RANK = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3}

_analyzer: ComplaintAnalyzer | None = None


def get_analyzer() -> ComplaintAnalyzer:
    global _analyzer
    if _analyzer is None:
        _analyzer = ComplaintAnalyzer(use_groq=True)
    return _analyzer


def seed_demo_users() -> None:
    if IS_PRODUCTION:
        return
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
    staff_response: str | None = None
    resolution_description: str | None = None
    expected_resolution_date: str | None = None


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


def _set_auth_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        key=AUTH_COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="lax",
        secure=IS_PRODUCTION,
        max_age=TOKEN_TTL_SECONDS,
        path="/",
    )


@app.post("/api/auth/register")
def register(payload: RegisterRequest, response: Response, db: Session = Depends(get_db)) -> dict[str, Any]:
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
    token = create_access_token(user)
    _set_auth_cookie(response, token)
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": user.to_public_dict(),
    }


@app.post("/api/auth/login")
def login(payload: LoginRequest, response: Response, db: Session = Depends(get_db)) -> dict[str, Any]:
    email = payload.email.strip().lower()
    user = db.query(UserRecord).filter(UserRecord.email == email).first()
    if not user or not verify_password(payload.password, user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password",
        )
    token = create_access_token(user)
    _set_auth_cookie(response, token)
    return {
        "access_token": token,
        "token_type": "bearer",
        "user": user.to_public_dict(),
    }


@app.post("/api/auth/logout")
def logout(response: Response) -> dict[str, Any]:
    response.delete_cookie(key=AUTH_COOKIE_NAME, path="/")
    return {"logged_out": True}


@app.get("/api/auth/me")
def me(user: UserRecord = Depends(protect)) -> dict[str, Any]:
    return user.to_public_dict()


def _create_notification(
    db: Session,
    user_id: int | None,
    complaint_id: int | None,
    title: str,
    message: str,
) -> None:
    if not user_id:
        return
    db.add(
        NotificationRecord(
            user_id=user_id,
            complaint_id=complaint_id,
            title=title,
            message=message,
            is_read=False,
        )
    )


def _save_complaint_record(
    text: str,
    provided_location: str | None,
    image_filename: str | None,
    user: UserRecord,
    db: Session,
    latitude: float | None = None,
    longitude: float | None = None,
    selected_category: str | None = None,
) -> dict[str, Any]:
    analyzer = get_analyzer()
    result = analyzer.analyze(text)
    clean_provided = (provided_location or "").strip() or None
    effective_location = clean_provided or result["location"]
    location_required = bool(result.get("location_required", True))
    location_missing = location_required and not (bool(effective_location) or (latitude is not None and longitude is not None))

    clean_selected_cat = (selected_category or "").strip() or None
    final_category = clean_selected_cat or result["complaint_category"]
    category_source = (
        f"citizen_selected (ai={result['complaint_category']})"
        if clean_selected_cat
        else result.get("category_source", analyzer._classifier_kind)
    )
    final_dept = analyzer.department_map.get(final_category, result["responsible_department"]) if clean_selected_cat else result["responsible_department"]
    now = datetime.now(timezone.utc)

    record = ComplaintRecord(
        user_id=user.id,
        submitted_by=user.full_name,
        input_text=result["input_text"],
        language=result["language"],
        complaint_category=final_category,
        category_confidence=result["category_confidence"],
        category_source=category_source,
        priority_level=result["priority_level"],
        priority_reason=result["priority_reason"],
        responsible_department=final_dept,
        location=effective_location,
        provided_location=clean_provided,
        latitude=latitude,
        longitude=longitude,
        selected_category=clean_selected_cat,
        image_filename=image_filename,
        location_required=location_required,
        location_missing=location_missing,
        similar_count=result["similar_complaints"]["count"],
        similar_matches_json=json.dumps(result["similar_complaints"]["top_matches"]),
        suggested_action=result["suggested_action"],
        engine_json=json.dumps(result["engine"]),
        status="New",
        created_at=now,
        updated_at=now,
    )
    db.add(record)
    db.flush()

    db.add(
        AuditLogRecord(
            complaint_id=record.id,
            actor_name=user.full_name,
            actor_role=user.role,
            action="created",
            field="submission",
            old_value=None,
            new_value=(
                f"AI recommendation: {record.complaint_category} · "
                f"{record.priority_level} · {record.responsible_department}"
            ),
        )
    )
    _create_notification(
        db,
        user_id=user.id,
        complaint_id=record.id,
        title=f"Complaint #{record.id} received",
        message=f"Your complaint has been received ({record.complaint_category}) and is pending staff review.",
    )
    db.commit()
    db.refresh(record)
    return _serialize_with_audit(record, db)


def _serialize_with_audit(record: ComplaintRecord, db: Session) -> dict[str, Any]:
    data = record.to_dict()
    logs = (
        db.query(AuditLogRecord)
        .filter(AuditLogRecord.complaint_id == record.id)
        .order_by(AuditLogRecord.created_at.desc(), AuditLogRecord.id.desc())
        .all()
    )
    data["audit_log"] = [log.to_dict() for log in logs]
    return data


@app.post("/api/analyze")
def analyze_complaint(
    payload: AnalyzeRequest,
    user: UserRecord = Depends(protect),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    return _save_complaint_record(
        text=payload.text,
        provided_location=None,
        image_filename=None,
        user=user,
        db=db,
    )


@app.post("/api/complaints/submit")
async def submit_complaint_multipart(
    text: str = Form(..., min_length=3, max_length=2000),
    provided_location: str | None = Form(default=None),
    selected_category: str | None = Form(default=None),
    latitude: float | None = Form(default=None),
    longitude: float | None = Form(default=None),
    image: UploadFile | None = File(default=None),
    user: UserRecord = Depends(protect),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    saved_filename: str | None = None
    if image and image.filename:
        ext = ALLOWED_IMAGE_TYPES.get(image.content_type or "")
        if not ext:
            raise HTTPException(
                status_code=400,
                detail="Unsupported image format. Please upload PNG, JPG, or WEBP.",
            )
        content = await image.read()
        if len(content) > MAX_IMAGE_BYTES:
            raise HTTPException(
                status_code=400,
                detail="Image exceeds the 5 MB size limit.",
            )
        saved_filename = f"{secrets.token_hex(12)}{ext}"
        (UPLOAD_DIR / saved_filename).write_bytes(content)

    return _save_complaint_record(
        text=text,
        provided_location=provided_location,
        image_filename=saved_filename,
        user=user,
        db=db,
        latitude=latitude,
        longitude=longitude,
        selected_category=selected_category,
    )


@app.get("/api/uploads/{filename}")
def get_uploaded_image(filename: str) -> FileResponse:
    safe_name = Path(filename).name
    target = UPLOAD_DIR / safe_name
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="Image not found")
    return FileResponse(target)


@app.get("/api/complaints")
def list_complaints(
    category: str | None = Query(default=None),
    priority: str | None = Query(default=None),
    status_filter: str | None = Query(default=None, alias="status"),
    search: str | None = Query(default=None),
    sort_by: str = Query(default="newest"),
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
    return [_serialize_with_audit(r, db) for r in rows]


@app.get("/api/complaints/{complaint_id}/audit")
def get_complaint_audit(
    complaint_id: int,
    user: UserRecord = Depends(protect),
    db: Session = Depends(get_db),
) -> list[dict[str, Any]]:
    record = db.query(ComplaintRecord).filter(ComplaintRecord.id == complaint_id).first()
    if not record:
        raise HTTPException(status_code=404, detail="Complaint not found")
    if user.role not in {"admin", "staff"} and record.user_id != user.id:
        raise HTTPException(status_code=403, detail="Access denied")
    logs = (
        db.query(AuditLogRecord)
        .filter(AuditLogRecord.complaint_id == complaint_id)
        .order_by(AuditLogRecord.created_at.desc(), AuditLogRecord.id.desc())
        .all()
    )
    return [log.to_dict() for log in logs]


@app.patch("/api/complaints/{complaint_id}")
def update_complaint(
    complaint_id: int,
    patch: ComplaintPatch,
    admin: UserRecord = Depends(require_admin),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    record = db.query(ComplaintRecord).filter(ComplaintRecord.id == complaint_id).first()
    if not record:
        raise HTTPException(status_code=404, detail="Complaint not found")

    changes: list[tuple[str, str | None, str | None]] = []
    tracked_fields = (
        "status",
        "complaint_category",
        "priority_level",
        "responsible_department",
        "staff_response",
        "resolution_description",
        "expected_resolution_date",
    )
    old_status = record.status
    changed_map: dict[str, str | None] = {}
    for field_name in tracked_fields:
        new_val = getattr(patch, field_name)
        if new_val is None:
            continue
        norm_new = new_val.strip() or None if isinstance(new_val, str) else new_val
        old_val = getattr(record, field_name)
        norm_old = old_val.strip() or None if isinstance(old_val, str) else old_val
        if norm_old != norm_new:
            setattr(record, field_name, norm_new)
            changes.append((field_name, norm_old, norm_new))
            changed_map[field_name] = norm_new

    if changes:
        record.updated_at = datetime.now(timezone.utc)
        if record.status == "Assigned" and old_status != "Assigned":
            record.assigned_at = datetime.now(timezone.utc)

    for field_name, old_val, new_val in changes:
        db.add(
            AuditLogRecord(
                complaint_id=record.id,
                actor_name=admin.full_name,
                actor_role=admin.role,
                action="updated",
                field=field_name,
                old_value=str(old_val) if old_val is not None else None,
                new_value=str(new_val) if new_val is not None else None,
            )
        )

    # Notify citizen ONLY about the specific field(s) that actually changed
    if "status" in changed_map:
        msg_map = {
            "In Review": f"Your complaint #{record.id} is now under review by municipal staff.",
            "Assigned": f"Your complaint #{record.id} has been assigned to {record.responsible_department}.",
            "Resolved": f"Your complaint #{record.id} has been marked as resolved.",
        }
        if record.status in msg_map:
            _create_notification(
                db,
                user_id=record.user_id,
                complaint_id=record.id,
                title=f"Complaint #{record.id}: {record.status}",
                message=msg_map[record.status],
            )
    if changed_map.get("expected_resolution_date"):
        _create_notification(
            db,
            user_id=record.user_id,
            complaint_id=record.id,
            title=f"Expected date set for #{record.id}",
            message=f"Expected resolution date: {changed_map['expected_resolution_date']}.",
        )
    if changed_map.get("staff_response"):
        _create_notification(
            db,
            user_id=record.user_id,
            complaint_id=record.id,
            title=f"New staff response on #{record.id}",
            message=str(changed_map["staff_response"])[:160],
        )
    if changed_map.get("resolution_description"):
        _create_notification(
            db,
            user_id=record.user_id,
            complaint_id=record.id,
            title=f"Resolution details added for #{record.id}",
            message=str(changed_map["resolution_description"])[:160],
        )

    db.commit()
    db.refresh(record)
    return _serialize_with_audit(record, db)


@app.post("/api/complaints/{complaint_id}/after-photo")
async def upload_after_photo(
    complaint_id: int,
    image: UploadFile = File(...),
    admin: UserRecord = Depends(require_admin),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    record = db.query(ComplaintRecord).filter(ComplaintRecord.id == complaint_id).first()
    if not record:
        raise HTTPException(status_code=404, detail="Complaint not found")
    ext = ALLOWED_IMAGE_TYPES.get(image.content_type or "")
    if not ext:
        raise HTTPException(status_code=400, detail="Unsupported image format (PNG, JPG, WEBP).")
    content = await image.read()
    if len(content) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=400, detail="Image exceeds 5 MB limit.")

    saved_filename = f"after_{secrets.token_hex(12)}{ext}"
    (UPLOAD_DIR / saved_filename).write_bytes(content)
    record.after_image_filename = saved_filename
    record.updated_at = datetime.now(timezone.utc)
    db.add(
        AuditLogRecord(
            complaint_id=record.id,
            actor_name=admin.full_name,
            actor_role=admin.role,
            action="updated",
            field="after_photo",
            old_value=None,
            new_value="Uploaded resolution photo",
        )
    )
    _create_notification(
        db,
        user_id=record.user_id,
        complaint_id=record.id,
        title=f"Resolution photo added for #{record.id}",
        message="Municipal staff attached an after-resolution photo to your complaint.",
    )
    db.commit()
    db.refresh(record)
    return _serialize_with_audit(record, db)


@app.get("/api/notifications")
def list_notifications(
    user: UserRecord = Depends(protect),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    rows = (
        db.query(NotificationRecord)
        .filter(NotificationRecord.user_id == user.id)
        .order_by(NotificationRecord.created_at.desc(), NotificationRecord.id.desc())
        .limit(40)
        .all()
    )
    unread = sum(1 for r in rows if not r.is_read)
    return {"unread_count": unread, "items": [r.to_dict() for r in rows]}


@app.patch("/api/notifications/{notif_id}/read")
def mark_notification_read(
    notif_id: int,
    user: UserRecord = Depends(protect),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    notif = (
        db.query(NotificationRecord)
        .filter(NotificationRecord.id == notif_id, NotificationRecord.user_id == user.id)
        .first()
    )
    if not notif:
        raise HTTPException(status_code=404, detail="Notification not found")
    notif.is_read = True
    db.commit()
    return notif.to_dict()


@app.post("/api/notifications/read-all")
def mark_all_notifications_read(
    user: UserRecord = Depends(protect),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    (
        db.query(NotificationRecord)
        .filter(NotificationRecord.user_id == user.id, NotificationRecord.is_read == False)  # noqa: E712
        .update({"is_read": True})
    )
    db.commit()
    return {"ok": True}


@app.delete("/api/complaints/{complaint_id}")
def delete_complaint(
    complaint_id: int,
    user: UserRecord = Depends(protect),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    record = db.query(ComplaintRecord).filter(ComplaintRecord.id == complaint_id).first()
    if not record:
        raise HTTPException(status_code=404, detail="Complaint not found")

    is_admin = user.role in {"admin", "staff"}
    if not is_admin:
        if record.user_id != user.id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="You can only delete your own complaints",
            )
        if record.status != "New":
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Complaints already under review or resolved cannot be deleted",
            )

    db.delete(record)
    db.commit()
    return {"deleted": True, "id": complaint_id}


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
