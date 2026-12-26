"""SQLite persistence layer for users and analyzed citizen complaints."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sqlalchemy import Boolean, Column, DateTime, Float, ForeignKey, Integer, String, Text, create_engine, text
from sqlalchemy.orm import declarative_base, sessionmaker

DB_PATH = Path("backend/complaints.db")
DB_PATH.parent.mkdir(parents=True, exist_ok=True)

DATABASE_URL = f"sqlite:///{DB_PATH.as_posix()}"

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class UserRecord(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    full_name = Column(String(120), nullable=False)
    email = Column(String(180), unique=True, index=True, nullable=False)
    password_hash = Column(String(255), nullable=False)
    role = Column(String(20), default="citizen", nullable=False)  # citizen | staff | admin
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "full_name": self.full_name,
            "email": self.email,
            "role": self.role,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class ComplaintRecord(Base):
    __tablename__ = "complaints"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id"), nullable=True, index=True)
    submitted_by = Column(String(120), default="Citizen")
    input_text = Column(Text, nullable=False)
    language = Column(String(10), default="en")
    complaint_category = Column(String(100), nullable=False, index=True)
    category_confidence = Column(Float, default=0.0)
    category_source = Column(String(100), default="distilbert")
    priority_level = Column(String(20), nullable=False, index=True)
    priority_reason = Column(Text, default="")
    responsible_department = Column(String(150), nullable=False)
    location = Column(String(200), nullable=True)
    provided_location = Column(String(200), nullable=True)
    latitude = Column(Float, nullable=True)
    longitude = Column(Float, nullable=True)
    selected_category = Column(String(100), nullable=True)
    image_filename = Column(String(255), nullable=True)
    after_image_filename = Column(String(255), nullable=True)
    location_required = Column(Boolean, default=True)
    location_missing = Column(Boolean, default=False)
    similar_count = Column(Integer, default=0)
    similar_matches_json = Column(Text, default="[]")
    suggested_action = Column(Text, default="")
    staff_response = Column(Text, nullable=True)
    resolution_description = Column(Text, nullable=True)
    expected_resolution_date = Column(String(30), nullable=True)
    engine_json = Column(Text, default="{}")
    status = Column(String(30), default="New", index=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    assigned_at = Column(DateTime, nullable=True)
    updated_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "user_id": self.user_id,
            "submitted_by": self.submitted_by or "Citizen",
            "input_text": self.input_text,
            "language": self.language,
            "complaint_category": self.complaint_category,
            "category_confidence": self.category_confidence,
            "category_source": self.category_source,
            "priority_level": self.priority_level,
            "priority_reason": self.priority_reason,
            "responsible_department": self.responsible_department,
            "location": self.location,
            "provided_location": self.provided_location,
            "latitude": self.latitude,
            "longitude": self.longitude,
            "selected_category": self.selected_category,
            "image_url": f"/api/uploads/{self.image_filename}" if self.image_filename else None,
            "after_image_url": f"/api/uploads/{self.after_image_filename}" if self.after_image_filename else None,
            "location_required": bool(self.location_required),
            "location_missing": bool(self.location_missing),
            "similar_complaints": {
                "count": self.similar_count,
                "top_matches": json.loads(self.similar_matches_json or "[]"),
            },
            "suggested_action": self.suggested_action,
            "staff_response": self.staff_response,
            "resolution_description": self.resolution_description,
            "expected_resolution_date": self.expected_resolution_date,
            "engine": json.loads(self.engine_json or "{}"),
            "status": self.status,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "assigned_at": self.assigned_at.isoformat() if self.assigned_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }


class AuditLogRecord(Base):
    __tablename__ = "audit_logs"

    id = Column(Integer, primary_key=True, index=True)
    complaint_id = Column(Integer, ForeignKey("complaints.id", ondelete="CASCADE"), nullable=False, index=True)
    actor_name = Column(String(120), nullable=False)
    actor_role = Column(String(20), nullable=False)
    action = Column(String(60), nullable=False)  # created | updated | deleted
    field = Column(String(60), nullable=True)
    old_value = Column(Text, nullable=True)
    new_value = Column(Text, nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "complaint_id": self.complaint_id,
            "actor_name": self.actor_name,
            "actor_role": self.actor_role,
            "action": self.action,
            "field": self.field,
            "old_value": self.old_value,
            "new_value": self.new_value,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class NotificationRecord(Base):
    __tablename__ = "notifications"

    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(Integer, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    complaint_id = Column(Integer, ForeignKey("complaints.id", ondelete="CASCADE"), nullable=True)
    title = Column(String(120), nullable=False)
    message = Column(Text, nullable=False)
    is_read = Column(Boolean, default=False, index=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "user_id": self.user_id,
            "complaint_id": self.complaint_id,
            "title": self.title,
            "message": self.message,
            "is_read": bool(self.is_read),
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


def init_db() -> None:
    Base.metadata.create_all(bind=engine)
    # Safe lightweight migration for existing complaints.db
    migrations = {
        "user_id": "INTEGER",
        "submitted_by": "VARCHAR(120) DEFAULT 'Citizen'",
        "location_required": "BOOLEAN DEFAULT 1",
        "location_missing": "BOOLEAN DEFAULT 0",
        "provided_location": "VARCHAR(200)",
        "latitude": "FLOAT",
        "longitude": "FLOAT",
        "selected_category": "VARCHAR(100)",
        "image_filename": "VARCHAR(255)",
        "after_image_filename": "VARCHAR(255)",
        "staff_response": "TEXT",
        "resolution_description": "TEXT",
        "expected_resolution_date": "VARCHAR(30)",
        "assigned_at": "DATETIME",
        "updated_at": "DATETIME",
    }
    with engine.begin() as conn:
        cols = {row[1] for row in conn.execute(text("PRAGMA table_info(complaints)")).fetchall()}
        for col_name, col_type in migrations.items():
            if col_name not in cols:
                conn.execute(text(f"ALTER TABLE complaints ADD COLUMN {col_name} {col_type}"))


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
