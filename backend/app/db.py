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
    location_required = Column(Boolean, default=True)
    location_missing = Column(Boolean, default=False)
    similar_count = Column(Integer, default=0)
    similar_matches_json = Column(Text, default="[]")
    suggested_action = Column(Text, default="")
    engine_json = Column(Text, default="{}")
    status = Column(String(30), default="New", index=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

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
            "location_required": bool(self.location_required),
            "location_missing": bool(self.location_missing),
            "similar_complaints": {
                "count": self.similar_count,
                "top_matches": json.loads(self.similar_matches_json or "[]"),
            },
            "suggested_action": self.suggested_action,
            "engine": json.loads(self.engine_json or "{}"),
            "status": self.status,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


def init_db() -> None:
    Base.metadata.create_all(bind=engine)
    # Safe lightweight migration for existing complaints.db without user_id/submitted_by
    with engine.begin() as conn:
        cols = {row[1] for row in conn.execute(text("PRAGMA table_info(complaints)")).fetchall()}
        if "user_id" not in cols:
            conn.execute(text("ALTER TABLE complaints ADD COLUMN user_id INTEGER"))
        if "submitted_by" not in cols:
            conn.execute(text("ALTER TABLE complaints ADD COLUMN submitted_by VARCHAR(120) DEFAULT 'Citizen'"))
        if "location_required" not in cols:
            conn.execute(text("ALTER TABLE complaints ADD COLUMN location_required BOOLEAN DEFAULT 1"))
        if "location_missing" not in cols:
            conn.execute(text("ALTER TABLE complaints ADD COLUMN location_missing BOOLEAN DEFAULT 0"))


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
