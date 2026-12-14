from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, Field


class StudentOut(BaseModel):
    id: int
    student_code: str
    full_name: str
    department: str
    email: str | None = None
    is_active: bool
    enrolled_at: datetime
    sample_count: int = 0
    avg_quality: float = 0.0

    model_config = {"from_attributes": True}


class QualityReport(BaseModel):
    passed: bool
    blur_variance: float
    brightness: float
    contrast: float
    face_width: int
    face_height: int
    quality_score: float
    warnings: list[str] = Field(default_factory=list)


class LivenessReport(BaseModel):
    passed: bool
    is_live_motion: bool
    motion_score: float
    texture_score: float
    liveness_score: float
    warnings: list[str] = Field(default_factory=list)


class FaceBox(BaseModel):
    left: int
    top: int
    right: int
    bottom: int
    detection_score: float


class RecognizedFaceOut(BaseModel):
    box: FaceBox
    matched: bool
    student_id: int | None = None
    student_code: str | None = None
    full_name: str = "Unknown"
    department: str | None = None
    similarity: float = 0.0
    confidence_pct: float = 0.0
    attendance_action: Literal[
        "marked_present",
        "marked_late",
        "already_checked_in",
        "checked_out",
        "unknown",
        "skipped_low_quality",
        "spoof_suspected",
    ]
    status: str | None = None
    quality: QualityReport
    liveness: LivenessReport | None = None


class RecognizeResponse(BaseModel):
    backend: str
    threshold: float
    frame_width: int
    frame_height: int
    faces_detected: int
    faces_recognized: int
    processing_ms: float
    results: list[RecognizedFaceOut]


class AttendanceRecordOut(BaseModel):
    id: int
    student_id: int
    student_code: str
    full_name: str
    department: str
    attendance_date: date
    check_in_time: datetime
    check_out_time: datetime | None = None
    status: str
    confidence: float
    source: str
    notes: str | None = None


class ManualAttendanceIn(BaseModel):
    student_id: int
    attendance_date: date | None = None
    status: Literal["Present", "Late", "Absent", "Excused"] = "Present"
    notes: str | None = None


class SettingsPayload(BaseModel):
    recognition_threshold: float = Field(ge=0.4, le=0.99)
    late_after_time: str = Field(pattern=r"^\d{2}:\d{2}$")
    cooldown_minutes: int = Field(ge=0, le=720)
    mode: Literal["check_in", "check_out"] = "check_in"


class MLEvaluationOut(BaseModel):
    backend: str
    num_students: int
    num_samples: int
    evaluated: bool
    message: str
    classifiers: dict[str, dict[str, float]] = Field(default_factory=dict)


class AdminLoginIn(BaseModel):
    username: str
    password: str


class AdminAuthOut(BaseModel):
    authenticated: bool
    username: str | None = None
    full_name: str | None = None
    access_token: str | None = None
