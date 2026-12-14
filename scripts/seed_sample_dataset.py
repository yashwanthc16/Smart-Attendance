"""Seed a sample dataset of 20 students, face embeddings, and 7-day attendance history."""

from __future__ import annotations

import csv
import json
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import dlib
import numpy as np
from PIL import Image
from sqlalchemy import select

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from app.auth import seed_default_admin  # noqa: E402
from app.config import DATA_DIR, FACES_DIR  # noqa: E402
from app.database import SessionLocal, init_db  # noqa: E402
from app.ml.detector import DetectedFace, assess_face_quality  # noqa: E402
from app.ml.embedder import FaceEmbedder  # noqa: E402
from app.models import AttendanceLog, FaceEmbedding, Student  # noqa: E402

SAMPLE_CSV = DATA_DIR / "sample_students.csv"


def _render_synthetic_face(student_idx: int, sample_idx: int) -> np.ndarray:
    """Create a distinct, deterministic facial-feature image variant for offline seeding."""
    id_rng = np.random.default_rng(5000 + student_idx * 101)
    sample_rng = np.random.default_rng(1000 + student_idx * 37 + sample_idx)

    skin = float(id_rng.uniform(115.0, 205.0))
    img = np.full((128, 128, 3), skin, dtype=np.float32)

    # Unique facial proportions + texture frequency per identity
    eye_y = int(id_rng.integers(38, 56))
    eye_dx = int(id_rng.integers(16, 30))
    eye_r = int(id_rng.integers(5, 10))
    nose_h = int(id_rng.integers(16, 30))
    nose_w = int(id_rng.integers(3, 8))
    mouth_y = int(id_rng.integers(84, 104))
    mouth_w = int(id_rng.integers(12, 28))
    has_glasses = bool(id_rng.integers(0, 2))
    hair_depth = int(id_rng.integers(10, 26))
    skin_texture = id_rng.normal(0.0, 6.0, size=(128, 128, 1)).astype(np.float32)
    img += skin_texture

    # Hair band & sideburns
    img[:hair_depth, :] -= float(id_rng.uniform(45.0, 85.0))

    # Sample-specific lighting & subtle shift
    grad_left = float(-18 + sample_idx * 12)
    grad_right = float(18 - sample_idx * 12)
    img += np.linspace(grad_left, grad_right, 128, dtype=np.float32)[None, :, None]

    yy, xx = np.ogrid[:128, :128]
    shift_x = (sample_idx % 3) - 1
    shift_y = ((sample_idx + 1) % 3) - 1
    cx = 64 + shift_x

    # Eyes
    ey = eye_y + shift_y
    left_eye = (xx - (cx - eye_dx)) ** 2 + (yy - ey) ** 2 <= eye_r**2
    right_eye = (xx - (cx + eye_dx)) ** 2 + (yy - ey) ** 2 <= eye_r**2
    img[left_eye | right_eye] -= 85.0

    # Optional glasses frame
    if has_glasses:
        r_out = eye_r + 5
        r_in = eye_r + 3
        l_frame = ((xx - (cx - eye_dx)) ** 2 + (yy - ey) ** 2 <= r_out**2) & (
            (xx - (cx - eye_dx)) ** 2 + (yy - ey) ** 2 >= r_in**2
        )
        r_frame = ((xx - (cx + eye_dx)) ** 2 + (yy - ey) ** 2 <= r_out**2) & (
            (xx - (cx + eye_dx)) ** 2 + (yy - ey) ** 2 >= r_in**2
        )
        img[l_frame | r_frame] -= 70.0
        img[ey - 1 : ey + 1, cx - eye_dx + r_in : cx + eye_dx - r_in] -= 70.0

    # Eyebrows
    brow_y = ey - eye_r - 5
    img[max(0, brow_y - 2) : brow_y + 1, cx - eye_dx - 7 : cx - eye_dx + 7] -= 55.0
    img[max(0, brow_y - 2) : brow_y + 1, cx + eye_dx - 7 : cx + eye_dx + 7] -= 55.0

    # Nose
    img[ey + 5 : ey + 5 + nose_h, cx - nose_w : cx + nose_w] -= 38.0

    # Mouth
    my = mouth_y + shift_y
    img[my - 3 : my + 3, cx - mouth_w : cx + mouth_w] -= 65.0

    # Jawline contour
    jaw_rx = float(id_rng.uniform(40.0, 52.0))
    jaw = ((xx - cx) / jaw_rx) ** 2 + ((yy - 66) / 54.0) ** 2
    img[(jaw > 0.92) & (jaw < 1.05)] -= 25.0

    img += sample_rng.normal(0.0, 2.5, size=img.shape).astype(np.float32)
    return np.clip(img, 0, 255).astype(np.uint8)


def seed_dataset(samples_per_student: int = 4, history_days: int = 7, refresh_samples: bool = False) -> dict[str, int]:
    if not SAMPLE_CSV.exists():
        raise FileNotFoundError(f"Missing sample roster CSV: {SAMPLE_CSV}")

    init_db()
    embedder = FaceEmbedder()
    db = SessionLocal()
    rng = np.random.default_rng(2026)

    students_added = 0
    embeddings_added = 0
    logs_added = 0

    try:
        seed_default_admin(db)
        with open(SAMPLE_CSV, "r", encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))

        student_records: list[Student] = []
        for idx, row in enumerate(rows):
            code = row["student_code"].strip().upper()
            student = db.scalar(select(Student).where(Student.student_code == code))
            if student is None:
                student = Student(
                    student_code=code,
                    full_name=row["full_name"].strip(),
                    department=row["department"].strip(),
                    email=row["email"].strip(),
                )
                db.add(student)
                db.flush()
                students_added += 1

            student_records.append(student)

            if refresh_samples:
                for emb in list(student.embeddings):
                    db.delete(emb)
                db.flush()
                db.expire(student, ["embeddings"])

            existing_embs = [
                e for e in student.embeddings if e.backend_type == embedder.backend_type
            ]
            if len(existing_embs) < samples_per_student:
                student_dir = FACES_DIR / code
                student_dir.mkdir(parents=True, exist_ok=True)
                for s_idx in range(len(existing_embs), samples_per_student):
                    rgb = _render_synthetic_face(idx, s_idx)
                    face = DetectedFace(
                        left=0,
                        top=0,
                        right=128,
                        bottom=128,
                        score=1.0,
                        rect=dlib.rectangle(0, 0, 128, 128),
                    )
                    quality = assess_face_quality(rgb, face)
                    vec = embedder.extract(rgb, face)

                    img_path = student_dir / f"sample_{s_idx + 1}.jpg"
                    Image.fromarray(rgb).save(img_path, format="JPEG", quality=92)

                    db.add(
                        FaceEmbedding(
                            student_id=student.id,
                            backend_type=embedder.backend_type,
                            embedding_json=json.dumps(vec.tolist()),
                            image_path=str(img_path.relative_to(FACES_DIR.parent)),
                            quality_score=quality.quality_score,
                        )
                    )
                    embeddings_added += 1

        # Seed realistic attendance history for the past `history_days` days
        today = date.today()
        for day_offset in range(history_days):
            target_day = today - timedelta(days=day_offset)
            for student in student_records:
                existing_log = db.scalar(
                    select(AttendanceLog).where(
                        AttendanceLog.student_id == student.id,
                        AttendanceLog.attendance_date == target_day,
                    )
                )
                if existing_log is not None:
                    continue

                roll = float(rng.random())
                if roll < 0.72:
                    status = "Present"
                    minute = int(rng.integers(45, 59))
                    hour = 8
                    conf = round(float(rng.uniform(86.0, 97.5)), 1)
                elif roll < 0.88:
                    status = "Late"
                    hour = 9
                    minute = int(rng.integers(16, 48))
                    conf = round(float(rng.uniform(82.0, 94.0)), 1)
                elif roll < 0.93:
                    status = "Excused"
                    hour = 9
                    minute = 0
                    conf = 100.0
                else:
                    continue  # Absent (no check-in row)

                check_in = datetime(target_day.year, target_day.month, target_day.day, hour, minute, int(rng.integers(0, 59)))
                check_out = check_in + timedelta(hours=7, minutes=int(rng.integers(0, 35))) if status in ("Present", "Late") and day_offset > 0 else None
                db.add(
                    AttendanceLog(
                        student_id=student.id,
                        attendance_date=target_day,
                        check_in_time=check_in,
                        check_out_time=check_out,
                        status=status,
                        confidence=conf,
                        source="manual" if status == "Excused" else "webcam",
                        notes="Seeded sample dataset" if status == "Excused" else None,
                    )
                )
                logs_added += 1

        db.commit()
    finally:
        db.close()

    return {
        "total_students": len(student_records),
        "students_added": students_added,
        "embeddings_added": embeddings_added,
        "logs_added": logs_added,
    }


if __name__ == "__main__":
    refresh = "--refresh" in sys.argv
    summary = seed_dataset(refresh_samples=refresh)
    print(f"Sample dataset ready: {summary}")
