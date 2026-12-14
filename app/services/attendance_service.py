from __future__ import annotations

import csv
import io
import json
import time
import uuid
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
from PIL import Image
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import (
    DEFAULT_COOLDOWN_MINUTES,
    DEFAULT_HYBRID_THRESHOLD,
    DEFAULT_LATE_AFTER,
    DEFAULT_MIN_MARGIN,
    DEFAULT_RESNET_THRESHOLD,
    FACES_DIR,
)
from app.ml.detector import (
    DetectedFace,
    FaceDetector,
    LivenessAssessment,
    QualityAssessment,
    assess_face_quality,
    assess_liveness,
    load_rgb_image,
)
from app.ml.embedder import FaceEmbedder
from app.ml.recognizer import EnrolledEmbedding, FaceRecognizer, evaluate_classifiers
from app.models import AttendanceLog, FaceEmbedding, Student, SystemSetting
from app.schemas import (
    AttendanceRecordOut,
    FaceBox,
    LivenessReport,
    MLEvaluationOut,
    ManualAttendanceIn,
    QualityReport,
    RecognizeResponse,
    RecognizedFaceOut,
    SettingsPayload,
    StudentOut,
)


class AttendanceService:
    """Coordinates face detection, embedding, matching, and attendance persistence."""

    def __init__(self) -> None:
        self.detector = FaceDetector()
        self.embedder = FaceEmbedder()
        self.recognizer = FaceRecognizer()

    def default_threshold(self) -> float:
        if self.embedder.backend_type == "dlib_resnet_128d":
            return DEFAULT_RESNET_THRESHOLD
        return DEFAULT_HYBRID_THRESHOLD

    def get_settings(self, db: Session) -> SettingsPayload:
        rows = {row.key: row.value for row in db.scalars(select(SystemSetting)).all()}
        return SettingsPayload(
            recognition_threshold=float(rows.get("recognition_threshold", self.default_threshold())),
            late_after_time=rows.get("late_after_time", DEFAULT_LATE_AFTER),
            cooldown_minutes=int(rows.get("cooldown_minutes", DEFAULT_COOLDOWN_MINUTES)),
            mode=rows.get("mode", "check_in"),  # type: ignore[arg-type]
        )

    def update_settings(self, db: Session, payload: SettingsPayload) -> SettingsPayload:
        updates = {
            "recognition_threshold": str(round(payload.recognition_threshold, 3)),
            "late_after_time": payload.late_after_time,
            "cooldown_minutes": str(payload.cooldown_minutes),
            "mode": payload.mode,
        }
        for key, value in updates.items():
            existing = db.get(SystemSetting, key)
            if existing:
                existing.value = value
            else:
                db.add(SystemSetting(key=key, value=value))
        db.commit()
        return self.get_settings(db)

    def _save_face_crop(self, student_code: str, rgb_image: np.ndarray, face: DetectedFace) -> str:
        student_dir = FACES_DIR / student_code
        student_dir.mkdir(parents=True, exist_ok=True)
        filename = f"{uuid.uuid4().hex[:12]}.jpg"
        dest = student_dir / filename
        crop = rgb_image[face.top : face.bottom, face.left : face.right]
        Image.fromarray(crop).save(dest, format="JPEG", quality=92)
        return str(dest.relative_to(FACES_DIR.parent))

    @staticmethod
    def _to_liveness_report(lv: LivenessAssessment) -> LivenessReport:
        return LivenessReport(
            passed=lv.passed,
            is_live_motion=lv.is_live_motion,
            motion_score=lv.motion_score,
            texture_score=lv.texture_score,
            liveness_score=lv.liveness_score,
            warnings=lv.warnings,
        )

    @staticmethod
    def _to_quality_report(q: QualityAssessment) -> QualityReport:
        return QualityReport(
            passed=q.passed,
            blur_variance=q.blur_variance,
            brightness=q.brightness,
            contrast=q.contrast,
            face_width=q.face_width,
            face_height=q.face_height,
            quality_score=q.quality_score,
            warnings=q.warnings,
        )

    def enroll_student(
        self,
        db: Session,
        student_code: str,
        full_name: str,
        department: str,
        email: str | None,
        images_bytes: list[bytes],
    ) -> tuple[StudentOut, list[QualityReport]]:
        clean_code = student_code.strip().upper()
        if not clean_code or not full_name.strip():
            raise ValueError("Student ID and full name are required.")
        if not images_bytes:
            raise ValueError("At least one face image is required for enrollment.")

        student = db.scalar(select(Student).where(Student.student_code == clean_code))
        if student is None:
            student = Student(
                student_code=clean_code,
                full_name=full_name.strip(),
                department=department.strip() or "Computer Science",
                email=email.strip() if email and email.strip() else None,
            )
            db.add(student)
            db.flush()
        else:
            student.full_name = full_name.strip()
            student.department = department.strip() or student.department
            if email and email.strip():
                student.email = email.strip()

        quality_reports: list[QualityReport] = []
        added_samples = 0

        for raw in images_bytes:
            rgb = load_rgb_image(raw)
            faces = self.detector.detect(rgb)
            if not faces:
                raise ValueError("No face detected in one of the provided images. Ensure clear frontal framing.")
            primary_face = faces[0]
            quality = assess_face_quality(rgb, primary_face)
            quality_reports.append(self._to_quality_report(quality))

            embedding = self.embedder.extract(rgb, primary_face)
            rel_path = self._save_face_crop(clean_code, rgb, primary_face)
            db.add(
                FaceEmbedding(
                    student_id=student.id,
                    backend_type=self.embedder.backend_type,
                    embedding_json=json.dumps(embedding.tolist()),
                    image_path=rel_path,
                    quality_score=quality.quality_score,
                )
            )
            added_samples += 1

        if added_samples == 0:
            raise ValueError("Could not extract any valid face embeddings.")

        db.commit()
        db.refresh(student)
        return self._student_to_out(student), quality_reports

    @staticmethod
    def _student_to_out(student: Student) -> StudentOut:
        samples = student.embeddings or []
        avg_q = round(float(np.mean([s.quality_score for s in samples])), 3) if samples else 0.0
        return StudentOut(
            id=student.id,
            student_code=student.student_code,
            full_name=student.full_name,
            department=student.department,
            email=student.email,
            is_active=student.is_active,
            enrolled_at=student.enrolled_at,
            sample_count=len(samples),
            avg_quality=avg_q,
        )

    def list_students(self, db: Session) -> list[StudentOut]:
        students = db.scalars(select(Student).order_by(Student.enrolled_at.desc())).all()
        return [self._student_to_out(s) for s in students]

    def delete_student(self, db: Session, student_id: int) -> bool:
        student = db.get(Student, student_id)
        if not student:
            return False
        student_dir = FACES_DIR / student.student_code
        if student_dir.exists():
            for child in student_dir.iterdir():
                child.unlink(missing_ok=True)
            student_dir.rmdir()
        db.delete(student)
        db.commit()
        return True

    def _load_gallery(self, db: Session) -> list[EnrolledEmbedding]:
        rows = db.scalars(
            select(FaceEmbedding).where(FaceEmbedding.backend_type == self.embedder.backend_type)
        ).all()
        gallery: list[EnrolledEmbedding] = []
        for row in rows:
            if not row.student or not row.student.is_active:
                continue
            vec = np.asarray(json.loads(row.embedding_json), dtype=np.float32)
            gallery.append(
                EnrolledEmbedding(
                    student_id=row.student.id,
                    student_code=row.student.student_code,
                    full_name=row.student.full_name,
                    department=row.student.department,
                    backend_type=row.backend_type,
                    vector=vec,
                )
            )
        return gallery

    def _determine_status(self, now: datetime, late_after_time: str) -> str:
        try:
            hour, minute = [int(part) for part in late_after_time.split(":")]
            cutoff = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
            return "Late" if now > cutoff else "Present"
        except Exception:
            return "Present"

    def recognize_and_mark(
        self,
        db: Session,
        image_bytes: bytes,
        source: str = "webcam",
        mark_attendance: bool = True,
        liveness_frames_bytes: list[bytes] | None = None,
    ) -> RecognizeResponse:
        start = time.perf_counter()
        settings = self.get_settings(db)
        rgb = load_rgb_image(image_bytes)
        frames = [rgb]
        for extra_bytes in (liveness_frames_bytes or []):
            if extra_bytes:
                frames.append(load_rgb_image(extra_bytes))

        require_motion = source == "webcam"
        frame_h, frame_w = rgb.shape[:2]
        faces = self.detector.detect(rgb)
        gallery = self._load_gallery(db)

        now = datetime.now()
        today = now.date()
        results: list[RecognizedFaceOut] = []
        recognized_count = 0

        for face in faces:
            quality = assess_face_quality(rgb, face)
            liveness = assess_liveness(frames, face, require_motion=require_motion)
            box = FaceBox(
                left=face.left,
                top=face.top,
                right=face.right,
                bottom=face.bottom,
                detection_score=round(face.score, 3),
            )
            q_report = self._to_quality_report(quality)
            l_report = self._to_liveness_report(liveness)

            if not quality.passed:
                results.append(
                    RecognizedFaceOut(
                        box=box,
                        matched=False,
                        full_name="Low Quality Face",
                        attendance_action="skipped_low_quality",
                        quality=q_report,
                        liveness=l_report,
                    )
                )
                continue

            if require_motion and not liveness.passed:
                results.append(
                    RecognizedFaceOut(
                        box=box,
                        matched=False,
                        full_name="Spoof / Static Photo Suspected",
                        attendance_action="spoof_suspected",
                        quality=q_report,
                        liveness=l_report,
                    )
                )
                continue

            vec = self.embedder.extract(rgb, face)
            match = self.recognizer.match(
                query_vector=vec,
                gallery=gallery,
                threshold=settings.recognition_threshold,
                min_margin=DEFAULT_MIN_MARGIN,
            )

            if not match.matched or match.student_id is None:
                results.append(
                    RecognizedFaceOut(
                        box=box,
                        matched=False,
                        full_name="Unknown",
                        similarity=match.similarity,
                        confidence_pct=match.confidence_pct,
                        attendance_action="unknown",
                        quality=q_report,
                        liveness=l_report,
                    )
                )
                continue

            recognized_count += 1
            action = "already_checked_in"
            record_status = "Present"

            if mark_attendance:
                existing = db.scalar(
                    select(AttendanceLog).where(
                        AttendanceLog.student_id == match.student_id,
                        AttendanceLog.attendance_date == today,
                    )
                )
                if existing is None:
                    record_status = self._determine_status(now, settings.late_after_time)
                    log = AttendanceLog(
                        student_id=match.student_id,
                        attendance_date=today,
                        check_in_time=now,
                        status=record_status,
                        confidence=match.confidence_pct,
                        source=source,
                    )
                    db.add(log)
                    db.commit()
                    action = "marked_late" if record_status == "Late" else "marked_present"
                else:
                    record_status = existing.status
                    if settings.mode == "check_out":
                        elapsed = now - existing.check_in_time.replace(tzinfo=None)
                        if elapsed >= timedelta(minutes=settings.cooldown_minutes):
                            existing.check_out_time = now
                            db.commit()
                            action = "checked_out"
                        else:
                            action = "already_checked_in"
                    else:
                        action = "already_checked_in"

            results.append(
                RecognizedFaceOut(
                    box=box,
                    matched=True,
                    student_id=match.student_id,
                    student_code=match.student_code,
                    full_name=match.full_name,
                    department=match.department,
                    similarity=match.similarity,
                    confidence_pct=match.confidence_pct,
                    attendance_action=action,  # type: ignore[arg-type]
                    status=record_status,
                    quality=q_report,
                    liveness=l_report,
                )
            )

        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return RecognizeResponse(
            backend=self.embedder.backend_type,
            threshold=settings.recognition_threshold,
            frame_width=frame_w,
            frame_height=frame_h,
            faces_detected=len(faces),
            faces_recognized=recognized_count,
            processing_ms=elapsed_ms,
            results=results,
        )

    def mark_manual(self, db: Session, payload: ManualAttendanceIn) -> AttendanceRecordOut:
        student = db.get(Student, payload.student_id)
        if not student:
            raise ValueError("Student not found.")
        target_date = payload.attendance_date or date.today()
        now = datetime.now()
        existing = db.scalar(
            select(AttendanceLog).where(
                AttendanceLog.student_id == student.id,
                AttendanceLog.attendance_date == target_date,
            )
        )
        if existing:
            existing.status = payload.status
            existing.notes = payload.notes
            existing.source = "manual"
            log = existing
        else:
            log = AttendanceLog(
                student_id=student.id,
                attendance_date=target_date,
                check_in_time=now,
                status=payload.status,
                confidence=100.0,
                source="manual",
                notes=payload.notes,
            )
            db.add(log)
        db.commit()
        db.refresh(log)
        return AttendanceRecordOut(
            id=log.id,
            student_id=student.id,
            student_code=student.student_code,
            full_name=student.full_name,
            department=student.department,
            attendance_date=log.attendance_date,
            check_in_time=log.check_in_time,
            check_out_time=log.check_out_time,
            status=log.status,
            confidence=log.confidence,
            source=log.source,
            notes=log.notes,
        )

    def list_attendance(
        self,
        db: Session,
        target_date: date | None = None,
        department: str | None = None,
        status: str | None = None,
        search: str | None = None,
    ) -> list[AttendanceRecordOut]:
        stmt = select(AttendanceLog, Student).join(Student, AttendanceLog.student_id == Student.id)
        if target_date:
            stmt = stmt.where(AttendanceLog.attendance_date == target_date)
        if department and department != "All":
            stmt = stmt.where(Student.department == department)
        if status and status != "All":
            stmt = stmt.where(AttendanceLog.status == status)
        if search:
            like = f"%{search.strip()}%"
            stmt = stmt.where((Student.full_name.ilike(like)) | (Student.student_code.ilike(like)))
        stmt = stmt.order_by(AttendanceLog.attendance_date.desc(), AttendanceLog.check_in_time.desc())

        rows = db.execute(stmt).all()
        return [
            AttendanceRecordOut(
                id=log.id,
                student_id=student.id,
                student_code=student.student_code,
                full_name=student.full_name,
                department=student.department,
                attendance_date=log.attendance_date,
                check_in_time=log.check_in_time,
                check_out_time=log.check_out_time,
                status=log.status,
                confidence=log.confidence,
                source=log.source,
                notes=log.notes,
            )
            for log, student in rows
        ]

    def export_attendance_csv(self, db: Session, target_date: date | None = None) -> str:
        records = self.list_attendance(db, target_date=target_date)
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow([
            "Log ID",
            "Student ID",
            "Full Name",
            "Department",
            "Date",
            "Check-In Time",
            "Check-Out Time",
            "Status",
            "Confidence (%)",
            "Source",
            "Notes",
        ])
        for r in records:
            writer.writerow([
                r.id,
                r.student_code,
                r.full_name,
                r.department,
                r.attendance_date.isoformat(),
                r.check_in_time.strftime("%H:%M:%S"),
                r.check_out_time.strftime("%H:%M:%S") if r.check_out_time else "",
                r.status,
                r.confidence,
                r.source,
                r.notes or "",
            ])
        return buf.getvalue()

    def analytics_summary(self, db: Session, target_date: date | None = None) -> dict:
        ref_date = target_date or date.today()
        students = db.scalars(select(Student).where(Student.is_active.is_(True))).all()
        total_students = len(students)

        today_logs = db.scalars(select(AttendanceLog).where(AttendanceLog.attendance_date == ref_date)).all()
        present_count = sum(1 for l in today_logs if l.status == "Present")
        late_count = sum(1 for l in today_logs if l.status == "Late")
        excused_count = sum(1 for l in today_logs if l.status == "Excused")
        checked_in_ids = {l.student_id for l in today_logs if l.status in ("Present", "Late")}
        absent_count = max(0, total_students - len(checked_in_ids) - excused_count)
        attendance_rate = round((len(checked_in_ids) / total_students) * 100.0, 1) if total_students else 0.0

        confidences = [l.confidence for l in today_logs if l.source != "manual" and l.confidence > 0]
        avg_confidence = round(float(np.mean(confidences)), 1) if confidences else 0.0

        dept_totals: dict[str, dict[str, int]] = {}
        for s in students:
            bucket = dept_totals.setdefault(s.department, {"total": 0, "present": 0})
            bucket["total"] += 1
            if s.id in checked_in_ids:
                bucket["present"] += 1

        departments = [
            {
                "department": dept,
                "total": vals["total"],
                "present": vals["present"],
                "rate": round((vals["present"] / vals["total"]) * 100.0, 1) if vals["total"] else 0.0,
            }
            for dept, vals in sorted(dept_totals.items())
        ]

        start_date = ref_date - timedelta(days=6)
        week_logs = db.scalars(
            select(AttendanceLog).where(AttendanceLog.attendance_date >= start_date, AttendanceLog.attendance_date <= ref_date)
        ).all()
        daily_counts: dict[date, int] = {start_date + timedelta(days=i): 0 for i in range(7)}
        for log in week_logs:
            if log.status in ("Present", "Late") and log.attendance_date in daily_counts:
                daily_counts[log.attendance_date] += 1

        trend = [
            {
                "date": d.strftime("%b %d"),
                "count": cnt,
                "rate": round((cnt / total_students) * 100.0, 1) if total_students else 0.0,
            }
            for d, cnt in sorted(daily_counts.items())
        ]

        total_embeddings = len(db.scalars(select(FaceEmbedding)).all())

        return {
            "date": ref_date.isoformat(),
            "total_students": total_students,
            "total_embeddings": total_embeddings,
            "present_count": present_count,
            "late_count": late_count,
            "absent_count": absent_count,
            "attendance_rate": attendance_rate,
            "avg_confidence": avg_confidence,
            "backend": self.embedder.backend_type,
            "departments": departments,
            "trend": trend,
        }

    def evaluate_ml(self, db: Session) -> MLEvaluationOut:
        rows = db.scalars(
            select(FaceEmbedding).where(FaceEmbedding.backend_type == self.embedder.backend_type)
        ).all()
        if not rows:
            return MLEvaluationOut(
                backend=self.embedder.backend_type,
                num_students=0,
                num_samples=0,
                evaluated=False,
                message="No enrolled face embeddings found yet. Enroll at least 2 students with 2+ face photos each.",
            )

        X_list = []
        y_list = []
        for row in rows:
            X_list.append(np.asarray(json.loads(row.embedding_json), dtype=np.float32))
            y_list.append(row.student_id)

        X = np.vstack(X_list)
        y = np.asarray(y_list)
        unique_students = int(len(np.unique(y)))
        metrics = evaluate_classifiers(X, y)
        if not metrics:
            return MLEvaluationOut(
                backend=self.embedder.backend_type,
                num_students=unique_students,
                num_samples=len(y),
                evaluated=False,
                message="Need at least 2 enrolled students with >=2 face samples each to run Stratified K-Fold evaluation.",
            )

        return MLEvaluationOut(
            backend=self.embedder.backend_type,
            num_students=unique_students,
            num_samples=len(y),
            evaluated=True,
            message="Stratified K-Fold cross-validation completed on enrolled face embeddings.",
            classifiers=metrics,
        )
