from __future__ import annotations

import io
import shutil
import tempfile
import unittest
from pathlib import Path

import dlib
import numpy as np
from fastapi import HTTPException, Response
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.auth import decode_access_token, get_current_admin, get_optional_admin, seed_default_admin
from app.config import ADMIN_PASSWORD, ADMIN_USERNAME, FACES_DIR
from app.database import Base
from app.main import (
    admin_login,
    admin_logout,
    admin_me,
    analytics_summary,
    app,
    attendance_service,
    delete_student,
    enroll_student,
    evaluate_ml,
    export_attendance,
    get_attendance,
    get_settings,
    health_check,
    list_students,
    manual_attendance,
    recognize_attendance,
    update_settings,
)
from app.ml.detector import DetectedFace
from app.schemas import AdminLoginIn, ManualAttendanceIn, SettingsPayload


def _make_face_bytes(seed: int, brightness_shift: float = 0.0) -> bytes:
    rng = np.random.default_rng(seed)
    img = np.full((128, 128, 3), 165.0 + brightness_shift, dtype=np.float32)
    yy, xx = np.ogrid[:128, :128]
    eye_y = 44 + (seed % 7) * 2
    eye_dx = 20 + (seed % 5) * 2
    left_eye = (xx - (64 - eye_dx)) ** 2 + (yy - eye_y) ** 2 <= 8**2
    right_eye = (xx - (64 + eye_dx)) ** 2 + (yy - eye_y) ** 2 <= 8**2
    img[left_eye | right_eye] -= 85.0
    img[56:82, 58:70] -= 40.0
    img[92:98, 44:84] -= 65.0
    img += rng.normal(0.0, 2.0, size=img.shape)
    buf = io.BytesIO()
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(buf, format="JPEG")
    return buf.getvalue()


def _run_coro(coro):
    """Drive a coroutine without creating an asyncio event loop socketpair."""
    try:
        while True:
            coro.send(None)
    except StopIteration as stop:
        return stop.value


class _MemoryUploadFile:
    """Lightweight async UploadFile stand-in that avoids socketpair event-loop setup in sandboxed tests."""

    def __init__(self, filename: str, data: bytes) -> None:
        self.filename = filename
        self._data = data

    async def read(self) -> bytes:
        return self._data


def _upload_file(filename: str, data: bytes) -> _MemoryUploadFile:
    return _MemoryUploadFile(filename=filename, data=data)


class TestAttendanceAPI(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.mkdtemp()
        self.db_path = Path(self.tmp_dir) / "test_attendance.db"
        self.test_engine = create_engine(
            f"sqlite:///{self.db_path.as_posix()}",
            connect_args={"check_same_thread": False},
        )
        Base.metadata.create_all(bind=self.test_engine)
        TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=self.test_engine)
        self.db = TestingSessionLocal()
        self.admin = seed_default_admin(self.db)

        self._orig_detect = attendance_service.detector.detect
        attendance_service.detector.detect = lambda rgb: [
            DetectedFace(
                left=0,
                top=0,
                right=rgb.shape[1],
                bottom=rgb.shape[0],
                score=1.0,
                rect=dlib.rectangle(0, 0, rgb.shape[1], rgb.shape[0]),
            )
        ]

    def tearDown(self) -> None:
        attendance_service.detector.detect = self._orig_detect
        self.db.close()
        self.test_engine.dispose()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)
        for code in ("TEST01", "TEST02"):
            folder = FACES_DIR / code
            if folder.exists():
                shutil.rmtree(folder, ignore_errors=True)

    def test_routes_registered(self) -> None:
        paths = {route.path for route in app.routes}
        for expected in (
            "/",
            "/api/health",
            "/api/auth/login",
            "/api/auth/logout",
            "/api/auth/me",
            "/api/students",
            "/api/attendance/recognize",
            "/api/attendance",
            "/api/attendance/export",
            "/api/analytics/summary",
            "/api/ml/evaluate",
        ):
            self.assertIn(expected, paths)

    def test_admin_auth_flow_and_guard(self) -> None:
        # Unauthenticated guard raises 401
        with self.assertRaises(HTTPException) as ctx:
            get_current_admin(admin=None)
        self.assertEqual(ctx.exception.status_code, 401)

        # Wrong password rejected
        with self.assertRaises(HTTPException) as bad_ctx:
            admin_login(AdminLoginIn(username=ADMIN_USERNAME, password="wrong-password"), Response(), self.db)
        self.assertEqual(bad_ctx.exception.status_code, 401)

        # Valid login returns signed token and sets cookie
        resp = Response()
        auth_out = admin_login(AdminLoginIn(username=ADMIN_USERNAME, password=ADMIN_PASSWORD), resp, self.db)
        self.assertTrue(auth_out.authenticated)
        self.assertIsNotNone(auth_out.access_token)
        self.assertEqual(decode_access_token(auth_out.access_token, self.db), ADMIN_USERNAME)

        resolved = get_optional_admin(authorization=f"Bearer {auth_out.access_token}", admin_token=None, db=self.db)
        self.assertIsNotNone(resolved)
        self.assertEqual(admin_me(admin=resolved).username, ADMIN_USERNAME)

        logged_out = admin_logout(Response())
        self.assertFalse(logged_out.authenticated)

    def test_end_to_end_enroll_recognize_duplicate_and_export(self) -> None:
        health = health_check()
        self.assertEqual(health["status"], "ok")

        # Admin enrolls two students with 2 samples each
        img_a1 = _make_face_bytes(11)
        img_a2 = _make_face_bytes(11)
        resp_a = _run_coro(
            enroll_student(
                student_code="TEST01",
                full_name="Aarav Sharma",
                department="AI & ML",
                email="aarav@test.edu",
                files=[_upload_file("a1.jpg", img_a1), _upload_file("a2.jpg", img_a2)],
                db=self.db,
                _=self.admin,
            )
        )
        self.assertEqual(resp_a["student"]["sample_count"], 2)
        student_a_id = resp_a["student"]["id"]

        img_b1 = _make_face_bytes(77)
        img_b2 = _make_face_bytes(77)
        resp_b = _run_coro(
            enroll_student(
                student_code="TEST02",
                full_name="Priya Nair",
                department="Data Science",
                email=None,
                files=[_upload_file("b1.jpg", img_b1), _upload_file("b2.jpg", img_b2)],
                db=self.db,
                _=self.admin,
            )
        )
        self.assertEqual(resp_b["student"]["sample_count"], 2)
        student_b_id = resp_b["student"]["id"]

        enrolled = list_students(db=self.db, _=self.admin)
        self.assertEqual(len(enrolled), 2)

        # Photo upload is blocked for attendance marking (live webcam only)
        with self.assertRaises(HTTPException) as upload_err:
            _run_coro(
                recognize_attendance(
                    file=_upload_file("stolen.jpg", img_a1),
                    liveness_frames=[],
                    source="upload",
                    mark_attendance=True,
                    db=self.db,
                )
            )
        self.assertEqual(upload_err.exception.status_code, 403)

        # Static webcam frames fail liveness check (spoof_suspected)
        spoof_scan = _run_coro(
            recognize_attendance(
                file=_upload_file("static.jpg", img_a1),
                liveness_frames=[_upload_file("static2.jpg", img_a1)],
                source="webcam",
                mark_attendance=True,
                db=self.db,
            )
        )
        self.assertEqual(spoof_scan.faces_recognized, 0)
        self.assertEqual(spoof_scan.results[0].attendance_action, "spoof_suspected")

        # Live multi-frame webcam scan marks attendance
        img_a_live = _make_face_bytes(11, brightness_shift=3.5)
        scan1 = _run_coro(
            recognize_attendance(
                file=_upload_file("cam1.jpg", img_a1),
                liveness_frames=[_upload_file("cam2.jpg", img_a_live)],
                source="webcam",
                mark_attendance=True,
                db=self.db,
            )
        )
        self.assertEqual(scan1.faces_recognized, 1)
        self.assertEqual(scan1.results[0].student_code, "TEST01")
        self.assertIn(scan1.results[0].attendance_action, ("marked_present", "marked_late"))

        # Second live webcam scan same day prevents duplicate check-in
        scan2 = _run_coro(
            recognize_attendance(
                file=_upload_file("cam3.jpg", img_a2),
                liveness_frames=[_upload_file("cam4.jpg", img_a_live)],
                source="webcam",
                mark_attendance=True,
                db=self.db,
            )
        )
        self.assertEqual(scan2.results[0].attendance_action, "already_checked_in")

        # Admin manual attendance override for Student B
        manual_rec = manual_attendance(
            payload=ManualAttendanceIn(student_id=student_b_id, status="Excused", notes="Medical leave"),
            db=self.db,
            _=self.admin,
        )
        self.assertEqual(manual_rec.status, "Excused")

        # Admin attendance filtering + CSV export
        records = get_attendance(
            target_date=None,
            department="AI & ML",
            status=None,
            search="Aarav",
            db=self.db,
            _=self.admin,
        )
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].student_code, "TEST01")

        csv_resp = export_attendance(target_date=None, db=self.db, _=self.admin)
        csv_body = csv_resp.body.decode("utf-8")
        self.assertIn("TEST01", csv_body)
        self.assertIn("TEST02", csv_body)

        # Admin settings update
        updated = update_settings(
            payload=SettingsPayload(
                recognition_threshold=0.80,
                late_after_time="09:30",
                cooldown_minutes=10,
                mode="check_out",
            ),
            db=self.db,
            _=self.admin,
        )
        self.assertEqual(updated.mode, "check_out")
        self.assertAlmostEqual(get_settings(db=self.db, _=self.admin).recognition_threshold, 0.80)

        # Admin analytics summary & ML cross-validation
        analytics = analytics_summary(target_date=None, db=self.db, _=self.admin)
        self.assertEqual(analytics["total_students"], 2)
        self.assertEqual(analytics["attendance_rate"], 50.0)

        eval_resp = evaluate_ml(db=self.db, _=self.admin)
        self.assertTrue(eval_resp.evaluated)
        self.assertIn("Linear SVM", eval_resp.classifiers)

        # Admin deletes student cleanup
        del_res = delete_student(student_id=student_a_id, db=self.db, _=self.admin)
        self.assertTrue(del_res["deleted"])
        self.assertEqual(len(list_students(db=self.db, _=self.admin)), 1)


if __name__ == "__main__":
    unittest.main()
