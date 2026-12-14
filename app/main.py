from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, Response, UploadFile, status
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session

from app.auth import (
    COOKIE_NAME,
    authenticate_admin,
    create_access_token,
    get_current_admin,
    get_optional_admin,
    seed_default_admin,
)
from app.config import TOKEN_TTL_SECONDS
from app.database import SessionLocal, get_db, init_db
from app.models import AdminUser
from app.schemas import (
    AdminAuthOut,
    AdminLoginIn,
    AttendanceRecordOut,
    MLEvaluationOut,
    ManualAttendanceIn,
    RecognizeResponse,
    SettingsPayload,
    StudentOut,
)
from app.services.attendance_service import AttendanceService

APP_DIR = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=str(APP_DIR / "templates"))
attendance_service = AttendanceService()


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    db = SessionLocal()
    try:
        seed_default_admin(db)
    finally:
        db.close()
    yield


app = FastAPI(
    title="Smart Attendance Management System",
    description="AI/ML Face Recognition Attendance System with Admin Dashboard & Quality Gating",
    version="1.1.0",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory=str(APP_DIR / "static")), name="static")


@app.get("/", response_class=HTMLResponse)
def dashboard(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(request, "index.html", {"backend": attendance_service.embedder.backend_type})


@app.get("/api/health")
def health_check() -> dict[str, str]:
    return {"status": "ok", "backend": attendance_service.embedder.backend_type}


# --- Admin Authentication ---


@app.post("/api/auth/login", response_model=AdminAuthOut)
def admin_login(payload: AdminLoginIn, response: Response, db: Session = Depends(get_db)) -> AdminAuthOut:
    user = authenticate_admin(db, payload.username, payload.password)
    if not user:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid username or password")
    token = create_access_token(user.username, db)
    response.set_cookie(
        key=COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="lax",
        max_age=TOKEN_TTL_SECONDS,
    )
    return AdminAuthOut(
        authenticated=True,
        username=user.username,
        full_name=user.full_name,
        access_token=token,
    )


@app.post("/api/auth/logout", response_model=AdminAuthOut)
def admin_logout(response: Response) -> AdminAuthOut:
    response.delete_cookie(key=COOKIE_NAME)
    return AdminAuthOut(authenticated=False)


@app.get("/api/auth/me", response_model=AdminAuthOut)
def admin_me(admin: AdminUser | None = Depends(get_optional_admin)) -> AdminAuthOut:
    if admin is None:
        return AdminAuthOut(authenticated=False)
    return AdminAuthOut(authenticated=True, username=admin.username, full_name=admin.full_name)


# --- Public Kiosk Attendance Scanner ---


@app.post("/api/attendance/recognize", response_model=RecognizeResponse)
async def recognize_attendance(
    file: UploadFile = File(...),
    liveness_frames: list[UploadFile] = File(default=[]),
    source: str = Form("webcam"),
    mark_attendance: bool = Form(True),
    db: Session = Depends(get_db),
) -> RecognizeResponse:
    if source != "webcam":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only live webcam captures are allowed for marking attendance.",
        )

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Empty webcam frame received")

    extra_frames = [await frame.read() for frame in liveness_frames]
    try:
        return attendance_service.recognize_and_mark(
            db=db,
            image_bytes=image_bytes,
            source="webcam",
            mark_attendance=mark_attendance,
            liveness_frames_bytes=extra_frames,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Failed to process image: {exc}") from exc


# --- Admin-Only Endpoints ---


@app.get("/api/settings", response_model=SettingsPayload)
def get_settings(
    db: Session = Depends(get_db),
    _: AdminUser = Depends(get_current_admin),
) -> SettingsPayload:
    return attendance_service.get_settings(db)


@app.put("/api/settings", response_model=SettingsPayload)
def update_settings(
    payload: SettingsPayload,
    db: Session = Depends(get_db),
    _: AdminUser = Depends(get_current_admin),
) -> SettingsPayload:
    return attendance_service.update_settings(db, payload)


@app.get("/api/students", response_model=list[StudentOut])
def list_students(
    db: Session = Depends(get_db),
    _: AdminUser = Depends(get_current_admin),
) -> list[StudentOut]:
    return attendance_service.list_students(db)


@app.post("/api/students", response_model=dict)
async def enroll_student(
    student_code: str = Form(...),
    full_name: str = Form(...),
    department: str = Form("Computer Science"),
    email: str | None = Form(None),
    files: list[UploadFile] = File(...),
    db: Session = Depends(get_db),
    _: AdminUser = Depends(get_current_admin),
) -> dict:
    images_bytes = [await f.read() for f in files if f.filename]
    try:
        student, quality_reports = attendance_service.enroll_student(
            db=db,
            student_code=student_code,
            full_name=full_name,
            department=department,
            email=email,
            images_bytes=images_bytes,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"student": student.model_dump(), "quality_reports": [q.model_dump() for q in quality_reports]}


@app.delete("/api/students/{student_id}")
def delete_student(
    student_id: int,
    db: Session = Depends(get_db),
    _: AdminUser = Depends(get_current_admin),
) -> dict[str, bool]:
    deleted = attendance_service.delete_student(db, student_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Student not found")
    return {"deleted": True}


@app.get("/api/attendance", response_model=list[AttendanceRecordOut])
def get_attendance(
    target_date: date | None = Query(None),
    department: str | None = Query(None),
    status: str | None = Query(None),
    search: str | None = Query(None),
    db: Session = Depends(get_db),
    _: AdminUser = Depends(get_current_admin),
) -> list[AttendanceRecordOut]:
    return attendance_service.list_attendance(
        db=db,
        target_date=target_date,
        department=department,
        status=status,
        search=search,
    )


@app.post("/api/attendance/manual", response_model=AttendanceRecordOut)
def manual_attendance(
    payload: ManualAttendanceIn,
    db: Session = Depends(get_db),
    _: AdminUser = Depends(get_current_admin),
) -> AttendanceRecordOut:
    try:
        return attendance_service.mark_manual(db, payload)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.get("/api/attendance/export")
def export_attendance(
    target_date: date | None = Query(None),
    db: Session = Depends(get_db),
    _: AdminUser = Depends(get_current_admin),
) -> Response:
    csv_text = attendance_service.export_attendance_csv(db, target_date=target_date)
    filename = f"attendance_{target_date.isoformat() if target_date else 'all'}.csv"
    return Response(
        content=csv_text,
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.get("/api/analytics/summary")
def analytics_summary(
    target_date: date | None = Query(None),
    db: Session = Depends(get_db),
    _: AdminUser = Depends(get_current_admin),
) -> dict:
    return attendance_service.analytics_summary(db, target_date=target_date)


@app.post("/api/ml/evaluate", response_model=MLEvaluationOut)
def evaluate_ml(
    db: Session = Depends(get_db),
    _: AdminUser = Depends(get_current_admin),
) -> MLEvaluationOut:
    return attendance_service.evaluate_ml(db)
