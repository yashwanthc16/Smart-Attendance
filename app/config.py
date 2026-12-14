from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
FACES_DIR = DATA_DIR / "faces"
SNAPSHOTS_DIR = DATA_DIR / "snapshots"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

for directory in (DATA_DIR, FACES_DIR, SNAPSHOTS_DIR, MODELS_DIR, REPORTS_DIR):
    directory.mkdir(parents=True, exist_ok=True)

DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{(DATA_DIR / 'attendance.db').as_posix()}")

SHAPE_PREDICTOR_PATH = MODELS_DIR / "shape_predictor_68_face_landmarks.dat"
RESNET_MODEL_PATH = MODELS_DIR / "dlib_face_recognition_resnet_model_v1.dat"

DEFAULT_HYBRID_THRESHOLD = float(os.getenv("HYBRID_THRESHOLD", "0.78"))
DEFAULT_RESNET_THRESHOLD = float(os.getenv("RESNET_THRESHOLD", "0.88"))
DEFAULT_MIN_MARGIN = float(os.getenv("MIN_IDENTITY_MARGIN", "0.025"))
DEFAULT_LATE_AFTER = os.getenv("LATE_AFTER_TIME", "09:15")
DEFAULT_COOLDOWN_MINUTES = int(os.getenv("CHECKIN_COOLDOWN_MINUTES", "5"))
MIN_BLUR_VARIANCE = float(os.getenv("MIN_BLUR_VARIANCE", "35.0"))
MIN_FACE_SIZE_PX = int(os.getenv("MIN_FACE_SIZE_PX", "48"))

ADMIN_USERNAME = os.getenv("ADMIN_USERNAME", "admin")
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "admin123")
AUTH_SECRET_KEY = os.getenv("AUTH_SECRET_KEY", "")
TOKEN_TTL_SECONDS = int(os.getenv("TOKEN_TTL_SECONDS", "43200"))
