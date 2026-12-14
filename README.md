# FacePulse AI — Smart Attendance Management System Using Face Recognition

An end-to-end **AI/ML Smart Attendance Management System** built with **FastAPI**, **dlib**, **scikit-learn**, **SQLAlchemy (SQLite)**, and a **real-time HTML5 Webcam Web Dashboard**.

---

## Key Features

- **Role-Separated Kiosk & Admin Dashboard (`app/auth.py`)**:
  - **Public Attendance Kiosk**: Live webcam-only face scanner (`POST /api/attendance/recognize`) with 3-frame liveness/anti-spoofing verification; photo uploads are completely disabled (`403 Forbidden`) to prevent proxy attendance.
  - **Protected Admin Dashboard**: PBKDF2-HMAC-SHA256 password hashing + signed `HttpOnly` cookie / Bearer token auth guarding **Student Enrollment**, **Attendance Logs & CSV Export**, **Manual Overrides**, **Threshold/Schedule Settings**, and **ML Evaluation**.
  - Default admin login (seeded automatically, override via `ADMIN_USERNAME` / `ADMIN_PASSWORD` env vars): `admin` / `admin123`.
- **Real-Time Face Detection**: Uses `dlib`'s HOG + Linear SVM frontal face detector (`dlib.get_frontal_face_detector`) with multi-face support and bounding-box coordinate projection.
- **Dual-Mode Feature Extraction (`app/ml/embedder.py`)**:
  - **Offline Hybrid Descriptor (Zero external weights required)**: Tan-Triggs illumination normalization (gamma + Difference-of-Gaussians) + **Multi-scale HOG (1,764-D)** + **Spatial Uniform LBP (944-D)** + **Coarse Intensity Grid (256-D)**, L2-normalized to a 2,964-D unit vector.
  - **Deep Metric Upgrade (`dlib_resnet_128d`)**: Automatically switches to `dlib`'s 68-point facial landmark aligner + **128-D ResNet** face recognition model when `.dat` weights are downloaded via `scripts/download_models.py`.
- **Image Quality Gating (`app/ml/detector.py`)**: Checks Laplacian variance (blur), brightness, contrast, and minimum face bounding box size before matching or enrolling.
- **Confidence Calibration & Unknown Rejection (`app/ml/recognizer.py`)**:
  - Vectorized cosine similarity matching against multi-sample student embeddings (`0.7 * max + 0.3 * top-2 mean`).
  - Margin check between top-1 and top-2 identities to reject ambiguous unknown faces.
- **Smart Attendance Logic (`app/services/attendance_service.py`)**:
  - Automatic **Present** vs **Late** classification against configurable cutoff time (`09:15` default).
  - Duplicate daily check-in prevention and optional **Check-In / Check-Out** mode with cooldown.
  - Manual attendance override and **1-click CSV export**.
- **Analytics & ML Benchmark Dashboard**:
  - Daily KPIs, department attendance breakdown, 7-day trend SVG chart, and live **Stratified K-Fold** benchmark comparing **Cosine Nearest-Prototype**, **Linear SVM**, **RBF SVM**, and **Cosine KNN**.

---

## Project Structure

```text
.
├── app/
│   ├── auth.py                 # Admin PBKDF2 auth, HMAC-SHA256 tokens, route guards
│   ├── config.py               # Paths, thresholds, and runtime defaults
│   ├── database.py             # SQLAlchemy engine & session lifecycle
│   ├── main.py                 # FastAPI routes, static assets, Jinja2 UI
│   ├── models.py               # Student, FaceEmbedding, AttendanceLog, SystemSetting
│   ├── schemas.py              # Pydantic request/response schemas
│   ├── ml/
│   │   ├── detector.py         # dlib HOG detector & Laplacian/lighting quality checks
│   │   ├── embedder.py         # Hybrid HOG+LBP descriptor & dlib 128-D ResNet loader
│   │   └── recognizer.py       # Cosine gallery matcher & sklearn classifier evaluation
│   ├── services/
│   │   └── attendance_service.py
│   ├── static/
│   │   ├── app.js              # Webcam getUserMedia, canvas overlay, dashboard logic
│   │   └── styles.css
│   └── templates/
│       └── index.html
├── scripts/
│   ├── download_models.py      # Optional downloader for dlib 68-landmark & ResNet weights
│   ├── evaluate_ml.py          # Offline ML benchmark + confusion matrix generator
│   └── seed_sample_dataset.py  # Seeds 20 sample students, embeddings, and 7-day logs
├── data/
│   └── sample_students.csv     # 20-student sample roster across 5 departments
├── tests/
│   ├── test_api.py             # FastAPI integration tests
│   └── test_ml_pipeline.py     # Unit tests for ML pipeline
└── requirements.txt
```

---

## Quick Start

1. **Install dependencies** (already compatible with Python 3.11–3.14):
   ```bash
   pip install -r requirements.txt
   ```

2. **(Optional) Seed the 20-student sample dataset** (adds 20 students, 80 face embeddings, and 7 days of attendance logs):
   ```bash
   python scripts/seed_sample_dataset.py
   ```

3. **(Optional) Upgrade to 128-D Deep ResNet Face Embeddings**:
   ```bash
   python scripts/download_models.py
   ```
   *(The system works immediately offline even without running this step.)*

3. **Run the web application**:
   ```bash
   uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
   ```
   Open `http://127.0.0.1:8000` in your browser (API docs at `http://127.0.0.1:8000/docs`).

4. **Run automated tests**:
   ```bash
   python -m unittest discover -s tests -v
   ```

5. **Run ML classifier evaluation & confusion matrix generation**:
   ```bash
   python scripts/evaluate_ml.py
   ```
   Outputs `reports/evaluation_metrics.json` and `reports/confusion_matrix.png`.
