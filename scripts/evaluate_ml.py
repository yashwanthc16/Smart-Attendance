"""Evaluate face recognition classifiers and export metrics + confusion matrix plot."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import dlib
import matplotlib
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import SVC
from sqlalchemy import select

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from app.config import REPORTS_DIR  # noqa: E402
from app.database import SessionLocal, init_db  # noqa: E402
from app.ml.detector import DetectedFace  # noqa: E402
from app.ml.embedder import FaceEmbedder  # noqa: E402
from app.ml.recognizer import evaluate_classifiers  # noqa: E402
from app.models import FaceEmbedding, Student  # noqa: E402


def _generate_synthetic_face_benchmark(
    embedder: FaceEmbedder,
    num_identities: int = 8,
    samples_per_id: int = 6,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Generate controlled multi-identity facial-structure crops under varying lighting & noise."""
    rng = np.random.default_rng(42)
    X_list: list[np.ndarray] = []
    y_list: list[int] = []
    names: list[str] = []

    for person_idx in range(num_identities):
        names.append(f"Person_{person_idx + 1}")
        eye_y = int(rng.integers(42, 56))
        eye_dx = int(rng.integers(18, 28))
        eye_r = int(rng.integers(6, 10))
        nose_len = int(rng.integers(18, 28))
        mouth_y = int(rng.integers(86, 102))
        mouth_w = int(rng.integers(16, 26))
        skin_base = int(rng.integers(125, 195))

        for _ in range(samples_per_id):
            img = np.full((128, 128, 3), skin_base, dtype=np.float32)
            # Lighting gradient & jitter
            grad = np.linspace(float(rng.uniform(-25, 25)), float(rng.uniform(-25, 25)), 128, dtype=np.float32)
            img += grad[None, :, None]
            shift_x = int(rng.integers(-3, 4))
            shift_y = int(rng.integers(-3, 4))

            cx = 64 + shift_x
            cy_eye = eye_y + shift_y
            # Eyes
            yy, xx = np.ogrid[:128, :128]
            left_eye = (xx - (cx - eye_dx)) ** 2 + (yy - cy_eye) ** 2 <= eye_r**2
            right_eye = (xx - (cx + eye_dx)) ** 2 + (yy - cy_eye) ** 2 <= eye_r**2
            img[left_eye | right_eye] -= 85.0

            # Nose bridge
            img[cy_eye + 4 : cy_eye + 4 + nose_len, cx - 4 : cx + 4] -= 35.0
            # Mouth
            my = mouth_y + shift_y
            img[my - 3 : my + 3, cx - mouth_w : cx + mouth_w] -= 65.0
            # Sensor noise
            img += rng.normal(0.0, 4.0, size=img.shape).astype(np.float32)
            rgb = np.clip(img, 0, 255).astype(np.uint8)

            face = DetectedFace(left=0, top=0, right=128, bottom=128, score=1.0, rect=dlib.rectangle(0, 0, 128, 128))
            vec = embedder.extract(rgb, face)
            X_list.append(vec)
            y_list.append(person_idx)

    return np.vstack(X_list), np.asarray(y_list), names


def main() -> None:
    init_db()
    embedder = FaceEmbedder()
    db = SessionLocal()
    dataset_source = "enrolled_database"

    try:
        rows = db.scalars(select(FaceEmbedding).where(FaceEmbedding.backend_type == embedder.backend_type)).all()
        students = {s.id: s.full_name for s in db.scalars(select(Student)).all()}
        if len(rows) >= 6:
            X_all = np.vstack([np.asarray(json.loads(r.embedding_json), dtype=np.float32) for r in rows])
            y_all = np.asarray([r.student_id for r in rows])
            unique_ids_all, counts_all = np.unique(y_all, return_counts=True)
            eligible_ids = unique_ids_all[counts_all >= 2]
            if len(eligible_ids) >= 2:
                mask = np.isin(y_all, eligible_ids)
                X = X_all[mask]
                unique_ids, y = np.unique(y_all[mask], return_inverse=True)
                names = [students.get(int(sid), f"ID_{sid}") for sid in unique_ids]
            else:
                dataset_source = "synthetic_benchmark"
                X, y, names = _generate_synthetic_face_benchmark(embedder)
        else:
            dataset_source = "synthetic_benchmark"
            X, y, names = _generate_synthetic_face_benchmark(embedder)
    finally:
        db.close()

    metrics = evaluate_classifiers(X, y)
    print(f"Dataset source: {dataset_source} ({len(names)} identities, {len(y)} samples)")
    print(f"Backend: {embedder.backend_type}")
    for clf_name, vals in metrics.items():
        print(f"  - {clf_name}: {vals}")

    # Generate confusion matrix for Linear SVM
    n_splits = min(5, int(np.min(np.bincount(y))))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    y_pred = np.empty_like(y)
    for train_idx, test_idx in skf.split(X, y):
        clf = SVC(kernel="linear", C=1.0, random_state=42)
        clf.fit(X[train_idx], y[train_idx])
        y_pred[test_idx] = clf.predict(X[test_idx])

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_json = REPORTS_DIR / "evaluation_metrics.json"
    report_json.write_text(
        json.dumps(
            {
                "dataset_source": dataset_source,
                "backend": embedder.backend_type,
                "num_identities": len(names),
                "num_samples": int(len(y)),
                "classifiers": metrics,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    cm = confusion_matrix(y, y_pred)
    fig, ax = plt.subplots(figsize=(7, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=names)
    disp.plot(ax=ax, cmap="Blues", xticks_rotation=35, colorbar=False)
    ax.set_title(f"Face Recognition Confusion Matrix ({embedder.backend_type})")
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)
    print(f"Saved evaluation report to {report_json}")


if __name__ == "__main__":
    main()
