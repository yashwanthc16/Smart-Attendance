from __future__ import annotations

import io
import unittest

import dlib
import numpy as np
from PIL import Image

from app.ml.detector import DetectedFace, FaceDetector, assess_face_quality, assess_liveness, load_rgb_image
from app.ml.embedder import FaceEmbedder
from app.ml.recognizer import EnrolledEmbedding, FaceRecognizer, evaluate_classifiers


def _make_synthetic_face_crop(seed: int = 1, brightness_shift: float = 0.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((128, 128, 3), 160.0 + brightness_shift, dtype=np.float32)
    yy, xx = np.ogrid[:128, :128]
    eye_y = 46 + int(seed % 5)
    eye_dx = 22 + int(seed % 4)
    left_eye = (xx - (64 - eye_dx)) ** 2 + (yy - eye_y) ** 2 <= 8**2
    right_eye = (xx - (64 + eye_dx)) ** 2 + (yy - eye_y) ** 2 <= 8**2
    img[left_eye | right_eye] -= 80.0
    img[54:78, 60:68] -= 35.0
    img[90:96, 46:82] -= 60.0
    img += rng.normal(0.0, 2.5, size=img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


class TestMLPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.embedder = FaceEmbedder()
        self.recognizer = FaceRecognizer()
        self.detector = FaceDetector()

    def test_load_rgb_image_and_detector_runs(self) -> None:
        arr = _make_synthetic_face_crop(seed=3)
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="JPEG")
        rgb = load_rgb_image(buf.getvalue())
        self.assertEqual(rgb.shape, (128, 128, 3))
        faces = self.detector.detect(rgb)
        self.assertIsInstance(faces, list)

    def test_quality_assessment_flags_dark_or_small_faces(self) -> None:
        dark = np.full((128, 128, 3), 10, dtype=np.uint8)
        face = DetectedFace(left=10, top=10, right=40, bottom=40, score=0.5, rect=dlib.rectangle(10, 10, 40, 40))
        q = assess_face_quality(dark, face)
        self.assertFalse(q.passed)
        self.assertTrue(len(q.warnings) >= 2)

        sharp_face_img = _make_synthetic_face_crop(seed=7)
        good_face = DetectedFace(left=0, top=0, right=128, bottom=128, score=1.0, rect=dlib.rectangle(0, 0, 128, 128))
        q_good = assess_face_quality(sharp_face_img, good_face)
        self.assertTrue(q_good.passed)
        self.assertGreater(q_good.quality_score, 0.3)

    def test_embedder_illumination_invariance_and_matching(self) -> None:
        face_rect = DetectedFace(left=0, top=0, right=128, bottom=128, score=1.0, rect=dlib.rectangle(0, 0, 128, 128))
        p1_normal = self.embedder.extract(_make_synthetic_face_crop(seed=10, brightness_shift=0.0), face_rect)
        p1_dark = self.embedder.extract(_make_synthetic_face_crop(seed=10, brightness_shift=-35.0), face_rect)
        p2_other = self.embedder.extract(_make_synthetic_face_crop(seed=99, brightness_shift=0.0), face_rect)

        self.assertAlmostEqual(float(np.linalg.norm(p1_normal)), 1.0, places=4)
        same_sim = float(np.dot(p1_normal, p1_dark))
        diff_sim = float(np.dot(p1_normal, p2_other))
        self.assertGreater(same_sim, diff_sim)

        gallery = [
            EnrolledEmbedding(1, "CS01", "Alice", "CS", self.embedder.backend_type, p1_normal),
            EnrolledEmbedding(2, "CS02", "Bob", "CS", self.embedder.backend_type, p2_other),
        ]
        match = self.recognizer.match(p1_dark, gallery, threshold=0.75, min_margin=0.01)
        self.assertTrue(match.matched)
        self.assertEqual(match.student_id, 1)

        # Orthogonal unknown vector should be rejected
        unknown_vec = np.zeros_like(p1_normal)
        unknown_vec[0] = 1.0
        reject = self.recognizer.match(unknown_vec, gallery, threshold=0.75, min_margin=0.02)
        self.assertFalse(reject.matched)
        self.assertEqual(reject.full_name, "Unknown")

    def test_evaluate_classifiers_returns_metrics(self) -> None:
        rng = np.random.default_rng(12)
        X = []
        y = []
        for cls in range(3):
            center = rng.normal(size=64)
            center /= np.linalg.norm(center)
            for _ in range(4):
                sample = center + rng.normal(scale=0.08, size=64)
                sample /= np.linalg.norm(sample)
                X.append(sample.astype(np.float32))
                y.append(cls)
        metrics = evaluate_classifiers(np.vstack(X), np.asarray(y))
        self.assertIn("Linear SVM", metrics)
        self.assertGreaterEqual(metrics["Linear SVM"]["accuracy"], 90.0)

    def test_liveness_rejects_static_and_accepts_natural_motion(self) -> None:
        face = DetectedFace(left=0, top=0, right=128, bottom=128, score=1.0, rect=dlib.rectangle(0, 0, 128, 128))
        f1 = _make_synthetic_face_crop(seed=5, brightness_shift=0.0)
        f2_static = f1.copy()
        static_res = assess_liveness([f1, f2_static], face, require_motion=True)
        self.assertFalse(static_res.passed)
        self.assertFalse(static_res.is_live_motion)

        f2_live = _make_synthetic_face_crop(seed=5, brightness_shift=3.5)
        live_res = assess_liveness([f1, f2_live], face, require_motion=True)
        self.assertTrue(live_res.passed)
        self.assertTrue(live_res.is_live_motion)


if __name__ == "__main__":
    unittest.main()
