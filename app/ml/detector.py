from __future__ import annotations

import io
from dataclasses import dataclass

import dlib
import numpy as np
from PIL import Image, ImageOps
from scipy.ndimage import laplace

from app.config import MIN_BLUR_VARIANCE, MIN_FACE_SIZE_PX


@dataclass(frozen=True)
class DetectedFace:
    left: int
    top: int
    right: int
    bottom: int
    score: float
    rect: dlib.rectangle


@dataclass(frozen=True)
class QualityAssessment:
    passed: bool
    blur_variance: float
    brightness: float
    contrast: float
    face_width: int
    face_height: int
    quality_score: float
    warnings: list[str]


@dataclass(frozen=True)
class LivenessAssessment:
    passed: bool
    is_live_motion: bool
    motion_score: float
    texture_score: float
    liveness_score: float
    warnings: list[str]


def load_rgb_image(image_bytes: bytes, max_dim: int = 960) -> np.ndarray:
    """Decode raw image bytes into an orientation-corrected RGB uint8 numpy array."""
    with Image.open(io.BytesIO(image_bytes)) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        w, h = img.size
        if max(w, h) > max_dim:
            scale = max_dim / float(max(w, h))
            img = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.BILINEAR)
        return np.asarray(img, dtype=np.uint8)


class FaceDetector:
    """Wrapper around dlib's HOG+Linear SVM frontal face detector."""

    def __init__(self, upsample_times: int = 1, adjust_threshold: float = -0.15) -> None:
        self._detector = dlib.get_frontal_face_detector()
        self.upsample_times = upsample_times
        self.adjust_threshold = adjust_threshold

    def detect(self, rgb_image: np.ndarray) -> list[DetectedFace]:
        """Detect faces in an RGB image, sorted largest-first."""
        h, w = rgb_image.shape[:2]
        rects, scores, _ = self._detector.run(rgb_image, self.upsample_times, self.adjust_threshold)
        faces: list[DetectedFace] = []
        for rect, score in zip(rects, scores):
            left = max(0, int(rect.left()))
            top = max(0, int(rect.top()))
            right = min(w, int(rect.right()))
            bottom = min(h, int(rect.bottom()))
            if right <= left or bottom <= top:
                continue
            faces.append(
                DetectedFace(
                    left=left,
                    top=top,
                    right=right,
                    bottom=bottom,
                    score=float(score),
                    rect=dlib.rectangle(left, top, right, bottom),
                )
            )
        faces.sort(key=lambda f: (f.right - f.left) * (f.bottom - f.top), reverse=True)
        return faces


def assess_face_quality(rgb_image: np.ndarray, face: DetectedFace) -> QualityAssessment:
    """Evaluate sharpness (Laplacian variance), lighting, contrast, and face resolution."""
    crop = rgb_image[face.top : face.bottom, face.left : face.right]
    face_h, face_w = crop.shape[:2]
    gray = np.dot(crop[..., :3].astype(np.float32), np.array([0.299, 0.587, 0.114], dtype=np.float32))

    blur_var = float(np.var(laplace(gray))) if gray.size > 0 else 0.0
    brightness = float(np.mean(gray)) if gray.size > 0 else 0.0
    contrast = float(np.std(gray)) if gray.size > 0 else 0.0

    warnings: list[str] = []
    if min(face_w, face_h) < MIN_FACE_SIZE_PX:
        warnings.append(f"Face too small ({face_w}x{face_h}px); move closer to camera")
    if blur_var < MIN_BLUR_VARIANCE:
        warnings.append("Image appears blurry; hold still")
    if brightness < 45.0:
        warnings.append("Frame is too dark; improve lighting")
    elif brightness > 225.0:
        warnings.append("Frame is overexposed; reduce glare")
    if contrast < 18.0:
        warnings.append("Low facial contrast")

    sharpness_score = min(1.0, blur_var / max(MIN_BLUR_VARIANCE * 3.0, 1.0))
    size_score = min(1.0, min(face_w, face_h) / 140.0)
    light_score = max(0.0, 1.0 - abs(brightness - 130.0) / 120.0)
    contrast_score = min(1.0, contrast / 50.0)
    quality_score = float(np.clip(0.4 * sharpness_score + 0.25 * size_score + 0.2 * light_score + 0.15 * contrast_score, 0.0, 1.0))

    passed = min(face_w, face_h) >= MIN_FACE_SIZE_PX and blur_var >= MIN_BLUR_VARIANCE * 0.5 and 25.0 <= brightness <= 240.0
    return QualityAssessment(
        passed=passed,
        blur_variance=round(blur_var, 2),
        brightness=round(brightness, 2),
        contrast=round(contrast, 2),
        face_width=face_w,
        face_height=face_h,
        quality_score=round(quality_score, 3),
        warnings=warnings,
    )


def assess_liveness(
    frames: list[np.ndarray],
    face: DetectedFace,
    require_motion: bool = True,
) -> LivenessAssessment:
    """Anti-spoofing check combining skin micro-texture analysis and multi-frame live motion.

    Rejects static photo uploads, frozen frames, and flat/over-glared screen spoofs.
    """
    primary = frames[0]
    crop = primary[face.top : face.bottom, face.left : face.right]
    gray = np.dot(crop[..., :3].astype(np.float32), np.array([0.299, 0.587, 0.114], dtype=np.float32))

    # High-frequency micro-texture & specular glare check
    lap_energy = float(np.mean(np.abs(laplace(gray)))) if gray.size > 0 else 0.0
    glare_ratio = float(np.mean(gray > 246.0)) if gray.size > 0 else 0.0
    texture_score = float(np.clip((lap_energy / 8.0) * (1.0 - min(1.0, glare_ratio * 4.0)), 0.0, 1.0))

    warnings: list[str] = []
    if glare_ratio > 0.12:
        warnings.append("Excessive screen glare detected in face region")
    if lap_energy < 1.2:
        warnings.append("Flat surface texture suspected (possible printed/screen photo)")

    motion_score = 0.0
    is_live_motion = True
    if require_motion:
        if len(frames) < 2:
            is_live_motion = False
            warnings.append("Multi-frame liveness sequence missing")
        else:
            diffs: list[float] = []
            prev_crop = gray
            for next_frame in frames[1:]:
                fh, fw = next_frame.shape[:2]
                if face.bottom <= fh and face.right <= fw:
                    next_crop_rgb = next_frame[face.top : face.bottom, face.left : face.right]
                    next_gray = np.dot(
                        next_crop_rgb[..., :3].astype(np.float32),
                        np.array([0.299, 0.587, 0.114], dtype=np.float32),
                    )
                    if next_gray.shape == prev_crop.shape:
                        diffs.append(float(np.mean(np.abs(next_gray - prev_crop))))
                        prev_crop = next_gray
            motion_score = float(np.mean(diffs)) if diffs else 0.0
            if motion_score < 0.75:
                is_live_motion = False
                warnings.append("Static image detected (no natural live face movement)")
            elif motion_score > 45.0:
                is_live_motion = False
                warnings.append("Excessive frame jump detected; hold steady in front of camera")

    motion_norm = float(np.clip(motion_score / 6.0, 0.0, 1.0)) if require_motion else 1.0
    liveness_score = round(0.55 * motion_norm + 0.45 * texture_score, 3)
    passed = is_live_motion and glare_ratio <= 0.18 and lap_energy >= 1.0

    return LivenessAssessment(
        passed=passed,
        is_live_motion=is_live_motion,
        motion_score=round(motion_score, 3),
        texture_score=round(texture_score, 3),
        liveness_score=liveness_score,
        warnings=warnings,
    )
