from __future__ import annotations

import dlib
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from app.config import RESNET_MODEL_PATH, SHAPE_PREDICTOR_PATH
from app.ml.detector import DetectedFace


def _build_uniform_lbp_lut() -> np.ndarray:
    """Map all 256 8-bit LBP codes to 59 uniform-pattern bin indices."""
    lut = np.full(256, 58, dtype=np.int32)
    uniform_idx = 0
    for code in range(256):
        transitions = 0
        for bit in range(8):
            b1 = (code >> bit) & 1
            b2 = (code >> ((bit + 1) % 8)) & 1
            if b1 != b2:
                transitions += 1
        if transitions <= 2:
            lut[code] = uniform_idx
            uniform_idx += 1
    return lut


_UNIFORM_LBP_LUT = _build_uniform_lbp_lut()


def _l2_normalize(vec: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm < eps:
        return np.zeros_like(vec, dtype=np.float32)
    return (vec / norm).astype(np.float32)


def _tan_triggs_normalize(gray: np.ndarray) -> np.ndarray:
    """Illumination normalization: gamma correction + Difference-of-Gaussians + contrast equalization."""
    img = np.power(np.clip(gray / 255.0, 0.0, 1.0), 0.25)
    dog = gaussian_filter(img, sigma=1.0) - gaussian_filter(img, sigma=2.2)
    tau = 10.0
    alpha = 0.1
    denom = float(np.mean(np.power(np.abs(dog), alpha)) ** (1.0 / alpha)) + 1e-6
    dog = dog / denom
    denom2 = float(np.mean(np.power(np.minimum(tau, np.abs(dog)), alpha)) ** (1.0 / alpha)) + 1e-6
    dog = dog / denom2
    return np.tanh(dog / tau).astype(np.float32)


def _compute_hog(gray_128: np.ndarray, cell_size: int = 16, num_bins: int = 9) -> np.ndarray:
    """Vectorized 128x128 HOG descriptor with 2x2 L2-Hys normalized blocks."""
    gx = np.zeros_like(gray_128, dtype=np.float32)
    gy = np.zeros_like(gray_128, dtype=np.float32)
    gx[:, 1:-1] = gray_128[:, 2:] - gray_128[:, :-2]
    gy[1:-1, :] = gray_128[2:, :] - gray_128[:-2, :]

    mag = np.hypot(gx, gy)
    angle = (np.rad2deg(np.arctan2(gy, gx)) % 180.0).astype(np.float32)
    bin_width = 180.0 / num_bins
    bin_float = angle / bin_width
    bin0 = np.floor(bin_float).astype(np.int32) % num_bins
    bin1 = (bin0 + 1) % num_bins
    frac = bin_float - np.floor(bin_float)

    h, w = gray_128.shape
    cy, cx = h // cell_size, w // cell_size
    hist = np.zeros((cy, cx, num_bins), dtype=np.float32)

    for iy in range(cy):
        y0, y1 = iy * cell_size, (iy + 1) * cell_size
        for ix in range(cx):
            x0, x1 = ix * cell_size, (ix + 1) * cell_size
            m_cell = mag[y0:y1, x0:x1].ravel()
            b0_cell = bin0[y0:y1, x0:x1].ravel()
            b1_cell = bin1[y0:y1, x0:x1].ravel()
            f_cell = frac[y0:y1, x0:x1].ravel()
            np.add.at(hist[iy, ix], b0_cell, m_cell * (1.0 - f_cell))
            np.add.at(hist[iy, ix], b1_cell, m_cell * f_cell)

    blocks = []
    for iy in range(cy - 1):
        for ix in range(cx - 1):
            block = hist[iy : iy + 2, ix : ix + 2].ravel()
            block = _l2_normalize(block)
            block = np.clip(block, 0.0, 0.2)
            blocks.append(_l2_normalize(block))
    return np.concatenate(blocks, axis=0)


def _compute_spatial_lbp(gray_64: np.ndarray, grid_y: int = 4, grid_x: int = 4) -> np.ndarray:
    """Spatial grid of 59-bin uniform LBP histograms on a 64x64 aligned face."""
    center = gray_64[1:-1, 1:-1]
    offsets = [
        (-1, -1), (-1, 0), (-1, 1),
        (0, 1), (1, 1), (1, 0),
        (1, -1), (0, -1),
    ]
    h, w = center.shape
    codes = np.zeros((h, w), dtype=np.int32)
    for bit, (dy, dx) in enumerate(offsets):
        neighbor = gray_64[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
        codes |= ((neighbor >= center).astype(np.int32) << bit)

    mapped = _UNIFORM_LBP_LUT[codes]
    cell_h = h // grid_y
    cell_w = w // grid_x
    histograms = []
    for iy in range(grid_y):
        for ix in range(grid_x):
            patch = mapped[iy * cell_h : (iy + 1) * cell_h, ix * cell_w : (ix + 1) * cell_w]
            hist = np.bincount(patch.ravel(), minlength=59).astype(np.float32)
            histograms.append(_l2_normalize(hist))
    return np.concatenate(histograms, axis=0)


class FaceEmbedder:
    """Extracts discriminative L2-normalized embeddings for detected faces.

    Automatically activates dlib's 128-D ResNet deep metric model when the `.dat` weights
    are present under `models/`, and otherwise runs a fast built-in illumination-normalized
    Hybrid HOG + Uniform LBP + Spatial Intensity descriptor.
    """

    def __init__(self) -> None:
        self.backend_type = "hybrid_hog_lbp"
        self._shape_predictor = None
        self._resnet_model = None

        if SHAPE_PREDICTOR_PATH.exists() and RESNET_MODEL_PATH.exists():
            self._shape_predictor = dlib.shape_predictor(str(SHAPE_PREDICTOR_PATH))
            self._resnet_model = dlib.face_recognition_model_v1(str(RESNET_MODEL_PATH))
            self.backend_type = "dlib_resnet_128d"

    def extract(self, rgb_image: np.ndarray, face: DetectedFace) -> np.ndarray:
        """Compute L2-normalized feature embedding for one detected face."""
        if self.backend_type == "dlib_resnet_128d" and self._shape_predictor and self._resnet_model:
            shape = self._shape_predictor(rgb_image, face.rect)
            chip = dlib.get_face_chip(rgb_image, shape, size=150)
            descriptor = np.asarray(self._resnet_model.compute_face_descriptor(chip), dtype=np.float32)
            return _l2_normalize(descriptor)

        return self._extract_hybrid(rgb_image, face)

    def _extract_hybrid(self, rgb_image: np.ndarray, face: DetectedFace) -> np.ndarray:
        h, w = rgb_image.shape[:2]
        fw = face.right - face.left
        fh = face.bottom - face.top
        pad_x = int(fw * 0.05)
        pad_y = int(fh * 0.05)

        x0 = max(0, face.left - pad_x)
        y0 = max(0, face.top - pad_y)
        x1 = min(w, face.right + pad_x)
        y1 = min(h, face.bottom + pad_y)

        crop = Image.fromarray(rgb_image[y0:y1, x0:x1])
        gray_128 = np.asarray(crop.convert("L").resize((128, 128), Image.Resampling.BILINEAR), dtype=np.float32)
        gray_64 = np.asarray(crop.convert("L").resize((64, 64), Image.Resampling.BILINEAR), dtype=np.float32)
        gray_16 = np.asarray(crop.convert("L").resize((16, 16), Image.Resampling.BILINEAR), dtype=np.float32)

        norm_128 = _tan_triggs_normalize(gray_128)
        norm_64 = _tan_triggs_normalize(gray_64)

        hog_feat = _l2_normalize(_compute_hog(norm_128, cell_size=16, num_bins=9))
        lbp_feat = _l2_normalize(_compute_spatial_lbp(norm_64, grid_y=4, grid_x=4))
        intensity_feat = _l2_normalize(gray_16.ravel() - float(np.mean(gray_16)))

        combined = np.concatenate([hog_feat * 1.0, lbp_feat * 1.0, intensity_feat * 0.3], axis=0)
        return _l2_normalize(combined)
