"""Optional helper script to download official dlib 68-landmark and 128-D ResNet weights.

When downloaded into `models/`, FaceEmbedder automatically upgrades from the built-in
offline Hybrid HOG+LBP descriptor to dlib's 128-D deep metric ResNet embeddings.
"""

from __future__ import annotations

import bz2
import shutil
import urllib.request
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODELS = {
    "shape_predictor_68_face_landmarks.dat": (
        "https://github.com/davisking/dlib-models/raw/master/shape_predictor_68_face_landmarks.dat.bz2"
    ),
    "dlib_face_recognition_resnet_model_v1.dat": (
        "https://github.com/davisking/dlib-models/raw/master/dlib_face_recognition_resnet_model_v1.dat.bz2"
    ),
}


def download_and_extract() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for filename, url in MODELS.items():
        target = MODELS_DIR / filename
        if target.exists():
            print(f"[SKIP] {target.name} already exists.")
            continue
        archive = MODELS_DIR / f"{filename}.bz2"
        print(f"[DOWNLOAD] {url}")
        urllib.request.urlretrieve(url, archive)
        print(f"[EXTRACT] {target.name}")
        with bz2.open(archive, "rb") as src, open(target, "wb") as dst:
            shutil.copyfileobj(src, dst)
        archive.unlink(missing_ok=True)
        print(f"[DONE] Saved {target}")


if __name__ == "__main__":
    download_and_extract()
