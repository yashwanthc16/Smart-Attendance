from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC


@dataclass(frozen=True)
class EnrolledEmbedding:
    student_id: int
    student_code: str
    full_name: str
    department: str
    backend_type: str
    vector: np.ndarray


@dataclass(frozen=True)
class MatchResult:
    matched: bool
    student_id: int | None
    student_code: str | None
    full_name: str
    department: str | None
    similarity: float
    confidence_pct: float
    margin: float


def similarity_to_confidence(similarity: float, threshold: float) -> float:
    """Convert raw cosine similarity to an intuitive 0-100 confidence score."""
    if similarity <= 0.0:
        return 0.0
    if similarity >= threshold:
        scaled = 75.0 + 25.0 * min(1.0, (similarity - threshold) / max(1.0 - threshold, 1e-4))
    else:
        scaled = 75.0 * max(0.0, similarity / max(threshold, 1e-4))
    return round(float(np.clip(scaled, 0.0, 99.9)), 1)


class FaceRecognizer:
    """Matches query face embeddings against enrolled student embeddings."""

    def match(
        self,
        query_vector: np.ndarray,
        gallery: list[EnrolledEmbedding],
        threshold: float,
        min_margin: float = 0.025,
    ) -> MatchResult:
        if not gallery:
            return MatchResult(False, None, None, "Unknown", None, 0.0, 0.0, 0.0)

        dim = query_vector.shape[0]
        compatible = [item for item in gallery if item.vector.shape[0] == dim]
        if not compatible:
            return MatchResult(False, None, None, "Unknown", None, 0.0, 0.0, 0.0)

        matrix = np.vstack([item.vector for item in compatible])
        sims = matrix @ query_vector

        grouped: dict[int, list[float]] = defaultdict(list)
        meta: dict[int, EnrolledEmbedding] = {}
        for item, sim in zip(compatible, sims):
            grouped[item.student_id].append(float(sim))
            meta[item.student_id] = item

        student_scores: list[tuple[int, float]] = []
        for sid, scores in grouped.items():
            scores_sorted = sorted(scores, reverse=True)
            top_max = scores_sorted[0]
            top_k_mean = float(np.mean(scores_sorted[: min(2, len(scores_sorted))]))
            blended = 0.7 * top_max + 0.3 * top_k_mean
            student_scores.append((sid, blended))

        student_scores.sort(key=lambda pair: pair[1], reverse=True)
        best_sid, best_score = student_scores[0]
        second_score = student_scores[1][1] if len(student_scores) > 1 else -1.0
        margin = best_score - second_score if len(student_scores) > 1 else 1.0

        is_confident = best_score >= threshold and (len(student_scores) == 1 or margin >= min_margin)
        best_meta = meta[best_sid]
        conf_pct = similarity_to_confidence(best_score, threshold)

        if not is_confident:
            return MatchResult(
                matched=False,
                student_id=None,
                student_code=None,
                full_name="Unknown",
                department=None,
                similarity=round(best_score, 4),
                confidence_pct=conf_pct,
                margin=round(margin, 4),
            )

        return MatchResult(
            matched=True,
            student_id=best_meta.student_id,
            student_code=best_meta.student_code,
            full_name=best_meta.full_name,
            department=best_meta.department,
            similarity=round(best_score, 4),
            confidence_pct=conf_pct,
            margin=round(margin, 4),
        )


def evaluate_classifiers(X: np.ndarray, y: np.ndarray) -> dict[str, dict[str, float]]:
    """Benchmark Cosine Nearest-Prototype, Linear SVM, RBF SVM, and Cosine KNN via Stratified K-Fold.

    Automatically filters to identities with at least 2 samples so single-sample enrollments
    do not block cross-validation across the rest of the gallery.
    """
    unique_classes, counts = np.unique(y, return_counts=True)
    eligible = unique_classes[counts >= 2]
    if len(eligible) < 2:
        return {}

    mask = np.isin(y, eligible)
    X = X[mask]
    y = y[mask]
    _, filtered_counts = np.unique(y, return_counts=True)
    n_splits = min(5, int(np.min(filtered_counts)))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    preds_cosine = np.empty_like(y)
    preds_linear_svm = np.empty_like(y)
    preds_rbf_svm = np.empty_like(y)
    preds_knn = np.empty_like(y)

    for train_idx, test_idx in skf.split(X, y):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train = y[train_idx]

        # Cosine nearest-prototype
        prototypes = []
        proto_labels = []
        for cls in np.unique(y_train):
            mean_vec = np.mean(X_train[y_train == cls], axis=0)
            norm = np.linalg.norm(mean_vec)
            prototypes.append(mean_vec / (norm + 1e-10))
            proto_labels.append(cls)
        proto_mat = np.vstack(prototypes)
        sim_scores = X_test @ proto_mat.T
        preds_cosine[test_idx] = np.asarray(proto_labels)[np.argmax(sim_scores, axis=1)]

        # Linear SVM
        svm_lin = SVC(kernel="linear", C=1.0, random_state=42)
        svm_lin.fit(X_train, y_train)
        preds_linear_svm[test_idx] = svm_lin.predict(X_test)

        # RBF SVM
        svm_rbf = SVC(kernel="rbf", C=2.0, gamma="scale", random_state=42)
        svm_rbf.fit(X_train, y_train)
        preds_rbf_svm[test_idx] = svm_rbf.predict(X_test)

        # Cosine KNN
        k = min(3, len(X_train))
        knn = KNeighborsClassifier(n_neighbors=k, metric="cosine")
        knn.fit(X_train, y_train)
        preds_knn[test_idx] = knn.predict(X_test)

    def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
        return {
            "accuracy": round(float(accuracy_score(y_true, y_pred)) * 100.0, 2),
            "precision_macro": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)) * 100.0, 2),
            "recall_macro": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)) * 100.0, 2),
            "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)) * 100.0, 2),
        }

    return {
        "Cosine Nearest-Prototype": _metrics(y, preds_cosine),
        "Linear SVM": _metrics(y, preds_linear_svm),
        "RBF SVM": _metrics(y, preds_rbf_svm),
        "Cosine KNN": _metrics(y, preds_knn),
    }
