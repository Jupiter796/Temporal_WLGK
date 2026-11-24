from __future__ import annotations

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC


def coerce_labels(labels: np.ndarray) -> np.ndarray:
    """Preserve integer class IDs and encode text labels as integers."""
    if labels.dtype.kind in "biu":
        return labels.astype(np.int64)
    if labels.dtype.kind == "f" and not np.isfinite(labels).all():
        raise ValueError("Class labels must be finite")
    if labels.dtype.kind in "US":
        try:
            return labels.astype(np.int64)
        except ValueError:
            pass
    return LabelEncoder().fit_transform(labels)


def stratified_folds(labels: np.ndarray, n_splits: int, seed: int):
    """Build common fold assignments for all methods on the same dataset."""
    _, counts = np.unique(labels, return_counts=True)
    if len(counts) < 2:
        raise ValueError("Classification requires at least two classes")
    if n_splits < 2 or min(counts) < n_splits:
        raise ValueError("Use at least two folds and at least one sample per class in every fold")
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(labels)), labels))


def cross_val_scores(
    kernel: np.ndarray, labels: np.ndarray, folds: list[tuple[np.ndarray, np.ndarray]],
    *, c: float, krein: bool,
) -> list[float]:
    """Return fold accuracies as fractions using SVM or Krein SVM."""
    if kernel.shape != (len(labels), len(labels)) or not np.isfinite(kernel).all():
        raise ValueError("The Gram matrix must be square, finite, and aligned with the labels")
    if not np.allclose(kernel, kernel.T, rtol=0, atol=1e-10):
        raise ValueError("The Gram matrix must be symmetric")

    scores = []
    for train, test in folds:
        training = kernel[np.ix_(train, train)]
        testing = kernel[np.ix_(test, train)]
        if krein:
            # Algorithm 1 of Loosli et al. (2016). Fit the spectrum on the training fold.
            eigenvalues, basis = np.linalg.eigh(training)
            tolerance = len(train) * np.finfo(float).eps * np.max(np.abs(eigenvalues))
            retained = np.abs(eigenvalues) > tolerance
            basis, eigenvalues = basis[:, retained], eigenvalues[retained]
            training = (basis * np.abs(eigenvalues)) @ basis.T
            testing = ((testing @ basis) * np.sign(eigenvalues)) @ basis.T
        model = SVC(C=c, kernel="precomputed").fit(training, labels[train])
        scores.append(float(model.score(testing, labels[test])))
    return scores
