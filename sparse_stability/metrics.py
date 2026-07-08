from __future__ import annotations

import numpy as np


def relative_error(x_hat: np.ndarray, x_ref: np.ndarray) -> float:
    denom = float(np.linalg.norm(x_ref))
    if denom == 0.0:
        return float(np.linalg.norm(x_hat - x_ref))
    return float(np.linalg.norm(x_hat - x_ref) / denom)


def residual_norm(A: np.ndarray, x: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(b))
    numer = float(np.linalg.norm(A @ x - b))
    if denom == 0.0:
        return numer
    return numer / denom


def demmel_condition(A: np.ndarray) -> float:
    singular_values = np.linalg.svd(A, compute_uv=False)
    sigma_min = float(singular_values[-1])
    if sigma_min == 0.0:
        return float("inf")
    return float(np.linalg.norm(singular_values) / sigma_min)


def spectral_condition(A: np.ndarray) -> float:
    singular_values = np.linalg.svd(A, compute_uv=False)
    sigma_min = float(singular_values[-1])
    if sigma_min == 0.0:
        return float("inf")
    return float(singular_values[0] / sigma_min)


def support_scores(candidate: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    cand = set(int(i) for i in candidate)
    true = set(int(i) for i in truth)
    if not cand:
        precision = 1.0 if not true else 0.0
    else:
        precision = len(cand & true) / len(cand)
    recall = 1.0 if not true else len(cand & true) / len(true)
    exact = 1.0 if cand == true else 0.0
    return {"precision": precision, "recall": recall, "exact": exact}

