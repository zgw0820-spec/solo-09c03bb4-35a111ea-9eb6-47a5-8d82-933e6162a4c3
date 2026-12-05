"""Tiny NumPy linear registration model and its gradients."""

from __future__ import annotations

import numpy as np

from . import config as C


def zero_weights() -> np.ndarray:
    """Initial flat weight vector (all zeros -> zero predictions)."""
    return np.zeros(C.N_PARAMS, dtype=np.float64)


def to_matrix(w_flat: np.ndarray) -> np.ndarray:
    return np.asarray(w_flat, dtype=np.float64).reshape(C.N_FEATURES, C.N_TARGETS)


def to_flat(W: np.ndarray) -> np.ndarray:
    return np.asarray(W, dtype=np.float64).reshape(-1)


def predict(w_flat: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Predicted registration offsets ``(n, 2)`` in µm."""
    return X @ to_matrix(w_flat)


def mse_loss(w_flat: np.ndarray, X: np.ndarray, y: np.ndarray) -> float:
    """Mean squared error over all samples and both targets (µm²)."""
    pred = predict(w_flat, X)
    return float(np.mean((pred - y) ** 2))


def local_gradient(w_flat: np.ndarray, X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Mean-squared-error gradient w.r.t. the flat weights.

    With ``L = mean_{i,j}(X_i W_{:,j} - y_{i,j})^2`` the gradient for
    target column ``j`` is ``X.T @ R[:, j] / n``; stacking the two target
    columns in C order gives flat coordinate ``feature*2 + target``.
    """
    W = to_matrix(w_flat)
    residual = X @ W - y
    g_matrix = (X.T @ residual) / X.shape[0]
    return to_flat(g_matrix)


def gradient_check(w_flat: np.ndarray, X: np.ndarray, y: np.ndarray,
                   eps: float = 1e-6) -> dict:
    """Central-difference finite-difference check of :func:`local_gradient`."""
    g = local_gradient(w_flat, X, y)
    w = np.array(w_flat, dtype=np.float64, copy=True)
    num = np.empty_like(w)
    for i in range(w.shape[0]):
        wp = w.copy(); wp[i] += eps
        wm = w.copy(); wm[i] -= eps
        num[i] = (mse_loss(wp, X, y) - mse_loss(wm, X, y)) / (2 * eps)
    denom = max(float(np.linalg.norm(g)), 1e-12)
    return {
        "max_abs_diff": float(np.max(np.abs(g - num))),
        "relative_error": float(np.linalg.norm(g - num) / denom),
        "analytic_norm": float(np.linalg.norm(g)),
        "numeric_norm": float(np.linalg.norm(num)),
    }
