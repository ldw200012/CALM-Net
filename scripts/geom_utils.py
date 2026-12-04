"""Shared geometry helpers for the revision analyses (Tasks A and B).

The eigenvalue / descriptor definitions here intentionally mirror
``mmdet3d/models/backbone/curv_embed.py`` (EPS = 1e-8, eigenvalues sorted
descending) and the k = 10 neighbourhood used by the precomputed
``pts_xyz_eigen_10.bin`` files, so numbers are comparable to what the network
consumes.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-8


def knn_indices(points: np.ndarray, query: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k points closest to ``query`` (brute force, exact)."""
    d2 = ((points - query.reshape(1, 3)) ** 2).sum(axis=1)
    k = int(min(k, points.shape[0]))
    return np.argpartition(d2, k - 1)[:k]


def eigenvalues_descending(neighborhood: np.ndarray) -> np.ndarray:
    """λ1 ≥ λ2 ≥ λ3 of the neighbourhood covariance matrix (paper eq. (1)-(3))."""
    centered = neighborhood - neighborhood.mean(axis=0, keepdims=True)
    cov = centered.T @ centered / max(neighborhood.shape[0] - 1, 1)
    eigvals = np.linalg.eigvalsh(cov)
    eigvals = np.clip(eigvals, 0.0, None)
    return eigvals[::-1]


def descriptors_from_eigenvalues(eigvals: np.ndarray) -> dict:
    l1, l2, l3 = (float(v) for v in eigvals)
    total = l1 + l2 + l3 + EPS
    return {
        "lambda1": l1,
        "lambda2": l2,
        "lambda3": l3,
        "planarity": (l2 - l3) / (l1 + EPS),
        "surface_variation": l3 / total,
    }


def radius_descriptors(points: np.ndarray, query: np.ndarray, radius: float) -> dict:
    """Eigen descriptors of every point within ``radius`` of ``query``.

    Complements the k-nearest formulation: a k-NN neighbourhood around a corner
    shrinks with the sensor-to-object distance under angular sampling (the
    pattern is self-similar), whereas a fixed metric radius keeps the physical
    scale of the analysed corner constant across ranges.
    """
    if points.shape[0] < 3:
        return {
            "lambda1": np.nan,
            "lambda2": np.nan,
            "lambda3": np.nan,
            "planarity": np.nan,
            "surface_variation": np.nan,
            "n_neighbors_used": int(points.shape[0]),
        }
    mask = ((points - query.reshape(1, 3)) ** 2).sum(axis=1) <= radius**2
    if mask.sum() < 3:
        return {
            "lambda1": np.nan,
            "lambda2": np.nan,
            "lambda3": np.nan,
            "planarity": np.nan,
            "surface_variation": np.nan,
            "n_neighbors_used": int(mask.sum()),
        }
    out = descriptors_from_eigenvalues(eigenvalues_descending(points[mask]))
    out["n_neighbors_used"] = int(mask.sum())
    return out


def local_descriptors(points: np.ndarray, query: np.ndarray, k: int = 10) -> dict:
    """Eigen descriptors of the k-neighbourhood of ``query`` inside ``points``."""
    if points.shape[0] < 3:
        return {
            "lambda1": np.nan,
            "lambda2": np.nan,
            "lambda3": np.nan,
            "planarity": np.nan,
            "surface_variation": np.nan,
            "n_neighbors_used": int(points.shape[0]),
        }
    idx = knn_indices(points, query, k)
    out = descriptors_from_eigenvalues(eigenvalues_descending(points[idx]))
    out["n_neighbors_used"] = int(idx.size)
    return out
