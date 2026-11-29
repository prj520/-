from __future__ import annotations

import numpy as np


def uniform_farthest_order(latitude: np.ndarray, longitude: np.ndarray) -> np.ndarray:
    """Return a deterministic farthest-point traversal of candidate coordinates."""
    coordinates = np.column_stack([latitude, longitude]).astype(float)
    center = coordinates.mean(axis=0)
    first = int(np.argmin(((coordinates - center) ** 2).sum(axis=1)))
    order = [first]
    minimum_distance = ((coordinates - coordinates[first]) ** 2).sum(axis=1)
    minimum_distance[first] = -1.0
    while len(order) < len(coordinates):
        selected = int(np.argmax(minimum_distance))
        order.append(selected)
        candidate_distance = ((coordinates - coordinates[selected]) ** 2).sum(axis=1)
        minimum_distance = np.minimum(minimum_distance, candidate_distance)
        minimum_distance[order] = -1.0
    return np.asarray(order, dtype=int)


def random_sites(n_sites: int, k: int, seed: int) -> np.ndarray:
    if not 1 <= k <= n_sites:
        raise ValueError("k must be between 1 and n_sites")
    return np.sort(np.random.default_rng(seed).choice(n_sites, size=k, replace=False))


def top_k(score: np.ndarray, k: int) -> np.ndarray:
    if score.ndim != 1 or not 1 <= k <= len(score):
        raise ValueError("score must be one-dimensional and k valid")
    return np.argsort(-score, kind="stable")[:k]
