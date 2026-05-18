"""Segment-level observable dictionaries.

This is the active merged dictionary module for the rebuilt package.  The old
``dictionaries.py`` and ``dictionaries_extended.py`` implementations were
archived with the legacy EEG-oriented code.
"""

from __future__ import annotations

from itertools import combinations_with_replacement

import numpy as np


class PolynomialSegmentDictionary:
    """Polynomial dictionary on a full segment block.

    Degree one yields ``[1, x_1, ..., x_d]``.  Degree two appends all monomials
    ``x_i x_j`` with ``i <= j``.  Higher degrees follow the same graded
    lexicographic combinations-with-replacement convention.
    """

    def __init__(self, degree: int = 1):
        self.degree = int(degree)
        if self.degree < 0:
            raise ValueError("degree must be non-negative")
        self.n_dims_: int | None = None
        self.powers_: list[tuple[int, ...]] | None = None

    @property
    def size(self) -> int:
        if self.powers_ is None:
            if self.n_dims_ is None:
                return 1
            return len(self._build_powers(self.n_dims_))
        return len(self.powers_)

    def fit(self, x):
        x = _as_2d(x)
        self.n_dims_ = x.shape[1]
        self.powers_ = self._build_powers(self.n_dims_)
        return self

    def transform(self, x):
        if self.powers_ is None or self.n_dims_ is None:
            raise RuntimeError("dictionary must be fitted before transform")
        x = _as_2d(x)
        if x.shape[1] != self.n_dims_:
            raise ValueError("input block dimension does not match fitted dictionary")
        columns = []
        for power in self.powers_:
            if not power:
                columns.append(np.ones(x.shape[0]))
            else:
                columns.append(np.prod(x[:, power], axis=1))
        return np.column_stack(columns)

    def transform_scalar(self, x):
        return self.transform(np.asarray(x, dtype=float).reshape(1, -1))[0]

    def _build_powers(self, n_dims: int) -> list[tuple[int, ...]]:
        return _build_polynomial_powers(n_dims, self.degree)


class PCAPolynomialSegmentDictionary:
    """Polynomial dictionary after data-driven PCA coordinates.

    The constant feature is kept explicitly.  PCA is fitted only on the data
    passed to ``fit``; downstream estimators should therefore fit this
    dictionary on the training fold or transition origins they intend to use.
    """

    def __init__(
        self,
        degree: int = 1,
        n_components: int | None = None,
        *,
        whiten: bool = True,
        variance_floor: float = 1e-12,
    ):
        self.degree = int(degree)
        if self.degree < 0:
            raise ValueError("degree must be non-negative")
        self.n_components = n_components
        self.whiten = bool(whiten)
        self.variance_floor = float(variance_floor)
        if self.variance_floor <= 0.0:
            raise ValueError("variance_floor must be positive")
        self.mean_: np.ndarray | None = None
        self.components_: np.ndarray | None = None
        self.scales_: np.ndarray | None = None
        self.powers_: list[tuple[int, ...]] | None = None

    @property
    def size(self) -> int:
        if self.powers_ is None:
            if self.n_components is None:
                return 1
            return len(_build_polynomial_powers(int(self.n_components), self.degree))
        return len(self.powers_)

    def fit(self, x):
        x = _as_2d(x)
        self.mean_ = np.mean(x, axis=0)
        centered = x - self.mean_[None, :]
        _, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
        max_components = vt.shape[0]
        if self.n_components is None:
            n_components = max_components
        else:
            n_components = min(int(self.n_components), max_components)
        if n_components < 1 and x.shape[1] > 0:
            raise ValueError("n_components must be at least one")
        self.components_ = vt[:n_components]
        if x.shape[0] > 1:
            variances = singular_values[:n_components] ** 2 / float(x.shape[0] - 1)
        else:
            variances = np.ones(n_components)
        if self.whiten:
            self.scales_ = np.sqrt(np.maximum(variances, self.variance_floor))
        else:
            self.scales_ = np.ones(n_components)
        self.powers_ = _build_polynomial_powers(n_components, self.degree)
        return self

    def transform(self, x):
        if self.mean_ is None or self.components_ is None or self.scales_ is None:
            raise RuntimeError("dictionary must be fitted before transform")
        x = _as_2d(x)
        if x.shape[1] != self.mean_.shape[0]:
            raise ValueError("input block dimension does not match fitted dictionary")
        scores = (x - self.mean_[None, :]) @ self.components_.T
        scores = scores / self.scales_[None, :]
        return _evaluate_polynomial_powers(scores, self.powers_)

    def transform_scalar(self, x):
        return self.transform(np.asarray(x, dtype=float).reshape(1, -1))[0]


class NystromRBFSegmentDictionary:
    """Finite RBF-kernel dictionary using data-selected landmarks."""

    def __init__(
        self,
        n_landmarks: int = 8,
        *,
        bandwidth: float | None = None,
        include_constant: bool = True,
        seed: int = 0,
        ridge: float = 1e-8,
    ):
        self.n_landmarks = int(n_landmarks)
        if self.n_landmarks < 1:
            raise ValueError("n_landmarks must be positive")
        self.bandwidth = None if bandwidth is None else float(bandwidth)
        if self.bandwidth is not None and self.bandwidth <= 0.0:
            raise ValueError("bandwidth must be positive")
        self.include_constant = bool(include_constant)
        self.seed = int(seed)
        self.ridge = float(ridge)
        if self.ridge < 0.0:
            raise ValueError("ridge must be non-negative")
        self.landmarks_: np.ndarray | None = None
        self.bandwidth_: float | None = None
        self.whitener_: np.ndarray | None = None

    @property
    def size(self) -> int:
        if self.landmarks_ is None:
            return 1 + self.n_landmarks if self.include_constant else self.n_landmarks
        value = self.landmarks_.shape[0]
        if self.include_constant:
            value += 1
        return value

    def fit(self, x):
        x = _as_2d(x)
        rng = np.random.default_rng(self.seed)
        n_landmarks = min(self.n_landmarks, x.shape[0])
        indices = rng.choice(x.shape[0], size=n_landmarks, replace=False)
        self.landmarks_ = x[np.sort(indices)].copy()
        self.bandwidth_ = self.bandwidth
        if self.bandwidth_ is None:
            self.bandwidth_ = _median_bandwidth(self.landmarks_)
        gram = _rbf_kernel(self.landmarks_, self.landmarks_, self.bandwidth_)
        if self.ridge != 0.0:
            gram = gram + self.ridge * np.eye(gram.shape[0])
        eigvals, eigvecs = np.linalg.eigh(gram)
        eigvals = np.maximum(eigvals, self.ridge if self.ridge > 0.0 else 1e-12)
        self.whitener_ = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T
        return self

    def transform(self, x):
        if self.landmarks_ is None or self.bandwidth_ is None or self.whitener_ is None:
            raise RuntimeError("dictionary must be fitted before transform")
        x = _as_2d(x)
        if x.shape[1] != self.landmarks_.shape[1]:
            raise ValueError("input block dimension does not match fitted dictionary")
        features = _rbf_kernel(x, self.landmarks_, self.bandwidth_) @ self.whitener_
        if self.include_constant:
            features = np.column_stack([np.ones(x.shape[0]), features])
        return features

    def transform_scalar(self, x):
        return self.transform(np.asarray(x, dtype=float).reshape(1, -1))[0]


class PhaseFourierSegmentDictionary:
    """Small phase/radius Fourier dictionary for 2D oscillator segments."""

    def __init__(
        self,
        n_harmonics: int = 2,
        *,
        include_radius: bool = True,
        radius_scale_floor: float = 1e-12,
    ):
        self.n_harmonics = int(n_harmonics)
        if self.n_harmonics < 1:
            raise ValueError("n_harmonics must be positive")
        self.include_radius = bool(include_radius)
        self.radius_scale_floor = float(radius_scale_floor)
        if self.radius_scale_floor <= 0.0:
            raise ValueError("radius_scale_floor must be positive")
        self.radius_mean_: float | None = None
        self.radius_scale_: float | None = None

    @property
    def size(self) -> int:
        value = 1 + 2 * self.n_harmonics
        if self.include_radius:
            value += 1
        return value

    def fit(self, x):
        x = _as_2d(x)
        if x.shape[1] != 2:
            raise ValueError("PhaseFourierSegmentDictionary requires 2D segments")
        radius = np.sqrt(np.sum(x * x, axis=1))
        self.radius_mean_ = float(np.mean(radius))
        scale = float(np.std(radius))
        self.radius_scale_ = max(scale, self.radius_scale_floor)
        return self

    def transform(self, x):
        if self.radius_mean_ is None or self.radius_scale_ is None:
            raise RuntimeError("dictionary must be fitted before transform")
        x = _as_2d(x)
        if x.shape[1] != 2:
            raise ValueError("PhaseFourierSegmentDictionary requires 2D segments")
        theta = np.arctan2(x[:, 1], x[:, 0])
        columns = [np.ones(x.shape[0])]
        if self.include_radius:
            radius = np.sqrt(np.sum(x * x, axis=1))
            if self.radius_scale_ <= 10.0 * self.radius_scale_floor:
                columns.append(radius)
            else:
                columns.append((radius - self.radius_mean_) / self.radius_scale_)
        for harmonic in range(1, self.n_harmonics + 1):
            columns.append(np.cos(harmonic * theta))
            columns.append(np.sin(harmonic * theta))
        return np.column_stack(columns)

    def transform_scalar(self, x):
        return self.transform(np.asarray(x, dtype=float).reshape(1, -1))[0]


def _as_2d(x):
    array = np.asarray(x, dtype=float)
    if array.ndim == 1:
        return array.reshape(-1, 1)
    if array.ndim != 2:
        raise ValueError("dictionary input must be a 1D or 2D array")
    return array


def _build_polynomial_powers(n_dims: int, degree: int) -> list[tuple[int, ...]]:
    powers: list[tuple[int, ...]] = [()]
    for current_degree in range(1, degree + 1):
        powers.extend(combinations_with_replacement(range(n_dims), current_degree))
    return powers


def _evaluate_polynomial_powers(x: np.ndarray, powers):
    columns = []
    for power in powers:
        if not power:
            columns.append(np.ones(x.shape[0]))
        else:
            columns.append(np.prod(x[:, power], axis=1))
    return np.column_stack(columns)


def _squared_distances(x: np.ndarray, y: np.ndarray):
    x_norm = np.sum(x * x, axis=1, keepdims=True)
    y_norm = np.sum(y * y, axis=1, keepdims=True).T
    return np.maximum(x_norm + y_norm - 2.0 * (x @ y.T), 0.0)


def _rbf_kernel(x: np.ndarray, y: np.ndarray, bandwidth: float):
    return np.exp(-0.5 * _squared_distances(x, y) / float(bandwidth ** 2))


def _median_bandwidth(x: np.ndarray):
    distances = _squared_distances(x, x)
    upper = distances[np.triu_indices_from(distances, k=1)]
    positive = upper[upper > 0.0]
    if positive.size == 0:
        return 1.0
    return float(np.sqrt(np.median(positive)))


__all__ = [
    "NystromRBFSegmentDictionary",
    "PCAPolynomialSegmentDictionary",
    "PhaseFourierSegmentDictionary",
    "PolynomialSegmentDictionary",
]
