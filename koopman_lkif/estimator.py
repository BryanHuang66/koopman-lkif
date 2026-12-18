"""Source-wise weak-action estimator for Liang information flow."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .dictionary import PolynomialSegmentDictionary
from .utils import (
    embedded_segment_coeff,
    normalize_segments,
    product_segment_features,
    r2_score,
    safe_solve,
)


@dataclass
class PairwiseFlowResult:
    """Diagnostics for one directed flow."""

    target: int
    source: int
    value: float
    weak_action_r2: float
    moment_condition_number: float


@dataclass
class SourcewiseFlowResult:
    """All target flows for one fixed source."""

    source: int
    flows: dict[int, float]
    details: dict[int, PairwiseFlowResult]


class SourcewiseWeakLKIF:
    """Estimate all outgoing flows for a fixed source in one solve.

    For a fixed source ``s``, the estimator constructs one centered weak-action
    design matrix and solves a multi-output regression for all targets
    ``r != s``.
    """

    def __init__(
        self,
        data: np.ndarray,
        dt: float,
        *,
        segments: tuple[tuple[int, ...], ...] | None = None,
        polynomial_degree: int = 1,
        ridge_moment: float = 1e-8,
        ridge_weak_action: float = 1e-5,
        ridge_weak_nuisance: float | None = None,
        segment_dictionaries: list | None = None,
    ) -> None:
        data = np.asarray(data, dtype=float)
        if data.ndim != 2:
            raise ValueError("data must have shape (n_samples, n_variables)")
        if data.shape[0] < 3:
            raise ValueError("data must contain at least three samples")
        self.data = data
        self.dt = float(dt)
        if self.dt <= 0.0:
            raise ValueError("dt must be positive")

        self.n_samples, self.n_variables = self.data.shape
        self.segments = normalize_segments(segments, self.n_variables)
        self.n_segments = len(self.segments)
        if self.n_segments < 2:
            raise ValueError("at least two segments are required")
        self.polynomial_degree = int(polynomial_degree)
        self.ridge_moment = float(ridge_moment)
        self.ridge_weak_action = float(ridge_weak_action)
        if ridge_weak_nuisance is None:
            ridge_weak_nuisance = 10.0 * max(self.ridge_weak_action, 1e-12)
        self.ridge_weak_nuisance = float(ridge_weak_nuisance)
        if min(self.ridge_moment, self.ridge_weak_action, self.ridge_weak_nuisance) < 0.0:
            raise ValueError("ridge parameters must be non-negative")

        self.segment_dictionaries = self._fit_segment_dictionaries(segment_dictionaries)
        self._source_cache: dict[tuple[int, tuple[int, ...] | None], SourcewiseFlowResult] = {}
        self.source_solve_count = 0

    def _fit_segment_dictionaries(self, segment_dictionaries):
        if segment_dictionaries is not None:
            if len(segment_dictionaries) != self.n_segments:
                raise ValueError("segment_dictionaries must match number of segments")
            return [
                self._prepare_segment_dictionary(dictionary, self.data[:, segment])
                for dictionary, segment in zip(segment_dictionaries, self.segments)
            ]
        return [
            PolynomialSegmentDictionary(self.polynomial_degree).fit(self.data[:, segment])
            for segment in self.segments
        ]

    @classmethod
    def _prepare_segment_dictionary(cls, dictionary, data_block):
        cls._validate_segment_dictionary(dictionary)
        if cls._is_fitted_segment_dictionary(dictionary):
            prepared = dictionary
        else:
            prepared = cls._validate_segment_dictionary(dictionary.fit(data_block))
        cls._validate_constant_feature(prepared, data_block)
        return prepared

    @staticmethod
    def _validate_constant_feature(dictionary, data_block):
        features = np.asarray(dictionary.transform(data_block), dtype=float)
        if features.ndim != 2 or features.shape[0] != data_block.shape[0]:
            raise ValueError(
                "segment dictionary transform must return one 2D row per sample"
            )
        if features.shape[1] != int(dictionary.size):
            raise ValueError("segment dictionary size does not match its transform")
        if features.shape[1] == 0 or not np.allclose(features[:, 0], 1.0):
            raise ValueError(
                "segment dictionaries must provide a constant-one feature in column 0"
            )

    @staticmethod
    def _is_fitted_segment_dictionary(dictionary) -> bool:
        for marker in ("powers_", "mean_", "landmarks_", "radius_mean_"):
            if getattr(dictionary, marker, None) is not None:
                return True
        return False

    @staticmethod
    def _validate_segment_dictionary(dictionary):
        for name in ("fit", "transform", "size"):
            if not hasattr(dictionary, name):
                raise ValueError(f"segment dictionaries must define {name}")
        return dictionary

    @classmethod
    def from_transitions(
        cls,
        x0: np.ndarray,
        x1: np.ndarray,
        dt: float,
        **kwargs,
    ) -> "SourcewiseWeakLKIF":
        estimator = cls(x0, dt, **kwargs)
        x0 = np.asarray(x0, dtype=float)
        x1 = np.asarray(x1, dtype=float)
        if x0.ndim != 2 or x1.ndim != 2:
            raise ValueError("x0 and x1 must have shape (n_transitions, n_variables)")
        if x0.shape != x1.shape:
            raise ValueError("x0 and x1 must have the same shape")
        estimator._transition_origins = x0
        estimator._transition_successors = x1
        return estimator

    def compute_pairwise(self, target: int, source: int) -> PairwiseFlowResult:
        source_result = self.compute_all_targets_for_source(source)
        try:
            return source_result.details[int(target)]
        except KeyError as exc:
            raise ValueError("target and source must be different") from exc

    def compute_all_pairwise(
        self,
        active_segments: set[int] | None = None,
    ) -> tuple[np.ndarray, dict[tuple[int, int], PairwiseFlowResult]]:
        if active_segments is None:
            active_segments = set(range(self.n_segments))
        else:
            active_segments = set(active_segments)
            invalid = active_segments - set(range(self.n_segments))
            if invalid:
                raise ValueError(f"active_segments out of range: {invalid}")
        values = np.zeros((self.n_segments, self.n_segments), dtype=float)
        details: dict[tuple[int, int], PairwiseFlowResult] = {}
        for source in active_segments:
            source_result = self.compute_all_targets_for_source(source, active_targets=active_segments)
            for target, result in source_result.details.items():
                values[target, source] = result.value
                details[(target, source)] = result
        return values, details

    def compute_all_targets_for_source(
        self,
        source: int,
        active_targets: set[int] | None = None,
    ) -> SourcewiseFlowResult:
        source = int(source)
        if source < 0 or source >= self.n_segments:
            raise ValueError("source out of range")
        cache_key = (
            source,
            None if active_targets is None else tuple(sorted(set(active_targets))),
        )
        if cache_key in self._source_cache:
            return self._source_cache[cache_key]

        result = self._compute_sourcewise(source, active_targets=active_targets)
        self._source_cache[cache_key] = result
        self.source_solve_count += 1
        return result

    def _transition_data(self):
        if hasattr(self, "_transition_origins"):
            return self._transition_origins, self._transition_successors
        return self.data[:-1], self.data[1:]

    def _compute_sourcewise(
        self,
        source: int,
        active_targets: set[int] | None = None,
    ) -> SourcewiseFlowResult:
        x0, x1 = self._transition_data()
        non_source_ids = tuple(idx for idx in range(self.n_segments) if idx != source)

        source_phi = product_segment_features(x0, [source], self.segments, self.segment_dictionaries)
        phi0 = product_segment_features(x0, non_source_ids, self.segments, self.segment_dictionaries)
        phi1 = product_segment_features(x1, non_source_ids, self.segments, self.segment_dictionaries)
        feature_derivative = (phi1 - phi0) / self.dt

        mu = np.mean(phi0, axis=0)
        design, intercept_indices, nuisance_slice = self._weak_action_design(
            source_phi,
            phi0 - mu[None, :],
        )
        penalty = np.ones(design.shape[1]) * self.ridge_weak_action
        penalty[nuisance_slice] = self.ridge_weak_nuisance
        penalty[intercept_indices[0]] = 0.0
        normal = _quiet_matmul(design.T, design) + np.diag(penalty)

        responses = []
        response_specs = []
        target_condition_numbers: dict[int, float] = {}
        for target in non_source_ids:
            theta, cond = self._conditional_source_moments(
                x0,
                target=target,
                source_phi=source_phi,
            )
            target_condition_numbers[target] = cond
            for ell in range(source_phi.shape[1]):
                c = embedded_segment_coeff(
                    non_source_ids,
                    target,
                    theta[:, ell],
                    self.segment_dictionaries,
                )
                responses.append(_quiet_matmul(feature_derivative, c))
                response_specs.append((target, ell))

        response_matrix = np.column_stack(responses)
        coefficients = safe_solve(normal, _quiet_matmul(design.T, response_matrix))
        predictions = _quiet_matmul(design, coefficients)
        weak_r2_by_column = _column_r2(response_matrix, predictions)

        # Keep only targets requested by the caller.
        retain_targets = set(non_source_ids)
        if active_targets is not None:
            retain_targets = retain_targets & active_targets

        flows: dict[int, float] = {}
        details: dict[int, PairwiseFlowResult] = {}
        for target in retain_targets:
            flows[target] = 0.0
        for column, (target, ell) in enumerate(response_specs):
            if target in retain_targets:
                flows[target] += float(coefficients[intercept_indices[ell], column])

        for target in retain_targets:
            columns = [
                idx
                for idx, (spec_target, _) in enumerate(response_specs)
                if spec_target == target
            ]
            target_r2 = float(np.nanmean(weak_r2_by_column[columns]))
            details[target] = PairwiseFlowResult(
                target=target,
                source=source,
                value=float(flows[target]),
                weak_action_r2=target_r2,
                moment_condition_number=target_condition_numbers[target],
            )
        return SourcewiseFlowResult(source=source, flows=flows, details=details)

    def _conditional_source_moments(self, x0, *, target: int, source_phi: np.ndarray):
        target_phi = product_segment_features(
            x0,
            [target],
            self.segments,
            self.segment_dictionaries,
        )
        n = max(int(target_phi.shape[0]), 1)
        gram = _quiet_matmul(target_phi.T, target_phi) / float(n)
        rhs = _quiet_matmul(target_phi.T, source_phi) / float(n)
        if self.ridge_moment != 0.0:
            gram = gram + self.ridge_moment * np.eye(target_phi.shape[1])
        return safe_solve(gram, rhs), float(np.linalg.cond(gram))

    @staticmethod
    def _weak_action_design(source_phi: np.ndarray, centered_phi: np.ndarray):
        intercept = source_phi
        nuisance = np.concatenate(
            [
                source_phi[:, [ell]] * centered_phi
                for ell in range(source_phi.shape[1])
            ],
            axis=1,
        )
        design = np.concatenate([intercept, nuisance], axis=1)
        intercept_indices = list(range(source_phi.shape[1]))
        nuisance_slice = slice(source_phi.shape[1], design.shape[1])
        return design, intercept_indices, nuisance_slice


def _column_r2(y, y_hat):
    values = []
    for column in range(y.shape[1]):
        values.append(r2_score(y[:, [column]], y_hat[:, [column]]))
    return np.asarray(values, dtype=float)


def _quiet_matmul(lhs: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Multiply arrays with local suppression of floating-point warnings."""

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        return lhs @ rhs
