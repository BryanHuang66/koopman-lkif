from __future__ import annotations

import numpy as np
from scipy.linalg import solve_continuous_lyapunov

from koopman_lkif import SourcewiseWeakLKIF


def _mean_true_null_abs(flows: np.ndarray, true_edges: set[tuple[int, int]]) -> tuple[float, float, float]:
    true_values = np.array([abs(flows[target, source]) for target, source in sorted(true_edges)])
    null_values = np.array(
        [
            abs(flows[target, source])
            for target in range(flows.shape[0])
            for source in range(flows.shape[1])
            if target != source and (target, source) not in true_edges
        ]
    )
    ratio = float(np.mean(true_values) / max(np.mean(null_values), 1e-12))
    return float(np.mean(true_values)), float(np.mean(null_values)), ratio


def _stable_chain_matrix(n_segments: int, beta: float) -> tuple[np.ndarray, set[tuple[int, int]]]:
    edges: set[tuple[int, int]] = set()
    drift = -np.eye(n_segments)
    for target in range(1, n_segments):
        source = target - 1
        edges.add((target, source))
        drift[target, source] = beta
    return drift, edges


def _sample_ou_chain(
    *,
    n_pairs: int = 1000,
    n_segments: int = 6,
    dt: float = 0.03,
    beta: float = 0.35,
    sigma: float = 0.45,
    seed: int = 101,
) -> tuple[np.ndarray, np.ndarray, float, set[tuple[int, int]]]:
    rng = np.random.default_rng(seed)
    drift, edges = _stable_chain_matrix(n_segments, beta)
    diffusion = np.eye(n_segments) * sigma
    covariance = solve_continuous_lyapunov(drift, -(diffusion @ diffusion.T))
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        x0 = rng.multivariate_normal(np.zeros(n_segments), covariance, size=n_pairs)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        deterministic_step = x0 @ drift.T
    x1 = x0 + deterministic_step * dt + rng.normal(scale=sigma * np.sqrt(dt), size=x0.shape)
    return x0, x1, dt, edges


def _rk4_step(x: np.ndarray, dt: float, drift) -> np.ndarray:
    k1 = drift(x)
    k2 = drift(x + 0.5 * dt * k1)
    k3 = drift(x + 0.5 * dt * k2)
    k4 = drift(x + dt * k3)
    return x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def _lorenz96_drift(x: np.ndarray, forcing: float = 8.0) -> np.ndarray:
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        return (np.roll(x, -1, axis=1) - np.roll(x, 2, axis=1)) * np.roll(x, 1, axis=1) - x + forcing


def _sample_lorenz96(
    *,
    n_pairs: int = 600,
    n_segments: int = 8,
    dt: float = 0.01,
    burn_steps: int = 1500,
    stride_steps: int = 3,
    forcing: float = 8.0,
    seed: int = 202,
) -> tuple[np.ndarray, np.ndarray, float, set[tuple[int, int]]]:
    rng = np.random.default_rng(seed)
    x = forcing * np.ones((n_pairs, n_segments))
    x += 0.01 * rng.normal(size=x.shape)
    for _ in range(burn_steps):
        x = _rk4_step(x, dt, lambda value: _lorenz96_drift(value, forcing))
    for _ in range(stride_steps):
        x = _rk4_step(x, dt, lambda value: _lorenz96_drift(value, forcing))
    x0 = x.copy()
    x1 = _rk4_step(x0, dt, lambda value: _lorenz96_drift(value, forcing))
    edges = {(target, (target - 1) % n_segments) for target in range(n_segments)}
    edges.update({(target, (target + 1) % n_segments) for target in range(n_segments)})
    edges.update({(target, (target - 2) % n_segments) for target in range(n_segments)})
    edges = {(target, source) for target, source in edges if target != source}
    return x0, x1, dt, edges


def _fit_scalar_sourcewise(x0: np.ndarray, x1: np.ndarray, dt: float) -> tuple[np.ndarray, dict]:
    estimator = SourcewiseWeakLKIF.from_transitions(
        x0,
        x1,
        dt=dt,
        segments=tuple((idx,) for idx in range(x0.shape[1])),
        polynomial_degree=1,
        ridge_moment=1e-8,
        ridge_weak_action=1e-5,
        ridge_weak_nuisance=1e-3,
    )
    return estimator.compute_all_pairwise()


def test_sourcewise_weak_lkif_separates_true_edges_from_null_edges_on_ou_chain():
    x0, x1, dt, true_edges = _sample_ou_chain()

    flows, details = _fit_scalar_sourcewise(x0, x1, dt)
    true_mean, null_mean, ratio = _mean_true_null_abs(flows, true_edges)

    assert flows.shape == (x0.shape[1], x0.shape[1])
    assert np.all(np.isfinite(flows))
    assert len(details) == x0.shape[1] * (x0.shape[1] - 1)
    assert true_mean > null_mean
    assert ratio > 2.0


def test_sourcewise_weak_lkif_separates_true_edges_from_null_edges_on_lorenz96():
    """Lorenz-96 gives a clean sparse direct-dependence graph for null-edge checks.

    Classic Lorenz-63 is still useful as a qualitative sanity check, but its
    indirect dependencies make it a poor strict unit-test oracle for declaring
    a pairwise projected flow to be exactly uncoupled.
    """

    x0, x1, dt, true_edges = _sample_lorenz96()

    flows, details = _fit_scalar_sourcewise(x0, x1, dt)
    true_mean, null_mean, ratio = _mean_true_null_abs(flows, true_edges)

    assert flows.shape == (x0.shape[1], x0.shape[1])
    assert np.all(np.isfinite(flows))
    assert len(details) == x0.shape[1] * (x0.shape[1] - 1)
    assert true_mean > null_mean
    assert ratio > 50.0
