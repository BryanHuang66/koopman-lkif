from __future__ import annotations

import numpy as np

from koopman_lkif import (
    NystromRBFSegmentDictionary,
    PCAPolynomialSegmentDictionary,
    PhaseFourierSegmentDictionary,
    PolynomialSegmentDictionary,
    SourcewiseWeakLKIF,
)


def test_polynomial_segment_dictionary_degree_one_and_two_features():
    x = np.array([[2.0, 3.0]])

    degree_one = PolynomialSegmentDictionary(degree=1).fit(x)
    np.testing.assert_allclose(degree_one.transform(x), [[1.0, 2.0, 3.0]])

    degree_two = PolynomialSegmentDictionary(degree=2).fit(x)
    np.testing.assert_allclose(
        degree_two.transform(x),
        [[1.0, 2.0, 3.0, 4.0, 6.0, 9.0]],
    )


def test_pca_polynomial_dictionary_builds_data_driven_features():
    rng = np.random.default_rng(111)
    base = rng.normal(size=(80, 1))
    x = np.column_stack([base[:, 0], 2.0 * base[:, 0] + 0.1 * rng.normal(size=80)])

    dictionary = PCAPolynomialSegmentDictionary(
        degree=2,
        n_components=1,
        whiten=True,
    ).fit(x)
    features = dictionary.transform(x)

    assert dictionary.size == 3
    assert features.shape == (80, 3)
    np.testing.assert_allclose(features[:, 0], 1.0)
    assert abs(float(np.mean(features[:, 1]))) < 1e-12
    assert np.all(np.isfinite(features))


def test_nystrom_rbf_dictionary_builds_finite_kernel_features():
    rng = np.random.default_rng(222)
    x = rng.normal(size=(60, 2))

    dictionary = NystromRBFSegmentDictionary(
        n_landmarks=4,
        seed=7,
    ).fit(x)
    first = dictionary.transform(x[:5])
    second = dictionary.transform(x[:5])

    assert dictionary.size == 5
    assert first.shape == (5, 5)
    np.testing.assert_allclose(first[:, 0], 1.0)
    np.testing.assert_allclose(first, second)
    assert np.all(np.isfinite(first))


def test_phase_fourier_dictionary_builds_periodic_features():
    theta = np.array([0.0, np.pi / 2.0, np.pi])
    x = np.column_stack([np.cos(theta), np.sin(theta)])

    dictionary = PhaseFourierSegmentDictionary(n_harmonics=2, include_radius=True).fit(x)
    features = dictionary.transform(x)

    assert dictionary.size == 6
    np.testing.assert_allclose(features[:, 0], 1.0)
    np.testing.assert_allclose(features[:, 1], 1.0)
    np.testing.assert_allclose(features[:, 2], np.cos(theta), atol=1e-12)
    np.testing.assert_allclose(features[:, 3], np.sin(theta), atol=1e-12)
    assert np.all(np.isfinite(features))


def test_sourcewise_lkif_estimates_all_targets_for_one_source_in_one_solve():
    rng = np.random.default_rng(123)
    data = rng.normal(size=(160, 4))
    segments = ((0, 1), (2,), (3,))

    estimator = SourcewiseWeakLKIF(
        data,
        dt=0.05,
        segments=segments,
        polynomial_degree=2,
        ridge_moment=1e-6,
        ridge_weak_action=1e-5,
    )

    source_result = estimator.compute_all_targets_for_source(0)

    assert estimator.source_solve_count == 1
    assert set(source_result.flows) == {1, 2}
    assert all(np.isfinite(value) for value in source_result.flows.values())
    assert all(
        np.isfinite(detail.weak_action_r2)
        for detail in source_result.details.values()
    )


def test_compute_all_pairwise_solves_once_per_source_and_returns_matrix():
    rng = np.random.default_rng(456)
    data = rng.normal(size=(180, 5))
    segments = ((0,), (1, 2), (3,), (4,))

    estimator = SourcewiseWeakLKIF(
        data,
        dt=0.05,
        segments=segments,
        polynomial_degree=1,
        ridge_moment=1e-6,
        ridge_weak_action=1e-5,
    )

    flows, details = estimator.compute_all_pairwise()

    assert flows.shape == (4, 4)
    np.testing.assert_allclose(np.diag(flows), 0.0)
    assert len(details) == 12
    assert estimator.source_solve_count == 4
    assert np.all(np.isfinite(flows))


def test_compute_pairwise_reuses_sourcewise_cache():
    rng = np.random.default_rng(789)
    data = rng.normal(size=(180, 4))
    estimator = SourcewiseWeakLKIF(
        data,
        dt=0.05,
        segments=((0,), (1,), (2,), (3,)),
        polynomial_degree=1,
    )

    first = estimator.compute_pairwise(target=1, source=0)
    second = estimator.compute_pairwise(target=2, source=0)

    assert np.isfinite(first.value)
    assert np.isfinite(second.value)
    assert estimator.source_solve_count == 1


def test_from_transitions_accepts_nine_segment_parallel_pairs():
    rng = np.random.default_rng(2026)
    x0 = rng.normal(size=(1000, 9))
    x1 = x0 + 0.05 * rng.normal(size=(1000, 9))

    estimator = SourcewiseWeakLKIF.from_transitions(
        x0,
        x1,
        dt=0.05,
        segments=tuple((idx,) for idx in range(9)),
        polynomial_degree=1,
        ridge_moment=1e-6,
        ridge_weak_action=1e-5,
    )
    flows, details = estimator.compute_all_pairwise()

    assert flows.shape == (9, 9)
    assert len(details) == 9 * 8
    assert estimator.source_solve_count == 9
    assert np.all(np.isfinite(flows))


def test_sourcewise_lkif_rejects_single_segment_problem():
    rng = np.random.default_rng(3030)
    data = rng.normal(size=(20, 1))

    try:
        SourcewiseWeakLKIF(data, dt=0.05, segments=((0,),))
    except ValueError as exc:
        assert "at least two segments" in str(exc)
    else:
        raise AssertionError("single-segment LKIF problem should be rejected")
