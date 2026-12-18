"""Numerical helpers for source-wise Liang information flow."""

from __future__ import annotations

import numpy as np


def safe_solve(gram, rhs):
    """Solve ``gram @ coef = rhs`` with a least-squares fallback."""
    try:
        return np.linalg.solve(gram, rhs)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(gram, rhs, rcond=None)[0]


def r2_score(y, y_hat):
    y = np.asarray(y, dtype=float)
    y_hat = np.asarray(y_hat, dtype=float)
    denom = np.sum((y - np.mean(y, axis=0, keepdims=True)) ** 2)
    if denom <= 1e-14:
        return np.nan
    return float(1.0 - np.sum((y - y_hat) ** 2) / denom)


def normalize_segments(segments, n_variables: int):
    if segments is None:
        return tuple((dim,) for dim in range(n_variables))
    normalized = tuple(tuple(int(dim) for dim in segment) for segment in segments)
    if any(len(segment) == 0 for segment in normalized):
        raise ValueError("segments must not contain empty segments")
    flattened = [dim for segment in normalized for dim in segment]
    if sorted(flattened) != list(range(n_variables)):
        raise ValueError("segments must form a partition of data dimensions")
    if len(set(flattened)) != len(flattened):
        raise ValueError("segments must not contain duplicate dimensions")
    return normalized


def product_segment_features(data, segment_ids, segments, dictionaries):
    data = np.asarray(data, dtype=float)
    features = np.ones((data.shape[0], 1))
    for segment_id in segment_ids:
        idx = int(segment_id)
        if idx < 0 or idx >= len(segments):
            raise ValueError("segment id out of range")
        phi = dictionaries[idx].transform(data[:, segments[idx]])
        features = (features[:, :, None] * phi[:, None, :]).reshape(data.shape[0], -1)
    return features


def embedded_segment_coeff(non_source_segments, target_segment, target_coeff, dictionaries):
    coeff = np.array([1.0])
    target_segment = int(target_segment)
    for segment_id in non_source_segments:
        segment_id = int(segment_id)
        if segment_id == target_segment:
            local = np.asarray(target_coeff, dtype=float)
        else:
            local = np.zeros(dictionaries[segment_id].size)
            local[0] = 1.0
        coeff = np.kron(coeff, local)
    return coeff
