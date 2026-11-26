"""Uncertainty over independent phase screens, with paired resampling of entire scans."""

import numpy as np
from scipy.stats import t


def mean_interval(values, confidence=0.95):
    """Mean, standard error and two-sided Student interval. One value is a control."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Expected a nonempty finite sample.")
    mean = values.mean()
    se = values.std(ddof=1) / np.sqrt(len(values)) if len(values) > 1 else 0.0
    delta = t.ppf((1 + confidence) / 2, len(values) - 1) * se if se else 0.0
    return mean, se, mean - delta, mean + delta


def bootstrap_weights(count, repeats, seed):
    """Each row resamples count screens with replacement, retaining all paired data."""
    if count < 1 or repeats < 2:
        raise ValueError("Need at least one screen and two bootstrap resamples.")
    return (
        np.random.default_rng(seed).multinomial(count, np.full(count, 1 / count), size=repeats) / count
    )


def scan_widths(axis, scans):
    """RMS widths of one or more equally spaced scans along the last axis."""
    scans = np.asarray(scans, dtype=float)
    axis = np.asarray(axis, dtype=float)
    total = scans.sum(axis=-1, keepdims=True)
    if (
        np.any(total <= 0)
        or not np.isfinite(scans).all()
        or np.any(scans < 0)
        or len(axis) != scans.shape[-1]
    ):
        raise ValueError("Invalid scan or axis.")
    mass = scans / total
    center = (mass * axis).sum(axis=-1, keepdims=True)
    return np.sqrt((mass * (axis - center) ** 2).sum(axis=-1))


def fedorov_statistics(axis, scans, weights):
    """Ratio of widths of ensemble scans and paired percentile interval."""
    scans = np.asarray(scans)
    widths = scan_widths(axis, scans.mean(axis=0))
    resampled = (weights @ scans.reshape(len(scans), -1)).reshape(-1, 2, len(axis))
    single, conditional = scan_widths(axis, resampled).T
    low, high = np.quantile(single / conditional, [0.025, 0.975])
    return widths[0], widths[1], widths[0] / widths[1], low, high


def inference_moments(probability, axis):
    """Conditional raw moments per idler bin, additive across screens."""
    return np.stack((probability.sum(axis=1), probability @ axis, probability @ (axis**2)))


def inference_variance(moments):
    mass, first, second = np.moveaxis(moments, -2, 0)
    correction = np.divide(first**2, mass, out=np.zeros_like(first), where=mass > 0)
    return np.maximum(0.0, (second - correction).sum(axis=-1) / mass.sum(axis=-1))
