"""Сбор пары идеальными волокнами. Строки амплитуды — канал B, столбцы — A."""

import numpy as np


def aperture_weights(x, centers, radius):
    """Доля каждого пикселя внутри отрезка сердцевины для всех положений."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 1 or x.size < 2 or not np.isfinite(radius) or radius < 0:
        raise ValueError("Нужны ось с двумя или более ячейками и неотрицательный радиус.")
    dx = x[1] - x[0]
    centers = np.atleast_1d(centers)[:, None]
    if dx <= 0 or not np.allclose(np.diff(x), dx, rtol=1e-10, atol=0) or not np.isfinite(centers).all():
        raise ValueError("Нужны конечные центры и равномерная возрастающая сетка.")
    left = np.maximum(x - dx/2, centers - radius)
    right = np.minimum(x + dx/2, centers + radius)
    return np.clip((right - left) / dx, 0, 1)


def disk_weights(x, radius, center=(0., 0.)):
    """Площади пересечения пикселей с круглой сердцевиной, в долях пикселя."""
    x = np.asarray(x, dtype=float)
    aperture_weights(x, center, radius)  # Проверка равномерного шага и параметров.
    dx = x[1] - x[0]
    nodes, weights = np.polynomial.legendre.leggauss(32)
    result = np.zeros((len(x), len(x)))
    y = x - center[1]
    left = np.maximum(x - dx/2 - center[0], -radius)
    span = np.maximum(np.minimum(x + dx/2 - center[0], radius) - left, 0)
    for node, weight in zip(nodes, weights):
        sample_x = left + (node + 1)*span/2
        height = np.sqrt(np.maximum(radius**2 - sample_x**2, 0))
        high = np.minimum(y[:, None] + dx/2, height)
        low = np.maximum(y[:, None] - dx/2, -height)
        result += weight/2 * (span/dx) * np.maximum(high-low, 0) / dx
    return np.clip(result, 0, 1)


def pair_overlaps(psi, modes_a, modes_b):
    """Амплитуды пар мод B† Ψ A*. Столбцы базисов ортонормированы с весом сетки."""
    return modes_b.conj().T @ (psi @ modes_a.conj())


def joint_collection(psi, modes_a, modes_b):
    """Вероятность совместного сбора при условии разделения фотонов."""
    return float(np.sum(np.abs(pair_overlaps(psi, modes_a, modes_b))**2))


def registration(single_a, same_a, split_ab):
    """Идеальные пороговые детекторы, симметричная пара в одном входе BS 50:50.

    single_a — сбор одного фотона; same_a — сбор обоих одной оптикой A;
    split_ab — совместный сбор при разделении. Выход — P(click A), P(click A и B)
    на одну рождённую пару, включая события с обоими фотонами в одном плече.
    """
    return single_a - 0.25 * same_a, 0.5 * split_ab


def scan_width(x, rates):
    """СКО измерительного скана по равномерно расположенным центрам приёмника."""
    rates = np.asarray(rates, dtype=float)
    if np.any(rates < 0) or not np.isfinite(rates).all() or rates.sum() <= 0:
        raise ValueError("Для ширины нужен конечный неотрицательный ненулевой скан.")
    return np.sqrt(np.average((x - np.average(x, weights=rates))**2, weights=rates))
