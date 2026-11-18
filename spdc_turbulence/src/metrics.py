"""Центр интенсивности и доля мощности на круглом приёмнике."""

import numpy as np


def _validated_grid(intensity, X, Y):
    if np.iscomplexobj(intensity):
        raise ValueError("Интенсивность должна быть вещественной.")
    profile = np.asarray(intensity, dtype=float)
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    if profile.ndim != 2 or profile.size == 0 or X.shape != profile.shape or Y.shape != profile.shape:
        raise ValueError("Интенсивность и координаты должны быть непустыми двумерными массивами одинаковой формы.")
    if not all(np.all(np.isfinite(array)) for array in (profile, X, Y)):
        raise ValueError("Интенсивность и координаты должны быть конечными.")
    if np.any(profile < 0):
        raise ValueError("Интенсивность не может быть отрицательной.")
    total = profile.sum()
    if not np.isfinite(total) or total <= 0:
        raise ValueError("Полная интенсивность должна быть положительной и конечной.")
    return profile, X, Y, total


def beam_centroid(intensity, X, Y):
    """Вернуть (xc, yc) = (sum(X*I), sum(Y*I)) / sum(I).

    Для равномерной сетки общий множитель dx*dy сокращается.
    Координаты результата имеют те же единицы, что X и Y.
    """
    profile, X, Y, total = _validated_grid(intensity, X, Y)
    return float((X * profile).sum() / total), float((Y * profile).sum() / total)


def collected_power(intensity, X, Y, radius):
    """Вернуть долю мощности внутри круга X² + Y² <= radius².

    Приёмник неподвижен и расположен в начале координат. Интеграл
    аппроксимируется суммой пикселей; общий множитель dx*dy сокращается.
    radius должен быть положительным, в тех же единицах, что X и Y.
    """
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("Радиус приёмника должен быть положительным и конечным.")
    profile, X, Y, total = _validated_grid(intensity, X, Y)
    mask = X**2 + Y**2 <= radius**2
    return float(profile[mask].sum() / total)
