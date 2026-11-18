"""Гауссов пучок в плоскости перетяжки и интенсивность поля."""

import numpy as np

from .config import BEAM_WAIST, INITIAL_AMPLITUDE


def gaussian_beam(x, w0=BEAM_WAIST, u0=INITIAL_AMPLITUDE):
    """Вернуть комплексную амплитуду U(x) = u0 * exp(-x² / w0²).

    x — координата или массив координат в метрах; w0 — положительный
    радиус перетяжки в метрах, на котором интенсивность падает в e² раз.
    u0 — амплитуда в центре; может быть комплексной, чтобы задать фазу.
    Результат имеет комплексный тип и сохраняет форму входных координат.
    """
    if not np.isfinite(w0) or w0 <= 0:
        raise ValueError("Радиус перетяжки w0 должен быть положительным и конечным.")

    x = np.asarray(x, dtype=float)
    return complex(u0) * np.exp(-(x / w0) ** 2)


def gaussian_field_2d(X, Y, w0):
    """Вернуть комплексное поле exp(-(X² + Y²) / w0²) в перетяжке.

    X и Y — непустые двумерные координатные сетки одинаковой формы,
    например результат np.meshgrid(x, y). Все длины заданы в метрах.
    Амплитуда в центре равна единице, w0 — радиус по уровню I(0) / e².
    """
    if not np.isfinite(w0) or w0 <= 0:
        raise ValueError("Радиус перетяжки w0 должен быть положительным и конечным.")

    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    if X.ndim != 2 or X.size == 0 or Y.shape != X.shape:
        raise ValueError("X и Y должны быть непустыми двумерными массивами одинаковой формы.")
    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(Y)):
        raise ValueError("Координаты должны быть конечными.")

    return np.exp(-(X**2 + Y**2) / w0**2).astype(complex)


def intensity(field):
    """Вернуть I = |U|² для скаляра или массива комплексных амплитуд.

    Интенсивность задана в относительных единицах, без перевода в Вт/м².
    """
    return np.abs(np.asarray(field, dtype=complex)) ** 2
