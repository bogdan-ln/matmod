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


def intensity(field):
    """Вернуть I = |U|² для скаляра или массива комплексных амплитуд.

    Интенсивность задана в относительных единицах, без перевода в Вт/м².
    """
    return np.abs(np.asarray(field, dtype=complex)) ** 2
