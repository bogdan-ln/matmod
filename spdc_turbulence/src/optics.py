"""Оптические элементы."""

import numpy as np


def thin_lens(field, x, wavelength, f):
    """Вернуть поле после тонкой линзы: U * exp(-1j * k * x² / (2 * f)).

    field и x — непустые одномерные массивы одинаковой формы.
    Координаты x, длина волны wavelength и фокусное расстояние f заданы
    в метрах. Положительное f задаёт собирающую линзу, отрицательное —
    рассеивающую. Линза меняет фазу поля, сохраняя его интенсивность.
    """
    field = np.asarray(field, dtype=complex)
    x = np.asarray(x, dtype=float)
    if field.ndim != 1 or field.size == 0 or x.shape != field.shape:
        raise ValueError("Поле и координаты должны быть непустыми одномерными массивами одинаковой формы.")
    if not np.all(np.isfinite(field)) or not np.all(np.isfinite(x)):
        raise ValueError("Амплитуды поля и координаты должны быть конечными.")
    if not np.isfinite(wavelength) or wavelength <= 0:
        raise ValueError("Длина волны должна быть положительной и конечной.")
    if not np.isfinite(f) or f == 0:
        raise ValueError("Фокусное расстояние должно быть ненулевым и конечным.")

    k = 2 * np.pi / wavelength
    phase = np.exp(-1j * k * x**2 / (2 * f))
    return field * phase
