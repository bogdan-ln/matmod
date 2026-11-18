"""Оптические элементы."""

import numpy as np


def thin_lens(field, x, wavelength, f, *, y=None):
    """Вернуть поле после тонкой линзы в одномерном или двумерном случае.

    Для 1D field и x — одномерные массивы одинаковой формы, фаза равна
    exp(-1j * k * x² / (2 * f)). Для 2D передайте координатные сетки
    через x=X и y=Y; фаза равна exp(-1j * k * (X² + Y²) / (2 * f)).
    Все длины — в метрах. Положительное f задаёт собирающую линзу,
    отрицательное — рассеивающую. Интенсивность поля сохраняется.
    """
    field = np.asarray(field, dtype=complex)
    x = np.asarray(x, dtype=float)
    expected_ndim = 1 if y is None else 2
    if field.ndim != expected_ndim or field.size == 0 or x.shape != field.shape:
        raise ValueError("Поле и координаты должны иметь одинаковую непустую форму: 1D без y или 2D с y.")
    if not np.all(np.isfinite(field)) or not np.all(np.isfinite(x)):
        raise ValueError("Амплитуды поля и координаты должны быть конечными.")

    radius_squared = x**2
    if y is not None:
        y = np.asarray(y, dtype=float)
        if y.shape != field.shape or not np.all(np.isfinite(y)):
            raise ValueError("Сетка y должна совпадать с формой поля и содержать конечные координаты.")
        radius_squared = radius_squared + y**2

    if not np.isfinite(wavelength) or wavelength <= 0:
        raise ValueError("Длина волны должна быть положительной и конечной.")
    if not np.isfinite(f) or f == 0:
        raise ValueError("Фокусное расстояние должно быть ненулевым и конечным.")

    k = 2 * np.pi / wavelength
    phase = np.exp(-1j * k * radius_squared / (2 * f))
    return field * phase
