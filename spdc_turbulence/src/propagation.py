"""Свободное распространение одномерного поля в параксиальном приближении."""

import numpy as np


def propagate(field, dx, wavelength, z):
    """Вернуть комплексное поле после распространения на расстояние z.

    field — непустой одномерный массив амплитуд на равномерной сетке.
    dx — шаг сетки, wavelength — длина волны, z — расстояние (в метрах).
    dx и wavelength должны быть положительными; отрицательное z задаёт
    обратное распространение.

    Используется H(kx, z) = exp(-1j * kx² * z / (2 * k)), без общей
    продольной фазы exp(1j * k * z). FFT предполагает периодическое поле:
    для изолированного пучка его края должны оставаться вдали от границ сетки.
    """
    field = np.asarray(field, dtype=complex)
    if field.ndim != 1 or field.size == 0:
        raise ValueError("Поле должно быть непустым одномерным массивом.")
    if not np.all(np.isfinite(field)):
        raise ValueError("Амплитуды поля должны быть конечными.")
    if not np.isfinite(dx) or dx <= 0:
        raise ValueError("Шаг сетки dx должен быть положительным и конечным.")
    if not np.isfinite(wavelength) or wavelength <= 0:
        raise ValueError("Длина волны должна быть положительной и конечной.")
    if not np.isfinite(z):
        raise ValueError("Расстояние z должно быть конечным.")

    n = len(field)
    fx = np.fft.fftfreq(n, d=dx)
    kx = 2 * np.pi * fx
    k = 2 * np.pi / wavelength

    spectrum = np.fft.fft(field)
    transfer_function = np.exp(-1j * kx**2 * z / (2 * k))
    return np.fft.ifft(spectrum * transfer_function)
