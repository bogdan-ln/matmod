"""Оптика для пары вырожденных фотонов. Строки отвечают i, столбцы — s."""

import numpy as np

from .optics import thin_lens
from .propagation import propagate_2d
from .turbulence import apply_phase_screen


def position_amplitude(psi_q):
    """Перевести Ψ(qs, qi) с центрированной FFT-сетки в Ψ(xs, xi).

    На обеих осях q — угловое волновое число, dq * dx = 2π/N.
    Унитарная нормировка сохраняет сумму вероятностей на дискретной сетке.
    """
    psi_q = np.asarray(psi_q)
    if psi_q.ndim != 2 or psi_q.size == 0:
        raise ValueError("Амплитуда пары должна быть непустой матрицей.")
    return np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(psi_q), norm="ortho"))


def propagate_biphoton(psi, dx, wavelength, z):
    """Распространить оба фотона на z в воздухе при одинаковых λ и dx.

    Множитель Френеля exp[-iz(qs² + qi²)/(2k)] равен произведению
    однофотонных множителей. FFT по двум осям применяет Us ⊗ Ui.
    """
    return propagate_2d(psi, dx, wavelength, z)


def apply_common_screen(psi, phase):
    """Применить один вещественный профиль φ к обеим координатам пары."""
    phase = np.asarray(phase)
    if phase.ndim != 1:
        raise ValueError("Общий экран задаётся одномерным профилем фазы.")
    return apply_phase_screen(psi, phase[:, None] + phase[None, :])


def apply_common_lens(psi, x, wavelength, f):
    """Применить одну идеальную тонкую линзу к каждой координате."""
    x = np.asarray(x)
    if x.ndim != 1 or np.shape(psi) != (x.size, x.size):
        raise ValueError("Общая сетка x должна соответствовать обеим осям амплитуды.")
    lens = thin_lens(np.ones(x.size), x, wavelength, f)
    return lens[:, None] * psi * lens[None, :]
