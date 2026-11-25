"""Корреляции пары на равномерной сетке. Строки — i, столбцы — s."""

from dataclasses import dataclass

import numpy as np
from scipy.constants import hbar

from .entanglement import schmidt_number


def joint_probability(psi):
    """Вероятности ячеек равномерной сетки для комплексной амплитуды."""
    psi = np.asarray(psi)
    if psi.ndim != 2 or not psi.size or not np.isfinite(psi).all():
        raise ValueError("Ожидается непустая конечная матрица амплитуд.")
    scale = np.max(np.abs(psi))
    if scale == 0:
        raise ValueError("Нельзя нормировать нулевое состояние.")
    mass = np.abs(psi / scale)**2
    return mass / mass.sum()


def momentum_amplitude(psi_x):
    """Унитарный FFT по обеим центрированным осям. q = 2π fftfreq(N, dx)."""
    psi_x = np.asarray(psi_x)
    if psi_x.ndim != 2 or not psi_x.size:
        raise ValueError("Ожидается двумерная координатная амплитуда.")
    return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(psi_x), norm="ortho"))


@dataclass
class DistributionMetrics:
    marginal_s: np.ndarray
    marginal_i: np.ndarray
    conditional_s_given_i: np.ndarray
    conditional_variance: np.ndarray
    inference_variance: float
    pearson: float


def distribution_metrics(probability, signal, idler=None):
    """Маргиналы, P(s|i), Var(s|i), её среднее по i и корреляция Пирсона.

    При нулевом весе i условное распределение и его дисперсия равны NaN.
    Среднее берётся по исходам с положительным весом. При постоянной
    координате коэффициент Пирсона также не определён.
    """
    signal = np.asarray(signal, dtype=float)
    idler = signal if idler is None else np.asarray(idler, dtype=float)
    p = np.asarray(probability)
    if (signal.ndim != 1 or idler.ndim != 1 or p.shape != (idler.size, signal.size)
            or not np.isfinite(signal).all() or not np.isfinite(idler).all()):
        raise ValueError("Нужны конечные оси s и i, соответствующие столбцам и строкам.")
    if np.iscomplexobj(p) or not np.isfinite(p).all() or np.any(p < 0):
        raise ValueError("Вероятности должны быть конечными, вещественными и неотрицательными.")
    total = p.sum(dtype=float)
    if not np.isfinite(total) or total <= 0:
        raise ValueError("Суммарная вероятность должна быть конечной и положительной.")
    p = p / total
    ps, pi = p.sum(axis=0), p.sum(axis=1)
    valid = pi > 0
    conditional = np.full(p.shape, np.nan)
    np.divide(p, pi[:, None], where=valid[:, None], out=conditional)
    mean = conditional @ signal
    variance = np.sum(conditional * (signal - mean[:, None])**2, axis=1)
    inference_variance = pi[valid] @ variance[valid]
    ds, di = signal - ps @ signal, idler - pi @ idler
    scale = np.sqrt((ps @ ds**2) * (pi @ di**2))
    rho = di @ p @ ds / scale if scale > 0 else np.nan
    return DistributionMetrics(ps, pi, conditional, variance, float(inference_variance), float(rho))


def epr_ratio(variance_x, variance_q):
    """Отношение Δ²inf(x) Δ²inf(p) к ℏ²/4. Значения < 1 удовлетворяют критерию."""
    if not np.all(np.isfinite([variance_x, variance_q])) or min(variance_x, variance_q) < 0:
        raise ValueError("Ожидаются конечные неотрицательные дисперсии.")
    return 4 * variance_x * variance_q


@dataclass
class PureStateMetrics:
    position: DistributionMetrics
    momentum: DistributionMetrics
    q: np.ndarray
    inference_variance_p: float
    epr_ratio: float
    schmidt_number: float


def analyze_pure_state(psi_x, x):
    """Метрики x и q, сопряжённая ось q, дисперсия p (СИ), отношение EPR и K."""
    x = np.asarray(x, dtype=float)
    if (x.ndim != 1 or x.size < 2 or np.shape(psi_x) != (x.size, x.size)
            or not np.isfinite(x).all()):
        raise ValueError("Обеим осям амплитуды должна соответствовать одна конечная сетка x.")
    dx = x[1] - x[0]
    if dx <= 0 or not np.allclose(np.diff(x), dx, rtol=1e-10, atol=0):
        raise ValueError("Сетка x в метрах должна быть возрастающей и равномерной.")
    q = np.fft.fftshift(2 * np.pi * np.fft.fftfreq(x.size, dx))
    mx = distribution_metrics(joint_probability(psi_x), x)
    mq = distribution_metrics(joint_probability(momentum_amplitude(psi_x)), q)
    return PureStateMetrics(mx, mq, q, hbar**2 * mq.inference_variance,
                            epr_ratio(mx.inference_variance, mq.inference_variance),
                            schmidt_number(psi_x))
