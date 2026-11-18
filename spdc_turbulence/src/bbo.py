"""Дисперсия BBO и коллинеарный вырожденный синхронизм e → o + o."""

import numpy as np
from scipy.optimize import brentq


def _sellmeier(wavelength, a, b, c, d):
    wavelength = np.asarray(wavelength, dtype=float)
    if np.any(~np.isfinite(wavelength)) or np.any(wavelength <= 0):
        raise ValueError("Вакуумная длина волны должна быть положительной и конечной.")
    um_squared = (wavelength * 1e6)**2
    with np.errstate(divide="ignore", invalid="ignore"):
        n_squared = a + b / (um_squared - c) - d * um_squared
    if np.any(~np.isfinite(n_squared)) or np.any(n_squared <= 0):
        raise ValueError("Формула Селлмейера не даёт конечного положительного n².")
    return np.sqrt(n_squared)


def n_ordinary(wavelength):
    """Обыкновенный показатель BBO для вакуумной длины волны в метрах."""
    return _sellmeier(wavelength, 2.7359, 0.01878, 0.01822, 0.01354)


def n_extraordinary(wavelength):
    """Главный необыкновенный показатель BBO для длины волны в метрах."""
    return _sellmeier(wavelength, 2.3753, 0.01224, 0.01667, 0.01516)


def n_effective(wavelength, theta):
    """Показатель e-волны при угле theta (радианы) между k и оптической осью."""
    theta = np.asarray(theta, dtype=float)
    if np.any(~np.isfinite(theta)):
        raise ValueError("Угол должен быть конечным.")
    return 1 / np.hypot(np.cos(theta) / n_ordinary(wavelength),
                        np.sin(theta) / n_extraordinary(wavelength))


def phase_matching_angle(pump_wavelength):
    """Внутренний угол синхронизма в радианах для λs = λi = 2λp (метры)."""
    target = n_ordinary(2 * pump_wavelength)
    return brentq(lambda theta: n_effective(pump_wavelength, theta) - target,
                  0.0, np.pi / 2, xtol=1e-14)
