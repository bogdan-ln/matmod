"""Пространственные амплитуды пары фотонов СПР в одном поперечном измерении."""

import numpy as np


def biphoton_amplitude(qs, qi, sigma_plus, sigma_minus):
    """Вернуть Ψ на равномерной сетке импульсов с sum(|Ψ|²) = 1.

    qs, qi — двумерные сетки np.meshgrid. Ширины суммы и разности
    задаются в тех же единицах, что и поперечные волновые числа (м⁻¹).
    Фаза в этой модели постоянна, поэтому амплитуда вещественная.
    """
    qs = np.asarray(qs, dtype=float)
    qi = np.asarray(qi, dtype=float)
    if qs.ndim != 2 or qs.size == 0 or qs.shape != qi.shape:
        raise ValueError("Ожидаются непустые двумерные сетки qs и qi одинаковой формы.")
    if not np.all(np.isfinite(qs)) or not np.all(np.isfinite(qi)):
        raise ValueError("Волновые числа должны быть конечными.")
    for width in (sigma_plus, sigma_minus):
        if not np.isfinite(width) or width <= 0:
            raise ValueError("Обе ширины должны быть положительными и конечными.")

    q_sum = (qs + qi) / sigma_plus
    q_diff = (qs - qi) / sigma_minus
    log_amplitude = -0.25 * (q_sum**2 + q_diff**2)
    # Общий множитель сокращается при нормировке на конечной сетке.
    amplitude = np.exp(log_amplitude - log_amplitude.max())
    return amplitude / np.linalg.norm(amplitude)


def phase_mismatch(qs, qi, kp, ks, ki):
    """Параксиальная Δkz = kpz − ksz − kiz. Все волновые числа в м⁻¹.

    kp, ks, ki — модули волновых векторов в кристалле. Скалярная
    модель использует центральный показатель накачки для всех направлений.
    """
    qs = np.asarray(qs, dtype=float)
    qi = np.asarray(qi, dtype=float)
    if not np.all(np.isfinite(qs)) or not np.all(np.isfinite(qi)):
        raise ValueError("Поперечные волновые числа должны быть конечными.")
    for k in (kp, ks, ki):
        if not np.isfinite(k) or k <= 0:
            raise ValueError("Волновые числа в кристалле должны быть положительными и конечными.")
    return (kp - ks - ki) - (qs + qi)**2 / (2 * kp) + qs**2 / (2 * ks) + qi**2 / (2 * ki)


def biphoton_amplitude_bbo(qs, qi, wp, L, kp, ks, ki):
    """Комплексная Ψ на равномерной сетке, нормированная на sum(|Ψ|²) = 1.

    wp — радиус гауссовой накачки, L — длина кристалла (метры).
    Продольный интеграл от 0 до L даёт sinc(u) exp(iu), u = L Δkz / 2.
    """
    qs = np.asarray(qs, dtype=float)
    qi = np.asarray(qi, dtype=float)
    if qs.ndim != 2 or qs.size == 0 or qs.shape != qi.shape:
        raise ValueError("Ожидаются непустые двумерные сетки qs и qi одинаковой формы.")
    if not np.isfinite(wp) or wp <= 0 or not np.isfinite(L) or L <= 0:
        raise ValueError("Радиус накачки и длина кристалла должны быть положительными и конечными.")
    u = 0.5 * L * phase_mismatch(qs, qi, kp, ks, ki)
    log_pump = -0.25 * (wp * (qs + qi))**2
    pump = np.exp(log_pump - log_pump.max())
    psi = pump * np.sinc(u / np.pi) * np.exp(1j * u)
    return psi / np.linalg.norm(psi)
