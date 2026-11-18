"""Двухгауссова модель пространственной амплитуды пары фотонов СПР."""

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
