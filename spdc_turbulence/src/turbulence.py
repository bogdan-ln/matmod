"""Двумерные фазовые экраны фон Кармана и Колмогорова."""

import numpy as np
from scipy.integrate import quad
from scipy.special import gamma, kv


def kolmogorov_tilt_variance(df, r0, levels):
    """Дисперсия наклона по одной оси, недостающая в центральной FFT-ячейке.

    Интеграл (2π fx)² PSD по квадрату |fx|, |fy| < df/2 конечен. В полярных
    координатах граница одного октанта равна df/(2 cos θ). По симметрии на
    каждую ось приходится половина полной дисперсии градиента. Вычитаем
    дисперсию уже включённых субгармоник, чтобы не учитывать наклон дважды.
    """
    angular, _ = quad(lambda theta: np.cos(theta)**(-1 / 3), 0, np.pi / 4)
    integral = 12 * (df / 2)**(1 / 3) * angular
    # По x в каждом кольце вносят вклад две осевые и четыре диагональные моды.
    sampled = (2 + 4 * 2**(-11 / 6)) * sum(
        (df / 3**level)**(1 / 3) for level in range(1, levels + 1)
    )
    return (2 * np.pi)**2 * 0.023 * r0**(-5 / 3) * (integral - sampled)


def phase_psd(f_squared, r0, L0):
    """Двухсторонняя PSD фазы по квадрату пространственной частоты (цикл/м)².

    Конечный L0 задаёт спектр фон Кармана. L0=None задаёт спектр Колмогорова.
    Постоянная фаза исключается из обоих спектров.
    """
    if not np.isfinite(r0) or r0 <= 0:
        raise ValueError("r0 должно быть положительным и конечным.")
    if L0 is not None and (not np.isfinite(L0) or L0 <= 0):
        raise ValueError("L0 должно быть положительным и конечным либо None.")
    outer_frequency_squared = 0.0 if L0 is None else 1 / L0**2
    # Исключаем нулевую моду до возведения в отрицательную степень.
    f_squared = np.where(np.asarray(f_squared) == 0, np.inf, f_squared)
    return 0.023 * r0**(-5 / 3) * (f_squared + outer_frequency_squared)**(-11 / 6)


def phase_screen(N, dx, r0, L0, seed=None, *, subharmonics=0):
    """Вернуть вещественную случайную фазу формы (N, N) в радианах.

    dx — шаг сетки, r0 — радиус Фрида при рабочей длине волны,
    L0 — внешний масштаб; все длины заданы в метрах. Частоты — в циклах/м.
    Используется двухсторонняя PSD = 0.023 * r0**(-5/3)
    * (fx² + fy² + L0**(-2))**(-11/6). При L0=None член L0**(-2) равен нулю
    (спектр Колмогорова). Нулевая частота удалена.

    FFT вещественного белого шума сохраняет эрмитову симметрию спектра.
    Множитель N * df = 1/dx обеспечивает E[|FFT(phi)/N²|²] = PSD * df²,
    где df = 1/(N*dx). Дополнительная нормировка дисперсии не применяется.
    Используется локальный генератор NumPy; seed делает экран воспроизводимым.

    subharmonics — число уровней низких частот с шагами df/3, df/9, ... .
    На каждом уровне восемь ячеек дополняют центральную ячейку спектра.
    По умолчанию используется только периодическая FFT-сетка. Субгармоники
    добавляют непериодические крупные неоднородности, важные для beam wander.
    Для спектра Колмогорова при subharmonics > 0 недостающая дисперсия
    градиента в центральной FFT-ячейке восполняется случайным наклоном.
    """
    if isinstance(N, (bool, np.bool_)) or not isinstance(N, (int, np.integer)) or N < 2:
        raise ValueError("N должно быть целым числом не меньше двух.")
    if not np.isfinite(dx) or dx <= 0:
        raise ValueError("dx должно быть положительным и конечным.")
    if (isinstance(subharmonics, (bool, np.bool_))
            or not isinstance(subharmonics, (int, np.integer)) or subharmonics < 0):
        raise ValueError("Число уровней субгармоник должно быть неотрицательным целым.")

    frequencies = np.fft.fftfreq(N, d=dx)
    fx, fy = np.meshgrid(frequencies, frequencies)
    psd = phase_psd(fx**2 + fy**2, r0, L0)

    rng = np.random.default_rng(seed)
    white_noise = rng.normal(size=(N, N))
    filtered_spectrum = np.fft.fft2(white_noise) * np.sqrt(psd)
    delta_f = 1 / (N * dx)
    phase = np.fft.ifft2(filtered_spectrum).real * (N * delta_f)
    if subharmonics:
        x = (np.arange(N) - N // 2) * dx
        # Четыре сопряжённые пары покрывают восемь ненулевых ячеек 3 × 3.
        for level in range(1, subharmonics + 1):
            df = delta_f / 3**level
            for mx, my in ((1, 0), (0, 1), (1, 1), (1, -1)):
                fx, fy = mx * df, my * df
                density = phase_psd(fx**2 + fy**2, r0, L0)
                coefficient = (rng.normal() + 1j * rng.normal()) * np.sqrt(density / 2) * df
                wave_x = np.exp(2j * np.pi * fx * x)
                wave_y = np.exp(2j * np.pi * fy * x)
                phase += 2 * np.real(coefficient * wave_y[:, None] * wave_x[None, :])
        if L0 is None:
            tilt_std = np.sqrt(kolmogorov_tilt_variance(delta_f, r0, subharmonics))
            tilt_x, tilt_y = rng.normal(scale=tilt_std, size=2)
            phase += tilt_x * x[None, :] + tilt_y * x[:, None]
        phase -= phase.mean()  # Удаляется только общая фаза, а не наклон.
    return phase


def phase_structure_function(phase, shifts):
    """Оценить D_phi по сдвигам в пикселях, усредняя направления x и y.

    Разности берутся только между точками внутри массива, без периодического
    переноса через границу: это существенно для экранов с субгармониками.
    """
    if np.iscomplexobj(phase):
        raise ValueError("Фаза должна быть вещественной.")
    phase = np.asarray(phase, dtype=float)
    shifts = np.asarray(shifts)
    if phase.ndim != 2 or phase.size == 0 or not np.all(np.isfinite(phase)):
        raise ValueError("Фаза должна быть непустым конечным двумерным массивом.")
    if (shifts.ndim != 1 or shifts.size == 0
            or not np.issubdtype(shifts.dtype, np.integer)
            or np.any(shifts <= 0) or np.any(shifts >= min(phase.shape))):
        raise ValueError("Сдвиги должны быть положительными целыми меньше размеров сетки.")
    values = []
    for shift in shifts:
        horizontal = phase[:, shift:] - phase[:, :-shift]
        vertical = phase[shift:, :] - phase[:-shift, :]
        values.append((np.mean(horizontal**2) + np.mean(vertical**2)) / 2)
    return np.asarray(values)


def kolmogorov_structure_function(rho, r0):
    """Непрерывная Dφ(ρ) = 6.88 (ρ/r₀)^(5/3), в рад²."""
    rho = np.asarray(rho, dtype=float)
    if not np.all(np.isfinite(rho)) or np.any(rho < 0):
        raise ValueError("Расстояния должны быть неотрицательными и конечными.")
    if not np.isfinite(r0) or r0 <= 0:
        raise ValueError("r0 должно быть положительным и конечным.")
    return 6.88 * (rho / r0)**(5 / 3)


def von_karman_structure_function(rho, r0, L0):
    """Точная непрерывная D_phi(rho) для PSD с коэффициентом 0.023.

    rho, r0 и L0 заданы в метрах. Интеграл PSD выражен через функцию
    Бесселя K_(5/6); внешний масштаб конечен, внутренний масштаб отсутствует.
    """
    rho = np.asarray(rho, dtype=float)
    if not np.all(np.isfinite(rho)) or np.any(rho < 0):
        raise ValueError("Расстояния должны быть неотрицательными и конечными.")
    for name, value in (("r0", r0), ("L0", L0)):
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} должно быть положительным и конечным.")
    q = 2 * np.pi * rho / L0
    result = np.zeros_like(q)
    nonzero = q > 0
    nu = 5 / 6
    covariance_zero = (6 * np.pi / 5) * 0.023 * (L0 / r0)**(5 / 3)
    covariance_ratio = 2**(1 - nu) / gamma(nu) * q[nonzero]**nu * kv(nu, q[nonzero])
    result[nonzero] = 2 * covariance_zero * np.maximum(0, 1 - covariance_ratio)
    return result


def apply_phase_screen(field, phase):
    """Вернуть field * exp(1j * phase), сохраняя интенсивность в плоскости экрана.

    field и phase — непустые двумерные массивы одинаковой формы.
    Фаза должна быть вещественной и заданной в радианах. Входы не изменяются.
    """
    field = np.asarray(field, dtype=complex)
    phase = np.asarray(phase)
    if np.iscomplexobj(phase):
        raise ValueError("Фаза должна быть вещественной.")
    phase = np.asarray(phase, dtype=float)
    if field.ndim != 2 or field.size == 0 or phase.shape != field.shape:
        raise ValueError("Поле и фаза должны быть непустыми двумерными массивами одинаковой формы.")
    if not np.all(np.isfinite(field)) or not np.all(np.isfinite(phase)):
        raise ValueError("Амплитуды поля и значения фазы должны быть конечными.")
    return field * np.exp(1j * phase)
