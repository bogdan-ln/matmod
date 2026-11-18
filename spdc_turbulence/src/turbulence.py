"""Фазовые экраны фон Кармана для двумерного классического поля."""

import numpy as np


def phase_screen(N, dx, r0, L0, seed=None):
    """Вернуть вещественную случайную фазу формы (N, N) в радианах.

    dx — шаг сетки, r0 — радиус Фрида при рабочей длине волны,
    L0 — внешний масштаб; все длины заданы в метрах. Частоты — в циклах/м.
    Используется двухсторонняя PSD = 0.023 * r0**(-5/3)
    * (fx² + fy² + L0**(-2))**(-11/6). Нулевая частота удалена.

    FFT вещественного белого шума сохраняет эрмитову симметрию спектра.
    Множитель N * df = 1/dx обеспечивает E[|FFT(phi)/N²|²] = PSD * df²,
    где df = 1/(N*dx). Дополнительная нормировка дисперсии не применяется.
    Используется локальный генератор NumPy; seed делает экран воспроизводимым.

    Сетка периодическая, субгармоники не добавляются: частоты ниже df
    отсутствуют, поэтому самые крупные неоднородности воспроизводятся неполно.
    """
    if isinstance(N, (bool, np.bool_)) or not isinstance(N, (int, np.integer)) or N < 2:
        raise ValueError("N должно быть целым числом не меньше двух.")
    for name, value in (("dx", dx), ("r0", r0), ("L0", L0)):
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} должно быть положительным и конечным.")

    frequencies = np.fft.fftfreq(N, d=dx)
    fx, fy = np.meshgrid(frequencies, frequencies)
    psd = 0.023 * r0**(-5 / 3) * (fx**2 + fy**2 + 1 / L0**2)**(-11 / 6)
    psd[0, 0] = 0.0  # Общая постоянная фаза не меняет интенсивность.

    rng = np.random.default_rng(seed)
    white_noise = rng.normal(size=(N, N))
    filtered_spectrum = np.fft.fft2(white_noise) * np.sqrt(psd)
    delta_f = 1 / (N * dx)
    return np.fft.ifft2(filtered_spectrum).real * (N * delta_f)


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
