"""Скалярные LP-моды круглого слабонаправляющего ступенчатого волокна."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.special import jn_zeros, jv, kve


@dataclass(frozen=True)
class StepIndexFiber:
    radius: float
    na: float
    wavelength: float
    length: float = 1.0

    def __post_init__(self):
        if (not np.isfinite([self.radius, self.na, self.wavelength, self.length]).all()
                or min(self.radius, self.wavelength) <= 0 or not 0 < self.na <= 1 or self.length < 0):
            raise ValueError("Требуются a, λ > 0, 0 < NA ≤ 1 в воздухе и L ≥ 0 (длины в метрах).")

    @property
    def v(self):
        return 2 * np.pi * self.radius * self.na / self.wavelength

    @property
    def acceptance_angle(self):
        return np.arcsin(self.na)

    @property
    def asymptotic_mode_count(self):
        """Оценка V²/2 при V ≫ 1 с обеими поляризациями."""
        return self.v**2 / 2


def guided_roots(v):
    """Радиальные корни (l, u, w) в порядке поперечного волнового числа."""
    if not np.isfinite(v) or v <= 0:
        raise ValueError("V должно быть положительным и конечным.")
    roots = []
    count = int(np.ceil(v / np.pi)) + 2
    for order in range(int(np.ceil(v)) + 1):
        cutoffs = jn_zeros(abs(order - 1), count)
        if order == 0:
            cutoffs = np.r_[0., cutoffs]
        poles = jn_zeros(order, count)

        def residual(u):
            w = np.sqrt((v - u) * (v + u))
            # Логарифмическая производная оболочки без K_l(w) огромного порядка.
            ratio = kve(0, w) / kve(1, w)
            slope = w / ratio if order == 0 else w * ratio
            for ell in range(2, order + 1):
                slope = w**2 / (2*(ell-1) + slope)
            return u * jv(order - 1, u) + slope * jv(order, u)

        for cutoff, pole in zip(cutoffs, poles):
            if cutoff >= v - 1e-12:
                break
            lo = max(cutoff, 1e-12)
            hi = min(pole, np.nextafter(v, 0.))
            if residual(lo) * residual(hi) > 0:
                raise ValueError("Слишком близко к отсечке для разрешения слабосвязанной моды.")
            u = brentq(residual, lo, hi, xtol=1e-14)
            roots.append((order, u, np.sqrt((v - u) * (v + u))))
    return sorted(roots, key=lambda root: root[1])


def guided_modes(fiber, x, center=(0., 0.)):
    """Столбцы U[y*N+x, m] включают вес dx. U†U = I для одной поляризации."""
    x = np.asarray(x, dtype=float)
    if (x.ndim != 1 or len(x) < 3 or not np.isfinite(x).all() or x[1] <= x[0]
            or not np.allclose(np.diff(x), x[1]-x[0], rtol=1e-10, atol=0)):
        raise ValueError("Требуется равномерная возрастающая поперечная сетка.")
    X, Y = np.meshgrid(x, x)
    X, Y = X - center[0], Y - center[1]
    r = np.hypot(X, Y) / fiber.radius
    phi = np.arctan2(Y, X)
    inside = r <= 1
    edge_distance = min(min(c - x[0], x[-1] - c) + (x[1]-x[0])/2 for c in center)
    edge = edge_distance / fiber.radius
    if edge <= 1:
        raise ValueError("Сердцевина должна помещаться в сетку.")
    columns = []
    for order, u, w in guided_roots(fiber.v):
        # Верхняя граница потерянной нормы за вписанной окружностью.
        def tail(t):
            z = w*t
            return (t**2 * np.exp(-2*w*(t-1)) / kve(order, w)**2
                    * (kve(order-1, z)*kve(order+1, z) - kve(order, z)**2))
        core = 1 - jv(order-1, u)*jv(order+1, u)/jv(order, u)**2
        if tail(edge) > 1e-3 * (core + tail(1)):
            raise ValueError("Окно обрезает оболочку направляемой моды. Расширьте сетку.")
        radial = np.empty_like(r)
        radial[inside] = jv(order, u * r[inside]) / jv(order, u)
        outside = r[~inside]
        radial[~inside] = kve(order, w * outside) / kve(order, w) * np.exp(w * (1-outside))
        columns.append((radial * np.cos(order * phi)).ravel())
        if order:
            columns.append((radial * np.sin(order * phi)).ravel())
    values = np.column_stack(columns)
    values /= np.linalg.norm(values, axis=0)
    gram = values.T @ values
    if np.linalg.norm(gram - np.eye(len(gram)), ord=2) > 0.05:
        raise ValueError("Сетка не разрешает моды волокна. Уточните шаг или расширьте окно.")
    # QR сохраняет вложенные пространства при добавлении мод и вес квадратуры.
    return np.linalg.qr(values, mode="reduced")[0]
