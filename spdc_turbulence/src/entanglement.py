"""Число Шмидта чистого двухчастичного состояния."""

import numpy as np


def schmidt_number(psi):
    """Вычислить K по матрице амплитуд, включая комплексные фазы.

    Оси матрицы отвечают двум фотонам. При равномерной сетке общий
    вес ячейки сокращается во время нормировки весов Шмидта.
    """
    psi = np.asarray(psi)
    if psi.ndim != 2 or psi.size == 0 or not np.all(np.isfinite(psi)):
        raise ValueError("Требуется непустая двумерная матрица конечных амплитуд.")
    scale = np.max(np.abs(psi))
    if scale == 0:
        raise ValueError("У нулевой амплитуды нет нормированного состояния.")

    singular_values = np.linalg.svd(psi / scale, compute_uv=False)
    weights = singular_values**2
    weights /= weights.sum()
    return float(1 / np.sum(weights**2))
