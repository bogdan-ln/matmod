"""Совместное распределение поперечных импульсов и число Шмидта пары СПР."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.entanglement import schmidt_number
from src.spdc import biphoton_amplitude


def main():
    pump_waist = 0.5e-3  # м
    sigma_plus = 1 / pump_waist
    sigma_minus = 30_000.0  # м⁻¹, модельная ширина фазового синхронизма
    q = np.linspace(-50_000, 50_000, 256)
    qs, qi = np.meshgrid(q, q, indexing="xy")  # столбцы — s, строки — i
    psi = biphoton_amplitude(qs, qi, sigma_plus, sigma_minus)
    probability = np.abs(psi)**2

    K = schmidt_number(psi)
    K_theory = (sigma_plus**2 + sigma_minus**2) / (2 * sigma_plus * sigma_minus)
    K_equal = schmidt_number(biphoton_amplitude(qs, qi, sigma_plus, sigma_plus))
    print(f"Сумма вероятностей по сетке = {probability.sum():.12f}")
    print(f"K на сетке = {K:.6f}, K на бесконечной области = {K_theory:.6f}")
    print(f"K при равных ширинах = {K_equal:.12f}")

    half_step = (q[1] - q[0]) / 2
    bounds = ((q[0] - half_step) / 1e3, (q[-1] + half_step) / 1e3)
    fig, ax = plt.subplots(figsize=(7.4, 6), layout="constrained")
    image = ax.imshow(
        probability, origin="lower", extent=(*bounds, *bounds),
        aspect="equal", interpolation="nearest", cmap="inferno", vmin=0,
    )
    ax.set(
        xlabel=r"$q_s$, $10^3$ м$^{-1}$", ylabel=r"$q_i$, $10^3$ м$^{-1}$",
        title=f"Поперечные импульсы фотонов СПР\nДвухгауссова модель, K = {K:.3f}",
    )
    fig.colorbar(image, ax=ax, label="Вероятность на ячейку")
    path = PROJECT_ROOT / "results" / "figures" / "07_spdc_correlations.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    print(f"График сохранён в {path}")
    plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
