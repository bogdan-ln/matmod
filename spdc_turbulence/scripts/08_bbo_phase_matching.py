"""Синхронизм BBO и пространственные корреляции пары при 405 → 810 + 810 нм."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.bbo import n_effective, n_extraordinary, n_ordinary, phase_matching_angle
from src.entanglement import schmidt_number
from src.spdc import biphoton_amplitude_bbo, phase_mismatch


def main():
    pump_wavelength = 405e-9
    daughter_wavelength = 2 * pump_wavelength
    wp = 0.5e-3
    lengths = (1e-3, 2e-3, 5e-3)
    theta = phase_matching_angle(pump_wavelength)
    kp = 2 * np.pi * n_effective(pump_wavelength, theta) / pump_wavelength
    ks = ki = 2 * np.pi * n_ordinary(daughter_wavelength) / daughter_wavelength
    # На чётной симметричной сетке нет точки q = 0.
    mismatch_at_origin = phase_mismatch(0, 0, kp, ks, ki)
    print(f"nₒ(405 нм) = {n_ordinary(pump_wavelength):.6f}, "
          f"nₑ(405 нм) = {n_extraordinary(pump_wavelength):.6f}, "
          f"nₒ(810 нм) = {n_ordinary(daughter_wavelength):.6f}")
    print(f"θ = {np.degrees(theta):.5f}°, Δkz(0, 0) = {mismatch_at_origin:.3e} м⁻¹")

    q = np.linspace(-120_000, 120_000, 512)
    qs, qi = np.meshgrid(q, q, indexing="xy")
    probabilities = []
    schmidt_numbers = []
    for L in lengths:
        psi = biphoton_amplitude_bbo(qs, qi, wp, L, kp, ks, ki)
        probability = np.abs(psi)**2
        K = schmidt_number(psi)
        probabilities.append(probability)
        schmidt_numbers.append(K)
        # По симметрии состояния средние qs и qi равны нулю.
        correlation = np.sum(probability * qs * qi) / np.sqrt(
            np.sum(probability * qs**2) * np.sum(probability * qi**2)
        )
        print(f"L = {L * 1e3:g} мм, K = {K:.5f}, корреляция = {correlation:.6f}, "
              f"сумма вероятностей = {probability.sum():.12f}")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.4), sharey=True, layout="constrained")
    half_step = (q[1] - q[0]) / 2
    bounds = ((q[0] - half_step) / 1e3, (q[-1] + half_step) / 1e3)
    vmax = max(p.max() for p in probabilities)
    for ax, L, probability, K in zip(axes, lengths, probabilities, schmidt_numbers):
        image = ax.imshow(probability, origin="lower", extent=(*bounds, *bounds),
                          cmap="inferno", vmin=0, vmax=vmax, interpolation="nearest")
        ax.set(title=f"L = {1e3 * L:g} мм, K = {K:.2f}", xlabel=r"$q_s$, $10^3$ м$^{-1}$")
    axes[0].set_ylabel(r"$q_i$, $10^3$ м$^{-1}$")
    fig.colorbar(image, ax=axes.tolist(), shrink=0.78, label="Вероятность на ячейку")
    fig.suptitle("Совместное распределение импульсов фотонов в BBO, тип I")
    path = PROJECT_ROOT / "results" / "figures" / "08_bbo_phase_matching.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    print(f"График сохранён в {path}")
    plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
