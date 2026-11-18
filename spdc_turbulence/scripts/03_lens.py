"""Эксперимент с линзой."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Позволяет запускать файл напрямую из любой рабочей директории.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src import config
from src.gaussian_beam import gaussian_beam as gaussian_field
from src.gaussian_beam import intensity
from src.optics import thin_lens
from src.propagation import propagate


def main():
    f = 300e-3
    distances = (0.0, 0.15, 0.27, 0.30, 0.45, 0.60)

    x = np.linspace(config.X_MIN, config.X_MAX, config.NUM_POINTS)
    dx = x[1] - x[0]
    initial_field = gaussian_field(
        x, w0=config.BEAM_WAIST, u0=config.INITIAL_AMPLITUDE
    )
    field_after_lens = thin_lens(initial_field, x, config.WAVELENGTH, f)

    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    for z in distances:
        # Все расстояния отсчитываются от плоскости линзы, z = 0.
        field = propagate(field_after_lens, dx, config.WAVELENGTH, z)
        profile = intensity(field)
        peak_intensity = profile.max()
        if peak_intensity == 0:
            raise ValueError("Нельзя нормировать интенсивность нулевого поля.")
        ax.plot(
            x * 1e3,
            profile / peak_intensity,
            linewidth=2,
            label=f"z = {z:g} м",
        )

    ax.set(
        xlabel=r"$x$, мм",
        ylabel=r"$I(x,z)/I_{\max}(z)$",
        title="Гауссов пучок после тонкой линзы, f = 300 мм",
        xlim=(-1.5, 1.5),
        ylim=(0, 1.05),
    )
    ax.grid(True, alpha=0.3)
    ax.legend()

    figures_dir = PROJECT_ROOT / "results" / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    output_path = figures_dir / "03_lens.png"
    fig.savefig(output_path, dpi=200)
    print(f"График сохранён: {output_path}")

    plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
