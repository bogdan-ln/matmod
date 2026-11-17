"""Построить и сохранить профиль интенсивности гауссова пучка при z = 0."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Позволяет запускать файл напрямую из любой рабочей директории.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import BEAM_WAIST, INITIAL_AMPLITUDE, NUM_POINTS, X_MAX, X_MIN
from src.gaussian_beam import gaussian_beam as gaussian_field
from src.gaussian_beam import intensity


def main():
    x = np.linspace(X_MIN, X_MAX, NUM_POINTS)
    field = gaussian_field(x, w0=BEAM_WAIST, u0=INITIAL_AMPLITUDE)
    field_intensity = intensity(field)

    # Вычисления ведутся в метрах, для графика переводим координаты в мм.
    x_mm = x * 1e3
    w0_mm = BEAM_WAIST * 1e3

    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    ax.plot(x_mm, field_intensity, color="tab:blue", linewidth=2, label=r"$I(x)=|U(x,0)|^2$")
    ax.axvline(-w0_mm, color="tab:orange", linestyle="--", label=r"$x=\pm w_0$")
    ax.axvline(w0_mm, color="tab:orange", linestyle="--")
    ax.set(
        xlabel=r"$x$, мм",
        ylabel=r"$I(x)$, отн. ед.",
        title="Интенсивность гауссова пучка в плоскости перетяжки",
        xlim=(x_mm[0], x_mm[-1]),
    )
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.3)
    ax.legend()

    figures_dir = PROJECT_ROOT / "results" / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    output_path = figures_dir / "01_gaussian_profile.png"
    fig.savefig(output_path, dpi=200)
    print(f"График сохранён: {output_path}")

    plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
