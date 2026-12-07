"""Фазовый экран и распространение пучка при трёх радиусах Фрида."""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src import config
from src.gaussian_beam import gaussian_field_2d, intensity
from src.propagation import propagate_2d
from src.turbulence import apply_phase_screen, phase_screen


def draw_map(ax, values, extent, title, limit_mm, cmap, vmin, vmax):
    image = ax.imshow(
        values, origin="lower", extent=extent, aspect="equal",
        interpolation="nearest", cmap=cmap, vmin=vmin, vmax=vmax,
    )
    ax.set(
        title=title, xlabel="x, мм", ylabel="y, мм",
        xlim=(-limit_mm, limit_mm), ylim=(-limit_mm, limit_mm),
    )
    return image


def save_map(values, extent, title, path, limit_mm, cmap, vmin, vmax, label):
    fig, ax = plt.subplots(figsize=(7, 6), layout="constrained")
    image = draw_map(ax, values, extent, title, limit_mm, cmap, vmin, vmax)
    fig.colorbar(image, ax=ax, label=label)
    fig.savefig(path, dpi=180)
    print(f"График сохранён: {path}")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kolmogorov", action="store_true", help="Включить спектр Колмогорова")
    args = parser.parse_args()
    N = config.NUM_POINTS_2D
    x = np.linspace(config.X_MIN, config.X_MAX, N, endpoint=False)
    dx = x[1] - x[0]
    X, Y = np.meshgrid(x, x)
    extent = (
        (x[0] - dx / 2) * 1e3, (x[-1] + dx / 2) * 1e3,
        (x[0] - dx / 2) * 1e3, (x[-1] + dx / 2) * 1e3,
    )
    L0 = None if args.kolmogorov else 50e-3
    levels = 3 if args.kolmogorov else 0
    model = "Колмогорова" if args.kolmogorov else "фон Кармана"
    z = 0.5
    seed = 42
    fried_radii = (5e-3, 1e-3, 0.25e-3)

    initial_field = gaussian_field_2d(X, Y, config.BEAM_WAIST)
    initial_intensity = intensity(initial_field)
    initial_power = initial_intensity.sum() * dx**2
    reference = intensity(propagate_2d(initial_field, dx, config.WAVELENGTH, z))
    print(f"Сетка: {N} × {N}; dx = {dx * 1e6:.4f} мкм; seed = {seed}")
    print(f"Спектр {model}, уровней субгармоник: {levels}, частотный шаг: {1 / (N * dx):.1f} цикл/м")
    print(f"Мощность без экрана / начальная: {reference.sum() * dx**2 / initial_power:.15f}")

    cases = []
    for r0 in fried_radii:
        # Один seed даёт одинаковую структуру и разную амплитуду фазы.
        phase = phase_screen(N, dx, r0, L0, seed=seed, subharmonics=levels)
        after_screen = apply_phase_screen(initial_field, phase)
        screen_error = np.max(np.abs(intensity(after_screen) - initial_intensity))
        propagated = propagate_2d(after_screen, dx, config.WAVELENGTH, z)
        profile = intensity(propagated)
        power_error = abs(profile.sum() * dx**2 / initial_power - 1)
        cases.append({"r0": r0, "phase": phase, "intensity": profile})
        print(
            f"r0 = {r0 * 1e3:g} мм; w0/r0 = {config.BEAM_WAIST / r0:g}; "
            f"std(phi) = {phase.std():.4f} рад; "
            f"max|I_после_экрана - I_до| = {screen_error:.2e}; "
            f"ошибка мощности = {power_error:.2e}"
        )

    results_dir = PROJECT_ROOT / "results"
    figures_dir = (results_dir / "kolmogorov" if args.kolmogorov else results_dir) / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    baseline = cases[1]  # Основной эксперимент: r0 = 1 мм.
    intensity_max = max(reference.max(), *(case["intensity"].max() for case in cases))
    phase_limit = np.max(np.abs(baseline["phase"]))
    figures = [save_map(
        baseline["phase"], extent,
        f"Фазовый экран {model}, r₀ = 1 мм; seed = 42",
        figures_dir / "05_phase_screen.png", 5, "RdBu_r",
        -phase_limit, phase_limit, r"$\phi(x,y)$, рад",
    )]
    figures.append(save_map(
        reference, extent, "Пучок без турбулентности, z = 0.5 м",
        figures_dir / "05_beam_without_turbulence.png", 2, "inferno",
        0, intensity_max, "I, отн. ед.",
    ))
    figures.append(save_map(
        baseline["intensity"], extent,
        "Пучок после экрана и 0.5 м распространения, r₀ = 1 мм",
        figures_dir / "05_beam_with_turbulence.png", 2, "inferno",
        0, intensity_max, "I, отн. ед.",
    ))

    fig, axes = plt.subplots(2, 3, figsize=(13, 8), layout="constrained")
    phase_limit = max(np.max(np.abs(case["phase"])) for case in cases)
    for column, case in enumerate(cases):
        r0 = case["r0"]
        phase_image = draw_map(
            axes[0, column], case["phase"], extent,
            f"r₀ = {r0 * 1e3:g} мм; w₀/r₀ = {config.BEAM_WAIST / r0:g}",
            5, "RdBu_r", -phase_limit, phase_limit,
        )
        intensity_image = draw_map(
            axes[1, column], case["intensity"], extent,
            "Интенсивность после экрана, z = 0.5 м", 2, "inferno", 0, intensity_max,
        )
    fig.suptitle("Влияние радиуса Фрида: одна реализация экрана, seed = 42")
    fig.colorbar(phase_image, ax=axes[0, :].tolist(), label=r"$\phi$, рад")
    fig.colorbar(intensity_image, ax=axes[1, :].tolist(), label="I, отн. ед.")
    output_path = figures_dir / "05_fried_radius_comparison.png"
    fig.savefig(output_path, dpi=180)
    print(f"График сохранён: {output_path}")
    figures.append(fig)

    plt.show()
    for fig in figures:
        plt.close(fig)


if __name__ == "__main__":
    main()
