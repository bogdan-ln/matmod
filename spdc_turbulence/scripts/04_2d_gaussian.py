"""Двумерный гауссов пучок: свободное распространение и фокусировка линзой."""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src import config
from src.gaussian_beam import gaussian_field_2d, intensity
from src.optics import thin_lens
from src.propagation import propagate_2d


def beam_radius(profile, X, Y):
    """Радиус кругового гауссова пучка из центрального второго момента I.

    Для I ∝ exp(-2r² / w²) выполняется w² = 2 * <r²>.
    """
    total = profile.sum()
    center_x = (profile * X).sum() / total
    center_y = (profile * Y).sum() / total
    radius_squared = (X - center_x)**2 + (Y - center_y)**2
    return np.sqrt(2 * (profile * radius_squared).sum() / total)


def plot_maps(field, x, X, Y, distances, title, output_path, view_limit_mm):
    """Сохранить четыре карты; для сравнения ширин нормировать каждую."""
    dx = x[1] - x[0]
    # imshow принимает границы пикселей, сетка содержит их центры.
    lower = (x[0] - dx / 2) * 1e3
    upper = (x[-1] + dx / 2) * 1e3
    extent = (lower, upper, lower, upper)
    fig, axes = plt.subplots(
        2, 2, figsize=(10, 9), sharex=True, sharey=True, layout="constrained"
    )
    for ax, z in zip(axes.flat, distances):
        propagated = propagate_2d(field, dx, config.WAVELENGTH, z)
        profile = intensity(propagated)
        width_mm = beam_radius(profile, X, Y) * 1e3
        image = ax.imshow(
            profile / profile.max(),
            origin="lower",
            extent=extent,
            cmap="inferno",
            vmin=0,
            vmax=1,
            interpolation="nearest",
            aspect="equal",
        )
        ax.set(
            title=f"z = {z:g} м; w = {width_mm:.3f} мм",
            xlabel="x, мм",
            ylabel="y, мм",
            xlim=(-view_limit_mm, view_limit_mm),
            ylim=(-view_limit_mm, view_limit_mm),
        )
    fig.suptitle(title)
    fig.colorbar(image, ax=axes.ravel().tolist(), label=r"$I(x,y,z)/I_{\max}(z)$")
    fig.savefig(output_path, dpi=180)
    print(f"График сохранён: {output_path}")
    return fig


def main():
    # Периодическая FFT-сетка: правая граница не дублирует левую.
    x = np.linspace(
        config.X_MIN, config.X_MAX, config.NUM_POINTS_2D, endpoint=False
    )
    dx = x[1] - x[0]
    X, Y = np.meshgrid(x, x)
    initial_field = gaussian_field_2d(X, Y, config.BEAM_WAIST)

    figures_dir = PROJECT_ROOT / "results" / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)
    figures = []
    figures.append(plot_maps(
        initial_field, x, X, Y, (0.0, 0.5, 1.0, 2.0),
        "Свободное распространение гауссова пучка в 2D",
        figures_dir / "04_2d_gaussian.png", view_limit_mm=5,
    ))

    f = 300e-3
    after_lens = thin_lens(initial_field, X, config.WAVELENGTH, f, y=Y)
    figures.append(plot_maps(
        after_lens, x, X, Y, (0.0, 0.15, 0.274, 0.60),
        "Гауссов пучок в 2D после линзы, f = 300 мм",
        figures_dir / "04_2d_lens.png", view_limit_mm=1.5,
    ))

    # Измеряем радиус непосредственно по рассчитанному двумерному полю.
    scan_distances = np.linspace(0.0, 0.60, 301)
    radii = []
    initial_power = intensity(initial_field).sum() * dx**2
    max_power_error = 0.0
    for z in scan_distances:
        field = propagate_2d(after_lens, dx, config.WAVELENGTH, z)
        profile = intensity(field)
        radii.append(beam_radius(profile, X, Y))
        power = profile.sum() * dx**2
        max_power_error = max(max_power_error, abs(power / initial_power - 1))
    radii = np.asarray(radii)

    rayleigh_range = np.pi * config.BEAM_WAIST**2 / config.WAVELENGTH
    expected_focus = f / (1 + (f / rayleigh_range)**2)
    expected_radii = config.BEAM_WAIST * np.sqrt(
        (1 - scan_distances / f)**2 + (scan_distances / rayleigh_range)**2
    )
    minimum_index = np.argmin(radii)
    measured_focus = scan_distances[minimum_index]
    print(f"Численная перетяжка: z = {measured_focus * 1e3:.1f} мм (шаг 2 мм)")
    print(f"Аналитическая перетяжка: z = {expected_focus * 1e3:.3f} мм")
    print(f"Минимальный радиус: w = {radii[minimum_index] * 1e3:.4f} мм")
    print(f"Максимальная относительная ошибка мощности: {max_power_error:.2e}")

    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    ax.plot(
        scan_distances * 1e3, expected_radii * 1e3,
        label="Аналитическое решение", linewidth=2,
    )
    ax.plot(
        scan_distances[::5] * 1e3, radii[::5] * 1e3,
        "o", markersize=3, label="Расчёт 2D FFT",
    )
    ax.axvline(
        expected_focus * 1e3, color="tab:red", linestyle="--",
        label=f"Перетяжка: {expected_focus * 1e3:.1f} мм",
    )
    ax.set(
        xlabel="z от линзы, мм", ylabel="Радиус пучка w, мм",
        title="Фокусировка двумерного гауссова пучка",
        xlim=(0, 600), ylim=(0, None),
    )
    ax.grid(True, alpha=0.3)
    ax.legend()
    output_path = figures_dir / "04_2d_lens_waist.png"
    fig.savefig(output_path, dpi=180)
    print(f"График сохранён: {output_path}")
    figures.append(fig)

    plt.show()
    for fig in figures:
        plt.close(fig)


if __name__ == "__main__":
    main()
