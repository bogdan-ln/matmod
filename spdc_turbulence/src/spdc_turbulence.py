"""Совпадения пары СПР после общего экрана и линзы в одном поперечном измерении."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
import numpy as np

from .bbo import n_effective, n_ordinary, phase_matching_angle
from .biphoton_propagation import (
    apply_common_lens, apply_common_screen, position_amplitude, propagate_biphoton,
)
from .entanglement import schmidt_number
from .spdc import biphoton_amplitude_bbo
from .turbulence import phase_screen


def coincidence_metrics(probability, x):
    """Условная масса при xi = 0, её СКО и коэффициент Пирсона на центрированной сетке."""
    central_row = probability[x.size // 2]
    marginal_at_zero = central_row.sum()
    if marginal_at_zero <= 0:
        raise ValueError("Для условного профиля нужна ненулевая вероятность регистрации при xi = 0.")
    conditional = central_row / marginal_at_zero
    mean = conditional @ x
    width = np.sqrt(conditional @ (x - mean)**2)

    marginal_s = probability.sum(axis=0)
    marginal_i = probability.sum(axis=1)
    total = marginal_s.sum()
    xs = x - marginal_s @ x / total
    xi = x - marginal_i @ x / total
    covariance = xi @ probability @ xs
    correlation = covariance / np.sqrt((marginal_s @ xs**2) * (marginal_i @ xi**2))
    return conditional, width, correlation


def save_figures(directory, x_mm, ratios, maps, sample, count):
    directory.mkdir(parents=True, exist_ok=True)
    step = x_mm[1] - x_mm[0]
    bounds = (x_mm[0] - step / 2, x_mm[-1] + step / 2)
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.4), sharey=True, layout="constrained")
    densities = np.array([maps[0], sample, maps[-1]]) / step**2
    scale = PowerNorm(gamma=0.5, vmin=0, vmax=densities.max())
    titles = ("Без экрана", f"Один экран, $w/r_0={ratios[-1]:g}$",
              f"Среднее по {count} экранам, $w/r_0={ratios[-1]:g}$")
    for ax, density, title in zip(axes, densities, titles):
        im = ax.imshow(density, origin="lower", extent=(*bounds, *bounds), cmap="inferno",
                       norm=scale, interpolation="nearest")
        ax.set(title=title, xlabel=r"$x_s$, мм")
    axes[0].set_ylabel(r"$x_i$, мм")
    fig.colorbar(im, ax=axes, shrink=0.74, label=r"Плотность совпадений, мм$^{-2}$")
    fig.suptitle("Совместная регистрация фотонов в фокальной плоскости")
    fig.savefig(directory / "09_coincidences.png", dpi=180)
    plt.close(fig)

    metrics = [coincidence_metrics(p, x_mm) for p in maps]
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1), layout="constrained")
    for ratio, (profile, _, _) in zip(ratios, metrics):
        axes[0].plot(x_mm, profile / step, label=f"{ratio:g}")
    axes[0].set(xlim=(-0.15, 0.15), xlabel=r"$x_s$, мм", ylabel=r"Плотность, мм$^{-1}$",
                title=r"Условный профиль при $x_i=0$")
    axes[0].legend(title=r"$w/r_0$", fontsize="small")
    widths_um = [1e3 * width for _, width, _ in metrics]
    axes[1].plot(ratios, widths_um, "o-")
    axes[1].set(title="Ширина условного профиля", ylabel="СКО, мкм")
    axes[2].plot(ratios, [rho for _, _, rho in metrics], "o-")
    axes[2].set(title="Корреляция координат", ylabel=r"Коэффициент Пирсона $\rho$")
    for ax in axes[1:]:
        ax.set(xlabel=r"$w/r_0$", xticks=ratios)
        ax.ticklabel_format(axis="y", useOffset=False)
    for ax in axes:
        ax.grid(alpha=0.22)
    fig.savefig(directory / "09_conditional_correlations.png", dpi=180)
    plt.close(fig)


class BiphotonSetup:
    """Источник BBO, общий экран и оптический тракт эксперимента 9."""

    def __init__(self, n=512, *, wavelength=810e-9, waist=0.5e-3, crystal_length=5e-3,
                 to_screen=15e-3, to_lens=10e-3, focal=50e-3, theta=None,
                 outer_scale_m=50e-3, subharmonics=3):
        if not isinstance(n, (int, np.integer)) or n < 2 or n % 2:
            raise ValueError("Для фокальной FFT-сетки нужен положительный чётный размер.")
        lengths = (wavelength, waist, crystal_length, focal, to_screen, to_lens)
        if not np.isfinite(lengths).all() or min(lengths[:4]) <= 0 or min(lengths[4:]) < 0:
            raise ValueError("Недопустимые длины источника или оптического тракта.")
        self.wavelength = wavelength
        self.outer_scale_m = outer_scale_m
        self.subharmonics = subharmonics
        self.to_lens, self.focal = to_lens, focal
        pump = self.wavelength / 2
        self.waist, self.crystal_length, self.to_screen = waist, crystal_length, to_screen
        # При N dx² = λ f фокальная плоскость и плоскость линзы имеют один шаг.
        self.dx = np.sqrt(self.wavelength * self.focal / n)
        self.x = (np.arange(n) - n // 2) * self.dx
        self.q = np.fft.fftshift(2 * np.pi * np.fft.fftfreq(n, self.dx))
        qs, qi = np.meshgrid(self.q, self.q)
        if theta is None:
            theta = phase_matching_angle(pump)
        if not np.isfinite(theta) or not 0 <= theta <= np.pi/2:
            raise ValueError("Внутренний угол BBO должен лежать между 0 и π/2.")
        self.theta = theta
        kp = 2 * np.pi * n_effective(pump, theta) / pump
        self.pump_k = kp
        k = 2 * np.pi * n_ordinary(self.wavelength) / self.wavelength
        self.crystal_k = k
        self.psi_q = biphoton_amplitude_bbo(qs, qi, self.waist, self.crystal_length, kp, k, k)
        source = position_amplitude(self.psi_q)
        self.at_screen = propagate_biphoton(source, self.dx, self.wavelength, self.to_screen)
        marginal = (abs(self.at_screen)**2).sum(axis=0)
        centered = self.x - np.average(self.x, weights=marginal)
        self.w = 2 * np.sqrt(np.average(centered**2, weights=marginal))
        self.ratios = np.array([0., 0.25, 0.5, 1., 2.])
        incident = propagate_biphoton(source, self.dx, self.wavelength, self.to_screen + self.to_lens)
        self.reference = self.from_lens(incident)

    def from_lens(self, incident):
        after_lens = apply_common_lens(incident, self.x, self.wavelength, self.focal)
        return propagate_biphoton(after_lens, self.dx, self.wavelength, self.focal)

    def detect(self, modulated):
        incident = propagate_biphoton(modulated, self.dx, self.wavelength, self.to_lens)
        return self.from_lens(incident)

    def screen_map(self, rng):
        return phase_screen(self.x.size, self.dx, self.w, self.outer_scale_m,
                            seed=rng, subharmonics=self.subharmonics)

    def screen_profile(self, rng):
        return self.screen_map(rng)[self.x.size // 2]

    def modulate(self, phase, ratio):
        return apply_common_screen(self.at_screen, phase * ratio**(5 / 6))


def run(max_screens, seed, results_dir):
    setup = BiphotonSetup()
    x, w, ratios = setup.x, setup.w, setup.ratios
    n = x.size
    initial_k = schmidt_number(setup.psi_q)
    reference = setup.reference
    zero_screen = setup.modulate(np.zeros(n), 0.)
    np.testing.assert_allclose(setup.detect(zero_screen), reference, atol=1e-13, rtol=1e-12)
    reference_map = abs(reference)**2
    np.testing.assert_allclose(reference_map, abs(setup.psi_q)**2, atol=1e-13, rtol=1e-10)
    np.testing.assert_allclose(reference_map.sum(), 1., atol=1e-12, rtol=0)

    sums = np.zeros((len(ratios) - 1, n, n))
    rng = np.random.default_rng(seed)
    history = []
    control_width, control_rho = coincidence_metrics(reference_map, x)[1:]
    print(f"w на экране = {w * 1e3:.5f} мм, K источника = {initial_k:.8f}", flush=True)
    checkpoints = {2**j for j in range(4, max_screens.bit_length())}
    stable_comparisons = 0
    for count in range(1, max_screens + 1):
        # Сечение 2D-экрана сохраняет 1D-статистику исходной изотропной среды.
        phase = setup.screen_profile(rng)
        for idx, ratio in enumerate(ratios[1:]):
            # При общем случайном шуме φ пропорциональна r0^(-5/6).
            modulated = setup.modulate(phase, ratio)
            # В заднем фокусе P равна угловому спектру интенсивности за экраном.
            # Свободный ход до линзы меняет лишь фазу этого спектра.
            spectrum = np.fft.fftshift(np.fft.fft2(modulated, norm="ortho"))
            probability = abs(spectrum)**2
            np.testing.assert_allclose(probability.sum(), 1., atol=1e-12, rtol=0)
            sums[idx] += probability
            if count == 1:
                detected = setup.detect(modulated)
                np.testing.assert_allclose(probability, abs(detected)**2, atol=1e-13, rtol=1e-10)
                if ratio == ratios[-1]:
                    sample = abs(detected)**2
                    output_k = schmidt_number(detected)
                    np.testing.assert_allclose(output_k, initial_k, rtol=1e-11, atol=0)
                    print(f"K после одного сильного экрана и оптики = {output_k:.8f}", flush=True)
        if count not in checkpoints:
            continue
        if count >= 32:
            stable = True
            for ratio, summed, first in zip(ratios[1:], sums, first_half):
                mean = summed / count
                second = (summed - first) / (count // 2)
                first_mean = first / (count // 2)
                _, width, rho = coincidence_metrics(mean, x)
                _, width_a, rho_a = coincidence_metrics(first_mean, x)
                _, width_b, rho_b = coincidence_metrics(second, x)
                tv = np.abs(first_mean - second).sum() / 2
                rel_width = abs(width_b - width_a) / width
                delta_rho = abs(rho_b - rho_a)
                stable &= tv <= 0.05 and rel_width <= 0.05 and delta_rho <= 0.005
                history.append((count, ratio, w / ratio, width * 1e6, rho, tv, rel_width, delta_rho))
            stable_comparisons = stable_comparisons + 1 if stable else 0
            print(f"{count} экранов на силу, последовательных проверок в допуске "
                  f"{stable_comparisons}/2", flush=True)
            if stable_comparisons >= 2:
                break
        first_half = sums.copy()

    maps = [reference_map, *(sums / count)]
    save_figures(results_dir / "figures", x * 1e3, ratios, maps, sample, count)
    data_dir = results_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(data_dir / "09_coincidences.npz", x_m=x, w_over_r0=ratios,
                        mean_probability=np.asarray(maps, dtype=np.float32),
                        single_screen_probability=sample.astype(np.float32),
                        w_m=w, seed=seed, screens_per_strength=count)
    with (data_dir / "09_correlations.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(("screens", "w_over_r0", "r0_m", "conditional_sd_um", "pearson_r",
                         "half_map_tv", "half_width_relative_difference", "half_pearson_difference"))
        writer.writerow((0, 0, "inf", control_width * 1e6, control_rho, "", "", ""))
        writer.writerows(history)
    if stable_comparisons < 2:
        print("Достигнут предел числа экранов. Критерий сходимости ещё не выполнен.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-screens", type=int, default=4096, help="Предел выборки, степень двух ≥ 32")
    parser.add_argument("--seed", type=int, default=90210, help="Начальное состояние генератора")
    parser.add_argument("--results-dir", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    args = parser.parse_args()
    if args.max_screens < 32 or args.max_screens & (args.max_screens - 1) or args.seed < 0:
        parser.error("Ожидается степень двух ≥ 32 для --max-screens и неотрицательный --seed.")
    run(args.max_screens, args.seed, args.results_dir)


if __name__ == "__main__":
    main()
