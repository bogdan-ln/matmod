"""Корреляции и EPR-критерий для выходной амплитуды эксперимента 9."""

import argparse
import csv
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
import numpy as np
from scipy.constants import hbar

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.quantum_metrics import distribution_metrics, epr_ratio, joint_probability, momentum_amplitude
from src.biphoton_propagation import position_amplitude
from src.entanglement import schmidt_number
from src.spdc_turbulence import BiphotonSetup


def measure(kind, count, ratio, px, pq, setup, screen_index=None, **checks):
    mx = distribution_metrics(px, setup.x)
    mq = distribution_metrics(pq, setup.q)
    vx, vq = mx.inference_variance, mq.inference_variance
    return dict(kind=kind, screens=count, screen_index=screen_index, w_over_r0=ratio,
                rho_x=mx.pearson, rho_q=mq.pearson,
                var_inf_x_m2=vx, var_inf_q_m_neg2=vq, var_inf_p_SI=hbar**2 * vq,
                product_xp_SI=vx * (hbar**2 * vq), epr_ratio=epr_ratio(vx, vq), **checks)


def probabilities(psi):
    return joint_probability(psi), joint_probability(momentum_amplitude(psi))


def source_metrics(setup):
    """Тот же свидетель в плоскости выхода BBO, до свободного хода и оптики."""
    px = joint_probability(position_amplitude(setup.psi_q))
    return measure("source", 0, 0., px, joint_probability(setup.psi_q), setup)


def calculate(archive, data_dir, screens=None):
    with np.load(archive) as stage9:
        x_recorded = stage9["x_m"]
        setup = BiphotonSetup(x_recorded.size)
        recorded = int(stage9["screens_per_strength"])
        seed = int(stage9["seed"])
        np.testing.assert_allclose(setup.x, x_recorded, atol=0)
        np.testing.assert_array_equal(setup.ratios, stage9["w_over_r0"])
        np.testing.assert_allclose(setup.w, stage9["w_m"], rtol=1e-12)
        archived_x = stage9["mean_probability"]
        archived_single = stage9["single_screen_probability"]
    count = recorded if screens is None else screens
    if count < 2 or count % 2:
        raise ValueError("Для сравнения двух выборок нужно положительное чётное число экранов ≥ 2.")
    ratios = setup.ratios
    control_x, control_q = probabilities(setup.reference)
    np.testing.assert_allclose(control_x, archived_x[0], rtol=1e-6, atol=1e-14)
    k_before = schmidt_number(setup.at_screen)
    k_control = schmidt_number(setup.reference)
    np.testing.assert_allclose(k_control, k_before, rtol=1e-11)
    rows = [measure("control", 0, 0., control_x, control_q, setup,
                    K_before=k_before, K_screen=k_before, K_detector=k_control)]
    print(f"Контроль: R_EPR = {rows[0]['epr_ratio']:.6g}, K = {k_before:.8f}", flush=True)
    rows.append(source_metrics(setup))

    sums_x = np.zeros((len(ratios) - 1, *control_x.shape))
    sums_q = np.zeros_like(sums_x)
    rng = np.random.default_rng(seed)
    for index in range(1, count + 1):
        profile = setup.screen_profile(rng)
        for j, ratio in enumerate(ratios[1:]):
            modulated = setup.modulate(profile, ratio)
            detected = setup.detect(modulated)
            px, pq = probabilities(detected)
            sums_x[j] += px
            sums_q[j] += pq
            if index <= 3:
                k_screen, k_out = schmidt_number(modulated), schmidt_number(detected)
                np.testing.assert_allclose([k_screen, k_out], k_before, rtol=1e-11)
                rows.append(measure("single", 1, ratio, px, pq, setup, screen_index=index,
                                    K_before=k_before, K_screen=k_screen, K_detector=k_out))
            if index == 1 and j == len(sums_x) - 1:
                sample_x, sample_q = px, pq
                np.testing.assert_allclose(px, archived_single, rtol=1e-6, atol=1e-14)
        if index == count // 2:
            first_x, first_q = sums_x.copy(), sums_q.copy()
        if index % 256 == 0:
            print(f"Обработано {index}/{count} экранов для каждой силы", flush=True)

    for j, ratio in enumerate(ratios[1:]):
        # Две независимые половины для проверки чувствительности R к числу экранов.
        rows.append(measure("first_half", count // 2, ratio, first_x[j], first_q[j], setup))
        rows.append(measure("second_half", count // 2, ratio, sums_x[j] - first_x[j],
                            sums_q[j] - first_q[j], setup))
        rows.append(measure("ensemble", count, ratio, sums_x[j], sums_q[j], setup))
    mean_x = np.array([control_x, *(sums_x / count)])
    mean_q = np.array([control_q, *(sums_q / count)])
    if count == recorded:
        np.testing.assert_allclose(mean_x, archived_x, atol=1e-14, rtol=1e-6)
    data_dir.mkdir(exist_ok=True, parents=True)
    with (data_dir / "10_correlations.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(data_dir / "10_distributions.npz", x_m=setup.x, q_per_m=setup.q,
                        w_over_r0=ratios, seed=seed, screens_per_strength=count,
                        mean_x=mean_x.astype("float32"), mean_q=mean_q.astype("float32"),
                        single_x=sample_x.astype("float32"), single_q=sample_q.astype("float32"))
    for row in rows:
        if row["kind"] in ("control", "ensemble"):
            print(f"w/r0 = {row['w_over_r0']:g}, ρx = {row['rho_x']:.5f}, "
                  f"ρq = {row['rho_q']:.5f}, R_EPR = {row['epr_ratio']:.5f}")


def plot_distributions(data, figures):
    ratios = data["w_over_r0"]
    count = int(data["screens_per_strength"])
    fig, axes = plt.subplots(2, 3, figsize=(11.8, 7.2), layout="constrained", sharex="row", sharey="row")
    profiles, panels = plt.subplots(2, 2, figsize=(9.6, 6.7), layout="constrained")
    titles = ["Без экрана", f"Один экран, $w/r_0={ratios[-1]:g}$",
              f"Среднее, $w/r_0={ratios[-1]:g}$"]
    for row, (basis, coord, unit, density_unit) in enumerate([
        ("x", data["x_m"] * 1e3, "мм", "мм⁻²"),
        ("q", data["q_per_m"] / 1e3, "мм⁻¹", "мм²"),
    ]):
        mean = data[f"mean_{basis}"]
        maps = [mean[0], data[f"single_{basis}"], mean[-1]]
        step = coord[1] - coord[0]
        bounds = (coord[0] - step / 2, coord[-1] + step / 2)
        scale = PowerNorm(0.5, vmin=0, vmax=max(p.max() for p in maps) / step**2)
        for col, (p, title) in enumerate(zip(maps, titles)):
            ax = axes[row, col]
            image = ax.imshow(p / step**2, extent=(*bounds, *bounds), origin="lower",
                              cmap="inferno", norm=scale, interpolation="nearest")
            ax.set_xlabel(f"${basis}_s$, {unit}")
            if row == 0:
                ax.set_title(title)
            metrics = distribution_metrics(p.astype(float), coord)
            for panel, mass in zip(panels[row], [metrics.marginal_s, metrics.conditional_s_given_i[len(coord) // 2]]):
                panel.plot(coord, mass / step, label=title, linewidth=1.5)
        axes[row, 0].set_ylabel(f"${basis}_i$, {unit}")
        fig.colorbar(image, ax=axes[row], shrink=.85, label=f"Плотность, {density_unit}")
        for ax in panels[row]:
            ax.set(xlabel=f"${basis}_s$, {unit}", ylabel="Плотность, " + ("мм⁻¹" if row == 0 else "мм"))
            ax.grid(alpha=.2)
        panels[row, 0].set_title(f"Маргинальное распределение ${basis}_s$")
        panels[row, 1].set_title(f"Условный профиль при ${basis}_i=0$")
        if basis == "x":
            panels[row, 1].set_xlim(-.35, .35)
    panels[0, 0].legend(fontsize="small")
    fig.suptitle(f"Совпадения в двух базисах плоскости детекторов · {count} экранов")
    fig.savefig(figures / "10_joint_distributions.png", dpi=180)
    profiles.savefig(figures / "10_profiles.png", dpi=180)
    plt.close(fig)
    plt.close(profiles)


def plot_metrics(rows, figures):
    control = next(r for r in rows if r["kind"] == "control")
    source = next(r for r in rows if r["kind"] == "source")
    averaged = [control] + [r for r in rows if r["kind"] == "ensemble"]
    single = [r for r in rows if r["kind"] == "single"]
    first = [control] + [r for r in single if int(r["screen_index"]) == 1]
    ratios = [float(r["w_over_r0"]) for r in averaged]
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 6.4), layout="constrained", sharex=True)
    for ax, key, label, factor in zip(axes.flat,
            ("rho_x", "rho_q", "var_inf_x_m2", "var_inf_q_m_neg2"),
            (r"$\rho(x_s,x_i)$", r"$\rho(q_s,q_i)$", r"$\Delta_{\rm inf}x_s$, мкм",
             r"$\Delta_{\rm inf}q_s$, мм$^{-1}$"), (1, 1, 1e6, 1e-3)):
        for sample, style, title in ((first, "s--", "Один экран"), (averaged, "o-", "Ансамбль")):
            values = np.array([float(r[key]) for r in sample])
            if key.startswith("var"):
                values = factor * np.sqrt(values)
            ax.plot(ratios, values, style, label=title)
        ax.set(ylabel=label, xticks=ratios)
        ax.ticklabel_format(useOffset=False, axis="y")
        ax.grid(alpha=.2)
    axes[0, 0].legend()
    for ax in axes[-1]:
        ax.set_xlabel(r"$w/r_0$")
    fig.savefig(figures / "10_correlations.png", dpi=180)
    plt.close(fig)

    fig, (epr, schmidt) = plt.subplots(1, 2, figsize=(10.5, 4.1), layout="constrained")
    for sample, style, title in ((first, "s--", "Один экран"), (averaged, "o-", "Ансамбль")):
        epr.semilogy(ratios, [float(r["epr_ratio"]) for r in sample], style, label=title)
    epr.scatter([0], [float(source["epr_ratio"])], marker="D", color="tab:green", label="Выход BBO")
    epr.axhline(1., color="black", linestyle=":", label="Порог EPR")
    epr.set(title="Критерий Рида у источника и детекторов", xlabel=r"$w/r_0$", xticks=ratios,
            ylabel=r"$4\,\Delta_{\rm inf}^2 x_s\,\Delta_{\rm inf}^2 p_s / \hbar^2$")
    epr.legend()
    keys = ["K_before", "K_screen", "K_detector"]
    ks = np.array([[float(r[key]) for key in keys] for r in single])
    schmidt.plot([0, 1, 2], ks.T, "o-", color="tab:blue", alpha=.5)
    schmidt.set(title="Чистые состояния по отдельным экранам", ylabel="Число Шмидта K",
                xticks=[0, 1, 2], xticklabels=["До экрана", "За экраном", "У детекторов"],
                ylim=(0, 1.25 * ks.max()))
    schmidt.text(.5, .54, f"K = {ks[0, 0]:.6f}\nмакс. |ΔK| = {np.abs(ks - ks[:, :1]).max():.1e}",
                 ha="center", transform=schmidt.transAxes)
    for ax in (epr, schmidt):
        ax.grid(alpha=.2)
    fig.savefig(figures / "10_epr_schmidt.png", dpi=180)
    plt.close(fig)


def render(results):
    figures = results / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    with np.load(results / "data/10_distributions.npz") as data:
        plot_distributions(data, figures)
    with (results / "data/10_correlations.csv").open(encoding="utf-8") as table:
        plot_metrics(list(csv.DictReader(table)), figures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage9", type=Path, default=ROOT / "results/data/09_coincidences.npz")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--screens", type=int, help="Чётная выборка. По умолчанию — число экранов этапа 9.")
    parser.add_argument("--plot-only", action="store_true", help="Воссоздать графики по сохранённым данным")
    args = parser.parse_args()
    if not args.plot_only:
        calculate(args.stage9, args.results_dir / "data", args.screens)
    render(args.results_dir)


if __name__ == "__main__":
    main()
