"""Монте-Карло: сбор мощности, смещение центра и средние карты пучка."""

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src import config
from src.gaussian_beam import gaussian_field_2d, intensity
from src.metrics import beam_centroid, collected_power
from src.propagation import propagate_2d
from src.turbulence import (
    apply_phase_screen, kolmogorov_structure_function, kolmogorov_tilt_variance,
    phase_psd, phase_screen, phase_structure_function,
    von_karman_structure_function,
)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(samples, r0, reference_center):
    eta = np.array([row["eta"] for row in samples])
    offsets_squared = np.array([
        (row["xc_m"] - reference_center[0])**2
        + (row["yc_m"] - reference_center[1])**2 for row in samples
    ])
    M = len(samples)
    wander = np.sqrt(offsets_squared.mean())
    wander_se = offsets_squared.std(ddof=1) / np.sqrt(M) / (2 * wander) if wander else 0.0
    return {
        "r0_m": r0, "w0_over_r0": config.BEAM_WAIST / r0, "M": M,
        "eta_mean": float(eta.mean()), "eta_std": float(eta.std(ddof=1)),
        "eta_se": float(eta.std(ddof=1) / np.sqrt(M)),
        "sigma_wander_m": float(wander), "sigma_wander_se_m": float(wander_se),
        "mean_xc_m": float(np.mean([row["xc_m"] for row in samples])),
        "mean_yc_m": float(np.mean([row["yc_m"] for row in samples])),
        "max_power_error": max(row["relative_power_error"] for row in samples),
        "max_edge_power_fraction": max(row["edge_power_fraction"] for row in samples),
    }


def convergence_row(samples, r0, reference_center):
    """100 и 200 вложены: ошибка их разности учитывает эту зависимость."""
    eta = np.array([row["eta"] for row in samples[:200]])
    r2 = np.array([
        (row["xc_m"] - reference_center[0])**2
        + (row["yc_m"] - reference_center[1])**2 for row in samples[:200]
    ])
    eta_delta = eta.mean() - eta[:100].mean()
    eta_delta_se = 0.5 * np.sqrt(eta[:100].var(ddof=1) / 100 + eta[100:].var(ddof=1) / 100)
    sigma100, sigma200 = np.sqrt(r2[:100].mean()), np.sqrt(r2.mean())
    derivative_a = 1 / (4 * sigma200) - 1 / (2 * sigma100)
    derivative_b = 1 / (4 * sigma200)
    sigma_delta_se = np.sqrt(
        derivative_a**2 * r2[:100].var(ddof=1) / 100
        + derivative_b**2 * r2[100:].var(ddof=1) / 100
    )
    return {
        "r0_m": r0, "w0_over_r0": config.BEAM_WAIST / r0,
        "eta_100": float(eta[:100].mean()), "eta_200": float(eta.mean()),
        "eta_delta": float(eta_delta), "eta_delta_se": float(eta_delta_se),
        "eta_delta_in_se": float(eta_delta / eta_delta_se),
        "sigma_100_m": float(sigma100), "sigma_200_m": float(sigma200),
        "sigma_delta_se_m": float(sigma_delta_se),
        "sigma_delta_in_se": float((sigma200 - sigma100) / sigma_delta_se),
    }


def validate_padding(samples, initial, N, dx, L0, z, radius, levels, data_dir):
    """Проверить границы на трёх реализациях с наибольшей мощностью у края."""
    selected = sorted(samples, key=lambda row: row["edge_power_fraction"], reverse=True)[:3]
    rows = []
    maximum_center_change, maximum_eta_change = 0.0, 0.0
    for sample in selected:
        phase = phase_screen(N, dx, sample["r0_m"], L0, seed=sample["seed"], subharmonics=levels)
        field = apply_phase_screen(initial, phase)
        results = {}
        for factor in (1, 2, 4):
            padding = (N * factor - N) // 2
            x = (np.arange(N * factor) - N * factor // 2) * dx
            X, Y = np.meshgrid(x, x)
            profile = intensity(propagate_2d(
                np.pad(field, ((padding, padding), (padding, padding))),
                dx, config.WAVELENGTH, z,
            ))
            center = beam_centroid(profile, X, Y)
            eta = collected_power(profile, X, Y, radius)
            results[factor] = (np.array(center), eta)
            rows.append({"r0_m": sample["r0_m"], "realization": sample["realization"],
                         "seed": sample["seed"], "padding_factor": factor,
                         "xc_m": center[0], "yc_m": center[1], "eta": eta})
        maximum_center_change = max(maximum_center_change, float(np.linalg.norm(results[4][0] - results[2][0])))
        maximum_eta_change = max(maximum_eta_change, abs(results[4][1] - results[2][1]))
    write_csv(data_dir / "06_padding_check.csv", rows)
    result = {"cases": len(selected), "max_center_change_2_to_4_m": maximum_center_change,
              "max_eta_change_2_to_4": maximum_eta_change}
    print(f"Проверка дополнения нулями: {json.dumps(result, ensure_ascii=False)}", flush=True)
    return result


def discrete_structure(N, dx, r0, L0, rho, levels):
    """Ожидание D_phi для дискретной квадратуры генератора, без выборочного шума."""
    df = 1 / (N * dx)
    fx, fy = np.meshgrid(np.fft.fftfreq(N, dx), np.fft.fftfreq(N, dx))
    psd = phase_psd(fx**2 + fy**2, r0, L0)
    expected = np.array([2 * np.sum(psd * (1 - np.cos(2 * np.pi * fx * r))) * df**2 for r in rho])
    for level in range(1, levels + 1):
        spacing = df / 3**level
        fx, fy = np.meshgrid(np.arange(-1, 2) * spacing, np.arange(-1, 2) * spacing)
        psd = phase_psd(fx**2 + fy**2, r0, L0)
        expected += np.array([
            4 * np.sum(psd * np.sin(np.pi * fx * r)**2) * spacing**2 for r in rho
        ])
    if levels and L0 is None:
        expected += kolmogorov_tilt_variance(df, r0, levels) * rho**2
    return expected


def validate_screens(N, dx, L0, levels, sequences, figures_dir, data_dir):
    r0 = 1e-3
    shifts = np.array([1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128])
    rho = shifts * dx
    estimates_fft, estimates_sub = [], []
    for index, sequence in enumerate(sequences, 1):
        seed = int(sequence.generate_state(1, dtype=np.uint64)[0])
        base = phase_screen(N, dx, r0, L0, seed=seed)
        corrected = phase_screen(N, dx, r0, L0, seed=seed, subharmonics=levels)
        estimates_fft.append(phase_structure_function(base, shifts))
        estimates_sub.append(phase_structure_function(corrected, shifts))
        if index % 50 == 0:
            print(f"Структурная функция: {index}/{len(sequences)} экранов", flush=True)
    if L0 is None:
        theory = kolmogorov_structure_function(rho, r0)
        spectrum = "Колмогоров"
    else:
        theory = von_karman_structure_function(rho, r0, L0)
        spectrum = f"Фон Карман, L₀ = {L0 * 1e3:g} мм"
    predicted = discrete_structure(N, dx, r0, L0, rho, levels)
    estimates_fft, estimates_sub = np.asarray(estimates_fft), np.asarray(estimates_sub)
    mean_fft, mean_sub = estimates_fft.mean(axis=0), estimates_sub.mean(axis=0)
    se_fft = estimates_fft.std(axis=0, ddof=1) / np.sqrt(len(sequences))
    se_sub = estimates_sub.std(axis=0, ddof=1) / np.sqrt(len(sequences))
    rows = [
        {"rho_m": float(r), "theory_rad2": float(a), "discrete_expected_rad2": float(b),
         "fft_mean_rad2": float(c), "fft_se_rad2": float(d),
         "subharmonic_mean_rad2": float(e), "subharmonic_se_rad2": float(f)}
        for r, a, b, c, d, e, f in zip(rho, theory, predicted, mean_fft, se_fft, mean_sub, se_sub)
    ]
    write_csv(data_dir / "06_structure_function.csv", rows)
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    ax.loglog(rho * 1e3, theory, "k-", label="Непрерывная теория")
    for mean, se, label in (
        (mean_fft, se_fft, "Только FFT"), (mean_sub, se_sub, f"FFT + {levels} уровня субгармоник")
    ):
        line, = ax.loglog(rho * 1e3, mean, "o-", markersize=3, label=label)
        ax.fill_between(rho * 1e3, np.maximum(mean - 1.96 * se, 1e-30), mean + 1.96 * se,
                        color=line.get_color(), alpha=0.15)
    ax.axvline(config.BEAM_WAIST * 1e3, color="grey", linestyle=":", label="Начальный радиус w₀")
    ax.set(xlabel="Расстояние ρ, мм", ylabel="Dφ(ρ), рад²",
           title=f"Структурная функция: {spectrum}, r₀ = 1 мм, M = {len(sequences)}")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.savefig(figures_dir / "06_structure_function.png", dpi=180)
    plt.close(fig)
    resolved = (rho >= 4 * dx) & (rho <= 2 * config.BEAM_WAIST)
    result = {
        "screens": len(sequences), "rho_min_m": float(rho[resolved].min()),
        "rho_max_m": float(rho[resolved].max()),
        "max_quadrature_relative_error": float(np.max(np.abs(predicted[resolved] / theory[resolved] - 1))),
        "max_sample_relative_error": float(np.max(np.abs(mean_sub[resolved] / theory[resolved] - 1))),
        "max_sample_error_in_se": float(np.max(np.abs(mean_sub[resolved] - predicted[resolved]) / se_sub[resolved])),
    }
    print(f"Проверка Dφ на масштабе 4dx…2w₀: {json.dumps(result, ensure_ascii=False)}", flush=True)
    if result["max_quadrature_relative_error"] > 0.05:
        raise RuntimeError("Спектральная квадратура Dφ отличается от теории более чем на 5%; увеличьте число субгармоник.")
    return result


def plot_results(summary, maps, reference, x, counts, eta_reference, convergence, figures_dir):
    for column, error, scale, ylabel, filename in (
        ("eta_mean", "eta_se", 1, "Средняя доля собранной мощности η", "06_collected_power.png"),
        ("sigma_wander_m", "sigma_wander_se_m", 1e3, "Среднеквадратичное смещение центра, мм", "06_beam_wander.png"),
    ):
        fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
        for M in counts:
            rows = [row for row in summary if row["M"] == M]
            ax.errorbar([row["w0_over_r0"] for row in rows], [row[column] * scale for row in rows],
                        yerr=[t.ppf(0.975, M - 1) * row[error] * scale for row in rows],
                        fmt="o-", capsize=4, label=f"M = {M}, интервал ≈95%")
        if column == "eta_mean":
            ax.axhline(eta_reference, color="grey", linestyle="--", label="Без турбулентности")
            ax.set_ylim(0, 1)
        else:
            ax.set_ylim(bottom=0)
        ax.set(xlabel=r"$w_0/r_0$", ylabel=ylabel, title="Монте-Карло: экран и распространение на 0.5 м")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.savefig(figures_dir / filename, dpi=180)
        plt.close(fig)

    dx = x[1] - x[0]
    extent = ((x[0] - dx / 2) * 1e3, (x[-1] + dx / 2) * 1e3) * 2
    largest = counts[-1]
    profiles = [reference, *maps[largest]]
    labels = ["Без турбулентности", *[
        f"r₀ = {row['r0_m'] * 1e3:g} мм; w₀/r₀ = {row['w0_over_r0']:g}"
        for row in summary if row["M"] == largest
    ]]
    maximum = max(profile.max() for profile in profiles)
    fig, axes = plt.subplots(2, 3, figsize=(12, 8), sharex=True, sharey=True, layout="constrained")
    for ax, profile, label in zip(axes.flat, profiles, labels):
        image = ax.imshow(profile, origin="lower", extent=extent, cmap="inferno", vmin=0, vmax=maximum)
        ax.set(title=label, xlabel="x, мм", ylabel="y, мм", xlim=(-2.5, 2.5), ylim=(-2.5, 2.5))
    fig.suptitle(f"Средняя интенсивность: M = {largest}, общая цветовая шкала")
    fig.colorbar(image, ax=axes.ravel().tolist(), label="I, отн. ед.")
    fig.savefig(figures_dir / "06_mean_intensity.png", dpi=180)
    plt.close(fig)

    if convergence:
        fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
        ratios = [row["w0_over_r0"] for row in convergence]
        ax.plot(ratios, [row["eta_delta_in_se"] for row in convergence], "o-", label="Средняя собранная мощность")
        ax.plot(ratios, [row["sigma_delta_in_se"] for row in convergence], "s-", label="Среднеквадратичное смещение")
        ax.axhspan(-1.96, 1.96, color="grey", alpha=0.15, label="Диапазон ±1.96 SE разности")
        ax.axhline(0, color="grey", linewidth=1)
        ax.set(xlabel=r"$w_0/r_0$", ylabel="Разность оценок (200 − 100) / SE разности",
               title="Сравнение 100 и 200 реализаций с учётом вложенности выборок")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.savefig(figures_dir / "06_convergence.png", dpi=180)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kolmogorov", action="store_true", help="Включить спектр Колмогорова")
    parser.add_argument("--realizations", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--subharmonics", type=int, default=3)
    parser.add_argument("--padding-factor", type=int, choices=(1, 2, 4), default=2)
    args = parser.parse_args()
    if args.realizations < 2 or args.subharmonics < 0 or args.seed < 0:
        parser.error("Нужно не менее двух реализаций, неотрицательные seed и число субгармоник.")
    N = config.NUM_POINTS_2D
    phase_x = np.linspace(config.X_MIN, config.X_MAX, N, endpoint=False)
    dx = phase_x[1] - phase_x[0]
    phase_X, phase_Y = np.meshgrid(phase_x, phase_x)
    observation_N = N * args.padding_factor
    padding = (observation_N - N) // 2
    x = (np.arange(observation_N) - observation_N // 2) * dx
    X, Y = np.meshgrid(x, x)
    r0_values = (5e-3, 2e-3, 1e-3, 0.5e-3, 0.25e-3)
    L0 = None if args.kolmogorov else 50e-3
    z, receiver_radius = 0.5, 0.5e-3
    counts = sorted({M for M in (100, 200, args.realizations) if M <= args.realizations})
    results_dir = PROJECT_ROOT / "results"
    if args.kolmogorov:
        results_dir = results_dir / "kolmogorov"
    data_dir = results_dir / "data"
    figures_dir = results_dir / "figures"
    data_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    groups = np.random.SeedSequence(args.seed).spawn(len(r0_values) + 1)
    structure_validation = validate_screens(
        N, dx, L0, args.subharmonics, groups[-1].spawn(args.realizations), figures_dir, data_dir,
    )

    initial = gaussian_field_2d(phase_X, phase_Y, config.BEAM_WAIST)
    initial_intensity = intensity(initial)
    initial_power = initial_intensity.sum() * dx**2
    reference = intensity(propagate_2d(
        np.pad(initial, ((padding, padding), (padding, padding))), dx, config.WAVELENGTH, z,
    ))
    reference_center = beam_centroid(reference, X, Y)
    eta_reference = collected_power(reference, X, Y, receiver_radius)
    edge_threshold = 0.8 * observation_N * dx / 2
    edge_mask = (np.abs(X) >= edge_threshold) | (np.abs(Y) >= edge_threshold)
    all_samples, summaries, convergence = [], [], []
    maps = {M: [] for M in counts}
    max_screen_error = 0.0
    for group, r0 in zip(groups, r0_values):
        samples = []
        accumulated = np.zeros((observation_N, observation_N))
        for m, sequence in enumerate(group.spawn(args.realizations), 1):
            seed = int(sequence.generate_state(1, dtype=np.uint64)[0])
            phase = phase_screen(N, dx, r0, L0, seed=seed, subharmonics=args.subharmonics)
            after_screen = apply_phase_screen(initial, phase)
            max_screen_error = max(max_screen_error, float(np.max(np.abs(intensity(after_screen) - initial_intensity))))
            profile = intensity(propagate_2d(
                np.pad(after_screen, ((padding, padding), (padding, padding))), dx, config.WAVELENGTH, z,
            ))
            xc, yc = beam_centroid(profile, X, Y)
            total = profile.sum()
            samples.append({
                "r0_m": r0, "realization": m, "seed": seed,
                "xc_m": xc, "yc_m": yc, "eta": collected_power(profile, X, Y, receiver_radius),
                "relative_power_error": float(abs(total * dx**2 / initial_power - 1)),
                "edge_power_fraction": float(profile[edge_mask].sum() / total),
            })
            accumulated += profile
            if m in counts:
                row = summarize(samples, r0, reference_center)
                summaries.append(row)
                maps[m].append(accumulated / m)
                print(f"r₀ = {r0 * 1e3:g} мм, M = {m}: η = {row['eta_mean']:.5f}, "
                      f"σ_wander = {row['sigma_wander_m'] * 1e3:.5f} мм", flush=True)
            elif m % 50 == 0:
                print(f"r₀ = {r0 * 1e3:g} мм: {m}/{args.realizations}", flush=True)
        all_samples.extend(samples)
        if args.realizations >= 200:
            convergence.append(convergence_row(samples, r0, reference_center))

    write_csv(data_dir / "06_monte_carlo_samples.csv", all_samples)
    write_csv(data_dir / "06_monte_carlo_summary.csv", summaries)
    if convergence:
        write_csv(data_dir / "06_monte_carlo_convergence.csv", convergence)
    padding_validation = validate_padding(
        all_samples, initial, N, dx, L0, z, receiver_radius, args.subharmonics, data_dir,
    )
    np.savez_compressed(
        data_dir / "06_mean_intensity.npz", x_m=x, r0_m=np.array(r0_values), counts=np.array(counts),
        mean_intensity=np.asarray([maps[M] for M in counts], dtype=np.float32),
        reference_intensity=reference.astype(np.float32),
    )
    metadata = {
        "spectrum": "kolmogorov" if args.kolmogorov else "von_karman",
        "N": N, "observation_N": observation_N, "padding_factor": args.padding_factor,
        "dx_m": float(dx), "wavelength_m": config.WAVELENGTH,
        "w0_m": config.BEAM_WAIST, "L0_m": L0, "z_m": z,
        "receiver_radius_m": receiver_radius, "master_seed": args.seed,
        "subharmonics": args.subharmonics, "realizations_per_r0": args.realizations,
        "counts": counts, "r0_values_m": list(r0_values), "reference_center_m": list(reference_center),
        "eta_reference": eta_reference, "max_screen_intensity_error": max_screen_error,
        "max_relative_power_error": max(row["relative_power_error"] for row in all_samples),
        "max_edge_power_fraction": max(row["edge_power_fraction"] for row in all_samples),
        "edge_threshold_m": float(edge_threshold),
        "mean_map_dtype": "float32; расчёты и накопление float64",
        "structure_validation": structure_validation,
        "padding_validation": padding_validation,
    }
    (data_dir / "06_monte_carlo_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    plot_results(summaries, maps, reference, x, counts, eta_reference, convergence, figures_dir)
    if not convergence:
        # После запуска на меньшем ансамбле не оставлять сравнение старого запуска.
        (data_dir / "06_monte_carlo_convergence.csv").unlink(missing_ok=True)
        (figures_dir / "06_convergence.png").unlink(missing_ok=True)
    print(f"Готово. Данные: {data_dir}; графики: {figures_dir}", flush=True)


if __name__ == "__main__":
    main()
