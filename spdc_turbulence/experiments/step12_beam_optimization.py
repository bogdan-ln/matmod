"""Сравнить телескоп перед экраном и геометрию волокон при одном физическом r₀."""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.step11_fiber_collection import sample_phase, write_table
from experiments.step12_parameter_sweep import load_settings
from src.fiber_modes import StepIndexFiber, guided_modes
from src.statistics import mean_interval


def collection_scan(model, base, displacements, phase):
    fixed = model.backwards(base, phase).conj()
    partner = model.source @ fixed
    values = [np.sum(abs(fixed.T @ partner) ** 2)]
    for receiver in displacements:
        moved = model.backwards(receiver, phase).conj()
        values.append(np.sum(abs(moved.T @ partner) ** 2))
    values = np.array(values)
    if np.any(values < 0) or np.any(values > 1):
        raise ArithmeticError("Вероятность сбора вне [0, 1].")
    return values


def run(cfg, directory):
    full = cfg.setup(cfg.photon_grid)
    rows = []
    # A perfect image relay changes the spatial scale at the screen. It does
    # not change the pump or the BBO state. Set r0 to the original screen waist.
    offsets = np.array([0.0, 25.0, 50.0]) * 1e-6
    cases = [(s, cfg.core_m, cfg.na) for s in (0.75, 1.0, 1.5)]
    cases += [(1.0, cfg.core_m * r, cfg.na) for r in (0.72, 1.2)]
    cases += [(1.0, cfg.core_m, cfg.na * r) for r in (0.68, 1.28)]
    for scale, radius, na in cases:
        model = cfg.collection(scale=scale, radius=radius, nas=[na])
        fiber = StepIndexFiber(radius, na, full.wavelength)
        base = model.incident[na]
        shifted = [model.to_screen(guided_modes(fiber, model.x, (d, 0))) for d in offsets[1:]]
        control = collection_scan(model, base, shifted, 0 * model.pre.real)
        values = []
        for index in range(1, cfg.screens + 1):
            phase = sample_phase(model, full, cfg.screen(full, index))
            values.append(collection_scan(model, base, shifted, phase))
        for offset, p0, sample in zip(offsets, control, np.array(values).T):
            p, se, lo, hi = mean_interval(sample)
            rows.append(
                dict(
                    beam_scale=scale,
                    w_m=scale * full.w,
                    r0_m=full.w,
                    gamma=scale,
                    radius_um=radius * 1e6,
                    na=na,
                    x_A_um=offset * 1e6,
                    modes=base.shape[-1],
                    screens=len(sample),
                    control_eta_pair=p0,
                    eta_pair=p,
                    se=se,
                    ci_low=lo,
                    ci_high=hi,
                    relative_to_control=p / p0,
                    half_sample_relative_change=abs(sample[: len(sample) // 2].mean() / p - 1),
                )
            )
        print(f"Увеличение {scale:g}, a={radius * 1e6:g} мкм, NA={na:g}", flush=True)
    directory.mkdir(parents=True, exist_ok=True)
    write_table(directory / "beam_optimization.csv", rows)


def plot(cfg, directory):
    rows = np.atleast_1d(np.genfromtxt(directory / "beam_optimization.csv", delimiter=",", names=True))
    fig, (ax, geo) = plt.subplots(1, 2, figsize=(10.4, 4.2), layout="constrained")
    sel = rows[
        np.isclose(rows["radius_um"], cfg.core_m * 1e6)
        & np.isclose(rows["na"], cfg.na)
        & (rows["x_A_um"] == 0)
    ]
    ax.plot(sel["gamma"], 100 * sel["control_eta_pair"], "s--", label="Телескоп, без экрана")
    ax.errorbar(
        sel["gamma"],
        100 * sel["eta_pair"],
        100 * sel["se"],
        fmt="o-",
        capsize=3,
        label="Телескоп, постоянный r₀",
    )
    if (directory / "summary.csv").exists():
        main = np.genfromtxt(directory / "summary.csv", delimiter=",", names=True)
        ax.plot(main["gamma"], 100 * main["eta_pair"], ".-", label="Постоянный пучок, меняем r₀")
    ax.set(xlabel="w/r₀ (для контроля — увеличение телескопа)", ylabel="Совместный сбор, %")
    ax.legend(fontsize="small")
    for row in rows[(rows["beam_scale"] == 1) & (rows["x_A_um"] == 0)]:
        curve = rows[
            (rows["beam_scale"] == 1)
            & (rows["radius_um"] == row["radius_um"])
            & (rows["na"] == row["na"])
        ]
        geo.errorbar(
            curve["x_A_um"],
            100 * curve["eta_pair"],
            100 * curve["se"],
            fmt="o-",
            capsize=3,
            label=f"{row['radius_um']:.0f} мкм, {row['na']:.3f}",
        )
    geo.set(xlabel="Смещение A, мкм (B в центре)", ylabel="Совместный сбор при w/r₀ = 1, %")
    geo.legend(title="Радиус, NA", fontsize="small")
    for panel in (ax, geo):
        panel.grid(alpha=0.25)
    plots = directory / "plots"
    plots.mkdir(exist_ok=True)
    fig.savefig(plots / "12_beam_optimization.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    path = args.config or args.results_dir / "config.json"
    cfg = load_settings(path if path.is_file() else None) if not args.config else load_settings(path)
    if not args.plot_only:
        run(cfg, args.results_dir)
    plot(cfg, args.results_dir)
