"""СПР → общий фазовый экран → измерение корреляций и сбор двумя волокнами."""

import argparse
import csv
import json
import sys
from dataclasses import asdict, dataclass
from itertools import pairwise
from pathlib import Path
from tempfile import NamedTemporaryFile

import matplotlib.pyplot as plt
import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.step11_fiber_collection import CircularCollection, sample_phase, write_table
from src.entanglement import schmidt_number
from src.fiber_modes import StepIndexFiber, guided_modes
from src.quantum_metrics import momentum_amplitude
from src.spdc_turbulence import BiphotonSetup
from src.statistics import (
    bootstrap_weights,
    fedorov_statistics,
    inference_moments,
    inference_variance,
    mean_interval,
    scan_widths,
)
from src.turbulence import (
    kolmogorov_structure_function, phase_screen, phase_structure_function, von_karman_structure_function,
)


@dataclass
class Settings:
    pump_m: float = 405e-9
    waist_m: float = 0.5e-3
    crystal_m: float = 0.005
    theta_deg: float | None = None
    source_to_screen_m: float = 0.015
    screen_to_lens_m: float = 0.010
    focal_m: float = 0.050
    relay_f1_m: float = 0.050
    relay_f2_m: float = 0.0125
    core_m: float = 25e-6
    na: float = 0.025
    scan_limit_m: float = 200e-6
    scan_points: int = 21
    outer_scale_m: float | None = 0.05  # None включает спектр Колмогорова.
    subharmonics: int = 3
    fiber_grid: int = 128
    photon_grid: int = 512
    gamma: tuple = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)
    r0_m: tuple | None = None
    screens: int = 128
    seed: int = 120405
    bootstrap: int = 1000
    detector_a: float = 1.0
    detector_b: float = 1.0
    pair_rate_hz: float | None = None
    # Relative numerical tolerances for the observables specified below.
    sampling_tolerance: float = 0.10
    grid_tolerance: float = 0.05

    def __post_init__(self):
        if self.screens < 2 or self.bootstrap < 2 or self.seed < 0:
            raise ValueError("Нужны минимум два экрана и две выборки bootstrap.")
        if self.scan_points < 3 or self.scan_points % 2 != 1 or self.scan_limit_m <= 0:
            raise ValueError("Скан должен включать центральную точку и оба края.")
        if not all(0 < e <= 1 for e in (self.detector_a, self.detector_b)):
            raise ValueError("Эффективности детекторов должны лежать в (0, 1].")
        if self.pair_rate_hz is not None and (
            not np.isfinite(self.pair_rate_hz) or self.pair_rate_hz < 0
        ):
            raise ValueError("Скорость генерации должна быть конечной и неотрицательной.")
        if (
            min(
                self.relay_f1_m,
                self.relay_f2_m,
                self.sampling_tolerance,
                self.grid_tolerance,
            )
            <= 0
        ):
            raise ValueError("Проверьте геометрию и допуски.")
        if self.outer_scale_m is not None and (
            not np.isfinite(self.outer_scale_m) or self.outer_scale_m <= 0
        ):
            raise ValueError("Внешний масштаб должен быть положительным и конечным либо null.")
        if self.r0_m is not None and any(
            r is not None and (not np.isfinite(r) or r <= 0) for r in self.r0_m
        ):
            raise ValueError("r0 в метрах должен быть положительным, null задаёт контроль.")

    def setup(self, n):
        return BiphotonSetup(
            n,
            wavelength=2 * self.pump_m,
            waist=self.waist_m,
            crystal_length=self.crystal_m,
            to_screen=self.source_to_screen_m,
            to_lens=self.screen_to_lens_m,
            focal=self.focal_m,
            theta=None if self.theta_deg is None else np.radians(self.theta_deg),
            outer_scale_m=self.outer_scale_m, subharmonics=self.subharmonics,
        )

    def collection(self, *, n=None, scale=1.0, radius=None, nas=None):
        n = self.fiber_grid if n is None else n
        return CircularCollection(
            n,
            self.relay_f2_m / self.relay_f1_m,
            self.core_m if radius is None else radius,
            [self.na] if nas is None else nas,
            setup=self.setup(n),
            beam_scale=scale,
        )

    def strengths(self, w):
        ratios = (
            np.array([0.0 if r is None else w / r for r in self.r0_m])
            if self.r0_m is not None
            else np.asarray(self.gamma)
        )
        if (
            ratios.ndim != 1
            or len(ratios) < 2
            or not np.isfinite(ratios).all()
            or ratios[0] != 0
            or np.any(np.diff(ratios) <= 0)
        ):
            raise ValueError("Силы должны начинаться с контроля 0 и возрастать.")
        return ratios

    def screen(self, full, index, size=None):
        size = len(full.x) if size is None else size
        if index == 0:
            return np.zeros((size, size))
        # Each index has its own independent stream. Matching indices across
        # strengths and geometries provide common random numbers for comparisons.
        seed = np.random.SeedSequence([self.seed, index])
        return phase_screen(
            size, full.dx, full.w, self.outer_scale_m, seed, subharmonics=self.subharmonics
        )


class ScanningReceivers:
    """Evaluate the same 4D source for circular LP-mode and ideal pixel receivers."""

    def __init__(self, model, cfg, centers):
        self.model = model
        self.centers = centers
        self.fiber = StepIndexFiber(cfg.core_m, cfg.na, model.setup.wavelength)
        self.eta_a, self.eta_b = cfg.detector_a, cfg.detector_b
        n = len(model.x)
        self.count = model.modes[cfg.na].shape[1]
        fields = np.column_stack([guided_modes(self.fiber, model.x, (x, 0.0)) for x in centers])
        self.lp = model.to_screen(fields)
        where = np.flatnonzero(abs(model.x) <= cfg.scan_limit_m + 1e-15)
        self.ideal_x = model.x[where]
        pixels = np.zeros((n * n, len(where)))
        pixels[n // 2 * n + where, np.arange(len(where))] = 1
        self.pixels = model.to_screen(pixels)

    def measure(self, phase):
        size, count = len(self.centers), self.count
        modes = self.model.backwards(self.lp, phase)
        bra = np.ascontiguousarray(modes.conj())
        partner = self.model.source @ bra
        # Different scan positions are separate measurement settings.
        coeff = bra.T @ partner
        pairs = (abs(coeff.reshape(size, count, size, count)) ** 2).sum(axis=(1, 3))
        eta = (abs(partner.reshape(-1, size, count)) ** 2).sum(axis=(0, 2))
        click = self.eta_a * eta - self.eta_a**2 * pairs.diagonal() / 4
        coincidences = 0.5 * self.eta_a * self.eta_b * pairs
        np.testing.assert_allclose(pairs, pairs.T, rtol=1e-10, atol=1e-14)
        pixels = self.model.backwards(self.pixels, phase).conj()
        other = self.model.source @ pixels
        middle = len(self.ideal_x) // 2
        single = (abs(other) ** 2).sum(axis=0)
        conditional = abs(pixels[:, middle] @ other) ** 2
        if (
            np.min(click) < 0
            or np.max(click) > 1
            or np.max(pairs) > 1
            or np.any(pairs[size // 2] > eta + 1e-12)
        ):
            raise ArithmeticError("Нарушены границы вероятностей регистрации.")
        return np.stack((click, coincidences[size // 2])), np.stack((single, conditional)), coincidences


def quantum_sample(setup, profile, gamma):
    psi = setup.detect(setup.modulate(profile, gamma))
    px, pq = abs(psi) ** 2, abs(momentum_amplitude(psi)) ** 2
    np.testing.assert_allclose([px.sum(), pq.sum()], 1.0, atol=2e-12, rtol=0)
    if gamma == 0:
        np.testing.assert_allclose(psi, setup.reference, atol=1e-13)
    moments = np.stack([inference_moments(px, setup.x), inference_moments(pq, setup.q)])
    return moments, schmidt_number(psi)


def calculate_group(cfg, full, receivers, gamma, path):
    count = cfg.screens if gamma else 1
    n = len(full.x)
    shifts = np.unique(
        np.maximum(1, np.rint(np.array([0.1, 0.25, 0.5, 1.0]) * full.w / full.dx).astype(int))
    )
    fiber, ideal, maps, moments, ks, structure = [], [], [], [], [], []
    for j in range(count):
        raw = cfg.screen(full, j + 1 if gamma else 0)
        phase = sample_phase(receivers.model, full, raw) * gamma ** (5 / 6)
        fscan, iscan, coincidences = receivers.measure(phase)
        mom, k = quantum_sample(full, raw[n // 2], gamma)
        fiber.append(fscan)
        ideal.append(iscan)
        maps.append(coincidences)
        moments.append(mom)
        ks.append(k)
        structure.append(phase_structure_function(raw, shifts) * gamma ** (5 / 3))
    # Ensemble moments suffice for EPR. Keep individual screens for paired bootstrap.
    with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as tmp:
        np.savez_compressed(
            tmp,
            gamma=gamma,
            x_m=receivers.centers,
            ideal_x_m=receivers.ideal_x,
            fiber=fiber,
            ideal=ideal,
            map=np.mean(maps, axis=0),
            moments=moments,
            k=ks,
            rho_m=shifts * full.dx,
            structure=structure,
        )
    Path(tmp.name).replace(path)


def load_settings(path):
    if path is None:
        return Settings()
    record = json.loads(path.read_text())
    return Settings(**record.get("parameters", record))


def acquire(cfg, directory):
    full = cfg.setup(cfg.photon_grid)
    model = cfg.collection()
    centers = np.linspace(-cfg.scan_limit_m, cfg.scan_limit_m, cfg.scan_points)
    receivers = ScanningReceivers(model, cfg, centers)
    ratios = cfg.strengths(full.w)
    directory.mkdir(parents=True, exist_ok=True)
    samples = directory / "samples"
    samples.mkdir(exist_ok=True)
    meta = dict(
        parameters=asdict(cfg),
        gamma=ratios.tolist(),
        w_m=full.w,
        photon_m=full.wavelength,
        angle_deg=float(np.degrees(full.theta)),
        source_mass_4d=model.mass,
        K_source_1d=schmidt_number(full.psi_q),
        guided_modes=receivers.count,
        numpy=np.__version__,
        scipy=scipy.__version__,
        python=sys.version.split()[0],
    )
    config_path = directory / "config.json"
    if config_path.exists():
        previous = load_settings(config_path)
        if json.dumps(asdict(previous), sort_keys=True) != json.dumps(asdict(cfg), sort_keys=True):
            raise ValueError("Этот каталог содержит другой эксперимент. Выберите новый --results-dir.")
    (directory / "config.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
    for j, gamma in enumerate(ratios):
        path = samples / f"group_{j:02}.npz"
        if path.exists():
            with np.load(path) as saved:
                expected = cfg.screens if gamma else 1
                if float(saved["gamma"]) == gamma and len(saved["fiber"]) == len(saved["k"]) == expected:
                    continue
        calculate_group(cfg, full, receivers, gamma, path)
        print(f"w/r0={gamma:g}, экранов {cfg.screens if gamma else 1}", flush=True)


def image_plane_variance(setup):
    # A thin phase screen preserves the near-field probability pointwise.
    return inference_variance(inference_moments(abs(setup.at_screen) ** 2, setup.x))


def epr_estimates(moments, setup, near_variance):
    """Screen image + Fourier plane; also return the conjugate pair from stage 10."""
    vx, vq = np.moveaxis(inference_variance(moments), -1, 0)
    k_over_f = 2 * np.pi / (setup.wavelength * setup.focal)
    var_far = vx * k_over_f**2
    return 4 * near_variance * var_far, 4 * vx * vq, var_far


def analyze(directory):
    meta = json.loads((directory / "config.json").read_text())
    cfg = Settings(**meta["parameters"])
    full = cfg.setup(cfg.photon_grid)
    near_var = image_plane_variance(full)
    summary, convergence, structure, profiles, check_k = [], [], [], [], []
    for index, gamma in enumerate(meta["gamma"]):
        with np.load(directory / "samples" / f"group_{index:02}.npz") as data:
            if float(data["gamma"]) != gamma:
                raise ValueError("Несовместимые значения силы экрана в config.json и NPZ.")
            fiber, ideal, moments = data["fiber"], data["ideal"], data["moments"]
            x, ix = data["x_m"] * 1e6, data["ideal_x_m"] * 1e6
            count, middle = len(fiber), len(x) // 2
            weights = bootstrap_weights(count, cfg.bootstrap, cfg.seed + 1729)
            ws, wc, rf, rf_lo, rf_hi = fedorov_statistics(x, fiber, weights)
            _, _, ri, ri_lo, ri_hi = fedorov_statistics(ix, ideal, weights)
            efficiency = 0.5 * cfg.detector_a * cfg.detector_b
            joint = fiber[:, 1, middle] / efficiency
            eta, se, eta_lo, eta_hi = mean_interval(joint)
            epr, detector_epr, var_far = epr_estimates(moments.mean(axis=0), full, near_var)
            boot = (weights @ moments.reshape(count, -1)).reshape(-1, *moments.shape[1:])
            epr_lo, epr_hi = np.quantile(epr_estimates(boot, full, near_var)[0], [0.025, 0.975])
            k = data["k"]
            if len(k) != count or count != (cfg.screens if gamma else 1):
                raise ValueError("Число реализаций в выборке расходится с конфигурацией.")
            np.testing.assert_allclose(k, meta["K_source_1d"], rtol=1e-11)
            check_k.extend(
                dict(gamma=gamma, screen=j + int(bool(gamma)), K_before=meta["K_source_1d"], K_after=v)
                for j, v in enumerate(k)
            )
            rate = cfg.pair_rate_hz
            summary.append(
                dict(
                    gamma=gamma,
                    screens=count,
                    w_m=full.w,
                    r0_m=full.w / gamma if gamma else "",
                    eta_pair=eta,
                    eta_se=se,
                    eta_lo95=eta_lo,
                    eta_hi95=eta_hi,
                    coincidence_per_pair=eta * efficiency,
                    C_true_Hz="" if rate is None else rate * eta * efficiency,
                    C_true_se_Hz="" if rate is None else rate * se * efficiency,
                    single_sd_um=ws,
                    conditional_sd_um=wc,
                    RF_fiber=rf,
                    RF_fiber_lo95=rf_lo,
                    RF_fiber_hi95=rf_hi,
                    RF_ideal=ri,
                    RF_ideal_lo95=ri_lo,
                    RF_ideal_hi95=ri_hi,
                    var_inf_near_m2=near_var,
                    var_inf_far_q_m_neg2=var_far,
                    F_EPR=epr,
                    EPR_lo95=epr_lo,
                    EPR_hi95=epr_hi,
                    F_EPR_detector_plane=detector_epr,
                    K_pure=k.mean(),
                    K_max_abs_drift=max(abs(k - meta["K_source_1d"])),
                )
            )
            for m in sorted({max(1, count // 4), max(1, count // 2), count}):
                f = scan_widths(x, fiber[:m].mean(axis=0))
                i = scan_widths(ix, ideal[:m].mean(axis=0))
                partial_epr = epr_estimates(moments[:m].mean(axis=0), full, near_var)[0]
                convergence.append(
                    dict(
                        gamma=gamma,
                        M=m,
                        eta_pair=joint[:m].mean(),
                        RF_fiber=f[0] / f[1],
                        RF_ideal=i[0] / i[1],
                        F_EPR=partial_epr,
                        max_relative_to_full=max(
                            abs(
                                np.array(
                                    [
                                        joint[:m].mean() / eta,
                                        f[0] / f[1] / rf,
                                        i[0] / i[1] / ri,
                                        partial_epr / epr,
                                    ]
                                )
                                - 1
                            )
                        ),
                    )
                )
            for rho, ds in zip(data["rho_m"], data["structure"].T):
                measured, err, _, _ = mean_interval(ds)
                r0 = full.w / gamma if gamma else np.inf
                vk = None
                if cfg.outer_scale_m is not None:
                    vk = float(von_karman_structure_function(rho, r0, cfg.outer_scale_m)) if gamma else 0.0
                structure.append(
                    dict(
                        gamma=gamma,
                        separation_m=rho,
                        D_measured=measured,
                        se=err,
                        D_Kolmogorov=float(kolmogorov_structure_function(rho, r0)) if gamma else 0.0,
                        D_von_Karman=vk,
                    )
                )
            for kind, axis, scan in (("MMF", x, fiber), ("pixel", ix, ideal)):
                singles, coincidence = scan.mean(axis=0)
                density = coincidence / (coincidence.sum() * (axis[1] - axis[0]))
                profiles.extend(
                    dict(gamma=gamma, receiver=kind, x_A_um=a, single=p, joint=q, conditional_per_um=d)
                    for a, p, q, d in zip(axis, singles, coincidence, density)
                )
    for name, rows in (
        ("summary", summary),
        ("convergence", convergence),
        ("structure", structure),
        ("profiles", profiles),
        ("schmidt", check_k),
    ):
        write_table(directory / f"{name}.csv", rows)


def verify_grid(cfg, directory):
    """Same physical screens at two resolutions, plus a finer collimator scan."""
    from scipy.ndimage import map_coordinates

    full = cfg.setup(cfg.photon_grid)
    fine = cfg.setup(2 * cfg.photon_grid)
    # A larger common screen, at the original physical phase sampling pitch.
    # This changes optical resolution without adding new high-frequency turbulence.
    cover = 2 * int(np.ceil(max(abs(fine.x)) / full.dx)) + 4
    ratios = cfg.strengths(full.w)
    rows = []
    paired_moments = {len(s.x): [] for s in (full, fine)}
    for screen, gamma in [(0, 0.0), (1, ratios[-1]), (2, ratios[-1]), (3, ratios[-1])]:
        raw = cfg.screen(full, screen, size=cover)
        for setup in (full, fine):
            idx = setup.x / full.dx + cover // 2
            line = map_coordinates(raw[cover // 2], [idx], order=3, mode="nearest")
            mom, k = quantum_sample(setup, line, gamma)
            epr = epr_estimates(mom, setup, image_plane_variance(setup))[0]
            if screen:
                paired_moments[len(setup.x)].append(mom)
            rows.append(
                dict(
                    screen=screen,
                    gamma=gamma,
                    observable="F_EPR",
                    grid=len(setup.x),
                    scan_points=0,
                    value=epr,
                )
            )
            rows.append(
                dict(
                    screen=screen, gamma=gamma, observable="K", grid=len(setup.x), scan_points=0, value=k
                )
            )
        for n in (cfg.fiber_grid, 2 * int(np.ceil(0.75 * cfg.fiber_grid))):
            model = cfg.collection(n=n)
            p = model.screen_x / full.dx + cover // 2
            phase = map_coordinates(raw, np.meshgrid(p, p, indexing="ij"), order=3) * gamma ** (5 / 6)
            centers = np.linspace(-cfg.scan_limit_m, cfg.scan_limit_m, 2 * cfg.scan_points - 1)
            receivers = ScanningReceivers(model, cfg, centers)
            f, i, m = receivers.measure(phase)
            for stride in (2, 1):
                widths = scan_widths(centers[::stride], f[:, ::stride])
                rows.append(
                    dict(
                        screen=screen,
                        gamma=gamma,
                        observable="RF_fiber",
                        grid=n,
                        scan_points=len(centers[::stride]),
                        value=widths[0] / widths[1],
                    )
                )
            widths = scan_widths(receivers.ideal_x, i)
            eta = m[len(centers) // 2, len(centers) // 2] * 2 / (cfg.detector_a * cfg.detector_b)
            for label, value in (("eta_pair", eta), ("RF_ideal", widths[0] / widths[1])):
                rows.append(
                    dict(
                        screen=screen, gamma=gamma, observable=label, grid=n, scan_points=0, value=value
                    )
                )
            if not screen:
                # Independent path: no turbulence, modal projection in source q-basis.
                u = model.modes[cfg.na] * (model.pre * model.post).ravel()[:, None]
                reference = np.sum(abs(u.conj().T @ (model.source @ u.conj())) ** 2)
                np.testing.assert_allclose(eta, reference, rtol=1e-10)
            del receivers, model
    for setup in (full, fine):
        ensemble = np.mean(paired_moments[len(setup.x)], axis=0)
        rows.append(
            dict(
                screen="ensemble",
                gamma=ratios[-1],
                observable="F_EPR",
                grid=len(setup.x),
                scan_points=0,
                value=epr_estimates(ensemble, setup, image_plane_variance(setup))[0],
            )
        )
    write_table(directory / "grid_check.csv", rows)


def validate(directory):
    """Compare nested sample sizes and matched physical fields at two resolutions."""
    cfg = load_settings(directory / "config.json")
    metrics = np.atleast_1d(np.genfromtxt(directory / "convergence.csv", delimiter=",", names=True))
    half = metrics[metrics["M"] == cfg.screens // 2]
    delta = max(half["max_relative_to_full"])
    rows = [
        dict(
            check="half_to_full_ensemble",
            relative_change=delta,
            tolerance=cfg.sampling_tolerance,
            passed=bool(delta <= cfg.sampling_tolerance),
        )
    ]
    with (directory / "grid_check.csv").open() as f:
        grid = list(csv.DictReader(f))
    for metric in ("eta_pair", "RF_ideal", "RF_fiber", "K", "F_EPR"):
        data = [r for r in grid if r["observable"] == metric]
        # The main EPR observable is evaluated from ensemble probabilities.
        screens = ("0", "ensemble") if metric == "F_EPR" else sorted({r["screen"] for r in data})
        changes = []
        for screen in screens:
            subset = [r for r in data if r["screen"] == screen]
            ordered = sorted(subset, key=lambda r: (int(r["grid"]), int(r["scan_points"])))
            changes.append(abs(float(ordered[0]["value"]) / float(ordered[-1]["value"]) - 1))
        delta = max(changes)
        rows.append(
            dict(
                check="grid_" + metric,
                relative_change=delta,
                tolerance=cfg.grid_tolerance,
                passed=bool(delta <= cfg.grid_tolerance),
            )
        )
    write_table(directory / "validation.csv", rows)


def refine_epr(cfg, directory):
    """Sample three interior points of each interval bracketing the Reid threshold."""
    summary = np.atleast_1d(np.genfromtxt(directory / "summary.csv", delimiter=",", names=True))
    rows = []
    for left, right in pairwise(summary):
        if (left["F_EPR"] - 1) * (right["F_EPR"] - 1) < 0:
            rows.extend(np.linspace(left["gamma"], right["gamma"], 5)[1:-1])
    output = directory / "epr_refinement.csv"
    if not rows:
        output.write_text("gamma,screens,F_EPR,lo95,hi95\n")
        return
    full = cfg.setup(cfg.photon_grid)
    near = image_plane_variance(full)
    samples = {g: [] for g in rows}
    for j in range(1, cfg.screens + 1):
        line = cfg.screen(full, j)[len(full.x) // 2]
        for g, values in samples.items():
            far = abs(momentum_amplitude(full.modulate(line, g))) ** 2
            values.append(inference_moments(far, full.q))
    weights = bootstrap_weights(cfg.screens, cfg.bootstrap, cfg.seed + 1729)
    data = []
    for g, values in samples.items():
        arr = np.asarray(values)
        boot_mean = (weights @ arr.reshape(len(arr), -1)).reshape(-1, *arr.shape[1:])
        lo, hi = np.quantile(4 * near * inference_variance(boot_mean), [0.025, 0.975])
        data.append(
            dict(
                gamma=g,
                screens=len(arr),
                F_EPR=4 * near * inference_variance(arr.mean(axis=0)),
                lo95=lo,
                hi95=hi,
            )
        )
    write_table(output, data)


def render(directory):
    meta = json.loads((directory / "config.json").read_text())
    rows = np.atleast_1d(np.genfromtxt(directory / "summary.csv", delimiter=",", names=True))
    plots = directory / "plots"
    plots.mkdir(exist_ok=True)
    gamma = rows["gamma"]

    def save(fig, name):
        fig.savefig(plots / f"12_{name}.png", dpi=170)
        plt.close(fig)

    def panel(ylabel):
        fig, ax = plt.subplots(figsize=(6.3, 3.9), layout="constrained")
        ax.set(xlabel=r"$w/r_0$", ylabel=ylabel)
        ax.grid(alpha=0.25)
        return fig, ax

    def band(ax, y, low, high, label, marker):
        (line,) = ax.plot(gamma, y, marker, label=label)
        ax.fill_between(gamma, low, high, color=line.get_color(), alpha=0.19)

    fig, ax = panel("Отношение ширин сканов")
    for key, label, marker in (("RF_fiber", "Волокна", "o-"), ("RF_ideal", "Идеальные пиксели", "s--")):
        band(ax, rows[key], rows[key + "_lo95"], rows[key + "_hi95"], label, marker)
    ax.legend(title="95% bootstrap")
    save(fig, "fedorov")
    fig, ax = panel("Условный сбор пары, %")
    band(
        ax,
        100 * rows["eta_pair"],
        100 * rows["eta_lo95"],
        100 * rows["eta_hi95"],
        "Среднее и 95% ДИ",
        "o-",
    )
    ax.legend()
    save(fig, "efficiency")
    targets = sorted({0, len(gamma) // 2, len(gamma) - 1})
    fig, axs = plt.subplots(
        1,
        len(targets),
        figsize=(3.5 * len(targets) + 0.6, 3.6),
        layout="constrained",
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    maps = []
    profiles = []
    for j in targets:
        with np.load(directory / "samples" / f"group_{j:02}.npz") as d:
            x = d["x_m"] * 1e6
            y = d["fiber"].mean(axis=0)[1]
            profiles.append(y / (y.sum() * (x[1] - x[0])))
            maps.append(d["map"] * 100)
    bound = (x[0] - (x[1] - x[0]) / 2, x[-1] + (x[1] - x[0]) / 2)
    for ax, j, m in zip(axs[0], targets, maps):
        im = ax.imshow(
            m,
            origin="lower",
            extent=(*bound, *bound),
            vmin=0,
            vmax=np.max(maps),
            cmap="inferno",
            interpolation="nearest",
        )
        ax.set(title=f"w/r₀ = {gamma[j]:g}", xlabel="Положение A, мкм")
    axs[0, 0].set_ylabel("Положение B, мкм")
    fig.colorbar(im, ax=axs.ravel().tolist(), label="Совпадения на пару, %", shrink=0.73)
    save(fig, "maps")
    fig, ax = panel("Условная плотность скана, мкм⁻¹")
    ax.set_xlabel("Положение A при B в центре, мкм")
    for j, profile in zip(targets, profiles):
        ax.plot(x, profile, ".-", label=f"{gamma[j]:g} · σ = {rows['conditional_sd_um'][j]:.1f} мкм")
    ax.legend(title="w/r₀")
    save(fig, "conditional")
    fig, ax = panel(r"$4\,\Delta^2_{\rm inf}x\,\Delta^2_{\rm inf}q$")
    band(
        ax, rows["F_EPR"], rows["EPR_lo95"], rows["EPR_hi95"], "Изображение экрана и дальнее поле", "o-"
    )
    ax.axhline(1, color="black", ls=":", label="Порог Рида")
    ax.set_yscale("log")
    ax.legend(loc="upper left", fontsize="small")
    refinement = directory / "epr_refinement.csv"
    if refinement.exists():
        with refinement.open() as file:
            extra = np.array(
                [[float(r[k]) for k in ("gamma", "F_EPR", "lo95", "hi95")] for r in csv.DictReader(file)]
            )
        if extra.size:
            inset = ax.inset_axes([0.61, 0.13, 0.34, 0.38])
            first_interval = extra[:3]
            left = np.searchsorted(gamma, first_interval[0, 0]) - 1
            ends = np.column_stack([gamma, rows["F_EPR"], rows["EPR_lo95"], rows["EPR_hi95"]])
            gx, ey, lo, hi = np.vstack([ends[left], first_interval, ends[left + 1]]).T
            inset.plot(gx, ey, ".-")
            inset.fill_between(gx, lo, hi, alpha=0.2)
            inset.axhline(1, color="black", ls=":")
            inset.tick_params(labelsize=8)
            ax.scatter(extra[:, 0], extra[:, 1], s=16, color="tab:blue")
    save(fig, "epr")
    fig, ax = panel("Число Шмидта (1D)")
    k = np.genfromtxt(directory / "schmidt.csv", delimiter=",", names=True)
    ax.axhline(meta["K_source_1d"], color="0.45", ls="--", label="До экрана")
    ax.scatter(
        k["gamma"],
        k["K_after"],
        marker="o",
        facecolors="none",
        edgecolors="tab:blue",
        label="Чистые реализации после оптики",
    )
    ax.set_ylim(0.95 * meta["K_source_1d"], 1.05 * meta["K_source_1d"])
    ax.legend()
    save(fig, "schmidt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="JSON с параметрами или сохранённый config.json")
    parser.add_argument("--results-dir", type=Path)
    parser.add_argument("--screens", type=int, help="Заменить число экранов в конфигурации")
    parser.add_argument("--kolmogorov", action="store_true", help="Использовать экран без внешнего масштаба")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--analyze-only", action="store_true", help="Статистика и графики из сохранённых выборок"
    )
    mode.add_argument("--plot-only", action="store_true", help="Графики из готовых результатов")
    args = parser.parse_args()
    results_dir = args.results_dir or ROOT / "results"
    if not (args.analyze_only or args.plot_only):
        from dataclasses import replace

        cfg = load_settings(args.config)
        if args.kolmogorov:
            cfg = replace(cfg, outer_scale_m=None)
        if args.screens is not None:
            cfg = replace(cfg, screens=args.screens)
        if args.results_dir is None and cfg.outer_scale_m is None:
            results_dir = results_dir / "kolmogorov"
        acquire(cfg, results_dir)
        verify_grid(cfg, results_dir)
    elif args.kolmogorov:
        if args.results_dir is None:
            results_dir = results_dir / "kolmogorov"
        if load_settings(results_dir / "config.json").outer_scale_m is not None:
            parser.error("Сохранённые результаты относятся к спектру фон Кармана.")
    if not args.plot_only:
        analyze(results_dir)
        if not args.analyze_only:
            refine_epr(cfg, results_dir)
        validate(results_dir)
    render(results_dir)


if __name__ == "__main__":
    main()
