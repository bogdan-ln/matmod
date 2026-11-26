"""Сканы волокон и вероятность совпадений на одну рождённую пару."""

import argparse
import csv
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.sparse import coo_matrix
from scipy.special import roots_laguerre, sici

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.fiber_coupling import aperture_weights, disk_weights, joint_collection, registration, scan_width
from src.fiber_modes import StepIndexFiber, guided_modes
from src.spdc_turbulence import BiphotonSetup



# Идеальный перенос 4f, координаты в выходных плечах учитывают инверсию.
RELAY_F1, RELAY_F2 = 50e-3, 12.5e-3
MAGNIFICATION = RELAY_F2 / RELAY_F1
CORE_RADIUS = 25e-6
BASE_NA = .025
APERTURES = (.010, .017, BASE_NA, .032)


def write_table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def aperture_experiment(data, mag, radius):
    # При идеальном 4f-переносе вероятности ячеек сохраняются при смене масштаба.
    x = data["x_m"] * mag
    centers = np.linspace(-200e-6, 200e-6, 161)
    windows = aperture_weights(x, centers, radius)
    fixed = windows[len(centers)//2]
    scans, summary = [], []
    for ratio, matrix in zip(data["w_over_r0"], data["mean_x"]):
        p = matrix.astype(float)
        p /= p.sum()
        marginal = p.sum(axis=0)
        accepted = windows @ p
        joint = windows @ (fixed @ p)
        same = np.sum(accepted * windows, axis=1)
        clicks, coincidences = registration(windows @ marginal, same, joint)
        inside = abs(x) <= centers[-1]
        ideal = scan_width(x[inside], marginal[inside]) / scan_width(x[inside], p[len(x)//2, inside])
        rf = scan_width(centers, clicks) / scan_width(centers, coincidences)
        summary.append(dict(w_over_r0=ratio, split_joint=joint[len(centers)//2],
                            per_pair=coincidences[len(centers)//2], rf_scan=rf, rf_ideal=ideal))
        for c, a, ab in zip(centers, clicks, coincidences):
            scans.append(dict(w_over_r0=ratio, x_A_um=c*1e6, click_A=a, coincidence=ab))
        radii = [0., radius/2, radius, 2*radius, np.ptp(x)]
        sweep = []
        for r in radii:
            mask = aperture_weights(x, [0], r)[0]
            sweep.append(mask @ p @ mask)
        np.testing.assert_array_less(-1e-12, np.diff(sweep))
        np.testing.assert_allclose(fixed @ p @ fixed, joint[len(centers)//2])
    return scans, summary


def source_2d(setup):
    """Разреженная Ψ(q_B,q_A) на квадратных сетках; пиксели сплющены как (y,x).

    Q = q_A+q_B, d = (q_A-q_B)/2. Интеграл |Ψ|² в 4D до нормировки
    при точном синхронизме равен (2π/wp²)(π² k/L). Норма учитывает углы вне окна.
    """
    q, wp, k, length = setup.q, setup.waist, setup.crystal_k, setup.crystal_length
    n, dq = len(q), q[1] - q[0]
    kp = setup.pump_k
    mismatch = kp - 2*k
    q_coefficient = 1/(4*k) - 1/(2*kp)
    norm = np.sqrt(2 * np.pi**3 * k / (length * wp**2))
    if abs(length*mismatch) > 1e-10:
        # At fixed pump momentum integrate sinc² from the detuning to infinity.
        # The remaining Gaussian radial integral has Laguerre weight exp(-t).
        nodes, weights = roots_laguerre(48)
        offset = length*mismatch/2 + length*q_coefficient*nodes/wp**2
        tail = np.pi/2 - sici(2*offset)[0] + offset*np.sinc(offset/np.pi)**2
        norm *= np.sqrt(weights @ tail / (np.pi/2))
    span = int(np.ceil(7 / (wp * dq)))
    axis = np.arange(n)
    rows, cols, values = [], [], []
    for offset_y in range(-span, span + 1):
        for offset_x in range(-span, span + 1):
            ay = axis[(n + offset_y - axis >= 0) & (n + offset_y - axis < n)]
            ax = axis[(n + offset_x - axis >= 0) & (n + offset_x - axis < n)]
            by, bx = n + offset_y - ay, n + offset_x - ax
            diff2 = (q[ay] - q[by])[:, None]**2 + (q[ax] - q[bx])**2
            sum_q2 = dq**2 * (offset_y**2 + offset_x**2)
            u = length * (diff2/(4*k) + mismatch + q_coefficient*sum_q2)/2
            pump = np.exp(-.25 * (wp*dq)**2 * (offset_y**2 + offset_x**2))
            values.append((dq**2 / norm * pump * np.sinc(u/np.pi) * np.exp(1j*u)).ravel())
            rows.append((by[:, None]*n + bx).ravel())
            cols.append((ay[:, None]*n + ax).ravel())
    return coo_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
                      shape=(n*n, n*n)).tocsr()


def fft_fields(field, inverse=False):
    axes = (0, 1)
    transform = np.fft.ifft2 if inverse else np.fft.fft2
    return np.fft.fftshift(transform(np.fft.ifftshift(field, axes=axes), axes=axes, norm="ortho"), axes=axes)


class CircularCollection:
    """Обратный перенос мод через идеальную вводную оптику в базис источника."""

    def __init__(self, n, mag, radius, nas, *, setup=None, beam_scale=1.):
        self.setup = s = BiphotonSetup(n) if setup is None else setup
        if len(s.x) != n or beam_scale <= 0 or not np.isfinite(beam_scale):
            raise ValueError("Проверьте размер сетки и увеличение телескопа перед экраном.")
        # Телескоп изображает исходную плоскость экрана с увеличением b.
        # В её фурье-сопряжённой плоскости шаг координаты делится на b.
        self.screen_x = beam_scale * s.x
        self.x = mag * s.x / beam_scale
        self.source = source_2d(s)
        self.mass = float(np.vdot(self.source.data, self.source.data).real)
        if self.mass > 1.001:
            raise ValueError("Сетка не разрешает угловой спектр накачки. Увеличьте n.")
        air_k = 2 * np.pi / s.wavelength
        q2 = s.q[:, None]**2 + s.q**2
        self.pre = np.exp(1j*s.to_screen*q2/(2*air_k))
        # Сопряжение фазы фокального FFT и свободного хода от экрана до линзы.
        self.post = np.exp(-1j*(s.focal-s.to_lens)*q2/(2*air_k*beam_scale**2))
        self.modes = {na: guided_modes(StepIndexFiber(radius, na, s.wavelength), self.x)
                      for na in nas}
        self.incident = {na: self.to_screen(modes) for na, modes in self.modes.items()}

    def to_screen(self, modes):
        n = self.x.size
        return fft_fields(self.post[:, :, None] * modes.reshape(n, n, -1), inverse=True)

    def backwards(self, at_screen, phase):
        fields = fft_fields(at_screen * np.exp(-1j*phase)[:, :, None]) * self.pre[:, :, None]
        return fields.reshape(len(self.x)**2, -1)

    def centered(self, na, phase):
        modes = self.backwards(self.incident[na], phase)
        overlaps = modes.conj().T @ (self.source @ modes.conj())
        # Вложенные проекторы из первых m ортонормированных мод каждого волокна.
        cumulative = np.cumsum(np.cumsum(abs(overlaps)**2, axis=0), axis=1).diagonal()
        return cumulative

    def prepare_scan(self, fiber, centers, batch=5):
        self.scan_batches = []
        for start in range(0, len(centers), batch):
            modes = [guided_modes(fiber, self.x, (c, 0.)) for c in centers[start:start+batch]]
            at_screen = self.to_screen(np.column_stack(modes))
            self.scan_batches.append((len(modes), at_screen))
        self.mode_count = self.modes[fiber.na].shape[1]

    def scan(self, na, phase):
        fixed = self.backwards(self.incident[na], phase)
        out = []
        for count, at_screen in self.scan_batches:
            a = self.backwards(at_screen, phase)
            partner = self.source @ a.conj()
            ab = fixed.conj().T @ partner
            ab = (abs(ab.reshape(len(ab), count, -1))**2).sum(axis=(0, 2))
            a = a.reshape(-1, count, self.mode_count)
            partner = partner.reshape(a.shape)
            single = (abs(partner)**2).sum(axis=(0, 2))
            aa = np.einsum("jcm,jch->cmh", a.conj(), partner)
            clicks, coincidences = registration(single, (abs(aa)**2).sum(axis=(1, 2)), ab)
            out.append(np.column_stack((clicks, coincidences)))
        return np.concatenate(out)


def sample_phase(model, full, profile):
    indices = model.screen_x / full.dx + len(full.x)//2
    if indices.min() < -1e-8 or indices.max() > len(full.x)-1+1e-8:
        raise ValueError("Физический экран должен покрывать сетку после увеличения.")
    y, x = np.meshgrid(indices, indices, indexing="ij")
    return map_coordinates(profile, [y, x], order=3, mode="nearest")


def summarize_scan(centers, scan):
    return scan_width(centers, scan[:, 0]) / scan_width(centers, scan[:, 1])


def calculate(archive, results, screens, scan_screens, n):
    mag, radius, base_na = MAGNIFICATION, CORE_RADIUS, BASE_NA
    nas = APERTURES
    full = BiphotonSetup()
    fiber = StepIndexFiber(radius, base_na, full.wavelength)
    with np.load(archive) as data:
        np.testing.assert_allclose(data["x_m"], full.x, atol=0)
        seed = int(data["seed"])
        aperture_scans, aperture_summary = aperture_experiment(data, mag, radius)
        ratios = data["w_over_r0"]
        np.testing.assert_allclose(data["mean_x"][0], abs(full.reference)**2, atol=1e-14, rtol=1e-6)
    model = CircularCollection(n, mag, radius, nas)
    centers = np.linspace(-200e-6, 200e-6, 41)
    model.prepare_scan(fiber, centers)
    # Одинаковые физические экраны для всех сеток и сил. Сетка 512 — этап 9.
    grids = {size: CircularCollection(size, mag, radius, [base_na])
             for size in (96, 192, 256) if size != n}
    grids[n] = model
    rng = np.random.default_rng(seed)
    sample_rows, grid_rows, mode_rows = [], [], []
    scan_samples = {r: [] for r in ratios}
    for index in range(screens+1):
        raw = np.zeros((512, 512)) if index == 0 else full.screen_map(rng)
        phase = sample_phase(model, full, raw)
        for ratio in (ratios[:1] if index == 0 else ratios[1:]):
            scaled = phase * ratio**(5/6)
            for na in nas:
                cumulative = model.centered(na, scaled)
                joint = cumulative[-1]
                if not 0 <= joint <= 1+1e-12:
                    raise ArithmeticError("Нарушена нормировка совместной вероятности.")
                sample_rows.append(dict(screen=index, w_over_r0=ratio, na=na, modes=len(cumulative),
                                        split_joint=joint, per_pair=.5*joint))
                if index <= 1 and na == base_na:
                    mode_rows.extend(dict(screen=index, w_over_r0=ratio, modes=i, split_joint=p)
                                     for i, p in enumerate(cumulative, 1))
                if na == base_na and index <= scan_screens:
                    scan = model.scan(na, scaled)
                    np.testing.assert_allclose(scan[len(centers)//2, 1], .5*joint, rtol=1e-10)
                    if np.any(scan < -1e-12) or np.any(scan > 1+1e-12):
                        raise ArithmeticError("Вероятность регистрации вне интервала [0, 1].")
                    scan_samples[ratio].append(scan)
            if index <= 4 and ratio in (0, 2):
                for size, other in sorted(grids.items()):
                    other_phase = sample_phase(other, full, raw) * ratio**(5/6)
                    cp = other.centered(base_na, other_phase)
                    grid_rows.append(dict(screen=index, w_over_r0=ratio, n=size,
                                          source_mass=other.mass, split_joint=cp[-1]))
        if index % 16 == 0:
            print(f"2D: {index}/{screens} экранов", flush=True)

    summaries = []
    for ratio in ratios:
        for na in nas:
            values = np.array([r["per_pair"] for r in sample_rows if r["w_over_r0"] == ratio and r["na"] == na])
            summaries.append(dict(w_over_r0=ratio, na=na, screens=len(values), split_joint=2*values.mean(),
                                  per_pair=values.mean(), se=values.std(ddof=1)/np.sqrt(len(values)) if len(values)>1 else 0.))
    scan_rows, fedorov = [], []
    for ratio in ratios:
        samples = np.array(scan_samples[ratio])
        scans = samples.mean(axis=0)
        a = next(r for r in aperture_summary if r["w_over_r0"] == ratio)
        widths = [scan_width(centers, v)*1e6 for v in scans.T]
        rf = summarize_scan(centers, scans)
        halves = [summarize_scan(centers, half.mean(axis=0)) for half in np.array_split(samples, 2)] if ratio else [rf, rf]
        fedorov.append(dict(w_over_r0=ratio, screens=len(samples), single_sd_um=widths[0],
                            joint_sd_um=widths[1], rf_modes=rf, rf_first_half=halves[0], rf_second_half=halves[1],
                            rf_slit=a["rf_scan"], rf_ideal_1d=a["rf_ideal"]))
        scan_rows.extend(dict(w_over_r0=ratio, x_A_um=c*1e6, click_A=v[0], coincidence=v[1])
                         for c,v in zip(centers,scans))
    directory = results / "data"
    directory.mkdir(parents=True, exist_ok=True)
    for name, rows in [("fiber_samples", sample_rows), ("fiber_collection", summaries),
                       ("modal_scans", scan_rows), ("aperture_scans", aperture_scans),
                       ("aperture", aperture_summary), ("fedorov", fedorov),
                       ("grid_check", grid_rows), ("mode_check", mode_rows)]:
        write_table(directory / f"11_{name}.csv", rows)


def acceptance_comparison(archive, results, screens, n):
    """Одинаковые 2D-поля для геометрической сердцевины и модового приёмника."""
    full = BiphotonSetup()
    with np.load(archive) as data:
        seed = int(data["seed"])
    radius, nas = CORE_RADIUS, APERTURES
    model = CircularCollection(n, MAGNIFICATION, radius, nas)
    fractions = disk_weights(model.x, radius).ravel()
    active = np.flatnonzero(fractions)
    pixels = np.zeros((n*n, len(active)))
    pixels[active, np.arange(len(active))] = np.sqrt(fractions[active])
    disk = model.to_screen(pixels)
    receivers = [("disk", 0., disk)] + [("LP", na, model.incident[na]) for na in nas]
    rng = np.random.default_rng(seed)
    rows = []
    for index in range(screens+1):
        raw = full.screen_map(rng) if index else np.zeros((len(full.x), len(full.x)))
        phase = sample_phase(model, full, raw)
        for ratio in (full.ratios[1:] if index else full.ratios[:1]):
            for kind, na, incident in receivers:
                b = model.backwards(incident, phase * ratio**(5/6))
                partner = model.source @ b.conj()
                eta = np.vdot(partner, partner).real
                ab = np.sum(abs(b.conj().T @ partner)**2)
                if not 0 <= ab <= eta + 1e-12 or not 0 <= eta <= 1+1e-12:
                    raise ArithmeticError("Нарушены границы одиночной или совместной вероятности.")
                if not index:
                    # Независимый контроль в угловом базисе без пары прямого и обратного FFT.
                    templates = pixels if kind == "disk" else model.modes[na]
                    reference = (model.pre * model.post).ravel()[:, None] * templates
                    np.testing.assert_allclose(ab, joint_collection(model.source, reference, reference), rtol=2e-11)
                rows.append(dict(screen=index, w_over_r0=ratio, receiver=kind, na=na,
                                 single_eta=eta, split_joint=ab, per_pair=.5*ab))
    write_table(results / "data/11_acceptance.csv", rows)


def scan_resolution_check(archive, results):
    """Сходимость ширин при фиксированных границах скана на одном и том же экране."""
    full = BiphotonSetup()
    with np.load(archive) as data:
        raw = full.screen_map(np.random.default_rng(int(data["seed"])))
    fiber = StepIndexFiber(CORE_RADIUS, BASE_NA, full.wavelength)
    centers = np.linspace(-200e-6, 200e-6, 81)
    rows = []
    for n in (128, 192):
        model = CircularCollection(n, MAGNIFICATION, CORE_RADIUS, [BASE_NA])
        model.prepare_scan(fiber, centers)
        phase = sample_phase(model, full, raw)
        for ratio in (0., 2.):
            scan = model.scan(BASE_NA, phase * ratio**(5/6))
            for step in (2, 1):
                rows.append(dict(n=n, scan_step_um=5*step, w_over_r0=ratio,
                                 rf=summarize_scan(centers[::step], scan[::step])))
    write_table(results / "data/11_scan_check.csv", rows)


def read_table(directory, name):
    with (directory / f"11_{name}.csv").open(encoding="utf-8") as f:
        return [{k: (v if k == "receiver" else float(v)) for k, v in row.items()}
                for row in csv.DictReader(f)]


def render(results):
    data = results / "data"
    figures = results / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    collection = read_table(data, "fiber_collection")
    aperture = read_table(data, "aperture")
    acceptance = read_table(data, "acceptance")
    scans = read_table(data, "modal_scans")
    fedorov = read_table(data, "fedorov")
    ratios = [r["w_over_r0"] for r in fedorov]
    base_na = BASE_NA

    def save(fig, name):
        fig.savefig(figures / f"11_{name}.png", dpi=180)
        plt.close(fig)

    fig, (ax, slit) = plt.subplots(1, 2, figsize=(10.6, 4), layout="constrained")
    base = [r for r in collection if r["na"] == base_na]
    mode_count = int(base[-1]["screens"])
    ax.errorbar(ratios, [100*r["per_pair"] for r in base], yerr=[100*r["se"] for r in base],
                fmt="o-", capsize=3, label=f"LP-моды, {mode_count} экранов")
    disk = [[r["per_pair"] for r in acceptance if r["receiver"] == "disk" and r["w_over_r0"] == v]
            for v in ratios]
    ax.errorbar(ratios, [100*np.mean(v) for v in disk],
                yerr=[100*np.std(v, ddof=1)/np.sqrt(len(v)) if len(v)>1 else 0 for v in disk],
                fmt="s--", capsize=3, label=f"Круг, {len(disk[-1])} экранов")
    ax.set(title="Круглая сердцевина, 2D", ylabel="Совпадения на рождённую пару, %")
    ax.legend()
    slit.plot(ratios, [100*r["per_pair"] for r in aperture], "o-")
    slit.set(title="Щелевая апертура, 1D", ylabel="Совпадения на рождённую пару, %")
    for panel in (ax, slit):
        panel.set(xlabel=r"$w/r_0$", xticks=ratios, ylim=(0, None))
        panel.grid(alpha=.22)
    save(fig, "pair_collection")

    fig, panels = plt.subplots(1, 2, figsize=(10.6, 4), layout="constrained")
    for v in ratios:
        curve = [r for r in scans if r["w_over_r0"] == v]
        for panel, key in zip(panels, ("click_A", "coincidence")):
            panel.plot([r["x_A_um"] for r in curve], [100*r[key] for r in curve], label=f"{v:g}")
    panels[0].set(title="Одиночные срабатывания A", ylabel="Вероятность на рождённую пару, %")
    panels[1].set(title="Совпадения при фиксированном B", ylabel="Вероятность на рождённую пару, %")
    panels[1].legend(title=r"$w/r_0$", fontsize="small")
    for panel in panels:
        panel.set(xlabel="Положение волокна A, мкм")
        panel.grid(alpha=.22)
    save(fig, "collimator_scans")

    fig, panels = plt.subplots(1, 2, figsize=(10.6, 4), layout="constrained")
    nas = sorted({r["na"] for r in collection})
    for v in (0., 1., 2.):
        sets = [[r["single_eta"] for r in acceptance if r["receiver"] == "LP" and r["na"] == na
                 and r["w_over_r0"] == v] for na in nas]
        panels[0].plot(nas, [100*np.mean(s) for s in sets], "o-", label=f"{v:g}")
        panels[1].plot(nas, [100*r["per_pair"] for r in collection if r["w_over_r0"] == v], "o-")
    panels[0].set(ylabel="Сбор одного фотона, %")
    panels[1].set(ylabel="Совпадения на рождённую пару, %")
    panels[0].legend(title=r"$w/r_0$")
    for ax in panels:
        ax.set(xlabel="Числовая апертура NA", xticks=nas, ylim=(0, None))
        ax.grid(alpha=.22)
    save(fig, "numerical_aperture")

    fig, ax = plt.subplots(figsize=(6.8, 4.2), layout="constrained")
    for key, label, style in (("rf_modes", "Сканы круглых волокон, 2D", "o-"),
                              ("rf_slit", "Сканы щелей, 1D", "s--"),
                              ("rf_ideal_1d", "Поточечная регистрация, этап 10", "^:")):
        ax.plot(ratios, [r[key] for r in fedorov], style, label=label)
    ax.set(xlabel=r"$w/r_0$", ylabel=r"$R_F=\sigma_{\rm singles}/\sigma_{\rm coincidences}$",
           xticks=ratios, yscale="log", yticks=[1, 2, 4, 8, 16, 32], yticklabels=["1", "2", "4", "8", "16", "32"])
    ax.grid(alpha=.22)
    ax.legend()
    save(fig, "fedorov")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage10", type=Path, default=ROOT / "results/data/10_distributions.npz")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--screens", type=int, default=256)
    parser.add_argument("--scan-screens", type=int, default=64)
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    if not args.plot_only:
        if not 2 <= args.scan_screens <= args.screens or args.scan_screens % 2:
            parser.error("Для сканов нужно положительное чётное число экранов от 2 до --screens.")
        calculate(args.stage10, args.results_dir, args.screens, args.scan_screens, 128)
        acceptance_comparison(args.stage10, args.results_dir, args.scan_screens, 128)
        scan_resolution_check(args.stage10, args.results_dir)
    render(args.results_dir)


if __name__ == "__main__":
    main()
