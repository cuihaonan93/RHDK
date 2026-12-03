"""Unified read-only figure suite. Run with StudyPyTorch Python plotall.py.

Outputs PNG previews and vector PDFs to experiment/result/PlotAll.
Use --manuscript-pdf-only to export the six remaining manuscript PDFs without
changing existing PNGs, ablation figures, or stored experimental results.
The gradient histogram preserves the supplied recipe's 64-strip construction.
Figure width 7.16 inches: at the same display width, fonts retain 8/9 pt sizes.
"""
from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

RESULT = Path(__file__).resolve().parents[2] / "result"
OUT = RESULT / "PlotAll"
STATES = ("RotorSpeed", "GeneratorSpeed", "GeneratorTorque", "PitchAngle")
LABELS = ("Rotor speed", "Generator speed", "Generator torque", "Pitch angle")
UNITS = ("rpm", "rpm", "kN·m", "°")
SEEDS = (66, 67, 68)
HORIZONS = (100, 500, 1000)
GEN_HORIZONS = (*HORIZONS, 10000, 50000)
METHODS = ("rolling_hankel", "linear_dmdc", "edmdc", "deep_koopman", "neural_narx")
ABLATIONS = ("rolling_hankel", "no_hankel", "no_rolling")
NAMES = {"rolling_hankel": "RHDK", "linear_dmdc": "Affine DMDc",
         "edmdc": "EDMDc", "deep_koopman": "Deep Koopman", "neural_narx": "Controlled MLP",
          "no_hankel": "No history", "no_rolling": "No re-encoding"}
# Keep method identities fixed across every panel; no red/teal prediction lines.
# Blue/orange/purple-pink follow plot_ablation.py; extend without red or teal.
COLORS = dict(zip(METHODS, ("#0072B2", "#E69F00", "#CC79A7", "#6F4E9C", "#6B6B6B")))
COLORS.update(no_hankel="#E69F00", no_rolling="#CC79A7")
DATA_COLORS = ("#D98986", "#8C9BB7", "#BBA594", "#65A494")
STYLES = ("--", ":", "-.", (0, (5, 2, 1, 2)), "-")
OBSERVED = "#44484E"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def style():
    plt.rcParams.update({"font.family": ["Times New Roman", "Arial", "DejaVu Sans"], "font.size": 8,
        "mathtext.fontset": "stix", "axes.labelsize": 9, "axes.titlesize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "axes.linewidth": .8, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "black", "axes.labelcolor": "black", "text.color": "black",
        "pdf.fonttype": 42, "svg.fonttype": "none",
        "xtick.color": "black", "ytick.color": "black", "xtick.direction": "out",
        "ytick.direction": "out", "axes.facecolor": "white", "figure.facecolor": "white"})


def grid(ax):
    ax.grid(axis="y", alpha=.16, linewidth=.8)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))


class Suite:
    def __init__(self, export_formats=("png", "pdf")):
        self.export_formats = tuple(export_formats)
        if not self.export_formats or not set(self.export_formats) <= {"png", "pdf", "svg"}:
            raise ValueError("Expected PNG, PDF and/or SVG export formats")
        self.sources, self.figures, self.cache = {}, [], {}
        self.metrics_checks = 0
        self.scaler = self.read_json(RESULT / "datasets/scaler_0101_train.json")
        self.sd = np.array([self.scaler["std"][s] for s in STATES])
        if not np.isfinite(self.sd).all() or (self.sd <= 0).any():
            raise ValueError("Invalid frozen training standard deviations")

    def record(self, path):
        path = Path(path).resolve()
        if str(path) not in self.sources:
            self.sources[str(path)] = sha(path)
        return path

    def read_json(self, path):
        return json.loads(self.record(path).read_text(encoding="utf-8"))

    def csv(self, path, **kwargs):
        return pd.read_csv(self.record(path), **kwargs)

    def protocol(self, folder, horizons):
        p = self.read_json(RESULT / folder / "seed_66/metrics/evaluation_protocol.json")
        if p["states"] != list(STATES) or p["horizons"] != list(horizons) or p["future_state_feedback"]:
            raise ValueError(f"Invalid protocol: {folder}")
        for h in horizons:
            starts = p["starts_by_horizon"][str(h)]
            if len(starts) != 3 or len(set(starts)) != 3:
                raise ValueError(f"Invalid starts: {folder}, H={h}")
        for seed in SEEDS[1:]:
            other = self.read_json(RESULT / folder / f"seed_{seed}/metrics/evaluation_protocol.json")
            for key in ("starts_by_horizon", "dataset", "scaler", "future_state_feedback", "states"):
                if other[key] != p[key]:
                    raise ValueError(f"Protocol mismatch: {folder}, seed={seed}, {key}")
        return p

    def bundle(self, folder, method, horizon, start):
        key = (folder, method, horizon, start)
        if key in self.cache:
            return self.cache[key]
        base = RESULT / folder
        if method == "rolling_hankel" and folder != "Generalization_Test":
            base = RESULT / "Main_Experiment"
        elif method != "rolling_hankel":
            base /= method
        truth, times, predictions = None, None, []
        for seed in SEEDS:
            path = base / f"seed_{seed}/trajectories/{method}_seed_{seed}_start_{start}_horizon_{horizon}.csv"
            f = self.csv(path)
            required = [f"{s}_{k}" for s in STATES for k in ("actual", "predicted", "error")]
            if len(f) != horizon or set(f.columns) != {"Time", *required}:
                raise ValueError(f"Invalid columns or length: {path}")
            a = f[[f"{s}_actual" for s in STATES]].to_numpy(float)
            b = f[[f"{s}_predicted" for s in STATES]].to_numpy(float)
            e = f[[f"{s}_error" for s in STATES]].to_numpy(float)
            if not np.isfinite(np.concatenate((a, b, e))).all() or not np.allclose(e, b-a, rtol=1e-5, atol=1e-8):
                raise ValueError(f"Nonfinite values or invalid errors: {path}")
            t = pd.to_datetime(f.Time, errors="raise")
            x = (t-t.iloc[0]).dt.total_seconds().to_numpy()
            if t.isna().any() or not np.array_equal(x, np.arange(horizon)):
                raise ValueError(f"Expected consecutive one-second samples: {path}")
            if truth is None:
                truth, times = a, f.Time
            elif not times.equals(f.Time) or not np.allclose(truth, a, rtol=1e-9, atol=1e-10):
                raise ValueError(f"Cross-seed truth/time mismatch: {path}")
            predictions.append(b)
        value = dict(truth=truth, predictions=np.stack(predictions), time=x, timestamp=times.iloc[0])
        self.cache[key] = value
        return value

    def metrics(self, folder, prefix, methods, protocol):
        f = self.csv(RESULT / folder / "metrics" / f"{prefix}_metrics_by_start.csv")
        keys = ["method", "seed", "horizon", "start", "state"]
        expected = {(m, seed, h, start, s) for m in methods for seed in SEEDS
                    for h in HORIZONS for start in protocol["starts_by_horizon"][str(h)] for s in STATES}
        if f.duplicated(keys).any() or set(f[keys].itertuples(index=False, name=None)) != expected:
            raise ValueError(f"Incomplete or duplicate metrics: {folder}")
        if not np.isfinite(f.RMSE).all() or (f.RMSE < 0).any():
            raise ValueError(f"Invalid RMSE: {folder}")
        index = f.set_index(keys)
        for m in methods:
            for h in HORIZONS:
                for start in protocol["starts_by_horizon"][str(h)]:
                    b = self.bundle(folder, m, h, start)
                    ref = self.bundle("Main_Experiment", "rolling_hankel", h, start)
                    if b["timestamp"] != ref["timestamp"] or not np.allclose(b["truth"], ref["truth"], rtol=1e-9, atol=1e-10):
                        raise ValueError("Cross-method truth mismatch")
                    actual_rmse = np.sqrt(np.mean((b["predictions"]-b["truth"])**2, axis=1))
                    for i, seed in enumerate(SEEDS):
                        for j, state in enumerate(STATES):
                            saved = index.loc[(m, seed, h, start, state), "RMSE"]
                            if not np.isclose(actual_rmse[i, j], saved, rtol=1e-5, atol=1e-7):
                                raise ValueError(f"Stored RMSE disagrees: {m}, {h}, {start}, {state}")
                            self.metrics_checks += 1
        f["NRMSE"] = 100*f.RMSE/f.state.map(self.scaler["std"])
        return f.groupby(["method", "horizon", "state", "seed"], as_index=False).NRMSE.mean()

    def save(self, fig, name, **metadata):
        exports = []
        paths = {"png": OUT / f"{name}.png", "pdf": OUT / f"{name}.pdf",
                 "svg": OUT / f"{name}.svg"}
        for suffix in self.export_formats:
            path = paths[suffix]
            fig.savefig(path, dpi=600, bbox_inches="tight", facecolor="white")
            exports.append(dict(file=path.name, sha256=sha(path)))
            print(f"SAVED {path.name}", flush=True)
        self.figures.append(dict(**exports[0], exports=exports, axes=len(fig.axes), **metadata))
        plt.close(fig)


def dataset_figures(suite):
    fields = [*STATES, "WindSpeed"]
    files = ("train.csv", "val.csv", "test.csv", "processed_0104.csv")
    frames = [suite.csv(RESULT / "datasets" / f, usecols=fields) for f in files]
    for frame in frames:
        if not np.isfinite(frame[fields].to_numpy(float)).all():
            raise ValueError("Nonfinite dataset values")
        for s in fields:
            frame[s] = frame[s]*suite.scaler["std"][s]+suite.scaler["mean"][s]
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 5), layout="constrained")
    for i, (s, label, unit) in enumerate(zip(STATES, LABELS, UNITS)):
        ax = axes.flat[i]
        boxes = ax.boxplot([f[s].to_numpy() for f in frames], patch_artist=True, showfliers=False,
                          widths=.55, medianprops={"color": "#30343A", "linewidth": 1.5},
                          whiskerprops={"color": "#6F7880"}, capprops={"color": "#6F7880"})
        for box, color in zip(boxes["boxes"], DATA_COLORS):
            box.set(facecolor=color, alpha=.65, edgecolor="#59636D")
        ax.set_xticks(range(1, 5), ("Train", "Validation", "Test", "0104"))
        ax.set_ylabel(f"{label} ({unit})")
        ax.set_title(f"({chr(97+i)}) {label}", fontweight="bold")
        ax.grid(axis="y", alpha=.16)
    suite.save(fig, "fig01_dataset_boxplots", sample_counts=[len(f) for f in frames])
    fig, ax = plt.subplots(figsize=(7.16, 5), layout="constrained")
    edges = np.histogram_bin_edges(np.concatenate([frames[i].WindSpeed for i in (0, 3)]), bins=25)
    hist = []
    for i, color in zip((0, 3), DATA_COLORS[:2]):
        values = frames[i].WindSpeed.to_numpy()
        counts = np.histogram(values, bins=edges)[0]
        if counts.sum() != len(values):
            raise ValueError("Histogram omitted samples")
        vertices, rgba = [], []
        for left, right, height in zip(edges[:-1], edges[1:], counts/len(values)):
            levels = np.linspace(0, height, 65)
            for k, (low, high) in enumerate(zip(levels[:-1], levels[1:])):
                vertices.append([(left+.11*(right-left), low), (left+.89*(right-left), low),
                                 (left+.89*(right-left), high), (left+.11*(right-left), high)])
                rgba.append((*to_rgb(color), .02+.76*((k+.5)/64)**.85))
        ax.add_collection(PolyCollection(vertices, facecolors=rgba, edgecolors="none", antialiased=False))
        hist.append(dict(n=len(values), counts=counts.tolist()))
    ax.autoscale_view(); ax.set_xlim(edges[0], edges[-1]); ax.set_ylim(bottom=0)
    ax.set(xlabel="Wind speed (m/s)", ylabel="Relative frequency")
    ax.spines[["top", "right"]].set_visible(True); ax.tick_params(direction="in")
    ax.legend(handles=[Patch(facecolor=c, alpha=.7, label=n) for c, n in
                       zip(DATA_COLORS, ("Train Dataset", "Generalization Dataset"))], frameon=False)
    suite.save(fig, "fig02_wind_distribution", bin_edges=edges.tolist(), groups=hist)


def main_figure(suite, protocol):
    fig, axes = plt.subplots(4, 3, figsize=(7.16, 5), sharex="col", layout="constrained")
    fig.get_layout_engine().set(rect=(0, 0, 1, .92))
    starts = {}
    for col, h in enumerate(HORIZONS):
        start = sorted(protocol["starts_by_horizon"][str(h)])[1]; starts[h] = start
        b = suite.bundle("Main_Experiment", "rolling_hankel", h, start)
        axes[0, col].set_title(f"{h}-step prediction", fontweight="bold")
        for row, (label, unit) in enumerate(zip(LABELS, UNITS)):
            ax = axes[row, col]
            ax.plot(b["time"], b["truth"][:, row], color=OBSERVED, lw=.55)
            ax.plot(b["time"], b["predictions"].mean(axis=0)[:, row], color=COLORS["rolling_hankel"], lw=.6, ls="--")
            grid(ax)
            if col == 0: ax.set_ylabel(f"{label}\n({unit})")
            if row == 3: ax.set_xlabel("Elapsed time (s)")
    fig.legend(handles=[Line2D([], [], color=OBSERVED, lw=.55, label="Observed"),
                        Line2D([], [], color=COLORS["rolling_hankel"], lw=.6, ls="--", label="RHDK (seed mean)")],
               loc="upper center", ncol=2, frameon=False)
    suite.save(fig, "fig03_main_4x3", starts=starts, seed_mean=list(SEEDS))


def comparison_figure(suite, metrics, protocol):
    h = 100; start = sorted(protocol["starts_by_horizon"][str(h)])[1]
    fig, axes = plt.subplots(4, 2, figsize=(7.16, 6.5), layout="constrained",
                             gridspec_kw={"width_ratios": (1.5, 1)})
    fig.get_layout_engine().set(rect=(0, 0, 1, .90))
    ref = suite.bundle("Main_Experiment", "rolling_hankel", h, start)
    for row, (state, label, unit) in enumerate(zip(STATES, LABELS, UNITS)):
        left, right = axes[row]
        left.plot(ref["time"], ref["truth"][:, row], color=OBSERVED, lw=.7, zorder=5)
        for i, method in enumerate(METHODS):
            b = suite.bundle("Comparison_Experiment", method, h, start)
            left.plot(b["time"], b["predictions"].mean(axis=0)[:, row],
                      color=COLORS[method], ls=STYLES[i], lw=.65)
            values = metrics[(metrics.method == method) & (metrics.horizon == h) & (metrics.state == state)].sort_values("seed").NRMSE.to_numpy()
            right.scatter(i+np.array([-.12, 0, .12]), values, s=11, color=COLORS[method], alpha=.85)
            right.errorbar(i, values.mean(), yerr=values.std(ddof=1), fmt="_", color="#30343A", capsize=2.5, lw=.7, ms=9)
        left.set_ylabel(f"{label}\n({unit})"); right.set_ylabel("NRMSE (%)")
        right.set_xticks(range(len(METHODS)), ["RHDK", "DMDc", "EDMDc", "DK", "MLP"])
        right.set_xlim(-.5, len(METHODS)-.5); right.set_ylim(bottom=0)
        grid(left); grid(right)
        if row == 3: left.set_xlabel("Elapsed time (s)"); right.set_xlabel("Method")
        if row == 0:
            left.set_title("100-step trajectories", fontweight="bold")
            right.set_title("Across-seed error", fontweight="bold")
    handles = [Line2D([], [], color=OBSERVED, lw=.7, label="Observed")]
    handles += [Line2D([], [], color=COLORS[m], lw=.7, ls=STYLES[i], label=NAMES[m]) for i, m in enumerate(METHODS)]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False)
    suite.save(fig, "fig04_comparison_100steps", trajectory_start=start,
               scatter="Each dot: one seed's mean across three starts; black mean +/- seed SD")


def radar_figure(suite, metrics):
    fig, ax = plt.subplots(figsize=(5.8, 4.8), subplot_kw={"projection": "polar"}, layout="constrained")
    angles = np.linspace(0, 2*np.pi, 4, endpoint=False)
    for i, method in enumerate(METHODS):
        f = metrics[(metrics.method == method) & (metrics.horizon == 100)]
        values = f.groupby("state").NRMSE.mean().reindex(STATES).to_numpy()
        ax.plot(np.r_[angles, angles[0]], np.r_[values, values[0]], color=COLORS[method], ls=STYLES[i], lw=.8, label=NAMES[method])
    ax.set_theta_offset(np.pi/2); ax.set_theta_direction(-1)
    ax.set_xticks(angles, ("Rotor speed", "Generator\nspeed", "Generator torque", "Pitch angle"))
    ax.tick_params(axis="x", pad=9); ax.set_ylim(bottom=0)
    ax.set_title("100-step NRMSE (%) · lower is better", pad=22, fontweight="bold")
    ax.grid(alpha=.25); ax.legend(loc="lower center", bbox_to_anchor=(.5, -.32), ncol=2, frameon=False)
    suite.save(fig, "fig05_comparison_radar", horizon=100, normalization="100 * RMSE / frozen training SD")


def ablation_figures(suite, metrics):
    for h in HORIZONS:
        fig, axes = plt.subplots(2, 2, figsize=(7.16, 5), layout="constrained")
        for j, (state, label) in enumerate(zip(STATES, LABELS)):
            ax = axes.flat[j]
            for i, m in enumerate(ABLATIONS):
                values = metrics[(metrics.method == m) & (metrics.horizon == h) & (metrics.state == state)].NRMSE.to_numpy()
                ax.bar(i, values.mean(), width=.55, color=COLORS[m], alpha=.65, edgecolor="#59636D", linewidth=.6)
                ax.errorbar(i, values.mean(), yerr=values.std(ddof=1), color="#30343A", fmt="none", capsize=3, lw=.8)
            ax.set_xticks(range(len(ABLATIONS)), [NAMES[m] if m != "rolling_hankel" else "Full"
                                                for m in ABLATIONS])
            ax.set_xlim(-.5, len(ABLATIONS)-.5)
            ax.set_ylabel("NRMSE (%)"); ax.set_xlabel("Model configuration")
            ax.set_title(f"({chr(97+j)}) {label}", fontweight="bold"); grid(ax)
            ax.set_ylim(bottom=0)
        fig.suptitle(f"{h}-step ablation comparison", fontsize=9, fontweight="bold")
        suite.save(fig, f"fig06_ablation_{h}steps", horizon=h, errorbar="sample SD of three seed means")


def extrema_line(x, y, bins=1800):
    """Retain each time block's extrema in original order; no smoothing."""
    if len(y) <= 4*bins: return x, y
    selected = [0, len(y)-1]
    for a, b in zip(np.linspace(0, len(y), bins+1, dtype=int)[:-1],
                    np.linspace(0, len(y), bins+1, dtype=int)[1:]):
        selected.extend((a, b-1, a+int(np.argmin(y[a:b])), a+int(np.argmax(y[a:b]))))
    selected = np.unique(selected)
    return x[selected], y[selected]


def generalization_figures(suite, protocol, horizons=GEN_HORIZONS):
    for h in horizons:
        starts = protocol["starts_by_horizon"][str(h)]
        fig, axes = plt.subplots(4, 3, figsize=(7.16, 5), sharex="col", layout="constrained")
        fig.get_layout_engine().set(rect=(0, 0, 1, .92))
        for col, start in enumerate(starts):
            b = suite.bundle("Generalization_Test", "rolling_hankel", h, start)
            x = b["time"]/(3600 if h >= 10000 else 1)
            prediction = b["predictions"].mean(axis=0)
            axes[0, col].set_title(f"Start {col+1}: {b['timestamp'][11:19]}", fontweight="bold")
            for row, (label, unit) in enumerate(zip(LABELS, UNITS)):
                ax = axes[row, col]
                ax.plot(*extrema_line(x, b["truth"][:, row]), color=OBSERVED, lw=.5)
                ax.plot(*extrema_line(x, prediction[:, row]), color=COLORS["rolling_hankel"], lw=.55, ls="--")
                grid(ax)
                if col == 0: ax.set_ylabel(f"{label}\n({unit})")
                if row == 3: ax.set_xlabel("Elapsed time (h)" if h >= 10000 else "Elapsed time (s)")
        fig.legend(handles=[Line2D([], [], color=OBSERVED, lw=.55, label="Observed"),
                            Line2D([], [], color=COLORS["rolling_hankel"], lw=.6, ls="--", label=f"RHDK · {h:,}-step rollout")],
                   loc="upper center", ncol=2, frameon=False)
        suite.save(fig, f"fig07_generalization_{h}steps", horizon=h, starts=starts,
                   rendering="long traces retain block min/max and endpoints, no smoothing")


def long_horizon_figure(export_formats=("png", "pdf"), overview_only=False):
    """Seed-66 single-start long rollout, with vector export from original curves."""
    from matplotlib.patches import ConnectionPatch, Rectangle

    seed, start, horizon, width = 66, 18250, 50000, 50
    output = OUT / f"Long_Horizon_seed{seed}_start{start}"
    output.mkdir(parents=True, exist_ok=True)
    protected = {str(p): sha(p) for p in RESULT.rglob("*.png") if output not in p.parents}
    style()
    suite = Suite()
    base = RESULT / "Generalization_Test" / f"seed_{seed}"
    protocol = suite.read_json(base / "metrics/evaluation_protocol.json")
    assert start in protocol["starts_by_horizon"][str(horizon)]
    assert protocol["future_state_feedback"] is False and protocol["scaler"] == "0101 train only"
    path = base / f"trajectories/rolling_hankel_seed_{seed}_start_{start}_horizon_{horizon}.csv"
    frame = suite.csv(path)
    actual = frame[[f"{s}_actual" for s in STATES]].to_numpy(float)
    predicted = frame[[f"{s}_predicted" for s in STATES]].to_numpy(float)
    error = frame[[f"{s}_error" for s in STATES]].to_numpy(float)
    time = pd.to_datetime(frame.Time, errors="raise")
    elapsed = (time-time.iloc[0]).dt.total_seconds().to_numpy()
    assert len(frame) == horizon and np.array_equal(elapsed, np.arange(horizon))
    assert np.isfinite(np.concatenate((actual, predicted, error))).all()
    assert np.allclose(error, predicted-actual, rtol=1e-5, atol=1e-8)
    dataset = suite.csv(RESULT / "datasets/processed_0104.csv")
    target = dataset.iloc[start:start+horizon]
    assert frame.Time.equals(target.Time.reset_index(drop=True))
    restored = target[list(STATES)].to_numpy()*suite.sd + np.array([suite.scaler["mean"][s] for s in STATES])
    assert np.allclose(restored, actual, rtol=1e-7, atol=1e-6)
    metrics = suite.csv(base / "metrics/metrics_by_start.csv")
    saved = metrics[(metrics.horizon == horizon) & (metrics.start == start)].set_index("state").reindex(STATES)
    rmse = np.sqrt(np.mean(error**2, axis=0))
    assert np.allclose(rmse, saved.RMSE.to_numpy(), rtol=1e-5, atol=1e-7)

    # Select from observed dynamics only; predictions cannot influence selection.
    ranges = pd.DataFrame(actual/suite.sd).rolling(width)
    scores = ((ranges.max()-ranges.min())**2).sum(axis=1).to_numpy()
    windows = []
    for tag, lo, hi in (("A", 0, horizon//2), ("B", 3*horizon//4, horizon)):
        end = lo+width-1+int(np.argmax(scores[lo+width-1:hi]))
        windows.append(dict(tag=tag, first=end-width+1, stop=end+1))
    outputs = []

    def save(fig, name):
        for suffix in export_formats:
            file = output / f"{name}.{suffix}"
            fig.savefig(file, dpi=600, bbox_inches="tight", facecolor="white")
            outputs.append(dict(file=file.name, sha256=sha(file)))
            print(f"SAVED {file.name}", flush=True)
        plt.close(fig)

    def lines(ax, x, a, b, overview=False):
        ax.plot(x, a, color=OBSERVED, lw=.5 if overview else .7, label="Observed")
        ax.plot(x, b, color=COLORS["rolling_hankel"], lw=.55 if overview else .75,
                ls="--", label="RHDK (seed 66)")
        grid(ax)

    def panel(ax, row, insets=True):
        lines(ax, elapsed/3600, actual[:, row], predicted[:, row], overview=True)
        ax.set_xlim(0, elapsed[-1]/3600)
        ax.set_ylabel(f"{LABELS[row]}\n({UNITS[row]})")
        ax.set_title(f"({chr(97+row)}) {LABELS[row]}", loc="left", fontweight="bold", pad=5)
        if not insets:
            ax.margins(y=.1)
            return
        low = min(actual[:, row].min(), predicted[:, row].min())
        high = max(actual[:, row].max(), predicted[:, row].max())
        span = max(high-low, 1e-6)
        # Reserved upper headroom keeps inset boxes away from all trajectory data.
        ax.set_ylim(low-.10*span, high+1.35*span)
        for k, window in enumerate(windows):
            a, b = window["first"], window["stop"]
            detail = ax.inset_axes([.12+.46*k, .70, .31, .24], zorder=8)
            lines(detail, elapsed[a:b]-elapsed[a], actual[a:b, row], predicted[a:b, row])
            detail.set_xlim(0, width-1)
            detail.margins(y=.15)
            detail.set_xticks([0, 25, 49])
            detail.yaxis.set_major_locator(MaxNLocator(nbins=2))
            detail.tick_params(labelsize=8, length=2, pad=1)
            detail.set_title(f"{window['tag']} · {elapsed[a]/3600:.2f} h · 50 steps", fontsize=8, pad=2)
            detail.set_xlabel("Local elapsed time (s)", fontsize=8, labelpad=0)
            detail.spines[["top", "right"]].set_visible(True)
            ymin, ymax = detail.get_ylim()
            box = Rectangle((elapsed[a]/3600, ymin), (width-1)/3600, ymax-ymin,
                            fill=False, edgecolor="#656565", linestyle="--", linewidth=.65)
            ax.add_patch(box)
            connector = ConnectionPatch(xyA=(1, 0), coordsA=detail.transAxes,
                                        xyB=((elapsed[a]+24.5)/3600, ymax), coordsB=ax.transData,
                                        color="#777777", linestyle="--", linewidth=.6,
                                        arrowstyle="->", mutation_scale=6, zorder=6,
                                        connectionstyle="angle,angleA=-90,angleB=0,rad=0")
            ax.add_artist(connector)
            assert len(detail.lines) == 2 and len(detail.lines[0].get_ydata()) == width

    fig, axes = plt.subplots(4, 1, figsize=(7.16, 9.6), sharex=True)
    fig.subplots_adjust(left=.11, right=.985, bottom=.055, top=.945, hspace=.42)
    for row, ax in enumerate(axes):
        panel(ax, row)
    axes[-1].set_xlabel("Elapsed time (h)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False)
    save(fig, "long_horizon_seed66_overview_insets")
    if overview_only:
        assert all(sha(p) == digest for p, digest in suite.sources.items())
        assert all(sha(p) == digest for p, digest in protected.items())
        manifest = dict(seed=seed, start=start, horizon=horizon, windows=windows,
                        sources=suite.sources, figures=outputs, source_code=sha(Path(__file__)),
                        no_reinitialization=True, seed_averaging=False, smoothing=False,
                        export="Original plotted curves and text; no raster embedding or data changes")
        (output / "pdf_export_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        return output
    for row, state in enumerate(STATES):
        fig, ax = plt.subplots(figsize=(7.16, 2.6), layout="constrained")
        panel(ax, row)
        ax.set_xlabel("Elapsed time (h)")
        save(fig, f"{state}_overview_insets")
        fig, ax = plt.subplots(figsize=(7.16, 2.1), layout="constrained")
        panel(ax, row, insets=False)
        ax.set_xlabel("Elapsed time (h)")
        save(fig, f"{state}_overview")
        for window in windows:
            a, b = window["first"], window["stop"]
            fig, ax = plt.subplots(figsize=(3.4, 2.1), layout="constrained")
            lines(ax, elapsed[a:b]-elapsed[a], actual[a:b, row], predicted[a:b, row])
            ax.set(xlabel="Local elapsed time (s)", ylabel=f"{LABELS[row]} ({UNITS[row]})", xlim=(0, width-1))
            ax.set_title(f"{window['tag']} · {elapsed[a]/3600:.4f} h · 50 steps", fontweight="bold")
            save(fig, f"{state}_detail_{window['tag']}_50steps")
    assert len(outputs) == 17 * len(export_formats)
    assert all(sha(p) == digest for p, digest in suite.sources.items())
    assert all(sha(p) == digest for p, digest in protected.items())
    for window in windows:
        a, b = window["first"], window["stop"]
        window.update(samples=b-a, elapsed_seconds=[int(elapsed[a]), int(elapsed[b-1])],
                      timestamps=[frame.Time.iloc[a], frame.Time.iloc[b-1]])
    manifest = dict(seed=seed, start=start, horizon=horizon, dataset=protocol["dataset"],
                    forecast_timestamps=[frame.Time.iloc[0], frame.Time.iloc[-1]],
                    nominal_duration_hours=horizon/3600, timestamp_span_hours=elapsed[-1]/3600,
                    windows=windows, window_rule="50 observed samples; maximum sum of squared state ranges / frozen training SD squared, in first half and last quarter separately; no prediction-error selection",
                    sources=suite.sources, source_code=sha(Path(__file__)),
                    rmse=dict(zip(STATES, rmse.tolist())), dpi=600, figures=outputs,
                    no_reinitialization=True, seed_averaging=False, smoothing=False,
                    units=dict(zip(STATES, UNITS)), unit_basis="User-approved inferred engineering units; no additional rescaling",
                    protected_png_count=len(protected), protected_pngs_unchanged=True)
    (output / "long_horizon_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"COMPLETE: {len(outputs)} exports, 50000 aligned targets, unchanged inputs and {len(protected)} existing PNGs", flush=True)
    return output


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    previous = {str(p): sha(p) for p in RESULT.rglob("*")
                if p.suffix.lower() in (".png", ".pdf") and OUT not in p.parents}
    style(); suite = Suite()
    main_protocol = suite.protocol("Main_Experiment", HORIZONS)
    gen_protocol = suite.protocol("Generalization_Test", GEN_HORIZONS)
    for folder in ("Comparison_Experiment", "Ablation_Experiment"):
        p = suite.read_json(RESULT / folder / "protocol/evaluation_protocol.json")
        if p["starts_by_horizon"] != main_protocol["starts_by_horizon"]:
            raise ValueError(f"Main/comparison/ablation starts mismatch: {folder}")
    # Validate all comparison/ablation trajectories against stored metrics first.
    comp = suite.metrics("Comparison_Experiment", "comparison", METHODS, main_protocol)
    abl = suite.metrics("Ablation_Experiment", "ablation", ABLATIONS, main_protocol)
    print(f"VALIDATED {suite.metrics_checks} stored RMSE entries", flush=True)
    dataset_figures(suite)
    main_figure(suite, main_protocol)
    comparison_figure(suite, comp, main_protocol)
    radar_figure(suite, comp)
    ablation_figures(suite, abl)
    generalization_figures(suite, gen_protocol)
    if len(suite.figures) != 13:
        raise AssertionError("Expected exactly thirteen figures")
    if any(not Path(p).exists() or sha(p) != digest for p, digest in previous.items()):
        raise AssertionError("Pre-existing figure changed")
    if any(sha(p) != digest for p, digest in suite.sources.items()):
        raise AssertionError("Input changed during plotting")
    manifest = dict(figures=suite.figures, sources=suite.sources, dpi=600,
        protected_old_figures=len(previous), protected_old_figures_unchanged=True,
        rmse_values_recomputed=suite.metrics_checks,
        method_colors=COLORS, ablation_methods=list(ABLATIONS),
        NRMSE="100 * RMSE / frozen 0101 training SD; starts averaged within seed before seed mean/SD",
        units=dict(zip(STATES, UNITS)), unit_basis="User-approved inferred units, not manufacturer calibration; no data rescaling",
        source_recipe="datasets/advanced.multi_y_gradient_hist/original.py (64-strip gradient construction)",
        seed_mean="arithmetic mean of seeds 66,67,68; no best-seed selection",
        source_code=sha(Path(__file__)))
    (OUT / "figure_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"COMPLETE: 13 PNG/PDF pairs; {len(previous)} old figures unchanged; {len(suite.sources)} inputs unchanged", flush=True)


def manuscript_pdfs():
    """Export manuscript Figs. 3, 4, 5, 7, 8 and 9; do not touch existing PNGs."""
    OUT.mkdir(parents=True, exist_ok=True)
    protected = {str(p): sha(p) for p in OUT.rglob("*.png")}
    style()
    suite = Suite(export_formats=("pdf", "svg"))
    main_protocol = suite.protocol("Main_Experiment", HORIZONS)
    gen_protocol = suite.protocol("Generalization_Test", GEN_HORIZONS)
    comp_protocol = suite.read_json(RESULT / "Comparison_Experiment/protocol/evaluation_protocol.json")
    if comp_protocol["starts_by_horizon"] != main_protocol["starts_by_horizon"]:
        raise ValueError("Main/comparison starts mismatch")
    comp = suite.metrics("Comparison_Experiment", "comparison", METHODS, main_protocol)
    dataset_figures(suite)
    main_figure(suite, main_protocol)
    comparison_figure(suite, comp, main_protocol)
    generalization_figures(suite, gen_protocol, horizons=(100,))
    assert len(suite.figures) == 5
    long_output = long_horizon_figure(export_formats=("pdf", "svg"), overview_only=True)
    assert all(sha(p) == digest for p, digest in protected.items())
    assert all(sha(p) == digest for p, digest in suite.sources.items())
    manifest = dict(figures=suite.figures, sources=suite.sources,
                    long_horizon_manifest=str((long_output / "pdf_export_manifest.json").relative_to(RESULT)),
                    rmse_values_recomputed=suite.metrics_checks,
                    protected_pngs_unchanged=True, source_code=sha(Path(__file__)),
                    export="Vector PDF from existing figure functions; original data, layout and aggregation retained")
    (OUT / "manuscript_pdf_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"COMPLETE: six manuscript PDFs; {suite.metrics_checks} stored RMSE entries verified; existing PNGs unchanged", flush=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--long-horizon-only", action="store_true",
                        help="Generate seed-66 overview/insets and separate panels without touching existing figures")
    parser.add_argument("--manuscript-pdf-only", action="store_true",
                        help="Export six manuscript PDFs without modifying existing PNGs or ablation outputs")
    args = parser.parse_args()
    if args.long_horizon_only and args.manuscript_pdf_only:
        parser.error("Choose only one export mode")
    if args.manuscript_pdf_only:
        manuscript_pdfs()
    elif args.long_horizon_only:
        long_horizon_figure()
    else:
        main()
