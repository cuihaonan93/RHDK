"""Plot four turbine states from the standardized dataset splits.

The gradient histogram follows advanced.multi_y_gradient_hist/original.py:
64 alpha-gradient strips per bar, translucent overlapping bars, shared bins.
Unlike the reference's independent count axes, use a shared probability axis
to compare samples of unequal size. No normality or significance is assumed.
"""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "result" / "datasets"
RECIPE = DATA / "advanced.multi_y_gradient_hist" / "original.py"
OUTPUT = DATA

FIELDS = {"RotorSpeed": "Rotor speed", "GeneratorSpeed": "Generator speed",
          "GeneratorTorque": "Generator torque", "PitchAngle": "Pitch angle"}
COLORS = ["#D98986", "#8C9BB7", "#BBA594", "#65A494"]
UNITS = {"RotorSpeed": "rpm", "GeneratorSpeed": "rpm",
         "GeneratorTorque": "kN·m", "PitchAngle": "°", "WindSpeed": "m/s"}


def save(fig, name):
    fig.savefig(OUTPUT / f"{name}.png", dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def gradient_hist(ax, edges, fractions, color):
    vertices, facecolors = [], []
    rgb = to_rgb(color)
    for left, right, height in zip(edges[:-1], edges[1:], fractions):
        if height == 0:
            continue
        levels = np.linspace(0, height, 65)
        for k, (low, high) in enumerate(zip(levels[:-1], levels[1:])):
            x0 = left + .11 * (right-left)
            x1 = left + .89 * (right-left)
            vertices.append([(x0, low), (x1, low), (x1, high), (x0, high)])
            facecolors.append((*rgb, .02 + .76 * ((k+.5)/64)**.85))
    ax.add_collection(PolyCollection(vertices, facecolors=facecolors,
                                    edgecolors="none", antialiased=False))


def main():
    scaler = json.loads((DATA / "scaler_0101_train.json").read_text(encoding="utf-8"))
    files = {"Train": "train.csv", "Validation": "val.csv", "Test": "test.csv",
             "Generalization (0104)": "processed_0104.csv"}
    columns = [*FIELDS, "WindSpeed"]
    frames = {name: pd.read_csv(DATA / filename, usecols=columns)
              for name, filename in files.items()}
    for name, frame in frames.items():
        if not np.isfinite(frame.to_numpy(dtype=float)).all():
            raise ValueError(f"{name}: 存在缺失值或非有限数值")
        for key in columns:
            frame[key] = frame[key] * scaler["std"][key] + scaler["mean"][key]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    report = {"input_files": files, "scaler": "scaler_0101_train.json",
              "scale": "inverse-standardized recorded scale; no numerical unit conversion",
              "units": UNITS,
              "unit_basis": "User-approved inferred engineering units; not manufacturer-certified. Torque is 2 * grConverterTorque.",
              "time_dependence": "one-second observations, not independent replicates",
              "histogram": "25 common bins, within-group bin fractions", "variables": {}}
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 8,
                         "axes.labelsize": 9, "axes.titlesize": 9,
                         "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "legend.fontsize": 8, "mathtext.fontset": "stix",
                         "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.linewidth": 0.8,
                         "axes.edgecolor": "black", "axes.labelcolor": "black",
                         "text.color": "black", "xtick.color": "black", "ytick.color": "black",
                         "xtick.direction": "out", "ytick.direction": "out",
                         "axes.facecolor": "white", "figure.facecolor": "white"})
    fig1, axs1 = plt.subplots(2, 2, figsize=(7.16, 5.0), layout="constrained")
    for index, (key, label) in enumerate(FIELDS.items()):
        ax1 = axs1.flat[index]
        arrays = [frame[key].to_numpy() for frame in frames.values()]
        boxes = ax1.boxplot(arrays, patch_artist=True, showfliers=False,
                            widths=.55, medianprops={"color": "#30343A", "linewidth": 1.5},
                            whiskerprops={"color": "#6F7880"}, capprops={"color": "#6F7880"})
        for patch, color in zip(boxes["boxes"], COLORS):
            patch.set_facecolor(color); patch.set_alpha(.65); patch.set_edgecolor("#59636D")
        ax1.set_xticks(range(1, 5), ["Train", "Validation", "Test", "0104"])
        ax1.set_ylabel(f"{label} ({UNITS[key]})")
        ax1.set_title(f"({chr(97+index)}) {label}", loc="center", fontweight="bold")
        ax1.grid(axis="y", alpha=.16)
    fig2, ax2 = plt.subplots(figsize=(7.16, 5.0), layout="constrained")
    train = frames["Train"]["WindSpeed"].to_numpy()
    general = frames["Generalization (0104)"]["WindSpeed"].to_numpy()
    edges = np.histogram_bin_edges(np.concatenate((train, general)), bins=25)
    entry = {"groups": {}, "bin_edges": edges.tolist()}
    for name, arr, color in (("Train", train, COLORS[0]), ("Generalization (0104)", general, COLORS[1])):
        counts = np.histogram(arr, bins=edges)[0]
        assert counts.sum() == len(arr)
        gradient_hist(ax2, edges, counts / len(arr), color)
        entry["groups"][name] = {"n": len(arr), "counts": counts.tolist(),
                                  "mean": float(np.mean(arr)), "std_population": float(np.std(arr))}
    ax2.set_xlim(edges[0], edges[-1]); ax2.set_ylim(bottom=0)
    ax2.autoscale_view(scalex=False, scaley=True)
    ax2.set_xlabel("Wind speed (m/s)")
    ax2.set_ylabel("Relative frequency")
    ax2.spines[["top", "right"]].set_visible(True)
    ax2.tick_params(direction="in")
    ax2.legend(handles=[Patch(facecolor=COLORS[0], alpha=.7, label="Train Dataset"),
                        Patch(facecolor=COLORS[1], alpha=.7, label="Generalization Dataset")],
               frameon=False, loc="upper right")
    report["variables"]["WindSpeed"] = entry
    save(fig1, "four_state_boxplots")
    save(fig2, "train_vs_0104_wind_speed")
    (OUTPUT / "two_figure_statistics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved one four-panel boxplot and one wind-speed histogram.", flush=True)


if __name__ == "__main__":
    main()
