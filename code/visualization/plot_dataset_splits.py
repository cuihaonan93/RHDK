"""Plot prepared dataset split overview and normalized state distributions."""

from __future__ import annotations

import argparse
import json
import pandas as pd
from ..common import config_path, load_config
from ..data.data_contract import CANONICAL_STATES
from .plot_style import COLORS, save_png
import matplotlib.pyplot as plt


def run(config_path_value=None):
    config = load_config(config_path_value)
    data = config_path(config, config["paths"]["prepared_data"])
    output = data
    frames = {
        "train": pd.read_csv(data / "train.csv"),
        "validation": pd.read_csv(data / "val.csv"),
        "test": pd.read_csv(data / "test.csv"),
        "0104": pd.read_csv(data / "processed_0104.csv"),
    }
    scaler = json.loads((data / "scaler_0101_train.json").read_text(encoding="utf-8"))
    origin = pd.to_datetime(frames["train"]["Time"].iloc[0]).normalize()
    fig, axes = plt.subplots(
        4, 1, figsize=(7.2, 6.4), sharex=True, layout="constrained"
    )
    for axis, state in zip(axes, CANONICAL_STATES):
        for name in ("train", "validation", "test"):
            frame = frames[name]
            hours = (pd.to_datetime(frame["Time"]) - origin).dt.total_seconds() / 3600
            recorded = frame[state] * scaler["std"][state] + scaler["mean"][state]
            axis.axvspan(
                hours.iloc[0],
                hours.iloc[-1] + 1 / 3600,
                color=COLORS[name],
                alpha=0.15,
                linewidth=0,
                label=name,
            )
            axis.plot(hours, recorded, color=COLORS["actual"], linewidth=0.45)
        axis.set_ylabel(f"{state}\n(recorded scale)")
        axis.grid(axis="y", alpha=0.18)
        axis.set_xlim(0, 24)
        axis.set_xticks(range(0, 25, 4))
    axes[0].legend(frameon=False, ncol=3, loc="lower left")
    axes[0].set_title("0101: strictly chronological train / validation / test")
    axes[-1].set_xlabel("Time on 2023-01-01 (hour)")
    save_png(fig, output / "dataset_split_overview.png")
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.8), layout="constrained")
    palette = [
        COLORS[name] if name != "0104" else COLORS["generalization"] for name in frames
    ]
    for axis, state in zip(axes.flat, CANONICAL_STATES):
        boxes = axis.boxplot(
            [frames[name][state].to_numpy() for name in frames],
            tick_labels=["Train", "Val", "Test", "0104"],
            patch_artist=True,
            showfliers=False,
            whis=(5, 95),
            medianprops={"color": COLORS["actual"], "linewidth": 1.2},
        )
        for box, color in zip(boxes["boxes"], palette):
            box.set_facecolor(color)
            box.set_alpha(0.6)
        axis.set_title(state)
        axis.set_ylabel("Standardized value")
        axis.grid(axis="y", alpha=0.18)
    fig.suptitle(
        "Frozen 0101-train coordinates: median / IQR / 5-95% whiskers", fontsize=10
    )
    save_png(fig, output / "dataset_state_quantiles.png")
    plt.close(fig)
    return [
        output / "dataset_split_overview.png",
        output / "dataset_state_quantiles.png",
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config")
    args = parser.parse_args()
    print(run(args.config))
