"""Approved color-blind-friendly palette and PNG writer."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 10,
        "legend.fontsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "savefig.facecolor": "white",
    }
)

COLORS = {
    "actual": "#30363D",
    "main": "#4C8C87",
    "linear_dmdc": "#E69F00",
    "edmdc": "#009E73",
    "deep_koopman": "#CC79A7",
    "neural_narx": "#D55E00",
    "train": "#4C78A8",
    "validation": "#F2A541",
    "test": "#D9534F",
    "generalization": "#59A14F",
}


def save_png(figure, path: str | Path) -> None:
    destination = Path(path)
    if destination.suffix.lower() != ".png":
        raise ValueError("only PNG output is approved")
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=500, bbox_inches="tight")
