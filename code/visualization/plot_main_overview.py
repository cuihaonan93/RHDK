"""Standalone Tavotto entry for the compact 4x3 main-experiment overview."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

HORIZONS = (100, 500, 1000)
SEEDS = (66, 67, 68)
STATES = ("RotorSpeed", "GeneratorSpeed", "GeneratorTorque", "PitchAngle")
LABELS = ("Rotor speed", "Generator speed", "Generator torque", "Pitch angle")
UNITS = ("rpm", "rpm", "kN·m", "°")
NAME = re.compile(r"rolling_hankel_seed_(\d+)_start_(\d+)_horizon_(\d+)\.csv")
ACTUAL = "#44484E"
PREDICTED = "#8C9BB7"
PREDICTION_BAND = "#B8C2D4"
AXIS_COLOR = "black"
GRID_COLOR = "#B0B0B0"
PANEL_FACE = "white"
ROOT = PROJECT_ROOT / "experiment" / "result" / "Main_Experiment"
OUTPUT = ROOT / "plots" / "main_trajectory_grid_100_500_1000steps.png"


def _load(path: Path, horizon: int) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {"Time"}
    for state in STATES:
        required.update({f"{state}_actual", f"{state}_predicted", f"{state}_error"})
    missing = required - set(frame.columns)
    if missing or len(frame) != horizon:
        raise ValueError(f"{path}: missing={sorted(missing)}, rows={len(frame)}")
    if not np.isfinite(frame.drop(columns=["Time"]).to_numpy(dtype=float)).all():
        raise ValueError(f"{path}: non-finite trajectory values")
    return frame


def main():
    protocol = json.loads((ROOT / "seed_66" / "metrics" / "evaluation_protocol.json").read_text(encoding="utf-8"))
    starts = {h: sorted(protocol["starts_by_horizon"][str(h)])[1] for h in HORIZONS}
    frames = {}
    for horizon in HORIZONS:
        start = starts[horizon]
        frames[horizon] = {
            seed: _load(ROOT / f"seed_{seed}" / "trajectories" /
                        f"rolling_hankel_seed_{seed}_start_{start}_horizon_{horizon}.csv", horizon)
            for seed in SEEDS
        }
        reference = frames[horizon][SEEDS[0]]
        reference_time = pd.to_datetime(reference["Time"], errors="raise")
        if reference_time.isna().any() or not reference_time.diff().dropna().eq(pd.Timedelta(seconds=1)).all():
            raise ValueError(f"H={horizon}: expected consecutive 1-second samples")
        for seed, frame in frames[horizon].items():
            if not frame["Time"].equals(reference["Time"]):
                raise ValueError(f"H={horizon}, seed={seed}: Time mismatch")
            for state in STATES:
                if not np.allclose(frame[f"{state}_actual"], reference[f"{state}_actual"], rtol=1e-9, atol=1e-10):
                    raise ValueError(f"H={horizon}, seed={seed}: truth mismatch")
                if not np.allclose(frame[f"{state}_predicted"] - frame[f"{state}_actual"], frame[f"{state}_error"], rtol=1e-5, atol=1e-8):
                    raise ValueError(f"H={horizon}, seed={seed}: inconsistent error")

    plt.rcParams.update({
        "font.family": "Times New Roman",
        "mathtext.fontset": "stix", "font.size": 8,
        "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
        "axes.linewidth": 0.8, "axes.edgecolor": AXIS_COLOR,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.labelcolor": "black", "text.color": "black",
        "axes.facecolor": "white", "figure.facecolor": "white",
        "xtick.color": AXIS_COLOR, "ytick.color": AXIS_COLOR,
        "xtick.direction": "out", "ytick.direction": "out",
    })
    fig, axes = plt.subplots(4, 3, figsize=(7.16, 5.0), sharex="col", layout="constrained")
    fig.get_layout_engine().set(rect=(0, 0, 1, .92))
    for col, horizon in enumerate(HORIZONS):
        truth_frame = frames[horizon][SEEDS[0]]
        time = np.arange(horizon, dtype=float)
        axes[0, col].set_title(f"{horizon}-step prediction", fontsize=9, fontweight="bold", pad=3)
        for row, (state, label) in enumerate(zip(STATES, LABELS)):
            ax = axes[row, col]
            ax.set_facecolor(PANEL_FACE)
            ax.plot(time, truth_frame[f"{state}_actual"], color=ACTUAL, linewidth=0.55,
                    solid_capstyle="round", zorder=3,
                    label="Observed" if row == 0 and col == 0 else None)
            seed_predictions = np.stack([
                frames[horizon][seed][f"{state}_predicted"].to_numpy()
                for seed in SEEDS
            ], axis=0)
            prediction = np.mean(seed_predictions, axis=0)
            prediction_low = np.min(seed_predictions, axis=0)
            prediction_high = np.max(seed_predictions, axis=0)
            ax.fill_between(time, prediction_low, prediction_high, color=PREDICTION_BAND,
                            alpha=0.20, linewidth=0, zorder=1)
            ax.plot(time, prediction, color=PREDICTED, linestyle=(0, (5.0, 2.4)),
                    linewidth=0.60, dash_capstyle="round", zorder=4,
                    label="Mean prediction (3 seeds)" if row == 0 and col == 0 else None)
            ax.grid(axis="y", color=GRID_COLOR, alpha=0.16, linewidth=0.8, zorder=0)
            ax.tick_params(labelsize=8, direction="out", width=0.8, length=3.5)
            if col == 0:
                ax.set_ylabel(f"{label}\n({UNITS[row]})", fontsize=9, labelpad=3)
            if row == 3:
                ax.set_xlabel("Elapsed time (s)", fontsize=9)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.995),
               ncol=2, frameon=False, fontsize=8)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    (OUTPUT.with_suffix(".json")).write_text(json.dumps({
        "horizons": list(HORIZONS), "states": list(STATES), "seeds": list(SEEDS),
        "start_indices": starts, "prediction": "arithmetic mean across seeds",
        "units": dict(zip(STATES, UNITS)),
        "unit_basis": "User-approved inferred engineering units; not manufacturer-certified. No data rescaling.",
        "seed_band": "pointwise seed min-max, not a confidence interval",
        "colors": {"observed": ACTUAL, "predicted": PREDICTED},
        "line_widths_pt": {"observed": 0.55, "predicted": 0.60},
        "format": "PNG", "dpi": 600,
    }, indent=2), encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
