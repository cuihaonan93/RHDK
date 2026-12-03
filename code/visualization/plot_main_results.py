"""Plot complete main-experiment rollouts, seed means, and training histories."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Tavotto imports this file as a standalone module. Make the repository root
# visible without requiring the worker to start from the project directory.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Select Agg and the approved style before importing pyplot.  The fallback
# keeps Tavotto's single-file module loader compatible with this package script.
try:
    from .plot_style import COLORS, save_png
    from ..common import config_path, load_config
    from ..data.data_contract import CANONICAL_STATES
except ImportError:
    from experiment.code.visualization.plot_style import COLORS, save_png
    from experiment.code.common import config_path, load_config
    from experiment.code.data.data_contract import CANONICAL_STATES
import matplotlib.pyplot as plt


HORIZONS = (100, 500, 1000)
SEEDS = (66, 67, 68)
LINESTYLES = ("-", "--", ":")
STATE_LABELS = ("Rotor speed", "Generator speed", "Generator torque", "Pitch angle")
TRAJECTORY_NAME = re.compile(
    r"rolling_hankel_seed_(\d+)_start_(\d+)_horizon_(\d+)\.csv"
)
COMPONENTS = ("rollout", "reconstruction", "stability")


def _load_trajectories(directory, seed=None, expected_starts=None):
    """Only load the exact main method/seed; never truncate a set of starts."""
    directory = Path(directory)
    candidates = []
    for path in sorted(directory.glob("rolling_hankel_seed_*_start_*_horizon_*.csv")):
        match = TRAJECTORY_NAME.fullmatch(path.name)
        if match:
            item_seed, start, horizon = map(int, match.groups())
            if horizon in HORIZONS:
                candidates.append((item_seed, start, horizon, path))
    if seed is None:
        parent = next(
            (
                match
                for ancestor in (directory.parent, directory.parent.parent)
                if (match := re.fullmatch(r"seed_(\d+)", ancestor.name))
            ),
            None,
        )
        found = {item[0] for item in candidates}
        if parent:
            seed = int(parent.group(1))
        elif len(found) == 1:
            seed = found.pop()
        else:
            raise ValueError(
                f"Specify a single seed for {directory}; found {sorted(found)}"
            )
    frames = {horizon: {} for horizon in HORIZONS}
    required = ["Time"] + [
        f"{state}_{suffix}"
        for state in CANONICAL_STATES
        for suffix in ("actual", "predicted", "error")
    ]
    for item_seed, start, horizon, path in candidates:
        if item_seed != seed:
            continue
        if start in frames[horizon]:
            raise ValueError(f"Seed {seed}, H={horizon}: duplicate start {start}")
        frame = pd.read_csv(path)
        missing = set(required) - set(frame.columns)
        if missing or len(frame) != horizon:
            raise ValueError(
                f"{path}: missing columns {sorted(missing)} or rows != {horizon}"
            )
        if frame["Time"].isna().any() or frame["Time"].duplicated().any():
            raise ValueError(f"{path}: invalid or duplicate Time values")
        values = frame[required[1:]].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"{path}: non-finite trajectory values")
        for state in CANONICAL_STATES:
            error = frame[f"{state}_predicted"] - frame[f"{state}_actual"]
            if not np.allclose(error, frame[f"{state}_error"], rtol=1e-5, atol=1e-8):
                raise ValueError(f"{path}: inconsistent {state} error column")
        frames[horizon][start] = frame
    for horizon, entries in frames.items():
        starts = sorted(entries)
        if len(starts) != 3:
            raise ValueError(
                f"Seed {seed}, H={horizon}: expected 3 starts, got {starts}"
            )
        if expected_starts is not None:
            expected = sorted(map(int, expected_starts[str(horizon)]))
            if starts != expected:
                raise ValueError(
                    f"Seed {seed}, H={horizon}: starts {starts} != {expected}"
                )
    return seed, frames


def _finish(fig, path):
    try:
        save_png(fig, path)
    finally:
        plt.close(fig)
    return Path(path)


def _elapsed(frame):
    # The approved data contract is dt=1 second, independent of absolute Time.
    return np.arange(len(frame), dtype=float)


def _style_grid(axes, error=False):
    for row, label in enumerate(STATE_LABELS):
        scale = "Absolute error\n(recorded scale)" if error else "Recorded scale"
        axes[row, 0].set_ylabel(f"{label}\n{scale}")
        for ax in axes[row]:
            ax.grid(alpha=0.18, linewidth=0.5)
            ax.tick_params(labelsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("Elapsed time (s)")


def _trajectory_plots(seed_frames, output, title):
    """Each column is a start, each row a state; all supplied seeds are drawn."""
    seeds = tuple(sorted(seed_frames))
    reference = seed_frames[seeds[0]]
    paths = []
    for horizon in HORIZONS:
        fig, axes = plt.subplots(4, 3, figsize=(10.8, 8.2), sharex="col")
        for column, start in enumerate(sorted(reference[horizon])):
            truth = reference[horizon][start]
            time = _elapsed(truth)
            axes[0, column].set_title(f"Start {start}")
            for row, state in enumerate(CANONICAL_STATES):
                ax = axes[row, column]
                ax.plot(
                    time,
                    truth[f"{state}_actual"],
                    color=COLORS["actual"],
                    linewidth=1.05,
                    label="Truth",
                )
                for index, seed in enumerate(seeds):
                    frame = seed_frames[seed][horizon][start]
                    style = LINESTYLES[SEEDS.index(seed) if seed in SEEDS else index]
                    ax.plot(
                        time,
                        frame[f"{state}_predicted"],
                        color=COLORS["main"],
                        linestyle=style,
                        linewidth=0.85,
                        label=f"Prediction · seed {seed}",
                    )
        _style_grid(axes)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.955),
            ncol=len(labels),
            frameon=False,
        )
        fig.suptitle(f"{title} · free rollout · H={horizon}", y=0.995)
        fig.tight_layout(rect=(0, 0, 1, 0.91))
        paths.append(_finish(fig, Path(output) / f"free_rollout_{horizon}steps.png"))
    return paths


def _horizon_grid_plot(seed_frames, output):
    """One 4x3 overview: states by horizons, using the protocol median start."""
    seeds = tuple(sorted(seed_frames))
    reference = seed_frames[seeds[0]]
    style_keys = ("font.family", "font.serif", "mathtext.fontset", "font.size")
    previous_style = {key: plt.rcParams[key] for key in style_keys}
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8,
    })
    fig, axes = plt.subplots(4, 3, figsize=(7.16, 5.0), sharex="col",
                             gridspec_kw={"wspace": 0.18, "hspace": 0.18})
    start_by_horizon = {}
    for column, horizon in enumerate(HORIZONS):
        starts = sorted(reference[horizon])
        if len(starts) != 3:
            raise ValueError(f"H={horizon}: expected three protocol starts, got {starts}")
        start = starts[1]
        start_by_horizon[str(horizon)] = start
        truth = reference[horizon][start]
        time = _elapsed(truth)
        axes[0, column].set_title(f"{horizon}-step prediction", fontsize=9, fontweight="bold")
        for row, state in enumerate(CANONICAL_STATES):
            ax = axes[row, column]
            ax.plot(time, truth[f"{state}_actual"], color=COLORS["actual"],
                    linewidth=0.85, label="Observed" if row == 0 and column == 0 else None)
            prediction = np.stack([
                seed_frames[seed][horizon][start][f"{state}_predicted"].to_numpy(dtype=float)
                for seed in seeds
            ]).mean(axis=0)
            ax.plot(time, prediction, color=COLORS["main"], linewidth=0.9,
                    linestyle="--", label="Mean prediction (3 seeds)"
                    if row == 0 and column == 0 else None)
            ax.grid(axis="y", alpha=0.16, linewidth=0.45)
            ax.tick_params(labelsize=7.5)
            if column == 0:
                ax.set_ylabel(STATE_LABELS[row], fontsize=8, labelpad=3)
            if row == 3:
                ax.set_xlabel("Forecast step (s)", fontsize=8)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center",
               bbox_to_anchor=(0.5, 0.995), ncol=2, frameon=False, fontsize=7.5)
    path = Path(output) / "main_trajectory_grid_100_500_1000steps.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    plt.rcParams.update(previous_style)
    return path, start_by_horizon


def _error_plot(seed_frames, output, title):
    seeds = tuple(sorted(seed_frames))
    reference = seed_frames[seeds[0]]
    fig, axes = plt.subplots(4, 3, figsize=(10.8, 8.2), sharex="col")
    for column, horizon in enumerate(HORIZONS):
        axes[0, column].set_title(f"H={horizon}")
        for index, start in enumerate(sorted(reference[horizon])):
            time = _elapsed(reference[horizon][start])
            for row, state in enumerate(CANONICAL_STATES):
                # Mean of absolute errors, not absolute error of the mean prediction.
                errors = np.stack(
                    [
                        np.abs(
                            seed_frames[seed][horizon][start][
                                f"{state}_error"
                            ].to_numpy()
                        )
                        for seed in seeds
                    ]
                )
                axes[row, column].plot(
                    time,
                    errors.mean(axis=0),
                    color=COLORS["main"],
                    linestyle=LINESTYLES[index],
                    linewidth=0.9,
                    label=f"Start {start}",
                )
        # Starts may differ by horizon; keep the matching legend above each column.
        axes[0, column].legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.18),
            ncol=1,
            frameon=False,
            fontsize=7,
        )
    _style_grid(axes, error=True)
    qualifier = (
        "mean absolute error across 3 seeds" if len(seeds) == 3 else "absolute error"
    )
    fig.suptitle(f"{title} · {qualifier}", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return _finish(fig, Path(output) / "free_rollout_error_100_500_1000steps.png")


def plot_directory(directory: str | Path, output: str | Path, title: str = "main"):
    """Compatible single-directory entry point (including explicitly supplied old paths)."""
    seed, frames = _load_trajectories(directory)
    label = f"{title.capitalize()} · seed {seed}"
    selected = {seed: frames}
    return _trajectory_plots(selected, output, label) + [
        _error_plot(selected, output, label)
    ]


def _validate_seed_alignment(seed_frames):
    reference = seed_frames[SEEDS[0]]
    for seed in SEEDS[1:]:
        for horizon in HORIZONS:
            entries = seed_frames[seed][horizon]
            if set(entries) != set(reference[horizon]):
                raise ValueError(
                    f"Seed {seed}, H={horizon}: starts differ across seeds"
                )
            for start, truth in reference[horizon].items():
                frame = entries[start]
                if not np.array_equal(
                    truth["Time"].to_numpy(), frame["Time"].to_numpy()
                ):
                    raise ValueError(
                        f"Seed {seed}, H={horizon}, start {start}: Time differs"
                    )
                columns = [f"{state}_actual" for state in CANONICAL_STATES]
                if not np.allclose(
                    truth[columns], frame[columns], rtol=1e-9, atol=1e-10
                ):
                    raise ValueError(
                        f"Seed {seed}, H={horizon}, start {start}: truth differs"
                    )


def _training_mean(root):
    columns = ["train_loss", "validation_loss"] + [
        f"{split}_{component}"
        for split in ("train", "validation")
        for component in COMPONENTS
    ]
    histories = []
    for seed in SEEDS:
        path = root / f"seed_{seed}" / "checkpoint" / "training_history.json"
        frame = pd.DataFrame(json.loads(path.read_text(encoding="utf-8")))
        missing = {"epoch", *columns} - set(frame.columns)
        if missing or frame.empty:
            raise ValueError(
                f"{path}: empty history or missing columns {sorted(missing)}"
            )
        values = frame[["epoch", *columns]].to_numpy(dtype=float)
        if not np.isfinite(values).all() or frame["epoch"].duplicated().any():
            raise ValueError(f"{path}: non-finite history or duplicate epochs")
        if (frame["epoch"] <= 0).any() or not np.equal(
            values[:, 0], values[:, 0].astype(int)
        ).all():
            raise ValueError(f"{path}: epochs must be positive integers")
        histories.append(frame.set_index("epoch")[columns].sort_index())
    common = histories[0].index
    for frame in histories[1:]:
        common = common.intersection(frame.index)
    if common.empty:
        raise ValueError(
            "Training histories have no common epochs across all three seeds"
        )
    values = np.stack([frame.loc[common].to_numpy() for frame in histories])
    return pd.DataFrame(values.mean(axis=0), index=common, columns=columns).sort_index()


def _training_plot(mean, output, root):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.5))
    for seed, style in zip(SEEDS, LINESTYLES):
        history = pd.DataFrame(
            json.loads(
                (
                    root / f"seed_{seed}" / "checkpoint" / "training_history.json"
                ).read_text(encoding="utf-8")
            )
        )
        for column, label, color in (
            ("train_loss", "Train", COLORS["train"]),
            ("validation_loss", "Val", COLORS["validation"]),
        ):
            axes[0].plot(
                history["epoch"],
                history[column],
                label=f"{label} {seed}",
                color=color,
                linestyle=style,
                linewidth=0.9,
            )
    component_colors = (COLORS["main"], COLORS["edmdc"], COLORS["deep_koopman"])
    for component, color in zip(COMPONENTS, component_colors):
        axes[1].plot(
            mean.index,
            mean[f"validation_{component}"],
            color=color,
            label=component.capitalize(),
            linewidth=1.1,
        )
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss (standardized coordinates)")
        ax.grid(alpha=0.18, linewidth=0.5)
        ax.legend(frameon=False, fontsize=8)
    if (mean[["train_loss", "validation_loss"]] > 0).all().all():
        axes[0].set_yscale("log")
    axes[0].set_title("Total loss")
    axes[1].set_title("Validation components (unweighted)")
    fig.suptitle(
        "Training: all seeds | Components: seed mean over common epochs", fontsize=10
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return _finish(fig, Path(output) / "training_curves.png")


def _metric_summary(seed_frames):
    """Average per-start metrics first, then compute sample SD over seed means."""
    rows = []
    for horizon in HORIZONS:
        for state in CANONICAL_STATES:
            seed_metrics = []
            for seed in SEEDS:
                start_metrics = []
                for frame in seed_frames[seed][horizon].values():
                    actual = frame[f"{state}_actual"].to_numpy(dtype=float)
                    error = frame[f"{state}_error"].to_numpy(dtype=float)
                    residual = np.sum(error**2)
                    centered = np.sum((actual - actual.mean()) ** 2)
                    start_metrics.append(
                        (
                            np.sqrt(np.mean(error**2)),
                            1 - residual / centered if centered > 0 else np.nan,
                        )
                    )
                # numpy deliberately propagates undefined R2, rather than dropping starts.
                seed_metrics.append(np.mean(start_metrics, axis=0))
            values = np.asarray(seed_metrics)
            rows.append(
                {
                    "method": "rolling_hankel",
                    "horizon": horizon,
                    "state": state,
                    "RMSE_mean": values[:, 0].mean(),
                    "RMSE_std": values[:, 0].std(ddof=1),
                    "R2_mean": values[:, 1].mean(),
                    "R2_std": values[:, 1].std(ddof=1),
                }
            )
    return pd.DataFrame(rows)


def _metric_plot(summary, output):
    fig, axes = plt.subplots(2, 4, figsize=(10.8, 5.5), sharex="col")
    for column, (state, label) in enumerate(zip(CANONICAL_STATES, STATE_LABELS)):
        frame = (
            summary[summary["state"] == state].set_index("horizon").loc[list(HORIZONS)]
        )
        axes[0, column].set_title(label)
        for row, metric in enumerate(("RMSE", "R2")):
            ax = axes[row, column]
            mean = frame[f"{metric}_mean"].to_numpy()
            sd = frame[f"{metric}_std"].to_numpy()
            valid = np.isfinite(mean) & np.isfinite(sd)
            ax.errorbar(
                np.arange(3)[valid],
                mean[valid],
                yerr=sd[valid],
                fmt="o-",
                color=COLORS["main"],
                linewidth=1,
                markersize=3.5,
                capsize=3,
            )
            if not valid.all():
                ax.text(
                    0.03,
                    0.04,
                    "Undefined R²: constant truth",
                    transform=ax.transAxes,
                    fontsize=7,
                )
            ax.set_xticks(np.arange(3), [str(horizon) for horizon in HORIZONS])
            ax.set_xlim(-0.3, 2.3)
            ax.grid(alpha=0.18, linewidth=0.5)
        axes[1, column].set_xlabel("Horizon (steps; dt=1 s)")
    axes[0, 0].set_ylabel("RMSE (recorded scale)")
    axes[1, 0].set_ylabel("R²")
    fig.suptitle("Main metrics · 3 seeds (3 starts/seed) · mean ± seed SD", fontsize=11)
    fig.text(
        0.5,
        0.015,
        "Each seed is averaged over its 3 starts before aggregation; SD uses ddof=1.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.94))
    return _finish(fig, Path(output) / "main_metric_summary.png")


def run(config_path_value=None):
    config = load_config(config_path_value)
    root = config_path(config, config["paths"]["main"])
    if sorted(config["training"]["seeds"]) != list(SEEDS):
        raise ValueError("Main plots require exactly seeds 66, 67, 68")
    if sorted(config["evaluation"]["main_horizons"]) != list(HORIZONS):
        raise ValueError("Main plots require exactly horizons 100, 500, 1000")
    seed_frames = {}
    for seed in SEEDS:
        protocol_path = root / f"seed_{seed}" / "metrics" / "evaluation_protocol.json"
        expected = None
        if protocol_path.exists():
            expected = json.loads(protocol_path.read_text(encoding="utf-8"))[
                "starts_by_horizon"
            ]
        _, seed_frames[seed] = _load_trajectories(
            root / f"seed_{seed}" / "trajectories", seed, expected
        )
    _validate_seed_alignment(seed_frames)
    training = _training_mean(root)
    summary = _metric_summary(seed_frames)
    metrics = root / "metrics"
    metrics.mkdir(parents=True, exist_ok=True)
    saved = pd.read_csv(metrics / "main_seed_summary.csv")
    for metric in ("RMSE", "R2"):
        keys = ["method", "horizon", "state"]
        recomputed = summary.sort_values(keys).reset_index(drop=True)
        recorded = saved.sort_values(keys).reset_index(drop=True)
        for suffix in ("mean", "std"):
            column = f"{metric}_{suffix}"
            if not np.allclose(
                recomputed[column],
                recorded[column],
                rtol=1e-5,
                atol=1e-6,
                equal_nan=True,
            ):
                raise ValueError(
                    f"Plot-derived {column} differs from evaluation summary"
                )
    paths = []
    for seed in SEEDS:
        selected = {seed: seed_frames[seed]}
        output = root / f"seed_{seed}" / "plots"
        title = f"Main · seed {seed}"
        paths.extend(_trajectory_plots(selected, output, title))
        paths.append(_error_plot(selected, output, title))
    output = root / "plots"
    overview, overview_starts = _horizon_grid_plot(seed_frames, output)
    paths.append(overview)
    (output / "main_trajectory_grid_100_500_1000steps.json").write_text(
        json.dumps({"horizons": list(HORIZONS), "states": list(CANONICAL_STATES),
                    "seeds": list(sorted(seed_frames)), "start_indices": overview_starts,
                    "start_selection": "middle of the three protocol-approved starts per horizon",
                    "prediction": "arithmetic mean across seeds 66, 67, 68",
                    "format": "PNG", "dpi": 500}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    paths.extend(_trajectory_plots(seed_frames, output, "Main · all 3 seeds"))
    paths.append(_error_plot(seed_frames, output, "Main"))
    paths.append(_training_plot(training, output, root))
    paths.append(_metric_plot(summary, output))
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config")
    args = parser.parse_args()
    print(run(args.config))


def main():
    """Tavotto entry point: run the default experiment configuration."""
    return run()
