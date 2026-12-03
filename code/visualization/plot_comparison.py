"""Stage-C comparison: every method, seed, horizon and protocol start.

Inputs (including frozen main trajectories and summary metrics) are read-only.
Only PNG figures and their provenance manifest are written under comparison/plots.
"""

from __future__ import annotations

import argparse
import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

# Configure the approved noninteractive backend before importing pyplot.
from .plot_style import COLORS, save_png
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from ..common import config_path, load_config
from ..data.data_contract import CANONICAL_STATES


METHODS = ("rolling_hankel", "linear_dmdc", "edmdc", "deep_koopman", "neural_narx")
SEEDS = (66, 67, 68)
HORIZONS = (100, 500, 1000)
LABELS = {
    "rolling_hankel": "Rolling Hankel (main)",
    "linear_dmdc": "Affine DMDc-style",
    "edmdc": "EDMDc",
    "deep_koopman": "Deep Koopman",
    "neural_narx": "Controlled MLP",
}
METHOD_COLORS = {m: COLORS["main" if m == "rolling_hankel" else m] for m in METHODS}
STATES = tuple(CANONICAL_STATES)


def _load_starts(protocol_path):
    if not protocol_path.is_file():
        raise FileNotFoundError(
            f"Missing comparison evaluation protocol: {protocol_path}"
        )
    with protocol_path.open(encoding="utf-8") as handle:
        protocol = json.load(handle)
    starts = {}
    for horizon in HORIZONS:
        values = protocol.get("starts_by_horizon", {}).get(str(horizon))
        if (
            not isinstance(values, list)
            or len(values) != 3
            or any(type(value) is not int or value < 0 for value in values)
            or len(set(values)) != 3
        ):
            raise ValueError(
                f"Protocol must specify three distinct integer starts for H={horizon}"
            )
        starts[horizon] = tuple(values)
    return starts


def _time_values(frame, path):
    """Accept recorded numeric or datetime Time; plot elapsed, never row indices."""
    raw = frame["Time"]
    if raw.isna().any():
        raise ValueError(f"Missing Time values: {path}")
    numeric = pd.to_numeric(raw, errors="coerce")
    if numeric.notna().all():
        values = numeric.to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite Time: {path}")
        x = values - values[0]
        label = "Elapsed Time (recorded units)"
    else:
        dates = pd.to_datetime(raw, errors="coerce", utc=True)
        if dates.isna().any():
            raise ValueError(
                f"Time is neither finite numeric nor valid datetime: {path}"
            )
        x = (dates - dates.iloc[0]).dt.total_seconds().to_numpy()
        label = "Elapsed time (s)"
    if not np.isfinite(x).all() or not (np.diff(x) > 0).all():
        raise ValueError(f"Time must be finite and strictly increasing: {path}")
    return x, label


def _load_trajectories(root, main_root, starts):
    columns = {
        "Time",
        *(f"{s}_{kind}" for s in STATES for kind in ("actual", "predicted", "error")),
    }
    bundles, sources = {}, {}
    for horizon in HORIZONS:
        for start in starts[horizon]:
            truth, reference_time, x, xlabel = None, None, None, None
            predictions, errors, files = {}, {}, []
            for method in METHODS:
                method_predictions, method_errors = [], []
                for seed in SEEDS:
                    base = main_root if method == "rolling_hankel" else root / method
                    path = (
                        base
                        / f"seed_{seed}"
                        / "trajectories"
                        / f"{method}_seed_{seed}_start_{start}_horizon_{horizon}.csv"
                    )
                    if not path.is_file():
                        raise FileNotFoundError(f"Missing required trajectory: {path}")
                    frame = pd.read_csv(path)
                    if (
                        len(frame) != horizon
                        or len(frame.columns) != 13
                        or set(frame.columns) != columns
                    ):
                        raise ValueError(
                            f"Expected {horizon} rows and exactly Time + 12 state columns: {path}"
                        )
                    try:
                        values = frame[
                            [c for c in frame.columns if c != "Time"]
                        ].to_numpy(dtype=float)
                    except (TypeError, ValueError) as exc:
                        raise ValueError(f"Nonnumeric state data: {path}") from exc
                    if not np.isfinite(values).all():
                        raise ValueError(f"Nonfinite state data: {path}")
                    current_x, current_label = _time_values(frame, path)
                    actual = frame[[f"{s}_actual" for s in STATES]].to_numpy(
                        dtype=float
                    )
                    predicted = frame[[f"{s}_predicted" for s in STATES]].to_numpy(
                        dtype=float
                    )
                    error = frame[[f"{s}_error" for s in STATES]].to_numpy(dtype=float)
                    with np.errstate(over="ignore", invalid="ignore"):
                        difference = predicted - actual
                    if not np.isfinite(difference).all() or not np.allclose(
                        error, difference, rtol=1e-5, atol=1e-8
                    ):
                        raise ValueError(
                            f"Error column must equal predicted - actual: {path}"
                        )
                    if truth is None:
                        truth, reference_time = actual, frame["Time"].copy()
                        x, xlabel = current_x, current_label
                    elif not frame["Time"].equals(reference_time) or not np.allclose(
                        actual, truth, rtol=1e-10, atol=1e-10
                    ):
                        raise ValueError(
                            f"Truth/Time mismatch across methods or seeds, H={horizon}, start={start}: {path}"
                        )
                    method_predictions.append(predicted)
                    method_errors.append(error)
                    files.append(str(path.resolve()))
                predictions[method] = np.stack(method_predictions)
                errors[method] = np.stack(method_errors)
            bundles[horizon, start] = {
                "truth": truth,
                "x": x,
                "xlabel": xlabel,
                "predictions": predictions,
                "errors": errors,
            }
            sources[horizon, start] = files
    return bundles, sources


def _load_metrics(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing comparison metrics summary: {path}")
    frame = pd.read_csv(path)
    required = {
        "method",
        "horizon",
        "state",
        "RMSE_mean",
        "RMSE_std",
        "R2_mean",
        "R2_std",
    }
    if not required.issubset(frame.columns):
        raise ValueError(
            f"Missing summary columns {sorted(required - set(frame.columns))}: {path}"
        )
    if frame.duplicated(["method", "horizon", "state"]).any():
        raise ValueError(f"Duplicate method/horizon/state summary keys: {path}")
    expected = {(m, h, s) for m in METHODS for h in HORIZONS for s in STATES}
    actual = set(
        frame[["method", "horizon", "state"]].itertuples(index=False, name=None)
    )
    if actual != expected:
        raise ValueError(
            f"Summary keys mismatch; missing={sorted(expected - actual)}, unexpected={sorted(actual - expected, key=str)}"
        )
    value_columns = [c for c in frame.columns if c.endswith(("_mean", "_std"))]
    try:
        values = frame[value_columns].to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Nonnumeric summary metrics: {path}") from exc
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite summary metrics: {path}")
    frame[value_columns] = values
    if (frame["RMSE_mean"] <= 0).any():
        raise ValueError("All RMSE means must be strictly positive for log/ratio plots")
    if (frame[[c for c in value_columns if c.endswith("_std")]] < 0).any().any():
        raise ValueError("Metric standard deviations must be nonnegative")
    indexed = frame.set_index(["method", "horizon", "state"])
    # Preflight derived quantities before saving any figures.
    for horizon in HORIZONS:
        for state in STATES:
            denominator = float(
                indexed.loc[("rolling_hankel", horizon, state), "RMSE_mean"]
            )
            for method in METHODS:
                row = indexed.loc[(method, horizon, state)]
                mean, std = float(row["RMSE_mean"]), float(row["RMSE_std"])
                if not all(
                    np.isfinite(v)
                    for v in (mean + std, mean / denominator, std / denominator)
                ):
                    raise ValueError(
                        f"Metric overflow for {method}, H={horizon}, {state}"
                    )
    return indexed


def _seed_mean(values):
    # Divide before summing to avoid unnecessary overflow for unstable methods.
    return np.sum(values / len(SEEDS), axis=0)


def _linthresh(truth):
    return max(float(np.median(np.abs(truth))) * 0.01, 1e-8)


def _finish(fig, output, filename, title, caption, legend="methods"):
    fig.suptitle(title, y=0.995, fontsize=12)
    handles = [Line2D([], [], color=METHOD_COLORS[m], label=LABELS[m]) for m in METHODS]
    if legend == "truth":
        handles.insert(0, Line2D([], [], color=COLORS["actual"], label="Truth"))
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.968),
        ncol=len(handles),
        frameon=False,
        fontsize=8,
    )
    fig.text(0.5, 0.012, caption, ha="center", va="bottom", fontsize=8)
    fig.tight_layout(rect=(0.01, 0.075, 0.99, 0.915))
    path = output / filename
    try:
        save_png(fig, path)
    finally:
        plt.close(fig)
    return path


def _overview(bundles, starts, horizon, output, absolute_error=False):
    fig, axes = plt.subplots(4, 3, figsize=(15, 11), squeeze=False)
    for column, start in enumerate(starts[horizon]):
        bundle = bundles[horizon, start]
        for row, state in enumerate(STATES):
            ax = axes[row, column]
            truth = bundle["truth"][:, row]
            if not absolute_error:
                ax.plot(
                    bundle["x"],
                    truth,
                    color=COLORS["actual"],
                    lw=0.7,
                    alpha=0.65,
                    zorder=1,
                )
            for method in METHODS:
                values = (
                    np.abs(bundle["errors"][method])
                    if absolute_error
                    else bundle["predictions"][method]
                )
                ax.plot(
                    bundle["x"],
                    _seed_mean(values)[:, row],
                    color=METHOD_COLORS[method],
                    lw=1,
                )
            ax.set_yscale("symlog", linthresh=_linthresh(truth))
            if absolute_error:
                ax.set_ylim(bottom=0)
            ax.grid(alpha=0.2, which="both")
            if row == 0:
                ax.set_title(f"Protocol start {start}")
            if column == 0:
                ax.set_ylabel(
                    f"{state}\n{'Absolute error' if absolute_error else 'Recorded scale'} (symlog)"
                )
            if row == 3:
                ax.set_xlabel(bundle["xlabel"])
    kind = "absolute_error" if absolute_error else "trajectory"
    rule = (
        "Mean(|prediction - truth|) over seeds 66/67/68; NOT |mean prediction - truth|."
        if absolute_error
        else "Truth + arithmetic mean predictions over seeds 66/67/68; not a selected seed."
    )
    return _finish(
        fig,
        output,
        f"comparison_{kind}_{horizon}steps.png",
        f"Five-method {'absolute error' if absolute_error else 'trajectory'} overview | H={horizon}",
        rule
        + "\nSymlog retains all mismatch scales (linear near zero); per-panel threshold = max(1% median |truth|, 1e-8)."
        + "\nIndependent linear-scale method grids show full seed min-max ranges; no best-seed/start selection.",
        legend="methods" if absolute_error else "truth",
    )


def _method_grid(bundle, horizon, start, output):
    fig, axes = plt.subplots(4, 5, figsize=(19, 11), sharex=True, squeeze=False)
    for column, method in enumerate(METHODS):
        values = bundle["predictions"][method]
        mean = _seed_mean(values)
        for row, state in enumerate(STATES):
            ax = axes[row, column]
            ax.plot(
                bundle["x"],
                bundle["truth"][:, row],
                color=COLORS["actual"],
                lw=0.7,
                alpha=0.65,
                zorder=1,
            )
            ax.fill_between(
                bundle["x"],
                values[:, :, row].min(axis=0),
                values[:, :, row].max(axis=0),
                color=METHOD_COLORS[method],
                alpha=0.22,
            )
            ax.plot(
                bundle["x"], mean[:, row], color=METHOD_COLORS[method], lw=0.9, zorder=3
            )
            ax.grid(alpha=0.2)
            ax.ticklabel_format(
                axis="y", style="sci", scilimits=(-3, 4), useOffset=False
            )
            if row == 0:
                ax.set_title(LABELS[method])
            if column == 0:
                ax.set_ylabel(f"{state}\nRecorded scale")
            if row == 3:
                ax.set_xlabel(bundle["xlabel"])
    return _finish(
        fig,
        output,
        f"comparison_method_grid_{horizon}steps_start_{start}.png",
        f"Independent method scales | H={horizon} | protocol start {start}",
        "Lines: truth and arithmetic mean prediction over seeds 66/67/68. Shading: complete seed min-max range (not a confidence interval)."
        + "\nEach panel has its own full linear y-scale: unstable methods cannot compress other methods; no clipping or selected seeds.",
        legend="truth",
    )


def _metric_bars(metrics, output, relative=False):
    fig, axes = plt.subplots(4, 3, figsize=(15, 12), squeeze=False)
    positions = np.arange(len(METHODS))
    for column, horizon in enumerate(HORIZONS):
        for row, state in enumerate(STATES):
            ax = axes[row, column]
            denominator = (
                float(metrics.loc[("rolling_hankel", horizon, state), "RMSE_mean"])
                if relative
                else 1.0
            )
            means = np.array(
                [
                    metrics.loc[(m, horizon, state), "RMSE_mean"] / denominator
                    for m in METHODS
                ]
            )
            stds = np.array(
                [
                    metrics.loc[(m, horizon, state), "RMSE_std"] / denominator
                    for m in METHODS
                ]
            )
            # A log scale cannot display a nonpositive mean-SD endpoint. Preserve
            # the stored SD and upper endpoint; only truncate the drawn lower cap.
            lower = np.minimum(stds, means * (1 - 1e-6))
            ax.bar(
                positions,
                means,
                color=[METHOD_COLORS[m] for m in METHODS],
                width=0.65,
                yerr=np.vstack((lower, stds)),
                capsize=3,
                error_kw={"elinewidth": 0.8},
            )
            ax.set_yscale("log")
            ax.set_xticks(
                positions,
                ["Main", "DMDc", "EDMDc", "Deep K.", "Ctrl. MLP"],
                rotation=25,
            )
            ax.grid(axis="y", alpha=0.2, which="both")
            if relative:
                ax.axhline(1, color=COLORS["actual"], ls="--", lw=0.8)
            for position, mean in zip(positions, means):
                ax.annotate(
                    f"{mean:.3g}",
                    (position, mean),
                    xytext=(0, 4),
                    textcoords="offset points",
                    ha="center",
                    fontsize=7,
                )
            if row == 0:
                ax.set_title(f"H={horizon}")
            if column == 0:
                ax.set_ylabel(
                    f"{state}\n{'RMSE / main RMSE' if relative else 'RMSE'} (log)"
                )
    rule = (
        "Same-state/H RMSE divided by main RMSE_mean; main = 1. SD is divided by the same fixed denominator."
        if relative
        else "Stored RMSE_mean with +/- seed SD: average the three starts within each seed, then summarize seeds 66/67/68."
    )
    return _finish(
        fig,
        output,
        "comparison_relative_rmse.png" if relative else "comparison_rmse_logbar.png",
        (
            "Relative RMSE (lower is better)"
            if relative
            else "RMSE by method, state and horizon (lower is better)"
        ),
        rule
        + "\nLog axes retain every method. If mean - SD <= 1e-6 mean, the drawn lower cap is truncated to 1e-6 mean; stored SD is unchanged."
        + "\nSource: comparison_metrics_summary.csv (read-only; start-first, seed-second aggregation).",
    )


def _radar(metrics, output):
    fig, axes = plt.subplots(1, 3, figsize=(15, 6), subplot_kw={"projection": "polar"})
    angles = np.linspace(0, 2 * np.pi, len(STATES), endpoint=False)
    closed_angles = np.r_[angles, angles[0]]
    for ax, horizon in zip(axes, HORIZONS):
        for method in METHODS:
            ratios = np.array(
                [
                    metrics.loc[(method, horizon, state), "RMSE_mean"]
                    / metrics.loc[("rolling_hankel", horizon, state), "RMSE_mean"]
                    for state in STATES
                ]
            )
            scores = 1.0 / (1.0 + ratios)
            ax.plot(
                closed_angles,
                np.r_[scores, scores[0]],
                color=METHOD_COLORS[method],
                lw=1.4,
            )
        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        ax.set_xticks(
            angles,
            ["Rotor\nspeed", "Generator\nspeed", "Generator\ntorque", "Pitch\nangle"],
        )
        ax.tick_params(axis="x", pad=12, labelsize=8)
        ax.set_ylim(0, 1)
        ax.set_yticks([0.25, 0.5, 0.75, 1.0])
        ax.set_title(f"H={horizon}", pad=25)
        ax.grid(alpha=0.25)
    return _finish(
        fig,
        output,
        "comparison_radar.png",
        "Bounded RMSE score (higher is better)",
        "Score = 1 / (1 + RMSE_mean / same-state/H main RMSE_mean); fixed 0..1 scale; main = 0.5."
        + "\nThis monotone compression retains every method without clipping; poor methods approach zero."
        + "\nFor uncompressed numeric ratios see comparison_relative_rmse.png; no methods or states are omitted.",
    )


def run(config_path_value=None):
    config = load_config(config_path_value)
    root = config_path(config, config["paths"]["comparison"])
    main_root = config_path(config, config["paths"]["main"])
    output = root / "plots"
    protocol_path = root / "protocol" / "evaluation_protocol.json"
    metrics_path = root / "metrics" / "comparison_metrics_summary.csv"
    if tuple(config["training"]["seeds"]) != SEEDS:
        raise ValueError("Stage C requires all seeds 66/67/68, in that order")
    starts = _load_starts(protocol_path)
    bundles, sources = _load_trajectories(root, main_root, starts)
    metrics = _load_metrics(metrics_path)
    # All inputs are validated before the first plotting output is written.
    outputs, entries = [], []

    def record(path, meaning, csv_sources, **details):
        outputs.append(path)
        entries.append(
            {
                "file": path.name,
                "meaning": meaning,
                "source_csvs": csv_sources,
                **details,
            }
        )

    for horizon in HORIZONS:
        horizon_sources = [
            p for start in starts[horizon] for p in sources[horizon, start]
        ]
        record(
            _overview(bundles, starts, horizon, output),
            "4 states x 3 protocol starts; truth and five seed-mean predictions; full-range symlog",
            horizon_sources,
            horizon=horizon,
            starts=list(starts[horizon]),
        )
        record(
            _overview(bundles, starts, horizon, output, absolute_error=True),
            "4 states x 3 protocol starts; mean absolute error across all three seeds; full-range symlog",
            horizon_sources,
            horizon=horizon,
            starts=list(starts[horizon]),
        )
        for start in starts[horizon]:
            record(
                _method_grid(bundles[horizon, start], horizon, start, output),
                "4 states x 5 independent method panels; truth, seed mean and complete min-max band; linear axes",
                sources[horizon, start],
                horizon=horizon,
                start=start,
            )
    metric_source = [str(metrics_path.resolve())]
    record(
        _metric_bars(metrics, output),
        "4 states x 3 horizons; positive RMSE log bars with seed SD",
        metric_source,
    )
    record(
        _metric_bars(metrics, output, relative=True),
        "4 states x 3 horizons; exact same-state/H main-relative RMSE ratios; main=1",
        metric_source,
    )
    record(
        _radar(metrics, output),
        "One radar per horizon; all 4 states and 5 methods; score=1/(1+RMSE/main_RMSE), main=0.5",
        metric_source,
    )
    manifest = {
        "plot_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "protocol": str(protocol_path.resolve()),
        "starts_by_horizon": starts,
        "seeds": list(SEEDS),
        "methods": LABELS,
        "states": list(STATES),
        "format": "PNG",
        "dpi": 500,
        "input_csv_count": sum(map(len, sources.values())) + 1,
        "prediction_rule": "Arithmetic mean of aligned predictions over seeds 66,67,68; shading is seed min-max, not CI.",
        "absolute_error_rule": "Mean of abs(predicted - actual) over seeds, not abs(mean prediction - truth).",
        "metric_rule": "Read existing summary unchanged: average starts within each seed, then mean and SD across seeds.",
        "scale_rule": "Overview symlog threshold=max(1% median abs(truth),1e-8); independent method panels use full linear ranges; no clipping.",
        "errorbar_rule": "Stored +/- seed SD; log-scale lower cap truncated only for display to 1e-6 mean when necessary.",
        "ratio_rule": "RMSE_mean / same-state and horizon main RMSE_mean; all methods retained; denominator fixed for normalized SD.",
        "radar_rule": "1/(1+ratio), fixed 0..1, higher is better, main=0.5; consult comparison_relative_rmse.png for precise ratios.",
        "figures": entries,
    }
    manifest_path = output / "figure_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return [*outputs, manifest_path]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    args = parser.parse_args()
    for result_path in run(args.config):
        print(result_path)
