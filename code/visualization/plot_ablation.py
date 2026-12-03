"""Three-method ablation figures from read-only, protocol-aligned seed results."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

# plot_style selects Agg before pyplot is imported; save_png writes only 500-dpi PNG.
from .plot_style import save_png
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from ..common import config_path, load_config
from ..data.data_contract import CANONICAL_STATES


METHODS = ("rolling_hankel", "no_hankel", "no_rolling")
SEEDS = (66, 67, 68)
HORIZONS = (100, 500, 1000)
STATES = tuple(CANONICAL_STATES)
LABELS = {
    "rolling_hankel": "Full (frozen Main)",
    "no_hankel": "No Hankel",
    "no_rolling": "No rolling",
}
METHOD_COLORS = dict(zip(METHODS, ("#0072B2", "#E69F00", "#CC79A7")))
SHORT_STATES = ("Rotor\nspeed", "Generator\nspeed", "Generator\ntorque", "Pitch\nangle")


def _load_starts(path):
    protocol = json.loads(path.read_text(encoding="utf-8"))
    starts = {}
    for horizon in HORIZONS:
        values = protocol.get("starts_by_horizon", {}).get(str(horizon))
        if (not isinstance(values, list) or len(values) != 3
                or any(type(v) is not int or v < 0 for v in values)
                or len(set(values)) != 3):
            raise ValueError(f"Expected three distinct nonnegative starts for H={horizon}: {path}")
        starts[horizon] = tuple(values)
    return starts, protocol


def _time_values(frame, path):
    raw = frame["Time"]
    if raw.isna().any():
        raise ValueError(f"Missing Time: {path}")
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
            raise ValueError(f"Invalid numeric/datetime Time: {path}")
        x = (dates - dates.iloc[0]).dt.total_seconds().to_numpy()
        label = "Elapsed time (s)"
    if not np.isfinite(x).all() or not (np.diff(x) > 0).all():
        raise ValueError(f"Time must be finite and strictly increasing: {path}")
    return x, label


def _seed_mean(values):
    # Divide before summing, so finite unstable seeds do not overflow needlessly.
    return np.sum(values / len(SEEDS), axis=0)


def _load_trajectories(root, main_root, starts):
    columns = {"Time", *(f"{s}_{k}" for s in STATES for k in ("actual", "predicted", "error"))}
    bundles, sources = {}, {}
    for horizon in HORIZONS:
        for start in starts[horizon]:
            truth, reference_time = None, None
            predictions, errors, files = {}, {}, []
            for method in METHODS:
                method_predictions, method_errors = [], []
                for seed in SEEDS:
                    base = main_root if method == "rolling_hankel" else root / method
                    path = base / f"seed_{seed}" / "trajectories" / f"{method}_seed_{seed}_start_{start}_horizon_{horizon}.csv"
                    frame = pd.read_csv(path)
                    if len(frame) != horizon or len(frame.columns) != 13 or set(frame.columns) != columns:
                        raise ValueError(f"Expected {horizon} rows and exactly Time + 12 state columns: {path}")
                    values = frame[[c for c in frame.columns if c != "Time"]].to_numpy(dtype=float)
                    if not np.isfinite(values).all():
                        raise ValueError(f"Nonfinite state data: {path}")
                    current_x, current_label = _time_values(frame, path)
                    actual = frame[[f"{s}_actual" for s in STATES]].to_numpy(dtype=float)
                    predicted = frame[[f"{s}_predicted" for s in STATES]].to_numpy(dtype=float)
                    error = frame[[f"{s}_error" for s in STATES]].to_numpy(dtype=float)
                    with np.errstate(over="ignore", invalid="ignore"):
                        difference = predicted - actual
                    if not np.isfinite(difference).all() or not np.allclose(error, difference, rtol=1e-5, atol=1e-8):
                        raise ValueError(f"Error must equal predicted - actual: {path}")
                    if truth is None:
                        truth, reference_time = actual, frame["Time"].copy()
                        x, xlabel = current_x, current_label
                    elif not frame["Time"].equals(reference_time) or not np.allclose(actual, truth, rtol=1e-10, atol=1e-10):
                        raise ValueError(f"Truth/Time mismatch across methods/seeds, H={horizon}, start={start}: {path}")
                    method_predictions.append(predicted)
                    method_errors.append(error)
                    files.append(str(path.resolve()))
                predictions[method] = np.stack(method_predictions)
                errors[method] = np.stack(method_errors)
                if not np.isfinite(_seed_mean(predictions[method])).all() or not np.isfinite(_seed_mean(np.abs(errors[method]))).all():
                    raise ValueError(f"Nonfinite derived seed mean: {method}, H={horizon}, start={start}")
            bundles[horizon, start] = dict(truth=truth, x=x, xlabel=xlabel, predictions=predictions, errors=errors)
            sources[horizon, start] = files
    if sum(map(len, sources.values())) != 81:
        raise ValueError("Exactly 81 trajectory CSVs must be validated")
    return bundles, sources


def _load_metrics(path):
    frame = pd.read_csv(path)
    required = {"method", "horizon", "state", "RMSE_mean", "RMSE_std", "R2_mean", "R2_std"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Missing summary columns: {sorted(required - set(frame.columns))}")
    keys = ["method", "horizon", "state"]
    if len(frame) != 36 or frame.duplicated(keys).any():
        raise ValueError("Summary must contain exactly 36 unique method/horizon/state rows")
    expected = {(m, h, s) for m in METHODS for h in HORIZONS for s in STATES}
    actual = set(frame[keys].itertuples(index=False, name=None))
    if actual != expected:
        raise ValueError(f"Summary keys mismatch: missing={sorted(expected - actual)}, unexpected={sorted(actual - expected, key=str)}")
    numeric_columns = [c for c in frame.columns if c.endswith(("_mean", "_std"))]
    values = frame[numeric_columns].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("All summary means and SDs must be finite")
    frame[numeric_columns] = values
    if (frame["RMSE_mean"] < 0).any() or (frame[[c for c in numeric_columns if c.endswith("_std")]] < 0).any().any():
        raise ValueError("RMSE and all standard deviations must be nonnegative")
    indexed = frame.set_index(keys)
    for horizon in HORIZONS:
        for state in STATES:
            denominator = float(indexed.loc[("rolling_hankel", horizon, state), "RMSE_mean"])
            if denominator <= 0:
                raise ValueError(f"Main RMSE must be positive for ratios: H={horizon}, {state}")
            for method in METHODS:
                row = indexed.loc[(method, horizon, state)]
                mean, std = float(row["RMSE_mean"]), float(row["RMSE_std"])
                ratio, relative_std = mean / denominator, std / denominator
                if not all(np.isfinite(v) for v in (mean + std, ratio, relative_std, ratio + relative_std)):
                    raise ValueError(f"Metric overflow: {method}, H={horizon}, {state}")
    return indexed


def _finish(fig, output, filename, title, caption, truth=False):
    fig.suptitle(title, y=0.995, fontsize=12)
    handles = [Line2D([], [], color=METHOD_COLORS[m], label=LABELS[m]) for m in METHODS]
    if truth:
        handles.insert(0, Line2D([], [], color="black", lw=0.7, alpha=0.6, label="Truth"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.966), ncol=len(handles), frameon=False)
    fig.text(0.5, 0.012, caption, ha="center", va="bottom", fontsize=8)
    fig.tight_layout(rect=(0.01, 0.085, 0.99, 0.915))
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
                ax.plot(bundle["x"], truth, color="black", lw=0.7, alpha=0.6, zorder=1)
            for method in METHODS:
                values = np.abs(bundle["errors"][method]) if absolute_error else bundle["predictions"][method]
                ax.plot(bundle["x"], _seed_mean(values)[:, row], color=METHOD_COLORS[method], lw=1, zorder=3)
            ax.set_yscale("symlog", linthresh=max(float(np.median(np.abs(truth))) * 0.01, 1e-8))
            if absolute_error:
                ax.set_ylim(bottom=0)
            ax.grid(alpha=0.2, which="both")
            if row == 0:
                ax.set_title(f"Protocol start {start}")
            if column == 0:
                ax.set_ylabel(f"{state}\n{'Mean absolute error' if absolute_error else 'Recorded scale'} (symlog)")
            if row == 3:
                ax.set_xlabel(bundle["xlabel"])
    rule = ("Mean(|prediction - truth|) over seeds 66/67/68; NOT |mean prediction - truth|."
            if absolute_error else "Truth + arithmetic mean prediction over seeds 66/67/68; no selected seed.")
    return _finish(fig, output, f"ablation_{'error' if absolute_error else 'trajectory'}_{horizon}steps.png",
                    f"Three-method {'absolute error' if absolute_error else 'trajectory'} | H={horizon}",
                   rule + "\nSymlog preserves mismatch scales; linear near zero, threshold=max(1% median |truth|, 1e-8)."
                   + "\nIndependent linear method grids show complete seed min-max ranges; no clipping or selected starts.",
                   truth=not absolute_error)


def _method_grid(bundle, horizon, start, output):
    fig, axes = plt.subplots(len(STATES), len(METHODS),
                             figsize=(4 * len(METHODS), 11), sharex=True, squeeze=False)
    for column, method in enumerate(METHODS):
        values = bundle["predictions"][method]
        mean = _seed_mean(values)
        for row, state in enumerate(STATES):
            ax = axes[row, column]
            ax.plot(bundle["x"], bundle["truth"][:, row], color="black", lw=0.7, alpha=0.6, zorder=1)
            ax.fill_between(bundle["x"], values[:, :, row].min(axis=0), values[:, :, row].max(axis=0),
                            color=METHOD_COLORS[method], alpha=0.2, zorder=2)
            ax.plot(bundle["x"], mean[:, row], color=METHOD_COLORS[method], lw=1, zorder=3)
            ax.grid(alpha=0.2)
            ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, 4), useOffset=False)
            if row == 0:
                ax.set_title(LABELS[method])
            if column == 0:
                ax.set_ylabel(f"{state}\nRecorded scale")
            if row == 3:
                ax.set_xlabel(bundle["xlabel"])
    return _finish(fig, output, f"ablation_method_grid_{horizon}steps_start_{start}.png",
                   f"Independent method scales | H={horizon} | protocol start {start}",
                   "Lines: truth + arithmetic mean prediction over seeds 66/67/68. Band: complete seed min-max (NOT a confidence interval)."
                   + "\nEvery panel uses its own full linear y-scale, including truth and all seeds; no clipped unstable predictions.", truth=True)


def _metric_bars(metrics, output, relative=False):
    fig, axes = plt.subplots(4, 3, figsize=(15, 12), squeeze=False)
    positions = np.arange(len(METHODS))
    for column, horizon in enumerate(HORIZONS):
        for row, state in enumerate(STATES):
            ax = axes[row, column]
            denominator = float(metrics.loc[("rolling_hankel", horizon, state), "RMSE_mean"]) if relative else 1.0
            means = np.array([metrics.loc[(m, horizon, state), "RMSE_mean"] / denominator for m in METHODS])
            stds = np.array([metrics.loc[(m, horizon, state), "RMSE_std"] / denominator for m in METHODS])
            # Unlike log axes, symlog preserves the entire mean +/- SD, even at zero.
            ax.bar(positions, means, color=[METHOD_COLORS[m] for m in METHODS], width=0.65,
                   yerr=stds, capsize=3, error_kw={"elinewidth": 0.8})
            ax.set_yscale("symlog", linthresh=max(float(means[means > 0].min()) * 0.01, 1e-8))
            ax.set_xticks(positions, ["Full", "No Hankel", "No rolling"], rotation=25)
            ax.grid(axis="y", alpha=0.2, which="both")
            if relative:
                ax.axhline(1, color="black", ls="--", lw=0.8)
            for position, mean in zip(positions, means):
                ax.annotate(f"{mean:.3g}", (position, mean), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=7)
            if row == 0:
                ax.set_title(f"H={horizon}")
            if column == 0:
                ax.set_ylabel(f"{state}\n{'RMSE / Main RMSE' if relative else 'RMSE'} (symlog)")
    rule = ("RMSE_mean / same-state/H Main RMSE_mean; Full = 1. SD divided by the same fixed denominator (not ratio uncertainty)."
            if relative else "Stored RMSE_mean +/- seed SD: average three starts within each seed, then summarize seeds 66/67/68.")
    return _finish(fig, output, "ablation_relative_performance.png" if relative else "ablation_rmse_bar.png",
                   "Relative RMSE (lower is better)" if relative else "RMSE by method, state and horizon (lower is better)",
                   rule + "\nSymlog retains full +/- SD, including nonpositive lower endpoints; threshold=max(1% smallest positive panel mean, 1e-8)."
                   + "\nSource: ablation_metrics_summary.csv, read-only; no uncertainty caps or results are clipped.")


def _radar(metrics, output):
    fig, axes = plt.subplots(1, 3, figsize=(15, 6), subplot_kw={"projection": "polar"})
    angles = np.linspace(0, 2 * np.pi, len(STATES), endpoint=False)
    closed_angles = np.r_[angles, angles[0]]
    for ax, horizon in zip(axes, HORIZONS):
        for method in METHODS:
            ratios = np.array([metrics.loc[(method, horizon, s), "RMSE_mean"]
                               / metrics.loc[("rolling_hankel", horizon, s), "RMSE_mean"] for s in STATES])
            scores = 1.0 / (1.0 + ratios)
            ax.plot(closed_angles, np.r_[scores, scores[0]], color=METHOD_COLORS[method], lw=1.4)
        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        ax.set_xticks(angles, SHORT_STATES)
        ax.tick_params(axis="x", pad=12, labelsize=8)
        ax.set_ylim(0, 1)
        ax.set_yticks([0.25, 0.5, 0.75, 1.0])
        ax.set_title(f"H={horizon}", pad=25)
        ax.grid(alpha=0.25)
    return _finish(fig, output, "ablation_radar.png", "Bounded RMSE score (higher is better)",
                   "Score = 1 / (1 + RMSE_mean / same-state/H Main RMSE_mean); fixed 0..1; Full = 0.5, not automatically best."
                    + "\nAll three methods and states retained without clipping; see ablation_relative_performance.png for uncompressed ratios.")


def run(config_path_value=None):
    config = load_config(config_path_value)
    root = config_path(config, config["paths"]["ablation"])
    main_root = config_path(config, config["paths"]["main"])
    output = root / "plots"
    # Prevent a misconfigured destination from modifying frozen Main inputs.
    if root.resolve() == main_root.resolve() or main_root.resolve() in output.resolve().parents:
        raise ValueError("Ablation plot output must not be inside frozen Main")
    if tuple(config["training"]["seeds"]) != SEEDS or set(config["ablations"]) != set(METHODS[1:]):
        raise ValueError("Ablation requires no_hankel/no_rolling variants and seeds 66/67/68")
    protocol_path = root / "protocol" / "evaluation_protocol.json"
    main_protocol_path = main_root / "protocol" / "evaluation_protocol.json"
    starts, protocol = _load_starts(protocol_path)
    main_starts, main_protocol = _load_starts(main_protocol_path)
    if starts != main_starts:
        raise ValueError("Ablation starts differ from frozen Main protocol")
    for key in ("dataset", "dataset_sha256", "scaler_sha256", "history", "states", "controls", "start_times_by_horizon"):
        if key in protocol and key in main_protocol and protocol[key] != main_protocol[key]:
            raise ValueError(f"Ablation/Main protocol mismatch: {key}")
    metrics_path = root / "metrics" / "ablation_metrics_summary.csv"
    bundles, sources = _load_trajectories(root, main_root, starts)
    metrics = _load_metrics(metrics_path)
    # Preflight all 81 trajectories and all 36 summary rows before writing output.
    outputs, entries = [], []

    def record(path, meaning, csv_sources, **details):
        outputs.append(path)
        entries.append(dict(file=path.name, meaning=meaning, source_csvs=csv_sources, **details))

    for horizon in HORIZONS:
        horizon_sources = [p for start in starts[horizon] for p in sources[horizon, start]]
        record(_overview(bundles, starts, horizon, output),
               "4 states x 3 starts; truth + three seed-mean predictions; full-range symlog", horizon_sources,
               horizon=horizon, starts=list(starts[horizon]))
        record(_overview(bundles, starts, horizon, output, absolute_error=True),
               "4 states x 3 starts; seed mean ABS error; full-range symlog", horizon_sources,
               horizon=horizon, starts=list(starts[horizon]))
        for start in starts[horizon]:
            record(_method_grid(bundles[horizon, start], horizon, start, output),
                    "4 states x 3 methods; independent full linear scales, seed mean + min-max (not CI)",
                   sources[horizon, start], horizon=horizon, start=start)
    metric_sources = [str(metrics_path.resolve())]
    record(_metric_bars(metrics, output), "4 states x 3 H; three RMSE means +/- seed SD", metric_sources)
    record(_metric_bars(metrics, output, relative=True), "RMSE/Main; lower better; Full=1", metric_sources)
    record(_radar(metrics, output), "1/(1+RMSE/Main); fixed 0..1; Full=0.5", metric_sources)
    manifest = {
        "plot_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "plot_style_sha256": hashlib.sha256(Path(__file__).with_name("plot_style.py").read_bytes()).hexdigest(),
        "protocol": str(protocol_path.resolve()),
        "main_protocol": str(main_protocol_path.resolve()),
        "starts_by_horizon": starts,
        "seeds": list(SEEDS), "methods": LABELS, "states": list(STATES),
        "format": "PNG", "dpi": 500, "trajectory_csv_count": 81, "summary_row_count": 36,
        "input_csv_count": 82,
        "validation_rule": "All expected CSVs: H rows, 13 columns, finite states and monotone Time; aligned truth/Time across every method and seed; error=prediction-truth. Summary: exactly 36 unique complete keys, finite means/SDs.",
        "prediction_rule": "Arithmetic mean over all seeds 66/67/68; no seed/start selection.",
        "seedband_rule": "Complete seed min-max in independent linear method grids; NOT a confidence interval.",
        "absolute_error_rule": "Mean(abs(prediction-truth)) across seeds, NOT abs(mean prediction-truth).",
        "metric_rule": "Existing summary read unchanged: first average starts within seed, then mean and seed SD; no recomputation or rewrite.",
        "scale_rule": "Overview symlog, threshold=max(1% median abs(truth),1e-8); nine method grids always supplied, independent full linear ranges; no clipping.",
        "errorbar_rule": "Full +/- seed SD; symlog threshold=max(1% smallest positive panel mean,1e-8), including nonpositive lower endpoints; no truncation.",
        "ratio_rule": "RMSE_mean / same-state/H Main RMSE_mean; Full=1; SD uses fixed Main mean denominator, not ratio uncertainty.",
        "radar_rule": "1/(1+ratio), fixed 0..1; Full=0.5, never forced to rank best; all results retained.",
        "skill_validation": "Not a complete nature-figure Skill acceptance: installed static/resources/scripts are unavailable; parent must perform integrated acceptance.",
        "figures": entries,
    }
    manifest_path = output / "figure_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return [*outputs, manifest_path]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    args = parser.parse_args()
    for result_path in run(args.config):
        print(result_path)
