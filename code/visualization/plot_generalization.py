"""Read-only, protocol-aligned Stage E figures; reductions preserve extrema."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

# Select Agg and the shared style before importing pyplot.
from .plot_style import COLORS, save_png
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from ..common import config_path, load_config
from ..data.data_contract import CANONICAL_CONTROLS, CANONICAL_STATES


SEEDS = (66, 67, 68)
HORIZONS = (100, 500, 1000, 10000, 50000)
STATES = tuple(CANONICAL_STATES)
VARIABLES = STATES + tuple(CANONICAL_CONTROLS)
MAX_BINS = 2000
ROLLING_WINDOW = 100
UNITS = "Recorded engineering scales; absolute units not independently verified."
SKILL_LIMITATION = "nature-figure resources unavailable; not a complete skill acceptance."


def _source_bytes(path, sources):
    content = path.read_bytes()
    sources[str(path.resolve())] = {
        "sha256": hashlib.sha256(content).hexdigest(), "bytes": len(content)
    }
    return content


def _read_csv(path, sources):
    # Hash precisely the bytes parsed, without modifying any evaluation inputs.
    return pd.read_csv(io.BytesIO(_source_bytes(path, sources)))


def _read_json(path, sources):
    return json.loads(_source_bytes(path, sources).decode("utf-8"))


def _load_protocol(path, config, sources):
    protocol = _read_json(path, sources)
    if (protocol.get("dataset") != "processed_0104.csv"
            or protocol.get("horizons") != list(HORIZONS)
            or protocol.get("states") != list(STATES)
            # register_protocol metadata replaces the controls description with names.
            or protocol.get("controls") != list(CANONICAL_CONTROLS)
            or protocol.get("future_state_feedback") is not False
            or protocol.get("scaler") != "0101 train only"):
        raise ValueError("Root protocol does not match the approved frozen-0101 Stage E contract")
    if "seeds" in protocol and protocol["seeds"] != list(SEEDS):
        raise ValueError("Root protocol seeds must be 66/67/68")
    if (config["training"]["seeds"] != list(SEEDS)
            or config["evaluation"]["generalization_horizons"] != list(HORIZONS)):
        raise ValueError("Config must match the approved Stage E seeds and horizons")
    row_count, history = protocol.get("row_count"), protocol.get("history")
    if (type(row_count) is not int or type(history) is not int or history < 1
            or history != config["model"]["history"]):
        raise ValueError("Invalid protocol row_count/history or config history mismatch")
    starts = {}
    if set(protocol.get("starts_by_horizon", {})) != {str(h) for h in HORIZONS}:
        raise ValueError("Protocol must register exactly the five approved horizons")
    for horizon in HORIZONS:
        values = protocol["starts_by_horizon"][str(horizon)]
        last = row_count - horizon - 1
        expected = [int(round(history + f * (last - history))) for f in (0.2, 0.5, 0.8)]
        if (not isinstance(values, list) or len(values) != 3
                or any(type(v) is not int for v in values)
                or len(set(values)) != 3 or last < history or values != expected):
            raise ValueError(f"Invalid preregistered safe 20/50/80 percent starts for H={horizon}")
        starts[horizon] = tuple(values)
    return protocol, starts


def _time_values(raw, path):
    if raw.isna().any():
        raise ValueError(f"Missing Time: {path}")
    numeric = pd.to_numeric(raw, errors="coerce")
    if numeric.notna().all():
        values = numeric.to_numpy(dtype=float)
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


def _load_datasets(prepared, protocol, sources):
    train_path, day_path = prepared / "train.csv", prepared / "processed_0104.csv"
    train, day = _read_csv(train_path, sources), _read_csv(day_path, sources)
    scaler_path = prepared / "scaler_0101_train.json"
    scaler = _read_json(scaler_path, sources)
    for path, key in ((day_path, "dataset_sha256"), (scaler_path, "scaler_sha256")):
        if protocol.get(key) != sources[str(path.resolve())]["sha256"]:
            raise ValueError(f"Root protocol {key} mismatch: {path}")
    if len(day) != protocol["row_count"]:
        raise ValueError("0104 row count does not match root protocol")
    for frame, path in ((train, train_path), (day, day_path)):
        if frame.empty or not set(("Time", *VARIABLES)).issubset(frame.columns):
            raise ValueError(f"Missing seven-variable dataset contract: {path}")
        values = frame[list(VARIABLES)].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite frozen-coordinate dataset: {path}")
        _time_values(frame["Time"], path)
    # These files are already transformed by the 0101 train scaler. Never refit.
    mean = np.array([scaler["mean"][s] for s in STATES], dtype=float)
    std = np.array([scaler["std"][s] for s in STATES], dtype=float)
    if not np.isfinite(mean).all() or not np.isfinite(std).all() or (std <= 0).any():
        raise ValueError("Invalid frozen 0101 scaler")
    return train, day, mean, std


def _seed_mean(values):
    return np.sum(values / len(SEEDS), axis=0)


def _load_trajectories(root, protocol, starts, day, mean, std, sources):
    columns = {"Time", *(f"{s}_{k}" for s in STATES for k in ("actual", "predicted", "error"))}
    bundles, trajectory_sources = {}, {}
    for horizon in HORIZONS:
        for start_index, start in enumerate(starts[horizon]):
            truth, reference_time, predictions, errors, files = None, None, [], [], []
            for seed in SEEDS:
                path = (root / f"seed_{seed}" / "trajectories"
                        / f"rolling_hankel_seed_{seed}_start_{start}_horizon_{horizon}.csv")
                frame = _read_csv(path, sources)
                if len(frame) != horizon or len(frame.columns) != 13 or set(frame.columns) != columns:
                    raise ValueError(f"Expected H={horizon} rows and exactly 13 trajectory columns: {path}")
                values = frame[[c for c in frame.columns if c != "Time"]].to_numpy(dtype=float)
                if not np.isfinite(values).all():
                    raise ValueError(f"Nonfinite trajectory state data: {path}")
                x, xlabel = _time_values(frame["Time"], path)
                actual = frame[[f"{s}_actual" for s in STATES]].to_numpy(dtype=float)
                predicted = frame[[f"{s}_predicted" for s in STATES]].to_numpy(dtype=float)
                error = frame[[f"{s}_error" for s in STATES]].to_numpy(dtype=float)
                with np.errstate(over="ignore", invalid="ignore"):
                    difference = predicted - actual
                if not np.isfinite(difference).all() or not np.allclose(error, difference, rtol=1e-5, atol=1e-8):
                    raise ValueError(f"error must equal predicted - actual: {path}")
                if truth is None:
                    truth, reference_time = actual, frame["Time"].copy()
                    expected_time = day["Time"].iloc[start:start + horizon].reset_index(drop=True)
                    if not reference_time.equals(expected_time):
                        raise ValueError(f"Trajectory Time does not match registered 0104 slice: {path}")
                    registered_times = protocol.get("start_times_by_horizon", {}).get(str(horizon))
                    if (not isinstance(registered_times, list) or len(registered_times) != 3
                            or str(reference_time.iloc[0]) != registered_times[start_index]):
                        raise ValueError(f"Trajectory start Time does not match root protocol: {path}")
                    # Match evaluation's float32 target conversion before inverse scaling.
                    expected_truth = day[list(STATES)].iloc[start:start + horizon].to_numpy(dtype=np.float32) * std + mean
                    if not np.allclose(actual, expected_truth, rtol=1e-10, atol=1e-10):
                        raise ValueError(f"Truth does not match frozen-scaler registered 0104 slice: {path}")
                elif (not frame["Time"].equals(reference_time)
                      or not np.allclose(actual, truth, rtol=1e-10, atol=1e-10)):
                    raise ValueError(f"Time/truth mismatch across seeds: {path}")
                predictions.append(predicted)
                errors.append(error)
                files.append(str(path.resolve()))
            predictions, errors = np.stack(predictions), np.stack(errors)
            if (not np.isfinite(_seed_mean(predictions)).all()
                    or not np.isfinite(_seed_mean(np.abs(errors))).all()):
                raise ValueError(f"Nonfinite derived seed means: H={horizon}, start={start}")
            bundles[horizon, start] = dict(truth=truth, x=x, xlabel=xlabel,
                                          predictions=predictions, errors=errors)
            trajectory_sources[f"H={horizon},start={start}"] = files
    if sum(map(len, trajectory_sources.values())) != 45:
        raise ValueError("Exactly 45 trajectory CSVs must be validated")
    return bundles, trajectory_sources


def _load_metrics(path, sources):
    frame = _read_csv(path, sources)
    keys = ["method", "horizon", "state"]
    numeric = ["RMSE_mean", "RMSE_std", "R2_mean", "R2_std"]
    if not set(keys + numeric).issubset(frame.columns):
        raise ValueError("Missing generalization summary columns")
    expected = {("rolling_hankel", h, s) for h in HORIZONS for s in STATES}
    if (len(frame) != 20 or frame.duplicated(keys).any()
            or set(frame[keys].itertuples(index=False, name=None)) != expected):
        raise ValueError("Summary must contain exactly 20 unique approved method/H/state rows")
    frame[numeric] = frame[numeric].astype(float)
    if (not np.isfinite(frame[numeric].to_numpy()).all()
            or (frame[["RMSE_mean", "RMSE_std", "R2_std"]] < 0).any().any()):
        raise ValueError("Summary values must be finite, with nonnegative RMSE and SD")
    for metric in ("RMSE", "R2"):
        if not np.isfinite(frame[f"{metric}_mean"] + frame[f"{metric}_std"]).all():
            raise ValueError("Summary uncertainty range overflow")
        if not np.isfinite(frame[f"{metric}_mean"] - frame[f"{metric}_std"]).all():
            raise ValueError("Summary uncertainty range overflow")
    return frame.set_index(keys)


def _bins(length):
    edges = np.linspace(0, length, min(length, MAX_BINS) + 1, dtype=int)
    return [slice(int(a), int(b)) for a, b in zip(edges[:-1], edges[1:])]


def _bin_mean(values, bins):
    # Scale before summing to avoid needless overflow for finite unstable runs.
    return np.array([np.sum(values[b] / len(values[b])) for b in bins])


def _band(ax, x, low, high, color, bins=None, alpha=0.18):
    if bins is None:
        ax.fill_between(x, low, high, color=color, alpha=alpha, linewidth=0)
    else:
        # Each contiguous bin occupies its full time interval; no decimated extrema.
        edges = np.array([x[b.start] for b in bins] + [x[-1]])
        ax.fill_between(np.repeat(edges, 2)[1:-1], np.repeat(low, 2),
                        np.repeat(high, 2), color=color, alpha=alpha, linewidth=0)


def _full_range(ax, *values):
    low = min(float(np.min(v)) for v in values)
    high = max(float(np.max(v)) for v in values)
    span = high - low
    pad = 0.04 * span if span > 0 else max(abs(low) * 0.04, 0.05)
    if not np.isfinite([span, low - pad, high + pad]).all():
        raise ValueError("Plotting range overflow; refusing a clipped axis")
    ax.set_ylim(low - pad, high + pad)


def _finish(fig, output, name, title, caption, handles):
    fig.suptitle(title, y=0.995, fontsize=12)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.967),
               ncol=min(3, len(handles)), frameon=False)
    fig.text(0.5, 0.01, caption, ha="center", va="bottom", fontsize=8)
    fig.tight_layout(rect=(0.01, 0.105, 0.99, 0.905))
    path = output / name
    try:
        save_png(fig, path)
    finally:
        plt.close(fig)
    return path


def _overview(bundles, starts, horizon, output, absolute_error=False):
    long = horizon > MAX_BINS
    fig, axes = plt.subplots(4, 3, figsize=(15, 11), squeeze=False)
    for column, start in enumerate(starts[horizon]):
        bundle = bundles[horizon, start]
        x = bundle["x"]
        bins = _bins(horizon) if long else None
        bx = _bin_mean(x, bins) if long else x
        for row, state in enumerate(STATES):
            ax = axes[row, column]
            if absolute_error:
                values = np.abs(bundle["errors"][:, :, row])
                seed_average = _seed_mean(values)
                if long:
                    # Fixed trailing 100-point mean; first 99 use available history.
                    smooth = pd.Series(seed_average).rolling(ROLLING_WINDOW, min_periods=1).mean().to_numpy()
                    ax.plot(bx, _bin_mean(smooth, bins), color=COLORS["main"], lw=0.8)
                    maximum = np.array([values[:, b].max() for b in bins])
                    edges = np.array([x[b.start] for b in bins] + [x[-1]])
                    ax.stairs(maximum, edges, baseline=None, color=COLORS["main"], lw=0.7, linestyle="--")
                else:
                    ax.plot(x, seed_average, color=COLORS["main"], lw=0.8)
                    _band(ax, x, values.min(axis=0), values.max(axis=0), COLORS["main"])
                _full_range(ax, values)
                ylabel = f"{state}\nAbsolute error (recorded scale)"
            else:
                truth = bundle["truth"][:, row]
                values = bundle["predictions"][:, :, row]
                seed_average = _seed_mean(values)
                if long:
                    truth_mean = _bin_mean(truth, bins)
                    truth_min = np.array([truth[b].min() for b in bins])
                    truth_max = np.array([truth[b].max() for b in bins])
                    pred_min = np.array([values[:, b].min() for b in bins])
                    pred_max = np.array([values[:, b].max() for b in bins])
                    _band(ax, x, truth_min, truth_max, COLORS["actual"], bins, alpha=0.12)
                    _band(ax, x, pred_min, pred_max, COLORS["main"], bins)
                    ax.plot(bx, truth_mean, color=COLORS["actual"], lw=0.8)
                    ax.plot(bx, _bin_mean(seed_average, bins), color=COLORS["main"], lw=0.8)
                else:
                    ax.plot(x, truth, color=COLORS["actual"], lw=0.8)
                    ax.plot(x, seed_average, color=COLORS["main"], lw=0.8)
                    _band(ax, x, values.min(axis=0), values.max(axis=0), COLORS["main"])
                _full_range(ax, truth, values)
                ylabel = f"{state}\nRecorded scale"
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.2)
            if row == 0:
                ax.set_title(f"Safe-interval { (20, 50, 80)[column]}% start = {start}")
            if row == 3:
                ax.set_xlabel(bundle["xlabel"])
    if absolute_error:
        name = f"generalization_error_{horizon}steps.png"
        title = f"0104 absolute forecast error | H={horizon} | seeds 66/67/68"
        if long:
            handles = [Line2D([], [], color=COLORS["main"], label="Seed mean |error|: trailing 100-point display mean"),
                       Line2D([], [], color=COLORS["main"], ls="--", label="Raw |error| maximum across time and seeds per bin")]
            caption = ("Display only: fixed trailing 100-point mean (first 99 use available history), then bin means; no metrics smoothing.\n"
                       "<=2000 contiguous bins; dashed raw bin maxima retain every seed's instantaneous extrema. No confidence intervals.")
        else:
            handles = [Line2D([], [], color=COLORS["main"], label="Mean across seeds of |error| (not |mean error|)"),
                       Patch(color=COLORS["main"], alpha=0.18, label="Complete seed min-max |error|; not CI")]
            caption = "All H points shown. Mean absolute error across all three seeds; band is complete seed min-max, not a confidence interval."
    else:
        name = f"generalization_trajectory_{horizon}steps.png"
        title = f"0104 free-rollout trajectories | H={horizon} | seeds 66/67/68"
        handles = [Line2D([], [], color=COLORS["actual"], label="Truth bin mean" if long else "Truth (all points)"),
                   Line2D([], [], color=COLORS["main"], label="Prediction time/seed bin mean" if long else "Prediction mean across seeds"),
                   Patch(color=COLORS["main"], alpha=0.18, label="Time + seed min-max; not CI" if long else "Complete seed min-max; not CI")]
        if long:
            handles.append(Patch(color=COLORS["actual"], alpha=0.12, label="Truth time min-max per bin"))
            caption = ("<=2000 contiguous bins, all samples included: truth bin mean + full time min-max; prediction time/seed mean + full time/seed min-max.\n"
                       "Prediction band combines within-bin time variation and seed variation; neither band is a confidence interval.")
        else:
            caption = "All H points shown. Prediction line = three-seed mean; band = complete seed min-max at each time, not a confidence interval."
    return _finish(fig, output, name, title, caption + "\n" + UNITS + " Full data range; no y-axis clipping.", handles)


def _summary(metrics, output):
    fig, axes = plt.subplots(4, 2, figsize=(12, 11), squeeze=False)
    for row, state in enumerate(STATES):
        for column, metric in enumerate(("RMSE", "R2")):
            ax = axes[row, column]
            means = np.array([metrics.loc[("rolling_hankel", h, state), f"{metric}_mean"] for h in HORIZONS])
            stds = np.array([metrics.loc[("rolling_hankel", h, state), f"{metric}_std"] for h in HORIZONS])
            ax.errorbar(HORIZONS, means, yerr=stds, color=COLORS["main"], marker="o", ms=4, capsize=3, lw=1)
            ax.set_xscale("log")
            ax.set_xticks(HORIZONS, [str(h) for h in HORIZONS])
            ax.set_ylabel(f"{state}\n" + ("RMSE (recorded scale)" if metric == "RMSE" else "R2 (dimensionless)"))
            ax.grid(alpha=0.2)
            _full_range(ax, means - stds, means + stds)
            if row == 0:
                ax.set_title(metric)
            if row == 3:
                ax.set_xlabel("Forecast horizon H (steps; log scale)")
    caption = ("Stored summary: average three preregistered starts within each seed, then mean +/- sample SD across seeds 66/67/68.\n"
               "Error bars are seed SD, not confidence intervals. No assumed positive R2 or improvement; all values and error bars shown.\n" + UNITS)
    return _finish(fig, output, "generalization_horizon_summary.png", "0104 generalization across horizons",
                   caption, [Line2D([], [], color=COLORS["main"], marker="o", label="Rolling Hankel: stored mean +/- seed SD (not CI)")])


def _distribution(train, day, output):
    fig, axes = plt.subplots(4, 2, figsize=(12, 11), squeeze=False)
    for ax, variable in zip(axes.flat, VARIABLES):
        first, second = train[variable].to_numpy(dtype=float), day[variable].to_numpy(dtype=float)
        low, high = min(first.min(), second.min()), max(first.max(), second.max())
        if low == high:
            low, high = low - 0.5, high + 0.5
        edges = np.linspace(low, high, 61)
        ax.hist(first, bins=edges, density=True, histtype="step", color=COLORS["main"], lw=1.1)
        ax.hist(second, bins=edges, density=True, histtype="step", color=COLORS["generalization"], lw=1.1)
        ax.set_title(variable)
        ax.set_xlabel("Frozen 0101-train standardized coordinate")
        ax.set_ylabel("Probability density")
        ax.grid(alpha=0.2)
        ax.margins(x=0.02, y=0.08)
    axes.flat[-1].axis("off")
    axes.flat[-1].text(0.05, 0.65, "Distribution diagnostic only\nNot prediction performance\nNo 0104 scaler refit\nAll observations retained", va="top")
    caption = ("Seven variables in the same frozen 0101-train scaler coordinates; train.csv and processed_0104.csv are already standardized.\n"
               "Shared 60-bin edges per variable span the full union range; density normalized separately for each dataset.\n"
               "Distribution differences do not establish forecast performance. No clipping, percentile trimming or refitting.")
    handles = [Line2D([], [], color=COLORS["main"], label="0101 train (frozen reference)"),
               Line2D([], [], color=COLORS["generalization"], label="0104 (same frozen coordinates)")]
    return _finish(fig, output, "distribution_shift_diagnostic.png", "Frozen-coordinate distribution shift (not performance)", caption, handles)


def run(config_path_value=None):
    config = load_config(config_path_value)
    root = config_path(config, config["paths"]["generalization"])
    prepared = config_path(config, config["paths"]["prepared_data"])
    output = root / "plots"
    sources = {}
    protocol_path = root / "protocol" / "generalization_protocol.json"
    protocol, starts = _load_protocol(protocol_path, config, sources)
    train, day, mean, std = _load_datasets(prepared, protocol, sources)
    bundles, trajectory_sources = _load_trajectories(root, protocol, starts, day, mean, std, sources)
    metrics_path = root / "metrics" / "generalization_metrics_summary.csv"
    metrics = _load_metrics(metrics_path, sources)
    # Validate every input before producing any plots; never write to inputs.
    outputs = []
    for horizon in HORIZONS:
        outputs.append(_overview(bundles, starts, horizon, output))
        outputs.append(_overview(bundles, starts, horizon, output, absolute_error=True))
    outputs.append(_summary(metrics, output))
    outputs.append(_distribution(train, day, output))
    manifest = {
        "plot_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "plot_style_sha256": hashlib.sha256(Path(__file__).with_name("plot_style.py").read_bytes()).hexdigest(),
        "figures": [str(p.resolve()) for p in outputs],
        "figure_count": len(outputs), "format": "PNG only", "dpi": 500,
        "protocol": str(protocol_path.resolve()),
        "protocol_sha256": sources[str(protocol_path.resolve())]["sha256"],
        "sources": sources, "csv_sources": {p: v for p, v in sources.items() if Path(p).suffix == ".csv"},
        "trajectory_sources": trajectory_sources, "trajectory_csv_count": 45,
        "seeds": list(SEEDS), "horizons": list(HORIZONS),
        "starts_by_horizon": {str(h): list(starts[h]) for h in HORIZONS},
        "unit_status": UNITS, "full_range_y_axes": True,
        "data_reduction": {
            "short_H": "H <= 2000: all points, no reduction",
            "long_H": "H > 2000: <=2000 contiguous bins; all samples included; mean lines and complete extrema",
            "bin_counts": {str(h): min(h, MAX_BINS) for h in HORIZONS},
            "short_error": "mean(abs(error)) across seeds, not abs(mean(error)); full seed min-max",
            "long_error": "Fixed trailing 100-point mean of seed mean abs(error), min_periods=1, then bin mean (display only); raw absolute-error maximum across time/seeds per bin",
            "summary": "Stored mean +/- seed sample SD: average starts within seed, then summarize seeds; no trajectory/display reduction used for metrics",
            "distribution": "Seven frozen 0101 standardized coordinates; 60 shared full-union-range bins per variable, separate densities; no scaler refit",
        },
        "bands": {
            "short_prediction": "complete pointwise min-max of all three seeds",
            "long_truth": "complete within-bin time min-max",
            "long_prediction": "complete within-bin min-max across time AND all three seeds",
            "non_CI": True, "interpretation": "Extrema bands and seed SD are not confidence intervals",
        },
        "validation": "All 45 CSVs checked: finite values, H rows, 13 columns, error identity, seed Time/truth alignment, frozen-scaler dataset slice, protocol starts/times and dataset/scaler SHA256",
        "distribution_is_not_performance": True,
        "skill_limitation": SKILL_LIMITATION,
    }
    (output / "figure_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return outputs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    args = parser.parse_args()
    print(run(args.config))
