"""Recorded-scale metrics, preserving separate start and seed variability."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.data_contract import CANONICAL_STATES


def metric_rows(
    prediction: np.ndarray,
    target: np.ndarray,
    horizon: int,
    start: int,
    seed: int,
    method: str,
) -> list[dict]:
    if prediction.shape != target.shape or prediction.shape != (
        horizon,
        len(CANONICAL_STATES),
    ):
        raise ValueError("Metric arrays do not match the expected horizon and states")
    if not np.isfinite(prediction).all() or not np.isfinite(target).all():
        raise FloatingPointError("Cannot score non-finite trajectories")
    rows = []
    for index, state in enumerate(CANONICAL_STATES):
        actual, estimate = target[:, index], prediction[:, index]
        error = estimate - actual
        centered = np.sum((actual - actual.mean()) ** 2)
        pearson = (
            float(np.corrcoef(actual, estimate)[0, 1])
            if np.std(actual) > 0 and np.std(estimate) > 0
            else float("nan")
        )
        rows.append(
            {
                "method": method,
                "seed": seed,
                "horizon": horizon,
                "start": start,
                "state": state,
                "MAE": float(np.mean(np.abs(error))),
                "RMSE": float(np.sqrt(np.mean(error**2))),
                "R2": (
                    float(1 - np.sum(error**2) / centered)
                    if centered > 0
                    else float("nan")
                ),
                "Pearson": pearson,
                "endpoint_absolute_error": float(abs(error[-1])),
                "endpoint_signed_error": float(error[-1]),
            }
        )
    return rows


def aggregate_rows(rows: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame, frame
    keys = ["method", "horizon", "state"]
    numeric = [
        "MAE",
        "RMSE",
        "R2",
        "Pearson",
        "endpoint_absolute_error",
        "endpoint_signed_error",
    ]
    summary = frame.groupby(keys)[numeric].agg(["mean", "std"]).reset_index()
    summary.columns = [
        "_".join(column).strip("_") if isinstance(column, tuple) else column
        for column in summary.columns
    ]
    return frame, summary.reset_index(drop=True)


def write_experiment_summaries(
    root: str,
    prefix: str = "",
    start_filename: str | None = None,
    seed_filename: str | None = None,
    files=None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep start variation and seed variation separate in experiment-level CSVs."""
    from pathlib import Path

    destination = Path(root)
    files = (
        list(destination.glob("**/metrics_by_start.csv")) if files is None else files
    )
    frames = [pd.read_csv(path) for path in files if path.parent != destination]
    raw = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if raw.empty:
        return raw, raw
    destination.mkdir(parents=True, exist_ok=True)
    if raw.duplicated(["method", "seed", "horizon", "start", "state"]).any():
        raise ValueError("Duplicate evaluation runs found")
    raw.to_csv(destination / f"{prefix}metrics_by_start.csv", index=False)
    numeric = [
        "MAE",
        "RMSE",
        "R2",
        "Pearson",
        "endpoint_absolute_error",
        "endpoint_signed_error",
    ]
    start_summary = (
        raw.groupby(["method", "seed", "horizon", "state"])[numeric]
        .agg(["mean", "std"])
        .reset_index()
    )
    start_summary.columns = [
        "_".join(item).strip("_") if isinstance(item, tuple) else item
        for item in start_summary.columns
    ]
    start_summary.to_csv(
        destination / (start_filename or f"{prefix}metrics_start_summary.csv"),
        index=False,
    )
    seed_means = raw.groupby(["method", "seed", "horizon", "state"], as_index=False)[
        numeric
    ].mean()
    seed_summary = (
        seed_means.groupby(["method", "horizon", "state"])[numeric]
        .agg(["mean", "std"])
        .reset_index()
    )
    seed_summary.columns = [
        "_".join(item).strip("_") if isinstance(item, tuple) else item
        for item in seed_summary.columns
    ]
    seed_summary.to_csv(
        destination / (seed_filename or f"{prefix}metrics_summary.csv"), index=False
    )
    return start_summary.reset_index(drop=True), seed_summary.reset_index(drop=True)
