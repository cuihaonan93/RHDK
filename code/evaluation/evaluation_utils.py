"""Shared evaluation implementation used by main, comparison, ablation, and 0104."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..common import config_path, write_json
from ..data.data_contract import CANONICAL_CONTROLS, CANONICAL_STATES, contract_metadata
from .metrics import aggregate_rows, metric_rows
from .rollout_protocol import build_protocol


def inverse_states(values: np.ndarray, scaler: dict) -> np.ndarray:
    mean = np.asarray([scaler["mean"][name] for name in CANONICAL_STATES])
    std = np.asarray([scaler["std"][name] for name in CANONICAL_STATES])
    return values * std + mean


def free_rollout(
    model, frame: pd.DataFrame, history: int, horizon: int, start: int, device: str
) -> tuple[np.ndarray, np.ndarray]:
    end = start + history + horizon
    states = frame[list(CANONICAL_STATES)].to_numpy(np.float32, copy=True)
    controls = frame[list(CANONICAL_CONTROLS)].to_numpy(np.float32, copy=True)
    if start < 0 or history < 1 or horizon < 1 or end > len(frame):
        raise ValueError("free rollout exceeds data segment")
    x0 = torch.from_numpy(states[start : start + history]).unsqueeze(0).to(device)
    recorded = (
        torch.from_numpy(controls[start + history - 1 : end - 1])
        .unsqueeze(0)
        .to(device)
    )
    model.eval()
    with torch.no_grad():
        prediction, _ = model.rollout(x0, recorded)
    if (
        prediction.shape != (1, horizon, len(CANONICAL_STATES))
        or not torch.isfinite(prediction).all()
    ):
        raise FloatingPointError("Invalid or non-finite free-rollout output")
    return prediction.squeeze(0).cpu().numpy(), states[start + history : end]


def trajectory_frame(times, prediction: np.ndarray, target: np.ndarray) -> pd.DataFrame:
    payload = {"Time": np.asarray(times)}
    for index, state in enumerate(CANONICAL_STATES):
        payload[f"{state}_actual"] = target[:, index]
        payload[f"{state}_predicted"] = prediction[:, index]
        payload[f"{state}_error"] = prediction[:, index] - target[:, index]
    return pd.DataFrame(payload)


def checkpoint_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def register_protocol(
    config: dict, dataset_file: str, horizons: list[int], path: str | Path
) -> dict:
    prepared = config_path(config, config["paths"]["prepared_data"])
    frame = pd.read_csv(prepared / dataset_file)
    if config["evaluation"]["starts"] != [0.2, 0.5, 0.8]:
        raise ValueError("Only approved 20/50/80 percent starts are supported")
    protocol = build_protocol(
        dataset_file,
        len(frame),
        config["model"]["history"],
        horizons,
        "0101 train only",
        **contract_metadata(config),
        dataset_sha256=checkpoint_hash(prepared / dataset_file),
        scaler_sha256=checkpoint_hash(prepared / "scaler_0101_train.json"),
    )
    protocol["start_times_by_horizon"] = {
        str(h): [
            str(frame["Time"].iloc[start])
            for start in protocol["starts_by_horizon"][str(h)]
        ]
        for h in horizons
    }
    protocol["index_definition"] = (
        "Start is the first forecast target; true history is [start-L,start); first control is u[start-1]."
    )
    destination = Path(path)
    if destination.exists():
        if json.loads(destination.read_text(encoding="utf-8")) != protocol:
            raise ValueError(
                "Registered evaluation protocol changed; refusing to overwrite"
            )
    else:
        write_json(destination, protocol)
    return protocol


def evaluate_one(
    model,
    method: str,
    seed: int,
    config: dict,
    dataset_file: str,
    horizons: list[int],
    output_dir: str | Path,
    device: str = "cpu",
    checkpoint: str | Path | None = None,
) -> dict:
    prepared = config_path(config, config["paths"]["prepared_data"])
    frame = pd.read_csv(prepared / dataset_file)
    scaler = json.loads(
        (prepared / "scaler_0101_train.json").read_text(encoding="utf-8")
    )
    history = config["model"]["history"]
    destination = Path(output_dir)
    protocol = register_protocol(
        config, dataset_file, horizons, destination / "registered_protocol.json"
    )
    rows = []
    destination.mkdir(parents=True, exist_ok=True)
    trajectories = destination.parent / "trajectories"
    trajectories.mkdir(exist_ok=True)
    for horizon in horizons:
        for start in protocol["starts_by_horizon"][str(horizon)]:
            prediction, target = free_rollout(
                model, frame, history, horizon, start - history, device
            )
            prediction, target = inverse_states(prediction, scaler), inverse_states(
                target, scaler
            )
            rows.extend(metric_rows(prediction, target, horizon, start, seed, method))
            times = frame["Time"].iloc[start : start + horizon]
            trajectory_frame(times, prediction, target).to_csv(
                trajectories
                / f"{method}_seed_{seed}_start_{start}_horizon_{horizon}.csv",
                index=False,
            )
    raw, summary = aggregate_rows(rows)
    if (
        len(raw) != len(horizons) * 3 * len(CANONICAL_STATES)
        or raw.duplicated(["horizon", "start", "state"]).any()
    ):
        raise ValueError("Incomplete or duplicated evaluation matrix")
    raw.to_csv(destination / "metrics_by_start.csv", index=False)
    summary.to_csv(destination / "metrics_summary.csv", index=False)
    write_json(
        destination / "evaluation_protocol.json",
        {
            **protocol,
            "method": method,
            "seed": seed,
            "checkpoint_sha256": (
                checkpoint_hash(Path(checkpoint)) if checkpoint else None
            ),
        },
    )
    return {"protocol": protocol, "metrics_by_start": raw, "metrics_summary": summary}
