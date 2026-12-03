"""Evaluate every controlled comparison method with the shared protocol."""

from __future__ import annotations

import argparse
import json
import pandas as pd
import numpy as np
import torch
from ..common import config_path, load_config, public_config
from ..models import build_model
from ..training.train_comparison import METHODS
from .evaluation_utils import evaluate_one, register_protocol, checkpoint_hash
from .metrics import write_experiment_summaries


def run(config_path_value=None, device="cuda", seed=None):
    config = load_config(config_path_value)
    root = config_path(config, config["paths"]["comparison"])
    seeds = [seed] if seed is not None else config["training"]["seeds"]
    reports = []
    protocol = register_protocol(
        config,
        "test.csv",
        config["evaluation"]["main_horizons"],
        root / "protocol/evaluation_protocol.json",
    )
    main = config_path(config, config["paths"]["main"])
    methods = json.loads(
        (root / "protocol/comparison_methods.json").read_text(encoding="utf-8")
    )
    for name, digest in methods["main_artifact_sha256"].items():
        if checkpoint_hash(main / name) != digest:
            raise ValueError(f"Frozen main artifact changed: {name}")
    for name, digest in methods["main_source_sha256"].items():
        if checkpoint_hash(config_path(config, name)) != digest:
            raise ValueError(f"Frozen main implementation changed: {name}")
    if protocol != json.loads(
        (main / "protocol/evaluation_protocol.json").read_text(encoding="utf-8")
    ):
        raise ValueError("Comparison and main protocols differ")
    prepared = config_path(config, config["paths"]["prepared_data"])
    expected = {
        (h, start, state)
        for h in protocol["horizons"]
        for start in protocol["starts_by_horizon"][str(h)]
        for state in protocol["states"]
    }
    files = []
    for method in METHODS:
        for item in seeds:
            directory = root / method / f"seed_{item}"
            checkpoint = directory / "checkpoint/best.pt"
            report = json.loads(
                (checkpoint.parent / "run_report.json").read_text(encoding="utf-8")
            )
            if report["status"] != "completed":
                raise ValueError(f"Incomplete comparison training: {method}/{item}")
            for name, digest in report["dataset_sha256"].items():
                if checkpoint_hash(prepared / name) != digest:
                    raise ValueError(f"Training dataset changed: {name}")
            for name, digest in report["source_sha256"].items():
                if checkpoint_hash(config_path(config, name)) != digest:
                    raise ValueError(
                        f"Comparison source changed after training: {name}"
                    )
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if (
                state["config"] != public_config(config)
                or state["model"] != method
                or state["seed"] != item
            ):
                raise ValueError("Comparison checkpoint/configuration mismatch")
            model = build_model(method, config)
            model.load_state_dict(state["state_dict"], strict=True)
            model.to(device)
            evaluate_one(
                model,
                method,
                item,
                config,
                "test.csv",
                config["evaluation"]["main_horizons"],
                directory / "metrics",
                device,
                checkpoint,
            )
            files.append(directory / "metrics/metrics_by_start.csv")
            reports.append({"method": method, "seed": item, "metric_rows": 36})
    if seed is None:
        files.extend(
            main / f"seed_{item}/metrics/metrics_by_start.csv" for item in seeds
        )
        for file in files:
            frame = pd.read_csv(file)
            expected_seed = int(file.parent.parent.name.split("_")[-1])
            expected_method = (
                "rolling_hankel"
                if main in file.parents
                else file.parent.parent.parent.name
            )
            if (
                len(frame) != 36
                or set(frame.seed) != {expected_seed}
                or set(frame.method) != {expected_method}
                or set(zip(frame.horizon, frame.start, frame.state)) != expected
                or not np.isfinite(frame.select_dtypes("number").to_numpy()).all()
            ):
                raise ValueError(
                    f"Invalid/incomplete metrics cannot enter comparison: {file}"
                )
        write_experiment_summaries(
            str(root / "metrics"),
            "comparison_",
            "comparison_start_summary.csv",
            "comparison_metrics_summary.csv",
            files=files,
        )
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    print(run(args.config, args.device, args.seed))
