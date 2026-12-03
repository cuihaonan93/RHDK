"""Evaluate controlled no-Hankel and no-rolling variants."""

from __future__ import annotations

import argparse
import json
import numpy as np
import pandas as pd
import torch
from ..common import config_path, load_config, public_config
from ..models import build_model
from ..training.train_ablation import VARIANTS
from .evaluation_utils import evaluate_one, register_protocol, checkpoint_hash
from .metrics import write_experiment_summaries


def run(config_path_value=None, device="cuda", seed=None):
    config = load_config(config_path_value)
    root = config_path(config, config["paths"]["ablation"])
    seeds = [seed] if seed is not None else config["training"]["seeds"]
    if any(item not in (66, 67, 68) for item in seeds):
        raise ValueError("Only approved seeds 66, 67, 68 may be evaluated")
    reports = []
    protocol = register_protocol(config, "test.csv", config["evaluation"]["main_horizons"], root / "protocol/evaluation_protocol.json")
    frozen = json.loads((root / "protocol/ablation_methods.json").read_text(encoding="utf-8"))
    for stage, hashes in frozen["frozen_artifact_sha256"].items():
        base = config_path(config, config["paths"][stage])
        for name, digest in hashes.items():
            if checkpoint_hash(base / name) != digest:
                raise ValueError(f"Frozen {stage} artifact changed: {name}")
    for name, digest in frozen["frozen_core_source_sha256"].items():
        if checkpoint_hash(config_path(config, name)) != digest:
            raise ValueError(f"Frozen core source changed: {name}")
    main = config_path(config, config["paths"]["main"])
    if protocol != json.loads((main / "protocol/evaluation_protocol.json").read_text(encoding="utf-8")):
        raise ValueError("Ablation protocol differs from the full model")
    prepared = config_path(config, config["paths"]["prepared_data"])
    files = []
    for variant in VARIANTS:
        for item in seeds:
            checkpoint = root / variant / f"seed_{item}" / "checkpoint" / "best.pt"
            report = json.loads((checkpoint.parent / "run_report.json").read_text(encoding="utf-8"))
            if report["status"] != "completed" or report["variant"] != variant:
                raise ValueError(f"Incomplete or incorrect ablation: {variant}/{item}")
            if checkpoint_hash(checkpoint) != report["best_checkpoint_sha256"]:
                raise ValueError(f"Best checkpoint differs from completed training: {variant}/{item}")
            for name, digest in report["dataset_sha256"].items():
                if checkpoint_hash(prepared / name) != digest:
                    raise ValueError(f"Training dataset changed: {name}")
            for name, digest in report["source_sha256"].items():
                if checkpoint_hash(config_path(config, name)) != digest:
                    raise ValueError(f"Source changed after training: {name}")
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if state["config"] != public_config(config) or state["model"] != variant or state["variant"] != variant or state["seed"] != item:
                raise ValueError("Ablation checkpoint/configuration mismatch")
            model = build_model("rolling_hankel", config, variant)
            model.load_state_dict(state["state_dict"], strict=True)
            model.to(device)
            evaluate_one(
                    model,
                    variant,
                    item,
                    config,
                    "test.csv",
                    config["evaluation"]["main_horizons"],
                    root / variant / f"seed_{item}" / "metrics",
                    device,
                    checkpoint,
                )
            files.append(root / variant / f"seed_{item}/metrics/metrics_by_start.csv")
            reports.append({"variant": variant, "seed": item, "metric_rows": 36})
    if seed is None:
        files.extend(main / f"seed_{item}/metrics/metrics_by_start.csv" for item in seeds)
        expected = {(h, start, state) for h in protocol["horizons"] for start in protocol["starts_by_horizon"][str(h)] for state in protocol["states"]}
        for file in files:
            frame = pd.read_csv(file)
            expected_seed = int(file.parent.parent.name.split("_")[-1])
            expected_method = "rolling_hankel" if main in file.parents else file.parent.parent.parent.name
            if len(frame) != 36 or set(frame.seed) != {expected_seed} or set(frame.method) != {expected_method} or set(zip(frame.horizon, frame.start, frame.state)) != expected or not np.isfinite(frame.select_dtypes("number").to_numpy()).all():
                raise ValueError(f"Invalid/incomplete metrics: {file}")
        write_experiment_summaries(str(root / "metrics"), "ablation_", "ablation_start_summary.csv", "ablation_metrics_summary.csv", files=files)
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    print(run(args.config, args.device, args.seed))
