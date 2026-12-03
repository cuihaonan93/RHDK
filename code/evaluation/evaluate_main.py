"""Evaluate main checkpoints on 0101 test data using three starts per horizon."""

from __future__ import annotations

import argparse
import json
import pandas as pd
import torch
from ..common import config_path, load_config, public_config
from ..models import build_model
from .evaluation_utils import evaluate_one, register_protocol, checkpoint_hash
from .metrics import write_experiment_summaries


def run(config_path_value=None, device="cuda", seed=None):
    config = load_config(config_path_value)
    root = config_path(config, config["paths"]["main"])
    seeds = [seed] if seed is not None else config["training"]["seeds"]
    reports = []
    protocol = register_protocol(
        config,
        "test.csv",
        config["evaluation"]["main_horizons"],
        root / "protocol" / "evaluation_protocol.json",
    )
    for item in seeds:
        checkpoint = root / f"seed_{item}" / "checkpoint" / "best.pt"
        report = json.loads(
            (checkpoint.parent / "run_report.json").read_text(encoding="utf-8")
        )
        if report["status"] != "completed":
            raise ValueError(f"Seed {item} training has not completed")
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if (
            state["config"] != public_config(config)
            or state["seed"] != item
            or state["variant"] != "full"
        ):
            raise ValueError("Checkpoint and current configuration do not match")
        prepared = config_path(config, config["paths"]["prepared_data"])
        for name, digest in report["dataset_sha256"].items():
            if checkpoint_hash(prepared / name) != digest:
                raise ValueError(f"Training dataset changed: {name}")
        model = build_model("rolling_hankel", config)
        model.load_state_dict(state["state_dict"], strict=True)
        model.to(device)
        result = evaluate_one(
            model,
            "rolling_hankel",
            item,
            config,
            "test.csv",
            config["evaluation"]["main_horizons"],
            root / f"seed_{item}" / "metrics",
            device,
            checkpoint,
        )
        raw = result["metrics_by_start"]
        expected = {
            (h, start, name)
            for h in protocol["horizons"]
            for start in protocol["starts_by_horizon"][str(h)]
            for name in protocol["states"]
        }
        if set(zip(raw["horizon"], raw["start"], raw["state"])) != expected:
            raise ValueError("Evaluation matrix differs from registered starts")
        reports.append(
            {"seed": item, "metric_rows": len(raw), "checkpoint": str(checkpoint)}
        )
    if seed is None:
        files = [
            root / f"seed_{item}" / "metrics" / "metrics_by_start.csv"
            for item in config["training"]["seeds"]
        ]
        for item, file in zip(config["training"]["seeds"], files):
            frame = pd.read_csv(file)
            if (
                frame["seed"].nunique() != 1
                or frame["seed"].iloc[0] != item
                or len(frame) != 36
            ):
                raise ValueError("Incomplete seed results; cannot summarize")
        write_experiment_summaries(
            str(root / "metrics"),
            "main_",
            "main_start_summary.csv",
            "main_seed_summary.csv",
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
