"""Train the frozen main state-history Rolling-Hankel model."""

from __future__ import annotations

import argparse
import torch
from ..common import config_path, load_config, seed_everything, write_json
from ..models import build_model
from .train_utils import train_model
from ..evaluation.evaluation_utils import register_protocol


def run(config_path_value=None, device="cuda", seed=None):
    config = load_config(config_path_value)
    root = config_path(config, config["paths"]["main"])
    seeds = [seed] if seed is not None else config["training"]["seeds"]
    register_protocol(
        config,
        "test.csv",
        config["evaluation"]["main_horizons"],
        root / "protocol" / "evaluation_protocol.json",
    )
    reports = []
    for item in seeds:
        seed_everything(item)
        model = build_model("rolling_hankel", config)
        reports.append(
            train_model(
                model,
                "rolling_hankel",
                config,
                item,
                root / f"seed_{item}" / "checkpoint",
                device,
            )
        )
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--evaluate-and-plot", action="store_true")
    args = parser.parse_args()
    if args.evaluate_and_plot and args.seed is not None:
        parser.error("Complete pipeline requires all three approved seeds")
    torch.set_num_threads(1)
    config = load_config(args.config)
    root = config_path(config, config["paths"]["main"])
    status_path = root / "pipeline_status.json"
    try:
        write_json(
            status_path,
            {
                "status": "running",
                "stage": "training",
                "seeds": config["training"]["seeds"],
            },
        )
        run(args.config, args.device, args.seed)
        if args.evaluate_and_plot:
            from ..evaluation.evaluate_main import run as evaluate
            from ..visualization.plot_main_results import run as plot

            write_json(status_path, {"status": "running", "stage": "evaluation"})
            evaluate(args.config, args.device)
            write_json(status_path, {"status": "running", "stage": "plotting"})
            paths = plot(args.config)
            write_json(
                status_path,
                {
                    "status": "completed",
                    "stage": "main_experiment",
                    "plots": [str(path) for path in paths],
                },
            )
        else:
            write_json(status_path, {"status": "completed", "stage": "training_only"})
    except Exception as error:
        write_json(
            status_path,
            {
                "status": "failed",
                "error_type": type(error).__name__,
                "error": str(error),
            },
        )
        raise
