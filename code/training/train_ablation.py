"""Train controlled no-Hankel and no-rolling ablations."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import torch
from ..common import config_path, load_config, seed_everything, write_json
from ..models import build_model
from .train_utils import train_model
from ..evaluation.evaluation_utils import register_protocol, checkpoint_hash


VARIANTS = ("no_hankel", "no_rolling")


def run(config_path_value=None, device="cuda", seed=None):
    config = load_config(config_path_value)
    root = config_path(config, config["paths"]["ablation"])
    seeds = [seed] if seed is not None else config["training"]["seeds"]
    if any(item not in (66, 67, 68) for item in seeds):
        raise ValueError("Only approved seeds 66, 67, 68 may be used")
    if config["ablations"] != list(VARIANTS) or config["training"]["seeds"] != [66, 67, 68] or config["evaluation"]["main_horizons"] != [100, 500, 1000]:
        raise ValueError("Ablation must use the approved variants, seeds and horizons")
    protocol = register_protocol(config, "test.csv", config["evaluation"]["main_horizons"], root / "protocol/evaluation_protocol.json")
    main = config_path(config, config["paths"]["main"])
    comparison = config_path(config, config["paths"]["comparison"])
    existing = comparison / "protocol/comparison_methods.json"
    main_hashes = json.loads(existing.read_text(encoding="utf-8"))["main_artifact_sha256"]
    for name, digest in main_hashes.items():
        # Comparison froze presentation PNGs as well as model artifacts.  Those
        # PNGs may be regenerated independently; ablation requires the frozen
        # model, metrics, protocol, and trajectory inputs only.
        if any(part.lower() == "plots" for part in Path(name).parts):
            continue
        if checkpoint_hash(main / name) != digest:
            raise ValueError(f"Previously frozen main artifact changed: {name}")
    if (root / "protocol/ablation_methods.json").exists():
        raise FileExistsError("Refusing to replace an existing frozen ablation manifest")
    if protocol != json.loads((main / "protocol/evaluation_protocol.json").read_text(encoding="utf-8")):
        raise ValueError("Ablation and main protocols differ")
    protection = {
        "variants": list(VARIANTS), "seeds": config["training"]["seeds"],
        "changes": {"no_hankel": "Current-state encoder only; first encoder matrix shrinks, with fewer parameters.",
                    "no_rolling": "Encode history once; latent evolution only, without re-encoding predicted history."},
        "frozen_artifact_sha256": {stage: {str(p.relative_to(config_path(config, config["paths"][stage]))): checkpoint_hash(p)
                                           for p in config_path(config, config["paths"][stage]).rglob("*") if p.is_file()}
                                     for stage in ("main", "comparison")},
        "frozen_core_source_sha256": {name: checkpoint_hash(config_path(config, name)) for name in
                                     ("models/rolling_hankel_koopman.py", "models/model_registry.py", "training/train_utils.py")},
        "selection": "Same validation total loss, sample-weighted. No test-based tuning.",
        "no_control_excluded": True,
    }
    write_json(root / "protocol/ablation_methods.json", protection)
    reports = []
    for variant in VARIANTS:
        for item in seeds:
            seed_everything(item)
            print(f"START variant={variant} seed={item}", flush=True)
            report = train_model(
                    build_model("rolling_hankel", config, variant),
                    variant,
                    config,
                    item,
                    root / variant / f"seed_{item}" / "checkpoint",
                    device,
                )
            report["best_checkpoint_sha256"] = checkpoint_hash(root / variant / f"seed_{item}/checkpoint/best.pt")
            write_json(root / variant / f"seed_{item}/checkpoint/run_report.json", report)
            reports.append(report)
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--evaluate-and-plot", action="store_true")
    args = parser.parse_args()
    if args.evaluate_and_plot and args.seed is not None:
        parser.error("Complete pipeline requires all three seeds")
    torch.set_num_threads(1)
    config = load_config(args.config)
    root = config_path(config, config["paths"]["ablation"])
    status = root / "pipeline_status.json"
    if status.exists():
        raise FileExistsError("Refusing to overwrite an existing ablation pipeline")
    try:
        write_json(status, {"status": "running", "stage": "training"})
        run(args.config, args.device, args.seed)
        if args.evaluate_and_plot:
            from ..evaluation.evaluate_ablation import run as evaluate
            from ..visualization.plot_ablation import run as plot
            write_json(status, {"status": "running", "stage": "evaluation"})
            evaluate(args.config, args.device)
            write_json(status, {"status": "running", "stage": "plotting"})
            paths = plot(args.config)
            write_json(status, {"status": "completed", "stage": "ablation", "plots": [str(p) for p in paths]})
        else:
            write_json(status, {"status": "completed", "stage": "training_only"})
    except Exception as error:
        write_json(status, {"status": "failed", "error_type": type(error).__name__, "error": str(error)})
        raise
