"""Fit snapshot regressions and train two neural controlled baselines."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from ..common import (
    config_path,
    load_config,
    seed_everything,
    write_json,
    public_config,
)
from ..models import build_model
from .train_utils import train_model, ChronologicalWindows
from ..evaluation.evaluation_utils import register_protocol, checkpoint_hash


METHODS = ("linear_dmdc", "edmdc", "deep_koopman", "neural_narx")
RIDGE_GRID = (0.0, 1e-6, 1e-4, 1e-2, 1.0)


def fit_regression(method, config, seed, output, device):
    if any(output.glob("*.pt")) or (output / "run_report.json").exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    started = time.perf_counter()
    model = build_model(method, config).double().to(device)
    prepared = config_path(config, config["paths"]["prepared_data"])
    settings = config["training"]
    history = config["model"]["history"]
    train = ChronologicalWindows(prepared / "train.csv", history, settings["horizon"])
    val = ChronologicalWindows(prepared / "val.csv", history, settings["horizon"])
    # Use the same window-start endpoints as the neural training data, never split boundaries.
    first, stop = history - 1, len(train.states) - settings["horizon"]
    x = train.states[first:stop].double().to(device)
    u = train.controls[first:stop].double().to(device)
    y = model.lift(train.states[first + 1 : stop + 1].double().to(device))
    design = torch.cat(
        (model.lift(x), u, torch.ones(len(x), 1, device=device, dtype=torch.float64)),
        dim=1,
    )
    gram = design.T @ design / len(x)
    rhs = design.T @ y / len(x)
    penalty = torch.eye(design.shape[1], device=device, dtype=torch.float64)
    penalty[-1, -1] = 0
    candidates, best, best_state, chosen = [], float("inf"), None, None
    loader = DataLoader(val, batch_size=settings["batch_size"], shuffle=False)
    for ridge in RIDGE_GRID:
        try:
            with torch.no_grad():
                model.double()
                coeff = (
                    torch.linalg.lstsq(
                        design.cpu(), y.cpu(), driver="gelsd"
                    ).solution.to(device)
                    if ridge == 0
                    else torch.linalg.solve(gram + ridge * penalty, rhs)
                )
                model.set_regression(coeff)
                model.float()
                if not all(
                    torch.isfinite(value).all() for value in model.state_dict().values()
                ):
                    raise FloatingPointError("Non-finite float32 regression weights")
                total = count = 0
                for h, controls, target in loader:
                    predicted, _ = model.rollout(h.to(device), controls.to(device))
                    loss = torch.nn.functional.mse_loss(predicted, target.to(device))
                    if not torch.isfinite(loss):
                        raise FloatingPointError(
                            f"Non-finite regression validation: {method}"
                        )
                    total += loss.item() * len(h)
                    count += len(h)
                score = total / count
                candidates.append(
                    {"ridge": ridge, "status": "valid", "validation_rollout_mse": score}
                )
                if score < best:
                    best, chosen = score, ridge
                    best_state = {
                        k: v.detach().cpu().clone()
                        for k, v in model.state_dict().items()
                    }
        except (RuntimeError, FloatingPointError) as error:
            candidates.append(
                {"ridge": ridge, "status": "invalid", "error": str(error)}
            )
    if best_state is None:
        raise FloatingPointError(f"No valid ridge candidate for {method}")
    model.load_state_dict(best_state)
    model.float()
    output.mkdir(parents=True, exist_ok=True)
    report = {
        "model": method,
        "seed": seed,
        "status": "completed",
        "fit_type": "deterministic ridge snapshot regression",
        "seed_role": "Repeated deterministic fit; these are not independent stochastic estimates.",
        "selected_ridge": chosen,
        "ridge_grid": list(RIDGE_GRID),
        "selection": "0101 validation 20-step free rollout MSE, sample weighted",
        "fit_pairs": len(x),
        "first_pair_state_index": first,
        "last_pair_state_index": stop - 1,
        "best_validation_loss": best,
        "epochs": 0,
        "precision": "float64 fit; float32 validation selection and saved evaluation weights",
        "device": device,
        "gpu": torch.cuda.get_device_name() if str(device).startswith("cuda") else None,
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "elapsed_seconds": time.perf_counter() - started,
        "dictionary": (
            "state only"
            if method == "linear_dmdc"
            else "state + all unique degree-2 products; fixed state extraction; affine offset"
        ),
        "dataset_sha256": {
            name: checkpoint_hash(prepared / name)
            for name in (
                "train.csv",
                "val.csv",
                "scaler_0101_train.json",
                "data_split_manifest.json",
            )
        },
        "source_sha256": {
            str(p.relative_to(Path(config["_code_root"]))): checkpoint_hash(p)
            for p in Path(config["_code_root"]).rglob("*.py")
        },
        "candidates": candidates,
    }
    torch.save(
        {
            "model": method,
            "seed": seed,
            "state_dict": model.state_dict(),
            "config": public_config(config),
            "variant": "full",
            "best_validation_loss": best,
            "selected_ridge": chosen,
        },
        output / "best.pt",
    )
    write_json(output / "run_report.json", report)
    write_json(output / "training_history.json", candidates)
    write_json(output / "config_snapshot.json", public_config(config))
    print(
        f"method={method} seed={seed} selected_ridge={chosen} validation={best:.8f}",
        flush=True,
    )
    return report


def run(config_path_value=None, device="cuda", seed=None):
    config = load_config(config_path_value)
    root = config_path(config, config["paths"]["comparison"])
    seeds = [seed] if seed is not None else config["training"]["seeds"]
    reports = []
    if config["training"]["seeds"] != [66, 67, 68] or config["evaluation"][
        "main_horizons"
    ] != [100, 500, 1000]:
        raise ValueError(
            "Comparison requires the approved three seeds and three horizons"
        )
    protocol = register_protocol(
        config,
        "test.csv",
        config["evaluation"]["main_horizons"],
        root / "protocol" / "evaluation_protocol.json",
    )
    main = config_path(config, config["paths"]["main"])
    if protocol != json.loads(
        (main / "protocol/evaluation_protocol.json").read_text(encoding="utf-8")
    ):
        raise ValueError("Comparison protocol differs from the frozen main experiment")
    methods_protocol = {
        "methods": list(METHODS),
        "seeds": seeds,
        "history_visibility": "Main uses 100 state observations; all four baselines use x[k] only. This is not a matched-history ablation.",
        "neural_budget": config["training"],
        "ridge_grid": list(RIDGE_GRID),
        "references": "Reference algorithm files and the specified paper are unavailable locally; methods are independently implemented ideas, not package or paper reproductions.",
        "main_artifact_sha256": {
            str(p.relative_to(main)): checkpoint_hash(p)
            for p in main.rglob("*")
            if p.is_file()
        },
        "main_source_sha256": {
            name: checkpoint_hash(Path(config["_code_root"]) / name)
            for name in (
                "models/rolling_hankel_koopman.py",
                "training/train_utils.py",
                "training/train_main.py",
            )
        },
    }
    write_json(root / "protocol/comparison_methods.json", methods_protocol)
    for method in METHODS:
        for item in seeds:
            seed_everything(item)
            output = root / method / f"seed_{item}" / "checkpoint"
            if method in {"linear_dmdc", "edmdc"}:
                reports.append(fit_regression(method, config, item, output, device))
            else:
                print(f"START method={method} seed={item}", flush=True)
                reports.append(
                    train_model(
                        build_model(method, config),
                        method,
                        config,
                        item,
                        output,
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
        parser.error("Complete pipeline requires all three seeds")
    torch.set_num_threads(1)
    config = load_config(args.config)
    root = config_path(config, config["paths"]["comparison"])
    status = root / "pipeline_status.json"
    if status.exists():
        raise FileExistsError("An existing comparison pipeline must not be overwritten")
    try:
        write_json(status, {"status": "running", "stage": "training"})
        run(args.config, args.device, args.seed)
        if args.evaluate_and_plot:
            from ..evaluation.evaluate_comparison import run as evaluate
            from ..visualization.plot_comparison import run as plot

            write_json(status, {"status": "running", "stage": "evaluation"})
            evaluate(args.config, args.device)
            write_json(status, {"status": "running", "stage": "plotting"})
            paths = plot(args.config)
            write_json(
                status,
                {
                    "status": "completed",
                    "stage": "comparison",
                    "plots": [str(p) for p in paths],
                },
            )
        else:
            write_json(status, {"status": "completed", "stage": "training_only"})
    except Exception as error:
        write_json(
            status,
            {
                "status": "failed",
                "error_type": type(error).__name__,
                "error": str(error),
            },
        )
        raise
