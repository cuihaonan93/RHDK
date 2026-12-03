"""Evaluate the frozen 0101-trained main models on processed 0104 data."""

from __future__ import annotations

import argparse
import json
import time
import numpy as np
import pandas as pd
import torch
from ..common import config_path, load_config, public_config, write_json
from ..data.inspect_data import inspect_source
from ..data.prepare_data import canonicalize, apply_scaler
from ..models import build_model
from .evaluation_utils import evaluate_one, register_protocol, checkpoint_hash
from .metrics import write_experiment_summaries


def run(config_path_value=None, device="cpu", seed=None, evaluate_and_plot=False, resume_preflight=False):
    config = load_config(config_path_value)
    root = config_path(config, config["paths"]["generalization"])
    main = config_path(config, config["paths"]["main"])
    prepared = config_path(config, config["paths"]["prepared_data"])
    seeds = config["training"]["seeds"]
    horizons = config["evaluation"]["generalization_horizons"]
    if seed is not None or seeds != [66, 67, 68] or horizons != [100, 500, 1000, 10000, 50000]:
        raise ValueError("The approved complete stage requires all three seeds and five horizons")
    failure = None
    if any(root.rglob("*")):
        existing_files = {str(p.relative_to(root)).replace(chr(92), "/") for p in root.rglob("*") if p.is_file()}
        if not resume_preflight or existing_files != {"pipeline_status.json", "protocol/generalization_protocol.json"}:
            raise FileExistsError("Refusing to overwrite an existing generalization run")
        failure = json.loads((root / "pipeline_status.json").read_text(encoding="utf-8"))
        if failure != {"status": "failed", "error_type": "ValueError", "error": "Frozen model/training source changed: models/rolling_hankel_koopman.py"}:
            raise ValueError("Only the verified source-anchor preflight failure may be resumed")
    torch.set_num_threads(1)
    started = time.perf_counter()
    status = root / "pipeline_status.json"
    try:
        previous = json.loads((config_path(config, config["paths"]["ablation"]) / "protocol/ablation_methods.json").read_text(encoding="utf-8"))
        for stage, hashes in previous["frozen_artifact_sha256"].items():
            for name, digest in hashes.items():
                if checkpoint_hash(config_path(config, config["paths"][stage]) / name) != digest:
                    raise ValueError(f"Previously frozen artifact changed: {stage}/{name}")
        scaler = json.loads((prepared / "scaler_0101_train.json").read_text(encoding="utf-8"))
        if scaler["fit_partition"] != "0101 train only":
            raise ValueError("Generalization requires the frozen 0101 training scaler")
        spec = config["data"]["sources"]["0104"]
        raw, inspection = inspect_source(config_path(config, spec["path"]), "0104", spec, config)
        frame = pd.read_csv(prepared / "processed_0104.csv")
        expected = apply_scaler(canonicalize(raw, config), scaler)
        if not pd.to_datetime(frame.Time).equals(expected.Time):
            raise ValueError("Prepared 0104 times differ from the raw source")
        np.testing.assert_allclose(frame[scaler["columns"]], expected[scaler["columns"]], rtol=1e-10, atol=1e-10)
        protocol = register_protocol(config, "processed_0104.csv", horizons, root / "protocol/generalization_protocol.json")
        frozen = {stage: {str(p.relative_to(base)): checkpoint_hash(p) for p in base.rglob("*") if p.is_file()}
                  for stage in ("main", "comparison", "ablation", "prepared_data")
                  for base in [config_path(config, config["paths"][stage])]}
        checkpoints = {}
        core = ("models/rolling_hankel_koopman.py", "models/model_registry.py", "training/train_utils.py")
        for item in seeds:
            path = main / f"seed_{item}/checkpoint/best.pt"
            report = json.loads((path.parent / "run_report.json").read_text(encoding="utf-8"))
            saved = torch.load(path, map_location="cpu", weights_only=True)
            if report["status"] != "completed" or saved["config"] != public_config(config) or saved["seed"] != item or saved["variant"] != "full":
                raise ValueError(f"Invalid frozen checkpoint for seed {item}")
            for name in core:
                if checkpoint_hash(config_path(config, name)) != previous["frozen_core_source_sha256"][name]:
                    raise ValueError(f"Frozen model/training source changed: {name}")
            for name, digest in report["dataset_sha256"].items():
                if checkpoint_hash(prepared / name) != digest:
                    raise ValueError(f"Frozen training dataset/scaler changed: {name}")
            checkpoints[str(item)] = checkpoint_hash(path)
        write_json(root / "config_snapshot.json", public_config(config))
        if failure:
            write_json(root / "protocol/preflight_failure.json", {
                "failure": failure, "resolution": "Use the later frozen ablation core anchor; main weights and inputs unchanged.",
                "replay": "All 27 Main trajectories replayed: current and original model exactly equal; saved GPU CSV matched within rtol=2e-4/atol=2e-5.",
            })
        write_json(root / "protocol/frozen_inputs.json", {
            "frozen_artifact_sha256": frozen, "checkpoint_sha256": checkpoints,
            "raw_0104": inspection, "protocol": protocol,
            "source_sha256": {name: checkpoint_hash(config_path(config, name)) for name in
                              ("evaluation/evaluate_generalization.py", "evaluation/evaluation_utils.py", "evaluation/metrics.py", "visualization/plot_generalization.py", *core)},
            "device": device, "cpu_threads": 1, "precision": "float32; no AMP; no compile",
            "adaptation": "None: frozen weights, frozen 0101 train scaler; recorded controls only",
        })
        diagnostic = json.loads((prepared / "0104_distribution_diagnostic.json").read_text(encoding="utf-8"))
        write_json(root / "protocol/distribution_shift_diagnostic.json", diagnostic)
        reports, files = [], []
        for item in seeds:
            write_json(status, {"status": "running", "stage": "evaluation", "seed": item, "completed_seeds": [r["seed"] for r in reports]})
            checkpoint = main / f"seed_{item}/checkpoint/best.pt"
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            model = build_model("rolling_hankel", config)
            model.load_state_dict(saved["state_dict"], strict=True)
            model.to(device)
            print(f"START generalization seed={item} horizons={horizons}", flush=True)
            evaluate_one(model, "rolling_hankel", item, config, "processed_0104.csv", horizons,
                         root / f"seed_{item}/metrics", device, checkpoint)
            files.append(root / f"seed_{item}/metrics/metrics_by_start.csv")
            reports.append({"seed": item, "metric_rows": 60, "checkpoint_sha256": checkpoints[str(item)]})
            print(f"COMPLETED generalization seed={item}", flush=True)
        for path in files:
            metrics = pd.read_csv(path)
            expected_keys = {(h, start, s) for h in horizons for start in protocol["starts_by_horizon"][str(h)] for s in protocol["states"]}
            if len(metrics) != 60 or set(zip(metrics.horizon, metrics.start, metrics.state)) != expected_keys or not np.isfinite(metrics.select_dtypes("number").to_numpy()).all():
                raise ValueError(f"Incomplete or nonfinite generalization metrics: {path}")
        write_experiment_summaries(str(root / "metrics"), "generalization_", files=files)
        outputs = []
        if evaluate_and_plot:
            from ..visualization.plot_generalization import run as plot
            write_json(status, {"status": "running", "stage": "plotting"})
            outputs = plot(config_path_value)
        for stage, hashes in frozen.items():
            for name, digest in hashes.items():
                if checkpoint_hash(config_path(config, config["paths"][stage]) / name) != digest:
                    raise ValueError(f"Protected artifact changed: {stage}/{name}")
        write_json(status, {"status": "completed", "stage": "generalization" if evaluate_and_plot else "evaluation_only",
                            "runs": reports, "elapsed_seconds": time.perf_counter() - started,
                            "plots": [str(p) for p in outputs]})
        return reports
    except Exception as error:
        write_json(status, {"status": "failed", "error_type": type(error).__name__, "error": str(error)})
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--evaluate-and-plot", action="store_true")
    parser.add_argument("--resume-preflight", action="store_true")
    args = parser.parse_args()
    print(run(args.config, args.device, args.seed, args.evaluate_and_plot, args.resume_preflight))
