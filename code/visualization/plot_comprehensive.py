"""Evidence-backed trade-offs from frozen test results; no overall winner score."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .plot_style import COLORS, save_png
import matplotlib.pyplot as plt

from ..common import config_path, load_config, write_json
from ..data.data_contract import CANONICAL_STATES
from ..models import build_model

METHODS = ("rolling_hankel", "linear_dmdc", "edmdc", "deep_koopman", "neural_narx")
LABELS = (
    "Rolling Hankel",
    "Affine DMDc",
    "Quadratic EDMDc",
    "Deep Koopman",
    "Controlled MLP",
)
SEEDS = (66, 67, 68)
HORIZONS = (100, 500, 1000)
STRUCTURE = {
    "rolling_hankel": (
        100,
        64,
        True,
        "history shift + nonlinear re-encoding",
        "Latent A/B only; A spectrum is not the closed rolling-map spectrum",
    ),
    "linear_dmdc": (
        1,
        4,
        True,
        "affine state recursion",
        "A is the actual homogeneous state-update matrix; forced boundedness also depends on inputs",
    ),
    "edmdc": (
        1,
        14,
        True,
        "fixed quadratic lift once; affine latent recursion",
        "Explicit dictionary and latent A/B; spectrum describes this latent recurrence, not global physical fidelity",
    ),
    "deep_koopman": (
        1,
        64,
        True,
        "learned state lift once; latent recursion",
        "A/B are explicit; learned decoder limits physical interpretation of latent modes",
    ),
    "neural_narx": (
        1,
        4,
        False,
        "nonlinear state recursion",
        "No fixed A/B; local Jacobians can be computed but no single global linear spectrum",
    ),
}


def run(config_path_value=None):
    config = load_config(config_path_value)
    output = config_path(config, "../result/Comprehensive_Comparison")
    if any(output.rglob("*")):
        raise FileExistsError("Refusing to overwrite existing comprehensive results")
    roots = {
        name: config_path(config, config["paths"][name])
        for name in (
            "main",
            "comparison",
            "ablation",
            "generalization",
            "prepared_data",
        )
    }
    digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    protection = {
        stage: {
            str(p.relative_to(base)): digest(p) for p in base.rglob("*") if p.is_file()
        }
        for stage, base in roots.items()
    }
    prior = json.loads(
        (roots["generalization"] / "protocol/frozen_inputs.json").read_text(
            encoding="utf-8"
        )
    )
    for stage, files in prior["frozen_artifact_sha256"].items():
        for name, sha in files.items():
            if digest(roots[stage] / name) != sha:
                raise ValueError(f"Previously frozen file changed: {stage}/{name}")
    scaler = json.loads(
        (roots["prepared_data"] / "scaler_0101_train.json").read_text(encoding="utf-8")
    )
    test = pd.read_csv(roots["prepared_data"] / "test.csv")
    protocol = json.loads(
        (roots["main"] / "protocol/evaluation_protocol.json").read_text(
            encoding="utf-8"
        )
    )
    core = json.loads(
        (roots["ablation"] / "protocol/ablation_methods.json").read_text(
            encoding="utf-8"
        )
    )["frozen_core_source_sha256"]
    for name, sha in core.items():
        if digest(config_path(config, name)) != sha:
            raise ValueError(f"Frozen core source changed: {name}")
    for spec in config["data"]["sources"].values():
        if digest(config_path(config, spec["path"])) != spec["expected_sha256"]:
            raise ValueError("Raw source changed")
    raw = pd.read_csv(roots["comparison"] / "metrics/comparison_metrics_by_start.csv")
    if (
        len(raw) != 540
        or raw.duplicated(["method", "seed", "horizon", "start", "state"]).any()
    ):
        raise ValueError("Expected 540 complete, unique comparison metric rows")
    expected = {
        (m, s, h, start, state)
        for m in METHODS
        for s in SEEDS
        for h in HORIZONS
        for start in protocol["starts_by_horizon"][str(h)]
        for state in CANONICAL_STATES
    }
    if (
        set(
            raw[["method", "seed", "horizon", "start", "state"]].itertuples(
                index=False, name=None
            )
        )
        != expected
    ):
        raise ValueError(
            "Methods/seeds/horizons/starts/states do not match the frozen protocol"
        )
    if not np.isfinite(raw.select_dtypes("number").to_numpy()).all():
        raise ValueError("Nonfinite saved metrics")
    raw["NRMSE_train_std"] = raw.RMSE / raw.state.map(scaler["std"])
    sources = {}
    trajectory_stats, structure_rows, evidence = [], [], []
    for method, label in zip(METHODS, LABELS):
        base = (
            roots["main"]
            if method == "rolling_hankel"
            else roots["comparison"] / method
        )
        finite_count = 0
        spectral_radii, parameter_counts = [], []
        for seed in SEEDS:
            checkpoint = base / f"seed_{seed}/checkpoint/best.pt"
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if saved["seed"] != seed or saved["model"] != method:
                raise ValueError(f"Wrong checkpoint: {checkpoint}")
            model = build_model(method, config)
            model.load_state_dict(saved["state_dict"], strict=True)
            if not all(torch.isfinite(p).all() for p in model.parameters()):
                raise ValueError(f"Nonfinite weights: {checkpoint}")
            parameter_counts.append(sum(p.numel() for p in model.parameters()))
            if hasattr(model, "A"):
                matrix = (
                    model.A
                    if isinstance(model.A, torch.nn.Parameter)
                    else model.A.weight
                )
                spectral_radii.append(
                    float(torch.linalg.eigvals(matrix.detach().double()).abs().max())
                )
            sources[str(checkpoint.resolve())] = digest(checkpoint)
            for horizon in HORIZONS:
                for start in protocol["starts_by_horizon"][str(horizon)]:
                    p = (
                        base
                        / f"seed_{seed}/trajectories/{method}_seed_{seed}_start_{start}_horizon_{horizon}.csv"
                    )
                    frame = pd.read_csv(p)
                    if len(frame) != horizon or len(frame.columns) != 13:
                        raise ValueError(f"Malformed trajectory: {p}")
                    finite = np.isfinite(frame.drop(columns="Time").to_numpy()).all()
                    finite_count += int(finite)
                    if not finite:
                        raise ValueError(f"Nonfinite trajectory: {p}")
                    reference_path = (
                        roots["main"]
                        / f"seed_{seed}/trajectories/rolling_hankel_seed_{seed}_start_{start}_horizon_{horizon}.csv"
                    )
                    reference = pd.read_csv(reference_path)
                    if not frame.Time.equals(reference.Time):
                        raise ValueError(f"Time mismatch: {p}")
                    if not frame.Time.equals(
                        test.Time.iloc[start : start + horizon].reset_index(drop=True)
                    ):
                        raise ValueError(f"Registered test slice mismatch: {p}")
                    for state in CANONICAL_STATES:
                        actual, prediction = (
                            frame[state + "_actual"].to_numpy(),
                            frame[state + "_predicted"].to_numpy(),
                        )
                        np.testing.assert_allclose(
                            actual, reference[state + "_actual"], rtol=1e-10, atol=1e-10
                        )
                        truth = (
                            test[state]
                            .iloc[start : start + horizon]
                            .to_numpy(np.float32)
                            .astype(np.float64)
                            * scaler["std"][state]
                            + scaler["mean"][state]
                        )
                        np.testing.assert_allclose(
                            actual, truth, rtol=1e-10, atol=1e-10
                        )
                        error = prediction - actual
                        np.testing.assert_allclose(
                            error, frame[state + "_error"], rtol=1e-5, atol=1e-8
                        )
                        rmse = float(np.sqrt(np.mean(error**2)))
                        r2 = float(
                            1 - np.sum(error**2) / np.sum((actual - actual.mean()) ** 2)
                        )
                        row = raw[
                            (raw.method == method)
                            & (raw.seed == seed)
                            & (raw.horizon == horizon)
                            & (raw.start == start)
                            & (raw.state == state)
                        ].iloc[0]
                        np.testing.assert_allclose(
                            [rmse, r2], [row.RMSE, row.R2], rtol=1e-8, atol=1e-9
                        )
                        if horizon == 1000:
                            normalized = error / scaler["std"][state]
                            head, tail = np.sqrt(
                                np.mean(normalized[:100] ** 2)
                            ), np.sqrt(np.mean(normalized[-100:] ** 2))
                            trajectory_stats.append(
                                dict(
                                    method=method,
                                    seed=seed,
                                    start=start,
                                    state=state,
                                    head_NRMSE=float(head),
                                    tail_NRMSE=float(tail),
                                    tail_head_ratio=(
                                        float(tail / head) if head > 0 else None
                                    ),
                                    maximum_absolute_error_train_std=float(
                                        np.abs(normalized).max()
                                    ),
                                )
                            )
                    sources[str(p.resolve())] = digest(p)
        if len(set(parameter_counts)) != 1:
            raise ValueError("Parameter count differs across seeds")
        history, latent, ab, recurrence, analysis = STRUCTURE[method]
        structure_rows.append(
            dict(
                method=method,
                label=label,
                parameters=parameter_counts[0],
                input_history_steps=history,
                history_state_values=history * 4,
                latent_dimension=latent if ab else None,
                recurrence_state_dim=400 if method == "rolling_hankel" else latent,
                explicit_AB=ab,
                recurrence=recurrence,
                analysis_boundary=analysis,
                A_spectral_radius_mean=(
                    float(np.mean(spectral_radii)) if spectral_radii else None
                ),
                A_spectral_radius_max=(
                    float(np.max(spectral_radii)) if spectral_radii else None
                ),
                cross_date_0104_evaluated=method == "rolling_hankel",
                stochastic_repetitions=1 if method in ("linear_dmdc", "edmdc") else 3,
            )
        )
        subset = raw[raw.method == method]
        seed_nrmse = (
            subset.groupby(["seed", "horizon", "state"])
            .NRMSE_train_std.mean()
            .groupby("seed")
            .mean()
        )
        evidence.append(
            dict(
                method=method,
                label=label,
                parameters=parameter_counts[0],
                mean_NRMSE_train_std=float(seed_nrmse.mean()),
                seed_SD_NRMSE=float(seed_nrmse.std(ddof=1)),
                finite_trajectories=finite_count,
                expected_trajectories=27,
                finite_fraction=finite_count / 27,
                positive_R2_state_windows=int((subset.R2 > 0).sum()),
                total_state_windows=108,
                positive_R2_fraction=float((subset.R2 > 0).mean()),
            )
        )
    table = pd.DataFrame(evidence).set_index("method")
    table["fit_score"] = 1 / (1 + table.mean_NRMSE_train_std)
    table["parameter_score"] = np.log1p(table.parameters.min()) / np.log1p(
        table.parameters
    )
    axes = ["fit_score", "parameter_score", "finite_fraction", "positive_R2_fraction"]
    if (
        not np.isfinite(table[axes]).all().all()
        or not ((table[axes] >= 0) & (table[axes] <= 1)).all().all()
    ):
        raise ValueError("Invalid bounded radar scores")
    diagnostics = pd.DataFrame(trajectory_stats)
    diagnostic_summary = diagnostics.groupby("method").agg(
        mean_tail_head_ratio=("tail_head_ratio", "mean"),
        maximum_error_train_std=("maximum_absolute_error_train_std", "max"),
    )
    table = table.join(diagnostic_summary)
    scoring = {
        "figure_claim": "Methods trade prediction fit against model size; numerical finiteness alone does not prove stability.",
        "methods": list(METHODS),
        "states": list(CANONICAL_STATES),
        "horizons": list(HORIZONS),
        "seeds": list(SEEDS),
        "scaler": "0101 train only; each state RMSE divided by its frozen training standard deviation",
        "fit_score": "1/(1+mean_NRMSE); average starts, then seeds, states and horizons equally",
        "parameter_score": "log(1+minimum parameter count among these five methods)/log(1+method parameter count); cohort-relative, no hardware claim",
        "finite_fraction": "Finite complete trajectory count / 27; all current methods pass. Invalid input causes failure, not exclusion or a score. Numeric validity only, not a theorem or forced-response bound",
        "positive_R2_fraction": "Fraction of 108 state/windows with R2>0; beats that segment's truth-mean scoring reference, not a stability guarantee",
        "analysability": "Separate structural CSV/table; no subjective ordinal score",
        "long_diagnostics": "Each H1000 trajectory: first and final 100 points; errors divided by frozen train std; max error and tail/head ratios retained",
        "aggregation": "No weighted total, radar area, significance claim or best-seed/start selection",
        "limitations": [
            "Main uses 100-state history; baselines use current state",
            "Deterministic regression replicas are not independent repeats",
            "No cross-date comparative score: only Main has 0104 evidence",
            "Latent A spectrum is not the rolling closed-map spectrum",
        ],
        "skill_repair": "Local source rejected by installer; full original repository clone timed out after 300s; installed Skill still lacks resources",
    }
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "scoring_protocol.json", scoring)
    table.reset_index().to_csv(output / "comprehensive_evidence.csv", index=False)
    pd.DataFrame(structure_rows).to_csv(output / "structural_evidence.csv", index=False)
    raw.to_csv(output / "normalized_metrics_by_start.csv", index=False)
    diagnostics.to_csv(output / "long_rollout_window_diagnostics.csv", index=False)
    angles = np.linspace(0, 2 * np.pi, len(axes), endpoint=False)
    fig, ax = plt.subplots(figsize=(8, 7), subplot_kw={"projection": "polar"})
    for method, label in zip(METHODS, LABELS):
        values = table.loc[method, axes].to_numpy(dtype=float)
        color = COLORS["main" if method == "rolling_hankel" else method]
        ax.plot(
            np.r_[angles, angles[0]],
            np.r_[values, values[0]],
            color=color,
            lw=1.6,
            marker="o",
            ms=3,
            label=label,
        )
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(
        angles,
        [
            "Normalized\nprediction fit",
            "Parameter\ncompactness",
            "Finite trajectory\nfraction",
            "Positive-R2\nstate fraction",
        ],
    )
    ax.tick_params(axis="x", pad=20)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1])
    ax.set_title("Evidence-based trade-offs | higher on each axis", pad=35)
    fig.legend(loc="lower center", bbox_to_anchor=(0.5, 0.06), ncol=3, frameon=False)
    fig.text(
        0.5,
        0.015,
        "No overall score or radar-area ranking. Finiteness and positive R2 are not stability proofs.\nAnalysability is reported separately as structural evidence.",
        ha="center",
        fontsize=8,
    )
    fig.subplots_adjust(top=0.84, bottom=0.22, left=0.16, right=0.84)
    save_png(fig, output / "comprehensive_radar.png")
    plt.close(fig)
    fig, panels = plt.subplots(1, 3, figsize=(13, 4.7))
    for ax, column, title in zip(
        panels,
        ("mean_NRMSE_train_std", "parameters", "positive_R2_fraction"),
        (
            "Prediction error (lower better)",
            "Parameters (lower better)",
            "Positive R2 fraction (higher better)",
        ),
    ):
        values = table.loc[list(METHODS), column].to_numpy()
        ax.barh(
            np.arange(5),
            values,
            color=[COLORS["main" if m == "rolling_hankel" else m] for m in METHODS],
        )
        ax.set_yticks(np.arange(5), LABELS)
        ax.invert_yaxis()
        if column != "positive_R2_fraction":
            ax.set_xscale("log")
        else:
            ax.set_xlim(0, 1.15)
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.2)
        for index, value in enumerate(values):
            ax.text(value, index, f"  {value:.4g}", va="center", fontsize=8)
    fig.text(
        0.5,
        0.015,
        "All methods, all 3 horizons and 3 starts retained. First two x-axes are logarithmic.\nNormalized RMSE uses frozen training scales; deterministic repeats are not independent random evidence.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    save_png(fig, output / "comprehensive_quantitative.png")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(13, 4.6))
    ax.axis("off")
    cells = [
        [
            label,
            str(row["parameters"]),
            str(row["input_history_steps"]),
            "Yes" if row["explicit_AB"] else "No",
            row["recurrence"],
            "Main only" if row["cross_date_0104_evaluated"] else "Not evaluated",
        ]
        for label, row in zip(LABELS, structure_rows)
    ]
    grid = ax.table(
        cellText=cells,
        colLabels=[
            "Method",
            "Parameters",
            "History",
            "Explicit A/B",
            "Closed recurrence",
            "0104 evidence",
        ],
        colWidths=[0.16, 0.1, 0.07, 0.1, 0.35, 0.16],
        cellLoc="left",
        loc="center",
    )
    grid.auto_set_font_size(False)
    grid.set_fontsize(9)
    grid.scale(1, 2.4)
    ax.set_title("Analysability: inspectable structure, not a subjective score", pad=20)
    fig.text(
        0.5,
        0.03,
        "Rolling re-encoding makes the complete update nonlinear: latent A eigenvalues are not a global stability certificate.\nLinear/EDMDc are more compact; learned lifts/decoders do not establish unique physical modes. Full boundaries: structural_evidence.csv.",
        ha="center",
        fontsize=9,
    )
    save_png(fig, output / "comprehensive_structure.png")
    plt.close(fig)
    for stage, files in protection.items():
        for name, sha in files.items():
            if digest(roots[stage] / name) != sha:
                raise ValueError(f"Historical result changed: {stage}/{name}")
    write_json(
        output / "figure_manifest.json",
        {
            "source_sha256": digest(Path(__file__)),
            "sources": sources,
            "protected_artifact_sha256": protection,
            "format": "PNG",
            "dpi": 500,
            "figures": [
                "comprehensive_radar.png",
                "comprehensive_quantitative.png",
                "comprehensive_structure.png",
            ],
            "metric_source_sha256": digest(
                roots["comparison"] / "metrics/comparison_metrics_by_start.csv"
            ),
            "scaler_sha256": digest(roots["prepared_data"] / "scaler_0101_train.json"),
            "visual_acceptance": "Pending; file checks are not visual checks",
        },
    )
    print(table.to_string())
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config")
    args = parser.parse_args()
    print(run(args.config))
