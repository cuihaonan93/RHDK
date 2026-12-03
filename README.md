# RHDK — Rolling-History Deep Koopman-inspired Model

Code and results for reconstructing the joint operating response of an offshore wind
turbine from recorded field data.

The model maps an ordered window of measured states to predictive coordinates through an
encoder, advances those coordinates with a shared controlled linear step driven by wind
speed and regulation commands, and decodes the response. Each decoded response updates the
shifted history window, which is then re-encoded in full. Training unrolls this same
prediction–write-back recurrence, so the encoder, transition, and decoder are optimized
jointly rather than sequentially.

## Scope and limitations

- The task is **recorded-control free rollout**: after a short measured initialization, the
  model generates the response from its own predictions under the recorded wind and
  setpoints. No future measured state is fed back.
- This is a turbine-specific dynamic model for offline operating-response analysis. It is
  **not** a controller and does not replace or emulate the original turbine controller.
- Results here come from a single 5.5 MW-class offshore turbine and two daily records.
  Generalization beyond the tested turbine, operating range, and dates is not established.

## Repository layout

```
code/
  configs/experiment_config.json   experiment configuration (data paths, model, training, evaluation)
  data/                            data inspection, channel contract, dataset preparation
  models/                          RHDK plus baseline models (DMDc, EDMDc, deep Koopman, NARX)
  training/                        training entry points (main, comparison, ablation)
  evaluation/                      evaluation entry points and rollout protocol
  visualization/                   figure generation
  run_experiment.ps1               stage runner
result/
  datasets/                        prepared datasets for the two recorded dates
  Main_Experiment/                 primary model: metrics, per-seed checkpoints, trajectories, figures
  Comparison_Experiment/           reference model configurations
  Ablation_Experiment/             history-related ablations
  Generalization_Test/             cross-date reuse over 100–50,000 steps
  Comprehensive_Comparison/        cross-experiment summary
  PlotAll/                         aggregate figures
```

## Recorded data

Two 1 s records from a 5.5 MW-class offshore turbine with collective pitch control are used:
January 1, 2023 (86,399 samples, split chronologically into training/validation/test) and
January 4, 2023 (86,400 samples, held out entirely).

**The raw field records are not included in this repository.** Each file is about 262 MB,
which exceeds GitHub's 100 MB per-file limit, and the records are subject to the data
provider's terms. Expected row counts and SHA-256 digests are recorded in
`code/configs/experiment_config.json` so that a local copy can be verified before use.

`experiment_config.json` expects the records at `../../RHDK/data/`, relative to the `code`
directory. Place the original files there, or edit the `data.sources` paths in the
configuration to match your layout:

```
original_0101.csv   86,399 rows   GBK-encoded
original_0104.csv   86,400 rows   UTF-8 with BOM
```

## Environment

- Python 3 with PyTorch and CUDA for training and evaluation
- NumPy, pandas, matplotlib
- Windows PowerShell for the stage runner

Install the Python dependencies in an environment of your choice, then set the interpreter
explicitly:

```powershell
cd code
.\run_experiment.ps1 -Stage inspect -Python <path-to-python.exe>
```

## Running the pipeline

The stages are ordered and each writes into `result/`. Training stages accept `-Device`,
evaluation stages accept `-Device` and `-Seed`.

```powershell
.\run_experiment.ps1 -Stage inspect              # channel contract and data sanity checks
.\run_experiment.ps1 -Stage prepare              # write prepared datasets to result/datasets
.\run_experiment.ps1 -Stage train-main           # primary model, seeds 66/67/68
.\run_experiment.ps1 -Stage evaluate-main
.\run_experiment.ps1 -Stage plot-main
```

Additional stages: `train-comparison`, `evaluate-comparison`, `plot-comparison`,
`train-ablation`, `evaluate-ablation`, `plot-ablation`, `evaluate-generalization`,
`plot-generalization`, `plot-datasets`.

Model and training settings are in `code/configs/experiment_config.json`
(4 states, 3 controls, 100-sample history, 64-dimensional coordinates, multistep horizon 20).

## Reported quantities

Evaluation horizons are 100, 500, and 1,000 steps for the main experiment, and extend to
10,000 and 50,000 steps for cross-date reuse. Errors are reported as normalized RMSE
relative to the training standard deviation, aggregated per seed and per start index.
See `result/*/metrics/` for the per-run values and `result/*/plots/` for the figures.

## Data and code availability

Anonymized data and the implementation are intended for release alongside the associated
manuscript. Raw field records are available only subject to the data provider's terms.

## License

The source code and the result files in this repository are released under the MIT
License; see [LICENSE](LICENSE).

The MIT License does **not** cover the raw field records described above. Those records
are not included in this repository and remain subject to the data provider's terms.