param(
    [ValidateSet("inspect", "prepare", "train-main", "train-comparison", "train-ablation", "evaluate-main", "evaluate-comparison", "evaluate-ablation", "evaluate-generalization", "plot-datasets", "plot-main", "plot-comparison", "plot-ablation", "plot-generalization")]
    [string]$Stage = "inspect",
    [string]$Python = "C:\Users\15382\anaconda3\envs\StudyPyTorch\python.exe",
    [string]$Device = "cuda",
    [int]$Seed = 0
)
$ErrorActionPreference = "Stop"
$codeRoot = Split-Path -Parent $PSScriptRoot
$workspaceRoot = Split-Path -Parent $codeRoot
$env:PYTHONPATH = if ($env:PYTHONPATH) { "$workspaceRoot;$env:PYTHONPATH" } else { $workspaceRoot }
$module = @{
    "inspect" = "experiment.code.data.inspect_data"; "prepare" = "experiment.code.data.prepare_data";
    "train-main" = "experiment.code.training.train_main"; "train-comparison" = "experiment.code.training.train_comparison"; "train-ablation" = "experiment.code.training.train_ablation";
    "evaluate-main" = "experiment.code.evaluation.evaluate_main"; "evaluate-comparison" = "experiment.code.evaluation.evaluate_comparison"; "evaluate-ablation" = "experiment.code.evaluation.evaluate_ablation"; "evaluate-generalization" = "experiment.code.evaluation.evaluate_generalization";
    "plot-datasets" = "experiment.code.visualization.plot_dataset_splits"; "plot-main" = "experiment.code.visualization.plot_main_results"; "plot-comparison" = "experiment.code.visualization.plot_comparison"; "plot-ablation" = "experiment.code.visualization.plot_ablation"; "plot-generalization" = "experiment.code.visualization.plot_generalization"
}[$Stage]
$args = @("-m", $module)
if ($Stage -like "train-*" -or $Stage -like "evaluate-*") { $args += @("--device", $Device) }
if ($Seed -ne 0 -and ($Stage -like "train-*" -or $Stage -like "evaluate-*")) { $args += @("--seed", $Seed) }
& $Python @args
if ($LASTEXITCODE -ne 0) { throw "Stage '$Stage' failed with exit code $LASTEXITCODE" }
