# Sim-to-Real Quant Trading System - full pipeline runner (Windows/PowerShell)
# Usage:
#   .\scripts\run_all.ps1              # data + golden + parity + pytest + t3 + exec-model + mc
#   .\scripts\run_all.ps1 -Full        # + PPO training (~40s) before t3
param(
    [switch]$Full
)
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
# Prefer the repo-local venv (.venv) so the pipeline is self-contained;
# fall back to PATH python otherwise. Setup: uv venv .venv && uv pip install -e research
$venvPy = Join-Path $repo ".venv\Scripts\python.exe"
if (Test-Path $venvPy) { $py = $venvPy } else { $py = (Get-Command python).Source }
Set-Alias python $py
Write-Host "python: $py"

Push-Location $repo
try {
    Write-Host "=== [1/7] sample datasets ===" -ForegroundColor Cyan
    python -c "import sys; sys.path.insert(0, 'research/src'); from qtresearch.dataio.generate import write_dataset, DATASETS, GAP_DATASET; [write_dataset('data/'+n, s, d) for n,(s,d) in DATASETS.items()]; n,s,d = GAP_DATASET; write_dataset('data/'+n, s, d, price0=150_000, gap_mode=True)"

    Write-Host "=== [2/7] golden parity cases (Python) ===" -ForegroundColor Cyan
    python research\tools\make_golden.py
    if ($LASTEXITCODE -ne 0) { throw "golden generation failed" }

    Write-Host "=== [3/7] T2 parity (Rust vs Python) ===" -ForegroundColor Cyan
    Push-Location engine
    cargo build --release --quiet
    if ($LASTEXITCODE -ne 0) { Pop-Location; throw "cargo build failed" }
    .\target\release\qt-engine.exe parity
    if ($LASTEXITCODE -ne 0) { throw "parity failed" }
    Pop-Location

    Write-Host "=== [4/7] cargo tests (T1/T2/T4 + RNG) ===" -ForegroundColor Cyan
    Push-Location engine
    cargo test --release --quiet
    if ($LASTEXITCODE -ne 0) { Pop-Location; throw "cargo tests failed" }
    Pop-Location

    Write-Host "=== [5/7] pytest (Python) ===" -ForegroundColor Cyan
    python -m pytest research\tests -q
    if ($LASTEXITCODE -ne 0) { throw "pytest failed" }

    if ($Full) {
        Write-Host "=== [5b] PPO training + ONNX export ===" -ForegroundColor Cyan
        python -m qtresearch.cli train --repo $repo --config configs/sim_l0_tiny.toml --steps 80000 --out models/ppo_v1
        if ($LASTEXITCODE -ne 0) { throw "train failed" }
    }

    Write-Host "=== [6/7] T3 ONNX policy parity ===" -ForegroundColor Cyan
    python -m qtresearch.cli t3 --repo $repo --model-dir models/ppo_v1 --config configs/sim_l0_tiny.toml
    if ($LASTEXITCODE -ne 0) { throw "t3 failed" }

    Write-Host "=== [7/7] Monte Carlo (standard x 10,000) ===" -ForegroundColor Cyan
    Push-Location engine
    .\target\release\qt-engine.exe mc --config "..\configs\sim_l0_standard.toml" --seed 42 --episodes 10000 --out-dir ..\reports\mc_standard
    Pop-Location

    Write-Host "`n=== ALL STAGES PASSED ===" -ForegroundColor Green
}
finally {
    Pop-Location
}
