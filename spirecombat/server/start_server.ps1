param(
    [Alias("PythonExe")]
    [string]$Python = "",
    [Alias("HostAddr")]
    [string]$Bind = "127.0.0.1",
    [int]$Port = 47800,
    [string]$Device = "auto",
    [string]$ModelsDir = "",
    [string]$ExtraModelsDirs = "",
    [string]$AdaptersDir = "",
    [string]$ExtraAdaptersDirs = "",
    [string]$SelectedAdapter = "auto",
    [string]$Ckpt = "",
    [string]$CombatAdapter = "",
    [string]$RulesMode = "ckpt",
    [string]$VocabDir = "",
    [int]$ParentPid = 0,
    [string]$Log = "",
    [switch]$EnableUxGuard
)

$ErrorActionPreference = "Stop"
$ServerDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RootDir = Split-Path -Parent $ServerDir
$RepoDir = Split-Path -Parent $RootDir

if ([string]::IsNullOrWhiteSpace($VocabDir)) {
    $VocabDir = Join-Path $RootDir "vocab"
}

function Test-PythonHasTorch([string]$PyPath) {
    if ([string]::IsNullOrWhiteSpace($PyPath)) { return $false }
    if ($PyPath -ne "python" -and -not (Test-Path $PyPath)) { return $false }
    try {
        & $PyPath -c "import torch, numpy" 2>$null
        return ($LASTEXITCODE -eq 0)
    } catch {
        return $false
    }
}

$ResolvedPython = ""
if (-not [string]::IsNullOrWhiteSpace($Python)) {
    if (Test-PythonHasTorch $Python) {
        $ResolvedPython = $Python
    } else {
        Write-Error "[SA_STAGE] NO_PYTHON Configured Python does not have torch+numpy: $Python"
        exit 10
    }
} else {
    $candidates = @(
        (Join-Path $env:LOCALAPPDATA "SpireCombat\venv\Scripts\python.exe"),
        (Join-Path $env:LOCALAPPDATA "SpireAdvisor\venv\Scripts\python.exe"),
        (Join-Path $RepoDir "runs\baseline-20261203\venv\Scripts\python.exe"),
        "python"
    )
    foreach ($c in $candidates) {
        if (Test-PythonHasTorch $c) {
            $ResolvedPython = $c
            break
        }
    }
    if ([string]::IsNullOrWhiteSpace($ResolvedPython)) {
        Write-Error "[SA_STAGE] NO_PYTHON Could not find a Python interpreter with PyTorch + NumPy installed. Set server_python in SpireCombat.config.json or pass -Python <path>."
        exit 10
    }
}

if ([string]::IsNullOrWhiteSpace($ModelsDir)) {
    $defaultModels = Join-Path $env:LOCALAPPDATA "SpireAdvisor\models"
    if (-not (Test-Path $defaultModels)) {
        New-Item -ItemType Directory -Force -Path $defaultModels | Out-Null
    }
    $ModelsDir = $defaultModels
}

if ([string]::IsNullOrWhiteSpace($AdaptersDir)) {
    $defaultAdapters = Join-Path $env:LOCALAPPDATA "SpireAdvisor\adapters"
    if (-not (Test-Path $defaultAdapters)) {
        New-Item -ItemType Directory -Force -Path $defaultAdapters | Out-Null
    }
    $AdaptersDir = $defaultAdapters
}

$argsList = @(
    "-B", (Join-Path $ServerDir "advisor_server.py"),
    "--host", $Bind,
    "--port", "$Port",
    "--device", $Device,
    "--models-dir", $ModelsDir,
    "--adapters-dir", $AdaptersDir,
    "--selected-adapter", $SelectedAdapter,
    "--rules-mode", $RulesMode,
    "--vocab-dir", $VocabDir
)

if (-not [string]::IsNullOrWhiteSpace($ExtraModelsDirs)) {
    foreach ($ed in ($ExtraModelsDirs -split ';')) {
        if (-not [string]::IsNullOrWhiteSpace($ed)) {
            $argsList += @("--extra-models-dir", $ed.Trim())
        }
    }
} else {
    $fallbackModels = Join-Path $env:LOCALAPPDATA "SpireCombat\models"
    if ($fallbackModels -ne $ModelsDir) {
        $argsList += @("--extra-models-dir", $fallbackModels)
    }
}

if (-not [string]::IsNullOrWhiteSpace($ExtraAdaptersDirs)) {
    foreach ($ea in ($ExtraAdaptersDirs -split ';')) {
        if (-not [string]::IsNullOrWhiteSpace($ea)) {
            $argsList += @("--extra-adapters-dir", $ea.Trim())
        }
    }
} else {
    $fallbackAdapters = Join-Path $env:LOCALAPPDATA "SpireCombat\adapters"
    if ($fallbackAdapters -ne $AdaptersDir) {
        $argsList += @("--extra-adapters-dir", $fallbackAdapters)
    }
}

if (-not [string]::IsNullOrWhiteSpace($Ckpt)) {
    $argsList += @("--ckpt", $Ckpt)
}
if (-not [string]::IsNullOrWhiteSpace($CombatAdapter)) {
    $argsList += @("--combat-adapter", $CombatAdapter)
}
if ($ParentPid -gt 0) {
    $argsList += @("--parent-pid", "$ParentPid")
}
if (-not [string]::IsNullOrWhiteSpace($Log)) {
    $argsList += @("--log", $Log)
}
if ($EnableUxGuard) {
    $argsList += "--ux-guard"
} else {
    $argsList += "--no-ux-guard"
}

Write-Host "[SA_STAGE] STARTING tcp://${Bind}:${Port} (python=$ResolvedPython, adapter=$SelectedAdapter, ux_guard=$(if ($EnableUxGuard) { 'on' } else { 'off' }))"
& $ResolvedPython @argsList
exit $LASTEXITCODE
