param(
    [switch]$Install,
    [switch]$NoConfig,
    [string]$GameDir = "C:\Program Files (x86)\Steam\steamapps\common\Slay the Spire 2",
    [string]$DotnetExe = "",
    [string]$PythonPath = ""
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RootDir = Split-Path -Parent $ScriptDir
$RepoDir = Split-Path -Parent $RootDir
$ModDir = Join-Path $RootDir "mod"
$DistDir = Join-Path $RootDir "dist\SpireLens"

if ([string]::IsNullOrWhiteSpace($DotnetExe)) {
    $bundled = Join-Path $RepoDir "runs\engine-deploy\dotnet-win\dotnet.exe"
    if (Test-Path $bundled) {
        $DotnetExe = $bundled
    } else {
        $DotnetExe = "dotnet"
    }
}

Write-Host "[1/3] Building SpireLens.dll (Release, net9.0) ..."
$env:DOTNET_CLI_HOME = Join-Path $ModDir ".dotnet"
$env:APPDATA = Join-Path $ModDir ".dotnet\appdata"
$env:LOCALAPPDATA = Join-Path $ModDir ".dotnet\local"
$env:DOTNET_SKIP_FIRST_TIME_EXPERIENCE = "1"
$env:DOTNET_GENERATE_ASPNET_CERTIFICATE = "false"
$env:DOTNET_ADD_GLOBAL_TOOLS_TO_PATH = "false"
$env:DOTNET_CLI_TELEMETRY_OPTOUT = "1"
$env:NUGET_PACKAGES = Join-Path $ModDir ".nuget"

$nugetCfg = Join-Path $ModDir "NuGet.Config"
$inputs = & (Join-Path $ScriptDir "build_inputs.ps1")
& $DotnetExe build (Join-Path $ModDir "SpireLens.csproj") -c Release "-p:RestoreConfigFile=$nugetCfg" -nodeReuse:false -p:UseSharedCompilation=false --nologo
if ($LASTEXITCODE -ne 0) {
    throw "dotnet build failed with exit code $LASTEXITCODE"
}

$dllPath = Join-Path $ModDir "bin\Release\net9.0\SpireLens.dll"
if (-not (Test-Path $dllPath)) {
    throw "Compiled DLL missing: $dllPath"
}
$receipt = @((Get-FileHash -LiteralPath $dllPath).Hash) + $inputs
$receipt | Set-Content -LiteralPath "$dllPath.inputs" -Encoding UTF8

Write-Host "[2/3] Packaging standalone bundle into $DistDir ..."
if (Test-Path $DistDir) {
    Remove-Item -Recurse -Force $DistDir
}
New-Item -ItemType Directory -Force -Path $DistDir | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $DistDir "vocab") | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $DistDir "models") | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $DistDir "server\spire") | Out-Null

Copy-Item -Force $dllPath (Join-Path $DistDir "SpireLens.dll")
Copy-Item -Force (Join-Path $ModDir "SpireLens.json") (Join-Path $DistDir "SpireLens.json")

# Copy vocab & localization assets
Get-ChildItem (Join-Path $RootDir "vocab") -File | ForEach-Object {
    Copy-Item -Force $_.FullName (Join-Path $DistDir "vocab\$($_.Name)")
}

# Only copy the twelve reviewed v2.2 checkpoints (legacy v21 filenames). Fail before install if any are absent.
foreach ($char in "IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL") {
    foreach ($model in "RadarNet", "ArrivalHPHead") {
        $name = "$($model)_v21_$char.pt"
        Copy-Item -LiteralPath (Join-Path $RootDir "models\$name") -Destination (Join-Path $DistDir "models")
    }
}
Copy-Item -LiteralPath (Join-Path $RootDir "models\live_combat.json.gz") -Destination (Join-Path $DistDir "models")
Copy-Item -LiteralPath (Join-Path $RootDir "models\route_history.json.gz") -Destination (Join-Path $DistDir "models")
Copy-Item -LiteralPath (Join-Path $RootDir "models\causal_event_priors.json") -Destination (Join-Path $DistDir "models")

# Copy Python server cleanly (excluding __pycache__ / *.pyc / *.pyo / *.log)
Get-ChildItem (Join-Path $RootDir "server") -File | Where-Object {
    $_.Extension -notin @(".pyc", ".pyo", ".log")
} | ForEach-Object {
    Copy-Item -Force $_.FullName (Join-Path $DistDir "server\$($_.Name)")
}
Get-ChildItem (Join-Path $RootDir "server\spire") -File | Where-Object {
    $_.Extension -notin @(".pyc", ".pyo", ".log")
} | ForEach-Object {
    Copy-Item -Force $_.FullName (Join-Path $DistDir "server\spire\$($_.Name)")
}

# Write clean default SpireLens.config.json unless -NoConfig (Workshop payloads store user config in %LOCALAPPDATA%\SpireLens\)
if (-not $NoConfig) {
    $defaultCfg = [ordered]@{
        ServerHost         = "127.0.0.1"
        ServerPort         = 47820
        AutoManageServer   = $true
        AllowAutoBootstrap = $true
        PythonPath         = $PythonPath
        RadarWeights       = ""
        PolicyWeights      = ""
        AutoDiscoverAdvisorPolicy = $true
        Device             = "cpu"
        CpuThreads         = 4
        StartVisible       = $true
        StartExpanded      = $false
        ShowHighlights     = $true
        ToggleExpandKey    = "F6"
        ToggleKey          = "F8"
        CycleTabKey        = "F7"
        ToggleHighlightKey = "F9"
        ScreenshotKey      = "F10"
        HudScale           = 1.0
        HudX               = 24.0
        HudY               = 68.0
        Language           = "auto"
        ScanIntervalMs     = 120
    }
    $cfgJson = $defaultCfg | ConvertTo-Json -Depth 4
    [System.IO.File]::WriteAllText((Join-Path $DistDir "SpireLens.config.json"), $cfgJson, (New-Object System.Text.UTF8Encoding($false)))
}

$dllHash = (Get-FileHash (Join-Path $DistDir "SpireLens.dll") -Algorithm SHA256).Hash
Write-Host "  SpireLens.dll SHA-256: $dllHash"

& (Join-Path $ScriptDir "check_release.ps1") -PayloadDir $DistDir -AllowConfig:(-not $NoConfig)

if ($Install) {
    $modsRoot = Join-Path $GameDir "mods"
    if (-not (Test-Path $GameDir)) {
        throw "Game directory not found: $GameDir"
    }
    if (-not (Test-Path $modsRoot)) {
        New-Item -ItemType Directory -Force -Path $modsRoot | Out-Null
    }
    $targetDir = Join-Path $modsRoot "SpireLens"
    Write-Host "[3/3] Installing standalone Mod into $targetDir (untouched: saves & other mods) ..."
    if (Test-Path $targetDir) {
        Remove-Item -Recurse -Force $targetDir
    }
    Copy-Item -Recurse -Force $DistDir $targetDir
    Write-Host "  Installed cleanly into $targetDir"
} else {
    Write-Host "[3/3] Skipping game install (pass -Install to copy to '$GameDir\mods\SpireLens')."
}
Write-Host "Done."
