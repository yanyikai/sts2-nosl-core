param(
    [switch]$Install,
    [switch]$Update,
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
$origAppData = $env:APPDATA
$origLocalAppData = $env:LOCALAPPDATA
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
try {
    & $DotnetExe build (Join-Path $ModDir "SpireLens.csproj") -c Release "-p:RestoreConfigFile=$nugetCfg" -nodeReuse:false -p:UseSharedCompilation=false --nologo
    if ($LASTEXITCODE -ne 0) {
        throw "dotnet build failed with exit code $LASTEXITCODE"
    }
} finally {
    $env:APPDATA = $origAppData
    $env:LOCALAPPDATA = $origLocalAppData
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

# Only copy the twelve reviewed v2.3 checkpoints (legacy v21 filenames). Fail before install if any are absent.
foreach ($char in "IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL") {
    foreach ($model in "RadarNet", "ArrivalHPHead") {
        $name = "$($model)_v21_$char.pt"
        Copy-Item -LiteralPath (Join-Path $RootDir "models\$name") -Destination (Join-Path $DistDir "models")
    }
}
Copy-Item -LiteralPath (Join-Path $RootDir "models\live_combat.json.gz") -Destination (Join-Path $DistDir "models")
Copy-Item -LiteralPath (Join-Path $RootDir "models\route_history.json.gz") -Destination (Join-Path $DistDir "models")
Copy-Item -LiteralPath (Join-Path $RootDir "models\causal_event_priors.json") -Destination (Join-Path $DistDir "models")
Copy-Item -LiteralPath (Join-Path $RootDir "models\deck_radar_5d_thresholds.json") -Destination (Join-Path $DistDir "models")

# Copy Slot-3 original lightweight white-box accessories (strictly listed by manifest_sha256.json; 0 third-party SpireNet weights)
$wbSrcDir = Join-Path $RootDir "models\whitebox"
$wbDestDir = Join-Path $DistDir "models\whitebox"
New-Item -ItemType Directory -Force -Path $wbDestDir | Out-Null
$wbManifestSrc = Join-Path $wbSrcDir "manifest_sha256.json"
Copy-Item -LiteralPath $wbManifestSrc -Destination $wbDestDir
$wbManifest = Get-Content -Raw -Encoding UTF8 -LiteralPath $wbManifestSrc | ConvertFrom-Json
foreach ($prop in $wbManifest.files.PSObject.Properties) {
    Copy-Item -LiteralPath (Join-Path $wbSrcDir $prop.Name) -Destination $wbDestDir
}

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
        MinimalMode        = $false
        EnableInWorldOverlays = $false
        ShowHighlights     = $false
        HotkeySchemaVersion = 3
        ToggleExpandKey    = "F3"
        ToggleKey          = "F1"
        ToggleMinimalKey   = "Backslash"
        CycleTabKey        = "BracketLeft"
        ToggleHighlightKey = "F5"
        ScreenshotKey      = "BracketRight"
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

$checkRelease = Join-Path $ScriptDir "check_release.ps1"
if (Test-Path -LiteralPath $checkRelease) {
    & $checkRelease -PayloadDir $DistDir -AllowConfig:(-not $NoConfig)
} else {
    $manifest = Get-Content -Raw -Encoding UTF8 -LiteralPath (Join-Path $DistDir "SpireLens.json") | ConvertFrom-Json
    $version = [string]$manifest.version
    if ($manifest.id -cne "SpireLens" -or $manifest.min_game_version -cne "0.114.0" -or
            $manifest.has_dll -ne $true -or $manifest.has_pck -ne $false -or $manifest.affects_gameplay -ne $false) {
        throw "Invalid SpireLens.json manifest in $DistDir"
    }
    if ([Diagnostics.FileVersionInfo]::GetVersionInfo((Join-Path $DistDir "SpireLens.dll")).FileVersion -cne "$version.0") {
        throw "SpireLens.dll FileVersion does not match manifest v$version"
    }
    $priorText = Get-Content -Raw -Encoding UTF8 -LiteralPath (Join-Path $DistDir "models\causal_event_priors.json")
    if ($priorText -notmatch '^\s*\{\s*\}\s*$') {
        throw "Unreviewed event priors are not allowed in a release"
    }
    if ((Get-FileHash -LiteralPath (Join-Path $DistDir "models\route_history.json.gz") -Algorithm SHA256).Hash -ne "035abc8b4554f80f94f695e8349e54c86da3a148af30d4d9058ba14d7abc9012") {
        throw "Route history hash mismatch"
    }
    $liveAudit = Get-Content -Raw -Encoding UTF8 -LiteralPath (Join-Path $RootDir "tests\live_eval.json") | ConvertFrom-Json
    if ((Get-FileHash -LiteralPath (Join-Path $DistDir "models\live_combat.json.gz") -Algorithm SHA256).Hash -ne $liveAudit.sha256) {
        throw "Independent combat extension hash mismatch"
    }
    foreach ($name in "vocab.json", "catalog.json", "removal-ratings.json", "fair-localization-eng.json") {
        if (-not (Test-Path -LiteralPath (Join-Path $DistDir "vocab\$name"))) {
            throw "Missing required vocab file in dist: vocab\$name"
        }
    }
    $audit = Get-Content -Raw -Encoding UTF8 -LiteralPath (Join-Path $RootDir "tests\eval_v21_all_chars_summary.json") | ConvertFrom-Json
    foreach ($char in "IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL") {
        foreach ($model in "RadarNet", "ArrivalHPHead") {
            $name = "${model}_v21_$char.pt"
            if ($audit.sha256.$name -notmatch '^[a-fA-F0-9]{64}$' -or
                    (Get-FileHash -LiteralPath (Join-Path $DistDir "models\$name") -Algorithm SHA256).Hash -ne $audit.sha256.$name) {
                throw "Audited model missing or SHA-256 mismatch: $name"
            }
        }
    }
    Write-Host "[OK] SpireLens v$version Core payload and 12 audited model hashes verified."
}

$installerScript = Join-Path $ScriptDir "install_spirelens.ps1"
if ($Update) {
    Write-Host "[3/3] Updating existing SpireLens installation in '$GameDir\mods\SpireLens' (preserving user config & runtime) ..."
    & $installerScript -Mode Update -GameDir $GameDir -PayloadDir $DistDir -PythonPath $PythonPath -NonInteractive
    if ($LASTEXITCODE -ne 0) {
        throw "install_spirelens.ps1 -Mode Update failed with exit code $LASTEXITCODE"
    }
} elseif ($Install) {
    if (Test-Path -LiteralPath $installerScript) {
        Write-Host "[3/3] Installing standalone Mod into '$GameDir\mods\SpireLens' (untouched: saves & other mods) ..."
        & $installerScript -Mode Install -GameDir $GameDir -PayloadDir $DistDir -PythonPath $PythonPath -NonInteractive
        if ($LASTEXITCODE -ne 0) {
            throw "install_spirelens.ps1 -Mode Install failed with exit code $LASTEXITCODE"
        }
    } else {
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
    }
} else {
    Write-Host "[3/3] Skipping game deployment (pass -Install for fresh install, or -Update to upgrade an existing version in '$GameDir\mods\SpireLens')."
}
Write-Host "Done."
