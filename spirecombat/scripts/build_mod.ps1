param(
    [switch]$Install,
    [string]$GameDir = "C:\Program Files (x86)\Steam\steamapps\common\Slay the Spire 2",
    [string]$DotnetExe = "",
    [string]$RefsDir = "",
    [string]$PythonPath = "",
    [int]$ServerPort = 47800,
    [switch]$OverrideExternalPort
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RootDir = Split-Path -Parent $ScriptDir
$RepoDir = Split-Path -Parent $RootDir
$ModDir = Join-Path $RootDir "mod"
$DistDir = Join-Path $RootDir "dist\SpireCombat"

if ([string]::IsNullOrWhiteSpace($DotnetExe)) {
    $bundled = Join-Path $RepoDir "runs\engine-deploy\dotnet-win\dotnet.exe"
    if (Test-Path $bundled) {
        $DotnetExe = $bundled
    } else {
        $DotnetExe = "dotnet"
    }
}

if ([string]::IsNullOrWhiteSpace($RefsDir)) {
    $refCandidates = @(
        (Join-Path $ModDir "refs"),
        (Join-Path $RepoDir "spirelens\mod\refs")
    )
    foreach ($rc in $refCandidates) {
        if ((Test-Path (Join-Path $rc "sts2.publicized.dll")) -and (Test-Path (Join-Path $rc "GodotSharp.dll")) -and (Test-Path (Join-Path $rc "0Harmony.dll"))) {
            $RefsDir = $rc
            break
        }
    }
    if ([string]::IsNullOrWhiteSpace($RefsDir)) {
        throw "Compile-time reference assemblies (sts2.publicized.dll, GodotSharp.dll, 0Harmony.dll) not found. Pass -RefsDir <path>."
    }
}

Write-Host "[1/3] Building SpireCombat.dll (Release, net9.0) ..."
Write-Host "  Dotnet  : $DotnetExe"
Write-Host "  RefsDir : $RefsDir"

$env:DOTNET_CLI_HOME = Join-Path $ModDir ".dotnet"
$env:APPDATA = Join-Path $ModDir ".dotnet\appdata"
$env:LOCALAPPDATA = Join-Path $ModDir ".dotnet\local"
$env:DOTNET_SKIP_FIRST_TIME_EXPERIENCE = "1"
$env:DOTNET_CLI_TELEMETRY_OPTOUT = "1"
$env:NUGET_PACKAGES = Join-Path $ModDir ".nuget"

$nugetCfg = Join-Path $ModDir "NuGet.Config"
& $DotnetExe build (Join-Path $ModDir "SpireCombat.csproj") `
    -c Release `
    "-p:RestoreConfigFile=$nugetCfg" `
    "-p:Sts2RefsDir=$RefsDir" `
    -nodeReuse:false `
    -p:UseSharedCompilation=false `
    --nologo
if ($LASTEXITCODE -ne 0) {
    throw "dotnet build failed with exit code $LASTEXITCODE"
}

$dllPath = Join-Path $ModDir "bin\Release\net9.0\SpireCombat.dll"
if (-not (Test-Path $dllPath)) {
    throw "Compiled DLL missing: $dllPath"
}

Write-Host "[2/3] Packaging weight-free standalone bundle into $DistDir ..."
if (Test-Path $DistDir) {
    Remove-Item -Recurse -Force $DistDir
}
New-Item -ItemType Directory -Force -Path $DistDir | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $DistDir "vocab") | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $DistDir "models") | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $DistDir "adapters") | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $DistDir "server\spire") | Out-Null

Copy-Item -Force $dllPath (Join-Path $DistDir "SpireCombat.dll")
Copy-Item -Force (Join-Path $ModDir "SpireCombat.json") (Join-Path $DistDir "SpireCombat.json")

# Copy vocab & localization assets (never any .pt weights!)
Get-ChildItem (Join-Path $RootDir "vocab") -File | ForEach-Object {
    Copy-Item -Force $_.FullName (Join-Path $DistDir "vocab\$($_.Name)")
}

# Copy Python inference server (excluding __pycache__ and any *.pt)
Get-ChildItem (Join-Path $RootDir "server") -File | Where-Object { $_.Extension -ne ".pt" } | ForEach-Object {
    Copy-Item -Force $_.FullName (Join-Path $DistDir "server\$($_.Name)")
}
Get-ChildItem (Join-Path $RootDir "server\spire") -File | Where-Object { $_.Extension -eq ".py" } | ForEach-Object {
    Copy-Item -Force $_.FullName (Join-Path $DistDir "server\spire\$($_.Name)")
}

# Write default SpireCombat.config.json (full SpireAdvisor v1.7.4 schema + custom adapter/port/ux_guard fields)
$defaultCfg = [ordered]@{
    server_host                   = "127.0.0.1"
    server_port                   = $ServerPort
    auto_manage_server            = $true
    models_dir                    = ""
    selected_model                = "auto"
    adapters_dir                  = ""
    selected_adapter              = "auto"
    override_external_port        = [bool]$OverrideExternalPort
    ux_guard_enabled              = $false
    server_device                 = "auto"
    server_python                 = $PythonPath
    language                      = "auto"
    scan_interval_ms              = 100
    top_n                         = 8
    highlight_key                 = "F6"
    detail_key                    = "F7"
    toggle_key                    = "F8"
    assist_key                    = "F9"
    autoplay_key                  = "F10"
    settings_key                  = "F11"
    highlight_enabled             = $true
    highlight_top_k               = 3
    assist_click_enabled          = $false
    autoplay_enabled              = $false
    autoplay_auto_restart         = $false
    autoplay_character            = "AUTO"
    autoplay_ascension            = -1
    autoplay_delay_combat_card_ms = 650
    autoplay_delay_combat_end_turn_ms = 800
    autoplay_delay_map_ms         = 1500
    autoplay_delay_macro_ms       = 1500
    autoplay_delay_card_select_ms = 900
    autoplay_delay_shop_open_ms   = 800
    autoplay_delay_auto_proceed_ms = 500
    autoplay_delay_game_over_ms   = 4000
    autoplay_delay_menu_start_ms  = 2500
    autoplay_hover_clear_ms       = 1000
    autoplay_double_click_guard_ms = 3500
    background_keep_alive         = $true
    log_decisions                 = $false
    dump_frames                   = $false
    hud_scale                     = 1.0
    hud_x                         = -1.0
    hud_y                         = 132.0
    start_visible                 = $true
    start_detailed                = $false
}
$cfgJson = $defaultCfg | ConvertTo-Json -Depth 4
[System.IO.File]::WriteAllText((Join-Path $DistDir "SpireCombat.config.json"), $cfgJson, (New-Object System.Text.UTF8Encoding($false)))

# Hard weight-decoupling assertion: dist bundle must contain ZERO .pt/.pth/.onnx/.safetensors files.
$leakedWeights = Get-ChildItem -Recurse $DistDir -File | Where-Object { $_.Extension -in @(".pt", ".pth", ".onnx", ".safetensors") }
if ($leakedWeights.Count -gt 0) {
    throw "Weight decoupling violated! Found weight files in dist: $($leakedWeights.FullName -join ', ')"
}

$dllHash = (Get-FileHash (Join-Path $DistDir "SpireCombat.dll") -Algorithm SHA256).Hash
Write-Host "  SpireCombat.dll SHA-256: $dllHash"
Write-Host "  Weight decoupling check: PASS (0 weight files bundled)"

if ($Install) {
    $modsRoot = Join-Path $GameDir "mods"
    if (-not (Test-Path $GameDir)) {
        throw "Game directory not found: $GameDir"
    }
    if (-not (Test-Path $modsRoot)) {
        New-Item -ItemType Directory -Force -Path $modsRoot | Out-Null
    }
    $targetDir = Join-Path $modsRoot "SpireCombat"
    Write-Host "[3/3] Installing standalone Mod into $targetDir (untouched: saves & other mods) ..."
    if (Test-Path $targetDir) {
        Remove-Item -Recurse -Force $targetDir
    }
    Copy-Item -Recurse -Force $DistDir $targetDir
    Write-Host "  Installed cleanly into $targetDir"
} else {
    Write-Host "[3/3] Skipping game install (pass -Install to copy to '$GameDir\mods\SpireCombat')."
}
Write-Host "Done."
