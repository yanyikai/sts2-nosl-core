param(
    [switch]$Install,
    [switch]$InstallSteamTest,
    [string]$GameDir = "C:\Program Files (x86)\Steam\steamapps\common\Slay the Spire 2",
    [string]$DotnetExe = ""
)

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RootDir = Split-Path -Parent $ScriptDir
$RepoDir = Split-Path -Parent $RootDir
$ModDir = Join-Path $RootDir "mod"
$DistDir = Join-Path $RootDir "dist\SpireTrace"

if ([string]::IsNullOrWhiteSpace($DotnetExe)) {
    $bundled = Join-Path $RepoDir "runs\engine-deploy\dotnet-win\dotnet.exe"
    if (Test-Path $bundled) {
        $DotnetExe = $bundled
    } else {
        $DotnetExe = "dotnet"
    }
}

Write-Host "[1/3] Building SpireTrace.dll (Release, net9.0) ..."
$env:DOTNET_CLI_HOME = Join-Path $ModDir ".dotnet"
$env:APPDATA = Join-Path $ModDir ".dotnet\appdata"
$env:LOCALAPPDATA = Join-Path $ModDir ".dotnet\local"
$env:DOTNET_SKIP_FIRST_TIME_EXPERIENCE = "1"
$env:DOTNET_CLI_TELEMETRY_OPTOUT = "1"
$env:NUGET_PACKAGES = Join-Path $ModDir ".nuget"

$nugetCfg = Join-Path $ModDir "NuGet.Config"
& $DotnetExe build (Join-Path $ModDir "SpireTrace.csproj") -c Release "-p:RestoreConfigFile=$nugetCfg" -nodeReuse:false -p:UseSharedCompilation=false --nologo
if ($LASTEXITCODE -ne 0) {
    throw "dotnet build failed with exit code $LASTEXITCODE"
}

$dllPath = Join-Path $ModDir "bin\Release\net9.0\SpireTrace.dll"
if (-not (Test-Path $dllPath)) {
    throw "Compiled DLL missing: $dllPath"
}

Write-Host "[2/3] Packaging standalone pure-local bundle into $DistDir ..."
if (Test-Path $DistDir) {
    Remove-Item -Recurse -Force $DistDir
}
New-Item -ItemType Directory -Force -Path $DistDir | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $DistDir "vocab") | Out-Null

Copy-Item -Force $dllPath (Join-Path $DistDir "SpireTrace.dll")
Copy-Item -Force (Join-Path $ModDir "SpireTrace.json") (Join-Path $DistDir "SpireTrace.json")

Get-ChildItem (Join-Path $RootDir "vocab") -File | ForEach-Object {
    Copy-Item -Force $_.FullName (Join-Path $DistDir "vocab\$($_.Name)")
}

$dllHash = (Get-FileHash (Join-Path $DistDir "SpireTrace.dll") -Algorithm SHA256).Hash
$totalBytes = (Get-ChildItem $DistDir -Recurse -File | Measure-Object -Property Length -Sum).Sum
Write-Host ("  SpireTrace.dll SHA-256: {0}" -f $dllHash)
Write-Host ("  Total bundle size: {0:N2} KiB" -f ($totalBytes / 1KB))

if ($Install -or $InstallSteamTest) {
    if (-not (Test-Path $GameDir)) {
        throw "Game directory not found: $GameDir"
    }
    $subDir = if ($InstallSteamTest) { "mods_STEAMTEST" } else { "mods" }
    $modsRoot = Join-Path $GameDir $subDir
    if (-not (Test-Path $modsRoot)) {
        New-Item -ItemType Directory -Force -Path $modsRoot | Out-Null
    }
    $targetDir = Join-Path $modsRoot "SpireTrace"
    Write-Host "[3/3] Installing standalone Mod into $targetDir (untouched: saves & other mods) ..."
    if (Test-Path $targetDir) {
        Remove-Item -Recurse -Force $targetDir
    }
    Copy-Item -Recurse -Force $DistDir $targetDir
    Write-Host "  Installed cleanly into $targetDir"
} else {
    Write-Host "[3/3] Skipping game install (pass -Install or -InstallSteamTest)."
}
Write-Host "Done."
