<#
Single-source version synchronizer & drift verifier for SpireLens.

Synchronizes or checks the Mod release version across all Core lockstep files
(and optional Workshop metadata files when workshop\ is present):
  1. spirelens\mod\SpireLens.json
  2. spirelens\mod\SpireLens.csproj
  3. spirelens\mod\src\Entry.cs
  4. spirelens\server\spirelens_server.py
  5. spirelens\tests\test_e2e_tcp.py
  6. spirelens\scripts\install_spirelens.ps1
  7. spirelens\README.md

Usage:
  powershell -NoProfile -ExecutionPolicy Bypass -File spirelens\scripts\sync_version.ps1 -CheckOnly
  powershell -NoProfile -ExecutionPolicy Bypass -File spirelens\scripts\sync_version.ps1 -Version 4.4.0
#>
param(
    [string]$Version = "",
    [switch]$CheckOnly
)

$ErrorActionPreference = "Stop"
$scriptDir = $PSScriptRoot
$rootDir = (Resolve-Path (Join-Path $scriptDir "..")).Path
$utf8NoBom = New-Object System.Text.UTF8Encoding($false, $true)
$utf8Bom = New-Object System.Text.UTF8Encoding($true, $true)

$manifestPath = Join-Path $rootDir "mod\SpireLens.json"
$manifestObj = Get-Content -LiteralPath $manifestPath -Raw -Encoding UTF8 | ConvertFrom-Json
$targetVersion = if ([string]::IsNullOrWhiteSpace($Version)) { [string]$manifestObj.version } else { $Version.Trim() }

if ($targetVersion -notmatch '^\d+\.\d+\.\d+$') {
    throw "Invalid semver version '$targetVersion' (expected X.Y.Z)"
}
$parts = $targetVersion.Split('.')
$majorMinor = "$($parts[0]).$($parts[1])"

$targets = [System.Collections.Generic.List[hashtable]]::new()
$targets.Add(@{ Rel = "mod\SpireLens.json";              Pattern = '"version"\s*:\s*"\d+\.\d+\.\d+"';                   Repl = "`"version`": `"$targetVersion`"" })
$targets.Add(@{ Rel = "mod\SpireLens.csproj";            Pattern = '<Version>\d+\.\d+\.\d+</Version>';                  Repl = "<Version>$targetVersion</Version>" })
$targets.Add(@{ Rel = "mod\src\Entry.cs";                Pattern = 'public const string Version = "\d+\.\d+\.\d+";';    Repl = "public const string Version = `"$targetVersion`";" })
$targets.Add(@{ Rel = "server\spirelens_server.py";      Pattern = '"server": "SpireLens", "version": "\d+\.\d+\.\d+"'; Repl = "`"server`": `"SpireLens`", `"version`": `"$targetVersion`"" })
$targets.Add(@{ Rel = "tests\test_e2e_tcp.py";           Pattern = 'SpireLens-E2E/\d+\.\d+\.\d+';                       Repl = "SpireLens-E2E/$targetVersion" })
$targets.Add(@{ Rel = "tests\test_e2e_tcp.py";           Pattern = 'assert hello\["version"\] == "\d+\.\d+\.\d+"';      Repl = "assert hello[`"version`"] == `"$targetVersion`"" })
$targets.Add(@{ Rel = "tests\test_e2e_tcp.py";           Pattern = '"version": "\d+\.\d+\.\d+",';                       Repl = "`"version`": `"$targetVersion`"," })
$targets.Add(@{ Rel = "README.md";                       Pattern = '雷达(?:\s+Mod)?\s+\(`v\d+\.\d+\.\d+`\)';             Repl = "雷达 (``v$targetVersion``)" })

if (Test-Path -LiteralPath (Join-Path $rootDir "scripts\install_spirelens.ps1")) {
    $targets.Add(@{ Rel = "scripts\install_spirelens.ps1"; Pattern = '\$newVersion\s*=\s*"\d+\.\d+\.\d+"';             Repl = "`$newVersion = `"$targetVersion`"" })
}
if (Test-Path -LiteralPath (Join-Path $rootDir "workshop\workshop.template.json")) {
    $targets.Add(@{ Rel = "scripts\package_workshop.ps1";   Pattern = '\[string\]\$ChangeNote = "v\d+\.\d+\.\d+:';     Repl = "[string]`$ChangeNote = `"v${targetVersion}:" })
    $targets.Add(@{ Rel = "workshop\workshop.template.json"; Pattern = '"changeNote"\s*:\s*"v\d+\.\d+\.\d+:';          Repl = "`"changeNote`": `"v${targetVersion}:" })
    $targets.Add(@{ Rel = "workshop\一键更新Steam工坊.bat";  Pattern = 'Updating SpireLens v\d+\.\d+\.\d+ on Steam Workshop'; Repl = "Updating SpireLens v$targetVersion on Steam Workshop" })
    $targets.Add(@{ Rel = "workshop\description_zh.txt";    Pattern = '\[h1\]SpireLens v\d+\.\d+(?:\.\d+)? ';         Repl = "[h1]SpireLens v$majorMinor " })
    $targets.Add(@{ Rel = "workshop\description_en.txt";    Pattern = '\[h1\]SpireLens v\d+\.\d+(?:\.\d+)? ';         Repl = "[h1]SpireLens v$majorMinor " })
}

$driftCount = 0
$updatedFiles = New-Object 'System.Collections.Generic.HashSet[string]' ([StringComparer]::OrdinalIgnoreCase)

foreach ($t in $targets) {
    $full = Join-Path $rootDir $t.Rel
    if (-not (Test-Path -LiteralPath $full)) {
        throw "Missing version-tracked file: $full"
    }
    $bytes = [IO.File]::ReadAllBytes($full)
    $hasBom = $bytes.Length -ge 3 -and $bytes[0] -eq 239 -and $bytes[1] -eq 187 -and $bytes[2] -eq 191
    $needsBom = $t.Rel.EndsWith(".ps1") -and -not $hasBom
    $text = [IO.File]::ReadAllText($full, $utf8NoBom)
    $m = [regex]::Match($text, $t.Pattern)
    if (-not $m.Success) {
        throw "Pattern '$($t.Pattern)' did not match in $($t.Rel)"
    }
    $newText = [regex]::Replace($text, $t.Pattern, $t.Repl)
    if ($newText -cne $text -or $needsBom) {
        if ($CheckOnly) {
            if ($needsBom) {
                Write-Host "[DRIFT] $($t.Rel): missing UTF-8 BOM for Windows PowerShell 5.1" -ForegroundColor Red
            } else {
                Write-Host "[DRIFT] $($t.Rel): found '$($m.Value)', expected '$($t.Repl)'" -ForegroundColor Red
            }
            $driftCount++
        } else {
            $encoding = if ($hasBom -or $needsBom) { $utf8Bom } else { $utf8NoBom }
            [IO.File]::WriteAllText($full, $newText, $encoding)
            [void]$updatedFiles.Add($t.Rel)
        }
    }
}

# Also verify UTF-8 BOM on all scripts\*.ps1 files containing non-ASCII text
foreach ($psFile in Get-ChildItem -LiteralPath (Join-Path $rootDir "scripts") -File -Filter "*.ps1") {
    $b = [IO.File]::ReadAllBytes($psFile.FullName)
    $hasNonAscii = $false
    foreach ($byte in $b) { if ($byte -gt 127) { $hasNonAscii = $true; break } }
    $hasBom = $b.Length -ge 3 -and $b[0] -eq 239 -and $b[1] -eq 187 -and $b[2] -eq 191
    if ($hasNonAscii -and -not $hasBom) {
        if ($CheckOnly) {
            Write-Host "[DRIFT] scripts\$($psFile.Name): missing UTF-8 BOM for Windows PowerShell 5.1" -ForegroundColor Red
            $driftCount++
        } else {
            $txt = [IO.File]::ReadAllText($psFile.FullName, $utf8NoBom)
            [IO.File]::WriteAllText($psFile.FullName, $txt, $utf8Bom)
            [void]$updatedFiles.Add("scripts\$($psFile.Name)")
        }
    }
}

if ($CheckOnly) {
    if ($driftCount -gt 0) {
        throw "Version drift detected in $driftCount rule(s) against target $targetVersion."
    }
    Write-Host "[OK] All $($targets.Count) version lockstep rules match v$targetVersion (major.minor v$majorMinor)." -ForegroundColor Green
} else {
    Write-Host "[OK] Synchronized version to v$targetVersion across $($updatedFiles.Count) modified file(s) ($($targets.Count) rules checked)." -ForegroundColor Green
}
