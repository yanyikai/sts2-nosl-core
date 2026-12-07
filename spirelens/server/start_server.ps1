<#
Start the SpireLens local TCP interpretability server on Windows (Strict Zero-Pollution Runtime).

Strict safety & zero-pollution guarantees:
  1. Read-only reuse first: checks explicit PythonPath, mod-local venv, SpireLens managed runtime,
     and existing PC Python/Conda/SpireAdvisor interpreters with a STRICT self-test (64-bit x64,
     Python 3.10+, real torch>=2.2 + numpy>=1.24 packages, actual MultiheadAttention + from_numpy
     execution). NEVER modifies or pip-installs into any external Python!
  2. Strict pre-flight gates before downloading a single byte:
     - Honors -NoAutoInstall (AllowAutoBootstrap=false -> refuses any download cleanly).
     - Requires 64-bit Windows AMD64 (UNSUPPORTED_PLATFORM).
     - Requires VC++ x64 runtime vcruntime140.dll + vcruntime140_1.dll (MISSING_VCREDIST).
     - Requires >= 1,536 MB free disk space on target drive (LOW_DISK_SPACE).
  3. Single-directory containment & zero global cache pollution:
     - All SpireLens-managed runtime files live ONLY under %LOCALAPPDATA%\SpireLens\runtime\
       (or explicit -DataDir / $env:SPIRELENS_HOME). Never creates ~/.spirelens, never edits PATH
       or Registry, never writes to %LOCALAPPDATA%\pip\cache (--no-cache-dir --isolated
       --only-binary=:all: with private TMP/TEMP wiped on exit).
  4. Prefers CPU-only PyTorch wheels (--mode pytorch-cpu) when Device=cpu (~160 MB vs 2.5 GB CUDA).
  5. Atomic staging & clean rollback on any error: zero half-installed leftovers.
#>
param(
    [string]$PythonExe = "",
    [string]$HostAddr = "127.0.0.1",
    [int]$Port = 47820,
    [string]$VocabDir = "",
    [string]$RadarWeights = "",
    [string]$PolicyWeights = "",
    [string]$Device = "cpu",
    [int]$Threads = 4,
    [int]$ParentPid = 0,
    [string]$DataDir = "",
    [switch]$NoAutoInstall,
    [switch]$ProbeOnly,
    [switch]$BootstrapOnly
)

$ErrorActionPreference = "Stop"
$env:PYTHONUTF8 = "1"
$env:PYTHONUNBUFFERED = "1"
$env:PYTHONDONTWRITEBYTECODE = "1"
$utf8Out = New-Object System.Text.UTF8Encoding($false)
$OutputEncoding = $utf8Out
try { [Console]::OutputEncoding = $utf8Out } catch {}

$serverDir = $PSScriptRoot
$rootDir = (Resolve-Path -LiteralPath (Join-Path $serverDir "..")).Path
$serverPy = Join-Path $serverDir "spirelens_server.py"
$checkPy = Join-Path $serverDir "check_runtime.py"
$reqTxt = Join-Path $serverDir "requirements.txt"

if ([string]::IsNullOrWhiteSpace($DataDir)) {
    if (-not [string]::IsNullOrWhiteSpace($env:SPIRELENS_HOME)) {
        $DataDir = $env:SPIRELENS_HOME
    } elseif (-not [string]::IsNullOrWhiteSpace($env:LOCALAPPDATA)) {
        $DataDir = Join-Path $env:LOCALAPPDATA "SpireLens"
    } else {
        $DataDir = Join-Path $env:USERPROFILE "AppData\Local\SpireLens"
    }
}
$runtimeRoot = Join-Path $DataDir "runtime"

if (-not $ProbeOnly) {
    if (-not (Test-Path -LiteralPath $serverPy)) {
        Write-Host "[SL_STAGE] INSTALL_FAILED"
        Write-Host "[SpireLens] Missing server script: $serverPy"
        exit 2
    }
    if ([string]::IsNullOrWhiteSpace($VocabDir)) {
        $VocabDir = Join-Path $rootDir "vocab"
    }
    if ([string]::IsNullOrWhiteSpace($RadarWeights)) {
        $RadarWeights = Join-Path $rootDir "models\RadarNet_v21_IRONCLAD.pt"
    }
    if (-not $BootstrapOnly -and (-not (Test-Path -LiteralPath $RadarWeights))) {
        Write-Host "[SL_STAGE] NO_MODELS"
        Write-Host "[SpireLens] Missing independent RadarNet weight: $RadarWeights"
        exit 2
    }
}

function Invoke-Native {
    param([string]$Exe, [string[]]$Arguments)
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        & $Exe @Arguments | Out-Host
        return $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $prev
    }
}

function Invoke-NativeQuiet {
    param([string]$Exe, [string[]]$Arguments)
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $null = & $Exe @Arguments 2>&1
        return $LASTEXITCODE
    } catch {
        return 1
    } finally {
        $ErrorActionPreference = $prev
    }
}

function Invoke-NativeCapture {
    param([string]$Exe, [string[]]$Arguments)
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $out = & $Exe @Arguments 2>$null
        return @{ Code = $LASTEXITCODE; Text = (($out | Out-String).Trim()) }
    } catch {
        return @{ Code = 1; Text = "" }
    } finally {
        $ErrorActionPreference = $prev
    }
}

function Enter-BootstrapLock {
    param([string]$LockRoot, [int]$TimeoutSec = 180)
    New-Item -ItemType Directory -Force -Path $LockRoot | Out-Null
    $lockPath = Join-Path $LockRoot ".bootstrap.lock"
    $deadline = [DateTime]::UtcNow.AddSeconds($TimeoutSec)
    while ($true) {
        try {
            $fs = New-Object System.IO.FileStream($lockPath, [IO.FileMode]::OpenOrCreate, [IO.FileAccess]::ReadWrite, [IO.FileShare]::None)
            try {
                $fs.SetLength(0)
                $bytes = [Text.Encoding]::UTF8.GetBytes("pid=$PID time=$([DateTime]::UtcNow.ToString('o'))`n")
                $fs.Write($bytes, 0, $bytes.Length)
                $fs.Flush()
            } catch {}
            return $fs
        } catch [IO.IOException] {
            if ([DateTime]::UtcNow -ge $deadline) { return $null }
            Start-Sleep -Milliseconds 500
        }
    }
}

function Exit-BootstrapLock {
    param([IO.FileStream]$LockStream)
    if ($null -ne $LockStream) { try { $LockStream.Dispose() } catch {} }
}

function Test-IsWindowsStoreStub {
    param([string]$PathStr)
    if ([string]::IsNullOrWhiteSpace($PathStr)) { return $true }
    return ($PathStr -match "(?i)\\Microsoft\\WindowsApps\\")
}

function Test-PlatformSupported {
    if (-not [Environment]::Is64BitOperatingSystem) { return $false }
    $arch = ($env:PROCESSOR_ARCHITECTURE + "").ToUpperInvariant()
    $wow = ($env:PROCESSOR_ARCHITEW6432 + "").ToUpperInvariant()
    return ($arch -eq "AMD64" -or $wow -eq "AMD64")
}

function Test-VcRedistPresent {
    $sys32 = Join-Path $env:SystemRoot "System32"
    $vc1 = Join-Path $sys32 "vcruntime140.dll"
    $vc2 = Join-Path $sys32 "vcruntime140_1.dll"
    return ((Test-Path -LiteralPath $vc1) -and (Test-Path -LiteralPath $vc2))
}

function Get-FreeDiskMB {
    param([string]$TargetPath)
    try {
        $root = [IO.Path]::GetPathRoot([IO.Path]::GetFullPath($TargetPath))
        if ([string]::IsNullOrWhiteSpace($root)) { return -1 }
        $di = New-Object System.IO.DriveInfo($root)
        return [int][Math]::Floor($di.AvailableFreeSpace / 1MB)
    } catch {
        return -1
    }
}

function Get-StrictPythonInfo {
    param([string]$PyExe)
    if ([string]::IsNullOrWhiteSpace($PyExe) -or (Test-IsWindowsStoreStub $PyExe) -or (-not (Test-Path -LiteralPath $PyExe))) {
        return $null
    }
    if (-not (Test-Path -LiteralPath $checkPy)) { return $null }
    $res = Invoke-NativeCapture -Exe $PyExe -Arguments @("-X", "utf8", "-u", "-B", $checkPy, "--mode", "ready")
    if ($res.Code -ne 0 -or [string]::IsNullOrWhiteSpace($res.Text)) {
        return $null
    }
    $lastLine = ($res.Text -split "`r?`n" | Where-Object { $_ -like "py=*" } | Select-Object -Last 1)
    if (-not $lastLine) { return $null }
    return @{ Path = $PyExe; Summary = $lastLine }
}

function Test-PythonHasDeps {
    param([string]$PyExe)
    return ($null -ne (Get-StrictPythonInfo -PyExe $PyExe))
}

function Test-PythonSupportsVenv {
    param([string[]]$CmdParts)
    if (-not $CmdParts -or $CmdParts.Count -eq 0) { return $false }
    $exe = $CmdParts[0]
    if ((Test-IsWindowsStoreStub $exe) -or (-not (Test-Path -LiteralPath $exe)) -or (-not (Test-Path -LiteralPath $checkPy))) { return $false }
    $argsList = @()
    if ($CmdParts.Count -gt 1) { $argsList += $CmdParts[1..($CmdParts.Count - 1)] }
    $argsList += @("-X", "utf8", "-u", "-B", $checkPy, "--mode", "base")
    return ((Invoke-NativeQuiet -Exe $exe -Arguments $argsList) -eq 0)
}

function Test-PythonEnvHealthy {
    param([string]$PyExe, [switch]$RequireWheelRange)
    if ((Test-IsWindowsStoreStub $PyExe) -or (-not (Test-Path -LiteralPath $PyExe)) -or (-not (Test-Path -LiteralPath $checkPy))) { return $false }
    $argsList = @("-X", "utf8", "-u", "-B", $checkPy, "--mode", "pip")
    if ($RequireWheelRange) { $argsList += "--wheel-range" }
    return ((Invoke-NativeQuiet -Exe $PyExe -Arguments $argsList) -eq 0)
}

function Get-RequirementsHash {
    param([string]$ReqFile)
    if (Test-Path -LiteralPath $ReqFile) {
        try { return (Get-FileHash -Algorithm SHA256 -LiteralPath $ReqFile).Hash.ToLowerInvariant() } catch {}
    }
    return "unknown"
}

function Get-DepsSentinelPath {
    param([string]$PyExe)
    $pyParent = Split-Path -Parent $PyExe
    $envRoot = if ((Split-Path -Leaf $pyParent) -ieq "Scripts") { Split-Path -Parent $pyParent } else { $pyParent }
    return (Join-Path $envRoot ".deps_ready_v2")
}

function Write-DepsSentinel {
    param([string]$PyExe, [string]$ReqFile)
    try {
        [IO.File]::WriteAllText((Get-DepsSentinelPath -PyExe $PyExe), (Get-RequirementsHash -ReqFile $ReqFile) + "`n", $utf8Out)
    } catch {}
}

function Test-EnvDepsReady {
    param([string]$PyExe, [string]$ReqFile)
    if (-not (Test-PythonHasDeps -PyExe $PyExe)) { return $false }
    $sentinel = Get-DepsSentinelPath -PyExe $PyExe
    $wantHash = Get-RequirementsHash -ReqFile $ReqFile
    if (Test-Path -LiteralPath $sentinel) {
        try {
            return ((Get-Content -LiteralPath $sentinel -Raw -Encoding UTF8).Trim() -eq $wantHash)
        } catch { return $false }
    }
    Write-DepsSentinel -PyExe $PyExe -ReqFile $ReqFile
    return $true
}

function Clear-PipEnvOverrides {
    Remove-Item Env:PIP_REQUIRE_VIRTUALENV -ErrorAction SilentlyContinue
    Remove-Item Env:PIP_USER -ErrorAction SilentlyContinue
    Remove-Item Env:PIP_CONFIG_FILE -ErrorAction SilentlyContinue
    $env:PIP_NO_CACHE_DIR = "1"
    $env:PIP_DISABLE_PIP_VERSION_CHECK = "1"
}

function Get-ExternalPythonCandidates {
    $cands = New-Object System.Collections.Generic.List[string]
    $seen = New-Object 'System.Collections.Generic.HashSet[string]' ([StringComparer]::OrdinalIgnoreCase)

    function Add-Cand([string]$p) {
        if ([string]::IsNullOrWhiteSpace($p)) { return }
        if (Test-IsWindowsStoreStub $p) { return }
        if (-not (Test-Path -LiteralPath $p)) { return }
        try {
            $full = (Resolve-Path -LiteralPath $p).Path
            if ($seen.Add($full)) { $cands.Add($full) }
        } catch {}
    }

    # 1. Existing SpireAdvisor runtime (zero extra disk space if already installed)
    if (-not [string]::IsNullOrWhiteSpace($env:USERPROFILE)) {
        Add-Cand (Join-Path $env:USERPROFILE ".spireadvisor\py311\python.exe")
        Add-Cand (Join-Path $env:USERPROFILE ".spireadvisor\venv\Scripts\python.exe")
    }

    # 2. Windows py launcher (resolve real python.exe path)
    $pyLauncher = Join-Path $env:SystemRoot "py.exe"
    if (Test-Path -LiteralPath $pyLauncher) {
        foreach ($tag in @("-3.11", "-3.12", "-3.10", "-3.13")) {
            $r = Invoke-NativeCapture -Exe $pyLauncher -Arguments @($tag, "-X", "utf8", "-B", "-c", "import sys; print(sys.executable)")
            if ($r.Code -eq 0 -and -not [string]::IsNullOrWhiteSpace($r.Text)) {
                Add-Cand ($r.Text -split "`r?`n" | Select-Object -Last 1).Trim()
            }
        }
    }

    # 3. PATH python/python3
    foreach ($cmdName in @("python", "python3")) {
        foreach ($c in @(Get-Command $cmdName -All -CommandType Application -ErrorAction SilentlyContinue)) {
            if ($c.Source) { Add-Cand $c.Source }
        }
    }

    # 4. Standard user/system Python & Conda/Miniconda/Mambaforge base interpreters (bounded, fast)
    $globs = @(
        (Join-Path $env:LOCALAPPDATA "Programs\Python\Python3*\python.exe"),
        "C:\Python3*\python.exe",
        (Join-Path $env:ProgramFiles "Python3*\python.exe")
    )
    if (-not [string]::IsNullOrWhiteSpace($env:USERPROFILE)) {
        foreach ($cname in @("miniconda3", "anaconda3", "miniforge3", "mambaforge")) {
            Add-Cand (Join-Path $env:USERPROFILE "$cname\python.exe")
            $globs += (Join-Path $env:USERPROFILE "$cname\envs\*\python.exe")
        }
    }
    if (-not [string]::IsNullOrWhiteSpace($env:LOCALAPPDATA)) {
        foreach ($cname in @("miniconda3", "anaconda3", "miniforge3", "mambaforge")) {
            Add-Cand (Join-Path $env:LOCALAPPDATA "$cname\python.exe")
        }
    }
    Add-Cand "C:\ProgramData\miniconda3\python.exe"
    Add-Cand "C:\ProgramData\anaconda3\python.exe"

    foreach ($glob in $globs) {
        foreach ($item in @(Get-Item -Path $glob -ErrorAction SilentlyContinue | Sort-Object FullName -Descending | Select-Object -First 8)) {
            Add-Cand $item.FullName
        }
    }
    return ,$cands.ToArray()
}

function Find-ExistingReadyPython {
    param([string]$Explicit)
    if (-not [string]::IsNullOrWhiteSpace($Explicit)) {
        $info = Get-StrictPythonInfo -PyExe $Explicit
        if ($null -ne $info) { return @{ Source = "explicit"; Path = $info.Path; Summary = $info.Summary } }
        return @{ Source = "bad_explicit"; Path = $Explicit; Summary = "" }
    }
    if (-not [string]::IsNullOrWhiteSpace($env:SPIRELENS_PYTHON)) {
        $info = Get-StrictPythonInfo -PyExe $env:SPIRELENS_PYTHON
        if ($null -ne $info) { return @{ Source = "env"; Path = $info.Path; Summary = $info.Summary } }
    }

    # A clean subscriber test must not silently pick up a pre-existing developer environment.
    if ($env:SPIRELENS_FORCE_PORTABLE_PYTHON -eq "1") {
        $info = Get-StrictPythonInfo -PyExe (Join-Path $runtimeRoot "py311\python.exe")
        if ($null -ne $info) { return @{ Source = "managed"; Path = $info.Path; Summary = $info.Summary } }
        return $null
    }

    # Priority 1: Mod-local venv
    foreach ($localCand in @(
        (Join-Path $rootDir ".venv\Scripts\python.exe"),
        (Join-Path $rootDir "venv\Scripts\python.exe")
    )) {
        $info = Get-StrictPythonInfo -PyExe $localCand
        if ($null -ne $info) { return @{ Source = "mod_local"; Path = $info.Path; Summary = $info.Summary } }
    }

    # Priority 2: SpireLens managed runtime under %LOCALAPPDATA%\SpireLens\runtime
    foreach ($managedCand in @(
        (Join-Path $runtimeRoot "py311\python.exe"),
        (Join-Path $runtimeRoot "venv\Scripts\python.exe")
    )) {
        $info = Get-StrictPythonInfo -PyExe $managedCand
        if ($null -ne $info) { return @{ Source = "managed"; Path = $info.Path; Summary = $info.Summary } }
    }

    # Priority 3: Read-only legacy ~/.spirelens reuse (for previous testers so they do not re-download)
    if (-not [string]::IsNullOrWhiteSpace($env:USERPROFILE)) {
        foreach ($legacyCand in @(
            (Join-Path $env:USERPROFILE ".spirelens\py311\python.exe"),
            (Join-Path $env:USERPROFILE ".spirelens\venv\Scripts\python.exe")
        )) {
            $info = Get-StrictPythonInfo -PyExe $legacyCand
            if ($null -ne $info) { return @{ Source = "legacy_managed"; Path = $info.Path; Summary = $info.Summary } }
        }
    }

    # Priority 4: Read-only reuse of existing ready Python / Conda / SpireAdvisor on this PC (ZERO install!)
    if ($env:SPIRELENS_IGNORE_SYSTEM_PYTHON -ne "1") {
        foreach ($cand in (Get-ExternalPythonCandidates)) {
            $info = Get-StrictPythonInfo -PyExe $cand
            if ($null -ne $info) { return @{ Source = "existing_pc"; Path = $info.Path; Summary = $info.Summary } }
        }
    }
    return $null
}

function Find-BasePython {
    $pyLauncher = Join-Path $env:SystemRoot "py.exe"
    if (Test-Path -LiteralPath $pyLauncher) {
        foreach ($tag in @("-3.11", "-3.12", "-3.10", "-3.13")) {
            if (Test-PythonSupportsVenv @($pyLauncher, $tag)) { return ,@($pyLauncher, $tag) }
        }
    }
    foreach ($cmdName in @("python", "python3")) {
        foreach ($c in @(Get-Command $cmdName -All -CommandType Application -ErrorAction SilentlyContinue)) {
            if ($c.Source -and (Test-PythonSupportsVenv @($c.Source))) { return ,@($c.Source) }
        }
    }
    foreach ($glob in @(
        (Join-Path $env:LOCALAPPDATA "Programs\Python\Python3*\python.exe"),
        "C:\Python3*\python.exe",
        (Join-Path $env:ProgramFiles "Python3*\python.exe")
    )) {
        foreach ($p in @(Get-Item -Path $glob -ErrorAction SilentlyContinue | Sort-Object FullName -Descending | ForEach-Object { $_.FullName })) {
            if (Test-PythonSupportsVenv @($p)) { return ,@($p) }
        }
    }
    return $null
}

function Test-PreBootstrapGates {
    param([string]$TargetRoot, [int]$MinFreeMB = 1536)
    if ($NoAutoInstall) {
        Write-Host "[SL_STAGE] AUTO_DISABLED"
        Write-Host "[SpireLens] Auto-bootstrap disabled (-NoAutoInstall) and no ready Python was found."
        return $false
    }
    if (-not (Test-PlatformSupported)) {
        Write-Host "[SL_STAGE] UNSUPPORTED_PLATFORM"
        Write-Host "[SpireLens] Auto-bootstrap requires 64-bit x64 (AMD64) Windows."
        return $false
    }
    if (-not (Test-VcRedistPresent)) {
        Write-Host "[SL_STAGE] MISSING_VCREDIST"
        Write-Host "[SpireLens] Missing vcruntime140.dll / vcruntime140_1.dll (Visual C++ 2015-2022 x64 runtime)."
        return $false
    }
    $freeMB = Get-FreeDiskMB -TargetPath $TargetRoot
    if ($freeMB -ge 0 -and $freeMB -lt $MinFreeMB) {
        Write-Host "[SL_STAGE] LOW_DISK_SPACE"
        Write-Host "[SpireLens] Insufficient free disk space on target drive: ${freeMB} MB < ${MinFreeMB} MB required."
        return $false
    }
    return $true
}

if ($ProbeOnly) {
    $platOk = Test-PlatformSupported
    $vcOk = Test-VcRedistPresent
    $freeMB = Get-FreeDiskMB -TargetPath $runtimeRoot
    $ready = Find-ExistingReadyPython -Explicit $PythonExe
    $basePy = Find-BasePython
    Write-Host "SL_PROBE_PLATFORM_OK=$platOk"
    Write-Host "SL_PROBE_VCREDIST_OK=$vcOk"
    Write-Host "SL_PROBE_FREE_MB=$freeMB"
    Write-Host "SL_PROBE_RUNTIME_ROOT=$runtimeRoot"
    if ($null -ne $ready -and $ready.Source -ne "bad_explicit") {
        Write-Host "SL_PROBE_READY_SOURCE=$($ready.Source)"
        Write-Host "SL_PROBE_READY_PYTHON=$($ready.Path)"
        Write-Host "SL_PROBE_READY_SUMMARY=$($ready.Summary)"
    } else {
        Write-Host "SL_PROBE_READY_SOURCE=none"
        Write-Host "SL_PROBE_READY_PYTHON="
        Write-Host "SL_PROBE_READY_SUMMARY="
    }
    Write-Host ("SL_PROBE_BASE_PYTHON=" + $(if ($basePy) { ($basePy -join " ") } else { "" }))
    exit 0
}

function Get-DefaultPyPiSources {
    $defaults = @(
        @("阿里云镜像", "https://mirrors.aliyun.com/pypi/simple/"),
        @("腾讯云镜像", "https://mirrors.cloud.tencent.com/pypi/simple/"),
        @("清华镜像",   "https://pypi.tuna.tsinghua.edu.cn/simple/"),
        @("华为云镜像", "https://repo.huaweicloud.com/repository/pypi/simple/"),
        @("中科大镜像", "https://pypi.mirrors.ustc.edu.cn/simple/"),
        @("官方 PyPI",  "https://pypi.org/simple/")
    )
    $list = @()
    foreach ($d in $defaults) {
        $list += @{ Name = $d[0]; IndexUrl = $d[1]; LatencyMs = -1; WheelUrl = ""; WheelFile = ""; WheelSha = ""; Extra = @("-i", $d[1]) }
    }
    return ,$list
}

function Get-DefaultTorchCpuSources {
    $defaults = @(
        @("清华 PyTorch CPU 镜像", "https://mirrors.tuna.tsinghua.edu.cn/pytorch/whl/cpu/"),
        @("南大 PyTorch CPU 镜像", "https://mirrors.nju.edu.cn/pytorch/whl/cpu/"),
        @("交大 PyTorch CPU 镜像", "https://mirror.sjtu.edu.cn/pytorch-wheels/cpu/"),
        @("官方 PyTorch CPU 源",   "https://download.pytorch.org/whl/cpu/")
    )
    $list = @()
    foreach ($d in $defaults) {
        $list += @{ Name = $d[0]; IndexUrl = $d[1]; LatencyMs = -1; WheelUrl = ""; WheelFile = ""; WheelSha = ""; Extra = @("-i", $d[1]) }
    }
    return ,$list
}

function Get-RankedSources {
    param([string]$PyExe, [string]$MirrorProbePy, [string]$TempDir, [string]$Mode = "pypi", [switch]$NoWheel)
    if (-not (Test-Path -LiteralPath $MirrorProbePy)) {
        return $(if ($Mode -eq "pytorch-cpu") { ,(Get-DefaultTorchCpuSources) } else { ,(Get-DefaultPyPiSources) })
    }
    $probeOut = Join-Path $TempDir "_mirror_probe_${Mode}.txt"
    Remove-Item -LiteralPath $probeOut -Force -ErrorAction SilentlyContinue
    $probeArgs = @("-X", "utf8", "-u", "-B", $MirrorProbePy, "probe", "--mode", $Mode, "--out", $probeOut)
    if ($NoWheel) { $probeArgs += "--no-wheel" }
    $rawLines = @()
    try {
        [void](Invoke-NativeQuiet -Exe $PyExe -Arguments $probeArgs)
        if (Test-Path -LiteralPath $probeOut) { $rawLines = @([IO.File]::ReadAllLines($probeOut, $utf8Out)) }
    } catch {} finally { Remove-Item -LiteralPath $probeOut -Force -ErrorAction SilentlyContinue }
    $parsed = @()
    foreach ($line in $rawLines) {
        if (-not $line) { continue }
        $parts = $line.ToString().Trim().Split("|")
        if ($parts.Count -lt 7) { continue }
        $lat = -1; [void][int]::TryParse($parts[3], [ref]$lat)
        $parsed += @{
            Name = $parts[0]; IndexUrl = $parts[1]; LatencyMs = $lat
            WheelUrl = $(if ($parts[4] -eq "-") { "" } else { $parts[4] })
            WheelFile = $(if ($parts[5] -eq "-") { "" } else { $parts[5] })
            WheelSha = $(if ($parts[6] -eq "-") { "" } else { $parts[6] })
            Extra = @("-i", $parts[1])
        }
    }
    if ($parsed.Count -gt 0) { return ,$parsed }
    return $(if ($Mode -eq "pytorch-cpu") { ,(Get-DefaultTorchCpuSources) } else { ,(Get-DefaultPyPiSources) })
}

function Invoke-CurlTorchWheel {
    param([string]$CurlExe, [string]$PyExe, [string]$MirrorProbePy, [hashtable]$Source, [string]$WheelDir)
    if (-not $Source.WheelUrl -or -not $Source.WheelFile -or -not $Source.WheelSha) { return $null }
    if ($Source.WheelFile -notmatch '^[A-Za-z0-9._+-]+\.whl$' -or $Source.WheelFile.Contains("..")) { return $null }
    if (-not (Test-Path -LiteralPath $CurlExe)) { return $null }
    $finalPath = Join-Path $WheelDir $Source.WheelFile
    $partPath = $finalPath + ".part"
    Remove-Item -LiteralPath $partPath,$finalPath -Force -ErrorAction SilentlyContinue
    Write-Host "[SL_PROGRESS] 正在通过 $($Source.Name) 下载 CPU 版 PyTorch…"
    $rc = Invoke-Native -Exe $CurlExe -Arguments @("-fsSL", "--ssl-no-revoke", "--connect-timeout", "10", "--speed-limit", "204800", "--speed-time", "15", "--max-time", "600", "-o", $partPath, $Source.WheelUrl)
    if ($rc -ne 0 -or (-not (Test-Path -LiteralPath $partPath))) {
        Remove-Item -LiteralPath $partPath -Force -ErrorAction SilentlyContinue
        return $null
    }
    if (Test-Path -LiteralPath $MirrorProbePy) {
        if ((Invoke-NativeQuiet -Exe $PyExe -Arguments @("-X", "utf8", "-u", "-B", $MirrorProbePy, "verify", $partPath, "--sha256", $Source.WheelSha)) -ne 0) {
            Remove-Item -LiteralPath $partPath -Force -ErrorAction SilentlyContinue
            return $null
        }
    }
    Move-Item -LiteralPath $partPath -Destination $finalPath -Force
    return $finalPath
}

function Install-VenvRequirements {
    param([string]$PyExe, [string]$ReqFile, [switch]$RepairExisting)
    Write-Host "[SL_STAGE] INSTALLING_DEPS"
    Write-Host "[SL_PROGRESS] 正在测速选择最快 PyTorch CPU / PyPI 镜像源…"
    $sentinel = Get-DepsSentinelPath -PyExe $PyExe
    $envRoot = Split-Path -Parent $sentinel
    Remove-Item -LiteralPath $sentinel -Force -ErrorAction SilentlyContinue
    Clear-PipEnvOverrides

    $mirrorProbePy = Join-Path $serverDir "mirror_probe.py"
    $curlExe = Join-Path $env:SystemRoot "System32\curl.exe"
    $stageTmp = Join-Path $envRoot "_tmp_pip_$PID"
    New-Item -ItemType Directory -Force -Path $stageTmp | Out-Null

    $prevTmp = $env:TMP
    $prevTemp = $env:TEMP
    $prevPipCache = $env:PIP_CACHE_DIR
    $env:TMP = $stageTmp
    $env:TEMP = $stageTmp
    $env:PIP_CACHE_DIR = $stageTmp
    try {
        $torchOk = (-not $RepairExisting) -and ((Invoke-NativeQuiet -Exe $PyExe -Arguments @("-X", "utf8", "-u", "-B", $checkPy, "--mode", "torch")) -eq 0)
        $pypiSources = Get-RankedSources -PyExe $PyExe -MirrorProbePy $mirrorProbePy -TempDir $stageTmp -Mode "pypi" -NoWheel:$torchOk
        $torchCpuSources = if (-not $torchOk -and ($Device -ieq "cpu")) {
            Get-RankedSources -PyExe $PyExe -MirrorProbePy $mirrorProbePy -TempDir $stageTmp -Mode "pytorch-cpu"
        } else { @() }

        $nonTorchPath = Join-Path $stageTmp "_req_other.txt"
        $nonTorch = @(Get-Content -LiteralPath $ReqFile -Encoding UTF8 | ForEach-Object { $_.Trim() } | Where-Object { $_ -and (-not $_.StartsWith("#")) -and ($_ -notmatch "(?i)^torch($|[\s\[<>=!~;])") })
        if ($nonTorch.Count -gt 0) { [IO.File]::WriteAllLines($nonTorchPath, $nonTorch, $utf8Out) }

        # Strongly prefer lightweight CPU-only torch wheel (~160 MB) before falling back to generic PyPI wheel
        $downloadedWheel = $null; $wheelSrc = $null
        if ((-not $torchOk) -and (Test-Path -LiteralPath $curlExe)) {
            $wheelSearchOrder = @()
            if ($torchCpuSources.Count -gt 0) { $wheelSearchOrder += $torchCpuSources }
            $wheelSearchOrder += $pypiSources
            foreach ($src in $wheelSearchOrder) {
                $whl = Invoke-CurlTorchWheel -CurlExe $curlExe -PyExe $PyExe -MirrorProbePy $mirrorProbePy -Source $src -WheelDir $stageTmp
                if ($whl) { $downloadedWheel = $whl; $wheelSrc = $src; break }
            }
        }

        $order = $pypiSources
        foreach ($src in $order) {
            Write-Host "[SL_PROGRESS] 正在通过 $($src.Name) 零缓存安装依赖…"
            $pipArgs = @(
                "-X", "utf8", "-u", "-B", "-m", "pip", "install",
                "--isolated", "--no-cache-dir", "--disable-pip-version-check", "--no-input",
                "--prefer-binary", "--only-binary=:all:", "--no-warn-script-location",
                "--timeout", "30", "--retries", "2"
            )
            if ($RepairExisting) { $pipArgs += "--force-reinstall" }
            $pipArgs += $src.Extra
            if ($downloadedWheel -and (Test-Path -LiteralPath $downloadedWheel)) {
                $pipArgs += $downloadedWheel
                if ($nonTorch.Count -gt 0) { $pipArgs += @("-r", $nonTorchPath) }
            } else {
                if ($Device -ieq "cpu") {
                    $pipArgs += @("--extra-index-url", "https://download.pytorch.org/whl/cpu")
                }
                $pipArgs += @("-r", $ReqFile)
            }
            if ((Invoke-Native -Exe $PyExe -Arguments $pipArgs) -eq 0 -and (Test-PythonHasDeps -PyExe $PyExe)) {
                Write-DepsSentinel -PyExe $PyExe -ReqFile $ReqFile
                return $true
            }
        }
        return $false
    } finally {
        $env:TMP = $prevTmp
        $env:TEMP = $prevTemp
        if ($null -eq $prevPipCache) { Remove-Item Env:PIP_CACHE_DIR -ErrorAction SilentlyContinue } else { $env:PIP_CACHE_DIR = $prevPipCache }
        Remove-Item -LiteralPath $stageTmp -Recurse -Force -ErrorAction SilentlyContinue
    }
}

function Install-PortablePythonAndDeps {
    param([string]$BaseDir, [string]$ReqFile)
    $pyDir = Join-Path $BaseDir "py311"
    $pyExe = Join-Path $pyDir "python.exe"
    if (Test-EnvDepsReady -PyExe $pyExe -ReqFile $ReqFile) { return $pyExe }

    Write-Host "[SL_STAGE] INSTALLING_PYTHON"
    Write-Host "[SL_PROGRESS] 正在下载绿色便携版 Python 3.11.9 (~11 MB, SHA-256 校验)…"
    New-Item -ItemType Directory -Force -Path $BaseDir | Out-Null

    $urls = @(
        "https://mirrors.huaweicloud.com/python/3.11.9/python-3.11.9-embed-amd64.zip",
        "https://mirrors.aliyun.com/python-release/windows/python-3.11.9-embed-amd64.zip",
        "https://www.python.org/ftp/python/3.11.9/python-3.11.9-embed-amd64.zip"
    )
    $expectedPySha256 = "009d6bf7e3b2ddca3d784fa09f90fe54336d5b60f0e0f305c37f400bf83cfd3b"
    $tmpArchive = Join-Path $BaseDir "_staging_python_$PID.zip"
    $tmpExtract = Join-Path $BaseDir "_staging_py311_$PID"
    Remove-Item -LiteralPath $tmpArchive -Force -ErrorAction SilentlyContinue
    Remove-Item -LiteralPath $tmpExtract -Recurse -Force -ErrorAction SilentlyContinue

    try {
        $curlExe = Join-Path $env:SystemRoot "System32\curl.exe"
        $downloaded = $false
        foreach ($u in $urls) {
            $gotFile = $false
            if (Test-Path -LiteralPath $curlExe) {
                $rc = Invoke-Native -Exe $curlExe -Arguments @("-fsSL", "--ssl-no-revoke", "--retry", "1", "--connect-timeout", "10", "--speed-limit", "65536", "--speed-time", "10", "--max-time", "120", "-o", $tmpArchive, $u)
                if ($rc -eq 0 -and (Test-Path -LiteralPath $tmpArchive) -and ((Get-Item -LiteralPath $tmpArchive).Length -gt 8000000)) {
                    $gotFile = $true
                }
            }
            if (-not $gotFile) {
                try {
                    $ProgressPreference = 'SilentlyContinue'
                    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
                    Invoke-WebRequest -Uri $u -OutFile $tmpArchive -UseBasicParsing -TimeoutSec 90
                    if ((Test-Path -LiteralPath $tmpArchive) -and ((Get-Item -LiteralPath $tmpArchive).Length -gt 8000000)) { $gotFile = $true }
                } catch {}
            }
            if ($gotFile) {
                $actualSha = ""
                try { $actualSha = (Get-FileHash -Algorithm SHA256 -LiteralPath $tmpArchive).Hash.ToLowerInvariant() } catch {}
                if ($actualSha -eq $expectedPySha256) { $downloaded = $true; break }
            }
            Remove-Item -LiteralPath $tmpArchive -Force -ErrorAction SilentlyContinue
        }
        if (-not $downloaded) { return $null }

        New-Item -ItemType Directory -Force -Path $tmpExtract | Out-Null
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        [IO.Compression.ZipFile]::ExtractToDirectory($tmpArchive, $tmpExtract)
        Remove-Item -LiteralPath $tmpArchive -Force -ErrorAction SilentlyContinue

        [IO.File]::WriteAllLines((Join-Path $tmpExtract "python311._pth"), @("python311.zip", ".", "Lib\site-packages", "import site"), [Text.Encoding]::ASCII)
        New-Item -ItemType Directory -Force -Path (Join-Path $tmpExtract "Lib\site-packages") | Out-Null
        $stagedPyExe = Join-Path $tmpExtract "python.exe"
        if (-not (Test-Path -LiteralPath $stagedPyExe)) { return $null }

        Write-Host "[SL_PROGRESS] 正在初始化便携版 pip（SHA-256 校验）…"
        $bootScript = Join-Path $tmpExtract "_bootstrap_pip.py"
        @'
import hashlib, re, sys, urllib.parse, urllib.request, zipfile
from html.parser import HTMLParser
from pathlib import Path

UA = "SpireLens/1.2"
mirrors = [
    "https://mirrors.aliyun.com/pypi/simple/pip/",
    "https://mirrors.cloud.tencent.com/pypi/simple/pip/",
    "https://pypi.org/simple/pip/",
]
whl_path = Path(sys.argv[1])
site_pkgs = Path(sys.argv[2])
site_pkgs.mkdir(parents=True, exist_ok=True)

class P(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
    def handle_starttag(self, tag, attrs):
        if tag.lower() != "a": return
        d = {k.lower(): (v or "") for k, v in attrs}
        if "data-yanked" in d: return
        raw_url, _, frag = d.get("href", "").strip().partition("#")
        if not re.search(r"(?:^|/)pip-\d+(?:\.\d+)*-py3-none-any\.whl$", raw_url): return
        m_sha = re.search(r"(?:^|&)sha256=([0-9a-fA-F]{64})(?:&|$)", frag)
        if m_sha: self.links.append((raw_url, m_sha.group(1).lower()))

def ver_key(item):
    m = re.search(r"pip-(\d+(?:\.\d+)*)-py3-none-any\.whl$", item[0])
    return tuple(int(x) for x in m.group(1).split(".")) if m else ()

site_root = site_pkgs.resolve()
for base in mirrors:
    try:
        with urllib.request.urlopen(urllib.request.Request(base, headers={"User-Agent": UA}), timeout=15) as r:
            body = r.read().decode("utf-8", errors="replace")
        p = P(); p.feed(body)
        if not p.links: continue
        raw_url, exp_sha = max(p.links, key=ver_key)
        full_url = urllib.parse.urljoin(base, raw_url)
        with urllib.request.urlopen(urllib.request.Request(full_url, headers={"User-Agent": UA}), timeout=60) as wr:
            data = wr.read()
        if hashlib.sha256(data).hexdigest().lower() != exp_sha or len(data) <= 500_000:
            continue
        whl_path.write_bytes(data)
        with zipfile.ZipFile(whl_path, "r") as zf:
            for member in zf.namelist():
                dest = (site_root / member).resolve()
                if dest != site_root and not dest.is_relative_to(site_root):
                    raise ValueError(f"unsafe wheel path: {member!r}")
            zf.extractall(site_root)
        sys.exit(0)
    except Exception:
        whl_path.unlink(missing_ok=True)
sys.exit(1)
'@ | Set-Content -LiteralPath $bootScript -Encoding UTF8

        $pipWhl = Join-Path $tmpExtract "_pip.whl"
        $rcPip = Invoke-Native -Exe $stagedPyExe -Arguments @("-X", "utf8", "-u", "-B", $bootScript, $pipWhl, (Join-Path $tmpExtract "Lib\site-packages"))
        Remove-Item -LiteralPath $bootScript,$pipWhl -Force -ErrorAction SilentlyContinue
        if ($rcPip -ne 0 -or (-not (Test-PythonEnvHealthy -PyExe $stagedPyExe))) {
            return $null
        }

        # Install requirements INSIDE staging directory first; only commit to $pyDir after strict self-test passes!
        if (-not (Install-VenvRequirements -PyExe $stagedPyExe -ReqFile $ReqFile)) {
            return $null
        }
        if (-not (Test-PythonHasDeps -PyExe $stagedPyExe)) {
            return $null
        }

        if (Test-Path -LiteralPath $pyDir) { Remove-Item -LiteralPath $pyDir -Recurse -Force -ErrorAction SilentlyContinue }
        if (Test-Path -LiteralPath $pyDir) { return $null }
        Move-Item -LiteralPath $tmpExtract -Destination $pyDir -Force
        return $(if (Test-Path -LiteralPath $pyExe) { $pyExe } else { $null })
    } finally {
        Remove-Item -LiteralPath $tmpArchive -Force -ErrorAction SilentlyContinue
        if (Test-Path -LiteralPath $tmpExtract) {
            Remove-Item -LiteralPath $tmpExtract -Recurse -Force -ErrorAction SilentlyContinue
        }
    }
}

function Resolve-ServerPython {
    param([string]$Explicit)

    # 1. Read-only discovery across explicit, mod-local, managed, legacy, and existing ready PC Pythons
    $found = Find-ExistingReadyPython -Explicit $Explicit
    if ($null -ne $found) {
        if ($found.Source -eq "bad_explicit") {
            Write-Host "[SL_STAGE] BAD_EXPLICIT_PYTHON"
            Write-Host "[SpireLens] Configured PythonPath failed strict 64-bit/torch>=2.2/numpy self-test: $($found.Path)"
            exit 2
        }
        Write-Host "[SpireLens] Reusing verified Python ($($found.Source)): $($found.Summary)"
        return $found.Path
    }

    # 2. Strict pre-flight gates before touching disk or downloading a single byte
    if (-not (Test-PreBootstrapGates -TargetRoot $runtimeRoot -MinFreeMB 1536)) {
        exit 2
    }

    $lockStream = Enter-BootstrapLock -LockRoot $runtimeRoot -TimeoutSec 180
    try {
        # Re-check inside lock in case another process just finished bootstrapping
        $recheck = Find-ExistingReadyPython -Explicit $Explicit
        if ($null -ne $recheck -and $recheck.Source -ne "bad_explicit") {
            return $recheck.Path
        }

        # Clean up any broken managed runtime directories before fresh isolated install
        $managedPyDir = Join-Path $runtimeRoot "py311"
        $managedVenvDir = Join-Path $runtimeRoot "venv"
        $managedVenvPy = Join-Path $managedVenvDir "Scripts\python.exe"

        if ($env:SPIRELENS_FORCE_PORTABLE_PYTHON -ne "1") {
            $basePy = Find-BasePython
            if ($basePy) {
                if (Test-Path -LiteralPath $managedVenvDir) {
                    Remove-Item -LiteralPath $managedVenvDir -Recurse -Force -ErrorAction SilentlyContinue
                }
                Write-Host "[SL_STAGE] CREATING_VENV"
                Write-Host "[SL_PROGRESS] 正在创建隔离虚拟环境 ($managedVenvDir)…"
                $venvArgs = @()
                if ($basePy.Count -gt 1) { $venvArgs += $basePy[1..($basePy.Count - 1)] }
                $venvArgs += @("-X", "utf8", "-u", "-B", "-m", "venv", $managedVenvDir)
                if ((Invoke-Native -Exe $basePy[0] -Arguments $venvArgs) -eq 0 -and (Test-PythonEnvHealthy -PyExe $managedVenvPy -RequireWheelRange)) {
                    if (Install-VenvRequirements -PyExe $managedVenvPy -ReqFile $reqTxt) {
                        return $managedVenvPy
                    }
                }
                # Clean rollback on failure: never leave broken venv behind
                Remove-Item -LiteralPath $managedVenvDir -Recurse -Force -ErrorAction SilentlyContinue
            }
        }

        $pPy = Install-PortablePythonAndDeps -BaseDir $runtimeRoot -ReqFile $reqTxt
        if (-not $pPy) {
            if (Test-Path -LiteralPath $managedPyDir) {
                Remove-Item -LiteralPath $managedPyDir -Recurse -Force -ErrorAction SilentlyContinue
            }
            Write-Host "[SL_STAGE] INSTALL_FAILED"
            exit 1
        }
        return $pPy
    } finally {
        Exit-BootstrapLock -LockStream $lockStream
    }
}

$pyExe = Resolve-ServerPython -Explicit $PythonExe
if ($BootstrapOnly) {
    Write-Host "[SL_STAGE] READY"
    Write-Host "[SpireLens] Runtime ready: $pyExe"
    exit 0
}

Write-Host "[SL_STAGE] STARTING_SERVER"
Write-Host "[SL_PROGRESS] 正在加载独立权重 $([IO.Path]::GetFileName($RadarWeights))…"

$pyArgs = @(
    "-X", "utf8", "-u", "-B", $serverPy,
    "--host", $HostAddr,
    "--port", "$Port",
    "--vocab-dir", $VocabDir,
    "--radar-weights", $RadarWeights,
    "--device", $Device,
    "--threads", "$Threads"
)
if (-not [string]::IsNullOrWhiteSpace($PolicyWeights)) {
    $pyArgs += @("--policy-weights", $PolicyWeights)
}
if ($ParentPid -gt 0) {
    $pyArgs += @("--parent-pid", "$ParentPid")
}

$rc = Invoke-Native -Exe $pyExe -Arguments $pyArgs
exit $rc
