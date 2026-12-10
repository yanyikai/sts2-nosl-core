<#
SpireLens Installer & Lossless Updater (Slay the Spire 2 v0.114.0)

Supports both:
  1. Interactive wizard (presents explicit [更新已有版本] / [全新安装] menu)
  2. Non-interactive CLI automation (-Mode Update / -Mode Install -NonInteractive)
Works seamlessly both from an unpacked release bundle (.\SpireLens\) and from the
source repository after building (..\dist\SpireLens\).
#>
param(
    [ValidateSet("Auto", "Install", "Update")]
    [string]$Mode = "Auto",
    [string]$GameDir = "",
    [string]$DataDir = "",
    [string]$PayloadDir = "",
    [string]$PythonPath = "",
    [switch]$NonInteractive,
    [switch]$CheckOnly
)

$ErrorActionPreference = "Stop"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path

if (-not [string]::IsNullOrWhiteSpace($PayloadDir)) {
    $srcModDir = $PayloadDir
} elseif (Test-Path -LiteralPath (Join-Path $scriptDir "SpireLens\SpireLens.dll")) {
    $srcModDir = Join-Path $scriptDir "SpireLens"
} elseif (Test-Path -LiteralPath (Join-Path (Split-Path -Parent $scriptDir) "dist\SpireLens\SpireLens.dll")) {
    $srcModDir = Join-Path (Split-Path -Parent $scriptDir) "dist\SpireLens"
} else {
    Write-Host "[错误] 未找到已构建的 SpireLens 载荷目录（SpireLens\SpireLens.dll 或 dist\SpireLens\SpireLens.dll）。请先完整解压压缩包或先运行 build_mod.ps1！" -ForegroundColor Red
    exit 1
}

$srcStartPs1 = Join-Path $srcModDir "server\start_server.ps1"
$newVersion = "4.6.0"
$srcManifestPath = Join-Path $srcModDir "SpireLens.json"
if (Test-Path -LiteralPath $srcManifestPath) {
    try {
        $srcManifest = Get-Content -LiteralPath $srcManifestPath -Raw -Encoding UTF8 | ConvertFrom-Json
        if (-not [string]::IsNullOrWhiteSpace($srcManifest.version)) {
            $newVersion = [string]$srcManifest.version
        }
    } catch {}
}

function Find-Sts2GameDir {
    $candidates = New-Object System.Collections.Generic.List[string]
    $steamRoots = New-Object System.Collections.Generic.List[string]

    foreach ($regPath in @(
        "HKCU:\Software\Valve\Steam",
        "HKLM:\SOFTWARE\WOW6432Node\Valve\Steam",
        "HKLM:\SOFTWARE\Valve\Steam"
    )) {
        try {
            $props = Get-ItemProperty -Path $regPath -ErrorAction SilentlyContinue
            foreach ($propName in @("SteamPath", "InstallPath")) {
                $val = $props.$propName
                if (-not [string]::IsNullOrWhiteSpace($val)) {
                    $norm = $val.Replace('/', '\')
                    if (-not $steamRoots.Contains($norm)) { $steamRoots.Add($norm) }
                }
            }
        } catch {}
    }

    foreach ($fallback in @("C:\Program Files (x86)\Steam", "C:\Program Files\Steam", "D:\Steam", "D:\SteamLibrary", "E:\Steam", "E:\SteamLibrary", "F:\SteamLibrary")) {
        if (-not $steamRoots.Contains($fallback)) { $steamRoots.Add($fallback) }
    }

    foreach ($sr in $steamRoots) {
        if (-not (Test-Path -LiteralPath $sr)) { continue }
        $candidates.Add((Join-Path $sr "steamapps\common\Slay the Spire 2"))
        $vdf = Join-Path $sr "steamapps\libraryfolders.vdf"
        if (Test-Path -LiteralPath $vdf) {
            try {
                $txt = Get-Content -LiteralPath $vdf -Raw -Encoding UTF8
                foreach ($m in [regex]::Matches($txt, '"path"\s+"([^"]+)"')) {
                    $libPath = $m.Groups[1].Value.Replace('\\', '\')
                    $candidates.Add((Join-Path $libPath "steamapps\common\Slay the Spire 2"))
                }
            } catch {}
        }
    }

    $seen = New-Object 'System.Collections.Generic.HashSet[string]' ([StringComparer]::OrdinalIgnoreCase)
    foreach ($c in $candidates) {
        if ([string]::IsNullOrWhiteSpace($c) -or (-not $seen.Add($c))) { continue }
        if ((Test-Path -LiteralPath (Join-Path $c "SlayTheSpire2.exe")) -or (Test-Path -LiteralPath (Join-Path $c "release_info.json"))) {
            return $c
        }
    }
    return $null
}

function Invoke-ReadOnlyEnvProbe {
    param([string]$StartScript, [string]$TargetDataDir, [string]$PreferredPython = "")
    $map = @{
        PLATFORM_OK = "False"
        VCREDIST_OK = "False"
        FREE_MB = "-1"
        RUNTIME_ROOT = (Join-Path $TargetDataDir "runtime")
        READY_SOURCE = "none"
        READY_PYTHON = ""
        READY_SUMMARY = ""
        BASE_PYTHON = ""
    }
    if (-not (Test-Path -LiteralPath $StartScript)) { return $map }
    $psExe = Join-Path $env:SystemRoot "System32\WindowsPowerShell\v1.0\powershell.exe"
    if (-not (Test-Path -LiteralPath $psExe)) { $psExe = "powershell.exe" }
    $prev = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        $probeArgs = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", $StartScript, "-ProbeOnly", "-DataDir", $TargetDataDir)
        if (-not [string]::IsNullOrWhiteSpace($PreferredPython)) {
            $probeArgs += @("-PythonExe", $PreferredPython)
        }
        $lines = & $psExe @probeArgs 2>$null
        foreach ($ln in $lines) {
            $s = ($ln + "").Trim()
            if ($s -match '^SL_PROBE_([A-Z0-9_]+)=(.*)$') {
                $map[$matches[1]] = $matches[2].Trim()
            }
        }
    } catch {} finally {
        $ErrorActionPreference = $prev
    }
    return $map
}

function Get-InstalledSpireLensInfo {
    param([string]$ModTargetDir, [string]$UserConfigPath)
    $info = @{
        ModExists        = (Test-Path -LiteralPath $ModTargetDir)
        Version          = ""
        LegacyModConfig  = (Join-Path $ModTargetDir "SpireLens.config.json")
        HasLegacyConfig  = $false
        HasUserConfig    = (Test-Path -LiteralPath $UserConfigPath)
        LegacyWeights    = @()
    }
    if ($info.ModExists) {
        $info.HasLegacyConfig = (Test-Path -LiteralPath $info.LegacyModConfig)
        $mfPath = Join-Path $ModTargetDir "SpireLens.json"
        if (Test-Path -LiteralPath $mfPath) {
            try {
                $mf = Get-Content -LiteralPath $mfPath -Raw -Encoding UTF8 | ConvertFrom-Json
                if (-not [string]::IsNullOrWhiteSpace($mf.version)) {
                    $info.Version = [string]$mf.version
                }
            } catch {}
        }
        $dllOld = Join-Path $ModTargetDir "SpireLens.dll"
        if ([string]::IsNullOrWhiteSpace($info.Version) -and (Test-Path -LiteralPath $dllOld)) {
            try {
                $fv = [Diagnostics.FileVersionInfo]::GetVersionInfo($dllOld).FileVersion
                if (-not [string]::IsNullOrWhiteSpace($fv)) {
                    $info.Version = ($fv -replace '\.0$', '')
                }
            } catch {}
        }
        if ([string]::IsNullOrWhiteSpace($info.Version)) {
            $info.Version = "旧版本(未知版本号)"
        }
        $modelsOld = Join-Path $ModTargetDir "models"
        if (Test-Path -LiteralPath $modelsOld) {
            $info.LegacyWeights = @(
                Get-ChildItem -LiteralPath $modelsOld -File -Force -ErrorAction SilentlyContinue |
                    Where-Object {
                        $_.Name -ieq "RadarNet_v11_best.pt" -or
                        $_.Name -ieq "RadarNet_v12_best.pt" -or
                        $_.Name -like "RadarNet_v20_*.pt" -or
                        $_.Name -like "ArrivalHPHead_v20_*.pt"
                    } |
                    ForEach-Object { $_.Name }
            )
        }
    }
    return $info
}

function Stop-OrphanSpireLensServer {
    param([string]$ModTargetDir)
    if ([string]::IsNullOrWhiteSpace($ModTargetDir)) { return 0 }
    $stoppedIds = New-Object System.Collections.Generic.List[int]
    try {
        $normTarget = [IO.Path]::GetFullPath($ModTargetDir).TrimEnd('\')
        $procs = Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='pythonw.exe' OR Name='powershell.exe' OR Name='pwsh.exe'" -ErrorAction SilentlyContinue
        foreach ($p in $procs) {
            if ([int]$p.ProcessId -eq [int]$PID) { continue }
            $cmd = [string]$p.CommandLine
            if ([string]::IsNullOrWhiteSpace($cmd)) { continue }
            $isMatch = ($cmd -match 'spirelens_server\.py' -or $cmd -match 'start_server\.ps1') `
                -and ($cmd.IndexOf($normTarget, [StringComparison]::OrdinalIgnoreCase) -ge 0)
            if ($isMatch) {
                Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue
                $stoppedIds.Add([int]$p.ProcessId)
            }
        }
        foreach ($pidWait in $stoppedIds) {
            Wait-Process -Id $pidWait -Timeout 5 -ErrorAction SilentlyContinue
        }
    } catch {}
    return $stoppedIds.Count
}

function New-DefaultConfigMap {
    param([string]$PyPath = "", [bool]$AllowAuto = $true, [string]$Language = "auto")
    return [ordered]@{
        ServerHost                = "127.0.0.1"
        ServerPort                = 47820
        AutoManageServer          = $true
        AllowAutoBootstrap        = $AllowAuto
        PythonPath                = $PyPath
        RadarWeights              = ""
        PolicyWeights             = ""
        AutoDiscoverAdvisorPolicy = $true
        Device                    = "cpu"
        CpuThreads                = 4
        StartVisible              = $true
        StartExpanded             = $false
        MinimalMode               = $false
        EnableInWorldOverlays     = $false
        ShowHighlights            = $false
        HotkeySchemaVersion       = 3
        ToggleExpandKey           = "F3"
        ToggleKey                 = "F1"
        ToggleMinimalKey          = "Backslash"
        CycleTabKey               = "BracketLeft"
        ToggleHighlightKey        = "F5"
        ScreenshotKey             = "BracketRight"
        HudScale                  = 1.0
        HudX                      = 24.0
        HudY                      = 68.0
        Language                  = $Language
        ScanIntervalMs            = 120
    }
}

function Merge-And-MigrateConfig {
    param(
        [string]$UserConfigPath,
        [string]$LegacyModConfigPath,
        [bool]$IsUpdate,
        [string]$ExplicitPythonPath = "",
        [switch]$ForceClearPythonPath,
        [Nullable[bool]]$ExplicitAllowAuto = $null,
        [string]$OldVersionTag = "prev"
    )
    $cfgObj = New-DefaultConfigMap -PyPath "" -AllowAuto $true -Language "auto"
    $loadedSources = New-Object System.Collections.Generic.List[string]
    $rawSchemaVer = 0

    # Layer 1: Rescue legacy in-folder mods\SpireLens\SpireLens.config.json (v1.x / v2.x) first
    if (-not [string]::IsNullOrWhiteSpace($LegacyModConfigPath) -and (Test-Path -LiteralPath $LegacyModConfigPath)) {
        try {
            $leg = Get-Content -LiteralPath $LegacyModConfigPath -Raw -Encoding UTF8 | ConvertFrom-Json
            foreach ($prop in $leg.PSObject.Properties) {
                if ($null -ne $prop.Value -and ($prop.Value -isnot [string] -or -not [string]::IsNullOrWhiteSpace($prop.Value) -or $prop.Name -in @("PythonPath", "RadarWeights", "PolicyWeights"))) {
                    $cfgObj[$prop.Name] = $prop.Value
                }
            }
            if ($leg.PSObject.Properties.Name -contains "HotkeySchemaVersion") {
                $rawSchemaVer = [Math]::Max($rawSchemaVer, [int]$leg.HotkeySchemaVersion)
            }
            $loadedSources.Add("mods\SpireLens\SpireLens.config.json")
        } catch {}
    }

    # Layer 2: Modern %LOCALAPPDATA%\SpireLens\SpireLens.config.json takes precedence over legacy in-folder config
    if (Test-Path -LiteralPath $UserConfigPath) {
        try {
            $usr = Get-Content -LiteralPath $UserConfigPath -Raw -Encoding UTF8 | ConvertFrom-Json
            foreach ($prop in $usr.PSObject.Properties) {
                # Keep rescued non-empty PythonPath/PolicyWeights if user config had empty string
                if ($prop.Name -in @("PythonPath", "PolicyWeights") -and [string]::IsNullOrWhiteSpace([string]$prop.Value) -and (-not [string]::IsNullOrWhiteSpace([string]$cfgObj[$prop.Name]))) {
                    continue
                }
                $cfgObj[$prop.Name] = $prop.Value
            }
            if ($usr.PSObject.Properties.Name -contains "HotkeySchemaVersion") {
                $rawSchemaVer = [int]$usr.HotkeySchemaVersion
            } else {
                $rawSchemaVer = 0
            }
            $loadedSources.Add($UserConfigPath)
        } catch {}
    }

    # Migrate legacy v1/v2 conflict hotkeys (F6-F11 / F2 / F4 / Alt+F2 / v2 F1 CycleTab) to v3 while preserving custom user bindings!
    $migratedHotkeys = $false
    if ($rawSchemaVer -lt 3) {
        if ($cfgObj["ToggleKey"] -in @("F8", "F2", "F11")) { $cfgObj["ToggleKey"] = "F1"; $migratedHotkeys = $true }
        if ($cfgObj["ToggleExpandKey"] -in @("F6", "F11")) { $cfgObj["ToggleExpandKey"] = "F3"; $migratedHotkeys = $true }
        if ($cfgObj["ToggleHighlightKey"] -in @("F9", "F4", "F11")) { $cfgObj["ToggleHighlightKey"] = "F5"; $migratedHotkeys = $true }
        if ($cfgObj["CycleTabKey"] -in @("F7", "F1", "F11")) { $cfgObj["CycleTabKey"] = "BracketLeft"; $migratedHotkeys = $true }
        if ($cfgObj["ScreenshotKey"] -in @("F10", "Alt+F2", "F2", "F11")) { $cfgObj["ScreenshotKey"] = "BracketRight"; $migratedHotkeys = $true }
        $cfgObj["HotkeySchemaVersion"] = 3
    }

    # Self-collision guard (even if HotkeySchemaVersion was already >= 3): ensure no two SpireLens actions share one hotkey!
    $seenHotkeys = New-Object 'System.Collections.Generic.HashSet[string]' ([StringComparer]::OrdinalIgnoreCase)
    $slotDefaults = [ordered]@{
        ToggleKey          = "F1"
        ToggleExpandKey    = "F3"
        ToggleMinimalKey   = "Backslash"
        ToggleHighlightKey = "F5"
        CycleTabKey        = "BracketLeft"
        ScreenshotKey      = "BracketRight"
    }
    foreach ($slotName in $slotDefaults.Keys) {
        $val = ([string]$cfgObj[$slotName]).Trim()
        if ([string]::IsNullOrWhiteSpace($val) -or $val -ieq "None") { continue }
        if (-not $seenHotkeys.Add($val)) {
            $defKey = $slotDefaults[$slotName]
            $replacement = if (-not $seenHotkeys.Contains($defKey)) { $defKey } else { "None" }
            $cfgObj[$slotName] = $replacement
            if ($replacement -ine "None") { [void]$seenHotkeys.Add($replacement) }
            $migratedHotkeys = $true
        }
    }

    # Clear deprecated v11/v12/v20 RadarWeights overrides if an old config hardcoded them
    $rw = [string]$cfgObj["RadarWeights"]
    if (-not [string]::IsNullOrWhiteSpace($rw) -and ($rw -match 'RadarNet_v1[12]|RadarNet_v20')) {
        $cfgObj["RadarWeights"] = ""
    }

    # Apply explicit overrides (in fresh Install mode, or when -PythonPath was explicitly passed)
    if (-not $IsUpdate) {
        $cfgObj["PythonPath"] = $ExplicitPythonPath
        if ($null -ne $ExplicitAllowAuto) {
            $cfgObj["AllowAutoBootstrap"] = [bool]$ExplicitAllowAuto
        }
    } else {
        if ($ForceClearPythonPath) {
            $cfgObj["PythonPath"] = ""
        } elseif (-not [string]::IsNullOrWhiteSpace($ExplicitPythonPath)) {
            $cfgObj["PythonPath"] = $ExplicitPythonPath
        }
        if ($null -ne $ExplicitAllowAuto) {
            $cfgObj["AllowAutoBootstrap"] = [bool]$ExplicitAllowAuto
        }
    }

    if ([string]::IsNullOrWhiteSpace([string]$cfgObj["Language"])) {
        $cfgObj["Language"] = "auto"
    }

    $parent = Split-Path -Parent $UserConfigPath
    if (-not (Test-Path -LiteralPath $parent)) {
        New-Item -ItemType Directory -Force -Path $parent | Out-Null
    }
    if ($IsUpdate -and ($loadedSources.Count -gt 0)) {
        $safeTag = ($OldVersionTag -replace '[^0-9A-Za-z._-]', '_')
        $bakPath = Join-Path $parent "SpireLens.config.$safeTag.bak.json"
        try {
            if (Test-Path -LiteralPath $UserConfigPath) {
                Copy-Item -LiteralPath $UserConfigPath -Destination $bakPath -Force
            } elseif (Test-Path -LiteralPath $LegacyModConfigPath) {
                Copy-Item -LiteralPath $LegacyModConfigPath -Destination $bakPath -Force
            }
        } catch {}
    }

    $json = $cfgObj | ConvertTo-Json -Depth 4
    [IO.File]::WriteAllText($UserConfigPath, $json, (New-Object System.Text.UTF8Encoding($false)))
    return @{
        Config          = $cfgObj
        Sources         = @($loadedSources)
        MigratedHotkeys = $migratedHotkeys
    }
}

$resolvedDataDir = if (-not [string]::IsNullOrWhiteSpace($DataDir)) {
    $DataDir
} elseif (-not [string]::IsNullOrWhiteSpace($env:SPIRELENS_HOME)) {
    $env:SPIRELENS_HOME
} else {
    Join-Path $env:LOCALAPPDATA "SpireLens"
}
$configPath = Join-Path $resolvedDataDir "SpireLens.config.json"

$resolvedGameDir = if (-not [string]::IsNullOrWhiteSpace($GameDir)) { $GameDir } else { Find-Sts2GameDir }
$probe = Invoke-ReadOnlyEnvProbe -StartScript $srcStartPs1 -TargetDataDir $resolvedDataDir -PreferredPython $PythonPath

if ($CheckOnly) {
    $chkModDir = if ($resolvedGameDir) { Join-Path $resolvedGameDir "mods\SpireLens" } else { "" }
    $oldChk = if ($chkModDir) { Get-InstalledSpireLensInfo -ModTargetDir $chkModDir -UserConfigPath $configPath } else { @{ ModExists = $false; Version = "" } }
    Write-Host "DETECTED_GAME_DIR=$resolvedGameDir"
    Write-Host "EXISTING_MOD=$($oldChk.ModExists)"
    Write-Host "EXISTING_VERSION=$($oldChk.Version)"
    Write-Host "PLATFORM_OK=$($probe.PLATFORM_OK)"
    Write-Host "VCREDIST_OK=$($probe.VCREDIST_OK)"
    Write-Host "FREE_MB=$($probe.FREE_MB)"
    Write-Host "READY_SOURCE=$($probe.READY_SOURCE)"
    Write-Host "READY_PYTHON=$($probe.READY_PYTHON)"
    Write-Host "READY_SUMMARY=$($probe.READY_SUMMARY)"
    exit $(if ($resolvedGameDir) { 0 } else { 2 })
}

Write-Host "==============================================================" -ForegroundColor Cyan
Write-Host "  SpireLens v$newVersion 安装与更新向导（杀戮尖塔 2 v0.114.0）" -ForegroundColor Cyan
Write-Host "  支持全新安装 & 旧版本无损升级 · 全 6 职业 · 严格零污染" -ForegroundColor Cyan
Write-Host "==============================================================" -ForegroundColor Cyan
Write-Host ""

# Step 1: Resolve game directory
if ($resolvedGameDir) {
    Write-Host "[1/4 游戏目录] 已检测到：$resolvedGameDir" -ForegroundColor Green
    if (-not $NonInteractive -and [string]::IsNullOrWhiteSpace($GameDir)) {
        $ans = Read-Host "直接回车确认此目录，或输入自定义《杀戮尖塔 2》根目录路径"
        if (-not [string]::IsNullOrWhiteSpace($ans)) {
            $resolvedGameDir = $ans.Trim().Trim('"')
        }
    }
} else {
    if ($NonInteractive) {
        Write-Host "[错误] 未自动检测到游戏目录，非交互模式下请传入 -GameDir 参数！" -ForegroundColor Red
        exit 1
    }
    Write-Host "[1/4 游戏目录] 未自动检测到《杀戮尖塔 2》安装路径。" -ForegroundColor Yellow
    Write-Host "请在 Steam 右键游戏 -> 管理 -> 浏览本地文件，复制该路径粘贴到下方："
    $resolvedGameDir = (Read-Host "游戏根目录路径").Trim().Trim('"')
}

if ([string]::IsNullOrWhiteSpace($resolvedGameDir) -or (-not (Test-Path -LiteralPath $resolvedGameDir))) {
    Write-Host "[错误] 游戏目录不存在：$resolvedGameDir" -ForegroundColor Red
    exit 1
}

$relFile = Join-Path $resolvedGameDir "release_info.json"
if (Test-Path -LiteralPath $relFile) {
    try {
        $rel = Get-Content -LiteralPath $relFile -Raw -Encoding UTF8 | ConvertFrom-Json
        if ($rel.version) {
            if ($rel.version -match '^v?0\.114\.0$') {
                Write-Host "  游戏版本核验通过：$($rel.version)" -ForegroundColor Green
            } else {
                Write-Host "  [警告] 当前游戏版本为 $($rel.version)，本 Mod 针对 v0.114.0 构建，可能存在差异！" -ForegroundColor Yellow
            }
        }
    } catch {}
}

if (Test-Path -LiteralPath (Join-Path $resolvedGameDir "SlayTheSpire2.exe")) {
    $stsRunning = Get-Process -Name "SlayTheSpire2" -ErrorAction SilentlyContinue
    if ($stsRunning) {
        Write-Host "[提示] 检测到《杀戮尖塔 2》正在运行，请先关闭游戏后再执行安装或更新！" -ForegroundColor Yellow
        exit 1
    }
}

$modsRoot = Join-Path $resolvedGameDir "mods"
$dstDir = Join-Path $modsRoot "SpireLens"
$existingInfo = Get-InstalledSpireLensInfo -ModTargetDir $dstDir -UserConfigPath $configPath
$hasExisting = ($existingInfo.ModExists -or $existingInfo.HasUserConfig)

# Step 2: Explicit Install vs Update mode selection
Write-Host ""
$effectiveMode = $Mode
if ($effectiveMode -eq "Auto") {
    if ($NonInteractive) {
        $effectiveMode = if ($hasExisting) { "Update" } else { "Install" }
    } elseif ($existingInfo.ModExists) {
        Write-Host "[2/4 选择操作模式] 检测到已安装旧版：SpireLens v$($existingInfo.Version)" -ForegroundColor Yellow
        Write-Host "  [1] 更新已有版本（默认推荐：保留已配好的 Python 环境、面板缩放/位置与个人设置，自动升级旧冲突热键并清理旧权重）" -ForegroundColor Green
        Write-Host "  [2] 全新安装（重新体检并选择 Python 环境，重置安装选项）"
        $mAns = (Read-Host "请输入 1 或 2（直接回车默认选 1 更新）").Trim()
        $effectiveMode = if ($mAns -eq "2") { "Install" } else { "Update" }
    } else {
        $cfgHint = if ($existingInfo.HasUserConfig) { "（检测到本机已有历史 SpireLens 配置文件）" } else { "" }
        Write-Host "[2/4 选择操作模式] $cfgHint" -ForegroundColor Cyan
        Write-Host "  [1] 全新安装（默认：执行只读环境体检并配置 SpireLens）" -ForegroundColor Green
        Write-Host "  [2] 更新已有版本（复用本机既有 %LOCALAPPDATA%\SpireLens 配置与运行环境，不重复下载）"
        $mAns = (Read-Host "请输入 1 或 2（直接回车默认选 1 全新安装）").Trim()
        $effectiveMode = if ($mAns -eq "2") { "Update" } else { "Install" }
    }
} else {
    $modeZh = if ($effectiveMode -eq "Update") { "更新已有版本 (Update)" } else { "全新安装 (Install)" }
    $verNote = if ($existingInfo.ModExists) { "（检测到已安装 v$($existingInfo.Version) -> v$newVersion）" } else { "（目标版本 v$newVersion）" }
    Write-Host "[2/4 操作模式] $modeZh $verNote" -ForegroundColor Cyan
}

$isUpdate = ($effectiveMode -eq "Update")
$chosenPython = $PythonPath
$explicitAllowAuto = $null
$runBootstrapNow = $false

# Step 3: Environment check (Update reuses existing healthy Python/runtime without re-prompting!)
Write-Host ""
if ($isUpdate) {
    Write-Host "[3/4 旧版配置迁移与运行环境复核]" -ForegroundColor Cyan
    $stoppedCnt = Stop-OrphanSpireLensServer -ModTargetDir $dstDir
    if ($stoppedCnt -gt 0) {
        Write-Host "  • 已自动停止 $stoppedCnt 个旧版残留后台推理进程，释放文件占用。" -ForegroundColor Yellow
    }
    $mergeRes = Merge-And-MigrateConfig `
        -UserConfigPath $configPath `
        -LegacyModConfigPath $existingInfo.LegacyModConfig `
        -IsUpdate $true `
        -ExplicitPythonPath $PythonPath `
        -ExplicitAllowAuto $null `
        -OldVersionTag $(if ($existingInfo.Version) { "v$($existingInfo.Version)" } else { "prev" })

    $origSources = @($mergeRes.Sources)
    $wasHotkeysMigrated = [bool]$mergeRes.MigratedHotkeys
    $savedPy = [string]$mergeRes.Config["PythonPath"]
    $updProbe = Invoke-ReadOnlyEnvProbe -StartScript $srcStartPs1 -TargetDataDir $resolvedDataDir -PreferredPython $savedPy
    if ((-not [string]::IsNullOrWhiteSpace($savedPy)) -and [string]::IsNullOrWhiteSpace($updProbe.READY_PYTHON) -and [string]::IsNullOrWhiteSpace($PythonPath)) {
        Write-Host "  • 旧版记录的 PythonPath 已失效或未就绪（$savedPy），已自动清空并回退至自动探测环境。" -ForegroundColor Yellow
        $mergeRes = Merge-And-MigrateConfig `
            -UserConfigPath $configPath `
            -LegacyModConfigPath "" `
            -IsUpdate $true `
            -ForceClearPythonPath `
            -ExplicitAllowAuto $null `
            -OldVersionTag "stale_py"
        $savedPy = ""
        $updProbe = Invoke-ReadOnlyEnvProbe -StartScript $srcStartPs1 -TargetDataDir $resolvedDataDir -PreferredPython ""
    }
    if ($origSources.Count -gt 0) {
        Write-Host "  • 已无损继承个人配置（HudScale=$($mergeRes.Config['HudScale'])，Language=$($mergeRes.Config['Language'])）并生成备份。" -ForegroundColor Green
    } else {
        Write-Host "  • 未找到旧配置文件，已按 v$newVersion 默认无冲突配置初始化。" -ForegroundColor Gray
    }
    if ($wasHotkeysMigrated -or $mergeRes.MigratedHotkeys) {
        Write-Host "  • 已将旧版冲突快捷键自动升级为 v3 无冲突键位（F1 / \ / F3 / [ / ]）。" -ForegroundColor Green
    }
    if ($existingInfo.LegacyWeights.Count -gt 0) {
        Write-Host "  • 准备清理旧版废弃模型权重：$($existingInfo.LegacyWeights -join ', ')" -ForegroundColor Yellow
    }

    if (-not [string]::IsNullOrWhiteSpace($updProbe.READY_PYTHON)) {
        Write-Host "  • 运行环境复核通过（零重复下载）：$($updProbe.READY_PYTHON)" -ForegroundColor Green
    } elseif (-not $NonInteractive) {
        Write-Host "  • [提示] 当前未检测到就绪的 PyTorch 运行环境（旧 Python 可能已移动或尚未初始化）。" -ForegroundColor Yellow
        if ($updProbe.PLATFORM_OK -eq "True" -and $updProbe.VCREDIST_OK -eq "True") {
            $fixAns = (Read-Host "是否现在自动修复/配置隔离运行环境到 $($updProbe.RUNTIME_ROOT)？[Y/n]（默认 Y）").Trim().ToLowerInvariant()
            if ([string]::IsNullOrWhiteSpace($fixAns) -or $fixAns -notin @("n", "no")) {
                $runBootstrapNow = $true
                $null = Merge-And-MigrateConfig -UserConfigPath $configPath -LegacyModConfigPath "" -IsUpdate $true -ForceClearPythonPath -ExplicitAllowAuto $true -OldVersionTag "repair"
            }
        }
    }
} else {
    Write-Host "[3/4 严格环境体检（纯只读检查，绝不私自改动系统环境）]" -ForegroundColor Cyan
    Write-Host ("  • 64 位 x64 系统   : " + $(if ($probe.PLATFORM_OK -eq "True") { "通过" } else { "不兼容（仅支持 64 位 x64）" }))
    Write-Host ("  • VC++ x64 运行库  : " + $(if ($probe.VCREDIST_OK -eq "True") { "已安装" } else { "未检测到 vcruntime140.dll（PyTorch 运行必需）" }))
    $freeMbInt = 0; [void][int]::TryParse($probe.FREE_MB, [ref]$freeMbInt)
    if ($freeMbInt -ge 0) {
        Write-Host ("  • 目标盘可用空间   : {0:N0} MB（隔离目录：{1}）" -f $freeMbInt, $probe.RUNTIME_ROOT)
    }

    $allowAuto = $true
    if (-not [string]::IsNullOrWhiteSpace($probe.READY_PYTHON)) {
        if ($NonInteractive) {
            $chosenPython = if (-not [string]::IsNullOrWhiteSpace($PythonPath)) { $PythonPath } else { $probe.READY_PYTHON }
            $allowAuto = $false
        } else {
            Write-Host ""
            Write-Host "  [极佳] 已检测到通过严格自检的现成 64 位 Python（可直接复用，零下载、零额外占用！）：" -ForegroundColor Green
            Write-Host "    路径：$($probe.READY_PYTHON)" -ForegroundColor Green
            Write-Host "    详情：$($probe.READY_SUMMARY)" -ForegroundColor Gray
            $reuseAns = Read-Host "直接复用此现成 Python 并禁止自动下载？[Y/n]（默认 Y）"
            if ([string]::IsNullOrWhiteSpace($reuseAns) -or $reuseAns.Trim().ToLowerInvariant() -notin @("n", "no")) {
                $chosenPython = $probe.READY_PYTHON
                $allowAuto = $false
            } else {
                $allowAuto = $true
            }
        }
    } elseif (-not $NonInteractive) {
        Write-Host ""
        Write-Host "  未检测到已安装 PyTorch (>=2.2) + NumPy (>=1.24) 的现成 64 位 Python。" -ForegroundColor Yellow
        if ($probe.PLATFORM_OK -ne "True" -or $probe.VCREDIST_OK -ne "True" -or ($freeMbInt -ge 0 -and $freeMbInt -lt 1536)) {
            Write-Host "  [提示] 当前系统条件不满足自动拉取隔离环境要求，已默认关闭自动下载。" -ForegroundColor Yellow
            $allowAuto = $false
        } else {
            Write-Host "  请选择配置方式：" -ForegroundColor Cyan
            Write-Host "    [1] 现在由安装器配置好隔离环境（推荐：实时可见进度，隔离于 $($probe.RUNTIME_ROOT)）"
            Write-Host "    [2] 仅安装 Mod，允许首次进游戏时后台自动配置隔离环境"
            Write-Host "    [3] 仅安装 Mod，禁止任何自动下载（稍后自行在配置中填写 PythonPath）"
            $modeAns = (Read-Host "请输入 1 / 2 / 3（默认 1）").Trim()
            if ([string]::IsNullOrWhiteSpace($modeAns) -or $modeAns -eq "1") {
                $runBootstrapNow = $true
                $allowAuto = $true
            } elseif ($modeAns -eq "2") {
                $allowAuto = $true
            } else {
                $allowAuto = $false
            }
        }
    }
    $null = Stop-OrphanSpireLensServer -ModTargetDir $dstDir
    $null = Merge-And-MigrateConfig `
        -UserConfigPath $configPath `
        -LegacyModConfigPath $existingInfo.LegacyModConfig `
        -IsUpdate $false `
        -ExplicitPythonPath $chosenPython `
        -ExplicitAllowAuto $allowAuto
}

# Step 4: Deploy clean payload via atomic staging + rollback & verify SHA-256
Write-Host ""
Write-Host ("[{0}] 正在部署 SpireLens v{1} 核心文件..." -f "4/4 写入与校验", $newVersion) -ForegroundColor Cyan
New-Item -ItemType Directory -Force -Path $modsRoot | Out-Null

$srcHash = (Get-FileHash -LiteralPath (Join-Path $srcModDir "SpireLens.dll") -Algorithm SHA256).Hash
$dstStaging = "$dstDir.staging"
$dstBackup = "$dstDir.old"
if (Test-Path -LiteralPath $dstStaging) { Remove-Item -LiteralPath $dstStaging -Recurse -Force }
if (Test-Path -LiteralPath $dstBackup) { Remove-Item -LiteralPath $dstBackup -Recurse -Force }

New-Item -ItemType Directory -Force -Path $dstStaging | Out-Null
Copy-Item -Path (Join-Path $srcModDir "*") -Destination $dstStaging -Recurse -Force

# Keep user config exclusively in %LOCALAPPDATA%\SpireLens\SpireLens.config.json and purge any transient/legacy files
Get-ChildItem -LiteralPath $dstStaging -Recurse -Directory -Force -ErrorAction SilentlyContinue |
    Where-Object { $_.Name -ieq "__pycache__" } |
    ForEach-Object { Remove-Item -LiteralPath $_.FullName -Recurse -Force }
Get-ChildItem -LiteralPath $dstStaging -Recurse -File -Force -ErrorAction SilentlyContinue |
    Where-Object {
        $_.Extension -in @(".pyc", ".pyo", ".log") -or
        $_.Name -ieq "SpireLens.config.json" -or
        $_.Name -ieq "RadarNet_v11_best.pt" -or
        $_.Name -ieq "RadarNet_v12_best.pt" -or
        $_.Name -like "RadarNet_v20_*.pt" -or
        $_.Name -like "ArrivalHPHead_v20_*.pt"
    } |
    ForEach-Object { Remove-Item -LiteralPath $_.FullName -Force }

$stagedHash = (Get-FileHash -LiteralPath (Join-Path $dstStaging "SpireLens.dll") -Algorithm SHA256).Hash
if ($srcHash -ne $stagedHash) {
    Remove-Item -LiteralPath $dstStaging -Recurse -Force -ErrorAction SilentlyContinue
    throw "SpireLens.dll 暂存区 SHA-256 校验不一致（$stagedHash != $srcHash）"
}

try {
    if (Test-Path -LiteralPath $dstDir) {
        Move-Item -LiteralPath $dstDir -Destination $dstBackup -Force
        # Preserve any mod-local Python virtual environments (.venv / venv) across lossless updates!
        foreach ($venvDirName in @(".venv", "venv")) {
            $oldVenv = Join-Path $dstBackup $venvDirName
            $newVenv = Join-Path $dstStaging $venvDirName
            if ((Test-Path -LiteralPath $oldVenv) -and (-not (Test-Path -LiteralPath $newVenv))) {
                Move-Item -LiteralPath $oldVenv -Destination $newVenv -Force
            }
        }
        # Preserve any user-supplied non-legacy custom .pt weights placed inside mods\SpireLens\models
        $oldModelsDir = Join-Path $dstBackup "models"
        $newModelsDir = Join-Path $dstStaging "models"
        if ((Test-Path -LiteralPath $oldModelsDir) -and (Test-Path -LiteralPath $newModelsDir)) {
            Get-ChildItem -LiteralPath $oldModelsDir -File -Filter "*.pt" -Force -ErrorAction SilentlyContinue |
                Where-Object {
                    $_.Name -ine "RadarNet_v11_best.pt" -and
                    $_.Name -ine "RadarNet_v12_best.pt" -and
                    $_.Name -notlike "RadarNet_v20_*.pt" -and
                    $_.Name -notlike "ArrivalHPHead_v20_*.pt"
                } |
                ForEach-Object {
                    $targetPt = Join-Path $newModelsDir $_.Name
                    if (-not (Test-Path -LiteralPath $targetPt)) {
                        Copy-Item -LiteralPath $_.FullName -Destination $targetPt -Force
                    }
                }
        }
    }
    Move-Item -LiteralPath $dstStaging -Destination $dstDir -Force
} catch {
    if ((-not (Test-Path -LiteralPath $dstDir)) -and (Test-Path -LiteralPath $dstBackup)) {
        try { Move-Item -LiteralPath $dstBackup -Destination $dstDir -Force } catch {}
    }
    if (Test-Path -LiteralPath $dstStaging) {
        Remove-Item -LiteralPath $dstStaging -Recurse -Force -ErrorAction SilentlyContinue
    }
    throw
}

if (Test-Path -LiteralPath $dstBackup) {
    Remove-Item -LiteralPath $dstBackup -Recurse -Force -ErrorAction SilentlyContinue
}

$dstHash = (Get-FileHash -LiteralPath (Join-Path $dstDir "SpireLens.dll") -Algorithm SHA256).Hash
if ($srcHash -ne $dstHash) {
    throw "SpireLens.dll 安装后 SHA-256 校验不一致（$dstHash != $srcHash）"
}

Write-Host "  • Mod 目录  ：$dstDir" -ForegroundColor Green
Write-Host "  • 个人配置  ：$configPath" -ForegroundColor Gray
Write-Host "  • DLL 哈希  ：$dstHash" -ForegroundColor Gray

if ($runBootstrapNow) {
    Write-Host ""
    Write-Host "正在配置隔离运行环境（完成后进游戏秒连）..." -ForegroundColor Cyan
    $dstStartPs1 = Join-Path $dstDir "server\start_server.ps1"
    $psExe = Join-Path $env:SystemRoot "System32\WindowsPowerShell\v1.0\powershell.exe"
    if (-not (Test-Path -LiteralPath $psExe)) { $psExe = "powershell.exe" }
    & $psExe -NoProfile -ExecutionPolicy Bypass -File $dstStartPs1 -BootstrapOnly -DataDir $resolvedDataDir
    if ($LASTEXITCODE -eq 0) {
        Write-Host "  [成功] 隔离 Python + CPU PyTorch 已通过严格自检！" -ForegroundColor Green
    } else {
        Write-Host "  [提示] 隔离环境未完成配置（临时文件已回滚清理）。恢复网络后可重跑向导或进游戏重试。" -ForegroundColor Yellow
    }
}

Write-Host ""
Write-Host "==============================================================" -ForegroundColor Green
if ($isUpdate -and $existingInfo.ModExists) {
    Write-Host "  SpireLens 已从 v$($existingInfo.Version) 无损更新至 v$newVersion！" -ForegroundColor Green
} elseif ($isUpdate) {
    Write-Host "  SpireLens v$newVersion 更新部署完成（已保留现有配置与环境）！" -ForegroundColor Green
} else {
    Write-Host "  SpireLens v$newVersion 全新安装完成！" -ForegroundColor Green
}
Write-Host "==============================================================" -ForegroundColor Green
Write-Host "  1. 从 Steam 启动《杀戮尖塔 2》（首次装 Mod 请在 设置->Mod 中勾选 SpireLens 并重启一次；旧版更新直接进游戏即可）。"
Write-Host "  2. 无冲突默认快捷键：F1 显示/隐藏面板 ｜ \ 切换超级极简/标准面板 ｜ F3 展开/收起四页签详情 ｜ [ 直达心愿·牌组 ｜ ] 原生截图。"
Write-Host "  3. 拖动标题栏（极简模式整卡）可全屏无上界自由移动，默认隐藏面板外页面悬浮提示，点击 [1.0x] 四档缩放字号，纯只读不改存档。"
