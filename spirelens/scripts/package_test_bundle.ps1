<#
Package a clean, ready-to-share SpireLens release bundle (both folder & .zip) at:
    spirelens\releases\SpireLens-v<Version>-STS2-v0.114.0-TestBundle\
    spirelens\releases\SpireLens-v<Version>-STS2-v0.114.0-TestBundle.zip

Contents:
    SpireLens\                      <- Drop straight into <Slay the Spire 2>\mods\SpireLens\
    一键安装或更新到杀戮尖塔2.bat   <- Interactive wizard offering both [更新已有版本] & [全新安装]
    一键更新旧版SpireLens.bat       <- Direct lossless update shortcut for users upgrading an older version
    install_spirelens.ps1           <- Shared PowerShell installer & lossless config/hotkey migrator
    一键彻底卸载SpireLens.bat       <- Double-click zero-leftover uninstaller
    uninstall_spirelens.ps1         <- PowerShell backend called by the uninstaller .bat
    群友安装更新与使用说明.txt      <- Concise install, lossless update, v3 hotkeys & zero-pollution guide
#>
param(
    [switch]$NoBuild,
    [string]$Version = ""
)

$ErrorActionPreference = "Stop"
$scriptDir = $PSScriptRoot
$rootDir = (Resolve-Path (Join-Path $scriptDir "..")).Path
$manifestPath = Join-Path $rootDir "mod\SpireLens.json"
if (-not (Test-Path -LiteralPath $manifestPath)) {
    throw "Missing canonical manifest at $manifestPath"
}
$manifestVer = ([string]((Get-Content -LiteralPath $manifestPath -Raw -Encoding UTF8 | ConvertFrom-Json).version)).Trim()
if ([string]::IsNullOrWhiteSpace($manifestVer)) {
    throw "SpireLens.json has empty version"
}
if ([string]::IsNullOrWhiteSpace($Version)) {
    $Version = $manifestVer
} elseif ($Version.Trim() -ne $manifestVer) {
    throw "Version mismatch: -Version '$Version' != SpireLens.json '$manifestVer'"
}
$buildScript = Join-Path $scriptDir "build_mod.ps1"
$installSource = Join-Path $scriptDir "install_spirelens.ps1"
$distDir = Join-Path $rootDir "dist\SpireLens"
$releasesDir = Join-Path $rootDir "releases"
$bundleName = "SpireLens-v$Version-STS2-v0.114.0-TestBundle"
$bundleDir = Join-Path $releasesDir $bundleName
$zipPath = Join-Path $releasesDir "$bundleName.zip"

if (-not $NoBuild) {
    & $buildScript -NoConfig
    if ($LASTEXITCODE -ne 0) { throw "build_mod.ps1 failed" }
}

if (-not (Test-Path -LiteralPath (Join-Path $distDir "SpireLens.dll"))) {
    throw "Missing built payload at $distDir; run without -NoBuild first."
}
$distManifestVer = ([string]((Get-Content -LiteralPath (Join-Path $distDir "SpireLens.json") -Raw -Encoding UTF8 | ConvertFrom-Json).version)).Trim()
if ($distManifestVer -ne $Version) {
    throw "Built dist\SpireLens\SpireLens.json version '$distManifestVer' != '$Version' (rebuild without -NoBuild)"
}
$checkRelease = Join-Path $scriptDir "check_release.ps1"
if (Test-Path -LiteralPath $checkRelease) {
    & $checkRelease -PayloadDir $distDir -ExpectedVersion $Version -AllowConfig:(Test-Path -LiteralPath (Join-Path $distDir "SpireLens.config.json"))
}

New-Item -ItemType Directory -Force -Path $releasesDir | Out-Null
if (Test-Path -LiteralPath $bundleDir) { Remove-Item -LiteralPath $bundleDir -Recurse -Force }
if (Test-Path -LiteralPath $zipPath) { Remove-Item -LiteralPath $zipPath -Force }

$modTarget = Join-Path $bundleDir "SpireLens"
New-Item -ItemType Directory -Force -Path $modTarget | Out-Null
Copy-Item -Path (Join-Path $distDir "*") -Destination $modTarget -Recurse -Force

# Strictly purge transient / config / legacy weight files
Get-ChildItem -LiteralPath $modTarget -Recurse -Directory -Force -ErrorAction SilentlyContinue |
    Where-Object { $_.Name -ieq "__pycache__" } |
    ForEach-Object { Remove-Item -LiteralPath $_.FullName -Recurse -Force }
Get-ChildItem -LiteralPath $modTarget -Recurse -File -Force -ErrorAction SilentlyContinue |
    Where-Object {
        $_.Extension -in @(".pyc", ".pyo", ".log") -or
        $_.Name -ieq "SpireLens.config.json" -or
        $_.Name -ieq "RadarNet_v11_best.pt" -or
        $_.Name -ieq "RadarNet_v12_best.pt" -or
        $_.Name -like "RadarNet_v20_*.pt" -or
        $_.Name -like "ArrivalHPHead_v20_*.pt"
    } |
    ForEach-Object { Remove-Item -LiteralPath $_.FullName -Force }

$utf8Bom = New-Object System.Text.UTF8Encoding($true)
$utf8NoBom = New-Object System.Text.UTF8Encoding($false)

# 1. Copy canonical installer & lossless updater script
$installContent = Get-Content -LiteralPath $installSource -Raw -Encoding UTF8
[IO.File]::WriteAllText((Join-Path $bundleDir "install_spirelens.ps1"), $installContent, $utf8Bom)

# 2. Clean zero-leftover uninstaller (also stops any orphan background spirelens_server.py)
$uninstallPs1 = @'
$ErrorActionPreference = "Stop"

function Get-DirSizeMB {
    param([string]$Path)
    if (-not (Test-Path -LiteralPath $Path)) { return 0.0 }
    try {
        $sum = (Get-ChildItem -LiteralPath $Path -Recurse -File -Force -ErrorAction SilentlyContinue | Measure-Object -Property Length -Sum).Sum
        if (-not $sum) { return 0.0 }
        return [Math]::Round($sum / 1MB, 1)
    } catch { return 0.0 }
}

function Find-InstalledModDirs {
    $found = New-Object System.Collections.Generic.List[string]
    $seen = New-Object 'System.Collections.Generic.HashSet[string]' ([StringComparer]::OrdinalIgnoreCase)
    $steamRoots = New-Object System.Collections.Generic.List[string]

    foreach ($regPath in @("HKCU:\Software\Valve\Steam", "HKLM:\SOFTWARE\WOW6432Node\Valve\Steam", "HKLM:\SOFTWARE\Valve\Steam")) {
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
    foreach ($fb in @("C:\Program Files (x86)\Steam", "C:\Program Files\Steam", "D:\Steam", "D:\SteamLibrary", "E:\Steam", "E:\SteamLibrary", "F:\SteamLibrary")) {
        if (-not $steamRoots.Contains($fb)) { $steamRoots.Add($fb) }
    }

    foreach ($sr in $steamRoots) {
        if (-not (Test-Path -LiteralPath $sr)) { continue }
        $dirs = @((Join-Path $sr "steamapps\common\Slay the Spire 2\mods\SpireLens"))
        $vdf = Join-Path $sr "steamapps\libraryfolders.vdf"
        if (Test-Path -LiteralPath $vdf) {
            try {
                $txt = Get-Content -LiteralPath $vdf -Raw -Encoding UTF8
                foreach ($m in [regex]::Matches($txt, '"path"\s+"([^"]+)"')) {
                    $libPath = $m.Groups[1].Value.Replace('\\', '\')
                    $dirs += (Join-Path $libPath "steamapps\common\Slay the Spire 2\mods\SpireLens")
                }
            } catch {}
        }
        foreach ($d in $dirs) {
            if ((Test-Path -LiteralPath $d) -and $seen.Add($d)) { $found.Add($d) }
        }
    }
    return ,$found.ToArray()
}

Write-Host "==============================================================" -ForegroundColor Cyan
Write-Host "  SpireLens 一键彻底卸载向导（零残留清理）" -ForegroundColor Cyan
Write-Host "==============================================================" -ForegroundColor Cyan
Write-Host ""

$stsRunning = Get-Process -Name "SlayTheSpire2" -ErrorAction SilentlyContinue
if ($stsRunning) {
    Write-Host "[提示] 检测到《杀戮尖塔 2》正在运行，请先关闭游戏再执行卸载！" -ForegroundColor Yellow
    exit 1
}

try {
    $stoppedIds = New-Object System.Collections.Generic.List[int]
    $procs = Get-CimInstance Win32_Process -Filter "Name='python.exe' OR Name='pythonw.exe' OR Name='powershell.exe' OR Name='pwsh.exe'" -ErrorAction SilentlyContinue
    foreach ($p in $procs) {
        if ([int]$p.ProcessId -eq [int]$PID) { continue }
        $cmd = [string]$p.CommandLine
        if ($cmd -match 'spirelens_server\.py' -or $cmd -match 'start_server\.ps1') {
            Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue
            $stoppedIds.Add([int]$p.ProcessId)
        }
    }
    foreach ($pidWait in $stoppedIds) {
        Wait-Process -Id $pidWait -Timeout 5 -ErrorAction SilentlyContinue
    }
} catch {}

$modDirs = Find-InstalledModDirs
$dataDir = if (-not [string]::IsNullOrWhiteSpace($env:SPIRELENS_HOME)) { $env:SPIRELENS_HOME } else { Join-Path $env:LOCALAPPDATA "SpireLens" }
$legacyDir = Join-Path $env:USERPROFILE ".spirelens"

$targets = New-Object System.Collections.Generic.List[hashtable]
foreach ($md in $modDirs) {
    $targets.Add(@{ Label = "游戏 Mod 目录"; Path = $md; SizeMB = (Get-DirSizeMB $md) })
}
if (Test-Path -LiteralPath $dataDir) {
    $targets.Add(@{ Label = "SpireLens 配置/日志/隔离运行环境"; Path = $dataDir; SizeMB = (Get-DirSizeMB $dataDir) })
}
if (Test-Path -LiteralPath $legacyDir) {
    $targets.Add(@{ Label = "旧版遗留运行环境 (~/.spirelens)"; Path = $legacyDir; SizeMB = (Get-DirSizeMB $legacyDir) })
}

if ($targets.Count -eq 0) {
    Write-Host "未检测到任何 SpireLens 残留目录，电脑非常干净！" -ForegroundColor Green
    exit 0
}

Write-Host "检测到以下 SpireLens 相关目录（绝不触碰游戏存档、其他 Mod 或系统 Python）：" -ForegroundColor Yellow
$totalMB = 0.0
foreach ($t in $targets) {
    $totalMB += $t.SizeMB
    Write-Host ("  • [{0}] {1}  ({2:N1} MB)" -f $t.Label, $t.Path, $t.SizeMB)
}
Write-Host ("  预计释放总空间：{0:N1} MB" -f $totalMB) -ForegroundColor Cyan
Write-Host ""
$confirm = (Read-Host "确认彻底删除以上全部目录？输入 Y 确认，其他键取消").Trim().ToLowerInvariant()
if ($confirm -ne "y" -and $confirm -ne "yes") {
    Write-Host "已取消卸载。" -ForegroundColor Gray
    exit 0
}

foreach ($t in $targets) {
    Write-Host "正在删除 $($t.Path) ..."
    Remove-Item -LiteralPath $t.Path -Recurse -Force
}

Write-Host ""
Write-Host "[完成] SpireLens 及所有运行环境/配置/日志已彻底清空，零残留！" -ForegroundColor Green
'@
[IO.File]::WriteAllText((Join-Path $bundleDir "uninstall_spirelens.ps1"), $uninstallPs1, $utf8Bom)

# 3. Pure-ASCII .bat launchers (zero codepage issues on Chinese/English Windows)
$batInstallOrUpdate = "@echo off`r`nchcp 65001 >nul`r`npowershell -NoProfile -ExecutionPolicy Bypass -File `"%~dp0install_spirelens.ps1`"`r`necho.`r`npause`r`n"
[IO.File]::WriteAllText((Join-Path $bundleDir "一键安装或更新到杀戮尖塔2.bat"), $batInstallOrUpdate, $utf8NoBom)

$batQuickUpdate = "@echo off`r`nchcp 65001 >nul`r`npowershell -NoProfile -ExecutionPolicy Bypass -File `"%~dp0install_spirelens.ps1`" -Mode Update`r`necho.`r`npause`r`n"
[IO.File]::WriteAllText((Join-Path $bundleDir "一键更新旧版SpireLens.bat"), $batQuickUpdate, $utf8NoBom)

$batUninstall = "@echo off`r`nchcp 65001 >nul`r`npowershell -NoProfile -ExecutionPolicy Bypass -File `"%~dp0uninstall_spirelens.ps1`"`r`necho.`r`npause`r`n"
[IO.File]::WriteAllText((Join-Path $bundleDir "一键彻底卸载SpireLens.bat"), $batUninstall, $utf8NoBom)

# 4. Tester README (accurate v3 hotkeys + lossless Update instructions)
$readmeText = @"
====================================================================
SpireLens v$Version —— 《杀戮尖塔 2》(v0.114.0 单人标准 A10) 全六职业可解释教学顾问
====================================================================

一、安装与旧版本更新方法（全程零污染、不改存档）
【情况 A：之前安装过旧版 SpireLens，需要更新到新版】
  1. 先关闭《杀戮尖塔 2》，将本压缩包完整解压到任意文件夹。
  2. 直接双击「一键更新旧版SpireLens.bat」（或双击「一键安装或更新到杀戮尖塔2.bat」选择 [1] 更新已有版本）。
  3. 更新向导会自动识别旧版本号、无损保留已配好的 Python 环境与面板缩放/位置配置（无需重新下载 PyTorch）、将旧版冲突热键（F6-F10）自动迁移为新版无冲突热键，并清理旧版废弃模型权重。

【情况 B：首次全新安装】
  1. 先将本压缩包完整解压到任意文件夹（切勿在压缩包预览窗内直接双击）。
  2. 双击「一键安装或更新到杀戮尖塔2.bat」，选择 [1] 全新安装，按向导提示回车即可。
  3. 首次装 Mod 启动游戏后，请在游戏内「设置 -> Mod」勾选 SpireLens 并重启一次游戏。

二、默认无冲突快捷键（与 SpireAdvisor F6-F11、游戏反馈 F2、Steam 截图 F12 完全分离）
- F1 ：显示 / 隐藏整个 HUD 面板（全视口无上界自由拖拽，点击 [1.0x] 四档缩放字号）
- \  ：一键切换「超级极简面板 (268px)」与「常态紧凑面板 (444px)」（亦可点击顶栏 [极简]/[标准]）
- F3 ：展开 / 收起四页签详情（推荐·换选 / 怪物评估 / 路线推演 / 战力表·心愿）
- [  ：直达「战力表·心愿」页
- ]  ：原生游戏视口截图（保存至 %LOCALAPPDATA%\SpireLens\screenshots\）
- 注 ：所有面板外的页面悬浮提示（如锻造/选牌卡面悬浮框）默认已全部隐藏，仅保留面板内纯净显示。

三、核心能力摘要
- 「尖塔石板」无图标克制界面与全屏自由拖拽：支持超级极简（268px，整卡可拖拽、双击展开）、常态紧凑（444px）与四页签详情（516px），解除顶部移动上界，可拉至屏幕最顶边（Y=0）或任意角落；玩家界面全面改用《杀戮尖塔 2》官方中文游戏术语，技术指标默认折叠至页尾「开发者 / 模型信息」。
- 六画面严格单卡优先换选条件分析：挂载本地主策略时，穷举本职业单人完整卡池（不含无色）单卡替换与当前牌组全部合法可删牌；只要存在单卡/单因子改选绝不混入双卡探针，仅在单卡均无法改选时才回退双卡并显式标注「单张卡均未改选，双卡回退」。
- 推荐理由拆解、战未来三档打法与纯 1+1>2 配合：同机挂载匹配的 SpireNet v2.2 权重时，单次前向呈现「卡组配合 / 眼前稳血 / 后期上限」推荐理由拆解与子原因下钻、三档互斥打法切换（均衡推荐 / 保命优先 / 战未来；「战未来」精准放大后期 Boss 上限与纯 1+1>2 牌/遗物配合，放宽眼前掉血）、选牌页行内 1+1>2 配合提示、战力表与心愿页最值得抓的 1+1>2 配合牌、问号避险提醒及必优操作提醒。
- 全六职业独立遭遇评估与战力表：仅在活跃战斗回合展示核心掉血/耗药指标，切地图/牌组/暂停时自动收起不遮挡。
- 彻底卸载：双击「一键彻底卸载SpireLens.bat」即可零残留清空 Mod、配置、日志及隔离运行环境。
"@
[IO.File]::WriteAllText((Join-Path $bundleDir "群友安装更新与使用说明.txt"), $readmeText, $utf8Bom)

# Validate PowerShell syntax of packaged scripts before zipping
foreach ($name in "install_spirelens.ps1", "uninstall_spirelens.ps1") {
    $tokens = $null
    $errors = $null
    [void][Management.Automation.Language.Parser]::ParseFile((Join-Path $bundleDir $name), [ref]$tokens, [ref]$errors)
    if ($errors.Count) { throw "Invalid generated script $name - $($errors[0].Message)" }
}

Add-Type -AssemblyName System.IO.Compression.FileSystem
[IO.Compression.ZipFile]::CreateFromDirectory($bundleDir, $zipPath, [IO.Compression.CompressionLevel]::Optimal, $true)

$modFiles = @(Get-ChildItem -LiteralPath $modTarget -Recurse -File)
$zipItem = Get-Item -LiteralPath $zipPath
$dllHash = (Get-FileHash (Join-Path $modTarget "SpireLens.dll") -Algorithm SHA256).Hash

Write-Host ""
Write-Host "Tester bundle ready!"
Write-Host "  Folder : $bundleDir ($($modFiles.Count) mod files + 6 helper files)"
Write-Host ("  ZIP    : {0} ({1:N0} bytes / {2:F2} MiB)" -f $zipPath, $zipItem.Length, ($zipItem.Length / 1MB))
Write-Host "  DLL    : $dllHash"
