<# Read-only preflight for build outputs, offline bundles and staged Workshop updates. #>
param(
    [string]$PayloadDir,
    [string]$ExpectedVersion,
    [string]$ChangeNote,
    [switch]$WorkshopUpload,
    [switch]$AllowConfig
)
$ErrorActionPreference = "Stop"
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..")).Path
& (Join-Path $PSScriptRoot "sync_version.ps1") -CheckOnly
$manifest = Get-Content -Raw -Encoding UTF8 -LiteralPath (Join-Path $root "mod\SpireLens.json") | ConvertFrom-Json
$version = [string]$manifest.version
if ($PSBoundParameters.ContainsKey("ExpectedVersion") -and $ExpectedVersion -cne $version) {
    throw "Requested v$ExpectedVersion does not match manifest v$version"
}
if ($WorkshopUpload) {
    $upload = Join-Path $root "workshop\upload"
    $PayloadDir = Join-Path $upload "content"
    $id = [IO.File]::ReadAllText((Join-Path $root "workshop\mod_id.txt")).Trim()
    if ($id -notmatch '^\d+$' -or [IO.File]::ReadAllText((Join-Path $upload "mod_id.txt")).Trim() -cne $id) {
        throw "Workshop item ID missing or mismatched"
    }
    $metadata = Get-Content -Raw -Encoding UTF8 -LiteralPath (Join-Path $upload "workshop.json") | ConvertFrom-Json
    $ChangeNote = [string]$metadata.changeNote
    $zh = [IO.File]::ReadAllText((Join-Path $root "workshop\description_zh.txt")).Trim()
    $en = [IO.File]::ReadAllText((Join-Path $root "workshop\description_en.txt")).Trim()
    if ($metadata.description -cnotin @($zh, $en, ($zh + "`n`n[hr][/hr]`n`n" + $en))) {
        throw "Workshop description is stale. Re-run package_workshop.ps1."
    }
}
if (($WorkshopUpload -or $PSBoundParameters.ContainsKey("ChangeNote")) -and
        -not $ChangeNote.StartsWith("v${version}:", [StringComparison]::Ordinal)) {
    throw "Change note must begin with v${version}:"
}
if (-not $PayloadDir) { throw "Specify -PayloadDir or -WorkshopUpload" }
$payload = (Resolve-Path -LiteralPath $PayloadDir).Path
$staged = Get-Content -Raw -Encoding UTF8 -LiteralPath (Join-Path $payload "SpireLens.json") | ConvertFrom-Json
if ($staged.version -cne $version -or $staged.id -cne "SpireLens" -or $staged.min_game_version -cne "0.114.0" -or
        $staged.has_dll -ne $true -or $staged.has_pck -ne $false -or $staged.affects_gameplay -ne $false) {
    throw "Expected SpireLens v$version for STS2 0.114.0, got '$($staged.version)' or invalid manifest"
}
$dll = Join-Path $payload "SpireLens.dll"
if ([Diagnostics.FileVersionInfo]::GetVersionInfo($dll).FileVersion -cne "$version.0") {
    throw "DLL version does not match v$version"
}
$compiled = Join-Path $root "mod\bin\Release\net9.0\SpireLens.dll"
$dllHash = (Get-FileHash -LiteralPath $dll).Hash
if (-not (Test-Path -LiteralPath "$compiled.inputs") -or
        (Get-FileHash -LiteralPath $compiled).Hash -ne $dllHash) {
    throw "Packaged DLL differs from the local Release build"
}
$receipt = @($dllHash) + @(& (Join-Path $PSScriptRoot "build_inputs.ps1"))
if (($receipt -join "`n") -cne ((Get-Content -LiteralPath "$compiled.inputs" -Encoding UTF8) -join "`n")) {
    throw "Stale C# build inputs. Run build_mod.ps1 -NoConfig again."
}

# Compare runtime sources as well as version labels. A -NoBuild run can reuse a stale dist.
$files = @{ "SpireLens.json" = "mod\SpireLens.json"; "models\causal_event_priors.json" = "models\causal_event_priors.json" }
# No event prior currently has prespecified, validated evidence. Reject even if
# someone copies a legacy table into both source and staging before the hash check.
$priorText = Get-Content -Raw -Encoding UTF8 -LiteralPath (Join-Path $payload "models\causal_event_priors.json")
if ($priorText -notmatch '^\s*\{\s*\}\s*$') {
    throw "Unreviewed event priors are not allowed in a release"
}
$files["models\live_combat.json.gz"] = "models\live_combat.json.gz"
$files["models\route_history.json.gz"] = "models\route_history.json.gz"
$files["models\deck_radar_5d_thresholds.json"] = "models\deck_radar_5d_thresholds.json"
if ((Get-FileHash -LiteralPath (Join-Path $payload "models\route_history.json.gz")).Hash -ne "035abc8b4554f80f94f695e8349e54c86da3a148af30d4d9058ba14d7abc9012") {
    throw "Route history hash mismatch"
}
$liveAudit = Get-Content -Raw -Encoding UTF8 -LiteralPath (Join-Path $root "tests\live_eval.json") | ConvertFrom-Json
if ((Get-FileHash -LiteralPath (Join-Path $payload "models\live_combat.json.gz")).Hash -ne $liveAudit.sha256) {
    throw "Independent combat extension hash mismatch"
}
foreach ($name in "vocab.json", "catalog.json", "removal-ratings.json", "fair-localization-eng.json") {
    $files["vocab\$name"] = "vocab\$name"
}
foreach ($name in "requirements.txt", "start_server.ps1", "start_server.sh", "spirelens_server.py",
        "radar_engine.py", "radar_dataset.py", "radar_model.py", "v2_analytics.py", "check_runtime.py",
        "exact_mechanics.py", "frame_extractor.py", "attribution.py", "infer.py", "protocol.py", "ux_guard.py",
        "mirror_probe.py", "spire\__init__.py", "spire\proto.py", "spire\schema.py", "spire\model.py") {
    $files["server\$name"] = "server\$name"
}
foreach ($dir in "server", "server\spire") {
    foreach ($file in Get-ChildItem -LiteralPath (Join-Path $root $dir) -File -Filter "*.py") {
        $files["$dir\$($file.Name)"] = "$dir\$($file.Name)"
    }
}
foreach ($rel in $files.Keys) {
    $src = Join-Path $root $files[$rel]
    $dest = Join-Path $payload $rel
    if ((Get-FileHash -LiteralPath $src).Hash -ne (Get-FileHash -LiteralPath $dest).Hash) {
        throw "Missing or stale release file: $rel"
    }
}
$audit = Get-Content -Raw -Encoding UTF8 -LiteralPath (Join-Path $root "tests\eval_v21_all_chars_summary.json") | ConvertFrom-Json
foreach ($char in "IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL") {
    foreach ($model in "RadarNet", "ArrivalHPHead") {
        $name = "${model}_v21_$char.pt"
        $rel = "models\$name"
        if ($audit.sha256.$name -notmatch '^[a-fA-F0-9]{64}$' -or
                (Get-FileHash -LiteralPath (Join-Path $payload $rel)).Hash -ne $audit.sha256.$name) {
            throw "Audited model missing or SHA-256 mismatch: $name"
        }
        $files[$rel] = $rel
    }
}
$wbManifestRel = "models\whitebox\manifest_sha256.json"
$wbManifestSrc = Join-Path $root $wbManifestRel
$wbManifestDest = Join-Path $payload $wbManifestRel
if ((Get-FileHash -LiteralPath $wbManifestSrc).Hash -ne (Get-FileHash -LiteralPath $wbManifestDest).Hash) {
    throw "Missing or stale Slot-3 manifest: $wbManifestRel"
}
$files[$wbManifestRel] = $wbManifestRel
$wbManifest = Get-Content -Raw -Encoding UTF8 -LiteralPath $wbManifestDest | ConvertFrom-Json
if ($wbManifest.schema -cne "spirelens_slot3_manifest_v1" -or
        $wbManifest.contains_third_party_spirenet_weights -ne $false -or
        $wbManifest.affects_gameplay -ne $false -or
        [long]$wbManifest.total_bundle_bytes -gt 15728640) {
    throw "Invalid Slot-3 white-box manifest contract"
}
foreach ($prop in $wbManifest.files.PSObject.Properties) {
    $wbName = [string]$prop.Name
    $wbRel = "models\whitebox\$wbName"
    $wbExpectedSha = ([string]$prop.Value.sha256).ToLowerInvariant()
    $wbExpectedBytes = [long]$prop.Value.bytes
    $wbSrcFile = Join-Path $root $wbRel
    $wbDestFile = Join-Path $payload $wbRel
    if ($wbExpectedSha -notmatch '^[a-f0-9]{64}$' -or
            -not (Test-Path -LiteralPath $wbSrcFile) -or
            -not (Test-Path -LiteralPath $wbDestFile) -or
            (Get-Item -LiteralPath $wbDestFile).Length -ne $wbExpectedBytes -or
            (Get-FileHash -LiteralPath $wbSrcFile).Hash.ToLowerInvariant() -ne $wbExpectedSha -or
            (Get-FileHash -LiteralPath $wbDestFile).Hash.ToLowerInvariant() -ne $wbExpectedSha) {
        throw "Slot-3 white-box asset missing or SHA-256 mismatch: $wbName"
    }
    $files[$wbRel] = $wbRel
}
$files["SpireLens.dll"] = "SpireLens.dll"
if ($AllowConfig -and -not $WorkshopUpload) { $files["SpireLens.config.json"] = "SpireLens.config.json" }
foreach ($item in Get-ChildItem -LiteralPath $payload -Recurse -Force -File) {
    $rel = $item.FullName.Substring($payload.Length + 1).Replace('/', '\')
    if (-not $files.ContainsKey($rel)) { throw "Unexpected release file: $rel" }
}
Write-Host "[OK] SpireLens v$version runtime files, 12 Slot-2 models, and $(@($wbManifest.files.PSObject.Properties).Count) Slot-3 white-box assets verified."
