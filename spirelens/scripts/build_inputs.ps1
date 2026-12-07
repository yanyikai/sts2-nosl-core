# Stable list of the project, compiled source files and reference assemblies.
# Kept alongside the local build, never included in a Workshop or test bundle.
$ErrorActionPreference = "Stop"
$mod = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..\mod")).Path
$paths = @("SpireLens.csproj")
foreach ($dir in "HostSrc", "Shim", "src", "refs") {
    $pattern = if ($dir -eq "refs") { "*.dll" } else { "*.cs" }
    foreach ($item in Get-ChildItem -LiteralPath (Join-Path $mod $dir) -Recurse -File -Filter $pattern) {
        $paths += $item.FullName.Substring($mod.Length + 1)
    }
}
[array]::Sort($paths, [StringComparer]::Ordinal)
foreach ($rel in $paths) {
    $hash = (Get-FileHash -LiteralPath (Join-Path $mod $rel) -Algorithm SHA256).Hash
    "$hash  $rel"
}
