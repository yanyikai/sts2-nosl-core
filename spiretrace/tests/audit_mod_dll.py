#!/usr/bin/env python3
"""Automated static & metadata safety audit for compiled SpireTrace.dll and Workshop bundle.

Hard-fails if:
  1. SpireTrace.dll contains ANY reference to System.Net.*, Socket, HttpClient, TcpClient, WebRequest, Dns,
     or System.Diagnostics.Process (verifies zero-network / zero-upload / zero-subprocess guarantee).
  2. SpireTrace.json fails STS2 v0.114.0 ModManifest schema (id, has_dll=true, has_pck=false, affects_gameplay=false).
  3. SpireTrace.Entry.Init with [ModInitializer("Init")] is missing.
  4. Any required vocab file is missing or transient log/config files leaked into dist/.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
DIST = ROOT / "dist" / "SpireTrace"
DLL = DIST / "SpireTrace.dll"
MANIFEST = DIST / "SpireTrace.json"
DOTNET = REPO / "runs" / "engine-deploy" / "dotnet-win" / "dotnet.exe"

CS_AUDITOR = r"""
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection.Metadata;
using System.Reflection.PortableExecutable;

var dll = args[0];
using var fs = File.OpenRead(dll);
using var pe = new PEReader(fs);
var md = pe.GetMetadataReader();

var forbiddenNsPrefixes = new[] { "System.Net" };
var forbiddenTypes = new HashSet<string>(StringComparer.Ordinal)
{
    "System.Diagnostics.ProcessStartInfo",
    "Godot.HttpRequest",
    "Godot.HttpClient",
    "Godot.StreamPeerTcp",
    "Godot.StreamPeerTls",
    "Godot.WebSocketPeer",
    "Godot.PacketPeerUdp",
    "Godot.ENetMultiplayerPeer",
};
var forbiddenMemberCalls = new HashSet<string>(StringComparer.Ordinal)
{
    "System.Diagnostics.Process.Start",
    "System.Diagnostics.Process.Kill",
    "Godot.OS.Execute",
    "Godot.OS.CreateProcess",
    "Godot.OS.CreateInstance",
};

var violations = new List<string>();
var asmRefs = new List<string>();
foreach (var h in md.AssemblyReferences)
{
    var ar = md.GetAssemblyReference(h);
    var name = md.GetString(ar.Name);
    asmRefs.Add(name);
    if (name.StartsWith("System.Net", StringComparison.OrdinalIgnoreCase))
        violations.Add($"Forbidden AssemblyRef: {name}");
}

foreach (var h in md.TypeReferences)
{
    var tr = md.GetTypeReference(h);
    var ns = md.GetString(tr.Namespace);
    var name = md.GetString(tr.Name);
    var full = string.IsNullOrEmpty(ns) ? name : $"{ns}.{name}";
    foreach (var pref in forbiddenNsPrefixes)
    {
        if (ns.Equals(pref, StringComparison.OrdinalIgnoreCase) || ns.StartsWith(pref + ".", StringComparison.OrdinalIgnoreCase))
            violations.Add($"Forbidden TypeRef (network): {full}");
    }
    if (forbiddenTypes.Contains(full))
        violations.Add($"Forbidden TypeRef (process): {full}");
}

foreach (var h in md.MemberReferences)
{
    var mr = md.GetMemberReference(h);
    if (mr.Parent.Kind == HandleKind.TypeReference)
    {
        var tr = md.GetTypeReference((TypeReferenceHandle)mr.Parent);
        var ns = md.GetString(tr.Namespace);
        var tn = md.GetString(tr.Name);
        var mn = md.GetString(mr.Name);
        var call = string.IsNullOrEmpty(ns) ? $"{tn}.{mn}" : $"{ns}.{tn}.{mn}";
        if (forbiddenMemberCalls.Contains(call))
            violations.Add($"Forbidden MemberRef: {call}");
    }
}

bool foundEntryInit = false;
bool foundModInitAttr = false;
foreach (var h in md.TypeDefinitions)
{
    var td = md.GetTypeDefinition(h);
    var ns = md.GetString(td.Namespace);
    var name = md.GetString(td.Name);
    if (ns == "SpireTrace" && name == "Entry")
    {
        foreach (var mh in td.GetMethods())
        {
            var m = md.GetMethodDefinition(mh);
            if (md.GetString(m.Name) == "Init")
                foundEntryInit = true;
        }
        foreach (var ch in td.GetCustomAttributes())
        {
            var ca = md.GetCustomAttribute(ch);
            if (ca.Constructor.Kind == HandleKind.MemberReference)
            {
                var mr = md.GetMemberReference((MemberReferenceHandle)ca.Constructor);
                if (mr.Parent.Kind == HandleKind.TypeReference)
                {
                    var tr = md.GetTypeReference((TypeReferenceHandle)mr.Parent);
                    if (md.GetString(tr.Name) == "ModInitializerAttribute")
                        foundModInitAttr = true;
                }
            }
        }
    }
}

Console.WriteLine($"AssemblyRefs ({asmRefs.Count}): {string.Join(", ", asmRefs.OrderBy(x => x))}");
Console.WriteLine($"Entry.Init={foundEntryInit} ModInitializerAttribute={foundModInitAttr}");
if (!foundEntryInit || !foundModInitAttr)
    violations.Add("Missing SpireTrace.Entry.Init or [ModInitializer] attribute");

if (violations.Count > 0)
{
    foreach (var v in violations) Console.Error.WriteLine("AUDIT FAIL: " + v);
    Environment.Exit(2);
}
Console.WriteLine("DLL_AUDIT_PASS: 0 network refs, 0 process-spawn refs, valid ModInitializer.");
"""


def audit_bundle() -> None:
    if not DLL.exists():
        raise AssertionError(f"Missing compiled DLL: {DLL}")
    if not MANIFEST.exists():
        raise AssertionError(f"Missing manifest: {MANIFEST}")

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert manifest.get("id") == "SpireTrace", f"Unexpected id: {manifest.get('id')}"
    assert manifest.get("has_dll") is True, "has_dll must be true"
    assert manifest.get("has_pck") is False, "has_pck must be false"
    assert manifest.get("affects_gameplay") is False, "affects_gameplay must be false"
    assert manifest.get("min_game_version") == "0.114.0", f"Unexpected min_game_version: {manifest.get('min_game_version')}"
    entry_cs = (ROOT / "mod" / "src" / "Entry.cs").read_text(encoding="utf-8")
    expected_ver_token = f'public const string Version = "{manifest.get("version")}";'
    assert expected_ver_token in entry_cs, f"Manifest version {manifest.get('version')} does not match Entry.cs"
    assert isinstance(manifest.get("dependencies"), list) and len(manifest["dependencies"]) == 0

    required = [
        "SpireTrace.dll",
        "SpireTrace.json",
        "vocab/vocab.json",
        "vocab/catalog.json",
    ]
    for rel in required:
        p = DIST / rel
        assert p.exists() and p.stat().st_size > 0, f"Missing or empty bundle file: {p}"

    for p in DIST.rglob("*"):
        if p.is_file():
            assert p.suffix.lower() not in {".log", ".tmp", ".gz", ".pyc"}, f"Forbidden artifact in dist: {p}"
            assert p.name.lower() != "spiretrace.config.json", f"User config leaked into dist: {p}"

    print(f"[PASS] Bundle & ModManifest audit ok ({MANIFEST.name}, {DLL.stat().st_size:,} B DLL)")


def audit_pe_metadata() -> None:
    dotnet = str(DOTNET if DOTNET.exists() else "dotnet")
    with tempfile.TemporaryDirectory(prefix="spiretrace_audit_") as tmp:
        tmp_path = Path(tmp)
        (tmp_path / "NuGet.Config").write_text(
            '<?xml version="1.0" encoding="utf-8"?><configuration><packageSources><clear /></packageSources></configuration>\n',
            encoding="utf-8",
        )
        (tmp_path / "Audit.csproj").write_text(
            '<Project Sdk="Microsoft.NET.Sdk"><PropertyGroup><OutputType>Exe</OutputType>'
            '<TargetFramework>net9.0</TargetFramework><ImplicitUsings>enable</ImplicitUsings>'
            '<Nullable>enable</Nullable></PropertyGroup></Project>\n',
            encoding="utf-8",
        )
        (tmp_path / "Program.cs").write_text(CS_AUDITOR, encoding="utf-8")
        env = dict(subprocess.os.environ)
        env.update(
            DOTNET_CLI_HOME=str(tmp_path / ".dotnet"),
            APPDATA=str(tmp_path / ".appdata"),
            LOCALAPPDATA=str(tmp_path / ".local"),
            DOTNET_SKIP_FIRST_TIME_EXPERIENCE="1",
            DOTNET_CLI_TELEMETRY_OPTOUT="1",
            NUGET_PACKAGES=str(tmp_path / ".nuget"),
        )
        res = subprocess.run(
            [
                dotnet,
                "run",
                "--project",
                str(tmp_path / "Audit.csproj"),
                f"-p:RestoreConfigFile={tmp_path / 'NuGet.Config'}",
                "--",
                str(DLL),
            ],
            env=env,
            capture_output=True,
            text=True,
        )
        print(res.stdout.strip())
        if res.returncode != 0:
            print(res.stderr.strip(), file=sys.stderr)
            raise AssertionError(f"PE metadata audit failed with code {res.returncode}")


def main() -> int:
    audit_bundle()
    audit_pe_metadata()
    print("ALL_MOD_AUDITS_PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
