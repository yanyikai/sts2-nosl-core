using System;
using System.Collections;
using System.Collections.Generic;
using System.Collections.Immutable;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Reflection.Emit;
using System.Reflection.Metadata;
using System.Reflection.Metadata.Ecma335;
using System.Reflection.PortableExecutable;
using System.Runtime.CompilerServices;
using System.Runtime.Loader;
using System.Security.Cryptography;

// Self-contained .NET Reflection & PE/IL Metadata Auditor for Slay the Spire 2 NoSL AI Project.
// Zero external NuGet dependencies. Subcommands:
//   1. host-audit <sts2.dll> <target.dll> [label] [--strict]
//      Inspects AssemblyMetadata, Harmony patches, IEnumerable prefix parameters, reflection calls,
//      and non-public original sts2.dll members referenced by target.dll (including via Publicizer).
//   2. sim-diff <sts2.dll> <Sts2Sim.Core.dll> [label] [--strict]
//      Inspects Sts2Sim.Core.dll for C# member hiding (same name + same arity shadowing a base virtual),
//      missing PowerModel/RelicModel DisplayAmount overrides, and CardModel/RelicModel hook diffs.
//   3. probe-check <Sts2Sim.Core.dll> [PolicyProbe.dll] [--strict]
//      Uses live System.Reflection on Sts2Sim.Core.dll to verify LockstepRewards/PolicyProbe contracts.
//   4. pandora-check <SpireHost.Driver.dll> <hostDepDir> <gameDir> [--strict]
//      Uses runtime System.Reflection to verify TransformPrefix, CmdAddPrefix, and UpgradePrefix
//      materialize lazy IEnumerable inputs via ref without double-enumerating RNG iterators.

var positional = args.Where(a => !a.StartsWith("--", StringComparison.Ordinal)).ToArray();
bool strict = args.Contains("--strict", StringComparer.Ordinal);

if (positional.Length < 2)
{
    Console.Error.WriteLine("Usage: ReflectionAudit <host-audit|sim-diff|probe-check|pandora-check> ... [--strict]");
    return 1;
}

return positional[0] switch
{
    "host-audit" when positional.Length >= 3 => HostAudit.Run(positional[1], positional[2], positional.Length > 3 ? positional[3] : Path.GetFileName(positional[2]), strict),
    "sim-diff" when positional.Length >= 3 => SimDiff.Run(positional[1], positional[2], positional.Length > 3 ? positional[3] : Path.GetFileName(positional[2]), strict),
    "probe-check" => ProbeCheck.Run(positional[1], positional.Length > 2 ? positional[2] : null, strict),
    "pandora-check" when positional.Length >= 4 => PandoraCheck.Run(positional[1], positional[2], positional[3], strict),
    _ => throw new ArgumentException($"Invalid subcommand or argument count: {string.Join(' ', args)}")
};

static class Utils
{
    public static string Sha256(string path)
    {
        using var fs = File.OpenRead(path);
        return Convert.ToHexString(SHA256.HashData(fs)).ToLowerInvariant();
    }

    public static string CleanString(string? s) => s?.Replace("\0", string.Empty) ?? string.Empty;

    public static Dictionary<ushort, OpCode> BuildOpCodes() =>
        typeof(OpCodes).GetFields(BindingFlags.Static | BindingFlags.Public)
            .Select(f => (OpCode)f.GetValue(null)!)
            .ToDictionary(o => unchecked((ushort)o.Value));
}

record TypeMemberInfo(
    string FullType,
    string Name,
    string Kind,
    string Visibility,
    bool IsVirtual,
    bool IsNewSlot,
    bool IsFinal,
    int ParamCount);

static class MetadataIndex
{
    public static Dictionary<string, Dictionary<string, List<TypeMemberInfo>>> IndexAssembly(
        string dllPath,
        out Dictionary<string, string?> baseTypes,
        out Dictionary<string, string> typeVis)
    {
        var result = new Dictionary<string, Dictionary<string, List<TypeMemberInfo>>>(StringComparer.Ordinal);
        baseTypes = new Dictionary<string, string?>(StringComparer.Ordinal);
        typeVis = new Dictionary<string, string>(StringComparer.Ordinal);

        using var fs = File.OpenRead(dllPath);
        using var pe = new PEReader(fs);
        var md = pe.GetMetadataReader();

        string GetFullTypeName(TypeDefinition td)
        {
            var name = md.GetString(td.Name);
            var decl = td.GetDeclaringType();
            if (!decl.IsNil)
                return GetFullTypeName(md.GetTypeDefinition(decl)) + "+" + name;
            var ns = md.GetString(td.Namespace);
            return string.IsNullOrEmpty(ns) ? name : ns + "." + name;
        }

        string ResolveEntityTypeName(EntityHandle h)
        {
            if (h.IsNil) return "";
            return h.Kind switch
            {
                HandleKind.TypeDefinition => GetFullTypeName(md.GetTypeDefinition((TypeDefinitionHandle)h)),
                HandleKind.TypeReference => ResolveTypeRef((TypeReferenceHandle)h),
                HandleKind.TypeSpecification => "<TypeSpec>",
                _ => h.Kind.ToString()
            };
        }

        string ResolveTypeRef(TypeReferenceHandle h)
        {
            var tr = md.GetTypeReference(h);
            var name = md.GetString(tr.Name);
            if (tr.ResolutionScope.Kind == HandleKind.TypeReference)
                return ResolveTypeRef((TypeReferenceHandle)tr.ResolutionScope) + "+" + name;
            var ns = md.GetString(tr.Namespace);
            return string.IsNullOrEmpty(ns) ? name : ns + "." + name;
        }

        static string FieldVis(FieldAttributes a) => (a & FieldAttributes.FieldAccessMask) switch
        {
            FieldAttributes.Public => "Public",
            FieldAttributes.Family => "Protected",
            FieldAttributes.FamORAssem => "ProtectedInternal",
            FieldAttributes.Assembly => "Internal",
            FieldAttributes.FamANDAssem => "PrivateProtected",
            FieldAttributes.Private => "Private",
            _ => "PrivateScope"
        };

        static string MethodVis(MethodAttributes a) => (a & MethodAttributes.MemberAccessMask) switch
        {
            MethodAttributes.Public => "Public",
            MethodAttributes.Family => "Protected",
            MethodAttributes.FamORAssem => "ProtectedInternal",
            MethodAttributes.Assembly => "Internal",
            MethodAttributes.FamANDAssem => "PrivateProtected",
            MethodAttributes.Private => "Private",
            _ => "PrivateScope"
        };

        foreach (var th in md.TypeDefinitions)
        {
            var td = md.GetTypeDefinition(th);
            var full = GetFullTypeName(td);
            if (full == "<Module>") continue;
            baseTypes[full] = td.BaseType.IsNil ? null : ResolveEntityTypeName(td.BaseType);
            typeVis[full] = (td.Attributes & TypeAttributes.VisibilityMask) switch
            {
                TypeAttributes.Public or TypeAttributes.NestedPublic => "Public",
                TypeAttributes.NestedFamily or TypeAttributes.NestedFamORAssem => "Protected",
                TypeAttributes.NotPublic or TypeAttributes.NestedAssembly => "Internal",
                _ => "Private"
            };

            var members = new Dictionary<string, List<TypeMemberInfo>>(StringComparer.Ordinal);
            foreach (var fh in td.GetFields())
            {
                var fd = md.GetFieldDefinition(fh);
                var fn = md.GetString(fd.Name);
                if (!members.TryGetValue(fn, out var list)) members[fn] = list = new();
                list.Add(new TypeMemberInfo(full, fn, "Field", FieldVis(fd.Attributes), false, false, false, -1));
            }
            foreach (var mh in td.GetMethods())
            {
                var m = md.GetMethodDefinition(mh);
                var mn = md.GetString(m.Name);
                int paramCount = -1;
                try
                {
                    paramCount = m.DecodeSignature(new SimpleSigProvider(), genericContext: null).ParameterTypes.Length;
                }
                catch { }
                if (!members.TryGetValue(mn, out var list)) members[mn] = list = new();
                list.Add(new TypeMemberInfo(full, mn, "Method", MethodVis(m.Attributes),
                    m.Attributes.HasFlag(MethodAttributes.Virtual),
                    m.Attributes.HasFlag(MethodAttributes.NewSlot),
                    m.Attributes.HasFlag(MethodAttributes.Final),
                    paramCount));
            }
            result[full] = members;
        }
        return result;
    }
}

static class HostAudit
{
    static readonly Dictionary<ushort, OpCode> OpMap = Utils.BuildOpCodes();

    public static int Run(string sts2Path, string targetPath, string label, bool strict)
    {
        Console.WriteLine($"=== HOST AUDIT: {label} ===");
        Console.WriteLine($"Target: {targetPath}");
        Console.WriteLine($"SHA-256: {Utils.Sha256(targetPath)}");

        var sts2Index = MetadataIndex.IndexAssembly(sts2Path, out var sts2Bases, out var sts2TypeVis);

        using var fs = File.OpenRead(targetPath);
        using var pe = new PEReader(fs);
        var md = pe.GetMetadataReader();

        string GetFullTypeName(TypeDefinition td)
        {
            var name = md.GetString(td.Name);
            var decl = td.GetDeclaringType();
            if (!decl.IsNil) return GetFullTypeName(md.GetTypeDefinition(decl)) + "+" + name;
            var ns = md.GetString(td.Namespace);
            return string.IsNullOrEmpty(ns) ? name : ns + "." + name;
        }

        string ResolveTypeRef(TypeReferenceHandle h, out string asmName)
        {
            var tr = md.GetTypeReference(h);
            var name = md.GetString(tr.Name);
            if (tr.ResolutionScope.Kind == HandleKind.TypeReference)
            {
                var parent = ResolveTypeRef((TypeReferenceHandle)tr.ResolutionScope, out asmName);
                return parent + "+" + name;
            }
            asmName = tr.ResolutionScope.Kind == HandleKind.AssemblyReference
                ? md.GetString(md.GetAssemblyReference((AssemblyReferenceHandle)tr.ResolutionScope).Name)
                : "";
            var ns = md.GetString(tr.Namespace);
            return string.IsNullOrEmpty(ns) ? name : ns + "." + name;
        }

        Console.WriteLine("  [Assembly Attributes]");
        foreach (var cah in md.GetAssemblyDefinition().GetCustomAttributes())
        {
            var ca = md.GetCustomAttribute(cah);
            string attrType = ca.Constructor.Kind switch
            {
                HandleKind.MemberReference => ResolveTypeRef((TypeReferenceHandle)md.GetMemberReference((MemberReferenceHandle)ca.Constructor).Parent, out _),
                HandleKind.MethodDefinition => GetFullTypeName(md.GetTypeDefinition(md.GetMethodDefinition((MethodDefinitionHandle)ca.Constructor).GetDeclaringType())),
                _ => ca.Constructor.Kind.ToString()
            };
            if (attrType.Contains("AssemblyMetadata") || attrType.Contains("InformationalVersion") || attrType.Contains("TargetFramework"))
            {
                var blob = md.GetBlobReader(ca.Value);
                if (blob.Length >= 2 && blob.ReadUInt16() == 1)
                {
                    try
                    {
                        var s1 = Utils.CleanString(blob.ReadSerializedString());
                        string? s2 = blob.RemainingBytes > 2 ? Utils.CleanString(blob.ReadSerializedString()) : null;
                        Console.WriteLine($"    {attrType}: {s1}" + (!string.IsNullOrEmpty(s2) ? $" = {s2}" : ""));
                    }
                    catch { Console.WriteLine($"    {attrType}"); }
                }
            }
        }

        TypeMemberInfo? LookupInSts2(string typeName, string memberName)
        {
            string? cur = typeName;
            int guard = 0;
            while (cur != null && guard++ < 20)
            {
                if (sts2Index.TryGetValue(cur, out var mdict) && mdict.TryGetValue(memberName, out var list))
                    return list.FirstOrDefault(x => x.Visibility == "Public") ?? list[0];
                sts2Bases.TryGetValue(cur, out cur);
            }
            return null;
        }

        var nonPublicSts2Refs = new List<(string MemberRef, string Kind, string TrueVis, string TypeVis)>();
        var reflectionRefs = new HashSet<string>();
        var harmonyRefs = new HashSet<string>();

        var mrInfo = new Dictionary<int, (string Asm, string Type, string Name, bool IsField)>();
        foreach (var mrh in md.MemberReferences)
        {
            var mr = md.GetMemberReference(mrh);
            var mname = md.GetString(mr.Name);
            string tname = "";
            string asm = "";
            if (mr.Parent.Kind == HandleKind.TypeReference)
                tname = ResolveTypeRef((TypeReferenceHandle)mr.Parent, out asm);
            else if (mr.Parent.Kind == HandleKind.TypeSpecification)
                tname = DecodeTypeSpecName(md, md.GetBlobReader(md.GetTypeSpecification((TypeSpecificationHandle)mr.Parent).Signature), out asm);

            var sigBlob = md.GetBlobReader(mr.Signature);
            byte header = sigBlob.ReadByte();
            bool isField = (header & 0x0F) == 0x06;
            mrInfo[MetadataTokens.GetRowNumber(mrh)] = (asm, tname, mname, isField);

            if (asm == "sts2" && !string.IsNullOrEmpty(tname))
            {
                var orig = LookupInSts2(tname, mname);
                sts2TypeVis.TryGetValue(tname, out var tvis);
                if (orig != null && orig.Visibility != "Public")
                    nonPublicSts2Refs.Add(($"{tname}.{mname}", orig.Kind, orig.Visibility, tvis ?? "?"));
                else if (orig == null && tvis != null && tvis != "Public")
                    nonPublicSts2Refs.Add(($"{tname}.{mname}", isField ? "Field" : "Method", "TypeNonPublic", tvis));
            }
            if (tname.Contains("System.Reflection") || (tname == "System.Type" && (mname.StartsWith("GetField") || mname.StartsWith("GetMethod") || mname.StartsWith("GetProperty") || mname == "GetType")))
                reflectionRefs.Add($"{tname}.{mname}");
            if (tname.Contains("Harmony") || asm.Contains("Harmony"))
                harmonyRefs.Add($"{tname}.{mname}");
        }

        Console.WriteLine($"  [Non-Public Original sts2.dll Members Referenced]: {nonPublicSts2Refs.Count}");
        var sensitiveKeys = new[] { "Rng", "Random", "Seed", "Draw", "Pile", "Move", "Intent", "Next", "Hidden", "Secret", "Impaled", "Skittish", "Transform", "Deck", "Pool", "Order", "Shuffle", "Encounter", "Event", "Relic", "Potion", "Trigger", "Latch", "Armed", "Gained", "Used" };
        var sensitive = nonPublicSts2Refs
            .Where(x => sensitiveKeys.Any(k => x.MemberRef.Contains(k, StringComparison.OrdinalIgnoreCase)))
            .Distinct()
            .OrderBy(x => x.MemberRef)
            .ToList();
        Console.WriteLine($"    Sensitive-keyword non-public sts2 refs ({sensitive.Count}):");
        foreach (var s in sensitive.Take(40))
            Console.WriteLine($"      [{s.TrueVis}/{s.Kind}] {s.MemberRef}");
        if (sensitive.Count > 40) Console.WriteLine($"      ... ({sensitive.Count - 40} more)");

        Console.WriteLine($"  [Runtime Reflection Calls ({reflectionRefs.Count})]: " + string.Join(", ", reflectionRefs.OrderBy(x => x).Take(20)));
        Console.WriteLine($"  [Harmony References ({harmonyRefs.Count})]: " + string.Join(", ", harmonyRefs.OrderBy(x => x).Take(20)));

        Console.WriteLine("  [Harmony Patches & IEnumerable Prefix Audit]");
        int byValEnumerableWarnings = 0;

        foreach (var th in md.TypeDefinitions)
        {
            var td = md.GetTypeDefinition(th);
            var fullType = GetFullTypeName(td);
            if (fullType == "<Module>") continue;

            bool typeHasHarmonyAttr = td.GetCustomAttributes().Any(cah => AttrName(md, cah, ResolveTypeRef, GetFullTypeName).Contains("Harmony"));

            foreach (var mh in td.GetMethods())
            {
                var m = md.GetMethodDefinition(mh);
                var mname = md.GetString(m.Name);
                bool methodHasHarmonyAttr = m.GetCustomAttributes().Any(cah => AttrName(md, cah, ResolveTypeRef, GetFullTypeName).Contains("Harmony"));
                bool isHarmonyCandidate = typeHasHarmonyAttr || methodHasHarmonyAttr ||
                    (fullType.Contains("Patch", StringComparison.OrdinalIgnoreCase) &&
                    (mname.EndsWith("Prefix") || mname.EndsWith("Postfix") || mname.EndsWith("Transpiler") || mname.EndsWith("Finalizer") || mname == "Prefix" || mname == "Postfix"));

                if (!isHarmonyCandidate) continue;

                var calls = new List<string>();
                if (m.RelativeVirtualAddress != 0)
                {
                    var body = pe.GetMethodBody(m.RelativeVirtualAddress);
                    var il = body.GetILBytes();
                    if (il != null)
                    {
                        for (int pos = 0; pos < il.Length;)
                        {
                            ushort key = il[pos++];
                            if (key == 0xfe && pos < il.Length) key = (ushort)(0xfe00 | il[pos++]);
                            if (!OpMap.TryGetValue(key, out var op)) break;

                            if (op.OperandType is OperandType.InlineMethod or OperandType.InlineField or OperandType.InlineTok)
                            {
                                if (pos + 4 <= il.Length)
                                {
                                    var handle = MetadataTokens.EntityHandle(BitConverter.ToInt32(il, pos));
                                    if (handle.Kind == HandleKind.MethodSpecification)
                                        handle = md.GetMethodSpecification((MethodSpecificationHandle)handle).Method;
                                    if (handle.Kind == HandleKind.MemberReference &&
                                        mrInfo.TryGetValue(MetadataTokens.GetRowNumber(handle), out var info))
                                    {
                                        calls.Add($"{info.Type}.{info.Name}");
                                    }
                                }
                            }
                            pos += op.OperandType switch
                            {
                                OperandType.InlineNone => 0,
                                OperandType.ShortInlineI or OperandType.ShortInlineVar or OperandType.ShortInlineBrTarget => 1,
                                OperandType.InlineVar => 2,
                                OperandType.InlineI8 or OperandType.InlineR => 8,
                                OperandType.InlineSwitch => pos + 4 <= il.Length ? 4 + BitConverter.ToInt32(il, pos) * 4 : il.Length,
                                _ => 4
                            };
                        }
                    }
                }

                var sig = m.DecodeSignature(new SimpleSigProvider(), genericContext: null);
                var paramNames = m.GetParameters().Select(ph => md.GetParameter(ph))
                    .Where(p => p.SequenceNumber > 0)
                    .ToDictionary(p => p.SequenceNumber, p => md.GetString(p.Name));
                var pList = sig.ParameterTypes.Select((pt, idx) =>
                    $"{pt} {(paramNames.TryGetValue(idx + 1, out var pn) ? pn : $"p{idx}")}").ToList();
                bool hasByValEnumerable = sig.ParameterTypes.Any(pt => pt.Contains("IEnumerable") && !pt.StartsWith("ref "));
                bool hasRefEnumerable = sig.ParameterTypes.Any(pt => pt.Contains("IEnumerable") && pt.StartsWith("ref "));
                bool enumerates = calls.Any(c => c.Contains("GetEnumerator") || c.Contains("ToArray") || c.Contains("ToList") || c.Contains("Enumerable."));
                bool touchesRng = calls.Any(c => c.Contains("Rng", StringComparison.OrdinalIgnoreCase) || c.Contains("Random", StringComparison.OrdinalIgnoreCase));
                string flag = "";
                if (hasByValEnumerable && enumerates)
                {
                    byValEnumerableWarnings++;
                    flag += " [!!WARN: BY-VAL IEnumerable ENUMERATED!!]";
                }
                if (hasRefEnumerable) flag += " [OK: ref IEnumerable]";
                if (touchesRng) flag += " [TOUCHES RNG]";
                Console.WriteLine($"    PATCH {fullType}.{mname}({string.Join(", ", pList)}){flag}");
            }
        }

        Console.WriteLine($"  [Summary] BY-VAL enumerated IEnumerable Harmony prefixes: {byValEnumerableWarnings}");
        return strict && byValEnumerableWarnings > 0 ? 1 : 0;
    }

    delegate string ResolveRefDelegate(TypeReferenceHandle h, out string asm);

    static string AttrName(MetadataReader md, CustomAttributeHandle cah, ResolveRefDelegate resolveRef, Func<TypeDefinition, string> fullDef)
    {
        var ca = md.GetCustomAttribute(cah);
        return ca.Constructor.Kind switch
        {
            HandleKind.MemberReference => md.GetMemberReference((MemberReferenceHandle)ca.Constructor).Parent.Kind == HandleKind.TypeReference
                ? resolveRef((TypeReferenceHandle)md.GetMemberReference((MemberReferenceHandle)ca.Constructor).Parent, out _) : "",
            HandleKind.MethodDefinition => fullDef(md.GetTypeDefinition(md.GetMethodDefinition((MethodDefinitionHandle)ca.Constructor).GetDeclaringType())),
            _ => ""
        };
    }

    static string DecodeTypeSpecName(MetadataReader md, BlobReader sig, out string asm)
    {
        asm = "";
        try
        {
            var code = (SignatureTypeCode)sig.ReadByte();
            if (code == SignatureTypeCode.GenericTypeInstance)
            {
                sig.ReadByte();
                var h = sig.ReadTypeHandle();
                if (h.Kind == HandleKind.TypeReference)
                {
                    var tr = md.GetTypeReference((TypeReferenceHandle)h);
                    asm = tr.ResolutionScope.Kind == HandleKind.AssemblyReference
                        ? md.GetString(md.GetAssemblyReference((AssemblyReferenceHandle)tr.ResolutionScope).Name) : "";
                    var ns = md.GetString(tr.Namespace);
                    return string.IsNullOrEmpty(ns) ? md.GetString(tr.Name) : ns + "." + md.GetString(tr.Name);
                }
            }
        }
        catch { }
        return "";
    }
}

sealed class SimpleSigProvider : ISignatureTypeProvider<string, object?>
{
    public string GetArrayType(string elementType, ArrayShape shape) => elementType + "[]";
    public string GetByReferenceType(string elementType) => "ref " + elementType;
    public string GetFunctionPointerType(MethodSignature<string> signature) => "fnptr";
    public string GetGenericInstantiation(string genericType, ImmutableArray<string> typeArguments) => $"{genericType}<{string.Join(",", typeArguments)}>";
    public string GetGenericMethodParameter(object? genericContext, int index) => $"!!{index}";
    public string GetGenericTypeParameter(object? genericContext, int index) => $"!{index}";
    public string GetModifiedType(string modifier, string unmodifiedType, bool isRequired) => unmodifiedType;
    public string GetPinnedType(string elementType) => elementType;
    public string GetPointerType(string elementType) => elementType + "*";
    public string GetPrimitiveType(PrimitiveTypeCode typeCode) => typeCode.ToString();
    public string GetSZArrayType(string elementType) => elementType + "[]";
    public string GetTypeFromDefinition(MetadataReader reader, TypeDefinitionHandle handle, byte rawTypeKind) => reader.GetString(reader.GetTypeDefinition(handle).Name);
    public string GetTypeFromReference(MetadataReader reader, TypeReferenceHandle handle, byte rawTypeKind) => reader.GetString(reader.GetTypeReference(handle).Name);
    public string GetTypeFromSpecification(MetadataReader reader, object? genericContext, TypeSpecificationHandle handle, byte rawTypeKind) => "TypeSpec";
}

static class SimDiff
{
    public static int Run(string sts2Path, string simCorePath, string label, bool strict)
    {
        Console.WriteLine($"=== SIM DIFF AUDIT: {label} ===");
        Console.WriteLine($"Original sts2.dll SHA-256: {Utils.Sha256(sts2Path)}");
        Console.WriteLine($"Sts2Sim.Core.dll  SHA-256: {Utils.Sha256(simCorePath)}");

        var sts2 = MetadataIndex.IndexAssembly(sts2Path, out _, out _);
        var sim = MetadataIndex.IndexAssembly(simCorePath, out var simBases, out _);

        Console.WriteLine("\n  [1. C# Member Hiding Audit in Sts2Sim.Core.dll (Same-Arity Base Virtual Shadowing)]");
        var ignoreMethods = new HashSet<string> { ".ctor", ".cctor", "ToString", "Equals", "GetHashCode", "Finalize", "<Clone>$", "get_EqualityContract", "PrintMembers", "Deconstruct" };
        var hidingBugs = new List<string>();

        foreach (var (fullType, members) in sim.OrderBy(k => k.Key))
        {
            if (fullType.Contains("<") || fullType.Contains("<>")) continue;
            var baseVirtuals = new Dictionary<(string Name, int Arity), string>();
            string? cur = simBases.GetValueOrDefault(fullType);
            int guard = 0;
            while (cur != null && guard++ < 15)
            {
                if (sim.TryGetValue(cur, out var bm))
                {
                    foreach (var (mn, mlist) in bm)
                    {
                        if (ignoreMethods.Contains(mn) || mn.StartsWith("<")) continue;
                        foreach (var m in mlist.Where(x => x.Kind == "Method" && x.IsVirtual && !x.IsFinal))
                            baseVirtuals.TryAdd((mn, m.ParamCount), cur);
                    }
                }
                cur = simBases.GetValueOrDefault(cur);
            }

            foreach (var (mn, mlist) in members)
            {
                if (ignoreMethods.Contains(mn) || mn.StartsWith("<")) continue;
                foreach (var m in mlist.Where(x => x.Kind == "Method"))
                {
                    if (!baseVirtuals.TryGetValue((mn, m.ParamCount), out var baseOwner)) continue;
                    if (!m.IsVirtual || m.IsNewSlot)
                        hidingBugs.Add($"{fullType}.{mn}/{m.ParamCount} (vis={m.Visibility}, virtual={m.IsVirtual}, newSlot={m.IsNewSlot}) HIDES virtual in {baseOwner}");
                }
            }
        }
        Console.WriteLine($"    Found {hidingBugs.Count} shadowed/hidden virtual members in Sts2Sim.Core.dll:");
        foreach (var b in hidingBugs) Console.WriteLine($"      [HIDING] {b}");

        static bool HasOverride(Dictionary<string, Dictionary<string, List<TypeMemberInfo>>> idx, string type, string method)
            => idx.TryGetValue(type, out var m) && m.TryGetValue(method, out var l) && l.Any(x => x.Kind == "Method");

        Console.WriteLine("\n  [2. PowerModel DisplayAmount Override Diff]");
        var origPowers = sts2.Keys.Where(k => k.StartsWith("MegaCrit.Sts2.Core.Models.Powers.") && !k.Contains("+") && !k.Contains("<"))
            .ToDictionary(k => k["MegaCrit.Sts2.Core.Models.Powers.".Length..], k => k);
        var simPowers = sim.Keys.Where(k => k.StartsWith("Sts2Sim.Core.Models.Powers.") && !k.Contains("+") && !k.Contains("<"))
            .ToDictionary(k => k["Sts2Sim.Core.Models.Powers.".Length..], k => k);

        var missingPowerDisplay = origPowers.Keys.Intersect(simPowers.Keys).OrderBy(x => x)
            .Where(name => HasOverride(sts2, origPowers[name], "get_DisplayAmount") && !HasOverride(sim, simPowers[name], "get_DisplayAmount"))
            .ToList();
        Console.WriteLine($"    Missing PowerModel.DisplayAmount overrides ({missingPowerDisplay.Count}): {string.Join(", ", missingPowerDisplay)}");

        Console.WriteLine("\n  [3. RelicModel DisplayAmount Override Diff]");
        bool baseHasRelicDisplay = HasOverride(sim, "Sts2Sim.Core.Models.RelicModel", "get_DisplayAmount");
        Console.WriteLine($"    RelicModel base get_DisplayAmount present: {baseHasRelicDisplay}");
        var origRelics = sts2.Keys.Where(k => k.StartsWith("MegaCrit.Sts2.Core.Models.Relics.") && !k.Contains("+") && !k.Contains("<"))
            .ToDictionary(k => k["MegaCrit.Sts2.Core.Models.Relics.".Length..], k => k);
        var simRelics = sim.Keys.Where(k => k.StartsWith("Sts2Sim.Core.Models.Relics.") && !k.Contains("+") && !k.Contains("<"))
            .ToDictionary(k => k["Sts2Sim.Core.Models.Relics.".Length..], k => k);

        var missingRelicDisplay = origRelics.Keys.Intersect(simRelics.Keys).OrderBy(x => x)
            .Where(name => HasOverride(sts2, origRelics[name], "get_DisplayAmount") && !HasOverride(sim, simRelics[name], "get_DisplayAmount"))
            .ToList();
        Console.WriteLine($"    Missing RelicModel.DisplayAmount overrides ({missingRelicDisplay.Count}): {string.Join(", ", missingRelicDisplay)}");

        Console.WriteLine("\n  [4. CardModel Special GainsBlock Override Check]");
        var origCards = sts2.Keys.Where(k => k.StartsWith("MegaCrit.Sts2.Core.Models.Cards.") && !k.Contains("+") && !k.Contains("<"))
            .ToDictionary(k => k["MegaCrit.Sts2.Core.Models.Cards.".Length..], k => k);
        var simCards = sim.Keys.Where(k => k.StartsWith("Sts2Sim.Core.Models.Cards.") && !k.Contains("+") && !k.Contains("<"))
            .ToDictionary(k => k["Sts2Sim.Core.Models.Cards.".Length..], k => k);
        var specialBlockCards = new[] { "Fisticuffs", "Mimic" };
        var missingSpecialGainsBlock = specialBlockCards
            .Where(c => origCards.ContainsKey(c) && simCards.ContainsKey(c) && !HasOverride(sim, simCards[c], "get_GainsBlock"))
            .ToList();
        Console.WriteLine($"    Missing special GainsBlock overrides (Fisticuffs/Mimic) ({missingSpecialGainsBlock.Count}): {string.Join(", ", missingSpecialGainsBlock)}");

        int failures = hidingBugs.Count + missingPowerDisplay.Count + (baseHasRelicDisplay ? 0 : 1) + missingRelicDisplay.Count + missingSpecialGainsBlock.Count;
        Console.WriteLine($"\n  [Summary] Strict failure count: {failures}");
        return strict && failures > 0 ? 1 : 0;
    }
}

static class ProbeCheck
{
    public static int Run(string simCorePath, string? probePath, bool strict)
    {
        Console.WriteLine("=== LIVE REFLECTION PROBE CONTRACT CHECK ===");
        Console.WriteLine($"Sts2Sim.Core.dll: {simCorePath} (SHA={Utils.Sha256(simCorePath)})");
        var dir = Path.GetDirectoryName(Path.GetFullPath(simCorePath))!;
        AssemblyLoadContext.Default.Resolving += (ctx, name) =>
        {
            var p = Path.Combine(dir, name.Name + ".dll");
            return File.Exists(p) ? ctx.LoadFromAssemblyPath(p) : null;
        };
        var core = AssemblyLoadContext.Default.LoadFromAssemblyPath(Path.GetFullPath(simCorePath));

        int failures = 0;
        var cardModel = core.GetType("Sts2Sim.Core.Models.CardModel", throwOnError: true)!;
        var emberProp = cardModel.GetProperty("ShowsEmberCostUpgrade");
        Console.WriteLine($"  CardModel.ShowsEmberCostUpgrade: {(emberProp != null ? "PRESENT" : "MISSING")}");

        var monsterModel = core.GetType("Sts2Sim.Core.Models.MonsterModel", throwOnError: true)!;
        var pvi = monsterModel.GetProperty("PlayerVisibleIntents");
        Console.WriteLine($"  MonsterModel.PlayerVisibleIntents: {(pvi != null ? "PRESENT" : "MISSING")}");

        var relicModel = core.GetType("Sts2Sim.Core.Models.RelicModel", throwOnError: true)!;
        var relicDisplay = relicModel.GetProperty("DisplayAmount");
        Console.WriteLine($"  RelicModel.DisplayAmount: {(relicDisplay != null ? $"PRESENT (virtual={relicDisplay.GetMethod?.IsVirtual})" : "MISSING")}");

        var abstractModel = core.GetType("Sts2Sim.Core.Models.AbstractModel", throwOnError: true)!;
        foreach (var methodName in new[] { "ModifyGoldGained", "AfterGoldGained" })
        {
            var foundByPublic = new List<string>();
            var foundByAll = new List<string>();
            foreach (var t in core.GetTypes().Where(t => !t.IsAbstract && relicModel.IsAssignableFrom(t)))
            {
                var mp = t.GetMethod(methodName);
                if (mp != null && mp.DeclaringType != abstractModel && mp.DeclaringType != relicModel)
                    foundByPublic.Add(t.Name);
                var ma = t.GetMethod(methodName, BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance);
                if (ma != null && ma.DeclaringType != abstractModel && ma.DeclaringType != relicModel)
                    foundByAll.Add(t.Name);
            }
            var missed = foundByAll.Except(foundByPublic).OrderBy(x => x).ToList();
            Console.WriteLine($"  LockstepRewards.{methodName} public overrides ({foundByPublic.Count}): {string.Join(", ", foundByPublic.OrderBy(x => x))}");
            if (missed.Count > 0)
            {
                failures++;
                Console.WriteLine($"    [!!BUG!!] Missed non-public overrides ({missed.Count}): {string.Join(", ", missed)}");
            }
        }

        if (probePath != null && File.Exists(probePath))
        {
            Console.WriteLine($"  PolicyProbe.dll: {probePath} (SHA={Utils.Sha256(probePath)})");
            using var fs = File.OpenRead(probePath);
            using var pe = new PEReader(fs);
            var md = pe.GetMetadataReader();
            var mrefs = md.MemberReferences.Select(h => md.GetString(md.GetMemberReference(h).Name)).ToHashSet();
            var userStrings = new HashSet<string>();
            var handle = MetadataTokens.UserStringHandle(1);
            var heapSize = md.GetHeapSize(HeapIndex.UserString);
            while (MetadataTokens.GetHeapOffset(handle) < heapSize)
            {
                try { userStrings.Add(md.GetUserString(handle)); } catch { }
                handle = md.GetNextHandle(handle);
                if (handle.IsNil) break;
            }
            bool bindsPlayerVisibleIntents = mrefs.Contains("get_PlayerVisibleIntents") ||
                (mrefs.Contains("GetProperty") && userStrings.Contains("PlayerVisibleIntents"));
            bool handlesPolicyClosed = md.TypeDefinitions.Select(h => md.GetString(md.GetTypeDefinition(h).Name)).Contains("PolicyClosedException");
            Console.WriteLine($"    Binds PlayerVisibleIntents (direct or reflection): {bindsPlayerVisibleIntents}");
            Console.WriteLine($"    Defines PolicyClosedException (clean stdin EOF): {handlesPolicyClosed}");
            if (!bindsPlayerVisibleIntents || !handlesPolicyClosed) failures++;
        }

        Console.WriteLine($"  [Summary] Strict failure count: {failures}");
        return strict && failures > 0 ? 1 : 0;
    }
}

static class PandoraCheck
{
    public static int Run(string driverDll, string depDir, string gameDir, bool strict)
    {
        Console.WriteLine("=== RUNTIME REFLECTION PANDORA & IENUMERABLE PREFIX CHECK ===");
        Console.WriteLine($"Driver: {driverDll} (SHA={Utils.Sha256(driverDll)})");
        var directories = new[] { Path.GetFullPath(depDir), Path.GetFullPath(gameDir) };
        AssemblyLoadContext.Default.Resolving += (context, name) =>
        {
            foreach (string directory in directories)
            {
                string file = Path.Combine(directory, name.Name + ".dll");
                if (File.Exists(file)) return context.LoadFromAssemblyPath(file);
            }
            return null;
        };
        Assembly assembly = AssemblyLoadContext.Default.LoadFromAssemblyPath(Path.GetFullPath(driverDll));
        Type hostType = assembly.GetType("SpireHost.Driver.HostSession", throwOnError: true)!;
        Type prefixType = assembly.GetType("SpireHost.Driver.DrawPileKnowledgePatches", throwOnError: true)!;

        int failures = 0;
        foreach (string methodName in new[] { "CmdAddPrefix", "TransformPrefix", "UpgradePrefix" })
        {
            MethodInfo? m = prefixType.GetMethod(methodName, BindingFlags.NonPublic | BindingFlags.Static);
            bool byRef = m != null && m.GetParameters()[0].ParameterType.IsByRef;
            Console.WriteLine($"  {methodName}: present={m != null}, param0={m?.GetParameters()[0].ParameterType.Name}, isByRef={byRef}");
            if (!byRef) failures++;
        }

        const BindingFlags privateInstance = BindingFlags.Instance | BindingFlags.NonPublic;
        FieldInfo driverField = hostType.GetField("_driver", privateInstance)!;
        FieldInfo contextField = driverField.FieldType.GetField("_ctx", privateInstance)!;
        object host = RuntimeHelpers.GetUninitializedObject(hostType);
        object driver = RuntimeHelpers.GetUninitializedObject(driverField.FieldType);
        contextField.SetValue(driver, RuntimeHelpers.GetUninitializedObject(contextField.FieldType));
        driverField.SetValue(host, driver);
        hostType.GetProperty("Current")!.GetSetMethod(nonPublic: true)!.Invoke(null, [host]);

        MethodInfo prefix = prefixType.GetMethod("TransformPrefix", BindingFlags.NonPublic | BindingFlags.Static)!;
        Type sequence = prefix.GetParameters()[0].ParameterType;
        if (sequence.IsByRef) sequence = sequence.GetElementType()!;
        Type element = sequence.GetGenericArguments()[0];
        object lazy = Activator.CreateInstance(typeof(CountingEnumerable<>).MakeGenericType(element), 8)!;
        object?[] callArgs = [lazy, null];
        prefix.Invoke(null, callArgs);
        int afterObserver = (int)lazy.GetType().GetProperty("Yields")!.GetValue(lazy)!;
        int entries = 0;
        foreach (object? _ in (IEnumerable)callArgs[0]!) entries++;
        int afterBody = (int)lazy.GetType().GetProperty("Yields")!.GetValue(lazy)!;
        Console.WriteLine($"  TransformPrefix runtime test: observerYields={afterObserver}, totalYields={afterBody}, bodyEntries={entries}");
        if (afterObserver != 8 || afterBody != 8 || entries != 8) failures++;

        Console.WriteLine($"  [Summary] Strict failure count: {failures}");
        return strict && failures > 0 ? 1 : 0;
    }

    sealed class CountingEnumerable<T>(int count) : IEnumerable<T>
    {
        public int Yields { get; private set; }
        public IEnumerator<T> GetEnumerator()
        {
            for (int i = 0; i < count; i++)
            {
                Yields++;
                yield return (T)RuntimeHelpers.GetUninitializedObject(typeof(T));
            }
        }
        IEnumerator IEnumerable.GetEnumerator() => GetEnumerator();
    }
}
