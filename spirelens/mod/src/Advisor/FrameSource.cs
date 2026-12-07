using System;
using System.IO;
using System.Security.Cryptography;
using SpireLens.Game;
using SpireHost.Driver;
using SpireHost.Obs.Encoding;
using SpireHost.Obs.Schema;
using SpireHost.Obs.Vocab;

namespace SpireLens.Advisor;

/// <summary>
/// Read-only public observation encoder (reused MIT HostSrc) aligned with v0.114.0 vocab/catalog
/// and full v2.2 Calc5/6 public flags (134216475), failing closed on KnownDrawPositions unless
/// all 14 Pandora-safe draw-knowledge hooks are installed.
/// </summary>
public sealed class FrameSource
{
    public const int DefaultResetFlags = 134216475; // full v2.2 public flags (Calc3..6 + PublicV2 + StructuredRefs)

    public readonly VocabSet Vocab;
    public readonly int CatalogHash;
    public readonly ObsEncoder Encoder;
    public readonly ObsEncoder ClassProvider;
    public int EffectiveResetFlags { get; private set; }

    public FrameSource(string vocabDir, string gameVersion)
    {
        string vp = Path.Combine(vocabDir, "vocab.json");
        string cp = Path.Combine(vocabDir, "catalog.json");
        Vocab = VocabSet.FromJson(CanonicalJson.ParseFile(vp));
        object? catalog = CanonicalJson.ParseFile(cp);
        CatalogHash = CanonicalJson.Hash(catalog);
        if (!string.IsNullOrEmpty(gameVersion) && !string.Equals(Vocab.GameVersion, gameVersion, StringComparison.OrdinalIgnoreCase))
        {
            Log.Warn($"SpireLens vocab {Vocab.GameVersion} != game {gameVersion}; continuing with <UNK> fallback.");
        }
        Templates tpl = new Templates();
        EffectiveResetFlags = SanitizeFlags(DefaultResetFlags);
        Encoder = new ObsEncoder(Vocab, tpl)
        {
            CatalogHash = CatalogHash,
            Options = EncoderOptions.FromResetFlags(EffectiveResetFlags, 0, -1),
        };
        ClassProvider = new ObsEncoder(Vocab, tpl) { CatalogHash = CatalogHash };
    }

    public uint VocabHash => unchecked((uint)Vocab.Hash);

    private static int SanitizeFlags(int flags)
    {
        if (!DrawKnowledgeTracker.IsFullyInstalled)
        {
            flags &= ~ResetFlag.KnownDrawPositions;
        }
        return flags;
    }

    public byte[] Encode(Decision d, int episodeId, int stepId, int autoSteps)
    {
        if (!DrawKnowledgeTracker.IsFullyInstalled)
        {
            Encoder.Options.KnownDrawPositions = false;
            d.Episode?.DrawKnowledge.Clear();
        }
        Encoder.EncodeDecision(d, episodeId, stepId, autoSteps);
        return Encoder.Payload.ToArray();
    }

    public static ulong ContentHash(byte[] frame)
    {
        ulong h = 14695981039346656037UL;
        for (int i = 0; i < frame.Length; i++)
        {
            int word = i >> 2;
            if (word == Hd.EpisodeId || word == Hd.StepId || word == Hd.AutoSteps || word == Hd.HostUs)
            {
                continue;
            }
            h ^= frame[i];
            h *= 1099511628211UL;
        }
        return h;
    }

    public static string CanonicalFingerprint(byte[] frame)
    {
        if (frame == null || frame.Length == 0) return "";
        byte[] copy = (byte[])frame.Clone();
        int[] volatileWords = { Hd.EpisodeId, Hd.StepId, Hd.AutoSteps, Hd.HostUs };
        foreach (int w in volatileWords)
        {
            int off = w * 4;
            if (off + 4 <= copy.Length)
            {
                copy[off] = 0;
                copy[off + 1] = 0;
                copy[off + 2] = 0;
                copy[off + 3] = 0;
            }
        }
        byte[] hash = SHA256.HashData(copy);
        return Convert.ToHexString(hash, 0, 12).ToLowerInvariant();
    }
}
