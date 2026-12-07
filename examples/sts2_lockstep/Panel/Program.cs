using System.Buffers.Binary;
using System.IO.Hashing;
using System.Security.Cryptography;
using System.Text;

const string alphabet = "0123456789ABCDEFGHJKLMNPQRSTUVWXYZ";
static string Fingerprint(string raw)
{
    string text = raw.ToUpperInvariant().Replace('O', '0').Replace('I', '1').Trim();
    if (text.Length != 12 || text.Any(ch => !alphabet.Contains(ch)))
        throw new InvalidDataException("Expected a canonical modern game seed.");
    ulong id = XxHash64.HashToUInt64(Encoding.UTF8.GetBytes(text));
    Span<byte> buffer = stackalloc byte[8];
    BinaryPrimitives.WriteUInt64BigEndian(buffer, id);
    return Convert.ToHexString(SHA256.HashData(buffer));
}

static void WriteNew(string path, IEnumerable<string> lines)
{
    using var file = new FileStream(path, FileMode.CreateNew, FileAccess.Write);
    using var writer = new StreamWriter(file, new UTF8Encoding(false)) {NewLine = "\n"};
    foreach (string line in lines) writer.WriteLine(line);
}

if (args.Length == 3 && args[0] == "exclude")
{
    var fingerprints = File.ReadLines(args[1]).Select(Fingerprint).Distinct().Order().ToArray();
    WriteNew(args[2], fingerprints);
    Console.WriteLine($"Excluded {fingerprints.Length} distinct game RNG identities.");
}
else throw new ArgumentException("exclude seeds.txt fingerprints.txt");
