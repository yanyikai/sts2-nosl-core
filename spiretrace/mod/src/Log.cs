using System;
using System.IO;
using System.Text;

namespace SpireTrace;

public static class Log
{
    private static readonly object _lock = new object();
    private static StreamWriter? _writer;
    public static string Dir { get; private set; } = "";

    public static void Open(string dir)
    {
        Dir = dir;
        try
        {
            Directory.CreateDirectory(dir);
            string path = Path.Combine(dir, "spiretrace.log");
            _writer = new StreamWriter(
                new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.ReadWrite),
                new UTF8Encoding(false))
            {
                AutoFlush = true,
            };
        }
        catch
        {
            _writer = null;
        }
    }

    public static void Info(string msg) => Write("INFO", msg);
    public static void Warn(string msg) => Write("WARN", msg);
    public static void Error(string msg) => Write("ERR ", msg);

    private static void Write(string lvl, string msg)
    {
        string line = $"{DateTime.Now:HH:mm:ss.fff} [{lvl}] {msg}";
        lock (_lock)
        {
            try { _writer?.WriteLine(line); } catch { }
        }
    }
}
