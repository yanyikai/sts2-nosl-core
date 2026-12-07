using System;
using System.Collections.Concurrent;
using System.Globalization;
using System.IO;
using System.IO.Compression;
using System.Text;
using System.Text.Json.Nodes;
using System.Threading;

namespace SpireTrace.Recorder;

/// <summary>
/// Pure-local, single-background-thread JSONL writer with atomic gzip finalization.
/// Zero network I/O, zero main-thread blocking. Flushes every line to .jsonl.tmp so even
/// hard crashes never lose recorded combat steps; on run end, compresses to a clear semantic
/// .jsonl.gz filename inside the local runs directory.
/// </summary>
public sealed class RunWriter : IDisposable
{
    private enum OpKind { StartRun, AppendLine, FinishRun }

    private sealed class WriteItem
    {
        public OpKind Kind;
        public string RunId = "";
        public string Line = "";
        public string FinalStem = "";
    }

    private static readonly UTF8Encoding s_utf8 = new UTF8Encoding(false);
    private readonly BlockingCollection<WriteItem> _queue = new BlockingCollection<WriteItem>(4096);
    private readonly Thread _worker;
    private readonly string _runsDir;

    private string? _activeRunId;
    private string? _activeTmpPath;
    private StreamWriter? _activeStream;
    private bool _disposed;

    public string RunsDir => _runsDir;
    public Action<string>? OnFileSaved;

    public RunWriter(string runsDir)
    {
        _runsDir = runsDir;
        Directory.CreateDirectory(_runsDir);
        EnsureHelpReadme();
        _worker = new Thread(WorkerLoop)
        {
            IsBackground = true,
            Name = "SpireTraceWriter",
        };
        _worker.Start();
    }

    public void StartRun(string runId, JsonObject runStartRecord)
    {
        TryEnqueue(new WriteItem
        {
            Kind = OpKind.StartRun,
            RunId = runId,
            Line = runStartRecord.ToJsonString(),
        });
    }

    public void Append(JsonObject record)
    {
        TryEnqueue(new WriteItem
        {
            Kind = OpKind.AppendLine,
            Line = record.ToJsonString(),
        });
    }

    public void FinishRun(string runId, JsonObject runEndRecord, string finalStem)
    {
        TryEnqueue(new WriteItem
        {
            Kind = OpKind.FinishRun,
            RunId = runId,
            Line = runEndRecord.ToJsonString(),
            FinalStem = SanitizeStem(finalStem),
        });
    }

    private void TryEnqueue(WriteItem item)
    {
        if (_disposed || _queue.IsAddingCompleted) return;
        try
        {
            _queue.Add(item);
        }
        catch (InvalidOperationException) { }
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        try
        {
            _queue.CompleteAdding();
            _worker.Join(millisecondsTimeout: 3000);
        }
        catch { }
        finally
        {
            CloseActive(finalizeAsExit: true);
            try { _queue.Dispose(); } catch { }
        }
    }

    private void WorkerLoop()
    {
        try
        {
            foreach (WriteItem item in _queue.GetConsumingEnumerable())
            {
                try
                {
                    switch (item.Kind)
                    {
                        case OpKind.StartRun:
                            CloseActive(finalizeAsExit: true);
                            OpenNew(item.RunId, item.Line);
                            break;
                        case OpKind.AppendLine:
                            WriteLine(item.Line);
                            break;
                        case OpKind.FinishRun:
                            WriteLine(item.Line);
                            FinalizeRun(item.FinalStem);
                            break;
                    }
                }
                catch (Exception ex)
                {
                    Log.Error("RunWriter item failed: " + ex.Message);
                }
            }
        }
        catch (Exception ex)
        {
            Log.Error("RunWriter worker loop error: " + ex.Message);
        }
        finally
        {
            CloseActive(finalizeAsExit: true);
        }
    }

    private void OpenNew(string runId, string firstLine)
    {
        Directory.CreateDirectory(_runsDir);
        string safeId = SanitizeStem(runId);
        _activeRunId = runId;
        _activeTmpPath = Path.Combine(_runsDir, safeId + ".jsonl.tmp");
        _activeStream = new StreamWriter(
            new FileStream(_activeTmpPath, FileMode.Create, FileAccess.Write, FileShare.Read),
            s_utf8)
        {
            AutoFlush = true,
        };
        _activeStream.WriteLine(firstLine);
        Log.Info($"RunWriter opened: {_activeTmpPath}");
    }

    private void WriteLine(string line)
    {
        if (_activeStream == null || string.IsNullOrEmpty(line)) return;
        _activeStream.WriteLine(line);
    }

    private void FinalizeRun(string finalStem)
    {
        if (_activeStream == null || string.IsNullOrEmpty(_activeTmpPath))
        {
            return;
        }
        string tmp = _activeTmpPath;
        try
        {
            _activeStream.Flush();
            _activeStream.Dispose();
        }
        catch { }
        _activeStream = null;
        _activeTmpPath = null;
        _activeRunId = null;

        if (!File.Exists(tmp)) return;

        try
        {
            string stem = string.IsNullOrWhiteSpace(finalStem)
                ? Path.GetFileNameWithoutExtension(Path.GetFileNameWithoutExtension(tmp))
                : finalStem;
            string gzPath = UniquePath(Path.Combine(_runsDir, stem + ".jsonl.gz"));
            using (FileStream src = new FileStream(tmp, FileMode.Open, FileAccess.Read, FileShare.Read))
            using (FileStream dst = new FileStream(gzPath, FileMode.Create, FileAccess.Write, FileShare.None))
            using (GZipStream gz = new GZipStream(dst, CompressionLevel.Optimal))
            {
                src.CopyTo(gz);
            }
            FileInfo info = new FileInfo(gzPath);
            if (info.Exists && info.Length > 0)
            {
                try { File.Delete(tmp); } catch { }
                Log.Info($"RunWriter finalized: {gzPath} ({info.Length:N0} bytes)");
                try { OnFileSaved?.Invoke(Path.GetFileName(gzPath)); } catch { }
            }
        }
        catch (Exception ex)
        {
            Log.Error($"RunWriter gzip failed (raw .tmp kept at {tmp}): {ex.Message}");
        }
    }

    private void CloseActive(bool finalizeAsExit)
    {
        if (_activeStream == null) return;
        if (finalizeAsExit && !string.IsNullOrEmpty(_activeRunId))
        {
            string fallbackStem = _activeRunId + "_PARTIAL";
            FinalizeRun(fallbackStem);
            return;
        }
        try { _activeStream.Dispose(); } catch { }
        _activeStream = null;
        _activeTmpPath = null;
        _activeRunId = null;
    }

    private static string UniquePath(string path)
    {
        if (!File.Exists(path)) return path;
        string dir = Path.GetDirectoryName(path) ?? "";
        string name = Path.GetFileName(path);
        string ext = name.EndsWith(".jsonl.gz", StringComparison.OrdinalIgnoreCase) ? ".jsonl.gz" : Path.GetExtension(name);
        string baseName = name.Substring(0, name.Length - ext.Length);
        for (int i = 2; i < 1000; i++)
        {
            string candidate = Path.Combine(dir, $"{baseName}_{i}{ext}");
            if (!File.Exists(candidate)) return candidate;
        }
        return Path.Combine(dir, $"{baseName}_{DateTime.UtcNow:HHmmssfff}{ext}");
    }

    private static string SanitizeStem(string raw)
    {
        StringBuilder sb = new StringBuilder(raw.Length);
        foreach (char ch in raw)
        {
            if (char.IsLetterOrDigit(ch) || ch == '_' || ch == '-')
            {
                sb.Append(ch);
            }
            else if (ch == ' ')
            {
                sb.Append('_');
            }
        }
        return sb.Length > 0 ? sb.ToString() : "run_" + DateTime.UtcNow.ToString("yyyyMMdd_HHmmss", CultureInfo.InvariantCulture);
    }

    private void EnsureHelpReadme()
    {
        try
        {
            string helpPath = Path.Combine(_runsDir, "README_HOW_TO_SEND.txt");
            if (File.Exists(helpPath)) return;
            string text =
                "SpireTrace — 纯本地对局录谱目录 / Local Run & Combat Recordings\r\n" +
                "=================================================================\r\n" +
                "1. 本 Mod 绝无任何网络请求或自动上传行为，所有数据仅保存在本目录。\r\n" +
                "2. 每完成或退出一局单人标准对局，会生成一个 .jsonl.gz 文件（体积通常 0.5–2 MB）。\r\n" +
                "3. 只需把想分享的 .jsonl.gz 文件直接发送给研究员/合作者即可。\r\n" +
                "4. 游戏内快捷键：F9 一键打开本目录，F8 隐藏/显示角落状态提示。\r\n" +
                "\r\n" +
                "This mod performs ZERO network I/O or uploads. All traces are saved locally as .jsonl.gz files.\r\n" +
                "In-game hotkeys: F9 opens this folder, F8 toggles the corner badge.\r\n";
            File.WriteAllText(helpPath, text, s_utf8);
        }
        catch { }
    }
}
