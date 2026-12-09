using System;
using System.Buffers.Binary;
using System.IO;
using System.Net.Sockets;
using System.Text;
using System.Text.Json.Nodes;
using System.Threading;

namespace SpireLens.Net;

public sealed class LensRequest
{
    public JsonObject Header = new JsonObject();
    public byte[] Frame = Array.Empty<byte>();
    public long Serial;
}

/// <summary>
/// Non-blocking background TCP client speaking SpireLens's [u32 N][u32 J][JSON][OBS frame] protocol
/// on 127.0.0.1:47820. Never blocks the Godot main thread; newer decision frames supersede unsent ones.
/// </summary>
public sealed class LensClient : IDisposable
{
    private readonly string _host;
    private readonly int _port;
    private readonly Thread _thread;
    private readonly object _lock = new object();
    private readonly AutoResetEvent _wake = new AutoResetEvent(false);
    private readonly CancellationTokenSource _cts = new CancellationTokenSource();

    private TcpClient? _activeTcp;
    private LensRequest? _pending;
    private string? _pendingResetGame;
    private byte[]? _locHeaderUtf8;
    private bool _locDirty;
    private JsonObject? _reply;
    private JsonObject? _completedReply;
    private long _latestSerial;
    private long _resetGeneration;
    private long _connectionEpoch;
    public long ConnectionEpoch => Interlocked.Read(ref _connectionEpoch);
    public bool HasReply { get { lock (_lock) return _reply != null; } }
    public bool HasOutstandingFrame { get { lock (_lock) return _pending != null || _reply != null; } }
    private volatile bool _stop;
    private int _disposed;

    public volatile bool Connected;
    public volatile string Status = "正在连接本地 SpireLens 服务...";
    public volatile JsonObject? Hello;

    private static string T(string zh, string en) => Decisions.Labels.Chinese ? zh : en;

    public LensClient(string host, int port)
    {
        _host = host;
        _port = port;
        Status = T("正在连接本地 SpireLens 服务...", "Connecting to local SpireLens server...");
        _thread = new Thread(() =>
        {
            try { Run(); }
            finally
            {
                // Join has a bounded timeout. Never dispose handles while the worker is using them.
                _wake.Dispose();
                _cts.Dispose();
            }
        }) { IsBackground = true, Name = "SpireLens.net" };
        _thread.Start();
    }

    public void SetLocPayload(JsonObject syncLocHeader)
    {
        if (_stop) return;
        byte[] utf8 = Encoding.UTF8.GetBytes(syncLocHeader.ToJsonString());
        lock (_lock)
        {
            _locHeaderUtf8 = utf8;
            _locDirty = true;
        }
        try { _wake.Set(); } catch (ObjectDisposedException) { }
    }

    public void PostReset(string gameId)
    {
        if (_stop) return;
        lock (_lock)
        {
            _pendingResetGame = gameId;
            _resetGeneration++;
            InvalidateLocked();
        }
        try { _wake.Set(); } catch (ObjectDisposedException) { }
    }

    public void Post(LensRequest req)
    {
        if (_stop) return;
        lock (_lock)
        {
            _latestSerial = req.Serial;
            _pending = req;
            _reply = _completedReply = null;
        }
        try { _wake.Set(); } catch (ObjectDisposedException) { }
    }

    // Discard queued work and invalidate in-flight responses, without losing an unacknowledged reset.
    public void Invalidate()
    {
        lock (_lock) InvalidateLocked();
    }

    private void InvalidateLocked()
    {
        _latestSerial = 0;
        _pending = null;
        _reply = _completedReply = null;
    }

    public JsonObject? TakeReply(out long serial)
    {
        lock (_lock)
        {
            JsonObject? r = _reply;
            serial = _latestSerial;
            _reply = _completedReply;
            _completedReply = null;
            return r;
        }
    }

    private void Run()
    {
        while (!_stop)
        {
            try
            {
                using TcpClient tcp = new TcpClient { NoDelay = true };
                lock (_lock)
                {
                    if (_stop) break;
                    _activeTcp = tcp;
                }
                try
                {
                    using CancellationTokenSource connectCts = CancellationTokenSource.CreateLinkedTokenSource(_cts.Token);
                    connectCts.CancelAfter(3000);
                    tcp.ConnectAsync(_host.Trim(), _port, connectCts.Token).AsTask().GetAwaiter().GetResult();

                    using NetworkStream stream = tcp.GetStream();
                    stream.ReadTimeout = 30000;
                    stream.WriteTimeout = 5000;

                    JsonObject helloReq = new JsonObject
                    {
                        ["op"] = "hello",
                        ["client"] = "SpireLens/" + Entry.Version,
                    };
                    JsonObject hello = Exchange(stream, helloReq, Array.Empty<byte>());
                    Hello = hello;

                    // Immediately push official live game localization tables on every fresh connection
                    byte[]? initLoc;
                    lock (_lock)
                    {
                        initLoc = _locHeaderUtf8;
                        _locDirty = false;
                    }
                    if (initLoc != null && initLoc.Length > 0)
                    {
                        RequireAck(ExchangeRawHeader(stream, initLoc, Array.Empty<byte>()), "sync_loc");
                    }

                    Interlocked.Increment(ref _connectionEpoch);
                    Connected = true;
                    string mode = hello["slots"]?["mode"]?.GetValue<string>() ?? "pure_coach";
                    Status = mode == "dual_slot"
                        ? T("已连接 · 双槽位模式", "Connected · Dual-Slot")
                        : T("已连接 · 纯教练模式", "Connected · Pure-Coach");
                    Log.Info($"SpireLens TCP connected to {_host}:{_port} ({Status})");

                    while (!_stop)
                    {
                        byte[]? dirtyLoc = null;
                        string? resetGame;
                        long resetGeneration;
                        LensRequest? req;
                        lock (_lock)
                        {
                            if (_locDirty)
                            {
                                dirtyLoc = _locHeaderUtf8;
                                _locDirty = false;
                            }
                            // Both commands remain queued until acknowledged. A reconnect retries
                            // localization, then reset, before the newest infer can leave this queue.
                            resetGame = _pendingResetGame;
                            resetGeneration = _resetGeneration;
                            req = _pending;
                        }
                        if (dirtyLoc != null)
                        {
                            RequireAck(ExchangeRawHeader(stream, dirtyLoc, Array.Empty<byte>()), "sync_loc");
                        }
                        if (resetGame != null)
                        {
                            JsonObject ack = Exchange(stream, new JsonObject
                            {
                                ["op"] = "reset",
                                ["game"] = resetGame,
                            }, Array.Empty<byte>());
                            RequireAck(ack, "reset");
                            if (ack["game"]?.GetValue<string>() != resetGame)
                                throw new InvalidDataException("Unexpected reset game");
                            lock (_lock)
                            {
                                if (_resetGeneration == resetGeneration) _pendingResetGame = null;
                            }
                            continue; // Re-read the latest pending frame after every reset.
                        }
                        if (req == null)
                        {
                            _wake.WaitOne(200);
                            continue;
                        }
                        lock (_lock)
                        {
                            if (!ReferenceEquals(_pending, req) || _pendingResetGame != null || _locDirty) continue;
                        }
                        JsonObject resp = Exchange(stream, req.Header, req.Frame);
                        string? game = req.Header["game"]?.GetValue<string>();
                        if (!Matches(resp, req.Serial, game))
                            throw new InvalidDataException("Mismatched infer response");
                        bool fetch = resp["ok"]?.GetValue<bool>() == true && resp["attribution_pending"]?.GetValue<bool>() == true;
                        lock (_lock)
                        {
                            if (!ReferenceEquals(_pending, req)) continue;
                            _pending = null;
                            _reply = resp;
                        }
                        if (!fetch) continue;
                        lock (_lock)
                        {
                            if (_latestSerial != req.Serial || _pending != null || _locDirty || _pendingResetGame != null) continue;
                        }
                        var ticket = new JsonObject
                        {
                            ["op"] = "attribution", ["game"] = game, ["id"] = req.Serial,
                        };
                        WritePacket(stream, Encoding.UTF8.GetBytes(ticket.ToJsonString()), Array.Empty<byte>());
                        bool cancelling = false;
                        if (hello["cancel_attribution"]?.GetValue<bool>() == true)
                        {
                            // Only this worker writes to the socket. Preserve ordering even
                            // when the final response crosses a cancellation in flight.
                            long deadline = Environment.TickCount64 + stream.ReadTimeout;
                            while (!tcp.Client.Poll(50_000, SelectMode.SelectRead))
                            {
                                if (Environment.TickCount64 > deadline) throw new IOException("Analysis timed out");
                                lock (_lock)
                                    cancelling = _latestSerial != req.Serial || _locDirty || _pendingResetGame != null;
                                if (!cancelling) continue;
                                WritePacket(stream, Encoding.UTF8.GetBytes("{\"op\":\"cancel_attribution\"}"), Array.Empty<byte>());
                                break;
                            }
                        }
                        JsonObject full = ReadPacket(stream);
                        if (cancelling)
                        {
                            RequireAck(ReadPacket(stream), "cancel_attribution");
                            continue;
                        }
                        if (!Matches(full, req.Serial, game) || full["ok"]?.GetValue<bool>() != true
                            || full["attribution_pending"]?.GetValue<bool>() == true)
                        {
                            Log.Warn("SpireLens discarded missing or mismatched attribution");
                            // Do not mutate the quick JsonObject the UI may already be reading.
                            full = new JsonObject { ["id"] = req.Serial, ["game"] = game, ["attribution_unavailable"] = true };
                        }
                        lock (_lock)
                        {
                            if (_latestSerial != req.Serial || _pendingResetGame != null) continue;
                            // Keep the quick result first even if both responses arrive during one frame.
                            if (_reply == null) _reply = full;
                            else _completedReply = full;
                        }
                    }
                }
                finally
                {
                    Connected = false;
                    lock (_lock)
                    {
                        if (ReferenceEquals(_activeTcp, tcp)) _activeTcp = null;
                        _reply = _completedReply = null;
                    }
                }
            }
            catch (Exception ex)
            {
                Connected = false;
                if (!_stop)
                {
                    Status = T($"等待本地服务 ({_host}:{_port})...", $"Waiting for server ({_host}:{_port})...");
                    Log.Warn($"LensClient reconnect: {ex.Message}");
                    _cts.Token.WaitHandle.WaitOne(1500);
                }
            }
        }
    }

    private static void RequireAck(JsonObject reply, string op)
    {
        if (reply["ok"]?.GetValue<bool>() != true || reply["op"]?.GetValue<string>() != op)
            throw new InvalidDataException($"SpireLens {op} was not acknowledged");
    }

    private static bool Matches(JsonObject reply, long serial, string? game) =>
        reply["op"] == null && (reply["ok"]?.GetValue<bool>() == true
            ? reply["id"]?.GetValue<long>() == serial && reply["game"]?.GetValue<string>() == game
            : reply["id"] == null || reply["id"]?.GetValue<long>() == serial);

    private static JsonObject Exchange(NetworkStream s, JsonObject header, byte[] frame)
    {
        byte[] jb = Encoding.UTF8.GetBytes(header.ToJsonString());
        return ExchangeRawHeader(s, jb, frame);
    }

    public static JsonObject QueryOneShot(string host, int port, JsonObject header, int timeoutMs = 2500)
    {
        using TcpClient tcp = new TcpClient();
        tcp.NoDelay = true;
        tcp.ReceiveTimeout = timeoutMs;
        tcp.SendTimeout = timeoutMs;
        tcp.Connect(host, port);
        using NetworkStream stream = tcp.GetStream();
        stream.ReadTimeout = timeoutMs;
        stream.WriteTimeout = timeoutMs;
        return Exchange(stream, header, Array.Empty<byte>());
    }

    private static JsonObject ExchangeRawHeader(NetworkStream s, byte[] jb, byte[] frame)
    {
        WritePacket(s, jb, frame);
        return ReadPacket(s);
    }

    private static void WritePacket(NetworkStream s, byte[] jb, byte[] frame)
    {
        int payloadLen = 4 + jb.Length + frame.Length;
        byte[] packet = new byte[4 + payloadLen];
        BinaryPrimitives.WriteUInt32LittleEndian(packet.AsSpan(0, 4), (uint)payloadLen);
        BinaryPrimitives.WriteUInt32LittleEndian(packet.AsSpan(4, 4), (uint)jb.Length);
        Buffer.BlockCopy(jb, 0, packet, 8, jb.Length);
        if (frame.Length > 0)
        {
            Buffer.BlockCopy(frame, 0, packet, 8 + jb.Length, frame.Length);
        }
        s.Write(packet, 0, packet.Length);
        s.Flush();
    }

    private static JsonObject ReadPacket(NetworkStream s)
    {
        byte[] lenBuf = ReadExact(s, 4);
        int respLen = checked((int)BinaryPrimitives.ReadUInt32LittleEndian(lenBuf));
        if (respLen <= 0 || respLen > 4 * 1024 * 1024)
        {
            throw new InvalidDataException($"Invalid SpireLens response size {respLen}");
        }
        byte[] body = ReadExact(s, respLen);
        JsonNode? node = JsonNode.Parse(body);
        return node as JsonObject ?? throw new InvalidDataException("SpireLens reply is not a JSON object");
    }

    private static byte[] ReadExact(NetworkStream s, int n)
    {
        byte[] buf = new byte[n];
        int got = 0;
        while (got < n)
        {
            int k = s.Read(buf, got, n - got);
            if (k <= 0) throw new EndOfStreamException($"EOF after {got}/{n}");
            got += k;
        }
        return buf;
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0) return;
        _stop = true;
        try { _cts.Cancel(); } catch { }
        try { _wake.Set(); } catch { }
        lock (_lock)
        {
            try { _activeTcp?.Close(); } catch { }
        }
        try { _thread.Join(500); } catch { }
    }
}
