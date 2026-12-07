// Loopback regression of the actual client. No game, model, Godot or NuGet packages required.
using System.Buffers.Binary;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Text.Json.Nodes;
using SpireLens.Net;
using SpireLens.Ui;

namespace SpireLens.Decisions { internal static class Labels { public static bool Chinese => false; } }
namespace SpireLens
{
    internal static class Entry { public const string Version = "test"; }
    internal static class Log
    {
        public static void Info(string message) { }
        public static void Warn(string message) => Console.WriteLine(message);
    }
}

internal static class Program
{
    private static void Check(bool ok, string what)
    {
        if (!ok) throw new InvalidDataException(what);
    }

    private static NetworkStream Accept(TcpListener listener)
    {
        var tcp = listener.AcceptTcpClientAsync().WaitAsync(TimeSpan.FromSeconds(6)).GetAwaiter().GetResult();
        var stream = tcp.GetStream();
        stream.ReadTimeout = stream.WriteTimeout = 4000;
        Read(stream, "hello");
        Send(stream, new JsonObject { ["ok"] = true, ["cancel_attribution"] = true });
        return stream;
    }

    private static void Read(NetworkStream stream, string op, long id = 0, string? game = null)
    {
        Span<byte> prefix = stackalloc byte[8];
        stream.ReadExactly(prefix);
        int n = BinaryPrimitives.ReadInt32LittleEndian(prefix);
        int j = BinaryPrimitives.ReadInt32LittleEndian(prefix[4..]);
        byte[] data = new byte[n - 4];
        stream.ReadExactly(data);
        JsonObject header = JsonNode.Parse(data.AsSpan(0, j))!.AsObject();
        Check(header["op"]!.GetValue<string>() == op, $"Expected {op}, received {header}");
        if (game != null) Check(header["game"]!.GetValue<string>() == game, "wrong game");
        if (id != 0) Check(header["id"]!.GetValue<long>() == id, "wrong serial");
        Check(data.Length - j == (op == "infer" ? 1 : 0), "unexpected payload");
    }

    private static void Send(NetworkStream stream, JsonObject body)
    {
        byte[] data = Encoding.UTF8.GetBytes(body.ToJsonString());
        stream.Write(BitConverter.GetBytes(data.Length));
        stream.Write(data);
    }

    private static JsonObject Result(long serial, bool pending, string game = "run_1") =>
        new() { ["ok"] = true, ["game"] = game, ["id"] = serial, ["attribution_pending"] = pending };

    private static LensRequest Request(long serial, string game = "run_1") => new()
    {
        Serial = serial,
        Frame = new byte[] { 42 },
        Header = new JsonObject { ["op"] = "infer", ["game"] = game, ["id"] = serial,
            ["attribution"] = true, ["defer_attribution"] = true },
    };

    private static void Take(LensClient client, long serial, bool pending)
    {
        Check(SpinWait.SpinUntil(() => client.HasReply, 3000), $"Missing reply {serial}");
        JsonObject? reply = client.TakeReply(out long got);
        Check(got == serial && reply?["id"]?.GetValue<long>() == serial &&
            reply["attribution_pending"]!.GetValue<bool>() == pending, "unexpected client reply");
    }

    public static void Main()
    {
        var option = JsonNode.Parse("""{"act3_endgame_after":{"delta_mean_pass_cur":0.16},"delta_act3_pass":-0.2}""")!.AsObject();
        Check(PredictionDisplay.Act3Delta(option) == 0.16, "nested Act 3 delta");
        option.Remove("act3_endgame_after");
        Check(PredictionDisplay.Act3Delta(option) == -0.2, "flat removal delta");
        Check(PredictionDisplay.Act3Delta(new JsonObject()) is null, "absent delta");
        var probe = JsonNode.Parse("""{"dim":"hp","threshold":5,"adjacent_keep":6}""")!.AsObject();
        Check(PredictionDisplay.ProbePair(probe, "B", true) == "血量 5 时改选 [B]，6 时保留原选项", "sampled HP pair");
        probe["adjacent_keep"] = 7;
        Check(PredictionDisplay.ProbePair(probe, "B", false) is null, "non-adjacent evidence");
        probe.Remove("adjacent_keep");
        Check(PredictionDisplay.ProbePair(probe, "B", true) is null, "unverified evidence");
        using var listener = new TcpListener(IPAddress.Loopback, 0);
        listener.Start();
        using var client = new LensClient("127.0.0.1", ((IPEndPoint)listener.LocalEndpoint).Port);
        client.PostReset("run_1");
        client.Post(Request(1));
        using (var first = Accept(listener))
        {
            Read(first, "reset", game: "run_1");
            // Disconnect before ACK. The same reset must precede any infer after reconnect.
        }
        using var live = Accept(listener);
        Read(live, "reset", game: "run_1");
        Send(live, new JsonObject { ["ok"] = true, ["op"] = "reset", ["game"] = "run_1" });
        Read(live, "infer", 1, "run_1");
        Send(live, Result(1, true));
        Read(live, "attribution", 1, "run_1");
        Take(client, 1, true);
        Send(live, Result(1, false));
        Take(client, 1, false);

        client.Post(Request(2));
        Read(live, "infer", 2, "run_1");
        client.Post(Request(3));
        Send(live, Result(2, true));
        Read(live, "infer", 3, "run_1");
        Check(!client.HasReply, "superseded quick response leaked");
        Send(live, Result(3, true));
        Read(live, "attribution", 3, "run_1");
        client.PostReset("run_2");
        client.Post(Request(4, "run_2"));
        Read(live, "cancel_attribution");
        Send(live, Result(3, false));
        Send(live, new JsonObject { ["ok"] = true, ["op"] = "cancel_attribution" });
        Read(live, "reset", game: "run_2");
        Check(!client.HasReply, "previous run leaked");
        Send(live, new JsonObject { ["ok"] = true, ["op"] = "reset", ["game"] = "run_2" });
        Read(live, "infer", 4, "run_2");
        client.Invalidate();
        Send(live, Result(4, true, "run_2"));
        client.Post(Request(5, "run_2"));
        Read(live, "infer", 5, "run_2");
        Check(!client.HasReply, "idle reply leaked");
        Send(live, Result(5, true, "run_2"));
        Read(live, "attribution", 5, "run_2");
        Send(live, Result(5, false, "run_2"));
        Take(client, 5, true);
        Take(client, 5, false);
        Check(!client.HasReply, "duplicate reply");
        client.Post(Request(6, "run_2"));
        Read(live, "infer", 6, "run_2");
        Send(live, Result(6, true, "run_2"));
        Read(live, "attribution", 6, "run_2");
        Take(client, 6, true);
        Send(live, new JsonObject { ["ok"] = false, ["op"] = "attribution", ["error"] = "Expired" });
        Check(SpinWait.SpinUntil(() => client.HasReply, 3000), "missing expired-attribution marker");
        JsonObject? expired = client.TakeReply(out long expiredSerial);
        Check(expiredSerial == 6 && expired?["attribution_unavailable"]?.GetValue<bool>() == true,
            "expired attribution left a pending result");
        Console.WriteLine("PASS: Act 3 delta, verified adjacent probes, reset retry, same-id attribution, supersession, reset and idle invalidation");
    }
}
