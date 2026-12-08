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

        // Combat KPI visibility & busy-overlay suppression contracts
        Check(PredictionDisplay.ShouldShowCombatKpi("COMBAT", true, false, false, 1), "compact combat KPI visible");
        Check(PredictionDisplay.ShouldShowCombatKpi("COMBAT", true, false, true, 0), "expanded decision tab shows combat KPI");
        Check(!PredictionDisplay.ShouldShowCombatKpi("COMBAT", true, false, true, 1), "radar tab hides combat KPI");
        Check(!PredictionDisplay.ShouldShowCombatKpi("COMBAT", true, false, true, 2), "routes tab hides combat KPI");
        Check(!PredictionDisplay.ShouldShowCombatKpi("COMBAT", true, false, true, 3), "deck/wish tab hides combat KPI");
        Check(!PredictionDisplay.ShouldShowCombatKpi("COMBAT", true, true, false, 0), "page overlay suppresses combat KPI");
        Check(!PredictionDisplay.ShouldShowCombatKpi("CARD_SELECT", true, false, false, 0), "non-combat screen never shows combat KPI");
        Check(!PredictionDisplay.ShouldShowCombatKpi("MAP", true, false, false, 0), "map screen never shows combat KPI");
        Check(PredictionDisplay.ShouldSuppressCombatOverlayForBusyNote("map preview", true), "map preview suppresses combat overlay");
        Check(PredictionDisplay.ShouldSuppressCombatOverlayForBusyNote("paused", true), "paused/deck suppresses combat overlay");
        Check(PredictionDisplay.ShouldSuppressCombatOverlayForBusyNote("rewards", true), "rewards suppresses combat overlay");
        Check(PredictionDisplay.ShouldSuppressCombatOverlayForBusyNote("selection screen opening", true), "selection opening suppresses combat overlay");
        Check(PredictionDisplay.ShouldSuppressCombatOverlayForBusyNote("card select", true), "card select suppresses combat overlay");
        Check(PredictionDisplay.ShouldSuppressCombatOverlayForBusyNote("crystal sphere", true), "crystal sphere suppresses combat overlay");
        Check(PredictionDisplay.ShouldSuppressCombatOverlayForBusyNote("relic picking", true), "relic picking suppresses combat overlay");
        Check(PredictionDisplay.ShouldSuppressCombatOverlayForBusyNote("EnemyTurn", true, hasCoveringUi: true), "live covering UI suppresses combat overlay");
        Check(PredictionDisplay.ShouldSuppressCombatOverlayForBusyNote("EnemyTurn", false), "ended combat always suppresses combat overlay");
        Check(!PredictionDisplay.ShouldSuppressCombatOverlayForBusyNote("EnemyTurn", true), "brief mid-combat turn keeps HUD stable");

        // Scrollable card-grid & map clip culling and top-edge badge anchoring
        var fullCard = PredictionDisplay.EvaluateMarkClip(300f, 180f, 240f, 340f, 0f, 80f, 1920f, 1080f, 38f);
        Check(fullCard.Visible && !fullCard.PinBadgeInsideTop && fullCard.FrameTop == 180f && fullCard.FrameBottom == 520f, "fully visible grid card");
        var topPartial = PredictionDisplay.EvaluateMarkClip(300f, 60f, 240f, 340f, 0f, 80f, 1920f, 1080f, 38f);
        Check(topPartial.Visible && topPartial.PinBadgeInsideTop && topPartial.FrameTop == 80f && topPartial.FrameBottom == 400f, "top-edge visible card pins badge inside top");
        var topMostlyGone = PredictionDisplay.EvaluateMarkClip(300f, -120f, 240f, 340f, 0f, 80f, 1920f, 1080f, 38f);
        Check(!topMostlyGone.Visible, "row 1 scrolled >55% above top clip hides mark");
        var topCompletelyGone = PredictionDisplay.EvaluateMarkClip(300f, -400f, 240f, 340f, 0f, 80f, 1920f, 1080f, 38f);
        Check(!topCompletelyGone.Visible, "row 1 completely above viewport hides mark");
        var bottomMostlyGone = PredictionDisplay.EvaluateMarkClip(300f, 940f, 240f, 340f, 0f, 80f, 1920f, 1080f, 38f);
        Check(!bottomMostlyGone.Visible, "bottom row barely peeking hides mark");
        var bottomVisible = PredictionDisplay.EvaluateMarkClip(300f, 880f, 240f, 340f, 0f, 80f, 1920f, 1080f, 38f);
        Check(bottomVisible.Visible && !bottomVisible.PinBadgeInsideTop && bottomVisible.FrameBottom == 1080f, "bottom row >45% visible clips frame at bottom");

        // Modifier-aware hotkey parsing & legacy Advisor-colliding config migration
        var bareF2 = PredictionDisplay.HotkeySpec.Parse("F2");
        Check(!bareF2.IsNone && bareF2.KeyName == "F2" && bareF2.ModifiersMatch(false, false, false), "parse bare F2");
        Check(!bareF2.ModifiersMatch(true, false, false), "bare F2 rejects Alt+F2");
        var altF2 = PredictionDisplay.HotkeySpec.Parse("Alt+F2");
        Check(!altF2.IsNone && altF2.KeyName == "F2" && altF2.ModifiersMatch(true, false, false), "parse Alt+F2");
        Check(!altF2.ModifiersMatch(false, false, false), "Alt+F2 rejects bare F2");
        Check(PredictionDisplay.HotkeySpec.Parse("").IsNone && PredictionDisplay.HotkeySpec.Parse("None").IsNone, "parse None");

        string tmpCfg = Path.Combine(Path.GetTempPath(), $"spirelens_cfg_test_{Guid.NewGuid():N}.json");
        try
        {
            File.WriteAllText(tmpCfg, """
                {
                  "ToggleExpandKey": "F6",
                  "ToggleKey": "F8",
                  "CycleTabKey": "O",
                  "ToggleHighlightKey": "F9",
                  "ScreenshotKey": "F10"
                }
                """);
            SpireLens.Config migrated = SpireLens.Config.Load(tmpCfg);
            Check(migrated.HotkeySchemaVersion == SpireLens.Config.CurrentHotkeySchemaVersion, "schema version bumped");
            Check(migrated.ToggleExpandKey == "F3", "migrated F6 -> F3");
            Check(migrated.ToggleKey == "F1", "migrated F8 -> F1");
            Check(migrated.CycleTabKey == "O", "custom CycleTabKey preserved");
            Check(migrated.ToggleHighlightKey == "F5", "migrated F9 -> F5");
            Check(migrated.ScreenshotKey == "BracketRight", "migrated F10 -> BracketRight");
            // Explicit user override at current schema must NOT be re-migrated.
            migrated.ToggleKey = "F8";
            migrated.Save(tmpCfg);
            SpireLens.Config reloaded = SpireLens.Config.Load(tmpCfg);
            Check(reloaded.ToggleKey == "F8" && reloaded.HotkeySchemaVersion == SpireLens.Config.CurrentHotkeySchemaVersion, "v3 user override respected");
            // v2 (F2/Alt+F2 colliding with STS2 Feedback) also migrates cleanly to v3.
            File.WriteAllText(tmpCfg, """
                {
                  "HotkeySchemaVersion": 2,
                  "ToggleExpandKey": "F3",
                  "ToggleKey": "F2",
                  "CycleTabKey": "F1",
                  "ToggleHighlightKey": "F5",
                  "ScreenshotKey": "Alt+F2"
                }
                """);
            SpireLens.Config migratedV2 = SpireLens.Config.Load(tmpCfg);
            Check(migratedV2.HotkeySchemaVersion == 3 && migratedV2.ToggleKey == "F1"
                && migratedV2.CycleTabKey == "BracketLeft" && migratedV2.ScreenshotKey == "BracketRight", "v2 -> v3 migration");
            // Self-collision repair even if HotkeySchemaVersion was already stamped 3 with duplicate F1.
            File.WriteAllText(tmpCfg, """
                {
                  "HotkeySchemaVersion": 3,
                  "ToggleExpandKey": "F3",
                  "ToggleKey": "F1",
                  "CycleTabKey": "F1",
                  "ToggleHighlightKey": "F5",
                  "ScreenshotKey": "BracketRight"
                }
                """);
            SpireLens.Config repairedV3 = SpireLens.Config.Load(tmpCfg);
            Check(repairedV3.ToggleKey == "F1" && repairedV3.CycleTabKey == "BracketLeft", "v3 duplicate F1 self-collision repaired");
        }
        finally
        {
            try { File.Delete(tmpCfg); } catch { }
        }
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
