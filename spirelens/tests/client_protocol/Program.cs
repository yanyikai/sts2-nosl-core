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

        // v4.5.0 contracts: in-world floating overlays hidden by default, free Y>=0 panel clamping, and 3-mode HUD sizing
        var defaultCfg = new SpireLens.Config();
        Check(!defaultCfg.EnableInWorldOverlays && !defaultCfg.ShowHighlights, "in-world floating overlays disabled by default");
        Check(!defaultCfg.MinimalMode && defaultCfg.ToggleMinimalKey == "Backslash", "super-minimal mode default & hotkey");
        Check(!PredictionDisplay.ShouldRenderInWorldHighlights(false, true), "legacy ShowHighlights=true stays hidden when EnableInWorldOverlays=false");
        Check(!PredictionDisplay.ShouldRenderInWorldHighlights(true, false), "EnableInWorldOverlays=true respects ShowHighlights=false");
        Check(PredictionDisplay.ShouldRenderInWorldHighlights(true, true), "in-world highlights require both gates enabled");

        Check(PredictionDisplay.ResolveHudViewMode(false, false) == PredictionDisplay.HudViewMode.Compact, "compact view mode");
        Check(PredictionDisplay.ResolveHudViewMode(true, false) == PredictionDisplay.HudViewMode.Minimal, "minimal view mode");
        Check(PredictionDisplay.ResolveHudViewMode(true, true) == PredictionDisplay.HudViewMode.Expanded, "expanded overrides minimal");
        Check(PredictionDisplay.ResolveHudViewMode(true, true, isIdle: true) == PredictionDisplay.HudViewMode.Minimal, "idle suppresses expanded and restores minimal");
        Check(PredictionDisplay.ResolveHudViewMode(false, true, isIdle: true) == PredictionDisplay.HudViewMode.Compact, "idle suppresses expanded and restores compact");
        Check(PredictionDisplay.ComputeDesiredPanelWidth(true, false, false, 1.0f) == 268f, "super-minimal width 268px");
        Check(PredictionDisplay.ComputeDesiredPanelWidth(false, false, false, 1.0f) == 444f, "compact width 444px");
        Check(PredictionDisplay.ComputeDesiredPanelWidth(true, true, false, 1.0f) == 516f, "expanded width 516px");
        Check(PredictionDisplay.ComputeDesiredPanelWidth(true, true, true, 1.0f) == 444f, "expanded left card-reward width 444px");
        Check(PredictionDisplay.ComputeDesiredPanelWidth(true, true, false, 1.0f, isIdle: true) == 268f, "idle minimal stays 268px even if expanded persisted");
        Check(PredictionDisplay.ComputeDesiredPanelWidth(false, true, false, 1.0f, isIdle: true) == 444f, "idle compact stays 444px even if expanded persisted");

        var topZero = PredictionDisplay.ClampPanelPosition(24f, 0f, 444f, 220f, 1920f, 1080f);
        Check(topZero.X == 24f && topZero.Y == 0f, "panel drags freely to Y=0 without 148px upper ceiling");
        var top68 = PredictionDisplay.ClampPanelPosition(24f, 68f, 444f, 220f, 1920f, 1080f);
        Check(top68.X == 24f && top68.Y == 68f, "panel preserves Y=68 (<148)");
        var rightCorner = PredictionDisplay.ClampPanelPosition(1652f, 12f, 268f, 84f, 1920f, 1080f);
        Check(rightCorner.X == 1652f && rightCorner.Y == 12f, "minimal panel parks cleanly near top-right");
        var negClamp = PredictionDisplay.ClampPanelPosition(-40f, -25f, 268f, 84f, 1920f, 1080f);
        Check(negClamp.X == 0f && negClamp.Y == 0f, "negative coordinates clamp to (0,0)");
        var overflowClamp = PredictionDisplay.ClampPanelPosition(2400f, 1400f, 444f, 300f, 1920f, 1080f);
        Check(overflowClamp.X == 1476f && overflowClamp.Y == 780f, "bottom-right overflow clamps to viewport");

        // W2-02 contracts: 268px Minimal whitebox status dots (0 height when dormant/untriggered, <=2 cap, Group-L1 tooltip, relic tags)
        Check(PredictionDisplay.ExtractMinimalWhiteboxDots(null, true).Length == 0, "null reply -> 0 minimal dots");
        var dormantWb = JsonNode.Parse("""{"whitebox":{"active":false,"status":"dormant"}}""")!.AsObject();
        Check(PredictionDisplay.ExtractMinimalWhiteboxDots(dormantWb, true).Length == 0, "dormant Slot 3 -> 0 minimal dots");
        var untriggeredWb = JsonNode.Parse("""{"whitebox":{"active":true,"sae_indicators":{"available":true,"strip_badges":[]}}}""")!.AsObject();
        Check(PredictionDisplay.ExtractMinimalWhiteboxDots(untriggeredWb, true).Length == 0, "untriggered SAE -> 0 minimal dots (0 height)");
        var triggeredWb = JsonNode.Parse("""
            {
              "whitebox": {
                "active": true,
                "archetype_eval": {
                  "available": true,
                  "is_undetermined_starter": false,
                  "top_archetypes": [{"archetype_id": "exhaust_engine", "label": "消耗体系", "completion_pct": 68.5}]
                },
                "sae_indicators": {
                  "available": true,
                  "strip_badges": [
                    {"concept_id": "underdog_pressure", "label": "逆风承压", "target_source": "internal_model_belief", "latent_indices": [12, 47, 108], "confidence_ratio": 1.65, "metric_kind": "f1", "wb_val_f1": 0.86},
                    {"concept_id": "exhaust_subspace", "label": "消耗成型", "target_source": "archetype_subspace", "latent_indices": [5, 19], "confidence_ratio": 1.40, "metric_kind": "r2", "wb_val_r2": 0.78},
                    {"concept_id": "extra_third", "label": "超上限第3枚", "target_source": "external_game_state", "latent_idx": 9, "confidence_ratio": 1.10, "wb_val_f1": 0.82}
                  ]
                }
              }
            }
            """)!.AsObject();
        var dotsZh = PredictionDisplay.ExtractMinimalWhiteboxDots(triggeredWb, true);
        var dotsEn = PredictionDisplay.ExtractMinimalWhiteboxDots(triggeredWb, false);
        Check(dotsZh.Length == 2 && dotsEn.Length == 2, "minimal whitebox dots strictly capped at <= 2");
        Check(dotsZh[0].Tooltip.Contains("[#12,#47,#108]") && dotsZh[0].Tooltip.Contains("F1=0.86") && dotsZh[0].Tooltip.Contains("消耗体系 (68%)") || dotsZh[0].Tooltip.Contains("消耗体系 (69%)"), "multi-latent Group-L1 tooltip + archetype %");
        Check(dotsZh[1].Tooltip.Contains("R²=0.78") && dotsEn[1].Tooltip.Contains("R²=0.78"), "continuous R^2 tooltip gate display");
        JsonObject aucOnlyWb = JsonNode.Parse("""
            {
              "whitebox": {
                "active": true,
                "sae_indicators": {
                  "available": true,
                  "strip_badges": [
                    {"concept_id": "ic_strength_multihit", "label": "力量多段流成型", "target_source": "archetype_subspace", "latent_indices": [2, 14], "confidence_ratio": 1.32, "metric_kind": "continuous", "wb_val_f1": 0.50, "wb_val_r2": 0.58, "wb_val_auroc": 0.91}
                  ]
                }
              }
            }
            """)!.AsObject();
        var dotsAucZh = PredictionDisplay.ExtractMinimalWhiteboxDots(aucOnlyWb, true);
        var dotsAucEn = PredictionDisplay.ExtractMinimalWhiteboxDots(aucOnlyWb, false);
        Check(dotsAucZh.Length == 1 && dotsAucZh[0].Tooltip.Contains("AUC=0.91") && !dotsAucZh[0].Tooltip.Contains("F1=")
            && dotsAucEn[0].Tooltip.Contains("AUC=0.91") && !dotsAucEn[0].Tooltip.Contains("F1="),
            "continuous AUROC>=0.90 (R^2<0.70) tooltip displays AUC= without spoofing F1=");
        Check(PredictionDisplay.RelicSourceTagBadge("ancient_boss", false, true) == "先古/Boss"
            && PredictionDisplay.RelicSourceTagBadge("shop_exclusive", false, false) == "Shop"
            && PredictionDisplay.RelicSourceTagBadge("regular_drop", true, true) == "常规·本职", "relic source_tag ZH/EN badge parity");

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
