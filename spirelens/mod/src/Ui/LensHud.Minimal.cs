using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json.Nodes;
using Godot;

namespace SpireLens.Ui;

public sealed partial class LensHud
{
    private void RenderMinimalIdleCard(string message, bool pending)
    {
        ClearChildren(_minimalWrap);
        _minimalWrap.Visible = true;
        PanelContainer card = MakeDynCard(CardAltBg, new Color(GoldDim, 0.55f), leftAccentW: 2, padH: 6f, padV: 4f, radius: 5);
        card.MouseFilter = Control.MouseFilterEnum.Stop;
        card.TooltipText = T("按住可自由拖动，双击切换模式", "Drag freely anywhere; double-click to switch mode");
        card.GuiInput += OnHeaderGuiInput;
        card.AddChild(MakeDynLabel(message, pending ? Cyan : Muted, MicroFs, bold: false, wrap: true));
        _minimalWrap.AddChild(card);
    }

    private void RenderMinimalStrip(JsonObject resp, JsonObject? preview)
    {
        ClearChildren(_minimalWrap);
        _minimalWrap.Visible = true;

        string screen = LastScreenKind ?? "";
        var policy = resp["policy"] as JsonObject;
        var rationale = resp["rationale"] as JsonObject;
        var radar = resp["radar"] as JsonObject;
        var combat = resp["combat"] as JsonObject;

        bool polMounted = OptBool(policy?["mounted"]);
        int top = polMounted ? (OptInt(policy?["top_action_idx"]) ?? -1) : -1;
        string topName = "";
        double? topProb = null;
        if (top >= 0 && policy?["candidates"] is JsonArray polCands)
        {
            foreach (JsonNode? cn in polCands)
            {
                if (cn is not JsonObject co || OptInt(co["action_idx"]) != top) continue;
                topName = _lastLocalLabels != null && top < _lastLocalLabels.Count
                    ? _lastLocalLabels[top]
                    : Field(co, "label");
                topProb = OptDouble(co["prob"]);
                break;
            }
        }

        bool conflict = OptBool(rationale?["advisor_view"]?["conflict"])
            || OptBool(policy?["audit"]?["external_conflict"]);

        Color accent = conflict ? Bad : Gold;
        if (screen == "COMBAT" && !_combatOverlaySuppressed && resp["alerts"] is JsonArray aChk && aChk.Count > 0)
            accent = Bad;
        else if (screen == "MAP" && ExtractTriggeredMapGuardrail(resp) != null)
            accent = WarnOrange;

        PanelContainer card = MakeDynCard(CardBg, new Color(accent, 0.78f), leftAccentW: 3, padH: 6f, padV: 4f, radius: 5);
        card.MouseFilter = Control.MouseFilterEnum.Stop;
        card.TooltipText = T(
            "极简模式：按住自由拖动，双击展开完整 4 页签详情；点上方 [标准] 恢复紧凑面板",
            "Super-Minimal mode: drag freely anywhere, double-click for 4-tab details, or click [Std] above");
        card.GuiInput += OnHeaderGuiInput;

        VBoxContainer vb = new VBoxContainer
        {
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
            MouseFilter = Control.MouseFilterEnum.Ignore,
        };
        vb.AddThemeConstantOverride("separation", 3);
        card.AddChild(vb);

        if (screen == "COMBAT")
        {
            RenderMinimalCombatContent(vb, resp, combat, top, topName, topProb);
        }
        else if (screen == "CARD_REWARD")
        {
            RenderMinimalCardRewardContent(vb, resp, rationale, radar, preview, top, topName, topProb, conflict);
        }
        else if (screen == "MAP")
        {
            RenderMinimalMapContent(vb, resp, radar, preview, top, topName, topProb);
        }
        else
        {
            RenderMinimalMacroContent(vb, resp, screen, radar, preview, top, topName, topProb, conflict);
        }

        AppendMinimalDeckRadar5dIfAny(vb, resp);
        AppendMinimalWhiteboxStatusDotsIfAny(vb, resp);
        AppendMinimalWishHitIfAny(vb, resp);
        _minimalWrap.AddChild(card);
    }

    private void RenderMinimalCombatContent(
        VBoxContainer vb,
        JsonObject resp,
        JsonObject? combat,
        int top,
        string topName,
        double? topProb)
    {
        if (_combatOverlaySuppressed)
        {
            vb.AddChild(MakeDynLabel(T("检视浮层中（战损已收起）", "Overlay open (combat tucked)"), Muted, MicroFs, bold: false, wrap: true));
            return;
        }

        HFlowContainer r1 = MakeMinimalFlowRow();
        if (resp["alerts"] is JsonArray alerts && alerts.Count > 0 && alerts[0] is JsonObject al0)
        {
            r1.AddChild(MakeBadge(T("警示", "ALERT"), Bad));
            r1.AddChild(MakeDynLabel(Field(al0, "title"), Bad, SubFs, bold: true, wrap: true));
        }
        else if (!_externalAdvisorActive && ExtractTriggeredCombatMicroTip(resp) is JsonObject cmt)
        {
            int mAct = OptInt(cmt["micro_action_idx"]) ?? -1;
            string mLbl = ActionDisplayLabel(mAct, Field(cmt, "micro_label"));
            r1.AddChild(MakeBadge(T("◈省血", "◈Tip"), Cyan));
            r1.AddChild(MakeDynLabel(mLbl, Cream, SubFs, bold: true, wrap: true));
        }
        else if (!_externalAdvisorActive && top >= 0 && !string.IsNullOrEmpty(topName))
        {
            r1.AddChild(MakeBadge("★", Gold));
            r1.AddChild(MakeDynLabel(topName, Gold, SubFs, bold: true, wrap: true));
            if (topProb.HasValue)
                r1.AddChild(MakeBadge($"{topProb.Value * 100.0:F0}%", Gold));
        }
        else
        {
            string stage = Field(combat, "phase") == "opening" ? T("开场", "Open") : T("局中", "Live");
            int round = OptInt(combat?["round"]) ?? 1;
            r1.AddChild(MakeBadge($"{stage} R{round}", Cyan));
            if (combat?["support"] != null)
                r1.AddChild(MakeDynLabel(T($"同类 {combat["support"]} 战", $"N={combat["support"]}"), Muted, MicroFs, bold: false, wrap: false));
        }
        vb.AddChild(r1);

        if (combat == null) return;
        double? pDeathOpt = OptDouble(combat["death"]);
        double? netLossOpt = OptDouble(combat["net_loss"]);
        bool hasEst = Field(combat, "scope") == "historical_policy" && pDeathOpt.HasValue && netLossOpt.HasValue;
        if (!hasEst)
        {
            vb.AddChild(MakeDynLabel(T("同类编队样本不足", "Low N (no loss est.)"), Muted, MicroFs, bold: false, wrap: true));
            return;
        }

        double pDeath = pDeathOpt!.Value;
        double netLoss = netLossOpt!.Value;
        double? q90 = OptDouble(combat["loss_q90"]);
        double? expPots = OptDouble(combat["expected_pots_spent"]);

        string lossVal;
        Color lossCol;
        if (netLoss < -0.5) { lossVal = $"+{-netLoss:F0}"; lossCol = Good; }
        else if (netLoss > 0.5) { lossVal = $"-{netLoss:F0}"; lossCol = netLoss >= 20.0 ? Bad : (netLoss >= 10.0 ? WarnOrange : Cream); }
        else { lossVal = "0"; lossCol = Good; }

        HFlowContainer r2 = MakeMinimalFlowRow();
        r2.AddChild(MakeDynLabel(T($"死{PassText(combat["death"])}", $"D {PassText(combat["death"])}"), DeathColorVal(pDeath), MicroFs, bold: true, wrap: false));
        r2.AddChild(MakeDynLabel(T($"损{lossVal}", $"L {lossVal}"), lossCol, MicroFs, bold: true, wrap: false));
        if (q90.HasValue)
            r2.AddChild(MakeDynLabel($"p90 {-q90.Value:+0;-0;0}", Muted, MicroFs, bold: false, wrap: false));
        if (expPots.HasValue && expPots.Value >= 0.05)
            r2.AddChild(MakeDynLabel(T($"{expPots.Value:F1}药", $"{expPots.Value:F1}p"), Cyan, MicroFs, bold: false, wrap: false));
        vb.AddChild(r2);
    }

    private void RenderMinimalCardRewardContent(
        VBoxContainer vb,
        JsonObject resp,
        JsonObject? rationale,
        JsonObject? radar,
        JsonObject? preview,
        int top,
        string topName,
        double? topProb,
        bool conflict)
    {
        var choices = rationale?["choices"] as JsonArray;
        var cfByAct = new Dictionary<int, JsonObject>();
        if (rationale?["counterfactuals"] is JsonArray cfArr)
        {
            foreach (JsonNode? cn in cfArr)
                if (cn is JsonObject co && OptInt(co["action_idx"]) is int cai)
                    cfByAct[cai] = co;
        }

        string ChoiceLabelFor(int actIdx, string fallback)
        {
            if (choices != null)
            {
                foreach (JsonNode? n in choices)
                {
                    if (n is JsonObject c && OptInt(c["action_idx"]) == actIdx)
                    {
                        string nm = Field(c, "name");
                        if (!string.IsNullOrWhiteSpace(nm)) return nm;
                    }
                }
            }
            return fallback;
        }

        HFlowContainer r1 = MakeMinimalFlowRow();
        if (conflict)
        {
            r1.AddChild(MakeBadge(T("冲突", "Conflict"), Bad));
            r1.AddChild(MakeDynLabel(T("外部与本地首选不一致", "Policy pick conflict"), Bad, SubFs, bold: true, wrap: true));
            vb.AddChild(r1);
            return;
        }

        if (top >= 0)
        {
            string cleanTop = ChoiceLabelFor(top, topName);
            r1.AddChild(MakeBadge("★", Gold));
            r1.AddChild(MakeDynLabel(cleanTop, Gold, SubFs, bold: true, wrap: true));
            if (topProb.HasValue)
                r1.AddChild(MakeBadge($"{topProb.Value * 100.0:F0}%", Gold));
            if (cfByAct.TryGetValue(top, out JsonObject? topCf))
            {
                if (OptDouble(topCf["delta_weighted_risk"]) is double dr && Math.Abs(dr) >= 0.4)
                    r1.AddChild(MakeBadge($"Δ{dr:+0.0;-0.0}", dr <= -0.8 ? Good : (dr >= 0.8 ? Bad : Mid)));
                if (OptInt(topCf["wishlist_rank"]) is int wlr && wlr <= 12)
                    r1.AddChild(MakeBadge($"WL#{wlr}", Cyan));
            }
        }
        else if (cfByAct.Count > 0)
        {
            JsonObject bestCf = cfByAct.Values.OrderBy(c => OptDouble(c["delta_weighted_risk"]) ?? 0.0).First();
            double dr = OptDouble(bestCf["delta_weighted_risk"]) ?? 0.0;
            r1.AddChild(MakeBadge(T("减损", "Safer"), Good));
            r1.AddChild(MakeDynLabel(Field(bestCf, "display_name") is { Length: > 0 } dn ? dn : Field(bestCf, "label"), Cream, SubFs, bold: true, wrap: true));
            r1.AddChild(MakeBadge($"Δ{dr:+0.0;-0.0;0.0}", dr <= -0.8 ? Good : Mid));
        }
        else
        {
            r1.AddChild(MakeDynLabel(ScreenDisplayName("CARD_REWARD"), Gold, SubFs, bold: true, wrap: true));
        }
        vb.AddChild(r1);

        int? inspect = _hoveredRewardAction ?? OptInt(preview?["action_idx"]);
        if (inspect.HasValue && inspect.Value != top)
        {
            string hName = ChoiceLabelFor(inspect.Value, Field(preview, "label"));
            double? dab = OptDouble(resp["policy"]?["gaps"]?["by_action"]?[inspect.Value.ToString()]?["d_a_b"]);
            double? hdr = cfByAct.TryGetValue(inspect.Value, out JsonObject? hCf)
                ? OptDouble(hCf["delta_weighted_risk"])
                : OptDouble(preview?["delta_weighted_risk"]);

            HFlowContainer r2 = MakeMinimalFlowRow();
            r2.AddChild(MakeDynLabel($"▸ {hName}", Cyan, MicroFs, bold: true, wrap: true));
            if (dab.HasValue && dab.Value > 0.01)
                r2.AddChild(MakeDynLabel($"-{dab.Value:F2}", Muted, MicroFs, bold: false, wrap: false));
            if (hdr.HasValue && Math.Abs(hdr.Value) >= 0.3)
                r2.AddChild(MakeDynLabel($"Δ{hdr.Value:+0.0;-0.0}", hdr.Value <= -0.8 ? Good : (hdr.Value >= 0.8 ? Bad : Mid), MicroFs, bold: false, wrap: false));
            vb.AddChild(r2);
            return;
        }

        if (rationale?["ablation"] is JsonObject abl && Field(abl, "status") == "verified"
            && abl["bullets"] is JsonArray abB && abB.Count > 0
            && abB[0] is JsonValue bv && bv.TryGetValue<string>(out string? b0) && !string.IsNullOrWhiteSpace(b0))
        {
            vb.AddChild(MakeDynLabel("↻ " + b0, Muted, MicroFs, bold: false, wrap: true));
            return;
        }

        AddMicroThreatRowIfPresent(vb, radar);
    }

    private void RenderMinimalMapContent(
        VBoxContainer vb,
        JsonObject resp,
        JsonObject? radar,
        JsonObject? preview,
        int top,
        string topName,
        double? topProb)
    {
        var map = resp["v2"]?["map_routes"] as JsonObject;
        JsonObject? branch = preview?["map_branch"] as JsonObject;
        if (branch == null && map?["branches"] is JsonArray branches)
        {
            foreach (JsonNode? bn in branches)
            {
                if (bn is JsonObject item && (top >= 0 ? OptInt(item["action_idx"]) == top : OptBool(item["is_recommended"])))
                {
                    branch = item;
                    break;
                }
            }
        }

        HFlowContainer r1 = MakeMinimalFlowRow();
        if (ExtractTriggeredMapGuardrail(resp) is JsonObject mg)
        {
            int gAct = OptInt(mg["guarded_top_action_idx"]) ?? -1;
            string gLbl = ActionDisplayLabel(gAct, Field(mg, "guarded_top_label"));
            double pfPct = (OptDouble(mg["effective_p_fight"]) ?? OptDouble(mg["max_unknown_p_fight"]) ?? 0.35) * 100.0;
            r1.AddChild(MakeBadge(T("▲?护栏", "▲?Guard"), WarnOrange));
            r1.AddChild(MakeDynLabel(T($"{gLbl} (?怪{pfPct:F0}%)", $"{gLbl} (?{pfPct:F0}%)"), Cream, SubFs, bold: true, wrap: true));
        }
        else if (top >= 0 && !string.IsNullOrEmpty(topName))
        {
            r1.AddChild(MakeBadge("★", Gold));
            r1.AddChild(MakeDynLabel(topName, Gold, SubFs, bold: true, wrap: true));
            if (topProb.HasValue)
                r1.AddChild(MakeBadge($"{topProb.Value * 100.0:F0}%", Gold));
        }
        else if (branch != null)
        {
            r1.AddChild(MakeBadge("★", Cyan));
            r1.AddChild(MakeDynLabel(Field(branch, "label"), Cream, SubFs, bold: true, wrap: true));
        }
        else
        {
            r1.AddChild(MakeDynLabel(ScreenDisplayName("MAP"), Gold, SubFs, bold: true, wrap: true));
        }
        vb.AddChild(r1);

        if (branch != null)
        {
            double doorHp = OptDouble(branch["expected_boss_door_hp"]) ?? 0.0;
            double wipe = OptDouble(branch["route_wipe_prob"]) ?? 0.0;
            double? bossPass = OptDouble(branch["double_boss_pass_at_door_hp"]) ?? OptDouble(branch["boss_pass_at_door_hp"]);

            HFlowContainer r2 = MakeMinimalFlowRow();
            if (preview?["map_branch"] != null)
                r2.AddChild(MakeBadge(T("预览", "Hover"), Cyan));
            r2.AddChild(MakeDynLabel(T($"门前{doorHp:F0}血", $"Door {doorHp:F0}HP"), Cream, MicroFs, bold: true, wrap: false));
            r2.AddChild(MakeDynLabel(T($"暴毙{PctText(wipe)}", $"Wipe {PctText(wipe)}"), DeathColorVal(wipe), MicroFs, bold: true, wrap: false));
            if (bossPass.HasValue)
                r2.AddChild(MakeDynLabel($"Boss {bossPass.Value * 100.0:F0}%", PassColorVal(bossPass.Value), MicroFs, bold: false, wrap: false));
            vb.AddChild(r2);
        }
        else
        {
            AddMicroThreatRowIfPresent(vb, radar);
        }
    }

    private void RenderMinimalMacroContent(
        VBoxContainer vb,
        JsonObject resp,
        string screen,
        JsonObject? radar,
        JsonObject? preview,
        int top,
        string topName,
        double? topProb,
        bool conflict)
    {
        HFlowContainer r1 = MakeMinimalFlowRow();
        if (conflict)
        {
            r1.AddChild(MakeBadge(T("冲突", "Conflict"), Bad));
            r1.AddChild(MakeDynLabel(T("首选冲突", "Pick conflict"), Bad, SubFs, bold: true, wrap: true));
        }
        else if (top >= 0 && !string.IsNullOrEmpty(topName))
        {
            r1.AddChild(MakeBadge("★", Gold));
            r1.AddChild(MakeDynLabel(topName, Gold, SubFs, bold: true, wrap: true));
            if (topProb.HasValue)
                r1.AddChild(MakeBadge($"{topProb.Value * 100.0:F0}%", Gold));
        }
        else if (screen == "REST" && resp["v2"]?["rest"] is JsonObject restObj)
        {
            string rec = Field(restObj, "recommended_action");
            r1.AddChild(MakeBadge(rec == "rest" ? T("休息", "Rest") : T("敲牌", "Smith"), rec == "rest" ? Mid : Good));
            r1.AddChild(MakeDynLabel(Field(restObj, "verdict"), Cream, SubFs, bold: true, wrap: true));
        }
        else if (screen == "SHOP" && resp["v2"]?["shop"]?["top_baskets"] is JsonArray bsk && bsk.Count > 0 && bsk[0] is JsonObject b0)
        {
            var items = new List<string>();
            if (b0["items"] is JsonArray arr)
                foreach (JsonNode? x in arr) if (x is JsonValue xv && xv.TryGetValue<string>(out string? s) && !string.IsNullOrEmpty(s)) items.Add(s);
            r1.AddChild(MakeBadge(T("篮", "Buy"), Gold));
            r1.AddChild(MakeDynLabel(items.Count > 0 ? string.Join(" + ", items) : ScreenDisplayName(screen), Cream, SubFs, bold: true, wrap: true));
        }
        else
        {
            r1.AddChild(MakeDynLabel(ScreenDisplayName(screen), Gold, SubFs, bold: true, wrap: true));
        }
        vb.AddChild(r1);

        if (preview != null)
        {
            double? dr = OptDouble(preview["delta_weighted_risk"]);
            HFlowContainer r2 = MakeMinimalFlowRow();
            r2.AddChild(MakeDynLabel($"▸ {Field(preview, "label")}", Cyan, MicroFs, bold: true, wrap: true));
            if (dr.HasValue && Math.Abs(dr.Value) >= 0.2)
                r2.AddChild(MakeDynLabel($"Δ{dr.Value:+0.0;-0.0}", dr.Value <= -0.8 ? Good : (dr.Value >= 0.8 ? Bad : Mid), MicroFs, bold: false, wrap: false));
            vb.AddChild(r2);
            return;
        }

        if (resp["rationale"]?["ablation"] is JsonObject abl
            && Field(abl, "status") == "verified"
            && abl["bullets"] is JsonArray abArr
            && abArr.Count > 0
            && abArr[0] is JsonValue bv
            && bv.TryGetValue<string>(out string? flip0)
            && !string.IsNullOrWhiteSpace(flip0))
        {
            vb.AddChild(MakeDynLabel("↻ " + flip0, Cyan, MicroFs, bold: false, wrap: true));
            return;
        }

        if (screen == "REST" && resp["v2"]?["rest"] is JsonObject rest2 && rest2["heal"] is JsonObject hl && OptDouble(hl["delta_act_risk"]) is double hdr)
        {
            string smithTxt = "";
            if (rest2["top_smith"] is JsonArray sms && sms.Count > 0 && sms[0] is JsonObject s0)
                smithTxt = T($" · 敲{Field(s0, "display_name")} Δ{OptDouble(s0["delta_act_risk"]) ?? 0:+0.0;-0.0}",
                    $" · {Field(s0, "display_name")} Δ{OptDouble(s0["delta_act_risk"]) ?? 0:+0.0;-0.0}");
            vb.AddChild(MakeDynLabel(T($"睡 Δ{hdr:+0.0;-0.0}{smithTxt}", $"Rest Δ{hdr:+0.0;-0.0}{smithTxt}"), Muted, MicroFs, bold: false, wrap: true));
            return;
        }

        AddMicroThreatRowIfPresent(vb, radar);
    }

    private void AddMicroThreatRowIfPresent(VBoxContainer vb, JsonObject? radar)
    {
        if (_cfg.ThreatView == 2 || radar == null) return;
        JsonObject? elite = null, boss = null;
        if (radar["elites"] is JsonArray elites)
        {
            foreach (JsonNode? n in elites)
            {
                if (n is not JsonObject row || row["direct_pass"] is not JsonObject || OptBool(row["is_last_elite"])) continue;
                if (elite == null || (OptDouble(row["risk_score"]) ?? 0) > (OptDouble(elite["risk_score"]) ?? 0))
                    elite = row;
            }
        }
        if (radar["bosses"] is JsonArray bosses)
        {
            foreach (JsonNode? n in bosses)
            {
                if (n is JsonObject row && row["direct_pass"] is JsonObject && OptBool(row["is_visible_boss"]))
                {
                    boss = row;
                    break;
                }
            }
        }
        if (elite == null && boss == null) return;

        HFlowContainer rowFlow = MakeMinimalFlowRow();
        if (elite != null)
        {
            double pd = OptDouble(elite["p_death"]) ?? 0.0;
            double hp = OptDouble(elite["surv_mean_hp"]) ?? 0.0;
            rowFlow.AddChild(MakeDynLabel(T($"精 死{PctText(pd)}/-{hp:F0}", $"El {PctText(pd)}/-{hp:F0}"), DeathColorVal(pd), MicroFs, bold: false, wrap: false));
        }
        if (boss != null)
        {
            double pd = OptDouble(boss["p_death"]) ?? 0.0;
            double hp = OptDouble(boss["surv_mean_hp"]) ?? 0.0;
            rowFlow.AddChild(MakeDynLabel(T($"王 死{PctText(pd)}/-{hp:F0}", $"Boss {PctText(pd)}/-{hp:F0}"), DeathColorVal(pd), MicroFs, bold: false, wrap: false));
        }
        vb.AddChild(rowFlow);
    }

    private void AppendMinimalWhiteboxStatusDotsIfAny(VBoxContainer vb, JsonObject resp)
    {
        var dots = PredictionDisplay.ExtractMinimalWhiteboxDots(resp, SpireLens.Decisions.Labels.Chinese, maxDots: 2);
        if (dots.Length == 0) return;

        HFlowContainer dotFlow = MakeMinimalFlowRow();
        dotFlow.MouseFilter = Control.MouseFilterEnum.Pass;
        foreach (var d in dots)
        {
            Color dCol = SaeBadgeColor(d.ConceptId, d.TargetSource);
            PanelContainer dotPill = MakeDynCard(CardAltBg, new Color(dCol, 0.72f), leftAccentW: 2, padH: 4f, padV: 2f, radius: 3);
            dotPill.MouseFilter = Control.MouseFilterEnum.Pass;
            dotPill.TooltipText = d.Tooltip;
            dotPill.GuiInput += ev =>
            {
                if (_isRendering || _disposed) return;
                OnHeaderGuiInput(ev);
            };
            dotPill.AddChild(MakeDynLabel($"◈ {d.Label}", dCol, MicroFs, bold: true, wrap: false));
            dotFlow.AddChild(dotPill);
        }
        vb.AddChild(dotFlow);
    }

    private void AppendMinimalWishHitIfAny(VBoxContainer vb, JsonObject resp)
    {
        if (_cfg.WishView != 0 || _wishPins.Count == 0) return;
        var offered = WishOffers(resp).ToLookup(o => o.Key, o => o.Note);
        var hits = new List<string>();
        foreach (WishItem pin in _wishPins)
        {
            if (offered.Contains(pin.Key))
                hits.Add($"{WishLabel(pin.Key.Kind)}·{pin.Name}");
        }
        if (hits.Count == 0) return;
        vb.AddChild(MakeDynLabel(T("★心愿 ", "★Wish ") + string.Join(" · ", hits), Gold, MicroFs, bold: true, wrap: true));
    }

    private static HFlowContainer MakeMinimalFlowRow()
    {
        HFlowContainer hf = new HFlowContainer
        {
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
            MouseFilter = Control.MouseFilterEnum.Ignore,
        };
        hf.AddThemeConstantOverride("h_separation", 5);
        hf.AddThemeConstantOverride("v_separation", 2);
        return hf;
    }
}
