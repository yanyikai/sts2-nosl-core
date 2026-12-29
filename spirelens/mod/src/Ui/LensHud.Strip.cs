using System;
using System.Collections.Generic;
using System.Text.Json.Nodes;
using Godot;

namespace SpireLens.Ui;

public sealed partial class LensHud
{
    private void RenderContext(JsonObject resp, JsonObject? preview, int top)
    {
        string screen = LastScreenKind ?? "";
        string title = ScreenDisplayName(screen);
        if (top >= 0 && resp["policy"]?["candidates"] is JsonArray actions)
        {
            foreach (JsonNode? action in actions)
            {
                if (OptInt(action?["action_idx"]) != top) continue;
                string name = _lastLocalLabels != null && top < _lastLocalLabels.Count
                    ? _lastLocalLabels[top] : Field(action, "label");
                title = T($"推荐 · {name}", $"Pick · {name}");
                break;
            }
        }
        if (screen == "COMBAT" && (_externalAdvisorActive || top < 0))
            _corePrimaryBtn.Visible = false;

        _corePrimaryBtn.Text = title;
        _corePrimaryBtn.TooltipText = T($"点击展开/收起可视化详情面板 ({_cfg.ToggleExpandKey})", $"Click to expand/collapse visual dashboard ({_cfg.ToggleExpandKey})");

        // Screen-specific concise visual compact insight card
        if (screen == "MAP" && resp["v2"]?["map_routes"] is JsonObject map)
        {
            RenderMapCompactStrip(map, preview, top);
        }
        else if (screen == "SHOP" && resp["v2"]?["shop"] is JsonObject shop)
        {
            RenderShopCompactStrip(shop, preview);
        }
        else if (screen == "REST" && resp["v2"]?["rest"] is JsonObject rest)
        {
            RenderRestCompactStrip(rest, preview);
        }
        else if (screen == "EVENT" && resp["v2"]?["delayed_event"] is JsonObject dev)
        {
            RenderDelayedEventCompactStrip(dev);
        }
        else if (preview != null && screen != "CARD_REWARD")
        {
            string effect = Field(preview["risk_breakdown"], "plain_explain");
            string hpNote = ExpectedHpNote(preview);
            RenderInsightCard($"{Field(preview, "label")} · {effect}".TrimEnd(' ', '·'), hpNote, Cyan);
        }
        else if (screen != "COMBAT" && resp["rationale"]?["exact_mechanics"] is JsonArray facts && facts.Count > 0)
        {
            string? firstFact = facts[0]?.GetValue<string>();
            if (!string.IsNullOrWhiteSpace(firstFact))
                RenderInsightCard(firstFact, null, GoldDim);
        }

        // Auto-Ablation Flip Banner on ALL non-combat screens (Shop / Event / Map / Rest / CardSelect)
        RenderCompactFlipBanner(resp["rationale"] as JsonObject, "");
    }

    private void RenderMapCompactStrip(JsonObject map, JsonObject? preview, int top)
    {
        JsonObject? branch = preview?["map_branch"] as JsonObject;
        if (branch == null && map["branches"] is JsonArray branches)
        {
            foreach (JsonNode? b in branches)
            {
                if (b is JsonObject item && (top >= 0 ? OptInt(item["action_idx"]) == top : OptBool(item["is_recommended"])))
                {
                    branch = item;
                    break;
                }
            }
        }
        if (branch == null) return;

        _insightHost.Visible = true;
        int maxHp = Math.Max(1, OptInt(_lastReply?["radar"]?["max_hp"]) ?? 80);
        double doorHp = OptDouble(branch["expected_boss_door_hp"]) ?? 0.0;
        double wipe = OptDouble(branch["route_wipe_prob"]) ?? 0.0;
        double? bossPass = OptDouble(branch["double_boss_pass_at_door_hp"]) ?? OptDouble(branch["boss_pass_at_door_hp"]);
        bool isDouble = branch["double_boss_pass_at_door_hp"] != null;

        Color accent = wipe >= 0.20 ? Bad : (wipe >= 0.08 ? Mid : Good);
        PanelContainer card = MakeDynCard(CardBg, SubtleBorder, leftAccentW: 2, padH: 8f, padV: 5f);
        card.MouseFilter = Control.MouseFilterEnum.Stop;
        card.GuiInput += ev =>
        {
            if (_isRendering || _disposed) return;
            if (ev is InputEventMouseButton mb && mb.Pressed && mb.ButtonIndex == MouseButton.Left)
                OpenExpandedTab(TabRoutes);
        };

        VBoxContainer vb = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
        vb.AddThemeConstantOverride("separation", 4);
        card.AddChild(vb);

        HBoxContainer hdr = new HBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
        hdr.AddThemeConstantOverride("separation", 5);
        hdr.AddChild(MakeBadge(preview != null ? T("预览路线", "Preview") : T("主路线", "Focus"), Cyan));
        hdr.AddChild(MakeDynLabel(Field(branch, "label"), Cream, BodyFs, bold: true, wrap: true));
        if (bossPass.HasValue)
            hdr.AddChild(MakeBadge((isDouble ? T("双王", "2-Boss") : "Boss") + $" {bossPass.Value * 100:F0}%", PassColorVal(bossPass.Value)));
        vb.AddChild(hdr);

        // Compact 3-KPI Route Row: Next Fire HP | Boss Door HP | Route Wipe%
        HBoxContainer kpis = new HBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
        kpis.AddThemeConstantOverride("separation", 4);
        vb.AddChild(kpis);

        if (branch["next_fire"] is JsonObject nf && OptBool(nf["has_rest"]) && OptDouble(nf["hp"]) is double nfHp)
        {
            int stp = OptInt(nf["steps"]) ?? 0;
            kpis.AddChild(MakeKpiTile(
                stp == 0 ? T("下一格火堆", "Next Fire") : T($"火堆前({stp}步)", $"Pre-Fire({stp})"),
                $"{nfHp:F0} HP",
                nfHp >= maxHp * 0.45 ? Good : (nfHp >= maxHp * 0.25 ? Mid : Bad)
            ));
        }
        kpis.AddChild(MakeKpiTile(
            T("预计门前血", "Est. Door HP"),
            $"{doorHp:F0} HP",
            doorHp >= maxHp * 0.55 ? Good : (doorHp >= maxHp * 0.30 ? Mid : Bad)
        ));
        kpis.AddChild(MakeKpiTile(
            T("路上暴毙", "Route Wipe"),
            PctText(wipe),
            DeathColorVal(wipe)
        ));

        vb.AddChild(MakeMeterBar((float)Math.Clamp(doorHp / maxHp, 0.04, 1.0), doorHp >= maxHp * 0.5 ? Good : Mid, baseHeight: 6f));

        string histLine = Field(branch["history"], "line");
        if (!string.IsNullOrWhiteSpace(histLine))
            vb.AddChild(MakeDynLabel(histLine, Gold, MicroFs, bold: false, wrap: true));

        _insightHost.AddChild(card);
    }

    private void RenderShopCompactStrip(JsonObject shop, JsonObject? preview)
    {
        if (preview != null)
        {
            string eff = Field(preview["risk_breakdown"], "plain_explain");
            RenderInsightCard($"{Field(preview, "label")} · {eff}".TrimEnd(' ', '·'), ExpectedHpNote(preview), Cyan);
            return;
        }
        if (shop["top_baskets"] is JsonArray baskets && baskets.Count > 0 && baskets[0] is JsonObject topB)
        {
            var names = new List<string>();
            if (topB["items"] is JsonArray itms)
                foreach (JsonNode? x in itms) if (x?.GetValue<string>() is { Length: > 0 } s) names.Add(s);
            int price = OptInt(topB["total_price"]) ?? 0;
            int left = OptInt(topB["gold_left"]) ?? 0;
            double dr = OptDouble(topB["sum_delta_risk"]) ?? 0.0;
            string head = names.Count > 0
                ? T($"预算内推荐买法：{string.Join(" + ", names)}（{price}G，余 {left}G，本幕战损 {dr:+0.0;-0.0;0.0}）",
                    $"Best Buys: {string.Join(" + ", names)} ({price}G, {left}G left, Δ{dr:+0.0;-0.0;0.0})")
                : "";
            string pSum = Field(shop["price_thresholds"], "summary");
            RenderInsightCard(head, pSum, Gold);
            return;
        }
        if (shop["price_thresholds"] is JsonObject pt && Field(pt, "summary") is { Length: > 0 } ps)
            RenderInsightCard(ps, null, Gold);
    }

    private void RenderRestCompactStrip(JsonObject rest, JsonObject? preview)
    {
        if (preview != null)
        {
            RenderInsightCard($"{Field(preview, "label")} · {Field(preview["risk_breakdown"], "plain_explain")}".TrimEnd(' ', '·'),
                ExpectedHpNote(preview), Cyan);
            return;
        }
        string verdict = Field(rest, "verdict");
        string rec = Field(rest, "recommended_action");
        string sub = "";
        if (rest["heal"] is JsonObject hl && OptDouble(hl["delta_act_risk"]) is double hdr)
        {
            string smithPart = "";
            if (rest["top_smith"] is JsonArray sms && sms.Count > 0 && sms[0] is JsonObject s0)
                smithPart = T($"  |  最值得锻造 {Field(s0, "display_name")}（战损 {OptDouble(s0["delta_act_risk"]) ?? 0:+0.0;-0.0;0.0}）",
                    $"  |  Top Smith {Field(s0, "display_name")} (Δ{OptDouble(s0["delta_act_risk"]) ?? 0:+0.0;-0.0;0.0})");
            sub = T($"休息回血 战损 {hdr:+0.0;-0.0;0.0}{smithPart}", $"Rest ΔLoss {hdr:+0.0;-0.0;0.0}{smithPart}");
        }
        RenderInsightCard(verdict, sub, rec == "rest" ? Mid : Good);
    }

    private void RenderDelayedEventCompactStrip(JsonObject dev)
    {
        string? s1 = (dev["stage1_bullets"] is JsonArray a1 && a1.Count > 0) ? a1[0]?.GetValue<string>() : null;
        string? rn = Field(dev, "reachability_note");
        string? s2 = (dev["stage2_bullets"] is JsonArray a2 && a2.Count > 0) ? a2[0]?.GetValue<string>() : null;
        string headline = !string.IsNullOrWhiteSpace(s1) ? T("眼前：", "Now: ") + s1 : Field(dev, "display_name");
        string second = !string.IsNullOrWhiteSpace(s2) ? T("后续：", "Later: ") + s2 : (rn ?? "");
        RenderInsightCard(headline, second, Gold);
    }
}
