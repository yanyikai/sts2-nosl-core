using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Text.Json.Nodes;
using Godot;

namespace SpireLens.Ui;

public sealed partial class LensHud
{
    private void RenderExpandedDashboard(JsonObject resp, JsonObject? preview)
    {
        ClearChildren(_detailInner);
        if (_activeTab == TabDecision) RenderDecisionAblationTab(resp, preview);
        else if (_activeTab == TabRadar) RenderRadarTab(resp);
        else if (_activeTab == TabRoutes) { RenderWhiteboxMapGuardrailExpanded(resp); RenderRoutesTab(resp, preview); }
        else RenderDeckWishTab(resp, preview);

        string actDisp = Field(resp["radar"], "act_display");
        int? floor = OptInt(resp["radar"]?["act_floor"]);
        string radarVer = "v2.2";
        if (resp["slots"]?["radar_versions"] is JsonArray rvArr && rvArr.Count > 0 && rvArr[0] is JsonValue rvv
            && rvv.TryGetValue<string>(out string? rvStr) && !string.IsNullOrWhiteSpace(rvStr))
        {
            string cleanRv = rvStr.Trim();
            if (cleanRv.StartsWith("radarnet_", StringComparison.OrdinalIgnoreCase))
                cleanRv = cleanRv.Substring("radarnet_".Length);
            radarVer = cleanRv.StartsWith("v", StringComparison.OrdinalIgnoreCase) ? cleanRv : $"v{cleanRv}";
        }
        string meta = !string.IsNullOrEmpty(actDisp) && floor.HasValue
            ? $"{actDisp} F{floor.Value} · RadarNet {radarVer}"
            : $"SpireLens {Entry.Version} · RadarNet {radarVer}";
        _footerMetaLbl.Text = meta;
    }

    // =========================================================================
    // TAB 0: 决策 · 消融 (Policy Chart + Auto-Ablation Cards + Macro Visuals)
    // =========================================================================
    private void RenderDecisionAblationTab(JsonObject resp, JsonObject? preview)
    {
        string screen = LastScreenKind ?? "";
        var policy = resp["policy"] as JsonObject;
        var rationale = resp["rationale"] as JsonObject;
        var v2 = resp["v2"] as JsonObject;

        // 1. Policy Top-K Horizontal Bar Chart
        if (OptBool(policy?["mounted"]) && policy?["candidates"] is JsonArray cands && cands.Count > 0)
        {
            RenderPolicyRankingCard(policy, cands, preview);
        }

        // 1b. Slot-3 White-Box 3-Bar Additive Decision Ledger & Read-Only Coach Personas (T16 / W2-01)
        RenderWhiteboxLedgerAndPersonasCard(resp, policy, preview);

        // 1c. Slot-3 White-Box Archetype Evaluation & Candidate Relic Bi-Directional Resonance (W2-02)
        RenderWhiteboxArchetypeAndRelicCards(resp);

        // 2. Unified Auto-Ablation Visual Card (Boundaries + Probes + Combo + Shop Chain)
        if (rationale?["ablation"] is JsonObject abl)
        {
            RenderAblationVisualCard(abl);
        }

        // 3. Screen-Specific Structured Macro Cards
        if (screen == "CARD_REWARD" && rationale != null)
        {
            RenderCardRewardExpandedCard(resp, rationale, preview);
        }
        else if (screen == "SHOP" && v2?["shop"] is JsonObject shop)
        {
            RenderShopExpandedCards(shop);
        }
        else if (screen == "REST" && v2?["rest"] is JsonObject rest)
        {
            RenderRestExpandedCard(rest);
        }
        else if (screen == "EVENT" && v2?["delayed_event"] is JsonObject dev)
        {
            RenderDelayedEventExpandedCard(dev);
        }
        else if (screen == "COMBAT" && !_combatOverlaySuppressed && resp["combat"] is JsonObject combat)
        {
            RenderCombatExpandedCard(combat, rationale);
        }
        else if (screen == "MAP" && v2?["map_routes"] is JsonObject map)
        {
            RenderMapRoutesSummaryCard(map, preview, maxBranches: 2);
        }

        // 4. Counterfactual Risk Comparison Bars (when non-CARD_REWARD counterfactuals exist)
        if (screen != "CARD_REWARD" && screen != "MAP" && rationale?["counterfactuals"] is JsonArray cfs && cfs.Count > 0)
        {
            RenderCounterfactualBarsCard(cfs, preview);
        }

        // 5. Divergence & Exact Mechanics Card
        RenderMechanicsAndDivergenceCard(rationale);
    }

    private void RenderPolicyRankingCard(JsonObject policy, JsonArray cands, JsonObject? preview)
    {
        double? pwin = OptDouble(policy["p_win"]);
        int topAct = OptInt(policy["top_action_idx"]) ?? -1;
        int? focusAct = _choicePin ?? _hudHoverAction ?? _hoveredRewardAction ?? OptInt(preview?["action_idx"]);

        PanelContainer card = MakeDynCard(CardBg, new Color(Gold, 0.58f), leftAccentW: 3, padH: 8f, padV: 6f);
        VBoxContainer vb = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
        vb.AddThemeConstantOverride("separation", 4);
        card.AddChild(vb);

        string winBadge = pwin.HasValue ? T($"胜率 {pwin.Value * 100.0:F1}%", $"Win {pwin.Value * 100.0:F1}%") : "";
        vb.AddChild(MakeSectionHeaderRow(T("✦ 主策略排序", "✦ Policy Ranking"), Gold, winBadge, Gold));

        int lim = Math.Min(5, cands.Count);
        for (int i = 0; i < lim; i++)
        {
            if (cands[i] is not JsonObject c) continue;
            int ai = OptInt(c["action_idx"]) ?? -1;
            double prob = OptDouble(c["prob"]) ?? 0.0;
            bool banned = OptBool(c["banned"]);
            bool isTop = ai == topAct;
            bool isFocus = focusAct.HasValue && ai == focusAct.Value;
            string lbl = (_lastLocalLabels != null && ai >= 0 && ai < _lastLocalLabels.Count)
                ? _lastLocalLabels[ai]
                : Field(c, "label");

            VBoxContainer rowBox = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
            rowBox.AddThemeConstantOverride("separation", 2);
            vb.AddChild(rowBox);

            HBoxContainer line = new HBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
            line.AddThemeConstantOverride("separation", 5);
            rowBox.AddChild(line);

            Color nameCol = banned ? Bad : isFocus ? Cyan : isTop ? Gold : Cream;
            string rankStr = banned ? "✕" : isFocus ? "▶" : isTop ? "★" : $"#{i + 1}";
            line.AddChild(MakeDynLabel(rankStr, nameCol, SubFs, bold: true, wrap: false));
            line.AddChild(MakeDynLabel(lbl, nameCol, SubFs, bold: isTop || isFocus, wrap: true));
            if (banned) line.AddChild(MakeBadge(T("限制", "Ban"), Bad));
            line.AddChild(MakeDynLabel($"{prob * 100.0:F0}%", nameCol, SubFs, bold: true, wrap: false, align: HorizontalAlignment.Right));

            Color barCol = banned ? Bad : isFocus ? Cyan : isTop ? Gold : (prob >= 0.20 ? Good : Muted);
            rowBox.AddChild(MakeMeterBar((float)Math.Clamp(prob, 0.02, 1.0), barCol, baseHeight: 5f));

            string banReason = Field(c, "ban_reason");
            if (banned && !string.IsNullOrWhiteSpace(banReason))
                rowBox.AddChild(MakeDynLabel(banReason, Bad, MicroFs, bold: false, wrap: true));
        }

        _detailInner.AddChild(card);
    }

    private void RenderAblationVisualCard(JsonObject abl)
    {
        string status = Field(abl, "status");
        string vk = Field(abl, "verdict_kind");
        string sum = Field(abl, "summary");
        if (status == "unavailable")
        {
            string message = string.IsNullOrWhiteSpace(sum)
                ? T("消融证据不足，暂无可核验的改选条件。", "Insufficient evidence for a switch condition.")
                : sum;
            _detailInner.AddChild(MakeDynLabel(message, Muted, SubFs, bold: false, wrap: true));
            return;
        }
        if (status != "verified" && status != "pending") return;

        (string vBadge, Color accent) = status == "pending"
            ? (T("消融计算中", "Computing"), Muted)
            : vk switch
            {
                "flipped_single" => (T("单条件翻转", "Single Flip"), Cyan),
                "flipped_combo" => (T("双因子组合翻转", "2-Factor Combo"), Gold),
                "no_flip_observed" or "locked_strong" => (T("已测点未改选", "No flip observed"), Mid),
                _ => (T("消融已复核", "Verified"), Cyan),
            };

        PanelContainer card = MakeDynCard(FlipBg, new Color(accent, 0.78f), leftAccentW: 3, padH: 8f, padV: 6f);
        VBoxContainer vb = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
        vb.AddThemeConstantOverride("separation", 5);
        card.AddChild(vb);

        vb.AddChild(MakeSectionHeaderRow(T("◈ 全自动反事实消融", "◈ Auto-Ablation Analysis"), accent, vBadge, accent));

        if (!string.IsNullOrWhiteSpace(sum))
            vb.AddChild(MakeDynLabel(sum, Cream, BodyFs, bold: true, wrap: true));

        if (status == "pending")
        {
            _detailInner.AddChild(card);
            return;
        }

        if (abl["extra"]?["exhaustive_scan"] is JsonObject exScan)
        {
            int poolN = OptInt(exScan["pool_cards_tested"]) ?? 0;
            int rmN = OptInt(exScan["deck_removes_tested"]) ?? 0;
            int addF = OptInt(exScan["verified_add_flips"]) ?? 0;
            int rmF = OptInt(exScan["verified_remove_flips"]) ?? 0;
            int unvExtra = OptInt(exScan["unverified_extra_flips"]) ?? 0;
            if (poolN > 0 || rmN > 0)
            {
                string extraZh = unvExtra > 0 ? $"（另有 {unvExtra} 项初筛候选）" : "";
                string extraEn = unvExtra > 0 ? $" (+{unvExtra} batch candidates)" : "";
                string covZh = $"全池穷举（不含无色）：本职单人池 {poolN} 张 · 当前牌组 {rmN} 种删牌｜实测改选：换/加 {addF} 张 · 删牌 {rmF} 种{extraZh}";
                string covEn = $"Exhaustive scan (no colorless): {poolN} class cards · {rmN} deck removals | verified flips: {addF} swap/add · {rmF} remove{extraEn}";
                vb.AddChild(MakeDynLabel(T(covZh, covEn), Muted, MicroFs, bold: false, wrap: true));
            }
        }

        if (OptInt(abl["coverage"]?["failed"]) is int failed && failed > 0)
            vb.AddChild(MakeDynLabel(T($"有 {failed} 次探测失败，仅显示成功核验的点。",
                $"{failed} probes failed. Only checked points are shown."), WarnOrange, SubFs, bold: false, wrap: true));
        if (abl["boundaries"] is JsonArray bds)
        {
            foreach (JsonNode? bn in bds)
            {
                if (bn is not JsonObject bd) continue;
                string newTop = Field(bd, "new_top_label");
                if (PredictionDisplay.ProbePair(bd, newTop, true) is string zh)
                    vb.AddChild(MakeDynLabel(T(zh, PredictionDisplay.ProbePair(bd, newTop, false) ?? ""),
                        Cyan, SubFs, bold: false, wrap: true));
            }
        }

        // B. Single-Factor Flips (and Top Margin Reducers when no flip is observed)
        bool isSingleVerdict = Field(abl, "verdict_kind") == "flipped_single";
        if (abl["probes"] is JsonArray probes && probes.Count > 0)
        {
            var flips = new List<JsonObject>();
            var reducers = new List<JsonObject>();
            foreach (JsonNode? pn in probes)
            {
                if (pn is not JsonObject po || OptBool(po["is_control"])) continue;
                bool isDose2 = (OptInt(po["dose"]) ?? 1) >= 2;
                if (OptBool(po["flipped"]))
                {
                    if (isSingleVerdict && isDose2) continue;
                    flips.Add(po);
                }
                else if (OptDouble(po["delta_d_a_b"]) is double dd && dd < -0.10) reducers.Add(po);
            }
            reducers.Sort((a, b) => (OptDouble(a["delta_d_a_b"]) ?? 0).CompareTo(OptDouble(b["delta_d_a_b"]) ?? 0));

            int shownF = 0;
            foreach (JsonObject sf in flips)
            {
                string grp = ProbeGroupLabel(Field(sf, "group"));
                string pLbl = Field(sf, "label");
                string newTop = Field(sf, "new_top_label");
                double? dNet = OptDouble(sf["delta_net"]);
                bool isDose2 = (OptInt(sf["dose"]) ?? 1) >= 2;
                Color accentCol = isDose2 ? Gold : Good;

                PanelContainer pRow = MakeDynCard(CardAltBg, new Color(accentCol, 0.48f), leftAccentW: 2, padH: 6f, padV: 4f, radius: 4);
                VBoxContainer pvb = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
                pvb.AddThemeConstantOverride("separation", 3);
                pRow.AddChild(pvb);
                HBoxContainer ph = new HBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
                ph.AddThemeConstantOverride("separation", 5);
                ph.AddChild(MakeBadge(isDose2 ? T("双卡回退（单卡未翻）", "2-Card Fallback") : grp, accentCol));
                ph.AddChild(MakeDynLabel(pLbl, Cream, SubFs, bold: false, wrap: true));
                pvb.AddChild(ph);
                HFlowContainer pOut = new HFlowContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill, MouseFilter = Control.MouseFilterEnum.Ignore };
                pOut.AddThemeConstantOverride("h_separation", 5);
                pOut.AddThemeConstantOverride("v_separation", 2);
                pOut.AddChild(MakeBadge(T($"→ 改选 {newTop}", $"→ {newTop}"), Gold));
                if (dNet.HasValue) pOut.AddChild(MakeBadge(T($"净效应 {dNet.Value:+0.00;-0.00}", $"net {dNet.Value:+0.00;-0.00}"), Cyan));
                pvb.AddChild(pOut);
                vb.AddChild(pRow);
                if (++shownF >= 6) break;
            }

            if (flips.Count == 0 && reducers.Count > 0)
            {
                vb.AddChild(MakeDynLabel(T("最接近翻选的因子（仍未翻转）：", "Strongest margin-closing factors (no flip):"), Muted, MicroFs, bold: true, wrap: true));
                int shownR = 0;
                foreach (JsonObject nr in reducers)
                {
                    string grp = ProbeGroupLabel(Field(nr, "group"));
                    string pLbl = Field(nr, "label");
                    double dd = OptDouble(nr["delta_d_a_b"]) ?? 0.0;
                    double? dNet = OptDouble(nr["delta_net"]);

                    PanelContainer pRow = MakeDynCard(CardAltBg, new Color(Mid, 0.40f), leftAccentW: 2, padH: 6f, padV: 4f, radius: 4);
                    VBoxContainer pvb = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
                    pvb.AddThemeConstantOverride("separation", 3);
                    pRow.AddChild(pvb);
                    HBoxContainer ph = new HBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
                    ph.AddThemeConstantOverride("separation", 5);
                    ph.AddChild(MakeBadge(grp, Mid));
                    ph.AddChild(MakeDynLabel(pLbl, Cream, SubFs, bold: false, wrap: true));
                    pvb.AddChild(ph);
                    HFlowContainer pOut = new HFlowContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill, MouseFilter = Control.MouseFilterEnum.Ignore };
                    pOut.AddThemeConstantOverride("h_separation", 5);
                    string mTxt = dNet.HasValue
                        ? T($"分差 {dd:+0.00;-0.00} · 净效应 {dNet.Value:+0.00;-0.00}", $"Δ{dd:+0.00;-0.00} · net {dNet.Value:+0.00;-0.00}")
                        : T($"分差 {dd:+0.00;-0.00}", $"Δ{dd:+0.00;-0.00}");
                    pOut.AddChild(MakeBadge(mTxt, Mid));
                    pvb.AddChild(pOut);
                    vb.AddChild(pRow);
                    if (++shownR >= 3) break;
                }
            }
        }

        // C. Minimal 2-Factor Combo Flips
        if (!isSingleVerdict && abl["combo_flips"] is JsonArray combos && combos.Count > 0)
        {
            int shownC = 0;
            foreach (JsonNode? cn in combos)
            {
                if (cn is not JsonObject co) continue;
                var parts = new List<string>();
                if (co["labels"] is JsonArray ls)
                    foreach (JsonNode? ln in ls) if (ln?.GetValue<string>() is { Length: > 0 } s) parts.Add(s);
                string newTop = Field(co, "new_top_label");

                PanelContainer cRow = MakeDynCard(CardAltBg, new Color(Gold, 0.65f), leftAccentW: 3, padH: 6f, padV: 4f, radius: 4);
                VBoxContainer cvb = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
                cvb.AddThemeConstantOverride("separation", 3);
                cRow.AddChild(cvb);
                HBoxContainer ch = new HBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
                ch.AddThemeConstantOverride("separation", 5);
                ch.AddChild(MakeBadge(T("双因子组合", "2x Combo"), Gold));
                ch.AddChild(MakeDynLabel(string.Join(" + ", parts), Cream, SubFs, bold: false, wrap: true));
                cvb.AddChild(ch);
                HFlowContainer cOut = new HFlowContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill, MouseFilter = Control.MouseFilterEnum.Ignore };
                cOut.AddThemeConstantOverride("h_separation", 5);
                cOut.AddChild(MakeBadge(T($"→ 改选 {newTop}", $"→ {newTop}"), Cyan));
                cvb.AddChild(cOut);
                vb.AddChild(cRow);
                if (++shownC >= 2) break;
            }
        }

        // D. Sequential Shop Purchase Chain (A -> B -> C)
        if (abl["extra"]?["planned_basket"] is JsonArray basket && basket.Count > 0)
        {
            PanelContainer bCard = MakeDynCard(CardAltBg, new Color(Gold, 0.55f), leftAccentW: 2, padH: 6f, padV: 5f, radius: 4);
            VBoxContainer bvb = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
            bvb.AddThemeConstantOverride("separation", 3);
            bCard.AddChild(bvb);
            bvb.AddChild(MakeDynLabel(T("🛒 顺序连买推演（策略逐步购买路径）：", "🛒 Sequential Purchase Plan:"), Gold, MicroFs, bold: true, wrap: true));

            var chainParts = new List<string>();
            int stepIdx = 1;
            foreach (JsonNode? step in basket)
            {
                string lbl = Field(step, "label");
                if (!string.IsNullOrWhiteSpace(lbl)) chainParts.Add($"[color=#EBC270][b]{stepIdx++}.[/b][/color] {Esc(lbl)}");
            }
            if (chainParts.Count > 0)
                bvb.AddChild(MakeDynRich(string.Join("  [color=#75DCFA]→[/color]  ", chainParts), SubFs));
            vb.AddChild(bCard);
        }

        // D2. Sequential Card-Select Priority Fallback Chain (if #1 already upgraded/removed -> #2 -> #3)
        if (abl["extra"]?["priority_chain"] is JsonArray prioChain && prioChain.Count > 0)
        {
            PanelContainer pCard = MakeDynCard(CardAltBg, new Color(Cyan, 0.50f), leftAccentW: 2, padH: 6f, padV: 5f, radius: 4);
            VBoxContainer pvb = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
            pvb.AddThemeConstantOverride("separation", 3);
            pCard.AddChild(pvb);
            pvb.AddChild(MakeDynLabel(T("🎯 顺位递补推演（若首选已处理/排除）：", "🎯 Priority Fallback Chain:"), Cyan, MicroFs, bold: true, wrap: true));

            var pParts = new List<string>();
            string firstEx = Field(prioChain[0], "excluded_label");
            if (!string.IsNullOrWhiteSpace(firstEx))
                pParts.Add($"[color=#EBC270][b]#1[/b][/color] {Esc(firstEx)}");
            int pStep = 2;
            foreach (JsonNode? step in prioChain)
            {
                string nxt = Field(step, "next_top_label");
                double? np = OptDouble(step?["next_top_prob"]);
                string pct = np.HasValue ? $" [color=#9AA5B8]({np.Value * 100.0:F0}%)[/color]" : "";
                if (!string.IsNullOrWhiteSpace(nxt))
                    pParts.Add($"[color=#75DCFA][b]#{pStep++}[/b][/color] {Esc(nxt)}{pct}");
            }
            if (pParts.Count > 1)
                pvb.AddChild(MakeDynRich(string.Join("  [color=#75DCFA]→[/color]  ", pParts), SubFs));
            vb.AddChild(pCard);
        }

        // E. Fallback bullets if structured arrays were empty
        bool hadStructured = (abl["boundaries"] is JsonArray b1 && b1.Count > 0)
            || (abl["probes"] is JsonArray p1 && p1.Count > 0)
            || (abl["combo_flips"] is JsonArray c1 && c1.Count > 0);
        if (!hadStructured && abl["bullets"] is JsonArray bullets && bullets.Count > 0)
        {
            foreach (JsonNode? b in bullets)
            {
                string s = b?.GetValue<string>() ?? "";
                if (!string.IsNullOrWhiteSpace(s))
                    vb.AddChild(MakeDynLabel("• " + s, Cream, SubFs, bold: false, wrap: true));
            }
        }

        _detailInner.AddChild(card);
    }

    private static string ProbeGroupLabel(string grp) => grp switch
    {
        "boss" => T("Boss切换", "Boss"),
        "deck" or "deck_anchor" or "synergy" or "deck_synergy" => T("牌组协同", "Synergy"),
        "deck_power" => T("牌组强度", "Deck Power"),
        "deck_remove" => T("移出卡牌", "Card Removal"),
        "deck_upgrade" => T("已有升级", "Deck Upgrade"),
        "upgrade" or "offer_upgrade" => T("候选升级", "Offer Upgrade"),
        "relic" => T("遗物", "Relic"),
        "potion" => T("药水", "Potion"),
        "map_node" or "route" => T("路线吸引", "Route Node"),
        "map_node_group" => T("节点群组", "Node Group"),
        "map_avoid" => T("避险验证", "Hazard Avoid"),
        "shop_replace" or "shop" or "shop_opportunity" => T("缺货次选", "Shop Stock"),
        "shop_gold" => T("预算门槛", "Shop Gold"),
        "event_var" => T("事件数值", "Event Var"),
        "enemy_hp" => T("敌人血线", "Enemy HP"),
        "energy" => T("费用", "Energy"),
        _ => T("条件探针", "Probe"),
    };

    private void RenderCardRewardExpandedCard(JsonObject resp, JsonObject rationale, JsonObject? preview)
    {
        // Only show empirical flip/synergy/history evidence and counterfactual risk Δ bars (NO card-text descriptions!).
        var pf = rationale["policy_flips"] as JsonObject;
        var hist = rationale["pick_history"] as JsonObject;
        var syn = pf?["synergy_test"] as JsonObject;
        int topAct = OptBool(resp["policy"]?["mounted"]) ? (OptInt(resp["policy"]?["top_action_idx"]) ?? -1) : -1;
        int? inspect = _choicePin ?? _hudHoverAction ?? _hoveredRewardAction ?? OptInt(preview?["action_idx"]);

        // Focused per-candidate switch & probe breakdown when user pins or hovers a non-top candidate B
        if (inspect.HasValue && inspect.Value != topAct && pf?["by_action"]?[inspect.Value.ToString()] is JsonObject pfFocus)
        {
            string fName = Field(pfFocus, "label");
            if (string.IsNullOrEmpty(fName) && _lastLocalLabels != null && inspect.Value >= 0 && inspect.Value < _lastLocalLabels.Count)
                fName = _lastLocalLabels[inspect.Value];

            PanelContainer fCard = MakeDynCard(FlipBg, new Color(Cyan, 0.80f), leftAccentW: 3, padH: 8f, padV: 6f);
            VBoxContainer fvb = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
            fvb.AddThemeConstantOverride("separation", 4);
            fCard.AddChild(fvb);

            fvb.AddChild(MakeSectionHeaderRow(
                T($"◈ 专项对比 · 何时改选 [{fName}]", $"◈ Focus · When to pick [{fName}]"),
                Cyan,
                _choicePin == inspect.Value ? T("已锁定", "Pinned") : T("悬停中", "Hover"),
                Cyan));

            string ws = Field(pfFocus, "when_switch_short");
            if (!string.IsNullOrWhiteSpace(ws)) fvb.AddChild(MakeDynLabel(ws, Cream, SubFs, bold: true, wrap: true));
            string pn = Field(pfFocus, "probe_note_short");
            if (!string.IsNullOrWhiteSpace(pn)) fvb.AddChild(MakeDynLabel(pn, Muted, SubFs, bold: false, wrap: true));

            void AddProbeList(JsonArray? arr, string tagZh, string tagEn, Color col, int maxItems)
            {
                if (arr == null || arr.Count == 0) return;
                int shown = 0;
                foreach (JsonNode? node in arr)
                {
                    if (node is not JsonObject po) continue;
                    double dd = OptDouble(po["delta_d_a_b"]) ?? 0.0;
                    double dab = OptDouble(po["d_a_b"]) ?? 0.0;
                    PanelContainer pBox = MakeDynCard(CardAltBg, new Color(col, 0.45f), 2, 6f, 4f, 4);
                    VBoxContainer pvb = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
                    pvb.AddThemeConstantOverride("separation", 2);
                    pBox.AddChild(pvb);
                    HBoxContainer h = new HBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
                    h.AddThemeConstantOverride("separation", 5);
                    h.AddChild(MakeBadge(T(tagZh, tagEn), col));
                    h.AddChild(MakeDynLabel(Field(po, "label"), Cream, SubFs, bold: false, wrap: true));
                    pvb.AddChild(h);
                    HFlowContainer fl = new HFlowContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill, MouseFilter = Control.MouseFilterEnum.Ignore };
                    fl.AddThemeConstantOverride("h_separation", 5);
                    fl.AddChild(MakeBadge(T($"分差变化 {dd:+0.00;-0.00}", $"ΔD {dd:+0.00;-0.00}"), col));
                    fl.AddChild(MakeBadge(T($"剩余分差 {dab:+0.00;-0.00}", $"D(A,B) {dab:+0.00;-0.00}"), Muted));
                    pvb.AddChild(fl);
                    fvb.AddChild(pBox);
                    if (++shown >= maxItems) break;
                }
            }
            AddProbeList(pfFocus["flipped_probes"] as JsonArray, "翻选成功", "Flipped", Good, 3);
            AddProbeList(pfFocus["beat_a_third_won_probes"] as JsonArray, "超越首选", "Beat #1", Gold, 2);
            AddProbeList(pfFocus["gap_narrowed_probes"] as JsonArray, "拉近分差", "Closer", Mid, 3);

            _detailInner.AddChild(fCard);
        }

        var extraRows = new List<(string tag, Color col, string text)>();
        if (pf?["candidates"] is JsonArray pfCands)
        {
            foreach (JsonNode? pn in pfCands)
            {
                if (pn is JsonObject po && Field(po, "summary") is { Length: > 0 } pSum)
                {
                    string lbl = Field(po, "label");
                    extraRows.Add((string.IsNullOrEmpty(lbl) ? T("换选区间", "Switch") : lbl, Cyan, pSum));
                }
            }
        }
        if (syn != null && Field(syn, "summary") is { Length: > 0 } sSum)
            extraRows.Add((T("协同消融", "Synergy"), Cyan, sSum));
        if (hist != null && Field(hist, "summary") is { Length: > 0 } hSum)
            extraRows.Add((T("历史抓位", "History"), Gold, hSum));

        if (extraRows.Count > 0)
        {
            PanelContainer card = MakeDynCard(CardBg, new Color(Cyan, 0.55f), leftAccentW: 3, padH: 8f, padV: 6f);
            VBoxContainer vb = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
            vb.AddThemeConstantOverride("separation", 4);
            card.AddChild(vb);
            vb.AddChild(MakeSectionHeaderRow(T("◆ 补充换选复核与历史统计", "◆ Switch Verification & History"), Cyan));
            foreach (var (tag, col, text) in extraRows)
            {
                HBoxContainer row = new HBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
                row.AddThemeConstantOverride("separation", 5);
                row.AddChild(MakeBadge(tag, col));
                row.AddChild(MakeDynLabel(text, Cream, SubFs, bold: false, wrap: true));
                vb.AddChild(row);
            }
            _detailInner.AddChild(card);
        }

        // Pure quantitative counterfactual Δrisk bars across offered cards
        if (rationale["counterfactuals"] is JsonArray cfs && cfs.Count > 0)
        {
            RenderCounterfactualBarsCard(cfs, preview);
        }
    }

    private void RenderShopExpandedCards(JsonObject shop)
    {
        // 1. Optimal Budget Baskets
        if (shop["top_baskets"] is JsonArray baskets && baskets.Count > 0)
        {
            PanelContainer card = MakeDynCard(CardBg, new Color(Gold, 0.60f), leftAccentW: 3, padH: 8f, padV: 6f);
            VBoxContainer vb = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
            vb.AddThemeConstantOverride("separation", 5);
            card.AddChild(vb);

            vb.AddChild(MakeSectionHeaderRow(T("◆ 商店最优购物篮（预算背包）", "◆ Optimal Shop Baskets"), Gold));
            int rank = 1;
            foreach (JsonNode? bn in baskets)
            {
                if (bn is not JsonObject b) continue;
                var items = new List<string>();
                if (b["items"] is JsonArray arr)
                    foreach (JsonNode? x in arr) if (x?.GetValue<string>() is { Length: > 0 } s) items.Add(s);
                int price = OptInt(b["total_price"]) ?? 0;
                int left = OptInt(b["gold_left"]) ?? 0;
                double dr = OptDouble(b["sum_delta_risk"]) ?? 0.0;
                double da3 = (OptDouble(b["sum_delta_act3"]) ?? 0.0) * 100.0;
                bool joint = OptBool(b["joint_evaluated"]);

                PanelContainer bRow = MakeDynCard(CardAltBg, new Color(rank == 1 ? Gold : GoldDim, 0.55f), leftAccentW: rank == 1 ? 3 : 1, padH: 6f, padV: 5f, radius: 5);
                VBoxContainer bvb = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
                bvb.AddThemeConstantOverride("separation", 3);
                bRow.AddChild(bvb);

                HBoxContainer top = new HBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
                top.AddThemeConstantOverride("separation", 5);
                top.AddChild(MakeBadge($"#{rank}", rank == 1 ? Gold : Muted));
                top.AddChild(MakeDynLabel(string.Join(" + ", items), rank == 1 ? Gold : Cream, SubFs, bold: true, wrap: true));
                if (joint) top.AddChild(MakeBadge(T("联合评估", "Joint"), Cyan));
                bvb.AddChild(top);

                HFlowContainer stats = new HFlowContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill, MouseFilter = Control.MouseFilterEnum.Ignore };
                stats.AddThemeConstantOverride("h_separation", 6);
                stats.AddThemeConstantOverride("v_separation", 3);
                stats.AddChild(MakeBadge($"{price}G / {T("余", "Left ")}{left}G", Mid));
                stats.AddChild(MakeBadge(T($"风险分 {dr:+0.0;-0.0;0.0}", $"ΔRisk {dr:+0.0;-0.0;0.0}"), dr <= -0.8 ? Good : Muted));
                if (Math.Abs(da3) >= 0.5)
                    stats.AddChild(MakeBadge(T($"三层 {da3:+0.0;-0.0}%", $"Act3 {da3:+0.0;-0.0}%"), da3 > 0 ? Good : Bad));
                bvb.AddChild(stats);

                vb.AddChild(bRow);
                rank++;
            }
            _detailInner.AddChild(card);
        }

        // 2. Price Thresholds & Near-Miss Callout
        if (shop["price_thresholds"] is JsonObject pt && Field(pt, "summary") is { Length: > 0 } pSum)
        {
            PanelContainer pCard = MakeDynCard(CardAltBg, new Color(Cyan, 0.55f), leftAccentW: 3, padH: 8f, padV: 5f);
            VBoxContainer vb = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
            vb.AddThemeConstantOverride("separation", 3);
            pCard.AddChild(vb);
            vb.AddChild(MakeSectionHeaderRow(T("◆ 价格阈值实测", "◆ Price Thresholds"), Cyan));
            vb.AddChild(MakeDynLabel(pSum, Cream, SubFs, bold: false, wrap: true));
            string det = Field(pt, "details");
            if (!string.IsNullOrWhiteSpace(det))
                vb.AddChild(MakeDynLabel(det, Muted, MicroFs, bold: false, wrap: true));
            _detailInner.AddChild(pCard);
        }
    }

    private void RenderRestExpandedCard(JsonObject rest)
    {
        PanelContainer card = MakeDynCard(CardBg, new Color(Mid, 0.65f), leftAccentW: 3, padH: 8f, padV: 6f);
        VBoxContainer vb = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
        vb.AddThemeConstantOverride("separation", 5);
        card.AddChild(vb);

        string rec = Field(rest, "recommended_action");
        vb.AddChild(MakeSectionHeaderRow(T("◆ 火堆回血 vs 敲牌对账", "◆ Rest Heal vs Smith"), Mid,
            rec == "rest" ? T("建议休息", "Favor Rest") : rec == "smith" ? T("建议敲牌", "Favor Smith") : null,
            rec == "rest" ? Mid : Good));

        string verdict = Field(rest, "verdict");
        if (!string.IsNullOrWhiteSpace(verdict))
            vb.AddChild(MakeDynLabel(verdict, Good, SubFs, bold: true, wrap: true));

        var rows = new List<(string lbl, JsonObject obj, bool isHeal)>();
        if (rest["can_rest"]?.GetValue<bool>() != false && rest["heal"] is JsonObject hl)
            rows.Add((Field(hl, "label") is { Length: > 0 } l ? l : T("休息回血", "Rest Heal"), hl, true));
        if (rest["can_smith"]?.GetValue<bool>() != false && rest["top_smith"] is JsonArray sms)
        {
            foreach (JsonNode? sn in sms)
                if (sn is JsonObject so) rows.Add((T("敲 ", "Smith ") + Field(so, "display_name"), so, false));
        }

        double maxAbs = 6.0;
        foreach (var r in rows) maxAbs = Math.Max(maxAbs, Math.Abs(OptDouble(r.obj["delta_act_risk"]) ?? 0.0));

        foreach (var (lbl, obj, isHeal) in rows)
        {
            double dr = OptDouble(obj["delta_act_risk"]) ?? 0.0;
            double de = (OptDouble(obj["delta_elite_lethal"]) ?? 0.0) * 100.0;
            double db = (OptDouble(obj["delta_boss_lethal"]) ?? 0.0) * 100.0;
            double da = (OptDouble(obj["delta_act3_pass"]) ?? 0.0) * 100.0;
            Color col = dr <= -1.0 ? Good : (dr >= 0.8 ? Bad : Mid);

            PanelContainer rBox = MakeDynCard(CardAltBg, new Color(isHeal ? Mid : col, 0.48f), leftAccentW: 2, padH: 6f, padV: 4f, radius: 4);
            VBoxContainer rvb = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
            rvb.AddThemeConstantOverride("separation", 2);
            rBox.AddChild(rvb);

            HBoxContainer top = new HBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
            top.AddThemeConstantOverride("separation", 5);
            top.AddChild(MakeBadge(isHeal ? T("回血", "Heal") : T("锻造", "Smith"), isHeal ? Mid : Cyan));
            top.AddChild(MakeDynLabel(lbl, Cream, SubFs, bold: true, wrap: true));
            top.AddChild(MakeDynLabel($"Δ{dr:+0.0;-0.0;0.0}", col, SubFs, bold: true, wrap: false, align: HorizontalAlignment.Right));
            rvb.AddChild(top);

            rvb.AddChild(MakeMeterBar((float)Math.Clamp(Math.Abs(dr) / maxAbs, 0.05, 1.0), col, baseHeight: 5f));

            HBoxContainer sub = new HBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
            sub.AddThemeConstantOverride("separation", 6);
            sub.AddChild(MakeDynLabel(T($"精英死 {de:+0;-0;0}% · Boss死 {db:+0;-0;0}%", $"El {de:+0;-0;0}% · Boss {db:+0;-0;0}%"), Muted, MicroFs, bold: false, wrap: true));
            if (Math.Abs(da) >= 0.5)
                sub.AddChild(MakeBadge(T($"三层 {da:+0;-0}%", $"A3 {da:+0;-0}%"), da > 0 ? Good : Bad));
            rvb.AddChild(sub);

            vb.AddChild(rBox);
        }
        _detailInner.AddChild(card);
    }

    private void RenderDelayedEventExpandedCard(JsonObject dev)
    {
        string evTitle = Field(dev, "display_name");
        PanelContainer card = MakeDynCard(CardBg, new Color(MacroPurple, 0.70f), leftAccentW: 3, padH: 8f, padV: 6f);
        VBoxContainer vb = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
        vb.AddThemeConstantOverride("separation", 5);
        card.AddChild(vb);

        vb.AddChild(MakeSectionHeaderRow(T($"◆ 延迟回报事件 · {evTitle}", $"◆ Delayed Event · {evTitle}"), MacroPurple));

        if (dev["stage1_bullets"] is JsonArray s1 && s1.Count > 0)
        {
            PanelContainer c1 = MakeDynCard(CardAltBg, new Color(Mid, 0.55f), leftAccentW: 3, padH: 6f, padV: 4f, radius: 4);
            VBoxContainer v1 = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
            v1.AddThemeConstantOverride("separation", 2);
            c1.AddChild(v1);
            v1.AddChild(MakeBadge(T("① 眼下代价", "① Stage-1 Cost"), Mid));
            foreach (JsonNode? n in s1)
                if (n?.GetValue<string>() is { Length: > 0 } ln)
                    v1.AddChild(MakeDynLabel(ln, Cream, SubFs, bold: false, wrap: true));
            vb.AddChild(c1);
        }

        string rn = Field(dev, "reachability_note");
        if (!string.IsNullOrWhiteSpace(rn))
        {
            PanelContainer cr = MakeDynCard(FlipBg, new Color(Cyan, 0.55f), leftAccentW: 2, padH: 6f, padV: 4f, radius: 4);
            cr.AddChild(MakeDynLabel("◎ " + rn, Cyan, SubFs, bold: false, wrap: true));
            vb.AddChild(cr);
        }

        if (dev["stage2_bullets"] is JsonArray s2 && s2.Count > 0)
        {
            PanelContainer c2 = MakeDynCard(CardAltBg, new Color(Good, 0.55f), leftAccentW: 3, padH: 6f, padV: 4f, radius: 4);
            VBoxContainer v2b = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
            v2b.AddThemeConstantOverride("separation", 2);
            c2.AddChild(v2b);
            v2b.AddChild(MakeBadge(T("② 延迟回报", "② Stage-2 Payoff"), Good));
            foreach (JsonNode? n in s2)
                if (n?.GetValue<string>() is { Length: > 0 } ln)
                    v2b.AddChild(MakeDynLabel(ln, Cream, SubFs, bold: false, wrap: true));
            vb.AddChild(c2);
        }

        string aiExp = Field(dev, "ai_explanation");
        if (!string.IsNullOrWhiteSpace(aiExp))
            vb.AddChild(MakeDynLabel(aiExp, Muted, MicroFs, bold: false, wrap: true));

        _detailInner.AddChild(card);
    }

    private void RenderCombatExpandedCard(JsonObject combat, JsonObject? rationale)
    {
        PanelContainer card = MakeDynCard(CardBg, new Color(Cyan, 0.55f), leftAccentW: 3, padH: 8f, padV: 6f);
        VBoxContainer vb = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
        vb.AddThemeConstantOverride("separation", 4);
        card.AddChild(vb);

        vb.AddChild(MakeSectionHeaderRow(T("◆ 本场实时战损依据", "◆ Live Battle Calibration"), Cyan, "live_combat v2", Cyan));

        HBoxContainer stats = new HBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
        stats.AddThemeConstantOverride("separation", 4);
        vb.AddChild(stats);

        string supAll = combat["support"]?.ToString() ?? "—";
        string supChr = combat["character_support"]?.ToString() ?? "—";
        stats.AddChild(MakeKpiTile(T("同类样本", "Match N"), supAll, Cream));
        stats.AddChild(MakeKpiTile(T("本职业样本", "Char N"), supChr, Gold));
        if (OptDouble(combat["survival_hp"]) is double shp)
            stats.AddChild(MakeKpiTile(T("存活余血", "Alive HP"), $"{shp:F1}", Good));
        if (OptDouble(combat["fewer_potions_if_alive"]) is double fp)
            stats.AddChild(MakeKpiTile(T("生还减药率", "Fewer if alive"), PctText(fp), Cyan));

        vb.AddChild(MakeDynLabel(
            T("口径：基于同幕同类编队历史策略对局估计（此刻至战后奖励前，含自动回血，死亡计 0 血）。生还损血 p90 是分位数。药水按到达奖励时药带净减少计。",
              "Scope: Historical policy play to post-combat reward (includes auto-heal; death = 0 HP). Loss p90 is conditional on survival. Potions measure net belt decrease at reward."),
            Muted, MicroFs, bold: false, wrap: true));

        _detailInner.AddChild(card);
    }

    private void RenderCounterfactualBarsCard(JsonArray cfs, JsonObject? preview)
    {
        var list = new List<JsonObject>();
        foreach (JsonNode? n in cfs)
            if (n is JsonObject co && OptDouble(co["delta_weighted_risk"]).HasValue) list.Add(co);
        if (list.Count == 0) return;

        list.Sort((a, b) => (OptDouble(a["delta_weighted_risk"]) ?? 0).CompareTo(OptDouble(b["delta_weighted_risk"]) ?? 0));
        double maxAbs = 5.0;
        foreach (var it in list) maxAbs = Math.Max(maxAbs, Math.Abs(OptDouble(it["delta_weighted_risk"]) ?? 0.0));

        PanelContainer card = MakeDynCard(CardBg, new Color(Good, 0.50f), leftAccentW: 3, padH: 8f, padV: 6f);
        VBoxContainer vb = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
        vb.AddThemeConstantOverride("separation", 4);
        card.AddChild(vb);

        vb.AddChild(MakeSectionHeaderRow(T("◆ 候选综合风险分变化（死亡计 100 分，生还计损血）", "◆ Risk Δ (death = 100, survival = HP lost)"), Good));

        int lim = Math.Min(6, list.Count);
        for (int i = 0; i < lim; i++)
        {
            JsonObject cf = list[i];
            bool isHover = ReferenceEquals(cf, preview);
            double dr = OptDouble(cf["delta_weighted_risk"]) ?? 0.0;
            Color barCol = isHover ? Cyan : (dr <= -0.8 ? Good : (dr >= 0.8 ? Bad : Mid));

            VBoxContainer rb = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
            rb.AddThemeConstantOverride("separation", 2);
            vb.AddChild(rb);

            HBoxContainer top = new HBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
            top.AddThemeConstantOverride("separation", 5);
            top.AddChild(MakeDynLabel(isHover ? "▶" : (i == 0 ? "★" : "•"), barCol, SubFs, bold: true, wrap: false));
            top.AddChild(MakeDynLabel(Field(cf, "label"), isHover ? Cyan : Cream, SubFs, bold: isHover || i == 0, wrap: true));
            top.AddChild(MakeDynLabel($"Δ{dr:+0.0;-0.0;0.0}", barCol, SubFs, bold: true, wrap: false, align: HorizontalAlignment.Right));
            rb.AddChild(top);

            rb.AddChild(MakeMeterBar((float)Math.Clamp(Math.Abs(dr) / maxAbs, 0.05, 1.0), barCol, baseHeight: 5f));

            if (cf["risk_breakdown"] is JsonObject rbd)
            {
                double de = OptDouble(rbd["delta_elite_risk"]) ?? 0.0;
                double db = OptDouble(rbd["delta_boss_risk"]) ?? 0.0;
                if (Math.Abs(de) >= 0.2 || Math.Abs(db) >= 0.2)
                    rb.AddChild(MakeDynLabel(T($"精英风险分 {de:+0.0;-0.0;0.0} · Boss 风险分 {db:+0.0;-0.0;0.0}",
                        $"Elite Δ{de:+0.0;-0.0;0.0} · Boss Δ{db:+0.0;-0.0;0.0}"), Muted, MicroFs, bold: false, wrap: true));
            }
        }
        _detailInner.AddChild(card);
    }

    private void RenderMechanicsAndDivergenceCard(JsonObject? rationale)
    {
        if (rationale == null) return;
        var lines = new List<string>();
        if (rationale["divergence_explain"] is JsonObject div && Field(div, "summary") is { Length: > 0 } dSum)
            lines.Add(dSum);
        if (rationale["exact_mechanics"] is JsonArray em)
        {
            int added = 0;
            foreach (JsonNode? n in em)
            {
                if (n?.GetValue<string>() is { Length: > 0 } ln)
                {
                    lines.Add(ln);
                    if (++added >= 3) break;
                }
            }
        }
        if (lines.Count == 0) return;

        PanelContainer card = MakeDynCard(CardAltBg, new Color(GoldDim, 0.45f), leftAccentW: 2, padH: 8f, padV: 5f);
        VBoxContainer vb = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
        vb.AddThemeConstantOverride("separation", 3);
        card.AddChild(vb);
        vb.AddChild(MakeSectionHeaderRow(T("◆ 精确机制与分歧说明", "◆ Exact Mechanics & Notes"), Muted));
        foreach (string ln in lines)
            vb.AddChild(MakeDynLabel("• " + ln, Muted, MicroFs, bold: false, wrap: true));
        _detailInner.AddChild(card);
    }

    // =========================================================================
    // TAB 1: 遭遇体检 (Encounter Radar + Quantiles + 3-Way Potion Policy + Act 3)
    // =========================================================================
    private void RenderRadarTab(JsonObject resp)
    {
        var radar = resp["radar"] as JsonObject;
        if (radar == null)
        {
            _detailInner.AddChild(MakeDynLabel(T("暂无雷达数据。", "Radar data unavailable."), Muted, BodyFs));
            return;
        }

        bool hasPots = OptBool(radar["player_summary"]?["has_potions"]);
        int curHp = OptInt(radar["hp"]) ?? 0;
        int maxHp = Math.Max(1, OptInt(radar["max_hp"]) ?? 80);

        // Top Player Status Strip
        PanelContainer sumCard = MakeDynCard(CardAltBg, new Color(GoldDim, 0.55f), leftAccentW: 3, padH: 8f, padV: 5f);
        VBoxContainer svb = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
        svb.AddThemeConstantOverride("separation", 3);
        sumCard.AddChild(svb);
        string actDisp = Field(radar, "act_display");
        int nPots = OptInt(radar["player_summary"]?["potion_count"]) ?? 0;
        svb.AddChild(MakeSectionHeaderRow(
            T($"⚔ {actDisp} 遭遇体检（血 {curHp}/{maxHp} · 药水 {nPots} 瓶）",
              $"⚔ {actDisp} Radar (HP {curHp}/{maxHp} · {nPots} pots)"),
            Gold,
            hasPots ? T("药水对比", "Potions") : T("空药带起始", "Empty belt"),
            hasPots ? Cyan : Muted));
        if (hasPots)
            svb.AddChild(MakeDynLabel(Field(radar["player_summary"], "reference_scope"),
                WarnOrange, SubFs, bold: false, wrap: true));
        _detailInner.AddChild(sumCard);

        // Group 1: Act Elites
        RenderEncounterGroup(T("本幕精英", "Act Elites"), radar["elites"] as JsonArray, hasPots, includeDirectPass: true, WarnOrange);
        // Group 2: Act Bosses
        RenderEncounterGroup(T("本幕 Boss", "Act Boss"), radar["bosses"] as JsonArray, hasPots, includeDirectPass: true, Bad, onlyVisibleBoss: true);
        // Group 3: Hard Normals
        RenderEncounterGroup(T("本幕高危小怪", "Hard Normals"), radar["hard_normals"] as JsonArray, hasPots, includeDirectPass: false, Mid);

        // Group 4: Act-3 Endgame Readiness & Potion Retention
        if (radar["act3_endgame"] is JsonObject eg)
        {
            RenderAct3EndgameCard(eg, Field(radar, "act_name") == "GLORY");
        }

        string scope = Field(radar["player_summary"], "reference_scope");
        if (!string.IsNullOrWhiteSpace(scope))
        {
            _detailInner.AddChild(MakeDynLabel(scope, Muted, MicroFs, bold: false, wrap: true));
        }
    }

    private void RenderEncounterGroup(
        string title,
        JsonArray? rows,
        bool hasPots,
        bool includeDirectPass,
        Color groupCol,
        bool onlyVisibleBoss = false)
    {
        if (rows == null || rows.Count == 0) return;
        var filtered = new List<JsonObject>();
        foreach (JsonNode? n in rows)
        {
            if (n is not JsonObject ro) continue;
            if (onlyVisibleBoss && !OptBool(ro["is_visible_boss"])) continue;
            filtered.Add(ro);
        }
        if (filtered.Count == 0 && onlyVisibleBoss)
        {
            foreach (JsonNode? n in rows)
                if (n is JsonObject ro) filtered.Add(ro);
        }
        if (filtered.Count == 0) return;

        PanelContainer groupCard = MakeDynCard(CardBg, new Color(groupCol, 0.50f), leftAccentW: 3, padH: 7f, padV: 6f);
        VBoxContainer gvb = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
        gvb.AddThemeConstantOverride("separation", 5);
        groupCard.AddChild(gvb);

        gvb.AddChild(MakeSectionHeaderRow(title, groupCol));

        foreach (JsonObject row in filtered)
        {
            string name = CompactEncounterName(Field(row, "display_name"));
            bool isLast = OptBool(row["is_last_elite"]);
            bool isVisBoss = OptBool(row["is_visible_boss"]);
            double pd = OptDouble(row["p_death"]) ?? 0.0;
            double avgLoss = OptDouble(row["surv_mean_hp"]) ?? 0.0;
            double? p10 = OptDouble(row["surv_p10_hp"]);
            double? p50 = OptDouble(row["surv_p50_hp"]);
            double p90 = OptDouble(row["surv_p90_hp"]) ?? avgLoss;
            double pots = OptDouble(row["mean_pots"]) ?? 0.0;
            Color sevCol = SeverityColorVal(Field(row, "severity"));

            PanelContainer eCard = MakeDynCard(CardAltBg, new Color(sevCol, 0.55f), leftAccentW: 3, padH: 6f, padV: 5f, radius: 5);
            VBoxContainer evb = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
            evb.AddThemeConstantOverride("separation", 3);
            eCard.AddChild(evb);

            // Row 1: Name + Tags + Prominent Death% & Avg Loss
            HBoxContainer r1 = new HBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
            r1.AddThemeConstantOverride("separation", 5);
            evb.AddChild(r1);

            r1.AddChild(MakeDynLabel(name, Cream, BodyFs, bold: true, wrap: true));
            if (isLast) r1.AddChild(MakeBadge(T("上次", "Last"), Muted));
            if (isVisBoss) r1.AddChild(MakeBadge(T("本幕王", "Boss"), Gold));
            r1.AddChild(MakeDynLabel(T($"死 {PctText(pd)}", $"D {PctText(pd)}"), DeathColorVal(pd), BodyFs, bold: true, wrap: false));
            r1.AddChild(MakeDynLabel(T($"均-{avgLoss:F0}血", $"-{avgLoss:F0}HP"), avgLoss >= 22 ? WarnOrange : Cream, BodyFs, bold: true, wrap: false));

            // Risk Meter Bar
            float riskFrac = (float)Math.Clamp(pd * 1.45 + avgLoss / 85.0, 0.05, 1.0);
            evb.AddChild(MakeMeterBar(riskFrac, sevCol, baseHeight: 5f));

            // Row 2: Quantile Spread + Direct Pass Rate Pills (HFlowContainer -> wraps cleanly on 444px!)
            HFlowContainer r2 = new HFlowContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill, MouseFilter = Control.MouseFilterEnum.Ignore };
            r2.AddThemeConstantOverride("h_separation", 5);
            r2.AddThemeConstantOverride("v_separation", 3);
            evb.AddChild(r2);

            string qStr = (p10.HasValue && p50.HasValue)
                ? $"p10/50/90: -{p10.Value:F0}/-{p50.Value:F0}/-{p90:F0}"
                : $"p90: -{p90:F0}";
            r2.AddChild(MakeDynLabel(qStr, Muted, MicroFs, bold: false, wrap: false));

            if (includeDirectPass && row["direct_pass"] is JsonObject dp)
            {
                double pc = OptDouble(dp["current"]) ?? 0.0;
                double p8 = OptDouble(dp["hp80"]) ?? 0.0;
                double pf = OptDouble(dp["full"]) ?? 0.0;
                r2.AddChild(MakeBadge(T($"现{pc * 100:F0}%", $"C{pc * 100:F0}%"), PassColorVal(pc)));
                r2.AddChild(MakeBadge($"80%:{p8 * 100:F0}%", PassColorVal(p8)));
                r2.AddChild(MakeBadge(T($"满{pf * 100:F0}%", $"F{pf * 100:F0}%"), PassColorVal(pf)));
            }

            // Row 3: 3-Way Potion Policy Visual Pills (0-Pot | Natural | All-In) when holding potions!
            if (hasPots)
            {
                double npd = OptDouble(row["nopot_p_death"]) ?? pd;
                double nsh = OptDouble(row["nopot_surv_mean_hp"]) ?? avgLoss;
                bool hasAllIn = row["allin_p_death"] != null;

                HBoxContainer potRow = new HBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
                potRow.AddThemeConstantOverride("separation", 4);
                evb.AddChild(potRow);

                // Arm 0: 0-Pot
                PanelContainer p0 = MakeDynCard(TileBg, new Color(DeathColorVal(npd), 0.45f), 1, 5f, 3f, 4);
                p0.AddChild(MakeDynRich(
                    $"[color=#C2BEB5]{T("空药带开局", "0-Pot")}[/color]\n" +
                    $"[color={ColorHex(DeathColorVal(npd))}][b]{T("死", "D")}{npd * 100:F0}%[/b][/color] [color=#F7F0DE]-{nsh:F0}[/color]",
                    MicroFs));
                potRow.AddChild(p0);

                // Arm 1: Natural Potion Policy
                PanelContainer p1 = MakeDynCard(TileBg, new Color(Gold, 0.50f), 1, 5f, 3f, 4);
                p1.AddChild(MakeDynRich(
                    $"[color=#EBC270]{T("自然交药", "Natural")}[/color]\n" +
                    $"[color={ColorHex(DeathColorVal(pd))}][b]{T("死", "D")}{pd * 100:F0}%[/b][/color] [color=#F7F0DE]-{avgLoss:F0}[/color] [color=#75DCFA]{pots:F1}{T("瓶", "p")}[/color]",
                    MicroFs));
                potRow.AddChild(p1);

                // Arm 2: All-In Commit Potion Policy (RadarNet v2.2!)
                if (hasAllIn)
                {
                    double apd = OptDouble(row["allin_p_death"]) ?? pd;
                    double ash = OptDouble(row["allin_surv_mean_hp"]) ?? avgLoss;
                    double apots = OptDouble(row["allin_mean_pots"]) ?? pots;
                    // This contrast has weak predictive support. Do not highlight an apparent winner.
                    Color aiBorder = GoldDim;
                    PanelContainer p2 = MakeDynCard(TileBg, new Color(aiBorder, 0.65f), 1, 5f, 3f, 4);
                    p2.AddChild(MakeDynRich(
                        $"[color=#75DCFA]{T("激进用药", "All-In")}[/color]\n" +
                        $"[color={ColorHex(DeathColorVal(apd))}][b]{T("死", "D")}{apd * 100:F0}%[/b][/color] [color=#F7F0DE]-{ash:F0}[/color] [color=#75DCFA]{apots:F1}{T("瓶", "p")}[/color]",
                        MicroFs));
                    potRow.AddChild(p2);
                }
            }
            else if (pots >= 0.05)
            {
                evb.AddChild(MakeDynLabel(T($"预计耗药 {pots:F1} 瓶", $"Expected pots: {pots:F1}"), Cyan, MicroFs));
            }

            gvb.AddChild(eCard);
        }

        _detailInner.AddChild(groupCard);
    }

    private void RenderAct3EndgameCard(JsonObject eg, bool inAct3)
    {
        PanelContainer card = MakeDynCard(CardBg, new Color(MacroPurple, 0.60f), leftAccentW: 3, padH: 8f, padV: 6f);
        VBoxContainer vb = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
        vb.AddThemeConstantOverride("separation", 5);
        card.AddChild(vb);

        vb.AddChild(MakeSectionHeaderRow(
            inAct3 ? T("👑 Act 3 终局 Boss 过关矩阵", "👑 Act 3 Endgame Readiness")
                   : T("👑 跨幕 Act 3 预检（误差 ±7–9 血）", "👑 Act 3 Projection (±7-9 HP MAE)"),
            MacroPurple));

        // HP Summary 4 KPI Tiles (Cur / 60% / 80% / Full)
        if (eg["hp_summary"] is JsonObject hs)
        {
            HBoxContainer kpis = new HBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
            kpis.AddThemeConstantOverride("separation", 4);
            void AddHpTile(string key, string label)
            {
                if (hs[key] is JsonObject o && OptDouble(o["mean_pass"]) is double mp)
                {
                    int hpv = OptInt(o["hp"]) ?? 0;
                    kpis.AddChild(MakeKpiTile($"{label}({hpv})", $"{mp * 100:F0}%", PassColorVal(mp)));
                }
            }
            AddHpTile("cur", T("现血", "Cur"));
            AddHpTile("hp60", "60%");
            AddHpTile("hp80", "80%");
            AddHpTile("hp100", T("满血", "Full"));
            if (kpis.GetChildCount() > 0) vb.AddChild(kpis);
        }

        // Per Act-3 Boss visual rows
        if (eg["bosses"] is JsonArray bosses && bosses.Count > 0)
        {
            foreach (JsonNode? bn in bosses)
            {
                if (bn is not JsonObject b) continue;
                string nm = ShortName(Field(b, "display_name"));
                bool vis = OptBool(b["is_visible_boss"]);
                double pc = OptDouble(b["pass_cur"]) ?? 0.0;
                double p8 = OptDouble(b["pass_80"]) ?? 0.0;
                double pf = OptDouble(b["pass_100"]) ?? 0.0;

                VBoxContainer bRow = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
                bRow.AddThemeConstantOverride("separation", 2);
                vb.AddChild(bRow);

                HBoxContainer line = new HBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
                line.AddThemeConstantOverride("separation", 5);
                bRow.AddChild(line);

                line.AddChild(MakeDynLabel(vis ? $"★ {nm}" : nm, vis ? Gold : Cream, SubFs, bold: vis, wrap: true));
                line.AddChild(MakeBadge(T($"现{pc * 100:F0}%", $"C{pc * 100:F0}%"), PassColorVal(pc)));
                line.AddChild(MakeBadge($"80%:{p8 * 100:F0}%", PassColorVal(p8)));
                line.AddChild(MakeBadge(T($"满{pf * 100:F0}%", $"F{pf * 100:F0}%"), PassColorVal(pf)));

                bRow.AddChild(MakeMeterBar((float)Math.Clamp(p8, 0.02, 1.0), PassColorVal(p8), baseHeight: 4f));
            }
        }

        // Held Potion Retention Valuation for Act 3
        if (eg["potion_retention"] is JsonObject pr && (OptInt(pr["n_held"]) ?? 0) > 0 && pr["per_potion"] is JsonArray pp && pp.Count > 0)
        {
            vb.AddChild(MakeDynLabel(T("🧪 腰带药水留存价值（对三层 Boss 贡献）：", "🧪 Held Potion Retention Value (Act 3):"), Cyan, MicroFs, bold: true, wrap: true));
            foreach (JsonNode? pn in pp)
            {
                if (pn is not JsonObject item) continue;
                double dp = (OptDouble(item["mean_delta_pass"]) ?? 0.0) * 100.0;
                Color col = dp >= 6.0 ? Good : (dp >= 2.5 ? Cyan : Muted);

                HBoxContainer row = new HBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
                row.AddThemeConstantOverride("separation", 5);
                row.AddChild(MakeDynLabel(Field(item, "display_name"), Cream, SubFs, bold: true, wrap: false));
                row.AddChild(MakeBadge($"{dp:+0.0;-0.0;0.0}%", col));
                row.AddChild(MakeDynLabel(Field(item, "advice"), Muted, MicroFs, bold: false, wrap: true));
                vb.AddChild(row);
            }
        }

        _detailInner.AddChild(card);
    }

    // =========================================================================
    // TAB 2: 路线推演 (Next-Fire HP + Boss-Door HP + Double-Boss + History)
    // =========================================================================
    private void RenderRoutesTab(JsonObject resp, JsonObject? preview)
    {
        if (LastScreenKind == "MAP" && resp["rationale"]?["ablation"] is JsonObject mapAbl)
        {
            RenderAblationVisualCard(mapAbl);
        }
        var map = resp["v2"]?["map_routes"] as JsonObject;
        if (map == null || map["branches"] is not JsonArray branches || branches.Count == 0)
        {
            _detailInner.AddChild(MakeDynLabel(
                T("当前画面无可用地图路线推演（进入地图或非战斗画面自动计算）。",
                  "No map route branches available on this screen."),
                Muted, BodyFs, bold: false, wrap: true));
            return;
        }
        RenderMapRoutesSummaryCard(map, preview, maxBranches: 8);
    }

    private void RenderMapRoutesSummaryCard(JsonObject map, JsonObject? preview, int maxBranches)
    {
        if (map["branches"] is not JsonArray branches || branches.Count == 0) return;
        int maxHp = Math.Max(1, OptInt(_lastReply?["radar"]?["max_hp"]) ?? 80);
        int topAct = OptBool(_lastReply?["policy"]?["mounted"]) ? (OptInt(_lastReply?["policy"]?["top_action_idx"]) ?? -1) : -1;
        JsonObject? previewBr = preview?["map_branch"] as JsonObject;

        int shown = 0;
        foreach (JsonNode? bn in branches)
        {
            if (bn is not JsonObject br) continue;
            bool isPrev = previewBr != null && Field(br, "label") == Field(previewBr, "label");
            bool isPol = topAct >= 0 && OptInt(br["action_idx"]) == topAct;
            double doorHp = OptDouble(br["expected_boss_door_hp"]) ?? 0.0;
            double nopotHp = OptDouble(br["expected_boss_door_hp_nopot"]) ?? doorHp;
            double wipe = OptDouble(br["route_wipe_prob"]) ?? 0.0;
            double? bossPass = OptDouble(br["boss_pass_at_door_hp"]);
            double? dbPass = OptDouble(br["double_boss_pass_at_door_hp"]);

            Color accent = isPrev ? Cyan : isPol ? Gold : (wipe >= 0.20 ? Bad : GoldDim);
            PanelContainer card = MakeDynCard(CardBg, new Color(accent, 0.72f), leftAccentW: (isPrev || isPol) ? 3 : 2, padH: 8f, padV: 6f);
            VBoxContainer vb = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
            vb.AddThemeConstantOverride("separation", 4);
            card.AddChild(vb);

            // Header: Branch label + Policy/Hover badges only (no invariant archetype/稳健 tags!)
            HBoxContainer hdr = new HBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
            hdr.AddThemeConstantOverride("separation", 5);
            vb.AddChild(hdr);

            hdr.AddChild(MakeDynLabel(Field(br, "label"), isPrev ? Cyan : isPol ? Gold : Cream, BodyFs, bold: true, wrap: true));
            if (isPrev) hdr.AddChild(MakeBadge(T("预览", "Hover"), Cyan));
            if (isPol) hdr.AddChild(MakeBadge(T("策略首选", "Policy #1"), Gold));

            // Bar 1: Next-Fire HP
            if (br["next_fire"] is JsonObject nf && OptBool(nf["has_rest"]) && OptDouble(nf["hp"]) is double nfHp)
            {
                int steps = OptInt(nf["steps"]) ?? 0;
                double nfWipe = OptDouble(nf["wipe_prob"]) ?? 0.0;
                Color nfCol = nfHp >= maxHp * 0.45 ? Good : (nfHp >= maxHp * 0.25 ? Mid : Bad);
                HBoxContainer fLine = new HBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
                fLine.AddThemeConstantOverride("separation", 5);
                fLine.AddChild(MakeDynLabel(
                    steps == 0 ? T("🔥 下一格即火堆", "🔥 Next node is Rest")
                               : T($"🔥 到下一火堆前 ({steps}步)", $"🔥 Pre-Fire ({steps} steps)"),
                    Muted, MicroFs, bold: false, wrap: true));
                fLine.AddChild(MakeDynLabel($"{nfHp:F0} HP", nfCol, SubFs, bold: true, wrap: false));
                if (nfWipe >= 0.02)
                    fLine.AddChild(MakeBadge(T($"暴毙 {nfWipe * 100:F0}%", $"Wipe {nfWipe * 100:F0}%"), DeathColorVal(nfWipe)));
                vb.AddChild(fLine);
                vb.AddChild(MakeMeterBar((float)Math.Clamp(nfHp / maxHp, 0.03, 1.0), nfCol, baseHeight: 5f));
            }

            // Bar 2: Boss-Door HP (+ No-Pot & 0/1 Rest markers)
            Color doorCol = doorHp >= maxHp * 0.55 ? Good : (doorHp >= maxHp * 0.30 ? Mid : Bad);
            HBoxContainer dLine = new HBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
            dLine.AddThemeConstantOverride("separation", 5);
            dLine.AddChild(MakeDynLabel(T("🚪 门前血量（对照当前上限）", "🚪 Door HP (vs current max)"), Muted, MicroFs, bold: false, wrap: true));
            dLine.AddChild(MakeDynLabel($"{doorHp:F0}/{maxHp}", doorCol, SubFs, bold: true, wrap: false));
            dLine.AddChild(MakeBadge(T($"途中暴毙 {wipe * 100:F0}%", $"Wipe {wipe * 100:F0}%"), DeathColorVal(wipe)));
            vb.AddChild(dLine);
            vb.AddChild(MakeMeterBar((float)Math.Clamp(doorHp / maxHp, 0.03, 1.0), doorCol, baseHeight: 6f));

            // Extra tags: No-pot / 0-vs-1 rest
            var subBadges = new HFlowContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill, MouseFilter = Control.MouseFilterEnum.Ignore };
            subBadges.AddThemeConstantOverride("h_separation", 5);
            subBadges.AddThemeConstantOverride("v_separation", 3);
            if (Math.Abs(doorHp - nopotHp) >= 2.0)
                subBadges.AddChild(MakeBadge(T($"空药带 {nopotHp:F0} HP", $"Empty belt {nopotHp:F0}"), Muted));
            if (OptDouble(br["door_hp_no_rest"]) is double nrHp && OptDouble(br["door_hp_one_rest"]) is double r1Hp && r1Hp - nrHp >= 2.0)
                subBadges.AddChild(MakeBadge(T($"不睡/睡1次: {nrHp:F0}/{r1Hp:F0} HP", $"0/1 Rest: {nrHp:F0}/{r1Hp:F0}"), Cyan));
            if (subBadges.GetChildCount() > 0) vb.AddChild(subBadges);

            // Bar 3: Boss / A10 Act-3 Double-Boss Pass Gauge
            if (dbPass.HasValue)
            {
                int after1 = OptInt(br["double_boss_detail"]?["after_boss1_hp"]) ?? 0;
                Color cDb = PassColorVal(dbPass.Value);
                HBoxContainer bLine = new HBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
                bLine.AddThemeConstantOverride("separation", 5);
                bLine.AddChild(MakeDynLabel(T($"👑 双Boss联合过关（首战后约剩 {after1} HP）", $"👑 Act-3 Double-Boss ({after1} HP into #2)"), Cream, MicroFs, bold: false, wrap: true));
                bLine.AddChild(MakeDynLabel($"{dbPass.Value * 100.0:F1}%", cDb, SubFs, bold: true, wrap: false));
                vb.AddChild(bLine);
                vb.AddChild(MakeMeterBar((float)Math.Clamp(dbPass.Value, 0.03, 1.0), cDb, baseHeight: 6f));
            }
            else if (bossPass.HasValue)
            {
                Color cB = PassColorVal(bossPass.Value);
                HBoxContainer bLine = new HBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
                bLine.AddThemeConstantOverride("separation", 5);
                bLine.AddChild(MakeDynLabel(T("👑 门前血量直打本幕 Boss 通过率", "👑 Boss Pass at Est. Door HP"), Cream, MicroFs, bold: false, wrap: true));
                bLine.AddChild(MakeDynLabel($"{bossPass.Value * 100.0:F1}%", cB, SubFs, bold: true, wrap: false));
                vb.AddChild(bLine);
                vb.AddChild(MakeMeterBar((float)Math.Clamp(bossPass.Value, 0.03, 1.0), cB, baseHeight: 6f));
            }

            // Potion dependency & History notes
            string pNote = Field(br, "potion_route_note");
            if (!string.IsNullOrWhiteSpace(pNote))
                vb.AddChild(MakeDynLabel("⚠ " + pNote, WarnOrange, MicroFs, bold: false, wrap: true));
            string sFit = Field(br, "shop_fit_txt");
            if (!string.IsNullOrWhiteSpace(sFit))
                vb.AddChild(MakeDynLabel("💰 " + sFit, Gold, MicroFs, bold: false, wrap: true));
            if (br["history"] is JsonObject hist && Field(hist, "line") is { Length: > 0 } hl)
                vb.AddChild(MakeDynLabel(hl, Cyan, MicroFs, bold: false, wrap: true));

            _detailInner.AddChild(card);
            if (++shown >= maxBranches) break;
        }
    }

    // =========================================================================
    // TAB 3: 心愿 · 牌组 (5D Pentagon Radar + 4D Weaknesses + Interactive Wishlist)
    // =========================================================================
    private void RenderDeckWishTab(JsonObject resp, JsonObject? preview)
    {
        var radar = resp["radar"] as JsonObject;
        var v2 = resp["v2"] as JsonObject;

        // 1. Unified 6-Character 5D Pentagon Radar & Per-Monster Threshold Overlay
        bool has5dRadar = RenderDeckRadar5dExpandedCard(resp, preview);

        // Fallback to legacy 5D strength bars only when server omits deck_radar_5d
        if (!has5dRadar && v2?["outs_5d"]?["scores_5d"] is JsonObject s5d)
        {
            PanelContainer card = MakeDynCard(CardBg, new Color(Gold, 0.55f), leftAccentW: 3, padH: 8f, padV: 6f);
            VBoxContainer vb = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
            vb.AddThemeConstantOverride("separation", 4);
            card.AddChild(vb);
            vb.AddChild(MakeSectionHeaderRow(T("◆ 五维卡组战力画像", "◆ 5D Deck Strength Profile"), Gold));

            foreach (string key in new[] { "burst_aoe", "t1_stability", "endgame_scaling", "sustain", "outs_ceiling" })
            {
                if (s5d[key] is not JsonObject item) continue;
                double sc = OptDouble(item["score"]) ?? 0.0;
                string lbl = Field(item, "label");
                Color col = Score5dColor(sc);

                HBoxContainer row = new HBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
                row.AddThemeConstantOverride("separation", 6);
                Label nm = MakeDynLabel(lbl, Cream, SubFs, bold: true, wrap: false);
                nm.CustomMinimumSize = new Vector2(82f * _scale, 0f);
                row.AddChild(nm);
                row.AddChild(MakeMeterBar((float)Math.Clamp(sc / 100.0, 0.04, 1.0), col, baseHeight: 8f));
                Label vl = MakeDynLabel($"{sc:F0}", col, SubFs, bold: true, wrap: false, align: HorizontalAlignment.Right);
                vl.CustomMinimumSize = new Vector2(32f * _scale, 0f);
                row.AddChild(vl);
                vb.AddChild(row);
            }
            _detailInner.AddChild(card);
        }

        // 2. Exact Deck Mechanics KPI Row + 4D Weaknesses
        if (radar?["deck_mechanics"] is JsonObject dm)
        {
            PanelContainer card = MakeDynCard(CardAltBg, new Color(Cyan, 0.45f), leftAccentW: 2, padH: 8f, padV: 6f);
            VBoxContainer vb = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
            vb.AddThemeConstantOverride("separation", 5);
            card.AddChild(vb);
            vb.AddChild(MakeSectionHeaderRow(
                has5dRadar ? T("◆ 结构短板提示（零权重）", "◆ Structural Weaknesses")
                           : T("◆ 精确抽牌机制（零权重）", "◆ Exact Draw Mechanics"),
                Cyan));

            if (!has5dRadar)
            {
                HBoxContainer kpis = new HBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
                kpis.AddThemeConstantOverride("separation", 4);
                int dSz = OptInt(dm["deck_size"]) ?? 0;
                double avgC = OptDouble(dm["avg_cost"]) ?? 0.0;
                double t1b = (OptDouble(dm["p_t1_block"]) ?? 0.0) * 100.0;
                double t1br = (OptDouble(dm["p_t1_brick2"]) ?? 0.0) * 100.0;
                kpis.AddChild(MakeKpiTile(T("牌库", "Deck"), $"{dSz}", Cream));
                kpis.AddChild(MakeKpiTile(T("均费", "AvgCost"), $"{avgC:F2}", avgC >= 1.45 ? WarnOrange : Cream));
                kpis.AddChild(MakeKpiTile(T("首抽见防", "T1 Blk"), $"{t1b:F0}%", t1b >= 72 ? Good : (t1b >= 60 ? Mid : Bad)));
                kpis.AddChild(MakeKpiTile(T("首抽卡手", "T1 Brick"), $"{t1br:F0}%", t1br < 18 ? Good : (t1br < 28 ? Mid : Bad)));
                vb.AddChild(kpis);
            }

            if (radar["weaknesses_4d"] is JsonArray wks && wks.Count > 0)
            {
                foreach (JsonNode? wn in wks)
                {
                    if (wn is not JsonObject w) continue;
                    Color wCol = Field(w, "level") == "high" ? Bad : Mid;
                    HBoxContainer wr = new HBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
                    wr.AddThemeConstantOverride("separation", 5);
                    wr.AddChild(MakeBadge(Field(w, "dim"), wCol));
                    wr.AddChild(MakeDynLabel(Field(w, "detail"), Cream, MicroFs, bold: false, wrap: true));
                    vb.AddChild(wr);
                }
            }
            else
            {
                vb.AddChild(MakeDynLabel(T("✓ 当前牌库结构无显著短板。", "✓ No critical structural deck weaknesses."), Good, MicroFs));
            }
            _detailInner.AddChild(card);
        }

        // 3. Interactive Visual Wishlist Panel (Pinned Stars + Top Add / Upgrade / Remove Candidates)
        if (_cfg.WishView != 2)
        {
            RenderWishlistExpandedCard(resp);
        }
    }
}
