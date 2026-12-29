using System;
using System.Collections.Generic;
using System.Text;
using System.Text.Json.Nodes;
using Godot;

namespace SpireLens.Ui;

public sealed partial class LensHud
{
    private int? _choicePin;
    private int? _hoveredRewardAction;
    private int? _hudHoverAction;

    private static string Field(JsonNode? n, string key)
    {
        if (n is not JsonObject o || o[key] is not JsonValue v) return "";
        if (v.TryGetValue<string>(out string? s)) return s ?? "";
        try { return v.ToJsonString().Trim('"'); } catch { return ""; }
    }

    private void RenderDecision(JsonObject resp, JsonObject? preview)
    {
        ClearChildren(_alertHost);
        ClearChildren(_combatHost);
        ClearChildren(_offersHost);
        ClearChildren(_insightHost);
        ClearChildren(_flipHost);
        ClearChildren(_threatMiniRow);

        _alertHost.Visible = false;
        _combatHost.Visible = false;
        _offersHost.Visible = false;
        _insightHost.Visible = false;
        _flipHost.Visible = false;
        _threatMiniRow.Visible = false;

        _decision.Visible = true;
        _corePrimaryBtn.Visible = true;
        _corePrimaryBtn.AddThemeColorOverride("font_color", Gold);
        _corePrimaryStyle.BorderColor = new Color(Gold, 0.72f);

        var radar = resp["radar"] as JsonObject;
        var combat = resp["combat"] as JsonObject;

        // 1. Layer-0 Combat Dominance Alerts (high-contrast callout card, zero clipping!)
        if (!_combatOverlaySuppressed && resp["alerts"] is JsonArray alerts && alerts.Count > 0)
        {
            RenderAlertsBanner(alerts);
        }

        // 2. Prominent Live Combat KPI Card: ONLY on active COMBAT screen, never while another page/overlay
        //    is open and never duplicated above non-Decision expanded tabs.
        if (PredictionDisplay.ShouldShowCombatKpi(
            LastScreenKind,
            combat != null,
            _combatOverlaySuppressed,
            _expanded,
            _activeTab,
            TabDecision))
        {
            RenderCombatKpiCard(combat!, radar);
        }

        // 2b. Compact 5D Deck Radar Card (pentagon + 5 bars + 首抽 strip right above Elite/Boss cards)
        RenderDeckRadar5dCompactCard(resp, preview);

        // 3. Structured 2-Column Threat & Boss Mini-Cards (avoid duplicating full Encounter Radar tab)
        if (!(_expanded && _activeTab == TabRadar))
        {
            RenderThreatMiniCards(resp, radar, combat);
        }

        int top = OptBool(resp["policy"]?["mounted"])
            ? (OptInt(resp["policy"]?["top_action_idx"]) ?? -1)
            : -1;

        if (LastScreenKind != "CARD_REWARD" || _cfg.ChoiceView == 2 ||
            resp["rationale"] is not JsonObject rationale ||
            rationale["choices"] is not JsonArray choices || choices.Count == 0)
        {
            RenderContext(resp, preview, top);
            RenderWhiteboxCompactDecisionSummary(resp, preview);
            _decision.Visible = _alertHost.Visible || _combatHost.Visible || _offersHost.Visible || _insightHost.Visible || _flipHost.Visible;
            return;
        }

        // 4. CARD_REWARD Visual Offer Cards + Insight + Ablation Flip Banner
        RenderCardRewardCompact(resp, rationale, choices, preview, top);
        RenderWhiteboxCompactDecisionSummary(resp, preview);
        _decision.Visible = _alertHost.Visible || _combatHost.Visible || _offersHost.Visible || _insightHost.Visible || _flipHost.Visible;
    }

    private void RenderAlertsBanner(JsonArray alerts)
    {
        _alertHost.Visible = true;
        PanelContainer card = MakeDynCard(AlertBg, new Color(Bad, 0.72f), leftAccentW: 3, padH: 8f, padV: 6f);
        VBoxContainer vb = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
        vb.AddThemeConstantOverride("separation", 3);
        card.AddChild(vb);

        int shown = 0;
        foreach (JsonNode? node in alerts)
        {
            if (node is not JsonObject al) continue;
            string tag = Field(al, "tag");
            string title = Field(al, "title");
            string detail = Field(al, "detail");
            string sev = Field(al, "severity");
            Color col = (sev == "critical" || sev == "high") ? Bad : Mid;

            HBoxContainer hdr = new HBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
            hdr.AddThemeConstantOverride("separation", 5);
            hdr.AddChild(MakeBadge(string.IsNullOrEmpty(tag) ? T("必优操作提醒", "Dominant Play") : tag, col));
            hdr.AddChild(MakeDynLabel(title, col, BodyFs, bold: true, wrap: true));
            vb.AddChild(hdr);

            if (!string.IsNullOrWhiteSpace(detail))
            {
                vb.AddChild(MakeDynLabel(detail, Cream, SubFs, bold: false, wrap: true));
            }
            if (++shown >= 2) break;
        }
        if (alerts.Count > 2)
        {
            vb.AddChild(MakeDynLabel(
                T($"另有 {alerts.Count - 2} 条警示（展开查看详情）", $"+{alerts.Count - 2} more alerts (expand for details)"),
                Mid, MicroFs, bold: false, wrap: true));
        }
        _alertHost.AddChild(card);
    }

    private void RenderCombatKpiCard(JsonObject combat, JsonObject? radar)
    {
        _combatHost.Visible = true;
        string scope = Field(combat, "scope");
        double? pDeathOpt = OptDouble(combat["death"]);
        double? netLossOpt = OptDouble(combat["net_loss"]);
        bool hasEst = scope == "historical_policy" && pDeathOpt.HasValue && netLossOpt.HasValue;

        double pDeath = pDeathOpt ?? 0.0;
        double netLoss = netLossOpt ?? 0.0;
        double? q90Opt = OptDouble(combat["loss_q90"]);
        double? expPotsOpt = OptDouble(combat["expected_pots_spent"]);
        double? potProbOpt = OptDouble(combat["fewer_potions_if_alive"]);

        Color accent = hasEst ? DeathColorVal(pDeath) : Muted;
        if (hasEst && pDeath < 0.04 && netLoss >= 18.0) accent = WarnOrange;
        else if (hasEst && pDeath < 0.04 && netLoss >= 9.0) accent = Mid;

        PanelContainer card = MakeDynCard(CardBg, new Color(accent, 0.55f), leftAccentW: 3, padH: 8f, padV: 6f);
        VBoxContainer vb = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
        vb.AddThemeConstantOverride("separation", 5);
        card.AddChild(vb);

        // Top Row 1a: Phase + Round badge + Risk badge + Support count
        HBoxContainer topRow = new HBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
        topRow.AddThemeConstantOverride("separation", 5);
        vb.AddChild(topRow);

        string stage = Field(combat, "phase") == "opening" ? T("开场", "Open") : T("局中", "Live");
        int round = OptInt(combat["round"]) ?? 1;
        topRow.AddChild(MakeBadge($"{stage} R{round}", Cyan));

        if (hasEst)
        {
            string riskTxt = pDeath >= 0.35 ? T("致命风险", "LETHAL")
                : pDeath >= 0.15 ? T("高危战损", "HIGH RISK")
                : pDeath >= 0.04 ? T("留意掉血", "WATCH")
                : (netLoss >= 15.0 ? T("战损偏高", "HEAVY") : T("低危", "LOW"));
            topRow.AddChild(MakeBadge(riskTxt, accent));
        }
        else
        {
            topRow.AddChild(MakeBadge(T("样本不足", "Low N"), Muted));
        }

        string supTxt = combat["support"] != null
            ? T($"同类 {combat["support"]} 战", $"N={combat["support"]}")
            : "";
        topRow.AddChild(MakeDynLabel(supTxt, Muted, MicroFs, bold: false, wrap: false, align: HorizontalAlignment.Right));
        ((Control)topRow.GetChild(topRow.GetChildCount() - 1)).SizeFlagsHorizontal = Control.SizeFlags.ExpandFill;

        // Top Row 1b: Full-width Enemy Lineup (cleanly wraps across full 410px, never squeezed!)
        var enemiesList = new List<string>();
        if (combat["enemies"] is JsonArray enemies)
        {
            foreach (JsonNode? e in enemies)
            {
                string enm = Field(e, "name");
                string hpStr = e?["hp"]?.ToString() ?? "?";
                if (!string.IsNullOrEmpty(enm)) enemiesList.Add($"{enm} {hpStr}");
            }
        }
        string enemyStr = enemiesList.Count > 0 ? string.Join("  ·  ", enemiesList) : T("等待敌方信息", "Awaiting enemies");
        vb.AddChild(MakeDynLabel(enemyStr, Cream, SubFs, bold: true, wrap: true));

        if (hasEst)
        {
            // 4-Column Large KPI Tile Row (immediately scannable in 0.3s!)
            HBoxContainer kpiRow = new HBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
            kpiRow.AddThemeConstantOverride("separation", 4);
            vb.AddChild(kpiRow);

            // Tile 1: Death %
            string dStr = PassText(combat["death"]);
            kpiRow.AddChild(MakeKpiTile(
                T("致死率", "Death"),
                dStr,
                DeathColorVal(pDeath)
            ));

            // Tile 2: Expected Net HP Loss
            string lossVal;
            Color lossCol;
            if (netLoss < -0.5) { lossVal = $"+{-netLoss:F0}"; lossCol = Good; }
            else if (netLoss > 0.5) { lossVal = $"-{netLoss:F0}"; lossCol = netLoss >= 20.0 ? Bad : (netLoss >= 10.0 ? WarnOrange : Cream); }
            else { lossVal = "0"; lossCol = Good; }
            kpiRow.AddChild(MakeKpiTile(
                T("预计战损", "Avg Loss"),
                lossVal,
                lossCol
            ));

            // Tile 3: Survivor loss p90 (player-friendly: 坏局掉血)
            string p90Val = q90Opt.HasValue ? $"{-q90Opt.Value:+0;-0;0}" : "—";
            Color p90Col = q90Opt.HasValue ? (q90Opt.Value >= 30.0 ? Bad : (q90Opt.Value >= 16.0 ? WarnOrange : Mid)) : Muted;
            kpiRow.AddChild(MakeKpiTile(
                T("坏局掉血", "Bad-roll Loss"),
                p90Val,
                p90Col
            ));

            // Tile 4: Expected Potions Spent
            string potVal;
            Color potCol;
            if (expPotsOpt.HasValue)
            {
                potVal = expPotsOpt.Value < 0.05 ? T("0 瓶", "0") : T($"{expPotsOpt.Value:F1} 瓶", $"{expPotsOpt.Value:F1}p");
                potCol = expPotsOpt.Value >= 0.5 ? Cyan : (expPotsOpt.Value >= 0.15 ? Gold : Muted);
            }
            else if (potProbOpt.HasValue)
            {
                potVal = PassText(combat["fewer_potions_if_alive"]);
                potCol = potProbOpt.Value >= 0.25 ? Cyan : Muted;
            }
            else
            {
                potVal = "—";
                potCol = Muted;
            }
            kpiRow.AddChild(MakeKpiTile(
                expPotsOpt.HasValue ? T("预计耗药", "Est. Potions") : T("喝药概率", "Potion %"),
                potVal,
                potCol
            ));

            // Post-Fight Visual HP Impact Gauge
            int curHp = OptInt(radar?["hp"]) ?? 0;
            int maxHp = Math.Max(1, OptInt(radar?["max_hp"]) ?? Math.Max(curHp, 80));
            if (curHp > 0)
            {
                double expRem = Math.Clamp(curHp - netLoss, 0.0, maxHp);
                double worstRem = q90Opt.HasValue ? Math.Max(1.0, curHp - q90Opt.Value) : expRem;
                float curF = (float)Math.Clamp(curHp / (double)maxHp, 0.0, 1.0);
                float expF = (float)Math.Clamp(expRem / (double)maxHp, 0.0, 1.0);
                float wstF = (float)Math.Clamp(worstRem / (double)maxHp, 0.0, 1.0);
                Color barCol = expF >= 0.55f ? Good : (expF >= 0.30f ? Mid : Bad);

                vb.AddChild(MakeHpImpactBar(curF, expF, wstF, barCol, baseHeight: 8f));

                string hpCaption = q90Opt.HasValue && q90Opt.Value > netLoss + 1.5
                    ? T($"血量 {curHp}/{maxHp} → 战后预计余 {expRem:F0} 血（坏局余 {worstRem:F0} 血）",
                        $"HP {curHp}/{maxHp} → Post-fight ~{expRem:F0} HP (bad roll ~{worstRem:F0} HP)")
                    : T($"血量 {curHp}/{maxHp} → 战后预计余 {expRem:F0} 血",
                        $"HP {curHp}/{maxHp} → Post-fight ~{expRem:F0} HP");
                vb.AddChild(MakeDynLabel(hpCaption, Muted, MicroFs, bold: false, wrap: true));
            }
        }
        else
        {
            vb.AddChild(MakeDynLabel(
                T("历史同类编队样本不足，暂不输出战损估计。", "Insufficient historical samples for this encounter lineup."),
                Muted, SubFs, bold: false, wrap: true));
        }

        // Click combat card to open Expanded Radar/Combat details (Pass keeps wheel scrolling smooth!)
        card.MouseFilter = Control.MouseFilterEnum.Pass;
        card.GuiInput += ev =>
        {
            if (_isRendering || _disposed) return;
            if (ev is InputEventMouseButton mb && mb.Pressed && mb.ButtonIndex == MouseButton.Left)
                OpenExpandedTab(TabDecision);
        };
        _combatHost.AddChild(card);
    }

    private void RenderCardRewardCompact(
        JsonObject resp,
        JsonObject rationale,
        JsonArray choices,
        JsonObject? preview,
        int top)
    {
        var advisorView = rationale["advisor_view"] as JsonObject;
        var viewsByAct = advisorView?["by_action"] as JsonObject;
        bool conflict = OptBool(advisorView?["conflict"]);
        var gapByAct = resp["policy"]?["gaps"]?["by_action"] as JsonObject;
        var pair = rationale["comparison"] as JsonObject;

        // Sync with active read-only playstyle persona (Balanced / Survival / Play for Late)
        JsonObject? activePersona = !conflict ? GetActiveUiPlaystylePersona(resp) : null;
        bool usePersonaOverlay = activePersona != null
            && Field(activePersona, "key") != "balanced_v22"
            && OptBool(activePersona["applicable"]);
        int displayTop = usePersonaOverlay
            ? (OptInt(activePersona!["top_action_idx"]) ?? top)
            : top;

        // Index policy probabilities & counterfactual Δrisk & pure 1+1>2 held synergies by action_idx
        var probByAct = new Dictionary<int, double>();
        if (OptBool(resp["policy"]?["mounted"]) && resp["policy"]?["candidates"] is JsonArray polArr)
        {
            foreach (JsonNode? pn in polArr)
            {
                if (pn is JsonObject po && OptInt(po["action_idx"]) is int pai && OptDouble(po["prob"]) is double ppr)
                    probByAct[pai] = ppr;
            }
        }
        if (usePersonaOverlay && activePersona!["candidates"] is JsonArray pCandsArr)
        {
            foreach (JsonNode? pn in pCandsArr)
            {
                if (pn is JsonObject po && OptInt(po["action_idx"]) is int pai && OptDouble(po["prob"]) is double ppr)
                    probByAct[pai] = ppr;
            }
        }
        var offerSynByAct = resp["whitebox"]?["offer_synergy"]?["by_action"] as JsonObject;
        var cfByAct = new Dictionary<int, JsonObject>();
        if (rationale["counterfactuals"] is JsonArray cfArr)
        {
            foreach (JsonNode? cn in cfArr)
            {
                if (cn is JsonObject co && OptInt(co["action_idx"]) is int cai)
                    cfByAct[cai] = co;
            }
        }

        int? inspect = _choicePin ?? _hudHoverAction ?? _hoveredRewardAction ?? OptInt(preview?["action_idx"]);
        JsonObject? selected = null, first = null, fallback = null;
        int? focus = OptInt(advisorView?["default_action_idx"]) ?? OptInt(pair?["focus_action"]);

        string? curGame = resp["game"]?.ToJsonString();
        string? curId = resp["id"]?.ToJsonString();

        // Build concise quantitative Offer Cards (NO redundant card-text descriptions — game already shows cards!)
        _offersHost.Visible = true;
        foreach (JsonNode? n in choices)
        {
            if (n is not JsonObject c || OptInt(c["action_idx"]) is not int action) continue;
            if (action == displayTop) first = c;
            if (action == focus) fallback = c;
            if (action == inspect) selected = c;

            bool banned = OptBool(gapByAct?[action.ToString()]?["banned"]);
            bool pinned = action == _choicePin;
            bool hovered = !pinned && (action == _hudHoverAction || action == _hoveredRewardAction);
            bool isTop = !conflict && action == displayTop;

            Color accent = banned ? new Color(Bad, 0.72f) : (pinned || hovered) ? new Color(Cyan, 0.72f) : isTop ? new Color(Gold, 0.65f) : SubtleBorder;
            Color bg = (pinned || hovered)
                ? FlipBg
                : isTop ? new Color(0.145f, 0.130f, 0.105f, 0.96f) : CardAltBg;

            PanelContainer offerCard = MakeDynCard(bg, accent, leftAccentW: (pinned || hovered || isTop || banned) ? 3 : 1, padH: 8f, padV: 5f);
            offerCard.TooltipText = T("悬停或点此行查看该选项对比，再点解除。只查看，不选牌。",
                "Hover or click to pin/compare this option. Inspection only.");

            VBoxContainer ovb = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
            ovb.AddThemeConstantOverride("separation", 3);
            offerCard.AddChild(ovb);

            HBoxContainer topLine = new HBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
            topLine.AddThemeConstantOverride("separation", 5);
            ovb.AddChild(topLine);

            string badgeTxt = banned ? T("限制", "Ban")
                : pinned ? T("锁定", "Pin")
                : hovered ? T("对比", "View")
                : isTop ? T("首选", "Top")
                : T("备选", "Alt");
            topLine.AddChild(MakeBadge(badgeTxt, banned ? Bad : (pinned || hovered) ? Cyan : isTop ? Gold : Muted));

            string cardName = Field(c, "name");
            topLine.AddChild(MakeDynLabel(cardName, banned ? Bad : (pinned || hovered) ? Cyan : isTop ? Gold : Cream, BodyFs, bold: true, wrap: true));

            // Right-side quantitative metrics ONLY (Policy prob% + Radar ΔLoss + Wishlist rank)
            bool hasProb = probByAct.TryGetValue(action, out double pr);
            if (hasProb)
            {
                Color pCol = isTop ? Gold : (pr >= 0.25 ? Cream : Muted);
                topLine.AddChild(MakeBadge($"{pr * 100.0:F0}%", pCol));
            }
            if (cfByAct.TryGetValue(action, out JsonObject? cfObj))
            {
                if (OptDouble(cfObj["delta_weighted_risk"]) is double dr && Math.Abs(dr) >= 0.4)
                {
                    Color drCol = dr <= -0.8 ? Good : (dr >= 0.8 ? Bad : Mid);
                    topLine.AddChild(MakeBadge(T($"战损{dr:+0.0;-0.0;0.0}", $"Δ{dr:+0.0;-0.0;0.0}"), drCol));
                }
                if (OptInt(cfObj["wishlist_rank"]) is int wlr && wlr <= 12)
                {
                    topLine.AddChild(MakeBadge(T($"心愿#{wlr}", $"Wish#{wlr}"), Cyan));
                }
            }

            if (hasProb)
            {
                Color barCol = banned ? Bad : (pinned || hovered) ? Cyan : isTop ? Gold : Muted;
                ovb.AddChild(MakeMeterBar((float)Math.Clamp(pr, 0.02, 1.0), barCol, baseHeight: 4f));
            }

            if (offerSynByAct?[action.ToString()] is JsonObject synObj
                && Field(synObj, "summary") is { Length: > 0 } synSummary)
            {
                ovb.AddChild(MakeDynLabel(synSummary, Gold, MicroFs, bold: false, wrap: true));
            }

            // Read-only hover/pin interaction: ALWAYS guard _isRendering & defer rebuilds out of signal dispatch!
            int capturedAction = action;
            offerCard.MouseEntered += () =>
            {
                if (_isRendering || _disposed) return;
                if (_lastReply == null || _lastReply["game"]?.ToJsonString() != curGame || _lastReply["id"]?.ToJsonString() != curId) return;
                if (_hudHoverAction != capturedAction)
                {
                    _hudHoverAction = capturedAction;
                    ScheduleRender();
                }
            };
            offerCard.MouseExited += () =>
            {
                if (_isRendering || _disposed) return;
                if (_hudHoverAction == capturedAction)
                {
                    _hudHoverAction = null;
                    ScheduleRender();
                }
            };
            offerCard.GuiInput += ev =>
            {
                if (_isRendering || _disposed) return;
                if (ev is InputEventMouseButton mb && mb.Pressed && mb.ButtonIndex == MouseButton.Left)
                {
                    if (_lastReply == null || _lastReply["game"]?.ToJsonString() != curGame || _lastReply["id"]?.ToJsonString() != curId) return;
                    _choicePin = _choicePin == capturedAction ? null : capturedAction;
                    ScheduleRender();
                }
            };
            _offersHost.AddChild(offerCard);
        }

        // Primary header + conflict warning (if any) + Switch conditions centerpiece
        string topTitle = first != null
            ? (usePersonaOverlay
                ? T($"{PlaystyleShortLabel(activePersona!)} · {Field(first, "name")}", $"{PlaystyleShortLabel(activePersona!)} · {Field(first, "name")}")
                : T($"推荐 · {Field(first, "name")}", $"Pick · {Field(first, "name")}"))
            : T("选牌 · 换选对比", "Reward · Compare");
        if (conflict)
        {
            _corePrimaryBtn.Text = T("选牌 · 首选冲突", "Reward · Policy Conflict");
            _corePrimaryBtn.AddThemeColorOverride("font_color", Bad);
            _corePrimaryStyle.BorderColor = new Color(Bad, 0.72f);
            string cMsg = Field(rationale["policy_conflict"], "message");
            if (!string.IsNullOrWhiteSpace(cMsg)) RenderInsightCard(cMsg, null, Bad);
        }
        else
        {
            _corePrimaryBtn.Text = topTitle;
        }
        _corePrimaryBtn.TooltipText = T($"点击展开查看推荐理由拆解、换选条件与怪物战损对比 ({_cfg.ToggleExpandKey})",
            $"Click to expand decision breakdown, switch conditions, and fight impact ({_cfg.ToggleExpandKey})");

        if (selected != null && OptInt(selected["action_idx"]) is int selAct)
        {
            RenderFocusedCandidateAblation(resp, rationale, selected, selAct, top, cfByAct, gapByAct, viewsByAct, isPinned: _choicePin == selAct);
            return;
        }

        string fallbackSwitch = "";
        if (viewsByAct != null)
        {
            int? activeIdx = focus ?? (top >= 0 ? top : OptInt(choices[0]?["action_idx"]));
            if (activeIdx.HasValue && viewsByAct[activeIdx.Value.ToString()] is JsonObject vo)
                fallbackSwitch = Field(vo, "when_switch");
        }
        RenderCompactFlipBanner(rationale, fallbackSwitch);
    }

    // Clicking or hovering a specific reward card focuses the ablation box on "When would we switch to THIS card B?"
    // plus its exact logit gap and RadarNet elite/boss/Act-3 impact.
    private void RenderFocusedCandidateAblation(
        JsonObject resp,
        JsonObject rationale,
        JsonObject selected,
        int selAct,
        int topAct,
        Dictionary<int, JsonObject> cfByAct,
        JsonObject? gapByAct,
        JsonObject? viewsByAct,
        bool isPinned)
    {
        bool isTop = topAct >= 0 && selAct == topAct;
        string selName = Field(selected, "name");
        var abl = rationale["ablation"] as JsonObject;
        var pfByAct = rationale["policy_flips"]?["by_action"] as JsonObject;
        var pfItem = pfByAct?[selAct.ToString()] as JsonObject;
        var gapItem = gapByAct?[selAct.ToString()] as JsonObject;
        var viewItem = viewsByAct?[selAct.ToString()] as JsonObject;
        cfByAct.TryGetValue(selAct, out JsonObject? cfObj);

        _flipHost.Visible = true;
        Color accent = isTop ? Gold : Cyan;
        PanelContainer card = MakeDynCard(FlipBg, new Color(accent, 0.52f), leftAccentW: 2, padH: 8f, padV: 5f);
        card.TooltipText = isPinned
            ? T("已锁定查看此选项的换选条件与战损；再点该行恢复全局，或点此展开详情。",
                "Pinned on this option's switch conditions & fight impact. Click option again to unpin, or click here to expand.")
            : T("点击该选项可锁定对比，点此展开完整换选分析。",
                "Click option row to pin; click here to expand full switch analysis.");
        card.GuiInput += ev =>
        {
            if (_isRendering || _disposed) return;
            if (ev is InputEventMouseButton mb && mb.Pressed && mb.ButtonIndex == MouseButton.Left)
                OpenExpandedTab(TabDecision);
        };

        VBoxContainer vb = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
        vb.AddThemeConstantOverride("separation", 4);
        card.AddChild(vb);

        // Header: clearly indicates focused candidate & pin state
        HBoxContainer hdr = new HBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
        hdr.AddThemeConstantOverride("separation", 5);
        string tag = isTop
            ? (isPinned ? T("锁定首选", "Pinned #1") : T("查看首选", "Top #1"))
            : (isPinned ? T("锁定对比", "Pinned") : T("换选对比", "Compare"));
        hdr.AddChild(MakeBadge(tag, accent));
        string hdrTxt = isTop
            ? T($"何时放弃 [{selName}]：", $"What flips away from [{selName}]:")
            : T($"何时改选 [{selName}]：", $"When to switch to [{selName}]:");
        hdr.AddChild(MakeDynLabel(hdrTxt, accent, SubFs, bold: true, wrap: true));
        vb.AddChild(hdr);

        // Quantitative Gap + Fight Impact Pills for THIS specific card!
        HFlowContainer pills = new HFlowContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill, MouseFilter = Control.MouseFilterEnum.Ignore };
        pills.AddThemeConstantOverride("h_separation", 5);
        pills.AddThemeConstantOverride("v_separation", 3);
        if (cfObj != null)
        {
            if (OptDouble(cfObj["delta_weighted_risk"]) is double dr)
                pills.AddChild(MakeBadge(T($"本幕战损 {dr:+0.0;-0.0;0.0}", $"Loss {dr:+0.0;-0.0;0.0}"), dr <= -0.8 ? Good : (dr >= 0.8 ? Bad : Muted)));
            if (cfObj["risk_breakdown"] is JsonObject rb)
            {
                double de = OptDouble(rb["delta_elite_risk"]) ?? 0.0;
                double db = OptDouble(rb["delta_boss_risk"]) ?? 0.0;
                if (Math.Abs(de) >= 0.3 || Math.Abs(db) >= 0.3)
                    pills.AddChild(MakeBadge(T($"精英 {de:+0.0;-0.0;0.0} · Boss {db:+0.0;-0.0;0.0}", $"El {de:+0.0;-0.0;0.0} · Boss {db:+0.0;-0.0;0.0}"), (de + db) <= -0.8 ? Good : Muted));
            }
            if (PredictionDisplay.Act3Delta(cfObj) is double da3 && Math.Abs(da3) >= 0.005)
                pills.AddChild(MakeBadge(T($"第 3 幕 {da3 * 100:+0.0;-0.0}%", $"Act 3 {da3 * 100:+0.0;-0.0}%"), da3 > 0 ? Good : Bad));
        }
        if (pills.GetChildCount() > 0) vb.AddChild(pills);

        // Candidate-specific ablation lines
        var lines = new List<string>(4);
        var seen = new HashSet<string>(StringComparer.Ordinal);
        void AddLine(string? s)
        {
            if (string.IsNullOrWhiteSpace(s)) return;
            string t = s.Trim();
            if (seen.Add(t) && lines.Count < 4) lines.Add(t);
        }

        if (isTop)
        {
            // For #1, show global flip conditions that overturn #1
            if (abl != null && Field(abl, "status") == "verified" && abl["bullets"] is JsonArray abArr)
            {
                foreach (JsonNode? bn in abArr) AddLine(bn?.GetValue<string>());
            }
            else if (abl != null && Field(abl, "status") == "pending")
            {
                AddLine(Field(abl, "summary"));
            }
            if (lines.Count == 0) AddLine(Field(viewItem, "when_switch"));
            if (lines.Count == 0) AddLine(Field(rationale["policy_flips"], "summary"));
        }
        else
        {
            // For non-top candidate B: gather verified flips targeting B specifically!
            if (abl != null && Field(abl, "status") == "verified")
            {
                bool isSingleVerdict = Field(abl, "verdict_kind") == "flipped_single";
                if (abl["boundaries"] is JsonArray bds)
                {
                    foreach (JsonNode? bn in bds)
                    {
                        if (bn is not JsonObject bd || OptInt(bd["new_top_base_idx"]) != selAct) continue;
                        if (PredictionDisplay.ProbePair(bd, selName, true) is string zh)
                            AddLine(T(zh, PredictionDisplay.ProbePair(bd, selName, false) ?? ""));
                    }
                }
                if (abl["probes"] is JsonArray prs)
                {
                    foreach (JsonNode? pn in prs)
                    {
                        if (pn is JsonObject po && OptBool(po["flipped"]) && !OptBool(po["is_control"]) && OptInt(po["new_top_base_idx"]) == selAct)
                        {
                            bool isDose2 = (OptInt(po["dose"]) ?? 1) >= 2;
                            if (isSingleVerdict && isDose2) continue;
                            AddLine(isDose2
                                ? T($"单张未改选，双张组合：若「{Field(po, "label")}」→ 改选 [{selName}]",
                                    $"No 1-card flip; 2-card combo: if [{Field(po, "label")}] → switches to [{selName}]")
                                : T($"若「{Field(po, "label")}」→ 改选 [{selName}]",
                                    $"If [{Field(po, "label")}] → switches to [{selName}]"));
                        }
                    }
                }
                if (!isSingleVerdict && abl["combo_flips"] is JsonArray cbs)
                {
                    foreach (JsonNode? cn in cbs)
                    {
                        if (cn is JsonObject co && OptInt(co["new_top_base_idx"]) == selAct && co["labels"] is JsonArray ls)
                        {
                            var parts = new List<string>();
                            foreach (JsonNode? l in ls) if (l?.GetValue<string>() is { Length: > 0 } s) parts.Add(s);
                            if (parts.Count > 0) AddLine(T($"组合「{string.Join(" + ", parts)}」→ 改选 [{selName}]", $"Combo [{string.Join(" + ", parts)}] → [{selName}]"));
                        }
                    }
                }
            }

            // Per-action policy_flips summary (exact HP ranges & gap-closing probes for THIS candidate B!)
            if (pfItem != null)
            {
                AddLine(Field(pfItem, "when_switch_short"));
                AddLine(Field(pfItem, "probe_note_short"));
                if (lines.Count < 3 && pfItem["gap_narrowed_probes"] is JsonArray nps && nps.Count > 0 && nps[0] is JsonObject np0)
                {
                    double dd = OptDouble(np0["delta_d_a_b"]) ?? 0.0;
                    double rem = OptDouble(np0["d_a_b"]) ?? 0.0;
                    AddLine(T($"最接近改选「{Field(np0, "label")}」（差距缩窄 {Math.Abs(dd):0.00}）",
                        $"Closest factor [{Field(np0, "label")}] (gap narrowed {Math.Abs(dd):0.00})"));
                }
            }

            if (lines.Count == 0) AddLine(Field(viewItem, "when_switch"));
            if (lines.Count == 0 && abl != null && Field(abl, "status") == "pending") AddLine(Field(abl, "summary"));
            if (lines.Count == 0) AddLine(T($"目前没有会改选 [{selName}] 的明确条件。", $"No verified switch condition to [{selName}]."));
        }

        foreach (string ln in lines)
            vb.AddChild(MakeDynLabel(ln, Cream, SubFs, bold: false, wrap: true));

        _flipHost.AddChild(card);
    }

    private void RenderInsightCard(string? primary, string? secondary, Color accent)
    {
        if (string.IsNullOrWhiteSpace(primary) && string.IsNullOrWhiteSpace(secondary)) return;
        _insightHost.Visible = true;
        PanelContainer card = MakeDynCard(CardAltBg, SubtleBorder, leftAccentW: 2, padH: 8f, padV: 5f);
        VBoxContainer vb = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
        vb.AddThemeConstantOverride("separation", 3);
        card.AddChild(vb);
        if (!string.IsNullOrWhiteSpace(primary))
            vb.AddChild(MakeDynLabel(primary, Cream, BodyFs, bold: false, wrap: true));
        if (!string.IsNullOrWhiteSpace(secondary))
            vb.AddChild(MakeDynLabel(secondary, Muted, SubFs, bold: false, wrap: true));
        _insightHost.AddChild(card);
    }

    private void RenderCompactFlipBanner(JsonObject? rationale, string fallbackWhenSwitch)
    {
        var abl = rationale?["ablation"] as JsonObject;
        var pf = rationale?["policy_flips"] as JsonObject;

        string badge = T("何时换选", "When Flip");
        Color accent = Cyan;
        string headline = "";
        var bullets = new List<string>(3);

        if (abl != null)
        {
            string st = Field(abl, "status");
            string vk = Field(abl, "verdict_kind");
            string sum = Field(abl, "summary");
            if (st == "verified")
            {
                (badge, accent) = vk switch
                {
                    "flipped_single" => (T("单条件改选", "Single Flip"), Cyan),
                    "flipped_combo" => (T("组合改选", "Combo Flip"), Gold),
                    "no_flip_observed" or "locked_strong" => (T("暂无改选条件", "No flip observed"), Mid),
                    _ => (T("换选条件", "Switch Check"), Cyan),
                };
                if (abl["bullets"] is JsonArray arr && arr.Count > 0)
                {
                    foreach (JsonNode? bn in arr)
                    {
                        string s = bn?.GetValue<string>() ?? "";
                        if (!string.IsNullOrWhiteSpace(s))
                        {
                            bullets.Add(s);
                            if (bullets.Count >= 3) break;
                        }
                    }
                }
                if (bullets.Count == 0 && !string.IsNullOrWhiteSpace(sum)) headline = sum;
            }
            else if (st == "unavailable")
            {
                badge = T("暂不可测", "Unavailable");
                accent = Muted;
                headline = string.IsNullOrWhiteSpace(sum) ? T("暂无可验证的换选条件。", "No verified switch conditions.") : sum;
            }
            else if (st == "pending" && !string.IsNullOrWhiteSpace(sum))
            {
                badge = T("分析中", "Checking");
                accent = Muted;
                headline = sum;
            }
        }
        if (bullets.Count == 0 && string.IsNullOrWhiteSpace(headline) && !string.IsNullOrWhiteSpace(fallbackWhenSwitch))
        {
            headline = fallbackWhenSwitch;
            if (headline.Contains("尚未验证") || headline.Contains("Not yet")) accent = Muted;
        }
        if (bullets.Count == 0 && string.IsNullOrWhiteSpace(headline) && pf != null && Field(pf, "summary") is { Length: > 0 } pfSum)
        {
            headline = pfSum;
        }
        if (bullets.Count == 0 && string.IsNullOrWhiteSpace(headline)) return;

        _flipHost.Visible = true;
        PanelContainer card = MakeDynCard(FlipBg, new Color(accent, 0.45f), leftAccentW: 2, padH: 8f, padV: 5f);
        card.TooltipText = T("点击展开查看全部换选条件与详细分析。",
            "Click to expand full switch conditions and breakdown.");
        card.GuiInput += ev =>
        {
            if (_isRendering || _disposed) return;
            if (ev is InputEventMouseButton mb && mb.Pressed && mb.ButtonIndex == MouseButton.Left)
                OpenExpandedTab(TabDecision);
        };

        VBoxContainer vb = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
        vb.AddThemeConstantOverride("separation", 3);
        card.AddChild(vb);

        HBoxContainer hdr = new HBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
        hdr.AddThemeConstantOverride("separation", 5);
        hdr.AddChild(MakeBadge(badge, accent));
        hdr.AddChild(MakeDynLabel(
            bullets.Count > 0 ? T("什么条件下会换选：", "Conditions that flip pick:") : headline,
            bullets.Count > 0 ? accent : Cream,
            SubFs, bold: true, wrap: true));
        vb.AddChild(hdr);

        foreach (string b in bullets)
        {
            vb.AddChild(MakeDynLabel(b, Cream, SubFs, bold: false, wrap: true));
        }

        _flipHost.AddChild(card);
    }

    private void RenderThreatMiniCards(JsonObject resp, JsonObject? radar, JsonObject? combat)
    {
        if (_cfg.ThreatView == 2 || radar == null) return;
        bool bossRoom = Field(combat, "room") == "Boss";
        JsonObject? elite = null, boss = null;

        if (!bossRoom && radar["elites"] is JsonArray elites)
        {
            foreach (JsonNode? node in elites)
            {
                if (node is not JsonObject row || row["direct_pass"] is not JsonObject) continue;
                if (OptBool(row["is_last_elite"])) continue;
                if (elite == null || (OptDouble(row["risk_score"]) ?? 0) > (OptDouble(elite["risk_score"]) ?? 0))
                    elite = row;
            }
        }
        if (!bossRoom && radar["bosses"] is JsonArray bosses)
        {
            foreach (JsonNode? node in bosses)
            {
                if (node is not JsonObject row || row["direct_pass"] is not JsonObject) continue;
                if (OptBool(row["is_visible_boss"])) { boss = row; break; }
            }
        }

        if (elite == null && boss == null) return;
        _threatMiniRow.Visible = true;
        bool hasPots = OptBool(radar["player_summary"]?["has_potions"]);

        if (elite != null)
            _threatMiniRow.AddChild(BuildThreatMiniCard(resp, elite, T("最危精英", "Top Elite"), hasPots));
        if (boss != null)
            _threatMiniRow.AddChild(BuildThreatMiniCard(resp, boss, T("本幕Boss", "Act Boss"), hasPots));
    }

    // Structured 3-line Threat Mini-Card: Left-click switches 5D radar target; clicking active card or right-click opens Radar tab!
    private PanelContainer BuildThreatMiniCard(JsonObject resp, JsonObject row, string kindTag, bool hasPots)
    {
        string eid = Field(row, "encounter_id");
        string name = CompactEncounterName(Field(row, "display_name"));
        double pd = OptDouble(row["p_death"]) ?? 0.0;
        double avgLoss = OptDouble(row["surv_mean_hp"]) ?? 0.0;
        double p90Loss = OptDouble(row["surv_p90_hp"]) ?? avgLoss;
        double pots = OptDouble(row["mean_pots"]) ?? 0.0;
        string sev = Field(row, "severity");
        Color sevCol = SeverityColorVal(string.IsNullOrEmpty(sev) ? "watch" : sev);

        var d5d = resp["deck_radar_5d"] as JsonObject;
        bool canTarget5d = _deckRadarHost.Visible && !string.IsNullOrEmpty(eid) && d5d?["targets"]?[eid] is JsonObject;
        string? active5dId = (canTarget5d && d5d != null) ? ResolveRadar5dTargetId(resp, d5d) : null;
        bool isRadarTarget = canTarget5d && string.Equals(eid, active5dId, StringComparison.Ordinal);

        Color cardBorder = isRadarTarget ? new Color(Gold, 0.72f) : SubtleBorder;
        Color cardBg = isRadarTarget ? new Color(0.145f, 0.130f, 0.105f, 0.96f) : CardBg;
        PanelContainer card = MakeDynCard(cardBg, cardBorder, leftAccentW: isRadarTarget ? 3 : 2, padH: 7f, padV: 5f);
        card.MouseFilter = Control.MouseFilterEnum.Stop;
        card.TooltipText = canTarget5d
            ? (isRadarTarget
                ? T("当前已在上方战力表叠加此怪物参考线；再点或右键展开「怪物评估」详情",
                    "Currently overlaid on Power Chart; click again or right-click for Fight details")
                : T("左键切换上方战力表的怪物参考线；右键展开「怪物评估」详情",
                    "Left-click to overlay this encounter on Power Chart; right-click for Fight details"))
            : T("点击展开「怪物评估」完整掉血与喝药对比",
                "Click to open Fight evaluation with potion comparison");
        card.GuiInput += ev =>
        {
            if (_isRendering || _disposed) return;
            if (ev is InputEventMouseButton mb && mb.Pressed)
            {
                if (mb.ButtonIndex == MouseButton.Right)
                {
                    OpenExpandedTab(TabRadar);
                }
                else if (mb.ButtonIndex == MouseButton.Left)
                {
                    if (canTarget5d && !isRadarTarget)
                        SelectRadar5dTarget(eid);
                    else
                        OpenExpandedTab(TabRadar);
                }
            }
        };

        VBoxContainer vb = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
        vb.AddThemeConstantOverride("separation", 3);
        card.AddChild(vb);

        // Line 1: Kind badge + Encounter name + active 5D radar badge
        HBoxContainer r1 = new HBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
        r1.AddThemeConstantOverride("separation", 4);
        r1.AddChild(MakeBadge(kindTag, sevCol));
        r1.AddChild(MakeDynLabel(name, Cream, SubFs, bold: true, wrap: true));
        if (isRadarTarget)
            r1.AddChild(MakeBadge(T("对比中", "Active"), Gold));
        vb.AddChild(r1);

        // Line 2: Prominent Death% + Avg Loss + Pots (HFlowContainer -> NEVER overflows even at 1.3x scale!)
        HFlowContainer r2 = new HFlowContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill, MouseFilter = Control.MouseFilterEnum.Ignore };
        r2.AddThemeConstantOverride("h_separation", 6);
        r2.AddThemeConstantOverride("v_separation", 2);
        r2.AddChild(MakeDynLabel(T($"死 {PctText(pd)}", $"D {PctText(pd)}"), DeathColorVal(pd), BodyFs, bold: true, wrap: false));
        r2.AddChild(MakeDynLabel(T($"-{avgLoss:F0}血", $"-{avgLoss:F0}HP"), avgLoss >= 22 ? WarnOrange : Cream, BodyFs, bold: true, wrap: false));
        if (pots >= 0.15)
            r2.AddChild(MakeDynLabel(T($"{pots:F1}药", $"{pots:F1}p"), Cyan, SubFs, bold: true, wrap: false));
        vb.AddChild(r2);

        // Line 3: Visual Risk Bar + bad-roll / no-pot hint
        float riskFrac = (float)Math.Clamp(pd * 1.4 + avgLoss / 85.0, 0.06, 1.0);
        vb.AddChild(MakeMeterBar(riskFrac, sevCol, baseHeight: 4f));

        string sub;
        if (hasPots && OptDouble(row["potion_save_death"]) is double sd && OptDouble(row["potion_save_hp"]) is double sh
            && (sd >= 0.03 || sh >= 3.0))
        {
            double npd = OptDouble(row["nopot_p_death"]) ?? pd;
            double nsh = OptDouble(row["nopot_surv_mean_hp"]) ?? avgLoss;
            sub = T($"不用药：死 {npd * 100:F0}% / -{nsh:F0} 血", $"No pots: {npd * 100:F0}% / -{nsh:F0}");
        }
        else
        {
            sub = T($"坏局掉 -{p90Loss:F0} 血 · 点开详情", $"Bad roll -{p90Loss:F0} HP · details");
        }
        vb.AddChild(MakeDynLabel(sub, Muted, MicroFs, bold: false, wrap: true));
        return card;
    }
}
