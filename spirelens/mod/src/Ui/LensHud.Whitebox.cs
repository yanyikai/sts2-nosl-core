using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json.Nodes;
using Godot;

namespace SpireLens.Ui;

public sealed partial class LensHud
{
    private string _selectedPersonaKey = "balanced_v22";
    private bool _showDevMetrics;
    private Button? _wbRecapFooterBtn;

    public event Action? ExportRecapRequested;

    private void EnsureWhiteboxRecapFooterButton()
    {
        if (!GodotObject.IsInstanceValid(_detailFooter)) return;
        if (_wbRecapFooterBtn == null || !GodotObject.IsInstanceValid(_wbRecapFooterBtn))
        {
            _wbRecapFooterBtn = MakeHeaderButton("", "", Gold);
            _wbRecapFooterBtn.Pressed += () =>
            {
                if (_isRendering || _disposed) return;
                ExportRecapRequested?.Invoke();
            };
            _detailFooter.AddChild(_wbRecapFooterBtn);
            if (GodotObject.IsInstanceValid(_exportBtn))
                _detailFooter.MoveChild(_wbRecapFooterBtn, Math.Min(_detailFooter.GetChildCount() - 1, _exportBtn.GetIndex() + 1));
        }
        _wbRecapFooterBtn.Text = T("整局复盘", "Recap");
        _wbRecapFooterBtn.TooltipText = T(
            "导出本局 1–50 层关键决策与状态复盘摘要 (.md)",
            "Export Floor 1–50 decision timeline & run recap (.md)");
    }

    private void ClearWhiteboxStripBadges()
    {
        EnsureWhiteboxRecapFooterButton();
    }

    private static List<JsonObject> ExtractUiPlaystylePersonas(JsonObject? dl)
    {
        var list = new List<JsonObject>(3);
        if (dl == null || !OptBool(dl["available"])) return list;
        if (dl["personas_enabled"] != null && !OptBool(dl["personas_enabled"])) return list;
        if (dl["personas"] is not JsonArray arr) return list;
        foreach (JsonNode? pn in arr)
        {
            if (pn is not JsonObject po) continue;
            string key = Field(po, "key");
            if (string.IsNullOrEmpty(key) || key == "blindspot_guarded") continue;
            list.Add(po);
        }
        return list;
    }

    private JsonObject? GetActiveUiPlaystylePersona(JsonObject resp)
    {
        string screen = LastScreenKind ?? Field(resp, "screen_kind");
        if (screen == "COMBAT") return null;
        if (resp["whitebox"] is not JsonObject wb || !OptBool(wb["active"])) return null;
        var dl = wb["decision_ledger"] as JsonObject;
        var personas = ExtractUiPlaystylePersonas(dl);
        if (personas.Count == 0) return null;
        if (!personas.Any(p => Field(p, "key") == _selectedPersonaKey))
            _selectedPersonaKey = "balanced_v22";
        return personas.FirstOrDefault(p => Field(p, "key") == _selectedPersonaKey);
    }

    private static string PlaystyleShortLabel(JsonObject po)
    {
        string key = Field(po, "key");
        return key switch
        {
            "balanced_v22" => T("均衡推荐", "Balanced"),
            "cautious_survival" => T("保命优先", "Survival"),
            "archetype_specialist" => T("战未来", "Play for Late"),
            _ => Field(po, "label"),
        };
    }

    private static string PlaystyleTooltip(string key) => key switch
    {
        "balanced_v22" => T("均衡兼顾眼前保命与后期成长（默认推荐）", "Balanced short-term safety and late-game scaling (default)"),
        "cautious_survival" => T("拉高眼前稳血与防暴毙权重，优先稳过本幕", "Prioritize immediate HP safety and surviving this act"),
        "archetype_specialist" => T("放大后期打 Boss 上限与纯 1+1>2 卡牌/遗物配合，放宽眼前掉血", "Boost late-game Boss ceiling & pure 1+1>2 card/relic synergy; relax immediate HP loss"),
        _ => "",
    };

    private HBoxContainer BuildPlaystyleButtonRow(JsonObject capturedReply, List<JsonObject> uiPersonas)
    {
        HBoxContainer row = new HBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
        row.AddThemeConstantOverride("separation", 4);
        foreach (JsonObject po in uiPersonas)
        {
            string pKey = Field(po, "key");
            string pLbl = PlaystyleShortLabel(po);
            bool app = OptBool(po["applicable"]);
            bool isSel = pKey == _selectedPersonaKey;
            bool shifted = OptBool(po["shifted_from_balanced"]);
            Color fg = isSel ? Gold : (!app ? Muted : (shifted ? Cream : Muted));
            Color bd = isSel ? Gold : SubtleBorder;

            Button btn = MakeDynActionButton(pLbl, fg, bd, disabled: !app && pKey != "balanced_v22");
            btn.SizeFlagsHorizontal = Control.SizeFlags.ExpandFill;
            btn.TooltipText = PlaystyleTooltip(pKey);
            if (isSel)
            {
                StyleBoxFlat selBox = new StyleBoxFlat
                {
                    BgColor = new Color(Gold, 0.18f),
                    BorderColor = new Color(Gold, 0.68f),
                };
                selBox.SetBorderWidthAll(1);
                selBox.SetCornerRadiusAll((int)(4 * _scale));
                selBox.ContentMarginLeft = selBox.ContentMarginRight = 6f * _scale;
                selBox.ContentMarginTop = selBox.ContentMarginBottom = 3f * _scale;
                btn.AddThemeStyleboxOverride("normal", selBox);
                btn.AddThemeStyleboxOverride("hover", selBox);
                btn.AddThemeStyleboxOverride("pressed", selBox);
            }
            string capturedKey = pKey;
            btn.Pressed += () =>
            {
                if (_isRendering || _disposed || !ReferenceEquals(_lastReply, capturedReply)) return;
                if (_selectedPersonaKey == capturedKey) return;
                _selectedPersonaKey = capturedKey;
                ScheduleRender();
            };
            row.AddChild(btn);
        }
        return row;
    }

    private static Color RelicSourceTagColor(string sourceTag) => sourceTag switch
    {
        "ancient_boss" => Gold,
        "shop_exclusive" => Cyan,
        "event_special" => Mid,
        "starter" => Muted,
        _ => Good,
    };

    /// <summary>Keep compact strip free of rigid 25-archetype SAE badges (accessible in collapsed Dev Info in Tab 0).</summary>
    private void RenderWhiteboxStripSaeBadges(JsonObject resp)
    {
        ClearWhiteboxStripBadges();
    }

    private static JsonObject? ExtractTriggeredMapGuardrail(JsonObject resp)
    {
        JsonObject? mg = (resp["whitebox"]?["map_guardrail"] ?? resp["rationale"]?["map_guardrail"]) as JsonObject;
        return (mg != null && OptBool(mg["guardrail_triggered"])) ? mg : null;
    }

    private static JsonObject? ExtractTriggeredCombatMicroTip(JsonObject resp)
    {
        JsonObject? cmt = (resp["whitebox"]?["combat_micro_tip"] ?? resp["rationale"]?["combat_micro_tip"]) as JsonObject;
        return (cmt != null && OptBool(cmt["tip_triggered"])) ? cmt : null;
    }

    private PanelContainer BuildMapGuardrailPanel(JsonObject mg, bool compact)
    {
        int sAct = OptInt(mg["slot1_top_action_idx"]) ?? -1;
        int gAct = OptInt(mg["guarded_top_action_idx"]) ?? -1;
        string sLbl = ActionDisplayLabel(sAct, Field(mg, "slot1_top_label"));
        string gLbl = ActionDisplayLabel(gAct, Field(mg, "guarded_top_label"));
        double pfPct = (OptDouble(mg["effective_p_fight"]) ?? OptDouble(mg["max_unknown_p_fight"]) ?? 0.35) * 100.0;
        double hpPct = (OptDouble(mg["hp_frac"]) ?? 0.50) * 100.0;
        double gProb = (OptDouble(mg["guarded_top_prob"]) ?? 0.0) * 100.0;
        double gMargin = OptDouble(mg["guarded_margin_over_slot1"]) ?? 0.0;
        string mode = Field(mg, "mode");
        bool exact2f = mode == "protocol_2frame_exact";

        PanelContainer card = MakeDynCard(
            AlertBg,
            new Color(WarnOrange, 0.62f),
            leftAccentW: 3,
            padH: compact ? 7f : 8f,
            padV: compact ? 5f : 6f,
            radius: compact ? 4 : 6);
        VBoxContainer vb = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
        vb.AddThemeConstantOverride("separation", 3);
        card.AddChild(vb);

        HFlowContainer hdr = new HFlowContainer
        {
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
            MouseFilter = Control.MouseFilterEnum.Ignore,
        };
        hdr.AddThemeConstantOverride("h_separation", 5);
        hdr.AddThemeConstantOverride("v_separation", 2);
        hdr.AddChild(MakeBadge(T("问号避险提醒", "'?' Risk Alert"), WarnOrange));
        hdr.AddChild(MakeBadge(
            T($"问号出怪 {pfPct:F0}%", $"'?' Fight {pfPct:F0}%"),
            Gold));
        vb.AddChild(hdr);

        string mainLine = T(
            $"建议改走 {gLbl}（{gProb:F0}%） · 规避高出怪问号（原选 {sLbl}）",
            $"Prefer {gLbl} ({gProb:F0}%) · Avoid high-fight '?' (base {sLbl})");
        vb.AddChild(MakeDynLabel(mainLine, Cream, compact ? SubFs : BodyFs, bold: true, wrap: true));

        if (!compact)
        {
            string detLine = T(
                $"当前问号格出怪率 {pfPct:F0}%、血量 {hpPct:F0}%，按出怪与事件分别重算后改走 {gLbl} 更稳妥（仅提示，不代选路线）。",
                $"At {pfPct:F0}% '?' fight odds and {hpPct:F0}% HP, {gLbl} is safer after accounting for monster outcomes (read-only).");
            vb.AddChild(MakeDynLabel(detLine, Muted, MicroFs, bold: false, wrap: true));
        }
        return card;
    }

    private PanelContainer BuildCombatMicroTipPanel(JsonObject cmt, bool compact)
    {
        int sAct = OptInt(cmt["slot1_action_idx"]) ?? -1;
        int mAct = OptInt(cmt["micro_action_idx"]) ?? -1;
        string sLbl = ActionDisplayLabel(sAct, Field(cmt, "slot1_label"));
        string mLbl = ActionDisplayLabel(mAct, Field(cmt, "micro_label"));
        double pwinPct = (OptDouble(cmt["p_win"]) ?? 0.85) * 100.0;

        PanelContainer card = MakeDynCard(
            FlipBg,
            new Color(Cyan, 0.58f),
            leftAccentW: 3,
            padH: compact ? 7f : 8f,
            padV: compact ? 4f : 6f,
            radius: compact ? 4 : 6);
        VBoxContainer vb = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
        vb.AddThemeConstantOverride("separation", 2);
        card.AddChild(vb);

        HFlowContainer hdr = new HFlowContainer
        {
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
            MouseFilter = Control.MouseFilterEnum.Ignore,
        };
        hdr.AddThemeConstantOverride("h_separation", 5);
        hdr.AddThemeConstantOverride("v_separation", 2);
        hdr.AddChild(MakeBadge(T("省血微操提醒", "HP-Saving Tip"), Cyan));
        hdr.AddChild(MakeBadge(T($"稳赢 {pwinPct:F0}%", $"Win {pwinPct:F0}%"), Good));
        vb.AddChild(hdr);

        string mainLine = T(
            $"建议优先 {mLbl}（替代 {sLbl}，更省血）",
            $"Prefer {mLbl} (over {sLbl} to save HP)");
        vb.AddChild(MakeDynLabel(mainLine, Cream, SubFs, bold: true, wrap: true));

        if (!compact)
        {
            string det = T(
                "仅在胜率 ≥85% 且更省血的出牌顺序明显更优时触发，纯只读提示，不代操作。",
                "Triggers only at >=85% win rate when a lower-damage line is clearly safer; read-only.");
            vb.AddChild(MakeDynLabel(det, Muted, MicroFs, bold: false, wrap: true));
        }
        return card;
    }

    /// <summary>Compact Strip guardrails on MAP ('?' fight-odds blindspot warning) and COMBAT (high-P(Win) micro HP-saving tip, T18).</summary>
    private void RenderWhiteboxCompactGuardrails(JsonObject resp)
    {
        string screen = LastScreenKind ?? "";
        if (screen == "MAP" && ExtractTriggeredMapGuardrail(resp) is JsonObject mg)
        {
            _insightHost.Visible = true;
            PanelContainer card = BuildMapGuardrailPanel(mg, compact: true);
            card.MouseFilter = Control.MouseFilterEnum.Pass;
            card.GuiInput += ev =>
            {
                if (_isRendering || _disposed) return;
                if (ev is InputEventMouseButton mb && mb.Pressed && mb.ButtonIndex == MouseButton.Left)
                    OpenExpandedTab(TabRoutes);
            };
            _insightHost.AddChild(card);
            _insightHost.MoveChild(card, 0);
        }
        else if (screen == "COMBAT" && !_externalAdvisorActive && ExtractTriggeredCombatMicroTip(resp) is JsonObject cmt)
        {
            _combatHost.Visible = true;
            PanelContainer card = BuildCombatMicroTipPanel(cmt, compact: true);
            card.MouseFilter = Control.MouseFilterEnum.Pass;
            card.GuiInput += ev =>
            {
                if (_isRendering || _disposed) return;
                if (ev is InputEventMouseButton mb && mb.Pressed && mb.ButtonIndex == MouseButton.Left)
                    OpenExpandedTab(TabDecision);
            };
            _combatHost.AddChild(card);
        }
    }

    /// <summary>Top-pinned Map '?' Fight-Odds Blindspot Guardrail banner on Expanded Tab 2 (Routes, T18-A).</summary>
    private void RenderWhiteboxMapGuardrailExpanded(JsonObject resp)
    {
        if (ExtractTriggeredMapGuardrail(resp) is JsonObject mg)
        {
            _detailInner.AddChild(BuildMapGuardrailPanel(mg, compact: false));
            return;
        }
        JsonObject? rawMg = (resp["whitebox"]?["map_guardrail"] ?? resp["rationale"]?["map_guardrail"]) as JsonObject;
        if ((LastScreenKind ?? "") == "MAP" && rawMg != null && OptBool(rawMg["evaluated"]) && OptBool(rawMg["slot1_top_is_unknown"]))
        {
            double pfPct = (OptDouble(rawMg["effective_p_fight"]) ?? OptDouble(rawMg["max_unknown_p_fight"]) ?? 0.35) * 100.0;
            int gAct = OptInt(rawMg["guarded_top_action_idx"]) ?? -1;
            string gLbl = ActionDisplayLabel(gAct, Field(rawMg, "guarded_top_label"));
            PanelContainer okCard = MakeDynCard(CardAltBg, SubtleBorder, leftAccentW: 2, padH: 7f, padV: 4f, radius: 4);
            HFlowContainer hf = new HFlowContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
            hf.AddThemeConstantOverride("h_separation", 5);
            hf.AddChild(MakeBadge(T("问号出怪率已核验", "'?' Odds Verified"), Good));
            hf.AddChild(MakeDynLabel(
                T($"按当前 {pfPct:F0}% 出怪率重算后，{gLbl} 依然占优。",
                  $"Verified at {pfPct:F0}% fight odds: {gLbl} still holds."),
                Cream, MicroFs, bold: false, wrap: true));
            okCard.AddChild(hf);
            _detailInner.AddChild(okCard);
        }
    }

    private Panel MakeSignedCenterBar(float signedFraction, Color posColor, Color negColor, float baseHeight = 6f)
    {
        Panel track = new Panel
        {
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
            SizeFlagsVertical = Control.SizeFlags.ShrinkCenter,
            CustomMinimumSize = new Vector2(28f * _scale, baseHeight * _scale),
            ClipContents = true,
            MouseFilter = Control.MouseFilterEnum.Ignore,
        };
        StyleBoxFlat tb = new StyleBoxFlat { BgColor = TrackBg };
        tb.SetCornerRadiusAll((int)Math.Max(2f, baseHeight * 0.45f * _scale));
        track.AddThemeStyleboxOverride("panel", tb);

        float clamped = Math.Clamp(signedFraction, -1.0f, 1.0f);
        float halfSpan = 0.5f * Math.Abs(clamped);
        if (halfSpan >= 0.01f)
        {
            ColorRect fill = new ColorRect
            {
                Color = clamped >= 0f ? posColor : negColor,
                AnchorLeft = clamped >= 0f ? 0.5f : (0.5f - halfSpan),
                AnchorRight = clamped >= 0f ? (0.5f + halfSpan) : 0.5f,
                AnchorTop = 0f,
                AnchorBottom = 1f,
                OffsetLeft = 0f,
                OffsetRight = 0f,
                OffsetTop = 0f,
                OffsetBottom = 0f,
                MouseFilter = Control.MouseFilterEnum.Ignore,
            };
            track.AddChild(fill);
        }

        ColorRect zeroTick = new ColorRect
        {
            Color = new Color(Cream, 0.50f),
            AnchorLeft = 0.5f,
            AnchorRight = 0.5f,
            AnchorTop = 0f,
            AnchorBottom = 1f,
            OffsetLeft = -0.75f * _scale,
            OffsetRight = 0.75f * _scale,
            OffsetTop = 0f,
            OffsetBottom = 0f,
            MouseFilter = Control.MouseFilterEnum.Ignore,
        };
        track.AddChild(zeroTick);
        return track;
    }

    private string ActionDisplayLabel(int actionIdx, string fallback)
    {
        if (_lastLocalLabels != null && actionIdx >= 0 && actionIdx < _lastLocalLabels.Count &&
            !string.IsNullOrWhiteSpace(_lastLocalLabels[actionIdx]))
        {
            return _lastLocalLabels[actionIdx];
        }
        return fallback;
    }

    /// <summary>Compact 3-mode playstyle bar + 1-line dominant reason on collapsed non-combat multi-choice screens.</summary>
    private void RenderWhiteboxCompactDecisionSummary(JsonObject resp, JsonObject? preview)
    {
        if (_expanded) return;
        if (resp["whitebox"] is not JsonObject wb || !OptBool(wb["active"])) return;
        if (wb["decision_ledger"] is not JsonObject dl || !OptBool(dl["available"])) return;
        if (dl["ledger"] is not JsonObject ledger || !OptBool(ledger["available"])) return;
        if (ledger["pair"] is not JsonObject pair) return;

        int topAct = OptInt(ledger["top_action_idx"]) ?? -1;
        int? focusAct = _choicePin ?? _hudHoverAction ?? _hoveredRewardAction ?? OptInt(preview?["action_idx"]);
        double dSyn = OptDouble(pair["bars"]?["synergy_mech"]) ?? 0.0;
        double dShort = OptDouble(pair["bars"]?["short_term_risk"]) ?? 0.0;
        double dLong = OptDouble(pair["bars"]?["long_term_boss"]) ?? 0.0;
        double dRes = OptDouble(pair["bars"]?["residual"]) ?? 0.0;
        int compAct = OptInt(pair["action_b_idx"]) ?? -1;
        string compLbl = ActionDisplayLabel(compAct, Field(pair, "action_b_label"));

        if (focusAct.HasValue && focusAct.Value != topAct && ledger["action_potentials"] is JsonArray pots)
        {
            JsonObject? pA = pots.OfType<JsonObject>().FirstOrDefault(p => OptInt(p["action_idx"]) == topAct);
            JsonObject? pB = pots.OfType<JsonObject>().FirstOrDefault(p => OptInt(p["action_idx"]) == focusAct.Value);
            if (pA != null && pB != null)
            {
                compAct = focusAct.Value;
                compLbl = ActionDisplayLabel(compAct, Field(pB, "label"));
                dSyn = (OptDouble(pA["synergy_mech"]) ?? 0.0) - (OptDouble(pB["synergy_mech"]) ?? 0.0);
                dShort = (OptDouble(pA["short_term_risk"]) ?? 0.0) - (OptDouble(pB["short_term_risk"]) ?? 0.0);
                dLong = (OptDouble(pA["long_term_boss"]) ?? 0.0) - (OptDouble(pB["long_term_boss"]) ?? 0.0);
                dRes = (OptDouble(pA["residual"]) ?? 0.0) - (OptDouble(pB["residual"]) ?? 0.0);
            }
        }

        var parts = new (string zh, string en, double val)[]
        {
            ("牌组配合", "Synergy", dSyn),
            ("眼前保命", "Survival", dShort),
            ("后期上限", "Late Game", dLong),
            ("其他考量", "Other", dRes),
        };
        var dom = parts.OrderByDescending(p => Math.Abs(p.val)).First();
        var uiPersonas = ExtractUiPlaystylePersonas(dl);
        if (uiPersonas.Count > 0 && !uiPersonas.Any(p => Field(p, "key") == _selectedPersonaKey))
            _selectedPersonaKey = "balanced_v22";
        bool showToggle = uiPersonas.Count(p => OptBool(p["applicable"])) >= 2;

        _insightHost.Visible = true;
        PanelContainer pill = MakeDynCard(CardAltBg, SubtleBorder, leftAccentW: 2, padH: 7f, padV: 5f, radius: 5);
        VBoxContainer vb = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
        vb.AddThemeConstantOverride("separation", 4);
        pill.AddChild(vb);

        if (showToggle)
        {
            vb.AddChild(BuildPlaystyleButtonRow(resp, uiPersonas));
        }

        HFlowContainer hf = new HFlowContainer
        {
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
            MouseFilter = Control.MouseFilterEnum.Pass,
        };
        hf.AddThemeConstantOverride("h_separation", 5);
        hf.AddThemeConstantOverride("v_separation", 2);
        hf.GuiInput += ev =>
        {
            if (_isRendering || _disposed) return;
            if (ev is InputEventMouseButton mb && mb.Pressed && mb.ButtonIndex == MouseButton.Left)
                OpenExpandedTab(TabDecision);
        };
        hf.AddChild(MakeBadge(T("主要理由", "Reason"), Gold));
        string domTxt = T(
            $"对比 {compLbl}：最关键差距在「{dom.zh}」（点开详情看拆解）",
            $"vs {compLbl}: driven mainly by {dom.en} (click for breakdown)");
        hf.AddChild(MakeDynLabel(domTxt, Muted, MicroFs, bold: false, wrap: true));
        vb.AddChild(hf);

        _insightHost.AddChild(pill);
    }

    /// <summary>Expanded Tab-0 Decision Breakdown + 3-Button Playstyle Switcher (clean Spire Slate, zero jargon).</summary>
    private void RenderWhiteboxLedgerAndPersonasCard(JsonObject resp, JsonObject? policy, JsonObject? preview)
    {
        JsonObject? trigMapGuard = ExtractTriggeredMapGuardrail(resp);
        JsonObject? trigCombatTip = !_externalAdvisorActive ? ExtractTriggeredCombatMicroTip(resp) : null;
        if (trigMapGuard != null)
            _detailInner.AddChild(BuildMapGuardrailPanel(trigMapGuard, compact: false));
        if (trigCombatTip != null)
            _detailInner.AddChild(BuildCombatMicroTipPanel(trigCombatTip, compact: false));

        if (resp["whitebox"] is not JsonObject wb || !OptBool(wb["active"])) return;
        var dl = wb["decision_ledger"] as JsonObject;
        bool dlAvail = dl != null && OptBool(dl["available"]);
        var ledger = dlAvail ? (dl!["ledger"] as JsonObject) : null;
        bool hasLedger = ledger != null && OptBool(ledger["available"]) && ledger["pair"] is JsonObject;
        string screenKind = Field(resp, "screen_kind");
        if (string.IsNullOrEmpty(screenKind)) screenKind = LastScreenKind ?? "";
        var personas = screenKind != "COMBAT" ? ExtractUiPlaystylePersonas(dl) : new List<JsonObject>();
        if (!hasLedger && personas.Count == 0) return;

        if (personas.Count > 0 && !personas.Any(p => Field(p, "key") == _selectedPersonaKey))
            _selectedPersonaKey = "balanced_v22";
        JsonObject? activePersona = personas.FirstOrDefault(p => Field(p, "key") == _selectedPersonaKey);

        PanelContainer card = MakeDynCard(CardBg, SubtleBorder, leftAccentW: 2, padH: 8f, padV: 6f);
        VBoxContainer vb = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
        vb.AddThemeConstantOverride("separation", 5);
        card.AddChild(vb);

        vb.AddChild(MakeSectionHeaderRow(
            T("推荐理由拆解", "Why This Pick"),
            Gold,
            T("只读分析", "Read-Only"),
            Muted));

        if (personas.Count > 0)
        {
            vb.AddChild(BuildPlaystyleButtonRow(resp, personas));
        }

        if (hasLedger && ledger!["pair"] is JsonObject pair)
        {
            int topAct = OptInt(ledger["top_action_idx"]) ?? (OptInt(policy?["top_action_idx"]) ?? -1);
            int defaultCompAct = OptInt(pair["action_b_idx"]) ?? -1;
            int? focusAct = _choicePin ?? _hudHoverAction ?? _hoveredRewardAction ?? OptInt(preview?["action_idx"]);

            string topLbl = ActionDisplayLabel(topAct, Field(pair, "action_a_label"));
            int compAct = defaultCompAct;
            string compLbl = ActionDisplayLabel(compAct, Field(pair, "action_b_label"));
            double dSyn = OptDouble(pair["bars"]?["synergy_mech"]) ?? 0.0;
            double dShort = OptDouble(pair["bars"]?["short_term_risk"]) ?? 0.0;
            double dLong = OptDouble(pair["bars"]?["long_term_boss"]) ?? 0.0;
            double dRes = OptDouble(pair["bars"]?["residual"]) ?? 0.0;
            bool liveHoverSwap = false;

            JsonArray? pASubs = null;
            JsonArray? pBSubs = null;
            if (focusAct.HasValue && focusAct.Value != topAct && focusAct.Value != defaultCompAct &&
                ledger["action_potentials"] is JsonArray pots)
            {
                JsonObject? pA = pots.OfType<JsonObject>().FirstOrDefault(p => OptInt(p["action_idx"]) == topAct);
                JsonObject? pB = pots.OfType<JsonObject>().FirstOrDefault(p => OptInt(p["action_idx"]) == focusAct.Value);
                if (pA != null && pB != null)
                {
                    compAct = focusAct.Value;
                    compLbl = ActionDisplayLabel(compAct, Field(pB, "label"));
                    dSyn = (OptDouble(pA["synergy_mech"]) ?? 0.0) - (OptDouble(pB["synergy_mech"]) ?? 0.0);
                    dShort = (OptDouble(pA["short_term_risk"]) ?? 0.0) - (OptDouble(pB["short_term_risk"]) ?? 0.0);
                    dLong = (OptDouble(pA["long_term_boss"]) ?? 0.0) - (OptDouble(pB["long_term_boss"]) ?? 0.0);
                    dRes = (OptDouble(pA["residual"]) ?? 0.0) - (OptDouble(pB["residual"]) ?? 0.0);
                    pASubs = pA["sub_clusters"] as JsonArray;
                    pBSubs = pB["sub_clusters"] as JsonArray;
                    liveHoverSwap = true;
                }
            }

            vb.AddChild(MakeDynLabel(
                T($"{topLbl}  对比  {compLbl}", $"{topLbl}  vs  {compLbl}"),
                Cream, SubFs, bold: true, wrap: true));

            if (!liveHoverSwap && ledger["pathway"] is JsonObject pw && OptBool(pw["available"]))
            {
                double srcSh = (OptDouble(pw["source_share"]) ?? 0.0) * 100.0;
                double pactSh = (OptDouble(pw["direct_action_share"]) ?? 0.0) * 100.0;
                double tgtSh = (OptDouble(pw["target_share"]) ?? 0.0) * 100.0;
                string pwTxt = tgtSh >= 1.0
                    ? T($"出牌依据：看手牌/牌组 {srcSh:F0}% · 看牌面效果 {pactSh:F0}% · 看目标 {tgtSh:F0}%",
                        $"Focus: Deck/Hand {srcSh:F0}% · Card Text {pactSh:F0}% · Target {tgtSh:F0}%")
                    : T($"出牌依据：看手牌/牌组 {srcSh:F0}% · 看牌面效果 {pactSh:F0}%",
                        $"Focus: Deck/Hand {srcSh:F0}% · Card Text {pactSh:F0}%");
                vb.AddChild(MakeDynLabel(pwTxt, Muted, MicroFs, bold: false, wrap: true));
            }

            JsonObject? mults = activePersona?["bar_multipliers"] as JsonObject;
            JsonObject? subMults = activePersona?["subcluster_multipliers"] as JsonObject;
            bool showMult = activePersona != null && Field(activePersona, "key") != "balanced_v22" && OptBool(activePersona["applicable"]);

            // Include exact subcluster multiplier adjustments (e.g. Play for Late boosts pure 1+1>2 syn_card_relic_resonance)
            double synSubBonus = 0.0;
            if (showMult && subMults != null && OptDouble(subMults["syn_card_relic_resonance"]) is double sm0 && Math.Abs(sm0 - 1.0) > 1e-6)
            {
                double dSub0 = liveHoverSwap && pASubs != null && pBSubs != null && pASubs.Count > 0 && pBSubs.Count > 0
                    ? ((OptDouble(pASubs[0]) ?? 0.0) - (OptDouble(pBSubs[0]) ?? 0.0))
                    : (OptDouble(pair["sub_clusters"]?["syn_card_relic_resonance"]) ?? 0.0);
                synSubBonus = (sm0 - 1.0) * dSub0;
            }

            var barSpecs = new (string key, string zh, string en, double rawVal, double extraSubDelta)[]
            {
                ("synergy_mech", "牌组配合与机制", "Deck Synergy & Mech", dSyn, synSubBonus),
                ("short_term_risk", "眼前保命与掉血", "Short-Term Survival", dShort, 0.0),
                ("long_term_boss", "后期打 Boss 上限", "Late-Game & Boss Ceiling", dLong, 0.0),
                ("residual", "其他综合考量", "Other Considerations", dRes, 0.0),
            };

            double maxBarAbs = 0.50;
            foreach (var bs in barSpecs)
            {
                double m = showMult ? (OptDouble(mults?[bs.key]) ?? 1.0) : 1.0;
                maxBarAbs = Math.Max(maxBarAbs, Math.Abs(bs.rawVal * m + bs.extraSubDelta));
            }

            foreach (var bs in barSpecs)
            {
                double m = showMult ? (OptDouble(mults?[bs.key]) ?? 1.0) : 1.0;
                double dispVal = bs.rawVal * m + bs.extraSubDelta;
                VBoxContainer bBox = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
                bBox.AddThemeConstantOverride("separation", 2);

                HBoxContainer bHdr = new HBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
                bHdr.AddThemeConstantOverride("separation", 5);
                string multTag = "";
                if (showMult && Math.Abs(m - 1.0) >= 0.02)
                    multTag = $" ×{m:0.00}";
                else if (showMult && bs.key == "synergy_mech" && subMults != null && OptDouble(subMults["syn_card_relic_resonance"]) is double smTag && Math.Abs(smTag - 1.0) >= 0.02)
                    multTag = T($" (1+1>2 ×{smTag:0.00})", $" (1+1>2 ×{smTag:0.00})");
                bHdr.AddChild(MakeDynLabel(T(bs.zh, bs.en) + multTag, Cream, MicroFs, bold: false, wrap: true));

                // Restrained dual-tone: Gold favors top pick, Slate-Blue (Cyan) favors compared option
                Color valCol = Math.Abs(dispVal) < 0.01 ? Muted : (dispVal >= 0 ? Gold : Cyan);
                string valTxt = $"{dispVal:+0.00;-0.00;0.00}";
                Label valLbl = MakeDynLabel(valTxt, valCol, MicroFs, bold: true, wrap: false, align: HorizontalAlignment.Right);
                valLbl.SizeFlagsHorizontal = Control.SizeFlags.ExpandFill;
                bHdr.AddChild(valLbl);

                bBox.AddChild(bHdr);
                bBox.AddChild(MakeSignedCenterBar((float)(dispVal / maxBarAbs), Gold, Cyan, baseHeight: 5f));

                if (bs.key != "residual")
                {
                    var drvParts = new List<(string lbl, double val)>();
                    if (liveHoverSwap && pASubs != null && pBSubs != null && ledger["sub_cluster_meta"] is JsonArray subMeta)
                    {
                        var rawDrvs = new List<(string key, string lbl, double rawDelta)>();
                        foreach (JsonObject sm in subMeta.OfType<JsonObject>())
                        {
                            if (Field(sm, "bar") != bs.key) continue;
                            int sIdx = OptInt(sm["idx"]) ?? -1;
                            if (sIdx < 0 || sIdx >= pASubs.Count || sIdx >= pBSubs.Count) continue;
                            double dSub = (OptDouble(pASubs[sIdx]) ?? 0.0) - (OptDouble(pBSubs[sIdx]) ?? 0.0);
                            if (Math.Abs(dSub) >= 0.005)
                                rawDrvs.Add((Field(sm, "key"), Field(sm, "label"), dSub));
                        }
                        foreach (var rd in rawDrvs.OrderByDescending(x => Math.Abs(x.rawDelta)).Take(3))
                        {
                            double subM = m + (showMult && subMults != null && OptDouble(subMults[rd.key]) is double sv ? (sv - 1.0) : 0.0);
                            drvParts.Add((rd.lbl, rd.rawDelta * subM));
                        }
                    }
                    else if (pair["sub_drivers"]?[bs.key] is JsonArray drvArr)
                    {
                        foreach (JsonObject drv in drvArr.OfType<JsonObject>().Take(3))
                        {
                            string dkey = Field(drv, "key");
                            string dlbl = Field(drv, "label");
                            double subM = m + (showMult && subMults != null && OptDouble(subMults[dkey]) is double sv ? (sv - 1.0) : 0.0);
                            double dval = (OptDouble(drv["delta"]) ?? 0.0) * subM;
                            if (!string.IsNullOrWhiteSpace(dlbl) && Math.Abs(dval) >= 0.005)
                                drvParts.Add((dlbl, dval));
                        }
                    }

                    if (drvParts.Count > 0)
                    {
                        string joinedDrv = string.Join("  ·  ", drvParts.Select(d => $"{d.lbl} {d.val:+0.00;-0.00;0.00}"));
                        bBox.AddChild(MakeDynLabel(joinedDrv, Muted, MicroFs, bold: false, wrap: true));
                    }
                }
                vb.AddChild(bBox);
            }
        }

        if (activePersona != null && Field(activePersona, "key") != "balanced_v22")
        {
            int pTopAct = OptInt(activePersona["top_action_idx"]) ?? -1;
            string pTopLbl = ActionDisplayLabel(pTopAct, Field(activePersona, "top_label"));
            double pTopProb = (OptDouble(activePersona["top_prob"]) ?? 0.0) * 100.0;
            bool pShifted = OptBool(activePersona["shifted_from_balanced"]);
            bool pApp = OptBool(activePersona["applicable"]);

            Color pCol = !pApp ? Muted : (pShifted ? Gold : Cream);
            PanelContainer pCard = MakeDynCard(TileBg, SubtleBorder, leftAccentW: 2, padH: 6f, padV: 4f, radius: 4);
            VBoxContainer pVb = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
            pVb.AddThemeConstantOverride("separation", 2);
            pCard.AddChild(pVb);

            string pModeName = PlaystyleShortLabel(activePersona);
            string headLine = !pApp
                ? Field(activePersona, "note")
                : pShifted
                    ? T($"「{pModeName}」改推 {pTopLbl}（{pTopProb:F0}%）", $"{pModeName} switches to {pTopLbl} ({pTopProb:F0}%)")
                    : T($"「{pModeName}」仍保持首选 {pTopLbl}（{pTopProb:F0}%）", $"{pModeName} keeps #1 {pTopLbl} ({pTopProb:F0}%)");
            pVb.AddChild(MakeDynLabel(headLine, pCol, SubFs, bold: pApp, wrap: true));

            if (pApp && activePersona["candidates"] is JsonArray pCands && pCands.Count > 1)
            {
                var parts = new List<string>();
                foreach (JsonObject pc in pCands.OfType<JsonObject>().Take(3))
                {
                    int cai = OptInt(pc["action_idx"]) ?? -1;
                    string clbl = ActionDisplayLabel(cai, Field(pc, "label"));
                    double cp = (OptDouble(pc["prob"]) ?? 0.0) * 100.0;
                    double dp = (OptDouble(pc["delta_prob"]) ?? 0.0) * 100.0;
                    string dpStr = Math.Abs(dp) >= 0.5 ? $" ({dp:+0;-0}%)" : "";
                    parts.Add($"{clbl} {cp:F0}%{dpStr}");
                }
                if (parts.Count > 0)
                    pVb.AddChild(MakeDynLabel(string.Join("  ·  ", parts), Muted, MicroFs, bold: false, wrap: true));
            }

            vb.AddChild(pCard);
        }

        _detailInner.AddChild(card);
    }

    /// <summary>Expanded Tab-0 Candidate Relic Synergy Breakdown (on SHOP/BUNDLE/EVENT/TREASURE/REWARD).</summary>
    private void RenderWhiteboxArchetypeAndRelicCards(JsonObject resp)
    {
        if (resp["whitebox"] is not JsonObject wb || !OptBool(wb["active"])) return;

        // Offered candidate relics bi-directional synergy breakdown on SHOP / BUNDLE / EVENT / TREASURE / REWARD
        if (wb["relic_eval"] is JsonObject re && OptBool(re["available"])
            && re["offered_relics"] is JsonArray offered && offered.Count > 0)
        {
            PanelContainer rCard = MakeDynCard(CardBg, SubtleBorder, leftAccentW: 2, padH: 8f, padV: 6f);
            VBoxContainer rVb = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
            rVb.AddThemeConstantOverride("separation", 5);
            rCard.AddChild(rVb);

            rVb.AddChild(MakeSectionHeaderRow(
                T("遗物配合拆解", "Relic Synergy Breakdown"),
                Gold,
                T("1+1>2 联动", "1+1>2"),
                Muted));

            foreach (JsonObject ro in offered.OfType<JsonObject>().Take(6))
            {
                string rnm = Field(ro, "display_name");
                if (string.IsNullOrWhiteSpace(rnm)) continue;
                string stag = Field(ro, "source_tag");
                bool isCls = OptBool(ro["is_class_exclusive"]);
                string slbl = Field(ro, "source_label");
                if (string.IsNullOrWhiteSpace(slbl))
                    slbl = PredictionDisplay.RelicSourceTagBadge(stag, isCls, SpireLens.Decisions.Labels.Chinese);
                string emode = Field(ro, "eval_mode_tag");
                string elbl = Field(ro, "eval_mode_label");
                bool isInst = OptBool(ro["is_instant_pickup"]) || emode == "instant_on_pickup";
                int price = OptInt(ro["price"]) ?? 0;
                double idPrem = OptDouble(ro["intrinsic_id_premium"]) ?? 0.0;
                double resLift = OptDouble(ro["deck_resonance_lift"]) ?? 0.0;
                double instGain = OptDouble(ro["instant_net_gain"]) ?? 0.0;
                string resSum = Field(ro, "resonance_summary");

                Color sCol = RelicSourceTagColor(stag);
                PanelContainer itemCard = MakeDynCard(CardAltBg, SubtleBorder, leftAccentW: 1, padH: 6f, padV: 4f, radius: 4);
                VBoxContainer ivb = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
                ivb.AddThemeConstantOverride("separation", 2);
                itemCard.AddChild(ivb);

                HFlowContainer hdr = new HFlowContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
                hdr.AddThemeConstantOverride("h_separation", 5);
                hdr.AddThemeConstantOverride("v_separation", 2);
                hdr.AddChild(MakeBadge(slbl, sCol));
                if (!string.IsNullOrWhiteSpace(elbl))
                    hdr.AddChild(MakeBadge(elbl, isInst ? Mid : Muted));
                string titleTxt = price > 0 ? $"{rnm} ({price}G)" : rnm;
                hdr.AddChild(MakeDynLabel(titleTxt, Cream, SubFs, bold: true, wrap: true));
                ivb.AddChild(hdr);

                var metricParts = new List<string>();
                if (Math.Abs(idPrem) >= 0.01 || OptBool(re["causal_matrix_mounted"]))
                    metricParts.Add(T($"基础强度 {idPrem:+0.00;-0.00;0.00}", $"Base Value {idPrem:+0.00;-0.00;0.00}"));
                if (isInst)
                {
                    if (Math.Abs(instGain) >= 0.005)
                        metricParts.Add(T($"拾取即刻收益 {instGain:+0.00;-0.00;0.00}", $"Pickup Gain {instGain:+0.00;-0.00;0.00}"));
                }
                else
                {
                    metricParts.Add(T($"已持牌 1+1>2 配合 {resLift:+0.00;-0.00;0.00}", $"Held 1+1>2 Lift {resLift:+0.00;-0.00;0.00}"));
                }
                if (metricParts.Count > 0)
                    ivb.AddChild(MakeDynLabel(string.Join("  ·  ", metricParts), resLift >= 0.25 ? Good : Gold, MicroFs, bold: true, wrap: true));
                if (!string.IsNullOrWhiteSpace(resSum))
                    ivb.AddChild(MakeDynLabel(resSum, Muted, MicroFs, bold: false, wrap: true));

                rVb.AddChild(itemCard);
            }
            _detailInner.AddChild(rCard);
        }
    }

    /// <summary>Default-collapsed Developer / Model Info foldout at bottom of Tab 0 (SAE, R², F1, Δlogit, versions).</summary>
    private void RenderWhiteboxDevInfoToggleCard(JsonObject resp)
    {
        JsonObject capturedReply = resp;
        PanelContainer wrap = MakeDynCard(TileBg, SubtleBorder, leftAccentW: 1, padH: 7f, padV: 4f, radius: 4);
        VBoxContainer vb = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
        vb.AddThemeConstantOverride("separation", 4);
        wrap.AddChild(vb);

        HBoxContainer hdr = new HBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
        hdr.AddThemeConstantOverride("separation", 5);
        hdr.AddChild(MakeDynLabel(T("开发者 / 模型信息", "Developer / Model Telemetry"), Muted, MicroFs, bold: true, wrap: true));
        Button toggleBtn = MakeDynActionButton(_showDevMetrics ? T("收起", "Hide") : T("展开", "Show"), Muted, GoldDim);
        toggleBtn.Pressed += () =>
        {
            if (_isRendering || _disposed || !ReferenceEquals(_lastReply, capturedReply)) return;
            _showDevMetrics = !_showDevMetrics;
            ScheduleRender();
        };
        hdr.AddChild(toggleBtn);
        vb.AddChild(hdr);

        if (_showDevMetrics)
        {
            string radarVer = "v2.3";
            if (resp["slots"]?["radar_versions"] is JsonArray rvArr && rvArr.Count > 0 && rvArr[0] is JsonValue rvv
                && rvv.TryGetValue<string>(out string? rvStr) && !string.IsNullOrWhiteSpace(rvStr))
            {
                radarVer = rvStr.Trim();
            }
            string polFile = Field(resp["policy"], "model_file");
            string wbStatus = Field(resp["whitebox"], "status");
            string wbSha = Field(resp["whitebox"], "slot1_sha256_prefix");
            vb.AddChild(MakeDynLabel(
                $"SpireLens {Entry.Version} · RadarNet {radarVer}"
                + (!string.IsNullOrEmpty(polFile) ? $" · Slot1 {polFile}" : "")
                + (!string.IsNullOrEmpty(wbStatus) ? $" · Slot3 {wbStatus}" : "")
                + (!string.IsNullOrEmpty(wbSha) ? $" ({wbSha})" : ""),
                Muted, MicroFs, bold: false, wrap: true));

            if (resp["whitebox"] is JsonObject wb && OptBool(wb["active"]))
            {
                if (wb["decision_ledger"]?["ledger"]?["pair"] is JsonObject pair && OptDouble(pair["delta_logit"]) is double dLogit)
                {
                    vb.AddChild(MakeDynLabel($"PCBM-h Δlogit = {dLogit:+0.000;-0.000;0.000}", Muted, MicroFs, bold: false, wrap: true));
                }
                if (wb["sae_indicators"]?["active_indicators"] is JsonArray saeArr && saeArr.Count > 0)
                {
                    var items = new List<string>();
                    foreach (JsonObject si in saeArr.OfType<JsonObject>().Take(6))
                    {
                        string lbl = Field(si, "label");
                        double conf = OptDouble(si["confidence_ratio"]) ?? 1.0;
                        double r2 = OptDouble(si["wb_val_r2"]) ?? 0.0;
                        double auc = OptDouble(si["wb_val_auroc"]) ?? 0.0;
                        double f1 = OptDouble(si["wb_val_f1"]) ?? 0.80;
                        string mk = Field(si, "metric_kind");
                        string gate = (mk != "f1" && r2 >= 0.70) ? $"R²={r2:F2}" : ((mk != "f1" && auc >= 0.90) ? $"AUC={auc:F2}" : $"F1={f1:F2}");
                        items.Add($"{lbl} ({conf:F2}×, {gate})");
                    }
                    if (items.Count > 0)
                        vb.AddChild(MakeDynLabel("SAE: " + string.Join(" · ", items), Muted, MicroFs, bold: false, wrap: true));
                }
                if (wb["archetype_eval"]?["top_archetypes"] is JsonArray archArr && archArr.Count > 0)
                {
                    var aItems = new List<string>();
                    foreach (JsonObject ta in archArr.OfType<JsonObject>().Take(2))
                    {
                        string aLbl = Field(ta, "label");
                        double pct = OptDouble(ta["completion_pct"]) ?? 0.0;
                        aItems.Add($"{aLbl} {pct:F0}%");
                    }
                    if (aItems.Count > 0)
                        vb.AddChild(MakeDynLabel("Subspace: " + string.Join(" · ", aItems), Muted, MicroFs, bold: false, wrap: true));
                }
            }
        }

        _detailInner.AddChild(wrap);
    }
}
