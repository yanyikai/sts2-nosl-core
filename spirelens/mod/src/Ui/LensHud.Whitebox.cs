using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json.Nodes;
using Godot;

namespace SpireLens.Ui;

public sealed partial class LensHud
{
    private string _selectedPersonaKey = "balanced_v22";
    private HFlowContainer? _wbStripBadgeRow;
    private Button? _wbRecapFooterBtn;

    public event Action? ExportRecapRequested;

    private void EnsureWhiteboxRecapFooterButton()
    {
        if (!GodotObject.IsInstanceValid(_detailFooter)) return;
        if (_wbRecapFooterBtn == null || !GodotObject.IsInstanceValid(_wbRecapFooterBtn))
        {
            _wbRecapFooterBtn = MakeHeaderButton("", "", MacroPurple);
            _wbRecapFooterBtn.Pressed += () =>
            {
                if (_isRendering || _disposed) return;
                ExportRecapRequested?.Invoke();
            };
            _detailFooter.AddChild(_wbRecapFooterBtn);
            if (GodotObject.IsInstanceValid(_exportBtn))
                _detailFooter.MoveChild(_wbRecapFooterBtn, Math.Min(_detailFooter.GetChildCount() - 1, _exportBtn.GetIndex() + 1));
        }
        _wbRecapFooterBtn.Text = T("复盘", "Recap");
        _wbRecapFooterBtn.TooltipText = T(
            "导出本局 1–50 层 AI 状态指示灯时间轴与整局复盘摘要 (.md)",
            "Export Floor 1–50 AI internal state timeline & run recap (.md)");
    }

    private void ClearWhiteboxStripBadges()
    {
        EnsureWhiteboxRecapFooterButton();
        if (_wbStripBadgeRow != null && GodotObject.IsInstanceValid(_wbStripBadgeRow))
        {
            ClearChildren(_wbStripBadgeRow);
            _wbStripBadgeRow.Visible = false;
        }
    }

    private static Color SaeBadgeColor(string conceptId, string targetSource)
    {
        if (targetSource == "internal_model_belief") return WarnOrange;
        if (targetSource == "archetype_subspace") return Good;
        if (conceptId == "act3_endgame_phase") return Gold;
        if (conceptId == "screen_shop_budget") return Cyan;
        return MacroPurple;
    }

    private static Color RelicSourceTagColor(string sourceTag) => sourceTag switch
    {
        "ancient_boss" => Gold,
        "shop_exclusive" => Cyan,
        "event_special" => MacroPurple,
        "starter" => Muted,
        _ => Good,
    };

    /// <summary>Compact Top-Strip TopK SAE state indicator badges (<= 2 admitted wb_val F1 >= 0.80 badges, T17).</summary>
    private void RenderWhiteboxStripSaeBadges(JsonObject resp)
    {
        ClearWhiteboxStripBadges();
        if (resp["whitebox"] is not JsonObject wb || !OptBool(wb["active"])) return;
        if (wb["sae_indicators"] is not JsonObject sae || !OptBool(sae["available"])) return;
        if (sae["strip_badges"] is not JsonArray badges || badges.Count == 0) return;

        if (_wbStripBadgeRow == null || !GodotObject.IsInstanceValid(_wbStripBadgeRow))
        {
            _wbStripBadgeRow = new HFlowContainer
            {
                SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
                Visible = false,
            };
            _wbStripBadgeRow.AddThemeConstantOverride("h_separation", 5);
            _wbStripBadgeRow.AddThemeConstantOverride("v_separation", 3);
            _stripWrap.AddChild(_wbStripBadgeRow);
            if (GodotObject.IsInstanceValid(_corePrimaryBtn))
                _stripWrap.MoveChild(_wbStripBadgeRow, Math.Min(_stripWrap.GetChildCount() - 1, _corePrimaryBtn.GetIndex() + 1));
        }

        foreach (JsonObject b in badges.OfType<JsonObject>().Take(2))
        {
            string cid = Field(b, "concept_id");
            string lbl = Field(b, "label");
            if (string.IsNullOrWhiteSpace(lbl)) continue;
            string srcLbl = Field(b, "source_label");
            string tsrc = Field(b, "target_source");
            double conf = OptDouble(b["confidence_ratio"]) ?? 1.0;
            Color bCol = SaeBadgeColor(cid, tsrc);

            PanelContainer pill = MakeDynCard(CardAltBg, new Color(bCol, 0.76f), leftAccentW: 3, padH: 6f, padV: 3f, radius: 4);
            pill.MouseFilter = Control.MouseFilterEnum.Pass;
            string baseTip = PredictionDisplay.FormatSaeLatentGroupTooltip(b, SpireLens.Decisions.Labels.Chinese);
            pill.TooltipText = baseTip + T("（点击展开详情）", " (click for details)");
            pill.GuiInput += ev =>
            {
                if (_isRendering || _disposed) return;
                if (ev is InputEventMouseButton mb && mb.Pressed && mb.ButtonIndex == MouseButton.Left)
                    OpenExpandedTab(TabDecision);
            };

            HBoxContainer hb = new HBoxContainer { MouseFilter = Control.MouseFilterEnum.Ignore };
            hb.AddThemeConstantOverride("separation", 4);
            hb.AddChild(MakeBadge($"◈ {lbl}", bCol));
            string metaTxt = !string.IsNullOrWhiteSpace(srcLbl) ? $"{srcLbl} {conf:F1}×" : $"{conf:F1}×";
            hb.AddChild(MakeDynLabel(metaTxt, Cream, MicroFs, bold: false, wrap: false));
            pill.AddChild(hb);
            _wbStripBadgeRow.AddChild(pill);
        }

        _wbStripBadgeRow.Visible = _wbStripBadgeRow.GetChildCount() > 0;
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
            new Color(WarnOrange, 0.90f),
            leftAccentW: 4,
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
        hdr.AddChild(MakeBadge(T("▲ 问号盲区护栏", "▲ '?' Guardrail"), WarnOrange));
        hdr.AddChild(MakeBadge(
            exact2f ? T($"2帧协议展开 · 出怪{pfPct:F0}%", $"2-Frame Exact · Fight {pfPct:F0}%")
                    : T($"LoRA快评 · 出怪{pfPct:F0}%", $"LoRA · Fight {pfPct:F0}%"),
            Gold));
        vb.AddChild(hdr);

        string mainLine = T(
            $"建议改走 {gLbl}（{gProb:F0}%） · 规避高出怪 `?`（原选 {sLbl}）",
            $"Prefer {gLbl} ({gProb:F0}%) · Avoid high-fight '?' (base {sLbl})");
        vb.AddChild(MakeDynLabel(mainLine, Cream, compact ? SubFs : BodyFs, bold: true, wrap: true));

        if (!compact)
        {
            string detLine = T(
                $"底模 DAG DP 将 `?` 硬编码为 0 战斗；按当前 {pfPct:F0}% 出怪率与 {hpPct:F0}% 血量展开重算后，{gLbl} 净胜出 +{gMargin:0.00} logit（只读提示，不代选路线）。",
                $"Base DAG DP hardcodes '?' as 0-fight; expanding Monster/Event at {pfPct:F0}% fight odds & {hpPct:F0}% HP flips #1 to {gLbl} by +{gMargin:0.00} logit (read-only).");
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
        double dMicro = OptDouble(cmt["micro_raw_delta"]) ?? 0.0;

        PanelContainer card = MakeDynCard(
            FlipBg,
            new Color(Cyan, 0.82f),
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
        hdr.AddChild(MakeBadge(T("◈ 稳赢省血微操", "◈ HP-Saving Tip"), Cyan));
        hdr.AddChild(MakeBadge($"P(Win) {pwinPct:F0}%", Good));
        vb.AddChild(hdr);

        string mainLine = T(
            $"优先 {mLbl}（替代 {sLbl} · 去混淆省血增益 {dMicro:+0.00}）",
            $"Prefer {mLbl} (over {sLbl} · CRN HP-saving Δ{dMicro:+0.00})");
        vb.AddChild(MakeDynLabel(mainLine, Cream, SubFs, bold: true, wrap: true));

        if (!compact)
        {
            string det = T(
                "基于同随机种子单战分叉（CRN）与精确支配规则训练，仅在 P(Win)≥85% 且省血优势显著时提示，零自动出牌。",
                "Trained on Common-Random-Number single-fight forks & exact dominance; triggers only at P(Win)>=85%, read-only.");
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
            PanelContainer okCard = MakeDynCard(CardAltBg, new Color(Good, 0.55f), leftAccentW: 3, padH: 7f, padV: 4f, radius: 4);
            HFlowContainer hf = new HFlowContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
            hf.AddThemeConstantOverride("h_separation", 5);
            hf.AddChild(MakeBadge(T("✓ 问号出怪率已核验", "✓ '?' Odds Verified"), Good));
            hf.AddChild(MakeDynLabel(
                T($"计入 {pfPct:F0}% 出怪率展开重算后，首选 {gLbl} 依然占优。",
                  $"Expanded at {pfPct:F0}% fight odds: #1 {gLbl} still holds."),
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

    /// <summary>Compact 1-line Slot-3 white-box dominant-factor pill on collapsed non-combat multi-choice screens (T16).</summary>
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
        double dLogit = OptDouble(pair["delta_logit"]) ?? 0.0;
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
                dLogit = (OptDouble(pA["logit"]) ?? 0.0) - (OptDouble(pB["logit"]) ?? 0.0);
            }
        }

        var parts = new (string zh, string en, double val)[]
        {
            ("配合", "Syn", dSyn),
            ("短期风险", "Risk", dShort),
            ("长期Boss", "Boss", dLong),
            ("直觉残差", "Res", dRes),
        };
        var dom = parts.OrderByDescending(p => Math.Abs(p.val)).First();
        int shiftedCount = 0;
        if (dl["personas"] is JsonArray pArr)
        {
            foreach (JsonObject po in pArr.OfType<JsonObject>())
                if (OptBool(po["shifted_from_balanced"])) shiftedCount++;
        }

        _insightHost.Visible = true;
        PanelContainer pill = MakeDynCard(CardAltBg, new Color(MacroPurple, 0.52f), leftAccentW: 3, padH: 6f, padV: 4f, radius: 4);
        pill.MouseFilter = Control.MouseFilterEnum.Pass;
        pill.GuiInput += ev =>
        {
            if (_isRendering || _disposed) return;
            if (ev is InputEventMouseButton mb && mb.Pressed && mb.ButtonIndex == MouseButton.Left)
                OpenExpandedTab(TabDecision);
        };

        HFlowContainer hf = new HFlowContainer
        {
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
            MouseFilter = Control.MouseFilterEnum.Ignore,
        };
        hf.AddThemeConstantOverride("h_separation", 5);
        hf.AddThemeConstantOverride("v_separation", 2);
        hf.AddChild(MakeBadge(T("白盒账单", "Slot 3"), MacroPurple));
        string domTxt = T(
            $"vs {compLbl} Δ{dLogit:+0.00;-0.00;0.00} · 主导：{dom.zh} {dom.val:+0.00;-0.00;0.00}",
            $"vs {compLbl} Δ{dLogit:+0.00;-0.00;0.00} · Main: {dom.en} {dom.val:+0.00;-0.00;0.00}");
        hf.AddChild(MakeDynLabel(domTxt, Cream, MicroFs, bold: false, wrap: true));
        if (shiftedCount > 0)
            hf.AddChild(MakeBadge(T($"{shiftedCount}视角分歧", $"{shiftedCount} Persona Split"), Cyan));
        pill.AddChild(hf);
        _insightHost.AddChild(pill);
    }

    /// <summary>Expanded Tab-0 White-Box 3-Bar Additive Decision Ledger + Physical Pathway + Read-Only 4-Persona Switcher + SAE & Guardrails (T16/T17/T18).</summary>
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
        bool personasAllowed = dlAvail && screenKind != "COMBAT" && (dl!["personas_enabled"] == null || OptBool(dl["personas_enabled"]));
        var personas = personasAllowed
            ? ((dl!["personas"] as JsonArray)?.OfType<JsonObject>().ToList() ?? new List<JsonObject>())
            : new List<JsonObject>();
        var activeSae = (wb["sae_indicators"]?["active_indicators"] as JsonArray)?.OfType<JsonObject>().ToList()
            ?? new List<JsonObject>();
        if (!hasLedger && personas.Count == 0 && activeSae.Count == 0) return;

        JsonObject capturedReply = resp;
        if (personas.Count > 0 && !personas.Any(p => Field(p, "key") == _selectedPersonaKey))
            _selectedPersonaKey = Field(dl, "default_persona") is { Length: > 0 } defKey ? defKey : "balanced_v22";
        JsonObject? activePersona = personas.FirstOrDefault(p => Field(p, "key") == _selectedPersonaKey);

        PanelContainer card = MakeDynCard(CardBg, new Color(MacroPurple, 0.68f), leftAccentW: 3, padH: 8f, padV: 6f);
        VBoxContainer vb = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
        vb.AddThemeConstantOverride("separation", 5);
        card.AddChild(vb);

        vb.AddChild(MakeSectionHeaderRow(
            T("◈ 白盒透明决策账单（Slot 3）", "◈ White-Box Decision Ledger (Slot 3)"),
            MacroPurple,
            T("只读不控牌", "Read-Only"),
            Cyan));

        if (activeSae.Count > 0)
        {
            HFlowContainer saeFlow = new HFlowContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
            saeFlow.AddThemeConstantOverride("h_separation", 5);
            saeFlow.AddThemeConstantOverride("v_separation", 3);
            saeFlow.AddChild(MakeDynLabel(T("AI 内部指示灯：", "AI SAE Latents:"), Muted, MicroFs, bold: true, wrap: false));
            foreach (JsonObject si in activeSae.Take(4))
            {
                string cid = Field(si, "concept_id");
                string lbl = Field(si, "label");
                string srcLbl = Field(si, "source_label");
                string tsrc = Field(si, "target_source");
                double conf = OptDouble(si["confidence_ratio"]) ?? 1.0;
                double r2 = OptDouble(si["wb_val_r2"]) ?? 0.0;
                double auc = OptDouble(si["wb_val_auroc"]) ?? 0.0;
                double f1 = OptDouble(si["wb_val_f1"]) ?? 0.80;
                string mKind = Field(si, "metric_kind");
                string gateTxt = (mKind != "f1" && r2 >= 0.70)
                    ? $"R²={r2:F2}"
                    : ((mKind != "f1" && auc >= 0.90) ? $"AUC={auc:F2}" : $"F1={f1:F2}");
                Color sCol = SaeBadgeColor(cid, tsrc);
                saeFlow.AddChild(MakeBadge($"◈ {lbl} · {srcLbl} {conf:F2}× ({gateTxt})", sCol));
            }
            vb.AddChild(saeFlow);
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
            double dLogit = OptDouble(pair["delta_logit"]) ?? 0.0;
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
                    dLogit = (OptDouble(pA["logit"]) ?? 0.0) - (OptDouble(pB["logit"]) ?? 0.0);
                    pASubs = pA["sub_clusters"] as JsonArray;
                    pBSubs = pB["sub_clusters"] as JsonArray;
                    liveHoverSwap = true;
                }
            }

            vb.AddChild(MakeDynLabel(
                T($"★ {topLbl}  对比  {compLbl}  （总分差 Δlogit {dLogit:+0.00;-0.00;0.00}）",
                  $"★ {topLbl}  vs  {compLbl}  (Total Δlogit {dLogit:+0.00;-0.00;0.00})"),
                Cream, SubFs, bold: true, wrap: true));

            if (!liveHoverSwap && ledger["pathway"] is JsonObject pw && OptBool(pw["available"]))
            {
                double srcSh = (OptDouble(pw["source_share"]) ?? 0.0) * 100.0;
                double pactSh = (OptDouble(pw["direct_action_share"]) ?? 0.0) * 100.0;
                double tgtSh = (OptDouble(pw["target_share"]) ?? 0.0) * 100.0;
                string pwTxt = tgtSh >= 1.0
                    ? T($"物理通路（8点积分）：源实体 {srcSh:F0}% · 动作宽特征 {pactSh:F0}% · 目标 {tgtSh:F0}%",
                        $"Physical Pathway (GL8): Source Entity {srcSh:F0}% · Direct Action {pactSh:F0}% · Target {tgtSh:F0}%")
                    : T($"物理通路（8点积分）：源实体表征 {srcSh:F0}% · 动作直连宽特征 {pactSh:F0}%",
                        $"Physical Pathway (GL8): Source Entity {srcSh:F0}% · Direct Action {pactSh:F0}%");
                vb.AddChild(MakeDynLabel(pwTxt, Cyan, MicroFs, bold: false, wrap: true));
            }

            JsonObject? mults = activePersona?["bar_multipliers"] as JsonObject;
            bool showMult = activePersona != null && Field(activePersona, "key") != "balanced_v22" && OptBool(activePersona["applicable"]);
            var barSpecs = new (string key, string zh, string en, double rawVal, Color posCol)[]
            {
                ("synergy_mech", "配合与机制", "Synergy & Mech", dSyn, Good),
                ("short_term_risk", "短期风险控制", "Short-Term Risk", dShort, Cyan),
                ("long_term_boss", "长期Boss上限", "Endgame Boss", dLong, Gold),
                ("residual", "直觉残差(未命名)", "Intuition Residual", dRes, MacroPurple),
            };

            double maxBarAbs = 0.50;
            foreach (var bs in barSpecs)
            {
                double m = showMult ? (OptDouble(mults?[bs.key]) ?? 1.0) : 1.0;
                maxBarAbs = Math.Max(maxBarAbs, Math.Abs(bs.rawVal * m));
            }

            foreach (var bs in barSpecs)
            {
                double m = showMult ? (OptDouble(mults?[bs.key]) ?? 1.0) : 1.0;
                double dispVal = bs.rawVal * m;
                VBoxContainer bBox = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
                bBox.AddThemeConstantOverride("separation", 2);

                HBoxContainer bHdr = new HBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
                bHdr.AddThemeConstantOverride("separation", 5);
                string titleStr = T(bs.zh, bs.en) + (showMult && Math.Abs(m - 1.0) >= 0.02 ? $" ×{m:0.00}" : "");
                bHdr.AddChild(MakeDynLabel(titleStr, Cream, MicroFs, bold: false, wrap: true));

                Color valCol = Math.Abs(dispVal) < 0.01 ? Muted : (dispVal >= 0 ? bs.posCol : WarnOrange);
                string valTxt = showMult && Math.Abs(m - 1.0) >= 0.02
                    ? $"{dispVal:+0.00;-0.00;0.00} ({T("原", "raw")} {bs.rawVal:+0.00;-0.00;0.00})"
                    : $"{bs.rawVal:+0.00;-0.00;0.00}";
                Label valLbl = MakeDynLabel(valTxt, valCol, MicroFs, bold: true, wrap: false, align: HorizontalAlignment.Right);
                valLbl.SizeFlagsHorizontal = Control.SizeFlags.ExpandFill;
                bHdr.AddChild(valLbl);

                bBox.AddChild(bHdr);
                bBox.AddChild(MakeSignedCenterBar((float)(dispVal / maxBarAbs), bs.posCol, WarnOrange, baseHeight: 6f));

                // W2-01: Top-3 specific sub-cluster driver drill-down under each of the 3 main concept bars
                if (bs.key != "residual")
                {
                    var drvParts = new List<(string lbl, double val)>();
                    if (liveHoverSwap && pASubs != null && pBSubs != null && ledger["sub_cluster_meta"] is JsonArray subMeta)
                    {
                        var rawDrvs = new List<(string lbl, double rawDelta)>();
                        foreach (JsonObject sm in subMeta.OfType<JsonObject>())
                        {
                            if (Field(sm, "bar") != bs.key) continue;
                            int sIdx = OptInt(sm["idx"]) ?? -1;
                            if (sIdx < 0 || sIdx >= pASubs.Count || sIdx >= pBSubs.Count) continue;
                            double dSub = (OptDouble(pASubs[sIdx]) ?? 0.0) - (OptDouble(pBSubs[sIdx]) ?? 0.0);
                            if (Math.Abs(dSub) >= 0.005)
                                rawDrvs.Add((Field(sm, "label"), dSub));
                        }
                        foreach (var rd in rawDrvs.OrderByDescending(x => Math.Abs(x.rawDelta)).Take(3))
                            drvParts.Add((rd.lbl, rd.rawDelta * m));
                    }
                    else if (pair["sub_drivers"]?[bs.key] is JsonArray drvArr)
                    {
                        foreach (JsonObject drv in drvArr.OfType<JsonObject>().Take(3))
                        {
                            string dlbl = Field(drv, "label");
                            double dval = (OptDouble(drv["delta"]) ?? 0.0) * m;
                            if (!string.IsNullOrWhiteSpace(dlbl) && Math.Abs(dval) >= 0.005)
                                drvParts.Add((dlbl, dval));
                        }
                    }

                    if (drvParts.Count > 0)
                    {
                        string joinedDrv = "↳ " + string.Join("  ·  ", drvParts.Select(d => $"{d.lbl} {d.val:+0.00;-0.00;0.00}"));
                        bBox.AddChild(MakeDynLabel(joinedDrv, Muted, MicroFs, bold: false, wrap: true));
                    }
                }
                vb.AddChild(bBox);
            }
        }

        if (personas.Count > 0)
        {
            vb.AddChild(MakeDynLabel(
                T("只读教练视角对比（点击切换加权观察，零代打/零改帧）：",
                  "Read-Only Coach Perspectives (click to compare; zero gameplay effect):"),
                Muted, MicroFs, bold: true, wrap: true));

            HFlowContainer pillFlow = new HFlowContainer
            {
                SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
            };
            pillFlow.AddThemeConstantOverride("h_separation", 5);
            pillFlow.AddThemeConstantOverride("v_separation", 4);

            foreach (JsonObject po in personas)
            {
                string pKey = Field(po, "key");
                string pLbl = Field(po, "label");
                bool shifted = OptBool(po["shifted_from_balanced"]);
                bool isSel = pKey == _selectedPersonaKey;
                string btnTxt = (isSel ? "● " : "") + pLbl + (shifted ? " ⇄" : "");
                Color fg = isSel ? Gold : (shifted ? Cyan : Cream);
                Color bd = isSel ? Gold : (shifted ? Cyan : MacroPurple);

                Button pBtn = MakeDynActionButton(btnTxt, fg, bd);
                string capturedKey = pKey;
                pBtn.Pressed += () =>
                {
                    if (_isRendering || _disposed || !ReferenceEquals(_lastReply, capturedReply)) return;
                    if (_selectedPersonaKey == capturedKey) return;
                    _selectedPersonaKey = capturedKey;
                    ScheduleRender();
                };
                pillFlow.AddChild(pBtn);
            }
            vb.AddChild(pillFlow);

            if (activePersona != null)
            {
                int pTopAct = OptInt(activePersona["top_action_idx"]) ?? -1;
                string pTopLbl = ActionDisplayLabel(pTopAct, Field(activePersona, "top_label"));
                double pTopProb = (OptDouble(activePersona["top_prob"]) ?? 0.0) * 100.0;
                bool pShifted = OptBool(activePersona["shifted_from_balanced"]);
                bool pApp = OptBool(activePersona["applicable"]);

                Color pCol = !pApp ? Muted : (pShifted ? Cyan : Good);
                PanelContainer pCard = MakeDynCard(pShifted ? FlipBg : CardAltBg, new Color(pCol, 0.55f), leftAccentW: 2, padH: 6f, padV: 4f, radius: 4);
                VBoxContainer pVb = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
                pVb.AddThemeConstantOverride("separation", 2);
                pCard.AddChild(pVb);

                string headLine = !pApp
                    ? Field(activePersona, "note")
                    : pShifted
                        ? T($"⇄ 视角分歧：改推 {pTopLbl}（{pTopProb:F0}%）", $"⇄ Perspective Shift: prefers {pTopLbl} ({pTopProb:F0}%)")
                        : T($"✓ 与原版均衡一致：{pTopLbl}（{pTopProb:F0}%）", $"✓ Agrees with Balanced: {pTopLbl} ({pTopProb:F0}%)");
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
        }

        _detailInner.AddChild(card);
    }

    /// <summary>Build W2-02 Archetype Evaluation Card (shared by Tab 0 compact summary and Tab 3 interactive wishlist).</summary>
    private PanelContainer? BuildWhiteboxArchetypePanel(JsonObject resp, bool allowPinButtons)
    {
        if (resp["whitebox"] is not JsonObject wb || !OptBool(wb["active"])) return null;
        JsonObject? ae = (wb["archetype_eval"] ?? resp["wishlist"]?["whitebox_archetype"]) as JsonObject;
        if (ae == null || !OptBool(ae["available"])) return null;

        bool undet = OptBool(ae["is_undetermined_starter"]);
        var topArchs = (ae["top_archetypes"] as JsonArray)?.OfType<JsonObject>().Take(2).ToList() ?? new List<JsonObject>();
        var heldEngs = (ae["held_core_engines"] as JsonArray)?.OfType<JsonObject>().Take(4).ToList() ?? new List<JsonObject>();
        var missPcs = (ae["missing_puzzle_pieces"] as JsonArray)?.OfType<JsonObject>().Take(3).ToList() ?? new List<JsonObject>();
        string statusLbl = Field(ae, "status_label");
        string note = Field(ae, "note");
        if (undet && string.IsNullOrWhiteSpace(statusLbl) && string.IsNullOrWhiteSpace(note) && topArchs.Count == 0)
            return null;

        JsonObject capturedReply = resp;
        Color accent = undet ? Mid : Good;
        PanelContainer card = MakeDynCard(CardAltBg, new Color(accent, 0.58f), leftAccentW: 3, padH: 7f, padV: 5f, radius: 5);
        VBoxContainer vb = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
        vb.AddThemeConstantOverride("separation", 4);
        card.AddChild(vb);

        vb.AddChild(MakeSectionHeaderRow(
            T("◈ AI 卡组流派化评估（Slot 3）", "◈ AI Deck Archetype Eval (Slot 3)"),
            accent,
            undet ? T("未定型/过渡期", "Transitional") : T("子空间读出", "Subspace"),
            undet ? Mid : Cyan));

        if (undet || topArchs.Count == 0)
        {
            if (!string.IsNullOrWhiteSpace(statusLbl))
                vb.AddChild(MakeBadge(statusLbl, Mid));
            if (!string.IsNullOrWhiteSpace(note))
                vb.AddChild(MakeDynLabel(note, Muted, MicroFs, bold: false, wrap: true));
            return card;
        }

        foreach (JsonObject ta in topArchs)
        {
            string aLbl = Field(ta, "label");
            double pct = Math.Clamp(OptDouble(ta["completion_pct"]) ?? 0.0, 0.0, 100.0);
            double r2 = OptDouble(ta["wb_val_r2"]) ?? 0.0;
            double auc = OptDouble(ta["wb_val_auroc"]) ?? 0.0;
            Color barCol = pct >= 60.0 ? Good : (pct >= 35.0 ? Gold : Cyan);

            VBoxContainer aBox = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
            aBox.AddThemeConstantOverride("separation", 2);
            HBoxContainer aRow = new HBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
            aRow.AddThemeConstantOverride("separation", 5);
            aRow.AddChild(MakeDynLabel(aLbl, Cream, SubFs, bold: true, wrap: true));
            string qualStr = r2 >= 0.70 ? $" (R²={r2:F2})" : (auc >= 0.90 ? $" (AUC={auc:F2})" : "");
            Label pctLbl = MakeDynLabel($"{pct:F0}%{qualStr}", barCol, MicroFs, bold: true, wrap: false, align: HorizontalAlignment.Right);
            pctLbl.SizeFlagsHorizontal = Control.SizeFlags.ExpandFill;
            aRow.AddChild(pctLbl);
            aBox.AddChild(aRow);
            aBox.AddChild(MakeMeterBar((float)Math.Clamp(pct / 100.0, 0.05, 1.0), barCol, baseHeight: 5f));
            vb.AddChild(aBox);
        }

        if (heldEngs.Count > 0)
        {
            HFlowContainer engFlow = new HFlowContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
            engFlow.AddThemeConstantOverride("h_separation", 4);
            engFlow.AddThemeConstantOverride("v_separation", 3);
            engFlow.AddChild(MakeDynLabel(T("已就位核心：", "Held Core:"), Muted, MicroFs, bold: true, wrap: false));
            foreach (JsonObject he in heldEngs)
            {
                string hk = Field(he, "kind");
                string hnm = Field(he, "display_name");
                if (string.IsNullOrWhiteSpace(hnm)) continue;
                if (hk == "relic")
                {
                    string stag = Field(he, "source_tag");
                    string slbl = Field(he, "source_label");
                    string tagPrefix = !string.IsNullOrWhiteSpace(slbl) ? $"[{slbl}] " : "";
                    engFlow.AddChild(MakeBadge($"◆ {tagPrefix}{hnm}", RelicSourceTagColor(stag)));
                }
                else
                {
                    engFlow.AddChild(MakeBadge($"✓ {hnm}", Good));
                }
            }
            vb.AddChild(engFlow);
        }

        if (missPcs.Count > 0)
        {
            vb.AddChild(MakeDynLabel(T("待补关键拼图（Top-3）：", "Missing Key Pieces (Top-3):"), Muted, MicroFs, bold: true, wrap: false));
            foreach (JsonObject mp in missPcs)
            {
                string mk = Field(mp, "kind");
                string mid = Field(mp, "id");
                string mnm = Field(mp, "display_name");
                double fit = OptDouble(mp["fit_score"]) ?? 0.0;
                if (string.IsNullOrWhiteSpace(mid) || string.IsNullOrWhiteSpace(mnm)) continue;

                HBoxContainer mRow = new HBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
                mRow.AddThemeConstantOverride("separation", 5);
                if (mk == "relic")
                {
                    string stag = Field(mp, "source_tag");
                    string slbl = Field(mp, "source_label");
                    if (string.IsNullOrWhiteSpace(slbl))
                        slbl = PredictionDisplay.RelicSourceTagBadge(stag, false, SpireLens.Decisions.Labels.Chinese);
                    mRow.AddChild(MakeBadge(slbl, RelicSourceTagColor(stag)));
                    mRow.AddChild(MakeDynLabel(mnm, Cream, SubFs, bold: false, wrap: true));
                    mRow.AddChild(MakeDynLabel($"+{fit:0.00}", Gold, MicroFs, bold: true, wrap: false));
                }
                else
                {
                    WishKey key = new WishKey("add_card", mid);
                    bool pinned = _wishPins.Any(p => p.Key == key);
                    bool full = _wishPins.Count >= 3;
                    mRow.AddChild(MakeBadge(T("缺牌", "Need"), MacroPurple));
                    mRow.AddChild(MakeDynLabel(mnm, pinned ? Gold : Cream, SubFs, bold: pinned, wrap: true));
                    mRow.AddChild(MakeDynLabel($"+{fit:0.00}", MacroPurple, MicroFs, bold: true, wrap: false));
                    if (allowPinButtons && _cfg.WishView != 2)
                    {
                        WishItem wItem = new WishItem(key, mnm);
                        Button pinBtn = MakeDynActionButton(
                            pinned ? T("★已关", "★On") : T("☆关注", "+Pin"),
                            pinned ? Gold : Cream,
                            pinned ? Gold : MacroPurple,
                            disabled: !pinned && full);
                        pinBtn.Pressed += () =>
                        {
                            if (_isRendering || _disposed || !ReferenceEquals(_lastReply, capturedReply)) return;
                            if (pinned) _wishPins.RemoveAll(p => p.Key == wItem.Key);
                            else if (_wishPins.Count < 3 && !_wishPins.Any(p => p.Key == wItem.Key)) _wishPins.Add(wItem);
                            ScheduleRender();
                        };
                        mRow.AddChild(pinBtn);
                    }
                }
                vb.AddChild(mRow);
            }
        }

        return card;
    }

    /// <summary>Expanded Tab-0 W2-02 Candidate Relic Bi-Directional Resonance (on SHOP/BUNDLE/EVENT/TREASURE/REWARD) & Archetype Card.</summary>
    private void RenderWhiteboxArchetypeAndRelicCards(JsonObject resp)
    {
        if (resp["whitebox"] is not JsonObject wb || !OptBool(wb["active"])) return;

        // 1) Offered candidate relics bi-directional resonance card on SHOP / BUNDLE / EVENT / TREASURE / REWARD
        if (wb["relic_eval"] is JsonObject re && OptBool(re["available"])
            && re["offered_relics"] is JsonArray offered && offered.Count > 0)
        {
            PanelContainer rCard = MakeDynCard(CardBg, new Color(Gold, 0.66f), leftAccentW: 3, padH: 8f, padV: 6f);
            VBoxContainer rVb = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
            rVb.AddThemeConstantOverride("separation", 5);
            rCard.AddChild(rVb);

            rVb.AddChild(MakeSectionHeaderRow(
                T("◈ 候选遗物双向共振解剖（Slot 3）", "◈ Candidate Relic Resonance (Slot 3)"),
                Gold,
                T("内禀+卡组共振", "Intrinsic+Deck"),
                Cyan));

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
                PanelContainer itemCard = MakeDynCard(CardAltBg, new Color(sCol, 0.50f), leftAccentW: 2, padH: 6f, padV: 4f, radius: 4);
                VBoxContainer ivb = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
                ivb.AddThemeConstantOverride("separation", 2);
                itemCard.AddChild(ivb);

                HFlowContainer hdr = new HFlowContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
                hdr.AddThemeConstantOverride("h_separation", 5);
                hdr.AddThemeConstantOverride("v_separation", 2);
                hdr.AddChild(MakeBadge(slbl, sCol));
                if (!string.IsNullOrWhiteSpace(elbl))
                    hdr.AddChild(MakeBadge(elbl, isInst ? Mid : Cyan));
                string titleTxt = price > 0 ? $"{rnm} ({price}G)" : rnm;
                hdr.AddChild(MakeDynLabel(titleTxt, Cream, SubFs, bold: true, wrap: true));
                ivb.AddChild(hdr);

                var metricParts = new List<string>();
                if (Math.Abs(idPrem) >= 0.01 || OptBool(re["causal_matrix_mounted"]))
                    metricParts.Add(T($"底模内禀溢价 {idPrem:+0.00;-0.00;0.00}", $"Intrinsic {idPrem:+0.00;-0.00;0.00}"));
                if (isInst)
                {
                    if (Math.Abs(instGain) >= 0.005)
                        metricParts.Add(T($"拾取即刻净收益 {instGain:+0.00;-0.00;0.00}", $"Pickup Net {instGain:+0.00;-0.00;0.00}"));
                }
                else
                {
                    metricParts.Add(T($"已持牌共振 {resLift:+0.00;-0.00;0.00}", $"Deck Resonance {resLift:+0.00;-0.00;0.00}"));
                }
                if (metricParts.Count > 0)
                    ivb.AddChild(MakeDynLabel(string.Join("  ·  ", metricParts), resLift >= 0.25 ? Good : Gold, MicroFs, bold: true, wrap: true));
                if (!string.IsNullOrWhiteSpace(resSum))
                    ivb.AddChild(MakeDynLabel(resSum, Muted, MicroFs, bold: false, wrap: true));

                rVb.AddChild(itemCard);
            }
            _detailInner.AddChild(rCard);
        }

        // 2) Compact Archetype evaluation card on non-combat macro screens
        string screen = LastScreenKind ?? "";
        if (screen != "COMBAT" && BuildWhiteboxArchetypePanel(resp, allowPinButtons: false) is PanelContainer archPanel)
        {
            _detailInner.AddChild(archPanel);
        }
    }
}
