using System;
using System.Collections.Generic;
using System.Text.Json.Nodes;
using Godot;

namespace SpireLens.Ui;

public sealed partial class LensHud
{
    private static readonly string[] Radar5dDimOrder = { "frontload", "aoe", "scaling", "defense", "engine" };

    private string? _radar5dTargetId;
    private string? _radar5dGameId;

    private static Color CharacterAccentColor(string ch) => (ch ?? "").ToUpperInvariant() switch
    {
        "IRONCLAD" => new Color(0.78f, 0.46f, 0.36f),    // Muted Crimson-Ochre
        "SILENT" => new Color(0.45f, 0.66f, 0.50f),      // Muted Sage
        "DEFECT" => new Color(0.49f, 0.62f, 0.72f),      // Slate Blue
        "NECROBINDER" => new Color(0.64f, 0.56f, 0.72f), // Muted Slate-Violet
        "REGENT" => new Color(0.80f, 0.66f, 0.42f),      // Antique Gold
        "FOOL" => new Color(0.78f, 0.54f, 0.58f),        // Dusty Rose
        _ => Gold,
    };

    private static string CharacterDisplayName(string ch) => (ch ?? "").ToUpperInvariant() switch
    {
        "IRONCLAD" => T("铁甲战士", "Ironclad"),
        "SILENT" => T("静默猎手", "Silent"),
        "DEFECT" => T("故障机器人", "Defect"),
        "NECROBINDER" => T("亡灵契约师", "Necrobinder"),
        "REGENT" => T("储君", "Regent"),
        "FOOL" => T("愚者", "Fool"),
        _ => string.IsNullOrEmpty(ch) ? "—" : ch,
    };

    private static string DefaultDimLabel(string dim, bool shortForm) => (dim, shortForm) switch
    {
        ("frontload", true) => T("爆发", "Burst"),
        ("frontload", false) => T("短线爆发", "Frontload"),
        ("aoe", _) => "AOE",
        ("scaling", true) => T("成长", "Scale"),
        ("scaling", false) => T("长线成长", "Scaling"),
        ("defense", true) => T("防御", "Def"),
        ("defense", false) => T("防御", "Defense"),
        ("engine", true) => T("运转", "Eng"),
        ("engine", false) => T("运转", "Engine"),
        _ => dim,
    };

    private string? ResolveRadar5dTargetId(JsonObject resp, JsonObject d5d)
    {
        string? curGame = resp["game"]?.ToJsonString();
        if (!string.Equals(curGame, _radar5dGameId, StringComparison.Ordinal))
        {
            _radar5dGameId = curGame;
            _radar5dTargetId = null;
        }
        var targets = d5d["targets"] as JsonObject;
        if (targets == null || targets.Count == 0) return null;

        if (!string.IsNullOrEmpty(_radar5dTargetId) && targets[_radar5dTargetId] is JsonObject)
            return _radar5dTargetId;

        string defId = Field(d5d, "default_target_id");
        if (!string.IsNullOrEmpty(defId) && targets[defId] is JsonObject)
            return defId;

        string eliteId = Field(d5d, "top_elite_id");
        if (!string.IsNullOrEmpty(eliteId) && targets[eliteId] is JsonObject)
            return eliteId;

        if (d5d["target_order"] is JsonArray ord && ord.Count > 0 && ord[0]?.GetValue<string>() is { Length: > 0 } firstId && targets[firstId] is JsonObject)
            return firstId;

        foreach (var kv in targets)
            if (kv.Value is JsonObject) return kv.Key;
        return null;
    }

    private void SelectRadar5dTarget(string? encounterId)
    {
        if (string.IsNullOrEmpty(encounterId)) return;
        if (string.Equals(_radar5dTargetId, encounterId, StringComparison.Ordinal)) return;
        _radar5dTargetId = encounterId;
        if (_lastReply != null && !_isIdle) ScheduleRender();
    }

    private (JsonObject? Cf, JsonObject? After5d) ResolveRadar5dPreview(JsonObject resp, JsonObject? preview)
    {
        if (preview != null && preview["deck_radar_5d_after"] is JsonObject p5)
            return (preview, p5);

        int? actIdx = _choicePin ?? _hudHoverAction ?? _hoveredRewardAction;
        if (actIdx.HasValue && resp["rationale"]?["counterfactuals"] is JsonArray cfs)
        {
            foreach (JsonNode? n in cfs)
            {
                if (n is JsonObject cf && OptInt(cf["action_idx"]) == actIdx.Value && cf["deck_radar_5d_after"] is JsonObject a5)
                    return (cf, a5);
            }
        }
        return (null, null);
    }

    private static int[] Extract5dVector(JsonObject? obj)
    {
        int[] v = new int[5];
        if (obj == null) return v;
        for (int i = 0; i < 5; i++)
            v[i] = Math.Clamp(OptInt(obj[Radar5dDimOrder[i]]) ?? 0, 0, 100);
        return v;
    }

    private static string[] Extract5dLabels(JsonObject d5d, bool shortForm)
    {
        var map = d5d[shortForm ? "short_labels" : "labels"] as JsonObject;
        string[] outArr = new string[5];
        for (int i = 0; i < 5; i++)
        {
            string k = Radar5dDimOrder[i];
            string s = Field(map, k);
            outArr[i] = string.IsNullOrEmpty(s) ? DefaultDimLabel(k, shortForm) : s;
        }
        return outArr;
    }

    /// <summary>
    /// Progress bar with a crisp red threshold tick marker and optional cyan hover-preview delta bar.
    /// </summary>
    private Panel MakeThresholdMeterBar(
        int score,
        int threshold,
        int? previewScore,
        Color fillColor,
        float baseHeight = 7f)
    {
        Panel track = new Panel
        {
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
            SizeFlagsVertical = Control.SizeFlags.ShrinkCenter,
            CustomMinimumSize = new Vector2(36f * _scale, baseHeight * _scale),
            ClipContents = true,
            MouseFilter = Control.MouseFilterEnum.Ignore,
        };
        StyleBoxFlat tb = new StyleBoxFlat { BgColor = TrackBg };
        tb.SetCornerRadiusAll((int)Math.Max(2f, baseHeight * 0.45f * _scale));
        track.AddThemeStyleboxOverride("panel", tb);

        float curFrac = Math.Clamp(score / 100f, 0.0f, 1.0f);
        if (previewScore.HasValue && previewScore.Value > score)
        {
            // Cyan projected gain extension behind/beside current bar
            float nextFrac = Math.Clamp(previewScore.Value / 100f, 0.0f, 1.0f);
            track.AddChild(new ColorRect
            {
                Color = new Color(Cyan, 0.85f),
                AnchorLeft = 0f,
                AnchorTop = 0f,
                AnchorBottom = 1f,
                AnchorRight = nextFrac,
                MouseFilter = Control.MouseFilterEnum.Ignore,
            });
        }

        // Base deck score bar
        track.AddChild(new ColorRect
        {
            Color = fillColor,
            AnchorLeft = 0f,
            AnchorTop = 0f,
            AnchorBottom = 1f,
            AnchorRight = (previewScore.HasValue && previewScore.Value < score)
                ? Math.Clamp(previewScore.Value / 100f, 0.0f, 1.0f)
                : curFrac,
            MouseFilter = Control.MouseFilterEnum.Ignore,
        });

        // Red lost-segment preview when hovering a detrimental card (e.g. Curse / heavy dilution)
        if (previewScore.HasValue && previewScore.Value < score)
        {
            float lowFrac = Math.Clamp(previewScore.Value / 100f, 0.0f, 1.0f);
            track.AddChild(new ColorRect
            {
                Color = new Color(Bad, 0.55f),
                AnchorLeft = lowFrac,
                AnchorTop = 0f,
                AnchorBottom = 1f,
                AnchorRight = curFrac,
                MouseFilter = Control.MouseFilterEnum.Ignore,
            });
        }

        // Crisp red vertical monster threshold marker tick
        if (threshold > 0)
        {
            float tf = Math.Clamp(threshold / 100f, 0.02f, 0.98f);
            track.AddChild(new ColorRect
            {
                Color = new Color(Bad, 0.96f),
                AnchorLeft = tf,
                AnchorRight = tf,
                AnchorTop = 0f,
                AnchorBottom = 1f,
                OffsetLeft = -1f * _scale,
                OffsetRight = 1.2f * _scale,
                MouseFilter = Control.MouseFilterEnum.Ignore,
            });
        }
        return track;
    }

    // =========================================================================
    // COMPACT 444px CARD (Default HUD Mode right above the dual threat cards)
    // =========================================================================
    private void RenderDeckRadar5dCompactCard(JsonObject resp, JsonObject? preview)
    {
        ClearChildren(_deckRadarHost);
        _deckRadarHost.Visible = false;

        if (LastScreenKind == "COMBAT") return;
        if (_expanded && _activeTab == TabDeckWish) return;
        if (resp["deck_radar_5d"] is not JsonObject d5d) return;

        string ch = Field(d5d, "character");
        Color charCol = CharacterAccentColor(ch);
        int[] deckScores = Extract5dVector(d5d["scores"] as JsonObject);
        string[] shortLabels = Extract5dLabels(d5d, shortForm: true);
        string[] fullLabels = Extract5dLabels(d5d, shortForm: false);

        string? targetId = ResolveRadar5dTargetId(resp, d5d);
        JsonObject? targetObj = (!string.IsNullOrEmpty(targetId) && d5d["targets"] is JsonObject tgts)
            ? tgts[targetId] as JsonObject
            : null;
        int[]? thrScores = targetObj != null ? Extract5dVector(targetObj["thresholds"] as JsonObject) : null;

        var (cfPrev, after5d) = ResolveRadar5dPreview(resp, preview);
        int[]? prevScores = after5d != null ? Extract5dVector(after5d["scores"] as JsonObject) : null;
        var prevDiag = after5d?["diagnostics"] as JsonObject;

        _deckRadarHost.Visible = true;
        Color cardBorder = after5d != null ? new Color(Cyan, 0.58f) : SubtleBorder;
        PanelContainer card = MakeDynCard(CardBg, cardBorder, leftAccentW: after5d != null ? 2 : 1, padH: 7f, padV: 5f);
        card.MouseFilter = Control.MouseFilterEnum.Pass;
        card.TooltipText = T(
            "点击展开「战力表·心愿」查看完整评分与全部怪物参考线；点击下方精英/Boss卡可切换对比目标。",
            "Click to expand full Power Chart & target switcher; click Elite/Boss cards below to switch comparison target.");
        card.GuiInput += ev =>
        {
            if (_isRendering || _disposed) return;
            if (ev is InputEventMouseButton mb && mb.Pressed && mb.ButtonIndex == MouseButton.Left)
                OpenExpandedTab(TabDeckWish);
        };

        VBoxContainer vb = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
        vb.AddThemeConstantOverride("separation", 4);
        card.AddChild(vb);

        // 1. Header row: Title vs Target + Character or Hover Preview badge
        HBoxContainer hdr = new HBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
        hdr.AddThemeConstantOverride("separation", 5);
        vb.AddChild(hdr);

        string targetName = targetObj != null ? CompactEncounterName(Field(targetObj, "display_name")) : "";
        string targetRole = targetObj != null ? Field(targetObj, "role") : "";
        string roleTag = targetRole == "boss" ? "Boss"
            : targetRole == "elite" ? T("精英", "Elite")
            : targetRole == "act3_boss" ? T("三幕王", "A3")
            : "";

        string hdrTitle = string.IsNullOrEmpty(targetName)
            ? T("战力表", "Power Chart")
            : T($"战力表 · 对阵 {targetName}", $"Power vs {targetName}");
        hdr.AddChild(MakeDynLabel(hdrTitle, Gold, SubFs, bold: true, wrap: true));

        if (!string.IsNullOrEmpty(roleTag))
            hdr.AddChild(MakeBadge(roleTag, targetRole == "elite" ? WarnOrange : Gold));

        if (after5d != null && cfPrev != null)
        {
            string pLbl = Field(cfPrev, "display_name");
            if (string.IsNullOrEmpty(pLbl)) pLbl = Field(cfPrev, "label");
            if (pLbl.Length > 10) pLbl = pLbl.Substring(0, 10) + "…";
            hdr.AddChild(MakeBadge(T($"预览·{pLbl}", $"Prev·{pLbl}"), Cyan));
        }
        else
        {
            hdr.AddChild(MakeBadge(CharacterDisplayName(ch), Muted));
        }

        // 2. Main 2-column row: Left Mini Pentagon + Right 5D Bars
        HBoxContainer mid = new HBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
        mid.AddThemeConstantOverride("separation", 6);
        vb.AddChild(mid);

        Control pentagon = RadarPentagonBuilder.Build(new RadarPentagonBuilder.Spec
        {
            Width = 158f,
            Height = 142f,
            Scale = _scale,
            DeckScores = deckScores,
            TargetThresholds = thrScores,
            PreviewScores = prevScores,
            Labels = shortLabels,
            DeckAccent = Gold,
            Compact = true,
        });
        mid.AddChild(pentagon);

        VBoxContainer barsCol = new VBoxContainer
        {
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
            SizeFlagsVertical = Control.SizeFlags.ShrinkCenter,
        };
        barsCol.AddThemeConstantOverride("separation", 5);
        mid.AddChild(barsCol);

        for (int i = 0; i < 5; i++)
        {
            int sv = deckScores[i];
            int rv = thrScores != null ? thrScores[i] : 0;
            int? pv = prevScores != null ? prevScores[i] : null;
            int gap = rv > 0 ? Math.Max(0, rv - sv) : 0;

            Color barCol = rv > 0
                ? (gap > 8 ? Bad : (gap > 4 ? Mid : Good))
                : Score5dColor(sv);

            HBoxContainer row = new HBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
            row.AddThemeConstantOverride("separation", 4);

            Label nm = MakeDynLabel(shortLabels[i], Cream, MicroFs, bold: true, wrap: false);
            nm.CustomMinimumSize = new Vector2(30f * _scale, 0f);
            row.AddChild(nm);

            row.AddChild(MakeThresholdMeterBar(sv, rv, pv, barCol, baseHeight: 7f));

            string valTxt;
            Color valCol;
            if (pv.HasValue && pv.Value != sv)
            {
                int delta = pv.Value - sv;
                valTxt = $"{pv.Value}({delta:+0;-0})";
                valCol = delta > 0 ? Cyan : Bad;
            }
            else if (rv > 0)
            {
                valTxt = $"{sv}/{rv}";
                valCol = gap > 8 ? Bad : (gap > 4 ? Mid : Good);
            }
            else
            {
                valTxt = $"{sv}";
                valCol = barCol;
            }

            Label vl = MakeDynLabel(valTxt, valCol, MicroFs, bold: true, wrap: false, align: HorizontalAlignment.Right);
            vl.CustomMinimumSize = new Vector2((pv.HasValue ? 56f : 40f) * _scale, 0f);
            row.AddChild(vl);

            barsCol.AddChild(row);
        }

        // 3. Compact 1-line 首抽 consistency strip (exact hypergeometric Turn-1 metrics)
        if (d5d["diagnostics"] is JsonObject diag)
        {
            double t1b = (OptDouble(diag["p_t1_block"]) ?? 0.0) * 100.0;
            double t1br = (OptDouble(diag["p_t1_brick2"]) ?? 0.0) * 100.0;
            double junk = OptDouble(diag["junk_pct"]) ?? 0.0;

            double? pt1b = prevDiag != null && OptDouble(prevDiag["p_t1_block"]) is double nb ? nb * 100.0 : null;
            double? pt1br = prevDiag != null && OptDouble(prevDiag["p_t1_brick2"]) is double nbr ? nbr * 100.0 : null;

            PanelContainer strip = MakeDynCard(TileBg, SubtleBorder, leftAccentW: 1, padH: 6f, padV: 3f, radius: 4);
            HFlowContainer flow = new HFlowContainer
            {
                SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
                MouseFilter = Control.MouseFilterEnum.Ignore,
            };
            flow.AddThemeConstantOverride("h_separation", 8);
            flow.AddThemeConstantOverride("v_separation", 2);
            strip.AddChild(flow);

            string blkStr = (pt1b.HasValue && Math.Abs(pt1b.Value - t1b) >= 1.0)
                ? T($"首抽见防 {t1b:F0}%→{pt1b.Value:F0}%", $"T1 Blk {t1b:F0}%→{pt1b.Value:F0}%")
                : T($"首抽见防 {t1b:F0}%", $"T1 Blk {t1b:F0}%");
            Color blkCol = (pt1b.HasValue && Math.Abs(pt1b.Value - t1b) >= 1.0)
                ? (pt1b.Value > t1b ? Cyan : WarnOrange)
                : (t1b >= 72 ? Good : (t1b >= 60 ? Mid : Bad));
            flow.AddChild(MakeDynLabel(blkStr, blkCol, MicroFs, bold: true, wrap: false));

            string brkStr = (pt1br.HasValue && Math.Abs(pt1br.Value - t1br) >= 1.0)
                ? T($"首抽卡手 {t1br:F0}%→{pt1br.Value:F0}%", $"T1 Brick {t1br:F0}%→{pt1br.Value:F0}%")
                : T($"首抽卡手 {t1br:F0}%", $"T1 Brick {t1br:F0}%");
            Color brkCol = (pt1br.HasValue && Math.Abs(pt1br.Value - t1br) >= 1.0)
                ? (pt1br.Value < t1br ? Cyan : Bad)
                : (t1br < 18 ? Good : (t1br < 28 ? Mid : Bad));
            flow.AddChild(MakeDynLabel(brkStr, brkCol, MicroFs, bold: true, wrap: false));

            flow.AddChild(MakeDynLabel(
                T($"废牌 {junk:F0}%", $"Junk {junk:F0}%"),
                junk <= 28 ? Muted : (junk <= 42 ? Mid : WarnOrange),
                MicroFs, bold: false, wrap: false));

            vb.AddChild(strip);
        }

        // 4. Concise 1-line verdict / hover-delta / RadarNet override footer
        if (after5d != null && prevScores != null)
        {
            var changes = new List<string>(5);
            for (int i = 0; i < 5; i++)
            {
                int d = prevScores[i] - deckScores[i];
                if (d != 0) changes.Add($"{shortLabels[i]} {d:+0;-0}");
            }
            string dTxt = changes.Count > 0
                ? string.Join(" · ", changes)
                : T("战力表无变化", "No Power Chart change");
            if (cfPrev != null && OptDouble(cfPrev["delta_weighted_risk"]) is double dr && Math.Abs(dr) >= 0.3)
                dTxt += T($"  |  本幕战损 {dr:+0.0;-0.0}", $"  |  ΔLoss {dr:+0.0;-0.0}");
            vb.AddChild(MakeDynLabel(dTxt, Cyan, MicroFs, bold: true, wrap: true));
        }
        else if (targetObj != null)
        {
            string ovNote = Field(targetObj, "override_note");
            if (!string.IsNullOrWhiteSpace(ovNote))
            {
                bool isWarn = ovNote.Contains("警示") || ovNote.Contains("风险高") || ovNote.Contains("high risk") || ovNote.Contains("flags");
                vb.AddChild(MakeDynLabel(ovNote, isWarn ? WarnOrange : Cyan, MicroFs, bold: false, wrap: true));
            }
            else if (thrScores != null)
            {
                var gaps = new List<(int gap, string name)>(5);
                for (int i = 0; i < 5; i++)
                {
                    int g = thrScores[i] - deckScores[i];
                    if (g > 4) gaps.Add((g, fullLabels[i]));
                }
                gaps.Sort((a, b) => b.gap.CompareTo(a.gap));
                if (gaps.Count > 0)
                {
                    var topGaps = new List<string>(3);
                    for (int k = 0; k < Math.Min(3, gaps.Count); k++)
                        topGaps.Add($"{gaps[k].name} -{gaps[k].gap}");
                    vb.AddChild(MakeDynLabel(
                        T($"主要缺口：{string.Join(" · ", topGaps)}（点下方精英/Boss切换对比）",
                          $"Key gaps: {string.Join(" · ", topGaps)} (click Elite/Boss below to switch)"),
                        gaps[0].gap >= 12 ? Bad : Mid, MicroFs, bold: false, wrap: true));
                }
                else
                {
                    vb.AddChild(MakeDynLabel(
                        T($"战力表各项已达 {targetName} 参考线", $"All metrics meet {targetName} targets"),
                        Good, MicroFs, bold: false, wrap: true));
                }
            }
        }

        _deckRadarHost.AddChild(card);
    }

    // =========================================================================
    // EXPANDED TAB 4 CARD (Full-Size Pentagon + Switcher + 5-Tile 首抽 + Formulas)
    // =========================================================================
    private bool RenderDeckRadar5dExpandedCard(JsonObject resp, JsonObject? preview)
    {
        if (resp["deck_radar_5d"] is not JsonObject d5d) return false;

        string ch = Field(d5d, "character");
        Color charCol = CharacterAccentColor(ch);
        int[] deckScores = Extract5dVector(d5d["scores"] as JsonObject);
        string[] fullLabels = Extract5dLabels(d5d, shortForm: false);

        string? targetId = ResolveRadar5dTargetId(resp, d5d);
        var targets = d5d["targets"] as JsonObject;
        JsonObject? targetObj = (!string.IsNullOrEmpty(targetId) && targets != null)
            ? targets[targetId] as JsonObject
            : null;
        int[]? thrScores = targetObj != null ? Extract5dVector(targetObj["thresholds"] as JsonObject) : null;

        var (cfPrev, after5d) = ResolveRadar5dPreview(resp, preview);
        int[]? prevScores = after5d != null ? Extract5dVector(after5d["scores"] as JsonObject) : null;

        PanelContainer card = MakeDynCard(CardBg, SubtleBorder, leftAccentW: 1, padH: 8f, padV: 6f);
        VBoxContainer vb = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
        vb.AddThemeConstantOverride("separation", 6);
        card.AddChild(vb);

        vb.AddChild(MakeSectionHeaderRow(
            T("战力表 · 怪物参考线对比", "Power Chart · Target Comparison"),
            Gold,
            CharacterDisplayName(ch),
            Muted));

        // 1. Target Encounter Switcher Pills
        if (targets != null && d5d["target_order"] is JsonArray order && order.Count > 0)
        {
            HFlowContainer pills = new HFlowContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
            pills.AddThemeConstantOverride("h_separation", 4);
            pills.AddThemeConstantOverride("v_separation", 4);
            foreach (JsonNode? idNode in order)
            {
                string eid = idNode?.GetValue<string>() ?? "";
                if (string.IsNullOrEmpty(eid) || targets[eid] is not JsonObject tRow) continue;
                bool active = string.Equals(eid, targetId, StringComparison.Ordinal);
                string role = Field(tRow, "role");
                string prefix = role == "boss" ? T("[Boss] ", "[Boss] ") : role == "act3_boss" ? T("[三幕] ", "[A3] ") : "";
                string label = prefix + CompactEncounterName(Field(tRow, "display_name"));
                Color col = active ? Gold : (role == "elite" ? WarnOrange : Muted);
                Button btn = MakeDynActionButton(label, active ? Gold : col, active ? Gold : GoldDim);
                if (active)
                {
                    StyleBoxFlat actBox = new StyleBoxFlat { BgColor = new Color(Gold, 0.20f), BorderColor = Gold };
                    actBox.SetBorderWidthAll(1);
                    actBox.SetCornerRadiusAll((int)(4 * _scale));
                    actBox.ContentMarginLeft = actBox.ContentMarginRight = 6f * _scale;
                    actBox.ContentMarginTop = actBox.ContentMarginBottom = 2f * _scale;
                    btn.AddThemeStyleboxOverride("normal", actBox);
                    btn.AddThemeStyleboxOverride("hover", actBox);
                    btn.AddThemeColorOverride("font_hover_color", Cream);
                }
                string capturedId = eid;
                btn.Pressed += () =>
                {
                    if (_isRendering || _disposed) return;
                    SelectRadar5dTarget(capturedId);
                };
                pills.AddChild(btn);
            }
            vb.AddChild(pills);
        }

        // 2. Full-Size Centered Pentagon + Legend
        Control bigPentagon = RadarPentagonBuilder.Build(new RadarPentagonBuilder.Spec
        {
            Width = 286f,
            Height = 236f,
            Scale = _scale,
            DeckScores = deckScores,
            TargetThresholds = thrScores,
            PreviewScores = prevScores,
            Labels = fullLabels,
            DeckAccent = Gold,
            Compact = false,
        });
        vb.AddChild(bigPentagon);

        HFlowContainer legend = new HFlowContainer
        {
            SizeFlagsHorizontal = Control.SizeFlags.ExpandFill,
            Alignment = FlowContainer.AlignmentMode.Center,
            MouseFilter = Control.MouseFilterEnum.Ignore,
        };
        legend.AddThemeConstantOverride("h_separation", 10);
        legend.AddChild(MakeDynLabel(T("实线：当前卡组", "Solid: Deck"), Gold, MicroFs, bold: true, wrap: false));
        if (targetObj != null)
            legend.AddChild(MakeDynLabel(
                T($"红虚线：{CompactEncounterName(Field(targetObj, "display_name"))} 参考线",
                  $"Red dash: {CompactEncounterName(Field(targetObj, "display_name"))}"),
                Bad, MicroFs, bold: true, wrap: false));
        if (after5d != null)
            legend.AddChild(MakeDynLabel(T("蓝虚线：悬停预览", "Blue dash: Hover Preview"), Cyan, MicroFs, bold: true, wrap: false));
        vb.AddChild(legend);

        // 3. 5-Tile 首抽 Consistency Strip
        if (d5d["diagnostics"] is JsonObject diag)
        {
            int dSz = OptInt(diag["deck_size"]) ?? 0;
            double cyc = OptDouble(diag["eff_cycle_turns"]) ?? 0.0;
            double avgE = OptDouble(diag["avg_cost_eff"]) ?? 0.0;
            double t1b = (OptDouble(diag["p_t1_block"]) ?? 0.0) * 100.0;
            double t1br = (OptDouble(diag["p_t1_brick2"]) ?? 0.0) * 100.0;
            double junk = OptDouble(diag["junk_pct"]) ?? 0.0;

            HBoxContainer kpis = new HBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
            kpis.AddThemeConstantOverride("separation", 4);
            kpis.AddChild(MakeKpiTile(T("牌库/轮转", "Deck/Cyc"), $"{dSz}张", Cream, T($"{cyc:F1}回合", $"{cyc:F1}t")));
            kpis.AddChild(MakeKpiTile(T("有效均费", "Eff Cost"), $"{avgE:F2}", avgE >= 1.45 ? WarnOrange : Cream));
            kpis.AddChild(MakeKpiTile(T("首抽见防", "T1 Blk"), $"{t1b:F0}%", t1b >= 72 ? Good : (t1b >= 60 ? Mid : Bad)));
            kpis.AddChild(MakeKpiTile(T("首抽卡手", "T1 Brick"), $"{t1br:F0}%", t1br < 18 ? Good : (t1br < 28 ? Mid : Bad)));
            kpis.AddChild(MakeKpiTile(T("废牌占比", "Junk"), $"{junk:F0}%", junk <= 28 ? Good : (junk <= 42 ? Mid : WarnOrange)));
            vb.AddChild(kpis);
        }

        // 4. Target Encounter Verdict + RadarNet Override Note
        if (targetObj != null)
        {
            string tName = CompactEncounterName(Field(targetObj, "display_name"));
            double? pd = OptDouble(targetObj["p_death"]);
            double? ml = OptDouble(targetObj["surv_mean_hp"]);
            string ovNote = Field(targetObj, "override_note");
            int maxGap = OptInt(targetObj["max_gap"]) ?? 0;

            Color boxCol = !string.IsNullOrEmpty(ovNote)
                ? (ovNote.Contains("警示") || ovNote.Contains("风险高") || ovNote.Contains("high risk") || ovNote.Contains("flags") ? WarnOrange : Cyan)
                : (maxGap <= 4 ? Good : (maxGap <= 10 ? Mid : Bad));

            PanelContainer vBox = MakeDynCard(TileBg, new Color(boxCol, 0.45f), leftAccentW: 2, padH: 7f, padV: 5f, radius: 5);
            VBoxContainer vIn = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
            vIn.AddThemeConstantOverride("separation", 3);
            vBox.AddChild(vIn);

            string head = pd.HasValue && ml.HasValue
                ? T($"对阵 {tName} · 预计致死 {PctText(pd.Value)} / 均掉 -{ml.Value:F0} 血",
                    $"vs {tName} · Est. {PctText(pd.Value)} lethal / -{ml.Value:F0} HP")
                : T($"对阵 {tName} · 最大缺口 {maxGap}", $"vs {tName} · Max gap {maxGap}");
            vIn.AddChild(MakeDynLabel(head, Cream, SubFs, bold: true, wrap: true));

            if (!string.IsNullOrEmpty(ovNote))
                vIn.AddChild(MakeDynLabel(ovNote, boxCol, MicroFs, bold: false, wrap: true));
            vb.AddChild(vBox);
        }

        // 5. Transparent 5-Row Formula Breakdown
        var reasons = d5d["reasons"] as JsonObject;
        for (int i = 0; i < 5; i++)
        {
            string dim = Radar5dDimOrder[i];
            int sv = deckScores[i];
            int rv = thrScores != null ? thrScores[i] : 0;
            int? pv = prevScores != null ? prevScores[i] : null;
            int gap = rv > 0 ? Math.Max(0, rv - sv) : 0;
            Color col = rv > 0 ? (gap > 8 ? Bad : (gap > 4 ? Mid : Good)) : Score5dColor(sv);

            VBoxContainer dimBox = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
            dimBox.AddThemeConstantOverride("separation", 2);

            HBoxContainer rTop = new HBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
            rTop.AddThemeConstantOverride("separation", 5);
            Label nm = MakeDynLabel(fullLabels[i], Cream, SubFs, bold: true, wrap: false);
            nm.CustomMinimumSize = new Vector2(68f * _scale, 0f);
            rTop.AddChild(nm);
            rTop.AddChild(MakeThresholdMeterBar(sv, rv, pv, col, baseHeight: 8f));

            string statTxt = (pv.HasValue && pv.Value != sv)
                ? $"{sv}→{pv.Value} ({pv.Value - sv:+0;-0})"
                : (rv > 0 ? $"{sv}/{rv}" : $"{sv}");
            Color statCol = (pv.HasValue && pv.Value != sv) ? (pv.Value > sv ? Cyan : Bad) : col;
            Label vl = MakeDynLabel(statTxt, statCol, SubFs, bold: true, wrap: false, align: HorizontalAlignment.Right);
            vl.CustomMinimumSize = new Vector2((pv.HasValue ? 86f : 50f) * _scale, 0f);
            rTop.AddChild(vl);
            dimBox.AddChild(rTop);

            string rsn = Field(reasons, dim);
            if (!string.IsNullOrWhiteSpace(rsn))
                dimBox.AddChild(MakeDynLabel(rsn, Muted, MicroFs, bold: false, wrap: true));

            vb.AddChild(dimBox);
        }

        _detailInner.AddChild(card);
        return true;
    }

    // =========================================================================
    // MINIMAL 268px MICRO LINE (Appended on non-combat screens)
    // =========================================================================
    private void AppendMinimalDeckRadar5dIfAny(VBoxContainer vb, JsonObject resp)
    {
        if (LastScreenKind == "COMBAT") return;
        if (resp["deck_radar_5d"] is not JsonObject d5d) return;

        int[] deckScores = Extract5dVector(d5d["scores"] as JsonObject);
        string[] shortLabels = Extract5dLabels(d5d, shortForm: true);
        string? targetId = ResolveRadar5dTargetId(resp, d5d);
        JsonObject? targetObj = (!string.IsNullOrEmpty(targetId) && d5d["targets"] is JsonObject tgts)
            ? tgts[targetId] as JsonObject
            : null;
        int[]? thrScores = targetObj != null ? Extract5dVector(targetObj["thresholds"] as JsonObject) : null;

        int worstIdx = -1;
        int worstGap = 0;
        if (thrScores != null)
        {
            for (int i = 0; i < 5; i++)
            {
                int g = thrScores[i] - deckScores[i];
                if (g > worstGap) { worstGap = g; worstIdx = i; }
            }
        }

        double t1b = (OptDouble(d5d["diagnostics"]?["p_t1_block"]) ?? 0.0) * 100.0;
        HFlowContainer row = MakeMinimalFlowRow();
        if (worstIdx >= 0 && worstGap > 4)
        {
            row.AddChild(MakeBadge(T($"战力缺 {shortLabels[worstIdx]}-{worstGap}", $"Gap {shortLabels[worstIdx]}-{worstGap}"), worstGap >= 12 ? Bad : Mid));
        }
        else if (thrScores != null)
        {
            row.AddChild(MakeBadge(T("战力达标", "Power OK"), Good));
        }
        row.AddChild(MakeDynLabel(
            T($"首抽见防 {t1b:F0}%", $"T1 Blk {t1b:F0}%"),
            t1b >= 72 ? Good : (t1b >= 60 ? Mid : Bad),
            MicroFs, bold: false, wrap: false));
        vb.AddChild(row);
    }
}
