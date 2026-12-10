using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json.Nodes;
using Godot;

namespace SpireLens.Ui;

public sealed partial class LensHud
{
    private readonly record struct WishKey(string Kind, string Card, int Level = 0, string Enchant = "");
    private readonly record struct WishItem(WishKey Key, string Name);
    private readonly List<WishItem> _wishPins = new(3);
    private Button _wishHit = null!;
    private string? _wishGame;

    private void BuildWishHitBanner()
    {
        _wishHit = MakeHeaderButton("", "", Gold);
        _wishHit.Alignment = HorizontalAlignment.Left;
        _wishHit.AutowrapMode = TextServer.AutowrapMode.WordSmart;
        _wishHit.ClipText = false;
        _wishHit.SizeFlagsHorizontal = Control.SizeFlags.ExpandFill;
        _wishHit.Pressed += () => OpenExpandedTab(TabDeckWish);
        _stripWrap.AddChild(_wishHit);
        ClearWishesView();
    }

    private void ClearWishesView()
    {
        if (GodotObject.IsInstanceValid(_wishHit)) _wishHit.Visible = false;
    }

    public void ResetWishlistRun()
    {
        _wishPins.Clear();
        _wishGame = null;
        ClearWishesView();
    }

    public void ToggleWishes()
    {
        if (_cfg.WishView == 2 || _lastReply is not JsonObject reply || reply["ok"]?.GetValue<bool>() != true) return;
        OpenExpandedTab(TabDeckWish);
    }

    private static IEnumerable<JsonObject> WishRows(JsonNode? node) =>
        node is JsonArray rows ? rows.OfType<JsonObject>() : Enumerable.Empty<JsonObject>();

    private static WishKey WishIdentity(JsonObject r, string kind)
    {
        string id = Field(r, "card_id");
        if (string.IsNullOrEmpty(id)) id = Field(r, "item_id");
        return kind == "add_card" ? new(kind, id) : new(kind, id,
            OptInt(r["from_upgrade"] ?? r["upgrade"]) ?? 0, Field(r, "enchantment"));
    }

    private static string WishLabel(string kind) => kind switch
    {
        "upgrade_card" => T("升", "Up"),
        "remove_card" => T("删", "Cut"),
        _ => T("找", "Find")
    };

    private static Color WishKindColor(string kind) => kind switch
    {
        "upgrade_card" => Cyan,
        "remove_card" => WarnOrange,
        _ => Good,
    };

    private static IEnumerable<(WishKey Key, string Note)> WishOffers(JsonObject resp)
    {
        string screen = Field(resp, "screen_kind");
        if (screen == "CARD_REWARD")
        {
            foreach (var r in WishRows(resp["rationale"]?["choices"]))
                if (Field(r, "kind") == "take") yield return (WishIdentity(r, "add_card"), "");
        }
        else if (screen == "SHOP")
        {
            foreach (var r in WishRows(resp["v2"]?["shop"]?["items"]))
            {
                if (Field(r, "item_kind") != "card") continue;
                int gap = OptInt(r["gold_gap"]) ?? 0;
                string note = gap > 0 ? T($"差 {gap}G", $"Need {gap}G") :
                    OptBool(r["affordable"]) ? $"{r["price"]}G" : T("暂不可买", "N/A");
                yield return (WishIdentity(r, "add_card"), note);
            }
        }
        else if (screen == "REST")
        {
            foreach (var r in WishRows(resp["wish_upgrades"])) yield return (WishIdentity(r, "upgrade_card"), "");
        }
        else if (screen is "CARD_SELECT" or "REWARD")
        {
            foreach (var r in WishRows(resp["rationale"]?["counterfactuals"]))
                if (Field(r, "edit_kind") is string kind && kind is "add_card" or "remove_card" or "upgrade_card")
                    yield return (WishIdentity(r, kind), "");
        }
    }

    private void RenderWishHitBanner(JsonObject resp)
    {
        string? game = Field(resp, "game") is { Length: > 0 } gm ? gm : null;
        if (_wishGame != null && game != _wishGame) ResetWishlistRun();
        _wishGame = game;
        if (_cfg.WishView == 2 || resp["ok"]?.GetValue<bool>() != true || _wishPins.Count == 0)
        {
            ClearWishesView();
            return;
        }
        var offered = WishOffers(resp).ToLookup(o => o.Key, o => o.Note);
        var hits = new List<string>();
        foreach (WishItem pin in _wishPins)
        {
            if (!offered.Contains(pin.Key)) continue;
            string note = string.Join(" / ", offered[pin.Key].Distinct().Where(s => !string.IsNullOrWhiteSpace(s)));
            string label = $"{WishLabel(pin.Key.Kind)}·{pin.Name}" + (note.Length > 0 ? $" ({note})" : "");
            hits.Add(label);
        }
        _wishHit.Visible = hits.Count > 0 && _cfg.WishView == 0;
        if (_wishHit.Visible)
        {
            _wishHit.Text = T("★ 心愿命中 · ", "★ Wish Hit · ") + string.Join("  ·  ", hits);
            _wishHit.TooltipText = T("点击打开「心愿·牌组」管理本局关注。", "Click to manage run wishlist.");
        }
    }

    private void RenderWishlistExpandedCard(JsonObject resp)
    {
        JsonObject capturedReply = resp;
        var offered = WishOffers(resp).ToLookup(o => o.Key, o => o.Note);

        PanelContainer card = MakeDynCard(CardBg, new Color(Gold, 0.58f), leftAccentW: 3, padH: 8f, padV: 6f);
        VBoxContainer vb = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
        vb.AddThemeConstantOverride("separation", 5);
        card.AddChild(vb);

        HBoxContainer hdr = new HBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
        hdr.AddThemeConstantOverride("separation", 5);
        vb.AddChild(hdr);
        hdr.AddChild(MakeDynLabel(T($"★ 本局心愿单（已关注 {_wishPins.Count}/3）", $"★ Run Wishlist ({_wishPins.Count}/3)"), Gold, BodyFs, bold: true, wrap: true));
        if (_wishPins.Count > 0)
        {
            Button clearBtn = MakeDynActionButton(T("清空", "Clear"), Muted, GoldDim);
            clearBtn.Pressed += () =>
            {
                if (_isRendering || _disposed || !ReferenceEquals(_lastReply, capturedReply)) return;
                _wishPins.Clear();
                ScheduleRender();
            };
            hdr.AddChild(clearBtn);
        }

        // Pinned items section
        if (_wishPins.Count > 0)
        {
            foreach (WishItem pin in _wishPins.ToArray())
            {
                bool hit = offered.Contains(pin.Key);
                Color col = hit ? Cyan : Gold;
                PanelContainer pRow = MakeDynCard(hit ? FlipBg : CardAltBg, new Color(col, 0.65f), leftAccentW: 3, padH: 6f, padV: 4f, radius: 4);
                HBoxContainer ph = new HBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
                ph.AddThemeConstantOverride("separation", 5);
                pRow.AddChild(ph);

                ph.AddChild(MakeBadge(WishLabel(pin.Key.Kind), WishKindColor(pin.Key.Kind)));
                ph.AddChild(MakeDynLabel(pin.Name, col, SubFs, bold: true, wrap: true));
                if (hit)
                {
                    string note = string.Join("/", offered[pin.Key].Distinct().Where(s => !string.IsNullOrWhiteSpace(s)));
                    ph.AddChild(MakeBadge(note.Length > 0 ? $"✓ {note}" : T("✓ 命中", "✓ Hit"), Cyan));
                }

                WishKey keyToRemove = pin.Key;
                Button unpinBtn = MakeDynActionButton("✕", Muted, GoldDim);
                unpinBtn.TooltipText = T("取消关注", "Unpin");
                unpinBtn.Pressed += () =>
                {
                    if (_isRendering || _disposed || !ReferenceEquals(_lastReply, capturedReply)) return;
                    _wishPins.RemoveAll(p => p.Key == keyToRemove);
                    ScheduleRender();
                };
                ph.AddChild(unpinBtn);
                vb.AddChild(pRow);
            }
        }
        else
        {
            vb.AddChild(MakeDynLabel(T("点下方候选「+关注」，奖励/商店/火堆刷到时自动高亮提醒。",
                "Pin up to 3 candidates below to get automatic hit banners in rewards/shops/rests."),
                Muted, MicroFs, bold: false, wrap: true));
        }

        // Candidate Recommendations: Slot-3 Archetype Eval + Relic Resonance + Weight-Intrinsic Synergy Puzzle (T15/W2-02) + Top-3 Add / Upgrade / Remove
        if (BuildWhiteboxArchetypePanel(resp, allowPinButtons: true) is PanelContainer archCard)
        {
            vb.AddChild(archCard);
        }

        var wishlist = resp["wishlist"] as JsonObject;
        if (wishlist != null)
        {
            if (wishlist["whitebox_puzzle"] is JsonObject wbPuzzle && OptBool(wbPuzzle["available"]))
            {
                var puzRows = WishRows(wbPuzzle["items"]).Take(3).ToList();
                PanelContainer puzBox = MakeDynCard(CardAltBg, new Color(MacroPurple, 0.55f), leftAccentW: 3, padH: 6f, padV: 5f, radius: 4);
                VBoxContainer puzVb = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
                puzVb.AddThemeConstantOverride("separation", 4);
                puzBox.AddChild(puzVb);

                puzVb.AddChild(MakeDynLabel(
                    T("◈ 权重内禀协同拼图（Slot 3 · 边际抓牌抬升）", "◈ Weight Synergy Puzzle (Slot 3 · Causal Pick Lift)"),
                    MacroPurple, MicroFs, bold: true, wrap: true));

                if (puzRows.Count > 0)
                {
                    double maxLift = 1.5;
                    foreach (var pr in puzRows) maxLift = Math.Max(maxLift, OptDouble(pr["total_synergy_lift"]) ?? 0.0);

                    foreach (JsonObject pr in puzRows)
                    {
                        WishKey key = WishIdentity(pr, "add_card");
                        string name = Field(pr, "display_name");
                        if (string.IsNullOrEmpty(key.Card) || string.IsNullOrEmpty(name)) continue;
                        double lift = OptDouble(pr["total_synergy_lift"]) ?? 0.0;
                        bool coldUnlock = OptBool(pr["is_cold_archetype_unlock"]);
                        string partnerLine = Field(pr, "partners_summary");
                        bool pinned = _wishPins.Any(p => p.Key == key);
                        bool full = _wishPins.Count >= 3;

                        VBoxContainer itemBox = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
                        itemBox.AddThemeConstantOverride("separation", 2);
                        puzVb.AddChild(itemBox);

                        HBoxContainer row = new HBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
                        row.AddThemeConstantOverride("separation", 5);
                        itemBox.AddChild(row);

                        row.AddChild(MakeBadge(T("拼", "Syn"), MacroPurple));
                        row.AddChild(MakeDynLabel(name, pinned ? Gold : Cream, SubFs, bold: pinned, wrap: true));
                        if (coldUnlock)
                            row.AddChild(MakeBadge(T("破冷门", "Unlock"), Cyan));
                        row.AddChild(MakeDynLabel($"+{lift:0.00}", MacroPurple, MicroFs, bold: true, wrap: false));

                        WishItem wItem = new WishItem(key, name);
                        Button pinBtn = MakeDynActionButton(
                            pinned ? T("★已关", "★On") : T("☆关注", "+Pin"),
                            pinned ? Gold : Cream,
                            pinned ? Gold : MacroPurple,
                            disabled: !pinned && full
                        );
                        pinBtn.Pressed += () =>
                        {
                            if (_isRendering || _disposed || !ReferenceEquals(_lastReply, capturedReply)) return;
                            if (pinned) _wishPins.RemoveAll(p => p.Key == wItem.Key);
                            else if (_wishPins.Count < 3 && !_wishPins.Any(p => p.Key == wItem.Key)) _wishPins.Add(wItem);
                            ScheduleRender();
                        };
                        row.AddChild(pinBtn);

                        if (!string.IsNullOrWhiteSpace(partnerLine))
                            itemBox.AddChild(MakeDynLabel(partnerLine, Muted, MicroFs, bold: false, wrap: true));
                        if (pr["partners"] is JsonArray pArr)
                        {
                            HFlowContainer rTagFlow = new HFlowContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
                            rTagFlow.AddThemeConstantOverride("h_separation", 4);
                            rTagFlow.AddThemeConstantOverride("v_separation", 2);
                            foreach (JsonObject po in pArr.OfType<JsonObject>())
                            {
                                if (Field(po, "kind") != "relic") continue;
                                string stag = Field(po, "source_tag");
                                string slbl = Field(po, "source_label");
                                if (string.IsNullOrWhiteSpace(slbl))
                                    slbl = PredictionDisplay.RelicSourceTagBadge(stag, false, SpireLens.Decisions.Labels.Chinese);
                                rTagFlow.AddChild(MakeBadge($"{Field(po, "display_name")} · {slbl}", RelicSourceTagColor(stag)));
                            }
                            if (rTagFlow.GetChildCount() > 0)
                                itemBox.AddChild(rTagFlow);
                        }
                        itemBox.AddChild(MakeMeterBar((float)Math.Clamp(lift / maxLift, 0.08, 1.0), MacroPurple, baseHeight: 4f));
                    }
                }
                else
                {
                    string note = Field(wbPuzzle, "note");
                    if (!string.IsNullOrWhiteSpace(note))
                        puzVb.AddChild(MakeDynLabel(note, Muted, MicroFs, bold: false, wrap: true));
                }

                vb.AddChild(puzBox);
            }

            JsonObject? wbRelicEval = (wishlist["whitebox_relic_eval"] ?? resp["whitebox"]?["relic_eval"]) as JsonObject;
            if (wbRelicEval != null && OptBool(wbRelicEval["available"])
                && wbRelicEval["wishlist_relics"] is JsonArray wRelics && wRelics.Count > 0)
            {
                PanelContainer relBox = MakeDynCard(CardAltBg, new Color(Gold, 0.55f), leftAccentW: 3, padH: 6f, padV: 5f, radius: 4);
                VBoxContainer relVb = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
                relVb.AddThemeConstantOverride("separation", 4);
                relBox.AddChild(relVb);

                relVb.AddChild(MakeDynLabel(
                    T("◈ 契合遗物共振榜（Slot 3 · 按获取来源标注）", "◈ Resonant Relics to Watch (Slot 3 · Source Tagged)"),
                    Gold, MicroFs, bold: true, wrap: true));

                foreach (JsonObject wr in wRelics.OfType<JsonObject>().Take(3))
                {
                    string rnm = Field(wr, "display_name");
                    if (string.IsNullOrWhiteSpace(rnm)) continue;
                    string stag = Field(wr, "source_tag");
                    bool isCls = OptBool(wr["is_class_exclusive"]);
                    string slbl = Field(wr, "source_label");
                    if (string.IsNullOrWhiteSpace(slbl))
                        slbl = PredictionDisplay.RelicSourceTagBadge(stag, isCls, SpireLens.Decisions.Labels.Chinese);
                    double rLift = OptDouble(wr["deck_resonance_lift"]) ?? 0.0;
                    string rSum = Field(wr, "resonance_summary");
                    Color sCol = RelicSourceTagColor(stag);

                    VBoxContainer rItem = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
                    rItem.AddThemeConstantOverride("separation", 2);
                    HFlowContainer rHdr = new HFlowContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
                    rHdr.AddThemeConstantOverride("h_separation", 5);
                    rHdr.AddThemeConstantOverride("v_separation", 2);
                    rHdr.AddChild(MakeBadge(slbl, sCol));
                    rHdr.AddChild(MakeDynLabel(rnm, Cream, SubFs, bold: true, wrap: true));
                    rHdr.AddChild(MakeDynLabel($"+{rLift:0.00}", Good, MicroFs, bold: true, wrap: false));
                    rItem.AddChild(rHdr);
                    if (!string.IsNullOrWhiteSpace(rSum))
                        rItem.AddChild(MakeDynLabel(rSum, Muted, MicroFs, bold: false, wrap: true));
                    relVb.AddChild(rItem);
                }
                vb.AddChild(relBox);
            }

            var groups = new (string field, string kind, string titleZh, string titleEn)[]
            {
                ("top_add", "add_card", "最值得找（抓取收益）", "Top Cards to Find"),
                ("top_upgrade", "upgrade_card", "最值得敲（升级收益）", "Top Upgrades"),
                ("top_remove", "remove_card", "最值得删（精简收益）", "Top Removals"),
            };

            foreach (var (field, kind, zh, en) in groups)
            {
                var rows = WishRows(wishlist[field]).Take(3).ToList();
                if (rows.Count == 0) continue;

                Color kindCol = WishKindColor(kind);
                vb.AddChild(MakeDynLabel(T(zh, en), kindCol, MicroFs, bold: true, wrap: true));

                double maxAbs = 4.0;
                foreach (var r in rows) maxAbs = Math.Max(maxAbs, Math.Abs(OptDouble(r["delta_weighted_risk"] ?? r["delta_risk"]) ?? 0.0));

                foreach (JsonObject r in rows)
                {
                    WishKey key = WishIdentity(r, kind);
                    string name = Field(r, "display_name");
                    if (string.IsNullOrEmpty(key.Card) || string.IsNullOrEmpty(name)) continue;
                    double dr = OptDouble(r["delta_weighted_risk"] ?? r["delta_risk"]) ?? 0.0;
                    bool pinned = _wishPins.Any(p => p.Key == key);
                    bool full = _wishPins.Count >= 3;

                    VBoxContainer itemBox = new VBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
                    itemBox.AddThemeConstantOverride("separation", 2);
                    vb.AddChild(itemBox);

                    HBoxContainer row = new HBoxContainer { SizeFlagsHorizontal = Control.SizeFlags.ExpandFill };
                    row.AddThemeConstantOverride("separation", 5);
                    itemBox.AddChild(row);

                    row.AddChild(MakeBadge(WishLabel(kind), kindCol));
                    row.AddChild(MakeDynLabel(name, pinned ? Gold : Cream, SubFs, bold: pinned, wrap: true));
                    if (Math.Abs(dr) >= 0.1)
                        row.AddChild(MakeDynLabel($"Δ{dr:+0.0;-0.0;0.0}", dr <= -0.5 ? Good : Muted, MicroFs, bold: true, wrap: false));

                    WishItem wItem = new WishItem(key, name);
                    Button pinBtn = MakeDynActionButton(
                        pinned ? T("★已关", "★On") : T("☆关注", "+Pin"),
                        pinned ? Gold : Cream,
                        pinned ? Gold : kindCol,
                        disabled: !pinned && full
                    );
                    pinBtn.Pressed += () =>
                    {
                        if (_isRendering || _disposed || !ReferenceEquals(_lastReply, capturedReply)) return;
                        if (pinned) _wishPins.RemoveAll(p => p.Key == wItem.Key);
                        else if (_wishPins.Count < 3 && !_wishPins.Any(p => p.Key == wItem.Key)) _wishPins.Add(wItem);
                        ScheduleRender();
                    };
                    row.AddChild(pinBtn);

                    if (Math.Abs(dr) >= 0.1)
                        itemBox.AddChild(MakeMeterBar((float)Math.Clamp(Math.Abs(dr) / maxAbs, 0.06, 1.0), dr <= -0.5 ? kindCol : Muted, baseHeight: 4f));
                }
            }
        }
        else
        {
            vb.AddChild(MakeDynLabel(T("（战斗界面暂不重算静态心愿池，非战斗画面自动刷新）",
                "(Static wishlist pool updates on non-combat screens.)"), Muted, MicroFs, bold: false, wrap: true));
        }

        _detailInner.AddChild(card);
    }
}
