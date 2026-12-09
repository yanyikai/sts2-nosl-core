using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.Json.Nodes;
using Godot;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.RestSite;
using MegaCrit.Sts2.Core.Map;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Nodes;
using MegaCrit.Sts2.Core.Nodes.Cards;
using MegaCrit.Sts2.Core.Nodes.Cards.Holders;
using MegaCrit.Sts2.Core.Nodes.Combat;
using MegaCrit.Sts2.Core.Nodes.CommonUi;
using MegaCrit.Sts2.Core.Nodes.Events;
using MegaCrit.Sts2.Core.Nodes.Potions;
using MegaCrit.Sts2.Core.Nodes.RestSite;
using MegaCrit.Sts2.Core.Nodes.Rewards;
using MegaCrit.Sts2.Core.Nodes.Rooms;
using MegaCrit.Sts2.Core.Nodes.Screens;
using MegaCrit.Sts2.Core.Nodes.Screens.CardSelection;
using MegaCrit.Sts2.Core.Nodes.Screens.Map;
using MegaCrit.Sts2.Core.Nodes.Screens.Overlays;
using MegaCrit.Sts2.Core.Nodes.Screens.Shops;
using SpireHost.Driver;
using SpireLens.Decisions;

namespace SpireLens.Ui;

/// <summary>
/// SpireAdvisor-grade in-world game UI overlay layer (CanvasLayer 88, mouse-transparent).
/// Draws pulsing Antique-Gold frames and color-coded floating Δrisk / Boss-door-HP / Macro / Policy
/// badges directly over Slay the Spire 2's own UI controls (Card Rewards, Shop, Map, Rest, Event,
/// Upgrade/Removal Grids, and Combat Hand/Potions/Targets), tracking animations & scrolling at 60fps.
/// Strictly read-only: never modifies game controls or intercepts input.
/// </summary>
public sealed class LensHighlighter : IDisposable
{
    public static readonly Color Gold = new Color(0.88f, 0.72f, 0.38f);
    public static readonly Color Cream = new Color(0.96f, 0.92f, 0.84f);
    public static readonly Color Good = new Color(0.42f, 0.85f, 0.52f);
    public static readonly Color Cyan = new Color(0.44f, 0.84f, 0.96f);
    public static readonly Color Mid = new Color(0.96f, 0.77f, 0.33f);
    public static readonly Color Bad = new Color(0.94f, 0.43f, 0.36f);
    public static readonly Color Macro = new Color(0.76f, 0.62f, 0.96f);
    public static readonly Color DarkInk = new Color(0.07f, 0.06f, 0.04f);

    private sealed class Mark
    {
        public Panel Frame = null!;
        public StyleBoxFlat Style = null!;
        public Label Badge = null!;
        public StyleBoxFlat BadgeStyle = null!;
        public Control? Node;
        public string? Key;
        public Color BaseBorder;
        public Color BaseBg;
        public int BaseBorderW;
        public int BaseShadow;
        public bool IsBest;
        public bool IsTarget;
        public bool BadgeOnly;
        public bool CompactFont;
        public Control? ClipControl;
        public bool IsScrollable;
    }

    private sealed class GridBadgeSpec
    {
        public string Key = "";
        public string Badge = "";
        public Color Border;
        public Color Bg;
        public Color Fg;
        public bool IsBest;
        public bool BadgeOnly;
    }

    private sealed class GridBinding
    {
        public NCardGridSelectionScreen Screen = null!;
        public NCardGrid Grid = null!;
        public bool PreferBaseCard;
        public string KeyPrefix = "";
        public bool IsRemoval;
        public Dictionary<string, GridBadgeSpec> SpecsByKey = new(StringComparer.Ordinal);
        public readonly List<(NCardHolder Holder, CardModel? Card, bool Visible)> LastSnapshot = new(32);
    }

    private readonly CanvasLayer _layer;
    private readonly List<Mark> _marks = new List<Mark>(16);
    private readonly List<CanvasLayer> _extHighlightLayers = new List<CanvasLayer>(2);
    private readonly List<Rect2> _extBadges = new List<Rect2>(16);
    private readonly List<Rect2> _extFrames = new List<Rect2>(16);
    private readonly List<Rect2> _placedBadges = new List<Rect2>(32);
    private readonly List<(NCardHolder Holder, CardModel? Card, bool Visible)> _gridScratch = new(32);
    private readonly HashSet<Control> _gridTaken = new();
    private GridBinding? _activeGrid;
    private float _scale;
    private int _used;
    private double _t;
    private double _extScanTimer = 1.0;
    private string? _hoveredKey;
    private bool _enabled = true;
    private bool _externalAdvisorActive;
    private bool _disposed;

    public void SetExternalAdvisorActive(bool active)
    {
        _externalAdvisorActive = active;
    }

    public bool Enabled
    {
        get => _enabled;
        set
        {
            _enabled = value;
            if (GodotObject.IsInstanceValid(_layer))
                _layer.Visible = _enabled;
            if (!_enabled) Clear();
        }
    }

    private static string T(string zh, string en) => Labels.Chinese ? zh : en;

    public LensHighlighter(Node parent, float scale, bool enabled)
    {
        _scale = Math.Clamp(scale, 0.80f, 1.60f);
        _enabled = enabled;
        _layer = new CanvasLayer { Layer = 88, Name = "SpireLensHighlights", Visible = enabled };
        parent.AddChild(_layer);
    }

    public void SetScale(float scale)
    {
        _scale = Math.Clamp(scale, 0.80f, 1.60f);
        for (int i = 0; i < _marks.Count; i++)
        {
            Mark m = _marks[i];
            m.BaseBorderW = Math.Max(1, (int)((m.IsBest ? 3 : 2) * _scale));
            m.BaseShadow = m.IsBest ? (int)(10 * _scale) : 0;
            m.Style.SetCornerRadiusAll((int)(10 * _scale));
            m.Style.SetBorderWidthAll(m.BaseBorderW);
            m.Style.ShadowSize = m.BaseShadow;
            m.BadgeStyle.SetCornerRadiusAll((int)(7 * _scale));
            m.BadgeStyle.SetBorderWidthAll(Math.Max(1, (int)Math.Round(1.5f * _scale)));
            m.BadgeStyle.ContentMarginLeft = m.BadgeStyle.ContentMarginRight = (m.CompactFont ? 6f : 9f) * _scale;
            m.BadgeStyle.ContentMarginTop = m.BadgeStyle.ContentMarginBottom = (m.CompactFont ? 3f : 4f) * _scale;
            m.Badge.AddThemeFontSizeOverride("font_size", Math.Max(12, (int)Math.Round((m.CompactFont ? 14 : 16) * _scale)));
        }
        if (_enabled && (_used > 0 || _activeGrid != null))
        {
            Update(0);
        }
    }

    public void SetHoveredKey(string? key)
    {
        _hoveredKey = key;
    }

    public void Clear()
    {
        _activeGrid = null;
        ClearMarkPoolOnly();
    }

    private void ClearMarkPoolOnly()
    {
        for (int i = 0; i < _used; i++)
        {
            _marks[i].Node = null;
            _marks[i].Key = null;
            _marks[i].ClipControl = null;
            _marks[i].IsScrollable = false;
            if (GodotObject.IsInstanceValid(_marks[i].Frame)) _marks[i].Frame.Visible = false;
            if (GodotObject.IsInstanceValid(_marks[i].Badge)) _marks[i].Badge.Visible = false;
        }
        _used = 0;
    }

    private void HideActiveMarks()
    {
        for (int i = 0; i < _used; i++)
        {
            if (GodotObject.IsInstanceValid(_marks[i].Frame)) _marks[i].Frame.Visible = false;
            if (GodotObject.IsInstanceValid(_marks[i].Badge)) _marks[i].Badge.Visible = false;
        }
    }

    /// <summary>
    /// Rebuilds in-world visual marks from the latest SpireLens server reply and the live Decision snapshot.
    /// Safe to call whenever a new server reply arrives or when UI language changes.
    /// </summary>
    public void ApplyReply(
        JsonObject? reply,
        DecisionKind kind,
        IReadOnlyList<LegalAction>? actions)
    {
        if (_disposed || !GodotObject.IsInstanceValid(_layer) || _layer.IsQueuedForDeletion()) return;
        Clear();
        if (!_enabled || reply == null)
        {
            return;
        }

        try
        {
            string screen = reply["screen_kind"]?.GetValue<string>() ?? "";
            JsonObject? pol = reply["policy"] as JsonObject;
            bool polMounted = pol?["mounted"]?.GetValue<bool>() == true;
            JsonArray? polCands = pol?["candidates"] as JsonArray;
            JsonObject? rat = reply["rationale"] as JsonObject;
            JsonArray? cfs = rat?["counterfactuals"] as JsonArray;
            JsonObject? v2 = reply["v2"] as JsonObject;
            JsonObject? wl = reply["wishlist"] as JsonObject;
            JsonArray? alerts = reply["alerts"] as JsonArray;

            // Lookup counterfactual metadata by key
            Dictionary<string, JsonObject> cfByKey = new Dictionary<string, JsonObject>(StringComparer.Ordinal);
            if (cfs != null)
            {
                foreach (JsonNode? n in cfs)
                {
                    if (n is JsonObject o)
                    {
                        string? k = o["key"]?.GetValue<string>();
                        if (!string.IsNullOrEmpty(k) && !cfByKey.ContainsKey(k))
                        {
                            cfByKey[k] = o;
                        }
                    }
                }
            }

            // Lookup policy probability by action_idx
            Dictionary<int, (int rank, double prob)> polByAct = new Dictionary<int, (int, double)>();
            if (polMounted && polCands != null)
            {
                for (int i = 0; i < polCands.Count; i++)
                {
                    if (polCands[i] is JsonObject co)
                    {
                        int ai = co["action_idx"]?.GetValue<int>() ?? -1;
                        double pr = co["prob"]?.GetValue<double>() ?? 0.0;
                        if (ai >= 0 && !polByAct.ContainsKey(ai))
                        {
                            polByAct[ai] = (i, pr);
                        }
                    }
                }
            }

            HashSet<Control> taken = new HashSet<Control>();

            // 1. Combat screen: Slot-1 policy highlights (hand card + enemy target) OR Layer-0 Dominance alert!
            if (screen == "COMBAT" || kind == DecisionKind.Combat)
            {
                ApplyCombatMarks(actions, polMounted, polCands, alerts, taken);
                BringBestToFront();
                Update(0);
                return;
            }

            // 2. Map screen: highlight every reachable NMapPoint with Boss-door HP & wipe risk
            NMapScreen? mapScr = NMapScreen.Instance;
            if ((screen == "MAP" || kind == DecisionKind.Map)
                && mapScr != null && GodotObject.IsInstanceValid(mapScr) && mapScr.IsOpen && mapScr.IsVisibleInTree())
            {
                ApplyMapMarks(mapScr, v2?["map_routes"] as JsonObject, polByAct, taken);
                BringBestToFront();
                Update(0);
                return;
            }

            // 3. Overlay screens (Card Reward, Choose-a-Card, Simple Grid, Deck Upgrade, Deck Removal)
            IOverlayScreen? top = NOverlayStack.Instance?.Peek();
            if (top is Node topNode && GodotObject.IsInstanceValid(topNode))
            {
                if (top is NCardRewardSelectionScreen crs)
                {
                    // In companion mode the game already has Advisor's card outlines.
                    // Preserve the Lens breakdown without drawing a second, conflicting ranking.
                    if (_externalAdvisorActive || HasVisibleExternalHighlightLayer()) return;
                    ApplyCardRewardMarks(crs._cardRow, cfByKey, polByAct, pol, rat?["choices"] as JsonArray, actions, taken);
                    BringBestToFront();
                    Update(0);
                    return;
                }
                if (top is NChooseACardSelectionScreen choose)
                {
                    ApplyCardRewardMarks(choose._cardRow, cfByKey, polByAct, pol, null, actions, taken);
                    BringBestToFront();
                    Update(0);
                    return;
                }
                if (top is NCardGridSelectionScreen gridScr)
                {
                    bool preferBase = false;
                    string prefix = "pick_";
                    bool isUpg = false;
                    bool isRem = false;
                    string verbZh = "选";
                    string verbEn = "Pick";
                    if (gridScr is NDeckUpgradeSelectScreen)
                    {
                        preferBase = true;
                        prefix = "upg_";
                        isUpg = true;
                        verbZh = "敲";
                        verbEn = "Upg";
                    }
                    else if (gridScr is NDeckTransformSelectScreen)
                    {
                        prefix = "xfm_";
                        verbZh = "变";
                        verbEn = "Xfm";
                    }
                    else if (gridScr is NDeckEnchantSelectScreen)
                    {
                        preferBase = true;
                        prefix = "enc_";
                        verbZh = "附";
                        verbEn = "Ench";
                    }
                    else if (gridScr is NDeckCardSelectScreen)
                    {
                        bool hasRemCf = cfByKey.Keys.Any(k => k.StartsWith("rem_", StringComparison.Ordinal));
                        if (hasRemCf)
                        {
                            prefix = "rem_";
                            isRem = true;
                            verbZh = "删";
                            verbEn = "Rem";
                        }
                        else
                        {
                            prefix = "sel_";
                        }
                    }
                    else if (gridScr is NCombatPileCardSelectScreen)
                    {
                        prefix = "pile_";
                    }

                    ApplyGridCardMarks(
                        gridScr,
                        gridScr._grid,
                        preferBaseCard: preferBase,
                        keyPrefix: prefix,
                        isUpgrade: isUpg,
                        isRemoval: isRem,
                        verbZh: verbZh,
                        verbEn: verbEn,
                        cfByKey: cfByKey,
                        wl: wl,
                        polByAct: polByAct,
                        actions: actions);
                    BringBestToFront();
                    Update(0);
                    return;
                }
            }

            // 4. Room-level screens: Shop, Rest, Event
            NRun? nrun = NRun.Instance;
            if (nrun != null && GodotObject.IsInstanceValid(nrun))
            {
                NMerchantRoom? merchant = nrun.MerchantRoom;
                if (merchant != null && GodotObject.IsInstanceValid(merchant)
                    && merchant.Inventory is { IsOpen: true } inv && GodotObject.IsInstanceValid(inv))
                {
                    ApplyShopMarks(inv, cfByKey, v2?["shop"] as JsonObject, polByAct, actions, taken);
                    BringBestToFront();
                    Update(0);
                    return;
                }

                NRestSiteRoom? rest = nrun.RestSiteRoom;
                if (rest != null && GodotObject.IsInstanceValid(rest) && !rest._roomExiting && rest.IsVisibleInTree())
                {
                    ApplyRestMarks(rest, cfByKey, v2?["rest"] as JsonObject, polByAct, actions, taken);
                    BringBestToFront();
                    Update(0);
                    return;
                }

                NEventRoom? evRoom = nrun.EventRoom;
                if (evRoom != null && GodotObject.IsInstanceValid(evRoom) && evRoom.IsVisibleInTree())
                {
                    ApplyEventMarks(evRoom, cfByKey, v2?["delayed_event"] as JsonObject, polByAct, actions, taken);
                    BringBestToFront();
                    Update(0);
                    return;
                }
            }
        }
        catch (Exception ex)
        {
            Clear();
            Log.Warn($"SpireLens highlight discarded: {ex.Message}");
        }
    }

    private void ApplyCardRewardMarks(
        Node? cardRow,
        Dictionary<string, JsonObject> cfByKey,
        Dictionary<int, (int rank, double prob)> polByAct,
        JsonObject? policy,
        JsonArray? choices,
        IReadOnlyList<LegalAction>? actions,
        HashSet<Control> taken)
    {
        if (cardRow == null || !GodotObject.IsInstanceValid(cardRow) || actions == null) return;

        // A counterfactual can be shared by identical offers. Its action_idx cannot.
        // Bind the server's offer position to the decision snapshot, never to Godot traversal order.
        var holders = FindAll<NCardHolder>(cardRow)
            .Where(h => GodotObject.IsInstanceValid(h) && !h.IsQueuedForDeletion() && h.CardModel != null)
            .ToList();
        var picks = actions.Select((action, idx) => (action, idx))
            .Where(p => (p.action.Verb is Verb.PickOfferCard or Verb.SelectCard)
                && p.action.Source.Kind == RefKind.Card)
            .ToList();
        bool usePolicy = !_externalAdvisorActive
            && policy?["mounted"]?.GetValue<bool>() == true
            && policy?["audit"]?["external_conflict"]?.GetValue<bool>() != true;
        int topIdx = usePolicy ? policy?["top_action_idx"]?.GetValue<int>() ?? -1 : -1;
        if (policy?["candidates"] is not JsonArray { Count: > 0 } candidates
            || candidates[0] is not JsonObject first || first["rank"]?.GetValue<int>() != 1
            || first["action_idx"]?.GetValue<int>() != topIdx || first["banned"]?.GetValue<bool>() != false)
            topIdx = -1;

        foreach (var (action, ai) in picks)
        {
            var source = action.Source;
            string key = HoverDetector.CardKey("pick_", source.Card);
            if (!cfByKey.TryGetValue(key, out var cf) || cf["delta_weighted_risk"] == null) continue;
            if (action.Verb == Verb.PickOfferCard && choices != null)
            {
                var rows = choices.OfType<JsonObject>().Where(row =>
                    row["action_idx"]?.GetValue<int>() == ai || row["offer_pos"]?.GetValue<int>() == source.Index).ToList();
                if (source.Index < 0 || rows.Count != 1) continue;
                var row = rows[0];
                if (row["kind"]?.GetValue<string>() != "take" || row["action_idx"]?.GetValue<int>() != ai
                    || row["offer_pos"]?.GetValue<int>() != source.Index
                    || HoverDetector.CardKey("pick_", row["card_id"]?.GetValue<string>() ?? "",
                        row["upgrade"]?.GetValue<int>() ?? -1, row["enchantment"]?.GetValue<string>()) != key) continue;
            }
            else if (cf["action_idx"]?.GetValue<int>() != ai) continue;

            var matches = holders.Where(h => ReferenceEquals(h.CardModel, source.Object)).ToList();
            if (matches.Count == 0)
            {
                // Some screens display cloned models. A key alone is safe only for a one-to-one match.
                if (picks.Count(p => HoverDetector.CardKey("pick_", p.action.Source.Card) == key) != 1) continue;
                matches = holders.Where(h => HoverDetector.CardKey("pick_", h.CardModel!) == key).ToList();
            }
            if (matches.Count != 1 || picks.Count(p => ReferenceEquals(p.action.Source.Object, source.Object)) != 1) continue;
            Control target = matches[0].Hitbox ?? (Control)matches[0];
            if (!taken.Add(target)) continue;

            (int rank, double prob) pp = default;
            bool hasItemPol = usePolicy && polByAct.TryGetValue(ai, out pp);
            bool isBest = hasItemPol && pp.rank == 0 && ai == topIdx;
            if (action.Verb == Verb.PickOfferCard)
            {
                if (isBest)
                    AddMark(target, key, T("★ 本地策略", "★ Local pick"), Gold, new Color(Gold, 0.96f),
                        DarkInk, isBest: true, isTarget: false, badgeOnly: false);
                continue;
            }
            double dr = cf["delta_weighted_risk"]!.GetValue<double>();
            string drStr = dr <= -0.05 ? $"{dr:F1}" : (dr >= 0.05 ? $"+{dr:F1}" : "0.0");
            int rnk = cf["wishlist_rank"]?.GetValue<int>() ?? 0;
            string extra = rnk is >= 1 and <= 8 ? $" · WL#{rnk}" : "";

            string badge;
            Color border;
            Color badgeBg;
            Color badgeFg;
            if (isBest)
            {
                badge = T($"★ 策略 {pp.prob * 100:0}%  战损{drStr}{extra}", $"★ Policy {pp.prob * 100:0}%  Loss{drStr}{extra}");
                border = Gold;
                badgeBg = new Color(Gold, 0.96f);
                badgeFg = DarkInk;
            }
            else if (hasItemPol)
            {
                string pctStr = $"{pp.prob * 100:0}%";
                badge = T($"{pctStr} · 战损{drStr}{extra}", $"{pctStr} · Loss{drStr}{extra}");
                border = dr <= -2.0 ? Good : (dr >= 2.0 ? Bad : new Color(0.56f, 0.72f, 0.84f));
                badgeBg = dr <= -2.0 ? new Color(0.08f, 0.22f, 0.13f, 0.92f) : (dr >= 2.0 ? new Color(0.26f, 0.09f, 0.09f, 0.92f) : new Color(0.08f, 0.10f, 0.14f, 0.90f));
                badgeFg = dr <= -2.0 ? Good : (dr >= 2.0 ? new Color(1f, 0.78f, 0.74f) : Cream);
            }
            else if (dr <= -2.0)
            {
                badge = T($"减损 {drStr}{extra}", $"Safer {drStr}{extra}");
                border = Good;
                badgeBg = new Color(0.08f, 0.22f, 0.13f, 0.92f);
                badgeFg = Good;
            }
            else if (dr >= 2.0)
            {
                badge = T($"增损 {drStr}", $"Hurts {drStr}");
                border = Bad;
                badgeBg = new Color(0.26f, 0.09f, 0.09f, 0.92f);
                badgeFg = new Color(1f, 0.78f, 0.74f);
            }
            else
            {
                badge = T($"战损 {drStr}{extra}", $"Loss {drStr}{extra}");
                border = new Color(0.56f, 0.72f, 0.84f);
                badgeBg = new Color(0.08f, 0.10f, 0.14f, 0.90f);
                badgeFg = Cream;
            }

            AddMark(target, key, badge, border, badgeBg, badgeFg, isBest: isBest, isTarget: false, badgeOnly: false);
        }
    }

    private static CardModel? ExtractGridHolderCard(NCardHolder h, bool preferBaseCard)
    {
        return (preferBaseCard && h is NGridCardHolder gh && gh._baseCard != null) ? gh._baseCard : h.CardModel;
    }

    private void ApplyGridCardMarks(
        NCardGridSelectionScreen screen,
        NCardGrid? grid,
        bool preferBaseCard,
        string keyPrefix,
        bool isUpgrade,
        bool isRemoval,
        string verbZh,
        string verbEn,
        Dictionary<string, JsonObject> cfByKey,
        JsonObject? wl,
        Dictionary<int, (int rank, double prob)> polByAct,
        IReadOnlyList<LegalAction>? actions)
    {
        if (grid == null || !GodotObject.IsInstanceValid(grid)) return;
        bool hasPolicy = polByAct.Count > 0;
        bool extVisuals = _externalAdvisorActive || HasVisibleExternalHighlightLayer();
        bool usePolicy = hasPolicy && !extVisuals;

        // Direct action -> CardModel policy lookup for ALL NCardGridSelectionScreen subclasses (Upgrade, Removal, Transform, Enchant, CombatPile, Simple, Generic)
        Dictionary<string, (int actIdx, int rank, double prob)> directPolByKey =
            new Dictionary<string, (int, int, double)>(StringComparer.Ordinal);
        if (usePolicy && actions != null)
        {
            for (int ai = 0; ai < actions.Count; ai++)
            {
                LegalAction la = actions[ai];
                if (la.Verb != Verb.SelectCard || la.Source.Card is not CardModel actCard) continue;
                if (!polByAct.TryGetValue(ai, out var pinfo)) continue;
                string ak = HoverDetector.CardKey(keyPrefix, actCard);
                if (!directPolByKey.TryGetValue(ak, out var prev) || pinfo.prob > prev.prob)
                {
                    directPolByKey[ak] = (ai, pinfo.rank, pinfo.prob);
                }
            }
        }

        // Build rank lookup from Wishlist top_upgrade / top_remove
        Dictionary<string, (int rank, double dr)> wlRank = new Dictionary<string, (int, double)>(StringComparer.Ordinal);
        JsonArray? wlArr = isUpgrade ? wl?["top_upgrade"] as JsonArray : (isRemoval ? wl?["top_remove"] as JsonArray : null);
        if (wlArr != null)
        {
            for (int i = 0; i < wlArr.Count; i++)
            {
                if (wlArr[i] is JsonObject o)
                {
                    string cid = o["card_id"]?.GetValue<string>() ?? "";
                    int u = o["upgrade"]?.GetValue<int>() ?? 0;
                    double dr = o["delta_risk"]?.GetValue<double>() ?? 0.0;
                    int from = isUpgrade ? o["from_upgrade"]?.GetValue<int>() ?? Math.Max(0, u - 1) : u;
                    string k = HoverDetector.CardKey(keyPrefix, cid, from, o["enchantment"]?.GetValue<string>());
                    if (!wlRank.ContainsKey(k)) wlRank[k] = (i, dr);
                }
            }
        }

        // Locate best candidate across counterfactuals and direct policy actions
        string? bestKey = null;
        double bestDr = double.MaxValue;
        double bestPolProb = -1.0;
        foreach (var kv in cfByKey)
        {
            if (!kv.Key.StartsWith(keyPrefix, StringComparison.Ordinal)) continue;
            int actIdx = kv.Value["action_idx"]?.GetValue<int>() ?? -1;
            double dr = kv.Value["delta_weighted_risk"]?.GetValue<double>() ?? 0.0;
            bool gotPol = false;
            (int rank, double prob) pinfo = default;
            if (usePolicy)
            {
                if (polByAct.TryGetValue(actIdx, out pinfo)) gotPol = true;
                else if (directPolByKey.TryGetValue(kv.Key, out var dp)) { pinfo = (dp.rank, dp.prob); gotPol = true; }
            }
            if (gotPol)
            {
                if (pinfo.prob > bestPolProb || (Math.Abs(pinfo.prob - bestPolProb) < 1e-6 && dr < bestDr))
                {
                    bestPolProb = pinfo.prob;
                    bestDr = dr;
                    bestKey = kv.Key;
                }
            }
            else if (bestPolProb < 0.0 && dr < bestDr)
            {
                bestDr = dr;
                bestKey = kv.Key;
            }
        }
        foreach (var kv in directPolByKey)
        {
            if (kv.Value.prob > bestPolProb)
            {
                bestPolProb = kv.Value.prob;
                bestKey = kv.Key;
            }
        }

        // Precompute badge specs for ALL qualifying cards in the grid (independent of which virtualized rows are currently allocated).
        HashSet<string> candidateKeys = new HashSet<string>(StringComparer.Ordinal);
        foreach (string k in cfByKey.Keys)
        {
            if (k.StartsWith(keyPrefix, StringComparison.Ordinal)) candidateKeys.Add(k);
        }
        foreach (string k in wlRank.Keys)
        {
            candidateKeys.Add(k);
        }
        foreach (string k in directPolByKey.Keys)
        {
            candidateKeys.Add(k);
        }

        GridBinding binding = new GridBinding
        {
            Screen = screen,
            Grid = grid,
            PreferBaseCard = preferBaseCard,
            KeyPrefix = keyPrefix,
            IsRemoval = isRemoval,
        };

        string verb = T(verbZh, verbEn);
        Color bestCol = extVisuals ? Cyan : Gold;

        foreach (string k in candidateKeys)
        {
            bool hasCf = cfByKey.TryGetValue(k, out JsonObject? cf);
            bool inWl = wlRank.TryGetValue(k, out var wr);
            int cfActIdx = hasCf ? (cf!["action_idx"]?.GetValue<int>() ?? -1) : -1;
            (int rank, double prob) itemPol = default;
            bool hasItemPol = false;
            if (usePolicy)
            {
                if (polByAct.TryGetValue(cfActIdx, out itemPol)) hasItemPol = true;
                else if (directPolByKey.TryGetValue(k, out var dp)) { itemPol = (dp.rank, dp.prob); hasItemPol = true; }
            }
            bool isBest = (bestKey != null) ? (k == bestKey) : (inWl && wr.rank == 0);
            if (!isBest && !inWl && !hasCf && !hasItemPol) continue;

            bool hasRiskMetric = hasCf || inWl;
            double dr = hasCf ? (cf!["delta_weighted_risk"]?.GetValue<double>() ?? 0.0) : (inWl ? wr.dr : 0.0);
            bool notablePol = hasItemPol && itemPol.prob >= 0.12;
            bool notableDr = hasRiskMetric && (isUpgrade ? (dr <= -1.0) : (Math.Abs(dr) >= 1.5));
            if (!isBest && !inWl && !notablePol && !notableDr) continue;

            string drStr = dr <= -0.05 ? $"{dr:F1}" : (dr >= 0.05 ? $"+{dr:F1}" : "0.0");
            string polStr = hasItemPol ? $" {itemPol.prob * 100:0}%" : "";
            string badge;
            if (hasRiskMetric)
            {
                badge = isBest
                    ? (hasItemPol
                        ? T($"★ 整局{verb}{polStr} 战损{drStr}", $"★ Run {verb}{polStr} Loss{drStr}")
                        : T($"★ 本幕{verb} 战损{drStr}", $"★ Act {verb} Loss{drStr}"))
                    : (hasItemPol
                        ? T($"{verb} {itemPol.prob * 100:0}% · 战损{drStr}", $"{verb} {itemPol.prob * 100:0}% · Loss{drStr}")
                        : T($"{verb} 战损{drStr}", $"{verb} Loss{drStr}"));
            }
            else
            {
                badge = isBest
                    ? T($"★ 整局{verb}{polStr}", $"★ Run {verb}{polStr}")
                    : T($"{verb} {itemPol.prob * 100:0}%", $"{verb} {itemPol.prob * 100:0}%");
            }
            Color border = isBest ? bestCol : ((hasRiskMetric && dr <= -1.5) || (hasItemPol && itemPol.prob >= 0.25) ? Good : new Color(0.56f, 0.72f, 0.84f));
            Color bg = isBest ? new Color(bestCol, 0.96f) : new Color(0.08f, 0.10f, 0.14f, 0.90f);
            Color fg = isBest ? DarkInk : ((hasRiskMetric && dr <= -1.5) ? Good : Cream);

            binding.SpecsByKey[k] = new GridBadgeSpec
            {
                Key = k,
                Badge = badge,
                Border = border,
                Bg = bg,
                Fg = fg,
                IsBest = isBest,
                BadgeOnly = !isBest,
            };
        }

        if (binding.SpecsByKey.Count == 0) return;
        _activeGrid = binding;
        SyncGridMarksIfNeeded(forceRebuild: true);
    }

    /// <summary>
    /// NCardGrid is a virtualized sliding-window grid that recycles row NGridCardHolder instances and reassigns
    /// them to new CardModels as the player scrolls past Row 1 (ReallocateBelow / ReallocateAbove / ReallocateAll).
    /// Re-bind marks immediately whenever any displayed holder's CardModel or visibility changes.
    /// </summary>
    private void SyncGridMarksIfNeeded(bool forceRebuild)
    {
        GridBinding? binding = _activeGrid;
        if (binding == null || !GodotObject.IsInstanceValid(binding.Grid)) return;

        IEnumerable<NCardHolder>? holders = binding.Grid.CurrentlyDisplayedCardHolders;
        if (holders == null) return;

        _gridScratch.Clear();
        foreach (NCardHolder h in holders)
        {
            bool valid = GodotObject.IsInstanceValid(h) && !h.IsQueuedForDeletion() && h.IsVisibleInTree();
            CardModel? cm = valid ? ExtractGridHolderCard(h, binding.PreferBaseCard) : null;
            _gridScratch.Add((h, cm, valid));
        }

        if (!forceRebuild && _gridScratch.Count == binding.LastSnapshot.Count)
        {
            bool identical = true;
            for (int i = 0; i < _gridScratch.Count; i++)
            {
                var a = _gridScratch[i];
                var b = binding.LastSnapshot[i];
                if (!ReferenceEquals(a.Holder, b.Holder) || !ReferenceEquals(a.Card, b.Card) || a.Visible != b.Visible)
                {
                    identical = false;
                    break;
                }
            }
            if (identical) return;
        }

        binding.LastSnapshot.Clear();
        binding.LastSnapshot.AddRange(_gridScratch);

        ClearMarkPoolOnly();
        _gridTaken.Clear();

        for (int i = 0; i < binding.LastSnapshot.Count; i++)
        {
            var entry = binding.LastSnapshot[i];
            if (!entry.Visible || entry.Card == null) continue;
            if (binding.IsRemoval && !entry.Card.IsRemovable) continue; // Hard guard: NEVER mark Eternal unremovable cards!

            string k = HoverDetector.CardKey(binding.KeyPrefix, entry.Card);
            if (!binding.SpecsByKey.TryGetValue(k, out GridBadgeSpec? spec)) continue;

            Control? target = entry.Holder.Hitbox ?? (Control)entry.Holder;
            if (target == null || !GodotObject.IsInstanceValid(target) || target.IsQueuedForDeletion() || !_gridTaken.Add(target))
            {
                continue;
            }

            AddMark(
                target,
                spec.Key,
                spec.Badge,
                spec.Border,
                spec.Bg,
                spec.Fg,
                isBest: spec.IsBest,
                isTarget: false,
                badgeOnly: spec.BadgeOnly,
                compactFont: false,
                clipControl: binding.Grid,
                isScrollable: true);
        }

        BringBestToFront();
    }

    private static bool IsGlobalModalCoveringHighlights()
    {
        NGame? game = NGame.Instance;
        if (game == null || !GodotObject.IsInstanceValid(game)) return false;
        if (game.FeedbackScreen is CanvasItem fb && GodotObject.IsInstanceValid(fb) && fb.IsVisibleInTree()) return true;
        if (game.InspectCardScreen is CanvasItem ic && GodotObject.IsInstanceValid(ic) && ic.IsVisibleInTree()) return true;
        if (game.InspectRelicScreen is CanvasItem ir && GodotObject.IsInstanceValid(ir) && ir.IsVisibleInTree()) return true;
        return false;
    }

    private static bool IsGridOccluded(NCardGridSelectionScreen screen)
    {
        if (screen._peekButton is { } pb && GodotObject.IsInstanceValid(pb) && pb.IsPeeking) return true;
        if (screen is NDeckUpgradeSelectScreen upg)
        {
            if (upg._upgradeSinglePreviewContainer is { } sp && GodotObject.IsInstanceValid(sp) && sp.IsVisibleInTree()) return true;
            if (upg._upgradeMultiPreviewContainer is { } mp && GodotObject.IsInstanceValid(mp) && mp.IsVisibleInTree()) return true;
        }
        else if (screen is NDeckCardSelectScreen rem)
        {
            if (rem._previewContainer is { } pc && GodotObject.IsInstanceValid(pc) && pc.IsVisibleInTree()) return true;
        }
        else if (screen is NDeckTransformSelectScreen xfm)
        {
            if (xfm._previewContainer is { } pc && GodotObject.IsInstanceValid(pc) && pc.IsVisibleInTree()) return true;
        }
        else if (screen is NDeckEnchantSelectScreen enc)
        {
            if (enc._enchantSinglePreviewContainer is { } sp && GodotObject.IsInstanceValid(sp) && sp.IsVisibleInTree()) return true;
            if (enc._enchantMultiPreviewContainer is { } mp && GodotObject.IsInstanceValid(mp) && mp.IsVisibleInTree()) return true;
        }
        return false;
    }

    private void ApplyShopMarks(
        NMerchantInventory inv,
        Dictionary<string, JsonObject> cfByKey,
        JsonObject? shopV2,
        Dictionary<int, (int rank, double prob)> polByAct,
        IReadOnlyList<LegalAction>? actions,
        HashSet<Control> taken)
    {
        bool hasPolicy = polByAct.Count > 0;
        bool usePolicy = hasPolicy && !_externalAdvisorActive;
        // Map item key -> shop v2 analytics entry (macro relics, affordability, per-100G value)
        Dictionary<string, JsonObject> shopByKey = new Dictionary<string, JsonObject>(StringComparer.Ordinal);
        string? topBasketKey = null;
        if (shopV2?["items"] is JsonArray items)
        {
            foreach (JsonNode? n in items)
            {
                if (n is JsonObject io)
                {
                    string k = io["key"]?.GetValue<string>() ?? "";
                    if (!string.IsNullOrEmpty(k)) shopByKey[k] = io;
                }
            }
        }
        if (shopV2?["top_baskets"] is JsonArray baskets && baskets.Count > 0 && baskets[0] is JsonObject b0)
        {
            if (b0["item_keys"] is JsonArray ikeys && ikeys.Count > 0)
            {
                topBasketKey = ikeys[0]?.GetValue<string>();
            }
        }

        // Find best affordable Δrisk shop key (used in Companion Mode and Pure-Coach Mode)
        string? bestKey = usePolicy ? null : topBasketKey;
        double bestDr = -0.8;
        if (!usePolicy)
        {
            foreach (var kv in cfByKey)
            {
                if (!kv.Key.StartsWith("shop_", StringComparison.Ordinal)) continue;
                if (shopByKey.TryGetValue(kv.Key, out var si) && si["affordable"]?.GetValue<bool>() == false) continue;
                double dr = kv.Value["delta_weighted_risk"]?.GetValue<double>() ?? 0.0;
                if (bestKey == null && dr < bestDr)
                {
                    bestDr = dr;
                    bestKey = kv.Key;
                }
            }
        }

        foreach (NMerchantSlot slot in FindAll<NMerchantSlot>(inv))
        {
            if (!GodotObject.IsInstanceValid(slot) || slot.IsQueuedForDeletion() || !slot.IsVisibleInTree()) continue;
            string? k = null;
            if (slot is NMerchantCard mc && mc._cardEntry?.CreationResult?.Card is CardModel card)
            {
                k = HoverDetector.CardKey("shop_", card);
            }
            else if (slot is NMerchantPotion mp && mp._potion is PotionModel pot)
            {
                k = $"shop_pot_{pot.Id.Entry}";
            }
            else if (slot is NMerchantRelic mr && mr._relic is RelicModel rel)
            {
                k = $"shop_rel_{rel.Id.Entry}";
            }
            else if (slot is NMerchantCardRemoval)
            {
                k = "shop_rem";
            }
            if (string.IsNullOrEmpty(k)) continue;

            bool hasCf = cfByKey.TryGetValue(k, out JsonObject? cf);
            bool hasShop = shopByKey.TryGetValue(k, out JsonObject? si);

            // Match Slot-1 policy action directly to this shop slot entry (standalone only; never duplicate Advisor %)
            int polRank = -1;
            double polProb = 0.0;
            if (usePolicy)
            {
                if (actions != null && slot.Entry != null)
                {
                    for (int ai = 0; ai < actions.Count; ai++)
                    {
                        if (ReferenceEquals(actions[ai].Source.Object, slot.Entry) && polByAct.TryGetValue(ai, out var pr))
                        {
                            polRank = pr.rank;
                            polProb = pr.prob;
                            break;
                        }
                    }
                }
                if (polRank < 0 && hasCf)
                {
                    int cfAi = cf!["action_idx"]?.GetValue<int>() ?? -1;
                    if (cfAi >= 0 && polByAct.TryGetValue(cfAi, out var pr2))
                    {
                        polRank = pr2.rank;
                        polProb = pr2.prob;
                    }
                }
            }

            if (!hasCf && !hasShop && polRank < 0) continue;

            bool affordable = !hasShop || (si!["affordable"]?.GetValue<bool>() != false);
            string ledger = hasShop ? (si!["relic_ledger"]?.GetValue<string>() ?? "") : "";
            bool isMacro = string.Equals(ledger, "macro_discount", StringComparison.Ordinal);
            bool isPickupSim = string.Equals(ledger, "upon_pickup_sim", StringComparison.Ordinal);
            double dr = hasCf ? (cf!["delta_weighted_risk"]?.GetValue<double>() ?? 0.0) : (si?["delta_act_risk"]?.GetValue<double>() ?? 0.0);
            bool isBest = usePolicy ? (polRank == 0) : (affordable && (k == bestKey));
            bool notablePol = usePolicy && polRank >= 0 && polProb >= 0.15;

            // Keep shop visual clean: mark best, notable v2.2 candidates, macro/pickup-sim relics, removal, and notable affordable items
            if (!isBest && !notablePol && !isMacro && !isPickupSim && k != "shop_rem" && (!affordable || Math.Abs(dr) < 1.2))
            {
                continue;
            }

            Control? target = slot.Hitbox ?? (Control)slot;
            if (target == null || !taken.Add(target)) continue;

            string drStr = dr <= -0.05 ? $"{dr:F1}" : $"+{dr:F1}";
            string polPct = polRank >= 0 ? $" {polProb * 100:0}%" : "";
            string badge;
            Color border;
            Color bg;
            Color fg;
            if (isBest)
            {
                Color bestCol = _externalAdvisorActive ? Cyan : Gold;
                badge = isMacro
                    ? T($"★ {(usePolicy ? "整局" : "本幕")}{polPct} · 宏观遗物", $"★ {(usePolicy ? "Run" : "Act")}{polPct} · Macro")
                    : (usePolicy
                        ? T($"★ 整局{polPct} 战损{drStr}", $"★ Run{polPct} Loss{drStr}")
                        : T($"★ 本幕最稳 战损{drStr}", $"★ Act Best Loss{drStr}"));
                border = bestCol;
                bg = new Color(bestCol, 0.96f);
                fg = DarkInk;
            }
            else if (isMacro)
            {
                badge = affordable ? T($"宏观遗物{polPct}", $"Macro{polPct}") : T("宏观(钱不够)", "Macro ($)");
                border = Macro;
                bg = new Color(0.16f, 0.11f, 0.24f, 0.92f);
                fg = Macro;
            }
            else if (k == "shop_rem")
            {
                badge = T($"删牌{polPct} 战损{drStr}", $"Rem{polPct} Loss{drStr}");
                border = dr <= -1.0 ? Cyan : new Color(0.55f, 0.65f, 0.74f);
                bg = new Color(0.08f, 0.12f, 0.16f, 0.92f);
                fg = dr <= -1.0 ? Cyan : Cream;
            }
            else if (notablePol)
            {
                badge = T($"{polProb * 100:0}% · 战损{drStr}", $"{polProb * 100:0}% · Loss{drStr}");
                border = dr <= -2.0 ? Good : Cyan;
                bg = new Color(0.08f, 0.12f, 0.16f, 0.92f);
                fg = dr <= -2.0 ? Good : Cream;
            }
            else if (dr <= -2.0)
            {
                badge = T($"减损 {drStr}", $"Safer {drStr}");
                border = Good;
                bg = new Color(0.08f, 0.22f, 0.13f, 0.92f);
                fg = Good;
            }
            else
            {
                badge = T($"增损 {drStr}", $"Hurts {drStr}");
                border = Bad;
                bg = new Color(0.24f, 0.09f, 0.09f, 0.90f);
                fg = new Color(1f, 0.78f, 0.74f);
            }

            AddMark(target, k, badge, border, bg, fg, isBest: isBest, isTarget: false, badgeOnly: !isBest && !isMacro);
        }
    }

    private void ApplyMapMarks(
        NMapScreen mapScr,
        JsonObject? mapRoutes,
        Dictionary<int, (int rank, double prob)> polByAct,
        HashSet<Control> taken)
    {
        if (mapRoutes?["branches"] is not JsonArray branches || branches.Count == 0) return;

        bool hasPolicy = polByAct.Count > 0;
        bool usePolicy = hasPolicy && !_externalAdvisorActive;
        string? backendRecKey = mapRoutes["recommended_branch_key"]?.GetValue<string>();
        Dictionary<string, JsonObject> brByKey = new Dictionary<string, JsonObject>(StringComparer.Ordinal);
        string? bestKey = usePolicy ? null : backendRecKey;
        double bestScore = double.NegativeInfinity;
        foreach (JsonNode? n in branches)
        {
            if (n is not JsonObject b) continue;
            int r = b["node_row"]?.GetValue<int>() ?? -1;
            int c = b["node_col"]?.GetValue<int>() ?? -1;
            if (r < 0 || c < 0) continue;
            string k = b["key"]?.GetValue<string>() ?? $"map_r{r}_c{c}";
            brByKey[k] = b;
            int ai = b["action_idx"]?.GetValue<int>() ?? -1;
            if (usePolicy)
            {
                if (polByAct.TryGetValue(ai, out var p) && p.rank == 0)
                {
                    bestKey = k;
                }
            }
            else if (string.IsNullOrEmpty(backendRecKey) && b["branch_score"]?.GetValue<double>() is double score)
            {
                if (score > bestScore)
                {
                    bestScore = score;
                    bestKey = k;
                }
            }
        }

        double minDoorHp = double.PositiveInfinity;
        double maxDoorHp = double.NegativeInfinity;
        foreach (JsonNode? n in branches)
        {
            if (n is not JsonObject b) continue;
            if (b["expected_boss_door_hp"]?.GetValue<double>() is double dh)
            {
                if (dh < minDoorHp) minDoorHp = dh;
                if (dh > maxDoorHp) maxDoorHp = dh;
            }
        }
        bool doorDiffers = !double.IsInfinity(minDoorHp) && (maxDoorHp - minDoorHp) >= 3.0;

        foreach (NMapPoint pt in FindAll<NMapPoint>(mapScr))
        {
            if (!GodotObject.IsInstanceValid(pt) || pt.IsQueuedForDeletion() || !pt.IsVisibleInTree() || pt.Point == null) continue;
            string k = $"map_r{pt.Point.coord.row}_c{pt.Point.coord.col}";
            if (!brByKey.TryGetValue(k, out JsonObject? b)) continue;
            if (!taken.Add(pt)) continue;

            bool isBest = (k == bestKey);
            int ai = b["action_idx"]?.GetValue<int>() ?? -1;
            (int rank, double prob) mp = default;
            bool hasBrPol = usePolicy && polByAct.TryGetValue(ai, out mp);
            double doorHp = b["expected_boss_door_hp"]?.GetValue<double>() ?? 0.0;
            double wipe = b["route_wipe_prob"]?.GetValue<double>() ?? 0.0;

            List<string> parts = new List<string>(3);
            if (hasBrPol) parts.Add($"{mp.prob * 100:0}%");
            if (wipe >= 0.15) parts.Add(T($"危{wipe * 100:0}%", $"Wipe {wipe * 100:0}%"));
            if (doorDiffers) parts.Add(T($"{doorHp:0}血", $"{doorHp:0}HP"));

            // Skip empty/identical badges when neither policy nor wipe/door-HP separates the branches.
            if (parts.Count == 0) continue;
            string badge = (isBest ? "★" : "") + string.Join("·", parts);

            Color bestCol = _externalAdvisorActive ? Cyan : Gold;
            Color border = isBest ? bestCol : (wipe >= 0.25 ? Bad : (wipe >= 0.12 ? Mid : Good));
            Color bg = isBest ? new Color(bestCol, 0.96f) : new Color(0.08f, 0.10f, 0.14f, 0.94f);
            Color fg = isBest ? DarkInk : border;
            AddMark(pt, k, badge, border, bg, fg, isBest: isBest, isTarget: false, badgeOnly: false, compactFont: true, isScrollable: true);
        }
    }

    private void ApplyRestMarks(
        NRestSiteRoom rest,
        Dictionary<string, JsonObject> cfByKey,
        JsonObject? restV2,
        Dictionary<int, (int rank, double prob)> polByAct,
        IReadOnlyList<LegalAction>? actions,
        HashSet<Control> taken)
    {
        bool hasPolicy = polByAct.Count > 0;
        bool usePolicy = hasPolicy && !_externalAdvisorActive;
        double healDr = (restV2?["heal"] as JsonObject)?["delta_act_risk"]?.GetValue<double>()
            ?? (cfByKey.TryGetValue("rest_heal", out var hc) ? hc["delta_weighted_risk"]?.GetValue<double>() ?? 0.0 : 0.0);
        double smithDr = 0.0;
        string topUpgName = "";
        if (restV2?["top_smith"] is JsonArray ts && ts.Count > 0 && ts[0] is JsonObject s0)
        {
            smithDr = s0["delta_act_risk"]?.GetValue<double>() ?? 0.0;
            topUpgName = s0["display_name"]?.GetValue<string>() ?? "";
        }
        else if (cfByKey.TryGetValue("rest_smith", out var sc))
        {
            smithDr = sc["delta_weighted_risk"]?.GetValue<double>() ?? 0.0;
        }

        string recAction = restV2?["recommended_action"]?.GetValue<string>() ?? "";
        bool favorRest = recAction.Equals("rest", StringComparison.OrdinalIgnoreCase);
        bool favorSmith = recAction.Equals("smith", StringComparison.OrdinalIgnoreCase);

        foreach (NRestSiteButton btn in FindAll<NRestSiteButton>(rest))
        {
            if (!GodotObject.IsInstanceValid(btn) || btn.IsQueuedForDeletion() || !btn.IsVisibleInTree() || !btn.IsEnabled) continue;

            int polRank = -1;
            double polProb = 0.0;
            if (usePolicy && actions != null && btn.Option != null)
            {
                for (int ai = 0; ai < actions.Count; ai++)
                {
                    if (ReferenceEquals(actions[ai].Source.Object, btn.Option) && polByAct.TryGetValue(ai, out var pr))
                    {
                        polRank = pr.rank;
                        polProb = pr.prob;
                        break;
                    }
                }
            }

            string? k = null;
            bool isBest = false;
            string badge = "";
            string polStr = polRank >= 0 ? $" {polProb * 100:0}%" : "";
            if (btn.Option is HealRestSiteOption)
            {
                if (restV2?["can_rest"]?.GetValue<bool>() == false) continue;
                k = "rest_heal";
                isBest = usePolicy ? (polRank == 0) : favorRest;
                string drS = healDr <= -0.05 ? $"{healDr:F1}" : (healDr >= 0.05 ? $"+{healDr:F1}" : "0.0");
                badge = isBest
                    ? (usePolicy ? T($"★ 整局休息{polStr} 战损{drS}", $"★ Run Rest{polStr} Loss{drS}") : T($"★ 本幕最稳休息 战损{drS}", $"★ Act Best Rest Loss{drS}"))
                    : T($"休息{polStr} 战损{drS}", $"Rest{polStr} Loss{drS}");
            }
            else if (btn.Option is SmithRestSiteOption)
            {
                if (restV2?["can_smith"]?.GetValue<bool>() == false) continue;
                k = "rest_smith";
                isBest = usePolicy ? (polRank == 0) : favorSmith;
                string drS = smithDr <= -0.05 ? $"{smithDr:F1}" : (smithDr >= 0.05 ? $"+{smithDr:F1}" : "0.0");
                string nm = string.IsNullOrEmpty(topUpgName) ? "" : $"[{topUpgName}] ";
                badge = isBest
                    ? (usePolicy ? T($"★ 整局敲{polStr} {nm}战损{drS}", $"★ Run Smith{polStr} {nm}Loss{drS}") : T($"★ 本幕最稳敲 {nm}战损{drS}", $"★ Act Best Smith {nm}Loss{drS}"))
                    : T($"敲{polStr} {nm}战损{drS}", $"Smith{polStr} {nm}Loss{drS}");
            }
            else if (usePolicy && polRank == 0)
            {
                // E.g. Dig / Lift / Toke / Recall chosen by v2.2 (standalone only)
                k = $"rest_other_{btn.Option?.GetType().Name ?? "opt"}";
                isBest = true;
                badge = T($"★ 推荐{polStr}", $"★ Best{polStr}");
            }
            if (k == null || !taken.Add(btn)) continue;

            Color bestCol = _externalAdvisorActive ? Cyan : Gold;
            Color border = isBest ? bestCol : Cyan;
            Color bg = isBest ? new Color(bestCol, 0.96f) : new Color(0.08f, 0.11f, 0.16f, 0.92f);
            Color fg = isBest ? DarkInk : Cream;
            AddMark(btn, k, badge, border, bg, fg, isBest: isBest, isTarget: false, badgeOnly: false);
        }
    }

    private void ApplyEventMarks(
        NEventRoom evRoom,
        Dictionary<string, JsonObject> cfByKey,
        JsonObject? delayedEv,
        Dictionary<int, (int rank, double prob)> polByAct,
        IReadOnlyList<LegalAction>? actions,
        HashSet<Control> taken)
    {
        if (evRoom.Layout == null || !GodotObject.IsInstanceValid(evRoom.Layout)) return;
        foreach (NEventOptionButton btn in evRoom.Layout.OptionButtons)
        {
            if (!GodotObject.IsInstanceValid(btn) || btn.IsQueuedForDeletion() || !btn.IsVisibleInTree() || btn.Option == null) continue;
            if (btn.Option.IsLocked || (btn.Option.WasChosen && btn.Option.DisableOnChosen)) continue;
            if (actions == null || !actions.Any(a => a.Verb == Verb.ChooseOption && ReferenceEquals(a.Source.Object, btn.Option))) continue;
            string k = $"event_opt_{btn.Index}";
            bool hasCf = cfByKey.TryGetValue(k, out JsonObject? cf);

            // Check Slot-1 policy match via actions (standalone only; never duplicate Advisor % on event options)
            bool usePolicy = !_externalAdvisorActive && polByAct.Count > 0;
            int polRank = -1;
            double polProb = 0.0;
            if (usePolicy && actions != null)
            {
                for (int ai = 0; ai < actions.Count; ai++)
                {
                    if (ReferenceEquals(actions[ai].Source.Object, btn.Option) && polByAct.TryGetValue(ai, out var pr))
                    {
                        polRank = pr.rank;
                        polProb = pr.prob;
                        break;
                    }
                }
            }

            bool isDelayedOpt = (cf?["is_delayed_option"]?.GetValue<bool>() == true)
                || (delayedEv?["delayed_option_idx"] != null && delayedEv["delayed_option_idx"]!.GetValue<int>() == btn.Index);
            if (!hasCf && !isDelayedOpt && polRank < 0) continue;
            if (!taken.Add(btn)) continue;

            bool isBest = polRank == 0;
            string badge;
            if (polRank == 0)
            {
                badge = T($"★ 推荐 {polProb * 100:0}%", $"★ Best {polProb * 100:0}%");
            }
            else if (polRank > 0)
            {
                badge = $"{polRank + 1} · {polProb * 100:0}%";
            }
            else if (isDelayedOpt)
            {
                badge = T("延迟分支", "Delayed benefit");
            }
            else
            {
                double dr = cf?["delta_weighted_risk"]?.GetValue<double>() ?? 0.0;
                badge = dr != 0.0 ? T($"过渡 Δ{dr:+0.0;-0.0}", $"Δ{dr:+0.0;-0.0}") : T("当前选项", "Option");
            }

            Color bestCol = _externalAdvisorActive ? Macro : Gold;
            Color border = isBest ? bestCol : Macro;
            Color bg = isBest ? new Color(bestCol, 0.96f) : new Color(0.11f, 0.10f, 0.18f, 0.92f);
            Color fg = isBest ? DarkInk : Cream;
            AddMark(btn, k, badge, border, bg, fg, isBest: isBest, isTarget: false, badgeOnly: false);
        }
    }

    private void ApplyCombatMarks(
        IReadOnlyList<LegalAction>? actions,
        bool polMounted,
        JsonArray? polCands,
        JsonArray? alerts,
        HashSet<Control> taken)
    {
        if (actions == null || actions.Count == 0) return;

        // When SpireAdvisor is co-running (visible HUD or actual external marks),
        // NEVER duplicate combat hand/potion/target play badges — keep ONLY SpireLens's exclusive Layer-0 dominance alerts!
        bool skipCombatPlays = _externalAdvisorActive || HasVisibleExternalHighlightLayer();

        // Layer-0 mathematical dominance alerts FIRST (always shown in both Dual-Slot and Pure-Coach modes;
        // routed directly to the offending card/potion/EndTurnButton so proven dominance warnings are never hidden!).
        if (alerts != null && alerts.Count > 0)
        {
            Dictionary<Control, List<string>> alertsByControl = new();
            NCombatRoom? combat = NCombatRoom.Instance;
            Control? endBtn = (combat != null && GodotObject.IsInstanceValid(combat)) ? combat.Ui?.EndTurnButton : null;
            for (int i = 0; i < alerts.Count; i++)
            {
                if (alerts[i] is not JsonObject al) continue;
                string ruleId = al["rule_id"]?.GetValue<string>() ?? "";
                string hlKind = al["highlight_kind"]?.GetValue<string>() ?? "";
                string hlCard = al["highlight_card_id"]?.GetValue<string>() ?? "";
                string hlPot = al["highlight_potion_id"]?.GetValue<string>() ?? "";

                int actionIndex = al["highlight_action_idx"]?.GetValue<int>() ?? -1;
                Control? alertTarget = ResolveAlertControl(actions, actionIndex, hlKind, hlCard, hlPot, endBtn);
                // An unresolved source remains visible in the HUD. Never attach it to a different action.
                if (alertTarget == null || !GodotObject.IsInstanceValid(alertTarget) || alertTarget.IsQueuedForDeletion()) continue;
                string badge = ruleId switch
                {
                    "LETHAL_POTION_WASTE" or "PROACTIVE_LETHAL_SAVE_POTION" => T("⚠ 斩杀勿浪费药水", "⚠ Lethal: Save Potion"),
                    "VULNERABLE_ORDER_BLUNDER" or "PROACTIVE_VULNERABLE_ORDER" => T("⚠ 先易伤再出攻", "⚠ Vuln Before Attack"),
                    "AVOIDABLE_END_TURN_DAMAGE" => T("⚠ 勿空过白挨打", "⚠ Free Block Available"),
                    _ => T("⚠ 数学支配提醒", "⚠ Dominance Alert"),
                };
                if (!alertsByControl.TryGetValue(alertTarget, out var badges))
                    alertsByControl.Add(alertTarget, badges = new List<string>());
                if (!badges.Contains(badge)) badges.Add(badge);
            }
            foreach (var pair in alertsByControl)
            {
                if (!taken.Add(pair.Key)) continue;
                AddMark(pair.Key, null, string.Join("\n", pair.Value), Bad, new Color(0.45f, 0.14f, 0.12f, 0.94f), Cream, isBest: true, isTarget: false, badgeOnly: false);
            }
        }

        // If Slot-1 policy is mounted (standalone mode only), highlight top-3 legal combat actions + top-1 enemy target!
        if (polMounted && polCands != null && polCands.Count > 0 && !skipCombatPlays)
        {
            int limit = Math.Min(3, polCands.Count);
            for (int r = 0; r < limit; r++)
            {
                if (polCands[r] is not JsonObject co) continue;
                int ai = co["action_idx"]?.GetValue<int>() ?? -1;
                double prob = co["prob"]?.GetValue<double>() ?? 0.0;
                if (ai < 0 || ai >= actions.Count) continue;
                LegalAction act = actions[ai];
                Control? srcNode = ResolveCombatSource(act);
                if (srcNode == null || !GodotObject.IsInstanceValid(srcNode) || srcNode.IsQueuedForDeletion() || !taken.Add(srcNode)) continue;
                bool isBest = (r == 0);
                string pct = $"{prob * 100:0}%";
                string badge = isBest ? T($"★ 推荐 {pct}", $"★ Best {pct}") : $"{r + 1} · {pct}";
                Color border = isBest ? Gold : Cyan;
                Color bg = isBest ? new Color(Gold, 0.96f) : new Color(0.08f, 0.10f, 0.14f, 0.90f);
                Color fg = isBest ? DarkInk : Cream;
                AddMark(srcNode, null, badge, border, bg, fg, isBest: isBest, isTarget: false, badgeOnly: !isBest && act.Verb == Verb.PlayCard);
                if (r == 0 && !act.Target.IsNone)
                {
                    Control? tgtNode = ResolveCreatureNode(act.Target);
                    if (tgtNode != null && taken.Add(tgtNode))
                    {
                        AddMark(tgtNode, null, T("目标", "Target"), Bad, new Color(0.55f, 0.16f, 0.14f, 0.94f), Cream, isBest: false, isTarget: true, badgeOnly: false);
                    }
                }
            }
        }
    }

    private static Control? ResolveAlertControl(
        IReadOnlyList<LegalAction> actions, int actionIndex,
        string kind, string card, string potion, Control? endButton)
    {
        if (kind == "end_turn") return actions.Any(a => a.Verb == Verb.EndTurn) ? endButton : null;
        if (actionIndex < 0 || actionIndex >= actions.Count) return null;
        LegalAction a = actions[actionIndex];
        if (kind == "card" && a.Verb == Verb.PlayCard && a.Source.Kind == RefKind.Card
            && a.Source.Card.Id?.Entry == card) return ResolveCombatSource(a);
        if (kind == "potion" && (a.Verb is Verb.UsePotion or Verb.DiscardPotion)
            && a.Source.Kind == RefKind.PotionSlot)
        {
            int slot = a.Source.Index;
            var slots = a.Source.PotionOwner.PotionSlots;
            if (slot >= 0 && slot < slots.Count && slots[slot]?.Id?.Entry == potion)
                return ResolveCombatSource(a);
        }
        return null;
    }

    internal static bool IsAdvisorHighlightLayer(string name) =>
        name.Equals("SpireAdvisorHighlights", StringComparison.OrdinalIgnoreCase)
        || name.Equals("SpireCombatHighlights", StringComparison.OrdinalIgnoreCase);

    private bool HasVisibleExternalHighlightLayer()
    {
        CollectExternalAdvisorOverlays(0.6);
        return _extBadges.Count > 0 || _extFrames.Count > 0;
    }

    private static Control? ResolveCombatSource(LegalAction act)
    {
        if (act.Verb == Verb.PlayCard)
        {
            NPlayerHand? hand = NPlayerHand.Instance;
            if (hand != null && GodotObject.IsInstanceValid(hand))
            {
                return hand.ActiveHolders.FirstOrDefault(h => GodotObject.IsInstanceValid(h) && h.CardNode != null && h.CardNode.Model == act.Source.Card)?.Hitbox;
            }
            return null;
        }
        if (act.Verb == Verb.UsePotion || act.Verb == Verb.DiscardPotion)
        {
            NRun? nrun = NRun.Instance;
            IReadOnlyList<NPotionHolder>? holders = (nrun != null && GodotObject.IsInstanceValid(nrun))
                ? nrun.GlobalUi?.TopBar?.PotionContainer?.Holders
                : null;
            if (holders != null && act.Source.Index >= 0 && act.Source.Index < holders.Count)
            {
                return holders[act.Source.Index];
            }
            return null;
        }
        if (act.Verb == Verb.EndTurn)
        {
            NCombatRoom? combat = NCombatRoom.Instance;
            return (combat != null && GodotObject.IsInstanceValid(combat)) ? combat.Ui?.EndTurnButton : null;
        }
        return null;
    }

    private static Control? ResolveCreatureNode(GameRef target)
    {
        if (target.IsNone) return null;
        NCombatRoom? combat = NCombatRoom.Instance;
        if (combat == null || !GodotObject.IsInstanceValid(combat)) return null;
        return combat.GetCreatureNode(target.Creature)?.Hitbox;
    }

    private void AddMark(
        Control node,
        string? key,
        string badgeText,
        Color borderColor,
        Color badgeBg,
        Color badgeFg,
        bool isBest,
        bool isTarget,
        bool badgeOnly,
        bool compactFont = false,
        Control? clipControl = null,
        bool isScrollable = false)
    {
        Mark m = NextMark();
        m.Node = node;
        m.Key = key;
        m.IsBest = isBest;
        m.IsTarget = isTarget;
        m.BadgeOnly = badgeOnly;
        m.CompactFont = compactFont;
        m.ClipControl = clipControl;
        m.IsScrollable = isScrollable;
        m.BaseBorder = borderColor;
        m.BaseBg = isBest ? new Color(borderColor, 0.11f) : new Color(0f, 0f, 0f, 0f);
        m.BaseBorderW = Math.Max(1, (int)((isBest ? 3 : 2) * _scale));
        m.BaseShadow = isBest ? (int)(10 * _scale) : 0;

        m.Style.BorderColor = m.BaseBorder;
        m.Style.BgColor = m.BaseBg;
        m.Style.ShadowColor = new Color(borderColor, 0.42f);
        m.Style.ShadowSize = m.BaseShadow;
        m.Style.SetBorderWidthAll(m.BaseBorderW);

        m.BadgeStyle.ContentMarginLeft = m.BadgeStyle.ContentMarginRight = (compactFont ? 6f : 9f) * _scale;
        m.BadgeStyle.ContentMarginTop = m.BadgeStyle.ContentMarginBottom = (compactFont ? 3f : 4f) * _scale;
        m.Badge.AddThemeFontSizeOverride("font_size", Math.Max(12, (int)Math.Round((compactFont ? 14 : 16) * _scale)));
        m.Badge.CustomMinimumSize = Vector2.Zero;
        m.Badge.Size = Vector2.Zero;
        m.Badge.Text = badgeText;
        m.Badge.AddThemeColorOverride("font_color", badgeFg);
        m.BadgeStyle.BgColor = badgeBg;
        m.BadgeStyle.BorderColor = new Color(borderColor, isBest ? 0.95f : 0.72f);
    }

    private void BringBestToFront()
    {
        for (int i = 0; i < _used; i++)
        {
            if (_marks[i].IsBest)
            {
                _layer.MoveChild(_marks[i].Frame, -1);
                _layer.MoveChild(_marks[i].Badge, -1);
            }
        }
    }

    private Mark NextMark()
    {
        if (_used == _marks.Count)
        {
            Mark m = new Mark();
            m.Style = new StyleBoxFlat
            {
                BgColor = new Color(0, 0, 0, 0),
                ShadowColor = new Color(Gold, 0.40f),
                ShadowSize = (int)(8 * _scale),
            };
            m.Style.SetCornerRadiusAll((int)(10 * _scale));
            m.Frame = new Panel { MouseFilter = Control.MouseFilterEnum.Ignore, Visible = false };
            m.Frame.AddThemeStyleboxOverride("panel", m.Style);
            _layer.AddChild(m.Frame);

            m.BadgeStyle = new StyleBoxFlat();
            m.BadgeStyle.SetCornerRadiusAll((int)(7 * _scale));
            m.BadgeStyle.SetBorderWidthAll(Math.Max(1, (int)Math.Round(1.5f * _scale)));
            m.BadgeStyle.ContentMarginLeft = m.BadgeStyle.ContentMarginRight = 9 * _scale;
            m.BadgeStyle.ContentMarginTop = m.BadgeStyle.ContentMarginBottom = 4 * _scale;

            m.Badge = new Label
            {
                MouseFilter = Control.MouseFilterEnum.Ignore,
                Visible = false,
                ClipText = false,
                AutowrapMode = TextServer.AutowrapMode.Off,
                HorizontalAlignment = HorizontalAlignment.Center,
                VerticalAlignment = VerticalAlignment.Center,
            };
            m.Badge.AddThemeStyleboxOverride("normal", m.BadgeStyle);
            m.Badge.AddThemeFontSizeOverride("font_size", Math.Max(13, (int)Math.Round(16 * _scale)));
            Font? font = LensHud.BoldFont ?? LensHud.BodyFont;
            if (font != null)
            {
                m.Badge.AddThemeFontOverride("font", font);
            }
            _layer.AddChild(m.Badge);
            _marks.Add(m);
        }
        return _marks[_used++];
    }

    /// <summary>Called every ProcessFrame: tracks moving/scrolling controls, syncs virtualized card grids, pulses best mark, highlights hovered mark, and avoids external Advisor overlays.</summary>
    public void Update(double delta)
    {
        if (!_enabled || _disposed || !GodotObject.IsInstanceValid(_layer) || _layer.IsQueuedForDeletion()) return;

        if (IsGlobalModalCoveringHighlights())
        {
            HideActiveMarks();
            return;
        }

        if (_activeGrid != null)
        {
            if (!GodotObject.IsInstanceValid(_activeGrid.Screen) || _activeGrid.Screen.IsQueuedForDeletion()
                || !_activeGrid.Screen.IsVisibleInTree()
                || !GodotObject.IsInstanceValid(_activeGrid.Grid) || _activeGrid.Grid.IsQueuedForDeletion()
                || !_activeGrid.Grid.IsVisibleInTree())
            {
                Clear();
                return;
            }
            if (IsGridOccluded(_activeGrid.Screen))
            {
                HideActiveMarks();
                return;
            }
            SyncGridMarksIfNeeded(forceRebuild: false);
        }

        if (_used == 0) return;

        _t += delta;
        float pulse = 0.68f + 0.32f * (float)Math.Sin(_t * 5.0);
        float topSafeY = 64f * _scale; // Keep clear of STS2 TopBar!

        CollectExternalAdvisorOverlays(delta);
        bool hasExtBadges = _extBadges.Count > 0;

        _placedBadges.Clear();
        for (int i = 0; i < _extBadges.Count; i++)
        {
            _placedBadges.Add(_extBadges[i]);
        }

        // Pass 1: Hovered & primary Best marks claim the cleanest unobstructed slots first.
        for (int i = 0; i < _used; i++)
        {
            Mark m = _marks[i];
            bool isHovered = !string.IsNullOrEmpty(_hoveredKey) && string.Equals(m.Key, _hoveredKey, StringComparison.Ordinal);
            if (isHovered || m.IsBest)
            {
                UpdateSingleMark(m, isHovered, pulse, topSafeY, hasExtBadges);
            }
        }

        // Pass 2: Remaining marks stagger cleanly around both external Advisor badges and Pass-1 marks.
        for (int i = 0; i < _used; i++)
        {
            Mark m = _marks[i];
            bool isHovered = !string.IsNullOrEmpty(_hoveredKey) && string.Equals(m.Key, _hoveredKey, StringComparison.Ordinal);
            if (!isHovered && !m.IsBest)
            {
                UpdateSingleMark(m, isHovered: false, pulse, topSafeY, hasExtBadges);
            }
        }
    }

    private void CollectExternalAdvisorOverlays(double delta)
    {
        _extBadges.Clear();
        _extFrames.Clear();

        _extScanTimer += delta;
        bool needRescan = _extScanTimer >= 0.5;
        if (!needRescan)
        {
            for (int i = 0; i < _extHighlightLayers.Count; i++)
            {
                if (!GodotObject.IsInstanceValid(_extHighlightLayers[i]))
                {
                    needRescan = true;
                    break;
                }
            }
        }
        if (needRescan)
        {
            _extScanTimer = 0.0;
            _extHighlightLayers.Clear();
            Node? parent = GodotObject.IsInstanceValid(_layer) ? _layer.GetParent() : null;
            if (parent != null && GodotObject.IsInstanceValid(parent))
            {
                int n = parent.GetChildCount();
                for (int i = 0; i < n; i++)
                {
                    Node child = parent.GetChild(i);
                    if (child is CanvasLayer cl && !ReferenceEquals(cl, _layer) && GodotObject.IsInstanceValid(cl))
                    {
                        string nm = cl.Name.ToString();
                        if (IsAdvisorHighlightLayer(nm))
                        {
                            _extHighlightLayers.Add(cl);
                        }
                    }
                }
            }
        }

        for (int li = 0; li < _extHighlightLayers.Count; li++)
        {
            CanvasLayer cl = _extHighlightLayers[li];
            if (!GodotObject.IsInstanceValid(cl) || !cl.Visible) continue;
            int n = cl.GetChildCount();
            for (int ci = 0; ci < n; ci++)
            {
                Node child = cl.GetChild(ci);
                if (child is Label lbl && GodotObject.IsInstanceValid(lbl) && lbl.Visible)
                {
                    Rect2 br = BadgeRect(lbl);
                    if (br.Size.X >= 4f && br.Size.Y >= 4f)
                    {
                        _extBadges.Add(br);
                    }
                }
                else if (child is Panel pnl && GodotObject.IsInstanceValid(pnl) && pnl.Visible)
                {
                    Rect2 fr = OwnRect(pnl);
                    if (fr.Size.X >= 4f && fr.Size.Y >= 4f)
                    {
                        _extFrames.Add(fr);
                    }
                }
            }
        }
    }

    private void UpdateSingleMark(Mark m, bool isHovered, float pulse, float topSafeY, bool hasExtBadges)
    {
        Control? n = m.Node;
        if (n == null || !GodotObject.IsInstanceValid(n) || n.IsQueuedForDeletion() || !n.IsVisibleInTree())
        {
            m.Frame.Visible = false;
            m.Badge.Visible = false;
            return;
        }

        Rect2 r = ScreenRect(n);
        if (r.Size.X < 4 || r.Size.Y < 4)
        {
            m.Frame.Visible = false;
            m.Badge.Visible = false;
            return;
        }

        bool wide = r.Size.X > 2.5f * r.Size.Y;
        float pad = wide ? 0f : 6f * _scale;
        Rect2 baseFrame = new Rect2(r.Position - new Vector2(pad, pad), r.Size + new Vector2(2f * pad, 2f * pad));
        bool sharedExtFrame = _extFrames.Count > 0 && HasMatchingFrame(baseFrame, _extFrames, _scale);
        float framePad = sharedExtFrame ? (pad + (wide ? 3f : 4f) * _scale) : pad;

        // Synchronously compute true minimum size before clip tests (never trust stale ResetSize on pooled Godot Labels!)
        m.Badge.CustomMinimumSize = Vector2.Zero;
        Vector2 bs = m.Badge.GetCombinedMinimumSize();
        bs.X = MathF.Ceiling(bs.X + 4f * _scale);
        bs.Y = MathF.Ceiling(bs.Y + 2f * _scale);
        m.Badge.Size = bs;

        Vector2 vp = n.GetViewportRect().Size;
        float clipTop = topSafeY;
        float clipBottom = vp.Y > 0f ? vp.Y : float.PositiveInfinity;
        float frameTop = r.Position.Y - framePad;
        float frameBot = r.End.Y + framePad;
        bool pinBadgeInsideTop = false;

        if (m.IsScrollable && vp.X > 0f && vp.Y > 0f)
        {
            float clipLeft = 0f;
            float clipRight = vp.X;
            if (m.ClipControl != null && GodotObject.IsInstanceValid(m.ClipControl) && m.ClipControl.IsVisibleInTree())
            {
                Rect2 gr = ScreenRect(m.ClipControl);
                if (gr.Size.X >= r.Size.X && gr.Size.Y >= r.Size.Y)
                {
                    clipLeft = MathF.Max(clipLeft, gr.Position.X);
                    clipRight = MathF.Min(clipRight, gr.End.X);
                    clipTop = MathF.Max(clipTop, gr.Position.Y);
                    clipBottom = MathF.Min(clipBottom, gr.End.Y);
                }
            }
            var clip = PredictionDisplay.EvaluateMarkClip(
                r.Position.X,
                r.Position.Y,
                r.Size.X,
                r.Size.Y,
                clipLeft,
                clipTop,
                clipRight,
                clipBottom,
                badgeClearanceAbove: framePad + bs.Y + 4f * _scale,
                minVisibleHeightFraction: m.ClipControl != null ? 0.45f : 0.35f,
                minVisibleWidthFraction: 0.35f);
            if (!clip.Visible)
            {
                m.Frame.Visible = false;
                m.Badge.Visible = false;
                return;
            }
            frameTop = MathF.Max(clipTop, r.Position.Y - framePad);
            frameBot = MathF.Min(clipBottom, r.End.Y + framePad);
            pinBadgeInsideTop = clip.PinBadgeInsideTop && !m.CompactFont;
        }

        if (isHovered)
        {
            m.Style.BorderColor = Cyan;
            m.Style.BgColor = new Color(Cyan, 0.14f);
            m.Style.ShadowColor = new Color(Cyan, 0.55f);
            m.Style.ShadowSize = (int)(12 * _scale);
            m.Style.SetBorderWidthAll(Math.Max(2, (int)(3 * _scale)));
            _layer.MoveChild(m.Frame, -1);
            _layer.MoveChild(m.Badge, -1);
        }
        else
        {
            m.Style.BorderColor = m.BaseBorder;
            // Avoid double-tinting a control already framed by SpireAdvisor; render as clean outer border.
            m.Style.BgColor = sharedExtFrame ? new Color(0f, 0f, 0f, 0f) : m.BaseBg;
            m.Style.ShadowColor = new Color(m.BaseBorder, 0.42f);
            m.Style.ShadowSize = m.BaseShadow;
            m.Style.SetBorderWidthAll(m.BaseBorderW);
        }

        m.Frame.Position = new Vector2(r.Position.X - framePad, frameTop);
        m.Frame.Size = new Vector2(r.Size.X + 2f * framePad, MathF.Max(4f, frameBot - frameTop));
        m.Frame.Modulate = new Color(1f, 1f, 1f, isHovered ? 1.0f : (m.IsBest ? pulse : 0.85f));
        m.Frame.Visible = isHovered || !m.BadgeOnly;

        Vector2 pos = ResolveBadgePosition(r, bs, vp, framePad, wide, m.CompactFont, hasExtBadges, clipTop, clipBottom, pinBadgeInsideTop, isGridCard: m.ClipControl != null);

        _placedBadges.Add(new Rect2(pos, bs));
        m.Badge.Position = pos;
        m.Badge.Visible = true;
    }

    private Vector2 ResolveBadgePosition(
        Rect2 r,
        Vector2 bs,
        Vector2 vp,
        float framePad,
        bool wide,
        bool compactFont,
        bool hasExtBadges,
        float topSafeY,
        float bottomSafeY,
        bool pinBadgeInsideTop,
        bool isGridCard)
    {
        float gap = 4f * _scale;
        float wideGap = 6f * _scale;
        float maxVpY = vp.Y > 0f ? MathF.Min(vp.Y, bottomSafeY) : bottomSafeY;

        Vector2 ClampToVp(Vector2 p, float minY)
        {
            float cx = vp.X > 0f ? Math.Clamp(p.X, 4f, MathF.Max(4f, vp.X - bs.X - 4f)) : p.X;
            float cy = float.IsFinite(maxVpY) ? Math.Clamp(p.Y, minY, MathF.Max(minY, maxVpY - bs.Y - 4f)) : p.Y;
            return new Vector2(cx, cy);
        }

        bool FitsSafe(Vector2 p, float minY)
        {
            if (vp.X > 0f && (p.X < 4f || p.X + bs.X > vp.X - 4f)) return false;
            if (float.IsFinite(maxVpY) && (p.Y < minY || p.Y + bs.Y > maxVpY - 4f)) return false;
            return !OverlapsAny(new Rect2(p, bs), _placedBadges);
        }

        if (wide)
        {
            float centerY = r.Position.Y + (r.Size.Y - bs.Y) * 0.5f;
            float startX = r.End.X - bs.X - 12f * _scale;
            Vector2 pos = ClampToVp(new Vector2(startX, centerY), 4f);
            float minRowX = r.Position.X + MathF.Min(120f * _scale, r.Size.X * 0.25f);

            // If SpireAdvisor already sits at the right end of this wide row (e.g. Event option), slide cleanly to its left!
            for (int step = 0; step < 4; step++)
            {
                if (!TryFindOverlap(new Rect2(pos, bs), _placedBadges, out Rect2 hit))
                {
                    return pos;
                }
                float shiftedX = hit.Position.X - bs.X - wideGap;
                if (shiftedX >= minRowX)
                {
                    pos = ClampToVp(new Vector2(shiftedX, centerY), 4f);
                }
                else
                {
                    break;
                }
            }
            if (!OverlapsAny(new Rect2(pos, bs), _placedBadges))
            {
                return pos;
            }

            // Fallback for narrow rows: right-aligned just above or below the row
            Vector2[] wideFallbacks =
            {
                new Vector2(r.End.X - bs.X - 8f * _scale, r.Position.Y - bs.Y - 3f * _scale),
                new Vector2(r.End.X - bs.X - 8f * _scale, r.End.Y + 3f * _scale),
                new Vector2(r.Position.X + 8f * _scale, centerY),
            };
            foreach (Vector2 tr in wideFallbacks)
            {
                Vector2 cl = ClampToVp(tr, topSafeY);
                if (!OverlapsAny(new Rect2(cl, bs), _placedBadges))
                {
                    return cl;
                }
            }
            return pos;
        }

        float centerX = r.Position.X + r.Size.X * 0.5f - bs.X * 0.5f;
        float aboveY = r.Position.Y - framePad - bs.Y - 3f * _scale;
        float belowY = r.End.Y + framePad + 3f * _scale;

        // Scrollable card grids near the top clip edge: keep the badge anchored inside the card's visible top edge
        // so scrolling Row 1 upward never flips its badge down onto Row 2 or pins off-screen badges onto the TopBar.
        if (pinBadgeInsideTop)
        {
            float maxInsideY = MathF.Max(topSafeY + 2f, MathF.Min((float.IsFinite(maxVpY) ? maxVpY : r.End.Y) - bs.Y - 4f, r.End.Y - bs.Y - 4f));
            float insideY = Math.Clamp(MathF.Max(topSafeY + 2f, r.Position.Y + 6f * _scale), topSafeY + 2f, maxInsideY);
            Vector2[] insideTries =
            {
                new Vector2(centerX, insideY),
                new Vector2(centerX, MathF.Min(maxInsideY, insideY + bs.Y + gap)),
                new Vector2(centerX, MathF.Min(maxInsideY, insideY + 2f * (bs.Y + gap))),
            };
            foreach (Vector2 tr in insideTries)
            {
                Vector2 cl = ClampToVp(tr, topSafeY);
                if (!OverlapsAny(new Rect2(cl, bs), _placedBadges))
                {
                    return cl;
                }
            }
            return ClampToVp(new Vector2(centerX, insideY), topSafeY);
        }

        // On Map nodes (compactFont) when SpireAdvisor is co-running, prefer BELOW the node by default so
        // Advisor sits cleanly above the node icon and SpireLens sits cleanly below with zero scroll flicker.
        if (compactFont && hasExtBadges)
        {
            float mapStackAboveY = aboveY - bs.Y - gap;
            if (TryFindOverlap(new Rect2(ClampToVp(new Vector2(centerX, aboveY), topSafeY), bs), _placedBadges, out Rect2 mapHit))
            {
                mapStackAboveY = mapHit.Position.Y - bs.Y - gap;
            }
            Vector2[] mapTries =
            {
                new Vector2(centerX, belowY),
                new Vector2(centerX, aboveY),
                new Vector2(centerX, belowY + bs.Y + gap),
                new Vector2(r.End.X + framePad + gap, r.Position.Y + (r.Size.Y - bs.Y) * 0.5f),
                new Vector2(r.Position.X - framePad - bs.X - gap, r.Position.Y + (r.Size.Y - bs.Y) * 0.5f),
                new Vector2(centerX, mapStackAboveY),
            };
            foreach (Vector2 tr in mapTries)
            {
                Vector2 cl = ClampToVp(tr, topSafeY);
                if (!OverlapsAny(new Rect2(cl, bs), _placedBadges))
                {
                    return cl;
                }
            }
            return ClampToVp(new Vector2(centerX, belowY), topSafeY);
        }

        float prefY = aboveY < topSafeY ? belowY : aboveY;
        Vector2 primary = ClampToVp(new Vector2(centerX, prefY), topSafeY);
        if (!TryFindOverlap(new Rect2(primary, bs), _placedBadges, out Rect2 firstHit))
        {
            return primary;
        }

        // Collides with SpireAdvisor or a neighbor badge: build exact collision-relative candidates.
        // For scrollable card grids, keep collision fallbacks strictly inside the card's own vertical bounds
        // so neighboring wide badges never stack upward onto Row k-1 or clamp onto clipTop.
        float gridMaxInsideY = MathF.Max(topSafeY + 2f, r.End.Y - bs.Y - 4f);
        float gridInsideY = Math.Clamp(MathF.Max(topSafeY + 2f, r.Position.Y + 6f * _scale), topSafeY + 2f, gridMaxInsideY);
        Vector2[] tries = isGridCard
            ? new[]
            {
                new Vector2(centerX, gridInsideY),
                new Vector2(centerX, MathF.Min(gridMaxInsideY, gridInsideY + bs.Y + gap)),
                new Vector2(centerX, MathF.Min(gridMaxInsideY, gridInsideY + 2f * (bs.Y + gap))),
                new Vector2(centerX, gridMaxInsideY),
            }
            : new[]
            {
                new Vector2(centerX, firstHit.Position.Y - bs.Y - gap),
                new Vector2(centerX, belowY),
                new Vector2(centerX, firstHit.End.Y + gap),
                new Vector2(firstHit.End.X + gap, firstHit.Position.Y + (firstHit.Size.Y - bs.Y) * 0.5f),
                new Vector2(firstHit.Position.X - bs.X - gap, firstHit.Position.Y + (firstHit.Size.Y - bs.Y) * 0.5f),
                new Vector2(centerX, firstHit.Position.Y - 2f * (bs.Y + gap)),
                new Vector2(centerX, belowY + bs.Y + gap),
            };

        // Pass A: strict TopBar & viewport safe bounds (never cover TopBar or clip off-screen)
        foreach (Vector2 tr in tries)
        {
            Vector2 cl = new Vector2(
                vp.X > 0f ? Math.Clamp(tr.X, 4f, MathF.Max(4f, vp.X - bs.X - 4f)) : tr.X,
                tr.Y
            );
            if (FitsSafe(cl, topSafeY))
            {
                return cl;
            }
        }

        // Pass B: relaxed fallback if viewport is tightly crowded (for grid cards, never clamp an out-of-clip candidate onto clipTop)
        float passBMinY = isGridCard ? topSafeY : 4f;
        foreach (Vector2 tr in tries)
        {
            if (isGridCard && tr.Y < topSafeY) continue;
            Vector2 cl = ClampToVp(tr, passBMinY);
            if (!OverlapsAny(new Rect2(cl, bs), _placedBadges))
            {
                return cl;
            }
        }
        return primary;
    }

    private static Rect2 BadgeRect(Label lbl)
    {
        Rect2 r = OwnRect(lbl);
        Vector2 minSz = lbl.GetCombinedMinimumSize();
        if (minSz.X > r.Size.X || minSz.Y > r.Size.Y)
        {
            r.Size = new Vector2(MathF.Max(r.Size.X, minSz.X), MathF.Max(r.Size.Y, minSz.Y));
        }
        return r;
    }

    private static bool HasMatchingFrame(Rect2 target, List<Rect2> extFrames, float scale)
    {
        Vector2 tc = target.GetCenter();
        float cTol = 14f * scale;
        float sTol = 28f * scale;
        for (int i = 0; i < extFrames.Count; i++)
        {
            Rect2 ef = extFrames[i];
            Vector2 ec = ef.GetCenter();
            if (MathF.Abs(ec.X - tc.X) <= cTol
                && MathF.Abs(ec.Y - tc.Y) <= cTol
                && MathF.Abs(ef.Size.X - target.Size.X) <= sTol
                && MathF.Abs(ef.Size.Y - target.Size.Y) <= sTol)
            {
                return true;
            }
        }
        return false;
    }

    private static bool TryFindOverlap(Rect2 r, List<Rect2> placed, out Rect2 hit)
    {
        Rect2 padded = r.Grow(2f);
        for (int i = 0; i < placed.Count; i++)
        {
            if (padded.Intersects(placed[i]))
            {
                hit = placed[i];
                return true;
            }
        }
        hit = default;
        return false;
    }

    private static bool OverlapsAny(Rect2 r, List<Rect2> placed)
    {
        return TryFindOverlap(r, placed, out _);
    }

    private static List<T> FindAll<T>(Node root) where T : Node
    {
        List<T> res = new List<T>(16);
        if (!GodotObject.IsInstanceValid(root)) return res;
        Stack<Node> st = new Stack<Node>(32);
        st.Push(root);
        while (st.Count > 0)
        {
            Node cur = st.Pop();
            if (!GodotObject.IsInstanceValid(cur) || cur.IsQueuedForDeletion()) continue;
            if (cur is T hit)
            {
                res.Add(hit);
            }
            int n = cur.GetChildCount();
            for (int i = n - 1; i >= 0; i--)
            {
                st.Push(cur.GetChild(i));
            }
        }
        return res;
    }

    private static Rect2 ScreenRect(Control c)
    {
        Rect2 own = OwnRect(c);
        if (own.Size.X >= 4 && own.Size.Y >= 4) return own;
        Rect2? union = null;
        ChildRects(c, 0, ref union);
        return union ?? own;
    }

    private static void ChildRects(Node n, int depth, ref Rect2? union)
    {
        if (depth > 4) return;
        foreach (Node child in n.GetChildren())
        {
            if (child is not Control cc || !cc.IsVisibleInTree()) continue;
            Rect2 r = OwnRect(cc);
            if (r.Size.X >= 4 && r.Size.Y >= 4)
            {
                union = union.HasValue ? union.Value.Merge(r) : r;
                continue;
            }
            ChildRects(cc, depth + 1, ref union);
        }
    }

    private static Rect2 OwnRect(Control c)
    {
        Transform2D t = c.GetGlobalTransformWithCanvas();
        Vector2 s = c.Size;
        Vector2 a = t * Vector2.Zero;
        Vector2 b = t * new Vector2(s.X, 0);
        Vector2 d = t * new Vector2(0, s.Y);
        Vector2 e = t * s;
        float minX = Math.Min(Math.Min(a.X, b.X), Math.Min(d.X, e.X));
        float maxX = Math.Max(Math.Max(a.X, b.X), Math.Max(d.X, e.X));
        float minY = Math.Min(Math.Min(a.Y, b.Y), Math.Min(d.Y, e.Y));
        float maxY = Math.Max(Math.Max(a.Y, b.Y), Math.Max(d.Y, e.Y));
        return new Rect2(minX, minY, maxX - minX, maxY - minY);
    }

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        try
        {
            Clear();
            if (GodotObject.IsInstanceValid(_layer))
            {
                _layer.QueueFree();
            }
        }
        catch { }
    }
}
