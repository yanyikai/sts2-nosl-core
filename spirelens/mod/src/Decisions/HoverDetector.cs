using System;
using System.Collections.Generic;
using Godot;
using MegaCrit.Sts2.Core.Entities.CardRewardAlternatives;
using MegaCrit.Sts2.Core.Entities.RestSite;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Nodes;
using MegaCrit.Sts2.Core.Nodes.Cards.Holders;
using MegaCrit.Sts2.Core.Nodes.Events;
using MegaCrit.Sts2.Core.Nodes.RestSite;
using MegaCrit.Sts2.Core.Nodes.Rooms;
using MegaCrit.Sts2.Core.Nodes.Screens.CardSelection;
using MegaCrit.Sts2.Core.Nodes.Screens.Map;
using MegaCrit.Sts2.Core.Nodes.Screens.Overlays;
using MegaCrit.Sts2.Core.Nodes.Screens.Shops;
using SpireHost.Driver;

namespace SpireLens.Decisions;

/// <summary>
/// Pure read-only UI hover / preview-selection inspector.
/// Maps ANY hoverable/previewed decision element (cards, shop cards/potions/relics/removal,
/// map nodes, rest heal/smith, event options) to the exact counterfactual key emitted by
/// frame_extractor.py / spirelens_server.py so ALL 4 LensHud tabs update dynamically BEFORE clicking.
/// </summary>
public static class HoverDetector
{
    internal static string CardKey(string prefix, CardModel card) =>
        CardKey(prefix, card.Id.Entry, card.CurrentUpgradeLevel, card.Enchantment?.Id?.Entry);

    internal static string CardKey(string prefix, string id, int level, string? enchantment) =>
        $"{prefix}{id}_{level}" + (string.IsNullOrEmpty(enchantment) ? "" : $"_e_{enchantment}");

    /// <summary>
    /// Resolve hovered/focused card OR alternative button (Skip / Reroll / etc.) on NCardRewardSelectionScreen
    /// to its exact native action index. Uses ReferenceEquals first so duplicate identical offer cards
    /// never collide; returns null cleanly on mouse-out.
    /// </summary>
    public static int? DetectHoveredCardRewardAction(IReadOnlyList<LegalAction>? actions)
    {
        if (actions == null || actions.Count == 0) return null;
        try
        {
            if (NOverlayStack.Instance?.Peek() is not NCardRewardSelectionScreen crs
                || !GodotObject.IsInstanceValid(crs) || crs.IsQueuedForDeletion())
            {
                return null;
            }

            CardModel? hoveredCard = FindHoveredCardInSubtree(crs._cardRow);
            if (hoveredCard != null)
            {
                int refMatch = -1, refCount = 0;
                for (int i = 0; i < actions.Count; i++)
                {
                    LegalAction a = actions[i];
                    if (a.Verb == Verb.PickOfferCard && a.Source.Kind == RefKind.Card
                        && ReferenceEquals(a.Source.Card, hoveredCard))
                    {
                        refMatch = i;
                        refCount++;
                    }
                }
                if (refCount == 1) return refMatch;

                string key = CardKey("pick_", hoveredCard);
                int keyMatch = -1, keyCount = 0;
                for (int i = 0; i < actions.Count; i++)
                {
                    LegalAction a = actions[i];
                    if (a.Verb == Verb.PickOfferCard && a.Source.Kind == RefKind.Card
                        && CardKey("pick_", a.Source.Card) == key)
                    {
                        keyMatch = i;
                        keyCount++;
                    }
                }
                if (keyCount == 1) return keyMatch;
                return null;
            }

            Node? altRoot = crs._rewardAlternativesContainer;
            if (altRoot != null && GodotObject.IsInstanceValid(altRoot) && !altRoot.IsQueuedForDeletion())
            {
                List<NCardRewardAlternativeButton> buttons = FindAltButtonsInSubtree(altRoot);
                int hoveredIdx = -1;
                int focusedIdx = -1;
                for (int i = 0; i < buttons.Count; i++)
                {
                    NCardRewardAlternativeButton btn = buttons[i];
                    if (!GodotObject.IsInstanceValid(btn) || btn.IsQueuedForDeletion() || !btn.IsVisibleInTree())
                        continue;
                    if (btn._isHovered)
                    {
                        hoveredIdx = i;
                        break;
                    }
                    if (focusedIdx < 0 && btn.IsFocused && btn.HasFocus())
                    {
                        focusedIdx = i;
                    }
                }
                int idx = hoveredIdx >= 0 ? hoveredIdx : focusedIdx;
                if (idx >= 0)
                {
                    IReadOnlyList<CardRewardAlternative>? extra = crs._extraOptions;
                    if (extra != null && buttons.Count == extra.Count && idx < extra.Count)
                    {
                        CardRewardAlternative targetAlt = extra[idx];
                        int m = -1, cnt = 0;
                        for (int i = 0; i < actions.Count; i++)
                        {
                            LegalAction a = actions[i];
                            if (a.Verb == Verb.ChooseOption && a.Source.Kind == RefKind.CardRewardAlt
                                && ReferenceEquals(a.Source.CardRewardAlt, targetAlt))
                            {
                                m = i;
                                cnt++;
                            }
                        }
                        if (cnt == 1) return m;
                    }
                    string? btnName = buttons[idx]._optionName;
                    if (!string.IsNullOrEmpty(btnName))
                    {
                        int m = -1, cnt = 0;
                        for (int i = 0; i < actions.Count; i++)
                        {
                            LegalAction a = actions[i];
                            if (a.Verb != Verb.ChooseOption || a.Source.Kind != RefKind.CardRewardAlt) continue;
                            CardRewardAlternative alt = a.Source.CardRewardAlt;
                            string title = "";
                            try { title = alt.Title?.GetFormattedText() ?? ""; } catch { }
                            if (string.Equals(alt.OptionId, btnName, StringComparison.OrdinalIgnoreCase)
                                || (!string.IsNullOrEmpty(title) && string.Equals(title, btnName, StringComparison.OrdinalIgnoreCase)))
                            {
                                m = i;
                                cnt++;
                            }
                        }
                        if (cnt == 1) return m;
                    }
                }
            }
        }
        catch
        {
            // Never disrupt the frame loop.
        }
        return null;
    }

    private static List<NCardRewardAlternativeButton> FindAltButtonsInSubtree(Node root)
    {
        List<NCardRewardAlternativeButton> list = new List<NCardRewardAlternativeButton>(4);
        Stack<Node> stack = new Stack<Node>(16);
        stack.Push(root);
        while (stack.Count > 0)
        {
            Node cur = stack.Pop();
            if (!GodotObject.IsInstanceValid(cur) || cur.IsQueuedForDeletion()) continue;
            if (cur is NCardRewardAlternativeButton btn)
            {
                list.Add(btn);
                continue;
            }
            int n = cur.GetChildCount();
            for (int i = n - 1; i >= 0; i--)
            {
                stack.Push(cur.GetChild(i));
            }
        }
        return list;
    }

    public static string? DetectHoveredCandidateKey()
    {
        try
        {
            IOverlayScreen? top = NOverlayStack.Instance?.Peek();
            if (top != null)
            {
                switch (top)
                {
                    case NCardRewardSelectionScreen crs:
                    {
                        CardModel? c = FindHoveredCardInSubtree(crs._cardRow);
                        return c != null ? CardKey("pick_", c) : null;
                    }
                    case NChooseACardSelectionScreen choose:
                    {
                        CardModel? c = FindHoveredCardInSubtree(choose._cardRow);
                        return c != null ? CardKey("pick_", c) : null;
                    }
                    case NSimpleCardSelectScreen simple:
                    {
                        CardModel? c = FindHoveredCardInGrid(simple._grid, preferBaseCard: false)
                            ?? SingleSelected(simple._selectedCards);
                        return c != null ? CardKey("pick_", c) : null;
                    }
                    case NDeckUpgradeSelectScreen upg:
                    {
                        CardModel? c = SingleSelected(upg._selectedCards)
                            ?? FindHoveredCardInGrid(upg._grid, preferBaseCard: true);
                        return c != null ? CardKey("upg_", c) : null;
                    }
                    case NDeckTransformSelectScreen xfm:
                    {
                        CardModel? c = SingleSelected(xfm._selectedCards)
                            ?? FindHoveredCardInGrid(xfm._grid, preferBaseCard: false);
                        return c != null ? CardKey("xfm_", c) : null;
                    }
                    case NDeckEnchantSelectScreen enc:
                    {
                        CardModel? c = SingleSelected(enc._selectedCards)
                            ?? FindHoveredCardInGrid(enc._grid, preferBaseCard: true);
                        return c != null ? CardKey("enc_", c) : null;
                    }
                    case NCombatPileCardSelectScreen pile:
                    {
                        CardModel? c = SingleSelected(pile._selectedCards)
                            ?? FindHoveredCardInGrid(pile._grid, preferBaseCard: false);
                        return c != null ? CardKey("pile_", c) : null;
                    }
                    case NDeckCardSelectScreen deckSel:
                    {
                        CardModel? c = SingleSelected(deckSel._selectedCards)
                            ?? FindHoveredCardInGrid(deckSel._grid, preferBaseCard: false);
                        return c != null ? CardKey("rem_", c) : null;
                    }
                    default:
                        return null;
                }
            }

            // Map screen (overlay-like top layer when open)
            NMapScreen? mapScr = NMapScreen.Instance;
            if (mapScr != null && GodotObject.IsInstanceValid(mapScr) && mapScr.IsOpen && mapScr.IsVisibleInTree())
            {
                string? mapKey = FindHoveredMapKey(mapScr);
                if (mapKey != null) return mapKey;
            }

            NRun? nrun = NRun.Instance;
            if (nrun == null || !GodotObject.IsInstanceValid(nrun))
            {
                return null;
            }

            NMerchantRoom? merchant = nrun.MerchantRoom;
            if (merchant != null && GodotObject.IsInstanceValid(merchant) && merchant.Inventory is { IsOpen: true } inv && GodotObject.IsInstanceValid(inv))
            {
                return FindHoveredShopKey(inv);
            }

            NRestSiteRoom? rest = nrun.RestSiteRoom;
            if (rest != null && GodotObject.IsInstanceValid(rest) && !rest._roomExiting)
            {
                return FindHoveredRestKey(rest);
            }

            NEventRoom? evRoom = nrun.EventRoom;
            if (evRoom != null && GodotObject.IsInstanceValid(evRoom) && evRoom.IsVisibleInTree())
            {
                return FindHoveredEventKey(evRoom);
            }
        }
        catch
        {
            // Never let passive hover inspection disrupt the frame loop.
        }
        return null;
    }

    private static CardModel? SingleSelected(IReadOnlyCollection<CardModel>? selected)
    {
        if (selected == null || selected.Count != 1) return null;
        foreach (CardModel c in selected)
        {
            return c;
        }
        return null;
    }

    private static CardModel? ExtractHolderCard(NCardHolder holder, bool preferBaseCard)
    {
        if (preferBaseCard && holder is NGridCardHolder gh && gh._baseCard != null)
        {
            return gh._baseCard;
        }
        return holder.CardModel;
    }

    private static bool IsHolderHovered(NCardHolder holder)
    {
        if (!GodotObject.IsInstanceValid(holder) || holder.IsQueuedForDeletion() || !holder.IsVisibleInTree())
        {
            return false;
        }
        return holder._isHovered;
    }

    private static bool IsHolderFocused(NCardHolder holder)
    {
        if (!GodotObject.IsInstanceValid(holder) || holder.IsQueuedForDeletion() || !holder.IsVisibleInTree())
        {
            return false;
        }
        return holder._isFocused && (holder.HasFocus() || (holder._hitbox != null && GodotObject.IsInstanceValid(holder._hitbox) && holder._hitbox.HasFocus()));
    }

    private static CardModel? FindHoveredCardInSubtree(Node? root)
    {
        if (root == null || !GodotObject.IsInstanceValid(root)) return null;
        CardModel? focusedFallback = null;
        Stack<Node> stack = new Stack<Node>(16);
        stack.Push(root);
        while (stack.Count > 0)
        {
            Node cur = stack.Pop();
            if (!GodotObject.IsInstanceValid(cur) || cur.IsQueuedForDeletion()) continue;
            if (cur is NCardHolder holder)
            {
                if (IsHolderHovered(holder))
                {
                    CardModel? c = ExtractHolderCard(holder, preferBaseCard: false);
                    if (c != null) return c;
                }
                else if (focusedFallback == null && IsHolderFocused(holder))
                {
                    focusedFallback = ExtractHolderCard(holder, preferBaseCard: false);
                }
                continue;
            }
            int n = cur.GetChildCount();
            for (int i = n - 1; i >= 0; i--)
            {
                stack.Push(cur.GetChild(i));
            }
        }
        return focusedFallback;
    }

    private static CardModel? FindHoveredCardInGrid(MegaCrit.Sts2.Core.Nodes.Cards.NCardGrid? grid, bool preferBaseCard)
    {
        if (grid == null || !GodotObject.IsInstanceValid(grid)) return null;
        IEnumerable<NCardHolder>? holders = grid.CurrentlyDisplayedCardHolders;
        if (holders == null) return null;
        CardModel? focusedFallback = null;
        foreach (NCardHolder holder in holders)
        {
            if (IsHolderHovered(holder))
            {
                CardModel? c = ExtractHolderCard(holder, preferBaseCard);
                if (c != null) return c;
            }
            else if (focusedFallback == null && IsHolderFocused(holder))
            {
                focusedFallback = ExtractHolderCard(holder, preferBaseCard);
            }
        }
        return focusedFallback;
    }

    private static string? FindHoveredShopKey(NMerchantInventory inv)
    {
        Stack<Node> stack = new Stack<Node>(32);
        stack.Push(inv);
        while (stack.Count > 0)
        {
            Node cur = stack.Pop();
            if (!GodotObject.IsInstanceValid(cur) || cur.IsQueuedForDeletion()) continue;
            if (cur is NMerchantSlot slot)
            {
                if (slot._isHovered && slot.IsVisibleInTree())
                {
                    if (slot is NMerchantCard mc && mc._cardEntry?.CreationResult?.Card is CardModel card)
                    {
                        return CardKey("shop_", card);
                    }
                    if (slot is NMerchantPotion mp && mp._potion is PotionModel pot)
                    {
                        return $"shop_pot_{pot.Id.Entry}";
                    }
                    if (slot is NMerchantRelic mr && mr._relic is RelicModel rel)
                    {
                        return $"shop_rel_{rel.Id.Entry}";
                    }
                    if (slot is NMerchantCardRemoval)
                    {
                        return "shop_rem";
                    }
                }
                continue;
            }
            int n = cur.GetChildCount();
            for (int i = n - 1; i >= 0; i--)
            {
                stack.Push(cur.GetChild(i));
            }
        }
        return null;
    }

    private static string? FindHoveredRestKey(NRestSiteRoom rest)
    {
        Stack<Node> stack = new Stack<Node>(32);
        stack.Push(rest);
        while (stack.Count > 0)
        {
            Node cur = stack.Pop();
            if (!GodotObject.IsInstanceValid(cur) || cur.IsQueuedForDeletion()) continue;
            if (cur is NRestSiteButton btn)
            {
                if (btn._isHovered && btn.IsEnabled && btn.IsVisibleInTree())
                {
                    if (btn.Option is HealRestSiteOption)
                    {
                        return "rest_heal";
                    }
                    if (btn.Option is SmithRestSiteOption)
                    {
                        return "rest_smith";
                    }
                }
                continue;
            }
            int n = cur.GetChildCount();
            for (int i = n - 1; i >= 0; i--)
            {
                stack.Push(cur.GetChild(i));
            }
        }
        return null;
    }

    private static string? FindHoveredMapKey(NMapScreen mapScr)
    {
        Stack<Node> stack = new Stack<Node>(64);
        stack.Push(mapScr);
        while (stack.Count > 0)
        {
            Node cur = stack.Pop();
            if (!GodotObject.IsInstanceValid(cur) || cur.IsQueuedForDeletion()) continue;
            if (cur is NMapPoint pt)
            {
                if (pt._isHovered && pt.IsVisibleInTree() && pt.Point != null)
                {
                    return $"map_r{pt.Point.coord.row}_c{pt.Point.coord.col}";
                }
                continue;
            }
            int n = cur.GetChildCount();
            for (int i = n - 1; i >= 0; i--)
            {
                stack.Push(cur.GetChild(i));
            }
        }
        return null;
    }

    private static string? FindHoveredEventKey(NEventRoom evRoom)
    {
        Stack<Node> stack = new Stack<Node>(48);
        stack.Push(evRoom);
        while (stack.Count > 0)
        {
            Node cur = stack.Pop();
            if (!GodotObject.IsInstanceValid(cur) || cur.IsQueuedForDeletion()) continue;
            if (cur is NEventOptionButton btn)
            {
                if (btn._isHovered && btn.IsVisibleInTree() && btn.Option is { IsLocked: false } opt
                    && !(opt.WasChosen && opt.DisableOnChosen))
                {
                    return $"event_opt_{btn.Index}";
                }
                continue;
            }
            int n = cur.GetChildCount();
            for (int i = n - 1; i >= 0; i--)
            {
                stack.Push(cur.GetChild(i));
            }
        }
        return null;
    }
}
